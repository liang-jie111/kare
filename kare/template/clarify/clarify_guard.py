"""ClarifyGuard：把 clarify_agent 的澄清决策嵌入 kare Guard 层。

设计（对应 kare/template/clarify 的整体方案，详见 docs/clarify_agent_嵌入方案.md）：

- **嵌入点 = Guard 层**：kare 的 GuardAction.CLARIFY 协议本来就为"话题切换/
  指代歧义 → 澄清"设计（kare/core/protocols.py），Agent._run_turn 对非 PASS
  的 Guard 决定自动短路（取消 Talker、把 guard.message 回给用户），
  ClarifyGuard 复用这条现成链路，零框架改动。
- **决策映射**：clarify_agent 的四种决策（追问/反问/混合/不澄清）→ kare 的
  Guard 分流：
    - 追问 → GuardAction.CLARIFY_FOLLOWUP（clarify_followup；缺槽/信息不足）
    - 反问 → GuardAction.CLARIFY_CONFIRM（clarify_confirm；高风险/指代不明）
    - 混合 → GuardAction.CLARIFY_MIXED（clarify_mixed；先确认再追问）
    - 不澄清 → GuardAction.PASS（放行，走正常 Talker 主路）
  action 直接体现澄清类型（route = "guard_clarify_followup" / "guard_clarify_confirm" /
  "guard_clarify_mixed"），reason 为**针对对话内容的解释**（引擎 why /
  gate 规则理由优先，结构化证据兜底，见 _explain_reason）。
- **依赖注入（鸭子类型）**：本类不 import clarify_agent——engine 参数接受任何
  有 `run_dialog(latest, state, other_context, trace_id) → AgentResult` 接口的
  对象（UnifiedClarifyAgent 即满足；测试可用 fake）。engine=None 时全部 PASS
  （降级：clarify 能力不可用时不影响主链路）。
- **fail-open（与 kare Guard 哲学一致）**：engine 超时/异常/返回异常结果 →
  一律 PASS 放行，不阻断正常对话。澄清是"锦上添花"，不是安全底线。
- **延迟语义**：Agent._run_turn 中 Guard 与 Talker 并行启动（agent.py:184），
  ClarifyGuard 的耗时与 Talker 的 RAG 生成重叠；且 clarify_agent 自带的
  分段式门控（Phase B 代码规则命中时零 LLM、毫秒级）天然符合 Guard 的
  "低延迟短路"定位。要再快可配 `semantic_mode="off"`（纯规则）。

    GuardDecision.payload（业务可读）:
        {
          "focus": [...],        # 缺失槽位/候选实体（渲染选项按钮用）
          "decision": "追问",     # clarify_agent 原始决策（追问/反问/混合）
          "source": "gate",      # gate/llm_label/llm/threshold/...
          "explanation": "...",  # 针对对话内容的解释（与 reason 同内容）
          "clarify": {...},      # AgentResult.to_dict() 全量（trace 审计用）
        }
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Callable, Optional

from kare.core.context import SessionContext
from kare.core.message import Message
from kare.core.protocols import Guard, GuardAction, GuardDecision

from kare.template.clarify.adapters import ctx_to_dialog_state

logger = logging.getLogger(__name__)

# clarify_agent 需要澄清的决策值（对应 DecisionType: 追问/反问/混合）
_CLARIFY_DECISIONS = ("追问", "反问", "混合")

# 决策类型 → 细分 GuardAction（action.value 直接体现澄清类型）
_CLARIFY_ACTION_MAP = {
    "追问": GuardAction.CLARIFY_FOLLOWUP,   # clarify_followup：缺槽/信息不足
    "反问": GuardAction.CLARIFY_CONFIRM,    # clarify_confirm：高风险/指代不明
    "混合": GuardAction.CLARIFY_MIXED,      # clarify_mixed：先确认再追问
}
_NO_CLARIFY_DECISION = "不澄清"


class ClarifyGuard(Guard):
    """Guard 协议实现：每轮调 clarify_agent 做澄清决策并映射为 Guard 分流。

    用法（进程内直调，见 docs/clarify_agent_嵌入方案.md §嵌入方式）:
        from kare.template.clarify_agent import UnifiedClarifyAgent, OpenAIClient
        from kare.template.clarify import ClarifyGuard

        engine = UnifiedClarifyAgent(OpenAIClient(model=..., base_url=..., api_key=...))
        guard = ClarifyGuard(engine, config={...})   # 再与业务 Guard 组合
        agent = create_agent(guard=guard, talker=..., background=...)

    引擎已随 kare 仓库 vendored（`kare.template.clarify_agent`，离线可用）；
    外部安装的 `clarify_agent` 仍可作为兜底导入源。
    """

    # 引擎未给出话术时的最终兜底（按用户语言选择）
    _DEFAULT_ZH = "请先确认一下您的意思。"
    _DEFAULT_JA = "お客様のご意向を確認させていただいてもよろしいでしょうか。"

    @staticmethod
    def _is_japanese(text: str) -> bool:
        """是否含日文假名（平假名 \u3040-\u309f、片假名 \u30a0-\u30ff）。

        用于静态兜底话术的语言选择；引擎 LLM 路径的语言跟随由
        clarify_agent 的 prompt 指令承担（prompts.py / responder.py）。
        """
        return any('\u3040' <= ch <= '\u30ff' for ch in (text or ""))

    def __init__(
        self,
        engine: Optional[Any] = None,
        *,
        config: Optional[dict] = None,
        risk_level_fn: Optional[Callable[[SessionContext], str]] = None,
        message_fn: Optional[Callable[[Any], str]] = None,
        timeout_ms: float = 5000.0,
        trace_id_fn: Optional[Callable[[SessionContext], str]] = None,
    ):
        """
        Args:
            engine: clarify 决策引擎（鸭子类型）：
                `await engine.run_dialog(latest, state, other_context=None,
                                         trace_id="") -> AgentResult`
                （UnifiedClarifyAgent 满足）。None = 降级为全部 PASS。
            config: 业务配置（透传给 ctx_to_dialog_state 的 config 参数，
                见 adapters.py：rule_config / confirmed / risk_level）。
            risk_level_fn: 每轮从 ctx 算风险等级的钩子（见 adapters.py）。
            message_fn: 澄清话术定制钩子——输入 AgentResult，返回回给用户的
                文案。默认取 result.payload["text"]；业务可在此做本地化
                （如 TSB 日语话术）或模板化。
            timeout_ms: 澄清决策超时（超时 → fail-open PASS）。
            trace_id_fn: 从 ctx 生成 clarify trace_id 的钩子（默认 session_id）。
        """
        self.engine = engine
        self.config = config
        self.risk_level_fn = risk_level_fn
        self.message_fn = message_fn
        self.timeout_ms = timeout_ms
        self.trace_id_fn = trace_id_fn

    # ---- Guard 协议 ----
    async def decide(self, ctx: SessionContext, user_input: Message) -> GuardDecision:
        if self.engine is None:
            # 降级：clarify 不可用 → 全部放行（不阻断主链路）
            return GuardDecision(GuardAction.PASS, reason="clarify_disabled")

        state = ctx_to_dialog_state(ctx, self.config, risk_level_fn=self.risk_level_fn)
        trace_id = self.trace_id_fn(ctx) if self.trace_id_fn else ctx.session_id

        try:
            result = await self._timed_run(
                self.engine.run_dialog(
                    latest=user_input.content,
                    state=state,
                    other_context=None,
                    trace_id=trace_id,
                ),
                self.timeout_ms,
            )
        except Exception as e:  # noqa: BLE001 - fail-open：任何异常都放行
            logger.warning("ClarifyGuard: 澄清决策失败（fail-open PASS）: %s", e)
            return GuardDecision(GuardAction.PASS, reason="clarify_error",
                                 payload={"error": str(e)})

        decision = self._decision_value(result)
        if decision in _CLARIFY_DECISIONS:
            return self._clarify_decision(result, decision, user_input.content)
        return GuardDecision(
            GuardAction.PASS,
            reason=f"no_clarify:{decision}" if decision else "clarify_no_decision",
            payload={"clarify_decision": decision, "source": self._source(result)},
        )

    # ---- 内部 ----
    def _clarify_decision(self, result: Any, decision: str,
                          utterance: str = "") -> GuardDecision:
        """追问/反问/混合 → 细分 CLARIFY 短路，reason 为针对对话内容的解释。

        action 按决策类型细分（不再是笼统 CLARIFY）：
            追问 → CLARIFY_FOLLOWUP（value="clarify_followup"，缺槽/信息不足）
            反问 → CLARIFY_CONFIRM（value="clarify_confirm"，高风险/指代不明）
            混合 → CLARIFY_MIXED（value="clarify_mixed"，先确认再追问）
        reason = 解释"为什么"：
            - 引擎带解释优先（AgentResult.reason：LLM 的 why / gate 规则理由）
            - 无解释时用结构化证据拼装（missing_slots / ambiguous_items /
              trigger_signals / risk_level，来自引擎 payload）
        """
        payload = getattr(result, "payload", None) or {}
        message = self.message_fn(result) if self.message_fn else None
        if message is None:
            text = str(payload.get("text") or "")
            # 引擎未给出话术时的最终兜底：跟随用户语言（含假名 → 日语）
            message = text or (self._DEFAULT_JA if self._is_japanese(utterance)
                               else self._DEFAULT_ZH)
        return GuardDecision(
            _CLARIFY_ACTION_MAP.get(decision, GuardAction.CLARIFY),
            reason=self._explain_reason(result, decision),
            message=message,
            payload={
                "focus": payload.get("focus"),
                "decision": decision,
                "source": self._source(result),
                "explanation": self._explain_reason(result, decision),
                "clarify": self._result_dict(result),
            },
        )

    @staticmethod
    def _explain_reason(result: Any, decision: str) -> str:
        """构造针对对话内容的解释：引擎 why（result.reason）优先，结构化证据兜底。

        优先级：
        1. result.reason（llm_label 路径 = LLM 分类的 why，如"指代不明且退款不可逆"；
           gate 路径 = 规则命中理由）——直接就是基于对话内容的解释；
        2. 无 reason 时用 payload 结构化信号拼装（trigger_signals / missing_slots /
           ambiguous_items / risk_level）；
        3. 都没有 → 兜底标注引擎来源。
        """
        payload = getattr(result, "payload", None) or {}
        parts: list[str] = []
        why = (getattr(result, "reason", "") or "").strip()
        if why:
            parts.append(why)
        else:
            signals = payload.get("trigger_signals") or []
            missing = payload.get("missing_slots") or []
            ambiguous = payload.get("ambiguous_items") or []
            risk = payload.get("risk_level")
            if missing:
                parts.append("缺失槽位：" + "、".join(str(m) for m in missing))
            if ambiguous:
                surfaces = [
                    (a.get("surface") if isinstance(a, dict) else str(a))
                    for a in ambiguous
                ]
                parts.append("指代不明：" + "、".join(str(s) for s in surfaces))
            if signals:
                parts.append("触发信号：" + "、".join(str(s) for s in signals))
            if risk and str(risk) != "low":
                parts.append(f"风险等级={risk}")
        if not parts:
            src = getattr(result, "source", "") or "未知"
            parts.append(f"引擎判定（source={src}）")
        return f"{decision}：{'；'.join(parts)}"

    @staticmethod
    def _decision_value(result: Any) -> str:
        """从 AgentResult 取决策值（容错：decision 可能是枚举或字符串）。"""
        decision = getattr(result, "decision", None)
        if decision is None:
            return ""
        if hasattr(decision, "value"):
            return str(decision.value)
        return str(decision)

    @staticmethod
    def _source(result: Any) -> str:
        return str(getattr(result, "source", "") or "")

    @staticmethod
    def _result_dict(result: Any) -> dict:
        to_dict = getattr(result, "to_dict", None)
        if callable(to_dict):
            try:
                return to_dict()
            except Exception:  # noqa: BLE001
                pass
        return {"decision": ClarifyGuard._decision_value(result)}

    @staticmethod
    async def _timed_run(coro, timeout_ms: float) -> Any:
        import asyncio

        return await asyncio.wait_for(coro, timeout=timeout_ms / 1000.0)


# ──────────────────────────────────────────────────────────────────────
# 组合 Guard
# ──────────────────────────────────────────────────────────────────────

class ChainedGuard(Guard):
    """顺序组合 Guard：首个非 PASS 决定短路，全部 PASS 才放行。

    嵌入 clarify 时的典型用法（业务 Guard 优先，澄清兜底）:
        guard = ChainedGuard(tsb_guard, clarify_guard)
        # TsbGuard 判定 END/TRANSFER_HUMAN → 短路（安全/业务优先）
        # ClarifyGuard 判定 CLARIFY → 短路（澄清）
        # 都 PASS → 放行主路

    注意：顺序执行（前一个 PASS 才跑下一个）。Guard 层与 Talker 并行启动，
    若业务 Guard 已较重（如 4 路 LLM），链路总延迟需实测；更激进的并行
    合并方案见 docs/clarify_agent_嵌入方案.md §延迟讨论。
    """

    def __init__(self, *guards: Optional[Guard]):
        self.guards = [g for g in guards if g is not None]

    async def decide(self, ctx: SessionContext, user_input: Message) -> GuardDecision:
        for g in self.guards:
            decision = await g.decide(ctx, user_input)
            if decision.action is not GuardAction.PASS:
                return decision
        return GuardDecision(GuardAction.PASS, reason="chain_pass")


class ParallelGuard(Guard):
    """并行组合 Guard：子 Guard 同时运行，按优先级合并决策。

    与 `ChainedGuard`（顺序执行，延迟 = 各 Guard 之和）的区别：所有子 Guard
    **并行启动**，组合延迟 ≈ 最慢的子 Guard 而非之和。典型场景：

        guard = ParallelGuard(tsb_guard, clarify_guard)
        # TsbGuard（4 路 LLM）与 ClarifyGuard（1 路分类）并行 →
        # 整体 Guard 延迟 = max(Tsb, Clarify)，而非两者之和

    **决策合并优先级**（值越小越优先；`priority` 参数可覆盖默认）:
        BLOCK(安全拦截) > TRANSFER_HUMAN(转人工) > END(结束)
        > CLARIFY(澄清) > PASS(放行)

    **行为语义**：
    - fail-open：单个子 Guard 异常/超时 → 该路视为 PASS，不影响其他路；
      全部异常/超时 → PASS 放行（与 kare Guard 哲学一致）
    - 整体超时：`timeout_ms` 到点后未完成的子任务被取消，用已完成的结果合并，
      不阻塞主路（默认 None = 等待全部，依赖各子 Guard 自身的超时兜底）
    - 同优先级多路命中：取先传入的 guard 的决策
    - 合并时保留命中决策的 message/payload，并在 payload 附加 `parallel`
      诊断信息（各子 Guard 的 label → action，供 /debug 审计）与 `parallel_ms`
      （各子 Guard 墙钟耗时 ms，超时路 = 截止到取消时刻，供时延下钻）
    - **只读约束**：子 Guard 必须遵守 kare Guard 协议（不写 ctx）——
      并行下任何子 Guard 修改 ctx 都会与其他路串扰

    用法：
        # 自动 label（类型名）
        guard = ParallelGuard(tsb_guard, clarify_guard)
        # 显式 label + 自定义优先级（[BLOCK=10 ...]，数值越小越优先）
        guard = ParallelGuard(("tsb", tsb_guard), ("clarify", clarify_guard),
                              priority={GuardAction.END: 5, GuardAction.CLARIFY: 40})
        # 整体超时 3s（超时路 fail-open）
        guard = ParallelGuard(tsb_guard, clarify_guard, timeout_ms=3000)
    """

    # 默认合并优先级：值越小越优先（可经 priority 参数整体覆盖）
    DEFAULT_PRIORITY: dict = {
        GuardAction.BLOCK: 10,           # 安全拦截最优先
        GuardAction.TRANSFER_HUMAN: 20,  # 转人工
        GuardAction.END: 30,             # 结束语
        GuardAction.CLARIFY: 40,         # 澄清（通用）
        GuardAction.CLARIFY_FOLLOWUP: 40,  # 澄清-追问
        GuardAction.CLARIFY_CONFIRM: 40,   # 澄清-反问
        GuardAction.CLARIFY_MIXED: 40,     # 澄清-混合
        GuardAction.PASS: 100,           # 放行（占位，永不参与竞争）
    }

    def __init__(
        self,
        *guards: Any,                    # Guard | (label, Guard) | None
        priority: Optional[dict] = None,  # 覆盖 GuardAction → 优先级值
        timeout_ms: Optional[float] = None,  # 整体超时（None=等待全部）
    ):
        self.guards: list[tuple[str, Guard]] = []
        used_labels: set[str] = set()
        for g in guards:
            if g is None:
                continue
            if isinstance(g, tuple) and len(g) == 2 and isinstance(g[0], str):
                label, guard = g
            else:
                label, guard = type(g).__name__, g
            # 自动 label 去重（同类型多实例 → label#1 / label#2）
            if label in used_labels:
                n = 2
                while f"{label}#{n}" in used_labels:
                    n += 1
                label = f"{label}#{n}"
            used_labels.add(label)
            self.guards.append((label, guard))
        self.priority = {**self.DEFAULT_PRIORITY, **(priority or {})}
        self.timeout_s = timeout_ms / 1000.0 if timeout_ms else None

    async def decide(self, ctx: SessionContext, user_input: Message) -> GuardDecision:
        if not self.guards:
            return GuardDecision(GuardAction.PASS, reason="parallel_empty")
        if len(self.guards) == 1:
            return await self.guards[0][1].decide(ctx, user_input)

        # 并行启动所有子 Guard（各自计时：包装协程把墙钟耗时记入 parallel_ms）
        t0 = time.monotonic()
        parallel_ms: dict[str, float] = {}

        async def _timed_decide(label: str, coro):
            s = time.monotonic()
            try:
                return await coro
            finally:
                parallel_ms[label] = round((time.monotonic() - s) * 1000, 1)

        tasks = [asyncio.create_task(_timed_decide(label, g.decide(ctx, user_input)))
                 for label, g in self.guards]
        done, pending = await asyncio.wait(
            tasks, timeout=self.timeout_s, return_when=asyncio.ALL_COMPLETED)

        # 整体超时：取消未完成子任务（fail-open 语义，不阻塞主路）
        for t in pending:
            t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        for (label, _g), t in zip(self.guards, tasks):
            if label not in parallel_ms:      # 被取消的包装协程没走到 finally
                parallel_ms[label] = round((time.monotonic() - t0) * 1000, 1)

        # 收集结果：异常/超时 → 该路视为 PASS（fail-open）
        results: list[tuple[str, Optional[GuardDecision]]] = []
        for (label, _g), t in zip(self.guards, tasks):
            if t not in done:
                results.append((label, None))     # 超时
                continue
            try:
                results.append((label, t.result()))
            except Exception as e:  # noqa: BLE001 - 单路异常 fail-open
                logger.warning("ParallelGuard: %s 异常（fail-open）: %s", label, e)
                results.append((label, None))

        # 按优先级合并：选非 PASS 中优先级最高的决策
        sources = {label: (d.action.value if d else "fail") for label, d in results}
        best: Optional[tuple[str, GuardDecision]] = None
        best_prio = float("inf")
        for label, d in results:
            if d is None or d.action is GuardAction.PASS:
                continue
            prio = self.priority.get(d.action, 50)
            if prio < best_prio:
                best, best_prio = (label, d), prio

        if best is None:
            return GuardDecision(GuardAction.PASS, reason="parallel_pass",
                                 payload={"parallel": sources, "parallel_ms": parallel_ms})

        # 保留命中决策内容，附加并行诊断
        label, decision = best
        if isinstance(decision.payload, dict):
            decision.payload = {**decision.payload,
                                "parallel": sources, "winner": label,
                                "parallel_ms": parallel_ms}
        return decision


# ──────────────────────────────────────────────────────────────────────
# 工厂
# ──────────────────────────────────────────────────────────────────────

def create_clarify_guard(
    config: Optional[dict] = None,
    *,
    llm: Optional[Any] = None,
    agent_kwargs: Optional[dict] = None,
    **guard_kwargs: Any,
) -> "ClarifyGuard":
    """配置驱动的 ClarifyGuard 工厂（可选依赖，懒加载 clarify_agent）。

    Args:
        config: 业务配置（透传 ctx_to_dialog_state；也支持：
            - config["llm"]: LLM 配置 dict（model/base_url/api_key/timeout），
              构造 OpenAIClient（未同时传 llm 时用）
            - config["agent"]: UnifiedClarifyAgent 构造参数 dict
              （semantic_mode/llm_label_policy/staged_gate/...）
            - config["enabled"]: False → 返回全 PASS 的降级 Guard）
        llm: 直接传入 clarify_agent 的 LLMClient（MockLLMClient/OpenAIClient/
            自定义）；None 且无 config.llm → 纯规则模式（llm=None）。
        agent_kwargs: UnifiedClarifyAgent 构造参数（覆盖 config["agent"]）。
        **guard_kwargs: ClarifyGuard 其余构造参数（timeout_ms/risk_level_fn/...）。

    Returns:
        ClarifyGuard 实例。clarify_agent 不可导入时降级为全 PASS 的 Guard
        （enabled=False 语义），并记 warning——主链路不受影响。

    用法:
        guard = create_clarify_guard(config={"llm": {...}, "agent": {...}})
        # 或
        from kare.template.clarify_agent import MockLLMClient
        guard = create_clarify_guard(llm=MockLLMClient({...}), agent_kwargs={"llm_label_policy": "trace"})
    """
    cfg = config or {}

    # 显式关闭 / 配置缺失 → 降级 Guard
    if cfg.get("enabled") is False and llm is None:
        logger.info("ClarifyGuard: clarify 未启用（enabled=False），降级为 PASS Guard")
        return ClarifyGuard(None, config=cfg, **guard_kwargs)

    try:
        # 引擎已随仓库 vendored（kare.template.clarify_agent）；外部 clarify_agent 兜底
        from kare.template.clarify_agent import UnifiedClarifyAgent
    except ImportError as e:  # pragma: no cover - 依赖缺失路径
        try:
            from clarify_agent import UnifiedClarifyAgent
        except ImportError:
            logger.warning("ClarifyGuard: 无法导入 clarify_agent（%s），降级为 PASS Guard", e)
            return ClarifyGuard(None, config=cfg, **guard_kwargs)

    # 解析 LLM：显式 llm 参数优先 → config.llm → 纯规则（None）
    resolved_llm = llm
    if resolved_llm is None and isinstance(cfg.get("llm"), dict):
        try:
            try:
                from kare.template.clarify_agent import OpenAIClient
            except ImportError:  # pragma: no cover - 外部兜底
                from clarify_agent import OpenAIClient

            llm_cfg = cfg["llm"]
            resolved_llm = OpenAIClient(
                model=str(llm_cfg.get("model") or ""),
                base_url=str(llm_cfg.get("base_url") or ""),
                api_key=str(llm_cfg.get("api_key") or "EMPTY"),
                timeout=float(llm_cfg.get("timeout", 30.0)),
                max_retries=int(llm_cfg.get("max_retries", 2)),
            )
        except Exception as e:  # noqa: BLE001 - LLM 构造失败退纯规则
            logger.warning("ClarifyGuard: LLM 构造失败（%s），退纯规则模式", e)
            resolved_llm = None

    # 装配 UnifiedClarifyAgent
    agent_params = dict(cfg.get("agent") or {})
    if agent_kwargs:
        agent_params.update(agent_kwargs)
    engine = UnifiedClarifyAgent(resolved_llm, **agent_params)

    return ClarifyGuard(engine, config=cfg, **guard_kwargs)