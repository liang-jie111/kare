"""统一流水线 UnifiedClarifyAgent：core 确定性框架 × detection LLM 识别器。

设计目标——把两个项目的长处拼成一条"快慢分离、失败可降级"的完整链路。
注入 detection LLM 后默认走**分段式流水线**（staged gating）：

    Phase A  快速特征采集       core 6 路确定性采集器（零 LLM，毫秒级），
                                coref 通道桥接 detection 的 candidate_entities
    Phase B  代码规则门控       PRE 自定义预检 → D01/D02 → DG1 高风险关键词
                                → C01/C02/C05 → F01，命中即返回——
                                整条流水线 0 次 LLM 调用
    Phase C  LLM 语义检查       DetectionEngine 唯一一次分类调用（LRU 缓存），
                                结果映射为 7 项语义布尔标记（默认只进 trace 观测）
    Phase D  语义门控（可选）    semantic_gate=True 时 C03/C04/F02–F06 才可
                                改写决策；默认关闭——LLM 主导
    Phase E  决策               【默认】adopt：高置信(≥0.65) LLM label 守卫
                                修正后直通 → 灰区仲裁（命中 Phase C 分类缓存，
                                零新增调用） → 双通道评分阈值决策
    Phase F  执行               core 模板执行器 + detection 回复增强

关键性质：
- **快路径真零 LLM**：代码规则能判的请求（含高风险 DG1）在 Phase B 返回，
  语义 LLM 根本不会执行；
- **每请求至多 1 次分类调用**：语义检查与灰区仲裁共享 DetectionEngine 缓存；
- **LLM 主导，规则做安全网**：默认 policy=adopt——高置信 LLM 标签经守卫修正
  后直接成为决策（source=llm_label）；Phase B 代码门控（安全底线）永远优先；
  规则改写 LLM 需显式 semantic_gate=True，分歧记入 ``trace["llm_conflict"]``；
- **失败可降级**：语义超时→标记全 False；仲裁超时→回退阈值；全程无感。

不注入 LLM、``semantic_mode="off"``、传入自定义 gate 或 ``staged_gate=False``
时，自动回退 core 原始单段流水线（行为与 v0.2.0 一致）。

运行入口（异步方法均有 *_sync 同步封装，事件循环内调用亦安全）：
- ``run(ctx: InputContext)``          —— core 风格（返回 AgentResult）
- ``run_dialog(latest, state, ...)``  —— detection 风格（latest + DialogState/dict）
- ``run_detection(latest, state)``    —— 纯 detection 三段流水线（返回 ClarifyDecision）
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import time
from copy import deepcopy
from dataclasses import replace as _dc_replace
from typing import Any, Optional

from ..core.agent import ClarifyAgent as CoreClarifyAgent
from ..core.collectors import (
    CorefCollector,
    SemanticCheckCollector,
    default_collectors,
    gather_features,
)
from ..core.scorer import DualChannelScorer, extract_signals, is_gray
from ..core.semantic import DEFAULT_SEMANTIC
from ..core.types import AgentResult, Decision, DecisionType, InputContext, Turn
from ..detection.agent import ClarifyAgent as DetectionClarifyAgent
from ..detection.labels import ClarifyDecision, ClarifyLabel, DialogState
from ..detection.llm_client import LLMClient, MockLLMClient
from .adapters import (
    DetectionArbiter,
    DetectionEngine,
    bridged_coref_fn,
    classification_to_semantic,
    detection_semantic_llm,
    raw_semantic_llm,
    unified_executors,
)
from .bridge import (
    clarify_decision_to_core,
    context_to_dialog_state,
    dialog_state_to_context,
    label_to_decision,
    result_to_clarify_decision,
)
from .input_utils import dialog_state_from_dict
from .rules import UnifiedHardGate, unified_gate_rules

_VALID_LABEL_POLICIES = ("off", "trace", "adopt")


def build_default_collectors(
    semantic_llm=None,
    semantic_timeout_ms: int = 2500,
    coref_fn=None,
):
    """core default_collectors + 指代桥接（state.candidate_entities → coref）。"""
    cols = default_collectors(
        semantic_llm=semantic_llm,
        semantic_timeout_ms=semantic_timeout_ms,
    )
    fn = coref_fn or bridged_coref_fn
    for i, c in enumerate(cols):
        if isinstance(c, CorefCollector):
            cols[i] = CorefCollector(fn=fn)
            break
    return cols


def _run_coro_sync(coro):
    """同步封装基座：无事件循环时直接 asyncio.run；已处于事件循环内
    （FastAPI/Jupyter/宿主自有 loop）时改在独立线程中开新循环执行——
    两种环境都不会抛 RuntimeError。"""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _normalize_history(ctx: InputContext) -> InputContext:
    """容错：history 允许混入原始 dict（{"role","text"|"content","ts"}），
    JSON 宿主可直传接口数据，无需手工构造 Turn。"""
    if not ctx.history or not any(isinstance(h, dict) for h in ctx.history):
        return ctx
    turns = []
    for h in ctx.history:
        if isinstance(h, dict):
            try:
                ts = float(h.get("ts") or 0.0)
            except (TypeError, ValueError):
                ts = 0.0
            turns.append(Turn(
                role=str(h.get("role") or "user"),
                text=str(h.get("text") or h.get("content") or ""),
                ts=ts,
            ))
        else:
            turns.append(h)
    return _dc_replace(ctx, history=turns)


class UnifiedClarifyAgent:
    """融合统一体：一个对象同时提供 core / detection / 统一三种能力。

    Args:
        llm: detection 的 LLMClient（MockLLMClient / OpenAIClient / 自定义）。
             为 None 时灰区仲裁关闭，语义检查走 detection Mock 兜底。
        semantic_mode: 语义检查适配方式
             - "detection"（默认）：用 detection 分类器输出映射 7 项语义标记
             - "raw"：把 core 语义 prompt 直接交给 LLM，要求输出布尔 JSON
             - "off"：关闭 LLM 语义检查（全 False，纯规则）
        staged_gate: 分段式门控（默认 True）。代码规则先行、语义 LLM 后置，
             门控快路径零 LLM 调用。仅在 semantic_mode="detection" 且使用
             默认门控时生效，否则自动回退 core 单段流水线。
        llm_label_policy: 高置信 LLM 分类标签的处置策略
             - "trace"（默认）：与最终决策不一致时记录 trace["llm_conflict"]
             - "adopt"：置信度 ≥ llm_label_threshold 的非 NONE 标签经守卫
               修正后直接成为决策（source="llm_label"，跳过评分裁决）
             - "off"：忽略（LLM 仅贡献语义标记）
        llm_label_threshold: adopt/conflict 判定用的 LLM 置信度阈值（默认 0.85）。
        llm_reply: 追问/反问路径是否额外调用 LLM 生成自然回复（默认 False，
             保持快路径零 LLM 开销；灰区仲裁产出的回复不受此开关影响）。
        arbiter_timeout_ms / semantic_timeout_ms / reply_timeout_ms: 各 LLM 环节超时，
             超时即降级到确定性路径。
        enable_gray_arbitration: 是否启用灰区 LLM 仲裁。
        collectors/gate/scorer/executors: 允许整体替换 core 组件（高级定制；
             传入自定义 gate 时分段门控自动关闭）。
    """

    def __init__(
        self,
        llm: Optional[LLMClient] = None,
        *,
        semantic_mode: str = "detection",
        llm_reply: bool = False,
        semantic_timeout_ms: int = 3000,
        arbiter_timeout_ms: int = 8000,
        reply_timeout_ms: int = 5000,
        collectors=None,
        gate=None,
        scorer=None,
        executors=None,
        enable_gray_arbitration: bool = True,
        per_collector_timeout: float = 0.8,
        staged_gate: bool = True,
        semantic_gate: bool = False,
        llm_label_policy: str = "adopt",
        llm_label_threshold: float = 0.65,
    ):
        if llm_label_policy not in _VALID_LABEL_POLICIES:
            raise ValueError(
                f"llm_label_policy 必须是 {_VALID_LABEL_POLICIES} 之一，"
                f"实际: {llm_label_policy!r}"
            )
        self.llm = llm
        self.llm_label_policy = llm_label_policy
        self.llm_label_threshold = float(llm_label_threshold)
        # 语义门控（Phase D）开关：默认关闭——LLM 主导，语义标记仅入 trace 观测
        self.semantic_gate = bool(semantic_gate)
        self._semantic_timeout_s = semantic_timeout_ms / 1000.0

        # -- detection 共享引擎：分类 LRU 缓存 + 守卫 + 回复生成 --
        self.engine: Optional[DetectionEngine] = (
            DetectionEngine(llm) if llm is not None else None
        )

        # -- 语义检查适配（非分段路径经采集器使用；分段路径直接走 engine） --
        semantic_llm = None
        if llm is not None and semantic_mode == "detection":
            semantic_llm = detection_semantic_llm(llm)
        elif llm is not None and semantic_mode == "raw":
            semantic_llm = raw_semantic_llm(llm)

        # -- 分段式门控可用条件 --
        self._staged = bool(
            staged_gate
            and self.engine is not None
            and semantic_mode == "detection"
            and gate is None
        )

        # 非分段路径下语义 LLM 在采集器层执行：采集层超时必须 >= 技能超时，
        # 否则 gather_features 会在技能优雅降级前先抛 collector timeout。
        if semantic_llm is not None and not self._staged:
            per_collector_timeout = max(
                per_collector_timeout, semantic_timeout_ms / 1000.0 + 0.5
            )

        # -- 灰区仲裁：与语义检查共享 engine（命中分类缓存，零新增调用） --
        arbiter = None
        if llm is not None and enable_gray_arbitration:
            arbiter = DetectionArbiter(engine=self.engine, timeout_ms=arbiter_timeout_ms)

        # -- 执行器：core 模板 + detection 回复增强 --
        if executors is None:
            executors = unified_executors(
                llm if (llm is not None and llm_reply) else None,
                llm_reply=llm_reply,
                reply_timeout_ms=reply_timeout_ms,
            )

        if collectors is None:
            collectors = build_default_collectors(
                semantic_llm=semantic_llm,
                semantic_timeout_ms=semantic_timeout_ms,
            )

        # -- 组装 core 引擎（融合规则门控；非分段路径直接使用它） --
        self.core = CoreClarifyAgent(
            collectors=collectors,
            gate=gate or UnifiedHardGate(unified_gate_rules()),
            scorer=scorer or DualChannelScorer(),
            arbiter=arbiter,
            executors=executors,
            per_collector_timeout=per_collector_timeout,
            enable_gray_arbitration=enable_gray_arbitration and arbiter is not None,
        )

        # -- 分段组件：代码规则门控（Phase B）+ 快速采集器清单（Phase A） --
        self._code_gate: Optional[UnifiedHardGate] = None
        self._fast_collectors = collectors
        if self._staged:
            rules = unified_gate_rules()
            self._code_gate = UnifiedHardGate(
                [r for r in rules if not r.needs_semantic]
            )
            self._fast_collectors = [
                c for c in collectors if not isinstance(c, SemanticCheckCollector)
            ]

        # -- detection 原生引擎（供 run_detection / 对比评测） --
        self.detection = (
            DetectionClarifyAgent(llm) if llm is not None
            else DetectionClarifyAgent(MockLLMClient())
        )

    # =========================================================
    #  入口 1：core 风格（异步，InputContext → AgentResult）
    # =========================================================

    async def run(self, ctx: InputContext) -> AgentResult:
        ctx = _normalize_history(ctx)
        if self._staged:
            return await self._run_staged(ctx)
        return await self.core.run(ctx)

    def run_sync(self, ctx: InputContext) -> AgentResult:
        """run 的同步封装（事件循环内调用亦安全，见 _run_coro_sync）。"""
        return _run_coro_sync(self.run(ctx))

    async def _run_staged(self, ctx: InputContext) -> AgentResult:
        """分段式流水线（见模块 docstring 的 Phase A–F）。"""
        core = self.core
        t0 = time.perf_counter()
        trace: dict[str, Any] = {"trace_id": ctx.trace_id, "staged": True}

        # ---- Phase A: 快速确定性特征（零 LLM） ----
        packet = await gather_features(
            ctx, self._fast_collectors, core.per_collector_timeout
        )
        trace["feature_errors"] = packet.errors      # 同一 list 引用，Phase C 追加可见
        trace["feature_latency_ms"] = {
            k: round(v, 2) for k, v in packet.latency_ms.items()
        }

        # ---- Phase B: 代码规则门控（零 LLM，命中即返回） ----
        gate = self._code_gate.evaluate(ctx, packet)
        trace["gate"] = {
            "hit": gate.hit, "rule": gate.rule_id,
            "kind": gate.kind, "reason": gate.reason,
        }
        if gate.hit:
            decision = Decision(
                type=gate.decision, source="gate",
                reason=gate.reason, confidence=1.0,
            )
            return await core._finalize(ctx, packet, decision, 0.0, 0.0, trace, t0)

        # ---- Phase C: LLM 语义检查（本请求唯一分类调用，写入缓存） ----
        cd: Optional[ClarifyDecision] = None
        state = context_to_dialog_state(ctx, packet)
        t1 = time.perf_counter()
        try:
            cd = await asyncio.wait_for(
                asyncio.to_thread(self.engine.classify_cached, ctx.utterance, state),
                timeout=self._semantic_timeout_s,
            )
            packet.semantic = classification_to_semantic(cd)
        except asyncio.TimeoutError:
            packet.semantic = dict(DEFAULT_SEMANTIC)
            packet.errors.append("semantic:timeout")
        except Exception as e:                       # noqa: BLE001
            packet.semantic = dict(DEFAULT_SEMANTIC)
            packet.errors.append(f"semantic:{type(e).__name__}")
        packet.latency_ms["semantic"] = (time.perf_counter() - t1) * 1000
        trace["feature_latency_ms"] = {
            k: round(v, 2) for k, v in packet.latency_ms.items()
        }
        trace["semantic"] = packet.semantic

        # ---- Phase D: 语义门控（可选，默认关闭——LLM 主导） ----
        # 语义标记（trace["semantic"]）始终写入供观测；semantic_gate=True 时
        # C03/C04/F02–F06 才获得决策改写权（分歧由 llm_conflict 留痕）。
        if self.semantic_gate:
            gate = core.gate.evaluate(ctx, packet)
            trace["gate"] = {
                "hit": gate.hit, "rule": gate.rule_id,
                "kind": gate.kind, "reason": gate.reason,
            }
            if gate.hit:
                decision = Decision(
                    type=gate.decision, source="gate",
                    reason=gate.reason, confidence=1.0,
                )
                self._annotate_conflict(trace, cd, decision.type)
                return await core._finalize(ctx, packet, decision, 0.0, 0.0, trace, t0)

        # ---- Phase E: 评分 → label 直通 / 灰区仲裁 / 阈值 ----
        signals = extract_signals(ctx, packet)
        sf, sc = core.scorer.score(signals)
        trace["signals"] = {k: round(v, 4) for k, v in signals.items()}
        trace["scores"] = {"s_followup": round(sf, 4), "s_confirm": round(sc, 4)}

        decision: Optional[Decision] = None
        cd_annotate = cd     # 冲突留痕用的参照标签（adopt 路径取守卫修正后版本）
        if (
            self.llm_label_policy == "adopt"
            and cd is not None
            and float(cd.confidence or 0.0) >= self.llm_label_threshold
        ):
            # 高置信 LLM label 直通：守卫修正后直接采纳，跳过评分裁决。
            # 含 no_clarify(NONE)——"不澄清"同样是 LLM 的合法判断；
            # 安全底线由 Phase B 代码门控在 adopt 之前兜住。
            cd2 = self.engine.guard.apply(deepcopy(cd), ctx.utterance, state)
            cd_annotate = cd2
            decision = clarify_decision_to_core(cd2, source="llm_label")
            decision.payload["engine"] = "detection"
            trace["route"] = "llm_label"
        elif (
            core.enable_gray_arbitration
            and core.arbiter is not None
            and is_gray(sf, sc, core.scorer.cfg)
        ):
            trace["route"] = "gray"
            decision = await core.arbiter.arbitrate(ctx, packet, sf, sc)
            if decision is None:
                trace["gray_fallback"] = True
                decision = core._threshold_decision(
                    sf, sc, prefix="threshold_fallback"
                )
        else:
            trace["route"] = "threshold"
        if decision is None:
            decision = core._threshold_decision(sf, sc)

        self._annotate_conflict(trace, cd_annotate, decision.type)
        return await core._finalize(ctx, packet, decision, sf, sc, trace, t0)

    def _annotate_conflict(
        self,
        trace: dict,
        cd: Optional[ClarifyDecision],
        final_type: DecisionType,
    ) -> None:
        """高置信 LLM 标签与最终决策不一致 → trace["llm_conflict"] 留痕。

        只观测不干预（干预是 adopt 策略的职责）。规则层与 LLM 的分歧面
        由此可审计——这是"LLM 当特征提取器"架构的主要盲区补偿。
        """
        if cd is None or self.llm_label_policy == "off":
            return
        try:
            conf = float(cd.confidence or 0.0)
        except (TypeError, ValueError):
            return
        if conf < self.llm_label_threshold:
            return
        llm_type = label_to_decision(cd.label)
        if llm_type != final_type:
            trace["llm_conflict"] = {
                "llm_label": cd.label.value,
                "llm_confidence": round(conf, 3),
                "final_decision": final_type.value,
            }

    # =========================================================
    #  入口 2：detection 风格（latest + DialogState/dict）
    # =========================================================

    async def run_dialog(
        self,
        latest: str,
        state: Optional[DialogState | dict] = None,
        other_context: Optional[dict] = None,
        trace_id: str = "",
    ) -> AgentResult:
        """detection 风格输入走统一流水线，返回 core AgentResult（含 trace）。"""
        ds = self._coerce_state(state)
        ctx = dialog_state_to_context(latest, ds, other_context, trace_id)
        return await self.run(ctx)

    def run_dialog_sync(
        self,
        latest: str,
        state: Optional[DialogState | dict] = None,
        other_context: Optional[dict] = None,
        trace_id: str = "",
    ) -> AgentResult:
        """run_dialog 的同步封装（事件循环内调用亦安全，见 _run_coro_sync）。"""
        return _run_coro_sync(self.run_dialog(latest, state, other_context, trace_id))

    async def run_dialog_clarify(
        self,
        latest: str,
        state: Optional[DialogState | dict] = None,
        other_context: Optional[dict] = None,
        trace_id: str = "",
    ) -> ClarifyDecision:
        """统一流水线，但返回 detection 风格的 ClarifyDecision（契约兼容）。"""
        result = await self.run_dialog(latest, state, other_context, trace_id)
        return result_to_clarify_decision(result)

    # =========================================================
    #  入口 3：纯 detection 三段流水线
    # =========================================================

    async def run_detection(
        self, latest: str, state: Optional[DialogState | dict] = None
    ) -> ClarifyDecision:
        """只跑 detection 的 pre_check → classify → guard → responder。"""
        ds = self._coerce_state(state)
        return await asyncio.to_thread(self.detection.run, latest, ds)

    def run_detection_sync(
        self, latest: str, state: Optional[DialogState | dict] = None
    ) -> ClarifyDecision:
        return self.detection.run(latest, self._coerce_state(state))

    # =========================================================
    #  多轮对话
    # =========================================================

    async def process_conversation(
        self,
        turns: list[dict],
        initial_state: Optional[DialogState | dict] = None,
        use_unified: bool = True,
    ) -> list[Any]:
        """逐句处理多轮对话。

        - use_unified=True：每个 user turn 走统一流水线，返回 AgentResult 列表
        - use_unified=False：走纯 detection，返回 ClarifyDecision 列表
        自动维护 history / confirmed / risk_level 状态。
        """
        from ..detection.state_tracker import CONFIRM_WORDS

        state = self._coerce_state(initial_state)
        # deepcopy 语义：避免污染调用方传入的 state
        state = dialog_state_from_dict(_state_to_dict(state))

        out: list[Any] = []
        for turn in turns:
            role = turn.get("role", "")
            content = turn.get("content", "")
            if role == "user":
                if use_unified:
                    result = await self.run_dialog(content, state)
                    out.append(result)
                    risk = (result.payload or {}).get("risk_level")
                    if risk:
                        state.risk_level = risk
                else:
                    cd = await self.run_detection(content, state)
                    out.append(cd)
                    if cd.risk_level:
                        state.risk_level = cd.risk_level

                state.history.append({"role": "user", "content": content})
                if any(w in content for w in CONFIRM_WORDS):
                    state.confirmed = True
            elif role == "agent":
                state.history.append({"role": "agent", "content": content})
                state.last_agent_question = content
        return out

    def process_conversation_sync(
        self,
        turns: list[dict],
        initial_state: Optional[DialogState | dict] = None,
        use_unified: bool = True,
    ) -> list[Any]:
        return _run_coro_sync(
            self.process_conversation(turns, initial_state, use_unified)
        )

    # =========================================================
    #  内部工具
    # =========================================================

    @staticmethod
    def _coerce_state(state: Optional[DialogState | dict]) -> DialogState:
        if state is None:
            return DialogState()
        if isinstance(state, DialogState):
            return state
        if isinstance(state, dict):
            return dialog_state_from_dict(state)
        raise TypeError(f"state 必须是 DialogState 或 dict，实际: {type(state).__name__}")


def _state_to_dict(state: DialogState) -> dict:
    return {
        "intent": state.intent,
        "slots": state.slots,
        "required_slots": list(state.required_slots or []),
        "candidate_entities": state.candidate_entities,
        "system_facts": state.system_facts,
        "confirmed": state.confirmed,
        "risk_level": state.risk_level,
        "last_agent_question": state.last_agent_question,
        "history": state.history,
        "rule_config": state.rule_config,
    }