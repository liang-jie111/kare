"""适配器：把 detection 的 LLM 能力接入 core 框架的各个注入点。

core 框架预留了三类插槽，本模块用 detection 的实现来填充：

┌─────────────────────┬──────────────────────────────────────────────┐
│ core 插槽            │ detection 适配                                │
├─────────────────────┼──────────────────────────────────────────────┤
│ semantic_llm        │ detection_semantic_llm：用 ClarifyClassifier  │
│ （7 项语义标记）      │ 的结构化输出映射出 7 项语义布尔标记            │
│ arbiter（灰区仲裁）   │ DetectionArbiter：分类 → RuleGuard → 回复生成 │
│ executors（回复输出） │ LLMReplyExecutor：ReplyGenerator 自然语言增强 │
└─────────────────────┴──────────────────────────────────────────────┘

所有适配都遵循 core 的降级哲学：LLM 超时/异常/输出无效 → 回退确定性路径，
用户侧无感知。detection 的同步 LLM 调用统一经 asyncio.to_thread 执行，
不阻塞事件循环。
"""
from __future__ import annotations

import asyncio
import json
import threading
from collections import OrderedDict
from copy import deepcopy
from typing import Any, Awaitable, Callable, Optional

from ..core.executors import (
    BaseExecutor,
    ConfirmExecutor,
    DirectExecutor,
    FollowupExecutor,
    MixedExecutor,
)
from ..core.lang import is_japanese
from ..core.semantic import DEFAULT_SEMANTIC
from ..core.types import Decision, DecisionType, FeaturePacket, InputContext
from ..detection.classifier import ClarifyClassifier
from ..detection.labels import ClarifyDecision, DialogState
from ..detection.llm_client import LLMClient
from ..detection.prompts import FEW_SHOT, LATEST_UTT_MARKER, SYSTEM_PROMPT
from ..detection.responder import ReplyGenerator
from ..detection.rule_guard import RuleGuard
from ..detection.utils import parse_json_output
from .bridge import (
    clarify_decision_to_core,
    context_to_dialog_state,
    decision_to_label,
)

# ------------------------------------------------------------
# 1) 语义检查适配：detection 分类器 → core 7 项语义标记
# ------------------------------------------------------------

# 指代类表面词（用于判断 ambiguous_items 是否为指代问题）
_PRONOUN_SURFACES = ("那个", "这个", "它", "他", "她", "刚才", "刚刚", "之前", "上次")


def classification_to_semantic(raw) -> dict:
    """把 detection 分类输出映射为 core SemanticCheckSkill 的 7 项布尔标记。

    ``raw`` 接受分类 JSON dict，或 ``ClarifyDecision`` 对象（分段流水线
    Phase C 直接传入，省一次序列化往返）。

    **只消费结构化字段**（label / missing_slots / ambiguous_items /
    suspicious_premises），不再对自由文本（why / trigger_signals）做关键词
    grep——自由文本匹配对 LLM 措辞风格敏感，曾产生"推广意图明确"误触发
    "意图不完整"这类假阳性。

    映射规则：
    - pronoun_unresolved      ← ambiguous_items 含 type="指代" / surface 为指代词
    - polysemy_ambiguity      ← ambiguous_items 含 type="多义"
    - vague_time_quantity     ← missing_slots 槽位名含 时间/日期/数量/金额/范围/时长
    - premise_conflict        ← suspicious_premises 非空
    - contradiction           ← suspicious_premises 条目含"矛盾"
    - intent_incomplete       ← label=clarify_followup 且无缺槽无歧义（泛化兜底）
    - open_goal_no_constraint ← detection 输出无对应结构化字段，恒为 False
                                （F04 仅在 raw 语义模式下可达）

    注意：分段流水线中语义规则（Phase D）**默认不评估**（semantic_gate=
    False）——这些标记只进 trace 供观测，LLM 的完整 label 经 llm_label_policy=
    "adopt"（默认）直通决策。semantic_gate=True 时恢复规则改写权（配合
    trace["llm_conflict"] 审计分歧）。
    """
    if isinstance(raw, ClarifyDecision):
        raw = raw.to_dict()
    out = dict(DEFAULT_SEMANTIC)
    if not isinstance(raw, dict):
        return out

    label = str(raw.get("label") or "")
    missing = [str(s) for s in (raw.get("missing_slots") or [])]
    premises = list(raw.get("suspicious_premises") or [])
    amb = raw.get("ambiguous_items") or []

    for item in amb:
        if not isinstance(item, dict):
            continue
        itype = str(item.get("type") or "")
        surface = str(item.get("surface") or "")
        if "指代" in itype or any(p in surface for p in _PRONOUN_SURFACES):
            out["pronoun_unresolved"] = True
        if "多义" in itype:
            out["polysemy_ambiguity"] = True

    if any(
        any(k in slot for k in ("时间", "日期", "数量", "金额", "范围", "时长"))
        for slot in missing
    ):
        out["vague_time_quantity"] = True
    if premises:
        out["premise_conflict"] = True
        if any("矛盾" in str(p) for p in premises):
            out["contradiction"] = True
    if label == "clarify_followup" and not missing and not amb:
        out["intent_incomplete"] = True

    out["reason"] = str(raw.get("why") or "")
    return out


def detection_semantic_llm(
    llm: LLMClient,
) -> Callable[[dict], Awaitable[Any]]:
    """把 detection LLMClient 适配成 core 的 semantic_llm 注入点。

    输入：core SemanticCheckSkill.build_prompt() 的 dict
          {"system", "utterance", "history_tail", "state"}
    输出：7 项语义布尔标记 dict（异常时返回全 False 默认值）。

    内部复用 detection 的分类 Prompt（SYSTEM_PROMPT + FEW_SHOT +
    【用户最新话语】标记），因此 MockLLMClient 的关键字匹配同样生效。
    """

    async def _call(prompt: dict) -> Any:
        try:
            utterance = str(prompt.get("utterance") or "")
            history_tail = prompt.get("history_tail") or []
            state = prompt.get("state") or {}

            history_text = (
                "\n".join(f"・{h}" for h in history_tail[-10:]) or "（无）"
            )
            text = (
                f"{SYSTEM_PROMPT}\n\n"
                f"{FEW_SHOT}\n\n"
                f"【对话历史】\n{history_text}\n\n"
                f"【对话状态】\n{json.dumps(state, ensure_ascii=False)}\n\n"
                f"{LATEST_UTT_MARKER}\n{utterance}\n\n"
                f"请只输出 JSON，不要输出其他文字。"
            )
            raw = await asyncio.to_thread(llm.chat, text, 0.0)
            data = parse_json_output(raw)
            return classification_to_semantic(data)
        except Exception:                        # noqa: BLE001
            return dict(DEFAULT_SEMANTIC)

    return _call


def raw_semantic_llm(llm: LLMClient) -> Callable[[dict], Awaitable[str]]:
    """直通适配：把 core 的语义检查 prompt dict 序列化后交给 LLM。

    要求 LLM 按 core prompts.SEMANTIC_CHECK_SYSTEM 的 schema 输出
    7 项布尔 JSON（真实 LLM 可用；MockLLMClient 会因 schema 不匹配
    而等效于全 False —— 安全降级）。
    """

    async def _call(prompt: dict) -> str:
        text = (
            f"{prompt.get('system', '')}\n\n"
            f"【对话历史】\n" + "\n".join(f"・{h}" for h in (prompt.get("history_tail") or [])) + "\n\n"
            f"【对话状态】\n{json.dumps(prompt.get('state') or {}, ensure_ascii=False)}\n\n"
            f"{LATEST_UTT_MARKER}\n{prompt.get('utterance', '')}\n\n"
            f"请只输出 JSON，不要输出其他文字。"
        )
        return await asyncio.to_thread(llm.chat, text, 0.0)

    return _call


# ------------------------------------------------------------
# 2) 灰区仲裁适配：detection 完整流水线作为 core 的 arbiter
# ------------------------------------------------------------

class DetectionEngine:
    """各环节共享的 detection 流水线：分类缓存 + 规则守卫 + 回复生成。

    解决"重复分类"问题：分段流水线中 Phase C（语义检查）与 Phase E
    （灰区仲裁）面对的是同一句话、同一份状态——共享一个 engine 后，
    分类结果按 ``(utterance, state prompt dict)`` 做 LRU 缓存，同一请求
    **至多 1 次分类 LLM 调用**（灰区仲裁直接命中缓存，实测省约 0.5~1.5s）。

    - 缓存有界（默认 128 条）+ 线程锁，单进程并发安全；跨请求命中要求
      话语与完整状态 prompt dict 一致（temperature=0 下分类是确定性的，
      复用语义有效）。
    - ``classify_cached`` 每次返回深拷贝，防止 ``RuleGuard.apply`` 的
      原地修改污染缓存。
    - ``full()`` 与 detection 原生 ClarifyAgent.run 同构：pre_check →
      classify(缓存) → apply → 补回复。统一流水线中门控层已覆盖
      pre_check 语义（PRE/DG1），此处重复执行是幂等无害的。
    """

    def __init__(self, llm: LLMClient, cache_size: int = 128,
                 classifier: Optional[ClarifyClassifier] = None,
                 guard: Optional[RuleGuard] = None,
                 responder: Optional[ReplyGenerator] = None):
        self.llm = llm
        self.classifier = classifier or ClarifyClassifier(llm)
        self.guard = guard or RuleGuard()
        self.responder = responder or ReplyGenerator(llm)
        self._cache: "OrderedDict[str, ClarifyDecision]" = OrderedDict()
        self._cache_size = max(1, int(cache_size))
        self._lock = threading.Lock()

    @staticmethod
    def cache_key(latest: str, state: DialogState) -> str:
        return latest + "\x1f" + json.dumps(
            state.to_prompt_dict(), ensure_ascii=False, sort_keys=True, default=str
        )

    def classify_cached(self, latest: str, state: DialogState) -> ClarifyDecision:
        """带 LRU 缓存的 LLM 分类（同步方法，供线程池调用）。"""
        key = self.cache_key(latest, state)
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                return deepcopy(hit)
        cd = self.classifier.classify(latest, state)   # 真正的 LLM 调用在锁外
        with self._lock:
            self._cache[key] = deepcopy(cd)
            self._cache.move_to_end(key)
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return cd

    def peek(self, latest: str, state: DialogState) -> Optional[ClarifyDecision]:
        """只读获取缓存中已有的分类结果（不触发 LLM 调用）。"""
        with self._lock:
            hit = self._cache.get(self.cache_key(latest, state))
            return deepcopy(hit) if hit is not None else None

    def full(self, latest: str, state: DialogState) -> ClarifyDecision:
        """detection 完整流水线（分类走缓存）：pre_check → classify → apply → 补回复。"""
        d = self.guard.pre_check(latest, state)
        if d is None:
            d = self.classify_cached(latest, state)
        d = self.guard.apply(d, latest, state)
        if not (d.next_reply or "").strip():
            d.next_reply = self.responder.generate(d, state, latest)
        return d


class DetectionArbiter:
    """core 灰区仲裁插槽的 detection 实现。

    与 core 自带的 LLMArbiter（单次简单 JSON 仲裁）相比，走 detection
    的完整三段流水线（复用 ``DetectionEngine``）：

        RuleGuard.pre_check → ClarifyClassifier(LLM，缓存) → RuleGuard.apply
        → ReplyGenerator（缺 next_reply 时补自然语言回复）

    与语义检查环节**共享 engine**：两侧 ``DialogState`` 均由同一个
    ``context_to_dialog_state`` 构造，灰区仲裁直接命中分类缓存，同一
    请求至多 1 次分类调用。代价是分类 prompt 不再注入
    ``_dual_channel_scores`` 评分提示——保持两侧缓存键一致，且评分器
    内部值本就不应泄漏进 LLM prompt。

    接口与 LLMArbiter 相同：``async arbitrate(ctx, packet, sf, sc)``，
    返回 core Decision（source="llm"）；超时/异常返回 None → core 自动
    回退阈值决策（threshold_fallback）。
    """

    def __init__(
        self,
        llm: Optional[LLMClient] = None,
        engine: Optional[DetectionEngine] = None,
        timeout_ms: int = 8000,
        enable_guard: bool = True,
    ):
        if llm is None and engine is None:
            raise ValueError("DetectionArbiter 需要 llm 或 engine 之一")
        self.engine = engine or DetectionEngine(llm)
        self.timeout = timeout_ms / 1000.0
        self.enable_guard = enable_guard

    async def arbitrate(
        self,
        ctx: InputContext,
        packet: FeaturePacket,
        sf: float,
        sc: float,
    ) -> Optional[Decision]:
        state = context_to_dialog_state(ctx, packet)
        fn = self.engine.full if self.enable_guard else self.engine.classify_cached
        try:
            cd: ClarifyDecision = await asyncio.wait_for(
                asyncio.to_thread(fn, ctx.utterance, state),
                timeout=self.timeout,
            )
        except asyncio.TimeoutError:
            return None
        except Exception:                        # noqa: BLE001
            return None

        decision = clarify_decision_to_core(cd, source="llm")
        decision.payload["engine"] = "detection"
        return decision


def arbiter_llm_from_client(llm: LLMClient) -> Callable[[dict], Awaitable[str]]:
    """直通适配：把 detection LLMClient 接到 core 原生 LLMArbiter 上。

    适用于想保留 core 简单仲裁 schema（decision/confidence/reason/focus/
    question）而不走 detection 完整流水线的场景。
    """

    async def _call(prompt: dict) -> str:
        text = (
            "你是澄清决策仲裁器，只能输出严格 JSON，不要输出任何额外文本。\n\n"
            f"【任务上下文】\n{json.dumps(prompt, ensure_ascii=False, default=str)}\n\n"
            "请输出符合 output_schema 的 JSON："
            '{"decision": "追问|反问|混合|不澄清", "confidence": 0.0,'
            ' "reason": "...", "focus": [...], "question": "..."}'
        )
        return await asyncio.to_thread(llm.chat, text, 0.0)

    return _call


# ------------------------------------------------------------
# 3) 回复增强执行器：detection ReplyGenerator 包装 core executors
# ------------------------------------------------------------

class LLMReplyExecutor(BaseExecutor):
    """包装 core 执行器：模板文案之上，用 detection ReplyGenerator 生成自然回复。

    - NO_CLARIFY 或 payload 已含 LLM question（灰区仲裁产物）时不再追加调用
    - 超时/异常/空回复 → 保留 core 模板输出（降级无感知）
    """

    def __init__(self, inner: BaseExecutor, llm: LLMClient, timeout_ms: int = 5000):
        self.inner = inner
        self.responder = ReplyGenerator(llm)
        self.timeout = timeout_ms / 1000.0

    async def run(self, ctx: InputContext, packet: FeaturePacket, d: Decision) -> dict:
        out = await self.inner.run(ctx, packet, d) or {}
        if d.type == DecisionType.NO_CLARIFY:
            return out
        if (d.payload.get("question") or "").strip():
            return out                      # 已有 LLM 生成的问句，不重复调用
        try:
            cd = ClarifyDecision(
                label=decision_to_label(d.type),
                confidence=d.confidence,
                missing_slots=list(d.payload.get("focus") or out.get("focus") or []),
                risk_level=str(d.payload.get("risk_level") or "low"),
                why=d.reason or "",
                next_reply="",
            )
            state = context_to_dialog_state(ctx, packet)
            reply = await asyncio.wait_for(
                asyncio.to_thread(
                    self.responder.generate, cd, state, ctx.utterance
                ),
                timeout=self.timeout,
            )
        except Exception:                    # noqa: BLE001
            reply = ""
        if reply and reply.strip():
            return {**out, "text": reply.strip(), "reply_source": "llm"}
        return {**out, "reply_source": "template"}


class UnifiedFollowupExecutor(FollowupExecutor):
    """追问执行器增强：payload 无 focus 时，从特征包回退计算缺失槽位。

    core 原生 FollowupExecutor 只读 decision.payload——而门控路径的
    Decision payload 为空，导致 F01 命中时回复是泛化模板、focus 为空。
    这里镜像 F01 的算法（required 中未填且无默认值的槽位）从 packet
    回退补全，让快路径回复也能具体到槽位（"能补充一下出发城市、日期吗？"）。
    """

    async def run(self, ctx, packet, d):
        out = await super().run(ctx, packet, d) or {}
        if not out.get("focus"):
            miss = _missing_required_slots(packet)[:3]
            if miss:
                if is_japanese(ctx.utterance):
                    text = (d.payload.get("question")
                            or f"具体的に{'、'.join(miss)}を教えていただけますか？")
                else:
                    text = (d.payload.get("question")
                            or f"能再具体说一下您的{'、'.join(miss)}吗？")
                out = {**out, "focus": miss, "text": text}
        return out


class UnifiedConfirmExecutor(ConfirmExecutor):
    """反问执行器增强：payload 无 focus 时，回退用 coref 候选构造选择问句。

    C02（指代多候选）命中时，core 原生执行器只输出泛化确认模板；
    这里用 packet.coref 的 Top-2 候选文本构造"您是指X，还是Y？"。
    """

    async def run(self, ctx, packet, d):
        out = await super().run(ctx, packet, d) or {}
        if not out.get("focus"):
            cands = (packet.coref or {}).get("candidates") or []
            texts = [str(c.get("text") or "").strip()
                     for c in cands if isinstance(c, dict)][:2]
            texts = [t for t in texts if t]
            if len(texts) >= 2:
                if is_japanese(ctx.utterance):
                    text = (d.payload.get("question")
                            or f"{texts[0]}のことでしょうか、それとも{texts[1]}のことでしょうか？")
                else:
                    text = (d.payload.get("question")
                            or f"您是指{texts[0]}，还是{texts[1]}？")
                out = {**out, "focus": texts, "text": text}
        return out


def _blank_value(v: Any) -> bool:
    return v in (None, "", [], {})


def _missing_required_slots(packet: FeaturePacket) -> list:
    """镜像 core F01 谓词：required 槽位中未填且无默认值的列表。"""
    schema = packet.schema or {}
    nlu = packet.nlu or {}
    slots = nlu.get("slots") or {}
    defaults = schema.get("slot_defaults") or {}
    return [
        s for s in (schema.get("required_slots") or [])
        if _blank_value(slots.get(s)) and s not in defaults
    ]


class UnifiedMixedExecutor(MixedExecutor):
    """混合执行器：若决策已带完整 LLM 问句则直接采用，不再拼模板尾句。"""

    async def run(self, ctx, packet, d):
        q = (d.payload.get("question") or "").strip()
        if q:
            return {"text": q, "focus": d.payload.get("focus", [])}
        return await super().run(ctx, packet, d)


class UnifiedDirectExecutor(DirectExecutor):
    """直接执行：若 detection 给了 next_reply（如"好的，正在为您查询"）则透出。"""

    async def run(self, ctx, packet, d):
        out = await super().run(ctx, packet, d)
        q = (d.payload.get("question") or "").strip()
        if q:
            out = {**out, "text": q}
        return out


def unified_executors(
    llm: Optional[LLMClient] = None,
    llm_reply: bool = False,
    reply_timeout_ms: int = 5000,
) -> dict[DecisionType, BaseExecutor]:
    """统一执行器表：core 模板 + detection 风格增强。

    - llm 非空且 llm_reply=True 时，追问/反问路径追加一次 LLM 回复生成
      （每次决策多一次 LLM 调用，默认关闭以保持快路径零 LLM 开销）
    - 混合/直接执行路径无条件采用 payload 中的 LLM 问句（若有）
    """
    followup: BaseExecutor = UnifiedFollowupExecutor()
    confirm: BaseExecutor = UnifiedConfirmExecutor()
    if llm is not None and llm_reply:
        followup = LLMReplyExecutor(followup, llm, reply_timeout_ms)
        confirm = LLMReplyExecutor(confirm, llm, reply_timeout_ms)
    return {
        DecisionType.FOLLOWUP:   followup,
        DecisionType.CONFIRM:    confirm,
        DecisionType.MIXED:      UnifiedMixedExecutor(),
        DecisionType.NO_CLARIFY: UnifiedDirectExecutor(),
    }


# ------------------------------------------------------------
# 4) 指代采集桥接：state.candidate_entities → core coref 特征
# ------------------------------------------------------------

# 出现这些指代线索词时，才把候选实体桥接为 coref 多候选（避免"退订单A"
# 这类已明确指认的话语被 C02 误判）
PRONOUN_HINTS = ("那个", "这个", "那只", "这只", "它", "刚才", "刚刚", "之前那", "上次那")


def bridged_coref_fn(ctx: InputContext) -> dict:
    """把 detection 风格的 state.candidate_entities 桥接为 core coref 特征。

    ≥2 个候选且话语含指代线索词时，产出等分候选 → 触发 core C02
    （指代多候选，反问确认）；否则返回空特征。
    """
    cands = (ctx.state or {}).get("candidate_entities") or []
    utter = ctx.utterance or ""
    if len(cands) < 2 or not any(p in utter for p in PRONOUN_HINTS):
        return {"ambiguity_score": 0.0, "candidates": [], "chains": []}

    norm = []
    for c in cands:
        if isinstance(c, dict):
            text = str(c.get("desc") or c.get("text") or c.get("id") or "")
            try:
                score = float(c.get("score") or 0.5)
            except (TypeError, ValueError):
                score = 0.5
        else:
            text, score = str(c), 0.5
        norm.append({"text": text, "score": score})
    return {"ambiguity_score": 0.9, "candidates": norm, "chains": []}