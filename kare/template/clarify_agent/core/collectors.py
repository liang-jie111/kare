"""并行特征采集：NLU / 指代 / 情绪 / 任务Schema / 业务事实。"""
from __future__ import annotations

import asyncio
import time
from typing import Any, Callable, Optional

from .types import FeaturePacket, InputContext
from .utils import maybe_await
from .semantic import SemanticCheckSkill


class BaseCollector:
    name: str = "base"
    default: dict = {}

    def __init__(self, fn: Optional[Callable[[InputContext], Any]] = None):
        self.fn = fn

    async def collect(self, ctx: InputContext, packet: FeaturePacket) -> None:
        """默认走 fn；子类可覆盖。"""
        if self.fn is None:
            setattr(packet, self.name, dict(self.default))
            return
        setattr(packet, self.name, await maybe_await(self.fn(ctx)) or {})


class ExtrasCollector(BaseCollector):
    """把 state / profile 中的旁路信号透传到 packet.extras。

    - state.action_ready  → extras.action_ready
    - state.user_said_dont_ask → extras.user_said_dont_ask
    - profile.vip → extras.vip
    - 关键词兜底：utterance 含"别问了/不用问/直接" → user_said_dont_ask
    """
    name = "extras"

    async def collect(self, ctx: InputContext, packet: FeaturePacket) -> None:
        if self.fn is not None:
            packet.extras.update(await maybe_await(self.fn(ctx)) or {})
            return

        extras = packet.extras
        state = ctx.state or {}
        profile = ctx.profile or {}
        utter = ctx.utterance or ""

        extras.setdefault("action_ready", bool(state.get("action_ready")))
        extras.setdefault("slots_complete", bool(state.get("slots_complete")))

        # 关键词兜底：识别"别问了"类表达
        opt_out_kw = ("别问了", "不用问", "别问", "直接给", "先按默认")
        if any(k in utter for k in opt_out_kw):
            extras["user_said_dont_ask"] = True
        if state.get("user_said_dont_ask"):
            extras["user_said_dont_ask"] = True

        if profile.get("vip"):
            extras["vip"] = True


class SemanticCheckCollector(BaseCollector):
    """把 LLM 语义检查 Skill 包装成一个并行采集器。"""
    name = "semantic"

    def __init__(self, skill: SemanticCheckSkill | None = None):
        super().__init__(fn=None)
        self.skill = skill or SemanticCheckSkill()

    async def collect(self, ctx: InputContext, packet: FeaturePacket) -> None:
        packet.semantic = await self.skill.run(ctx)


class NLUCollector(BaseCollector):
    name = "nlu"
    default = {
        "intent": "unknown",
        "intent_confidence": 0.5,
        "slots": {},
        "asr_confidence": 0.95,
        "multi_intents": [],
    }

    async def collect(self, ctx, packet):
        if self.fn is None:
            st = ctx.state or {}
            packet.nlu = {
                **self.default,
                "slots":            st.get("slots", {}),
                "intent_confidence": st.get("intent_confidence", 0.5),
                "intent":           st.get("intent", "unknown"),
                "multi_intents":    st.get("multi_intents", []),
            }
            return
        packet.nlu = await maybe_await(self.fn(ctx)) or {}


class CorefCollector(BaseCollector):
    """指代链：歧义度、候选先行词"""
    name = "coref"
    default = {"ambiguity_score": 0.0, "candidates": [], "chains": []}


class AffectCollector(BaseCollector):
    """情绪 / 认知负担"""
    name = "affect"
    default = {"emotion": "neutral", "burden": 0.0, "impatience": 0.0}


class SchemaCollector(BaseCollector):
    name = "schema"

    async def collect(self, ctx, packet):
        if self.fn is None:
            st = ctx.state or {}
            packet.schema = {
                "task":               st.get("task", "unknown"),
                "action":             st.get("action"),               # ← 新增
                "required_slots":     st.get("required_slots", []),
                "slot_defaults":      st.get("slot_defaults", {}),    # ← 新增
                "risk_level":         st.get("risk_level", 0.0),
                "irreversible":       st.get("irreversible", False),
                "already_asked_times": st.get("already_asked_times", 0),
                "slots_complete":     st.get("slots_complete", False),
            }
            return
        packet.schema = await maybe_await(self.fn(ctx)) or {}


class FactsCollector(BaseCollector):
    """业务事实 API：订单、库存、账户等，uncertainty 表示事实不确定度"""
    name = "facts"
    default = {"uncertainty": 0.0, "items": []}


async def gather_features(
    ctx: InputContext,
    collectors: list[BaseCollector],
    per_collector_timeout: float = 0.8,
) -> FeaturePacket:
    """并行执行所有采集器，单路失败/超时不影响主流程。"""
    packet = FeaturePacket()

    async def _run(c: BaseCollector):
        t0 = time.perf_counter()
        try:
            await asyncio.wait_for(c.collect(ctx, packet), timeout=per_collector_timeout)
        except asyncio.TimeoutError:
            packet.errors.append(f"{c.name}:timeout")
        except Exception as e:                      # noqa: BLE001
            packet.errors.append(f"{c.name}:{type(e).__name__}:{e}")
        finally:
            packet.latency_ms[c.name] = (time.perf_counter() - t0) * 1000

    await asyncio.gather(*(_run(c) for c in collectors))
    return packet


def default_collectors(semantic_llm=None, semantic_timeout_ms: int = 500):
    return [
        NLUCollector(),
        CorefCollector(),
        AffectCollector(),
        SchemaCollector(),
        FactsCollector(),
        ExtrasCollector(),                              # ← 新增，优先级不敏感
        SemanticCheckCollector(
            SemanticCheckSkill(llm_call=semantic_llm, timeout_ms=semantic_timeout_ms)
        ),
    ]