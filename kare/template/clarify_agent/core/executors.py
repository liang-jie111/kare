"""决策执行器：四种决策各自产生输出。"""
from __future__ import annotations

from .lang import confirm_fallback, followup_fallback, mixed_fallback
from .types import Decision, DecisionType, FeaturePacket, InputContext


class BaseExecutor:
    async def run(self, ctx: InputContext, packet: FeaturePacket, d: Decision) -> dict:
        raise NotImplementedError


class FollowupExecutor(BaseExecutor):
    async def run(self, ctx, packet, d):
        return {
            "text": d.payload.get("question") or followup_fallback(ctx.utterance),
            "focus": d.payload.get("focus", []),
        }


class ConfirmExecutor(BaseExecutor):
    async def run(self, ctx, packet, d):
        return {
            "text": d.payload.get("question") or confirm_fallback(ctx.utterance),
            "focus": d.payload.get("focus", []),
        }


class MixedExecutor(BaseExecutor):
    """先反问后追问。"""
    async def run(self, ctx, packet, d):
        return {
            "text": d.payload.get("question") or mixed_fallback(ctx.utterance),
            "focus": d.payload.get("focus", []),
        }


class DirectExecutor(BaseExecutor):
    async def run(self, ctx, packet, d):
        return {"text": "", "mode": "direct_answer_or_execute"}


def default_executors() -> dict[DecisionType, BaseExecutor]:
    return {
        DecisionType.FOLLOWUP:   FollowupExecutor(),
        DecisionType.CONFIRM:    ConfirmExecutor(),
        DecisionType.MIXED:      MixedExecutor(),
        DecisionType.NO_CLARIFY: DirectExecutor(),
    }