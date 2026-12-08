"""LLM 灰区仲裁：结构化 JSON 校验 + 300ms 超时，失败回退阈值决策。"""
from __future__ import annotations

import asyncio
import json
from typing import Any, Callable, Optional

from .scorer import extract_signals
from .types import Decision, DecisionType, FeaturePacket, InputContext
from .utils import num


class LLMArbiter:
    """仅用于灰区；300ms 超时，结构化 JSON 校验，失败一律回退阈值决策。"""

    def __init__(self, llm_call: Callable[[dict], Any], timeout_ms: int = 300):
        self.llm_call = llm_call
        self.timeout = timeout_ms / 1000.0

    def build_prompt(
        self, ctx: InputContext, packet: FeaturePacket, sf: float, sc: float,
    ) -> dict:
        return {
            "system": "你是澄清决策仲裁器，只能输出严格 JSON，不要输出任何额外文本。",
            "output_schema": {
                "decision": "追问 | 反问 | 混合 | 不澄清",
                "confidence": "0~1 之间的浮点数",
                "reason": "一句话理由",
                "focus": ["需要澄清的槽位或指代"],
                "question": "若需澄清，给出自然的问句",
            },
            "user_utterance": ctx.utterance,
            "context": {
                "s_followup": round(sf, 4),
                "s_confirm": round(sc, 4),
                "signals": extract_signals(ctx, packet),
                "features": packet.to_summary(),
                "state": ctx.state,
                "profile": ctx.profile,
                "history_tail": [t.text for t in ctx.history[-4:]],
            },
        }

    async def arbitrate(
        self, ctx: InputContext, packet: FeaturePacket, sf: float, sc: float,
    ) -> Optional[Decision]:
        prompt = self.build_prompt(ctx, packet, sf, sc)
        try:
            raw = await asyncio.wait_for(self.llm_call(prompt), timeout=self.timeout)
        except asyncio.TimeoutError:
            return None
        except Exception:               # noqa: BLE001
            return None
        return self._validate(raw)

    @staticmethod
    def _validate(raw: Any) -> Optional[Decision]:
        try:
            data = json.loads(raw) if isinstance(raw, str) else raw
        except (json.JSONDecodeError, TypeError):
            return None
        if not isinstance(data, dict):
            return None
        try:
            dtype = DecisionType(str(data.get("decision", "")).strip())
        except ValueError:
            return None

        payload = {
            "focus": data.get("focus") if isinstance(data.get("focus"), list) else [],
            "question": str(data.get("question") or ""),
            "reason": str(data.get("reason") or ""),
        }
        return Decision(
            type=dtype,
            payload=payload,
            source="llm",
            reason=payload["reason"],
            confidence=max(0.0, min(1.0, num(data.get("confidence"), 0.5))),
        )