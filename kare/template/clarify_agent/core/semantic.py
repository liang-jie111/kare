"""LLM 语义检查 Skill：把 7 项语义规则封装成一个可复用技能。"""
from __future__ import annotations

import asyncio
import json
from typing import Any, Callable, Optional

from . import prompts
from .types import InputContext

DEFAULT_SEMANTIC: dict[str, Any] = {
    "intent_incomplete": False,
    "pronoun_unresolved": False,
    "open_goal_no_constraint": False,
    "vague_time_quantity": False,
    "polysemy_ambiguity": False,
    "contradiction": False,
    "premise_conflict": False,
    "reason": "",
}


class SemanticCheckSkill:
    """一个"技能"：输入 InputContext，输出语义布尔标记字典。

    - 未注入 llm_call 时返回全 False 的默认结果（不阻塞主流程）
    - 超时/异常/JSON 无效时同样回退默认值
    """

    def __init__(
        self,
        llm_call: Optional[Callable[[dict], Any]] = None,
        timeout_ms: int = 500,
    ):
        self.llm_call = llm_call
        self.timeout = timeout_ms / 1000.0

    def build_prompt(self, ctx: InputContext) -> dict:
        return {
            "system": prompts.SEMANTIC_CHECK_SYSTEM,
            "utterance": ctx.utterance,
            "history_tail": [t.text for t in ctx.history[-6:]],
            "state": ctx.state,
        }

    async def run(self, ctx: InputContext) -> dict[str, Any]:
        if self.llm_call is None:
            return dict(DEFAULT_SEMANTIC)

        prompt = self.build_prompt(ctx)
        try:
            raw = await asyncio.wait_for(self.llm_call(prompt), timeout=self.timeout)
        except asyncio.TimeoutError:
            return dict(DEFAULT_SEMANTIC)
        except Exception:                            # noqa: BLE001
            return dict(DEFAULT_SEMANTIC)

        try:
            data = json.loads(raw) if isinstance(raw, str) else raw
        except (json.JSONDecodeError, TypeError):
            return dict(DEFAULT_SEMANTIC)

        if not isinstance(data, dict):
            return dict(DEFAULT_SEMANTIC)

        result = dict(DEFAULT_SEMANTIC)
        for k in DEFAULT_SEMANTIC:
            if k == "reason":
                continue
            result[k] = bool(data.get(k, False))
        result["reason"] = str(data.get("reason") or "")
        return result