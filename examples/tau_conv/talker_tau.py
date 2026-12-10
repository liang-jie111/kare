"""TauTalker：τ 域最简 Talker（GTR 的 T 层，不依赖 TSB 实现）。

单次 LLM 决策：给定「政策 + 可用工具 + 已获取工具观测 + 对话历史 + 当前请求」，
输出一个 JSON——要么回复用户，要么调用**一个**工具。确定性解析，fail-open：
解析失败 / 工具重复调用 → 回落为礼貌请求补充信息。

记忆模型（与原生 tool call 兼容）：
- 工具调用经 `ctx.record_tool(...)` 挂到**当前用户轮**的 `Turn.tool_calls`
  （`ToolCallRecord`），不新建 Turn、不推进 turn_index；决策来源（`source`=json/native）
  只作标注，下游结构一致。
- 本类每次 tool 决策把模型原文放 `TalkerResult.meta["request_text"]`（source="json"），
  由适配器在收到工具结果时交给 record_tool——reasoner 反思可读、噪声不进对话序列。
- prompt 的"已获取工具结果"块从历史各轮的 `turn.tool_calls` 展平而来。
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

from kare.core import Message, Role, SessionContext, Talker, TalkerResult

logger = logging.getLogger(__name__)

FALLBACK_REPLY = "Could you please give me a bit more information so I can help with that?"

# 工具观测展平上限：最多注入最近 N 条（跨轮收集后裁剪）
MAX_TOOL_MESSAGES = 20
# 收集工具链时向后看的轮数
TOOL_HISTORY_TURNS = 4

_SYSTEM_INSTRUCTION = (
    "You are a customer service agent. Follow the policy strictly. "
    "Each step you make exactly one decision: either reply to the user, "
    "or call exactly one tool (never both, never more than one tool)."
)


def _extract_json(text: str) -> Optional[dict]:
    """从 LLM 输出提取 JSON 对象（清代码围栏，再找首个平衡段）。"""
    cleaned = re.sub(r"```(?:json)?\s*", "", text or "")
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    brace = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not brace:
        return None
    try:
        return json.loads(brace.group())
    except json.JSONDecodeError:
        return None


def collect_tool_calls(ctx: SessionContext, max_items: int = MAX_TOOL_MESSAGES) -> list:
    """从最近若干轮的 `Turn.tool_calls` 展平出工具链（跨轮、按时间序、截尾）。"""
    records: list = []
    for turn in ctx.history[-TOOL_HISTORY_TURNS:]:
        records.extend(turn.tool_calls or [])
    return records[-max_items:]


def fmt_tool_calls(tool_calls: list, max_len: int) -> str:
    """工具链 → prompt 里的证据块（ToolCallRecord 或 dict 均可）。"""
    if not tool_calls:
        return "(none so far)"
    lines = []
    for tc in tool_calls[-MAX_TOOL_MESSAGES:]:
        name = _field(tc, "name", "") or (tc.get("tool_name", "") if isinstance(tc, dict) else "")
        arguments = _field(tc, "arguments", {}) or {}
        result = _field(tc, "result", None)
        error = _field(tc, "error", False)
        sig = f"{name}({json.dumps(arguments, ensure_ascii=False)})"
        if not isinstance(result, str):
            result = json.dumps(result, ensure_ascii=False)
        if len(result) > max_len:
            result = result[:max_len] + "..."
        lines.append(f"- {sig} -> {result}{' [error]' if error else ''}")
    return "\n".join(lines)


def _field(tc, name: str, default):
    """ToolCallRecord 或 dict 统一取字段（None 视为缺省）。"""
    if hasattr(tc, name):
        v = getattr(tc, name)
        return default if v is None else v
    if isinstance(tc, dict):
        return tc.get(name, default)
    return default


def fmt_history(ctx: SessionContext, max_turns: int = 6) -> str:
    """对话历史（最近若干轮用户问答），供保持上下文一致。"""
    lines = []
    for turn in ctx.history[-max_turns:]:
        if turn.user_message and turn.user_message.content:
            lines.append(f"user: {turn.user_message.content}")
        if turn.assistant_message and turn.assistant_message.content:
            lines.append(f"assistant: {turn.assistant_message.content}")
    return "\n".join(lines)


def fmt_tools(tools) -> str:
    """工具清单 → prompt 文本（name + description + 参数 schema）。"""
    lines = []
    for t in tools:
        fn = t.openai_schema["function"]
        params = json.dumps(fn.get("parameters", {}), ensure_ascii=False)
        desc = fn.get("description") or t.name
        lines.append(f"- {fn['name']}: {desc}\n  params: {params}")
    return "\n".join(lines)


class TauTalker(Talker):
    """最简 τ Talker：LLM 一次输出决策 JSON，确定性拆成回复或工具动作。"""

    def __init__(
        self,
        llm: Any,
        tools: list,
        policy: str,
        *,
        system_instruction: Optional[str] = None,
        content_max_len: int = 1500,
        policy_max_len: int = 8000,
    ):
        self._llm = llm
        self._tools = list(tools)
        self._tool_names = {t.name for t in self._tools}
        self._policy = (policy or "")[:policy_max_len]
        self._system_instruction = system_instruction or _SYSTEM_INSTRUCTION
        self._content_max_len = content_max_len

    async def respond(self, ctx: SessionContext, user_input: Message) -> TalkerResult:
        query = (user_input.content or "").strip()
        if not query:
            query = (ctx.read("tau_last_query") or "").strip()
        if not query:
            return self._reply(FALLBACK_REPLY, meta={"decision": None, "reason": "empty_query"})
        ctx.write("tau_last_query", query)   # 工具子轮复用同一 query

        tool_calls = collect_tool_calls(ctx)
        prompt = self._build_prompt(query, tool_calls, ctx)

        raw = ""
        try:
            raw = await self._llm.chat(
                prompt, system_instruction=self._system_instruction, task_tag="tau_talker"
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("TauTalker llm failed: %s", e)

        data = _extract_json(raw)
        decision = (data or {}).get("decision")
        reason = (data or {}).get("reason", "")
        meta = {"decision": decision, "reason": reason,
                "source": "json", "request_text": raw or "",
                "prompt_len": len(prompt)}

        if decision == "tool":
            tool_call = self._plan_tool(data, tool_calls)
            if tool_call is not None:
                meta["tool_name"] = tool_call["name"]
                meta["arguments"] = tool_call["arguments"]
                # tool 决策结果：message 仅占位（真实文本不会发给用户，适配器只取 tool_calls）
                return TalkerResult(
                    message=Message(role=Role.ASSISTANT, content=""),
                    route="tau_tool_call",
                    quality_ok=False,
                    meta=meta,
                    tool_calls=[tool_call],
                )

        reply = ((data or {}).get("reply_text") or "").strip()
        if not reply:
            logger.warning("TauTalker no valid decision (raw=%r), fallback", raw[:200])
            reply = FALLBACK_REPLY
        return self._reply(reply, meta=meta)

    def _plan_tool(self, data: dict, tool_calls: list) -> Optional[dict]:
        """校验工具决策：名字存在、参数是 dict、且不是对同一 (name, args) 的重复调用。"""
        name = str(data.get("tool_name") or "").strip()
        args = data.get("arguments") or {}
        if not isinstance(args, dict):
            return None
        if name not in self._tool_names:
            return None
        key = _tool_key({"tool_name": name, "arguments": args})
        if any(_tool_key(tc) == key for tc in tool_calls):
            return None
        return {"name": name, "arguments": args}

    def _reply(self, text: str, *, meta: dict) -> TalkerResult:
        wrapped = meta.copy()
        wrapped["tool_call_generated"] = False
        return TalkerResult(
            message=Message(role=Role.ASSISTANT, content=text or FALLBACK_REPLY),
            route="tau_reply",
            quality_ok=bool(text),
            meta=wrapped,
        )

    def _build_prompt(self, query: str, tool_calls: list, ctx: SessionContext) -> str:
        return f"""## Policy
{self._policy}

## Available tools
{fmt_tools(self._tools)}

## Tool results obtained so far
{fmt_tool_calls(tool_calls, self._content_max_len)}

## Conversation so far
{fmt_history(ctx)}

## Current request
{query}

You must respond with EXACTLY ONE JSON object, no other text:
- To reply to the user: {{"decision": "answer", "reply_text": "..." , "reason": "..."}}
- To call a tool: {{"decision": "tool", "tool_name": "...", "arguments": {{...}}, "reason": "..."}}
If the answer needs information not yet gathered, call a tool to look it up.
Only call a tool that exists in the list above. Never invent tools.
Only one tool call per response.
"""


def _tool_key(tc) -> tuple:
    """ToolCallRecord 或 dict → (name, canonicalized_args)，用于防重。"""
    name = _field(tc, "name", "") or (tc.get("tool_name", "") if isinstance(tc, dict) else "")
    args = _field(tc, "arguments", {}) or {}
    return str(name or ""), json.dumps(args, sort_keys=True, ensure_ascii=False)