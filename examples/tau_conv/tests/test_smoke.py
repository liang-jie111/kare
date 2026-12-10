"""kare 侧冒烟测试（不依赖 tau2-bench，也不发真实 LLM）。

验证 GTR 核心链路 + 统一工具记忆模型：
- Guard(pass) + TauTalker 经 `Agent.handle` 的一轮流程，能产出 `TalkerResult.tool_calls`
- 工具结果经 `ctx.record_tool` 挂到当前用户轮（`Turn.tool_calls`），**不新建 Turn、
  不推进 turn_index**；Talker 从历史展平工具链继续决策并产出最终文本
- `_plan_tool` 防重：同一 (name, args) 已调用过则不重复
- `_extract_json` 解析围栏/杂音输出；LLM 异常回落答复不崩

运行（kare 仓库根）：
    python -m pytest examples/tau_conv/tests/test_smoke.py -q
    # 或直接
    python examples/tau_conv/tests/test_smoke.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kare.core import Message, Role, create_agent

from examples.tau_conv.app import TauGuard
from examples.tau_conv.talker_tau import (
    TauTalker,
    _extract_json,
    collect_tool_calls,
    fmt_tool_calls,
)


class StubTool:
    def __init__(self, name: str, desc: str = ""):
        self.name = name
        self.desc = desc
        self.params = {"type": "object", "properties": {"reservation_id": {"type": "string"}}}

    @property
    def openai_schema(self) -> dict:
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.desc, "parameters": self.params},
        }


class StubLLM:
    """按脚本顺序回 JSON 的假 LLM。"""

    def __init__(self, script: list[str]):
        self.script = list(script)

    async def chat(self, prompt, system_instruction=None, task_tag=None):
        return self.script.pop(0) if self.script else (
            '{"decision":"answer","reply_text":"I have no more instructions."}'
        )


POLICY = "As an airline agent, to cancel a reservation you must first look up its details with get_reservation_details(reservation_id)."
TOOLS = [StubTool("get_reservation_details", "Look up a reservation by id.")]


def _run(coro):
    return asyncio.run(coro)


def test_tool_then_answer_flow_and_memory():
    """用户轮 → 决策调工具 → 子轮(record_tool) → 最终回复；工具链挂当前用户轮、不 +turn。"""
    llm = StubLLM(script=[
        '{"decision":"tool","tool_name":"get_reservation_details","arguments":{"reservation_id":"Q69X"},"reason":"need details"}',
        '{"decision":"answer","reply_text":"Your reservation Q69X is confirmed. I will cancel it as requested.","reason":"have details"}',
    ])
    talker = TauTalker(llm=llm, tools=TOOLS, policy=POLICY)
    app = create_agent(guard=TauGuard(), talker=talker, background=[])

    async def scenario():
        out = await app.handle("t1", "I want to cancel my reservation Q69X")
        assert out.talker.tool_calls == [
            {"name": "get_reservation_details", "arguments": {"reservation_id": "Q69X"}}]
        assert out.talker.route == "tau_tool_call"
        turn_before = app.get_or_create("t1").turn_index

        # 子轮：工具结果经框架 record_tool 挂当前用户轮
        ctx = app.get_or_create("t1")
        recorded = ctx.record_tool(
            "get_reservation_details", {"reservation_id": "Q69X"},
            result='{"status":"confirmed"}', source="json", request_text='{decided by llm}',
        )
        assert recorded is True
        assert ctx.turn_index == turn_before, "record_tool 不得推进 turn_index"
        assert len(ctx.history) == 1 and len(ctx.history[-1].tool_calls) == 1
        tc = ctx.history[-1].tool_calls[0]
        assert tc.name == "get_reservation_details" and tc.source == "json"
        assert tc.request_text == "{decided by llm}"

        res2 = await talker.respond(ctx, Message(role=Role.USER, content="I want to cancel my reservation Q69X"))
        assert res2.tool_calls is None
        assert res2.message.content == "Your reservation Q69X is confirmed. I will cancel it as requested."
        assert res2.route == "tau_reply"
        assert len(ctx.history[-1].tool_calls) == 1, "历史工具链不再增长"
    _run(scenario())


def test_duplicate_tool_call_blocked():
    """同一 (name, args) 已调过 → _plan_tool 返回 None（防死循环）。"""
    llm = StubLLM([])
    talker = TauTalker(llm=llm, tools=TOOLS, policy=POLICY)
    existing = _TOOL_RECORD("get_reservation_details", {"reservation_id": "Q69X"})
    assert talker._plan_tool(
        {"decision": "tool", "tool_name": "get_reservation_details",
         "arguments": {"reservation_id": "Q69X"}}, [existing]) is None
    # 未知工具 / 非 dict 参数 / 新参数 → 不拦截
    assert talker._plan_tool({"decision": "tool", "tool_name": "no_such_tool", "arguments": {}}, []) is None
    assert talker._plan_tool({"decision": "tool", "tool_name": "get_reservation_details",
                              "arguments": "bad"}, []) is None
    assert talker._plan_tool({"decision": "tool", "tool_name": "get_reservation_details",
                              "arguments": {"reservation_id": "NEW"}}, []) == {
        "name": "get_reservation_details", "arguments": {"reservation_id": "NEW"}}


def _TOOL_RECORD(name, args):
    from kare.core.message import ToolCallRecord
    return ToolCallRecord(name=name, arguments=args, result="x")


def test_collect_and_fmt_tool_calls():
    """跨轮展平 + 格式化（ToolCallRecord/dict 都行）。"""
    from kare.core.message import ToolCallRecord
    recs = [ToolCallRecord(name="a", arguments={"x": 1}, result='{"ok":1}', source="json"),
            {"tool_name": "b", "arguments": {"y": 2}, "result": "ok", "error": False}]
    text = fmt_tool_calls(recs, max_len=50)
    assert "a({\"x\": 1})" in text and "b({\"y\": 2})" in text
    # 同 (name,args) 跨 ToolCallRecord/dict 一致判重
    assert _DEDUP_KEY(ToolCallRecord(name="a", arguments={"x": 1})) == _DEDUP_KEY(
        {"tool_name": "a", "arguments": {"x": 1}})


def _DEDUP_KEY(rec):
    from examples.tau_conv.talker_tau import _tool_key
    return _tool_key(rec)


def test_extract_json_robust():
    assert _extract_json('```json\n{"a":1}\n```') == {"a": 1}
    assert _extract_json('prefix {"a":1} suffix') == {"a": 1}
    assert _extract_json('not json') is None


def test_llm_failure_fallbacks_to_answer():
    """LLM 抛异常 → 回落礼貌回复，不崩。"""
    class BoomLLM:
        async def chat(self, prompt, system_instruction=None, task_tag=None):
            raise RuntimeError("boom")
    app = create_agent(guard=TauGuard(),
                       talker=TauTalker(llm=BoomLLM(), tools=TOOLS, policy=POLICY),
                       background=[])

    async def scenario():
        out = await app.handle("t2", "cancel please")
        assert out.talker.message.content.strip() != ""
        assert out.talker.tool_calls is None
    _run(scenario())


if __name__ == "__main__":
    test_tool_then_answer_flow_and_memory()
    test_duplicate_tool_call_blocked()
    test_collect_and_fmt_tool_calls()
    test_extract_json_robust()
    test_llm_failure_fallbacks_to_answer()
    print("\nok: tau_conv kare-side smoke passed")