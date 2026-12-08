"""消息 / 轮次 / 对话模型。

会话引擎的基础数据单元。业务层（Talker/Reasoner/Guard 实现）基于这些类型交换信息，
不直接传裸字符串，保证接口稳定。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Role(Enum):
    """对话角色。"""

    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"   # 工具结果消息（对应用户轮内的工具调用）


@dataclass
class Message:
    """一条消息：角色 + 内容 + 可选附加数据（route/质检/耗时等）。"""

    role: Role
    content: str
    meta: dict[str, Any] = field(default_factory=dict)

    def to_llm_dict(self) -> dict[str, str]:
        """转 LLM 兼容格式（OpenAI 风格）。"""
        return {"role": self.role.value, "content": self.content}


@dataclass
class ToolCallRecord:
    """一次工具调用记录（决策来源无关：json-parse 与原生 tool call 统一）。

    - `source`：决策来源 `"json"`（模型输出文本后解析）/ `"native"`（原生 tool call）
    - `request_text`：决策层原始输出——json 模式存模型原文（JSON/理由，供 reasoner
      反思）；native 模式置空（与 OpenAI 原生 assistant tool_call 消息 content 一致）
    - 记录层**不去重**（同参数再查是合法的，如刷新航班状态）；
      防死循环由业务层（如 TauTalker._plan_tool）负责。
    """

    name: str
    arguments: dict
    result: str | None = None
    error: bool = False
    at_turn: int = 0
    source: str = "json"
    request_text: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def to_conversation(self) -> list[Message]:
        """展平成 OpenAI 风格轨迹：assistant(tool_call 决策) + tool(结果)。"""
        return [
            Message(role=Role.ASSISTANT, content=self.request_text or "",
                    meta={"tool_call": {"name": self.name, "arguments": self.arguments}}),
            Message(role=Role.TOOL, content=self.result or "",
                    meta={"tool_name": self.name, "error": self.error}),
        ]


@dataclass
class Turn:
    """一轮对话：用户输入 + 坐席响应。

    一轮的完整记录，供 Reasoner 后台消费（反思/推理/规划）与评估。
    `user_message` 可为 None：该条是**坐席单独发言**（开场语、或历史窗口截断处
    以 assistant 起头）——不丢弃，保留完整上下文。

    `tool_calls`：本用户轮内发起的工具调用（见 `ToolCallRecord`）。工具调用挂在
    **所属用户轮**下、不新建 Turn、不推进 turn_index（由 `SessionContext.record_tool`
    追加）；决策来源（json/native）不影响其结构。
    """

    user_message: Message | None = None
    assistant_message: Message | None = None
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    turn_index: int = 0
    # 当轮被哪个 route 响应（如 "talker" / "guard_clarify_confirm" / "reasoner_deep"）
    route: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def to_history(self) -> list[Message]:
        """展平为消息列表（工具链按 OpenAI 风格插在用户与最终答复之间）。"""
        out = []
        if self.user_message is not None:
            out.append(self.user_message)
        for tc in self.tool_calls:
            out.extend(tc.to_conversation())
        if self.assistant_message is not None:
            out.append(self.assistant_message)
        return out