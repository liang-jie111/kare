"""会话上下文：贯穿 Guard/Talker/Reasoner 的状态载体。

对应三层架构的**解耦媒介**——三层通过它交换"最新可用"状态，
而不是直接互相调用。这是快慢系统解耦的关键（见 arch_evo 设计）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from kare.core.message import Message, Role, ToolCallRecord, Turn

# 对话记录窗口：保留最近 N 轮（防无限膨胀）
MAX_HISTORY_TURNS: int = 100


@dataclass
class SessionContext:
    """一轮会话的上下文。

    设计要点：
    - **Talker 只读**：生成时读取最新可用状态，不写。
    - **Reasoner 写**：后台增量维护持久层字段。
    - `persistent` 字段是快慢交换的骨架映射，业务可扩展具体字段。
    - `transient` 是当轮摘要（gist / intent / triggers），每轮覆盖。
    - `history` 是**框架维护**的对话记录（Agent 每轮追加），业务只读。
    """

    session_id: str
    turn_index: int = 0

    # ---- 对话记录（框架维护，任务只读输入）----
    history: list[Turn] = field(default_factory=list)

    # ---- 持久状态（Reasoner 写、Talker 读，跨轮累积）----
    persistent: dict[str, Any] = field(default_factory=dict)
    # 约定子键（业务实现可扩展）：
    #   facts           事实层（带 item ID 的列表）
    #   milestones      里程碑层（对话推进骨架）
    #   reflection_notes 反思注意清单
    #   inferred        推理结论
    #   next_step       下一步建议
    #   last_retrieved_docs 最近一轮检索到的知识列表（Talker 写，reasoner 后台任务读）
    #   topic_history   话题轨迹
    #   retrieve_hints  检索反馈

    # ---- 运行时附件（每会话，非持久化；业务挂载，框架不解读内容）----
    # 与 persistent 对称：persistent 存可持久化的业务状态；runtime 存含活对象的
    # 运行时附件（如每会话缓存/连接池），由 SessionManager 在 create_session 时
    # 经 session_runtime_factory 挂载，随会话销毁。**Store 序列化时必须排除**
    # （含活对象，且语义上不跨进程恢复）。
    runtime: dict[str, Any] = field(default_factory=dict)

    # ---- 当前轮摘要（每轮覆盖）----
    gist: str = ""
    primary_intent: str = ""
    triggers: dict[str, Any] = field(default_factory=dict)

    # ---- 本轮输入 / 产出 ----
    current_turn: Turn | None = None

    # ---- 元数据 ----
    ask_count: int = 0
    updated_at_turn: dict[str, int] = field(default_factory=dict)  # 各层最后更新轮次
    meta: dict[str, Any] = field(default_factory=dict)
    # 最近一轮的处理 trace（/debug 用）：单槽覆盖，避免逐轮累积占内存
    trace: dict[str, Any] | None = None

    def read(self, key: str, default: Any = None) -> Any:
        """读持久层字段（Talker 用，只读）。"""
        return self.persistent.get(key, default)

    def write(self, key: str, value: Any) -> None:
        """写持久层字段（Reasoner 用）。"""
        self.persistent[key] = value
        self.updated_at_turn[key] = self.turn_index

    def record_turn(self, turn: Turn, max_turns: int = MAX_HISTORY_TURNS) -> None:
        """**框架**在轮次完成时调用：追加 turn 进 history（按 turn_index 幂等）。

        history 是对话记录的单一权威源；任务（Reasoner/Talker）**只读**，经
        TaskContext.history 以只读快照接收，从不直接写。幂等防 handle 重入，
        超窗口从头部裁剪（保留最近 max_turns 轮）。
        """
        if self.history and self.history[-1].turn_index == turn.turn_index:
            return
        self.history.append(turn)
        if len(self.history) > max_turns:
            del self.history[:-max_turns]

    def record_tool(
        self,
        name: str,
        arguments: dict,
        *,
        result: Optional[str] = None,
        error: bool = False,
        source: str = "json",
        request_text: str = "",
        meta: dict | None = None,
    ) -> bool:
        """把一次工具调用挂到**当前用户轮**下（不新建 Turn、不推进 turn_index）。

        - 语义：工具调用是"处理当前用户请求"过程中的 assistant 动作，属于
          `history[-1]`（当前用户轮）；决策来源（`source`=json/native）只作标注，
          下游结构一致。
        - 幂等说明：记录层不去重；防死循环由业务层负责。
        - history 为空（工具调用先于任何用户轮）时 no-op，返回 False。
        """
        if not self.history:
            return False
        record = ToolCallRecord(
            name=name,
            arguments=dict(arguments) if isinstance(arguments, dict) else {},
            result=result,
            error=error,
            at_turn=self.turn_index,
            source=source,
            request_text=request_text,
            meta=dict(meta) if meta else {},
        )
        self.history[-1].tool_calls.append(record)
        return True

    def seed_history(self, messages: list[Message], max_turns: int = MAX_HISTORY_TURNS) -> None:
        """用调用方提供的对话记录**重建** history（批接口：客户端每轮携带完整历史）。

        按 role 交替分组成 Turn：user 开新轮、其后的 assistant 归入该轮；**无前置 user 的
        assistant 发言（开场语 / 窗口截断处起头）记为 assistant-only turn，不丢弃**。
        覆盖现有 history，并把 turn_index 对齐到已播种轮数（当前输入将成为下一轮）。
        持久层（persistent / gist 等）不受影响——仅重建对话记录。
        """
        turns: list[Turn] = []
        open_turn: Turn | None = None   # 最近一个待补 assistant 回复的 user turn
        for m in messages:
            if m.role is Role.USER:
                t = Turn(user_message=m, turn_index=len(turns) + 1)
                turns.append(t)
                open_turn = t
            elif m.role is Role.ASSISTANT:
                if open_turn is not None and open_turn.assistant_message is None:
                    open_turn.assistant_message = m
                    open_turn = None
                else:
                    # 无前置 user（开场 / 连续 assistant）：记为 assistant-only turn
                    turns.append(Turn(assistant_message=m, turn_index=len(turns) + 1))
                    open_turn = None
        self.history = turns[-max_turns:]
        self.turn_index = len(turns)