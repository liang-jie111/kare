"""kare.core: 会话引擎骨架（纯接口 + 编排骨架）。

kare 是**通用会话引擎基础框架**，本包定义三层架构（Guard-Talker-Reasoner）的
骨架接口与编排流程。业务（如 TSB 银行客服）通过**实现这些接口**构建会话服务，
而非修改框架本身。

分层：
- `protocols.py`  — 核心协议：Guard / Talker / Reasoner / Tool / Store（纯抽象）
- `message.py`    — 消息 / 轮次 / 对话模型
- `context.py`    — 会话上下文（贯穿三层）
- `event.py`      — 事件总线：Session 发事件、Scheduler 订阅（解耦媒介）
- `agent.py`      — 会话引擎 + 统一入口（编排 + ctx 映射 + 调度生命周期 + TurnOutcome）
"""

from kare.core.agent import Agent, AgentConfig, TurnOutcome, create_agent
from kare.core.agent_env import AgentStep, EnvTurn, EpisodeResult, debug_snapshot, run_episode
from kare.core.message import Message, Role, Turn
from kare.core.context import SessionContext
from kare.core.env import Env
from kare.core.event import Event, EventBus, EventType
from kare.core.protocols import (
    Guard,
    GuardAction,
    GuardDecision,
    Reasoner,
    Store,
    Talker,
    TalkerResult,
    Tool,
    ToolResult,
)

__all__ = [
    "Agent",
    "AgentConfig",
    "AgentStep",
    "Env",
    "EnvTurn",
    "EpisodeResult",
    "Event",
    "EventBus",
    "EventType",
    "Guard",
    "GuardAction",
    "GuardDecision",
    "Message",
    "Reasoner",
    "Role",
    "SessionContext",
    "Store",
    "Talker",
    "TalkerResult",
    "Tool",
    "ToolResult",
    "Turn",
    "TurnOutcome",
    "create_agent",
    "debug_snapshot",
    "run_episode",
]