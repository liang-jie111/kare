"""核心协议：Guard / Talker / Reasoner / Tool / Store。

**本文件只定义接口（协议），不含任何业务实现。** 业务方（如 TSB 客服）实现
这些协议构建会话服务。这是 kare 作为"通用会话引擎基础框架"的核心——
框架定义骨架，业务填充血肉。

对应三层架构（见 arch_evo）：
- Guard   守卫：低延迟打断/短路信号
- Talker  快思考：秒级应答主路
- Reasoner 慢思考：后台供给者，不竞争当轮
- Tool    扩展点：业务动作（RAG/检索/策略），由 Talker/Reasoner 调用
- Store   可选持久化后端：由 Agent 注入，纯存储语义

快慢解耦媒介是 `SessionContext`（见 context.py），Reasoner 写、Talker 读，
由 Agent 统一管理。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Optional

from kare.core.message import Message
from kare.core.context import SessionContext

if TYPE_CHECKING:
    from kare.scheduler.task import ReasonerTask


# ══════════════════════════════════════════════════════════════════════
# Guard
# ══════════════════════════════════════════════════════════════════════

class GuardAction(Enum):
    """Guard 的短路信号。"""

    PASS = "pass"                    # 正常走 Talker
    CLARIFY = "clarify"              # 话题切换/指代歧义 → 澄清（通用，兜底）
    CLARIFY_FOLLOWUP = "clarify_followup"   # 追问：缺槽/信息不足，需用户补充
    CLARIFY_CONFIRM = "clarify_confirm"     # 反问：高风险/指代不明，需用户确认
    CLARIFY_MIXED = "clarify_mixed"         # 混合：先确认再追问
    TRANSFER_HUMAN = "transfer_human"  # 抱怨/复杂 → 转人工
    BLOCK = "block"                  # 不安全 → 拦截
    END = "end"                      # 结束语 → 收尾


@dataclass
class GuardDecision:
    """Guard 的判定结果。

    短路（非 PASS）时，`message` 为回给用户的文案——**由 Guard 业务方提供**，
    框架只包装不编造。`payload` 携带动作相关附加数据。
    """

    action: GuardAction = GuardAction.PASS
    reason: str = ""
    message: str = ""                                    # 短路时回给用户的文案（业务自定）
    payload: dict[str, Any] = field(default_factory=dict)  # 动作相关附加数据


class Guard(ABC):
    """守卫：极低延迟判断"这一轮要不要打断正常流程"。

    只产出打断/短路信号，不产主路答案。触发频率应很低（收紧为 Talker 确实
    无法推进时才触发）。
    """

    @abstractmethod
    async def decide(self, ctx: SessionContext, user_input: Message) -> GuardDecision:
        """对当前用户输入做守卫判定。"""


# ══════════════════════════════════════════════════════════════════════
# Talker
# ══════════════════════════════════════════════════════════════════════

@dataclass
class TalkerResult:
    """Talker 的应答结果。"""

    message: Message
    route: str = "talker"            # 命中 route，供诊断
    quality_ok: bool = True          # 质检是否通过
    meta: dict[str, Any] = field(default_factory=dict)
    tool_calls: Optional[list[dict]] = None  # 可选：交给环境执行的动作请求（None=常规文本回复）


class Talker(ABC):
    """快思考：默认作答，恒定低时延。

    从 ctx（persistent）读"最新可用"状态生成应答，不阻塞等待 Reasoner。
    """

    @abstractmethod
    async def respond(self, ctx: SessionContext, user_input: Message) -> TalkerResult:
        """对用户输入生成应答。默认快路径，质检不过时 quality_ok=False。"""


# ══════════════════════════════════════════════════════════════════════
# Reasoner
# ══════════════════════════════════════════════════════════════════════

class Reasoner(ABC):
    """慢思考：后台供给者，不竞争当轮响应。

    业务侧把慢思考拆成**一系列任务**（如事实抽取/反思/推理/规划），
    每个是 `kare.scheduler.ReasonerTask`，交由 SessionManager 统一调度
    （触发 / 准入 / 降级 / 记账）。

    `build_tasks` 是**任务定义工厂**：返回一组无状态任务。
    **任务定义与 session 无关**——只创建一次，所有 session 复用同一份；
    每个 session 的 SessionContext 通过 `TaskContext.memory` 在运行时传入。
    """

    @abstractmethod
    def build_tasks(self) -> list["ReasonerTask"]:
        """构建一系列无状态后台任务（全局共享，仅创建一次）。

        任务不依赖任何特定 session：session 状态在运行时经 TaskContext.memory
        注入。因此本方法返回的任务实例可被所有 session 复用。
        """


# ══════════════════════════════════════════════════════════════════════
# Tool（扩展点）
# ══════════════════════════════════════════════════════════════════════

@dataclass
class ToolResult:
    """工具调用结果。"""

    ok: bool
    data: Any = None
    error: str = ""


class Tool(ABC):
    """业务动作扩展点：RAG 检索 / 策略选择 / 知识完备性 / 意图识别。

    Talker 与 Reasoner 通过 Tool 执行外部动作，框架不感知具体工具实现。
    """

    name: str = ""

    @abstractmethod
    async def call(self, ctx: SessionContext, **kwargs: Any) -> ToolResult:
        """执行工具调用。"""

    @abstractmethod
    async def validate(self, ctx: SessionContext, **kwargs: Any) -> bool:
        """前置校验（可选，默认 True）。"""


# ══════════════════════════════════════════════════════════════════════
# Store（可选持久化后端）
# ══════════════════════════════════════════════════════════════════════

class Store(ABC):
    """会话上下文的可选持久化后端（纯存储语义，非业务 Memory schema）。

    由 Agent 注入并调用：
    - `load(session_id)`：取回已持久化的上下文；**不存在返回 None**（Agent 新建）。
    - `save(ctx)`：显式落盘，由 Agent 决定时机（关会话/心跳）。

    业务如需跨进程/重启恢复，实现本接口落 KV（如 Redis）；默认进程内不持久化。
    """

    @abstractmethod
    def load(self, session_id: str) -> Optional[SessionContext]:
        """取回持久化的会话上下文；不存在返回 None。"""

    @abstractmethod
    def save(self, ctx: SessionContext) -> None:
        """持久化一个会话上下文。"""