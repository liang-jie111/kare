"""kare.scheduler: Reasoner 任务调度与资源治理。

核心类：
- 任务抽象（ReasonerTask）与触发/准入装饰器（@on / @priority）
- 每 session 调度器（SessionScheduler）与生命周期（SessionLifecycle）
- 配额与记账（SessionQuota / GlobalBudget）
- 会话管理器（SessionManager，持有 ctx + 调度 + 生命周期）
"""

from kare.scheduler.models import (
    CostClass,
    Level,
    ReadyTask,
    SessionStatus,
)
from kare.scheduler.task import ReasonerTask, TaskContext, TaskResult
from kare.scheduler.trigger import TriggerSpec, on
from kare.scheduler.priority import PrioritySpec, priority
from kare.scheduler.quota import GlobalBudget, SessionQuota
from kare.scheduler.session import SessionLifecycle, SessionScheduler
from kare.scheduler.manager import SessionManager

__all__ = [
    "CostClass",
    "GlobalBudget",
    "Level",
    "PrioritySpec",
    "ReadyTask",
    "ReasonerTask",
    "SessionLifecycle",
    "SessionManager",
    "SessionQuota",
    "SessionScheduler",
    "SessionStatus",
    "TaskContext",
    "TaskResult",
    "TriggerSpec",
    "on",
    "priority",
]