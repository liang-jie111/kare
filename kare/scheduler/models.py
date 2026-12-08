"""基础模型：枚举与就绪队列项。

调度器的数据类型定义：成本量级、预算档位、生命周期状态、
触发事件，以及就绪队列项。这些都是准入与调度用到的元信息。

注意：这里只有**调度相关**的属性（成本/优先级/同步/触发）。
业务分组（如"状态维护组/增益组"）不属于调度器职责，由业务层定义。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kare.scheduler.task import ReasonerTask


class CostClass(Enum):
    """成本量级，映射到预估 token 区间（准入估算用）。"""

    LOW = "low"      # ~几百 token：A1/A2/A3/B3/C2
    MED = "med"      # ~1-2k：A3/B1/C1
    HIGH = "high"    # ~几 k：B2/D2


# 每量级的默认预估 token（精估时被"输入+上次实际输出"覆盖，这里只作兜底）
# 注意：不能放在 Enum 类体内（dict 会被 Enum 元类当成枚举成员），放模块级。
COST_DEFAULT_TOKENS: dict[CostClass, int] = {
    CostClass.LOW: 500,
    CostClass.MED: 1500,
    CostClass.HIGH: 4000,
}


class Level(Enum):
    """单任务预算档位（降级阶梯）。"""

    L0 = 0  # 完整深推
    L1 = 1  # 轻量版（如 B2 → 只跑 A1）
    L2 = 2  # 仅事实抽取（A1）
    L3 = 3  # 暂停 / 推迟（留就绪队列）


class SessionStatus(Enum):
    """session 生命周期状态。"""

    ACTIVE = "active"
    IDLE = "idle"
    STALE = "stale"
    EXPIRED = "expired"


@dataclass
class ReadyTask:
    """就绪队列项：一个已触发、等待准入执行的任务。"""

    task: "ReasonerTask"
    est_cost: int = 0
    aged: int = 0          # 被推迟次数（防饥饿：连续被挤掉后强制准入）
    wake_event: str = ""   # 触发它的事件（诊断用）
    enqueued_at: float = 0.0  # 入队时间（aging / 诊断）
    event_payload: dict | None = None  # 触发事件的事件负载（延迟到准入仍保留）

    # 方便调试的表示
    def __repr__(self) -> str:  # pragma: no cover - 仅调试
        return f"<ReadyTask {self.task.task_id} prio={self.task.priority_spec.base_priority} est={self.est_cost} aged={self.aged}>"