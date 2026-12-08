"""准入/成本元信息：PrioritySpec + @priority 装饰器（与 trigger.py 对称）。

TriggerSpec 管"何时醒来"，本模块管"怎么被准入/花多少"：
- 基线档位（base_priority）
- 是否同步任务（sync，用户正等着时走预留池）
- 成本档位（cost_class，准入精估用）
- 防饥饿阈值（aging_threshold，被推迟多少次后强制准入；可覆盖全局）

**像 trigger 一样只设 spec**：`@priority` 只写 `cls.priority_spec`。
调度器/成本估算统一从 `task.priority_spec` 读取；task 不再持有
`priority / sync / cost_class` 类属性（ReasonerTask 基类给默认 PrioritySpec）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from kare.scheduler.models import CostClass


@dataclass
class PrioritySpec:
    """任务准入/成本元信息（与 TriggerSpec 互补）。

    字段：
    - `base_priority`：基线档位 1..4（越大越优先）
    - `sync`：同步任务（wait rule 命中时用户正等着，走预留池）
    - `cost_class`：成本档位（estimate_cost 精估）
    - `aging_threshold`：防饥饿阈值（被推迟多少次后强制准入；None=用全局 AGING_THRESHOLD）
    """

    base_priority: int = 3
    sync: bool = False
    cost_class: CostClass = CostClass.LOW
    aging_threshold: int | None = None


def priority(base: int = 3, *, sync: bool = False,
             cost_class: CostClass = CostClass.LOW,
             aging_threshold: int | None = None) -> Any:
    """**类装饰器**：声明任务准入/成本元信息（PrioritySpec，只设 `cls.priority_spec`）。

        @priority(base=2, cost_class=CostClass.HIGH, aging_threshold=1)
        class UrgentTask(ReasonerTask):
            ...
    """
    spec = PrioritySpec(
        base_priority=base, sync=sync, cost_class=cost_class,
        aging_threshold=aging_threshold,
    )

    def deco(cls):
        cls.priority_spec = spec
        return cls

    return deco