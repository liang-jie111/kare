"""触发条件：TriggerSpec。

一个任务何时"醒来"，由四类信号组合：轮次 / 时间 / 事件 / 依赖。语义：
- 轮次与时间用 OR（半双工下时间为补充基准，全双工下为主基准）；
- 事件与依赖任一满足即触发。

**关键**：触发只算"醒来"，不承诺执行——执行由准入层（SessionScheduler）把关。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from kare.core.event import EventKey, EventType


@dataclass
class TriggerSpec:
    """一个任务何时"醒来"。字段均为可选，空 = 永不自发触发（仅由外部显式入队）。"""

    every_n_turns: int | None = None       # 轮次触发：每 N 轮
    every_m_seconds: float | None = None   # 时间触发：距上次 ≥ M 秒
    on_events: frozenset[EventKey] = field(default_factory=frozenset)  # 事件触发
    requires_ready: frozenset[str] = field(default_factory=frozenset)   # 依赖上游任务

    def should_fire(
        self,
        turn: int,
        now: float,
        fired_turn: int,
        fired_at: float,
        recent_events: frozenset[EventType],
        upstream_ready: frozenset[str],
    ) -> bool:
        """判断是否该触发。

        Args:
            turn: 当前轮次
            now: 当前时间（单调时钟秒）
            fired_turn / fired_at: 本任务上次触发状态
            recent_events: 当前累积的事件（本轮内）
            upstream_ready: 本次已产出/就绪的上游任务 id 集合
        """
        # 轮次触发（半双工主基准）
        if self.every_n_turns is not None and (turn - fired_turn) >= self.every_n_turns:
            return True
        # 时间触发（半双工补充基准 / 全双工主基准）
        if self.every_m_seconds is not None and (now - fired_at) >= self.every_m_seconds:
            return True
        # 事件触发
        if self.on_events and (self.on_events & recent_events):
            return True
        # 依赖触发
        if self.requires_ready and self.requires_ready <= upstream_ready:
            return True
        return False


def on(*events: EventKey, every_n_turns: int | None = None,
       every_m_seconds: float | None = None, requires_ready=()) -> Any:
    """**类装饰器**：声明任务触发条件（TriggerSpec，设置 `cls.trigger`）。

        @on(EventType.USER_INPUT, every_n_turns=1)
        class ExtractFactsTask(ReasonerTask):
            async def run(self, ctx): ...

    多条件 OR 语义：任一满足即"醒来"（事件 / 轮次 / 时间 / 依赖）。
    需要动态（实例级）触发时，仍可在 `__init__` 里 `self.trigger = TriggerSpec(...)` 覆盖。

    **可叠加**：多个 `@on` 时**合并**（事件/依赖求并集，标量字段后者覆盖），
    不会互相覆盖：
        @on(EventType.USER_INPUT)
        @on(EventType.TALKER_RESPONSE_DONE)
    """
    new_spec = TriggerSpec(
        on_events=frozenset(events),
        every_n_turns=every_n_turns,
        every_m_seconds=every_m_seconds,
        requires_ready=frozenset(requires_ready),
    )

    def deco(cls):
        existing = getattr(cls, "trigger", None)
        if existing is None:
            cls.trigger = new_spec
        else:
            cls.trigger = TriggerSpec(
                on_events=existing.on_events | new_spec.on_events,
                every_n_turns=(new_spec.every_n_turns
                               if new_spec.every_n_turns is not None
                               else existing.every_n_turns),
                every_m_seconds=(new_spec.every_m_seconds
                                 if new_spec.every_m_seconds is not None
                                 else existing.every_m_seconds),
                requires_ready=existing.requires_ready | new_spec.requires_ready,
            )
        return cls

    return deco