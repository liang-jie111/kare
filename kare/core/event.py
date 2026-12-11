"""事件通道与事件类型。

事件是 Session（业务层）与 Scheduler（调度层）之间的解耦媒介：
- Session 侧发布事件（用户输入、Talker 响应完成等），不直接调用调度器；
- Scheduler 侧消费事件，路由到对应 session 的任务触发。
事件总是携带 `session_id`，确保路由到正确的 session。

**EventBus 是纯通道**：只负责传输（入队/出队/确认），不含任何调度逻辑。
消费循环由消费者（SessionManager）自己拥有——它从队列取事件、处理、
`task_done()` 确认。职责：EventBus 管传输，Scheduler 管调度。
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Union

logger = logging.getLogger(__name__)


class EventType(Enum):
    """触发事件：用户输入 / Talker 响应完成 / RAG 完成 / KC 判不完备 / wait rule 命中。"""

    USER_INPUT = "user_input"                    # 用户输入到达
    TALKER_RESPONSE_DONE = "talker_response_done"  # Talker 响应完成（B1 反思依赖）
    RAG_DONE = "rag_done"                        # Talker 走 RAG 完成（C1 依赖）
    KC_INCOMPLETE = "kc_incomplete"              # C1 判不完备（C2 依赖）
    WAIT_RULE_HIT = "wait_rule_hit"              # wait rule 命中（D1/D2 依赖）


# 事件类型标识：内置 Enum（类型安全）或业务自定义字符串（可扩展、可序列化）。
# 业务自定义事件直接 publish 字符串即可，无需改框架枚举。
# 注：不用 `EventType | str`（PEP 604），需兼容 Python 3.9 运行时赋值。
EventKey = Union[EventType, str]


@dataclass
class Event:
    """一条事件：session 归属 + 类型 + 负载。

    生命周期：publish 入队 → 消费者 get 取出 → 处理 → task_done 确认出队。
    事件是"信号"，触发任务入队后使命即完成；任务执行有独立生命周期。
    """

    session_id: str
    event_type: EventKey
    payload: dict[str, Any] = field(default_factory=dict)


class EventBus:
    """事件通道（纯传输，无调度逻辑）。

    - `publish(event)`：入队，立即返回（fire-and-forget）。
    - `get_nowait()` / `get()`：消费者取事件。
    - `task_done()`：消费者处理完成后确认（出队）。
    - 消费循环由消费者（SessionManager）拥有，本类不含调度。
    """

    def __init__(self, maxsize: int = 0) -> None:
        self._queue: asyncio.Queue[Event] = asyncio.Queue(maxsize=maxsize)

    # ---- 入队（发布者）----
    def publish(self, event: Event) -> None:
        """发布事件：入队立即返回。消费者在后台取事件处理。"""
        try:
            self._queue.put_nowait(event)
        except asyncio.QueueFull:
            logger.warning("event bus queue full, dropping event: %s", event.event_type)

    # ---- 出队（消费者）----
    def get_nowait(self) -> Event:
        """非阻塞取事件；队列空抛 QueueEmpty。"""
        return self._queue.get_nowait()

    async def get(self) -> Event:
        """阻塞取事件。"""
        return await self._queue.get()

    def task_done(self) -> None:
        """标记一个事件已处理完成（消费循环在 handler 完成后调用）。

        注意它**不认事件类型**：这是 asyncio.Queue 的"未完成计数减一"语义，
        确认的是**当前消费者最近一次 `get()`/`get_nowait()` 取出的那条事件**
        （即 scheduler/manager.py 里 `_on_event(event)` 处理完的那条，任何事件
        类型都一样），而不是 `EventType` 里的某个特定事件。因此必须与 `get()`
        一一配对：先 get 再 task_done，且每条取出的只能确认一次，否则
        `task_done()` 会抛 ValueError（get 与 task_done 次数不匹配）。
        """
        self._queue.task_done()

    # ---- 诊断 ----
    def pending_count(self) -> int:
        """队列中待处理事件数（诊断用）。"""
        return self._queue.qsize()

    def snapshot(self) -> dict[str, int]:
        """诊断：待处理事件数。"""
        return {"pending": self._queue.qsize()}