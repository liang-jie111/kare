"""Agent：会话引擎 + 统一入口（create_agent）。

用户心智模型：
- 只提供角色：Guard / Talker / 后台 ReasonerTask / Tool。
- `create_agent` 内部组装 EventBus / SessionManager，隐藏机制。
- 默认流程：输入 → Guard → Talker → 后台任务（框架驱动）。

**职责划分**：
- **Agent**：对话编排 + 用户入口——一轮 handle 的流转（Guard → 分流 → Talker →
  发布事件），不含会话状态。
- **SessionManager**（kare.scheduler）：会话的唯一持有者——ctx + 每 session
  调度状态 + 生命周期 + 持久化。Agent 只向它取 ctx、委托保存/销毁。

**并发安全**：编排逻辑只接触传入的 ctx（无共享可变状态），不同 session 可同时
handle；共享的只有事件总线与 SessionManager（本身并发安全）。

`handle` 返回 `TurnOutcome`（本轮结果模型，定义见下）。
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from kare.core.context import SessionContext
from kare.core.event import Event, EventBus, EventType
from kare.core.message import Message, Role, Turn
from kare.core.protocols import (
    Guard,
    GuardAction,
    GuardDecision,
    Reasoner,
    Store,
    Talker,
    TalkerResult,
)

logger = logging.getLogger(__name__)


@dataclass
class TurnOutcome:
    """一轮对话的处理结果。"""

    turn: Turn
    guard: GuardDecision
    talker: Optional[TalkerResult] = None
    reply: Message | None = None     # 最终回给用户的消息
    meta: dict[str, Any] = field(default_factory=dict)


class _StaticReasoner(Reasoner):
    """把静态任务列表包装成 Reasoner（用户直接传 background=[...] 时用）。

    任务定义全局共享、无状态；build_tasks 只返回这一份。
    """

    def __init__(self, tasks: list):
        self._tasks = list(tasks)

    def build_tasks(self) -> list:
        return self._tasks


@dataclass
class AgentConfig:
    """Agent 可选配置（有默认值，不传也能跑）。"""

    g_total: int = 100_000      # 全局 token 预算
    g_main: int = 60_000        # 主路预留（Talker 生成）
    tick_interval: float = 1.0  # 后台调度循环 tick 间隔（秒）
    session_runtime_factory: Optional[Callable[[str], dict]] = None
    # 会话运行时附件工厂：每个新会话创建时调用一次（输入 session_id），返回 dict
    # 挂到 ctx.runtime（随会话销毁，不持久化）。框架不解读内容——业务用它给每
    # 会话挂缓存/连接池等运行时对象。None = 不挂载。


class Agent:
    """会话引擎：对话编排 + 用户入口。

    - `handle(session_id, text)`：一轮对话，内部取/建 session 的 ctx 并编排。
    - `get_or_create(session_id)`：取/建 session 的 SessionContext（由 SessionManager 持有）。
    - `start()` / `stop()`：启动/停止后台调度循环（**后台任务需 start() 才跑**）。
    - `tick()`：周期性心跳（HTTP 入口驱动）。

    会话（ctx + 调度状态）由 SessionManager 统一持有，Agent 不另持会话映射。
    """

    def __init__(
        self,
        *,
        guard: Guard,
        talker: Talker,
        reasoner: Reasoner,
        store: Optional[Store] = None,
        event_bus: Optional[EventBus] = None,
        manager=None,             # SessionManager（create_agent 内部构造；未传则自动建）
        session_runtime_factory: Optional[Callable[[str], dict]] = None,
        # 会话运行时附件工厂；仅 manager 未传时用于自建 SessionManager
        clock: Callable[[], float] = None,
    ):
        self.guard = guard
        self.talker = talker
        self.reasoner = reasoner
        if event_bus is None:
            event_bus = EventBus()   # 事件总线：编排发布，SessionManager 订阅
        self.event_bus = event_bus

        # SessionManager 是会话的唯一持有者；未显式传入则自动建（store 一并托管）
        if manager is None:
            from kare.scheduler.quota import GlobalBudget
            from kare.scheduler.manager import SessionManager

            try:
                tasks = list(reasoner.build_tasks())
            except Exception as e:  # noqa: BLE001 - 任务构建失败不致命，退化为纯 Talker
                logger.warning("reasoner.build_tasks failed: %s", e)
                tasks = []
            manager = SessionManager(
                budget=GlobalBudget(),
                tasks=tasks,
                event_bus=event_bus,
                store=store,
                session_runtime_factory=session_runtime_factory,
                clock=clock,
            )
        self.manager = manager
        self._started = False

    # ─────────────────────────────────────────────
    # 对话入口（主路）
    # ─────────────────────────────────────────────
    async def handle(self, session_id: str, user_input_text: str,
                     history: Optional[list[Message]] = None) -> TurnOutcome:
        """一轮对话：取/建 session 的 ctx，交给编排流程，记录总耗时。

        `history`（批接口 / 无状态客户端用）：提供**本轮之前**的对话记录（role/content
        交替的 Message 列表），作为权威历史**重建** ctx.history（覆盖累积），再处理
        `user_input_text` 为本轮输入。不传则沿用会话内累积的 history。
        """
        t0 = time.monotonic()
        ctx = self.manager.get_or_create(session_id).ctx
        if history is not None:
            ctx.seed_history(history)
        outcome = await self._run_turn(ctx, user_input_text)
        outcome.meta["duration_ms"] = int((time.monotonic() - t0) * 1000)
        if ctx.trace is not None:
            ctx.trace["duration_ms"] = outcome.meta["duration_ms"]
        return outcome

    # ─────────────────────────────────────────────
    # 对话编排（每轮流程，半双工）
    # ─────────────────────────────────────────────
    async def _run_turn(self, ctx: SessionContext, user_input_text: str) -> TurnOutcome:
        """一轮编排：Guard / Talker 并行启动 → Guard 阻断 → 发布事件。

        1. 记录用户输入与 Turn
        2. 发布 USER_INPUT：**所有输入**（含短路轮）触摸会话生命周期
        3. Guard 与 Talker **并行启动**，各自计时；Guard 结果可阻断 Talker：
           - 非 PASS → 取消 Talker（blocked_by_guard=True），短路出口
           - PASS → 取 Talker 结果（并行中可能已完成）
        4. 发布 TALKER_RESPONSE_DONE：仅实质轮，SessionManager 推进任务轮次

        耗时写入 TurnOutcome.meta：guard_ms / talker_ms / duration_ms（handle 记录）。
        Guard 与 Talker 并行，故 duration_ms ≈ max(guard_ms, talker_ms) + 少量调度开销；
        短路轮的 talker_ms 是被取消前的运行时长（刻画并行浪费，非用户等待）。
        """
        ctx.turn_index += 1

        # 1. 记录用户输入
        user_msg = Message(role=Role.USER, content=user_input_text)
        turn = Turn(user_message=user_msg, turn_index=ctx.turn_index)
        ctx.current_turn = turn

        # 2. 发布 USER_INPUT：所有输入都触摸生命周期（含短路轮——否则纯 guard
        #    对话中会话会因"无 PASS 轮"按时间老化而过期）
        #    payload 带当前输入 text，供订阅 USER_INPUT 的后台任务读取（框架不解读内容）
        self.event_bus.publish(Event(ctx.session_id, EventType.USER_INPUT,
                                     {"text": user_input_text}))

        # 3. Guard 与 Talker 并行启动（各自计时），Guard 结果可阻断/取消 Talker
        t_talker0 = time.monotonic()
        guard_task = asyncio.create_task(self._timed(self.guard.decide(ctx, user_msg)))
        talker_task = asyncio.create_task(self._timed(self.talker.respond(ctx, user_msg)))

        # 4. 等 Guard；Guard 失败时清理 Talker 再抛出（避免孤立任务）
        try:
            guard_decision, guard_ms = await guard_task
        except BaseException:
            talker_task.cancel()
            with contextlib.suppress(BaseException):
                await talker_task
            raise

        # 5. 按 Guard 信号分流：非 PASS → 丢弃/取消 Talker，短路出口。
        #    Talker 可能已完成（成功/异常），清理路径吞掉其结果，不让它干扰短路回复。
        if guard_decision.action is not GuardAction.PASS:
            talker_task.cancel()
            with contextlib.suppress(BaseException):
                await talker_task
            # talker_ms：Talker 被 Guard 短路取消前的运行时长（含并行完成的路）——
            # 用户等待 = guard_ms，本值刻画的是被浪费的并行工作量，供容量/时延分析
            if (talker_task.done() and not talker_task.cancelled()
                    and talker_task.exception() is None):
                _, talker_ms = talker_task.result()
            else:
                talker_ms = int((time.monotonic() - t_talker0) * 1000)
            reply = Message(role=Role.ASSISTANT, content=guard_decision.message)
            turn.assistant_message = reply
            turn.route = f"guard_{guard_decision.action.value}"
            ctx.record_turn(turn)   # 记录（含短路轮，对话记录完整）
            self._record_trace(ctx, turn, user_input_text, guard_decision, guard_ms,
                               {"route": turn.route, "blocked": True, "ms": talker_ms})
            return TurnOutcome(
                turn=turn, guard=guard_decision, reply=reply,
                meta={"guard_ms": guard_ms, "talker_ms": talker_ms,
                      "blocked_by_guard": True},
            )

        # 6. Talker 结果（并行中已完成，或在此取回）
        talker_result, talker_ms = await talker_task
        turn.assistant_message = talker_result.message
        turn.route = talker_result.route

        # 6. 记录轮次 + 发布 TALKER_RESPONSE_DONE：实质轮完成，SessionManager 推进任务轮次
        #    （轮询任务触发 + 事件驱动任务入队）；短路轮不发布，不推进。
        #    先 record 后 publish：保证后台任务读到的 history 已含当轮。
        ctx.record_turn(turn)
        self._record_trace(ctx, turn, user_input_text, guard_decision, guard_ms,
                           {"route": talker_result.route, "quality_ok": talker_result.quality_ok,
                            "meta": talker_result.meta, "ms": talker_ms})
        self.event_bus.publish(
            Event(ctx.session_id, EventType.TALKER_RESPONSE_DONE,
                  {"route": turn.route}),
        )

        # （持久化由调用方显式 save，不在此处）
        return TurnOutcome(
            turn=turn,
            guard=guard_decision,
            talker=talker_result,
            reply=talker_result.message,
            meta={"guard_ms": guard_ms, "talker_ms": talker_ms},
        )

    @staticmethod
    async def _timed(coro):
        """执行协程并记录墙钟耗时（ms），供轮次耗时统计。"""
        t0 = time.monotonic()
        result = await coro
        return result, int((time.monotonic() - t0) * 1000)

    @staticmethod
    def _record_trace(ctx: SessionContext, turn: Turn, user_text: str,
                      guard_decision, guard_ms: int, talker_trace: dict) -> None:
        """记录最近一轮的处理 trace（单槽覆盖）。

        tasks 为 {启动轮: [结果]} 滑动窗口，由调度器异步追加；agent 每轮覆写时
        只保留上一轮与当前轮（turn_index / turn_index-1），窗口维持为 2。
        """
        prev_tasks = ctx.trace.get("tasks", {}) if ctx.trace else {}
        keep = (turn.turn_index, turn.turn_index - 1)
        prev_tasks = {k: v for k, v in prev_tasks.items() if k in keep}
        ctx.trace = {
            "turn": turn.turn_index,
            "user": user_text,
            "guard": {"action": guard_decision.action.value, "reason": guard_decision.reason,
                      "payload": guard_decision.payload, "ms": guard_ms},
            "talker": talker_trace,
            "tasks": prev_tasks,
        }

    # ─────────────────────────────────────────────
    # SessionContext 访问（会话由 SessionManager 持有）
    # ─────────────────────────────────────────────
    def get_or_create(self, session_id: str) -> SessionContext:
        """取已存在的 session 上下文，否则创建（ctx 由 SessionManager 持有）。"""
        return self.manager.get_or_create(session_id).ctx

    def drop_session(self, session_id: str) -> None:
        """移除 session。落盘与否由调用方先 save 决定。"""
        self.manager.drop_session(session_id)

    # ─────────────────────────────────────────────
    # 持久化（显式，由调用方决定时机）
    # ─────────────────────────────────────────────
    def save(self, session_id: str) -> None:
        """把会话上下文落盘（关会话/心跳时调用）。无 store 时为空操作。"""
        self.manager.save(session_id)

    def save_all(self) -> None:
        """全部落盘（进程关闭时调用）。"""
        self.manager.save_all()

    # ─────────────────────────────────────────────
    # 后台调度循环
    # ─────────────────────────────────────────────
    def start(self) -> None:
        """启动后台调度循环（**后台任务需 start() 才跑**）。"""
        if self._started:
            return
        self._started = True
        self.manager.start()

    async def stop(self) -> None:
        """停止后台调度循环（async：等待循环清理完成）。"""
        self._started = False
        await self.manager.stop()

    # ─────────────────────────────────────────────
    # 周期性心跳（由 HTTP 入口驱动）
    # ─────────────────────────────────────────────
    def tick(self) -> None:
        """推进 SessionManager（生命周期衰减、窗口重算、任务准入、过期清理）。"""
        self.manager.tick()

    def snapshot(self) -> dict:
        """诊断快照（SessionManager 持有会话与预算）。"""
        return self.manager.snapshot()


def create_agent(
    *,
    guard: Guard,
    talker: Talker,
    background: Optional[list] = None,   # 后台 ReasonerTask 列表（用户直接传）
    reasoner: Optional[Reasoner] = None, # 或传 Reasoner 实例（build_tasks 工厂）
    store: Optional[Store] = None,
    config: Optional[AgentConfig] = None,
    clock: Callable[[], float] = None,
    event_bus: Optional[EventBus] = None,   # 共享事件总线（talker 等业务组件 publish 用）
) -> Agent:
    """创建 Agent（统一入口）。

    用户只提供角色（Guard / Talker / 后台任务），框架内部组装：
    EventBus / SessionManager 全部隐藏。

    `event_bus`：可传入**外部创建**的 EventBus，与 talker 等业务组件共享
    （如 KcRagTalker 判 KC 不足时 publish KC_INCOMPLETE）。不传则内部创建。
    """
    from kare.scheduler.quota import GlobalBudget
    from kare.scheduler.manager import SessionManager

    cfg = config or AgentConfig()

    # 1. 事件总线 + 会话管理器（持有 ctx + 调度 + 持久化）
    event_bus = event_bus or EventBus()
    if reasoner is None:
        reasoner = _StaticReasoner(background or [])
    budget = GlobalBudget(g_total=cfg.g_total, g_main=cfg.g_main)
    manager = SessionManager(
        budget=budget,
        tasks=reasoner.build_tasks(),
        event_bus=event_bus,
        tick_interval=cfg.tick_interval,
        store=store,
        session_runtime_factory=cfg.session_runtime_factory,
    )

    # 2. 组装 Agent
    return Agent(
        guard=guard,
        talker=talker,
        reasoner=reasoner,
        manager=manager,
        event_bus=event_bus,
        clock=clock,
    )