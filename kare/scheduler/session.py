"""每 session 调度器与生命周期。

核心两部分：
- SessionLifecycle：session 状态机（active→idle→stale→expired），
  决定 Reasoner 是否继续为这个 session 跑。
- SessionScheduler：准入层——维护就绪队列、按优先级仲裁、降级、防饥饿，
  处理同步 D 任务特例，并在任务完成后做真实记账校准。

调度器只操纵 `ReasonerTask` 抽象，不感知具体任务逻辑。
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Callable, Optional

from kare.core.event import EventKey, EventType
from kare.scheduler.models import (
    Level,
    ReadyTask,
    SessionStatus,
)
from kare.scheduler.quota import GlobalBudget, SessionQuota
from kare.scheduler.task import ReasonerTask, TaskContext, TaskResult
from kare.scheduler.trigger import TriggerSpec

# ---- 生命周期阈值（单位秒）----
T_IDLE: float = 60.0
T_STALE: float = 600.0
T_TTL: float = 1800.0
# 防饥饿：任务被连续推迟达到此阈值后强制准入
AGING_THRESHOLD: int = 5


@dataclass
class SessionLifecycle:
    """session 活跃度状态机：无输入时长决定 Reasoner 档位。"""

    last_input_at: float = 0.0
    clock: Callable[[], float] = time.monotonic

    def __post_init__(self) -> None:
        # 初始化时应记为"当前活跃"；用注入时钟（与后续 touch 一致）
        if self.last_input_at == 0.0:
            self.last_input_at = self.clock()

    def touch(self, now: float) -> None:
        """用户输入到达时刷新。"""
        self.last_input_at = now

    def update(self, now: float) -> SessionStatus:
        idle_s = now - self.last_input_at
        if idle_s > T_TTL:
            return SessionStatus.EXPIRED
        if idle_s > T_STALE:
            return SessionStatus.STALE
        if idle_s > T_IDLE:
            return SessionStatus.IDLE
        return SessionStatus.ACTIVE


class SessionScheduler:
    """一个 session 内的 Reasoner 任务调度器。

    **只持有本 session 的任务与状态**：
    - `tasks`：本 session 的任务引用列表（任务实例全局共享、无状态，这里只持引用）
    - 触发记账 `_last_fired` / 就绪队列 / 在跑任务 / 配额全部 per-session
    - 不依赖全局 registry——触发判定遍历本 session 任务，事件订阅也是本 session 的
    """

    def __init__(
        self,
        session_id: str,
        tasks: list["ReasonerTask"],
        global_budget: GlobalBudget,
        llm=None,
        ctx=None,                        # 业务 SessionContext（SessionManager 持有）
        clock: Callable[[], float] = time.monotonic,
    ):
        self.session_id = session_id
        self.global_budget = global_budget
        self.llm = llm
        self.ctx = ctx
        self.clock = clock

        # 本 session 的任务：task_id -> task（只持引用，任务无状态全局共享）
        self._tasks: dict[str, "ReasonerTask"] = {t.task_id: t for t in tasks}
        # 事件订阅索引：EventKey（内置枚举或业务自定义字符串）-> [task_id, ...]
        self._event_tasks: dict[EventKey, list[str]] = {}
        for t in tasks:
            spec = getattr(t, "trigger", None)
            if spec is not None:
                for ev in getattr(spec, "on_events", ()):
                    self._event_tasks.setdefault(ev, []).append(t.task_id)

        self.quota = SessionQuota(session_id=session_id)
        self.lifecycle = SessionLifecycle(clock=self.clock)
        self.status: SessionStatus = SessionStatus.ACTIVE

        self.ready_queue: list[ReadyTask] = []
        self._running: dict[str, asyncio.Task] = {}   # task_id -> 在跑协程
        self._recent_events: frozenset[EventType] = frozenset()
        self._turn: int = 0                            # 当前轮次（tick 推进）
        # 触发记账：task_id -> (last_turn, last_time)。任务无状态，触发状态由调度器持有。
        self._last_fired: dict[str, tuple[int, float]] = {}

    @property
    def turn(self) -> int:
        """当前轮次（由 tick 推进）。"""
        return self._turn

    def _task_by_id(self, task_id: str) -> Optional["ReasonerTask"]:
        """取本 session 的任务（只查本 session 的映射，不碰全局）。"""
        return self._tasks.get(task_id)

    # ==================== 输入侧 ====================

    def on_input(self) -> None:
        """用户输入到达：刷新生命周期。"""
        now = self.clock()
        self.lifecycle.touch(now)
        self.status = SessionStatus.ACTIVE

    def on_event(self, ev: EventType, payload: dict | None = None) -> None:
        """事件驱动任务入队（B1/C1/C2/D1/D2）。轮询任务由 tick 周期入队。

        事件任务入队后立即尝试准入（无需等下一次 tick），保证事件驱动实时性。
        `payload` 为事件负载（可选），随任务传入：存入 ReadyTask，准入时注入
        TaskContext.event_payload，任务 run 时经 `ctx.event_payload` 读取。
        """
        now = self.clock()
        self._recent_events = self._recent_events | {ev}
        # 只查本 session 订阅该事件的任务（不碰全局）
        for task_id in self._event_tasks.get(ev, []):
            task = self._task_by_id(task_id)
            if task is None:
                continue
            if task.priority_spec.sync:
                self._try_run_sync(task, now, payload=payload)
            else:
                self._enqueue(task, now, payload=payload)
        self._admit_all(now)

    # ==================== 主循环 ====================

    def tick(self, turn: int) -> None:
        """周期心跳（半双工按轮 / 全双工按时间触发）。"""
        now = self.clock()
        self._turn = turn
        self.status = self.lifecycle.update(now)
        if self.status not in (SessionStatus.ACTIVE, SessionStatus.IDLE):
            self._drain_sync_budget()
            return  # stale/expired → 停止调度

        # 1. 轮询任务入队（每轮 / 节流）——遍历本 session 任务
        upstream_ready = frozenset(self._running.keys())
        for task in self._tasks.values():
            spec = getattr(task, "trigger", None)
            if spec is None:
                continue
            if spec.every_n_turns is None and spec.every_m_seconds is None:
                continue  # 非轮询任务（纯事件/依赖驱动），由 on_event 触发
            last_turn, last_at = self._last_fired.get(task.task_id, (0, 0.0))
            if spec.should_fire(
                turn, now, last_turn, last_at,
                self._recent_events, upstream_ready,
            ):
                self._enqueue(task, now)

        # 2. 准入仲裁
        self._admit_all(now)
        self._recent_events = frozenset()

    # ==================== 就绪队列 ====================

    def _enqueue(self, task: ReasonerTask, now: float, payload: dict | None = None) -> None:
        if any(r.task.task_id == task.task_id for r in self.ready_queue):
            return  # 去重：同任务已在队列
        if task.task_id in self._running:
            return  # 正在跑，不再入队
        est = task.estimate_cost(self._ctx(task))
        self.ready_queue.append(ReadyTask(task=task, est_cost=est, enqueued_at=now,
                                          event_payload=payload))
        self.ready_queue.sort(key=lambda r: (r.task.priority_spec.base_priority, -r.aged))

    # ==================== 准入仲裁 ====================

    def _admit_all(self, now: float) -> None:
        kept: list[ReadyTask] = []
        for r in self.ready_queue:
            level, forced = self._decide_level(r)
            if level is Level.L3:
                r.aged += 1          # 推迟 + aging
                kept.append(r)
                continue
            if self._admit(r, level, now, forced=forced):
                continue              # 已发起执行，出队
            kept.append(r)            # 预算不足未放行，留队等下次
        self.ready_queue = kept

    def _decide_level(self, r: ReadyTask) -> tuple[Level, bool]:
        """降级判定：任务该跑哪个档位 + 是否强制准入。

        只做档位判定，不预留预算——真正预留/双检查在 `_admit` 里做。
        返回 (level, forced)：forced=True 表示防饥饿强制准入（绕过预算）。
        """
        task = r.task
        ctx = self._ctx(task)
        est = task.estimate_cost(ctx)
        # 防饥饿阈值：任务可经 @priority(aging_threshold=N) 覆盖全局 AGING_THRESHOLD
        threshold = (task.priority_spec.aging_threshold
                     if task.priority_spec.aging_threshold is not None else AGING_THRESHOLD)
        # 被推迟超阈值 → 强制准入（预算再紧也跑降级版 L1）
        if r.aged >= threshold:
            return (Level.L0, True) if self.quota.can(est) else (Level.L1, True)
        if self.quota.can(est):
            return (Level.L0, False)
        if self.quota.can(task.degraded_cost(ctx)):
            return (Level.L1, False)
        return (Level.L3, False)

    def _admit(self, r: ReadyTask, level: Level, now: float, forced: bool = False) -> bool:
        """真正发起执行。返回 True = 已放行（任务异步在跑）。

        forced=True（防饥饿强制准入）：只查 session 配额，绕过全局预算——
        保证被饿死的任务最终能跑一次，代价是可能让全局预算瞬时超支，
        由下一窗口的 overrun 反哺兜底。
        """
        task = r.task
        ctx = self._ctx(task, event_payload=r.event_payload)   # 事件负载随准入注入
        # 按档位取成本：L0 用完整估，L1 用降级成本（强制准入时预算紧也能过）
        est = (
            task.estimate_cost(ctx)
            if level is Level.L0
            else task.degraded_cost(ctx)
        )

        # 双检查：session 配额 + 全局预算
        # forced（防饥饿）：绕过两者，允许超支（由下一窗口 overrun 反哺兜底）
        if not forced:
            if not self.quota.try_reserve(est):
                return False
            if not self.global_budget.try_reserve(est):
                self.quota.refund(est)
                return False

        self._mark_fired(task.task_id, ctx.turn, now)
        coro = self._run_task(task, ctx, est, level, forced=forced)
        self._running[task.task_id] = self._spawn(coro)
        return True

    @staticmethod
    def _spawn(coro) -> asyncio.Task:
        """在正确的 event loop 上创建任务。

        tick 可能在异步上下文（有 running loop）或测试的 run_until_complete 中调用，
        统一兜底：优先 running loop，否则当前事件循环。
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = asyncio.get_event_loop()
        return loop.create_task(coro)

    async def _run_task(self, task: ReasonerTask, ctx: TaskContext, est: int, level: Level, forced: bool = False, sync: bool = False) -> None:
        # 启动瞬间的对话轮（= 任务归属轮），供 trace 按轮分组；完成轮可能已推进
        start_turn = self.ctx.turn_index if self.ctx is not None else self._turn
        try:
            if level is Level.L0:
                result = await task.run(ctx)
            else:
                result = task.degrade(ctx) if callable(task.degrade) else None
                if result is None:
                    result = await task.run(ctx)
                elif asyncio.iscoroutine(result):   # async degrade → await（同步 degrade 不受影响）
                    result = await result
            # 执行后记账校准：用真实 usage 覆盖准入时的预估值
            actual = getattr(result, "actual_tokens", 0) or 0
            if forced:
                self.quota.charge_consumed(actual)          # 绕过预算：只记账
            elif sync:
                self.quota.charge_actual_sync(actual, est)  # 释放 sync 预留
                self.global_budget.charge_actual(actual, est)
            else:
                self.quota.charge_actual(actual, est)       # 释放普通预留
                self.global_budget.charge_actual(actual, est)
            # 追加到最近一轮 trace（/debug 用）
            self._record_task_trace(start_turn, result)
        except asyncio.CancelledError:
            # 被抢占取消：释放预留后必须重抛，否则吞掉取消信号、抢占失效。
            # `not forced` 同时包住 session 与 global 两层 refund——准入时 `if not forced:`
            # 也同时跳过两层 try_reserve，故 forced 时 session 层同样未预留，refund 会扣到不存在的预留。
            if not forced:
                if sync:
                    self.quota.refund_sync(est)
                else:
                    self.quota.refund(est)
                self.global_budget.refund(est)
            raise
        except Exception as e:  # noqa: BLE001 - 后台任务异常不扩散
            if not forced:
                if sync:
                    self.quota.refund_sync(est)
                else:
                    self.quota.refund(est)
                self.global_budget.refund(est)
        finally:
            self._running.pop(task.task_id, None)

    def _record_task_trace(self, turn: int, result: TaskResult) -> None:
        """把任务结果追加到 ctx.trace.tasks（{启动轮: [结果]}，滑动窗口只存最近两轮）。

        `turn` 为任务启动瞬间的对话轮（见 `_run_task` 首行快照）。写入后剔除
        「key < turn-1」的旧轮；消费方读 `tasks[当前 trace 轮 - 1]` 拿到上一轮结果。
        """
        if self.ctx is None:
            return
        tr = self.ctx.trace
        if tr is None:
            tr = self.ctx.trace = {"turn": turn}
        tasks = tr.setdefault("tasks", {})
        tasks.setdefault(turn, []).append({
            "task_id": result.task_id,
            "level": getattr(result.level, "value", str(result.level)),
            "tokens": result.actual_tokens,
            "outputs": result.outputs,
            "error": result.error,
        })
        for k in list(tasks.keys()):
            if k < turn - 1:
                del tasks[k]

    # ==================== 同步 D 特例 ====================

    def _try_run_sync(self, task: ReasonerTask, now: float, payload: dict | None = None) -> bool:
        """D 组：预留 + 抢占 + 兜底。返回是否真正执行。"""
        ctx = self._ctx(task, event_payload=payload)
        est = task.estimate_cost(ctx)

        # ① 预留池
        if self.quota.try_reserve_sync(est):
            if self.global_budget.try_reserve(est):
                self._mark_fired(task.task_id, ctx.turn, now)
                self._running[task.task_id] = self._spawn(
                    self._run_task(task, ctx, est, Level.L0, sync=True))
                return True
            self.quota.refund_sync(est)   # 全局失败 → 回滚 sync 预留

        # ② 抢占：暂停本 session 低优任务，绕过预算执行
        if self._preempt_for(task, est):
            self._mark_fired(task.task_id, ctx.turn, now)
            self._running[task.task_id] = self._spawn(
                self._run_task(task, ctx, est, Level.L0, forced=True))
            return True

        # ③ 兜底：诚实出口（由调用方决定）
        return False

    def _preempt_for(self, task: ReasonerTask, est: int) -> bool:
        """尝试暂停一个正在跑的低优任务，把配额让给 D。"""
        for tid, running in sorted(
            self._running.items(),
            key=lambda kv: (self._task_by_id(kv[0]).priority_spec.base_priority
                            if self._task_by_id(kv[0]) else 9,),
        ):
            running_task = self._task_by_id(tid)
            if running_task is None or running_task.priority_spec.base_priority >= task.priority_spec.base_priority:
                continue
            # 暂存当前任务的配额，让位给 D
            self._running.pop(tid, None)
            running.cancel()  # 请求取消（在自然检查点生效）
            return True
        return False

    def _drain_sync_budget(self) -> None:
        """session 进入 stale/expired：清空预留，释放配额。"""
        self.quota.reserved = 0
        self.quota.sync_reserved = 0

    # ==================== 工具 ====================

    def _last_fired_of(self, task_id: str) -> tuple[int, float]:
        """读某任务的触发记账（无则返回 (0, 0.0)）。"""
        return self._last_fired.get(task_id, (0, 0.0))

    def _mark_fired(self, task_id: str, turn: int, now: float) -> None:
        """记录任务已触发（调度器持有触发状态，任务本身无状态）。"""
        self._last_fired[task_id] = (turn, now)

    def _ctx(self, task: ReasonerTask, event_payload: dict | None = None) -> TaskContext:
        return TaskContext(
            session_id=self.session_id,
            turn=self._turn,
            now=self.clock(),
            memory=self.ctx,
            llm=self.llm,
            history=tuple(getattr(self.ctx, "history", ()) or ()),
            recent_events=self._recent_events,
            event_payload=event_payload,
            upstream_ready=frozenset(self._running.keys()),
        )