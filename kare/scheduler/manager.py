"""会话管理器（SessionManager）。

跨 session 的**会话运行时管理者**——统一持有 SessionContext、每 session 的
SessionScheduler、全局预算、后台常驻循环、生命周期与过期清理。
会话的 ctx 与调度状态在这里同生共死（一个 dict，单一真相源），不会出现
ctx 与调度状态分离（Agent 不再另持一份会话映射）。
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from typing import Callable, Optional

from kare.core.context import SessionContext
from kare.core.event import EventType
from kare.scheduler.models import SessionStatus
from kare.scheduler.quota import GlobalBudget
from kare.scheduler.session import SessionScheduler
from kare.scheduler.task import ReasonerTask

# 窗口时长（配额重算周期）
WINDOW_SECONDS: float = 60.0


class SessionManager:
    """跨 session 协调：会话上下文 + 事件订阅 + 后台常驻循环 + 生命周期 + 过期清理。

    **会话的唯一持有者**：session_id → SessionScheduler（其 `.ctx` 即业务
    SessionContext）。ctx 与调度状态同生共死：
    - 创建：从 store 恢复（跨重启）或新建 SessionContext
    - 过期：save（若配 store）后原子释放
    因此不存在"Agent 觉得会话还在、调度器已经清掉"的僵尸会话。

    任务定义（tasks）全局一份（来自 reasoner.build_tasks，无状态可共享）；
    每个 session 的 SessionScheduler 只持这些任务的**引用**，触发/记账/队列全
    per-session，因此 SessionScheduler 不依赖全局索引，避免跨 session 交叉。

    **后台常驻**：订阅 event bus，事件到达即路由到对应 session；`start()` 启动
    后台循环（定时 tick：轮询任务、窗口重算、生命周期、过期清理）。
    """

    def __init__(
        self,
        budget: GlobalBudget,
        tasks: list["ReasonerTask"],
        event_bus=None,                  # kare.core.event.EventBus（可选，事件驱动）
        tick_interval: float = 1.0,      # 后台循环 tick 间隔（秒）
        store=None,                      # kare.core.Store（可选：ctx load/save 后端）
        session_runtime_factory: Optional[Callable[[str], dict]] = None,
        # 会话运行时附件工厂：每个新会话创建时调用一次（输入 session_id），返回
        # dict 挂到 ctx.runtime（随会话销毁，不持久化）。框架不解读内容——业务用
        # 它给每会话挂缓存/连接池等运行时对象。
        clock: Optional[Callable[[], float]] = None,
    ):
        self.budget = budget
        self.tasks = tasks              # 任务定义池（全局共享，无状态）
        self.event_bus = event_bus
        self.tick_interval = tick_interval
        self.store = store
        self.session_runtime_factory = session_runtime_factory
        self.clock = clock or time.monotonic   # None 兜底：默认单调时钟
        self.sessions: dict[str, SessionScheduler] = {}   # 唯一真相源
        self._window_start = self.clock()
        self.llm = None

        # 后台循环 task（start() 时创建）
        self._loop_task = None
        self._running = False

    # ---- 事件处理（由后台消费循环调用，EventBus 只是纯通道）----
    async def _on_event(self, event) -> None:
        """统一事件处理：按 event.event_type 路由到对应 session。

        - USER_INPUT：触摸生命周期（**所有输入**，含短路轮）+ 触发订阅 USER_INPUT 的任务
        - TALKER_RESPONSE_DONE：推进任务轮次（读 ctx.turn_index，与 Agent 单计数）+ 事件驱动任务
        - 其他：事件驱动任务入队

        事件由 EventBus 的消费循环（后台 task）串行调用，与定时 tick 同上下文。
        """
        sched = self.sessions.get(event.session_id)
        if sched is None:
            return  # session 未激活，忽略事件
        ev = event.event_type
        if ev is EventType.USER_INPUT:
            sched.on_input()
            sched.on_event(ev, event.payload)   # 订阅 USER_INPUT 的任务在输入到达即触发
        elif ev is EventType.TALKER_RESPONSE_DONE:
            sched.tick(getattr(sched.ctx, "turn_index", sched.turn + 1))
            sched.on_event(ev, event.payload)
        else:
            sched.on_event(ev, event.payload)

    # ---- 后台常驻循环 ----
    def start(self) -> None:
        """启动后台循环（asyncio task，寄生宿主 loop）。

        同一后台 task 串行执行：事件消费（从 EventBus 取 → 处理 → 确认）+ 定时 tick。
        所有调度决策发生在调度器自己的执行上下文，避免多发布者并发竞态。
        """
        if self._running:
            return
        self._running = True
        self._loop_task = asyncio.get_event_loop().create_task(self._run())

    async def _run(self) -> None:
        """常驻循环：**阻塞式等待事件**（到达立即处理）+ 定时 tick。

        事件生命周期：get 取出 → _on_event 处理（路由+触发任务）→ task_done 确认出队。

        用 `wait_for(get, timeout)` 而非"轮询空队列再 sleep"：事件发布间隙循环是
        阻塞在队列上，不会像轮询那样"消费一批后 sleep 睡着、错过间隙里新发布的事件"
        （该竞态在 Guard/Talker 并行后会暴露）。超时才走定时 tick。

        **周期 tick 防饿死**：若某 session 事件持续到达，wait_for 永不超时，
        定时 tick 会被饿死（跨 session 拖累时间触发任务 / 生命周期 / 预算窗口）。
        因此事件处理间隙按 `now - last_tick` 强制周期 tick，不依赖"无事件超时"。
        """
        last_tick = self.clock()
        while self._running:
            if self.event_bus is not None:
                try:
                    event = await asyncio.wait_for(
                        self.event_bus.get(), timeout=self.tick_interval
                    )
                except asyncio.TimeoutError:
                    self._safe_tick()
                    last_tick = self.clock()
                    continue
                try:
                    await self._on_event(event)
                except Exception:  # noqa: BLE001 - 单事件异常不扩散
                    import logging
                    logging.getLogger(__name__).exception("event handler failed")
                finally:
                    self.event_bus.task_done()   # 处理完成确认，事件出队
                # 事件持续到达也保证周期 tick（不被事件流饿死）
                now = self.clock()
                if now - last_tick >= self.tick_interval:
                    self._safe_tick()
                    last_tick = now
            else:
                self._safe_tick()
                await asyncio.sleep(self.tick_interval)

    def _safe_tick(self) -> None:
        """定时 tick（轮询任务、窗口重算、生命周期、过期清理），异常不致命。"""
        try:
            self.tick()
        except Exception:  # noqa: BLE001 - 后台循环异常不致命，继续
            import logging
            logging.getLogger(__name__).exception("session manager tick failed")

    async def stop(self) -> None:
        """停止后台循环并等待其清理完成（避免取消的 wait_for 残留 pending future）。"""
        self._running = False
        task = self._loop_task
        self._loop_task = None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    # ---- session 管理（ctx 与调度状态统一在此创建/销毁）----
    def create_session(self, session_id: str, llm=None) -> SessionScheduler:
        """创建 session：从 store 恢复 ctx（不存在则新建），并建 SessionScheduler。

        恢复路径同样经此 → ctx.runtime 无条件覆盖为全新附件（不跨进程复活）。
        """
        ctx = self._load_or_new(session_id)
        ctx.runtime = dict(self.session_runtime_factory(session_id)) \
            if self.session_runtime_factory else {}
        sched = SessionScheduler(
            session_id=session_id,
            tasks=self.tasks,           # 本 session 持任务引用（无状态共享）
            global_budget=self.budget,
            llm=llm or self.llm,
            ctx=ctx,
            clock=self.clock,
        )
        # 首次创建即初始化配额（否则 tick 准入因 quota=0 全部失败）
        sched.quota.weight = sched.quota.active * sched.quota.priority
        sched.quota.recompute(self.budget.g_reason)
        self.sessions[session_id] = sched
        return sched

    def get_or_create(self, session_id: str, llm=None) -> SessionScheduler:
        """取 session（**内存 map**），未命中才创建。

        日常 get 只查 map、不碰 store；store 只在创建（首次/跨重启恢复）时 load。
        """
        sched = self.sessions.get(session_id)
        if sched is None:
            sched = self.create_session(session_id, llm=llm)
        return sched

    def drop_session(self, session_id: str) -> None:
        """移除 session（显式）。落盘与否由调用方先 save 决定。"""
        self.sessions.pop(session_id, None)

    # ---- 持久化（显式，由调用方决定时机；过期清理会自动 save）----
    def save(self, session_id: str) -> None:
        """把 session 上下文落盘（关会话/心跳时调用）。无 store 时为空操作。"""
        sched = self.sessions.get(session_id)
        if sched is None:
            return
        if self.store is not None:
            self.store.save(sched.ctx)

    def save_all(self) -> None:
        """全部落盘（进程关闭时调用）。"""
        for sid in list(self.sessions):
            self.save(sid)

    # ---- 输入 / 事件转发 ----
    def on_input(self, session_id: str) -> None:
        sched = self.get_or_create(session_id)
        sched.on_input()

    def on_event(self, session_id: str, ev: EventType) -> None:
        sched = self.get_or_create(session_id)
        sched.on_event(ev)

    # ---- 周期心跳 ----
    def tick(self, turn_map: dict[str, int] | None = None) -> None:
        """全局心跳：
        1. 每窗口重算预算与各 session 权重；
        2. 各 session tick（触发/准入/生命周期）；
        3. 清理 expired session（save 后释放）。
        """
        now = self.clock()
        # 窗口重算
        if now - self._window_start >= WINDOW_SECONDS:
            self._recompute_window()
            self._window_start = now

        turn_map = turn_map or {}
        for sid, sched in list(self.sessions.items()):
            sched.tick(turn_map.get(sid, sched.turn))
            if sched.status in (SessionStatus.EXPIRED,):
                self._cleanup_session(sid)

    def _recompute_window(self) -> None:
        """每窗口按权重分摊 g_reason，α 反哺超额 session。"""
        active_sessions = [
            s for s in self.sessions.values()
            if s.status in (SessionStatus.ACTIVE, SessionStatus.IDLE)
        ]
        if not active_sessions:
            return
        # 权重 = active × priority × (1 + α·overrun)
        for s in active_sessions:
            s.quota.weight = (
                s.quota.active
                * s.quota.priority
                * (1.0 + 0.5 * s.quota.overrun)   # ALPHA=0.5
            )
        total_weight = sum(s.quota.weight for s in active_sessions) or 1.0
        for s in active_sessions:
            s.quota.weight /= total_weight
            s.quota.recompute(self.budget.g_reason)
        self.budget.recompute_window()

    def _cleanup_session(self, sid: str) -> None:
        """session 过期：save（若配 store）后原子释放——ctx 与调度状态一起清理。"""
        sched = self.sessions.pop(sid, None)
        if sched is not None:
            if self.store is not None:
                self.store.save(sched.ctx)
            sched._drain_sync_budget()  # noqa: SLF001 - 过期清理内部配额

    def snapshot(self) -> dict:
        """诊断快照：各 session 状态/队列/配额 + 全局预算。"""
        return {
            "session_count": len(self.sessions),
            "sessions": {
                sid: {
                    "status": s.status.value,
                    "ready": [r.task.task_id for r in s.ready_queue],
                    "running": list(s._running.keys()),  # noqa: SLF001
                    "quota": s.quota.quota,
                    "consumed": s.quota.consumed,
                    "overrun": round(s.quota.overrun, 3),
                }
                for sid, s in self.sessions.items()
            },
            "budget": {
                "g_reason": self.budget.g_reason,
                "reserved": self.budget.reserved,
                "used": self.budget.used_actual,
            },
        }

    # ---- 内部 ----
    def _load_or_new(self, session_id: str) -> SessionContext:
        """从 store 恢复 ctx；不存在则新建。"""
        if self.store is not None:
            ctx = self.store.load(session_id)
            if ctx is not None:
                return ctx
        return SessionContext(session_id=session_id)