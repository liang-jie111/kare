"""kare.scheduler 冒烟测试：验证调度循环的关键机制。

覆盖核心行为：
1. 轮询任务按触发条件入队并执行（A1 每轮）
2. 事件驱动任务响应事件入队（B1 响应 TALKER_RESPONSE_DONE）
3. 准入降级：预算不足时高成本任务降级/推迟
4. 防饥饿：被推迟超过 AGING_THRESHOLD 后强制准入
5. 记账校准：执行后按真实 usage 更新 consumed
6. 生命周期：无输入后 active→idle→stale→expired，Reasoner 停止
7. 全局预算：主路预留 + 多 session 配额
8. 同步 D 特例：wait rule 命中走预留池/兜底

用法：
    python -m pytest kare/tests/test_scheduler.py -v   # 或直接 python kare/tests/test_scheduler.py
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # kare/tests → kare 仓库根
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kare.core.event import Event, EventType
from kare.scheduler.models import (
    CostClass,
    Level,
    SessionStatus,
)
from kare.scheduler.quota import ALPHA, GlobalBudget, SessionQuota
from kare.scheduler.manager import SessionManager
from kare.scheduler.priority import PrioritySpec
from kare.scheduler.session import (
    AGING_THRESHOLD,
    T_IDLE,
    T_STALE,
    T_TTL,
    SessionLifecycle,
    SessionScheduler,
)
from kare.scheduler.task import ReasonerTask, TaskContext, TaskResult, make_debug_task
from kare.scheduler.trigger import TriggerSpec


# ══════════════════════════════════════════════════════════════════════
# 假任务构造
# ══════════════════════════════════════════════════════════════════════

class _CountingTask(ReasonerTask):
    """可计数的假任务：记录每次 run/degrade 调用。"""

    task_prefix = "T"

    def __init__(self, task_id: str = "T", actual_tokens: int = 100):
        super().__init__(task_id)
        self.actual_tokens = actual_tokens
        self._test_runs: list[int] = []        # 每次 run 的 turn
        self._test_degrades: list[int] = []    # 每次 degrade 的 turn

    async def run(self, ctx: TaskContext) -> TaskResult:
        await asyncio.sleep(0.001)
        self._test_runs.append(ctx.turn)
        return TaskResult(task_id=self.task_id, actual_tokens=self.actual_tokens, level=Level.L0)

    def degrade(self, ctx: TaskContext) -> TaskResult:
        self._test_degrades.append(ctx.turn)
        return TaskResult(task_id=self.task_id, actual_tokens=1, level=Level.L1)


def make_polling_task(task_id, n_turns, cost=CostClass.LOW, prio=3) -> _CountingTask:
    t = _CountingTask(task_id=task_id)
    t.priority_spec = PrioritySpec(base_priority=prio, cost_class=cost)
    t.trigger = TriggerSpec(every_n_turns=n_turns)
    return t


def make_event_task(task_id, ev: EventType, cost=CostClass.LOW, prio=2) -> _CountingTask:
    t = _CountingTask(task_id=task_id)
    t.priority_spec = PrioritySpec(base_priority=prio, cost_class=cost)
    t.trigger = TriggerSpec(on_events=frozenset({ev}))
    return t


def make_sync_task(task_id) -> _CountingTask:
    t = _CountingTask(task_id=task_id)
    t.priority_spec = PrioritySpec(base_priority=1, sync=True)
    t.trigger = TriggerSpec(on_events=frozenset({EventType.WAIT_RULE_HIT}))
    return t


def build_manager(tasks, g_total=100_000, g_main=60_000, llm=None) -> tuple:
    budget = GlobalBudget(g_total=g_total, g_main=g_main)
    sm = SessionManager(budget=budget, tasks=tasks)
    sched = sm.create_session("S1", llm=llm)
    return sm, sched, sm.tasks, budget


def pump(loop, sched, turns=5):
    """同步驱动 tick 若干轮，并跑完 pending 协程。"""
    for i in range(1, turns + 1):
        sched.tick(i)
        _drain(loop, sched)


def _drain(loop, sched=None, scheds=()):
    """在给定 loop 上跑完所有 pending 任务（跨 loop 安全）。"""
    if sched is not None:
        scheds = [sched]
    pendings = [t for s in scheds for t in list(s._running.values())]
    if not pendings:
        return
    loop.run_until_complete(asyncio.gather(*pendings, return_exceptions=True))


def run_async(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def run_loop(fn, *args):
    """在单一 loop 上执行同步 fn（fn 内部用同一 loop 驱动 tick + drain）。"""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)   # 让 _spawn 的 get_event_loop() 拿到这个 loop
    try:
        return fn(loop, *args)
    finally:
        loop.close()
        asyncio.set_event_loop(None)


# ══════════════════════════════════════════════════════════════════════
# 1. 轮询任务按触发条件入队并执行
# ══════════════════════════════════════════════════════════════════════

def test_polling_task_fires_every_n_turns():
    a1 = make_polling_task("A1", n_turns=2)   # 每 2 轮
    sm, sched, reg, budget = build_manager([a1], g_total=100_000, g_main=10_000)
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    pump(loop, sched, turns=6)
    # 期望在第 2、4、6 轮触发（turn-fired_turn>=2）
    assert a1._test_runs == [2, 4, 6], f"A1 _test_runs={a1._test_runs}"
    # 记账：3 次 × 100 token
    assert sched.quota.consumed == 300, f"consumed={sched.quota.consumed}"
    loop.close()


# ══════════════════════════════════════════════════════════════════════
# 2. 事件驱动任务响应事件入队
# ══════════════════════════════════════════════════════════════════════

def test_event_task_responds_to_event():
    b1 = make_event_task("B1", EventType.TALKER_RESPONSE_DONE)
    sm, sched, reg, budget = build_manager([b1], g_total=100_000, g_main=10_000)
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    sched.on_event(EventType.TALKER_RESPONSE_DONE)
    _drain(loop, sched)
    assert b1._test_runs == [0], f"B1 _test_runs={b1._test_runs}"
    # 事件已消费：再次 tick 不应重复触发
    sched.tick(1)
    _drain(loop, sched)
    assert b1._test_runs == [0], f"B1 reran unexpectedly: {b1._test_runs}"
    loop.close()


def test_on_decorator_binds_event():
    """`@on(EventType.X)` 类装饰器声明的事件触发。"""
    from kare.scheduler.trigger import on

    @on(EventType.TALKER_RESPONSE_DONE)
    class _DecoTask(ReasonerTask):
        task_prefix = "deco"

        def __init__(self):
            super().__init__()
            self._test_runs: list[int] = []

        async def run(self, ctx):
            self._test_runs.append(ctx.turn)
            return TaskResult(task_id=self.task_id, actual_tokens=10)

    t = _DecoTask()
    assert EventType.TALKER_RESPONSE_DONE in t.trigger.on_events, "装饰器应声明事件订阅"

    sm, sched, reg, budget = build_manager([t], g_total=100_000, g_main=10_000)
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    sched.on_event(EventType.TALKER_RESPONSE_DONE)
    _drain(loop, sched)
    assert len(t._test_runs) == 1, f"应事件触发一次，_test_runs={t._test_runs}"
    loop.close()


def test_on_decorator_merge_stacked():
    """多个 `@on` 叠加时合并（事件/依赖求并集），不互相覆盖。"""
    from kare.scheduler.trigger import on

    @on(EventType.USER_INPUT)
    @on(EventType.TALKER_RESPONSE_DONE, every_n_turns=2)
    class _MergeTask(ReasonerTask):
        task_prefix = "merge"

        async def run(self, ctx):
            return TaskResult(task_id=self.task_id, actual_tokens=1)

    t = _MergeTask()
    assert EventType.USER_INPUT in t.trigger.on_events, "两个 @on 的事件应都订阅"
    assert EventType.TALKER_RESPONSE_DONE in t.trigger.on_events
    assert t.trigger.every_n_turns == 2, "标量字段后者覆盖"
    assert len(t.trigger.on_events) == 2


def test_task_stateless_enforced():
    """无状态约束：内部变量（__init__）允许；run 期间写实例属性被冻结拒绝。"""
    class _StatefulTask(ReasonerTask):
        task_prefix = "stateful"

        def __init__(self):
            super().__init__()
            self.internal_var = 5   # 内部变量：__init__ 里允许

        async def run(self, ctx):
            self.counter = getattr(self, "counter", 0) + 1   # 状态：应被拒绝
            return TaskResult(task_id=self.task_id, actual_tokens=1)

    t = _StatefulTask()
    assert t.internal_var == 5, "内部变量在 __init__ 里应可写"

    async def _run():
        await t.run(TaskContext(session_id="s1", turn=1, now=0.0, memory=None, llm=None))

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(_run())
        assert False, "run 中写实例属性应被冻结拒绝"
    except AttributeError as e:
        assert "无状态" in str(e), str(e)
    finally:
        loop.close()


def test_task_inplace_mutation_rejected():
    """run 期间对可变容器的 in-place 变更（append）应被冻结拒绝（list→tuple）。"""
    class _MutatingTask(ReasonerTask):
        task_prefix = "mut"

        def __init__(self):
            super().__init__()
            self.items: list = []   # 内部可变容器

        async def run(self, ctx):
            self.items.append(ctx.turn)   # in-place 变更：冻结后应报错
            return TaskResult(task_id=self.task_id, actual_tokens=1)

    t = _MutatingTask()

    async def _run():
        await t.run(TaskContext(session_id="s1", turn=1, now=0.0, memory=None, llm=None))

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(_run())
        assert False, "in-place 变更应被冻结拒绝"
    except AttributeError as e:
        assert "append" in str(e), f"list 应被转成 tuple 导致 append 不存在: {e}"
    finally:
        loop.close()


def test_stateless_task_reads_ctx_only():
    """无状态任务（只读 ctx，不写自身）正常执行。"""
    class _CleanTask(ReasonerTask):
        task_prefix = "clean"

        async def run(self, ctx):
            turn = ctx.turn   # 只读
            return TaskResult(task_id=self.task_id, actual_tokens=turn)

    t = _CleanTask()
    async def _run():
        r = await t.run(TaskContext(session_id="s1", turn=3, now=0.0, memory=None, llm=None))
        assert r.actual_tokens == 3
    run_async(_run())


def test_priority_decorator_sets_spec():
    """`@priority` 类装饰器声明准入/成本元信息（含 per-task aging_threshold）。"""
    from kare.scheduler.priority import PrioritySpec, priority
    from kare.scheduler.trigger import on

    @priority(base=1, cost_class=CostClass.HIGH, aging_threshold=1)
    @on(every_n_turns=1)   # 轮询入队（否则 tick 不会调度它）
    class _LowPrioTask(ReasonerTask):
        task_prefix = "lowprio"

        async def run(self, ctx):
            return TaskResult(task_id=self.task_id, actual_tokens=10)

    t = _LowPrioTask()
    assert t.priority_spec.base_priority == 1 and t.priority_spec.sync is False \
        and t.priority_spec.cost_class is CostClass.HIGH, "应从 spec 读取准入/成本元信息"
    assert t.priority_spec == PrioritySpec(base_priority=1, cost_class=CostClass.HIGH,
                                           aging_threshold=1), "应设完整 spec"
    assert not hasattr(t, "priority"), "task 不再持有单独的 priority 属性（只从 spec 读）"

    # aging_threshold=1：被推迟 1 次后强制准入（对比全局 AGING_THRESHOLD=5）
    sm, sched, reg, budget = build_manager([t], g_total=1000, g_main=999)
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    sched.tick(1)
    _drain(loop, sched)
    assert len(sched.ready_queue) == 1 and sched.ready_queue[0].aged == 1, "第 1 次应推迟"
    sched.tick(2)
    _drain(loop, sched)
    assert "lowprio" in sched._last_fired, f"aged>=1 应强制准入，_last_fired={sched._last_fired}"
    loop.close()


# ══════════════════════════════════════════════════════════════════════
# 3. 准入降级：预算不足时高成本任务被推迟
# ══════════════════════════════════════════════════════════════════════

def test_high_cost_task_deferred_under_tight_budget():
    # g_reason 很小，B2(HIGH) 无法通过准入 → 留在就绪队列
    b2 = make_polling_task("B2", n_turns=1, cost=CostClass.HIGH, prio=4)
    sm, sched, reg, budget = build_manager([b2], g_total=1000, g_main=999)
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    sched.tick(1)
    _drain(loop, sched)
    # B2 每轮都触发（n=1），但预算不足 → 没跑，留在队列
    assert b2._test_runs == [], f"B2 should not run, _test_runs={b2._test_runs}"
    assert len(sched.ready_queue) == 1, "B2 should stay in ready queue"
    assert sched.ready_queue[0].aged == 1
    loop.close()


# ══════════════════════════════════════════════════════════════════════
# 4. 防饥饿：aged 达阈值后强制准入
# ══════════════════════════════════════════════════════════════════════

def test_aging_forces_admission():
    b2 = make_polling_task("B2", n_turns=1, cost=CostClass.HIGH, prio=4)
    sm, sched, reg, budget = build_manager([b2], g_total=1000, g_main=999)

    def _body(loop):
        # aged 在每次推迟的 tick 末尾 +1：第 AGING_THRESHOLD 次 tick 后 aged=阈值，
        # 下一次 tick 的 _decide_level 触发强制准入 → 共需要 AGING_THRESHOLD+1 次
        for i in range(1, AGING_THRESHOLD + 2):
            sched.tick(i)
            _drain(loop, sched)
        # aged 达阈值后 _decide_level 返回 forced=True → 强制准入（降级版 L1）
        assert len(b2._test_runs) + len(b2._test_degrades) >= 1, (
            f"B2 should be force-admitted, _test_runs={b2._test_runs} _test_degrades={b2._test_degrades}"
        )
    run_loop(_body)


# ══════════════════════════════════════════════════════════════════════
# 5. 记账校准：执行后按真实 usage 更新 consumed
# ══════════════════════════════════════════════════════════════════════

def test_accounting_uses_actual_tokens():
    a1 = make_polling_task("A1", n_turns=1)
    a1.actual_tokens = 250   # 真实消耗 250，而非默认 500
    sm, sched, reg, budget = build_manager([a1], g_total=100_000, g_main=10_000)

    def _body(loop):
        sched.tick(1)
        _drain(loop, sched)
        assert sched.quota.consumed == 250, f"consumed={sched.quota.consumed}"
    run_loop(_body)


# ══════════════════════════════════════════════════════════════════════
# 6. 生命周期：无输入后 active→idle→stale→expired
# ══════════════════════════════════════════════════════════════════════

def test_lifecycle_decay():
    life = SessionLifecycle()
    t0 = 0.0
    life.touch(t0)
    assert life.update(t0) is SessionStatus.ACTIVE
    assert life.update(t0 + T_IDLE + 1) is SessionStatus.IDLE
    assert life.update(t0 + T_STALE + 1) is SessionStatus.STALE
    assert life.update(t0 + T_TTL + 1) is SessionStatus.EXPIRED


def test_scheduler_stops_after_expired():
    a1 = make_polling_task("A1", n_turns=1)
    sm, sched, reg, budget = build_manager([a1], g_total=100_000, g_main=10_000)

    def _body(loop):
        pump(loop, sched, turns=3)
        runs_before = len(a1._test_runs)
        # 推进时钟到 expired
        sched.lifecycle.last_input_at = -T_TTL - 10
        sched.tick(4)
        _drain(loop, sched)
        assert sched.status is SessionStatus.EXPIRED
        assert len(a1._test_runs) == runs_before, "A1 should not run after expired"
        assert sched.ready_queue == [], "ready queue should drain on stop"
    run_loop(_body)


# ══════════════════════════════════════════════════════════════════════
# 7. 全局预算：主路预留 + 配额
# ══════════════════════════════════════════════════════════════════════

def test_global_budget_split_main_vs_reason():
    budget = GlobalBudget(g_total=100_000, g_main=60_000)
    assert budget.g_reason == 40_000
    # 主路不可被 Reasoner 挪用：try_reserve 超过 g_reason 应失败
    assert budget.try_reserve(40_000) is True
    assert budget.try_reserve(1) is False
    budget.refund(40_000)
    assert budget.try_reserve(1) is True


def test_multi_session_quota_allocation():
    a1 = make_polling_task("A1", n_turns=1)
    sm, sched1, reg, budget = build_manager([a1], g_total=100_000, g_main=60_000)
    sched2 = sm.create_session("S2")
    # 触发窗口重算
    sm._window_start = -10
    sm._recompute_window()
    q1, q2 = sched1.quota.quota, sched2.quota.quota
    # 两 session 权重相同 → 均分 g_reason
    assert abs(q1 - q2) <= 1, f"q1={q1} q2={q2}"
    assert q1 > 0 and q1 <= budget.g_reason


def test_stateless_task_shared_across_sessions():
    """无状态任务可被多个 SessionScheduler 复用，触发记账相互独立。

    任务本身不持有触发状态（_fired_turn 已移除）；记账在各自 SessionScheduler
    的 _last_fired，因此同一任务实例被两个 session 调度时互不干扰。
    """
    a1 = make_polling_task("A1", n_turns=2)   # 同一无状态任务实例
    # 两个 session 共享同一任务池（同一任务实例引用，各自持 per-session 状态）
    budget = GlobalBudget(g_total=100_000, g_main=60_000)
    sm = SessionManager(budget=budget, tasks=[a1])
    s1 = sm.create_session("S1")
    s2 = sm.create_session("S2")

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    # S1 跑 3 轮 → 第 2 轮触发 1 次
    for i in range(1, 4):
        s1.tick(i)
        _drain(loop, s1)
    # S2 只跑 1 轮 → 未达 every_n_turns=2，不触发
    s2.tick(1)
    _drain(loop, s2)

    # 触发记录独立：S1 记了第 2 轮，S2 无记录
    assert a1._test_runs == [2], f"S1 应触发 1 次，_test_runs={a1._test_runs}"
    assert s1._last_fired.get(a1.task_id, (0, 0.0))[0] == 2, "S1 触发记账应记录第 2 轮"
    assert s2._last_fired.get(a1.task_id, (0, 0.0))[0] == 0, "S2 不应有触发记录"
    loop.close()


# ══════════════════════════════════════════════════════════════════════
# 8. 同步 D 特例：wait rule 命中走预留池 / 兜底
# ══════════════════════════════════════════════════════════════════════

def test_sync_d_task_uses_sync_budget():
    d = make_sync_task("D1")
    sm, sched, reg, budget = build_manager([d], g_total=100_000, g_main=10_000)

    def _body(loop):
        sched.quota.recompute(50_000)   # 设置配额
        assert sched.quota.sync_budget > 0
        ok = sched._try_run_sync(d, time.monotonic())
        _drain(loop, sched)
        assert ok is True
        assert d._test_runs == [0], f"D1 _test_runs={d._test_runs}"
    run_loop(_body)


def test_sync_d_fallback_when_budget_exhausted():
    d = make_sync_task("D1")
    sm, sched, reg, budget = build_manager([d], g_total=10, g_main=9)  # g_reason=1

    def _body(loop):
        sched.quota.recompute(1)
        ok = sched._try_run_sync(d, time.monotonic())
        _drain(loop, sched)
        assert ok is False, "D should fail to run when budget exhausted → honest exit"
        assert d._test_runs == []
    run_loop(_body)


# ══════════════════════════════════════════════════════════════════════
# 9. sync 记账回归：预留/释放落在 sync 池 / 失败回滚 / 抢占只记账
# ══════════════════════════════════════════════════════════════════════

def test_sync_reserve_released_after_completion():
    """修 A：sync 预留池执行完成后 sync_reserved 释放回 0，consumed 记真实值。"""
    d = make_sync_task("D1")
    sm, sched, reg, budget = build_manager([d], g_total=100_000, g_main=10_000)

    def _body(loop):
        sched.quota.recompute(50_000)
        ok = sched._try_run_sync(d, time.monotonic())
        assert ok is True
        assert sched.quota.sync_reserved > 0, "预留后 sync_reserved 应 > 0"
        _drain(loop, sched)
        assert sched.quota.sync_reserved == 0, \
            f"完成后 sync_reserved 应释放，实际={sched.quota.sync_reserved}"
        assert sched.quota.consumed == d.actual_tokens
    run_loop(_body)


def test_sync_reserve_rolled_back_on_global_fail():
    """修 C：try_reserve_sync 成功但 global 失败时，sync_reserved 回滚为 0。"""
    d = make_sync_task("D1")
    sm, sched, reg, budget = build_manager([d], g_total=100, g_main=99)  # g_reason=1

    def _body(loop):
        sched.quota.recompute(50_000)   # sync 池充足，但 global g_reason=1 会失败
        ok = sched._try_run_sync(d, time.monotonic())
        assert ok is False, "global 预留失败应走兜底"
        assert sched.quota.sync_reserved == 0, \
            f"sync_reserved 应回滚，实际={sched.quota.sync_reserved}"
        assert d._test_runs == []
    run_loop(_body)


def test_sync_charge_does_not_touch_normal_reserved():
    """修 B：sync 任务完成后不扣普通池 reserved（只动 sync_reserved）。"""
    d = make_sync_task("D1")
    sm, sched, reg, budget = build_manager([d], g_total=100_000, g_main=10_000)

    def _body(loop):
        sched.quota.recompute(50_000)
        assert sched.quota.try_reserve(100)   # 普通池先占 100
        reserved_before = sched.quota.reserved
        ok = sched._try_run_sync(d, time.monotonic())
        assert ok is True
        _drain(loop, sched)
        assert sched.quota.reserved == reserved_before, \
            f"sync 任务不应动普通 reserved，before={reserved_before} after={sched.quota.reserved}"
    run_loop(_body)


def test_cancelled_task_refunds_reserved():
    """修 D1：被取消（抢占）的任务在 CancelledError 分支释放预留。"""
    d = make_polling_task("T", n_turns=1)
    sm, sched, reg, budget = build_manager([d], g_total=100_000, g_main=10_000)

    def _body(loop):
        sched.quota.recompute(50_000)
        est = d.estimate_cost(sched._ctx(d))
        assert sched.quota.try_reserve(est)
        assert budget.try_reserve(est)
        ctx = sched._ctx(d)
        t = sched._spawn(sched._run_task(d, ctx, est, Level.L0))
        loop.run_until_complete(asyncio.sleep(0))   # 让协程跑到 await 点
        t.cancel()
        loop.run_until_complete(asyncio.gather(t, return_exceptions=True))
        assert sched.quota.reserved == 0, f"取消后应 refund，reserved={sched.quota.reserved}"
        assert budget.reserved == 0, f"取消后应 refund global，reserved={budget.reserved}"
    run_loop(_body)


def test_forced_run_task_only_records_consumed():
    """修 D2：forced（抢占/防饥饿）只记账 consumed，不碰 reserved/global。"""
    d = make_polling_task("T", n_turns=1)
    sm, sched, reg, budget = build_manager([d], g_total=100_000, g_main=10_000)

    def _body(loop):
        sched.quota.recompute(50_000)
        sched.quota.try_reserve(100)      # 占普通池
        budget.try_reserve(100)           # 占全局
        reserved_before = sched.quota.reserved
        global_before = budget.reserved
        est = d.estimate_cost(sched._ctx(d))
        ctx = sched._ctx(d)
        loop.run_until_complete(sched._run_task(d, ctx, est, Level.L0, forced=True))
        assert sched.quota.reserved == reserved_before, "forced 不应扣普通 reserved"
        assert budget.reserved == global_before, "forced 不应扣 global reserved"
        assert sched.quota.consumed == d.actual_tokens, "forced 应记 consumed"
    run_loop(_body)


# ══════════════════════════════════════════════════════════════════════
# 10. 配额 α 反哺：超额 session 下窗口权重上调
# ══════════════════════════════════════════════════════════════════════

def test_overrun_increases_next_window_weight():
    a1 = make_polling_task("A1", n_turns=1)
    sm, s1, reg, budget = build_manager([a1], g_total=100_000, g_main=50_000)
    loop = asyncio.new_event_loop()
    s2 = sm.create_session("S2")
    sm._window_start = -10
    sm._recompute_window()
    w1_before = s1.quota.weight
    # S1 超支
    s1.quota.overrun = 0.5
    sm._recompute_window()
    w1_after = s1.quota.weight
    assert w1_after > w1_before, f"weight should rise: {w1_before} -> {w1_after}"


# ══════════════════════════════════════════════════════════════════════
# 11. 过期清理：save 落盘 + 原子释放（SessionManager 持有 ctx）
# ══════════════════════════════════════════════════════════════════════

class _MemoryStore:
    """内存 Store：验证 SessionManager 过期时自动 save。"""

    def __init__(self):
        self.data: dict = {}
        self.saved: list = []

    def load(self, sid):
        return self.data.get(sid)

    def save(self, ctx) -> None:
        self.data[ctx.session_id] = ctx
        self.saved.append(ctx.session_id)


def test_expired_session_saved_and_released():
    """过期清理：save 落盘 + 从 map 释放；再次 get 从 store 恢复（不产生僵尸会话）。

    这是 SessionManager 接管 ctx 的核心收益——ctx 与调度状态同生共死。
    """
    store = _MemoryStore()
    now = [0.0]

    def fake_clock():
        return now[0]

    sm = SessionManager(budget=GlobalBudget(100_000, 60_000), tasks=[], store=store, clock=fake_clock)
    sched = sm.create_session("S1")
    ctx = sched.ctx
    ctx.write("facts", [{"a": 1}])
    assert "S1" in sm.sessions

    # 推进时钟到过期 → 全局 tick 触发清理
    now[0] = T_TTL + 1000
    sm.tick()

    assert "S1" not in sm.sessions, "过期应从 map 释放"
    assert store.data.get("S1") is ctx, "过期应自动 save（store 可恢复）"

    # 再次 get：从 store 恢复 ctx + 重建调度状态（不是僵尸）
    sched2 = sm.get_or_create("S1")
    assert sched2.ctx is ctx, "应从 store 恢复同一 ctx"
    assert "S1" in sm.sessions, "再次访问应重建调度状态"


def test_short_circuit_input_keeps_session_alive():
    """短路轮（只发 USER_INPUT、无 TALKER_RESPONSE_DONE）也触摸生命周期。

    修复前：短路轮不发任何事件 → 纯 guard 对话中会话按时间老化，可能过期。
    """
    now = [0.0]

    def fake_clock():
        return now[0]

    sm = SessionManager(budget=GlobalBudget(100_000, 60_000), tasks=[], clock=fake_clock)
    sched = sm.create_session("S1")

    async def _body():
        # 短路轮：只发 USER_INPUT（无 TALKER_RESPONSE_DONE）
        await sm._on_event(Event("S1", EventType.USER_INPUT))
        assert sched.lifecycle.last_input_at == now[0], "短路轮应触摸生命周期"
        # 推进时钟到接近 T_TTL，再发一次输入 → 会话仍活跃，不被过期清理
        now[0] = T_TTL - 1
        await sm._on_event(Event("S1", EventType.USER_INPUT))
        sm.tick()
        assert "S1" in sm.sessions, "仍在对话中不应过期"

    run_async(_body())


# ══════════════════════════════════════════════════════════════════════
# 入口
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed, failed = 0, []
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
            passed += 1
        except Exception as e:
            print(f"FAIL  {fn.__name__}: {e}")
            failed.append(fn.__name__)
    print(f"\n{passed}/{len(fns)} passed")
    if failed:
        print("FAILED:", failed)
        raise SystemExit(1)