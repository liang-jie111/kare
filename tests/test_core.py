"""kare.core 冒烟测试：会话编排骨架。

覆盖：
1. Message/Turn 模型基本行为
2. SessionContext 读写契约（持久层读 / 写 + updated_at_turn）
3. Guard 短路：CLARIFY / TRANSFER_HUMAN / END 分流
4. Guard PASS → Talker 主路应答
5. Reasoner 后台异步写 Memory（不阻塞当轮）
6. Agent 多 session 管理
7. 业务注入：一个最小 TSB 风格的三层实现（验证接口可用性）

用法：
    python -m pytest kare/tests/test_core.py -v   # 或直接 python kare/tests/test_core.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # kare/tests → kare 仓库根
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kare.core import (
    Agent,
    EventBus,
    Guard,
    GuardAction,
    GuardDecision,
    Message,
    Reasoner,
    Role,
    SessionContext,
    Store,
    Talker,
    TalkerResult,
    Tool,
    ToolResult,
    Turn,
)
from kare.scheduler.task import ReasonerTask, TaskContext, TaskResult


# ══════════════════════════════════════════════════════════════════════
# 假实现
# ══════════════════════════════════════════════════════════════════════

class _FakeGuard(Guard):
    """可编程 Guard：由 action 参数决定短路行为。"""

    def __init__(self, action: GuardAction = GuardAction.PASS):
        self.action = action
        self.calls = 0

    async def decide(self, ctx: SessionContext, user_input: Message) -> GuardDecision:
        self.calls += 1
        if self.action is GuardAction.CLARIFY:
            return GuardDecision(GuardAction.CLARIFY, reason="ambiguous", message="确认一下")
        if self.action is GuardAction.TRANSFER_HUMAN:
            return GuardDecision(GuardAction.TRANSFER_HUMAN, reason="complaint")
        if self.action is GuardAction.END:
            return GuardDecision(GuardAction.END, reason="bye")
        return GuardDecision(GuardAction.PASS, reason="ok")


class _FakeTalker(Talker):
    """固定应答的 Talker，记录是否读到 Memory。"""

    def __init__(self):
        self.calls = 0
        self.seen_facts = None

    async def respond(self, ctx: SessionContext, user_input: Message, **kwargs) -> TalkerResult:
        self.calls += 1
        self.seen_facts = ctx.read("facts")
        return TalkerResult(
            message=Message(role=Role.ASSISTANT, content="应答-" + user_input.content),
            route="talker",
        )


class _FakeReasonerTask(ReasonerTask):
    """假后台任务：从调度 ctx.memory 拿 SessionContext，写 facts。"""

    task_prefix = "fake_task"
    priority = 3

    def __init__(self):
        super().__init__()
        from kare.scheduler.trigger import TriggerSpec
        self.trigger = TriggerSpec(every_n_turns=1)

    async def run(self, ctx: TaskContext) -> TaskResult:
        sctx = ctx.memory
        sctx.write("facts", [{"key": "国籍", "value": "日本", "status": "confirmed"}])
        sctx.write("milestones", [{"label": "口座開設", "status": "in_progress"}])
        sctx.gist = "用户想开户"
        sctx.primary_intent = "口座開設"
        return TaskResult(task_id=self.task_id, actual_tokens=100)


class _FakeReasoner(Reasoner):
    """任务工厂：返回一个假后台任务，验证 Reasoner 由调度器/兜底驱动。"""

    def __init__(self):
        self.runs = 0

    def build_tasks(self) -> list["ReasonerTask"]:
        self.runs += 1
        return [_FakeReasonerTask()]


class _FakeStore(Store):
    """内存版 Store，验证持久化后端。"""

    def __init__(self):
        self.store: dict[str, SessionContext] = {}
        self.saves = 0

    def load(self, session_id: str):
        return self.store.get(session_id)

    def save(self, ctx: SessionContext) -> None:
        self.store[ctx.session_id] = ctx
        self.saves += 1


class _FakeTool(Tool):
    """最小 Tool 实现，验证扩展点可被注入。"""

    name = "fake_tool"

    async def call(self, ctx: SessionContext, **kwargs):
        return ToolResult(ok=True, data={"hit": kwargs.get("query", "")})

    async def validate(self, ctx: SessionContext, **kwargs):
        return True


# ══════════════════════════════════════════════════════════════════════
# 1. Message / Turn 模型
# ══════════════════════════════════════════════════════════════════════

def test_message_and_turn():
    m = Message(role=Role.USER, content="こんにちは", meta={"x": 1})
    assert m.role is Role.USER
    assert m.to_llm_dict() == {"role": "user", "content": "こんにちは"}
    t = Turn(user_message=m, turn_index=1)
    assert len(t.to_history()) == 1
    t.assistant_message = Message(role=Role.ASSISTANT, content="はい")
    assert len(t.to_history()) == 2


# ══════════════════════════════════════════════════════════════════════
# 2. SessionContext 读写契约
# ══════════════════════════════════════════════════════════════════════

def test_context_read_write():
    ctx = SessionContext(session_id="s1")
    ctx.write("facts", [{"a": 1}])
    assert ctx.read("facts") == [{"a": 1}]
    assert ctx.updated_at_turn["facts"] == 0
    ctx.turn_index = 3
    ctx.write("milestones", [])
    assert ctx.updated_at_turn["milestones"] == 3


def test_context_record_turn():
    """history：框架维护、按 turn_index 幂等、超窗口裁剪。"""
    ctx = SessionContext(session_id="s1")
    t1 = Turn(user_message=Message(role=Role.USER, content="a"), turn_index=1)
    t1.assistant_message = Message(role=Role.ASSISTANT, content="A")
    ctx.record_turn(t1)
    assert [t.turn_index for t in ctx.history] == [1]

    # 幂等：同 turn_index 不重复追加（防 handle 重入）
    ctx.record_turn(t1)
    assert len(ctx.history) == 1

    # 追加不同轮
    t2 = Turn(user_message=Message(role=Role.USER, content="b"), turn_index=2)
    t2.assistant_message = Message(role=Role.ASSISTANT, content="B")
    ctx.record_turn(t2)
    assert [t.turn_index for t in ctx.history] == [1, 2]

    # 超窗口裁剪：只保留最近 max_turns 轮
    ctx2 = SessionContext(session_id="s2")
    for i in range(1, 6):
        t = Turn(user_message=Message(role=Role.USER, content=str(i)), turn_index=i)
        t.assistant_message = Message(role=Role.ASSISTANT, content=str(i))
        ctx2.record_turn(t, max_turns=3)
    assert [t.turn_index for t in ctx2.history] == [3, 4, 5]


def test_context_seed_history():
    """seed_history：role 交替的 Message → Turn 分组，覆盖 history，对齐 turn_index。"""
    ctx = SessionContext(session_id="s1")
    ctx.write("facts", [{"k": "v"}])   # 持久层不受 seed 影响
    msgs = [
        Message(role=Role.USER, content="こんにちは"),
        Message(role=Role.ASSISTANT, content="はい"),
        Message(role=Role.USER, content="口座を開きたい"),
    ]
    ctx.seed_history(msgs)
    assert len(ctx.history) == 2
    assert ctx.history[0].user_message.content == "こんにちは"
    assert ctx.history[0].assistant_message.content == "はい"
    assert ctx.history[1].user_message.content == "口座を開きたい"
    assert ctx.history[1].assistant_message is None
    assert ctx.turn_index == 2, "turn_index 对齐到已播种轮数"
    assert ctx.read("facts") == [{"k": "v"}], "持久层不被 seed 清空"

    # 空列表 = 重置
    ctx.seed_history([])
    assert ctx.history == [] and ctx.turn_index == 0

    # 开场是 assistant（无前置 user）：记为 assistant-only turn，不丢弃
    ctx.seed_history([
        Message(role=Role.ASSISTANT, content="ご用件は何でしょうか"),
        Message(role=Role.USER, content="口座を開きたい"),
        Message(role=Role.ASSISTANT, content="ご案内します"),
    ])
    assert len(ctx.history) == 2
    assert ctx.history[0].user_message is None
    assert ctx.history[0].assistant_message.content == "ご用件は何でしょうか"
    assert ctx.history[1].user_message.content == "口座を開きたい"
    assert ctx.history[1].assistant_message.content == "ご案内します"


# ══════════════════════════════════════════════════════════════════════
# 3. Guard 短路分流
# ══════════════════════════════════════════════════════════════════════

def run_async(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def test_guard_clarify_short_circuits():
    talker = _FakeTalker()
    agent = Agent(guard=_FakeGuard(GuardAction.CLARIFY), talker=talker, reasoner=_FakeReasoner())
    outcome = run_async(agent.handle("s1", "あれ？"))
    assert outcome.reply.content == "确认一下"
    assert outcome.turn.route == "guard_clarify"
    assert talker.calls == 1, "CLARIFY 短路时 Talker 已并行启动但结果被丢弃"
    assert outcome.meta.get("blocked_by_guard") is True, "应标记被 Guard 阻断"
    assert outcome.meta["guard_ms"] is not None and "duration_ms" in outcome.meta, "应有耗时统计"


def test_guard_short_circuit_swallows_talker_error():
    """Talker 先异常返回 + Guard 短路：应返回 Guard 回复，不让 Talker 异常冒泡。"""
    class _ErrTalker(Talker):
        async def respond(self, ctx, user_input, **kwargs):
            raise RuntimeError("talker boom")

    agent = Agent(guard=_FakeGuard(GuardAction.END), talker=_ErrTalker(), reasoner=_FakeReasoner())
    # 能走到断言即证明 Talker 的 RuntimeError 被吞掉（否则会冒泡）
    outcome = run_async(agent.handle("s1", "テスト"))
    assert outcome.turn.route == "guard_end", "Guard 短路应生效"
    assert outcome.meta["blocked_by_guard"] is True


def test_guard_failure_cleans_up_talker():
    """Guard 异常：Talker 任务应被清理（不孤立），Guard 异常传播。"""
    class _ErrGuard(Guard):
        async def decide(self, ctx, user_input):
            raise RuntimeError("guard boom")

    class _SlowTalker(Talker):
        async def respond(self, ctx, user_input, **kwargs):
            await asyncio.sleep(0.2)
            return TalkerResult(message=Message(role=Role.ASSISTANT, content="late"))

    agent = Agent(guard=_ErrGuard(), talker=_SlowTalker(), reasoner=_FakeReasoner())
    try:
        run_async(agent.handle("s1", "テスト"))
        assert False, "Guard 异常应传播"
    except RuntimeError as e:
        assert "guard boom" in str(e)
    # run_async 正常结束即说明 Talker 任务已被取消清理（否则 loop 关闭会报 Task was destroyed）


def test_guard_transfer_and_end():
    for action, expected_route in [(GuardAction.TRANSFER_HUMAN, "guard_transfer_human"),
                                    (GuardAction.END, "guard_end")]:
        talker = _FakeTalker()
        agent = Agent(guard=_FakeGuard(action), talker=talker, reasoner=_FakeReasoner())
        outcome = run_async(agent.handle("s1", "テスト"))
        assert outcome.turn.route == expected_route


# ══════════════════════════════════════════════════════════════════════
# 4. Guard PASS → Talker 主路
# ══════════════════════════════════════════════════════════════════════

def test_talker_main_path():
    talker = _FakeTalker()
    agent = Agent(guard=_FakeGuard(), talker=talker, reasoner=_FakeReasoner())
    outcome = run_async(agent.handle("s1", "口座を開きたい"))
    assert outcome.reply.content == "应答-口座を開きたい"
    assert outcome.turn.route == "talker"
    assert talker.calls == 1


def test_agent_history_records_every_turn():
    """history 生命周期：每轮（实质轮 + 短路轮）完成即追加，含 user+assistant+route。"""
    talker = _FakeTalker()
    agent = Agent(guard=_FakeGuard(), talker=talker, reasoner=_FakeReasoner())
    run_async(agent.handle("s1", "口座を開きたい"))
    ctx = agent.get_or_create("s1")
    assert len(ctx.history) == 1
    t = ctx.history[0]
    assert t.user_message.content == "口座を開きたい"
    assert t.assistant_message.content == "应答-口座を開きたい"
    assert t.route == "talker"
    assert t.turn_index == 1

    # 短路轮也记录（guard_route），完整对话记录
    agent2 = Agent(guard=_FakeGuard(GuardAction.END), talker=_FakeTalker(), reasoner=_FakeReasoner())
    run_async(agent2.handle("s1", "バイバイ"))
    ctx2 = agent2.get_or_create("s1")
    assert ctx2.history[-1].route == "guard_end"
    assert ctx2.history[-1].assistant_message is not None


def test_agent_handle_with_history():
    """handle(history=...)：用提供的对话记录重建 history，再处理当前输入为新轮。"""
    talker = _FakeTalker()
    agent = Agent(guard=_FakeGuard(), talker=talker, reasoner=_FakeReasoner())
    # 第一轮正常累积
    run_async(agent.handle("s1", "こんにちは"))
    ctx = agent.get_or_create("s1")
    assert len(ctx.history) == 1

    # 批接口场景：携带完整历史重建（覆盖累积），当前输入为下一轮
    prior = [
        Message(role=Role.USER, content="こんにちは"),
        Message(role=Role.ASSISTANT, content="はい、何でしょうか"),
        Message(role=Role.USER, content="口座を開きたい"),
        Message(role=Role.ASSISTANT, content="ご案内します"),
    ]
    outcome = run_async(agent.handle("s1", "在留カードは必要ですか", history=prior))
    ctx2 = agent.get_or_create("s1")
    assert len(ctx2.history) == 3, "seed 2 轮 + 当前 1 轮"
    assert ctx2.history[-1].turn_index == 3
    assert ctx2.history[-1].user_message.content == "在留カードは必要ですか"
    assert ctx2.history[-1].assistant_message.content == "应答-在留カードは必要ですか"
    assert outcome.turn.turn_index == 3

    # history=[] 视为重置：从零开始
    run_async(agent.handle("s1", "最初から", history=[]))
    ctx3 = agent.get_or_create("s1")
    assert len(ctx3.history) == 1 and ctx3.history[0].turn_index == 1


def test_reasoner_task_receives_history_input():
    """history 作为只读输入传给任务：TaskContext.history 含当轮，任务不写 history。"""
    from kare.scheduler.quota import GlobalBudget
    from kare.scheduler.manager import SessionManager
    from kare.scheduler.trigger import TriggerSpec

    class _HistoryTask(ReasonerTask):
        task_prefix = "history_probe"

        def __init__(self):
            super().__init__()
            self.trigger = TriggerSpec(every_n_turns=1)

        async def run(self, ctx: TaskContext) -> TaskResult:
            sctx = ctx.memory
            last = ctx.history[-1] if ctx.history else None
            sctx.write("probe", {
                "hist_len": len(ctx.history),
                "last_user": last.user_message.content if last else None,
                "last_route": last.route if last else None,
                "task_turn": ctx.turn,
            })
            return TaskResult(task_id=self.task_id, actual_tokens=0)

    event_bus = EventBus()
    budget = GlobalBudget(g_total=100_000, g_main=60_000)
    manager = SessionManager(budget=budget, tasks=[_HistoryTask()], event_bus=event_bus)
    agent = Agent(
        guard=_FakeGuard(), talker=_FakeTalker(), reasoner=_FakeReasoner(),
        manager=manager, event_bus=event_bus,
    )

    async def _body():
        await agent.handle("s1", "一発目")
        await asyncio.sleep(0.1)
        p1 = agent.get_or_create("s1").read("probe")
        assert p1 == {"hist_len": 1, "last_user": "一発目", "last_route": "talker", "task_turn": 1}
        await agent.handle("s1", "二発目")
        await asyncio.sleep(0.1)
        p2 = agent.get_or_create("s1").read("probe")
        assert p2["hist_len"] == 2 and p2["last_user"] == "二発目" and p2["task_turn"] == 2

    async def _run():
        manager.start()
        try:
            await _body()
        finally:
            await manager.stop()

    run_async(_run())


# ══════════════════════════════════════════════════════════════════════
# 5. Reasoner 后台异步写 Memory
# ══════════════════════════════════════════════════════════════════════

def test_reasoner_writes_memory_async():
    """事件驱动下：Reasoner 任务由调度器后台执行，Talker 下一轮能读到。"""
    from kare.scheduler.quota import GlobalBudget
    from kare.scheduler.manager import SessionManager

    reasoner = _FakeReasoner()
    event_bus = EventBus()
    budget = GlobalBudget(g_total=100_000, g_main=60_000)
    manager = SessionManager(budget=budget, tasks=reasoner.build_tasks(), event_bus=event_bus)
    talker = _FakeTalker()
    agent = Agent(
        guard=_FakeGuard(),
        talker=talker,
        reasoner=reasoner,
        manager=manager,
        event_bus=event_bus,
    )
    ctx = agent.get_or_create("s1")

    async def _body():
        # 契约：handle 立即返回（Reasoner 由调度器后台驱动，不阻塞当轮）。
        await agent.handle("s1", "口座を開きたい")
        await asyncio.sleep(0.1)   # 让后台调度循环推进任务
        assert ctx.read("facts") == [{"key": "国籍", "value": "日本", "status": "confirmed"}]
        assert ctx.gist == "用户想开户"
        assert reasoner.runs == 1
        # Talker 下一轮能读到 Reasoner 上一轮写的内容
        await agent.handle("s1", "続き")
        assert talker.seen_facts == [{"key": "国籍", "value": "日本", "status": "confirmed"}], \
            "Talker 下一轮应读到 Reasoner 写入的 facts"

    async def _run():
        manager.start()
        try:
            await _body()
        finally:
            await manager.stop()

    run_async(_run())


# ══════════════════════════════════════════════════════════════════════
# 6. Memory 持久化钩子
# ══════════════════════════════════════════════════════════════════════

def test_store_save_hook():
    """Store 作为持久化后端：显式 save 触发落盘，且不随每轮 handle 自动保存。"""
    store = _FakeStore()
    agent = Agent(
        guard=_FakeGuard(),
        talker=_FakeTalker(),
        reasoner=_FakeReasoner(),
        store=store,
    )
    ctx = agent.get_or_create("s1")
    # handle 本身不落盘（持久化时机由调用方决定）
    run_async(agent.handle("s1", "hello"))
    assert store.saves == 0, "handle 不应自动 save"
    # 显式 save 触发落盘
    agent.save("s1")
    assert store.saves == 1, "显式 save 应触发一次"


# ══════════════════════════════════════════════════════════════════════
# 6.5 SessionManager 接入：Reasoner 任务由管理器驱动
# ══════════════════════════════════════════════════════════════════════

def test_manager_drives_reasoner_tasks():
    """注入 SessionManager + event_bus 后，Reasoner 任务由后台调度器执行并记账。"""
    from kare.core.event import EventBus
    from kare.scheduler.quota import GlobalBudget
    from kare.scheduler.manager import SessionManager

    reasoner = _FakeReasoner()
    event_bus = EventBus()
    budget = GlobalBudget(g_total=100_000, g_main=60_000)
    manager = SessionManager(budget=budget, tasks=reasoner.build_tasks(), event_bus=event_bus)
    engine = Agent(
        guard=_FakeGuard(),
        talker=_FakeTalker(),
        reasoner=reasoner,
        manager=manager,
        event_bus=event_bus,
    )
    ctx = engine.get_or_create("s1")

    async def _body():
        manager.start()          # 启动后台调度循环
        await engine.handle("s1", "口座を開きたい")
        await asyncio.sleep(0.1)   # 让后台调度循环推进任务
        await engine.handle("s1", "続き")
        await asyncio.sleep(0.1)
        await manager.stop()

    run_async(_body())

    # 业务事实由调度器任务写入（TaskContext.memory → SessionContext）
    assert ctx.read("facts") == [{"key": "国籍", "value": "日本", "status": "confirmed"}]
    # 调度器真实记账：每轮 1 个任务 × 100 token
    snap = manager.snapshot()
    sched_snap = snap["sessions"]["s1"]
    assert sched_snap["consumed"] >= 100, f"调度器应记账，consumed={sched_snap['consumed']}"
    assert snap["budget"]["used"] >= 100, f"全局应记账，used={snap['budget']['used']}"


def test_tasks_global_shared_build_once():
    """任务全局共享：build_tasks 只在引擎构造时调一次，多 session 复用同一批任务。

    三层（guard/talker/reasoner）为单例，任务定义与 session 无关；
    每个 session 只新建 ctx，状态经 ctx 隔离。
    """
    from kare.core.event import EventBus
    from kare.scheduler.quota import GlobalBudget
    from kare.scheduler.manager import SessionManager

    reasoner = _FakeReasoner()
    event_bus = EventBus()
    tasks = reasoner.build_tasks()   # 调一次 → reasoner.runs == 1
    manager = SessionManager(budget=GlobalBudget(100_000, 60_000), tasks=tasks, event_bus=event_bus)
    engine = Agent(
        guard=_FakeGuard(),
        talker=_FakeTalker(),
        reasoner=reasoner,
        manager=manager,
        event_bus=event_bus,
    )
    # 任务池全局共享
    assert reasoner.runs == 1, f"build_tasks 应只调一次，实际 {reasoner.runs}"
    assert len(manager.tasks) == 1, "任务池应含 1 个任务"

    # 多个 session 复用同一批任务（不重建）
    s1 = engine.get_or_create("s1")
    s2 = engine.get_or_create("s2")
    assert reasoner.runs == 1, f"创建 session 不应重建任务，实际 {reasoner.runs}"
    # 各 session 的 ctx 独立
    assert s1 is not s2, "ctx 应每 session 独立"


def test_user_input_event_triggers_subscribed_task():
    """USER_INPUT 事件应触发订阅它的任务（输入到达即触发，不等轮末）。"""
    from kare.core.event import EventType
    from kare.scheduler.quota import GlobalBudget
    from kare.scheduler.manager import SessionManager
    from kare.scheduler.trigger import TriggerSpec

    class _OnInputTask(ReasonerTask):
        task_prefix = "on_user_input"

        def __init__(self):
            super().__init__()
            self.trigger = TriggerSpec(on_events=frozenset({EventType.USER_INPUT}))

        async def run(self, ctx: TaskContext) -> TaskResult:
            sctx = ctx.memory
            sctx.write("user_input_fired", sctx.read("user_input_fired", 0) + 1)
            return TaskResult(task_id=self.task_id, actual_tokens=0)

    event_bus = EventBus()
    manager = SessionManager(budget=GlobalBudget(100_000, 60_000),
                             tasks=[_OnInputTask()], event_bus=event_bus)
    agent = Agent(guard=_FakeGuard(), talker=_FakeTalker(), reasoner=_FakeReasoner(),
                  manager=manager, event_bus=event_bus)

    async def _body():
        await agent.handle("s1", "こんにちは")
        await asyncio.sleep(0.1)
        assert agent.get_or_create("s1").read("user_input_fired", 0) >= 1, \
            "订阅 USER_INPUT 的任务应在输入到达时触发"

    async def _run():
        manager.start()
        try:
            await _body()
        finally:
            await manager.stop()

    run_async(_run())


def test_event_payload_reaches_task():
    """事件 payload 应经 ReadyTask → TaskContext 到达任务（run 读 ctx.event_payload）。

    验证 KC 类场景：发布带 missing_aspect/docs 的事件 → 订阅任务能读到。"""
    from kare.core.event import Event
    from kare.scheduler.quota import GlobalBudget
    from kare.scheduler.manager import SessionManager
    from kare.scheduler.trigger import TriggerSpec

    class _PayloadTask(ReasonerTask):
        task_prefix = "payload_task"

        def __init__(self):
            super().__init__()
            self.trigger = TriggerSpec(on_events=frozenset({"kc_incomplete"}))

        async def run(self, ctx: TaskContext) -> TaskResult:
            ctx.memory.write("seen_payload", ctx.event_payload)
            return TaskResult(task_id=self.task_id, actual_tokens=0)

    event_bus = EventBus()
    manager = SessionManager(budget=GlobalBudget(100_000, 60_000),
                             tasks=[_PayloadTask()], event_bus=event_bus)
    agent = Agent(guard=_FakeGuard(), talker=_FakeTalker(), reasoner=_FakeReasoner(),
                  manager=manager, event_bus=event_bus)

    payload = {"turn": 1, "query": "口座開設", "missing_aspect": "必要書類",
               "docs": [{"question": "Q", "answer": "A", "score": 0.9}]}

    async def _run():
        manager.start()
        try:
            agent.get_or_create("s1")   # 确保 session 存在（_on_event 才路由得到）
            event_bus.publish(Event("s1", "kc_incomplete", payload))
            await asyncio.sleep(0.2)
            seen = agent.get_or_create("s1").read("seen_payload")
            assert seen == payload, f"任务应读到事件 payload，实际 {seen}"
            assert seen["missing_aspect"] == "必要書類" and seen["docs"][0]["score"] == 0.9
        finally:
            await manager.stop()

    run_async(_run())


# ══════════════════════════════════════════════════════════════════════
# 7. Agent 多 session 管理
# ══════════════════════════════════════════════════════════════════════

def test_agent_multi_session():
    agent = Agent(
        guard=_FakeGuard(),
        talker=_FakeTalker(),
        reasoner=_FakeReasoner(),
    )
    s1 = agent.get_or_create("s1")
    s2 = agent.get_or_create("s2")
    assert s1 is not s2
    assert s1.session_id == "s1"
    assert s2.session_id == "s2"
    # 重复获取返回同一实例
    assert agent.get_or_create("s1") is s1
    snap = agent.snapshot()
    assert snap["session_count"] == 2
    agent.drop_session("s1")
    assert agent.snapshot()["session_count"] == 1


# ══════════════════════════════════════════════════════════════════════
# 8. Tool 扩展点可注入
# ══════════════════════════════════════════════════════════════════════

def test_tool_extension_point():
    tool = _FakeTool()
    result = run_async(tool.call(SessionContext(session_id="s1"), query="口座"))
    assert result.ok is True
    assert result.data == {"hit": "口座"}


# ══════════════════════════════════════════════════════════════════════
# 9. create_agent 统一入口
# ══════════════════════════════════════════════════════════════════════

def test_create_agent_basic():
    """用户只提供 guard/talker/background，create_agent 内部组装机制。"""
    from kare.core import AgentConfig, create_agent

    agent = create_agent(
        guard=_FakeGuard(),
        talker=_FakeTalker(),
        background=[_FakeReasonerTask()],   # 后台任务列表（框架自动调度）
        config=AgentConfig(g_total=100_000, g_main=60_000),
    )

    async def _body():
        agent.start()          # 启动后台调度循环
        result = await agent.handle("s1", "口座を開きたい")
        await asyncio.sleep(0.1)   # 让后台任务推进
        await agent.stop()
        return result

    outcome = run_async(_body())

    # 主流程正常：Talker 应答
    assert outcome.reply.content.startswith("应答-")
    assert outcome.turn.route == "talker"
    # 后台任务由调度器驱动：facts 被写入
    ctx = agent.get_or_create("s1")
    assert ctx.read("facts") == [{"key": "国籍", "value": "日本", "status": "confirmed"}]


def test_trace_records_guard_talker_tasks():
    """每轮处理 trace：guard / talker / 后台任务结果落到 ctx.trace（单槽）。"""
    from kare.core import AgentConfig, create_agent

    agent = create_agent(
        guard=_FakeGuard(),
        talker=_FakeTalker(),
        background=[_FakeReasonerTask()],
        config=AgentConfig(g_total=100_000, g_main=60_000),
    )

    async def _body():
        agent.start()
        await agent.handle("s1", "口座を開きたい")
        await asyncio.sleep(0.15)   # 让后台任务推进并落 trace
        await agent.stop()

    run_async(_body())

    tr = agent.get_or_create("s1").trace
    assert tr is not None, "应有 trace"
    assert tr["turn"] == 1
    assert tr["user"] == "口座を開きたい"
    assert tr["guard"]["action"] == "pass" and tr["guard"]["reason"] == "ok"
    assert tr["talker"]["route"] == "talker"
    assert tr["talker"]["quality_ok"] is True
    assert any(t["task_id"] == "fake_task" for t in tr["tasks"].get(1, [])), "后台任务结果应入 trace"
    assert tr["duration_ms"] >= 0


def test_trace_guard_blocked_no_talker():
    """Guard 拦截：trace 记录 guard，talker 标记 blocked。"""
    from kare.core import create_agent

    agent = create_agent(guard=_FakeGuard(GuardAction.END), talker=_FakeTalker())

    async def _body():
        await agent.handle("s1", "ありがとう")

    run_async(_body())

    tr = agent.get_or_create("s1").trace
    assert tr["guard"]["action"] == "end"
    assert tr["guard"]["reason"] == "bye"
    assert tr["talker"].get("blocked") is True


def test_create_agent_multiple_sessions_isolated():
    """多 session 状态隔离：各 session ctx 独立。"""
    from kare.core import create_agent

    agent = create_agent(
        guard=_FakeGuard(),
        talker=_FakeTalker(),
        background=[_FakeReasonerTask()],
    )

    async def _body():
        await agent.handle("s1", "hello")
        await agent.handle("s2", "world")
        await asyncio.sleep(0.1)

    run_async(_body())

    ctx1 = agent.get_or_create("s1")
    ctx2 = agent.get_or_create("s2")
    assert ctx1 is not ctx2, "各 session ctx 应独立"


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