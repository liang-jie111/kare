"""ReasonerTask 抽象与触发条件。

所有被调度的任务实现统一接口：元信息（task_id / 优先级 / 成本 / 是否同步）、
触发条件（trigger）、完整执行（run）与轻量降级（degrade）、准入成本估算。

**任务是无状态的**：`run(ctx)` 输入上下文、产出结果，不持有任何自身状态。
业务状态在 `ctx.memory`（SessionContext）；触发记账（上次触发轮次/时间）由
调度器（SessionScheduler）持有，任务只管"我该干什么"。
"""

from __future__ import annotations

import types
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

from kare.core.event import EventType
from kare.scheduler.models import COST_DEFAULT_TOKENS, CostClass, Level
from kare.scheduler.priority import PrioritySpec

if TYPE_CHECKING:
    from kare.core.message import Turn


def _freeze_value(value: Any) -> Any:
    """递归转不可变：list→tuple / set→frozenset / dict→只读 MappingProxyType。

    冻结后 in-place 变更（append/update/add）自然报错——这是无状态约束
    对"修改内部可变对象"的拦截（__setattr__ 只管属性赋值，拦不到容器内部变更）。
    """
    if isinstance(value, list):
        return tuple(_freeze_value(v) for v in value)
    if isinstance(value, set):
        return frozenset(value)
    if isinstance(value, dict):
        return types.MappingProxyType({k: _freeze_value(v) for k, v in value.items()})
    return value


@dataclass
class TaskContext:
    """任务执行上下文。

    调度器在自然检查点（每次 LLM 调用之间）构造并传入，任务从它读取所需的一切。
    不持有 ctx 的写权限（写走 kare.core 的 SessionContext），只读当前状态快照。
    """

    session_id: str
    turn: int                # 当前轮次
    now: float               # 单调时钟（秒）
    memory: Any              # 只读的 AgentState 快照（Talker 可读层）
    llm: Any                 # LLM 客户端（bedrock/openai）
    history: tuple["Turn", ...] = ()   # 只读对话记录（含当轮；框架从 ctx.history 构建，任务不写）
    recent_events: frozenset[EventType] = frozenset()
    event_payload: dict | None = None  # 触发本任务的事件负载（事件驱动任务用；轮询触发为 None）
    upstream_ready: frozenset[str] = frozenset()  # 本次已产出/就绪的上游任务 id
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskResult:
    """任务执行结果。调度器用它做真实记账校准：actual_tokens 来自 LLM API 的 usage。"""

    task_id: str
    actual_tokens: int = 0       # API usage 的真实消耗（input + output）
    level: Level = Level.L0      # 实际执行的档位
    outputs: dict[str, Any] = field(default_factory=dict)  # 产物（写入 ctx.persistent）
    error: Optional[str] = None


class ReasonerTask(ABC):
    """所有调度对象的统一抽象（**无状态，运行时冻结**）。

    调度器只依赖本抽象，不感知具体任务逻辑。三类方法：
    - 元信息：task_id / priority / sync / cost_class（准入与触发用）
    - 触发：trigger（TriggerSpec，见 trigger.py）——只是声明，判定由调度器做
    - 执行：run（完整版）/ degrade（轻量版）/ estimate_cost（准入精估）

    **无状态约束（运行时强制）**：任务可以有内部变量（构造时在 `__init__` 里
    设的配置，run 只读），但**不允许在 run 期间维护运行状态**。机制：
    `__init_subclass__` 自动包裹 `run`，进入 run 即冻结实例——
    - 属性赋值（`self.x = ...`）抛 AttributeError；
    - 可变容器就地转为不可变（list/dict/set），in-place 变更（append/update）报错；
    - `_test_` 前缀属性豁免（测试/观测钩子，非生产状态，勿用于业务）。
    业务状态应经 `ctx.memory`（SessionContext）读写，触发记账由 SessionScheduler 持有。

    **task_id 是身份标识，非运行时状态**：由 `类型前缀 + 实例参数` 生成，
    在构造时确定（见 `task_id_for`）。同类型同参数的任务 id 相同（可跨
    session 复用）；同类型不同参数的任务 id 不同（调度器可区分）。
    """

    # 类型前缀：子类声明，参与 task_id 生成（如 "extract_facts"）
    task_prefix: str = ""

    # 准入/成本元信息（唯一来源）：默认全默认值；用 @priority 装饰器覆盖。
    # task 不持有单独的 priority / sync / cost_class 属性，调度器统一读本 spec。
    priority_spec: PrioritySpec = PrioritySpec()

    def __setattr__(self, name: str, value: Any) -> None:
        """无状态约束：冻结后（进入 run）禁止写实例属性。

        允许 `__init__` 里的内部变量/配置；`_frozen` 标记自身豁免；
        其余任何写入抛 AttributeError，提醒任务不应维护运行状态。
        """
        if name != "_frozen" and getattr(self, "_frozen", False):
            raise AttributeError(
                f"{type(self).__name__} 是无状态 ReasonerTask："
                f"run 期间禁止修改实例属性 {name!r}"
            )
        super().__setattr__(name, value)

    def __init_subclass__(cls, **kwargs):
        """自动包裹 run：进入即冻结实例，强制无状态约束。

        - 属性赋值（`self.x = ...`）被 `__setattr__` 拒绝
        - 可变容器（list/dict/set）就地转为不可变，in-place 变更（append 等）报错
        - `_test_` 前缀属性豁免（测试/观测钩子，非生产状态）
        """
        super().__init_subclass__(**kwargs)
        orig_run = cls.__dict__.get("run")
        if orig_run is None:
            return

        async def _guarded_run(self, ctx):
            self._frozen = True   # 进入 run 即冻结：之后 self.x = ... 被拒绝
            for name, value in list(self.__dict__.items()):
                if name == "_frozen" or name.startswith("_test_"):
                    continue
                frozen = _freeze_value(value)
                if frozen is not value:
                    object.__setattr__(self, name, frozen)   # 绕过 __setattr__（已冻结）
            return await orig_run(self, ctx)

        _guarded_run.__name__ = orig_run.__name__
        _guarded_run.__doc__ = orig_run.__doc__
        cls.run = _guarded_run

    def __init__(self, *id_parts: object) -> None:
        """构造任务实例，生成身份 task_id。

        Args:
            *id_parts: 实例参数，参与 task_id 生成。无参时用 task_prefix 本身。
        """
        self.task_id: str = self.task_id_for(*id_parts)

    @classmethod
    def task_id_for(cls, *parts: object) -> str:
        """生成规范化 task_id：`task_prefix[:param1:param2]`。

        同类型同参数 → 相同 id（跨 session 共享）；同类型不同参数 → 不同 id。
        """
        if not cls.task_prefix:
            raise ValueError(f"{cls.__name__} 必须声明 task_prefix")
        if not parts:
            return cls.task_prefix
        joined = ":".join(str(p) for p in parts)
        return f"{cls.task_prefix}:{joined}"

    # ---- 执行 ----
    @abstractmethod
    async def run(self, ctx: TaskContext) -> TaskResult:
        """完整版执行（Level.L0）。返回产物与真实 token 消耗。"""

    def degrade(self, ctx: TaskContext) -> TaskResult:
        """轻量版执行（Level.L1/L2）。默认实现：跳过并返回空结果。

        任务可覆写为真正的轻量逻辑（如 B2 降级为只跑 A1 的事实刷新）。
        """
        return TaskResult(task_id=self.task_id, actual_tokens=0, level=Level.L1)

    # ---- 成本估算 ----
    def estimate_cost(self, ctx: TaskContext) -> int:
        """准入用精估：优先用"输入 + 上次实际输出"（由调用方注入），兜底用 cost_class。"""
        cached = (ctx.extra or {}).get("last_actual_tokens")
        if cached:
            return cached
        return COST_DEFAULT_TOKENS.get(self.priority_spec.cost_class, 500)

    def degraded_cost(self, ctx: TaskContext) -> int:
        """降级版成本：L1 通常显著低于 L0。"""
        return max(1, int(self.estimate_cost(ctx) * 0.2))


def make_debug_task(
    task_prefix: str,
    priority: int = 3,
    cost_class: CostClass = CostClass.LOW,
    sync: bool = False,
) -> ReasonerTask:
    """测试/原型用：创建一个打印式假任务，便于验证调度循环。

    task_prefix 参与 task_id 生成（无参 → task_id = task_prefix）。
    """
    from kare.scheduler.trigger import TriggerSpec

    spec = TriggerSpec()

    class _DebugTask(ReasonerTask):
        task_prefix = task_prefix
        priority_spec = PrioritySpec(base_priority=priority, sync=sync, cost_class=cost_class)

        async def run(self, ctx: TaskContext) -> TaskResult:
            # 模拟 LLM 调用（自然检查点）
            await asyncio_sleep(0.01)
            return TaskResult(
                task_id=self.task_id,
                actual_tokens=COST_DEFAULT_TOKENS.get(self.priority_spec.cost_class, 100),
                level=Level.L0,
                outputs={"debug": True, "turn": ctx.turn},
            )

    task = _DebugTask()
    task.trigger = spec  # type: ignore[attr-defined]
    return task


def asyncio_sleep(seconds: float) -> Any:
    import asyncio

    return asyncio.sleep(seconds)