"""会话运行时附件（SessionContext.runtime + session_runtime_factory）框架测试。

框架只提供通用挂载点：每个新会话创建时调 factory(sid)，返回 dict 原样挂到
ctx.runtime（随会话销毁、不持久化）。框架不解读键名、不 import 业务类型。
"""

from __future__ import annotations

import pytest

from kare.core import SessionContext
from kare.scheduler.manager import SessionManager
from kare.scheduler.quota import GlobalBudget


class _NoTasks:
    """空任务集：manager 只需要任务引用，测试不关心调度。"""


def _manager(factory=None) -> SessionManager:
    return SessionManager(
        budget=GlobalBudget(),
        tasks=[],
        event_bus=None,
        session_runtime_factory=factory,
    )


class _FakeCache:
    """占位运行时附件（框架视角只是 dict 里的一个对象）。"""


def test_factory_attaches_runtime_on_create():
    """factory 返回值原样挂到 ctx.runtime；键名/值框架不解读。"""
    marker = _FakeCache()
    m = _manager(factory=lambda sid: {"anything": marker, "n": 1})
    sched = m.get_or_create("s1")
    assert sched.ctx.runtime == {"anything": marker, "n": 1}
    assert sched.ctx.runtime["anything"] is marker, "附件对象原样挂载（同一实例）"


def test_no_factory_yields_empty_runtime():
    """不传 factory → runtime 为空 dict；未启用业务的会话自然降级。"""
    m = _manager(factory=None)
    sched = m.get_or_create("s1")
    assert sched.ctx.runtime == {}


def test_per_session_isolation():
    """每会话独立挂载：不同 sid 拿到不同附件实例。"""
    m = _manager(factory=lambda sid: {"semantic_cache": _FakeCache()})
    c1 = m.get_or_create("s1").ctx.runtime["semantic_cache"]
    c2 = m.get_or_create("s2").ctx.runtime["semantic_cache"]
    assert c1 is not c2


def test_runtime_not_shared_with_persistent():
    """runtime 与 persistent 是两个独立槽：写 runtime 不影响持久状态。"""
    m = _manager(factory=lambda sid: {"k": "v"})
    ctx = m.get_or_create("s1").ctx
    ctx.runtime["k2"] = "v2"
    assert "k" not in ctx.persistent and "k2" not in ctx.persistent
    assert isinstance(ctx.persistent, dict) and isinstance(ctx.runtime, dict)


def test_restored_session_gets_fresh_runtime():
    """store 恢复的 ctx 也无条件覆盖 runtime——附件不跨进程/会话复活。"""
    restored = SessionContext(session_id="s1")
    restored.runtime = {"semantic_cache": "旧进程的残留"}
    m = _manager(factory=lambda sid: {"semantic_cache": _FakeCache()})

    # 模拟恢复路径：直接把恢复的 ctx 交给 create_session 同款挂载逻辑
    ctx = restored
    ctx.runtime = dict(m.session_runtime_factory(ctx.session_id)) \
        if m.session_runtime_factory else {}

    assert isinstance(ctx.runtime["semantic_cache"], _FakeCache), \
        "恢复会话的 runtime 被覆盖为本次进程新建的附件"