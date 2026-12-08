"""agent-in-env 循环（run_episode / debug_snapshot）与 HttpEnvClient 测试。"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from types import SimpleNamespace

import httpx
import pytest

from kare.core import AgentStep, Env, EnvTurn, EpisodeResult, debug_snapshot, run_episode
from kare.tool import HttpEnvClient


class _FakeEnv(Env):
    """假 env：固定问句序列，第 terminate_after 步自然终止。"""

    def __init__(self, questions, terminate_after=2, eval_info=None):
        self.questions = questions
        self.terminate_after = terminate_after
        self.eval_info = eval_info or {"score": 80}
        self.step_count = 0
        self.actions: list[str] = []
        self.resets = 0

    async def reset(self, seed=None, options=None):
        self.resets += 1
        return {"latest_user": self.questions[0]}, {"persona": "P01"}

    async def step(self, action):
        self.actions.append(action)
        self.step_count += 1
        terminated = self.step_count >= self.terminate_after
        nxt = self.questions[self.step_count] if self.step_count < len(self.questions) else ""
        return ({"latest_user": nxt}, 0.0, terminated, False, {"eval": self.eval_info})


@pytest.mark.asyncio
async def test_run_episode_collects_turns_and_terminal_info():
    env = _FakeEnv(["q1", "q2", "q3"], terminate_after=2)

    async def act(user_input, turn_n):
        return AgentStep(reply=f"answer-{user_input}", debug={"route": "kc_rag"})

    result = await run_episode(agent=None, env=env, act=act, max_turns=5, seed=42,
                               options={"persona_index": 0})

    assert isinstance(result, EpisodeResult)
    assert len(result.turns) == 2
    assert result.turns[0].user_input == "q1" and result.turns[0].reply == "answer-q1"
    assert result.turns[1].user_input == "q2" and result.turns[1].reply == "answer-q2"
    assert result.turns[1].debug == {"route": "kc_rag"}, "debug 应随 AgentStep 透传"
    assert env.actions == ["answer-q1", "answer-q2"], "env.step 按轮接收坐席回复"
    assert result.terminated is True and result.truncated is False
    assert result.eval == {"score": 80}, "终局 info.eval 应可达"
    assert env.resets == 1


@pytest.mark.asyncio
async def test_run_episode_on_turn_callback_streams():
    env = _FakeEnv(["q1", "q2"], terminate_after=1)
    seen: list[EnvTurn] = []

    async def on_turn(t: EnvTurn):
        seen.append(t)

    result = await run_episode(agent=None, env=env, act=lambda u, n: AgentStep(reply="r"),
                               on_turn=on_turn)

    assert [t.turn for t in seen] == [1], "on_turn 每轮触发"
    assert result.turns[0].turn == 1


@pytest.mark.asyncio
async def test_run_episode_truncated_by_max_turns():
    env = _FakeEnv(["q1", "q2", "q3"], terminate_after=99)   # 永不自然终止

    async def act(user_input, turn_n):
        return AgentStep(reply="r")

    result = await run_episode(agent=None, env=env, act=act, max_turns=3)

    assert len(result.turns) == 3
    assert result.truncated is False and result.terminated is False, "步数上限不置终止标记"


@pytest.mark.asyncio
async def test_run_episode_user_sim_pacing(monkeypatch):
    """user_sim_sec_per_char：每轮用户消息按 字数*n 补齐等待；首轮与默认均不等待。"""
    env = _FakeEnv(["q1", "q2", "q3"], terminate_after=2)
    sleeps: list[float] = []

    async def _fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr("asyncio.sleep", _fake_sleep)

    async def act(user_input, turn_n):
        return AgentStep(reply="r")

    result = await run_episode(
        agent=None, env=env, act=act, max_turns=5,
        user_sim_sec_per_char=0.5,
    )
    assert len(result.turns) == 2
    # turn1(q1) 无前置回复不等待；turn2(q2, 2字) 需 2*0.5=1.0s，env 瞬时返回 → sleep≈1.0
    assert len(sleeps) == 1
    assert sleeps[0] == pytest.approx(1.0, rel=0.05)

    # 默认 user_sim_sec_per_char=0.0 不触发任何等待
    sleeps.clear()
    await run_episode(agent=None, env=_FakeEnv(["q1", "q2"], terminate_after=1),
                      act=act, max_turns=5)
    assert sleeps == []


def test_debug_snapshot_extracts_framework_fields():
    outcome = SimpleNamespace(
        guard=SimpleNamespace(action=SimpleNamespace(value="pass"),
                              reason="normal", payload={"is_safe": True}),
        talker=SimpleNamespace(route="kc_rag", quality_ok=True,
                               meta={"docs": 3, "kc": {"is_complete": True}}),
        meta={"duration_ms": 42},
    )
    # ctx.trace 是 agent 每轮写入的权威来源：guard/talker/tasks/耗时统一取自它
    ctx = SimpleNamespace(trace={
        "turn": 2, "tasks": {1: [{"task_id": "t1"}]},
        "guard": {"action": "pass", "reason": "normal",
                  "payload": {"is_safe": True}, "ms": 10},
        "talker": {"route": "kc_rag", "quality_ok": True,
                   "meta": {"docs": 3, "kc": {"is_complete": True}}, "ms": 32},
        "duration_ms": 42,
    })

    d = debug_snapshot(outcome, ctx)
    assert d["guard"]["action"] == "pass" and d["guard"]["payload"]["is_safe"] is True
    assert d["talker"]["route"] == "kc_rag" and d["talker"]["meta"]["docs"] == 3
    assert d["duration_ms"] == 42
    assert d["tasks"] == [{"task_id": "t1"}], "reasoner 后台任务应透出"
    assert "trace" not in d, "去重：trace 不再整包透出"


# ══════════════════════════════════════════════════════════════════
# HttpEnvClient
# ══════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_http_env_client_reset_step_close():
    calls: list[tuple] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path == "/v1/env":
            return httpx.Response(200, json={"env_id": "e1"})
        if request.url.path == "/v1/env/e1/reset":
            return httpx.Response(200, json={"obs": {"latest_user": "q1"}, "info": {}})
        if request.url.path == "/v1/env/e1/step":
            return httpx.Response(200, json={
                "obs": {"latest_user": "q2"}, "reward": 0.0,
                "terminated": True, "truncated": False, "info": {"eval": {"score": 90}}})
        if request.url.path == "/v1/env/e1":
            return httpx.Response(200, json={"status": "closed"})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        env = HttpEnvClient("http://test", client=client)

        created = await env.create(max_turns=5, personas=None)
        assert created["env_id"] == "e1"

        obs, info = await env.reset(seed=42, options={"persona_index": 0})
        assert obs["latest_user"] == "q1"

        obs, reward, term, trunc, info = await env.step("reply")
        assert term is True and trunc is False and info["eval"]["score"] == 90
        assert reward == 0.0

        await env.close()

    assert ("POST", "/v1/env") in calls
    assert ("POST", "/v1/env/e1/reset") in calls
    assert ("POST", "/v1/env/e1/step") in calls
    assert ("DELETE", "/v1/env/e1") in calls


@pytest.mark.asyncio
async def test_http_env_client_step_without_create_raises():
    transport = httpx.MockTransport(lambda r: httpx.Response(404))
    async with httpx.AsyncClient(transport=transport) as client:
        env = HttpEnvClient("http://test", client=client)
        with pytest.raises(RuntimeError):
            await env.step("r")