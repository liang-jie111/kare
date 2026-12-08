"""agent-in-env 循环（Bench 模拟骨架，通用无业务设计）。

把 kare Agent 当作"策略"打一个 gym 风格 `Env`：
    reset → 读 obs 的客户问句 → agent 生成回复 → step(action=回复) → 下一问 → 直到终局。

逐轮收集 `EnvTurn`（含 debug 快照，来自框架自身的 guard/talker/trace），
终局携带 env 的 `info`（session / 评估，业务自定义，框架不解析）。
业务侧只提供"agent 怎么答"（默认 `agent.handle`）与"终局怎么评估"，其余骨架在此。
"""

from __future__ import annotations

import asyncio
import inspect
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from kare.core.env import Env


@dataclass
class AgentStep:
    """agent 一步的结果：回复文本 + 可选 debug 快照。"""

    reply: str
    debug: Optional[dict] = None


# 坐席策略：输入客户问句 + 轮次 → 一步结果
ActFn = Callable[[str, int], Awaitable[AgentStep]]


@dataclass
class EnvTurn:
    """一轮对话（客户问 → 坐席答）及其 debug。"""

    turn: int
    user_input: str                 # 客户问句
    reply: str                      # 坐席回复（env 的 action）
    debug: Optional[dict] = None    # debug_snapshot（guard/talker/trace/耗时）


@dataclass
class EpisodeResult:
    """一次完整 episode 的结果。"""

    turns: list[EnvTurn] = field(default_factory=list)
    info: dict = field(default_factory=dict)   # 终局 info（session / eval，框架不解析）
    terminated: bool = False
    truncated: bool = False

    @property
    def eval(self) -> Optional[dict]:
        """终局评估（业务判官塞进 info.eval；无则 None）。"""
        return self.info.get("eval")


def _json_safe(value: Any, depth: int = 0) -> Any:
    """递归把非 JSON 可序列化对象转成 str/基础类型（防业务塞对象进 persistent 时前端/xlsx 炸）。"""
    if depth > 8:
        return str(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v, depth + 1) for v in value]
    if hasattr(value, "to_dict"):
        try:
            return _json_safe(value.to_dict(), depth + 1)
        except Exception:  # noqa: BLE001
            pass
    return str(value)


def ctx_snapshot(ctx) -> Optional[dict]:
    """把 SessionContext 抽成可展示的 debug 快照（通用字段，不含业务键解析）。

    只读框架自身字段；`persistent`（facts/milestones 等业务累积状态）**整体透出**，
    框架不解析其键——与 guard.payload / talker.meta 的透出方式一致。
    `history` 不展开（前端已逐轮展示对话），只给轮数避免 debug 体量膨胀。
    """
    if ctx is None:
        return None
    return _json_safe({
        "turn_index": getattr(ctx, "turn_index", None),
        "ask_count": getattr(ctx, "ask_count", None),
        "gist": getattr(ctx, "gist", ""),
        "primary_intent": getattr(ctx, "primary_intent", ""),
        "persistent": getattr(ctx, "persistent", {}),
        "updated_at_turn": getattr(ctx, "updated_at_turn", {}),
        "history_turns": len(getattr(ctx, "history", [])),
    })


def debug_snapshot(outcome, ctx: Any = None) -> dict:
    """把 kare ctx 抽成统一 debug dict（guard / talker / tasks / 耗时 / ctx 快照）。

    只读框架自身的数据模型。guard/talker/耗时/后台 tasks 统一取自 **ctx.trace**
    （agent 每轮已写入，含 guard 4 路 payload、talker meta/prompt、ms、reasoner tasks），
    扁平透出避免从 outcome 重复抽一份；无 ctx.trace 时回退 outcome 顶层字段。
    guard.ms / talker.ms 为各段墙钟耗时（并行启动，duration ≈ max 二者 + 残差；
    短路轮 talker.ms = 被取消前的运行时长）。
    """
    trace = getattr(ctx, "trace", None) if ctx is not None else None
    if trace:
        g = trace.get("guard") or {}
        tk = trace.get("talker") or {}
        d = {
            "guard": {
                "action": g.get("action"),
                "reason": g.get("reason"),
                "payload": g.get("payload"),
                "ms": g.get("ms"),
            },
            "talker": {
                "route": tk.get("route"),
                "quality_ok": tk.get("quality_ok"),
                "meta": tk.get("meta"),
                "blocked": tk.get("blocked", False),
                "ms": tk.get("ms"),
            },
            "tasks": _json_safe((trace.get("tasks") or {}).get(trace.get("turn", 0) - 1, [])),
            "duration_ms": trace.get("duration_ms"),
        }
        d["ctx"] = ctx_snapshot(ctx)
        return d
    # 无 trace（异常/兼容路径）：从 outcome 抽精简字段
    d = {
        "guard": {
            "action": outcome.guard.action.value,
            "reason": outcome.guard.reason,
            "payload": outcome.guard.payload,
            "ms": (outcome.meta or {}).get("guard_ms"),
        },
        "talker": {
            "route": outcome.talker.route if outcome.talker else None,
            "quality_ok": outcome.talker.quality_ok if outcome.talker else None,
            "meta": outcome.talker.meta if outcome.talker else None,
            "ms": (outcome.meta or {}).get("talker_ms"),
        },
        "duration_ms": outcome.meta.get("duration_ms"),
    }
    if ctx is not None:
        d["ctx"] = ctx_snapshot(ctx)
    return d


async def default_act(agent, session_id: str, collect_debug: bool = True) -> ActFn:
    """缺省坐席策略：`agent.handle(session_id, user_input)` → 回复。

    collect_debug 时，每轮附 debug_snapshot（读 session ctx.trace）。
    """
    async def _act(user_input: str, turn_n: int) -> AgentStep:
        outcome = await agent.handle(session_id, user_input)
        reply = (outcome.reply.content or "").strip()
        debug = None
        if collect_debug:
            debug = debug_snapshot(outcome, agent.get_or_create(session_id))
        return AgentStep(reply=reply, debug=debug)
    return _act


async def run_episode(
    agent,
    env: Env,
    *,
    act: Optional[ActFn] = None,
    session_id: Optional[str] = None,
    max_turns: int = 15,
    seed: Optional[int] = None,
    options: Optional[dict] = None,
    collect_debug: bool = True,
    on_turn: Optional[Callable[[EnvTurn], Awaitable[None]]] = None,
    user_sim_sec_per_char: float = 0.0,
) -> EpisodeResult:
    """跑完整 episode：reset → 每轮 agent 答 → step → 直到终局/步数上限。

    - `act`：坐席策略，缺省 `agent.handle`（`default_act`）
    - `options`：透传 env.reset 的 options（如 persona/seed 选择），业务定义
    - `on_turn`：每轮完成后回调（流式推送用，如 SSE/NDJSON）
    - `user_sim_sec_per_char`：模拟真人回应速度（秒/字，默认 0=不启用）。
      每句用户消息 m 字 → 该用户轮至少耗时 `m * n` 秒：从上一句坐席回复完成算起，
      已耗时（含 env 生成下一句的延迟）不足则补齐等待，超时则不再等。
    - 返回 `EpisodeResult`（turns + 终局 info）
    """
    sid = session_id or f"ep_{uuid.uuid4().hex[:8]}"
    if act is None:
        act = await default_act(agent, sid, collect_debug)

    obs, info = await env.reset(seed, options)
    turns: list[EnvTurn] = []
    user_input = (obs.get("latest_user") or "").strip()
    last_reply_monotonic = 0.0

    terminated = truncated = False
    for turn_n in range(1, max_turns + 1):
        # 模拟真人打字：该用户轮需 >= len(user_input) * n 秒（首轮无前置回复不等待）
        if user_sim_sec_per_char > 0.0 and last_reply_monotonic > 0.0:
            need = len(user_input) * user_sim_sec_per_char
            have = time.monotonic() - last_reply_monotonic
            if have < need:
                await asyncio.sleep(need - have)
        raw = act(user_input, turn_n)
        if inspect.isawaitable(raw):
            raw = await raw
        step = raw if isinstance(raw, AgentStep) else AgentStep(reply=str(raw))
        last_reply_monotonic = time.monotonic()   # 坐席答完时刻（=用户开始本轮动笔）
        obs, _reward, terminated, truncated, info = await env.step(step.reply)

        t = EnvTurn(turn=turn_n, user_input=user_input, reply=step.reply, debug=step.debug)
        turns.append(t)
        if on_turn is not None:
            await on_turn(t)

        if terminated or truncated:
            break
        user_input = (obs.get("latest_user") or "").strip()

    return EpisodeResult(turns=turns, info=info, terminated=terminated, truncated=truncated)