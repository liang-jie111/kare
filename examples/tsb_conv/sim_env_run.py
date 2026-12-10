"""用 kare TSB agent 当坐席，对接 UserSimEnv（客户模拟器）跑多轮对话，记录会话与终局评估。

使用框架层的 `run_episode` + `HttpEnvClient`（Bench 模拟骨架）：
    reset（画像×首问）→ 每轮 kare agent 答 → env.step → 直到终局 → 读 info.eval。

模拟真人回应速度：每字耗时 `USER_SIM_SEC_PER_CHAR` 秒，用户消息 m 字 → 该用户轮
至少耗时 m*n 秒（不足则补齐等待），便于还原真实对话墙钟时长。

运行（kare 仓库根）：
    python -m examples.tsb_conv.sim_env_run
    # 或 python examples/tsb_conv/sim_env_run.py
结果写到 examples/tsb_conv/sim_results.json（每 episode 含 wall_sec 墙钟耗时）。
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kare.core import run_episode
from kare.tool import HttpEnvClient

from examples.tsb_conv.app import build_agent

BASE = "http://10.112.2.46:8094"
OUT = str(Path(__file__).resolve().parent / "sim_results.json")
MAX_TURNS = 12

# 模拟真人：每字耗时秒数（约 5 字/秒，可调）。0 可关闭等待。
USER_SIM_SEC_PER_CHAR = 0.2

# 3 个 episode：不同画像 × 不同首问
EPISODES = [
    {"name": "ep1_个人普通", "persona_index": 0, "seed_index": 0},   # P01 個人普通 WEB
    {"name": "ep2_法人",     "persona_index": 2, "seed_index": 2},   # P03 法人 店頭
    {"name": "ep3_在留",     "persona_index": 4, "seed_index": 3},   # P05
]


def _episode_payload(name: str, result, wall_sec: float = 0.0) -> dict:
    """EpisodeResult → 落盘 dict（turns 从 debug 快照提取 route/guard/quality）。"""
    return {
        "name": name,
        "persona": result.info.get("persona_id"),
        "terminated": result.terminated,
        "truncated": result.truncated,
        "end_reason": result.info.get("end_reason"),
        "wall_sec": round(wall_sec, 1),
        "turns": [
            {
                "turn": t.turn,
                "customer": t.user_input,
                "agent": t.reply,
                "route": (t.debug or {}).get("talker", {}).get("route") if t.debug else None,
                "guard": (t.debug or {}).get("guard", {}).get("reason") if t.debug else None,
                "quality_ok": (t.debug or {}).get("talker", {}).get("quality_ok") if t.debug else None,
            }
            for t in result.turns
        ],
        "session": result.info.get("session"),
        "eval": result.eval,
    }


async def run_episode_once(agent, ep: dict, base: str = BASE,
                           max_turns: int = MAX_TURNS,
                           user_sim_sec_per_char: float = USER_SIM_SEC_PER_CHAR) -> dict:
    """单个 episode：HttpEnvClient + 框架 run_episode，同时返回墙钟耗时。"""
    env = HttpEnvClient(base)
    await env.create(max_turns=max_turns)
    t0 = time.monotonic()
    try:
        result = await run_episode(
            agent, env,
            session_id=f"sim_{ep['name']}",
            seed=42,
            options={"persona_index": ep["persona_index"], "seed_index": ep["seed_index"]},
            max_turns=max_turns,
            user_sim_sec_per_char=user_sim_sec_per_char,
        )
        return _episode_payload(ep["name"], result, wall_sec=time.monotonic() - t0)
    finally:
        await env.close()


async def main() -> None:
    agent, talker, cfg = await build_agent("examples/tsb_conv/config.json")
    agent.start()
    try:
        results = []
        for ep in EPISODES:
            print(f"\n===== {ep['name']} =====", flush=True)
            episode = await run_episode_once(agent, ep)
            results.append(episode)
            print(f"  wall_sec={episode['wall_sec']}s, turns={len(episode['turns'])}", flush=True)
            print(json.dumps(episode, ensure_ascii=False, indent=2)[:3000])
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\n结果已保存: {OUT}")
    finally:
        await agent.stop()
        await talker.retriever.close()


if __name__ == "__main__":
    asyncio.run(main())