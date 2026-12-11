"""KARE 对话模拟服务（业务层编排）：前端 + 编排后端，驱动 UserSimEnv + kare agent。

前端不直连 env（env 只扮演客户，坐席回复要调用方给）——本服务内置 kare agent 当坐席，
把 `run_episode`（框架层）包成 API：

  GET  /                          → 前端页面（web_ui/sim.html）
  GET  /api/sim/seeds?env_base=    → 代理 env 服务首问池
  GET  /api/sim/personas?env_base= → 代理 env 服务画像
  POST /api/sim/run                → 跑完整个 episode，返回 {turns[], eval, ...}
  POST /api/sim/run_stream         → 同上但 NDJSON 逐轮推送（每行一个 turn / eval / error）

Run:
    python -m examples.tsb_conv.sim_server
    # 或 python examples/tsb_conv/sim_server.py [--host --port]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx

from kare.core import EnvTurn, run_episode
from kare.tool import HttpEnvClient

from examples.tsb_conv.app import build_agent

logger = logging.getLogger("kare.sim")

_DEFAULT_ENV = "http://10.112.2.46:8094"
_ENV_TIMEOUT = 1200.0  # env step 含客户模拟 LLM + 终局整通评分（5 维+一致性质检，实测 ~486s 且随负载波动），给足超时
_WEB_UI = Path(__file__).resolve().parent / "web_ui"


# =============================================================================
# models
# =============================================================================

class SimRunRequest(BaseModel):
    env_base: str = Field(_DEFAULT_ENV, description="UserSimEnv 服务地址")
    simulator: str = Field("probe", description="probe=自由客户(画像+首问) / journey=剧本客户(chain_id)")
    persona_index: int = Field(0, description="画像下标（probe，对应 /personas）")
    chain_id: Optional[str] = Field(None, description="剧本 id（journey，对应 /chains）")
    seed_index: Optional[int] = Field(None, description="首问池下标（probe，对应 /seeds）")
    first_query: Optional[str] = Field(None, description="直接指定首问文本（优先于 seed_index）")
    seed: int = Field(42, description="reset 随机种子")
    max_turns: int = Field(12, description="本轮步数上限")
    session_tag: str = Field("sim", description="session_id 前缀")


class SimRunAllRequest(BaseModel):
    """批量跑全部首问（probe）或全部剧本（journey），结果写 xlsx。"""

    env_base: str = Field(_DEFAULT_ENV, description="UserSimEnv 服务地址")
    simulator: str = Field("probe", description="probe=跑全部首问 / journey=跑全部剧本")
    persona_index: int = Field(0, description="画像下标（probe）")
    max_turns: int = Field(12, description="每 episode 步数上限")
    concurrency: int = Field(4, description="并行 episode 数（每个独立 env 实例）")
    seed_start: Optional[int] = Field(None, description="首问下标范围起点（含）")
    seed_end: Optional[int] = Field(None, description="首问下标范围终点（不含）")
    seed: int = Field(42, description="reset 随机种子")


# =============================================================================
# lifespan
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    config_path = os.environ.get("KARE_CONFIG_PATH",
                                 str(Path(__file__).resolve().parent / "config.json"))
    agent, talker, cfg = await build_agent(config_path)
    agent.start()
    app.state.agent = agent
    app.state.talker = talker
    logger.info("KARE sim server started: talker=%s retriever=%s",
                type(talker).__name__,
                type(getattr(talker, "retriever", None)).__name__)
    try:
        yield
    finally:
        await agent.stop()
        try:
            await talker.retriever.close()
        except Exception:  # noqa: BLE001
            pass
        logger.info("KARE sim server shut down")


app = FastAPI(title="KARE 对话模拟", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=False,
    allow_methods=["*"], allow_headers=["*"],
)


# =============================================================================
# helpers
# =============================================================================

def _options(req: SimRunRequest) -> Dict[str, Any]:
    """reset options：只带非空字段（首问；persona 已在 create 时定）。

    journey 剧本模式首句由剧本驱动，不传 seed_index / first_query。
    """
    if req.simulator == "journey":
        return {}
    opts: Dict[str, Any] = {}
    if req.seed_index is not None:
        opts["seed_index"] = req.seed_index
    if req.first_query:
        opts["first_query"] = req.first_query
    return opts


def _env_create_kwargs(simulator: str, persona_index: int, chain_id: Optional[str],
                       max_turns: int) -> Dict[str, Any]:
    """按 simulator 组装 env create 参数：probe 传画像，journey 传剧本。"""
    if simulator == "journey":
        if not chain_id:
            raise ValueError("journey 模式需要 chain_id")
        return {"simulator": "journey", "chain_id": chain_id, "max_turns": max_turns}
    return {"max_turns": max_turns, "persona_index": persona_index}


def _turn_dict(t: EnvTurn) -> dict:
    """EnvTurn → 前端可渲染 dict（含完整 debug 快照）。"""
    return {
        "turn": t.turn,
        "customer": t.user_input,
        "agent": t.reply,
        "debug": t.debug,   # guard / talker / trace / duration_ms
    }


def _info_persona(info: Dict[str, Any]) -> Any:
    """新服务（kare_bench）persona 读取：info.extras.persona.persona_id。"""
    p = (info.get("extras") or {}).get("persona") or {}
    return p.get("persona_id")


def _info_eval(info: Dict[str, Any]) -> Any:
    """新服务（kare_bench）eval 读取：info.extras.eval（终局）。"""
    return (info.get("extras") or {}).get("eval")


def _episode_summary(result, sid: str) -> dict:
    return {
        "persona": _info_persona(result.info),
        "terminated": result.terminated,
        "truncated": result.truncated,
        "end_reason": result.info.get("end_reason"),
        "session": {"session_id": sid},
        "eval": _info_eval(result.info),
    }


# =============================================================================
# 资源代理（env 服务的内置首问/画像，前端下拉用）
# =============================================================================

@app.get("/api/sim/seeds")
async def sim_seeds(env_base: str = _DEFAULT_ENV) -> JSONResponse:
    async with httpx.AsyncClient(timeout=15.0) as c:
        r = await c.get(f"{env_base.rstrip('/')}/v1/env/seeds")
        return JSONResponse(r.json())


@app.get("/api/sim/personas")
async def sim_personas(env_base: str = _DEFAULT_ENV) -> JSONResponse:
    async with httpx.AsyncClient(timeout=15.0) as c:
        r = await c.get(f"{env_base.rstrip('/')}/v1/env/personas")
        return JSONResponse(r.json())


@app.get("/api/sim/chains")
async def sim_chains(env_base: str = _DEFAULT_ENV) -> JSONResponse:
    """journey 剧本列表（新增模式）。"""
    async with httpx.AsyncClient(timeout=15.0) as c:
        r = await c.get(f"{env_base.rstrip('/')}/v1/env/chains")
        return JSONResponse(r.json())


# =============================================================================
# 跑 episode
# =============================================================================

@app.post("/api/sim/run")
async def sim_run(req: SimRunRequest) -> JSONResponse:
    """跑完整 episode（一次性返回）。"""
    agent = app.state.agent
    env = HttpEnvClient(req.env_base, timeout=_ENV_TIMEOUT)
    await env.create(**_env_create_kwargs(req.simulator, req.persona_index,
                                          req.chain_id, req.max_turns))
    sid = f"{req.session_tag}_{uuid.uuid4().hex[:8]}"
    try:
        result = await run_episode(
            agent, env,
            session_id=sid,
            seed=req.seed, options=_options(req), max_turns=req.max_turns,
        )
    finally:
        await env.close()
        agent.drop_session(sid)
    return JSONResponse({
        "turns": [_turn_dict(t) for t in result.turns],
        **_episode_summary(result, sid),
    })


@app.post("/api/sim/run_stream")
async def sim_run_stream(req: SimRunRequest) -> StreamingResponse:
    """跑 episode，NDJSON 逐轮推送：每行 `{"type":"turn"|"eval"|"error", ...}`。"""
    agent = app.state.agent
    env = HttpEnvClient(req.env_base, timeout=_ENV_TIMEOUT)
    await env.create(**_env_create_kwargs(req.simulator, req.persona_index,
                                          req.chain_id, req.max_turns))

    async def gen():
        q: asyncio.Queue = asyncio.Queue()

        async def on_turn(t: EnvTurn):
            await q.put({"type": "turn", "turn": _turn_dict(t)})

        async def run():
            sid = f"{req.session_tag}_{uuid.uuid4().hex[:8]}"
            try:
                result = await run_episode(
                    agent, env,
                    session_id=sid,
                    seed=req.seed, options=_options(req),
                    max_turns=req.max_turns, on_turn=on_turn,
                )
                await q.put({"type": "eval", **_episode_summary(result, sid)})
            except Exception as e:  # noqa: BLE001
                logger.error("sim run failed: %s", e, exc_info=True)
                await q.put({"type": "error", "error": f"{type(e).__name__}: {e}"})
            finally:
                agent.drop_session(sid)
                await q.put(None)   # 哨兵

        task = asyncio.create_task(run())
        try:
            while True:
                item = await q.get()
                if item is None:
                    break
                yield json.dumps(item, ensure_ascii=False) + "\n"
        finally:
            task.cancel()
            await env.close()

    return StreamingResponse(gen(), media_type="application/x-ndjson")


# =============================================================================
# 批量跑全部首问 + xlsx 导出
# =============================================================================

_XLSX_DIR = Path(__file__).resolve().parent / "xlsx_out"

# 全局批量并发闸：同时最多 N 个 run_all 在跑（防多人触发打爆 LLM/env/内存）
_MAX_BATCH = 4
_batch_gate = asyncio.Semaphore(_MAX_BATCH)


def _episode_full(seed_index: int, first_query: str, result, sid: str) -> dict:
    """单个 seed episode（含完整 debug 轮次）→ 供 xlsx 导出的 dict。"""
    return {
        "seq": seed_index,
        "seed_index": seed_index,
        "first_query": first_query,
        "persona": _info_persona(result.info),
        "terminated": result.terminated,
        "truncated": result.truncated,
        "end_reason": result.info.get("end_reason"),
        "turns": [_turn_dict(t) for t in result.turns],
        "session": {"session_id": sid},
        "eval": _info_eval(result.info),
    }


def _eval_dims(ev: dict) -> dict:
    """取 eval 的维度分：兼容平铺（journey 8 维直接在顶层）与 dimension_scores（probe 4 维）。"""
    dims = ev.get("dimension_scores") or {}
    if not dims:
        # journey 平铺：顶层数值字段即维度分（排除非分数的元字段）
        skip = {"final_score", "average_score", "score", "confidence", "summary",
                "critical_issues", "issues", "problematic_turns", "dimensions_hit",
                "dimension_comments"}
        dims = {k: v for k, v in ev.items()
                if isinstance(v, (int, float)) and not k.endswith("_comment") and k not in skip}
    return dims


def _collect_episode_rows(results: List[dict]):
    """收集 episodes sheet 的表头与行（xlsx 与 csv 共用）。"""
    dim_keys: List[str] = []
    for ep in results:
        for k in _eval_dims(ep.get("eval") or {}):
            if k not in dim_keys:
                dim_keys.append(k)
    score_key = ("final_score"
                 if any((ep.get("eval") or {}).get("final_score") is not None for ep in results)
                 else "average_score" if any((ep.get("eval") or {}).get("average_score") is not None
                                             for ep in results) else "score")
    header = (["seq", "persona", "seed_index", "first_query", "turns",
               "terminated", "truncated", "end_reason", score_key]
              + dim_keys
              + ["confidence", "problematic_turns", "summary", "conversation",
                 "consistency_debug", "latency_summary"])
    rows = []
    for ep in results:
        ev = ep.get("eval") or {}
        dims = _eval_dims(ev)
        conv = "\n".join(f"[{t['turn']}] 客户: {t['customer']}\n     坐席: {t['agent']}"
                         for t in ep.get("turns", []))
        probs = "\n".join(
            f"turn{p['turn_id']}[{p['dimension']}] {p.get('detail') or p.get('reason')}"
            for p in (ev.get("issues") or ev.get("critical_issues") or ev.get("problematic_turns") or []))
        row = [ep.get("seq"), ep.get("persona"), ep.get("seed_index"), ep.get("first_query"),
               len(ep.get("turns", [])),
               ep.get("terminated"), ep.get("truncated"), ep.get("end_reason"),
               ev.get(score_key)]
        row += [dims.get(k) for k in dim_keys]
        row += [ev.get("confidence"), probs, ev.get("summary"), conv,
                json.dumps(ev.get("consistency_debug") or {}, ensure_ascii=False),
                _episode_latency_summary(ep.get("turns", []))]
        rows.append(row)
    return header, rows


def _episode_latency_summary(turns: List[dict]) -> str:
    """每通会话的轮耗时摘要（n/avg/p95/max；旧埋点无 duration → 空串）。"""
    from examples.tsb_conv.turn_perf import episode_latency_summary
    try:
        return episode_latency_summary(turns)
    except Exception:  # noqa: BLE001 - 摘要失败不阻断导出
        return ""


def _turn_docs_full(d: dict) -> dict:
    """取本轮召回全文（`ctx.persistent.last_retrieved_docs_full`）。

    旧批次/未开启 `rag.save_full_retrieved_docs` 时无该键 → 空 dict。
    """
    ctx_snap = d.get("ctx") if isinstance(d, dict) else None
    pers = ctx_snap.get("persistent") if isinstance(ctx_snap, dict) else None
    full = pers.get("last_retrieved_docs_full") if isinstance(pers, dict) else None
    return full if isinstance(full, dict) else {}


def _turn_injected_docs_full(d: dict) -> dict:
    """取本轮**生成侧实际看到**的知识全文（`last_injected_docs_full`）。

    选择门裁剪后与召回集可能不同（更窄，或含候选窗内、判分窗外的条目）。
    旧批次/未走完备分支时无该键 → 空 dict。
    """
    ctx_snap = d.get("ctx") if isinstance(d, dict) else None
    pers = ctx_snap.get("persistent") if isinstance(ctx_snap, dict) else None
    full = pers.get("last_injected_docs_full") if isinstance(pers, dict) else None
    return full if isinstance(full, dict) else {}


def _strip_full_docs(d: dict) -> dict:
    """debug 列摘掉召回/注入全文，避免和 prompt/state 抢单格 32767 上限（全文走独立列）。"""
    _FULL_KEYS = ("last_retrieved_docs_full", "last_injected_docs_full")
    ctx_snap = d.get("ctx") if isinstance(d, dict) else None
    pers = ctx_snap.get("persistent") if isinstance(ctx_snap, dict) else None
    if not isinstance(pers, dict) or not any(k in pers for k in _FULL_KEYS):
        return d
    return {**d, "ctx": {**ctx_snap,
                         "persistent": {k: v for k, v in pers.items()
                                        if k not in _FULL_KEYS}}}


def _collect_turn_rows(results: List[dict]):
    """收集 turns sheet 的表头与行（xlsx 与 csv 共用，含 merge 列）。

    时延观测列（turn_perf 统一口径）：route_path（链路分类）/ guard_ms / talker_ms /
    clarify_detect_ms / llm_calls（判分+生成+质检+gap+选择门+编码调用数）/ module_ms
    （meta.timing 原样 JSON）。旧埋点批次（无 ms/timing 字段）相应列为空，自然降级。
    `retrieved_docs_full`：本轮召回原文（`last_retrieved_docs_full`，不截断）单独一格，
    从 debug JSON 中摘出，避免和生成 prompt 一起被单元格 32767 上限截掉。
    """
    from examples.tsb_conv.turn_perf import extract_turn_perf
    header = ["seq", "seed_index", "first_query", "score", "end_reason",
              "turn", "customer", "agent",
              "route", "guard", "quality_ok", "merge", "duration_ms",
              "route_path", "guard_ms", "talker_ms", "clarify_detect_ms",
              "llm_calls", "module_ms", "retrieved_docs_full", "debug",
              "injected_docs_full"]
    rows = []
    for ep in results:
        ev = ep.get("eval") or {}
        for t in ep.get("turns", []):
            d = t.get("debug") or {}
            g = d.get("guard") or {}
            tk = d.get("talker") or {}
            tk_meta = tk.get("meta") or {}
            perf = extract_turn_perf(d) if isinstance(d, dict) else None
            timing = (perf["modules"] if perf else None) or {}
            llm_calls = ""
            if timing:
                llm_calls = sum(int(timing.get(f"{k}_calls") or 0)
                                for k in ("retrieval", "judge", "queries", "gap",
                                          "generate", "quality", "selector", "embed"))
            rows.append([ep.get("seq"), ep.get("seed_index"), ep.get("first_query"),
                         (ev.get("final_score") if ev.get("final_score") is not None
                          else ev.get("average_score") if ev.get("average_score") is not None
                          else ev.get("score")),
                         ep.get("end_reason"),
                         t.get("turn"), t.get("customer"), t.get("agent"),
                         tk.get("route"), g.get("reason"), tk.get("quality_ok"),
                         tk_meta.get("merge"),
                         d.get("duration_ms"),
                         (perf["route_path"] if perf else ""),
                         (perf["guard_ms"] if perf else None),
                         (perf["talker_ms"] if perf else None),
                         (perf["clarify_detect_ms"] if perf else None),
                         llm_calls if timing else "",
                         (json.dumps(timing, ensure_ascii=False) if timing else ""),
                         json.dumps(_turn_docs_full(d), ensure_ascii=False),
                         json.dumps(_strip_full_docs(d), ensure_ascii=False),
                         json.dumps(_turn_injected_docs_full(d), ensure_ascii=False)])
    return header, rows


def _write_xlsx(results: List[dict], path: str) -> None:
    """episodes（每 item 一行，含对话/评估）+ turns（每轮一行，含 debug）两 sheet。

    评分列动态适配：probe 4 维（score + dimension_scores）/ journey 8 维
    （average_score + 顶层平铺维度），按首个有 eval 的结果的维度键集合建列，缺维填空。
    """
    from openpyxl import Workbook

    wb = Workbook()

    # ── sheet 1: episodes ──
    ws = wb.active
    ws.title = "episodes"
    ep_header, ep_rows = _collect_episode_rows(results)
    ws.append(ep_header)
    for r in ep_rows:
        ws.append(r)

    # ── sheet 2: turns（每轮一行，重复 episode 上下文便于筛选）──
    ws2 = wb.create_sheet("turns")
    tn_header, tn_rows = _collect_turn_rows(results)
    ws2.append(tn_header)
    for r in tn_rows:
        ws2.append(r)

    wb.save(path)


def _write_csv(results: List[dict], stem: str, out_dir: Path) -> Path:
    """openpyxl 不可用时的回退：episodes/turns 各写一个 csv，返回 episodes 路径。"""
    import csv
    ep_header, ep_rows = _collect_episode_rows(results)
    tn_header, tn_rows = _collect_turn_rows(results)
    ep_path = out_dir / f"{stem}_episodes.csv"
    tn_path = out_dir / f"{stem}_turns.csv"
    with open(ep_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(ep_header)
        w.writerows(ep_rows)
    with open(tn_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(tn_header)
        w.writerows(tn_rows)
    return ep_path


def _export_xlsx(tag: str, results: List[dict], out_dir: Optional[Path] = None) -> Path:
    """导出 xlsx（默认写 xlsx_out/；CLI 可经 out_dir 指定目录）。

    openpyxl 不可用时回退 csv（episodes/turns 各一文件）。
    """
    d = out_dir or _XLSX_DIR
    d.mkdir(exist_ok=True)
    stem = f"sim_all_{tag}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        path = _write_csv(results, stem, d)
        logger.warning("openpyxl 不可用，回退 csv → %s (+ _turns.csv)", path.name)
        return path
    path = d / f"{stem}.xlsx"
    _write_xlsx(results, str(path))
    return path


async def _fetch_items(env_base: str, simulator: str,
                       seed_start: Optional[int] = None,
                       seed_end: Optional[int] = None) -> List[dict]:
    """拉资源池（probe=seeds / journey=chains）并按首问范围过滤。CLI 与 HTTP 共用。"""
    async with httpx.AsyncClient(timeout=15.0) as c:
        if simulator == "journey":
            items = (await c.get(f"{env_base}/v1/env/chains")).json().get("chains", [])
        else:
            items = (await c.get(f"{env_base}/v1/env/seeds")).json().get("seeds", [])
    if simulator != "journey" and (seed_start is not None or seed_end is not None):
        start = seed_start or 0
        end = seed_end if seed_end is not None else len(items)
        items = [s for s in items if start <= s["index"] < end]
    return items


async def _make_http_env(env_base: str, max_turns: int, persona_index: int,
                         simulator: str = "probe", chain_id: Optional[str] = None):
    """每个 episode 一个 HttpEnvClient（创建后返回就绪 env），按 simulator 分发。"""
    env = HttpEnvClient(env_base, timeout=_ENV_TIMEOUT)
    await env.create(**_env_create_kwargs(simulator, persona_index, chain_id, max_turns))
    return env


async def _run_all_episodes(agent, *, env_factory, seeds: List[dict], concurrency: int,
                            max_turns: int, seed: int, persona_index: int):
    """并发跑全部 item（每 episode 一个 env，env_factory(item, max_turns) 返回就绪 Env）。

    异步生成器：逐个 yield 完成 episode 的 dict（含轮次 debug + eval）。单 item 失败
    内嵌 error 不拖垮整体。**可被 mock 测试**：传假 agent + 假 env_factory 即可。
    """
    sem = asyncio.Semaphore(max(1, concurrency))

    async def run_one(seed_info: dict) -> dict:
        async with sem:
            idx = seed_info.get("index", seed_info.get("chain_id", "?"))
            sid = f"all_{persona_index}_{idx}_{uuid.uuid4().hex[:4]}"
            env = None
            try:
                # env 创建纳入容错：瞬时不可达 → 重试 3 次（2/4/8s），仍失败记 ERR
                # 不拖垮整体（此前 create 在 try 外，env 抖动会崩掉整个批量）
                for attempt, delay in enumerate((2, 4, 8), 1):
                    try:
                        env = await env_factory(seed_info, max_turns)
                        break
                    except Exception as e:  # noqa: BLE001
                        if attempt == 3:
                            raise
                        logger.warning("[run_all] item=%s env create retry %d/3: %s",
                                       idx, attempt, e)
                        await asyncio.sleep(delay)
                result = await run_episode(
                    agent, env,
                    session_id=sid,
                    seed=seed,
                    options={"seed_index": seed_info.get("index")} if seed_info.get("index") is not None else {},
                    max_turns=max_turns,
                )
                return _episode_full(idx, seed_info.get("question", ""), result, sid)
            except Exception as e:  # noqa: BLE001 - 单 seed 失败不拖垮整体
                logger.error("[run_all] item=%s failed: %s", idx, e, exc_info=True)
                return {"seq": idx, "seed_index": seed_info.get("index"),
                        "first_query": seed_info.get("question", ""), "persona": None,
                        "terminated": False, "truncated": False, "end_reason": None,
                        "turns": [], "eval": None,
                        "error": f"{type(e).__name__}: {e}"}
            finally:
                if env is not None:
                    await env.close()
                # 每通模拟一个临时 session，跑完即 drop：防批量 sessions map 内存膨胀
                agent.drop_session(sid)

    tasks = [asyncio.create_task(run_one(s)) for s in seeds]
    try:
        for fut in asyncio.as_completed(tasks):
            yield await fut
    finally:
        # 断连/消费者取消：取消未完成任务，确保各自 env.close() 执行，不白烧资源
        for t in tasks:
            if not t.done():
                t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


@app.post("/api/sim/run_all_stream")
async def sim_run_all_stream(req: SimRunAllRequest) -> StreamingResponse:
    """批量跑全部首问（probe）或全部剧本（journey）：并发多个 env，NDJSON 逐条推送，末尾给 xlsx 下载 URL。"""
    agent = app.state.agent

    async def gen():
        # 全局并发闸：多人同时触发时排队，防打爆 LLM/env/内存
        async with _batch_gate:
            # 1. 资源池 + 范围过滤（probe=seeds / journey=chains）
            items = await _fetch_items(req.env_base, req.simulator,
                                       req.seed_start, req.seed_end)
            total = len(items)
            if total == 0:
                yield json.dumps({"type": "error",
                                  "error": "range empty" if req.simulator != "journey"
                                  else "no chains"}) + "\n"
                return

            # 2. 并发跑全部，逐条推送进度
            results: List[dict] = []
            async for ep in _run_all_episodes(
                agent,
                env_factory=lambda item, mt: _make_http_env(
                    req.env_base, mt, req.persona_index,
                    simulator=req.simulator,
                    chain_id=(item.get("chain_id") if req.simulator == "journey" else None),
                ),
                seeds=items, concurrency=req.concurrency, max_turns=req.max_turns,
                seed=req.seed, persona_index=req.persona_index,
            ):
                results.append(ep)
                yield json.dumps({"type": "episode", "done": len(results), "total": total,
                                  "episode": ep}, ensure_ascii=False) + "\n"

            # 3. xlsx 导出 + 下载 URL
            tag = "J" if req.simulator == "journey" else f"p{req.persona_index}"
            path = _export_xlsx(tag, results)
            yield json.dumps({"type": "done", "count": len(results),
                              "url": f"/api/sim/download/{path.name}"}) + "\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.get("/api/sim/download/{fname}")
async def sim_download(fname: str):
    """下载导出的 xlsx（防目录穿越：限定 _XLSX_DIR 内）。"""
    path = (_XLSX_DIR / fname).resolve()
    if _XLSX_DIR.resolve() not in path.parents or not path.is_file():
        from fastapi import HTTPException
        raise HTTPException(404, "not found")
    return FileResponse(path, filename=fname,
                        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


# =============================================================================
# 前端
# =============================================================================

@app.get("/")
async def index() -> FileResponse:
    return FileResponse(_WEB_UI / "sim.html")


def _maybe_mount_static() -> None:
    if _WEB_UI.is_dir():
        app.mount("/static", StaticFiles(directory=_WEB_UI), name="webui")


_maybe_mount_static()


# =============================================================================
# main
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="KARE 对话模拟服务")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8789)
    args = parser.parse_args()
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()