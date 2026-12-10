"""KARE 版 HTTP 服务：仿 tsb-conv `http_server_v3_1.py`，基于 kare Agent。

Endpoints:
  - GET  /api/health            健康检查（agent 状态 / session 数 / uptime）
  - GET  /api/info              版本与关键配置（talker/guard/retriever/retrieve_mode）
  - POST /api/batch_chat        单轮对话（stateless，可带 history）
  - POST /api/eval_chat         单轮 + 中间模块输出（guard 检测 / talker 中间结果 / reasoner 状态 / trace）
  - POST /api/batch_run         离线跑批（并发，返回每 case snapshot）
  - POST /api/batch_run_stream  离线跑批（NDJSON 流式，每完成一个 case 一行）
  - WS   /ws/dialog             请求-响应对话（kare 非流式，无内部事件转发）

与 kare Agent 的映射：`agent.handle(session_id, text, history=messages)` → TurnOutcome
（reply / turn.route / guard.action+reason / talker.route+quality_ok+meta / duration_ms）。

轮级日志：batch_chat / eval_chat / ws_dialog 每轮（含超时）同步追加
`datas/http_turn_log/turn_log_YYYYMMDD.jsonl`（session_id / trace_id / user_input /
reply / debug（debug_snapshot，与跑批 turns sheet 的 debug 列同构）），供
eval_external / eval_pipeline_external 与外部评测结果按会话ID关联。
config.http_server.turn_log_enabled / turn_log_dir 可覆盖（默认开启）。

Run:
    python examples/tsb_conv/http_server.py -c examples/tsb_conv/config.json
    # 或 env KARE_CONFIG_PATH=... 后 uvicorn 启动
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

# 让 kare 包可导入（kare 仓库根）；与 examples/tsb_conv/app.py 一致
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kare.core import Message, Role, debug_snapshot
from kare.utils import load_config

from examples.tsb_conv.app import build_agent
from examples.tsb_conv.turn_perf import route_path as _route_path

logger = logging.getLogger("kare.http")

_DEFAULT_CONFIG = str(Path(__file__).resolve().parent / "config.json")

# 轮级日志（turn_log）：每轮对话同步落一行 jsonl，debug 与原跑批（sim_run_all_cli
# → run_episode → debug_snapshot）turns sheet 的 debug 列同构，供外部评测结果关联
# （eval_external / eval_pipeline_external）与离线分析使用。
# 开关与目录可经 config 的 http_server.turn_log_enabled / turn_log_dir 覆盖。
_TURN_LOG_DEFAULT_DIR = Path(__file__).resolve().parent / "datas" / "http_turn_log"


def _turn_log_cfg(cfg: Optional[dict]) -> Dict[str, Any]:
    """config.http_server → turn_log 配置（默认开启，写 datas/http_turn_log/）。"""
    http_cfg = (cfg or {}).get("http_server") or {}
    return {
        "enabled": bool(http_cfg.get("turn_log_enabled", True)),
        "dir": str(http_cfg.get("turn_log_dir") or _TURN_LOG_DEFAULT_DIR),
    }


def _append_turn_log(record: dict, log_dir: str) -> None:
    """append-only jsonl（按天滚动）；写失败仅告警不影响对话（fail-open）。"""
    try:
        d = Path(log_dir)
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"turn_log_{time.strftime('%Y%m%d')}.jsonl"
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except Exception as e:  # noqa: BLE001 - 日志失败不阻断对话
        logger.warning("turn_log write failed: %s", e)


def _turn_record(agent, session_id: str, trace_id: Optional[str],
                 user_input: str, outcome, timed_out: bool) -> Dict[str, Any]:
    """一轮对话 → 落盘记录。outcome 为 None（超时）时 debug/timed_out 相应置空。"""
    debug = None
    turn_index = None
    if outcome is not None:
        try:
            ctx = agent.get_or_create(session_id)
            turn_index = getattr(ctx, "turn_index", None)
            debug = debug_snapshot(outcome, ctx)   # 与跑批 turns sheet 的 debug 列同构
        except Exception:  # noqa: BLE001 - 快照失败不影响响应
            debug = None
    return {
        "ts": datetime.now(timezone.utc).isoformat(),
        "session_id": session_id,
        "trace_id": trace_id,
        "turn_index": turn_index,
        "user_input": user_input,
        "reply": (outcome.reply.content or "") if outcome is not None else None,
        "timed_out": timed_out,
        "duration_ms": (outcome.meta.get("duration_ms") if outcome is not None else None),
        # 路由路径摘要（Guard短路/语义缓存/Talker策略等，见 turn_perf.route_path）：
        # 方便直接 tail 日志看链路；模块级耗时在 debug.talker.meta.timing / guard.ms
        "route_path": (_route_path(debug) if isinstance(debug, dict) else None),
        "debug": debug,
    }


async def _log_turn(agent, session_id: str, trace_id: Optional[str],
                    user_input: str, outcome, timed_out: bool,
                    turn_log: Optional[Dict[str, Any]]) -> None:
    """落一轮日志（fail-open；写盘走 to_thread 不阻塞事件循环）。"""
    if not turn_log or not turn_log.get("enabled"):
        return
    record = _turn_record(agent, session_id, trace_id, user_input, outcome, timed_out)
    await asyncio.to_thread(_append_turn_log, record, turn_log.get("dir"))


# =============================================================================
# Request / response models
# =============================================================================

class ChatTurn(BaseModel):
    role: str = Field(..., description="user | assistant")
    content: str


class BatchChatRequest(BaseModel):
    history: List[ChatTurn] = Field(default_factory=list,
                                    description="prior turns; 留空则沿用服务端 session 内累积的历史"
                                                "（需传相同 session_id）")
    user_input: str = Field(..., description="this-turn user utterance")
    session_id: Optional[str] = Field(None, description="optional session id")
    timeout: Optional[float] = Field(None, description="seconds, default from config")
    trace_id: Optional[str] = Field(None, description="upstream trace id; overrides X-Trace-Id header")


class EvalChatRequest(BatchChatRequest):
    """评测模式：与 batch_chat 同构，响应额外带中间模块输出。"""


class BatchCase(BaseModel):
    seq_id: int = Field(..., description="case sequence number")
    user_input: str = Field(..., description="this-turn user utterance")
    history: List[ChatTurn] = Field(default_factory=list)
    case_id: str = Field("", description="original business ID")


class BatchRunRequest(BaseModel):
    cases: List[BatchCase] = Field(..., description="test cases to run")
    concurrency: int = Field(4, description="max parallel cases")
    per_case_timeout: float = Field(90.0, description="timeout per case")
    tag: Optional[str] = Field(None, description="run tag for logging")


# =============================================================================
# App lifespan：构建 agent + 启动后台调度
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    config_path = os.environ.get("KARE_CONFIG_PATH", _DEFAULT_CONFIG)
    agent, talker, cfg = await build_agent(config_path)
    agent.start()                       # 启动后台调度循环

    app.state.config_path = config_path
    app.state.config = cfg
    app.state.agent = agent
    app.state.talker = talker
    app.state.start_ts = time.time()

    logger.info("KARE HTTP server started: config=%s talker=%s retriever=%s",
                config_path, type(talker).__name__,
                type(getattr(talker, "retriever", None)).__name__)

    try:
        yield
    finally:
        await agent.stop()
        try:
            await talker.retriever.close()
        except Exception:  # noqa: BLE001 - 关闭失败不阻断
            pass
        logger.info("KARE HTTP server shut down")


app = FastAPI(title="KARE TSB HTTP/WS", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# helpers
# =============================================================================

def _to_messages(history: List[ChatTurn]) -> List[Message]:
    """ChatTurn 列表 → kare Message 列表（seed_history 用，user/assistant 交替）。"""
    out: List[Message] = []
    for t in history:
        role = Role.USER if (t.role or "").lower() == "user" else Role.ASSISTANT
        out.append(Message(role=role, content=t.content))
    return out


async def _run_turn(agent, session_id: str, user_input: str,
                    history: List[ChatTurn], timeout: Optional[float],
                    trace_id: Optional[str] = None,
                    turn_log: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """单轮处理：agent.handle + 超时包装。返回 batch_chat 响应体。

    kare 的 handle 本身不设超时；timeout 用 asyncio.wait_for 兜底（防御性），
    超时置 timed_out=True 并返回空回复。

    history 为空 → 传 None，agent 沿用 session 内累积的历史（有状态对话）；
    非空 → 按无状态模式覆盖累积历史。**不能传 []**：handle 判的是 `is not None`，
    传 [] 会清空累积历史并把 turn_index 归零。

    turn_log 非空且 enabled 时，本轮（含超时）同步追加 turn_log jsonl。
    """
    messages = _to_messages(history) or None
    try:
        if timeout and timeout > 0:
            outcome = await asyncio.wait_for(
                agent.handle(session_id, user_input, history=messages), timeout=timeout)
            timed_out = False
        else:
            outcome = await agent.handle(session_id, user_input, history=messages)
            timed_out = False
    except asyncio.TimeoutError:
        await _log_turn(agent, session_id, trace_id, user_input, None, True, turn_log)
        return {
            "session_id": session_id, "user_input": user_input,
            "final_response": None, "final_route_target": None,
            "guard_action": None, "guard_reason": None,
            "talker_route": None, "quality_ok": None,
            "elapsed_total_ms": int(timeout * 1000) if timeout else None,
            "timed_out": True,
        }

    await _log_turn(agent, session_id, trace_id, user_input, outcome, False, turn_log)

    talker = outcome.talker
    return {
        "session_id": session_id,
        "user_input": user_input,
        "final_response": outcome.reply.content or "",
        "final_route_target": outcome.turn.route,
        "guard_action": outcome.guard.action.value,
        "guard_reason": outcome.guard.reason,
        "talker_route": talker.route if talker else None,
        "quality_ok": talker.quality_ok if talker else None,
        "elapsed_total_ms": outcome.meta.get("duration_ms"),
        "timed_out": timed_out,
    }


# =============================================================================
# /api/health  /api/info
# =============================================================================

@app.get("/api/health")
async def health() -> Dict[str, Any]:
    state = app.state
    sessions = getattr(state.agent, "manager", None)
    return {
        "status": "ok",
        "version": "kare",
        "agent_initialized": getattr(state, "agent", None) is not None,
        "uptime_seconds": int(time.time() - state.start_ts),
        "session_count": len(sessions.sessions) if sessions is not None else 0,
    }


@app.get("/api/info")
async def info() -> Dict[str, Any]:
    state = app.state
    cfg = getattr(state, "config", {})
    talker = getattr(state, "talker", None)
    agent = getattr(state, "agent", None)
    llm_cfg = cfg.get("llm", {}) or {}

    def _model_of(block):
        block = block or {}
        return block.get("model_name") or block.get("model_id")

    retriever_cfg = cfg.get("retriever", {}) or {}
    reasoner_cfg = cfg.get("reasoner", {}) or {}
    sessions = getattr(agent, "manager", None) if agent else None
    return {
        "version": "kare-tsb",
        "server": {
            "uptime_seconds": int(time.time() - state.start_ts),
            "session_count": len(sessions.sessions) if sessions is not None else 0,
        },
        "guard": type(agent.guard).__name__ if agent else None,
        "talker": type(talker).__name__ if talker else None,
        "retriever": type(getattr(talker, "retriever", None)).__name__ if talker else None,
        "llm_model": llm_cfg.get("model_name") or llm_cfg.get("model_id"),
        # P1-7 按模块路由：Guard / 生成单独指向的模型（未配置 = None = 走主 llm）
        "llm_guard_model": _model_of(cfg.get("llm_guard")),
        "llm_generate_model": _model_of(cfg.get("llm_generate")),
        "retrieve": {
            "source": retriever_cfg.get("source"),
            "mode": reasoner_cfg.get("retrieve_mode"),
            "window_turns": reasoner_cfg.get("retrieve_window_turns"),
        },
        "config_path": getattr(state, "config_path", None),
    }


# =============================================================================
# /api/batch_chat  /api/eval_chat
# =============================================================================

@app.post("/api/batch_chat")
async def batch_chat(
    req: BatchChatRequest,
    x_trace_id: Optional[str] = Header(default=None, alias="X-Trace-Id"),
) -> JSONResponse:
    """单轮对话（stateless，可带 history）。"""
    state = app.state
    if not req.user_input or not req.user_input.strip():
        raise HTTPException(400, "user_input is required")

    session_id = req.session_id or f"kare_{uuid.uuid4().hex[:12]}"
    timeout = req.timeout
    if timeout is None:
        timeout = float((state.config.get("http_server") or {}).get("batch_timeout_default", 60.0))

    body = await _run_turn(
        agent=state.agent, session_id=session_id,
        user_input=req.user_input.strip(), history=req.history, timeout=timeout,
        trace_id=req.trace_id or x_trace_id,
        turn_log=_turn_log_cfg(state.config),
    )
    body["trace_id"] = req.trace_id or x_trace_id
    return JSONResponse(body)


@app.post("/api/eval_chat")
async def eval_chat(
    req: EvalChatRequest,
    x_trace_id: Optional[str] = Header(default=None, alias="X-Trace-Id"),
) -> JSONResponse:
    """评测模式：正常回复之外，额外返回中间模块输出（guard/talker/state/trace）。"""
    state = app.state
    if not req.user_input or not req.user_input.strip():
        raise HTTPException(400, "user_input is required")

    session_id = req.session_id or f"eval_{uuid.uuid4().hex[:12]}"
    timeout = req.timeout
    if timeout is None:
        timeout = float((state.config.get("http_server") or {}).get("batch_timeout_default", 60.0))

    outcome = None
    messages = _to_messages(req.history) or None
    turn_log = _turn_log_cfg(state.config)
    trace_id = req.trace_id or x_trace_id
    try:
        if timeout and timeout > 0:
            outcome = await asyncio.wait_for(
                state.agent.handle(session_id, req.user_input.strip(), history=messages),
                timeout=timeout)
    except asyncio.TimeoutError:
        await _log_turn(state.agent, session_id, trace_id,
                        req.user_input.strip(), None, True, turn_log)
        return JSONResponse({"session_id": session_id, "timed_out": True})
    await _log_turn(state.agent, session_id, trace_id,
                    req.user_input.strip(), outcome, False, turn_log)

    ctx = state.agent.get_or_create(session_id)
    talker = outcome.talker
    return JSONResponse({
        "reply_content": outcome.reply.content or "",
        "route": outcome.turn.route,
        "guard": {
            "action": outcome.guard.action.value,
            "reason": outcome.guard.reason,
            "payload": outcome.guard.payload,
        },
        "talker": {
            "route": talker.route if talker else None,
            "quality_ok": talker.quality_ok if talker else None,
            "meta": talker.meta if talker else None,
        },
        "state": {
            "gist": ctx.gist,
            "primary_intent": ctx.primary_intent,
            "facts": ctx.read("facts", []),
            "milestones": ctx.read("milestones", []),
            "covered_topics": ctx.read("covered_topics", []),
            "next_step": ctx.read("next_step"),
            "inferred": ctx.read("inferred", []),
            "reflection_notes": ctx.read("reflection_notes", []),
            "knowledge_pitfalls": ctx.read("knowledge_pitfalls", []),
            "last_retrieved_docs": ctx.read("last_retrieved_docs"),
            "last_retrieved_docs_full": ctx.read("last_retrieved_docs_full"),
            # 生成侧实际看到的知识（选择门裁剪后）；与上面「召回」分开暴露。
            "last_injected_docs": ctx.read("last_injected_docs"),
            "last_injected_docs_full": ctx.read("last_injected_docs_full"),
            "retrieve_hints": ctx.read("retrieve_hints"),
            "re_retrieved_docs": ctx.read("re_retrieved_docs"),
        },
        "trace": ctx.trace,
        "session_id": session_id,
        "trace_id": req.trace_id or x_trace_id,
        "elapsed_total_ms": outcome.meta.get("duration_ms"),
    })


# =============================================================================
# /api/batch_run  /api/batch_run_stream — 离线跑批（与 http_server_v3_1 兼容语义）
# =============================================================================

async def _run_single_batch_case(state, case: BatchCase, tag: str,
                                 sem: asyncio.Semaphore,
                                 per_case_timeout: float) -> Dict[str, Any]:
    """单个 batch case 执行，被 /api/batch_run 和 /api/batch_run_stream 共享。"""
    async with sem:
        session_id = f"batch_{tag}_{case.seq_id:05d}_{uuid.uuid4().hex[:8]}"
        try:
            if not case.user_input or not case.user_input.strip():
                raise ValueError("empty user_input")
            snap = await _run_turn(
                agent=state.agent, session_id=session_id,
                user_input=case.user_input.strip(), history=case.history,
                timeout=per_case_timeout,
            )
            return {
                "seq_id": case.seq_id, "case_id": case.case_id,
                "user_input": case.user_input, "ok": True, "snapshot": snap,
            }
        except Exception as e:  # noqa: BLE001 - 单 case 失败不拖垮整体
            logger.error("[%s] batch_run case seq=%s failed: %s",
                         session_id, case.seq_id, e, exc_info=True)
            return {
                "seq_id": case.seq_id, "case_id": case.case_id,
                "user_input": case.user_input, "ok": False, "error": f"{type(e).__name__}: {e}",
            }


@app.post("/api/batch_run")
async def batch_run(req: BatchRunRequest) -> JSONResponse:
    """离线跑批：并发驱动多个单轮 case，返回每个 case 的 snapshot。"""
    state = app.state
    if not req.cases:
        raise HTTPException(400, "cases is required and must be non-empty")
    if req.concurrency < 1:
        raise HTTPException(400, "concurrency must be >= 1")

    tag = req.tag or "run"
    sem = asyncio.Semaphore(req.concurrency)
    overall_start = time.time()

    logger.info("batch_run start: tag=%s cases=%d concurrency=%d timeout=%.1fs",
                tag, len(req.cases), req.concurrency, req.per_case_timeout)

    results = await asyncio.gather(
        *[_run_single_batch_case(state, c, tag, sem, req.per_case_timeout) for c in req.cases]
    )
    results.sort(key=lambda r: r["seq_id"])

    ok_n = sum(1 for r in results if r.get("ok"))
    elapsed_ms = int((time.time() - overall_start) * 1000)
    logger.info("batch_run done: tag=%s ok=%d/%d elapsed=%dms",
                tag, ok_n, len(results), elapsed_ms)

    return JSONResponse({
        "tag": tag, "total": len(results), "ok": ok_n,
        "fail": len(results) - ok_n, "elapsed_ms": elapsed_ms, "results": results,
    })


@app.post("/api/batch_run_stream")
async def batch_run_stream(req: BatchRunRequest) -> StreamingResponse:
    """离线跑批（流式）：每完成一个 case 推一行 NDJSON，末尾推 `{"_summary": ...}`。"""
    state = app.state
    if not req.cases:
        raise HTTPException(400, "cases is required and must be non-empty")
    if req.concurrency < 1:
        raise HTTPException(400, "concurrency must be >= 1")

    tag = req.tag or "run"
    sem = asyncio.Semaphore(req.concurrency)

    async def gen():
        overall_start = time.time()
        logger.info("batch_run_stream start: tag=%s cases=%d concurrency=%d",
                    tag, len(req.cases), req.concurrency)
        tasks = [
            asyncio.create_task(_run_single_batch_case(state, c, tag, sem, req.per_case_timeout))
            for c in req.cases
        ]
        ok_n = 0
        total = len(tasks)
        for fut in asyncio.as_completed(tasks):
            result = await fut
            if result.get("ok"):
                ok_n += 1
            yield json.dumps(result, ensure_ascii=False) + "\n"
        elapsed_ms = int((time.time() - overall_start) * 1000)
        logger.info("batch_run_stream done: tag=%s ok=%d/%d elapsed=%dms",
                    tag, ok_n, total, elapsed_ms)
        yield json.dumps({"_summary": {
            "tag": tag, "total": total, "ok": ok_n,
            "fail": total - ok_n, "elapsed_ms": elapsed_ms,
        }}, ensure_ascii=False) + "\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson")


# =============================================================================
# /ws/dialog — 请求-响应对话（kare 非流式）
# =============================================================================

@app.websocket("/ws/dialog")
async def ws_dialog(ws: WebSocket) -> None:
    await ws.accept()
    state = app.state
    session_id = f"ws_{uuid.uuid4().hex[:8]}"

    async def safe_send(payload: Dict[str, Any]) -> None:
        try:
            await ws.send_text(json.dumps(payload, ensure_ascii=False))
        except Exception:  # noqa: BLE001
            pass

    try:
        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
            except Exception:  # noqa: BLE001
                continue
            text = (msg.get("user_input") or "").strip()
            if not text:
                continue
            sid = msg.get("session_id") or session_id
            # 空 history → None：沿用 session 内累积的历史（同 HTTP 路径）
            history = _to_messages(msg.get("history") or []) or None
            try:
                outcome = await state.agent.handle(sid, text, history=history)
            except Exception as e:  # noqa: BLE001
                await safe_send({"session_id": sid, "user_input": text, "error": f"{type(e).__name__}: {e}"})
                continue
            await _log_turn(state.agent, sid, msg.get("trace_id"),
                            text, outcome, False, _turn_log_cfg(state.config))
            await safe_send({
                "session_id": sid,
                "user_input": text,
                "reply": outcome.reply.content or "",
                "route": outcome.turn.route,
                "guard_reason": outcome.guard.reason,
                "elapsed_total_ms": outcome.meta.get("duration_ms"),
            })
    except WebSocketDisconnect:
        pass


# =============================================================================
# main
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="KARE TSB HTTP 服务（仿 http_server_v3_1.py）")
    parser.add_argument("-c", "--conf", dest="config_file", default=_DEFAULT_CONFIG)
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()

    os.environ["KARE_CONFIG_PATH"] = args.config_file
    cfg = load_config(args.config_file)
    http_cfg = cfg.get("http_server", {}) or {}
    host = args.host or http_cfg.get("host", "0.0.0.0")
    port = int(args.port or http_cfg.get("port", 8788))

    import uvicorn
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()