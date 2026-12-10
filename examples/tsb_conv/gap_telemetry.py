"""M10-A 知识缺口报告·轮级遥测数据面（v3 §3 M10-A 路）。

定位：对"ROI 不高"最直接的回应——第一个月交付运营可用的东西。In：轮级遥测
数据面（本模块）+ 日级缺口报告（knowledge_gap_report.py 离线脚本）+ 补库闭环
跟踪（报告脚本按知识版本对齐对比）。Out：不做补库执行（运营侧）。

- 触发：每轮 `TALKER_RESPONSE_DONE` 后台触发，jsonl 追加写入；
- **异步 fail-open**：`asyncio.to_thread` 落盘，写入失败只告警，绝不影响回答
  （对现状影响面 = 零）；
- 数据源全部现成（零新增 LLM、零 talker 改动）：
  - 事件 payload（route）+ ctx.trace（quality_ok / 判分卡缺口字段 / cdbr 记账）；
  - `persistent["query_understanding"]`（M4 约束缺口——hard+unknown 的约束
    （F5-1：violated 不收，信息矛盾非知识缺口）记 {fact_key, statement} 对，
    比缺陷描述语尾更干净的"缺什么知识"一手信号；仅当轮有效，过期不记）；
  - `persistent["last_defect"]`（缺陷画像兜底）。

记录 schema（turn_telemetry.jsonl 每行一条）：
    {ts, session_id, turn, query, route, quality_ok, defect_type, gap_tags,
     missing_prereq, coverage, docs_count, cdbr, qu_at_turn, qu_constraints,
     demands_count, utterance_type, ask_count}

知识复用缓存命中数据：当前 talker/cdbr 未在 meta 中暴露 reuse 命中观测键，
P0 不为此改动 talker（前台零改动红线）；接线时补一个 meta 记账键即可（见
实现记录"已知限制"）。
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kare.core.event import EventType
from kare.scheduler.models import CostClass, Level
from kare.scheduler.priority import priority
from kare.scheduler.task import ReasonerTask, TaskContext, TaskResult
from kare.scheduler.trigger import on

logger = logging.getLogger(__name__)

# 缺口相关的 M4 约束状态：仅 unknown（缺前提——补知识库可解的一手缺口信号）。
# F5-1 对齐 spec 口径：violated 是"信息矛盾"（用户陈述与已确认事实打架），
# 不是知识缺失，补知识库解决不了；混入会把"该补哪条知识"的优先级带偏，不收。
_GAP_CONSTRAINT_STATUS = frozenset({"unknown"})


def build_telemetry_record(ctx: TaskContext) -> dict:
    """从任务上下文组装一轮遥测记录（纯读，不发 LLM）。"""
    sctx = ctx.memory
    turn = sctx.turn_index
    history = tuple(ctx.history)
    last = history[-1] if history else None
    query = ""
    if last is not None and last.user_message is not None:
        query = (last.user_message.content or "").strip()

    route = ((ctx.event_payload or {}).get("route") or "")
    talker = ((sctx.trace or {}).get("talker") or {}) if sctx.trace else {}
    meta = talker.get("meta") or {}
    card = meta.get("card") or {}
    last_defect = sctx.read("last_defect") or {}

    # M4 约束缺口：仅当轮有效（at_turn 对齐），过期不记（防脏信号）
    qu = sctx.read("query_understanding") or {}
    qu_current = qu if (isinstance(qu, dict) and qu.get("at_turn") == turn) else {}
    constraints = [c for c in (qu_current.get("constraints") or [])
                    if isinstance(c, dict) and c.get("type") == "hard"
                    and c.get("status") in _GAP_CONSTRAINT_STATUS]

    return {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "session_id": ctx.session_id,
        "turn": turn,
        "query": query[:200],
        "route": route,
        "quality_ok": talker.get("quality_ok"),
        "defect_type": str(card.get("defect_type") or last_defect.get("defect_type") or ""),
        "gap_tags": list(card.get("gap_tags") or last_defect.get("gap_tags") or []),
        "missing_prereq": list(card.get("missing_prereq") or last_defect.get("missing_prereq") or []),
        "coverage": str(card.get("coverage") or ""),
        "docs_count": meta.get("docs"),
        "cdbr": meta.get("cdbr"),   # {rounds, retried, queries, stop, judge2}（stop=rounds_exhausted 即补检耗尽）
        "qu_at_turn": qu_current.get("at_turn"),
        # F11-2：记 {fact_key, statement} 对——聚合键优先 fact_key（M4 prompt
        # 注入事实表对照、相对受控）；statement 为 LLM 自由陈述、跨轮措辞漂移
        # 大，只作展示与归一化兜底键（报告侧 knowledge_gap_report 归并）
        "qu_constraints": [
            {"fact_key": str(c.get("fact_key") or ""),
             "statement": str(c.get("statement") or "")}
            for c in constraints if c.get("statement")
        ],
        "demands_count": len(qu_current.get("demands") or []),
        "utterance_type": str(qu_current.get("utterance_type") or ""),
        "ask_count": int(getattr(sctx, "ask_count", 0) or 0),
    }


@on(EventType.TALKER_RESPONSE_DONE)
@priority(base=1, cost_class=CostClass.LOW)
class GapTelemetryTask(ReasonerTask):
    """M10-A 轮级遥测：每轮回答完成后异步追加 jsonl（fail-open，零 LLM）。

    `output_file` 为空 = 关闭（config 不启用即不落盘）。写入走
    `asyncio.to_thread`（文件 IO 不占事件循环），失败只告警。
    """

    task_prefix = "gap_telemetry"

    def __init__(self, output_file: str = ""):
        super().__init__()
        self._output_file = (output_file or "").strip()

    async def run(self, ctx: TaskContext) -> TaskResult:
        if not self._output_file:
            return TaskResult(task_id=self.task_id, actual_tokens=0, level=Level.L0,
                              outputs={"skipped": "disabled"})
        record = build_telemetry_record(ctx)
        try:
            await asyncio.to_thread(self._append, record)
        except Exception as e:  # noqa: BLE001 - fail-open：遥测失败不影响任何链路
            logger.warning("GapTelemetryTask write failed: %s", e)
            return TaskResult(task_id=self.task_id, actual_tokens=0, level=Level.L0,
                              outputs={"written": False, "error": str(e)[:120]})
        return TaskResult(task_id=self.task_id, actual_tokens=0, level=Level.L0,
                          outputs={"written": True, "gap_tags": len(record["gap_tags"]),
                                   "qu_constraints": len(record["qu_constraints"])})

    def _append(self, record: dict) -> None:
        """同步追加一行 jsonl（在 to_thread 里执行）。"""
        path = Path(self._output_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")