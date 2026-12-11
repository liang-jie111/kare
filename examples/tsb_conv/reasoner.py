"""TSB 风格 Reasoner：模块拆分，LLM 驱动的慢思考任务。

慢思考拆成一系列 ReasonerTask，交由 SessionManager 统一调度。每个任务从
`ctx.memory`（SessionContext）读写持久层，对话记录经 `ctx.history` 只读输入。

模块拆分（summary 不干太多活）：
- A 组 状态维护：
  - `ContextSummaryTask`（A3）：gist / primary_intent / triggers —— 当轮快信号
  - `MilestoneTask`（A2）：milestones / covered_topics（话题台账：已答/未答）
  - （信息表 facts——已确认 + 待确认——由前台 talker 的 FactsUpdater 当轮维护，
    不设独立 pending 后台任务，见 docs/pending_设计分析.md 第 6 节）
- B 组 智能增益（慢思考给 Talker 的"养分"）：
  - `ReflectionTask`（B1）：reflection_notes —— 反思上一轮漏/错
  - `InferTask`（B2）：inferred —— 多步推理结论（节流）
  - `NextStepTask`（B3）：next_step —— 下一轮该做什么（覆盖）
  - `KnowledgePitfallTask`（B4）：knowledge_pitfalls —— 知识易错点（add/update，无 delete）
    （基于当前轮检索知识列表 + 当前易错点，增量更新；Talker 生成时作为参考知识注入）
  - （语义缓存预生成阶段另有一条即时易错点提取：参考 knowledge_pitfall_cache.md
    对单问提取，注入 semantic_cache_gen 的 {pitfalls}，一次性不落 persistent.knowledge_pitfalls）
- C 组 补召回：
  - `RetrieveHintTask`（C）：KC_INCOMPLETE 事件驱动 —— 从 payload 推导检索建议
    （retrieve_hints）；`retrieve_mode="recovered"` 且注入 retriever 时直接再检索
    （re_retrieved_docs 供合并），`"hints"` 模式只留建议由 talker 现场检索
- D 组 v3 高阶能力（docs/Reasoner高阶能力落地方案v3.md，**只供弹不接线**，§1.5）：
  - `ThemeTrajectoryTask`（M1）：theme_segments —— 主题纵向轨迹（增量分段）
  - `SessionStateCardTask`（M2）：session_state_card —— 整通状态卡（规则段+LLM 段）
  - `QueryUnderstandingTask`（M4）：query_understanding —— query 六层语义解构
    （独立组件在 query_understanding.py；本任务为灰度自跑宿主，不被前台 await）
  - `StanceLedgerTask`（M7 记录侧，consistency_review.py）：stance_ledger 口径
    台账 + escalate_signal 纯规则信号（审视侧 ConsistencyReviewer 组件同文件，
    P0 不接线）
  - `GapTelemetryTask`（M10-A，gap_telemetry.py）：turn_telemetry.jsonl 轮级遥测
    （缺口报告离线脚本见 knowledge_gap_report.py）
  - `DecompositionPlanTask`（M5，decomposition_plan.py）：query_plan —— 复合问题
    分解规划（ReWOO 三段，短路版，从容消费 M4 快照）
状态类任务统一模式：**LLM 输出 add/update/delete 增量操作**，框架确定性执行
（稳定 id 引用，无关键词对齐，根治 mismatch/膨胀）；单对象信号（gist/next_step）用覆盖。

LLM 由任务**自己持有**（构造时注入 `self._llm`，如 RagTalker 同款），不走调度器。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from kare.core import EventType, Reasoner, SessionContext
from kare.scheduler.models import CostClass, Level
from kare.scheduler.priority import priority
from kare.scheduler.task import ReasonerTask, TaskContext, TaskResult
from kare.scheduler.trigger import TriggerSpec, on
from kare.tool import FaqKgServiceRetriever, create_embedding
from kare.tool.metrics import MetricsCollector, Timer
from kare.tool.semantic_cache_retriever import (
    CONTENT_TYPE_GENERATED,
    CONTENT_TYPE_RAW,
    EMBEDDING_TYPE_PREDICT,
    EMBEDDING_TYPE_TEXT,
)

from examples.tsb_conv.consistency_review import StanceLedgerTask
from examples.tsb_conv.decomposition_plan import DecompositionPlanTask
from examples.tsb_conv.gap_telemetry import GapTelemetryTask
from examples.tsb_conv.query_understanding import QueryUnderstandingTask
from examples.tsb_conv.talker_components import CLARIFY_BUDGET
from examples.tsb_conv.utils import (
    coerce_state_ops,
    extract_json,
    format_history,
    join_answer_condition,
    state_json,
)

logger = logging.getLogger(__name__)


def _get_session_ctx(ctx: TaskContext) -> SessionContext:
    """从调度任务上下文取业务 SessionContext。"""
    return ctx.memory


# ══════════════════════════════════════════════════════════════════════
# 摘要任务：helpers + ContextSummaryTask
# ══════════════════════════════════════════════════════════════════════

def _empty_triggers() -> dict:
    """结构完整的空 triggers（解析失败 / LLM 异常时也保证 Guard 读得到 key）。"""
    return {
        "topic_shift": {"hit": False, "from_topic": "", "to_topic": "", "reason": ""},
        "ambiguous_reference": {"hit": False, "span": "", "candidates": []},
    }


@dataclass
class ContextSummaryResult:
    """LLM 产出的当轮摘要（gist / intent / triggers，不含状态——状态由前台 facts / 后台 MilestoneTask 管）。"""

    summary_at_turn: int
    primary_intent: Optional[str] = None
    gist: str = ""
    triggers: dict = field(default_factory=_empty_triggers)
    parse_ok: bool = True

    def to_dict(self) -> dict:
        return {
            "summary_at_turn": self.summary_at_turn,
            "primary_intent": self.primary_intent,
            "gist": self.gist,
            "triggers": self.triggers,
            "parse_ok": self.parse_ok,
        }


def _load_prompt(path: str) -> str:
    """读 prompt 文件，`{{`→`{`（兼容原 tsb_conv 的 jinja 转义风格）。"""
    p = Path(path)
    with open(p, "r", encoding="utf-8") as f:
        content = f.read()
    return content.replace("{{", "{").replace("}}", "}")


def _extract_json(text: str) -> Any:
    """从 LLM 输出提取 JSON（兼容 markdown 围栏、前后多余文字）。"""
    text = text.strip()
    if text.startswith("{"):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    return None


def _coerce_summary(turn: int, data: Any) -> ContextSummaryResult:
    """把 LLM JSON 规整为 ContextSummaryResult，缺字段补默认值。"""
    if not isinstance(data, dict):
        return ContextSummaryResult(summary_at_turn=turn, parse_ok=False)
    triggers = _empty_triggers()
    for k in ("topic_shift", "ambiguous_reference"):
        v = data.get("triggers", {}).get(k)
        if isinstance(v, dict):
            triggers[k].update(v)
            triggers[k]["hit"] = bool(v.get("hit", False))
    return ContextSummaryResult(
        summary_at_turn=turn,
        primary_intent=data.get("primary_intent"),
        gist=data.get("gist") or "",
        triggers=triggers,
        parse_ok=True,
    )


def _prev_to_json(prev: Any) -> str:
    """把上轮摘要转 JSON 字符串（兼容 dict / None）。"""
    if not prev:
        return "（なし）"
    if isinstance(prev, dict):
        d = {k: v for k, v in prev.items() if k != "parse_ok"}
        return json.dumps(d, ensure_ascii=False)
    return str(prev)


def _stable_id(*parts: str) -> str:
    """确定性 id：sha256 摘要截断为 16 位十六进制。

    替代 `str(abs(hash(...)))`——内置 hash() 受 PYTHONHASHSEED 随机盐影响，
    同内容跨进程/重启得到不同 id，导致去重/update 引用失效。本函数保证
    同内容在任何进程/重启后 id 稳定（用于 reflection_notes / inferred 的身份）。
    """
    raw = "\x1f".join(parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


@on(every_n_turns=1)
@priority(base=3, cost_class=CostClass.HIGH)
class ContextSummaryTask(ReasonerTask):
    """真实 LLM 摘要：每轮产出 gist / intent / triggers（当轮快信号，不含状态）。

    LLM 与 prompt 由任务**自己持有**（构造时注入，run 只读——无状态约束下这些
    是配置而非运行状态）。写 `ctx.gist`/`ctx.primary_intent`/`ctx.triggers`（瞬态，
    Talker/Guard 读）+ `ctx.persistent['last_summary']`（下轮链式）。信息表（facts）/
    里程碑/话题台账由 FactsUpdater（前台）与 MilestoneTask 单独管理，本任务**不产出**。
    fail-open：LLM 异常沿用上轮 gist。
    """

    task_prefix = "context_summary"

    def __init__(self, llm: Any, prompt_file: str):
        super().__init__()
        self._llm = llm
        self._prompt = _load_prompt(prompt_file)

    async def run(self, ctx: TaskContext) -> TaskResult:
        sctx = _get_session_ctx(ctx)
        turn = sctx.turn_index
        history = tuple(ctx.history)
        current = sctx.current_turn
        user_input = (
            current.user_message.content
            if (current and current.user_message)
            else (history[-1].user_message.content if history and history[-1].user_message else "")
        )

        prompt = (
            self._prompt
            .replace("{history_dialog}", format_history(history))
            .replace("{prev_summary}", _prev_to_json(sctx.read("last_summary")))
            .replace("{user_input}", user_input)
        )

        raw = ""   # LLM 异常时兜底（避免 UnboundLocalError）
        try:
            raw = await self._llm.chat(prompt, task_tag="context_summary")
            result = _coerce_summary(turn, extract_json(raw))
        except Exception as e:  # noqa: BLE001 - fail-open：LLM 异常不阻塞
            logger.warning("ContextSummaryTask failed (turn=%s): %s", turn, e)
            result = ContextSummaryResult(summary_at_turn=turn, parse_ok=False)

        # 瞬态：Talker / Guard 读。fail-open——解析失败沿用上轮。
        if result.parse_ok:
            sctx.gist = result.gist
            sctx.primary_intent = result.primary_intent
        else:
            result.gist = sctx.gist
            result.primary_intent = sctx.primary_intent
        sctx.triggers = result.triggers

        # 持久：供下轮链式
        sctx.write("last_summary", result.to_dict())

        return TaskResult(
            task_id=self.task_id,
            actual_tokens=max(1, int((len(prompt) + len(raw)) / 4)),
            level=Level.L0,
            outputs={"parse_ok": result.parse_ok, "gist": result.gist[:40]},
        )


# ══════════════════════════════════════════════════════════════════════
# 信息表读取：待确认条目来自 facts（status=unconfirmed，与已确认同表）
# ══════════════════════════════════════════════════════════════════════

def _confirmed_facts(sctx) -> list:
    """取信息表中的已确认事实（status=unconfirmed 之外，兼容无 status 旧条目）。"""
    return [f for f in (sctx.read("facts", []) or []) if f.get("status") != "unconfirmed"]


def _unconfirmed_facts(sctx) -> list:
    """取信息表中的待确认条目（无独立 pending 状态——见 docs/pending_设计分析.md 第 6 节）。"""
    return [f for f in (sctx.read("facts", []) or []) if f.get("status") == "unconfirmed"]


# ══════════════════════════════════════════════════════════════════════
# 里程碑 / 话题台账（A2）：LLM 输出 add/update/delete 增量操作
# ══════════════════════════════════════════════════════════════════════

def _apply_milestone_ops(existing: list, ops: dict, turn: int) -> list:
    """确定性执行里程碑操作：add 幂等 / update 改状态 / delete 移除。

    id 即 label（稳定身份）。opened_at_turn 框架生成；→ resolved 时记 resolved_at_turn。
    """
    by_id = {m["id"]: dict(m) for m in existing}
    for a in ops.get("add", []):
        label = a.get("label") or ""
        if not label or label in by_id:
            continue
        by_id[label] = {
            "id": label,
            "type": a.get("type", ""),
            "label": label,
            "detail": a.get("detail", ""),
            "status": a.get("status", "open"),
            "opened_at_turn": turn,
            "resolved_at_turn": None,
        }
    for u in ops.get("update", []):
        uid = u.get("id") or ""
        if uid not in by_id:
            continue
        m = dict(by_id[uid])
        for k in ("type", "label", "detail", "status"):
            if u.get(k):
                m[k] = u[k]
        if m.get("status") == "resolved" and by_id[uid].get("status") != "resolved":
            m["resolved_at_turn"] = turn
        by_id[uid] = m
    for did in ops.get("delete", []):
        by_id.pop(did, None)
    return list(by_id.values())


def _covered_entry(tid: str, status: str, turn: int) -> dict:
    """话题台账条目（status=answered 时记 answered_at_turn，否则为 None 等待转正）。"""
    return {
        "id": tid, "topic_id": tid, "status": status,
        "asked_at_turn": turn,
        "answered_at_turn": turn if status == "answered" else None,
    }


def _apply_covered_ops(existing: list, ops: dict, turn: int) -> list:
    """确定性执行话题台账操作。

    条目 {id, topic_id, status: unanswered|answered, asked_at_turn, answered_at_turn?}：
    add 幂等（新主题默认 unanswered，记 asked_at_turn）；update 改 status
    （→answered 记 answered_at_turn，不回退）；delete 移除。
    update 引用不存在的 id 时兜底转为 add（LLM 常见失误：对未登记主题直接 update）。
    """
    by_id = {c["id"]: dict(c) for c in existing}
    for a in ops.get("add", []):
        tid = a.get("topic_id") or ""
        if not tid or tid in by_id:
            continue
        by_id[tid] = _covered_entry(tid, a.get("status") or "unanswered", turn)
    for u in ops.get("update", []):
        uid = u.get("id") or ""
        if not uid:
            continue
        if uid not in by_id:   # 兜底 upsert：未登记主题直接 update → 视为 add
            by_id[uid] = _covered_entry(uid, u.get("status") or "unanswered", turn)
            continue
        c = dict(by_id[uid])
        new_status = u.get("status") or c.get("status")
        if new_status == "answered" and c.get("status") != "answered":
            c["answered_at_turn"] = turn
        if new_status:
            c["status"] = new_status
        by_id[uid] = c
    for did in ops.get("delete", []):
        by_id.pop(did, None)
    return list(by_id.values())


@on(every_n_turns=2)   # 每 2 轮，省成本
@priority(base=2, cost_class=CostClass.MED)
class MilestoneTask(ReasonerTask):
    """LLM 驱动里程碑 / 话题台账：输入当前状态 + facts + 对话，
    输出 add/update/delete 增量操作，框架确定性执行。fail-open：异常不动状态。

    里程碑只管过程（动作 / 说明）；信息缺口归 facts（status=unconfirmed），
    本任务不读不写 pending（docs/pending_设计分析.md 第 6 节）。"""

    task_prefix = "milestones"

    def __init__(self, llm: Any, prompt_file: str):
        super().__init__()
        self._llm = llm
        self._prompt = _load_prompt(prompt_file)

    async def run(self, ctx: TaskContext) -> TaskResult:
        sctx = _get_session_ctx(ctx)
        turn = sctx.turn_index
        history = tuple(ctx.history)
        current = sctx.current_turn
        user_input = (
            current.user_message.content
            if (current and current.user_message)
            else (history[-1].user_message.content if history and history[-1].user_message else "")
        )

        prompt = (
            self._prompt
            .replace("{current_milestones}", state_json(sctx.read("milestones", []), "milestones"))
            .replace("{current_covered}", state_json(sctx.read("covered_topics", []), "covered"))
            .replace("{current_facts}", state_json(sctx.read("facts", []), "facts"))
            .replace("{history_dialog}", format_history(history))
            .replace("{user_input}", user_input)
        )

        raw = ""
        try:
            raw = await self._llm.chat(prompt, task_tag="milestone_state")
            ops = coerce_state_ops(turn, extract_json(raw))
        except Exception as e:  # noqa: BLE001 - fail-open：不动状态
            logger.warning("MilestoneTask failed (turn=%s): %s", turn, e)
            return TaskResult(task_id=self.task_id, actual_tokens=0, level=Level.L0,
                              outputs={"parse_ok": False})

        ms_ops = ops.get("milestones") or {}
        cv_ops = ops.get("covered_topics") or {}
        sctx.write("milestones", _apply_milestone_ops(sctx.read("milestones", []), ms_ops, turn))
        sctx.write("covered_topics", _apply_covered_ops(sctx.read("covered_topics", []), cv_ops, turn))
        return TaskResult(
            task_id=self.task_id,
            actual_tokens=max(1, int((len(prompt) + len(raw)) / 4)),
            level=Level.L0,
            outputs={
                "parse_ok": True,
                "milestones_add": len(ms_ops.get("add", [])),
                "milestones_del": len(ms_ops.get("delete", [])),
                "covered_add": len(cv_ops.get("add", [])),
            },
        )


# ══════════════════════════════════════════════════════════════════════
# 智能增益（B 组）：反思 / 推理 / 规划 —— 慢思考给 Talker 的"养分"
# ══════════════════════════════════════════════════════════════════════

_NOTE_SEVERITY_RANK = {"high": 0, "medium": 1, "low": 2}


def _apply_note_ops(existing: list, ops: dict, turn: int,
                    max_unresolved: int = 5, max_age_turns: int = 5) -> list:
    """反思笔记：add 去重（id=_stable_id(type+note)）/ resolve 标记解决 / 保留最多 N 条未解决。

    未解决保留规则（防膨胀，且重要的不被挤掉）：
    1. 最多保留 `max_unresolved` 条未解决（超阈值裁剪）
    2. 按 severity 高→低、同优先级内新→旧排序——高/中优先级先保
    3. 超 `max_age_turns` 轮未解决的旧 note 自动降级 low（age 衰减），裁剪时优先被淘汰
    """
    by_id = {n["id"]: dict(n) for n in existing}
    for a in ops.get("add", []):
        note = a.get("note") or ""
        if not note:
            continue
        nid = _stable_id(a.get("type", ""), note)
        if nid in by_id:
            continue  # 同内容去重
        by_id[nid] = {
            "id": nid, "type": a.get("type", "other"), "note": note,
            "severity": a.get("severity", "medium"), "turn": turn, "resolved": False,
        }
    for rid in ops.get("resolve", []):
        if rid in by_id:
            by_id[rid]["resolved"] = True
    unresolved = [n for n in by_id.values() if not n["resolved"]]
    resolved = [n for n in by_id.values() if n["resolved"]][-5:]

    # 1) 旧未解决 note 自动降级 low（age 衰减）
    for n in unresolved:
        if turn - n.get("turn", turn) >= max_age_turns:
            n["severity"] = "low"
    # 2) 高优先级优先、同优先级内最近优先
    unresolved.sort(key=lambda n: (
        _NOTE_SEVERITY_RANK.get(n.get("severity", "medium"), 2),
        -n.get("turn", 0)))
    # 3) 超阈值裁剪（低优先级 / 最旧先被裁）
    return unresolved[:max_unresolved] + resolved


_INFER_VERDICTS = frozenset({"can_open", "cannot_open", "need_more_info"})


def _clamp01(v: float) -> float:
    """置信度钳制到 0~1。"""
    return max(0.0, min(1.0, v))


def _apply_infer_ops(existing: list, ops: dict, turn: int, *,
                     fact_keys: set, knowledge_ids: set) -> tuple[list, dict]:
    """资格判定卡片：add（id=_stable_id(conclusion) 去重）/ update / delete。

    健壮性（防幻觉 / 防错前提，见 docs/infer_设计分析.md）：
    - add 过关闸（任一不过 → 丢弃该条记 dropped，不落库）：
      verdict ∈ 三值枚举；evidence 逐项必须是已确认事实 key 或本轮知识 id
      （**引用待确认/空话的整条丢弃**）；confidence 钳制 0~1。
    返回 (cards, dropped) —— dropped: {verdict, evidence} 计数。
    """
    by_id = {i["id"]: dict(i) for i in existing}
    dropped = {"verdict": 0, "evidence": 0}
    allowed_evidence = fact_keys | knowledge_ids
    for a in ops.get("add", []):
        conclusion = (a.get("conclusion") or "").strip()
        if not conclusion:
            continue
        if a.get("verdict") not in _INFER_VERDICTS:
            dropped["verdict"] += 1
            continue
        evidence = set(a.get("evidence") or [])
        if not evidence or not evidence <= allowed_evidence:
            dropped["evidence"] += 1
            continue
        iid = _stable_id(conclusion)
        if iid in by_id:
            continue
        by_id[iid] = {
            "id": iid, "conclusion": conclusion,
            "verdict": a.get("verdict"),
            "reason": a.get("reason", ""),
            "missing": list(dict.fromkeys(a.get("missing") or [])),
            "evidence": sorted(evidence),
            "confidence": _clamp01(float(a.get("confidence", 0.5) or 0.5)),
            "created_at_turn": turn,
        }
    for u in ops.get("update", []):
        uid = u.get("id") or ""
        if uid not in by_id:
            continue
        inf = dict(by_id[uid])
        if (u.get("conclusion") or "").strip():
            inf["conclusion"] = u["conclusion"].strip()
        if u.get("verdict") in _INFER_VERDICTS:
            inf["verdict"] = u["verdict"]
        if u.get("reason"):
            inf["reason"] = u["reason"]
        if "missing" in u:
            inf["missing"] = list(dict.fromkeys(u.get("missing") or []))
        if "evidence" in u:
            ev = set(u.get("evidence") or [])
            if ev and ev <= allowed_evidence:
                inf["evidence"] = sorted(ev)
        if u.get("confidence") is not None:
            inf["confidence"] = _clamp01(float(u["confidence"] or 0.5))
        by_id[uid] = inf
    for did in ops.get("delete", []):
        by_id.pop(did, None)
    return list(by_id.values()), dropped


def _coerce_single(data: Any, fields: tuple, defaults: dict) -> dict:
    """把 LLM 单对象输出规整为 dict（缺字段补默认）。"""
    if not isinstance(data, dict):
        return dict(defaults)
    out = dict(defaults)
    for k in fields:
        if k in data:
            out[k] = data[k]
    return out


@on(every_n_turns=1)
@priority(base=2, cost_class=CostClass.MED)
class ReflectionTask(ReasonerTask):
    """B1 反思：回顾上一轮 exchange，找快思考遗漏/出错 → reflection_notes。

    反思维度：unanswered_question（问点没盖住）/ missed_premise（漏前提）/ inconsistency（口径矛盾）/
    should_ask（该追问没追问）/ over_clarified（过度澄清）。LLM 输出 add/resolve 操作，框架确定性应用。fail-open。
    """

    task_prefix = "reflection"

    def __init__(self, llm: Any, prompt_file: str):
        super().__init__()
        self._llm = llm
        self._prompt = _load_prompt(prompt_file)

    async def run(self, ctx: TaskContext) -> TaskResult:
        sctx = _get_session_ctx(ctx)
        turn = sctx.turn_index
        history = tuple(ctx.history)
        prev = history[-1] if history else None
        prev_turn = ""
        if prev:
            u = prev.user_message.content if prev.user_message else ""
            a = prev.assistant_message.content if prev.assistant_message else ""
            prev_turn = f"お客様：{u}\nオペレーター：{a}" if (u or a) else "（なし）"

        prompt = (
            self._prompt
            .replace("{prev_turn}", prev_turn or "（なし）")
            .replace("{current_facts}", state_json(sctx.read("facts", []), "facts"))
            .replace("{current_milestones}", state_json(sctx.read("milestones", []), "milestones"))
            .replace("{current_notes}", state_json(sctx.read("reflection_notes", []), "notes"))
        )

        raw = ""
        try:
            raw = await self._llm.chat(prompt, task_tag="reflection")
            ops = coerce_state_ops(turn, extract_json(raw))
        except Exception as e:  # noqa: BLE001 - fail-open
            logger.warning("ReflectionTask failed (turn=%s): %s", turn, e)
            return TaskResult(task_id=self.task_id, actual_tokens=0, level=Level.L0,
                              outputs={"parse_ok": False})

        note_ops = ops.get("reflection_notes") or {}
        sctx.write("reflection_notes",
                   _apply_note_ops(sctx.read("reflection_notes", []), note_ops, turn))
        return TaskResult(
            task_id=self.task_id,
            actual_tokens=max(1, int((len(prompt) + len(raw)) / 4)),
            level=Level.L0,
            outputs={"parse_ok": True, "add": len(note_ops.get("add", [])),
                     "resolve": len(note_ops.get("resolve", []))},
        )


@on(every_m_seconds=120)   # 节流：复杂推理不必每轮
@priority(base=1, cost_class=CostClass.HIGH)
class InferTask(ReasonerTask):
    """B2 资格判定：已确认事实 × 检索到的业务规则 → 判定卡片（verdict/reason/missing）。

    - 单一目标：对当前主诉判"能否办理 + 为什么 + 还缺什么"（不再做读心/事实组合复述/无知识脑补）；
    - 知识来自 `last_retrieved_docs`（唯一规则来源）；无知识 → 短路（没规则判不了）；
    - 新原料（新确认 fact 或新检索）到达才跑，无 → 短路省 LLM；
    - 可见证据：evidence 逐项必须能对到 confirmed fact key 或知识 id（`_apply_infer_ops` 把关）。
    """

    task_prefix = "infer"

    def __init__(self, llm: Any, prompt_file: str):
        super().__init__()
        self._llm = llm
        self._prompt = _load_prompt(prompt_file)

    async def run(self, ctx: TaskContext) -> TaskResult:
        sctx = _get_session_ctx(ctx)
        turn = sctx.turn_index

        # 1. 知识原料：最新检索文档（唯一规则来源）；无知识 → 判不了，短路不发 LLM
        last_docs = sctx.read("last_retrieved_docs") or {}
        docs = last_docs.get("docs") or []
        if not docs:
            return TaskResult(task_id=self.task_id, actual_tokens=0, level=Level.L0,
                              outputs={"parse_ok": False, "skipped": "no_knowledge"})

        # 2. 新原料短路：没有新确认事实、也没有新检索 → 不空跑
        new_fact_turn = max(
            (max(f.get("confirmed_at_turn", 0), f.get("updated_at_turn", 0))
             for f in _confirmed_facts(sctx)), default=0)
        last_infer_turn = sctx.updated_at_turn.get("inferred", 0)
        if max(new_fact_turn, last_docs.get("at_turn", 0)) <= last_infer_turn:
            return TaskResult(task_id=self.task_id, actual_tokens=0, level=Level.L0,
                              outputs={"parse_ok": False, "skipped": "no_new_input"})

        # 3. 可见证据集：confirmed fact keys + 本轮知识 ids（落地校验用）
        fact_keys = {f.get("key") for f in _confirmed_facts(sctx) if f.get("key")}
        knowledge_ids = {d.get("knowledge_id") for d in docs if d.get("knowledge_id")}

        prompt = (
            self._prompt
            .replace("{current_facts}", state_json(_confirmed_facts(sctx), "facts"))
            .replace("{current_pending}", state_json(_unconfirmed_facts(sctx), "pending"))
            .replace("{current_milestones}", state_json(sctx.read("milestones", []), "milestones"))
            .replace("{current_retrieved_knowledge}", json.dumps(list(docs), ensure_ascii=False))
            .replace("{current_gist}", sctx.gist or "（なし）")
            .replace("{current_inferred}", state_json(sctx.read("inferred", []), "inferred"))
        )

        raw = ""
        try:
            raw = await self._llm.chat(prompt, task_tag="infer")
            ops = coerce_state_ops(turn, extract_json(raw))
        except Exception as e:  # noqa: BLE001 - fail-open
            logger.warning("InferTask failed (turn=%s): %s", turn, e)
            return TaskResult(task_id=self.task_id, actual_tokens=0, level=Level.L0,
                              outputs={"parse_ok": False})

        infer_ops = ops.get("inferred") or {}
        cards, dropped = _apply_infer_ops(
            sctx.read("inferred", []), infer_ops, turn,
            fact_keys=fact_keys, knowledge_ids=knowledge_ids)
        sctx.write("inferred", cards)
        return TaskResult(
            task_id=self.task_id,
            actual_tokens=max(1, int((len(prompt) + len(raw)) / 4)),
            level=Level.L0,
            outputs={"parse_ok": True,
                     "add": len(infer_ops.get("add", [])),
                     "del": len(infer_ops.get("delete", [])),
                     "dropped_verdict": dropped["verdict"],
                     "dropped_evidence": dropped["evidence"]},
        )


@on(every_n_turns=1)
@priority(base=1, cost_class=CostClass.LOW)
class NextStepTask(ReasonerTask):
    """B3 规划：基于里程碑/facts 给出下一轮 Talker 最该做什么 → next_step（每轮覆盖）。"""

    task_prefix = "next_step"

    def __init__(self, llm: Any, prompt_file: str):
        super().__init__()
        self._llm = llm
        self._prompt = _load_prompt(prompt_file)

    async def run(self, ctx: TaskContext) -> TaskResult:
        sctx = _get_session_ctx(ctx)
        turn = sctx.turn_index

        prompt = (
            self._prompt
            .replace("{current_milestones}", state_json(sctx.read("milestones", []), "milestones"))
            .replace("{current_facts}", state_json(_confirmed_facts(sctx), "facts"))
            .replace("{current_pending}", state_json(_unconfirmed_facts(sctx), "pending"))
            .replace("{current_gist}", sctx.gist or "（なし）")
            .replace("{ask_count}", str(sctx.ask_count))
        )

        raw = ""
        try:
            raw = await self._llm.chat(prompt, task_tag="next_step")
            data = _coerce_single(extract_json(raw), ("suggested_action", "reason", "target_id"),
                                  {"suggested_action": "direct_answer", "reason": "", "target_id": None})
        except Exception as e:  # noqa: BLE001 - fail-open：沿用上轮 next_step
            logger.warning("NextStepTask failed (turn=%s): %s", turn, e)
            return TaskResult(task_id=self.task_id, actual_tokens=0, level=Level.L0,
                              outputs={"parse_ok": False})

        data["created_at_turn"] = turn
        sctx.write("next_step", data)
        return TaskResult(
            task_id=self.task_id,
            actual_tokens=max(1, int((len(prompt) + len(raw)) / 4)),
            level=Level.L0,
            outputs={"parse_ok": True, "action": data.get("suggested_action", "")},
        )


# ══════════════════════════════════════════════════════════════════════
# 知识易错点（B 组增益）：基于当前轮检索知识 + 当前易错点，增量更新易错点
# ══════════════════════════════════════════════════════════════════════

def _merge_knowledge_ids(existing: list, new: list) -> list:
    """合并知识 id 列表（去重、保序）——多知识同易错点合并为一条的来源累积。"""
    seen = set(existing)
    out = list(existing)
    for k in new:
        if k and k not in seen:
            seen.add(k)
            out.append(k)
    return out


def _apply_pitfall_ops(existing: list, ops: dict, turn: int, max_items: int = 20) -> list:
    """知识易错点：add 幂等（id=_stable_id(pitfall)，同内容合并）/ update 按 id 修订。

    **无 delete**——易错点一经发现即累积保留。同一易错点无论命中多少条知识都只存
    一条（knowledge_ids 累积来源）。
    - `hit_count`：该易错点被观察/确认的轮次数（首次 add 为 1，此后每轮再次被同内容
      add 或 update 即累计 +1）——即"出现在召回知识的次数"。
    排序与淘汰统一按「最近命中优先、命中频率次之」：(updated_at_turn desc, hit_count
    desc)，超 max_items 淘汰排在末尾（最久未命中 / 频率低）的。updated_at_turn 即
    "最近一次被命中的轮次"。
    """
    by_id = {p["id"]: dict(p) for p in existing}
    for a in ops.get("add", []):
        pitfall = a.get("pitfall") or ""
        if not pitfall:
            continue
        pid = _stable_id(pitfall)
        kids = [k for k in (a.get("knowledge_ids") or []) if k]
        if pid in by_id:
            # 同内容已存在 → 合并来源 + 再确认一次（hit_count+1），不新建（幂等）
            p = dict(by_id[pid])
            p["knowledge_ids"] = _merge_knowledge_ids(p.get("knowledge_ids", []), kids)
            p["hit_count"] = p.get("hit_count", 0) + 1
            p["updated_at_turn"] = turn
            by_id[pid] = p
            continue
        by_id[pid] = {
            "id": pid, "pitfall": pitfall,
            "reason": a.get("reason", ""),
            "knowledge_ids": kids,
            "hit_count": 1,
            "updated_at_turn": turn,
        }
    for u in ops.get("update", []):
        uid = u.get("id") or ""
        if uid not in by_id:
            continue  # 无效 id 忽略
        p = dict(by_id[uid])
        if u.get("pitfall"):
            p["pitfall"] = u["pitfall"]
        if u.get("reason") is not None:
            p["reason"] = u["reason"]
        if u.get("knowledge_ids"):
            p["knowledge_ids"] = _merge_knowledge_ids(
                p.get("knowledge_ids", []), [k for k in u["knowledge_ids"] if k])
        p["hit_count"] = p.get("hit_count", 0) + 1
        p["updated_at_turn"] = turn
        by_id[uid] = p
    items = list(by_id.values())
    # 最近命中优先、命中频率次之；排序后直接截取前 max_items（末尾即淘汰位）
    items.sort(key=lambda p: (p.get("updated_at_turn", 0), p.get("hit_count", 0)),
               reverse=True)
    return items[:max_items]


@on(every_n_turns=1)
@priority(base=2, cost_class=CostClass.MED)
class KnowledgePitfallTask(ReasonerTask):
    """知识易错点：基于当前轮检索知识 + 当前易错点，增量更新易错点列表。

    输入 `last_retrieved_docs`（talker 每轮写的当轮检索知识列表）+ 当前
    `knowledge_pitfalls` + 对话历史 + 当前用户输入。LLM 判断哪些知识有易错点
    （add）或需修订（update），易错点须与当前用户输入 / 历史对话相关。**无
    delete**——一经发现即累积。Talker 生成时把易错点作为参考知识注入候选知识区，
    回答规避这些坑。fail-open：异常 / 无 docs 不动状态。
    """

    task_prefix = "knowledge_pitfall"

    def __init__(self, llm: Any, prompt_file: str):
        super().__init__()
        self._llm = llm
        self._prompt = _load_prompt(prompt_file)

    async def run(self, ctx: TaskContext) -> TaskResult:
        sctx = _get_session_ctx(ctx)
        turn = sctx.turn_index
        last_docs = sctx.read("last_retrieved_docs") or {}
        docs = last_docs.get("docs") or []
        if not docs:
            return TaskResult(task_id=self.task_id, actual_tokens=0, level=Level.L0,
                              outputs={"parse_ok": False, "reason": "no_docs"})

        history = tuple(ctx.history)
        current = sctx.current_turn
        user_input = (
            current.user_message.content
            if (current and current.user_message)
            else (history[-1].user_message.content if history and history[-1].user_message else "")
        )

        prompt = (
            self._prompt
            .replace("{current_retrieved_knowledge}", json.dumps(docs, ensure_ascii=False))
            .replace("{current_pitfalls}",
                     state_json(sctx.read("knowledge_pitfalls", []), "knowledge_pitfalls"))
            .replace("{history_dialog}", format_history(history))
            .replace("{user_input}", user_input)
        )

        raw = ""
        try:
            raw = await self._llm.chat(prompt, task_tag="knowledge_pitfall")
            ops = coerce_state_ops(turn, extract_json(raw))
        except Exception as e:  # noqa: BLE001 - fail-open：不动状态
            logger.warning("KnowledgePitfallTask failed (turn=%s): %s", turn, e)
            return TaskResult(task_id=self.task_id, actual_tokens=0, level=Level.L0,
                              outputs={"parse_ok": False})

        pit_ops = ops.get("knowledge_pitfalls") or {}
        sctx.write("knowledge_pitfalls",
                   _apply_pitfall_ops(sctx.read("knowledge_pitfalls", []), pit_ops, turn))
        return TaskResult(
            task_id=self.task_id,
            actual_tokens=max(1, int((len(prompt) + len(raw)) / 4)),
            level=Level.L0,
            outputs={"parse_ok": True,
                     "add": len(pit_ops.get("add", [])),
                     "update": len(pit_ops.get("update", []))},
        )




# ══════════════════════════════════════════════════════════════════════
# M1 主题轨迹（感知层，v3 §3 M1）：增量分段——"和上一段比，延续还是切换"
# ══════════════════════════════════════════════════════════════════════

def _norm_theme(s: Any) -> str:
    """主题短语归一（去空白）——同主题判定用。"""
    return re.sub(r"\s+", "", str(s or ""))


def _same_theme(a: Any, b: Any) -> bool:
    """同主题判定（保守：仅归一后完全一致才判同——宁可漏切，不可切碎）。"""
    na, nb = _norm_theme(a), _norm_theme(b)
    return bool(na) and bool(nb) and na == nb


def _apply_segment_op(segments: list, data: dict, turn: int,
                      fallback_theme: str = "") -> tuple:
    """确定性执行分段操作（LLM 产 op，框架执行）。

    - 首轮无段 → 建首段（relation=""——spec 枚举外的合法扩展值，首段无前文
      成因；消费方做格式校验时需容纳空串）；
    - op=extend（或非法 op，保守沿用当前段）→ 当前段 to_turn 推进；
    - op=new 且主题与当前段相同 → **强制 extend 并记账**（extend_coerced）；
    - op=new 真切换 → 封当前段（to_turn=turn-1）、开新段；
    - **return 受控化（F1 修正案）**：relation=return 且 return_to 指向真实存在
      的段 → 新段 theme **回写为被回访段原文**（canonical 化——段表即会话内
      主题字典，回访段字面与原段必然一致，下游字面匹配获得稳定锚点）；
    - **查表第二道网**：LLM 报 switch，但新 theme 归一后与某历史段全等 →
      程序自动改判 return（记账 auto_return；覆盖"LLM 恰好生成相同字面"子集）；
    - return_to 不存在的段 → 降级 switch 并记账（防假回访边）；
    - theme 缺失 → 首段回退 fallback_theme；非首段 new 的 theme 缺失直接跳过
      （取舍：切换段的 theme 用整通 primary_intent 兜底易引入错词，宁可漏）。
    返回 (segments, notes)，notes 为记账（coerce/invalid/skip/auto），落 TaskResult.outputs。
    """
    segments = [dict(s) for s in segments]
    notes: dict = {}
    op = data.get("op")
    if op not in ("extend", "new"):
        if op:
            notes["op_invalid"] = str(op)[:20]
        op = "extend"   # 非法 op → 保守沿用当前段

    if not segments:
        theme = (str(data.get("theme") or "").strip() or fallback_theme or "").strip()
        if not theme:
            return segments, {"skipped": "theme_missing"}
        return ([{"id": "t1", "theme": theme[:16], "from_turn": turn,
                  "to_turn": turn, "trigger": "", "relation": ""}],
                {"first_segment": True})

    cur = segments[-1]
    if op == "extend":
        cur["to_turn"] = turn
        return segments, notes

    # op == "new"
    theme = str(data.get("theme") or "").strip()
    if not theme:
        return segments, {"skipped": "theme_missing"}
    if _same_theme(theme, cur.get("theme")):
        cur["to_turn"] = turn
        return segments, {"coerced": "extend_coerced", **notes}
    relation = data.get("relation")
    if relation not in ("refine", "switch", "return"):
        if relation:
            notes["invalid_relation"] = str(relation)[:20]
        relation = "switch"   # 非法成因保守按 switch（仍开新段，主题确已不同）
    return_to = None
    if relation == "return":
        rt = str(data.get("return_to") or "").strip()
        if rt and rt in {s.get("id") for s in segments}:
            return_to = rt
        else:
            notes["invalid_return_to"] = rt[:20]
            relation = "switch"   # 回访目标不可考 → 降级 switch（防假回访边）
    elif relation == "switch":
        # 查表第二道网：LLM 报 switch 但新 theme 归一全等命中历史段
        # → 程序自动改判 return（零成本；refine 不参与——尊重 LLM 的下钻判定）
        for s in segments:
            if _same_theme(theme, s.get("theme")):
                return_to = s.get("id")
                relation = "return"
                notes["auto_return"] = return_to
                break
    cur["to_turn"] = turn - 1   # 封段（段一旦封段不变——轨迹资产要求）
    if return_to:
        # canonical 化（F1 修正案第 3 条）：回访段 theme 回写被回访段原文，
        # 不采用 LLM 本次措辞——theme 非结构性、字面不保证复现
        target = next((s for s in segments if s.get("id") == return_to), None)
        if target is not None and _norm_theme(target.get("theme")):
            theme = str(target.get("theme"))
    seg = {"id": f"t{len(segments) + 1}", "theme": theme[:16],
           "from_turn": turn, "to_turn": turn,
           "trigger": str(data.get("trigger") or "")[:80], "relation": relation}
    if return_to:
        seg["return_to"] = return_to
    segments.append(seg)
    return segments, notes


@on(EventType.TALKER_RESPONSE_DONE)
@priority(base=2, cost_class=CostClass.LOW)
class ThemeTrajectoryTask(ReasonerTask):
    """M1 主题轨迹（v3 §3 M1）：每轮后台，对**含本轮**的对话做增量分段判断。

    - 增量而非全量重分段：把"每轮独立分类"换成"和上一段比，延续还是切换"的
      简单问题（判据在上下文里，免类目数与阈值调参；O(1) 且段一旦封段不变）；
    - 段序列是轨迹的**最小完备表示**（主题×时间区间×成因）；派生量（当前主题/
      切换率/转移矩阵）由下游程序导出，弹药不冗余存；
    - **已知段表进 prompt（F1 修正案）**：注入当前段之外的全部历史段
      （id=theme 原文），LLM 判 return 时对照清单填目标段 id；程序校验 id
      存在性，回访段 theme 回写被回访段原文（canonical 化——段表即会话内
      主题字典，theme 非结构性、字面不保证复现，回访必须复用原文）；
    - 辅助信号（context_summary 的 topic_shift / primary_intent）只用来去伪，
      允许滞后一轮，缺失不影响运行（软依赖）；
    - fail-open：LLM 异常 / 解析失败 → 段表不动。
    """

    task_prefix = "theme_trajectory"

    def __init__(self, llm: Any, prompt_file: str, history_window: int = 6):
        super().__init__()
        self._llm = llm
        self._prompt = _load_prompt(prompt_file)
        self._history_window = max(2, int(history_window))

    def _aux_signals(self, sctx) -> dict:
        """辅助信号（去伪参考）：last_summary 的 topic_shift + primary_intent。"""
        summary = sctx.read("last_summary") or {}
        topic_shift = ((summary.get("triggers") or {}).get("topic_shift") or {})
        return {
            "topic_shift": {"hit": bool(topic_shift.get("hit")),
                            "reason": str(topic_shift.get("reason") or "")[:80]},
            "primary_intent": str(summary.get("primary_intent") or "")[:40],
        }

    async def run(self, ctx: TaskContext) -> TaskResult:
        sctx = _get_session_ctx(ctx)
        turn = sctx.turn_index
        history = tuple(ctx.history)
        current = sctx.current_turn
        user_input = (
            current.user_message.content
            if (current and current.user_message)
            else (history[-1].user_message.content if history and history[-1].user_message else "")
        )
        segments = sctx.read("theme_segments", []) or []
        cur = segments[-1] if segments else None
        cur_view = (
            json.dumps({k: cur.get(k) for k in ("id", "theme", "from_turn",
                                                "to_turn", "relation") if k in cur},
                       ensure_ascii=False)
            if cur else "（なし）"
        )
        # 已知段表（F1 修正案）：当前段之外的全部历史段，return 判定对照用
        known_view = (
            " / ".join(f"{s.get('id')}={s.get('theme')}"
                       for s in segments[:-1]
                       if isinstance(s, dict) and s.get("id") and s.get("theme"))
            or "（なし）"
        )
        prompt = (
            self._prompt
            .replace("{current_segment}", cur_view)
            .replace("{known_segments}", known_view)
            .replace("{recent_history}",
                     format_history(history[-self._history_window:]) or "（なし）")
            .replace("{user_input}", user_input or "（なし）")
            .replace("{aux_signals}", json.dumps(self._aux_signals(sctx), ensure_ascii=False))
        )
        raw = ""
        try:
            raw = await self._llm.chat(prompt, task_tag="theme_trajectory")
            data = extract_json(raw)
            if not isinstance(data, dict):
                data = {}
        except Exception as e:  # noqa: BLE001 - fail-open：段表不动
            logger.warning("ThemeTrajectoryTask failed (turn=%s): %s", turn, e)
            return TaskResult(task_id=self.task_id, actual_tokens=0, level=Level.L0,
                              outputs={"parse_ok": False})

        fallback = str(((sctx.read("last_summary") or {}).get("primary_intent")) or "")
        new_segments, notes = _apply_segment_op(segments, data, turn,
                                                fallback_theme=fallback)
        if notes.get("skipped"):
            # theme 缺失 → 跳过本轮（段表保持旧值，at_turn 可鉴）
            return TaskResult(
                task_id=self.task_id,
                actual_tokens=max(1, (len(prompt) + len(raw)) // 4),
                level=Level.L0, outputs={"parse_ok": True, **notes})
        sctx.write("theme_segments", new_segments)
        return TaskResult(
            task_id=self.task_id,
            actual_tokens=max(1, (len(prompt) + len(raw)) // 4),
            level=Level.L0,
            outputs={"parse_ok": True, "segments": len(new_segments), **notes},
        )


# ══════════════════════════════════════════════════════════════════════
# M2 会话状态卡（感知层，v3 §3 M2）：规则段（零 LLM）+ LLM 段（四维整通判断）
# ══════════════════════════════════════════════════════════════════════

def _enum_or(v: Any, allowed: frozenset, default: Any) -> Any:
    """闭集枚举校验，非法值兜底 default。"""
    s = str(v or "").strip()
    return s if s in allowed else default


@priority(base=1, cost_class=CostClass.LOW)   # F2 修复：从容慢任务自报低档（原漏报→默认 base=3 急诊档）
class SessionStateCardTask(ReasonerTask):
    """M2 会话状态卡（v3 §3 M2）：每 interval 轮一次（轮距可配置），后台触发。

    - **规则段**（零 LLM，纯 Python，输入全是已有弹药）：progress（里程碑
      解决率 × 主题答成率）、blockers（未确认 facts 按 precedence 排序）、
      clarify_fatigue（ask_count/澄清预算）、unsolved_count（缺陷画像）；
    - **LLM 段**：四维整通判断（stage/sentiment/risk/trend，单轮视野做不了）
      + 自报 confidence；
    - **保守融合**：unsolved≥2 → risk 至少 low；frustrated + unsolved≥2 → high；
    - **段表输入滞后一轮（F6，框架事件顺序决定）**：manager 对
      TALKER_RESPONSE_DONE 先 tick（轮询任务 M2 入队）后 on_event（事件任务
      M1 入队），M2 启动时 M1 当轮更新未落——读到的是上一轮的段表。慢变量
      快照语义，at_turn 可鉴，属已知取舍而非缺陷；
    - 快照滞后由 at_turn 标记，消费方自判新鲜度；
    - 消费决策：**从容消费** M1 段表（主题答成率重算 = 重复 M1 的工作）；
      计数类自算（读现成计数，零成本）；
    - fail-open：LLM 失败 → 规则段照写（llm 四维为 null、parse_ok=False），
      risk 仍走保守融合。
    """

    task_prefix = "session_state_card"

    _STAGES = frozenset({"exploring", "processing", "confirming", "closing"})
    _SENTIMENTS = frozenset({"positive", "neutral", "frustrated"})
    _RISKS = frozenset({"none", "low", "high"})
    _TRENDS = frozenset({"converging", "stalling", "deteriorating"})

    def __init__(self, llm: Any, prompt_file: str, interval: int = 2,
                 clarify_budget: int = CLARIFY_BUDGET, history_window: int = 8):
        super().__init__()
        self._llm = llm
        self._prompt = _load_prompt(prompt_file)
        self._clarify_budget = max(1, int(clarify_budget))
        self._history_window = max(2, int(history_window))
        # 轮距可配置：实例级 TriggerSpec 覆盖（v3 §3 M2 触发时机）
        self.trigger = TriggerSpec(every_n_turns=max(1, int(interval)))

    # ---- 规则段（纯 Python，确定性） ----

    @staticmethod
    def _theme_answer_rate(segments: list) -> Optional[float]:
        """主题答成率（读 M1 段表派生）：1 - 回访段占比。

        return 边（回访）= 该主题首次未解决而回归；被回访段占比高 → 答成率低。
        无段返回 None（尚无可判素材）。
        """
        if not segments:
            return None
        if len(segments) <= 1:
            return 1.0
        ids = {s.get("id") for s in segments}
        revisited = {s.get("return_to") for s in segments if s.get("return_to")} & ids
        return round(1.0 - len(revisited) / len(segments), 3)

    def _rule_signals(self, sctx) -> dict:
        """规则段信号（零 LLM）：progress / blockers / clarify_fatigue / unsolved_count。"""
        milestones = sctx.read("milestones", []) or []
        resolved = sum(1 for m in milestones
                       if isinstance(m, dict) and m.get("status") == "resolved")
        ms_rate = round(resolved / len(milestones), 3) if milestones else None
        th_rate = self._theme_answer_rate(sctx.read("theme_segments", []) or [])
        if ms_rate is None and th_rate is None:
            progress = None
        else:
            progress = round((ms_rate if ms_rate is not None else 1.0)
                             * (th_rate if th_rate is not None else 1.0), 3)

        facts = sctx.read("facts", []) or []
        unconfirmed = sorted(
            (f for f in facts
             if isinstance(f, dict) and f.get("status") == "unconfirmed" and f.get("key")),
            key=lambda f: -int(f.get("precedence", 0) or 0),   # 阻塞主诉求的优先（precedence 降序）
        )
        blockers = [{"key": f.get("key"), "why_needed": f.get("why_needed", "")}
                    for f in unconfirmed]
        ask = int(getattr(sctx, "ask_count", 0) or 0)
        fatigue = round(ask / self._clarify_budget, 2)
        unsolved = int((sctx.read("last_defect") or {}).get("unsolved_count") or 0)
        return {"progress": progress, "blockers": blockers,
                "clarify_fatigue": fatigue, "unsolved_count": unsolved}

    @staticmethod
    def _fuse_risk(risk: Optional[str], sentiment: Optional[str],
                   unsolved_count: int) -> str:
        """保守融合：unsolved≥2 → risk 至少 low；frustrated + unsolved≥2 → high。"""
        risk = _enum_or(risk, SessionStateCardTask._RISKS, "none")
        if unsolved_count >= 2:
            if sentiment == "frustrated":
                return "high"
            return "low" if risk == "none" else risk
        return risk

    async def run(self, ctx: TaskContext) -> TaskResult:
        sctx = _get_session_ctx(ctx)
        turn = sctx.turn_index
        signals = self._rule_signals(sctx)

        segs = sctx.read("theme_segments", []) or []
        traj = [{"id": s.get("id"), "theme": s.get("theme"),
                 "relation": s.get("relation"), "return_to": s.get("return_to")}
                for s in segs if isinstance(s, dict)]
        last_defect = sctx.read("last_defect") or {}
        history = tuple(ctx.history)
        prompt = (
            self._prompt
            .replace("{history_dialog}",
                     format_history(history[-self._history_window:]) or "（なし）")
            .replace("{milestones}", state_json(sctx.read("milestones", []), "milestones"))
            .replace("{confirmed_facts}", state_json(_confirmed_facts(sctx), "facts"))
            .replace("{theme_trajectory}",
                     json.dumps(traj, ensure_ascii=False) if traj else "（なし）")
            .replace("{last_defect}",
                     json.dumps(last_defect, ensure_ascii=False) if last_defect else "（なし）")
            .replace("{ask_count}", str(int(getattr(sctx, "ask_count", 0) or 0)))
            .replace("{rule_signals}", json.dumps(signals, ensure_ascii=False))
        )
        raw = ""
        parse_ok = False
        llm = {"stage": None, "sentiment": None, "risk": None,
               "trend": None, "confidence": 0.0}
        try:
            raw = await self._llm.chat(prompt, task_tag="session_state_card")
            data = extract_json(raw)
            if isinstance(data, dict):
                parse_ok = True
                try:
                    conf = max(0.0, min(1.0, float(data.get("confidence", 0.0) or 0.0)))
                except (TypeError, ValueError):
                    conf = 0.0
                llm = {
                    "stage": _enum_or(data.get("stage"), self._STAGES, None),
                    "sentiment": _enum_or(data.get("sentiment"), self._SENTIMENTS, None),
                    "risk": _enum_or(data.get("risk"), self._RISKS, None),
                    "trend": _enum_or(data.get("trend"), self._TRENDS, None),
                    "confidence": conf,
                }
        except Exception as e:  # noqa: BLE001 - fail-open：规则段照写
            logger.warning("SessionStateCardTask failed (turn=%s): %s", turn, e)

        risk = self._fuse_risk(llm["risk"], llm["sentiment"],
                               signals["unsolved_count"])
        card = {
            "at_turn": turn,
            "stage": llm["stage"],
            "sentiment": llm["sentiment"],
            "risk": risk,
            "trend": llm["trend"],
            "confidence": llm["confidence"],
            "rule_signals": signals,
            "parse_ok": parse_ok,
        }
        sctx.write("session_state_card", card)
        return TaskResult(
            task_id=self.task_id,
            actual_tokens=max(1, (len(prompt) + len(raw)) // 4),
            level=Level.L0,
            outputs={"parse_ok": parse_ok, "risk": risk, "trend": llm["trend"],
                     "stage": llm["stage"]},
        )


# ══════════════════════════════════════════════════════════════════════
# 补召回（C 组）：KC 不完备 → 检索建议 / 直接再检索（事件驱动）
# ══════════════════════════════════════════════════════════════════════

def _coerce_retrieve_hints(data: Any) -> dict:
    """把 LLM 补召回建议 JSON 规整为 {gap_summary, hints[]}，缺省为空。"""
    if not isinstance(data, dict):
        return {"gap_summary": "", "hints": []}
    hints = []
    for h in data.get("hints") or []:
        if not isinstance(h, dict):
            continue
        q = (h.get("query") or "").strip()
        if not q:
            continue
        hints.append({
            "query": q[:200],
            "keywords": [str(k) for k in (h.get("keywords") or [])][:10],
            "why": (h.get("why") or "")[:200],
        })
    return {"gap_summary": (data.get("gap_summary") or "")[:300], "hints": hints}


@on(EventType.KC_INCOMPLETE)
@priority(base=1, cost_class=CostClass.MED)
class RetrieveHintTask(ReasonerTask):
    """C 组补召回：KC 不完备 → 推导检索建议 / 按模式直接再检索（事件驱动）。

    订阅 `KC_INCOMPLETE`，读 `ctx.event_payload`（query/history/docs，均为
    格式化字符串）：
    - 总是推导 `retrieve_hints`（gap_summary + hints[]，覆盖写入状态）
    - `mode="recovered"` 且注入 retriever → 用 hint.query 直接再检索，去重后写
      `re_retrieved_docs`（`{query, at_turn, docs}`）；否则只留 `retrieve_hints`
      （`mode="hints"` 或无 retriever 回退），由 talker 现场检索
    fail-open：payload 缺失 / LLM 异常 → 状态不动。
    """

    task_prefix = "retrieve_hint"

    def __init__(self, llm: Any, prompt_file: str, retriever: Any = None,
                 mode: str = "recovered"):
        super().__init__()
        self._llm = llm
        self._prompt = _load_prompt(prompt_file)
        self._retriever = retriever
        self._mode = mode          # "recovered"（直接再检索）/ "hints"（只给检索建议）

    async def run(self, ctx: TaskContext) -> TaskResult:
        sctx = _get_session_ctx(ctx)
        payload = ctx.event_payload or {}
        query = (payload.get("query") or "").strip()
        if not query:
            return TaskResult(task_id=self.task_id, actual_tokens=0, level=Level.L0,
                              outputs={"parse_ok": False})
        history_str = payload.get("history") or "（なし）"
        docs_str = payload.get("docs") or "[]"
        ev_turn = int(payload.get("turn") or 0)

        prompt = (
            self._prompt
            .replace("{user_input}", query)
            .replace("{history}", history_str)
            .replace("{candidate_docs}", docs_str)
        )
        raw = ""
        try:
            raw = await self._llm.chat(prompt, task_tag="retrieve_hint")
            data = _coerce_retrieve_hints(extract_json(raw))
        except Exception as e:  # noqa: BLE001 - fail-open：不动状态
            logger.warning("RetrieveHintTask failed: %s", e)
            return TaskResult(task_id=self.task_id, actual_tokens=0, level=Level.L0,
                              outputs={"parse_ok": False})

        data["at_turn"] = ev_turn
        sctx.write("retrieve_hints", data)

        # 补召回落地：recovered 模式且注入 retriever → 直接再检索写 re_retrieved_docs
        # （无 retriever 或 hints 模式 → 只留 retrieve_hints，由 talker 现场检索）
        recovered = []
        if self._mode == "recovered" and self._retriever is not None:
            seen = set()
            for h in data.get("hints", [])[:2]:
                q = h.get("query")
                if not q:
                    continue
                try:
                    docs = list(await self._retriever.retrieve(q, top_k=3) or [])
                except Exception as e:  # noqa: BLE001 - 单条 hint 失败不阻断
                    logger.warning("RetrieveHintTask re-retrieve failed (%s): %s", q, e)
                    continue
                for d in docs:
                    did = d.get("knowledge_id") or d.get("id") or d.get("question")
                    if not did or did in seen:
                        continue
                    seen.add(did)
                    recovered.append(d)
                    if len(recovered) >= 5:
                        break
                if len(recovered) >= 5:
                    break
            sctx.write("re_retrieved_docs", {"query": query, "at_turn": ev_turn,
                                             "docs": recovered})

        return TaskResult(
            task_id=self.task_id,
            actual_tokens=max(1, int((len(prompt) + len(raw)) / 4)),
            level=Level.L0,
            outputs={"parse_ok": True, "mode": self._mode,
                     "hints": len(data.get("hints", [])),
                     "recovered": len(recovered)},
        )


# ══════════════════════════════════════════════════════════════════════
# 语义缓存预取：预测下一轮问题 → 预检索 → 预生成 → 写入语义缓存
# ══════════════════════════════════════════════════════════════════════


def _extract_json_list(text: str) -> list:
    """从 LLM 输出提取 JSON 字符串数组（预测 prompt 输出 `["q1","q2"]`）。"""
    text = (text or "").strip()
    if text.startswith("["):
        try:
            data = json.loads(text)
            return data if isinstance(data, list) else []
        except json.JSONDecodeError:
            pass
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if m:
        try:
            data = json.loads(m.group())
            return data if isinstance(data, list) else []
        except json.JSONDecodeError:
            pass
    return []


def _format_docs(docs: list) -> str:
    """把召回知识点格式化为生成 prompt 的 {docs}：JSON list，每条含 knowledge_id/summary/content。

    形如 [{"knowledge_id":…, "summary":…, "content":…}, …]，json.dumps 序列化；
    content 为空跳过；content 换行转空格并截断（防 prompt 膨胀）。
    """
    items = []
    for d in docs or []:
        content = ((d or {}).get("content") or "").strip()
        if not content:
            continue
        items.append({
            "knowledge_id": d.get("knowledge_id") or d.get("id") or "",
            "summary": (d.get("summary") or d.get("question") or "")[:200],
            "content": content.replace("\n", " ")[:800],
        })
    return json.dumps(items, ensure_ascii=False)


def _parse_pred_queries(pred_raw: str) -> tuple[list, list]:
    """解析预测 prompt 输出 `[{"oral_query","context_query"}, ...]` → (oral_queries, context_queries)。

    只保留 oral/context 都非空的对（过滤 dict 外的脏数据）；两列表一一配对。
    """
    oral, context = [], []
    for it in _extract_json_list(pred_raw):
        if not isinstance(it, dict):
            continue
        oq = (it.get("oral_query") or "").strip()
        cq = (it.get("context_query") or "").strip()
        if oq and cq:
            oral.append(oq)
            context.append(cq)
    return oral, context


def _pick_emb(oral_embs, context_embs, i, prefer: str = "oral"):
    """取第 i 个预测问题的生成向量。

    - `prefer="oral"`：优先 oral_query_emb，为空回退 context_query_emb；
    - `prefer="context"`：优先 context_query_emb，为空回退 oral_query_emb。
    两个都空返回 None。空判定：None / 空向量 / 全零向量（embedding 服务异常或该条无向量）。
    """
    order = (oral_embs, context_embs) if prefer == "oral" else (context_embs, oral_embs)
    for embs in order:
        if embs is None or i >= len(embs):
            continue
        v = embs[i]
        if v is not None and np.asarray(v).size and not np.allclose(v, 0.0):
            return v
    return None


@on(EventType.TALKER_RESPONSE_DONE)
@priority(base=3, cost_class=CostClass.MED)
class SemanticCacheTask(ReasonerTask):
    """语义缓存预取：预测下一轮问题（oral/context 双形式）→ 预检索 → 预生成 → 写入双语义缓存。

    每轮客服回复后触发，预测用户下一轮最可能问的问题。预测 prompt 输出
    `[{oral_query, context_query}]`：oral 口语化（模拟用户真实提问）、context 语义完整
    （适合远程检索）。两个 query 各做 embedding（异步任务、并行跑）：
    - context_query → 远程 FAQ 检索 → raw 知识点（`text_vector`）入 **raw_semantic_cache**；
    - oral_query → 结合远程召回知识点，先按 knowledge_pitfall.md 提取易错点，再按
      semantic_cache_gen.md 生成答案（注入 {pitfalls} 规避易错点），以 `predict_vector`
      （oral_query 向量，为空时回退 context_query 向量）入 **generated_semantic_cache**。
    下一轮 Talker 命中缓存零延迟返回。fail-open：LLM / 检索 / 缓存任一失败仅跳过。
    """

    task_prefix = "semantic_cache"

    def __init__(self, llm: Any, prompt_files: list, retriever: Any, emb_model: Any,
                 pitfall_prompt: str = None, put_gen_embedding: str = "oral"):
        super().__init__()
        self._llm = llm
        self._pred_prompt = _load_prompt(prompt_files[0])   # semantic_cache_pred.md
        self._gen_prompt = _load_prompt(prompt_files[1])    # semantic_cache_gen.md
        self._pitfall_prompt = pitfall_prompt or ""         # knowledge_pitfall.md（易错点提取）
        # generated put 用的向量：oral（口语问题向量）/ context（完整问题向量），空回退另一个
        self._put_gen_embedding = put_gen_embedding if put_gen_embedding in ("oral", "context") else "oral"
        self._retriever = retriever
        self._emb_model = emb_model
        self._metrics = MetricsCollector()   # 仅 Timer 记录耗时用（观测指标，非业务状态）

    @staticmethod
    def _caches(ctx: TaskContext):
        """从会话运行时附件取本会话双语义缓存 `(raw_cache, gen_cache)`；未挂载返回 (None, None)。

        与其他任务读写 facts/milestones 同一扇门（ctx.memory = SessionContext）；
        附件由 SessionManager 经 session_runtime_factory 挂到 ctx.runtime
        （键 "raw_semantic_cache" / "generated_semantic_cache"），随会话销毁、不持久化。
        raw 存远程召回原始知识；generated 存「预测问题→预生成答案」。
        """
        sctx = _get_session_ctx(ctx)
        runtime = (getattr(sctx, "runtime", None) or {})
        return runtime.get("raw_semantic_cache"), runtime.get("generated_semantic_cache")

    async def run(self, ctx: TaskContext) -> TaskResult:
        raw_cache, gen_cache = self._caches(ctx)
        if raw_cache is None and gen_cache is None:
            # 未启用/未挂载：整段跳过（连"预测下一轮问题"的 LLM 调用都不发）
            return TaskResult(task_id=self.task_id, actual_tokens=0, level=Level.L0,
                              outputs={"predicted": 0, "recalled": 0, "generated": 0,
                                       "skipped": "no_cache"})
        history_str = format_history(tuple(ctx.history))

        retrieve_ms = 0.0
        generate_ms = 0.0
        recalled_items = []
        generated = 0
        generated_pairs = []
        gen_prompt_len = 0
        gen_raw_len = 0
        pitfall_prompt_len = 0
        pitfall_raw_len = 0
        pitfalls: list = []

        with Timer(self._metrics, "semantic_cache", "total") as total_timer:
            # 1. 预测用户下一轮问题 → 解析 oral/context 双列表
            oral_queries, context_queries, pred_prompt_len, pred_raw_len = \
                await self._predict(ctx, history_str)

            # 2. 双 embedding（异步任务并行跑，检索阶段结束后再 await，减时延）
            oral_task = context_task = None
            if oral_queries and self._emb_model is not None:
                oral_task = asyncio.create_task(self._emb_model.embed(oral_queries))
            if context_queries and self._emb_model is not None:
                context_task = asyncio.create_task(self._emb_model.embed(context_queries))

            # 3. 检索阶段：context_query 远程检索 → raw 知识点入 raw_cache，同时返回 raw_docs 供生成
            raw_docs = []
            if context_queries and self._retriever is not None and (raw_cache is not None or gen_cache is not None):
                with Timer(self._metrics, "semantic_cache", "retrieve") as retrieve_timer:
                    recalled_items, raw_docs = await self._retrieve_and_cache(context_queries, raw_cache)
                retrieve_ms = retrieve_timer.elapsed_ms

            # 4. await 双 embedding（失败置 None，_pick_emb 兜底）
            oral_embs = context_embs = None
            if oral_task is not None:
                try:
                    oral_embs = await oral_task
                except Exception as e:  # noqa: BLE001 - fail-open
                    logger.warning("SemanticCacheTask oral embed failed: %s", e)
            if context_task is not None:
                try:
                    context_embs = await context_task
                except Exception as e:  # noqa: BLE001 - fail-open
                    logger.warning("SemanticCacheTask context embed failed: %s", e)

            # 5. 生成阶段：每问先提易错点、再生成答案 → available 则 put generated
            #    入 gen_cache（不再 cache.retrieve；embedding=oral_query_emb，为空回退 context_query_emb）
            if oral_queries and gen_cache is not None and (oral_embs is not None or context_embs is not None):
                with Timer(self._metrics, "semantic_cache", "generate") as generate_timer:
                    (generated, gen_prompt_len, gen_raw_len,
                     pitfall_prompt_len, pitfall_raw_len, generated_pairs, pitfalls) = \
                        await self._generate_and_cache(
                            oral_queries, oral_embs, context_embs, history_str, gen_cache, raw_docs)
                generate_ms = generate_timer.elapsed_ms

        return TaskResult(
            task_id=self.task_id,
            actual_tokens=max(1, int((pred_prompt_len + gen_prompt_len + pitfall_prompt_len
                                      + pred_raw_len + gen_raw_len + pitfall_raw_len) / 4)),
            level=Level.L0,
            outputs={
                "predicted": len(oral_queries),
                "predicted_questions": oral_queries,
                "recalled": len(recalled_items),
                "recalled_items": recalled_items,
                "generated": generated,
                "generated_pairs": generated_pairs,
                "pitfall_count": len(pitfalls),
                "pitfalls": pitfalls,
                "retrieve_ms": retrieve_ms,
                "generate_ms": generate_ms,
                "total_ms": total_timer.elapsed_ms,
            },
        )

    async def _predict(self, ctx: TaskContext, history_str: str) -> tuple:
        """预测用户下一轮问题 → `(oral_queries, context_queries, pred_prompt_len, pred_raw_len)`。

        默认实现用 `self._pred_prompt`（仅 `{history}` 占位）；子类（PreSemanticCacheTask）
        覆写以换预测 prompt 与输入（带当前输入 + 召回知识）。
        """
        pred_prompt = self._pred_prompt.replace("{history}", history_str)
        pred_raw = ""
        try:
            pred_raw = await self._llm.chat(pred_prompt, task_tag="semantic_cache_pred")
        except Exception as e:  # noqa: BLE001 - fail-open
            logger.warning("SemanticCacheTask predict failed: %s", e)
        oral, context = _parse_pred_queries(pred_raw)
        return oral, context, len(pred_prompt), len(pred_raw)

    async def degrade(self, ctx: TaskContext) -> TaskResult:
        """轻量降级：剔除生成阶段，只做预测（oral/context 解析） + context_query 远程检索 + raw 入 raw_cache。"""
        raw_cache, _gen_cache = self._caches(ctx)
        if raw_cache is None:
            return TaskResult(task_id=self.task_id, actual_tokens=0, level=Level.L1,
                              outputs={"predicted": 0, "recalled": 0,
                                       "skipped": "no_cache"})
        history_str = format_history(tuple(ctx.history))

        recalled_items = []

        with Timer(self._metrics, "semantic_cache", "total") as total_timer:
            with Timer(self._metrics, "semantic_cache", "predict") as pred_timer:
                _oral_queries, context_queries, pred_prompt_len, pred_raw_len = \
                    await self._predict(ctx, history_str)
            predict_ms = pred_timer.elapsed_ms

            if context_queries and self._retriever is not None:
                recalled_items, _ = await self._retrieve_and_cache(context_queries, raw_cache)

        return TaskResult(
            task_id=self.task_id,
            actual_tokens=max(1, int((pred_prompt_len + pred_raw_len) / 4)),
            level=Level.L1,
            outputs={
                "predicted": len(context_queries),
                "predicted_questions": context_queries,
                "recalled": len(recalled_items),
                "recalled_items": recalled_items,
                "predict_ms": predict_ms,
                "total_ms": total_timer.elapsed_ms,
            },
        )

    async def _retrieve_and_cache(self, questions: list, cache) -> tuple:
        """远程检索（预测问题文本）→ 知识点 put 入语义缓存。

        返回 (recalled_items, raw_docs)：
        - recalled_items：入缓存知识点 [{knowledge_id, summary, content}]（供 outputs 统计）
        - raw_docs：与 questions 对齐的、成功入缓存 docs 列表（每条含 summary/content，供生成直接用）
        """
        retrieved = await asyncio.gather(
            *(self._retriever.retrieve(q, top_k=5) for q in questions),
            return_exceptions=True,
        )
        recalled_items = []
        raw_docs = []
        for q_docs in retrieved:
            q_raw = []
            if isinstance(q_docs, Exception):
                raw_docs.append([])
                continue
            for d in (q_docs or []):
                if not isinstance(d, dict):
                    continue
                tv = d.get("text_vector")
                if tv is None:
                    continue
                knowledge_id = d.get("knowledge_id") or d.get("id") or ""
                summary = d.get("summary") or ""
                content = d.get("content") or ""
                if not knowledge_id or not content:
                    continue
                try:
                    emb = np.asarray(tv, dtype=np.float32)
                    if cache is not None:
                        await cache.put(
                            embedding=emb,
                            embedding_type=EMBEDDING_TYPE_TEXT,
                            knowledge_id=knowledge_id,
                            summary=summary,
                            content=content,
                            content_type=CONTENT_TYPE_RAW,
                        )
                    recalled_items.append({
                        "knowledge_id": knowledge_id,
                        "summary": summary,
                        "content": content,
                    })
                    q_raw.append({
                        "knowledge_id": knowledge_id,
                        "summary": summary,
                        "content": content,
                    })
                except Exception as e:  # noqa: BLE001 - 单条知识点失败跳过
                    logger.warning("SemanticCacheTask put raw failed (%s): %s", knowledge_id, e)
            raw_docs.append(q_raw)
        return recalled_items, raw_docs

    async def _generate_and_cache(self, oral_queries: list, oral_embs, context_embs,
                                  history_str: str, gen_cache, raw_docs: list) -> tuple:
        """基于远程召回知识点（raw_docs）并发生成 → available 则 put generated 入 gen_cache。

        不再从 cache 重新检索（raw_docs 由 _retrieve_and_cache 返回，与 queries 对齐）。
        每问内部顺序：先按 knowledge_pitfall.md 提取易错点 → 再按 semantic_cache_gen.md
        生成答案（注入 {pitfalls}），put 时 embedding=oral_query_emb（为空回退 context_query_emb）。
        返回 `(generated, prompt_len, raw_len, pitfall_prompt_len, pitfall_raw_len, generated_pairs,
        pitfalls)`，generated_pairs = [{question, answer}]（answer 为生成答案原文），
        pitfalls = 全部问题提取到的易错点列表（[{id,pitfall,reason,knowledge_ids}]）。
        """
        tasks = [
            self._generate_one(i, oral_queries[i], oral_embs, context_embs, history_str,
                               gen_cache, raw_docs[i] if i < len(raw_docs) else [])
            for i in range(len(oral_queries))
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        generated = 0
        prompt_len = 0
        raw_len = 0
        pitfall_prompt_len = 0
        pitfall_raw_len = 0
        generated_pairs = []
        pitfalls: list = []
        for r in results:
            if isinstance(r, Exception):
                logger.warning("SemanticCacheTask generate failed: %s", r)
                continue
            if r is None:
                continue
            ok, plen, rlen, pplen, prlen, pair, pfs = r
            generated += ok
            prompt_len += plen
            raw_len += rlen
            pitfall_prompt_len += pplen
            pitfall_raw_len += prlen
            pitfalls.extend(pfs)
            if pair:
                generated_pairs.append(pair)
        return (generated, prompt_len, raw_len, pitfall_prompt_len, pitfall_raw_len,
                generated_pairs, pitfalls)

    async def _generate_one(self, i: int, query: str, oral_embs, context_embs,
                            history_str: str, gen_cache, docs: list):
        """单个预测问题的易错点提取 + 答案生成 + put generated 入 gen_cache。返回
        `(ok, prompt_len, raw_len, pitfall_prompt_len, pitfall_raw_len, pair, pitfalls)`，
        `pitfalls` 为该问题提取到的易错点列表（[{id,pitfall,reason,knowledge_ids}]），
        或 None（跳过）。"""
        if not docs:
            return None   # 无远程召回知识 → 跳过该问题生成

        # 1. 易错点提取（参考 knowledge_pitfall.md；fail-open → 空列表）
        pitfalls: list = []
        pitfall_prompt_len = 0
        pitfall_raw_len = 0
        if self._pitfall_prompt:
            pf_prompt = (
                self._pitfall_prompt
                .replace("{current_retrieved_knowledge}", json.dumps(docs, ensure_ascii=False))
                .replace("{history_dialog}", history_str)
                .replace("{user_input}", query)
            )
            pitfall_prompt_len = len(pf_prompt)
            try:
                pf_raw = await self._llm.chat(pf_prompt, task_tag="semantic_cache_pitfall")
                pitfall_raw_len = len(pf_raw)
                pitfalls = [p for p in _extract_json_list(pf_raw) if isinstance(p, dict)]
            except Exception as e:  # noqa: BLE001 - fail-open：提取失败用空易错点继续生成
                logger.warning("SemanticCacheTask pitfall extract failed (%s): %s", query, e)

        # 2. 答案生成（参考 semantic_cache_gen.md；注入 {pitfalls}）
        gen_prompt = (
            self._gen_prompt
            .replace("{history}", history_str)
            .replace("{docs}", _format_docs(docs))
            .replace("{pitfalls}",
                     json.dumps(pitfalls, ensure_ascii=False) if pitfalls else "（なし）")
            .replace("{query}", query)
        )
        try:
            gen_raw = await self._llm.chat(gen_prompt, task_tag="semantic_cache_gen")
        except Exception as e:  # noqa: BLE001 - fail-open
            logger.warning("SemanticCacheTask generate failed (%s): %s", query, e)
            return None
        data = _extract_json(gen_raw)
        response = (data.get("response") or "").strip() if isinstance(data, dict) else ""
        # 适用条件（semantic_cache_gen_v1.md 起输出）：随答案一并落缓存，供 Talker 命中时
        # 做可用性过滤；旧版 prompt 无该字段 → 空串（= 无限制）。
        condition = (data.get("condition") or "").strip() if isinstance(data, dict) else ""
        if not (isinstance(data, dict) and data.get("available") and response):
            return 0, len(gen_prompt), len(gen_raw), pitfall_prompt_len, pitfall_raw_len, None, pitfalls

        # 3. put generated：embedding 由 put_gen_embedding 决定（oral/context，空回退另一个）
        emb = _pick_emb(oral_embs, context_embs, i, self._put_gen_embedding)
        if emb is None:
            logger.warning("SemanticCacheTask generated skip (%s): oral/context embedding 均不可用", query)
            return 0, len(gen_prompt), len(gen_raw), pitfall_prompt_len, pitfall_raw_len, None, pitfalls
        await gen_cache.put(
            embedding=emb,
            embedding_type=EMBEDDING_TYPE_PREDICT,
            knowledge_id=str(uuid.uuid4()),
            summary=query,
            content=join_answer_condition(response, condition),   # 答案 + 适用条件
            content_type=CONTENT_TYPE_GENERATED,
        )
        return 1, len(gen_prompt), len(gen_raw), pitfall_prompt_len, pitfall_raw_len, \
            {"question": query, "answer": response}, pitfalls


@on(EventType.USER_INPUT)
@priority(base=3, cost_class=CostClass.MED)
class PreSemanticCacheTask(SemanticCacheTask):
    """预取（用户输入即触发）：预测 prompt 带当前输入 + 召回知识（semantic_cache_pred_v1.md）。

    与 `SemanticCacheTask` 的唯一差异是**触发时机**（`USER_INPUT` vs `TALKER_RESPONSE_DONE`）
    与**预测 prompt 及输入**：用当轮之前的历史 + 当前轮用户输入 + 对当前输入现场检索的召回知识
    预测下一轮问题。其余预取管线（双 embedding、context_query 远程召回 raw 入 raw_cache、
    生成 generated 入 gen_cache、query/embedding 同源）**完全继承**。

    当前输入取自 USER_INPUT 事件的 `payload["text"]`（框架 `agent.py` 已带），
    空则回退 `ctx.memory.current_turn.user_message.content`。
    """

    task_prefix = "pre_semantic_cache"

    async def _predict(self, ctx: TaskContext, history_str: str) -> tuple:
        """v1 预测：`{history}`（当轮之前）+ `{current_user_input}` + `{retrieved_knowledge}`。"""
        query = (ctx.event_payload or {}).get("text", "")
        if not query:
            sctx = _get_session_ctx(ctx)
            cur = sctx.current_turn
            if cur is not None and cur.user_message is not None:
                query = (cur.user_message.content or "").strip()
        if not query:
            return [], [], 0, 0

        # 现场检索当前输入的召回知识（对齐 pre-fetch/predict.py 的 prompt2 用法）
        knowledge = "[]"
        if self._retriever is not None:
            try:
                docs = list(await self._retriever.retrieve(query, top_k=5) or [])
                knowledge = _format_docs(docs)
            except Exception as e:  # noqa: BLE001 - fail-open
                logger.warning("PreSemanticCacheTask retrieve failed: %s", e)

        pred_prompt = (self._pred_prompt
                       .replace("{history}", history_str)
                       .replace("{current_user_input}", query)
                       .replace("{retrieved_knowledge}", knowledge))
        pred_raw = ""
        try:
            pred_raw = await self._llm.chat(pred_prompt, task_tag="pre_semantic_cache_pred")
        except Exception as e:  # noqa: BLE001 - fail-open
            logger.warning("PreSemanticCacheTask predict failed: %s", e)
        oral, context = _parse_pred_queries(pred_raw)
        return oral, context, len(pred_prompt), len(pred_raw)


class TsbReasoner(Reasoner):
    """任务工厂：从配置 + llm 组装全局共享的无状态任务（build_tasks 只调一次）。

    每个任务**自持 llm**（构造注入，run 只读）；config 提供 prompt 等业务配置。
    任务集（模块拆分，全部 LLM 操作驱动）：
    - `ContextSummaryTask`（A3）：gist / intent / triggers —— 当轮快信号
    - `MilestoneTask`（A2）：milestones / covered_topics（话题台账）
    - （信息表 facts——已确认 + 待确认——由前台 FactsUpdater 维护，不在本工厂）

    插拔：`config.reasoner.enabled_tasks` 列出要启用的任务名（缺省=全部启用）。
    禁用某任务只是少写对应状态键（调度器 fail-open，不报错），副作用见 `build_tasks`。
    """

    def __init__(self, config: Optional[dict] = None, llm: Any = None,
                 retriever: Any = None) -> None:
        self._config = config or {}
        self._llm = llm
        self._retriever = retriever      # 可选：C 组补召回直接再检索用
        self.tasks: list[ReasonerTask] = []

    def build_tasks(self) -> list[ReasonerTask]:
        rc = self._config.get("reasoner", {})
        # prompt 默认值（与既有配置兼容；config 未显式给时用默认路径）
        prompts = {
            "context_summary": rc.get("summary_prompt_file",
                                      "examples/tsb_conv/prompts/reasoner/context_summary.md"),
            "milestones": rc.get("milestone_state_prompt_file",
                                 "examples/tsb_conv/prompts/reasoner/milestone_state.md"),
            "reflection": rc.get("reflection_prompt_file",
                                 "examples/tsb_conv/prompts/reasoner/reflection.md"),
            "infer": rc.get("infer_prompt_file",
                            "examples/tsb_conv/prompts/reasoner/infer.md"),
            "next_step": rc.get("next_step_prompt_file",
                                "examples/tsb_conv/prompts/reasoner/next_step.md"),
            "retrieve_hint": rc.get("retrieve_hint_prompt_file",
                                    "examples/tsb_conv/prompts/reasoner/retrieve_hint.md"),
            "knowledge_pitfall": rc.get("knowledge_pitfall_prompt_file",
                                        "examples/tsb_conv/prompts/reasoner/knowledge_pitfall.md"),
            "semantic_cache": rc.get("semantic_cache_file",
                                     ["examples/tsb_conv/prompts/reasoner/semantic_cache_pred.md",
                                      "examples/tsb_conv/prompts/reasoner/semantic_cache_gen.md"]),
            "pre_semantic_cache": rc.get("pre_semantic_cache_file",
                                         ["examples/tsb_conv/prompts/reasoner/semantic_cache_pred_v1.md",
                                          "examples/tsb_conv/prompts/reasoner/semantic_cache_gen.md"]),
            # ── v3 高阶能力（只供弹不接线，见 docs/Reasoner高阶能力落地方案v3.md §1.5）──
            "theme_trajectory": rc.get("theme_trajectory_prompt_file",
                                       "examples/tsb_conv/prompts/reasoner/theme_trajectory.md"),
            "session_state_card": rc.get("session_state_card_prompt_file",
                                         "examples/tsb_conv/prompts/reasoner/session_state_card.md"),
            "query_understanding": rc.get("query_understanding_prompt_file",
                                          "examples/tsb_conv/prompts/reasoner/query_understanding.md"),
            "consistency_ledger": rc.get("stance_ledger_prompt_file",
                                         "examples/tsb_conv/prompts/reasoner/stance_ledger.md"),
            "decomposition_plan": rc.get("decomposition_plan_file",
                                         ["examples/tsb_conv/prompts/reasoner/decomposition_plan.md",
                                          "examples/tsb_conv/prompts/reasoner/decomposition_aggregate.md"]),
            "gap_telemetry": None,   # M10-A 数据面：无 LLM 无 prompt
        }
        retrieve_mode = rc.get("retrieve_mode", "recovered")   # "recovered" / "hints"

        # 语义缓存配置：可用列表 + session 子配置（session 缓存任务仅在 session_semantic_cache
        # 可用时装配；global 缓存由 talker 侧 build_global_cache 单独构建）
        semantic_cfg = self._config.get("semantic_cache", {}) or {}
        available = semantic_cfg.get("available_semantic_cache", [])
        session_cfg = semantic_cfg.get("session_semantic_cache", {}) or {}

        # 任务名 → 工厂（按 enabled_tasks 过滤；缺省全部启用，向后兼容）
        # 注意：用 key 存在性判断（空列表=全部关闭；未配置=全部启用）
        if "enabled_tasks" in rc:
            names = list(rc["enabled_tasks"])
        else:
            names = list(prompts)
        self.tasks = []
        for name in names:
            if name not in prompts:
                logger.warning("TsbReasoner: 未知任务 %r，忽略（可选: %s）",
                               name, ", ".join(k for k in prompts if k != "gap_telemetry"))
                continue
            if name == "gap_telemetry":
                # M10-A 轮级遥测数据面：零 LLM；路径为空 = 关
                out_file = rc.get("gap_telemetry_file",
                                  "examples/tsb_conv/datas/turn_telemetry.jsonl")
                self.tasks.append(GapTelemetryTask(output_file=out_file or ""))
                continue
            prompt_file = prompts[name]
            if name == "retrieve_hint":
                # C 组：补召回（KC_INCOMPLETE 事件驱动；recovered 模式注入 retriever 可再检索）
                task = RetrieveHintTask(llm=self._llm, prompt_file=prompt_file,
                                        retriever=self._retriever, mode=retrieve_mode)
            elif name in ("semantic_cache", "pre_semantic_cache"):
                # 语义缓存预取（回复后 / 用户输入即两种时机）：现场建 FAQ retriever + emb_model +
                # 易错点 prompt（仅供本任务，不复用主 retriever；易错点 extraction 并入本任务的生成阶段）
                if "session_semantic_cache" not in available:
                    logger.warning("TsbReasoner: %s 已启用但 session_semantic_cache 不在 "
                                   "available_semantic_cache，跳过", name)
                    continue
                pred, gen = prompt_file
                faq_retriever = FaqKgServiceRetriever(
                    **(session_cfg.get("remote_retriever") or {}))
                emb_model = create_embedding(self._config.get("embedding", {}))
                # 易错点提取开关：session_semantic_cache.extract_pitfall（默认开）；关 → 不传 pitfall_prompt
                extract_pitfall = session_cfg.get("extract_pitfall", True)
                pitfall_prompt = ""
                if extract_pitfall:
                    pitfall_prompt = _load_prompt(session_cfg.get(
                        "knowledge_pitfall_cache_prompt_file",
                        "examples/tsb_conv/prompts/reasoner/knowledge_pitfall_cache.md"))
                # generated put 用的向量：oral / context（默认 oral，空回退另一个）
                put_gen_embedding = session_cfg.get("put_gen_embedding", "oral")
                task_cls = (PreSemanticCacheTask if name == "pre_semantic_cache"
                            else SemanticCacheTask)
                task = task_cls(llm=self._llm, prompt_files=[pred, gen],
                                retriever=faq_retriever, emb_model=emb_model,
                                pitfall_prompt=pitfall_prompt,
                                put_gen_embedding=put_gen_embedding)
            elif name == "query_understanding":
                # M4（v3 §3 M4）：独立组件 + 灰度自跑（USER_INPUT 即触发，
                # 并行产出不被任何前台步骤 await——前台净增=0 红线）
                task = QueryUnderstandingTask(llm=self._llm, prompt_file=prompt_file)
            elif name == "consistency_ledger":
                # M7 记录侧（v3 §3 M7）：口径台账 + escalate 纯规则信号
                # （审视侧组件 ConsistencyReviewer 独立交付，不在任务工厂——P0 不接线）
                task = StanceLedgerTask(llm=self._llm, prompt_file=prompt_file)
            elif name == "decomposition_plan":
                # M5（v3 §3 M5）：短路版后台任务（ReWOO 三段，从容消费 M4 快照）
                plan_file, agg_file = prompt_file
                task = DecompositionPlanTask(
                    llm=self._llm, plan_prompt_file=plan_file,
                    aggregate_prompt_file=agg_file, retriever=self._retriever)
            elif name == "session_state_card":
                # M2（v3 §3 M2）：规则段 + LLM 段；轮距可配、澄清预算单一来源
                task = SessionStateCardTask(
                    llm=self._llm, prompt_file=prompt_file,
                    interval=int(rc.get("session_state_card_interval", 2)),
                    clarify_budget=int(rc.get("session_state_card_clarify_budget",
                                              CLARIFY_BUDGET)))
            else:
                task_cls = {
                    "context_summary": ContextSummaryTask,
                    "milestones": MilestoneTask,
                    "reflection": ReflectionTask,
                    "infer": InferTask,
                    "next_step": NextStepTask,
                    "knowledge_pitfall": KnowledgePitfallTask,
                    "theme_trajectory": ThemeTrajectoryTask,
                }[name]
                task = task_cls(llm=self._llm, prompt_file=prompt_file)
            self.tasks.append(task)
        return self.tasks