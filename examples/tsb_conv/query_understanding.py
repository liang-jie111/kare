"""M4 query 深度语义解构（六层理解）——问题侧公共原料（v3 方案 §3 M4）。

职能边界：
- **In**：对用户当轮话语做六层深层语义理解（语用/命题/结构/条件/不确定性/检索
  适配），产出推理层一切下游的公共原料。
- **Out**：不执行检索（只产检索适配**建议**）；不做事实抽取维护（facts 是答案侧
  职责）；不做意图体系分类；P0 不接线 talker（只供弹：独立组件 + 灰度自跑，
  不被任何前台步骤 await——正式接线随 talker 改造，见 v3 §1.5）。

与 facts 的边界（消费关系，不是一回事）：facts 管"用户告知的信息"（答案侧，
跨轮积累）；M4 管"用户问的问题"（问题侧，每轮覆盖）。

弹药：`persistent["query_understanding"]`（带 at_turn，每实质轮覆盖）：

    {
      "at_turn": 3,
      "utterance_type": "question|info_provide|confirm_continue|greeting|complaint|other",
      "self_contained_query": "指代消解后的独立完整问句（非问询类为空串）",
      "demands": [{"text": "...", "concept": {"center": "...", "modifiers": []},
                   "answer_shape": "value|procedure|eligibility|comparison|other"}],
      "constraints": [{"type": "hard|soft", "statement": "...",
                       "status": "satisfied|violated|unknown", "fact_key": "..."}],
      "ambiguity": null | {"kind": "anaphora|vague|conflict", "note": "..."},
      "retrieval_hints": {"primary": "...", "expansions": ["...", "..."]}
    }

六层 → 字段（每层对应现状链路的一个真实失败模式，见 v3 §3 M4 表）：
  ① 语用层 utterance_type——寒暄/确认轮也无差别走 RAG 的失败模式
  ② 命题层 self_contained_query——多轮指代省略原话检索必 miss
  ③ 结构层 demands[]——复合问一次检索只对一个问法
  ④ 条件层 constraints[]——资格类缺前提是自由文本无法程序核对
  ⑤ 不确定性层 ambiguity——"ambiguous"一个词不 actionable
  ⑥ 检索适配层 retrieval_hints——口语↔文档语体鸿沟

消费决策（v3 §1.5-4）：**急迫自算/读快照**——M4 是当轮急迫任务，不等任何 Mn
当轮产物；读 facts **快照**（当轮 facts 更新未完成就读上一轮值），LLM 返回后
由程序后检对**最新** facts 校准约束 status（LLM 只提议不裁决，不等待）。

fail-open：LLM 异常 / 解析失败 / 结构非法 → 不写弹药（旧值靠 at_turn 自证过期，
消费方按缺失回退）。
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from kare.core.event import EventType
from kare.scheduler.models import CostClass, Level
from kare.scheduler.priority import priority
from kare.scheduler.task import ReasonerTask, TaskContext, TaskResult
from kare.scheduler.trigger import on

from examples.tsb_conv.utils import (
    contains_with_num_boundary,
    extract_json,
    format_history,
    load_prompt,
    state_json,
)

logger = logging.getLogger(__name__)

# 弹药键（persistent）
UNDERSTANDING_KEY = "query_understanding"

# 闭集枚举
UTTERANCE_TYPES = frozenset(
    {"question", "info_provide", "confirm_continue", "greeting", "complaint", "other"})
ANSWER_SHAPES = frozenset({"value", "procedure", "eligibility", "comparison", "other"})
CONSTRAINT_TYPES = frozenset({"hard", "soft"})
CONSTRAINT_STATUS = frozenset({"satisfied", "violated", "unknown"})
AMBIGUITY_KINDS = frozenset({"anaphora", "vague", "conflict"})

# 灰度自跑的检索/检索适配上限（v3：expansions ≤2 条）
MAX_EXPANSIONS = 2


def _s(v: Any) -> str:
    """安全转 str（None → ""，其余 strip）。"""
    return (str(v).strip() if v is not None else "")


def qu_topic(qu: Optional[dict]) -> str:
    """从 M4 弹药取"当前问题主题"（M7 台账等消费方的三级回退第一级）。

    取第一个诉求的 concept.center（知识库语体业务名），缺失回退
    self_contained_query。非 dict / 空结构返回 ""。
    """
    if not isinstance(qu, dict):
        return ""
    for d in qu.get("demands") or []:
        if not isinstance(d, dict):
            continue
        center = _s((d.get("concept") or {}).get("center"))
        if center:
            return center
    return _s(qu.get("self_contained_query"))


def calibrate_constraints(constraints: list, facts: list) -> list:
    """约束 status 程序后检（对最新 facts 校准；LLM 只提议不裁决）。

    规则（保守侧，v3 §3 M4）：
    - fact_key 对应**已确认**事实且事实值出现在陈述中 → satisfied（事实 wins）；
      值匹配带数字边界（F8："5" 不再命中 "155歳" 的一部分——纯文字巧合非数值相等）；
    - 自报 satisfied 但事实值对不上陈述 → 降 unknown（不程序断言 violated）；
    - 自报 violated 且事实值不在陈述中（事实与陈述前提不符）→ 维持 violated
      （用户明确给出了相反信息）；无对应事实 → 维持 LLM 提议；
    - status 不在闭集 → unknown。
    """
    confirmed = {f.get("key"): f for f in facts or []
                 if isinstance(f, dict) and f.get("status") != "unconfirmed"
                 and f.get("key")}
    out = []
    for c in constraints or []:
        if not isinstance(c, dict):
            continue
        statement = _s(c.get("statement"))
        if not statement:
            continue  # 无陈述的约束条目无核对意义，丢弃
        status = c.get("status")
        if status not in CONSTRAINT_STATUS:
            status = "unknown"
        ctype = c.get("type")
        if ctype not in CONSTRAINT_TYPES:
            ctype = "hard"
        fact = confirmed.get(_s(c.get("fact_key")))
        if fact is not None and _s(fact.get("value")):
            value = _s(fact.get("value"))
            if contains_with_num_boundary(value, statement):
                status = "satisfied"       # 已确认事实值出现在陈述中（带边界）
            elif status == "satisfied":
                status = "unknown"         # 自报满足但与事实矛盾 → 保守降级
            # violated 且事实值不在陈述中：维持 violated（用户给出相反信息）
        out.append({
            "type": ctype,
            "statement": statement[:120],
            "status": status,
            "fact_key": _s(c.get("fact_key")),
        })
    return out


def coerce_understanding(data: Any) -> Optional[dict]:
    """把 LLM 六层 JSON 规整为标准 schema（缺字段补默认、非法值兜底）。

    结构性非法（非 dict / 问询类既无 demands 也无 self_contained_query）→ None
    （整份作废，fail-open）。
    """
    if not isinstance(data, dict):
        return None
    utterance_type = _s(data.get("utterance_type"))
    if utterance_type not in UTTERANCE_TYPES:
        utterance_type = "other"
    scq = _s(data.get("self_contained_query"))
    if utterance_type != "question":
        scq = ""   # 非问询类：独立问句为空串

    demands = []
    for d in data.get("demands") or []:
        if not isinstance(d, dict):
            continue
        text = _s(d.get("text"))
        if not text:
            continue
        concept = d.get("concept") if isinstance(d.get("concept"), dict) else {}
        modifiers = [str(m) for m in (concept.get("modifiers") or []) if _s(m)][:4]
        shape = _s(d.get("answer_shape"))
        if shape not in ANSWER_SHAPES:
            shape = "other"
        demands.append({
            "text": text[:200],
            "concept": {"center": _s(concept.get("center")) or text[:40], "modifiers": modifiers},
            "answer_shape": shape,
        })
    if not demands and utterance_type == "question" and scq:
        # demands 缺失回退：单诉求 = 独立问句本身
        demands = [{"text": scq[:200],
                    "concept": {"center": scq[:40], "modifiers": []},
                    "answer_shape": "other"}]
    if utterance_type == "question" and not demands and not scq:
        return None   # 问询类既无诉求也无问句 → 结构性作废

    ambiguity = data.get("ambiguity")
    if isinstance(ambiguity, dict):
        kind = _s(ambiguity.get("kind"))
        note = _s(ambiguity.get("note"))
        if kind in AMBIGUITY_KINDS and note:
            ambiguity = {"kind": kind, "note": note[:200]}
        else:
            ambiguity = None   # 结构不合法 → 不虚构不确定性（保守）

    hints = data.get("retrieval_hints") if isinstance(data.get("retrieval_hints"), dict) else {}
    expansions = [_s(e) for e in (hints.get("expansions") or []) if _s(e)][:MAX_EXPANSIONS]
    primary = _s(hints.get("primary")) or scq

    out = {
        "utterance_type": utterance_type,
        "self_contained_query": scq[:300],
        "demands": demands[:5],   # 切分保守侧（宁少勿多），上限 5
        "constraints": calibrate_constraints(data.get("constraints") or [], []),
        "ambiguity": ambiguity,
        "retrieval_hints": {"primary": primary[:300], "expansions": [e[:200] for e in expansions]},
    }
    return out


class QueryUnderstanding:
    """M4 能力组件（独立于调度器，可被任何宿主调用）。

    `understand(sctx, query)` → 六层 dict（不含 at_turn，由调用方盖戳）；
    失败返回 None（fail-open，不抛出）。
    约束 status 在 LLM 返回后对**最新** facts 做程序后检校准（§1.5-4 不等待）。
    """

    def __init__(self, llm: Any, prompt_file: str):
        self._llm = llm
        self._prompt = load_prompt(prompt_file)

    async def understand(self, sctx, query: str, *, history: tuple = ()) -> tuple:
        """对当轮 query 做六层理解。history 缺省取 sctx.history（不含当轮，指代消解用）。

        返回 (理解结果 dict 或 None（fail-open）, token 粗估)——记账口径与
        M1/M2 对齐：prompt + 模型回答的字符数 // 4（F9-1）。
        """
        if not history:
            history = tuple(getattr(sctx, "history", ()) or ())
        facts = sctx.read("facts", []) or []   # 快照：当轮更新未完成则读到上一轮值
        prompt = (
            self._prompt
            .replace("{user_input}", query or "")
            .replace("{history_dialog}", format_history(history) or "（なし）")
            .replace("{current_facts}", state_json(facts, "facts"))
        )
        raw = ""
        try:
            raw = await self._llm.chat(prompt, task_tag="query_understanding")
        except Exception as e:  # noqa: BLE001 - fail-open
            logger.warning("QueryUnderstanding failed: %s", e)
            return None, max(1, len(prompt) // 4)
        out = coerce_understanding(extract_json(raw))
        if out is None:
            return None, max(1, (len(prompt) + len(raw)) // 4)
        # 程序后检：LLM 调用期间 facts 可能已更新，对最新值校准（不等待）
        out["constraints"] = calibrate_constraints(
            out.get("constraints") or [], sctx.read("facts", []) or [])
        return out, max(1, (len(prompt) + len(raw)) // 4)


@on(EventType.USER_INPUT)
@priority(base=3, cost_class=CostClass.MED)
class QueryUnderstandingTask(ReasonerTask):
    """M4 灰度自跑宿主（P0）：用户 query 到达即触发（USER_INPUT 事件），并行产出。

    - 不接在任何模块之后，无 Mn 前置依赖（v3 §3 M4 触发时机）；
    - **不被任何前台步骤 await**（talker 关键路径零新增等待，§4.3 红线）——
      本任务只是把组件产出写入 persistent，供未来 talker 接线与离线评测取用；
    - 当轮有效：at_turn 盖戳，下轮整份覆盖；失败不写（旧值靠 at_turn 自证过期）；
    - 实质轮过滤：Guard 短路轮（寒暄/结束/抱怨）本任务无法预判（Guard 并行判定），
      会多花一次调用——P0 灰度可接受，接线时由 talker 侧按实质轮触发。
    """

    task_prefix = "query_understanding"

    def __init__(self, llm: Any, prompt_file: str):
        super().__init__()
        self._llm = llm
        self._qu = QueryUnderstanding(llm, prompt_file)

    async def run(self, ctx: TaskContext) -> TaskResult:
        sctx = ctx.memory
        turn = sctx.turn_index
        query = _s((ctx.event_payload or {}).get("text"))
        if not query:
            cur = sctx.current_turn
            if cur is not None and cur.user_message is not None:
                query = _s(cur.user_message.content)
        if not query:
            return TaskResult(task_id=self.task_id, actual_tokens=0, level=Level.L0,
                              outputs={"parse_ok": False, "skipped": "empty_query"})

        try:
            data, tokens = await self._qu.understand(sctx, query)
        except Exception as e:  # noqa: BLE001 - fail-open
            logger.warning("QueryUnderstandingTask failed (turn=%s): %s", turn, e)
            return TaskResult(task_id=self.task_id, actual_tokens=0, level=Level.L0,
                              outputs={"parse_ok": False})
        if data is None:
            return TaskResult(task_id=self.task_id, actual_tokens=tokens,
                              level=Level.L0, outputs={"parse_ok": False})

        data["at_turn"] = turn
        sctx.write(UNDERSTANDING_KEY, data)
        return TaskResult(
            task_id=self.task_id,
            actual_tokens=tokens,   # F9-1：prompt+回答口径（原仅 len(query)//4+200 漏算大头）
            level=Level.L0,
            outputs={"parse_ok": True, "utterance_type": data["utterance_type"],
                     "demands": len(data["demands"])},
        )