"""M7 口径审视（v3 §3 M7）：记录侧台账任务 + 审视侧三 Case 裁决组件（供弹不接线）。

两个工作面，一台账，一次裁决：

**(a) 记录侧 `StanceLedgerTask`**（后台任务，每轮 `TALKER_RESPONSE_DONE`）：
- 输入：刚完成轮的应答文本、`last_retrieved_docs`（引证）、主题（来源链：
  当轮 M4 快照 > M1 当前段 > primary_intent，**读到哪个用哪个，不等待**——
  三级回退天然容错）；
- 锚点抽取三级：**程序正则先行**（数字+单位/期限模式，零成本可复现）→
  **引证信息**（响应无锚点时从本轮引用知识抽取）→ **LLM 兜底**（仅前两级
  一无所获时一次调用，产 key_values + scope）；
- 输出台账：`persistent["stance_ledger"] = [{turn, topic, segment_id,
  knowledge_ids, key_values, scope, status}]`（status: active/superseded——
  闭环载体，回写随接线；segment_id = M1 段 id 匹配锚（F11-1，跨轮稳定、
  免字面漂移），topic 为来源链展示文本）；
- 同事件另产 `persistent["escalate_signal"]`（**纯规则**：连续 ≥2 轮应答不佳，
  M8 不独立成模块的落点）。

**(b) 审视侧 `ConsistencyReviewer`**（可调用能力组件，P0 不接线 talker 生成链路）：
- 时序规格：审视发生在**回答出口前**（判分通过后、生成前）；实际调用点由
  talker 改造（反思链路）决定；
- **轻档**（每轮，零 LLM，纯程序）：本轮将引用的知识 id / 关键数值 vs 台账
  锚点 → 数值级冲突候选（同单位不同数值 / 同引证不同数值）。**候选判据必须是
  数值级冲突，相关性（同主题/同引证）只作排序加权，不得独立触发**；
- **重档**（疑似冲突才触发，一次 LLM，限时）：三 Case 根源判定——
  A 两个不同的问题（伪冲突，正常答）/ B 前几轮口径错（本轮按正确口径答、
  自然带出更正）/ C 本轮口径错（不放行错误口径，按前轮口径答或走澄清核实）；
- 输出（能力弹药）：`review(sctx, query, docs) → {case, topic, current_value,
  prev_value, correct_value, directive, explanation, candidate_turns}`；
- **fail-open**：超时 / 解析失败按无冲突放行（返回 None）。

消费决策（v3 §1.5-4）：记录侧**从容消费**（后台，三级回退读快照）；审视侧被
调用时是**当轮急迫**（生成前）——对 M4 约束表"读到就用、未就绪跳过该比对源"，
**绝不等待**（docs 与台账才是主比对源，M4 约束只是增量源）。
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, Optional

from kare.core.event import EventType
from kare.scheduler.models import CostClass, Level
from kare.scheduler.priority import priority
from kare.scheduler.task import ReasonerTask, TaskContext, TaskResult
from kare.scheduler.trigger import on

from examples.tsb_conv.query_understanding import qu_topic
from examples.tsb_conv.utils import extract_json, load_prompt

logger = logging.getLogger(__name__)

# 弹药键（persistent）
LEDGER_KEY = "stance_ledger"
ESCALATE_KEY = "escalate_signal"

# 台账保留上限（防膨胀；闭环回写只针对 active 条目）
MAX_LEDGER_ENTRIES = 50
# 单轮锚点/引证上限
MAX_ANCHORS = 6
MAX_KNOWLEDGE_IDS = 8
# escalate 阈值：连续 ≥N 轮应答不佳
ESCALATE_STREAK = 2
# 重档（三 Case LLM）限时（秒）
REVIEW_TIMEOUT_S = 2.0

# 数字+单位/期限模式（日语银行业务语料）：
# 金额（円/万円/千円/ドル）、比率（％/%）、年龄（歳）、时刻与时长（時/時間/分/秒）、
# 期限（日/営業日/週間/ヶ月/年）、次数件数（回/件/通/枚/人/口）
# 注意： alternation 长者在前（時間 先于 時），防短语被短单元截胡。
_NUM_UNIT_RE = re.compile(
    r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*"
    r"(円|万円|千円|万ドル|ドル|％|%|歳|営業日|平日|週間|週|ヶ月|か月|カ月|日|月|年|回|件|通|枚|人|口|時間|時|分|秒)"
)
# 上下文片段半径（字符）
_CONTEXT_RADIUS = 24


def extract_numeric_anchors(text: str, max_items: int = MAX_ANCHORS) -> list:
    """程序正则抽取数值锚点：[{value, unit, context}]（tier 1/2 共用）。

    value 为去千分位后的原值字符串（保留原文写法）；context 为锚点前后
    ±_CONTEXT_RADIUS 字符的片段（口径适用范围的判定证据）。
    """
    text = text or ""
    out = []
    seen = set()
    for m in _NUM_UNIT_RE.finditer(text):
        value = m.group(1).replace(",", "")
        unit = m.group(2)
        start = max(0, m.start() - _CONTEXT_RADIUS)
        end = min(len(text), m.end() + _CONTEXT_RADIUS)
        context = text[start:end].replace("\n", " ").strip()
        key = (value, unit)
        if key in seen:
            continue
        seen.add(key)
        out.append({"value": value, "unit": unit, "context": context[:80]})
        if len(out) >= max_items:
            break
    return out


def _norm_num(v: Any) -> Optional[float]:
    """值 → float（去千分位）；非数值返回 None。"""
    try:
        return float(str(v).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


# 单位归一表（F4-2）：同一量纲的不同写法换算到族基础单位后再比。
# 円系（基础=円）：800万円 与 8,000,000円 是同一个数的两种写法——
# 归一前被"单位字符串不等"挡住（真冲突漏检），归一后可对账。
_UNIT_NORM = {
    # 円系
    "円": ("円", 1.0),
    "千円": ("円", 1_000.0),
    "万円": ("円", 10_000.0),
    # ドル系（基础=ドル；与円系不同族、不可互比）
    "ドル": ("ドル", 1.0),
    "万ドル": ("ドル", 10_000.0),
    # 比率系（全角/半角同义）
    "％": ("pct", 1.0),
    "%": ("pct", 1.0),
}


def _value_conflict(a: dict, b: dict) -> bool:
    """数值级冲突判定：同单位 ∧ 不同值（数值按数值比，其余按字符串比）。

    - 单位先过归一表（F4-2）：同族不同写法（万円 vs 円 / ％ vs %）换算到
      基础单位后比数值，同量异写不再漏检；不同族（円 vs ドル）不可比；
    - 无单位的条目不参与（保守——避免自由文本两两比对误报）。
    """
    ua, ub = (a.get("unit") or ""), (b.get("unit") or "")
    if not ua or not ub:
        return False
    na_info, nb_info = _UNIT_NORM.get(ua), _UNIT_NORM.get(ub)
    if na_info is not None and nb_info is not None and na_info[0] == nb_info[0]:
        na, nb = _norm_num(a.get("value")), _norm_num(b.get("value"))
        if na is None or nb is None:
            return False   # 族内但值非数值 → 保守不比
        return abs(na * na_info[1] - nb * nb_info[1]) > 1e-9
    if ua != ub:
        return False
    va, vb = a.get("value"), b.get("value")
    na, nb = _norm_num(va), _norm_num(vb)
    if na is not None and nb is not None:
        return na != nb
    sa, sb = str(va or "").strip(), str(vb or "").strip()
    return bool(sa) and bool(sb) and sa != sb


def current_topic(sctx, turn: int) -> str:
    """主题展示文本（来源链，读快照不等待）：当轮 M4 > M1 当前段 > primary_intent。"""
    qu = sctx.read("query_understanding") or {}
    if isinstance(qu, dict) and qu.get("at_turn") == turn:
        t = qu_topic(qu)
        if t:
            return t[:40]
    segments = sctx.read("theme_segments") or []
    if segments:
        t = str((segments[-1] or {}).get("theme") or "").strip()
        if t:
            return t[:40]
    t = str(getattr(sctx, "primary_intent", "") or "").strip()
    if t:
        return t[:40]
    summary = sctx.read("last_summary") or {}
    t = str((summary or {}).get("primary_intent") or "").strip()
    return t[:40]


def topic_anchor(sctx) -> str:
    """主题匹配锚（F11-1）：M1 当前段 id——跨轮稳定、免字面漂移。

    来源链混排（M4 center / M1 theme / primary_intent 的措辞体系互不相同）
    使跨轮 topic 字面全等基本无望；段 id 是唯一稳定锚（F1 修正案的 canonical
    化进一步保证段 theme 字面一致，可作展示/兜底）。无段表返回空串
    （调用方回退 topic 字面匹配，fail-open）。
    """
    segments = sctx.read("theme_segments") or []
    if segments:
        sid = str((segments[-1] or {}).get("id") or "").strip()
        if sid:
            return sid
    return ""


@on(EventType.TALKER_RESPONSE_DONE)
@priority(base=2, cost_class=CostClass.LOW)
class StanceLedgerTask(ReasonerTask):
    """M7 记录侧：每轮回答完成后维护口径台账 + escalate 纯规则信号。

    - 三级锚点抽取（正则 → 引证 → LLM 兜底），绝大多数轮零 LLM；
    - 无锚点且无 scope 的轮不追加台账条目（台账 = 口径锚点账，防膨胀）；
    - fail-open：LLM 兜底失败 → 该轮不追加条目（台账保持旧值）。
    """

    task_prefix = "consistency_ledger"

    def __init__(self, llm: Any, prompt_file: str,
                 escalate_streak: int = ESCALATE_STREAK):
        super().__init__()
        self._llm = llm
        self._prompt = load_prompt(prompt_file)
        self._escalate_streak = max(1, int(escalate_streak))

    async def run(self, ctx: TaskContext) -> TaskResult:
        sctx = ctx.memory
        turn = sctx.turn_index

        # escalate（纯规则，M8 落点）：不依赖 LLM，先算
        escalate = self._update_escalate(sctx, turn)

        # 刚完成轮：应答文本 + 引证 + 主题
        history = tuple(ctx.history)
        last = history[-1] if history else None
        response = ""
        if last is not None and last.assistant_message is not None:
            response = (last.assistant_message.content or "").strip()
        if not response:
            return TaskResult(task_id=self.task_id, actual_tokens=0, level=Level.L0,
                              outputs={"anchors": 0, "escalate": escalate})
        last_docs = sctx.read("last_retrieved_docs") or {}
        docs = (last_docs.get("docs") or []) if last_docs.get("at_turn") == turn else []
        topic = current_topic(sctx, turn)
        knowledge_ids = [d.get("knowledge_id") for d in docs
                         if isinstance(d, dict) and d.get("knowledge_id")][:MAX_KNOWLEDGE_IDS]

        # 三级锚点抽取
        key_values = extract_numeric_anchors(response, max_items=MAX_ANCHORS)
        tier = "regex_response"
        if not key_values and docs:
            # tier 2：引证信息（本轮引用知识中的数值口径）
            for d in docs[:5]:
                text = f"{(d or {}).get('summary', '')} {(d or {}).get('content', '')}"
                key_values.extend(extract_numeric_anchors(text, max_items=3))
                if len(key_values) >= MAX_ANCHORS:
                    break
            key_values = key_values[:MAX_ANCHORS]
            tier = "regex_docs"
        scope = ""
        if not key_values:
            # tier 3：LLM 兜底（仅前两级一无所获时）
            key_values, scope, tier = await self._llm_extract(response, docs, topic)

        if key_values or scope:
            ledger = list(sctx.read(LEDGER_KEY, []) or [])
            ledger.append({
                "turn": turn,
                "topic": topic,
                # F11-1：段 id 匹配锚（稳定、免字面漂移）；topic 降为展示字段
                "segment_id": topic_anchor(sctx),
                "knowledge_ids": knowledge_ids,
                "key_values": key_values[:MAX_ANCHORS],
                "scope": scope[:200],
                "status": "active",
            })
            sctx.write(LEDGER_KEY, ledger[-MAX_LEDGER_ENTRIES:])
        return TaskResult(
            task_id=self.task_id,
            actual_tokens=0 if tier != "llm" else 300,   # LLM 兜底轮粗估记账
            level=Level.L0,
            outputs={"anchors": len(key_values), "tier": tier,
                     "topic": topic, "escalate": escalate},
        )

    async def _llm_extract(self, response: str, docs: list, topic: str) -> tuple:
        """tier 3 LLM 兜底：抽取非数值口径锚点 + 适用范围。失败返回 ([], "", "llm_failed")。"""
        docs_view = [
            {"knowledge_id": (d or {}).get("knowledge_id"),
             "summary": str((d or {}).get("summary") or "")[:120]}
            for d in docs[:5]
        ]
        prompt = (
            self._prompt
            .replace("{topic}", topic or "（不明）")
            .replace("{response_text}", response[:1200])
            .replace("{cited_docs}", json.dumps(docs_view, ensure_ascii=False))
        )
        try:
            raw = await self._llm.chat(prompt, task_tag="stance_ledger")
        except Exception as e:  # noqa: BLE001 - fail-open
            logger.warning("StanceLedgerTask llm extract failed (turn?): %s", e)
            return [], "", "llm_failed"
        data = extract_json(raw)
        if not isinstance(data, dict):
            return [], "", "llm_failed"
        key_values = []
        for kv in data.get("key_values") or []:
            if not isinstance(kv, dict):
                continue
            value = str(kv.get("value") or "").strip()
            unit = str(kv.get("unit") or "").strip()
            if not value or not unit:
                continue
            key_values.append({"value": value[:40], "unit": unit[:40],
                               "context": str(kv.get("context") or "")[:80]})
        scope = str(data.get("scope") or "").strip()
        return key_values[:MAX_ANCHORS], scope, "llm"

    def _update_escalate(self, sctx, turn: int) -> dict:
        """escalate 纯规则：连续 ≥N 轮 quality_ok=False → 触发；quality_ok 缺失不动。"""
        talker_trace = ((sctx.trace or {}).get("talker") or {}) if sctx.trace else {}
        q_ok = talker_trace.get("quality_ok")
        if q_ok is None:
            # 本轮无 quality_ok 信号（旧链路 / trace 缺失）→ 不动既有信号
            return sctx.read(ESCALATE_KEY) or {}
        prev = sctx.read(ESCALATE_KEY) or {}
        streak = int(prev.get("streak", 0) or 0)
        streak = 0 if q_ok else streak + 1
        triggered = streak >= self._escalate_streak
        sig = {
            "triggered": triggered,
            "streak": streak,
            "reason": f"连续{streak}轮应答不佳（quality_ok=false）" if triggered else "",
            "at_turn": turn,
        }
        sctx.write(ESCALATE_KEY, sig)
        return sig


# ══════════════════════════════════════════════════════════════════════
# 审视侧：可调用能力组件（P0 交付 + 离线评测，不接线 talker 生成链路）
# ══════════════════════════════════════════════════════════════════════

_CASES = frozenset({"A", "B", "C"})


class ConsistencyReviewer:
    """M7 审视侧：轻档程序筛候选 + 重档限时 LLM 三 Case 裁决。

    `review(sctx, query, docs)`：调用方在"判分通过后、生成前"调用（接线时定）。
    无冲突 / 超时 / 解析失败 → None（fail-open 放行）。
    """

    def __init__(self, llm: Any, prompt_file: str, timeout: float = REVIEW_TIMEOUT_S):
        self._llm = llm
        self._prompt = load_prompt(prompt_file)
        self._timeout = float(timeout)

    # ---- 轻档：数值级冲突候选（零 LLM） ----

    def light_candidates(self, docs: list, ledger: list, current_topic: str = "",
                         current_anchor: str = "") -> list:
        """本轮将引用的知识数值 vs 台账锚点 → 数值级冲突候选（排序后）。

        - 触发判据**只有**数值级冲突：同单位不同数值（单位过归一表，见
          _value_conflict）/ 同引证不同数值（后者天然含在"同单位不同数值 +
          引证重合加权"里）；
        - 相关性只作排序加权：同引证 +2、同主题 +1——**不得独立触发**；
        - 同主题匹配两级（F11-1）：段 id 全等（稳定锚，优先）→ topic 字面
          全等（canonical 化后的兜底；无段表/旧台账条目走这级）；
        - docs 为空（本轮无检索）时无候选。
        """
        cur_anchors = []
        for d in docs or []:
            if not isinstance(d, dict):
                continue
            text = f"{d.get('summary', '')} {d.get('content', '')}"
            for a in extract_numeric_anchors(text, max_items=4):
                cur_anchors.append({**a, "knowledge_id": d.get("knowledge_id")})
        if not cur_anchors:
            return []

        out = []
        for e in ledger or []:
            if not isinstance(e, dict) or e.get("status") == "superseded":
                continue
            e_ids = set(e.get("knowledge_ids") or [])
            topic_match = (
                (bool(current_anchor)
                 and current_anchor == (e.get("segment_id") or ""))
                or (bool(current_topic)
                    and current_topic == (e.get("topic") or ""))
            )
            for kv in e.get("key_values") or []:
                for ca in cur_anchors:
                    if not _value_conflict(kv, ca):
                        continue
                    weight = 1
                    if ca.get("knowledge_id") and ca["knowledge_id"] in e_ids:
                        weight += 2   # 同引证（排序加权，非独立触发）
                    if topic_match:
                        weight += 1   # 同主题（排序加权，非独立触发）
                    out.append({
                        "ledger_turn": e.get("turn"),
                        "topic": e.get("topic", ""),
                        "prev_value": kv.get("value"),
                        "current_value": ca.get("value"),
                        "unit": kv.get("unit"),
                        "weight": weight,
                    })
        out.sort(key=lambda c: -c["weight"])
        return out

    # ---- 重档：三 Case 裁决（一次 LLM，限时） ----

    async def review(self, sctx, query: str, docs: list) -> Optional[dict]:
        """审视本轮 docs 与台账的口径冲突 → 三 Case 裁决；None = 无冲突/失败放行。"""
        ledger = [e for e in (sctx.read(LEDGER_KEY, []) or [])
                  if isinstance(e, dict) and e.get("status") != "superseded"]
        if not ledger:
            return None
        turn = sctx.turn_index
        topic = current_topic(sctx, turn)
        anchor = topic_anchor(sctx)
        candidates = self.light_candidates(docs, ledger, topic, anchor)
        if not candidates:
            return None

        # M4 约束表：增量比对源，读到就用、未就绪跳过（绝不等待）
        qu = sctx.read("query_understanding") or {}
        constraints = []
        if isinstance(qu, dict) and qu.get("at_turn") == turn:
            constraints = [c.get("statement") for c in (qu.get("constraints") or [])
                           if isinstance(c, dict) and c.get("statement")][:5]

        # 重档输入：候选涉及的台账条目（按 weight 去重取前 5 轮）
        cand_turns = []
        for c in candidates:
            if c["ledger_turn"] not in cand_turns:
                cand_turns.append(c["ledger_turn"])
        cand_turns = cand_turns[:5]
        entries_view = [e for e in ledger if e.get("turn") in cand_turns][:5]

        docs_view = [
            {"knowledge_id": (d or {}).get("knowledge_id"),
             "summary": str((d or {}).get("summary") or "")[:150]}
            for d in (docs or [])[:5]
        ]
        # F9-4：给模型的材料用标准 JSON（省 token，且 JSON 格式模型更熟悉）
        prompt = (
            self._prompt
            .replace("{user_query}", query or "")
            .replace("{topic}", topic or "（不明）")
            .replace("{current_docs}", json.dumps(docs_view, ensure_ascii=False))
            .replace("{ledger_entries}", json.dumps(entries_view, ensure_ascii=False))
            .replace("{m4_constraints}", json.dumps(constraints, ensure_ascii=False))
        )
        try:
            raw = await asyncio.wait_for(
                self._llm.chat(prompt, task_tag="consistency_review"),
                timeout=self._timeout)
        except Exception as e:  # noqa: BLE001 - fail-open（超时/异常按无冲突放行）
            logger.warning("ConsistencyReviewer heavy tier failed: %s", e)
            return None
        data = extract_json(raw)
        if not isinstance(data, dict):
            return None
        case = str(data.get("case", "")).strip().upper()
        if case not in _CASES:
            return None
        return {
            "case": case,
            # F11-6：topic 固定用来源链值，不再让 LLM 输出覆盖（少一个字面来源）
            "topic": (topic or "")[:40],
            "current_value": str(data.get("current_value") or "")[:80],
            "prev_value": str(data.get("prev_value") or "")[:80],
            "correct_value": str(data.get("correct_value") or "")[:80],
            "directive": str(data.get("directive") or "")[:300],
            "explanation": str(data.get("explanation") or "")[:300],
            "candidate_turns": cand_turns,
        }


def create_consistency_reviewer(config: dict, llm: Any) -> Optional[ConsistencyReviewer]:
    """审视组件工厂：`quality.enable_consistency_review`（默认 False，P0 不接线）。"""
    quality = (config or {}).get("quality") or {}
    if not quality.get("enable_consistency_review", False):
        return None
    prompt_file = quality.get(
        "consistency_review_prompt_file",
        "examples/tsb_conv/prompts/reasoner/consistency_review.md")
    return ConsistencyReviewer(llm, prompt_file,
                               timeout=float(quality.get("consistency_review_timeout", REVIEW_TIMEOUT_S)))