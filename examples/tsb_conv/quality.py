"""TSB 质检组件：KC（知识完备，生成前）+ 相关性 / 幻觉 / 断言支持度（生成后）。

四个**独立判断器**，由 Talker 注入、各自持有 LLM 与 prompt：
- `KnowledgeCompleter`：生成前判检索文档是否足以回答（prompt 对齐原 tsb knowledge_complete.md）
- `RelevanceChecker`：生成后判回复是否答非所问（prompt 对齐原 tsb relevance_system+user.md）
- `HallucinationChecker`：生成后判回复是否与采纳知识一致（prompt 对齐原 tsb hallucination_v3.md）
- `ClaimSupportChecker`：检出错（幻觉**或**离题）才跑，把回复拆成可核验断言并
  **逐条并行**判定（拆分走 `claim_split.md`）；判分按触发原因分路——
  幻觉走 `claim_verdict.md`（二值 support/unsupport），
  离题走 `claim_verdict_relevance.md`（三档 direct/support/off_topic）；
  **两路同坏时同一批断言各判一遍、删除集取并集**；
  再按判定 keep/delete，走 `claim_repair.md` 重写出一版回复（`repair()`）

与原因项目的对齐点：
- KC 输出 `is_complete` 单字段；宽容判定（能推导/组合可答 → 完整）
- 相关性输出标签 `normal` / `non_sequitur`（非 JSON）
- 幻觉输出判定码 `-1` / `0` / `1`（非 JSON）：-1 采纳知识为空免检、1 一致、0 不一致
- 断言级判分输出 JSON：拆分 `{"claims":[{"id","text"}]}`、
  出处判分 `{"id","status":"support|unsupport","reason"}`、
  相关性判分 `{"id","relevance":"direct|support|off_topic","reason"}`、
  重写输出纯文本正文（不是 JSON）
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional

from kare.core import Message

from examples.tsb_conv.facts import has_condition_fact

logger = logging.getLogger(__name__)


def _load_prompt(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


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


def format_history(history) -> str:
    """把 ctx.history（Turn 列表）格式化为 用户/助手 交替文本（对齐原 tsb）。"""
    lines = []
    for t in history:
        if t.user_message is not None:
            lines.append(f"用户：{t.user_message.content}")
        if t.assistant_message is not None:
            lines.append(f"助手：{t.assistant_message.content}")
    return "\n".join(lines)


def format_history_w_cur_q(history, query: str) -> str:
    """把 ctx.history 格式化为 用户/助手 交替文本，末尾追加当前轮 query。

    答非所问检测用：让相关性判断看到完整对话（含本轮提问，因 history 只含
    本轮之前的历史，见 agent._run_turn 的 record_turn 时机）。
    """
    lines = []
    for t in history:
        if t.user_message is not None:
            lines.append(f"用户：{t.user_message.content}")
        if t.assistant_message is not None:
            lines.append(f"助手：{t.assistant_message.content}")
    lines.append(f"用户：{query}")
    return "\n".join(lines)


def format_docs(docs: List[dict], content_max_len: int = 800) -> str:
    """把检索结果格式化为原 tsb 期望的 JSON（knowledge_id/summary/content）。"""
    items = []
    for d in docs:
        items.append({
            "knowledge_id": d.get("knowledge_id") or d.get("id") or "",
            "summary": (d.get("summary") or d.get("question") or "")[:200],
            "content": (d.get("content") or d.get("answer") or "").replace("\n", " ")[:content_max_len],
        })
    return json.dumps(items, ensure_ascii=False)


def format_docs_indexed(docs: List[dict], content_max_len: int = 800) -> str:
    """同 `format_docs`，但每条多一个 **0 始まりの位置番号 `id`**。

    知识选择门要用位置号把 LLM 的选择映射回原文档对象，而 `format_docs` 没有位置
    编号、`knowledge_id` 又可能为空串（三条渲染器都做 `knowledge_id or id or ""`
    的兜底链），拿它当键会多条撞成一个。故单开一份——字段与截断长度逐字对齐
    `format_docs`，保证选择门看到的参考知识与判分卡看到的是同一份内容。
    """
    items = []
    for i, d in enumerate(docs):
        items.append({
            "id": i,
            "knowledge_id": d.get("knowledge_id") or d.get("id") or "",
            "summary": (d.get("summary") or d.get("question") or "")[:200],
            "content": (d.get("content") or d.get("answer") or "").replace("\n", " ")[:content_max_len],
        })
    return json.dumps(items, ensure_ascii=False)


# ══════════════════════════════════════════════════════════════════════
# 输出解析小工具（回复级两个判官共用）
# ══════════════════════════════════════════════════════════════════════
# 判官的输出契约是「第 1 行=判定，第 2 行起=理由（仅判坏时）」：第 1 行是**唯一**
# 判定依据，理由只做诊断，不参与任何分支。分两件事读，避免理由里的数字/文字
# （「多加了1项」「0件」）被整段扫描时跟判定码串味。

_REASON_PREFIX_RE = re.compile(r"^\s*(理由|reason)\s*[：:]\s*", re.IGNORECASE)
# 上限只界**诊断文本**长度，不参与任何分支。旧值按幻觉判官维度2 的三段式照抄
# （`2｜用户问的是「…」｜回复说的是「…」｜漏了「…」`，实测最长 307）定的界；
# 该维度已于 2026-10-13 从 `hallucination_v3.md` 删除，判官现在只吐一句话（≤40 字），
# 1200 对当前格式是纯余量。**留着不动**——改它没有收益，且历史标定已失去意义。
# 若 `_parse_reason` 打出截断 warning，说明又有长格式顶上来了，届时再复核。
_REASON_MAX = 1200


def _strip_wrap(s: str) -> str:
    """剥掉模型爱加的引号 / 反引号包裹（还有首尾空白）。"""
    return s.strip().strip('"').strip("`").strip()


def _parse_reason(lines: List[str]) -> str:
    """把第 2 行起的文本拼成一句话理由（剥「理由：」前缀、压平空白、截断）。

    纯诊断用；解析宽容些没坏处——读不出就返回空串，绝不影响判定。
    """
    if not lines:
        return ""
    text = " ".join(l.strip() for l in lines if l.strip())
    text = _REASON_PREFIX_RE.sub("", text).strip()
    text = re.sub(r"\s+", " ", text)
    if len(text) > _REASON_MAX:
        # 截断只该影响诊断文本长度。留一条 warning 让"理由格式变长了"这件事可观测。
        logger.warning(
            "judge reason 被截断 %d -> %d 字；请复核 quality._REASON_MAX",
            len(text), _REASON_MAX)
    return text[:_REASON_MAX]


# ══════════════════════════════════════════════════════════════════════
# KC：知识完备判断（生成前，独立）
# ══════════════════════════════════════════════════════════════════════

@dataclass
class KnowledgeVerdict:
    """知识完备判断结果（对齐原 KnowledgeVerdict）。"""

    is_complete: bool = False
    reason: str = ""
    parse_ok: bool = True


class KnowledgeCompleter:
    """知识完备判断器（生成前）：judge(history, user_input, docs) → is_complete。

    prompt 对齐原 tsb `prompts/v1/knowledge_complete.md`：输出 `is_complete` 单字段，
    宽容判定（多文档组合可答 / 能推导 → 完整；完全无关或空知识 → 不完备）。
    """

    def __init__(self, llm: Any, prompt_file: str):
        self._llm = llm
        self._prompt = _load_prompt(prompt_file)

    async def judge(self, history, user_input: str, docs: List[dict]) -> KnowledgeVerdict:
        if not docs:
            return KnowledgeVerdict(is_complete=False, reason="检索为空，知识不足")
        prompt = (
            self._prompt
            .replace("{history}", format_history(history) or "（なし）")
            .replace("{user_input}", user_input)
            .replace("{docs}", format_docs(docs))
        )
        try:
            raw = await self._llm.chat(prompt, task_tag="knowledge_complete")
            data = _extract_json(raw)
            if not isinstance(data, dict):
                return KnowledgeVerdict(parse_ok=False)
            return KnowledgeVerdict(
                is_complete=bool(data.get("is_complete", False)),
                reason=str(data.get("reason", "")) if data.get("reason") else "",
                parse_ok=True,
            )
        except Exception as e:  # noqa: BLE001 - fail-open：默认完备（不因 LLM 失败阻断）
            logger.warning("KnowledgeCompleter failed: %s", e)
            return KnowledgeVerdict(is_complete=True, parse_ok=False)


# ══════════════════════════════════════════════════════════════════════
# 相关性：答非所问质检（生成后，独立）
# ══════════════════════════════════════════════════════════════════════

@dataclass
class RelevanceVerdict:
    """相关性质检结果（对齐原 RelevanceResult）。"""

    is_relevant: bool = True
    label: str = "normal"
    parse_ok: bool = True
    reason: str = ""


# 标签全集。判据是**整行相等**，顺序其实不影响；仍按长→短排列，将来若改成前缀/
# 包含匹配，`non_sequitur` 先命中就不会被 `normal` 吃掉。
_REL_LABELS = ("non_sequitur", "normal")


def _parse_rel(raw: str) -> tuple[str, str]:
    """相关性输出 → (标签, 理由)。标签只认第 1 行，理由取其后文本。

    第 1 行恰为标签（可带引号/反引号/句末标点）时按新契约读：标签 + 第 2 行起的
    理由。否则**逐字退回改动前的口径**——整段 strip 后取首行当标签（`normal` 才
    算相关），理由记空串。这样旧模型/旧缓存输出（含 `'"normal"\\n'` 这类）行为不变。
    """
    text = (raw or "").strip()
    lines = text.splitlines()
    first = _strip_wrap(lines[0]) if lines else ""
    for tok in _REL_LABELS:
        if first.rstrip("。.、,，") == tok:
            return tok, _parse_reason(lines[1:])
    # 旧口径：首行整行即标签（改动前就是取首行；这里原样保留）
    return first, ""


class RelevanceChecker:
    """相关性质检器（生成后）：check(conversation, reply) → is_relevant。

    prompt 对齐原 tsb `relevance_system.md`（判定标准）+ `relevance_user.md`（任务）：
    输出**标签** normal / non_sequitur（非 JSON）；判 `non_sequitur` 时第 2 行另起
    一句「理由：…」（诊断用，不参与判定）。
    """

    NORMAL = "normal"
    NON_SEQUITUR = "non_sequitur"

    def __init__(self, llm: Any, system_prompt_file: str, user_prompt_file: str):
        self._llm = llm
        self._system_prompt = _load_prompt(system_prompt_file)
        self._user_prompt = _load_prompt(user_prompt_file)

    async def check(self, conversation: str, reply: str) -> RelevanceVerdict:
        prompt = (
            self._user_prompt
            .replace("{conversation}", conversation or "（なし）")
            .replace("{reply}", reply)
        )
        try:
            raw = await self._llm.chat(prompt, system_instruction=self._system_prompt,
                                       task_tag="relevance_check")
            label, reason = _parse_rel(raw)
            return RelevanceVerdict(
                is_relevant=(label == self.NORMAL),
                label=label,
                parse_ok=bool(label),
                reason=reason,
            )
        except Exception as e:  # noqa: BLE001 - fail-open：默认相关（不阻断生成）
            logger.warning("RelevanceChecker failed: %s", e)
            return RelevanceVerdict(parse_ok=False)


# ══════════════════════════════════════════════════════════════════════
# 幻觉：回复与采纳知识一致性质检（生成后，独立；与相关性并行）
# ══════════════════════════════════════════════════════════════════════

# 判定码：从 LLM 输出里抠 -1/0/1。前后都不许紧邻数字或小数点，避免把
# 「10」「1.5」「-10」里的字符误当成判定码；前面不许紧邻 `-`，避免把「-10」的
# `1`、或「-0」的 `0` 当成 0/1。
_HALL_CODE_RE = re.compile(r"(?<![\d.\-])(-?[01])(?![\d.])")


def _parse_hall_code(raw: str) -> Optional[int]:
    """从 LLM 输出抠出判定码 -1/0/1；抠不出、或出现互相矛盾的多个值 → None。

    prompt 要求"只输出一个数字"，但模型可能带引号、换行或一句解释；解释文字里
    可能混进维度编号（1..5），所以抠出多个不同取值时一律判为不可用（fail-open），
    宁可漏检也不误报。
    """
    text = (raw or "").strip().strip('"').strip("`").strip()
    if text in ("-1", "0", "1"):
        return int(text)
    first = text.splitlines()[0].strip().strip('"').strip("`").strip() if text else ""
    if first in ("-1", "0", "1"):
        return int(first)
    found = _HALL_CODE_RE.findall(text)
    if len(set(found)) == 1:
        return int(found[0])
    return None


def _parse_hall(raw: str) -> tuple[Optional[int], str]:
    """幻觉输出 → (判定码, 理由)。**判定码只从第 1 行（或 JSON）取**。

    这是本文件的回归要点：理由里会出现数字（「多加了1项」「期限0日」），若让
    `_parse_hall_code` 的整段正则去扫「0\\n理由：回复多加了1项」，就会抠出互相
    矛盾的 {0,1} → 返回 None → 静默 fail-open 全判 faithful，闸门悄悄失效。
    所以先只看第 1 行；第 1 行取不到码时才退回旧的整段扫描（保住
    「夹带解释」「维度1不过，结果0」等老行为，此时理由记空串）。
    """
    text = (raw or "").strip()
    lines = text.splitlines()
    first = _strip_wrap(lines[0]) if lines else ""
    if first in ("-1", "0", "1"):
        return int(first), _parse_reason(lines[1:])
    data = _extract_json(text)
    if isinstance(data, dict) and "code" in data:
        try:
            code = int(data["code"])
        except (TypeError, ValueError):
            code = None
        if code in (-1, 0, 1):
            reason = _parse_reason(str(data.get("reason", "")).splitlines())
            return code, reason
    # 旧通道：整段抠码（理由无从分离，记空串）
    return _parse_hall_code(raw), ""


@dataclass
class HallucinationVerdict:
    """幻觉质检结果：回复是否与采纳的知识一致。

    `code` 是模型给出的原始判定码（-1=采纳知识为空无需检测 / 1=一致 / 0=不一致）；
    抠不出判定码时为 None。`-1` 与"解析失败"都归到 `faithful`——两者都不该被判成
    幻觉，靠 `code` / `parse_ok` 区分。`reason` 是判 0 时模型给的一句话理由
    （诊断用，不参与任何分支；未知/解析不出为空串）。
    """

    is_faithful: bool = True
    label: str = "faithful"
    parse_ok: bool = True
    code: Optional[int] = None
    reason: str = ""


class HallucinationChecker:
    """幻觉质检器（生成后）：check(history, user_input, reply, knowledge, *, facts) → is_faithful。

    prompt 单文件自包含（`hallucination_v3.md`：判定标准 + 任务 + 占位符合一），
    输出**纯数字** -1/0/1（非 JSON）——判 0 时第 2 行另起一句「理由：…」。输入把
    **对话历史**（仅用于消解指代，不作事实依据）与**当前轮用户输入**分开呈现；
    `knowledge` 为采纳知识格式化文本（format_docs）。

    `facts` 是**用户已确认事实**（同 `ClaimSupportChecker.check` 的形：原始 list，
    内部用 `_format_facts` 渲染），作为判官的参考输入。

    fail-open：LLM 异常 / 输出解析不出判定码 → 默认不判幻觉（is_faithful=True，
    不阻断生成），与 RelevanceChecker 同口径。
    """

    FAITHFUL = "faithful"
    HALLUCINATED = "hallucinated"

    def __init__(self, llm: Any, prompt_file: str):
        self._llm = llm
        self._prompt = _load_prompt(prompt_file)

    async def check(self, history: str, user_input: str, reply: str,
                    knowledge: str, *, facts: Optional[list] = None) -> HallucinationVerdict:
        prompt = (
            self._prompt
            .replace("{history}", history or "（なし）")
            .replace("{message}", user_input or "")
            .replace("{model_response}", reply)
            .replace("{knowledge_adopted}", knowledge or "（なし）")
            .replace("{confirmed_facts}", _format_facts(facts) if facts else "（なし）")
        )
        try:
            raw = await self._llm.chat(prompt, task_tag="hallucination_check")
            code, reason = _parse_hall(raw)
            if code is None:
                # 解析失败：默认不判幻觉（fail-open，同异常通道）
                return HallucinationVerdict(parse_ok=False)
            faithful = code != 0
            return HallucinationVerdict(
                is_faithful=faithful,
                label=self.FAITHFUL if faithful else self.HALLUCINATED,
                parse_ok=True,
                code=code,
                reason=reason,
            )
        except Exception as e:  # noqa: BLE001 - fail-open：默认不判幻觉（不阻断生成）
            logger.warning("HallucinationChecker failed: %s", e)
            return HallucinationVerdict(parse_ok=False)


# ══════════════════════════════════════════════════════════════════════
# 断言支持度：把回复拆成可核验断言 + 逐条判定出处 + 按支持度重写（生成后，仅坏 case）
# ══════════════════════════════════════════════════════════════════════
# 整体标签（faithful / hallucinated）只说得出"这轮答坏了"，说不出"哪一句坏了"。
# 本检测器把回复拆成**可核验断言级**的若干 claim，**逐条并行**判它在依据里
# 有没有出处，供 eval_pipeline 的 claim 级通路（unsourced_turns）消费。
#
# 两段式：先拆（`claim_split.md`，一次调用），再逐条判（`claim_verdict.md`，
# N 次调用 `asyncio.gather` 并行）。**拆与判分开**是为了让模型每次只看一条断言
# ——一次判 N 条时模型会互相串味（照着上一条给结论），这是这套设计要解决的
# 主要问题；代价是 N 次往返，靠并行摊平。
#
# 判定结果是二值：`support` / `unsupport`。**只有 unsupport 产信号**
# （= 无据可依的幻觉断言），直接映射到 downstream 的 `unsourced_turns`。
# 二值表达不了"与依据相矛盾"，故本通路不产 `gen_conflict`。
#
# 第三步（`claim_repair.md`）：按支持度 keep/delete，把回复重写一版。**只重写不改判**
# ——重写出来的那版要不要给用户，由调用点拿两道质检再验一次决定（见 `talker.py` 的
# `_respond_complete`），本文件不持有那个判断。

CLAIM_SUPPORTED = "support"
CLAIM_UNSUPPORTED = "unsupport"

# 双路判定时每条断言按路径落不同的字段（见 `ClaimSupportChecker.check`）：
# 出处落 `status`/`reason`（与单路同形，下游可直接读），相关性落 `rel`/`rel_reason`。
_MODE_FIELDS = {"support": ("status", "reason"), "relevance": ("rel", "rel_reason")}

# 模型措辞 → support / unsupport。键为小写去空白后的形态。
_CLAIM_VERDICT_ALIASES = {
    "support": CLAIM_SUPPORTED,
    "supported": CLAIM_SUPPORTED,
    "true": CLAIM_SUPPORTED,
    "yes": CLAIM_SUPPORTED,
    "ok": CLAIM_SUPPORTED,
    "有据": CLAIM_SUPPORTED,
    "有据可依": CLAIM_SUPPORTED,
    "支持": CLAIM_SUPPORTED,
    "unsupport": CLAIM_UNSUPPORTED,
    "unsupported": CLAIM_UNSUPPORTED,
    "no_support": CLAIM_UNSUPPORTED,
    "nosupport": CLAIM_UNSUPPORTED,
    "false": CLAIM_UNSUPPORTED,
    "no": CLAIM_UNSUPPORTED,
    "无据": CLAIM_UNSUPPORTED,
    "无据可依": CLAIM_UNSUPPORTED,
    "不支持": CLAIM_UNSUPPORTED,
    "根拠なし": CLAIM_UNSUPPORTED,
}

# 归并时的子串兜底：顺序有讲究（"不支持"含"支持"，必须先判否定）
_CLAIM_NEG_HINTS = ("无据", "不支持", "根拠なし", "unsupport", "hallucinat")
_CLAIM_POS_HINTS = ("有据", "支持", "support")


def _coerce_verdict(raw: Any) -> str:
    """把模型给的 status 归一到 `support` / `unsupport`。

    认不出就返回 `""`（= 该条未判定，不产信号）——**不臆断成 support**，
    否则模型吐畸形输出会被静默读成"没问题"（与 `HallucinationVerdict` 的
    fail-open 同理，靠 `parse_ok` 区分"没检测"与"没问题"）。
    """
    s = str(raw or "").strip().strip("。.;；,，\"'")
    if not s:
        return ""
    low = s.lower()
    hit = _CLAIM_VERDICT_ALIASES.get(low)
    if hit:
        return hit
    if any(h in low for h in _CLAIM_NEG_HINTS):
        return CLAIM_UNSUPPORTED
    if any(h in low for h in _CLAIM_POS_HINTS):
        return CLAIM_SUPPORTED
    return ""


# ── 摘抄核对（出处路径）──────────────────────────────────────────────
# `claim_verdict.md` 要求判官**先摘抄、后判定**：`claim_quote`（照抄断言）与
# `evidence_quote`（照抄依据里支撑它的原句，引不出写 `なし`）。
#
# 为什么加这一步：判官对"能否推出"有 yes 偏置，实测（q118/q148）会用**依据里没有的
# 概括**（「该规则适用于包含店頭在内的所有申请方式」）或**把断言弱化改写**
#（「お断りする場合があります」→"对应対応可能"）来凑出 support。这些动作藏在自由
# 散文的 `reason` 里，代码看不见；摘抄把它们逼成一个**可机验的字段**。
#
# 本层只做一件事：`status=support` 却拿不出**真在依据里**的原句 → 自相矛盾 → 改判
# `unsupport`。口径 fail-open：`evidence_quote` **字段缺失**（旧格式 / 模型没吐）时
# 一律不动判，只有"字段在、且明确拿不出原句"才改判——与 `_coerce_verdict`
# 「认不出不臆断」同一口径。
_QUOTE_ABSENT = {"", "なし", "無", "无", "none", "n/a", "na", "null", "nan", "-", "—"}
# 摘抄**不必逐字**：实测模型会顺手把所引句子的尾句改写两个词（q88 把
# 「個人番号カードに記載のご住所にお住まいの方」抄成「個人番号カードをお持ちの方」，
# 3-gram 覆盖 0.97），逐字子串会把这种"抄得不工整"误判成"拿不出原句"，冤枉好断言。
# 故长摘抄按 **3-gram 覆盖率** 判：够高就算抄到了，够低（凭空概括）才算拿不出。
_QUOTE_MIN_COVERAGE = 0.7
_QUOTE_FUZZY_MIN_LEN = 12      # 短摘抄（<12 字）信息量不够，仍要求逐字


def _norm_quote(s: Any) -> str:
    """归一摘抄文本：去空白与引号/括号，供子串比对（断句与排版差异不该算抄错）。"""
    return re.sub(r"[\s「」『』\"'“”‘’()（）\[\]【】]", "", str(s or ""))


_QUOTE_ABSENT_NORM = {_norm_quote(x) for x in _QUOTE_ABSENT}


def evidence_quote_ok(quote: Any, evidence_text: str) -> bool:
    """摘抄出的 `evidence_quote` 是否是依据里**真有的**句子。

    写 `なし`／空 → False（判官自己承认拿不出出处）。否则：先按逐字子串判（归一后）；
    长摘抄再看 **3-gram 覆盖率**（见 `_QUOTE_MIN_COVERAGE`）——容忍"抄得不工整"，
    但不放过"依据里根本没有的概括"（那种覆盖率接近 0）。
    """
    q = _norm_quote(quote)
    if not q or q in _QUOTE_ABSENT_NORM:
        return False
    ev = _norm_quote(evidence_text)
    if q in ev:
        return True
    if len(q) < _QUOTE_FUZZY_MIN_LEN:
        return False
    qg = {q[i:i + 3] for i in range(len(q) - 2)}
    eg = {ev[i:i + 3] for i in range(len(ev) - 2)}
    return len(qg & eg) / len(qg) >= _QUOTE_MIN_COVERAGE


# 摘抄核对不过时的**重问指令**（追加在原判分 prompt 末尾，输入原样保留）。
#
# 为什么是"重问"而不是"直接翻"：判 support 却拿不出依据原句有两种成因——
# (a) **抄懒了**：判没判错，只是把断言/回复自己的话当引文抄了（q33#3 实测）；
# (b) **确实没出处**：该断言本就是推理，依据里没有对应原句。
# 直接翻成 unsupport 会把 (a) 冤杀——判对的断言被删，还连带触发修复→复检→兜底。
# 重问把这两者分开：能补出原句就是 (a)，仍补不出才是 (b)。
_REQUOTE_HINT = (
    "\n\n# 重问：请补出依据里的原句\n"
    "你上一轮判了 `support`，但 `evidence_quote` 抄的**不是「候选知识／已确认事实」里的原句**"
    "（抄成了待判定断言或回复自己的话）——那样等于没给出处。请重判一次：\n"
    "- 从**候选知识／已确认事实**里逐字抄出真正支撑整条断言的**连续原文**，放进 "
    "`evidence_quote`（可截断，但必须是原文里连续的一段字）；\n"
    "- 若依据里**确实没有**能支撑它的原句（该断言是推理得来的），写 `evidence_quote`: "
    "\"なし\" 并判 `unsupport`。\n"
    "**只输出那一个 JSON 对象**，字段同前。\n"
)


def _fmt_claims(claims: list, *, detail: bool = False) -> str:
    """把断言列表渲染成修复提示词能读的 JSON（空则给占位标记）。

    `detail=True`（**删除集**用）额外带上 `cause`（为什么删）与 `reason`（判官说缺什么），
    供修复模型逐条定"最小删改"还是"整条删"——`reason` 只是**指针**（说清缺哪一片段），
    不是依据。依据另走 `{knowledge_adopted}`（`repair()` 的 `docs` 参数，可空）；`facts`
    与推理结论**一律不进修复 prompt**（它们不是可引用的出处，进来会被当成弹药照抄）。

    **不改动入参 dict**：`meta["claim_support"]["claims"]` 的键集被测试钉死，
    `cause`/`reason` 只在这里临时算出来，不写回 claim。
    """
    items = []
    for c in claims or []:
        if not detail:
            items.append({"id": c.get("id"), "text": c.get("text", "")})
            continue
        cause = _delete_cause(c)
        # 离题的条目：双路下 `reason` 是**出处那一路**的（可能是"有据"），照它渲染会
        # 误导模型去改；离题理由在 `rel_reason`。单路相关性没有 rel_reason，回落
        # `reason` 正好（那条路径把标签与理由都落在 status/reason）。
        reason = (c.get("rel_reason") or c.get("reason") or "") if \
            cause == DELETE_CAUSE_OFF_TOPIC else (c.get("reason") or "")
        items.append({"id": c.get("id"), "text": c.get("text", ""),
                      "cause": cause, "reason": reason})
    return json.dumps(items, ensure_ascii=False) if items else "（なし）"


def partition_claims(claims: list) -> tuple:
    """按支持度把断言划成 `(kept, deleted)`。

    **只有明确判成 `unsupport` 的才删**；`support` 与 `""`（该条未判定）都保留。
    未判定按 fail-open 留——"没判出来"不等于"判出来是编的"，删了就是把信息凭白丢掉。
    """
    kept, deleted = [], []
    for c in claims or []:
        (deleted if str(c.get("status") or "") == CLAIM_UNSUPPORTED else kept).append(c)
    return kept, deleted


# ── 相关性三档（离题路径的 claim 级标签）────────────────────────────────
# 幻觉路径判"这条断言有没有出处"（二值）；离题路径判"这条断言在不在回答用户
# 的问题"（三档）。两条路径**复用同一次拆分**，只换逐条判分的 prompt 与解析器
# ——断言粒度一致，下游拿到的都是"哪一条坏了"而不是"整轮坏了"。
CLAIM_DIRECT = "direct"          # 直接回答用户问题
CLAIM_SUPPORT = "support"        # 与问题相关，但只起支撑/背景作用
CLAIM_OFF_TOPIC = "off_topic"    # 与用户问题无关
# 删除集：只有这一档删（keep = direct + support + 未判定）
#
# **没有 `redundant` 档了**（2026-10-10 删）。它定义成"与回复中其它断言重复"——
# 要跨断言比较，而判分是**每条一次、并行**跑的，判据与"只看这一条断定"自相矛盾；
# 实测还容易被读成"啰嗦"而误删好好的一条。重复内容不再删：它起码与问题相关，
# 归 `support` 留着。寒暄/追问/确认这类"与问题无关"的碎句仍走 `off_topic`。
CLAIM_RELEVANCE_DELETED = (CLAIM_OFF_TOPIC,)

# 删除集里每条断言的**删除原因**，渲染进修复提示词供模型决定"最小删改"还是"整条删"。
# 与判官给的 `status` 值域刻意区分开（那边无据是 `unsupport`，这边是 `unsupported`），
# 免得修复模型把"原因"当成"判定字段"照抄。
DELETE_CAUSE_UNSUPPORTED = "unsupported"   # 无出处——据 reason 判断删还是最小删改
DELETE_CAUSE_OFF_TOPIC = "off_topic"       # 离题——整条删（编辑不出切题内容，那等于加信息）

# 模型措辞 → 三档。键为小写去空白后的形态。
_RELEVANCE_LABEL_ALIASES = {
    "direct": CLAIM_DIRECT, "direct_answer": CLAIM_DIRECT,
    "直接": CLAIM_DIRECT, "直接回答": CLAIM_DIRECT, "直接作答": CLAIM_DIRECT,
    "support": CLAIM_SUPPORT, "supporting": CLAIM_SUPPORT,
    "支撑": CLAIM_SUPPORT, "背景": CLAIM_SUPPORT, "相关": CLAIM_SUPPORT,
    "off_topic": CLAIM_OFF_TOPIC, "off-topic": CLAIM_OFF_TOPIC,
    "offtopic": CLAIM_OFF_TOPIC,
    "离题": CLAIM_OFF_TOPIC, "跑题": CLAIM_OFF_TOPIC, "无关": CLAIM_OFF_TOPIC,
    "不相关": CLAIM_OFF_TOPIC,
}

# 子串兜底：顺序有讲究（"不相关"含"相关"，必须先判否定）
_REL_NEG_HINTS = ("不相关", "无相关", "无关", "离题", "跑题",
                  "off_topic", "off-topic")
_REL_POS_HINTS = ("direct", "直接", "support", "支撑", "背景", "相关")
# 否定标记：命中词**被否定**时不算命中（「不是无关」不该读成 off_topic）。
_REL_NEG_MARKERS = ("不", "无", "非", "没", "没有", "未", "not ", "no ", "n't ")


def _has_hint(low: str, hint: str) -> bool:
    """`hint` 是否作为**未被否定**的子串出现在 `low` 里。

    只认紧挨着的否定标记（`不相关` / `not off-topic`）——不做句法分析，
    但足以挡住"否定式被读成肯定式"这类反向误删。
    """
    idx = low.find(hint)
    while idx != -1:
        if not any(low[:idx].endswith(m) for m in _REL_NEG_MARKERS):
            return True
        idx = low.find(hint, idx + 1)
    return False


def _coerce_relevance_label(raw: Any) -> str:
    """把模型给的标签归一到 DIRECT / SUPPORT / OFF_TOPIC。

    认不出返回 `""`（= 该条未判定，不产信号、不删）——**不臆断成 DIRECT**，
    否则模型吐畸形输出会被静默读成"答得好"，把该删的留在回复里（与
    `_coerce_verdict` 同一口径，靠 `parse_ok` 区分"没检测"与"没问题"）。
    历史版本里的 `redundant` 档已删，旧输出里的该值会落进 `""`（不删）。
    """
    s = str(raw or "").strip().strip("。.;；,，\"'`")
    if not s:
        return ""
    low = s.lower()
    hit = _RELEVANCE_LABEL_ALIASES.get(low)
    if hit:
        return hit
    if any(_has_hint(low, h) for h in _REL_NEG_HINTS):
        return CLAIM_OFF_TOPIC
    if any(_has_hint(low, h) for h in _REL_POS_HINTS):
        return CLAIM_DIRECT if (_has_hint(low, "direct") or _has_hint(low, "直接")) \
            else CLAIM_SUPPORT
    return ""


def partition_claims_by_relevance(claims: list) -> tuple:
    """按相关性标签把断言划成 `(kept, deleted)`。

    只有明确判成 `off_topic` 的才删；`direct` / `support` 与 `""`
    （该条未判定）都保留——与 `partition_claims` 同一 fail-open 口径："没判出来"
    不等于"判出来该删"，删了就是把信息凭白丢掉。
    """
    kept, deleted = [], []
    for c in claims or []:
        (deleted if str(c.get("status") or "") in CLAIM_RELEVANCE_DELETED
         else kept).append(c)
    return kept, deleted


def partition_claims_union(claims: list) -> tuple:
    """**双路判定**用的并集切分：无据 ∪ 离题，命中任一路就删。

    两路同坏时，同一次拆分的每条断言会各拿两份结论——出处落在 `status`
    （`claim_verdict.md`），相关性落在 `rel`（`claim_verdict_relevance.md`）。
    删除集取并集：既有据又离题的内容同样不留（客服答非所问，有出处也没用）。

    口径仍是 fail-open：某一格为 `""`（那一路没判出来）不算命中，不删。只有
    `unsupport` / `off_topic` 这两个明确结论才删。
    """
    kept, deleted = [], []
    for c in claims or []:
        bad = (str(c.get("status") or "") == CLAIM_UNSUPPORTED
               or str(c.get("rel") or "") in CLAIM_RELEVANCE_DELETED)
        (deleted if bad else kept).append(c)
    return kept, deleted


def _delete_cause(c: dict) -> str:
    """这条断言**为什么**进了删除集：`off_topic`（离题）还是 `unsupported`（无出处）。

    离题优先——一条既无据又离题的断言，抢救它的无据内容仍是答非所问，只能整条删。
    单路相关性路径把三档标签落在 `status`（不是 `rel`），故两处都要看。
    """
    if (str(c.get("rel") or "") in CLAIM_RELEVANCE_DELETED
            or str(c.get("status") or "") in CLAIM_RELEVANCE_DELETED):
        return DELETE_CAUSE_OFF_TOPIC
    return DELETE_CAUSE_UNSUPPORTED


@dataclass
class ClaimObs:
    """单条可核验断言。

    拆分只产出 `id` + `text`（判定由逐条判分那一步补 `status` / `reason`）；
    调用点再补 `cs_reply_num`（轮次）。
    """

    id: int = 0
    text: str = ""
    status: str = ""          # support / unsupport（"" = 该条未判定）
    reason: str = ""


@dataclass
class ClaimSupportVerdict:
    """断言支持度核验结果。

    **fail-open 语义 = 空 claims（不产任何信号），不是"全部有据"**。downstream 是
    "有 claim 命中 unsupport 才 emit"，空列表天然静默；绝不能因解析失败伪造 claim。
    这一点与 `HallucinationVerdict` 的 fail-open（默认 faithful）不同——靠
    `parse_ok` 区分"没检测"与"没问题"，否则检测器一直失败会被误读成回答没问题。
    """

    claims: List[dict] = field(default_factory=list)
    n_claims: int = 0
    parse_ok: bool = True
    split_ok: bool = True      # 拆分那一步是否成功（判分失败但拆成功时仍可见断言）
    n_judged: int = 0          # 成功拿到结论的条数（< n_claims 即判分有漏）
    mode: str = "support"      # support / relevance / support+relevance（两路同坏）


class ClaimSupportChecker:
    """断言级检测器：把回复拆成若干 claim，逐条并行判定，再按判定重写。

    两条判定路径**复用同一次拆分**，只换逐条判分的 prompt 与解析器（`mode`）：
    - `mode="support"`（幻觉触发）：判出处，二值 `support` / `unsupport`。
    - `mode="relevance"`（离题触发）：判相关性三档 `direct` / `support` /
      `off_topic`。
    - `mode=("support", "relevance")`（两路同坏）：同一批断言各判一遍，删除集取并集
      （见 `partition_claims_union`）——只重写一次，不走二次重写。

    `check(history, user_input, reply, *, docs, facts, inferred, prev_summary,
    mode)` → `ClaimSupportVerdict`；`repair(...)` → 重写后的正文（`""` = 没改成）。

    **两段式**：`claim_split.md` 拆一次 → 判分 prompt 每条一次（`asyncio.gather`
    并行）。拆与判分开，是为了让判分模型每次只看一条断言；一次给 N 条时模型会互相
    串味（照着上一条给结论），这正是逐条判要解决的问题。代价是 N 次往返，用并行摊平。

    入参是**多路弹药**（照 `AnswerabilityJudge.judge` 的既有范式）：生成时可能以
    docs / facts / 高置信 inferred 任一为依据，只拿 docs 对照会把"用户已确认的事实"
    误判成无据可依（现有 HallucinationChecker 的 `use_docs` 守卫即此毛病）。
    低置信 inferred 先经门控剔除，不作支持依据。**判分用弹药，重写不用**（见 `repair`）。

    fail-open：LLM 异常 / 输出解析不出 JSON → 相应条目缺失或置空状态，不阻断生成。
    """

    def __init__(self, llm: Any, split_prompt_file: str, verdict_prompt_file: str,
                 content_max_len: int = 800, infer_confidence: float = 0.7,
                 # 与 claim_split.md 第 3 节「数量上限」保持一致：改一处要改两处。
                 # 这里只是**截断天花板**（prompt 是软约束，模型偶尔会超），
                 # 不是配额——真按 prompt 走时永远用不到它。
                 max_claims: int = 4, concurrency: int = 6,
                 repair_prompt_file: Optional[str] = None,
                 relevance_prompt_file: Optional[str] = None,
                 quote_check: bool = True):
        self._llm = llm
        self._split_prompt = _load_prompt(split_prompt_file)
        self._verdict_prompt = _load_prompt(verdict_prompt_file)
        self._content_max_len = content_max_len
        self._infer_confidence = infer_confidence
        self._max_claims = max_claims
        self._concurrency = max(1, concurrency)
        # 摘抄核对（见 `evidence_quote_ok`）：出处路径上，判官写 support 却拿不出
        # 依据原句 → 改判 unsupport。关掉即回到"只看 status"的旧行为。
        self._quote_check = quote_check
        # 修复提示词缺失**不能连累核验**：判出处（进而 gen_unsourced 信号）本身仍然有效，
        # 只是不重写。故这里降级成 None 而非抛错/返回 None checker。
        self._repair_prompt = None
        if repair_prompt_file:
            if Path(repair_prompt_file).exists():
                self._repair_prompt = _load_prompt(repair_prompt_file)
            else:
                logger.warning("claim repair prompt not found: %s（本轮起只判不修）",
                               repair_prompt_file)
        # 相关性判分提示词（离题路径用）：缺失只关掉离题路径，幻觉路径照常。
        self._relevance_prompt = None
        if relevance_prompt_file:
            if Path(relevance_prompt_file).exists():
                self._relevance_prompt = _load_prompt(relevance_prompt_file)
            else:
                logger.warning("claim relevance prompt not found: %s（本轮起离题不核验）",
                               relevance_prompt_file)

    def _filter_inferred(self, inferred: list) -> list:
        """推理结论经置信度门控：低于阈值的不能当支持依据。"""
        out = []
        for i in inferred or []:
            conf = _safe_float(i.get("confidence", 0))
            if conf >= self._infer_confidence:
                out.append({"conclusion": i.get("conclusion", ""), "confidence": conf})
        return out

    def _fill(self, template: str, *, history, user_input, reply, hi_inferred,
              docs, facts, prev_summary) -> str:
        return (
            template
            .replace("{history}", history or "（なし）")
            .replace("{message}", user_input or "")
            .replace("{model_response}", reply or "")
            .replace("{knowledge_adopted}",
                     format_docs(docs or [], self._content_max_len) or "（なし）")
            .replace("{confirmed_facts}",
                     _format_facts(facts) if facts else "（なし）")
            .replace("{inferred_conclusions}",
                     json.dumps(hi_inferred, ensure_ascii=False) if hi_inferred else "（なし）")
            .replace("{prev_summary}", prev_summary or "（なし）")
        )

    async def _split(self, *, history, user_input, reply, hi_inferred, docs, facts,
                     prev_summary) -> tuple:
        """拆断言：返回 (claims, ok)。ok=False 表示这一步失败（不产信号）。"""
        prompt = self._fill(self._split_prompt, history=history, user_input=user_input,
                            reply=reply, hi_inferred=hi_inferred, docs=docs,
                            facts=facts, prev_summary=prev_summary)
        try:
            data = _extract_json(await self._llm.chat(prompt, task_tag="claim_split"))
        except Exception as e:  # noqa: BLE001 - fail-open
            logger.warning("claim split failed: %s", e)
            return [], False
        if not isinstance(data, dict) or not isinstance(data.get("claims"), list):
            return [], False
        claims: List[dict] = []
        for i, c in enumerate((data["claims"] or [])[:self._max_claims], 1):
            if not isinstance(c, dict):
                continue
            text = str(c.get("text") or "").strip()
            if not text:
                continue  # 空断言无信息，丢弃
            cid = c.get("id")
            claims.append({"id": cid if isinstance(cid, int) else i, "text": text})
        return claims, True

    async def _judge_one(self, claim: dict, *, history, user_input, reply, hi_inferred,
                         docs, facts, prev_summary, mode: str = "support") -> dict:
        """判单条断言。返回 `{id, text, status, reason}`。

        `mode` 决定用哪套 prompt + 解析器：`support` → 出处（二值）；
        `relevance` → 相关性三档。判定结果一律落在 `status` 字段（对三档来说是标签）。
        单条失败只影响该条（status 留空 → 不产信号），不牵连同批其它断言。

        出处路径上判 support 却抄不出依据原句时，会**多问一次**（见 `_REQUOTE_HINT`），
        分辨"抄懒了"与"确实没出处"；其余情况每次调用只打一次。
        """
        if mode == "relevance":
            template, tag, coerce = self._relevance_prompt, "claim_relevance_verdict", \
                _coerce_relevance_label
        else:
            template, tag, coerce = self._verdict_prompt, "claim_verdict", _coerce_verdict
        row = {"id": claim["id"], "text": claim["text"], "status": "", "reason": ""}
        if template is None:      # 该路径的 prompt 没挂上 → 只拆不判
            return row
        prompt = self._fill(template, history=history, user_input=user_input,
                            reply=reply, hi_inferred=hi_inferred, docs=docs,
                            facts=facts, prev_summary=prev_summary)
        prompt = (prompt
                  .replace("{id}", str(claim["id"]))
                  .replace("{claim}", claim["text"]))
        async def _ask(p: str):
            """一次判分调用。异常 / 非 dict → None（fail-open：该条不产信号）。"""
            try:
                d = _extract_json(await self._llm.chat(p, task_tag=tag))
            except Exception as e:  # noqa: BLE001 - fail-open：该条不产信号
                logger.warning("claim %s verdict failed (id=%s): %s", mode, claim["id"], e)
                return None
            return d if isinstance(d, dict) else None

        def _status_of(d: dict) -> str:
            """字段名容错：两条路径各用自己的字段（出处=`status`，相关性=`relevance`），
            但也吃下对方的名字，免得改了 prompt 就静默失判。"""
            if mode == "relevance":
                raw = d.get("relevance")
                if raw is None:
                    raw = d.get("label")
                if raw is None:
                    raw = d.get("status")
            else:
                raw = d.get("status")
                if raw is None:
                    raw = d.get("label")
            return coerce(raw)

        data = await _ask(prompt)
        if data is None:
            return row
        row["status"] = _status_of(data)
        row["reason"] = str(data.get("reason") or "").strip()
        # 摘抄核对（仅出处路径）：见 `evidence_quote_ok` 的模块注释。
        # 字段**缺失** → 不动判（fail-open）；字段在、`status=support`、却拿不出
        # 依据里的原句 → 自相矛盾（判官要么概括了依据没有的规则，要么弱化改写了
        # 断言）→ 先**重问一次**分辨成因，见 `_REQUOTE_HINT`。
        if mode != "relevance" and self._quote_check and "evidence_quote" in data:
            row["evidence_quote"] = str(data.get("evidence_quote") or "").strip()
            if row["status"] == CLAIM_SUPPORTED:
                evidence = format_docs(docs or [], self._content_max_len)
                if facts:
                    evidence += "\n" + _format_facts(facts)
                if not evidence_quote_ok(data.get("evidence_quote"), evidence):
                    retry = await _ask(prompt + _REQUOTE_HINT)
                    if (retry is not None
                            and _status_of(retry) == CLAIM_SUPPORTED
                            and evidence_quote_ok(retry.get("evidence_quote"), evidence)):
                        # (a) 判对了、只是抄错 → 用补出的原句维持 support
                        row["evidence_quote"] = str(
                            retry.get("evidence_quote") or "").strip()
                        row["reason"] = str(retry.get("reason") or "").strip()
                    else:
                        # (b) 重问仍补不出原句 → 确认无出处
                        row["status"] = CLAIM_UNSUPPORTED
                        row["reason"] = ("摘抄核对：判 support 但重问后仍抄不出依据原句"
                                         f"（{row['evidence_quote'][:40] or '空'}）")
        return row

    async def check(self, history, user_input: str, reply: str, *,
                    docs: list, facts: list, inferred: list,
                    prev_summary: str = "", mode="support") -> ClaimSupportVerdict:
        """拆**一次**断言，对每条跑 `mode` 指定的那几套判定。

        `mode` 收单个字符串（`"support"` / `"relevance"`，走一路）或一组
        （`("support", "relevance")`，两路同坏时用）。**多路共用同一次拆分**是刻意的：
        分两次调 `check` 会各拆一遍，而链路是 LLM（同一答案两次拆分未必一致），
        id/粒度对不齐就没法合并删除集。

        多路时每条断言出两份结论——出处落 `status`、相关性落 `rel`（理由各落
        `reason` / `rel_reason`），由调用点用 `partition_claims_union` 取并集。
        """
        modes = [mode] if isinstance(mode, str) else list(mode)
        single = len(modes) == 1
        hi_inferred = self._filter_inferred(inferred)
        base = dict(history=history, user_input=user_input, reply=reply,
                    hi_inferred=hi_inferred, docs=docs, facts=facts,
                    prev_summary=prev_summary)
        claims, split_ok = await self._split(**base)
        if not claims:
            return ClaimSupportVerdict(claims=[], n_claims=0, parse_ok=split_ok,
                                       split_ok=split_ok, mode="+".join(modes))
        # 逐条并行判：分批以尊重 concurrency（断言上限 4，通常一批跑完）。
        # 多路时把 (断言, 路) 摊平成一张任务表——信号量卡的是**调用**数，
        # 套在断言外层会让某条断言串行等两路，白白拖长尾。
        sem = asyncio.Semaphore(self._concurrency)

        async def _one(c, m):
            async with sem:
                return await self._judge_one(c, mode=m, **base)

        tasks = [(i, m) for i in range(len(claims)) for m in modes]
        results = await asyncio.gather(*(_one(claims[i], m) for i, m in tasks))
        judged = [dict(c) for c in claims]
        # 结论落哪个字段：**单路一律 `status`**（相关性标签也落这里，调用点按 mode
        # 选 partition）；双路才按路分——出处 `status` / 相关性 `rel`（`_MODE_FIELDS`）。
        # `n_judged` 必须用**同一套键**：单路相关性落的是 `status` 而不是 `rel`，
        # 照 `_MODE_FIELDS` 查会永远查空 → 离题路径 `n_judged=0 / parse_ok=False` 恒错。
        def _land_fields(m: str):
            return ("status", "reason") if single else _MODE_FIELDS.get(m, ("status", "reason"))

        for (i, m), r in zip(tasks, results):
            if single:
                judged[i].update(r)          # 单路：结论照旧落 status / reason
            else:
                key, rkey = _land_fields(m)
                judged[i][key] = r.get("status") or ""
                judged[i][rkey] = r.get("reason") or ""
        # 多路要**每一路都判出来**才算这条判全；缺任一路即视为有漏（fail-open 留）
        n_judged = sum(1 for r in judged
                       if all(r.get(_land_fields(m)[0]) for m in modes))
        return ClaimSupportVerdict(
            claims=judged, n_claims=len(judged),
            parse_ok=split_ok and n_judged == len(judged),
            split_ok=split_ok, n_judged=n_judged, mode="+".join(modes))

    async def repair(self, history, user_input: str, reply: str, *,
                     kept: list, deleted: list, prev_summary: str = "",
                     docs: Optional[list] = None) -> str:
        """按 keep/delete 重写回复，返回重写后的正文。

        两条判定路径（出处 / 相关性）**共用这个重写**，删除集里每条带 `cause` 说明为什么删：
        - `cause=unsupported`（无出处）→ 交修复模型据判官的 `reason` 逐条定**最小删改**
          （只去掉无据的那一片段、保留有据部分）还是**整条删**（整条都无据时）。
        - `cause=off_topic`（离题）→ 整条删。改成切题等于**加信息**，与减法是两回事。

        **弹药可选**（`docs`，渲染进 `claim_repair.md` 的 `{knowledge_adopted}`）：
        - **给了**（非空）：`unsupported` 的断言先查候选知识——查得到正确写法就**改表述**
          保留该断言（逻辑/条件/措辞/取值都按知识改准），查不到才整条删。改的**只准是
          同一条断言**，仍不许把别的断言搬进来（"改表述，不补内容"）。`off_topic` 不受
          弹药影响，照样整条删。
        - **没给**（空 / None）：退回纯减法——`reason` 只指出哪一片段站不住时做最小删改，
          其余整条删。这条路径的行为与加弹药前**逐字一致**。

        调用点决定给不给弹药：目前**只有幻觉判官触发的那次修复给**（判它错的是"回复用了
        知识外的内容/说偏了"，正好是弹药能修的），断言层自己判出的 unsupport 不给。

        `""` = 这次没改成（无可删 / 提示词没挂上 / LLM 异常 / 模型吐空）。
        调用点必须把"没改成"与"改出来了但二次质检没过"**分开处理**：前者保留原回复，
        后者才走兜底。混起来就会出现"提示词没挂上 → 好答案被换成兜底话术"的静默事故。

        断言的 `text` 语言不限（`claim_split.md` 明说中文或日语均可），所以"删掉第 2 条"
        对不上答案里的任何子串，只能重写，不能做字符串删除。
        """
        if self._repair_prompt is None or not deleted:
            return ""
        # 弹药为空时 `{knowledge_adopted}` 会渲染成空数组 "[]"（`format_docs([])` 非空串，
        # 兜不到 "（なし）"），提示词两种写法都当"无弹药"处理。行为与加弹药前一致。
        prompt = (self._fill(self._repair_prompt, history=history, user_input=user_input,
                             reply=reply, hi_inferred=[], docs=docs or [], facts=[],
                             prev_summary=prev_summary)
                  .replace("{kept_claims}", _fmt_claims(kept))
                  .replace("{deleted_claims}", _fmt_claims(deleted, detail=True)))
        try:
            return str(await self._llm.chat(prompt, task_tag="claim_repair") or "").strip()
        except Exception as e:  # noqa: BLE001 - fail-open：没改成，调用点保留原回复
            logger.warning("claim repair failed: %s", e)
            return ""


# ══════════════════════════════════════════════════════════════════════
# Answerability Card：综合弹药判分 + 弹药选择（生成前，单次 LLM）
# ══════════════════════════════════════════════════════════════════════
# 第二阶段核心：把二元 KC 升级为多维判分卡，评估对象从"检索文档"扩展为
# "综合弹药"（检索文档 + facts + 高置信 inferred + 补召回文档）。判分卡顺带
# 产出"本轮该用哪些弹药"（use_docs/use_facts/use_inferred/use_history），
# 与完备性判断复用同一次 LLM 调用——零额外开销（弹药选择与判分同源）。

@dataclass
class AnswerabilityCard:
    """综合弹药判分卡（生成前）：多维评估 + 弹药选择。

    替代二元 `KnowledgeVerdict`，是策略路由（不完备时）与弹药注入（完备时）的
    共同依据。`is_complete` 兼容原 KC 接口。

    弹药裁剪**只在不完备侧生效**：完备卡的 `use_docs/use_facts/use_history` 由
    `__post_init__` 强制为 true（见该方法的理由），`use_inferred` 例外（置信度门控）。
    """

    # ---- 多维评估 ----
    coverage: str = "none"        # full / partial / none（综合弹药对问题的覆盖）
    relevance: str = "off"        # high / low / off（综合弹药与问题的相关性）
    conflict: str = "none"        # none / mild / severe（弹药之间是否冲突）
    missing_prereq: list = field(default_factory=list)  # 仍缺的前提（清单）
    confidence: float = 0.0       # 综合可答置信度 0–1
    is_complete: bool = False     # 兼容原 KC：综合弹药是否足以回答
    reason: str = ""
    defect_type: str = ""         # 缺陷类型（供下一轮解决判定 + 慢思考补召回）
    gap_tags: list = field(default_factory=list)        # 具体缺口标签
    # ---- 弹药选择（本轮回答该依据哪些类型的弹药，按 query 特点选定）----
    use_docs: bool = True         # 检索文档（事实性知识，有出处）
    use_facts: bool = False       # 已确认事实（用户已确认，可信度高）
    use_inferred: bool = False    # 高置信推理结论（带置信度，可信度中）
    use_history: bool = False     # 对话历史/摘要（上下文类问题的主依据）
    parse_ok: bool = True
    # ---- simple_kc 专属（answerabilitycard 链路恒为空，不参与其余组件）----
    retrieval_query: list = field(default_factory=list)  # 不完备时的补检索 query（≤2）

    def __post_init__(self) -> None:
        """不变量：完备 ⇒ 弹药全开（docs / facts / history）。

        判「回答可能」就意味着这些弹药合起来足够作答，再按 query 特点去裁剪只会把
        生成侧的可用依据削窄——实测 97 张完备卡里 73 张被判 `use_facts=false`，
        条件事实纠正不了无条件的通用条（同 `_force_facts_for_condition` 那类病灶）。

        `use_inferred` **不在此列**：它另有置信度门控要守，不能一并放开。
        因此「`is_complete=true` 且 docs/facts/history 有 false」的卡不可构造；
        `dataclasses.replace()` 也经这里（cdbr 增量再判把不完备改判完备时同样生效）。
        """
        if self.is_complete:
            self.use_docs = True
            self.use_facts = True
            self.use_history = True


def _safe_float(v, default=0.0) -> float:
    """安全转 float，非法值兜底（LLM 可能返回非数字字符串）。"""
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _coerce_card(data: Any) -> AnswerabilityCard:
    """把 LLM JSON 规整为 AnswerabilityCard，缺字段补默认、非法值兜底。"""
    if not isinstance(data, dict):
        return AnswerabilityCard(parse_ok=False)
    cov = str(data.get("coverage", "none")).lower()
    if cov not in ("full", "partial", "none"):
        cov = "none"
    rel = str(data.get("relevance", "off")).lower()
    if rel not in ("high", "low", "off"):
        rel = "off"
    conf = str(data.get("conflict", "none")).lower()
    if conf not in ("none", "mild", "severe"):
        conf = "none"
    return AnswerabilityCard(
        coverage=cov,
        relevance=rel,
        conflict=conf,
        missing_prereq=list(data.get("missing_prereq") or []),
        confidence=_safe_float(data.get("confidence", 0.0)),
        is_complete=bool(data.get("is_complete", False)),
        reason=str(data.get("reason", "") or ""),
        defect_type=str(data.get("defect_type", "") or ""),
        gap_tags=list(data.get("gap_tags") or []),
        use_docs=bool(data.get("use_docs", True)),
        use_facts=bool(data.get("use_facts", False)),
        use_inferred=bool(data.get("use_inferred", False)),
        use_history=bool(data.get("use_history", False)),
        parse_ok=True,
    )


class AnswerabilityJudge:
    """综合弹药判分器（生成前）：judge(history, query, ammunition) → AnswerabilityCard。

    评估对象是**综合弹药**（检索文档 + facts + 高置信 inferred + 补召回文档），
    而非仅检索文档。一次 LLM 调用同时产出：多维判分 + 缺陷画像 + 弹药选择标志。
    弹药选择与完备性判断同源（都依赖"query 与各弹药的匹配关系"），零额外 LLM。
    fail-open：LLM 异常 → 默认完备（不阻断生成，与原 KC 一致）。
    """

    def __init__(self, llm: Any, prompt_file: str,
                 infer_confidence: float = 0.7):
        self._llm = llm
        self._prompt = _load_prompt(prompt_file)
        self._infer_confidence = infer_confidence

    def _filter_inferred(self, inferred: list, turn: int) -> list:
        """推理结论经置信度门控：仅保留 ≥阈值 的结论作为综合弹药。"""
        out = []
        for i in inferred or []:
            conf = _safe_float(i.get("confidence", 0))
            if conf >= self._infer_confidence:
                out.append({
                    "conclusion": i.get("conclusion", ""),
                    "confidence": conf,
                })
        return out

    async def judge(self, history, user_input: str, *,
                    docs: list, facts: list, inferred: list,
                    prev_summary: str = "") -> AnswerabilityCard:
        """对综合弹药评估，产出判分卡 + 弹药选择。

        空弹药（无 docs/facts/inferred）直接判不完备，不走 LLM（省调用）。
        """
        hi_inferred = self._filter_inferred(inferred, 0)
        # 空弹药快速出口
        if not docs and not facts and not hi_inferred:
            return AnswerabilityCard(
                is_complete=False, reason="综合弹药为空，无法回答",
                defect_type="empty", gap_tags=["no_knowledge"],
                use_docs=True,
            )
        prompt = (
            self._prompt
            .replace("{history}", format_history(history) or "（なし）")
            .replace("{user_input}", user_input or "")
            .replace("{docs}", format_docs(docs))
            .replace("{confirmed_facts}", _format_facts(facts))
            .replace("{inferred_conclusions}", json.dumps(hi_inferred, ensure_ascii=False) or "[]")
            .replace("{history_summary}", prev_summary or "（なし）")
        )
        try:
            raw = await self._llm.chat(prompt, task_tag="answerability")
            card = _coerce_card(_extract_json(raw))
        except Exception as e:  # noqa: BLE001 - fail-open：默认完备
            logger.warning("AnswerabilityJudge failed: %s", e)
            card = AnswerabilityCard(is_complete=True, parse_ok=False)
        return self._force_facts_for_condition(card, facts)

    @staticmethod
    def _force_facts_for_condition(card: AnswerabilityCard,
                                   facts: list) -> AnswerabilityCard:
        """表内有条件维度事实 → 强制 `use_facts=true`（覆盖判官的裁剪）。

        判官按「純粋な知識照会」把 facts 判成補助（`answerability.md` 弹药选择规则），
        是本类错判的主因：问句里不会出现渠道／国籍字样，判官看不出事实与答案分支的
        关联——q152 的问句既无「WEB」也无「手続き窓口」，判官给 `use_facts=false`，
        于是「手続き窓口=WEB」进不了弹药区，生成侧把无条件的通用条当正解。
        取值的分支改写权在事实这边，故这类事实一律注入，不交给判官裁量。
        """
        if not card.use_facts and has_condition_fact(facts):
            card.use_facts = True
            note = "框架强制 use_facts=true（表内有条件维度事实，见 facts.CONDITION_KEYS）"
            card.reason = f"{card.reason} ／ {note}" if card.reason else note
        return card


def _format_facts(facts: list) -> str:
    """把 facts 格式化为 JSON（key/value），供判分卡 prompt 输入。"""
    items = []
    for f in facts or []:
        items.append({"key": f.get("key", ""), "value": f.get("value", "")})
    return json.dumps(items, ensure_ascii=False) or "[]"


# ══════════════════════════════════════════════════════════════════════
# 知识选择门：KnowledgeSelector（生成前，独立于判分卡）
# ══════════════════════════════════════════════════════════════════════
# 判分卡只回答「弹药够不够答」，不回答「哪几条该给模型看」——完备分支会把首轮
# 检索到的**全部** doc_max 条一起灌进生成 prompt，其中混着跨渠道/跨人群/只沾边
# 话题的条目。本模块补这一刀：与判分卡**并行**发起，从同一份参考知识里挑出
# 与本轮问题＋已确认事实最匹配的 ≤top_k 条，用于替换生成侧那份注入。

@dataclass
class KnowledgeSelection:
    """选择门的产物：选中的文档对象 + 每条的选择理由。

    `docs` / `picked` 都保持 **LLM 给出的优劣序**（最贴合的在前），这就是注入
    生成侧的顺序——不是原检索顺序。别在这里重排：排序即破坏「重排序」本身。

    三个「点名丢弃」的通道，语义不同、各记各的账，都**不许只停在散文里**：
    - `dropped`：与「特别知识」矛盾的条目。实测模型会把「因此排除」写进 `why`、
      却仍把该条留在 `selected` 里——所以这类声明只当**输入**用：`_coerce` 拿它去减
      `selected`，不让散文与 id 列表各说各话。
    - `conflicts`：候选**互相**矛盾时的裁决记录——同一件事有互不相容的几种说法，
      代码按「支持各说法的条目数」定多数、把少数整条排除。模型只负责列出分组
      （谁主张什么），**胜负由代码算**；模型自报的 `kept_id` 只当对照，与票数不符时
      以代码为准并记 `verdict_mismatch`。`conflict_dropped` 是其中**真正从 `selected`
      排掉**的 id。
    - `off_premise`：**前提不符**——用户自述缺 A，而该条回答的是「缺 B 的时候怎么办」。
      与上面两个不同的是这里**多了道摘抄核对**：光声明不算，该条 `cond` 必须**逐字**
      出现在它自己的正文里（`_cond_ok`）才执行排除，否则只记录不排（fail-open）。
      因为「哪条答的是别的前提」是**判断**而不是配置里的既定口径（`dropped` 那条），
      判断可能离谱，得让它可以被核对。
      另有一道**事实命中否决**（`fact_match`）：`cond` 里出现「確認済み事実」的取值
      （如国籍=外国 ↔「外国籍のお客さま」）时，说明该条讲的正是用户这一侧的规则，
      不能按「前提不符」排掉——这类误排正是「外国籍本人確認」条目被判 off_premise 的病灶。
    - `scope_dropped`：**适用人群/渠道不符**。判据是文档自己的措辞：用户已确认的取值
      （国籍、渠道等）在正文里**只出现在转引子句**（「別途」「別の PDF」「該当ページ」
      「ガイドライン」「参照」等）时，说明这条正文把该用户推给了别处，不能把它的要件
      当成本用户的要求——生成侧会把「日本国籍侧清单 + 外国籍は別途参照」里的清单
      原样套到外国籍用户身上。只要有一处实质条款讲该取值就不排。这是代码侧规则
      （见 `_scope_mismatch_reason`），与模型判断无关；被排掉的条目在 meta 里单列。
    - `same_point_dropped`：**同一要点去重**。模型按要点选，每条选中项带 `point`
      标签；同一 `point` 只保留 LLM 优劣序里靠前的那条，后到的记在这里。`point`
      为空视作没声明，不参与去重（兼容旧格式）。
    """

    docs: list = field(default_factory=list)    # 按 LLM 优劣序映射回的原文档对象
    picked: list = field(default_factory=list)  # [{"id","why","cond"}, ...]，与 docs 一一对应
    dropped: list = field(default_factory=list)  # [{"id": int, "why": str}, ...] 模型点名丢弃的
    conflicts: list = field(default_factory=list)         # 已裁决的冲突记录（见 _resolve_conflict）
    conflict_dropped: list = field(default_factory=list)  # 冲突败方里实际被排掉的 id
    off_premise: list = field(default_factory=list)       # 前提不符、经摘抄核对后真被排掉的
    scope_dropped: list = field(default_factory=list)     # 适用人群/渠道不符、代码侧硬排除的
    same_point_dropped: list = field(default_factory=list)  # 同一要点已入选后、代码去重丢掉的
    user_cond: str = ""                         # 模型逐字抄下的、用户自述的缺项
    parse_ok: bool = True                       # 是否所有选中项都合规（有被丢弃的非法项则 False）
    # 选择门**实际看到**的候选条数。候选窗可以比判分窗宽（`selection_pool_top_k` >
    # `main_used_top_k`），此时 `ids` 可能落在判分窗之外；`n_in` 必须按候选窗记账，
    # 否则复盘会误以为「5 条里选出了第 7 条」。手工构造的 selection 可留 0，由调用方兜底。
    n_in: int = 0

    def as_meta(self) -> dict:
        """落 meta 的观测视图（跑批复盘用）。"""
        return {
            "ids": [p["id"] for p in self.picked],
            "why": [p["why"] for p in self.picked],
            "cond": [p.get("cond", "") for p in self.picked],
            "points": [p.get("point", "") for p in self.picked],
            "n_in": self.n_in,
            "n_out": len(self.docs),
            "n_dropped": len(self.dropped),
            "n_conflict_dropped": len(self.conflict_dropped),
            "n_off_premise": len(self.off_premise),
            "n_scope_dropped": len(self.scope_dropped),
            "n_same_point_dropped": len(self.same_point_dropped),
            "same_point_dropped": self.same_point_dropped,
            "conflicts": self.conflicts,
            "off_premise": self.off_premise,
            "scope_dropped": self.scope_dropped,
            "user_cond": self.user_cond,
            "parse_ok": self.parse_ok,
        }


class KnowledgeSelector:
    """知识选择门：参考知识 → 本轮最该用的 ≤top_k 条（生成前，单次 LLM）。

    取舍次序是**先解冲突、再补足到 top_k**（见 `_coerce`）——反过来会把「各说各话」
    的头部留在配额里、把互相印证的重复票削在截断点外，多数票在进冲突层之前就没了。

    `select()` 返回 `None` 即「不裁剪」，调用方原样注入全量——这与没有本模块时
    逐字一致。**fail-open 的方向与判分卡相反**：判分卡异常 → 默认完备（不阻断
    生成），选择门异常/解析失败/无参考知识/一条合法 id 都没有 → 一律 `None`。
    选择门**没有否决权**，坏一次只是退回原状，不会让回答变成空弹药。
    """

    def __init__(self, llm: Any, prompt_file: str, top_k: int = 3,
                 backfill_all: bool = False):
        self._llm = llm
        self._prompt = _load_prompt(prompt_file)
        self._top_k = max(1, int(top_k))
        # 候选全装得下时是否由代码补齐到全量（见 `_coerce`）。缺省关：老调用方行为不变。
        self._backfill_all = bool(backfill_all)

    _MIN_COND_LEN = 4   # 摘抄核对的最小长度：见 `_cond_ok`

    @staticmethod
    def _doc_text(doc: dict, content_max_len: int = 800) -> str:
        """该条在**选择门看到的那份渲染**里的正文（`format_docs_indexed` 的同一口径）。

        核对口径必须与模型看到的一致：模型只能逐字抄它**看得见**的东西，
        拿原文（未截断、future 字段更全）来核对会把「抄对了」判成没抄对。
        """
        return ((doc.get("summary") or doc.get("question") or "")[:200] + " "
                + (doc.get("content") or doc.get("answer") or "").replace("\n", " ")[:content_max_len])

    @staticmethod
    def _doc_content(doc: dict, content_max_len: int = 800) -> str:
        """只取正文（content/answer），不含标题/摘要。

        适用性判断只看正文条款：标题常常是对整类人群的中性概括（「日本人と外国人の
        必要書類」），拿它做人群归属会把转引型条目误判成本人群的实质条款。
        """
        return ((doc.get("content") or doc.get("answer") or "")
                .replace("\n", " ")[:content_max_len])

    @classmethod
    def _cond_ok(cls, cond: str, doc: dict) -> bool:
        """`cond` 是否**逐字**出自该条正文（摘抄核对，比对 `evidence_quote_ok`）。

        模糊匹配只到「忽略空白」这一层：模型抄句子时容易把日文的空格/换行重排，
        但**不许**同义改写——一改写就退化成又一次「判官自述」，无从核对。

        太短的（`_MIN_COND_LEN` 字以下）一律不算：两三个字的泛用语（「場合」「の」）
        在任何一条正文里都必然命中，这样的「核对通过」不携带任何信息，却会换来一次
        真实的排除。`cond_ok=False` 会把它们留在 meta 里，看得见。
        """
        squeezed = "".join((cond or "").split())
        if len(squeezed) < cls._MIN_COND_LEN:
            return False
        return squeezed in "".join(cls._doc_text(doc).split())

    # ── 確認済み事実 → 归属核对 ──────────────────────────────────────
    # 病灶：用户「外国籍・永住権なし・店舗で口座開設」，选择门把
    # 「外国籍のお客さまの本人確認は在留カードまたは特別永住者証明書」判成
    # off_premise（因为 cond 与 user_cond「永住権はない」字面不同）→ 排掉了真正
    # 答本问题的条目。前提不符只应指「缺 A vs 缺 B」；条目讲的是**用户自己所属
    # 人群/渠道**的规则时，必须按事实命中否决排除。
    @staticmethod
    def _fact_terms(facts: list) -> list:
        """把確認済み事実展开成可用于正文核对的字面项。

        除取值本身外只加两种**语言层**派生（外国→外国籍/外国人、日本→日本人），
        不维护业务词表：非人群取值派生出的词（运転免許証人 等）不会命中正文，
        等价于没加。这样同一套代码对国籍、渠道、属性一视同仁。
        """
        terms = []
        for f in facts or []:
            if not isinstance(f, dict):
                continue
            val = str(f.get("value") or "").strip()
            if not val:
                continue
            terms.extend([val, val + "籍", val + "人"])
        out, seen = [], set()
        for t in terms:
            t = "".join(str(t).split())
            if len(t) >= 2 and t not in seen:
                seen.add(t)
                out.append(t)
        return out

    @staticmethod
    def _matches_facts(text: str, terms: list) -> bool:
        """正文/条件短语里是否出现任一确认事实的取值（fail-open：命中即保护）。"""
        squeezed = "".join(str(text or "").split())
        return bool(squeezed) and any(t in squeezed for t in terms)

    # 转引标记：正文对该取值只说明「另见别处」，本身没给出该人群/渠道的实质条款。
    _SCOPE_REDIRECT_MARKERS = (
        "別途", "別の", "別ページ", "別紙", "該当ページ", "ガイドライン",
        "個別", "参照", "PDF", "お問い合わせ",
    )
    _SCOPE_REDIRECT_WINDOW = 40   # 取值字面之后看多远（同一句内）

    @classmethod
    def _term_occurrences(cls, text: str, term: str) -> tuple[int, int]:
        """(该字面出现次数, 其中落在转引子句里的次数)。"""
        total = redirected = start = 0
        while True:
            i = text.find(term, start)
            if i < 0:
                break
            total += 1
            window = text[i:i + len(term) + cls._SCOPE_REDIRECT_WINDOW]
            if any(m in window for m in cls._SCOPE_REDIRECT_MARKERS):
                redirected += 1
            start = i + len(term)
        return total, redirected

    @classmethod
    def _scope_mismatch_reason(cls, doc: dict, facts: list) -> str:
        """适用人群/渠道与已确认事实不符时的排除理由；不适用返回空串。

        判据取自文档自己的措辞，而不是某类业务词表：用户已确认的取值（国籍、
        渠道、属性等）在正文里**只出现在转引子句**（「別途」「別の PDF」
        「該当ページ」「ガイドライン」「参照」等）时，说明这一条的正文把该用户
        推给了别处——典型形态是「日本国籍侧要件清单 + 文末『外国籍は別途 PDF
        参照』」，生成侧却会把清单当通用要件，拼出「外国籍也要印章」的错答。
        反过来，只要有一处实质条款讲该取值（「外国籍のお客さまの本人確認は
        在留カード…」），就说明正文覆盖该人群，不排。
        """
        text = "".join(cls._doc_content(doc).split())
        if not text:
            return ""
        for term in cls._fact_terms(facts):
            total, redirected = cls._term_occurrences(text, term)
            if total and redirected == total:
                return (f"正文对「{term}」只作转引（別途/別ページ/PDF 等），"
                        f"未给出该人群/渠道的实质条款")
        return ""

    @staticmethod
    def _resolve_conflict(item: Any, ranked: dict) -> dict:
        """裁决**一条**冲突声明 → 记录；结构有缺陷只记 `invalid`，**不产生排除集**。

        模型只被要求做它唯一能做对的事：哪个 `slot`（同一件事）、有哪几种 `value`、
        每种由哪几条 `id` 支持。**票数（= 支持条数）与胜负由代码算**——「按出现次数定
        多数」这条口径写在 prompt 里却常年零开火，正是因为原先它只是一句散文。

        `ranked` 是 `selected` 清洗后的 {id: 位次}，两处用：判这条冲突跟本轮取舍有没有
        关系（一条都没进 `selected` → 无所谓排谁），以及**并列时定「更贴合本轮的那个
        说法」**（prompt：取更贴合本轮问题的那条 = 排在 `selected` 更前面的那组）。

        模型自报的 `kept_id` 只当**对照**：与票数不符是常见错法（复述了口径却没用到），
        以代码为准并记 `verdict_mismatch` —— 这样它才是可数的，不是又一次印象。
        """
        slot = str(item.get("slot", "") or "") if isinstance(item, dict) else ""

        def bad(reason: str) -> dict:
            return {"slot": slot, "invalid": reason}

        raw_values = item.get("values") if isinstance(item, dict) else None
        if not isinstance(raw_values, list):
            return bad("values_not_list")
        groups, seen = [], set()
        for g in raw_values:
            if not isinstance(g, dict):
                continue
            ids = []
            for i in (g.get("ids") if isinstance(g.get("ids"), list) else []):
                if isinstance(i, bool) or not isinstance(i, int):
                    continue                      # 非整数号逐条忽略
                if i in seen:
                    # 同一 id 落在两组（或同组重复）→ 说不清它支持哪边，票数也就不可信
                    return bad("id_in_two_groups")
                seen.add(i)
                ids.append(i)
            if ids:
                groups.append({"value": str(g.get("value", "") or ""), "ids": ids})
        if len(groups) < 2:
            return bad("fewer_than_two_sides")

        def first_rank(g: dict) -> float:
            """该说法里最先出现的那条在 `selected` 里的位次；没进 selected 记无限大。"""
            in_sel = [ranked[i] for i in g["ids"] if i in ranked]
            return min(in_sel) if in_sel else float("inf")

        ranks = [first_rank(g) for g in groups]
        if all(r == float("inf") for r in ranks):
            return bad("not_selected")            # 双方都没进 selected → 排谁都不影响本轮

        votes = [len(g["ids"]) for g in groups]
        top = max(votes)
        tied = [n for n, v in enumerate(votes) if v == top]
        win = min(tied, key=lambda n: ranks[n])   # 并列 → 更贴合本轮的那组（同序则取靠前的）
        kept_ids = groups[win]["ids"]
        claimed = item.get("kept_id")
        if isinstance(claimed, bool) or not isinstance(claimed, int):
            claimed = None
        return {
            "slot": slot,
            "values": groups,
            "votes": votes,
            "kept_id": min(kept_ids, key=lambda i: ranked.get(i, float("inf"))),
            "claimed_id": claimed,
            "verdict_mismatch": claimed is not None and claimed not in kept_ids,
            "dropped_ids": [i for n, g in enumerate(groups) if n != win
                            for i in g["ids"] if i in ranked],
            "tie": len(tied) > 1,
        }

    def _resolve_conflicts(self, raw: Any, order: list) -> tuple[list, set]:
        """逐条裁决 `conflicts` → (记录列表, 要排掉的 id 集)。"""
        if not isinstance(raw, list):
            return [], set()
        ranked = {i: n for n, i in enumerate(order)}
        records, drop_ids = [], set()
        for item in raw:
            rec = self._resolve_conflict(item, ranked)
            records.append(rec)
            drop_ids.update(rec.get("dropped_ids") or [])
        return records, drop_ids

    def _coerce(self, data: Any, docs: list, facts: list = ()) -> Optional[KnowledgeSelection]:
        """规整 LLM 输出：位置号必须是 int 且在 `range(len(docs))` 内。

        非法/越界/重复的条目**逐条丢弃**（不因一条坏号作废整次选择）。**顺序原样保留**
        ——本模块的产物是「重排序 + 取舍」，LLM 排在第一位的就该第一个注入生成侧；
        这里再按 id 排一次会把排序抹掉。

        三个「点名丢弃」的通道都**先于截断**生效：
        1. `dropped`：与「特别知识」矛盾。实测模型会一边在 `why` 写「与特别知识冲突，
           因此排除」、一边把该条留在 `selected` 里——散文不算数，点名丢弃的优先。
        2. `conflicts`：候选互相矛盾，代码按票数定多数、排掉少数（`_resolve_conflict`）。
        3. `off_premise`：前提不符（用户缺 A、该条答的是缺 B）。这条**多一道摘抄核对**
           （`_cond_ok`）——判断类声明不像 `dropped` 那样有配置当靠山，得让它可以被核对。
        减完这三批**才**截到 `top_k`。反过来（先按相关度截断再解冲突）会稳定地留下
        「各说各话」的头部、把互相印证的重复票削在截断点外——多数票在进冲突层之前
        就被物理削掉了。

        ⚠️ 因为不知道最终会切到哪，`parse_ok` 现在覆盖**整份** `selected`，
        不再只看到截断点为止。
        """
        if not isinstance(data, dict):
            return None
        # 先收「点名丢弃」的 id：它要参与过滤 selected，必须先于 selected 的循环备好
        dropped: list = []
        raw_dropped = data.get("dropped")
        if isinstance(raw_dropped, list):
            seen_drop = set()
            for item in raw_dropped:
                idx = item.get("id") if isinstance(item, dict) else item
                if isinstance(idx, bool) or not isinstance(idx, int):
                    continue
                if not 0 <= idx < len(docs) or idx in seen_drop:
                    continue
                seen_drop.add(idx)
                why = str(item.get("why", "") or "") if isinstance(item, dict) else ""
                dropped.append({"id": idx, "why": why})
        drop_ids = {d["id"] for d in dropped}

        # 适用人群/渠道硬排除（代码侧，与模型判断无关）：先对全池算好，后面
        # selected / backfill 都按它过滤；宁可少注入，也不能把别的人群的要件
        # 当成用户的要求交给生成侧。
        scope_dropped = []
        for idx, doc in enumerate(docs):
            reason = self._scope_mismatch_reason(doc, facts)
            if reason:
                scope_dropped.append({"id": idx, "why": reason})
        scope_ids = {d["id"] for d in scope_dropped}

        # selected 先整体清洗成 order（保持 LLM 优劣序）；过滤与截断都留到最后
        raw = data.get("selected")
        if not isinstance(raw, list):
            return None
        order, why_of, cond_of, point_of, seen, bad = [], {}, {}, {}, set(), False
        for item in raw:
            idx = item.get("id") if isinstance(item, dict) else None
            # bool 是 int 子类，先排掉；位置号只认整数
            if isinstance(idx, bool) or not isinstance(idx, int):
                bad = True
                continue
            if not 0 <= idx < len(docs) or idx in seen:
                bad = True
                continue
            seen.add(idx)
            order.append(idx)
            why_of[idx] = str(item.get("why", "") or "")
            cond_of[idx] = str(item.get("cond", "") or "")
            point_of[idx] = str(item.get("point", "") or "").strip()

        # 冲突裁决：模型的声明只当输入，胜负由代码按票数算
        conflicts, conflict_drop_ids = self._resolve_conflicts(data.get("conflicts"), order)

        # 前提不符：声明 + **摘抄核对**——`cond` 逐字出自该条正文才执行排除；
        # 且 `cond` 命中确认事实（讲的是用户自己所属人群/渠道）时否决排除。
        user_cond = data.get("user_cond")
        user_cond = user_cond.strip() if isinstance(user_cond, str) else ""
        fact_terms = self._fact_terms(facts)
        off_premise, off_ids = [], set()
        if isinstance(data.get("off_premise"), list):
            seen_off = set()
            for item in data["off_premise"]:
                idx = item.get("id") if isinstance(item, dict) else item
                if isinstance(idx, bool) or not isinstance(idx, int):
                    continue
                if not 0 <= idx < len(docs) or idx in seen_off:
                    continue
                seen_off.add(idx)
                cond = item.get("cond", "") if isinstance(item, dict) else ""
                cond = cond.strip() if isinstance(cond, str) else ""
                ok = self._cond_ok(cond, docs[idx])
                # 事实命中：cond 或该条正文里出现用户的确认取值（如「外国籍」），
                # 说明它答的正是用户这一侧，不能以「前提不符」排掉。
                fact_match = self._matches_facts(
                    cond or self._doc_text(docs[idx]), fact_terms)
                off_premise.append({
                    "id": idx, "cond": cond,
                    "why": str(item.get("why", "") or "") if isinstance(item, dict) else "",
                    "cond_ok": ok,
                    "fact_match": fact_match,
                })
                if ok and not fact_match:
                    off_ids.add(idx)   # 抄不出处 / 命中确认事实的，一律不排，只留痕

        picked, same_point_dropped = [], []
        point_seen = {}           # point 标签 → 首次占用它的 id
        for idx in order:
            if (idx in drop_ids or idx in conflict_drop_ids or idx in off_ids
                    or idx in scope_ids):
                continue          # 四个通道里点名要丢的，不因同时也列进 selected 就留下
            point = point_of.get(idx, "")
            # 同一要点只留最完备的一条：模型按「要点」选，`point` 相同的后到者丢掉。
            # `point` 为空视作「没声明要点」，不参与去重（fail-open，兼容旧格式/手写用例）。
            if point:
                if point in point_seen:
                    same_point_dropped.append({
                        "id": idx, "point": point,
                        "kept_id": point_seen[point],
                        "why": why_of.get(idx, "")})
                    continue
                point_seen[point] = idx
            picked.append({"id": idx, "point": point,
                           "why": why_of.get(idx, ""),
                           "cond": cond_of.get(idx, "")})
            if len(picked) >= self._top_k:
                break
        # 名额装得下全部未被排除的候选时，**补齐到全量**（`backfill_all`，缺省关）：
        # 此时没有取舍余地，模型的「少选」只会让生成侧缺一条必备信息（实测同一份候选在
        # temperature=0 下也会随机漏选一条，prompt 写「必须全选」也压不住）。补进来的是
        # 模型没点名的条目，排在已选之后；`why`/`cond` 留空（没做前提声明，不触发排除）。
        # 模型**点过名**的（dropped / off_premise / conflicts 里出现过的）不补——即使
        # `cond` 核对没过（未进 off_ids），也尊重它「这条不对」的判断。例外：被
        # `fact_match` 否决的 off_premise 是**代码推翻**了模型的前提判断，可以补。
        if self._backfill_all:
            picked_ids = {p["id"] for p in picked}
            excluded = drop_ids | conflict_drop_ids | off_ids | scope_ids
            allowed = [i for i in range(len(docs)) if i not in excluded]
            if len(allowed) <= self._top_k:
                declared = set(drop_ids) | {
                    r["id"] for r in off_premise if not r.get("fact_match")}
                declared.update(d["id"] for d in same_point_dropped)
                for rec in conflicts:
                    for g in (rec.get("values") or []):
                        declared.update(g.get("ids") or [])
                for idx in allowed:
                    if idx not in picked_ids and idx not in declared:
                        picked.append({"id": idx, "point": "", "why": "", "cond": ""})
                        picked_ids.add(idx)
        # 选择被适用人群过滤清空时**不能退回全量注入**（那正是要把日本国籍侧条目
        # 排除掉的场景）：用同池里未被排除的条目按检索序兜底，仍为空才 None。
        if not picked and scope_ids:
            for idx in range(len(docs)):
                if (idx in drop_ids or idx in conflict_drop_ids or idx in off_ids
                        or idx in scope_ids):
                    continue
                picked.append({"id": idx, "point": "", "why": "", "cond": ""})
                if len(picked) >= self._top_k:
                    break
        if not picked:
            return None
        return KnowledgeSelection(
            docs=[docs[p["id"]] for p in picked], picked=picked,
            dropped=dropped, conflicts=conflicts,
            conflict_dropped=sorted(conflict_drop_ids),
            off_premise=off_premise, scope_dropped=scope_dropped,
            same_point_dropped=same_point_dropped,
            user_cond=user_cond,
            parse_ok=not bad, n_in=len(docs))

    async def select(self, history, user_input: str, *, docs: list, facts: list,
                     prev_summary: str = "") -> Optional[KnowledgeSelection]:
        """挑出最该注入生成侧的 ≤top_k 条；任何不确定都返回 None（不裁剪）。"""
        if not docs:
            return None                      # 无参考知识 → 无从裁起，也不发 LLM
        prompt = (
            self._prompt
            .replace("{history}", format_history(history) or "（なし）")
            .replace("{user_input}", user_input or "")
            .replace("{docs}", format_docs_indexed(docs))
            .replace("{confirmed_facts}", _format_facts(facts))
            .replace("{history_summary}", prev_summary or "（なし）")
            .replace("{max_count}", str(self._top_k))
        )
        try:
            raw = await self._llm.chat(prompt, task_tag="knowledge_select")
            return self._coerce(_extract_json(raw), docs, facts)
        except Exception as e:  # noqa: BLE001 - fail-open：不裁剪（注入全量）
            logger.warning("KnowledgeSelector failed: %s", e)
            return None


# ══════════════════════════════════════════════════════════════════════
# 工厂
# ══════════════════════════════════════════════════════════════════════

def create_quality_judges(config: dict, llm: Any):
    """从 config["quality"] 创建 (KnowledgeCompleter, RelevanceChecker)。

    enable_judge=False 时返回 (None, None)（Talker 跳过质检）。
    enable_relevance=False（缺省 True）→ 只关相关性判官（生成后「答非所问」检查），
    返回 (kc, None)；完备性判分（KC / 判分卡 / simple_kc）不受此开关影响。
    """
    quality = config.get("quality") or {}
    if not quality.get("enable_judge", False):
        return None, None
    kc = KnowledgeCompleter(
        llm,
        quality.get("knowledge_complete_prompt_file")
        or "examples/tsb_conv/prompts/talker/knowledge_complete.md",
    )
    relevance = None
    if quality.get("enable_relevance", True):
        relevance = RelevanceChecker(
            llm,
            quality.get("relevance_system_file")
            or "examples/tsb_conv/prompts/talker/relevance_system.md",
            quality.get("relevance_user_file")
            or "examples/tsb_conv/prompts/talker/relevance_user.md",
        )
    else:
        logger.info("相关性判官未装配（quality.enable_relevance=false）：生成后不做答非所问检查")
    return kc, relevance


def _resolve_llm_key(config: dict, default_llm: Any, key_name: str,
                     label: str) -> Any:
    """`quality.<key_name>` 指到别的顶层块就另建一个 LLM 客户端，否则用 `default_llm`。

    缺省（或显式写 `"llm"`）→ 直接用调用方传来的 `default_llm`，不另建客户端。
    指到不存在的块 → 告警并退回 `default_llm`（不让一个笔误把链路建不起来）。
    """
    quality = config.get("quality") or {}
    key = quality.get(key_name) or "llm"
    if key == "llm":
        return default_llm
    block = config.get(key)
    if not block:
        logger.warning("%s=%r 不在 config 中（%s退回默认 LLM）", key_name, key, label)
        return default_llm
    from kare.tool import create_llm
    llm = create_llm(block)
    logger.info("%s LLM: %s (%s)", label, key,
                block.get("model_id") or block.get("model_name") or "<unset>")
    return llm


def _resolve_hallucination_llm(config: dict, default_llm: Any) -> Any:
    """幻觉判官用哪个 LLM：`quality.hallucination_llm_key` 指到别的顶层块就另建一个。

    指到 `"llm_bedrock"`（AWS Bedrock `deepseek.v3-v1:0` = DeepSeek-V3.1）这类块时，
    只影响幻觉判官，其余质检器照旧用 `llm`。

    ⚠ 换模型不改 fail-open：Bedrock 走代理，调用失败仍判 faithful、不阻断生成，
    批量跑批时代理不通会**整批静默变成"无幻觉"**。事后筛 `meta.hallucination.parse_ok`
    为 false 的轮次即可捞出这批（启动时另打一行 `幻觉判官 LLM: ...` 进日志便于核对）。
    """
    return _resolve_llm_key(config, default_llm, "hallucination_llm_key", "幻觉判官")


def create_hallucination_checker(config: dict, llm: Any) -> Optional[HallucinationChecker]:
    """从 config["quality"] 创建 HallucinationChecker（生成后的幻觉质检）。

    独立于 `create_quality_judges`（那个返回 2 元组，多处解包，不便加返回值）。
    `enable_judge=False`（未开质检）或 `enable_hallucination=False` → None（不检测）。
    开关缺省为开，故 prompt 文件缺失时只告警并返回 None——不让缺文件升级成
    "整个 talker 建不起来"。

    判官模型可用 `quality.hallucination_llm_key` 单独特换（见
    `_resolve_hallucination_llm`）；缺省即用传入的 `llm`。
    """
    quality = config.get("quality") or {}
    if not quality.get("enable_judge", False):
        return None
    if not quality.get("enable_hallucination", True):
        return None
    prompt_file = (quality.get("hallucination_prompt_file")
                   or "examples/tsb_conv/prompts/talker/hallucination_v3.md")
    if not Path(prompt_file).exists():
        logger.warning("hallucination prompt not found: %s（本轮起跳过幻觉检测）",
                       prompt_file)
        return None
    return HallucinationChecker(_resolve_hallucination_llm(config, llm), prompt_file)


def create_claim_support_checker(config: dict, llm: Any) -> Optional[ClaimSupportChecker]:
    """从 config["quality"] 创建 ClaimSupportChecker（坏 case 的断言级核验 + 修复）。

    同样独立于 `create_quality_judges`（那个返回 2 元组，多处解包）。
    `enable_judge=False`（未开质检）或 `enable_claim_support=False` → None。
    开关缺省为开，故 prompt 文件缺失时只告警并返回 None——不让缺文件升级成
    "整个 talker 建不起来"。两个 prompt（拆分 / 逐条判分）缺一不可。

    修复提示词是**另一回事**：缺了只降级成"只判不修"（`enable_claim_repair=False`
    也走这条路），**不影响**核验与它产出的 `gen_unsourced` 信号，所以不并进 `missing`
    判定、更不返回 None。
    """
    quality = config.get("quality") or {}
    if not quality.get("enable_judge", False):
        return None
    if not quality.get("enable_claim_support", True):
        return None
    split_file = (quality.get("claim_split_prompt_file")
                  or "examples/tsb_conv/prompts/talker/claim_split.md")
    verdict_file = (quality.get("claim_verdict_prompt_file")
                    or "examples/tsb_conv/prompts/talker/claim_verdict.md")
    missing = [p for p in (split_file, verdict_file) if not Path(p).exists()]
    if missing:
        logger.warning("claim_support prompt not found: %s（本轮起跳过断言核验）",
                       missing)
        return None
    repair_file = None
    if quality.get("enable_claim_repair", True):
        repair_file = (quality.get("claim_repair_prompt_file")
                       or "examples/tsb_conv/prompts/talker/claim_repair.md")
    # 相关性判分提示词（离题路径）：缺失不并进 `missing`——它只关掉离题核验，
    # 幻觉路径与 gen_unsourced 信号照常，不该让整条链路建不起来。
    relevance_file = (quality.get("claim_relevance_verdict_prompt_file")
                      or "examples/tsb_conv/prompts/talker/claim_verdict_relevance.md")
    rag = config.get("rag") or {}
    return ClaimSupportChecker(
        llm, split_file, verdict_file,
        content_max_len=int(rag.get("content_max_len", 800)),
        infer_confidence=_safe_float(
            quality.get("claim_support_infer_confidence",
                        rag.get("infer_confidence", 0.7)), 0.7),
        concurrency=int(quality.get("claim_support_concurrency", 6)),
        repair_prompt_file=repair_file,
        relevance_prompt_file=relevance_file,
        quote_check=bool(quality.get("claim_quote_check", True)),
    )


def create_answerability_judge(config: dict, llm: Any,
                               infer_confidence: float = 0.7) -> AnswerabilityJudge:
    """从 config["quality"] 创建 AnswerabilityJudge（第二阶段判分器）。

    prompt 缺省指向 `answerability.md`（综合弹药判分 + 弹药选择）。
    """
    quality = config.get("quality") or {}
    prompt_file = (quality.get("answerability_prompt_file")
                   or "examples/tsb_conv/prompts/talker/answerability.md")
    return AnswerabilityJudge(llm, prompt_file, infer_confidence=infer_confidence)


def create_knowledge_selector(config: dict, llm: Any) -> Optional[KnowledgeSelector]:
    """从 config["quality"] 创建 KnowledgeSelector（生成前的知识选择门）。

    `enable_knowledge_select` **缺省为关**：本模块会改掉注入生成侧的参考知识，
    没显式开启的 config 行为应与未加本模块时逐字一致。四个 smart config
    （config_smart / config_smart_cond / config_smart_cond_v2 / config_smart_light）
    均已显式置 false，需要时在 config 的 quality 段改回 true 开启。
    prompt 文件缺失只告警并返回 None，不让缺文件升级成"整个 talker 建不起来"
    （照 `create_hallucination_checker` 的口径）。

    选择门只在 CDBR（`cdbr.enable=true`）或反思检索（`reflective_retrieval.enable=true`）
    链路有调用点（都在各自轮1 判分卡旁）；只有老链路两节点没有。

    模型可用 `quality.knowledge_select_llm_key` 单独特换；缺省即用传入的 `llm`
    ——与判分卡同源，两边看到的是同一份参考知识、同一个模型的判断。
    """
    quality = config.get("quality") or {}
    if not quality.get("enable_knowledge_select", False):
        return None
    prompt_file = (quality.get("knowledge_select_prompt_file")
                   or "examples/tsb_conv/prompts/talker/knowledge_select.md")
    if not Path(prompt_file).exists():
        logger.warning("knowledge_select prompt not found: %s（本轮起跳过知识选择）",
                       prompt_file)
        return None
    top_k = int(quality.get("knowledge_select_top_k", 3))
    return KnowledgeSelector(
        _resolve_llm_key(config, llm, "knowledge_select_llm_key", "知识选择门"),
        prompt_file, top_k=top_k,
        backfill_all=bool(quality.get("knowledge_select_backfill_all", False)))