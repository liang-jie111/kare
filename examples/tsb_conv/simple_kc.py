"""simple_kc：轻量知识完备性检测 + query 改写/扩展 + 一次并发补召回。

与 `AnswerabilityJudge`（判分卡）的区别：
- 只判断「当前对话上下文 + 本轮召回知识能否**完整回答**用户问题」，不做多维评估、
  不产出弹药选择 `use_*`、不写缺陷画像；
- 完备性判定与检索 query 生成**拆成两个纯模块**：`SimpleKcDetector` 只判
  `is_complete`，`SimpleQueriesDetector` 只基于对话历史与当前 query 做补全/指代消解
  与探索型复合 query 生成（不看召回知识），最多 2 条查询。

组件（全部经 `KcRagTalker` 骨架注入，不覆写流程）：
- `SimpleKcDetector`：`judge(history, query, *, docs)` → `AnswerabilityCard`
  （只填 `is_complete` / `parse_ok` / `reason`，`retrieval_query` 恒为空）；
- `SimpleQueriesDetector`：`detect(history, query)` → `QueriesResult`（1~2 条 query；
  第 1 条必为上下文补全/指代消解后的 query，原 query 已自足时即原 query；第 2 条为
  可选的探索型 query（多个隐含论点合并为 1 条）；异常/解析失败回退原 query）；
- `SimpleReflectiveRetrieval`：queries 检测与主检索**并行启动**；queries 一产出
  即进入补召回准备——`supplement_gate=False`（缺省）立即并发补召回，`True` 时
  等首判确认不完备才打 KG（首判完备轮 KG 零调用）；首判完备则取消整条补召回链；
  不完备则主/补召回去重合并，再**并发**跑 `simple_kc` 与 `simple_incomplete_gen`；
  gen 从发起起最多等 `wait_time` 秒。
  首判不完备时置垫词前缀；
- `SimpleIncompleteExitPolicy`：不完备出口；合并后仍不完备 → 用 gen 结果（超时/空
  结果回固定转人工话术）；无 `simple_reflective`（refl 关闭）时仍用
  `simple_incomplete_gen` prompt 生成；
- `NoMergePolicy`：simple 模式下关闭老链路补召回合并门，保证「主检索结果原样进判分」。

职责边界：模块级只依赖 `kare.core`、标准库与同目录的组件/工具；检索统一走
`talker.retriever`（顶层主检索），不复用反思检索的 `/query_reflect` 端点。
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional

from kare.core import Message, Role, SessionContext, TalkerResult

from examples.tsb_conv.perf_timing import timing_add
from examples.tsb_conv.quality import AnswerabilityCard, format_history
from examples.tsb_conv.talker_components import ExitPolicy, MergePolicy, record_spec_gen
from examples.tsb_conv.utils import extract_json

logger = logging.getLogger(__name__)

# 补检索 query 上限（需求：最多两条）
_MAX_QUERIES = 2

# 垫词（首判不完备时置于最终回复前缀）与转人工兜底话术；均可由配置覆盖。
_DEFAULT_HOLD_MESSAGE = "少々お待ちください。関連資料を確認しております。"
_DEFAULT_HANDOFF_MESSAGE = (
    "大変申し訳ございません。このご質問は私には少し難しいようです。"
    "人工客服にお繋ぎいたします。"
)


# ══════════════════════════════════════════════════════════════════════
# 工具
# ══════════════════════════════════════════════════════════════════════

def _discard(task: Optional[asyncio.Task]) -> None:
    """丢弃一个不再需要的结果任务：消费异常/取消，避免 "Task exception was never
    retrieved"（与 `reflective_retrieval._discard` 同口径）。"""
    if task is None:
        return
    if task.done():
        if not task.cancelled():
            task.exception()
        return
    task.cancel()
    task.add_done_callback(
        lambda t: t.exception() if not t.cancelled() else None)


def _discard_spec(spec, meta: Optional[dict] = None, fallback: str = "") -> None:
    """弃用完备生成抢跑句柄：记账（fallback=弃用原因）+ 取消任务。

    判分不完备时调用——抢跑生成白跑一次（token 如实计入本轮 rag），行为不变。
    """
    if spec is None:
        return
    spec.fallback = fallback
    record_spec_gen(meta, spec)
    _discard(spec.task)


async def _settle_select(task: Optional[asyncio.Task]) -> Optional[Any]:
    """汇合知识选择门结果（与 `reflective_retrieval._settle_select` 同口径）。

    选择门不是主链路必需品：异常/取消一律 `None`（= 不裁剪、注入全量），绝不把
    异常抛进 simple_kc 主流程。
    """
    if task is None:
        return None
    try:
        return await asyncio.shield(task)
    except BaseException:  # noqa: BLE001 - 含 CancelledError
        return None

def _load_prompt(path: str) -> str:
    """读取 prompt 模板；缺失 fail-fast（simple_kc 是主判分，不能静默降级）。"""
    p = Path(path)
    if not p.exists():
        raise ValueError(f"simple_kc prompt 文件不存在: {path}")
    return p.read_text(encoding="utf-8")


def _format_knowledges(docs: list, content_max_len: int = 800) -> str:
    """知识列表 → JSON；`content_max_len<=0` 表示正文不截断。"""
    items = []
    for d in docs or []:
        content = (d.get("content") or d.get("answer") or "").replace("\n", " ")
        if content_max_len > 0:
            content = content[:content_max_len]
        items.append({
            "knowledge_id": d.get("knowledge_id") or d.get("id") or "",
            "summary": (d.get("summary") or d.get("question") or "")[:200],
            "content": content,
        })
    return json.dumps(items, ensure_ascii=False)


def _as_bool(v: Any) -> bool:
    """LLM 输出宽松转 bool（"false"/"no"/"0" 不能被 bool() 当成 True）。"""
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "yes", "はい")
    return bool(v)


def _norm_queries(data: Any, cap: int = _MAX_QUERIES) -> List[str]:
    """检索 query 归一：只取字符串、去空白、去重保序、截断到 `cap` 条。"""
    out: List[str] = []
    seen: set = set()
    if not isinstance(data, (list, tuple)):
        return out
    for x in data:
        s = str(x or "").strip()
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
        if len(out) >= cap:
            break
    return out


def _doc_key(d: dict) -> str:
    return str(d.get("knowledge_id") or d.get("id") or d.get("question") or "")


def _merge_docs(docs: list, extra: list) -> list:
    """按 `knowledge_id/id/question` 去重、保序合并（主检索在前，补检索在后）。"""
    out = list(docs or [])
    seen = {_doc_key(d) for d in out if _doc_key(d)}
    for d in extra or []:
        key = _doc_key(d)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(d)
    return out


def _build_simple_incomplete_prompt(template: str, ctx: SessionContext, query: str,
                                    docs: list, content_max_len: int) -> str:
    """渲染不完备生成模板（{history}/{user_input}/{docs}）；空模板返回空串。"""
    if not template:
        return ""
    return (
        template
        .replace("{history}", format_history(tuple(ctx.history)) or "（なし）")
        .replace("{user_input}", query or "")
        .replace("{docs}", _format_knowledges(docs, content_max_len))
    )


# ══════════════════════════════════════════════════════════════════════
# 检测：KC 完备性（只判能否作答） / 检索 query 改写与扩展
# ══════════════════════════════════════════════════════════════════════

@dataclass
class QueriesResult:
    """query 改写/扩展结果。

    `queries[0]` 是上下文补全/指代消解后的 query（原 query 已自足时就是原 query），
    `queries[1]`（可选）是探索型 query（多个隐含论点合并为 1 条）。
    检测器成功时恒非空；仅在 user_input 为空等
    无法构造 query 的情况下才可能为空（调用方仍按「无补召回」兜底）。
    """

    queries: List[str]
    parse_ok: bool = True
    reason: str = ""


class SimpleKcDetector:
    """轻量完备性检测器（纯 KC 判定，不产出检索 query）。

    `judge(history, user_input, *, docs)` → `AnswerabilityCard`：
    - 只填 `is_complete` / `parse_ok` / `reason`，`retrieval_query` 恒为空
      （检索 query 由 `SimpleQueriesDetector` 产出）；
    - LLM 异常 / JSON 解析失败 ⇒ fail-open 判完备（`parse_ok=false`），与
      `AnswerabilityJudge` 口径一致。
    """

    def __init__(self, llm: Any, prompt_file: str, content_max_len: int = 800):
        self._llm = llm
        self._prompt = _load_prompt(prompt_file)
        self._content_max_len = int(content_max_len)

    def build_prompt(self, history, user_input: str, docs: list) -> str:
        """拼检测 prompt（公开方法便于单测与排查）。"""
        return (
            self._prompt
            .replace("{history}", format_history(tuple(history)) or "（なし）")
            .replace("{user_input}", user_input or "")
            .replace("{docs}", _format_knowledges(docs, self._content_max_len))
        )

    async def judge(self, history, user_input: str, *, docs: list,
                    **_ignored) -> AnswerabilityCard:
        """`**_ignored` 吸收 facts/inferred/prev_summary 等骨架统一传参。"""
        prompt = self.build_prompt(history, user_input, docs)
        try:
            raw = await self._llm.chat(prompt, task_tag="simple_kc")
        except Exception as e:  # noqa: BLE001 - fail-open：不阻断生成
            logger.warning("SimpleKcDetector LLM 调用失败（按完备处理）: %s", e)
            return AnswerabilityCard(is_complete=True, parse_ok=False,
                                     reason=f"llm_error: {type(e).__name__}")
        data = extract_json(raw)
        if not isinstance(data, dict):
            logger.warning("SimpleKcDetector 输出无法解析（按完备处理）: %r", raw)
            return AnswerabilityCard(is_complete=True, parse_ok=False,
                                     reason="parse_fail")
        return AnswerabilityCard(
            is_complete=_as_bool(data.get("is_complete", False)),
            parse_ok=True,
            reason=str(data.get("reason") or ""),
        )


class SimpleQueriesDetector:
    """检索 query 改写/扩展器（不判完备，也不看召回知识）。

    `detect(history, user_input)` → `QueriesResult`：
    - 第 1 条（必有）：结合对话历史做上下文补全与指代消解后的检索 query；
      原 query 已自足时即原 query 本身；
    - 第 2 条（可选）：基于对话历史与当前 query 抽出的**多个**隐含论点，
      合并成的 1 条探索型 query（不按论点拆分查询）；优先覆盖条件分岐/例外、
      期限/有效期、替代方案、追加材料等四类论题，且不得是第 1 条的近义改写；
    - 最多 2 条（`_norm_queries` 去重、保序、截断）；
    - LLM 异常 / 解析失败 / 模型返回空列表：回退为「原 query 一条」，保证补召回
      链始终有可检索的 query（原 query 已自足时与主检索同一 query，调用方会跳过
      重复召回）。
    """

    def __init__(self, llm: Any, prompt_file: str):
        self._llm = llm
        self._prompt = _load_prompt(prompt_file)

    def build_prompt(self, history, user_input: str) -> str:
        """只注入对话历史与当前 query（不看召回知识）。"""
        return (
            self._prompt
            .replace("{history}", format_history(tuple(history)) or "（なし）")
            .replace("{user_input}", user_input or "")
        )

    async def detect(self, history, user_input: str, **_ignored) -> QueriesResult:
        prompt = self.build_prompt(history, user_input)
        fallback = _norm_queries([user_input])        # 原 query 一条（空输入时为空）
        try:
            raw = await self._llm.chat(prompt, task_tag="queries")
        except Exception as e:  # noqa: BLE001 - fail-open：回退原 query
            logger.warning("SimpleQueriesDetector LLM 调用失败（回退原 query）: %s", e)
            return QueriesResult(queries=fallback, parse_ok=False,
                                 reason=f"llm_error: {type(e).__name__}")
        data = extract_json(raw)
        if not isinstance(data, dict):
            logger.warning("SimpleQueriesDetector 输出无法解析（回退原 query）: %r", raw)
            return QueriesResult(queries=fallback, parse_ok=False, reason="parse_fail")
        # 第 1 条必有：模型返回空列表时回退原 query（原 query 已自足即原 query）
        return QueriesResult(
            queries=_norm_queries(data.get("queries")) or fallback,
            parse_ok=True,
            reason=str(data.get("reason") or ""),
        )


# ══════════════════════════════════════════════════════════════════════
# 检索：queries∥主检索 → 首判 → 补召回 → 合并 → KC∥gen
# ══════════════════════════════════════════════════════════════════════

@dataclass
class SimpleOutcome:
    """`SimpleReflectiveRetrieval` 输出；字段与 `ReflectiveRetrievalOutcome` 同形。

    `spec_gen`：完备生成抢跑句柄（`speculative_gen=True` 才可能非 None）——
    首判/复判旁发起的主生成任务，判分完备由骨架 `_respond_complete` 守门消费，
    不完备已在本模块就地弃用并记账。
    """

    docs: list
    card: Optional[Any] = None
    judged: bool = False
    message_prefix: str = ""
    selection: Optional[Any] = None
    spec_gen: Optional[Any] = None


class SimpleReflectiveRetrieval:
    """简单补召回：queries 检测∥主检索 → 首判 → 一次并发补召回 → KC∥gen。

    - 主检索与补检索都走 `retriever`（缺省 `talker.retriever`，即顶层主检索）；
    - `SimpleQueriesDetector` 只依赖对话历史与当前 query，故与主检索同时启动；
      queries 一产出即进入补召回准备，是否立即打 KG 由 `supplement_gate` 决定：
      - `supplement_gate=False`（缺省，历史行为）：queries 一产出**立即**并发补召回，
        不等首判——首判完备的轮次若 detect 抢跑（实测 ~10% 完备轮）会白打 KG；
      - `supplement_gate=True`（P0-2-2）：补召回等首判**确认不完备**才出发（首判
        完备则整条 q_task 被取消，KG 零调用）；detect 仍与主检索并行，不完备轮
        补召回至多推迟「首判完成 − detect 完成」（实测 p50 ≈ 0.17s）；
    - 首判 `is_complete=true` ⇒ 取消 queries 检测与在途补召回；
    - 首判不完备 ⇒ 主召回 ∪ 补召回按 key 去重合并（不按 `doc_max` 截断），
      并发跑 `simple_kc`（合并集复判）与 `simple_incomplete_gen`；
      补召回固定一轮，不受 `retry_times` 影响；
    - gen 从 task 创建时刻起累计最多等 `wait_time` 秒；超时/空结果由出口回固定话术；
    - `message_prefix`：首判不完备即置垫词，后续三条路径（复判完备/gen 回复/超时）
      都保留，由骨架拼到最终回复；
    - **知识选择门**与首判/复判并发（候选集 = 该次判分卡同一份 docs）：哪一轮判完备
      就收哪一轮的结果放进 `SimpleOutcome.selection`，供骨架收窄生成侧注入；判不完备
      的那一轮就地丢弃并记 `meta["knowledge_select"]={"skipped": ...}`（fail-open：
      选择门异常 → None = 注入全量）。
    - **完备生成抢跑**（`speculative_gen=True`）：docs/合并集就绪即在首判/复判旁
      并行发起主生成（`talker.launch_spec_gen`，P1-6 起含 facts 抢跑：发射点
      快照旧表起跑、表变任务体内取消重发，不等 facts LLM）；判分完备 → 句柄随
      `SimpleOutcome.spec_gen` 交骨架守门消费（prompt 逐字相等才用），不完备 →
      就地弃用记账（`meta["spec_gen"]`）。生成输入不依赖判分卡，抢跑与串行
      逻辑等价；缺省 False = 历史串行行为。
    """

    def __init__(self, retriever: Any = None, *, queries_detector: Any,
                 gen_prompt_template: str = "", wait_time: float = 3.0,
                 top_k: int = 5, hold_message: str = "",
                 selection_pool_top_k: Optional[int] = None,
                 supplement_gate: bool = False,
                 speculative_gen: bool = False):
        self._retriever = retriever
        self._queries_detector = queries_detector
        self._gen_prompt_template = str(gen_prompt_template or "")
        self._wait_time = max(0.0, float(wait_time))
        self._top_k = max(1, int(top_k))
        self._hold_message = str(hold_message or _DEFAULT_HOLD_MESSAGE)
        # 补召回闸门（P0-2-2）：True = 补召回 HTTP 等首判确认不完备才出发，
        # 完备轮白打的 KG 调用归零；缺省 False = 历史行为（queries 一产出即打）。
        self._supplement_gate = bool(supplement_gate)
        # 完备生成抢跑：True = docs 就绪即在首判/复判旁并行发起主生成
        # （`talker.launch_spec_gen`），判分完备由骨架守门消费（prompt 逐字
        # 相等才用），不完备就地弃用（白跑一次生成，只计成本不改行为）；
        # 缺省 False = 历史串行行为。
        self._speculative_gen = bool(speculative_gen)
        # 选择门的候选窗：None = 判分卡看到的全部主检索弹药（simple 链不像
        # ReflectiveRetrieval 那样有独立的判分窗，主检索结果原样进判分）。
        self._selection_pool_top_k = (
            max(1, int(selection_pool_top_k))
            if selection_pool_top_k is not None else None)

    def _selection_pool(self, docs: list) -> list:
        """选择门可见的候选集（与判分卡同一份，按需截到候选窗）。"""
        cap = self._selection_pool_top_k
        return list(docs if cap is None else docs[:cap])

    @staticmethod
    def _spawn_select(talker: Any, ctx: SessionContext, query: str,
                      docs: list, facts_task) -> Optional[asyncio.Task]:
        """与判分卡并行发起知识选择门；未装配 → None。"""
        if getattr(talker, "_selector", None) is None:
            return None
        fn = getattr(talker, "_select_knowledge", None)
        if fn is None:
            return None
        return asyncio.create_task(fn(ctx, query, docs, facts_task))

    def _launch_spec(self, talker: Any, ctx: SessionContext, query: str,
                     docs: list, facts_task, phase: str):
        """完备生成抢跑发射：`speculative_gen=True` 且骨架有入口才发射。

        facts 抢跑（P1-6）在 `talker.launch_spec_gen` 内闭环：发射点同步快照
        `ctx.read("facts")`（更新前的表）传入任务体，生成不等 facts 落地、
        表变任务体内取消重发——本发射口零改动（facts_task 照旧透传）。
        返回 `SpecGenHandle` 或 None（None = 未抢跑，骨架走串行生成，行为不变）。
        """
        if not self._speculative_gen:
            return None
        fn = getattr(talker, "launch_spec_gen", None)
        if fn is None:
            return None
        return fn(ctx, query, docs, facts_task, phase=phase)

    @staticmethod
    async def _settle(select_task: Optional[asyncio.Task], meta: dict) -> Optional[Any]:
        """汇合选择门并记账（判分完备才调用）。"""
        if select_task is None:
            return None
        t0 = time.monotonic()
        try:
            return await _settle_select(select_task)
        finally:
            timing_add(meta, "selector", (time.monotonic() - t0) * 1000, calls=1)

    async def _safe_retrieve(self, retriever: Any, query: str) -> list:
        """单条 query 补检索；`Exception` 记告警返回空批，取消照常上抛。"""
        try:
            return list(await retriever.retrieve(query, top_k=self._top_k) or [])
        except Exception as e:  # noqa: BLE001
            logger.warning("simple_kc 补检索失败 query=%r: %s", query, e)
            return []

    async def _queries_and_retrieve(self, ctx: SessionContext, query: str,
                                    retriever: Any, meta: dict,
                                    supp_gate: Optional[asyncio.Event] = None,
                                    detect_out: Optional[dict] = None):
        """queries 检测 → （闸门）→ 立即并发补召回。

        返回 `(queries, batches, n_supplement)`；检测失败按无 query 处理，取消照常上抛。
        与主检索 query 完全相同的条目（原 query 已自足时第 1 条即原 query）**不再重复
        召回**——主检索已用同一 query 取过，重复调用只增负载不增信息；该条目 batch
        记空，`queries` 列表仍保留以便观测。
        该 task 与主检索同时启动，首判完备时由调用方整体取消。

        - `supp_gate`（P0-2-2 闸门模式）：detect 产出后先等闸门再打 KG——首判完备
          则整个 task 被取消（在闸门上等待，KG 零调用），判不完备则 set 后立即放行；
          无补召回目标时（queries 为空/全是原 query）不等闸门直接返回；
        - `detect_out`：观测 holder。detect 一产出即回填 `queries`，首判完备轮被
          取消也能在报表里区分「没跑」与「跑了被丢弃」（白跑率口径不因闸门失真）。
        """
        t0 = time.monotonic()
        try:
            res = await self._queries_detector.detect(tuple(ctx.history), query)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - detect 内部已 fail-open，这里兜底
            logger.warning("SimpleQueriesDetector 检测异常（按无 query 处理）: %s", e)
            return [], [], 0
        finally:
            timing_add(meta, "queries", (time.monotonic() - t0) * 1000, calls=1)
        queries = list(getattr(res, "queries", None) or [])
        if detect_out is not None:
            detect_out["queries"] = list(queries)
        if not queries:
            return [], [], 0
        original = (query or "").strip()
        targets = [q for q in queries if q.strip() != original]
        if not targets:
            return queries, [[] for _ in queries], 0
        if supp_gate is not None:
            await supp_gate.wait()
        t_supp = time.monotonic()
        results = await asyncio.gather(
            *(self._safe_retrieve(retriever, q) for q in targets))
        # 仅在补召回真正完成时记账（被取消的竞速调用不产生 timing）
        timing_add(meta, "supplement", (time.monotonic() - t_supp) * 1000,
                   calls=len(targets))
        result_iter = iter(results)
        batches = [[] if q.strip() == original else list(next(result_iter))
                   for q in queries]
        return queries, batches, len(targets)

    async def _gen(self, talker: Any, prompt: str) -> str:
        """gen task 体：空模板直接空串；`_generate` 内部失败返回空串。"""
        if not prompt:
            return ""
        return await talker._generate(prompt, with_system_instruction=False)

    async def _await_gen(self, gen_task: asyncio.Task, started_at: float,
                         meta: dict):
        """从 gen task 创建时刻起累计最多等 `wait_time` 秒。

        返回 `(reply, ok)`：超时 / 异常 / 空白回复均为 `("", False)`；超时后
        cancel 并消费 task（`wait_for` 已 cancel，`_discard` 兜底且幂等）。
        """
        remaining = self._wait_time - (time.monotonic() - started_at)
        t0 = time.monotonic()
        try:
            if gen_task.done():
                reply = gen_task.result()
            elif remaining > 0:
                reply = await asyncio.wait_for(gen_task, timeout=remaining)
            else:
                _discard(gen_task)
                return "", False
        except asyncio.TimeoutError:
            _discard(gen_task)
            return "", False
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - 生成失败按无结果处理
            logger.warning("simple_incomplete_gen 生成失败（按无结果处理）: %s", e)
            return "", False
        finally:
            timing_add(meta, "generate", (time.monotonic() - t0) * 1000, calls=1)
        reply = (reply or "").strip()
        return reply, bool(reply)

    async def run(self, talker: Any, ctx: SessionContext, query: str,
                  facts_task=None, meta: Optional[dict] = None) -> SimpleOutcome:
        meta = {} if meta is None else meta
        retriever = self._retriever if self._retriever is not None else talker.retriever
        refl_meta = {"rounds": 0, "stop": "", "queries": [],
                     "top_k": self._top_k, "wait_time": self._wait_time}

        # ── queries 检测与主检索并行启动；queries 一产出即进入补召回准备 ──
        # 闸门模式（P0-2-2）：补召回 HTTP 等首判「不完备」确认；detect_out 让
        # 完备轮被取消的 detect 产出仍可观测（白跑率口径不因闸门失真）。
        supp_gate = asyncio.Event() if self._supplement_gate else None
        detect_out: dict = {}
        q_task = asyncio.create_task(
            self._queries_and_retrieve(ctx, query, retriever, meta,
                                       supp_gate=supp_gate,
                                       detect_out=detect_out))

        # ── 主检索（知识复用缓存优先，与骨架 else 分支同口径）──
        docs = None
        t0 = time.monotonic()
        reuse = getattr(talker, "_reuse_retrieve", None)
        try:
            if reuse is not None:
                docs = await reuse(ctx, query)
            if docs is None:
                try:
                    docs = list(await retriever.retrieve(query, top_k=talker._top_k) or [])
                except Exception as e:  # noqa: BLE001
                    logger.warning("simple_kc 主检索失败（按空知识处理）: %s", e)
                    docs = []
        except BaseException:
            _discard(q_task)
            raise
        finally:
            timing_add(meta, "retrieval", (time.monotonic() - t0) * 1000, calls=1)
        # 不按 doc_max 截断：后续复判的输入必须是召回知识全量（含主检索部分）。
        docs = list(docs or [])
        meta["docs"] = len(docs)
        meta["pool"] = len(docs)

        if getattr(talker, "_judge", None) is None:
            _discard(q_task)
            refl_meta["stop"] = "no_judge"
            meta["simple_reflective"] = refl_meta
            return SimpleOutcome(docs=docs, card=None, judged=False)

        # ── 首判 ∥ 知识选择门（与判分卡同时发起；判分完备才收，否则就地丢弃）──
        select_task = self._spawn_select(
            talker, ctx, query, self._selection_pool(docs), facts_task)

        # ── 完备生成抢跑：docs 已就绪，主生成与首判并行发起 ──
        # （判分卡只做完备性门控、不进生成输入；完备由骨架守门消费，
        #   不完备在下方就地弃用——等价性与守门细节见 talker._consume_spec_gen）
        spec = self._launch_spec(talker, ctx, query, docs, facts_task, "first")

        # ── 首判 ──
        try:
            card = await talker._judge_card(ctx, query, docs, facts_task, meta=meta)
        except BaseException:
            _discard(q_task)
            _discard(select_task)
            _discard_spec(spec)
            raise

        if card is None or card.is_complete:
            # 首判完备：取消 queries 检测及在途补召回。
            # 若 queries 链已返回，仅记录结果用于观测（不参与合并），
            # 否则报表里 queries 恒为空，无法区分「没跑」与「跑了被丢弃」。
            if q_task.done() and not q_task.cancelled():
                try:
                    q_queries, _q_batches, q_supp = q_task.result()
                    refl_meta["queries"] = list(q_queries)
                    refl_meta["n_supplement"] = q_supp
                except Exception:  # noqa: BLE001 - 仅观测，不影响主流程
                    pass
            elif supp_gate is not None:
                # 闸门模式：补召回未出发（KG 零调用）；detect 已产出的照记，
                # supplement_gated 标记本轮被闸门拦下（A/B 报表可数）。
                refl_meta["queries"] = list(detect_out.get("queries") or [])
                refl_meta["n_supplement"] = 0
                refl_meta["supplement_gated"] = True
            refl_meta["queries_discarded"] = True
            _discard(q_task)
            selection = await self._settle(select_task, meta)
            refl_meta["stop"] = "complete_main"
            refl_meta["n_docs"] = len(docs)
            refl_meta["prefix"] = ""
            meta["simple_reflective"] = refl_meta
            return SimpleOutcome(docs=docs, card=card, judged=True,
                                 message_prefix="", selection=selection,
                                 spec_gen=spec)

        # 首判不完备：抢跑生成白跑（弃用记账）；首轮选择门候选集（主检索弹药）
        # 不会再成为生成弹药 → 丢弃。
        _discard_spec(spec, meta, "discarded_incomplete")
        if select_task is not None:
            _discard(select_task)
            meta["knowledge_select"] = {"skipped": "round1_incomplete"}

        # ── 首判不完备：置垫词（后续三条路径都保留），放行闸门，等补召回链 ──
        prefix = self._hold_message
        refl_meta["prefix"] = prefix
        if supp_gate is not None:
            supp_gate.set()
        queries, batches, n_supplement = await q_task
        refl_meta["queries"] = list(queries)
        merged = _merge_docs(docs, [d for batch in batches for d in batch])
        refl_meta["rounds"] = 1 if n_supplement else 0
        refl_meta["n_supplement"] = n_supplement   # 实际补检索次数（不含原 query 跳过）

        # ── 合并后：simple_kc ∥ simple_incomplete_gen（gen 从创建起算 wait_time）──
        gen_prompt = _build_simple_incomplete_prompt(
            self._gen_prompt_template, ctx, query, merged,
            int(getattr(talker, "_content_max_len", 800)))
        if gen_prompt:
            meta["prompt"] = gen_prompt
        gen_t0 = time.monotonic()
        gen_task = asyncio.create_task(self._gen(talker, gen_prompt))
        # 复判 ∥ 选择门（候选集 = 判分卡同一份合并集；复判完备才收）
        select_task2 = self._spawn_select(
            talker, ctx, query, self._selection_pool(merged), facts_task)
        # ── 复判旁抢跑：合并集已就绪，主生成与复判/incomplete_gen 并行发起 ──
        # （复判完备 → 抢跑结果顶掉「复判后才开始的串行生成」，长尾轮省一整段；
        #   复判不完备 → 弃用，incomplete_gen 照旧竞速）
        spec2 = self._launch_spec(talker, ctx, query, merged, facts_task, "rejudge")
        try:
            card2 = await talker._judge_card(ctx, query, merged, facts_task, meta=meta)
        except BaseException:
            _discard(gen_task)
            _discard(select_task2)
            _discard_spec(spec2)
            raise

        if card2 is None or card2.is_complete:
            # 复判完备：丢弃 gen，走骨架的完备生成路径（抢跑结果由骨架守门消费）
            _discard(gen_task)
            selection = await self._settle(select_task2, meta)
            # 轮1 写下的「选择门未生效」标记在复判完备这一刻已不成立
            meta.pop("knowledge_select", None)
            refl_meta["stop"] = "complete_reflect"
            refl_meta["n_docs"] = len(merged)
            meta["simple_reflective"] = refl_meta
            return SimpleOutcome(docs=merged, card=card2, judged=True,
                                 message_prefix=prefix, selection=selection,
                                 spec_gen=spec2)

        # 复判不完备：本轮选择门候选集不会成为生成弹药 → 就地丢弃
        _discard_spec(spec2, meta, "discarded_incomplete")
        if select_task2 is not None:
            _discard(select_task2)
            meta["knowledge_select"] = {"skipped": "rejudge_incomplete"}

        # 复判仍不完备：等 gen（最多 wait_time），结果由出口策略输出
        reply, ok = await self._await_gen(gen_task, gen_t0, meta)
        refl_meta["stop"] = "incomplete_gen" if ok else "timeout"
        refl_meta["gen_reply"] = reply if ok else ""
        refl_meta["n_docs"] = len(merged)
        meta["simple_reflective"] = refl_meta
        return SimpleOutcome(docs=merged, card=card2, judged=True,
                             message_prefix=prefix)


# ══════════════════════════════════════════════════════════════════════
# 合并门：simple 模式不做老链路补召回合并
# ══════════════════════════════════════════════════════════════════════

class NoMergePolicy(MergePolicy):
    """不做补召回合并：主检索结果原样进入 simple_kc 判分。"""

    async def apply(self, talker, ctx, query, docs, facts_task, meta):
        return docs, None, False


# ══════════════════════════════════════════════════════════════════════
# 不完备出口：取 run() 内的 gen 结果
# ══════════════════════════════════════════════════════════════════════

class SimpleIncompleteExitPolicy(ExitPolicy):
    """simple_kc 判不完备时的出口。

    三条路：
    - **复判仍不完备且 gen 有结果**（`stop=incomplete_gen`）：直接输出
      `simple_incomplete_gen` 的回复（`run()` 已并发生成，不在此重复调用）；
    - **gen 超时/空结果**（`stop=timeout`）：回固定转人工话术；
    - **无 `simple_reflective`**（refl=false 路径）：沿用
      `simple_incomplete_gen` 模板现场生成，失败兜底 `talker._incomplete_msg`。

    垫词前缀由骨架统一拼接，出口只返回裸正文。
    """

    def __init__(self, prompt_template: str, content_max_len: int = 800,
                 handoff_message: str = ""):
        self._prompt = prompt_template or ""
        self._content_max_len = int(content_max_len)
        self._handoff_message = str(handoff_message or _DEFAULT_HANDOFF_MESSAGE)

    def build_prompt(self, ctx: SessionContext, query: str, docs: list) -> str:
        return _build_simple_incomplete_prompt(
            self._prompt, ctx, query, docs, self._content_max_len)

    async def exit(self, talker, ctx, query, docs, card, resolution, last_defect,
                   meta, facts_task, cancel_others):
        if cancel_others is not None:
            t0 = time.monotonic()
            await cancel_others()
            timing_add(meta, "cancel_wait", (time.monotonic() - t0) * 1000)
        talker._publish_kc_incomplete(ctx, query, docs)
        srefl = meta.get("simple_reflective") or {}
        stop = str(srefl.get("stop") or "")
        queries = list(srefl.get("queries") or [])

        if stop in ("incomplete_gen", "timeout"):
            gen_reply = str(srefl.get("gen_reply") or "").strip()
            if stop == "incomplete_gen" and gen_reply:
                meta["simple_incomplete"] = {
                    "stop": stop,
                    "retrieval_query": queries,
                    "n_docs": len(docs),
                }
                await talker._await_facts(facts_task)
                return TalkerResult(
                    message=Message(role=Role.ASSISTANT, content=gen_reply),
                    route="simple_incomplete",
                    quality_ok=False,
                    meta=meta,
                )
            # 超时 / 空结果 → 固定转人工话术
            meta["simple_incomplete"] = {
                "transfer": True,
                "stop": stop,
                "retrieval_query": queries,
                "n_docs": len(docs),
            }
            await talker._await_facts(facts_task)
            return TalkerResult(
                message=Message(role=Role.ASSISTANT,
                                content=self._handoff_message),
                route="simple_incomplete",
                quality_ok=False,
                meta=meta,
            )

        # refl=false（无 simple_reflective）：沿用模板现场生成
        meta["simple_incomplete"] = {
            "retrieval_query": queries,
            "n_docs": len(docs),
        }
        if self._prompt:
            prompt = self.build_prompt(ctx, query, docs)
            meta["prompt"] = prompt
            t0 = time.monotonic()
            reply = await talker._generate(prompt, with_system_instruction=False)
            timing_add(meta, "generate", (time.monotonic() - t0) * 1000, calls=1)
        else:
            reply = ""

        await talker._await_facts(facts_task)
        return TalkerResult(
            message=Message(role=Role.ASSISTANT,
                            content=reply or talker._incomplete_msg),
            route="simple_incomplete",
            quality_ok=False,
            meta=meta,
        )