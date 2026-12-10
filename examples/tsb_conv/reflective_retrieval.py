"""反思检索模块（ReflectiveRetrieval）—— branch_2 补召回的反思式升级。

背景（`shx_test/kare/reflection_retrieval/demands/demand_branch2_reflection_retrieval.md`）：
CDBR v2 的补召回是「判分卡 `gap_tags` → **纯规则**剥缺陷语尾 → 原文检索」，实测补检 query 全是
三五个字的名词碎片（`在留資格` / `サイズ要件`），39 轮补检里 21 轮（54%）补完仍不完备。
根因是**补检 query 来源有损**：`_clue_from_tag` 只做字符串剥离，没有上下文、没有 LLM 改写。

本模块把「缺口」从自由标签升级为 **LLM 拆解出的要点级 gap（带改写 query + keywords）**，并把补检交给
新的反思检索接口（`KgServiceRetriever.reflective_retrieve`，带 `retrieval_id` / `history_dialog` /
`knowledge_gaps` / `reference_queries`，让引擎拿到上下文）。

职责边界（对齐 `cdbr.py` 的约定）：
- **不 import 业务组件**：模块级仅依赖 `kare.core` + 标准库（外加零依赖叶子
  `perf_timing`，仅计时记账函数）；判分统一经 `talker._judge_card`，
  生成/完备性分支仍在骨架（`talker._respond_normal` 节点 3~6），本模块只产出弹药集与判分卡；
- **与 `cdbr.py` 同构但独立**：`ReflectiveRetrievalOutcome` / `_merge_docs` / `_extract_json` /
  `_format_knowledges` 都是本文件内的独立实现（不共享 `cdbr.py` 的私有函数），避免两模块互相牵制；
- 由骨架 `KcRagTalker._respond_normal` 三态分派注入（`self._reflective_retrieval` 与 `self._cdbr`
  互斥，`enable=false` 时本模块完全不进入）。
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, replace
from typing import Any, List, Optional

from kare.core import SessionContext

from examples.tsb_conv.perf_timing import timing_add

logger = logging.getLogger(__name__)

# 安抚语前缀内置缺省值（spec §6.3 逐字）；`config.reflective_retrieval.message_prefix` 可覆盖。
_DEFAULT_MESSAGE_PREFIX = "少々お待ちくださいませ。関連資料を確認いたします。"

# M4（QueryUnderstandingTask）写入 `ctx.persistent` 的键名，与本文件只共享字面量、不 import
# 业务模块（见模块 docstring 的职责边界）。消费约定同 `decomposition_plan.py:247-249`：
# 读到 dict 且 `at_turn == ctx.turn_index` 才算当轮结果，否则视为未就绪。
_UNDERSTANDING_KEY = "query_understanding"


@dataclass
class ReflectiveRetrievalOutcome:
    """反思检索模块输出。

    字段名与 `cdbr.CdbrOutcome` 对齐（骨架按鸭子类型消费 `out.docs` / `out.card` / `out.judged`），
    但类型与实现完全独立（不 import `cdbr.py`）。`message_prefix` 仅本模块产出：
    主判分不完备时置为安抚语，骨架据此在最终 message 前拼接（CDBR 无此概念、恒不产出）。

    `selection` 与 `CdbrOutcome.selection` 同义：知识选择门产物，**唯二可能非空的出口是
    首轮判分完备（`complete_main`）与补检索后的二次判分完备（`complete_rejudge`）**。
    其余出口一律 None（= 不裁剪，注入全量）——那些出口交出去的弹药不是那一轮判分卡看到的
    候选集（选择门的 id 是候选集的 0 起位置编号），或缺口结论已改由 `gap_complete` 给出。
    """

    docs: list
    card: Optional[Any] = None
    judged: bool = False
    message_prefix: str = ""
    selection: Optional[Any] = None


# ──────────────────────────────────────────────────────────────────────────────
# 工具函数（均不依赖其它业务模块）
# ──────────────────────────────────────────────────────────────────────────────

def _load_text(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def _extract_json(raw: Any) -> Optional[dict]:
    r"""从 LLM 输出提取第一个 JSON 对象（兼容围栏/前后杂字）。

    与 `cdbr._incremental_card` 同口径的内联实现：`re.search(r"\{.*\}", raw, re.S)` + `json.loads`。
    """
    m = re.search(r"\{.*\}", str(raw or ""), re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except Exception:  # noqa: BLE001
        return None
    return data if isinstance(data, dict) else None


def _merge_docs(docs: list, extra: list, cap: int) -> list:
    """并集融合（语义同 `cdbr._merge_candidates`）：按 `knowledge_id/id/question` 去重、保序、限 `cap` 条。"""
    out = list(docs)
    seen = {d.get("knowledge_id") or d.get("id") or d.get("question")
            for d in out if d.get("knowledge_id") or d.get("id") or d.get("question")}
    for d in extra:
        if len(out) >= cap:
            break
        did = d.get("knowledge_id") or d.get("id") or d.get("question")
        if not did or did in seen:
            continue
        seen.add(did)
        out.append(d)
    return out[:cap]


def _format_knowledges(docs: list, content_max_len: int = 800) -> str:
    """检索知识 → JSON 数组（knowledge_id/summary/content），语义同 `quality.format_docs`。"""
    items = [{
        "knowledge_id": d.get("knowledge_id") or d.get("id") or "",
        "summary": (d.get("summary") or d.get("question") or "")[:200],
        "content": (d.get("content") or d.get("answer") or "").replace("\n", " ")[:content_max_len],
    } for d in docs]
    return json.dumps(items, ensure_ascii=False)


def _history_dialog(ctx: SessionContext, window: int) -> List[dict]:
    """结构化对话历史（不含当轮用户输入；`ctx.history` 上限 MAX_HISTORY_TURNS=100，必须加窗）。

    每条 `{"role": "お客様"|"オペレーター", "content": ...}`，对齐
    `demand_branch2_reflection_retrieval.jsonl` 的 `history_dialog` 形态。
    """
    hist: List[dict] = []
    for t in tuple(ctx.history)[-window:]:
        if t.user_message is not None:
            hist.append({"role": "お客様", "content": t.user_message.content})
        if t.assistant_message is not None:
            hist.append({"role": "オペレーター", "content": t.assistant_message.content})
    return hist


def _norm_gap_id(v: Any) -> str:
    """gap_id 归一：LLM 输出 int `1` 或 str `"kg_1"`，统一为 `"kg_<n>"`。

    归一后全流程单一口径：补检索响应 key、`gap_complete` 入参 `knowledges` 的 gap_id、
    最终回填 `card.gap_tags` 三处必须一致，否则 `resp[gap_id]` 取空。
    """
    s = str(v).strip()
    if s.startswith("kg_"):
        return s
    return f"kg_{s}" if s else "kg_?"


def _norm_gaps(data: Any) -> List[dict]:
    """归一 `gaps` 列表：逐条提取 `gap_id/gap/query/keywords`，gap 文案为空的条目丢弃。"""
    out: List[dict] = []
    for g in (data or []):
        if not isinstance(g, dict):
            continue
        gap = str(g.get("gap") or "").strip()
        if not gap:
            continue
        out.append({
            "gap_id": _norm_gap_id(g.get("gap_id")),
            "gap": gap,
            "query": str(g.get("query") or "").strip(),
            "keywords": [str(k).strip() for k in (g.get("keywords") or []) if str(k).strip()],
        })
    return out


def _norm_effective_ids(data: Any) -> List[str]:
    """`effective_knowledge_ids` 归一为去重保序的字符串列表。"""
    out: List[str] = []
    seen: set = set()
    for x in (data or []):
        s = str(x).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _pick_by_effective_ids(docs: list, ids: list) -> list:
    """按 `effective_knowledge_ids` 过滤弹药（降噪生成 prompt）。

    **空保护**：`ids` 为空或筛完为空 → 返回 `[]`（调用方 `or docs` 回退不筛选，
    防「LLM 漏填 → 生成零弹药」）。
    """
    id_set = {str(x).strip() for x in (ids or []) if str(x).strip()}
    if not id_set:
        return []
    picked = [d for d in docs
              if (d.get("knowledge_id") or d.get("id") or d.get("question") or "") in id_set]
    return picked


def _discard(task) -> None:
    """丢弃并发任务（判分完备时另一路并发结果不再需要）：cancel + 吞 CancelledError/异常。

    任务可能**已经跑完**（快任务常先于被判分卡 await 返回而 finish）：此时 cancel 无效，
    仍要显式 `exception()` 消费已抛出的异常，否则 asyncio 报 "Task exception was never retrieved"。
    """
    if task is None:
        return
    if task.done():
        if not task.cancelled():
            task.exception()
        return
    task.cancel()
    task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)


async def _settle_select(task) -> Optional[Any]:
    """汇合知识选择门：shield 防连带取消，异常/取消一律当「不裁剪」（返回 None）。

    与 `cdbr._settle_select` 同款口径（本文件不 import `cdbr.py`，照既有 `_extract_json`
    / `_merge_docs` 的做法自持一份）——选择门不是主链路必需品，坏一次只该退回「注入全量」，
    绝不能把异常抛进反思检索主流程。取消那一侧复用本文件的 `_discard`。
    """
    if task is None:
        return None
    try:
        return await asyncio.shield(task)
    except BaseException:  # noqa: BLE001 - 含 CancelledError
        return None


class ReflectiveRetrieval:
    """反思检索模块：主检索 → 判分卡 ∥ 要点级 gap 校对 ∥ 知识选择门（并发）→ 不完备则
    循环补检索 → 每轮 gap_complete ∥ 二次主判分卡 ∥ 知识选择门（并发）再判，
    二次判分卡判完备即出口，并带出该轮选择门结果作为生成侧参考知识。

    构造参数均来自 `config.reflective_retrieval`（业务字面量只留本文件）：
    - `retriever`：**主检索**用的 `KgServiceRetriever`（`/query_reflect` + 服务端调参
      `main_query_config`）；
    - `supplement_retriever`：**补检索**专用的 `KgServiceRetriever`（同端点，调参
      `reflective_query_config`）；缺省 None → 回落 `retriever`（两路共用一份调参）。
      拆两路是为了让补检索每 gap 只保留 `reflective_retrieval_top_k` 条时，
      可以把 `edge_top_k` 调小而不牵制主检索的 `main_retrieval_top_k` 条候选；
    - `reflective_retrieval_num`：反思检索的最大次数（补检轮次上限）；
    - `main_retrieval_top_k`：主检索候选池条数（判分卡/gap 校对/生成共用主检索弹药）；
    - `reflective_retrieval_top_k`：每次补检索每个 gap 保留条数；
    - `main_used_top_k`：主检索弹药中喂判分卡与「第一次完备性通过后的生成」的条数；
      同时作为 v1 模板 `{effective_top_k}` 的注入值（「最相关知识选取」的条数上限）；
    - `max_fuse_docs`：**融合集硬上限**（补检索路径生成弹药的绝对天花板，与 gap 数无关）；
    - `max_main_fuse_docs`：**融合集起点里来自主检索的知识条数上限**（默认 6）——
      主检索 `main_retrieval_top_k`（如 20）是判分/gap 校对的工作集，不整批灌进融合集；
      **不作用于** `gap_evaluate_generate` 判完备那一支（那里只按 `effective_knowledge_ids` 筛，
      不截断）；
    - `gap_evaluate_generate_prompt` / `gap_complete_prompt`：两个 LLM 节点的 prompt 模板文本；
    - `gap_evaluate_generate_v2_prompt`：拿到当轮 M4 原子诉求时替代上面 v1 模板的版本
      （剔除「要点拆解」、直接以 `demand_texts` 为判定单元）；缺省空串 → 回落 v1；
    - `use_query_understanding`：是否复用 M4（`QueryUnderstandingTask`）写入
      `ctx.persistent["query_understanding"]` 的 `demands[].text` 作为 gap 节点的判定单元；
      缺省 false（不读 persistent，行为与接线前逐字一致）；
    - `retry_times` / `time_interval`：M4 是**后台任务**、与本模块的检索并发且无汇合点，
      主检索返回时它通常还没写完 —— 读不到就当轮再试 `retry_times` 次、每次间隔
      `time_interval` 秒，仍无则回落 v1（等待发生在 gap 任务内部，与判分卡并行，不占关键路径）；
    - `message_prefix`：安抚语前缀（缺省/非 str/空 → `_DEFAULT_MESSAGE_PREFIX`）；
    - `gap_similar_threshold`：由装配侧转发给 `DefectProfileTracker`，本模块不消费。
    """

    def __init__(
        self,
        retriever: Any = None,
        *,
        supplement_retriever: Any = None,
        reflective_retrieval_num: int = 2,
        main_retrieval_top_k: int = 20,
        reflective_retrieval_top_k: int = 8,
        main_used_top_k: int = 5,
        selection_pool_top_k: Optional[int] = None,
        max_fuse_docs: int = 20,
        max_main_fuse_docs: int = 6,
        gap_evaluate_generate_prompt: str = "",
        gap_evaluate_generate_v2_prompt: str = "",
        gap_complete_prompt: str = "",
        use_query_understanding: bool = False,
        retry_times: int = 1,
        time_interval: float = 0.5,
        message_prefix: str = "",
    ):
        self._retriever = retriever
        # 补检索专用 retriever；None = 与主检索共用（`run()` 内解析回落）
        self._supplement_retriever = supplement_retriever
        self._num = max(0, int(reflective_retrieval_num))
        self._main_top_k = max(1, int(main_retrieval_top_k))
        self._supplement_top_k = max(1, int(reflective_retrieval_top_k))
        self._main_used_top_k = max(1, int(main_used_top_k))
        # 选择门的候选窗（缺省 = 判分卡窗口）。可以比判分卡大：选择门只决定
        # **注入生成侧**的那几条，判分卡仍按 main_used_top_k 判完备——
        # 这样「必备但排在第 6 条」的知识能被选进来，又不会改变判分卡的完备判断。
        self._selection_pool_top_k = max(
            1, int(selection_pool_top_k if selection_pool_top_k is not None
                   else main_used_top_k))
        self._max_fuse_docs = max(1, int(max_fuse_docs))
        self._max_main_fuse_docs = max(1, int(max_main_fuse_docs))
        self._gap_evaluate_prompt = gap_evaluate_generate_prompt or ""
        self._gap_evaluate_v2_prompt = gap_evaluate_generate_v2_prompt or ""
        self._gap_complete_prompt = gap_complete_prompt or ""
        # M4 结果复用（缺省关闭；`_resolve_demand_texts` 是唯一消费点）
        self._use_qu = bool(use_query_understanding)
        self._retry_times = max(0, int(retry_times))
        self._time_interval = max(0.0, float(time_interval))
        mp = str(message_prefix or "").strip()
        self._message_prefix = mp or _DEFAULT_MESSAGE_PREFIX

    async def run(
        self,
        talker: Any,
        ctx: SessionContext,
        query: str,
        facts_task=None,
        meta: Optional[dict] = None,
    ) -> ReflectiveRetrievalOutcome:
        """一轮主流程：主检索 → 判分卡∥gap_evaluate_generate（并发）→ 循环补检索 → gap_complete。

        与 `CdbrModule.run` 同签名、同 `docs/card/judged` 语义（骨架三态分派里两个分支写法一致），
        `meta` 就地记账（`docs`/`pool`/`reflective.*`）。
        """
        meta = {} if meta is None else meta
        # 两路 retriever：主检索 / 补检索各读自己的服务端调参（挂同一个 `/query_reflect`）；
        # `supplement_retriever` 未注入时回落主检索实例（缺省行为与拆分前逐字一致）。
        retriever = self._retriever if self._retriever is not None else talker.retriever
        supp_retriever = (self._supplement_retriever
                          if self._supplement_retriever is not None else retriever)
        hist = _history_dialog(ctx, getattr(talker, "_history_window", 6))
        refl_meta: dict = {"rounds": 0, "retried": False, "stop": "", "prefix": ""}

        # ── 轮1 主检索（知识复用缓存优先：命中即替代远程召回；未命中/不可用 → None 回落）──
        docs = None
        _reuse = getattr(talker, "_reuse_retrieve", None)
        t0 = time.monotonic()
        if _reuse is not None:
            docs = await _reuse(ctx, query)
        if docs is None:
            resp = await retriever.reflective_retrieve(
                retrieval_id=ctx.session_id,
                is_supplement_retrieval=False,
                history_dialog=hist,
                current_query=query,
                knowledge_gaps=[],
                reference_queries=[],
                top_k=self._main_top_k,
                extInfo={},
            )
            docs = resp.get("knowledges") or []
        timing_add(meta, "retrieval", (time.monotonic() - t0) * 1000, calls=1)
        main_docs = list(docs)
        judge_docs = main_docs[: self._main_used_top_k]
        # 选择门可以看比判分卡更大的窗口（见构造函数）；注入的仍是它选中的那几条。
        select_docs = main_docs[: self._selection_pool_top_k]
        meta["docs"] = len(judge_docs)
        meta["select_pool"] = len(select_docs)
        meta["pool"] = len(main_docs)
        refl_meta["caps"] = {"max_fuse_docs": self._max_fuse_docs,
                             "max_main_fuse_docs": self._max_main_fuse_docs}

        # ── 无 judge 装配：跳过判分与补召回，交骨架节点4 兜底（对齐 cdbr:296-304）──
        if getattr(talker, "_judge", None) is None:
            refl_meta["stop"] = "no_judge"
            meta["reflective"] = refl_meta
            return ReflectiveRetrievalOutcome(docs=judge_docs, card=None, judged=False)

        # ── 判分卡 ∥ gap_evaluate_generate ∥ 知识选择门（三者并发，用户决策 7）──
        # probe：gap 任务就地回填的观测（走 v1 还是 v2、拿到几条原子诉求）；可变 dict 引用共享，
        # 主判分完备走 `_discard` 早退时不回填（那里 gap 结果本就丢弃，观测无意义）。
        probe: dict = {}
        # 知识选择门：与首轮判分卡**同时**发起，口径与 `cdbr.CdbrModule.run` 完全一致。
        # 候选集 = 判分卡看到的同一份 `judge_docs`，用来在判分卡判完备时替换注入生成侧的
        # 参考知识。判分卡不完备 → **就地取消**（见下方注释）：后续所有出口交出去的弹药
        # 都不是这份 `judge_docs`（gap 节点另筛的 `picked`、补召回融合集），而选择门的 id
        # 是它的 0 起位置编号，拿去套别的料是错位的。
        # 代价：首轮就不完备的题白跑一次被掐断的调用。备选是等判分卡回来再串行发起，
        # 但那会在首轮判完备的题上多一个 LLM 往返的墙钟时延——不采用。
        select_task = None
        _select_fn = getattr(talker, "_select_knowledge", None)
        if getattr(talker, "_selector", None) is not None and _select_fn is not None:
            select_task = asyncio.create_task(_select_fn(ctx, query, select_docs, facts_task))
        card_task = asyncio.create_task(
            talker._judge_card(ctx, query, judge_docs, facts_task, meta=meta))

        async def _timed_gap():
            s = time.monotonic()
            try:
                return await self._gap_evaluate_generate(talker, ctx, hist, query, main_docs, probe)
            finally:
                # gap 判定为并行支路：主判分完备被 _discard 时本计时仍落账（浪费工作量视角）
                timing_add(meta, "gap", (time.monotonic() - s) * 1000, calls=1)


        gap_task = asyncio.create_task(_timed_gap())
        card = await card_task
        if card is None or card.is_complete:
            # 主判分完备 → 丢弃 gap 节点结果（§6.2 与 cdbr 一致；不回拼安抚语）；
            # 选择门在此收尾（它与判分卡同时飞出，这里只汇合、不额外等）
            _discard(gap_task)
            t0 = time.monotonic()
            selection = await _settle_select(select_task)
            timing_add(meta, "selector", (time.monotonic() - t0) * 1000, calls=1)
            refl_meta["stop"] = "complete_main"
            meta["reflective"] = refl_meta
            return ReflectiveRetrievalOutcome(docs=judge_docs, card=card, judged=True,
                                              selection=selection)

        # ── 主判分不完备：采用 gap 节点结果；从此处起最终 message 一律带安抚语前缀（决策 6）──
        # 选择门结果就此作废（它只覆盖 `judge_docs`），在飞的调用就地掐断（`_discard`
        # 会消费已抛异常，不留 "Task exception was never retrieved" 孤儿）。
        if select_task is not None:
            _discard(select_task)
            meta["knowledge_select"] = {"skipped": "round1_incomplete"}
        message_prefix = self._message_prefix
        refl_meta["prefix"] = message_prefix
        out = await gap_task
        refl_meta["query_understanding"] = probe
        if out is not None and out.get("is_complete"):
            # 只按 effective_knowledge_ids 筛选，**不截** max_main_fuse_docs —— LLM 认可的
            # 知识点全部留下；该上限只作用于补检索路径的融合集起点（见下方 merged 初始化）
            picked = _pick_by_effective_ids(main_docs, out.get("effective_knowledge_ids")) or main_docs
            refl_meta.update(stop="complete_gap_eval",
                             effective_knowledge_ids=list(out.get("effective_knowledge_ids") or []))
            meta["reflective"] = refl_meta
            return ReflectiveRetrievalOutcome(docs=picked,
                                              card=replace(card, is_complete=True),
                                              judged=True, message_prefix=message_prefix)
        gaps = out.get("gaps") if out is not None else []
        refl_meta["gaps"] = [g["gap"] for g in gaps]
        if not gaps:
            refl_meta["stop"] = "no_gap"
            meta["reflective"] = refl_meta
            return ReflectiveRetrievalOutcome(docs=judge_docs, card=card,
                                              judged=True, message_prefix=message_prefix)

        # ── 反思补检索循环：每轮补检索后 gap_complete 与二次主判分卡并发，轮次受
        #    reflective_retrieval_num 硬界 ──
        # 融合集起点 = 主检索前 max_main_fuse_docs 条（主检索工作集 main_retrieval_top_k 条
        # 不整批进生成——那会把 prompt 灌满）
        merged: list = main_docs[: self._main_fuse_limit()]
        stop = "exhausted"          # 循环正常跑完 = 轮次耗尽；中途无 gap 可补则改写为 no_gap
        for _ in range(self._num):
            if not gaps:
                break
            t0 = time.monotonic()
            resp = await supp_retriever.reflective_retrieve(
                retrieval_id=ctx.session_id,
                is_supplement_retrieval=True,
                history_dialog=hist,
                current_query=query,
                knowledge_gaps=[{"gap_id": g["gap_id"], "gap": g["gap"]} for g in gaps],
                reference_queries=[{"gap_id": g["gap_id"], "query": g["query"],
                                    "keywords": g["keywords"]} for g in gaps],
                top_k=self._supplement_top_k,
                extInfo={},
            )
            timing_add(meta, "retrieval", (time.monotonic() - t0) * 1000, calls=1)
            supplement_docs = [d for g in gaps for d in (resp.get(g["gap_id"]) or [])]
            # cap 必须在融合 merged **之前**取：`_merge_cap` 依赖 len(merged)，融合后长度变了
            # 会让两份融合集的 cap 不一致（`merged` 底座 与 二次判分卡弹药 共用同一个 cap）
            cap = self._merge_cap(merged, len(gaps))
            merged = _merge_docs(merged, supplement_docs, cap)
            refl_meta["rounds"] += 1
            refl_meta["retried"] = True

            # 二次主判分卡弹药 = gap_evaluate_generate 筛选后的主检索知识 + 本轮补检索全部；
            # 筛选为空（ids 缺失 / 全不匹配）→ 回退融合集起点，与 complete_gap_eval 出口的
            # `or` 空保护同思路。此处 out 必非 None：out 为 None → gaps 为空 → 循环前已早退。
            rejudge_base = (_pick_by_effective_ids(main_docs, out.get("effective_knowledge_ids"))
                            or main_docs[: self._main_fuse_limit()])
            rejudge_docs = _merge_docs(rejudge_base, supplement_docs, cap)

            # 知识选择门与二次判分卡**同时**发起，候选集 = 判分卡看到的同一份
            # `rejudge_docs`（融合集本身已受 `max_fuse_docs` 硬上限约束，不再切窗口）。
            # 二次判分完备 → 汇合后随 outcome 带出，生成侧按选中子集注入；不完备 →
            # 就地掐断：本轮候选集不会成为生成弹药，且下一轮融合集还会变。
            select_task2 = None
            _select_fn = getattr(talker, "_select_knowledge", None)
            if getattr(talker, "_selector", None) is not None and _select_fn is not None:
                select_task2 = asyncio.create_task(
                    _select_fn(ctx, query, rejudge_docs, facts_task))

            # ── gap_complete ∥ 二次主判分卡 ∥ 知识选择门
            #    （骨架同主判分 ∥ gap_evaluate_generate ∥ 选择门）──
            async def _timed_gap_complete():
                s = time.monotonic()
                try:
                    return await self._gap_complete(
                        talker, hist, query,
                        [dict(g, knowledges=(resp.get(g["gap_id"]) or [])) for g in gaps],
                    )
                finally:
                    timing_add(meta, "gap", (time.monotonic() - s) * 1000, calls=1)

            out2_task = asyncio.create_task(_timed_gap_complete())
            card2_task = asyncio.create_task(
                talker._judge_card(ctx, query, rejudge_docs, facts_task, meta=meta))
            card2 = await card2_task
            if card2 is not None and card2.is_complete:
                # 补检索后整体充分 → 判完备；gap_complete 的逐缺口结论不论（一并取消）。
                # 二次判分卡**只取 `is_complete` 一个比特**，其余字段一律忽略，故出口 card
                # 由首次主判分卡 replace 而来，与 complete_gap_eval / complete_gap_complete 同构。
                _discard(out2_task)
                t0 = time.monotonic()
                selection = await _settle_select(select_task2)
                timing_add(meta, "selector", (time.monotonic() - t0) * 1000, calls=1)
                # 轮1 判不完备时写下的「选择门未生效」标记，在二次判分完备这一刻已不成立
                # （本轮选择门结果随 outcome 交给生成侧，实际记账在下游完备分支）。
                meta.pop("knowledge_select", None)
                refl_meta["stop"] = "complete_rejudge"
                refl_meta["effective_knowledge_ids"] = list(
                    out.get("effective_knowledge_ids") or [])
                meta["reflective"] = refl_meta
                return ReflectiveRetrievalOutcome(docs=rejudge_docs,
                                                  card=replace(card, is_complete=True),
                                                  judged=True, message_prefix=message_prefix,
                                                  selection=selection)
            # 二次判分不完备（或判分卡没给出结论）→ 本轮选择门结果作废、在飞调用就地
            # 掐断（候选集是这一轮的融合集；生成侧不会走完备分支）。
            if select_task2 is not None:
                _discard(select_task2)
                meta["knowledge_select"] = {"skipped": "rejudge_incomplete"}
            # 照旧采用 gap_complete 结果
            out2 = await out2_task
            if out2 is None:
                continue            # 解析失败 → 沿用上轮 gaps，消耗一轮预算，绝不置 complete
            refl_meta["gaps"] = [g["gap"] for g in out2.get("gaps") or []]
            refl_meta["effective_knowledge_ids"] = list(out2.get("effective_knowledge_ids") or [])
            if out2.get("is_complete"):
                picked = _pick_by_effective_ids(merged, out2.get("effective_knowledge_ids")) or merged
                refl_meta["stop"] = "complete_gap_complete"
                meta["reflective"] = refl_meta
                return ReflectiveRetrievalOutcome(docs=picked,
                                                  card=replace(card, is_complete=True),
                                                  judged=True, message_prefix=message_prefix)
            if out2.get("gaps"):
                gaps = out2["gaps"]
            else:
                # 判不完备却未给出残留 gap → 已无缺口可补，立即回退策略出口，不拿旧 gap 空转一轮
                # （旧 gap 的 query 本轮未改写，再补一次只是重复召回）；观测与 gap_tags 仍保留
                # 这些未解决的缺口，缺口标签不丢。
                refl_meta["gaps"] = [g["gap"] for g in gaps]
                stop = "no_gap"
                break

        # ── 不完备出口（骨架据此走策略路由）：轮次耗尽 exhausted / 中途无 gap 可补 no_gap ──
        # 用 gap 列表替代 card.gap_tags（§5）
        refl_meta["stop"] = stop
        meta["reflective"] = refl_meta
        return ReflectiveRetrievalOutcome(
            docs=merged,
            card=replace(card, gap_tags=[g["gap"] for g in gaps]),
            judged=True,
            message_prefix=message_prefix,
        )

    def _main_fuse_limit(self) -> int:
        """**融合集起点**里来自主检索的知识条数上限。

        `min(max_main_fuse_docs, max_fuse_docs)` —— 主检索上限不能反过来突破融合集硬上限
        （配 `max_main_fuse_docs=30 / max_fuse_docs=20` 时以 20 为准）。

        只作用于补检索路径的 `merged` 初始化；`gap_evaluate_generate` 判完备那一支
        按 `effective_knowledge_ids` 筛选后**不截断**（LLM 认可的知识点全留下）。
        """
        return min(self._max_main_fuse_docs, self._max_fuse_docs)

    def _merge_cap(self, merged: list, gap_count: int) -> int:
        """本轮融合集容量上限 = min(融合集硬上限, 当前集条数 + **本轮 gap 数** × 每个 gap 条数)。

        内层 `当前集 + gap 数 × 每 gap 条数` 是「本轮可能新增多少文档」的**精确上界**
        （请求体带了 `gap_count` 个 gap，每个 gap 最多回 `reflective_retrieval_top_k` 条），
        不会静默截断本轮的任何真实命中；外层 `max_fuse_docs` 是用户要求的**绝对天花板**，
        与 gap 数无关——LLM 一次拆出很多 gap 时也不会让弹药集无限膨胀。
        超出硬上限时 `_merge_docs` 按 extra 的原有顺序（gap 顺序 → gap 内顺序）保留前若干条。

        反例（曾用过的写法）：按「每轮只 1 个 gap」估成 `main_retrieval_top_k +
        reflective_retrieval_num × reflective_retrieval_top_k`（如 20 + 1×8 = 28）——
        当一轮拆出 3 个 gap（最多 24 条新增）时，超出部分会被 `_merge_docs` 静默丢掉。
        """
        natural = len(merged) + max(0, int(gap_count)) * self._supplement_top_k
        return min(self._max_fuse_docs, natural)

    # ── LLM 节点（与 `cdbr._incremental_card` 同口径：拼模板 → llm.chat(task_tag=...) → 解析 JSON）──

    async def _resolve_demand_texts(self, ctx: SessionContext,
                                    probe: Optional[dict] = None) -> Optional[List[str]]:
        """取**当轮** M4 原子诉求列表；未启用/未就绪 → None（调用方回落 v1 模板）。

        M4（`QueryUnderstandingTask`）挂在 `EventType.USER_INPUT` 上由调度器后台 spawn，
        **不被 talker await**（agent 先 emit 事件、再并行起 guard/talker），所以主检索返回时
        它通常还没写完 —— 这里给一个有限等待窗口：取 1 次 + 重试 `retry_times` 次，
        每次间隔 `time_interval` 秒（最多等 `retry_times × time_interval` 秒）。

        就绪判据（沿用 M4 消费方约定，见 `decomposition_plan.py:247-249`）：
        - `ctx.persistent["query_understanding"]` 是 dict 且 `at_turn == ctx.turn_index`
          （`turn_index` 1-based、当轮处理期间恒定；上轮旧值靠 at_turn 自证过期）；
        - 且 `demands[].text` 去空后非空 —— 非问询类（greeting/info_provide 等）`demands`
          为空，等同未就绪：没有判定单元时喂 v2 无意义，宁可回落 v1。

        `use_query_understanding=false` 时**完全不读** persistent，立即返回 None。
        `probe["attempts"]` 回填**真实**的 persistent 读取次数（用于判断等待窗口裕度）。
        """
        if not self._use_qu:
            if probe is not None:
                probe["attempts"] = 0
            return None
        attempts = 0
        for attempt in range(self._retry_times + 1):
            if attempt:
                await asyncio.sleep(self._time_interval)
            attempts += 1
            qu = ctx.read(_UNDERSTANDING_KEY) or {}
            if not isinstance(qu, dict) or qu.get("at_turn") != ctx.turn_index:
                continue
            texts = [str(d.get("text") or "").strip()
                     for d in (qu.get("demands") or []) if isinstance(d, dict)]
            texts = [t for t in texts if t]
            if texts:
                if probe is not None:
                    probe["attempts"] = attempts
                return texts
        if probe is not None:
            probe["attempts"] = attempts
        return None

    async def _gap_evaluate_generate(self, talker: Any, ctx: SessionContext, hist: List[dict],
                                     query: str, knowledges: list,
                                     probe: Optional[dict] = None) -> Optional[dict]:
        """要点级 gap 校对 + 补召回 query 生成（主检索获得知识后、与判分卡并发触发）。

        两个模板二选一，**只换模板与 task_tag，解析与下游消费逻辑完全共用**：
        - 默认 v1：判定单元是 LLM 自己拆出的要点；
        - `use_query_understanding=true` 且拿到当轮 M4 原子诉求 → v2：判定单元换成
          `{demand_texts}`（上游已做指代消解），不再做要点拆解。

        `probe` 就地回填观测（`used` / `demands` / `attempts`），供 `run()` 记入 `meta["reflective"]`。
        返回 `{"gaps": [...], "effective_knowledge_ids": [...], "is_complete": bool}`；
        任何异常/解析失败 → None（调用方按「无法补检、走现有不完备出口」处理，绝不置 complete）。
        """
        probe = {} if probe is None else probe
        demands = await self._resolve_demand_texts(ctx, probe)
        is_v2 = bool(demands and self._gap_evaluate_v2_prompt)
        template = self._gap_evaluate_v2_prompt if is_v2 else self._gap_evaluate_prompt
        tag = "gap_evaluate_generate_v2" if is_v2 else "gap_evaluate_generate"
        # attempts 由 `_resolve_demand_texts` 回填为**真实**读取次数（未启用 → 0）
        probe.update(used=is_v2, demands=len(demands or []))
        if not template:
            return None
        prompt = (template
                  .replace("{history_dialog}", json.dumps(hist, ensure_ascii=False))
                  .replace("{current_query}", str(query or ""))
                  .replace("{knowledges}", _format_knowledges(knowledges,
                                                              getattr(talker, "_content_max_len", 800)))
                  # v1 模板「最相关知识选取」的条数上限；v2 模板无此占位符，replace 找不到即 no-op
                  .replace("{effective_top_k}", str(self._main_used_top_k)))
        if is_v2:
            prompt = prompt.replace("{demand_texts}", json.dumps(demands, ensure_ascii=False))
        try:
            raw = await talker._llm.chat(prompt, task_tag=tag)
        except Exception:  # noqa: BLE001
            logger.warning("reflective: %s 调用失败", tag, exc_info=True)
            return None
        return self._parse_gap_payload(raw)

    async def _gap_complete(self, talker: Any, hist: List[dict], query: str,
                            knowledge_gaps: List[dict]) -> Optional[dict]:
        """补检索后的完备性再判：逐条校验 knowledge_gaps，仍缺则重新改写 query/keywords。

        返回结构同 `_gap_evaluate_generate`；解析失败 → None（调用方沿用上轮 gaps 继续循环）。
        """
        if not self._gap_complete_prompt:
            return None
        kg = [{
            "gap_id": g.get("gap_id"),
            "gap": g.get("gap"),
            "query": g.get("query"),
            "keywords": g.get("keywords") or [],
            "knowledges": g.get("knowledges") or [],
        } for g in (knowledge_gaps or [])]
        prompt = (self._gap_complete_prompt
                  .replace("{history_dialog}", json.dumps(hist, ensure_ascii=False))
                  .replace("{current_query}", str(query or ""))
                  .replace("{knowledge_gaps}", json.dumps(kg, ensure_ascii=False)))
        try:
            raw = await talker._llm.chat(prompt, task_tag="gap_complete")
        except Exception:  # noqa: BLE001
            logger.warning("reflective: gap_complete 调用失败", exc_info=True)
            return None
        return self._parse_gap_payload(raw)

    @staticmethod
    def _parse_gap_payload(raw: Any) -> Optional[dict]:
        """解析两个 gap 节点的输出：合法 JSON 且含 `is_complete` → 归一后的 dict；否则 None。"""
        data = _extract_json(raw)
        if not data or "is_complete" not in data:
            return None
        return {
            "is_complete": bool(data.get("is_complete")),
            "gaps": _norm_gaps(data.get("gaps")),
            "effective_knowledge_ids": _norm_effective_ids(data.get("effective_knowledge_ids")),
        }