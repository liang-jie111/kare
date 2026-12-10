"""CDBR 有界检索融合模块（v2：自包含补召回循环，docs_gh/CDBR修正计划书.md）。

背景（修正计划书 §1/§4）：v1（CDBR融合计划书.md，已实施于 3798065）只把「节点1
主检索 + 节点2 合并判分」收进模块，而「需不需要补召回」的判定与补召回执行仍依赖
reasoner 后台链路（KC_INCOMPLETE 事件 → RetrieveHintTask → re_retrieved_docs，
下一轮才生效）。v2 修正为：**一次 `run()` 内自包含完成**「主检索 → 判分 → 不完备则
模块内补检索 → 融合 → 再判」，有界循环（参考 `lixiang-cdbr` 的 `_run_atomic`）。

本模块职责边界（对照 lixiang 的裁剪点，见修正计划书 §4.2/§8「明确不做」）：
- **不 import 业务组件**：cdbr.py 模块级仅依赖 kare.core（外加零依赖叶子
  `perf_timing`，仅计时记账函数）；判分统一经
  `talker._judge_card`（answerability 适配 + facts 汇合单一，鸭子类型访问），
  融合用本文件内置 `_merge_candidates`（语义 = talker._merge_docs，去重保序限长），
  避免对 talker/talker_components/quality 的模块级 import 依赖（验收标准 6）；
- KARE 语境 QueryPlan 收敛为单原子查询（single）：**不做** QueryPlan 类型派发，
  也不引入 extract_target / answer_from_evidence（生成仍在节点6 Composer+LLM）；
- **补召回判定与执行都在模块内**：不再以 reasoner 回写（re_retrieved_docs /
  retrieve_hints）为主路径；reasoner 链路零改动、其产物保留供老链路/观察；
- 补检索线索**零新增 LLM**（§5.2 决策点不变）：缺口标签先做**规则化改写**（剥离缺陷
  语尾取名词核心 + 非知识缺口过滤，见 `_derive_clue_queries`），但不引入改写 LLM；
- 补检后的**第 2 次判定为「增量再判」**：只喂「缺口标签 + 新增文档」的轻量判分
  （prompt `answerability_incremental.md`，task_tag `answerability_incremental`），
  失败/解析不出**回退全量判分**；第 1 轮判分不变（仍走 `talker._judge_card`）。
  第 2 判走哪条路由 `meta.cdbr.judge2` 记账（`incremental` / `full_fallback` / `-`）；
- **知识选择门并行挂载**（可选，`talker._selector` 装配时才生效）：与轮1 判分卡
  **同时**发起 `talker._select_knowledge`；轮1 判完备即汇合、结果经 `CdbrOutcome.selection`
  交给完备分支替换注入生成侧的参考知识，判不完备则就地 `cancel()`（补召回新增的文档
  才是扳动判定的证据，只覆盖首轮的选择替不了它）。关闭装配时行为逐字不变；
- `merged_full_stage` 保留为 **MergedFull 兼容层函数**（仅服务 `cdbr=None` 老链路
  的 `MergedFullMergePolicy` 薄委托，语义不再演进）；`CdbrModule.run`（v2 主路径）
  不再调用它。

多人协作约定：老链路（不注入 cdbr）行为由 `merged_full_stage` 单一承载，冻结不再改；
v2 模块内循环为独立实现，二者由各自测试覆盖，避免双实现漂移（修正计划书 §7）。
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, replace
from typing import Any, Optional

from kare.core import SessionContext

from examples.tsb_conv.perf_timing import timing_add

logger = logging.getLogger(__name__)

# v2 有界补召回默认值（修正计划书 §4.2/§5.2：默认总轮次 2 = 主检索 + 最多补 1 轮；
# 补检索 top_k 小批，控制同步延迟）。
_DEFAULT_RETRIEVAL_ROUNDS = 2
_DEFAULT_EXTRA_TOP_K = 3
# 补检索线索上限条数（缺口标签归并后取前 N 条）。
_MAX_CLUE_QUERIES = 2
# 缺口标签当 query 的最大长度（对齐 reasoner retrieve_hint 的 query ≤ 200 约束）。
_MAX_QUERY_LEN = 200
# 哨兵类 gap_tag（不是「缺什么知识」的描述，而是「无知识可检索」的标记）：不做补检索
# query。来源 = quality.py 空弹药快速出口 `defect_type="empty", gap_tags=["no_knowledge"]`；
# 原文检索只会拿到噪音（ES 对该字面量的宽松命中还会被融合进判定窗/台账）。
_NON_QUERY_GAP_TAGS = frozenset({"no_knowledge"})

# ── 缺口标签 → 补检索线索的规则化改写（零新增 LLM）──
# 判分卡的 `gap_tags` 是「缺什么」的**缺陷描述**（多带否定/不足语尾），知识库里存的却是
# 「是什么 / 怎么办」的**知识陈述**：原文检索语义方向相反、名词又被语尾污染。实测（arm2
# 全量跑批 78 个补检轮 / 156 条线索）：每轮都能召回 7 篇新文档，但 63% 补完仍不完备。
# 因此线索构造分两步：① 剥离缺陷语尾取名词核心；② 过滤「补也补不到」的非知识缺口。
# 离线实测：剥离后 top-8 命中缺口核心词的文档数 64.3% → 69.4%（检索耗时不变）。
_DEFECT_SUFFIX_RE = re.compile(
    r"(?:に関する|についての|の)?(?:確認不足|情報不足|明示不足|未確認|未指定|未明示|未取得|"
    r"未提示|未回答|未説明|未記載|不明確|不明瞭|不備|欠如|欠落|不在|不明|不足)$")
_LEAD_PARTICLE_RE = re.compile(r"^(?:の|に関する|についての?|関する)+")

# 用户私有信息（用户本人的状态/属性：知识库里不存在 ⇒ 补检索必为噪音，应交出口策略
# clarify 向用户确认）。仅在标签**形如缺陷描述**且**不含知识型规则词**时才判为私有：
# `在留期間未確認`（私有）丢弃，而 `在留期間の目安` / `年齢制限はありますか`（规则问题）保留。
_PRIVATE_INFO_MARKERS = (
    "国籍", "年齢", "生年月日", "性別", "職業", "勤務状況", "雇用状況", "就労状況",
    "在留期間", "滞在期間", "入国期間", "所持書類", "口座種別", "利用目的", "振込先",
    "振込金額", "住所", "連絡先", "電話番号", "メールアドレス", "年収", "資産",
)
# 知识型规则词：命中说明问的是「规则 / 流程 / 条件」，即使含私有信息词也应补检索。
_KB_RULE_MARKERS = (
    "要件", "条件", "手続", "方法", "必要", "必須", "可否", "できる", "料金", "手数料",
    "期間", "目安", "期限", "限度", "上限", "下限", "ルール", "フロー", "手順", "書類",
)
# 检索质量元问题（不是知识缺口，而是「已召回文档与问题不匹配」）：再补同一 KB 无意义。
_RETRIEVAL_QUALITY_MARKERS = (
    "一致しない", "一致していない", "一致せず", "文書の内容", "検索結果", "ノイズ",
    "関連性が低", "該当する文書がな", "回答が得られ",
)


def _is_non_knowledge_gap(tag: str) -> bool:
    """缺口标签是否为「补检索也补不到」的非知识缺口（用户私有信息 / 检索质量元问题）。"""
    t = str(tag).strip()
    if any(m in t for m in _RETRIEVAL_QUALITY_MARKERS):
        return True
    if not _DEFECT_SUFFIX_RE.search(t):
        return False  # 非缺陷描述（如 `年齢制限はありますか` 疑问句）→ 按知识缺口处理
    hit = [m for m in _PRIVATE_INFO_MARKERS if m in t]
    if not hit:
        return False
    rest = t
    for m in hit:  # 去掉命中的私有词后再看是否还剩规则词（避免「期間/書類」等子串互相抵消）
        rest = rest.replace(m, "", 1)
    return not any(m in rest for m in _KB_RULE_MARKERS)


def _clue_from_tag(tag: str) -> str:
    """缺陷描述 → 检索词：剥离缺陷语尾与前导助词，保留名词核心。"""
    core = _DEFECT_SUFFIX_RE.sub("", str(tag).strip())
    core = _LEAD_PARTICLE_RE.sub("", core).strip(" の・、。")
    return core


# ── 补检后的「增量再判」（P3：把第 2 次全量判分换成只判新增文档）──
# 现状：补检融合后再跑一次**全量判分**（对话历史 + facts + 12 篇弹药 → 大 JSON），
# 实测中位 7.5~10.5s，是补检轮增量的绝对主体（占关键路径 ~66%）。但这一判的目的只有
# 一个：「新补的文档把缺口补上了吗？」⇒ 只喂「缺口标签 + 新增文档」，输出二元 verdict。
# 失败（调用异常 / 非 JSON）→ **回退全量判分**，保正确性；时延收益 = 补检轮判分 4~10s → ~0.5s。
_INCREMENTAL_PROMPT_FILE = "examples/tsb_conv/prompts/talker/answerability_incremental.md"
_INCREMENTAL_DOC_CHARS = 400   # 单篇新增文档摘要上限（控制 prompt 规模）
_INCREMENTAL_DOCS_MAX = 8      # 送入增量判分的新增文档上限


def _load_text(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def _snippet(doc: Any, limit: int = _INCREMENTAL_DOC_CHARS) -> str:
    """文档 → 单行摘要（question/answer/content/summary 拼接截断）。"""
    if not isinstance(doc, dict):
        return str(doc)[:limit]
    parts = [str(doc.get(k) or "").strip()
             for k in ("question", "answer", "content", "summary")]
    text = " / ".join(p for p in parts if p)
    return text[:limit]


async def _incremental_card(talker: Any, query: str, card: Any, new_docs: list,
                            prompt_file: Optional[str] = None) -> Optional[Any]:
    """轻量增量再判：只判「新增文档能否补齐前一轮的缺口」。

    返回更新后的 `AnswerabilityCard`（`is_complete` / `gap_tags` / `coverage` 改写）；
    任何异常 / 解析失败 / 无新增文档 / 无 llm → 返回 None（调用方回退全量判分）。
    """
    llm = getattr(talker, "_llm", None)
    if llm is None or not new_docs or card is None:
        return None
    try:
        tpl = _load_text(prompt_file or _INCREMENTAL_PROMPT_FILE)
    except Exception:  # noqa: BLE001
        logger.warning("cdbr：增量判分 prompt 读取失败 → 回退全量判分", exc_info=True)
        return None
    gaps = "、".join(str(x) for x in (getattr(card, "gap_tags", None) or []))
    if not gaps:
        gaps = "／".join(str(x) for x in (getattr(card, "missing_prereq", None) or []))
    docs_txt = "\n".join(f"- {_snippet(d)}" for d in new_docs[:_INCREMENTAL_DOCS_MAX])
    prompt = (tpl.replace("{user_input}", str(query))
                 .replace("{gaps}", gaps or "（明示なし）")
                 .replace("{new_docs}", docs_txt))
    try:
        raw = await llm.chat(prompt, task_tag="answerability_incremental")
    except Exception:  # noqa: BLE001
        logger.warning("cdbr：增量判分调用失败 → 回退全量判分", exc_info=True)
        return None
    m = re.search(r"\{.*\}", str(raw or ""), re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(data, dict) or "complete" not in data:
        return None
    if bool(data.get("complete")):
        return replace(card, is_complete=True, gap_tags=[], coverage="full",
                       defect_type="none", reason="incremental: complete")
    remaining = [str(x).strip() for x in (data.get("remaining") or []) if str(x).strip()]
    return replace(card, is_complete=False, coverage="partial",
                   gap_tags=remaining or list(getattr(card, "gap_tags", None) or []),
                   reason="incremental: incomplete")


@dataclass
class CdbrOutcome:
    """CDBR 模块输出（对齐节点2 现契约 `(docs, card, judged)`，v2 语义）。

    - `docs`: 最终弹药集 = 主检索判分窗 ∪ 模块内补召回并集（≤ fuse_cap 有界；
      fuse_cap 默认=doc_max；配置 > doc_max 时补检命中可扩容判定窗，
      不完备时也回并集，由 talker 加工层决定怎么用，见修正计划书 §4.4）；
    - `card`: AnswerabilityCard（判过则存在；no_judge 时为 None）；
    - `judged`: True=判分已完成（节点4 跳过）；False=节点4 兜底判分（仅 no_judge）；
    - `selection`: 知识选择门（`talker._selector`）的产物——**仅首轮判完备**时存在，
      供完备分支替换注入生成侧的参考知识；其余情形一律 None（= 不裁剪，注入全量）。
    """

    docs: list
    card: Optional[Any] = None
    judged: bool = False
    selection: Optional[Any] = None


async def _settle_select(task: Optional[Any]) -> Optional[Any]:
    """汇合知识选择门：shield 防连带取消，异常/取消一律当「不裁剪」（返回 None）。

    与 `talker._await_facts` 同款口径——选择门不是主链路必需品，坏一次只该退回
    「注入全量」，绝不能把异常抛进 CDBR 主循环。
    """
    if task is None:
        return None
    try:
        return await asyncio.shield(task)
    except BaseException:  # noqa: BLE001 - 含 CancelledError
        return None


async def _cancel_select(task: Optional[Any]) -> None:
    """取消在飞的知识选择门调用：掐断 HTTP 请求（省掉整次调用），并就地回收任务。

    补召回一旦启动，首轮的选择结果就不可再用（它只覆盖首轮的 doc_max 条，见
    `CdbrModule.run` 顶部注释），留着它跑完只是白花 token。`await` 一次是为了
    取回取消结果，避免留下"Task exception was never retrieved"的孤儿任务。
    """
    if task is None:
        return
    task.cancel()
    try:
        await task
    except BaseException:  # noqa: BLE001 - 含 CancelledError
        pass


class CdbrModule:
    """有界补召回循环模块：一次 `run()` 完成「主检索 → 判分 → 不完备则补 → 再判」。

    构造参数均为**装配显式化**（与 KcRagTalker 用同一份配置/同一实例），运行时以
    `talker` 为准、缺省回引 talker 装配值，保证与骨架数值单一来源：
    - `retriever` / `judge`：与 talker 注入的同一实例（判分统一经
      `talker._judge_card`，适配（binary/answerability）与 facts 汇合时序单一）；
    - `top_k` / `doc_max`：主检索轮参数（None → 取 `talker._top_k` / `talker._doc_max`）；
    - `retrieval_rounds`：总轮次上限（含主检索轮，None → 2，最多补 1 轮）；
    - `extra_top_k`：模块内补检索 top_k（None → 3，小批控制同步延迟）；
    - `candidate_top_k`：主检索候选池上限（None → 回引 top_k；> doc_max 时先取足候选
      再截 doc_max 作判分窗，溢出候选暂不消费——预留后续 rerank/窗口滚动）；
    - `fuse_cap`：补检融合集容量上限（None → doc_max，即「窗口恒 doc_max、补检仅填空」
      的 v1 语义；配置 > doc_max 开启 **expand 扩容**：补检命中的新 doc 可把判定窗
      扩到 ≤ fuse_cap，避免「主检索满窗 → 补检零增量」的结构性失效，见 Q7）。
    """

    def __init__(
        self,
        retriever: Any = None,
        judge: Any = None,
        *,
        top_k: Optional[int] = None,
        doc_max: Optional[int] = None,
        retrieval_rounds: Optional[int] = None,
        extra_top_k: Optional[int] = None,
        candidate_top_k: Optional[int] = None,
        fuse_cap: Optional[int] = None,
        incremental_prompt_file: Optional[str] = None,
    ):
        self._retriever = retriever
        self._judge = judge
        self._top_k = top_k
        self._doc_max = doc_max
        self._retrieval_rounds = retrieval_rounds
        self._extra_top_k = extra_top_k
        self._candidate_top_k = candidate_top_k
        self._fuse_cap = fuse_cap
        # 补检后「增量再判」的 prompt 模板（None → 模块默认文件）
        self._incremental_prompt_file = incremental_prompt_file

    async def run(
        self,
        talker: Any,
        ctx: SessionContext,
        query: str,
        facts_task=None,
        meta: Optional[dict] = None,
    ) -> CdbrOutcome:
        """v2 实现 = 有界补召回循环（§4.1 伪代码落地）。

        - 轮1：主检索（fail-open → 候选池 `candidate_top_k` 条）→ 判分窗 `docs =
          pool[:doc_max]`（判分/生成弹药上限仍 doc_max）；
        - 判分（`talker._judge_card`）：完备即止（complete）；无 judge → no_judge；
        - 不完备：从判分卡归并补检索线索（§4.2）→ 轮次未满且线索非空才模块内补检
          （每条线索 `retriever.retrieve(q, top_k=extra_top_k)`，fail-open）→
          expand 并集融合：`merged = _merge_candidates(docs, extra_docs, fuse_cap)`
          （去重、保序；容量上限 = fuse_cap。fuse_cap=None → doc_max，即「主检索满窗 →
          补检零增量」的 v1 旧语义；fuse_cap > doc_max → 判定窗随补检命中扩容到
          ≤ fuse_cap，补检新增 doc 一定进窗参与再判，见项目答疑 Q7）→ 回到判分；
        - 轮次耗尽 → rounds_exhausted；无线索/补检无新增 → no_clue。

        `meta` 传入的 dict 会被就地写入（docs/pool/extra/merge + cdbr.* 键）；
        为 None 时内部新建（骨架侧总是传入，节点3–7 共享同一 dict）。
        """
        meta = {} if meta is None else meta
        retriever = self._retriever if self._retriever is not None else talker.retriever
        top_k = self._top_k if self._top_k is not None else talker._top_k
        doc_max = self._doc_max if self._doc_max is not None else talker._doc_max
        rounds_limit = max(
            1, int(self._retrieval_rounds or _DEFAULT_RETRIEVAL_ROUNDS))
        extra_top_k = max(1, int(self._extra_top_k or _DEFAULT_EXTRA_TOP_K))
        # 候选池 / 融合容量（expand）：None → 旧语义（候选=doc_max、融合上限=doc_max）
        candidate_top_k = (self._candidate_top_k if self._candidate_top_k is not None
                           else top_k)
        fuse_cap = self._fuse_cap if self._fuse_cap is not None else doc_max

        # ── 轮1：主检索（知识复用缓存优先；未命中/不可用 → 原远程召回。
        #    失败不致命 → 空知识走不完备；语义同骨架原内联段）──
        # talker._reuse_retrieve 为 branch_2 的知识复用缓存查询：命中即替代远程召回，
        # 返回 None 则原样走原召回（缓存「无内容」≠ 知识不完备）。getattr 兜底让
        # 未装配该方法的 talker（测试 mock）自动回到原逻辑。
        _reuse = getattr(talker, "_reuse_retrieve", None)
        t0 = time.monotonic()
        pool = await _reuse(ctx, query) if _reuse is not None else None
        if pool is None:
            try:
                pool = list(await retriever.retrieve(query, top_k=candidate_top_k) or [])
            except Exception:  # noqa: BLE001
                pool = []
        timing_add(meta, "retrieval", (time.monotonic() - t0) * 1000, calls=1)
        docs = pool[:doc_max]
        meta["docs"] = len(docs)
        meta["pool"] = len(pool)

        queries_used = [query]
        rounds = 1
        retried = False
        added_total = 0

        # ── 无 judge 装配：跳过判分与补召回，交给节点4 兜底（v1 同语义）──
        if talker._judge is None:
            meta["merge"] = "skipped_no_judge"
            meta["cdbr"] = {
                "rounds": rounds,
                "retried": False,
                "queries": list(queries_used),
                "stop": "no_judge",
            }
            return CdbrOutcome(docs=docs, card=None, judged=False)

        # ── 知识选择门：与首轮判分卡**同时**发起（并行 + 取消）──
        # 选择门只覆盖首轮判分窗（即下面 `docs` 这 doc_max 条），用来在判分卡判
        # 完备时替换注入生成侧的参考知识。判分卡不完备 → 补召回启动的那一刻就地
        # 取消它：补召回新增的那条文档正是「把判分卡从不完备扳成完备」的证据，
        # 拿只覆盖首轮的 ≤top_k 条去替换，等于把刚扳动结果的那条证据扔掉。
        # 代价：首轮就不完备的题白跑一次被掐断的调用（约 7%）。备选是等判分卡
        # 回来再串行发起，但那会在九成以上的题上多一个 LLM 往返的墙钟时延。
        select_task = None
        _select_fn = getattr(talker, "_select_knowledge", None)
        if getattr(talker, "_selector", None) is not None and _select_fn is not None:
            select_task = asyncio.create_task(_select_fn(ctx, query, docs, facts_task))
        selection: Optional[Any] = None

        # ── 有界补召回循环（§4.1）──
        card: Optional[Any] = None
        stop = "no_clue"
        prev_card: Optional[Any] = None   # 上一轮判分卡（增量再判的「缺口」来源）
        added_docs: list = []             # 上一轮补检实际进入融合集的新增文档
        # 第 2 次判分模式（观测键，跑批统计回退率用）：
        #   "-"             本轮无第 2 判（首判即止 / 无线索 / 零新增 / 轮次已满）
        #   "incremental"   第 2 判走了增量再判
        #   "full_fallback" 增量再判返回 None（无 llm / 读模板失败 / 调用异常 / 解析失败）
        judge2 = "-"
        while True:
            if rounds > 1 and prev_card is not None and added_docs:
                # 第 2 轮起：**增量再判**（只判新增文档能否补齐缺口）→ 失败回退全量判分
                t0 = time.monotonic()
                card = await _incremental_card(
                    talker, query, prev_card, added_docs,
                    getattr(self, "_incremental_prompt_file", None))
                if card is None:
                    timing_add(meta, "judge", (time.monotonic() - t0) * 1000, calls=1)
                    judge2 = "full_fallback"
                    card = await talker._judge_card(ctx, query, docs, facts_task, meta=meta)
                else:
                    timing_add(meta, "judge", (time.monotonic() - t0) * 1000, calls=1)
                    judge2 = "incremental"
            else:
                card = await talker._judge_card(ctx, query, docs, facts_task, meta=meta)
            if card is not None and card.is_complete:
                stop = "complete"
                # 首轮判完备 → 汇合选择门（它与判分卡同时飞出，此处只收尾）
                t0 = time.monotonic()
                selection = await _settle_select(select_task)
                timing_add(meta, "selector", (time.monotonic() - t0) * 1000, calls=1)
                select_task = None
                break
            # 判不完备 → 补召回即将启动：首轮的选择结果就此作废（见本节顶部注释）
            if select_task is not None:
                await _cancel_select(select_task)
                select_task = None
                meta["knowledge_select"] = {"skipped": "round1_incomplete"}
            # 不完备：轮次已满 → 预算耗尽（不再补）
            if rounds >= rounds_limit:
                stop = "rounds_exhausted"
                break
            # 模块内判「要不要补、补什么」（§4.2）：缺口标签归并为补检索线索
            clue_queries = _derive_clue_queries(card)
            if not clue_queries:
                # 无可补线索（缺口多为用户私有信息/弹药为空 → 交出口策略 clarify 等）
                stop = "no_clue"
                break
            # 模块内补检索（reasoner 不参与；单条线索失败不阻断）
            extra_docs: list = []
            for cq in clue_queries:
                queries_used.append(cq)
                try:
                    t0 = time.monotonic()
                    extra_docs.extend(
                        list(await retriever.retrieve(cq, top_k=extra_top_k) or []))
                    timing_add(meta, "retrieval", (time.monotonic() - t0) * 1000, calls=1)
                except Exception:  # noqa: BLE001
                    continue
            # expand 并集融合：容量上限 = fuse_cap（None → doc_max 旧语义；
            # > doc_max → 补检命中可把判定窗扩到 ≤ fuse_cap，见 run docstring）
            merged = _merge_candidates(docs, extra_docs, fuse_cap)
            added = len(merged) - len(docs)
            if added <= 0:
                stop = "no_clue"
                break
            docs = merged
            added_total += added
            retried = True
            rounds += 1
            # 供下一轮「增量再判」用：上一轮缺口卡 + 本轮实际入窗的新增文档
            prev_card = card
            added_docs = merged[len(merged) - added:] if added > 0 else []
            # 回到循环顶部：对融合全集再判（完备即止，否则按轮次/线索续判）

        # ── 记账：extra/merge（v1 兼容键）+ cdbr.*（v2 观察键）──
        if retried:
            meta["extra"] = {
                "source": "cdbr",
                "docs": added_total,
                "ok": stop == "complete",
            }
        meta["merge"] = "merged_complete" if stop == "complete" else "merged_incomplete"
        meta["cdbr"] = {
            "rounds": rounds,
            "retried": retried,
            "queries": list(queries_used),
            "stop": stop,
            "judge2": judge2,
        }
        # 兜底：任何 break 路径都不留孤儿任务（正常路径上面已汇合或取消）
        await _cancel_select(select_task)
        return CdbrOutcome(docs=docs, card=card, judged=True, selection=selection)


def _derive_clue_queries(card: Optional[Any]) -> list:
    """从不完备判分卡归并补检索线索（零新增 LLM，修正计划书 §5.2）。

    规则（§4.2 判定 + P2 默认实现）：
    - 判分完备 / 无卡 → 无线索；
    - 缺口标签 `gap_tags` 非空 → 先**剥离缺陷语尾**取名词核心（`発行期間の目安情報不足`
      → `発行期間の目安`；`在留資格未確認` → `在留資格`），去重、截断 ≤ `_MAX_QUERY_LEN`，
      取前 `_MAX_CLUE_QUERIES` 条作为补检索 query；
    - 哨兵标签（`_NON_QUERY_GAP_TAGS`，如空弹药出口的 `no_knowledge`）跳过：其语义是
      "无任何知识可检索"，原文检索必为噪音，等效于无线索 → `no_clue`；
    - **非知识缺口**（用户私有信息 `国籍情報不足` / `振込先未指定`、检索质量元问题
      `関連する文書の内容が質問と一致しない`）跳过：补检索不可能补到 → 等效无线索
      → `no_clue`（省下整轮补检：2 次补检索 + 1 次二次判分）；
    - 仅 `missing_prereq` / `defect_type`（无 gap_tags）→ 无线索：这类缺口多为
      用户私有前提（补了也检索不到，如账户/身份类信息），交不完备出口的 clarify 策略，
      不强行补（§4.2「若缺的是用户私有信息 → 不补」）。

    不做（§8 仍然不做）：用 LLM 改写线索（引入额外模型调用 = 额外时延），本函数保持
    纯规则、零 IO；改写质量以离线命中率（+8%）为验收口径，不追求一步到位。
    """
    if card is None or getattr(card, "is_complete", False):
        return []
    out: list = []
    seen: set = set()
    dropped: list = []
    for tag in (getattr(card, "gap_tags", None) or []):
        t = str(tag).strip()
        if not t or t in seen or t in _NON_QUERY_GAP_TAGS:
            continue
        seen.add(t)
        if _is_non_knowledge_gap(t):
            dropped.append(t)
            continue
        core = _clue_from_tag(t) or t
        if core in out:  # 剥离后可能撞车（`在留資格未確認` 与 `在留資格確認不足`）
            continue
        out.append(core[:_MAX_QUERY_LEN])
        if len(out) >= _MAX_CLUE_QUERIES:
            break
    if dropped:
        logger.info("cdbr：跳过非知识缺口标签（补检索无法命中，交出口策略）：%s", dropped)
    return out


def _merge_candidates(docs: list, extra: list, cap: int) -> list:
    """并集融合（语义 = talker._merge_docs：按 knowledge_id/id/question 去重、
    保持原顺序、限 `cap` 条）。v2 模块内置，避免对 talker 的强依赖（利于独立单测）。

    `cap` 是融合集容量上限：v1 语义传 doc_max（主检索满窗 → extra 一条都进不去，
    零增量属预期）；expand 语义传 fuse_cap（> doc_max）→ 只要 extra 有去重后新 doc
    就进入融合集，判定窗扩容到 ≤ fuse_cap（见 run docstring / 项目答疑 Q7）。
    """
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


async def merged_full_stage(
    talker: Any,
    ctx: SessionContext,
    query: str,
    docs: list,
    facts_task,
    meta: dict,
    doc_max: Optional[int] = None,
):
    """【MergedFull 兼容层，冻结不改】补召回合并判分轮（仅服务 `cdbr=None` 老链路）。

    v2 起 `CdbrModule.run` 主路径**不再调用本函数**（改走模块内自包含循环）；
    本函数保留为 `MergedFullMergePolicy` 兼容薄委托的语义唯一实现（cdbr=None /
    MergedFull 老链路 / verify 老场景），行为与 v1 完全一致，含 reasoner 产物消费
    （`re_retrieved_docs` / `retrieve_hints`）与 `skipped_no_extra` 时序告警。
    """
    if doc_max is None:
        doc_max = talker._doc_max

    if talker._judge is None:
        meta["merge"] = "skipped_no_judge"
        return docs, None, False

    t0 = time.monotonic()
    extra_source, extra = await talker._candidate_extra_docs(ctx, query)
    timing_add(meta, "retrieval", (time.monotonic() - t0) * 1000,
               calls=1 if extra_source == "hints" else 0)
    if not extra:
        # 补召回候选为空：合并判断跳过。若上一轮不完备（last_defect 存在）
        # → 期待补召回却未就绪，多为后台 RetrieveHintTask 尚未写回（时序空转）。
        meta["merge"] = "skipped_no_extra"
        if ctx.read("last_defect"):
            logger.warning(
                "merge_judgment_skipped: session=%s turn=%d "
                "前轮不完备但补召回未就绪（re_retrieved_docs 空，时序未接上）",
                ctx.session_id, ctx.turn_index,
            )
        return docs, None, False

    merged = talker._merge_docs(docs, extra, doc_max)
    card = await talker._judge_card(ctx, query, merged, facts_task, meta=meta)
    if card is not None and card.is_complete:
        meta["extra"] = {"source": extra_source, "docs": len(extra), "ok": True}
        meta["merge"] = "merged_complete"
        return merged, card, True
    meta["extra"] = {"source": extra_source, "docs": len(extra), "ok": False}
    meta["merge"] = "merged_incomplete"
    # docs 保持原始（判分卡基于 merged 视角，复用到主流程；MergedFull 6.2 语义冻结）
    return docs, card, True


def create_cdbr_module(retriever: Any = None, judge: Any = None, *,
                       top_k: Optional[int] = None,
                       doc_max: Optional[int] = None,
                       retrieval_rounds: Optional[int] = None,
                       extra_top_k: Optional[int] = None,
                       candidate_top_k: Optional[int] = None,
                       fuse_cap: Optional[int] = None,
                       incremental_prompt_file: Optional[str] = None) -> CdbrModule:
    """创建 CDBR 融合模块（装配入口；参数同 CdbrModule 构造，None 运行时回引 talker）。"""
    return CdbrModule(
        retriever=retriever,
        judge=judge,
        top_k=top_k,
        doc_max=doc_max,
        retrieval_rounds=retrieval_rounds,
        extra_top_k=extra_top_k,
        candidate_top_k=candidate_top_k,
        fuse_cap=fuse_cap,
        incremental_prompt_file=incremental_prompt_file,
    )