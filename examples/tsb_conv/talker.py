"""TSB 风格 RAG Talker：单一编排器 + 策略组件（多人协同扩展架构）。

`KcRagTalker` 是**唯一流程骨架**（orchestrator）：`respond` / `_respond_normal`
不再被任何子类覆写。变体差异全部由 `talker_components.py` 的策略组件注入：

- `MergePolicy`    补召回合并门（老：ExtraAlone / smart：MergedFull）
- `DefectTracker`  缺陷画像与解决判定（老：Null / smart：DefectProfile）
- `ExitPolicy`     不完备出口（老：HonestExit / smart：StrategyExit 策略路由）
- `Composer`       完备分支生成组装（老：FullState / smart：GatedAmmunition 裁剪弹药）

判分器（Judge）以对象注入 + `judge_kind` 适配：二元 KC
（`judge(history, query, docs)` → KnowledgeVerdict）或综合弹药判分器
（`judge(history, query, docs=, facts=, inferred=, prev_summary=)` → AnswerabilityCard），
编排器 `_judge_card` 统一产出 `AnswerabilityCard`。

三种 Talker 变体（config 顶层 `talker` 字段）：
- `"talker"`（默认）：`KcRagTalker`（检索 → KC → 生成 → 相关性；可选三链路语义缓存抢跑）
- `"smart_talker"`：同骨架 + smart 组件组（综合弹药判分/策略路由/画像/带引证，第二/三阶段）
- `"talker_shx_test"`：同骨架 + shx 语义并发实验（仅覆写 `_run_semantic` 外层钩子）

外层并发（语义缓存三链路抢跑）是编排器级能力：`_run_semantic` 是唯一的外层钩子，
默认实现为三链路抢跑（`_respond_semantic`）；实验变体（shx）经此钩子替换并发策略，
主流程（`_respond_normal`）对所有变体共享——骨架改动自动传导至全部变体。

多人协作约定（详见 docs/Talker组件化重构报告.md）：
- 改 `respond` / `_respond_normal` 骨架 = 影响所有变体，需全体 review；
- 改单个组件 = 只影响使用该组件的变体，由组件所有者负责（配套契约测试）。
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import json
import logging
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)

from kare.core import (
    Event,
    EventType,
    Message,
    Role,
    SessionContext,
    Talker,
    TalkerResult,
)
from kare.template import RagTalker
from kare.tool import (
    EsRetriever,
    KgServiceRetriever,
    VectorRetriever,
    create_embedding,
    create_llm,
)
from kare.tool.llm import usage_sink
from kare.tool.semantic_cache_retriever import (
    CONTENT_TYPE_GENERATED,
    CONTENT_TYPE_RAW,
    EMBEDDING_TYPE_PREDICT,
    EMBEDDING_TYPE_USER_QUERY,
    SemanticCacheRetriever,
)

# task_tag → 计时模块键（llm_usage 的归属映射；键位对齐 perf_timing 模块名）。
# 未列出的 tag 原样保留（timeline 不展示但 meta 可查，防新调用点漏归）。
_TASK_TAG_TO_MODULE = {
    # 生成（完备直答 / 各不完备出口 / 语义缓存预生成）
    "rag": "generate", "kc_incomplete": "generate",
    "semantic_cache_gen": "generate",
    # 判分卡（综合弹药 / simple / 老链路完备判定 / CDBR 增量再判）
    "answerability": "judge", "simple_kc": "judge",
    "knowledge_complete": "judge", "answerability_incremental": "judge",
    # 质检（相关性 / 幻觉 / 缓存答案可用性 / 缓存预判）
    "relevance_check": "quality", "hallucination_check": "quality",
    "answer_available": "quality", "semantic_cache_pred": "quality",
    "pre_semantic_cache_pred": "quality",
    # 断言级核验与修复（拆句 / 出处判定 / 相关性判定 / 重写）
    "claim_split": "repair", "claim_verdict": "repair",
    "claim_relevance_verdict": "repair", "claim_repair": "repair",
    # 知识选择门
    "knowledge_select": "selector",
    # gap 判定（v1 / v2 / 补全）
    "gap_evaluate_generate": "gap", "gap_evaluate_generate_v2": "gap",
    "gap_complete": "gap",
    # facts 后台（推断 / 摘要）
    "infer": "facts", "context_summary": "facts",
}

from examples.tsb_conv.perf_timing import timing_add
from examples.tsb_conv.quality import (
    AnswerabilityCard,
    KnowledgeCompleter,
    RelevanceChecker,
    create_claim_support_checker,
    create_hallucination_checker,
    create_quality_judges,
    format_docs,
    format_history,
    format_history_w_cur_q,
    partition_claims,
    partition_claims_by_relevance,
    partition_claims_union,
)
from examples.tsb_conv.talker_components import (
    Composer,
    DefectTracker,
    ExitPolicy,
    ExtraAloneMergePolicy,
    FullStateComposer,
    HonestExitPolicy,
    MergePolicy,
    NullDefectTracker,
    SpecGenHandle,
    record_spec_gen,
)
from examples.tsb_conv.utils import extract_json, split_answer_condition

# 生成侧**来源标签**：`rag_gen_smart.md` 让模型按来源类型措辞，弹药块标题即
# `検索根拠 / 確認済み事実 / 資格判定 / 対話文脈`（见 `talker_components.py` 各 block）。
# 模型偶尔把标签当正文写出来（如「…ご利用いただけます（検索根拠）。」）——TTS 会照读，
# 用户看得见质检痕迹。出口兜一层：只删**括号里恰是标签**的那种（可带 `：…` 尾巴）。
_SOURCE_LABELS = ("検索根拠", "確認済み事実", "推論結論", "資格判定", "対話文脈")
_SOURCE_LABEL_RE = re.compile(
    r"[（(【\[〔]\s*(?:" + "|".join(_SOURCE_LABELS) + r")[^）)】\]〕]*[）)】\]〕]"
)


def _strip_source_labels(text: str) -> str:
    """删掉回复正文里混进来的来源标签（「（検索根拠）」之类）。

    判据取窄：只删**括号内恰为标签本身**（可带 `：…` 说明尾巴）的注记，不碰其它括号、
    不改正文；没有可删的就**原样返回**（不顺手重排空白）。幂等；空/非字符串原样返回。
    """
    if not isinstance(text, str) or not text:
        return text
    out = _SOURCE_LABEL_RE.sub("", text)
    if out == text:
        return text
    out = re.sub(r"[ \t]+(?=[。、！？）】〕])", "", out)  # 标签删掉后日文标点前别留空格
    return re.sub(r"[ \t]{2,}", " ", out).strip()


# 默认生成 prompt（与 RagTalker 一致；业务可经 rag.prompt_file 覆盖）
_DEFAULT_GEN = """你是专业客服助理。请严格依据「检索到的候选知识」回答用户问题。

# 响应要求
1. 严格仅依据候选知识回答，禁止使用模型自身知识，禁止添加知识外的细节/条件/数字/规则。
2. 使用亲切、自然、礼貌、口语化的表达，简洁清晰，适合朗读。
3. **若候选知识为空或不足以回答**：优先基于对话上下文（上一轮摘要、对话状态）回应；
   上下文也不足时，礼貌询问用户更多信息以澄清需求，而不是拒绝回答或编造。
4. **Reasoner 状态与推理（已确认事实/进行中事项/待确认信息/推理结论/上轮提醒）只是对话上下文**：
   用于保持口径一致、避免重复确认已给信息、必要时追问缺失信息；
   **不得把状态当作候选知识来断言新规则**。
5. 只输出回复正文，禁止 Markdown/列表/额外说明。

# 候选知识（JSON 数组，每条含 question/answer/score，可带 pitfall 易错点）
{candidate_kg}

## 知识易错点（候选知识的注意项，属于参考知识的一部分；回答必须规避，为空时忽略）
{knowledge_pitfalls}

## 上一轮对话摘要（为空或首轮时忽略）
{prev_summary}

## Reasoner 状态与推理（为空时忽略；标注截至轮次，是历史状态非当前铁律）
{state_block}

## 用户问题
{user_input}
"""

# KC 不足时的诚实出口（业务可覆盖）
_DEFAULT_INCOMPLETE_MSG = "申し訳ございません、そのご質問については現在お調べしております。少々お待ちいただけますか。"

# branch_2 判不完备时对三条缓存分支的等待上限（秒）：先给它们机会胜出，
# 超时仍未结束才 cancel。避免缓存分支尚在跑时过早切断其可能的有效结果。
KC_INCOMPLETE_HOLD = 10.0

# 等待轮询间隔（秒）：分片轮询三条缓存分支是否已全部结束，全部结束即提前退出等待。
KC_HOLD_POLL_INTERVAL = 0.05


# ── 知识复用缓存（knowledge_reuse_semantic_cache）──
# branch_2 判定完备后，把本轮完备的知识点按「用户 query → 知识点 JSON」写入 session
# 级缓存；后续相似问题（余弦相似度 ≥ 阈值）直接复用这批知识点，跳过远程 KG 召回。

def _parse_reuse_docs(content: str) -> list:
    """解析知识复用缓存的 content（JSON 数组）为标准 docs；非法/空 → []。

    产出 schema 与 KG 服务（kg_service_retriever.retrieve）一致
    （knowledge_id/summary/content/score），使下游 docs_block / format_docs /
    _normalize_docs 无需任何改动即可消费。
    """
    try:
        arr = json.loads(content)
    except Exception:  # noqa: BLE001  非法 JSON → 视为未命中
        return []
    if not isinstance(arr, list):
        return []
    out = []
    for d in arr:
        if not isinstance(d, dict):
            continue
        kid = str(d.get("knowledge_id") or d.get("id") or "").strip()
        if not kid:
            continue                       # 无 knowledge_id 的条目不可用
        try:
            entry = {
                "knowledge_id": kid,
                "summary": str(d.get("summary") or d.get("question") or ""),
                "content": str(d.get("content") or d.get("answer") or ""),
                "score": float(d.get("score") or 0.0),
            }
        except (TypeError, ValueError):     # score 非数值等 → 跳过该条，不让缓存脏数据打挂本轮
            continue
        out.append(entry)
    return out


def _reuse_cache_items(docs: list) -> list:
    """把本轮完备的知识点转成缓存 content 的条目契约（写侧）。

    字段取数回退链与 `_normalize_docs` 一致（兼容 question/answer 与
    knowledge_id/id 两套 schema）。
    """
    items = []
    for d in docs or []:
        if not isinstance(d, dict):
            continue
        items.append({
            "knowledge_id": str(d.get("knowledge_id") or d.get("id") or ""),
            "summary": str(d.get("summary") or d.get("question") or ""),
            "content": str(d.get("content") or d.get("answer") or ""),
            "score": float(d.get("score") or 0.0),
        })
    return items


class KcRagTalker(Talker):
    """带 KC + 相关性的 RAG Talker（单一编排器）：

    检索 → 补召回合并门(MergePolicy) → 判分(Judge→AnswerabilityCard) →
    解决判定(DefectTracker) → 完备:组装生成(Composer)/不完备:出口(ExitPolicy) → 相关性。

    - **KC 生成前**：判检索文档是否足以回答。不足 → 不生成幻觉，publish `KC_INCOMPLETE`
      （payload: query/history/docs，供 reasoner 推导补召回），LLM 生成不完备回应
      （非事实性说明/澄清/引导，失败兜底固定话术），quality_ok=False
    - **补召回合并**：reasoner 的 `re_retrieved_docs` / `retrieve_hints` 在窗口内作为
      候选 docs，由 MergePolicy 裁决能否答当前问题（老：sub-KC 单独判；smart：合并判）
    - **生成层注入**：生成 prompt 带 reasoner 产出块（facts 已确认/待确认、milestones/
      reflection 未解决/inferred），标注截至轮；inferred 走窗口+置信度门槛
    - **检索记录**：每轮把检索到的 docs 写 `last_retrieved_docs`（reasoner 后台任务读取）
    - **相关性生成后**：判回复是否答非所问。答非所问 → quality_ok=False
    - quality_ok = 有答案 且 相关
    """

    def __init__(
        self,
        llm: Any,
        retriever: Any,
        *,
        kc: Optional[Any] = None,                  # 二元 KC（KnowledgeCompleter 或等价对象）
        judge: Optional[Any] = None,               # 判分器（AnswerabilityJudge 或等价对象）
        judge_kind: str = "binary",                # "binary" | "answerability" | "simple"（判分调用适配）
        relevance: Optional[RelevanceChecker] = None,
        hallucination: Optional[Any] = None,       # 幻觉质检器（生成后，与相关性并行；None=不检测）
        claim_support: Optional[Any] = None,       # 断言支持度核验器（仅坏 case 跑；None=不检测）
        hallucination_fallback_on_fail: bool = False,  # 幻觉判坏即兜底（跳过断言级修链）
        answer_available_prompt: Optional[str] = None,  # 缓存答案可用性判断 prompt（未配置=不校验）
        event_bus=None,                # 可选：publish KC_INCOMPLETE
        system_instruction: Optional[str] = None,
        prompt_template: Optional[str] = None,
        incomplete_prompt: Optional[str] = None,   # KC 不足时的不完备回应 prompt
        incomplete_msg: str = _DEFAULT_INCOMPLETE_MSG,
        top_k: int = 5,
        doc_max: int = 5,
        content_max_len: int = 800,
        save_full_docs: bool = True,               # 另存 last_retrieved_docs_full（排查用全文）
        full_docs_content_len: int = 0,            # 全文版每条 content 上限；0=不截
        retrieve_window: int = 2,                  # 补召回合并的轮次窗口（新鲜度）
        infer_window: int = 3,                     # 推理结论注入窗口（轮）
        infer_confidence: float = 0.7,             # 推理结论注入置信度下限
        facts_updater=None,                        # 可选：facts 前台更新器（FactsUpdater）
        history_window: int = 6,                   # 生成注入的最近对话轮数（防 prompt 过长）
        emb_model: Any = None,                     # 语义缓存分支 embedding 模型（可选）
        semantic_enabled: bool = False,            # 是否启用 session 语义缓存抢跑分支
        global_cache: Any = None,                  # 全局语义缓存（外部构建并加载好；None=未启用）
        reuse_cache_ttl: float = 86400.0,          # 知识复用缓存条目 ttl（put 显式传参用）
        # ── 策略组件（None = 老链路缺省组件）──
        merge_policy: Optional[MergePolicy] = None,
        exit_policy: Optional[ExitPolicy] = None,
        defect_tracker: Optional[DefectTracker] = None,
        composer: Optional[Composer] = None,
        cdbr: Optional[Any] = None,                # 可选：检索+补召回合并+判分融合模块（默认 None）
        reflective_retrieval: Optional[Any] = None,  # 可选：反思检索模块（与 cdbr 互斥，默认 None）
        selector: Optional[Any] = None,            # 可选：知识选择门（生成前收窄注入；默认 None=不裁剪）
    ):
        if judge_kind not in ("binary", "answerability", "simple"):
            raise ValueError(
                f"judge_kind 须为 binary|answerability|simple， got {judge_kind!r}")
        self._llm = llm
        self.retriever = retriever
        self._judge = judge if judge is not None else kc   # 统一判分器引用（二元 KC 或判分卡）
        self._judge_kind = judge_kind
        self._relevance = relevance
        self._hallucination = hallucination           # 幻觉质检器（None=不检测，完备分支跳过）
        self._claim_support = claim_support           # 断言核验器（None=不检测，仅坏 case 跑）
        self._hallucination_fallback_on_fail = hallucination_fallback_on_fail  # 幻觉判坏即兜底
        self._answer_available_prompt = answer_available_prompt  # 缓存答案可用性判断 prompt
        self._event_bus = event_bus
        self._system_instruction = system_instruction
        self._prompt = prompt_template or _DEFAULT_GEN
        self._incomplete_prompt = incomplete_prompt
        self._incomplete_msg = incomplete_msg
        self._top_k = top_k
        self._doc_max = doc_max
        self._content_max_len = content_max_len
        self._save_full_docs = save_full_docs
        self._full_docs_content_len = full_docs_content_len
        self._retrieve_window = retrieve_window
        self._infer_window = infer_window
        self._infer_confidence = infer_confidence
        self._facts_updater = facts_updater      # 可选：facts 前台更新（当轮生效）
        self._history_window = history_window    # 生成注入的最近对话轮数
        self._emb_model = emb_model              # 语义缓存分支 embedding 模型（可选）
        self._semantic_enabled = semantic_enabled  # 是否启用 session 语义缓存抢跑分支
        self._global_cache = global_cache          # 全局语义缓存（外部构建并加载好；None=未启用）
        self._global_enabled = global_cache is not None
        self._reuse_cache_ttl = reuse_cache_ttl    # 知识复用缓存条目 ttl（put 显式传参用）
        self._bg_tasks: set = set()                # fire-and-forget 任务持引用（防 GC，见 _spawn_reuse_cache_put）
        # 策略组件（缺省 = 老链路行为）
        self._merge_policy = merge_policy or ExtraAloneMergePolicy()
        self._exit_policy = exit_policy or HonestExitPolicy()
        self._defect_tracker = defect_tracker or NullDefectTracker()
        self._composer = composer or FullStateComposer()
        self._cdbr = cdbr                       # 检索+合并+判分融合模块（None = 老链路两节点）
        self._reflective_retrieval = reflective_retrieval  # 反思检索模块（None = 未启用；与 _cdbr 互斥）
        self._selector = selector               # 知识选择门（None = 不裁剪，注入全量）

    async def _select_knowledge(self, ctx: SessionContext, query: str,
                                docs: list, facts_task=None) -> Optional[Any]:
        """知识选择门调用点（与首轮判分卡并行发出，见 cdbr.CdbrModule.run）。

        先汇合 facts（选择门与判分卡一样要看已确认事实，facts 也是它们共同的输入），
        再交给选择门。整体 fail-open：未装配 / 异常一律返回 None = 不裁剪。
        """
        if self._selector is None:
            return None
        await self._await_facts(facts_task)
        try:
            return await self._selector.select(
                tuple(ctx.history), query,
                docs=docs, facts=ctx.read("facts") or [],
                prev_summary=ctx.gist or "")
        except Exception as e:  # noqa: BLE001 - fail-open：退回注入全量
            logger.warning("KnowledgeSelector 调用失败（本轮不裁剪）: %s", e)
            return None

    async def _await_facts(self, facts_task, meta: Optional[dict] = None) -> None:
        """汇合 facts 更新（fail-open）。只在真正消费 facts 前调用，最大化并行收益。

        shield + BaseException：facts_task 设计为"只创建一次、不主动取消"的后台任务；
        shield 防"await 它的分支被 cancel_others 取消时连带取消 facts_task"（asyncio
        的 await-取消传播语义），BaseException 吞掉 CancelledError 等不阻断主链路。

        meta 非空时把本次汇合等待墙钟记入 meta['timing']['facts_wait_ms']（并行段
        各计各的：facts 与检索/判分并行跑，该值>0 即 facts 是当轮汇合短板）。
        """
        if facts_task is None:
            return
        t0 = time.monotonic()
        try:
            await asyncio.shield(facts_task)
        except BaseException:  # 含 CancelledError：facts 失败/取消不阻断生成/不完备回应
            pass
        finally:
            timing_add(meta, "facts_wait", (time.monotonic() - t0) * 1000)

    # ───────────────────────── 主流程（唯一骨架，子类不得覆写）─────────────────────────

    async def respond(self, ctx: SessionContext, user_input: Message) -> TalkerResult:
        """主入口：facts 前台启动 → 按 semantic_enabled 走外层并发钩子或原逻辑。

        全程包 `usage_sink`：本轮所有 LLM 调用（含并行支路/后台 facts 任务）的
        token 用量按 task_tag → 模块聚合到 `meta["llm_usage"]`（模型+输入/输出
        token），供时延报告回答「耗时耗在哪个模型的多少 token 上」。Guard 层
        （澄清检测等）的 LLM 调用不在本作用域，不在此记账。
        """
        query = user_input.content

        usage: dict = {}          # 模块 → {calls, in_tok, out_tok, model}

        # 0. facts 前台更新（公用：只启动一次，与两个 branch 并行，当轮生效）。
        #    在 usage_sink 作用域**内**创建：contextvar 按创建时刻的上下文继承，
        #    放外面后台 facts 任务的 LLM 用量就记不进本轮账。
        def _sink(tag: str, u: dict) -> None:
            mod = _TASK_TAG_TO_MODULE.get(tag, tag)
            d = usage.setdefault(mod, {"calls": 0, "in_tok": 0, "out_tok": 0,
                                       "model": u.get("model") or ""})
            d["calls"] += 1
            d["in_tok"] += int(u.get("in_tok") or 0)
            d["out_tok"] += int(u.get("out_tok") or 0)

        with usage_sink(_sink):
            facts_task = None
            if self._facts_updater is not None:
                facts_task = asyncio.create_task(
                    self._facts_updater.update(ctx, query))
            if not self._semantic_enabled and not self._global_enabled:
                result = await self._respond_normal(ctx, user_input,
                                                    facts_task=facts_task)
            else:
                result = await self._run_semantic(ctx, user_input,
                                                  facts_task=facts_task)
        if usage:                 # 分支 meta 可能未建/为空——就地补挂
            meta = result.meta if isinstance(result.meta, dict) else None
            if meta is None:
                meta = {}
                result.meta = meta
            merged = meta.setdefault("llm_usage", {})
            for k, v in usage.items():
                if k in merged and isinstance(merged[k], dict):
                    m = merged[k]
                    m["calls"] = m.get("calls", 0) + v["calls"]
                    m["in_tok"] = m.get("in_tok", 0) + v["in_tok"]
                    m["out_tok"] = m.get("out_tok", 0) + v["out_tok"]
                else:
                    merged[k] = v
        # 出口兜底：不是每条路径都经过 `_generate`——语义缓存抢跑、`_claim_fix` 的改写、
        # 策略出口都可能出正文，而缓存里存的旧答案是本次改动**之前**生成、带标签的。
        # 统一在这里清一遍，任何分支都漏不出去。
        result.message.content = _strip_source_labels(result.message.content)
        return result


    async def _run_semantic(self, ctx: SessionContext, user_input: Message,
                            facts_task=None) -> TalkerResult:
        """外层并发策略钩子（默认：三链路语义缓存抢跑）。

        实验变体（如 talker_shx_test）可覆写**此钩子**替换并发策略；
        主流程 `_respond_normal` 对所有变体共享，不在此覆写。
        """
        return await self._respond_semantic(ctx, user_input, facts_task=facts_task)

    async def _respond_normal(self, ctx: SessionContext, user_input: Message,
                              facts_task=None, cancel_others=None) -> TalkerResult:
        """统一主流程（branch_2）：检索 → 合并门 → 判分 → 解决判定 → 生成/出口。

        组件分工：MergePolicy（合并门）/ Judge（判分，经 _judge_card 适配）/
        DefectTracker（解决判定）/ Composer（完备生成组装）/ ExitPolicy（不完备出口）。
        """
        query = user_input.content

        # 1+2. 主检索 + 补召回（三态分派，均产出 (docs, card, judged) 与就地记账 meta）：
        #       ① _reflective_retrieval 反思检索模块（refl 模式；与 _cdbr 互斥，
        #          只在它的分支读 message_prefix 安抚语前缀）；
        #       ② _cdbr CDBR 有界补召回循环模块（现有逻辑，逐字不动，
        #          examples/tsb_conv/cdbr.py，docs_gh/CDBR修正计划书.md §4）；
        #       ③ 老链路两节点（节点1 主检索 + 节点2 MergePolicy 合并门）。
        #       meta 由骨架建空 dict 传入模块记账；outcome.docs 已是最终弹药集，
        #       直接流入节点3 台账（reasoner 唯一知识源口径与实际弹药一致）。
        meta: dict = {}
        message_prefix = ""
        selection = None    # 知识选择门产物：判分完备才非空——cdbr 的「首轮判完备」，
        #                     reflective 的「首轮判完备」或「补检索后二次判分完备」
        #                     （见 cdbr.CdbrOutcome / reflective_retrieval.ReflectiveRetrievalOutcome
        #                     的同名字段）
        spec_gen = None     # 完备生成抢跑句柄（判分完备才消费；见 _consume_spec_gen）
        # 知识选择门的调用点在 CdbrModule（cdbr.py 轮1 判分卡旁）与 ReflectiveRetrieval 内
        # （同为轮1 判分卡旁），所以分支①②都会自己调、自己记账。分支③（老链路两节点）没有
        # 这个结构，把名字记下来、出了 if 统一落 meta——否则「装配了、但这条路径永远不会调」
        # 与「根本没开这个模块」在跑批产物里**完全同形**（都缺 knowledge_select 键），
        # 静默退回全量注入而看不出来。
        selector_path_skip = ""
        if self._reflective_retrieval is not None:
            out = await self._reflective_retrieval.run(self, ctx, query, facts_task, meta)
            docs, card, judged = out.docs, out.card, out.judged
            message_prefix = getattr(out, "message_prefix", "")
            selection = getattr(out, "selection", None)
            spec_gen = getattr(out, "spec_gen", None)
        elif self._cdbr is not None:
            out = await self._cdbr.run(self, ctx, query, facts_task, meta)
            docs, card, judged = out.docs, out.card, out.judged
            selection = getattr(out, "selection", None)
        else:
            # 1. 检索 top-k（知识复用缓存优先：命中即替代远程召回）；
            #    失败不致命 → 空知识走 KC 不完备
            t0 = time.monotonic()
            docs = await self._reuse_retrieve(ctx, query)
            if docs is None:
                try:
                    docs = list(await self.retriever.retrieve(query, top_k=self._top_k) or [])
                except Exception:  # noqa: BLE001
                    docs = []
            timing_add(meta, "retrieval", (time.monotonic() - t0) * 1000, calls=1)
            docs = docs[: self._doc_max]

            meta["docs"] = len(docs)

            # 2. 补召回合并门（MergePolicy 组件；可能顺带完成判分）
            docs, card, judged = await self._merge_policy.apply(
                self, ctx, query, docs, facts_task, meta)
            selector_path_skip = "legacy_path"

        if selector_path_skip and self._selector is not None:
            # 装配了选择门、但本轮走的路径不会调它 → 显式记账（它没被裁掉，是没跑）
            meta["knowledge_select"] = {"skipped": selector_path_skip}

        # 3. 记录本轮检索到的知识列表（reasoner 后台任务读取；覆盖写，
        #    在同轮事件后读取，即"当前轮"检索知识）
        self._write_last_retrieved_docs(ctx, query, docs)

        # 4. 判分（生成前）：合并门未判才判；判分结果统一为 AnswerabilityCard
        if not judged and self._judge is not None:
            card = await self._judge_card(ctx, query, docs, facts_task, meta=meta)
        if card is not None:
            self._write_judge_meta(meta, card)

        # 5. 解决判定（DefectTracker 组件；Null 组件为 no-op；协程——反思模式需 await embedding）
        t0 = time.monotonic()
        resolution, last_defect = await self._defect_tracker.resolve(self, ctx, card, meta)
        timing_add(meta, "resolve", (time.monotonic() - t0) * 1000)

        # 6. 分支：完备（或无判分器）→ 生成 + 相关性；不完备 → 出口策略
        #    反思模式（message_prefix 非空）：最终 message 一律带安抚语前缀
        #    （spec §6.3 / 用户决策 6；其余路径 message_prefix == ""，完全 no-op）
        if card is None or card.is_complete:
            result = await self._respond_complete(ctx, query, docs, card,
                                                  meta, facts_task,
                                                  selection=selection,
                                                  spec_gen=spec_gen)
        else:
            result = await self._exit_policy.exit(self, ctx, query, docs, card,
                                                  resolution, last_defect, meta,
                                                  facts_task, cancel_others)
        if message_prefix and result is not None and result.message is not None:
            result.message.content = message_prefix + (result.message.content or "")
        return result

    async def _judge_card(self, ctx: SessionContext, query: str, docs: list,
                          facts_task=None, meta: Optional[dict] = None) -> Optional[AnswerabilityCard]:
        """判分适配点：二元 KC 或综合弹药判分器 → 统一 AnswerabilityCard。

        - binary：`judge(history, query, docs)`，不等待 facts（与检索并行，行为同老链路）
        - answerability：`judge(history, query, docs=, facts=, inferred=, prev_summary=)`，
          先汇合 facts（综合弹药需要，判分延迟汇合点在此完成）
        - simple：`judge(history, query, docs=)`，不等待 facts（只判「能否完整回答」，
          不看综合弹药；动作结论见 `simple_kc.SimpleKcDetector`）

        meta 非空时统一记账判分墙钟（judge_ms/judge_calls）——cdbr/reflective/合并门/
        语义缓存分支的判分调用全走本入口，计时收敛于此。facts 汇合等待单独记
        facts_wait_ms（不叠进 judge_ms，二者分列）。
        """
        j = self._judge
        if j is None:
            return None
        if self._judge_kind == "simple":
            t0 = time.monotonic()
            try:
                return await j.judge(tuple(ctx.history), query, docs=docs)
            finally:
                timing_add(meta, "judge", (time.monotonic() - t0) * 1000, calls=1)
        if self._judge_kind == "answerability":
            await self._await_facts(facts_task, meta)
            t0 = time.monotonic()
            try:
                return await j.judge(
                    tuple(ctx.history), query,
                    docs=docs,
                    facts=ctx.read("facts") or [],
                    inferred=ctx.read("inferred") or [],
                    prev_summary=ctx.gist or "",
                )
            finally:
                timing_add(meta, "judge", (time.monotonic() - t0) * 1000, calls=1)
        t0 = time.monotonic()
        try:
            verdict = await j.judge(tuple(ctx.history), query, docs)
            return AnswerabilityCard(is_complete=bool(verdict.is_complete))
        finally:
            timing_add(meta, "judge", (time.monotonic() - t0) * 1000, calls=1)

    def _write_judge_meta(self, meta: dict, card: AnswerabilityCard) -> None:
        """判分结果写 meta（口径随判分器类型：二元→kc / 判分卡或 simple→card）。"""
        if self._judge_kind in ("answerability", "simple"):
            meta["card"] = {k: v for k, v in card.__dict__.items()}
        else:
            meta["kc"] = {"is_complete": card.is_complete}

    async def _quality_checks(self, ctx: SessionContext, query: str, answer: str,
                              docs: list, card) -> tuple:
        """对一条回复跑相关性与幻觉两道质检（并行），返回 `(is_relevant, is_faithful,
        可直接并进 meta 的判定块)`。

        **不写 meta**：写不写由调用方决定——修复后的复检结果要不要顶替首轮结论，
        取决于复检有没有通过（见 `_respond_complete`）。返回块而非直接落 meta，
        就是为了让"首轮结论"与"复检结论"都能被拿到。
        """
        checks = []
        # 相关性：history 末尾追加当前轮 query（history 只含本轮之前）合成整段会话输入
        if self._relevance is not None:
            checks.append(("rel", self._relevance.check(
                format_history_w_cur_q(ctx.history, query), answer)))
        # 幻觉：history 与当前轮用户输入分开给出（history 仅用于消解指代，不作事实
        # 依据）；knowledge 用本轮 docs。只在确有参考知识、且本轮确实以 docs 为依据时
        # 才检：无 docs 无可对照；smart 判分卡判本轮该用 facts/inferred 时，回复本就不
        # 以 docs 为准，拿 docs 对照会把用户已确认的事实误判成幻觉。
        # 注意：传入的 docs 应当是**本轮实际注入生成侧的那一份**（smart 链路下即
        # 知识选择门收窄后的 `inject_docs`，见 `_respond_complete`），对照集与模型的
        # 信息面同源。老链路仍是检索全集，两者不完全一致，此处只做最粗的
        # "完全不用 docs 就不检"守卫。
        if self._hallucination is not None and docs and getattr(card, "use_docs", True):
            checks.append(("hall", self._hallucination.check(
                format_history(ctx.history), query, answer,
                format_docs(docs, self._content_max_len),
                # 已确认事实：判官的参考输入。传原始 list，渲染交给 quality._format_facts
                # ——与同文件 answerability / claim support 的既有写法一致。
                facts=ctx.read("facts") or [])))
        if not checks:
            return True, True, {}
        is_relevant = is_faithful = True
        blocks = {}
        for (tag, _), r in zip(checks, await asyncio.gather(*[c for _, c in checks])):
            if tag == "rel":
                is_relevant = r.is_relevant
                # reason 判坏时才有值（正常为 ""，诊断用、不参与判定）；getattr
                # 兜底是为了兼容只返回 is_relevant 的自定义质检器
                blocks["relevance"] = {
                    "label": r.label, "reason": getattr(r, "reason", ""),
                    "is_relevant": is_relevant, "parse_ok": r.parse_ok,
                }
            else:
                is_faithful = r.is_faithful
                # reason 同上：判 0 时模型给的一句话理由，落进 meta 供跑批报告读
                block = {
                    "label": r.label, "code": r.code,
                    "reason": getattr(r, "reason", ""),
                    "is_faithful": r.is_faithful, "parse_ok": r.parse_ok,
                }
                blocks["hallucination"] = block
        return is_relevant, is_faithful, blocks

    async def _claim_fix(self, ctx: SessionContext, query: str, answer: str,
                         docs: list, card, meta: dict, *, mode,
                         is_relevant: bool, is_faithful: bool) -> tuple:
        """断言级核验 + 修复：拆断言 → 逐条并行判 → 按判定 keep/delete → 重写 → 复检。

        **两条触发路径共用这条流程**，`mode` 决定逐条判分跑哪几套：
        - `mode="support"`（幻觉触发）：判有没有出处，删 `unsupport`；
        - `mode="relevance"`（离题触发）：判相关性三档，删 `off_topic`；
        - `mode=("support", "relevance")`（两路同坏）：同一批断言各判一遍，删除集取
          并集，**仍然只重写一次**——离题不再沉没到"复检没过 → 兜底话术"。

        重写不再一律整条删：删除集里每条带 `cause`，`unsupported`（无出处）的断言交
        修复模型据判官 `reason` 决定**最小删改**（只去掉无据片段、留有据部分）还是整条删；
        `off_topic` 的一律整条删。见 `quality.ClaimSupportChecker.repair`。
        **幻觉一路触发时额外给它候选知识当弹药**（`docs=`）：该条断言所讲的事在知识里查得到
        正确写法就**改表述保留**（取值/逻辑/条件都可按知识改准），查不到才删——这是唯一
        能修"说错/说偏"的杠杆；离题路径不给弹药，仍是纯减法。
        传入的 `docs` 与注入生成侧的那一份同源（smart 链路 = 知识选择门收窄后的
        `inject_docs`）：判分对照集、修复弹药、复检三处全跟着它走，模型没被告知的知识
        不能反过来替模型作证。

        另有一种处置：断言级判分跑干净、每条都判到、且一条无据断言都没有时，**推翻**上层
        幻觉粗判（`is_faithful` 转 True，回复本身不动）——见下面 `if not deleted:` 分支。
        **重写版复检没过时**也走同一个推翻语义（`_rewrite_is_clean`），把"改对了却被回复级
        判官否掉"的重写版从兜底话术手里救回来——判据是重写版里的断言**逐条都有据**；
        重写版拆不出任何断言（模型只写了句"恐れ入りますが…"）**不再放行**，一律兜底。

        写 `meta["claim_support"]`（判分明细）与 `meta["repair"]`（处置结果），并返回
        `(answer, is_relevant, is_faithful)`——重写版过了复检（或被断言级判据推翻）就换成它、
        顶层结论一并更新，没过走兜底；没改成则原样返回（**唯一例外**：删除集吃了整条回复、
        模型又原样吐回时，同样走兜底——见下面 `unchanged` 分支）。调用方保证
        `self._claim_support` 非 None。

        `meta["repair"]` 除了处置结果，还留证据：`rewritten`（重写版正文，
        含被复检否掉的那一版）、`after_blocks`（复检的两块判定）、`original`（被换掉的
        原文）、`unchanged_reason`（"没改成"是吐空还是吐回原样——`identical` 可能已触发
        兜底，所以它**不能单独用来推断"用户拿到的是原文"**，得连 `mode` 一起看）、
        `knowledge_armed`（这次修复有没有拿到候选知识当弹药，用于按"带弹药/不带"分层归因）、
        `recheck_claims`（复检没过时对重写版那一遍断言级判分的计数与 `why`，答"凭什么
        推翻/凭什么不推翻"）。复检没过的轮次里，这些是复盘"为什么没过"的唯一入口，
        别再把它们丢掉。
        """
        verdict = await self._claim_support.check(
            format_history(ctx.history), query, answer,
            docs=docs,
            facts=ctx.read("facts") or [],
            inferred=ctx.read("inferred") or [],
            prev_summary=ctx.gist or "",
            mode=mode,
        )
        # 每条 claim 补 cs_reply_num：对齐 eval_pipeline 既有的 claims_detail 契约
        # （eval_pipeline.py:519 的 claims_detail[].cs_reply_num），使自产数据与
        # 外部一致性质检同构，下游可直接吃。
        # 这里记的是**原回复**的断言——下游信号据此报"本轮生成过坏断言"，
        # 与"这轮最后给了用户什么"是两件事，后者看 meta["repair"]。
        if isinstance(mode, (list, tuple)):
            # 双路：每条断言带 status（出处）+ rel（相关性）两份结论，取并集删
            kept, deleted = partition_claims_union(verdict.claims)
            trigger, no_delete_gate = "hallucination+relevance", "no_delete"
        elif mode == "relevance":
            kept, deleted = partition_claims_by_relevance(verdict.claims)
            trigger, no_delete_gate = "relevance", "no_off_topic"
        else:
            kept, deleted = partition_claims(verdict.claims)
            trigger, no_delete_gate = "hallucination", "no_unsupported"
        meta["claim_support"] = {
            "claims": [{**c, "cs_reply_num": ctx.turn_index} for c in verdict.claims],
            "n_claims": verdict.n_claims,
            "n_judged": verdict.n_judged,
            "parse_ok": verdict.parse_ok,
            "split_ok": verdict.split_ok,
            "trigger": trigger,
            "mode": verdict.mode,
            "n_kept": len(kept),
            "n_deleted": len(deleted),
        }

        # 首轮的"坏"结论留一份：重写通过后顶层会被复检结论覆盖，这份是唯一的
        # 存底（谁想统计"本轮生成原本坏了多少"得读这里）。浅拷贝，避免与 meta
        # 里那两个 dict 共享引用后被后续改动带偏。
        before = {"relevance": dict(meta.get("relevance") or {}),
                  "hallucination": dict(meta.get("hallucination") or {})}
        rep = {"attempted": False, "ok": False, "mode": "skip",
               "n_kept": len(kept), "n_deleted": len(deleted),
               "gate": "", "trigger": trigger, "before": before}

        # 幻觉一路到底判过没有：双路触发时同一批断言 support / relevance 各判了一遍。
        judged_support = mode == "support" or (
            isinstance(mode, (list, tuple)) and "support" in mode)

        if not deleted:
            # 一条该删的都没有（逐条判分与上层质检不一致）→ 无可删，不重写也不兜底，
            # 原回复照返。
            rep["gate"] = no_delete_gate
            # "无可删"里藏着两种情形，必须分开：一种是逐条判分**跑干净、每条都判到、且一条
            # 无据断言都没有**——这是比幻觉判官更细的证据，此时"有幻觉"这个粗判该被推翻
            # （幻觉 ⇔ 存在无据断言）。这是"多条采纳知识口径互相矛盾、回复只照抄了其中
            # 一条"那类误判的可靠出口：判官 prompt 里写豁免条款实测不生效（要求它逐维推理
            # 时会退化成固定串）。另一种是判分本身没跑干净（拆失败 / 漏判 / parse 失败）
            # ——一律不动，维持原判（fail-open，宁可漏推翻也不误推翻）。
            if (judged_support and verdict.split_ok and verdict.parse_ok
                    and verdict.n_claims > 0 and verdict.n_judged == verdict.n_claims):
                # 覆写 meta["hallucination"] 到 final 语义（簿记方式与下面"重写通过复检"
                # 一致），下游 gen_hallucinated / gen_quality_reject 随之静默；判官原判仍
                # 在 rep["before"]["hallucination"] 里可追溯。
                hall_block = dict(meta.get("hallucination") or {})
                hall_block.update(
                    is_faithful=True,
                    label=getattr(self._hallucination, "FAITHFUL", "faithful"),
                    overridden_by="claim_support_no_unsourced",
                )
                meta["hallucination"] = hall_block
                is_faithful = True
                rep["hall_override"] = True
        else:
            # 重写前的原文先留一份：下面两支都会把 answer 换掉（过了复检→换重写版，
            # 没过→换兜底话术），换掉之后 `meta["claim_support"]["claims"]` 只剩断言，
            # 原文再无别处可查。
            orig_answer = answer
            # 弹药**只给"幻觉判官触发"的这一次修复**（`not is_faithful`）：判它错的是
            # "用了知识外的内容 / 说偏了"，正是候选知识能修的；离题触发（is_faithful
            # 仍为 True）与断言层自判的 unsupport 都给空，走纯减法、行为与加弹药前一致。
            armed = [] if is_faithful else list(docs or [])
            new_answer = await self._claim_support.repair(
                format_history(ctx.history), query, answer,
                kept=kept, deleted=deleted, prev_summary=ctx.gist or "",
                docs=armed)
            rep["knowledge_armed"] = bool(armed)
            if not new_answer or new_answer == answer.strip():
                # **没改成**（无可删 / 提示词没挂 / LLM 异常 / 模型吐空 / 改了个
                # 一模一样的）→ 原回复不动。这一支必须与下面的"复检没过"分开：
                # 混起来就会出现"提示词没挂上 → 好答案被换成兜底话术"的静默事故。
                rep["gate"] = "unchanged"
                # 两种"没改成"要分得开：模型吐空 / 提示词没挂（`empty`）是链路故障，
                # 吐回一模一样的原文（`identical`）是模型看过删除指令仍原样吐回——
                # `empty` 一律留原文，`identical` 见下面的例外。
                rep["unchanged_reason"] = "empty" if not new_answer else "identical"
                # **例外（`identical` + 全删空）**：删除集吃掉了整条回复（`not kept`），
                # 也就是说没有一条断言是判过"该留"的，而模型看着"全删空 → 如实说"的指令
                # 把原文原样吐了回来。此时原样返回等于整条质检白跑——原文正是判官要清掉
                # 的东西；§6 要的"如实说"不必再求模型，兜底话术就是它。
                # 判据与首轮推翻分支逐字同构（逐条判分跑干净：拆成功、每条都判到、
                # 至少一条），判分不干净一律 fail-open 留原文——宁可漏兜底也不误兜底。
                #
                # 只收"全删空"这一档：`n_kept>0`（还有判过该留的断言）时仍走上面那条
                # fail-open——那类回复留着的部分是有据的，且模型回吐有时是"删除指令本身
                # 可疑"（如「AまたはB」被拆成两条各称必要条件）的信号，不能一律换兜底。
                # `empty` 同样不改判：它是链路故障（含"修复 prompt 没挂上"这种部署态），
                # 拿它触发兜底就会把每个判坏的轮次都换成固定话术，正是注释开头那个事故。
                if (rep["unchanged_reason"] == "identical" and not kept
                        and verdict.split_ok and verdict.parse_ok
                        and verdict.n_claims > 0
                        and verdict.n_judged == verdict.n_claims):
                    answer = self._incomplete_msg
                    rep["mode"] = "fallback"
            else:
                rep["attempted"] = True
                rep["original"] = orig_answer
                rep["rewritten"] = new_answer
                # 重写版重走**同样两道质检、同样两个守卫**——它是给用户的候选，
                # 得跟首轮答案受一样的检验。
                r_rel, r_faithful, r_blocks = await self._quality_checks(
                    ctx, query, new_answer, docs, card)
                ok = r_rel and r_faithful
                rep.update(ok=ok, after={"is_relevant": r_rel, "is_faithful": r_faithful},
                           gate="passed" if ok else ("rel" if not r_rel else "hall"))
                # 复检的两块判定照存一份：过后复检通过时它们并进 meta 顶层，**没过时
                # 原先整块丢弃**，于是"复检为什么没过"事后无从回答（幻觉判官本身也只吐
                # 一个字符、没有理由字段）。`after` 的两个布尔不够用，这里留原始块。
                rep["after_blocks"] = r_blocks
                if ok:
                    # 展示重写版：顶层结论改成**对它的复检结论**，使 quality_ok 与
                    # 下游信号描述的都是真正返回的那条回复（gen_hallucinated 随之静默）。
                    answer, is_relevant, is_faithful = new_answer, r_rel, r_faithful
                    meta.update(r_blocks)
                    rep["mode"] = "rewrite"
                elif r_rel and await self._rewrite_is_clean(
                        ctx, query, new_answer, docs, rep):
                    # 复检没过、但坏在幻觉一路，且**断言级**判据对重写版放行 → 推翻
                    # 回复级粗判，展示重写版。放行条件是重写版里的断言**逐条都有据**
                    # （`clean`）——细判据比粗判官更细的证据。
                    #
                    # 为什么需要这一支：重写版正是照着断言级判据拆出的无据断言裁出来的，
                    # 细判据说"干净"，回复级粗判却仍喊 hallucinated——上一支会让**改对了
                    # 的回复**沉没成固定兜底话术（实测 8 题兜底里 5 题属此类：重写版减掉
                    # 的无据片段之后全文有据，判官仍不认）。两个判据打架时不该一律让粗的赢。
                    #
                    # 只救幻觉这一路：答非所问是回复级属性，重写版必须自己过相关性
                    # （`r_rel` 为假直接走兜底，不看断言级结论）。
                    hall_block = dict(r_blocks.get("hallucination") or {})
                    hall_block.update(
                        is_faithful=True,
                        label=getattr(self._hallucination, "FAITHFUL", "faithful"),
                        overridden_by="rewrite_claim_no_unsourced",
                    )
                    meta.update({**r_blocks, "hallucination": hall_block})
                    answer, is_relevant, is_faithful = new_answer, r_rel, True
                    rep["mode"] = "rewrite"
                    rep["hall_override"] = hall_block["overridden_by"]
                else:
                    # 复检没过 → 兜底策略（固定话术），不展示重写版。顶层结论仍是
                    # 首轮原判（`_quality_checks` 不写 meta，这里无需回滚），本轮
                    # "生成坏了"这个事实不因为兜底而消失。
                    answer = self._incomplete_msg
                    rep["mode"] = "fallback"
        meta["repair"] = rep
        return answer, is_relevant, is_faithful

    async def _rewrite_is_clean(self, ctx: SessionContext, query: str, answer: str,
                                docs: list, rep: dict) -> bool:
        """对重写版再跑一次**断言级**判分，回答"这版还能不能违反'无据'"。

        推翻条件与首轮 `if not deleted:` 分支同构（只换被检文本），语义都是
        幻觉 ⇔ 存在无据断言。判分没跑干净（拆失败 / 漏判 / parse 失败）一律不推翻——
        fail-open，宁可兜底也不误推。

        **只有一种情形放行**：`clean`——重写版里的断言逐条都有据（细判据比粗判官更细
        的证据）。

        **`no_claims`（重写版一条事实断言都拆不出）不再放行**：它此前靠"零断言 ⇒ 零无据
        断言"这条空真推理放行（`rewrite_asserts_nothing`），但那个结论本身要靠本函数里
        这次调用才拿得到，省不了开销，却把"模型改完只写了句『恐れ入りますが…』"也当成
        答案交付。现在一律退回兜底，`overridden_by` 只剩 `clean` 一个取值。

        证据落 `rep["recheck_claims"]`（首轮 `after_blocks` 只记回复级判官那两块，
        答不了"断言级为什么说它干净"）；调用失败按"不干净"处理，退回兜底话术。
        其中 `why` 仍把几种病因分开记：`unsourced`（真拆出无据断言）与 `no_claims`
        （拆不出任何断言）**处置已相同**（都兜底），但不能合并——`n_claims`/`n_deleted`
        两个计数分不出来（`no_claims` 的 `n_deleted` 也是 0），复盘时要靠 `why` 认病因。
        """
        try:
            v = await self._claim_support.check(
                format_history(ctx.history), query, answer,
                docs=docs,
                facts=ctx.read("facts") or [],
                inferred=ctx.read("inferred") or [],
                prev_summary=ctx.gist or "",
                mode="support",
            )
        except Exception as e:  # noqa: BLE001
            rep["recheck_claims"] = {"error": f"{type(e).__name__}: {e}"}
            return False
        _, deleted = partition_claims(v.claims)
        why = "clean"
        if not v.split_ok:
            why = "split_failed"
        elif not v.parse_ok:
            why = "parse_failed"
        elif v.n_claims <= 0:
            why = "no_claims"
        elif v.n_judged != v.n_claims:
            why = "unjudged"
        elif deleted:
            why = "unsourced"
        rep["recheck_claims"] = {
            "n_claims": v.n_claims, "n_judged": v.n_judged,
            "n_deleted": len(deleted), "split_ok": v.split_ok,
            "parse_ok": v.parse_ok, "why": why,
        }
        return why == "clean"

    # ───────────────────────── 完备生成抢跑（首判/复判 ∥ 主生成；P1-6 含 facts 抢跑）─────────────────────────

    def launch_spec_gen(self, ctx: SessionContext, query: str, docs: list,
                        facts_task=None, phase: str = "first") -> SpecGenHandle:
        """发起完备生成抢跑：生成与首判/复判**并行**，判分卡出来后再守门消费。

        调用点在 SimpleReflectiveRetrieval（docs 就绪、判分 LLM 发出前）。
        生成输入（docs/history/facts/query）不依赖判分卡——判分卡只做完备性
        门控（GatedAmmunitionComposer 不读判分卡 use_*），故抢跑与串行的
        prompt 逐字相等（消费点再逐字比对兜底，见 `_consume_spec_gen`）。
        P1-6 facts 抢跑：发射点**同步深拷贝快照** `ctx.read("facts")`（更新前
        的表）传入任务体——生成不再等 facts 落地，表未变守门直接采用（全额
        遮蔽首判），表变了任务体内取消重发（见 `_speculative_gen`）；快照取在
        发射点而非任务体内，消除与 facts 完成时刻的竞态。
        token 用量经 usage_sink contextvar 记入本轮 rag 键——白跑/重发的轮次
        如实多次记生成调用（A/B 报表可按 meta["spec_gen"] 归因）。
        """
        facts = copy.deepcopy(ctx.read("facts") or [])
        task = asyncio.create_task(
            self._speculative_gen(ctx, query, docs, facts_task, facts))
        return SpecGenHandle(task=task, phase=phase)

    async def _speculative_gen(self, ctx: SessionContext, query: str, docs: list,
                               facts_task=None, facts: Optional[list] = None) -> tuple:
        """抢跑任务体（P1-6 facts 抢跑）：旧表快照组 prompt 立即生成，
        facts 落地后比对，prompt 有变 → 取消在途 + 新表重发。

        - **Phase 1（发射解耦）**：快照表（`launch_spec_gen` 发射点深拷贝；
          直呼本体的兜底在体内快照）组 prompt → 立即 `_generate`——生成
          起跑点不再等 facts LLM（第 6 步实测的 ~0.73s facts 尾巴从关键
          路径上消失）。prompt 与串行共用同一 Composer，仅 facts 来源换成
          快照：表未变时与串行逐字相等；
        - **Phase 2（变化取消重发）**：并行等 facts 落地（shield，同
          `_await_facts` 口径），重跑一次 prompt 组装（当前表）并与 Phase 1
          逐字比对——**相等**（表未变，或仅 source_quote 等不进 prompt 的
          字段变化）→ 继续等在途生成；**不等**（表变了，或 gist 等其他
          进 prompt 的状态中途变）→ cancel 在途生成 + 新 prompt 重发一次，
          时间线回落第 6 步现状（facts 汇合后才起跑）。比对取 prompt 级而非
          表级：只有真会影响生成的变化才付重发成本，且与消费守门同一判据；
        - facts LLM 异常（fail-open 不动表）→ prompt 相等 → 在途生成照常
          采用；
        - **不写 meta、不落任何副作用**（同第 6 步约定，缓存写/注入观测都在
          消费点之后执行，白跑轮次不污染任何状态）；
        - 返回 `(prompt, answer, gen_ms, info)`；info = P1-6 投机观测
          （facts_changed / gen_before_facts / facts_wait_ms，facts_task
          为 None 时 None），由 `_consume_spec_gen` 并入 spec_gen 记账。
        重发的生成调用与首次同样经 usage_sink 记账；被取消的在途调用
        后端可能照常出全量 token 而 usage 漏记（观测口径见第 7 步记录）。
        """
        if facts is None:
            facts = copy.deepcopy(ctx.read("facts") or [])

        async def _gen_once(p: str) -> tuple:
            t0 = time.monotonic()
            answer = await self._generate(p)
            return answer, (time.monotonic() - t0) * 1000

        # Phase 1：旧表快照组 prompt，立即起跑生成
        prompt = self._gen_prompt(ctx, query, docs, None, facts=facts)
        t_launch = time.monotonic()
        gen_task = asyncio.create_task(_gen_once(prompt))
        info = None

        async def _reap() -> None:
            """取消并汇合在途生成（消费异常/取消，防孤立任务）。"""
            gen_task.cancel()
            with contextlib.suppress(BaseException):
                await gen_task

        if facts_task is not None:
            # Phase 2：并行等 facts 落地（本任务被 discard → 连带取消在途生成）
            facts_pre_done = facts_task.done()
            t0 = time.monotonic()
            try:
                await asyncio.shield(facts_task)
            except asyncio.CancelledError:
                await _reap()
                raise
            except BaseException:  # noqa: BLE001 - fail-open：facts 失败不动表，视同无变化
                pass
            t_facts = time.monotonic()
            info = {
                "facts_changed": False,
                "gen_before_facts": (not facts_pre_done) and (t_launch < t_facts),
                "facts_wait_ms": (t_facts - t0) * 1000,
            }
            # 表（或任何进 prompt 的状态）变了 → 取消在途、新表重组重发
            prompt_now = self._gen_prompt(ctx, query, docs, None)
            if prompt_now != prompt:
                info["facts_changed"] = True
                await _reap()
                prompt = prompt_now
                answer, gen_ms = await _gen_once(prompt)
                return prompt, answer, gen_ms, info
        try:
            answer, gen_ms = await gen_task
        except asyncio.CancelledError:
            await _reap()
            raise
        return prompt, answer, gen_ms, info

    async def _consume_spec_gen(self, spec: SpecGenHandle, prompt: str,
                                meta: dict) -> Optional[str]:
        """消费抢跑生成（判分已确认完备）：prompt 逐字相等且非空 → 采用。

        任一不满足 → 弃用并回退**串行生成**（等价性兜底，调用方回退）：
        - `prompt_mismatch`：Composer 读判分卡（如 `{confidence_level}`）、知识
          选择门收窄了注入、或 facts/gist 等状态在重发后仍变了（P1-6 的
          重发已用新表，残余 mismatch 必是其他原因，`facts_changed` 标记
          并行可查）→ 抢跑 prompt ≠ 串行 prompt，必须串行重生成；
        - `empty` / `error`：抢跑调用失败（`_generate` 内已把 LLM 异常吞成空串）
          → 回退相当于失败重试一次；
        - `cancelled`：抢跑任务已被取消（不应发生——不完备轮在 SimpleReflective
          Retrieval 内就地 discard，不会走到消费点）。
        采用时把抢跑的生成墙钟记入 generate 计时（口径与串行一致：仅 LLM 段，
        重发轮记重发那次）。P1-6 投机观测（info）并入句柄随 spec_gen 记账。
        """
        try:
            sprompt, answer, gen_ms, info = await spec.task
        except asyncio.CancelledError:
            if spec.task.cancelled():
                spec.fallback = "cancelled"
                record_spec_gen(meta, spec)
                return None
            raise
        except BaseException as e:  # noqa: BLE001 - 抢跑失败按无结果处理
            logger.warning("speculative_gen 抢跑生成失败（回退串行）: %s", e)
            spec.fallback = "error"
            record_spec_gen(meta, spec)
            return None
        spec.apply_info(info)
        if sprompt != prompt:
            spec.fallback = "prompt_mismatch"
        elif not answer:
            spec.fallback = "empty"
        else:
            spec.used = True
            timing_add(meta, "generate", gen_ms, calls=1)
            record_spec_gen(meta, spec)
            return answer
        record_spec_gen(meta, spec)
        return None

    async def _respond_complete(self, ctx: SessionContext, query: str, docs: list,
                                card, meta: dict, facts_task,
                                selection=None,
                                spec_gen: Optional[SpecGenHandle] = None) -> TalkerResult:
        """完备分支：facts 汇合 → 预算归零(Tracker) → 组装(Composer) → 生成 → 双质检。

        生成后两个质检**并行**跑（asyncio.gather）：相关性（答非所问）+ 幻觉（与采纳
        知识一致）。并行是必要的——串行会把两次 LLM 调用叠成两倍墙钟时延，而两者
        互不依赖，都要等答案先出来。

        任一不通过再补一条**修**的链路（`_claim_fix`）：拆断言 → 逐条判定 →
        keep/delete（无据的还可在修复时做最小删改）→ 重写一版 → **重写版再走一遍同样
        两道质检**，过了才给用户；坏在幻觉一路时再由**断言级**判据复核一次（`_rewrite_is_clean`：
        重写版里的断言**逐条都有据**才算过），过了就推翻粗判；再不过才走兜底。
        """
        await self._await_facts(facts_task, meta)
        self._defect_tracker.on_complete(self, ctx, meta)
        # 知识选择门（判分完备才非空：首轮判完备，或反思检索补检索后二次判分完备）：
        # 用选中的 ≤top_k 条替换注入
        # 生成侧的参考知识。**注入与生成后质检共用这一份**（`inject_docs`）——幻觉
        # 判官与断言级核查吃的对照集必须**等于模型实际看到的信息面**：拿全量当对照，
        # 模型没被给过的那条文档会替模型"作证"，防幻觉闸门反而比信息面更松。
        # 例外只有复用缓存写入（下面 `_spawn_reuse_cache_put`），它必须走全量
        # `docs`——写子集会污染后续轮的召回。
        inject_docs = docs
        if selection is not None and selection.docs:
            inject_docs = list(selection.docs)
            # `n_dropped`（与特别知识矛盾）与 `n_conflict_dropped`（候选互相矛盾、
            # 按票数排掉的少数）是两个口子，分开记；`conflicts` 是裁决明细。
            select_meta = selection.as_meta()
            # `n_in` 以选择门实际看到的候选数为准（候选窗可比判分窗宽，ids 可能
            # 落在判分窗之外）。手工构造的 selection 没有该值（0）→ 退回判分窗条数。
            if not select_meta.get("n_in"):
                select_meta["n_in"] = len(docs)
            # `pool` 是检索器返回的原始池（判分窗/候选窗都是它的前缀），有则记；
            # 老链路无此口径，不补空字段，保持 meta 形状稳定。
            if isinstance(meta.get("pool"), int):
                select_meta["pool_size"] = meta["pool"]
            meta["knowledge_select"] = select_meta
        # 观测对齐：记录生成侧**实际看到**的参考知识。选择门裁剪后可能比检索集窄，
        # 也可能含判分窗之外（候选窗内）的条目；单独存一份，和 `last_retrieved_docs`
        # 并存，复盘时才能分清「召回了什么」与「模型看到了什么」。
        self._write_injected_docs(ctx, query, inject_docs)
        # 知识完备：异步把本轮知识点写入知识复用缓存（不 await、不阻塞生成）。
        # 口径是**全量 docs**：选择门的子集只服务本轮注入，写进缓存会把子集灌给
        # 后续轮当召回源。
        self._spawn_reuse_cache_put(ctx, query, docs)
        prompt = self._gen_prompt(ctx, query, inject_docs, card)
        meta["prompt"] = prompt
        # 完备生成抢跑：判分已确认完备 → 先消费抢跑结果（prompt 逐字守门），
        # 未抢跑/不满足/失败 → 回退串行生成——与未开抢跑时逐字等价。
        answer = None
        if spec_gen is not None:
            answer = await self._consume_spec_gen(spec_gen, prompt, meta)
        if answer is None:
            t0 = time.monotonic()
            answer = await self._generate(prompt)
            timing_add(meta, "generate", (time.monotonic() - t0) * 1000, calls=1)

        t0 = time.monotonic()
        is_relevant, is_faithful, blocks = await self._quality_checks(
            ctx, query, answer, inject_docs, card)
        timing_add(meta, "quality", (time.monotonic() - t0) * 1000,
                   calls=len(blocks) if isinstance(blocks, dict) else 0)
        meta.update(blocks)
        meta["is_relevant"] = is_relevant

        # 硬闸（可选）：幻觉判官判坏即兜底，不进入断言级修链。
        # 与相关性无关——幻觉这一路判坏就直接交兜底（相关性分支一并跳过）。
        # 记账结构与 `_claim_fix` 的 repair 块对齐，跑批产物可直接按 gate 筛。
        if not is_faithful and self._hallucination_fallback_on_fail:
            meta["repair"] = {
                "attempted": False, "ok": False, "mode": "fallback",
                "n_kept": 0, "n_deleted": 0,
                "gate": "hallucination_fallback_on_fail",
                "trigger": "hallucination",
                "before": {"relevance": dict(meta.get("relevance") or {}),
                           "hallucination": dict(meta.get("hallucination") or {})},
            }
            return TalkerResult(
                message=Message(role=Role.ASSISTANT, content=self._incomplete_msg),
                route=self._composer.complete_route,
                quality_ok=False,
                meta=meta,
            )

        # 断言级核验 + 修复：检出幻觉**或**答非所问才跑（好 case 零开销），把回复拆成
        # 若干断言、逐条并行判定，定位到"哪一句坏了"而不只是"这轮坏了"，再按判定重写。
        # 触发条件依赖上面质检的结果，故无法并进那次 gather；串行追加。
        # **两路同坏**时对同一批断言各判一遍、删除集取并集——一次重写同时治幻觉与离题。
        # 旧做法是"优先走幻觉，离题留给复检"，代价是复检没过就整条换成兜底话术，
        # 把改写版里"有据但不切题"的内容一并丢掉；取并集后离题也进了删除集，不再沉没。
        # 仍然**只重写一次**：复检没过就兜底，不做二次重写（避免调用翻倍）。
        # 不需要额外判"有没有依据可对照"：幻觉检查的前置就是 docs 非空
        # （见 `_quality_checks` 里的守卫），所以 is_faithful=False 必然带着非空 docs。
        # 下面整条 `_claim_fix` 同样吃 `inject_docs`：断言级核查、复检、以及幻觉一路的
        # 修复弹药，口径与注入、与上面两道质检保持一致。
        if not is_faithful and not is_relevant:
            mode = ("support", "relevance")
        elif not is_faithful:
            mode = "support"
        elif not is_relevant:
            mode = "relevance"
        else:
            mode = None
        if self._claim_support is not None and mode:
            t0 = time.monotonic()
            answer, is_relevant, is_faithful = await self._claim_fix(
                ctx, query, answer, inject_docs, card, meta, mode=mode,
                is_relevant=is_relevant, is_faithful=is_faithful)
            timing_add(meta, "repair", (time.monotonic() - t0) * 1000)

        quality_ok = bool(answer) and is_relevant and is_faithful
        return TalkerResult(
            message=Message(role=Role.ASSISTANT, content=answer or ""),
            route=self._composer.complete_route,
            quality_ok=quality_ok,
            meta=meta,
        )

    # ── 知识复用缓存（knowledge_reuse_semantic_cache）──

    async def _reuse_retrieve(self, ctx: SessionContext, query: str) -> Optional[list]:
        """知识复用缓存优先检索：命中返回标准化 docs；不可用/未命中/异常 → None。

        调用方（cdbr 轮1 / 骨架 else 分支）把它作为**第一步召回的替代来源**：
        返回 None 即回落原有远程检索，返回 docs 则跳过远程检索，后续流程一行不变。

        阈值（config 的 knowledge_reuse_semantic_cache.similarity_threshold）与
        content 非空由缓存自身保证：SemanticCacheRetriever.retrieve 已在内部按
        self._similarity_threshold 过滤并按 score 降序返回，故此处不复检。
        """
        cache = (getattr(ctx, "runtime", None) or {}).get("knowledge_reuse_semantic_cache")
        if cache is None or self._emb_model is None:
            return None
        try:
            emb = await self._emb_model.embed_single(query)
            results = await cache.retrieve(emb, top_k=1)
        except Exception as e:  # noqa: BLE001  编码/检索失败 → 回落远程检索
            logger.warning("knowledge_reuse retrieve failed: %s", e)
            return None
        if not results:
            return None
        best = results[0]                        # 相似度最高者（retrieve 已降序）
        docs = _parse_reuse_docs(best.get("content") or "")
        return docs or None                      # content 空/非法 JSON → None → 回落远程检索

    def _spawn_reuse_cache_put(self, ctx: SessionContext, query: str, docs: list) -> None:
        """完备分支：异步写入知识复用缓存（失败只告警，不影响主流程）。"""
        cache = (getattr(ctx, "runtime", None) or {}).get("knowledge_reuse_semantic_cache")
        if cache is None or self._emb_model is None or not docs:
            return
        task = asyncio.create_task(self._put_reuse_cache(cache, query, docs))
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def _put_reuse_cache(self, cache, query: str, docs: list) -> None:
        """写入一条「用户 query → 本轮完备知识点」缓存条目（异常只告警）。"""
        try:
            emb = await self._emb_model.embed_single(query)
            await cache.put(
                embedding=emb,
                embedding_type=EMBEDDING_TYPE_USER_QUERY,
                knowledge_id=str(uuid.uuid4()),
                summary=query,
                content=json.dumps(_reuse_cache_items(docs), ensure_ascii=False),
                content_type=CONTENT_TYPE_RAW,
                score=0.0,
                ttl=self._reuse_cache_ttl,
            )
        except Exception as e:  # noqa: BLE001  落盘失败不影响本轮回复
            logger.warning("knowledge_reuse put failed: %s", e)

    def _publish_kc_incomplete(self, ctx: SessionContext, query: str, docs: list,
                               **extra_payload) -> None:
        """publish KC_INCOMPLETE（payload: query/history/docs + 可选缺陷画像字段）。"""
        if self._event_bus is None:
            return
        payload = {
            "turn": ctx.turn_index,
            "query": query,
            "history": format_history(ctx.history),
            "docs": format_docs(docs, self._content_max_len),
        }
        payload.update(extra_payload)
        self._event_bus.publish(Event(ctx.session_id, EventType.KC_INCOMPLETE, payload))

    # ───────────────────────── 语义缓存四链路（默认外层并发抢跑）─────────────────────────

    async def _respond_semantic(self, ctx: SessionContext, user_input: Message,
                                facts_task=None) -> TalkerResult:
        """语义缓存并发入口：session generated / session raw / global / branch_2 四路抢跑。

        分支协作（相互影响、并发运行）：
        - 任一分支**最先产出 is_relevant=true 的有效结果** → 取消其余三条未完成任务并返回；
        - `_branch_gen` 召回为空 / is_relevant=false → 自行弃权（返回 None）；
        - `_branch_raw` 召回为空 / is_complete=false / is_relevant=false → 自行弃权；
        - `_branch_global` 召回为空 / is_relevant=false → 自行弃权；
        - `_respond_normal`（branch_2）**不主动取消自己**，只可能被被动取消；它走向
          `KC_INCOMPLETE` 时先等三条缓存分支结束（最长 `KC_INCOMPLETE_HOLD` 秒），再取消它们，
          然后按 `_respond_normal` 现有逻辑执行。

        缓存来源：`ctx.runtime`（SessionManager 经 session_runtime_factory 挂的每会话运行时
        附件，键 "raw_semantic_cache" / "generated_semantic_cache"）+ 外部构建的 `global_cache`；
        三者皆无 → 退回原逻辑。
        """
        query = user_input.content
        runtime = getattr(ctx, "runtime", None) or {}
        gen_cache = runtime.get("generated_semantic_cache")
        raw_cache = runtime.get("raw_semantic_cache")
        global_cache = self._global_cache
        if (gen_cache is None and raw_cache is None and global_cache is None) \
                or self._emb_model is None:
            return await self._respond_normal(ctx, user_input, facts_task=facts_task)

        t0 = time.monotonic()

        # 公共前置：一次 embedding（三条缓存分支共用；失败 → query_emb=None，各分支自行弃权）
        query_emb = None
        try:
            query_emb = await self._emb_model.embed_single(query)
        except Exception as e:  # noqa: BLE001 - 编码失败 → 三条缓存分支均弃权
            logger.warning("semantic_cache branch embed failed: %s", e)
        pre_timing: dict = {}
        timing_add(pre_timing, "embed", (time.monotonic() - t0) * 1000, calls=1)

        # 分路墙钟（各分支 task 从启动到完成/取消的耗时，记入 branch_ms；并行重叠）
        branch_ms: Dict[str, float] = {}

        # 闭包延迟绑定互相取消：四个 task 赋值后才被调度执行，lambda 内引用已存在
        b_gen = b_raw = b_global = b2 = None

        def _cancel_except(keep):
            for t in (b_gen, b_raw, b_global, b2):
                if t is not None and t is not keep and not t.done():
                    t.cancel()

        async def _wrap_gen():
            s = time.monotonic()
            try:
                return await self._branch_gen(ctx, user_input, query_emb, gen_cache, facts_task,
                    cancel_others=lambda: _cancel_except(b_gen))
            finally:
                branch_ms["gen"] = round((time.monotonic() - s) * 1000, 1)

        async def _wrap_raw():
            s = time.monotonic()
            try:
                return await self._branch_raw(ctx, user_input, query_emb, raw_cache, facts_task,
                    cancel_others=lambda: _cancel_except(b_raw))
            finally:
                branch_ms["raw"] = round((time.monotonic() - s) * 1000, 1)

        async def _wrap_global():
            s = time.monotonic()
            try:
                return await self._branch_global(ctx, user_input, query_emb, global_cache,
                    cancel_others=lambda: _cancel_except(b_global))
            finally:
                branch_ms["global"] = round((time.monotonic() - s) * 1000, 1)

        async def _b2_cancel_others():
            """branch_2 不完备时的取消时机：先等三条缓存分支结束（最长 KC_INCOMPLETE_HOLD 秒），
            再取消它们。等待期间若某条缓存分支胜出，它会取消 b2（CancelledError 自然传播，
            不在此 suppress），b2 随即终止、不 publish KC_INCOMPLETE。
            """
            deadline = time.monotonic() + KC_INCOMPLETE_HOLD
            while time.monotonic() < deadline:
                if all(t is None or t.done() for t in (b_gen, b_raw, b_global)):
                    break
                await asyncio.sleep(KC_HOLD_POLL_INTERVAL)
            _cancel_except(b2)

        async def _wrap_b2():
            s = time.monotonic()
            try:
                return await self._respond_normal(ctx, user_input, facts_task=facts_task,
                    cancel_others=_b2_cancel_others)
            finally:
                branch_ms["b2"] = round((time.monotonic() - s) * 1000, 1)

        b_gen = asyncio.create_task(_wrap_gen())
        b_raw = asyncio.create_task(_wrap_raw())
        if global_cache is not None:
            b_global = asyncio.create_task(_wrap_global())
        b2 = asyncio.create_task(_wrap_b2())

        # 仲裁：等第一个返回有效结果（非 None）的分支，取消其余并返回。被取消的 task 会被
        # `asyncio.wait` 当作"完成"先返回，跳过即可（其取消方已返回有效结果）。
        pending = {t for t in (b_gen, b_raw, b_global, b2) if t is not None}
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                if task.cancelled():
                    continue
                try:
                    r = task.result()
                except BaseException:  # noqa: BLE001 - 异常/取消均视为弃权
                    r = None
                if r is not None:
                    for t in pending:
                        t.cancel()
                    for t in pending:
                        with contextlib.suppress(BaseException):
                            await t
                    # 胜出分支挂账：公共 embedding 耗时 + 各分路墙钟（胜者自身计时
                    # 已在其 meta.timing；branch_ms/embed_ms 补齐抢跑视图）
                    if isinstance(getattr(r, "meta", None), dict):
                        tm = r.meta.setdefault("timing", {})
                        tm.update(pre_timing.get("timing") or {})
                        tm["branch_ms"] = dict(branch_ms)
                    return r
        # 兜底：全部弃权（理论不达，branch_2 恒返回有效结果）
        return await self._respond_normal(ctx, user_input, facts_task=facts_task)

    async def _branch_gen(self, ctx: SessionContext, user_input: Message,
                          query_emb, gen_cache, facts_task,
                          cancel_others) -> Optional[TalkerResult]:
        """branch_1_gen（session generated）：generated 缓存 top1 → 双检 → 抢跑直回。

        用 query embedding 检索 generated_semantic_cache（库内全是预生成答案），取 top1，
        解析 `答案__condition__条件` 得到真答案与适用条件，再**并发**跑两道校验：
        - 答非所问（RelevanceChecker）
        - 答案可用性（condition 非空：适用条件能否确认成立、且未被对话推翻；
          condition 为空：答案前提与用户已确认事实 / 客服已陈述内容是否吻合）
        双通过才抢跑；任一不过 → 弃权（返回 None），让其他分支或正常链路接手。
        弃权场景：缓存未挂载 / 无 embedding / 空检索 / 内容为空 / 任一校验不过。
        """
        route = "kc_rag_session_cache_generated"
        query = user_input.content
        if gen_cache is None or query_emb is None:
            return None
        try:
            results = await gen_cache.retrieve(query_emb, top_k=1)
        except Exception as e:  # noqa: BLE001
            logger.warning("branch_gen retrieve failed: %s", e)
            results = []
        if not results:
            return None
        best = max(results, key=lambda d: float(d.get("score", 0.0) or 0.0))
        answer, condition = split_answer_condition(best.get("content") or "")
        answer = answer.strip()
        if not answer:
            return None
        # 双检并发：答非所问 × 答案可用性。condition 为空同样送校——此时 prompt 走
        # 「事实核对」路径（答案前提 vs 用户已确认事实 / 客服已陈述内容）。低阈值命中
        # 的缓存条目绝大多数无 condition（实测 t=0.65 下 68/80），若按 condition 非空
        # 才校验，这批恰好全部漏网。未配置 prompt → 仍旧不校验（与改造前行为一致）。
        check_avail = bool(self._answer_available_prompt)
        kinds: list = []
        coros: list = []
        if self._relevance is not None:
            kinds.append("rel")
            coros.append(self._relevance.check(
                format_history_w_cur_q(ctx.history, query), answer))
        if check_avail:
            kinds.append("avail")
            coros.append(self._check_answer_available(ctx, query, answer, condition))
        t0 = time.monotonic()
        verdicts = dict(zip(kinds, await asyncio.gather(*coros))) if coros else {}
        is_relevant = verdicts["rel"].is_relevant if "rel" in verdicts else True
        is_available = verdicts["avail"] if "avail" in verdicts else True
        if not (is_relevant and is_available):
            return None
        cancel_others()
        meta: dict = {
            "semantic_cache_knowledges": results,
            "semantic_cache_hit_rate": gen_cache._metrics.cache_hit_rate,
            "is_relevant": is_relevant,
            "is_available": is_available,
            "answer_condition": condition,
        }
        timing_add(meta, "quality", (time.monotonic() - t0) * 1000,
                   calls=len(kinds))
        return TalkerResult(
            message=Message(role=Role.ASSISTANT, content=answer),
            route=route,
            quality_ok=bool(answer) and is_relevant,
            meta=meta,
        )

    async def _branch_raw(self, ctx: SessionContext, user_input: Message,
                          query_emb, raw_cache, facts_task,
                          cancel_others) -> Optional[TalkerResult]:
        """branch_1_raw（session raw）：raw 缓存 top5 → KC → Gen → Relevance → 抢跑。

        用 query embedding 检索 raw_semantic_cache top5。弃权（返回 None）：缓存未挂载 /
        无 embedding / 空检索 / KC 不过 / Relevance 不过（不生成幻觉）。
        """
        route = "kc_rag_session_cache_raw"
        query = user_input.content
        if raw_cache is None or query_emb is None:
            return None
        try:
            results = await raw_cache.retrieve(query_emb, top_k=5)
        except Exception as e:  # noqa: BLE001
            logger.warning("branch_raw retrieve failed: %s", e)
            results = []
        if not results:
            return None
        complete = True
        tm: dict = {}                       # 分支内计时（弃权即丢，胜出才随 meta 落账）
        if self._judge is not None:
            card = await self._judge_card(ctx, query, results, facts_task=None, meta=tm)
            complete = bool(card.is_complete) if card is not None else True
        if not complete:
            return None                    # raw 知识不足 → 弃权，交给其他分支
        await self._await_facts(facts_task, tm)
        prompt = self._gen_prompt(ctx, query, results, None)
        t0 = time.monotonic()
        answer = await self._generate(prompt)
        timing_add(tm, "generate", (time.monotonic() - t0) * 1000, calls=1)
        # 相关性生成后（答非所问检测）
        is_relevant = True
        if self._relevance is not None:
            t0 = time.monotonic()
            rv = await self._relevance.check(format_history_w_cur_q(ctx.history, query), answer)
            timing_add(tm, "quality", (time.monotonic() - t0) * 1000, calls=1)
            is_relevant = rv.is_relevant
        if not is_relevant:
            return None
        cancel_others()
        meta: dict = {
            "semantic_cache_knowledges": results,
            "semantic_cache_hit_rate": raw_cache._metrics.cache_hit_rate,
            "is_relevant": is_relevant,
            "docs": len(results),
        }
        if tm.get("timing"):
            meta["timing"] = tm["timing"]
        return TalkerResult(
            message=Message(role=Role.ASSISTANT, content=answer or ""),
            route=route,
            quality_ok=bool(answer) and is_relevant,
            meta=meta,
        )

    async def _branch_global(self, ctx: SessionContext, user_input: Message,
                             query_emb, global_cache,
                             cancel_others) -> Optional[TalkerResult]:
        """branch_global（全局缓存）：global 缓存 top1 → Relevance → 抢跑直回。

        用 query embedding 检索全局语义缓存（库内全是预生成答案），取 top1 content 为 answer
        直接回复。弃权（返回 None）：缓存未挂载 / 无 embedding / 空检索 / 内容为空 / Relevance 不过。
        """
        route = "kc_rag_global_cache_generated"
        query = user_input.content
        if global_cache is None or query_emb is None:
            return None
        try:
            results = await global_cache.retrieve(query_emb, top_k=1)
        except Exception as e:  # noqa: BLE001
            logger.warning("branch_global retrieve failed: %s", e)
            results = []
        if not results:
            return None
        best = max(results, key=lambda d: float(d.get("score", 0.0) or 0.0))
        answer = (best.get("content") or "").strip()
        if not answer:
            return None
        # 答非所问检测：history 末尾追加当前轮 query
        is_relevant = True
        t0 = time.monotonic()
        if self._relevance is not None:
            rv = await self._relevance.check(
                format_history_w_cur_q(ctx.history, query), answer)
            is_relevant = rv.is_relevant
            quality_ms = (time.monotonic() - t0) * 1000
        else:
            quality_ms = 0.0
        if not is_relevant:
            return None
        cancel_others()
        meta: dict = {
            "semantic_cache_knowledges": results,
            "semantic_cache_hit_rate": global_cache._metrics.cache_hit_rate,
            "is_relevant": is_relevant,
        }
        timing_add(meta, "quality", quality_ms, calls=1 if self._relevance is not None else 0)
        return TalkerResult(
            message=Message(role=Role.ASSISTANT, content=answer or ""),
            route=route,
            quality_ok=bool(answer) and is_relevant,
            meta=meta,
        )

    # ───────────────────────── 步骤原语（组件回引复用）─────────────────────────

    async def _check_answer_available(self, ctx: SessionContext, query: str,
                                      answer: str, condition: str) -> bool:
        """缓存答案可用性判断：这条预生成答案能否直接当作当前轮的回复。

        两条判定路径（见 prompt 文件，由 condition 是否为空决定）：
        - condition 非空：核对适用条件能否确认成立，且其前提未被对话推翻；
        - condition 为空：退化为事实核对——答案前提 vs 用户已确认事实 / 客服已陈述内容。
        直接用 self._llm + 配置指定的 prompt（`semantic_cache.session_semantic_cache.
        generated_answer_available_prompt`）。history 不含当前轮（query 单独传入）。
        **fail-closed**：LLM 异常 / JSON 解析失败 / 非布尔值 → False，调用方据此弃权、
        回落正常链路（对比 RelevanceChecker 的 fail-open：宁可漏吐缓存，不可放错答案）。
        """
        if not self._answer_available_prompt:
            return True                       # 未配置 → 不做校验（与改造前行为一致）
        prompt = (
            self._answer_available_prompt
            .replace("{history}", format_history(tuple(ctx.history)) or "（なし）")
            .replace("{user_input}", query or "")
            .replace("{answer}", answer or "")
            .replace("{condition}", condition or "")
        )
        try:
            raw = await self._llm.chat(prompt, task_tag="answer_available")
        except Exception as e:  # noqa: BLE001 - fail-closed
            logger.warning("answer_available 调用失败: %s", e)
            return False
        data = extract_json(raw)
        if isinstance(data, dict):
            v = data.get("is_available")
            if v is None:
                v = data.get("is_avaiable")    # 兼容需求文档的拼写
            if isinstance(v, bool):
                return v
            if isinstance(v, str) and v.strip().lower() in ("true", "false"):
                return v.strip().lower() == "true"
        logger.warning("answer_available 解析失败: %r", (raw or "")[:200])
        return False

    def _gen_prompt(self, ctx: SessionContext, query: str, docs: list,
                    card=None, facts: Optional[list] = None) -> str:
        """生成 prompt 组装（Composer 组件）：默认全量状态块，smart 为裁剪弹药。

        `facts`：P1-6 facts 抢跑的**快照表**（None = 读 ctx 当前表）——抢跑
        任务体用更新前的旧表组 prompt；表未变时与串行组出的 prompt 逐字相等。
        """
        return self._composer.compose(self, ctx, query, docs, card, facts=facts)

    def _build_gen_prompt(self, query: str, docs: list, gist: str,
                          state_block: str = "", pitfall_block: str = "",
                          history_dialog: str = "") -> str:
        """拼生成 prompt（FullStateComposer 用；独立方法便于 meta 记录，保持无状态）。

        `history_dialog`：最近对话历史（保持上下文一致 / 理解纠正轨迹）。
        `pitfall_block`：知识易错点参考块（候选知识的注意项，回答必须规避；空时忽略）。
        """
        return (
            self._prompt
            .replace("{user_input}", query or "")
            .replace("{candidate_kg}", self._format_knowledge(docs))
            .replace("{knowledge_pitfalls}", pitfall_block or "")
            .replace("{prev_summary}", gist or "")
            .replace("{state_block}", state_block or "")
            .replace("{history_dialog}", history_dialog or "")
        )

    def _pitfall_block(self, ctx: SessionContext) -> str:
        """知识易错点参考块：把 knowledge_pitfalls 渲染为候选知识的一部分（生成 prompt 注入）。

        易错点属于参考知识（非对话状态），Talker 回答必须规避；空列表返回空串（占位忽略）。
        """
        pitfalls = [p for p in (ctx.read("knowledge_pitfalls") or []) if p.get("pitfall")]
        if not pitfalls:
            return ""
        items = []
        for p in pitfalls:
            line = p["pitfall"]
            # if p.get("reason"):
            #     line += f"（依据：{p['reason']}）"
            items.append(f"- {line}")
        return "\n".join(items)

    async def _generate(self, prompt: str, *,
                        with_system_instruction: bool = True) -> str:
        """用已拼好的 prompt 生成回复（prompt 由调用方构造/记录，保持无状态）。

        with_system_instruction=False 供自带角色设定的 prompt（如 smart 策略模板）
        使用——对齐老链路不完备分支 _generate_incomplete 不带 system 的口径，
        保证 A/B 两臂不完备回应的角色设定来源一致（均以模板内角色定义为准）。
        """
        try:
            text = await self._llm.chat(
                prompt,
                system_instruction=(self._system_instruction
                                    if with_system_instruction else None),
                task_tag="rag",
            )
        except Exception:  # noqa: BLE001
            return ""
        # 同一段正文后面还要过质检、拆断言、进缓存——在这里先清掉来源标签，
        # 下游看到的就是最终正文（缓存存进去的也是干净的）。
        return _strip_source_labels(text)

    def _state_block(self, ctx: SessionContext,
                     facts: Optional[list] = None) -> str:
        """生成层·reasoner 产出块（状态/提醒/增益），注入 `{state_block}`。

        - **状态块**：facts（已确认 / 待确认分块）+ milestones(open/in_progress) ——
          累积状态不设硬窗口（靠自身 update/resolve），标注"截至第 N 轮"
        - **提醒块**：reflection_notes 未解决条目（resolved 即不注入）
        - **增益块**：inferred —— 节流产物，窗口 + 置信度双门槛，过期/低置信整条不注入

        `facts`：P1-6 facts 抢跑的快照表（None = 读 ctx 当前表）。注意快照口径
        不含 `updated_at_turn`（待确认块"截至第 N 轮"标注仍读 ctx）——仅 smart
        链路（GatedAmmunitionComposer）启用抢跑，当前无此组合；真组合时由
        消费守门兜底。
        """
        turn = ctx.turn_index
        blocks = []

        # 状态块：facts —— 前台当轮更新（FactsUpdater 生成前完成），非历史滞后状态。
        # 一张信息表两种条目：confirmed（已确认事实）/ unconfirmed（待确认信息）
        fact_list = facts if facts is not None else (ctx.read("facts") or [])
        confirmed = [f for f in fact_list
                     if f.get("key") and f.get("status") != "unconfirmed"]
        unconfirmed = [f for f in fact_list
                       if f.get("key") and f.get("status") == "unconfirmed"]
        if confirmed:
            items = [f"- {f.get('key')}: {f.get('value')}" for f in confirmed]
            # 最新确认即当轮（updated_at 兜底），不再标"截至第 N 轮"
            blocks.append("## 已确认事实（当前对话最新确认）\n" + "\n".join(items))
        if unconfirmed:
            items = [f"- {f.get('key')}（{f.get('why_needed', '')}）" for f in unconfirmed]
            as_of = ctx.updated_at_turn.get("facts", turn)
            blocks.append(f"## 待确认信息（截至第 {as_of} 轮）\n" + "\n".join(items))
        # 状态块：milestones(open/in_progress)
        milestones = [m for m in (ctx.read("milestones") or [])
                      if m.get("status") in ("open", "in_progress")]
        if milestones:
            items = [f"- {m.get('label')}（{m.get('status')}）" for m in milestones if m.get("label")]
            if items:
                as_of = ctx.updated_at_turn.get("milestones", turn)
                blocks.append(f"## 进行中事项（截至第 {as_of} 轮）\n" + "\n".join(items))

        # 提醒块：reflection_notes 未解决
        notes = [n for n in (ctx.read("reflection_notes") or []) if not n.get("resolved")]
        if notes:
            items = [f"- [{n.get('type', 'other')}] {n.get('note')}"
                     for n in notes if n.get("note")]
            if items:
                as_of = ctx.updated_at_turn.get("reflection_notes", turn)
                blocks.append(f"## 上轮提醒（截至第 {as_of} 轮）\n" + "\n".join(items))

        # 增益块：inferred 资格判定卡片（窗口 + 置信度）
        inferred = [i for i in (ctx.read("inferred") or [])
                    if i.get("conclusion")
                    and self._fresh(i.get("created_at_turn", 0), turn, self._infer_window)
                    and float(i.get("confidence", 0) or 0) >= self._infer_confidence]
        if inferred:
            items = []
            for i in inferred:
                txt = f"- [{i.get('verdict', '?')}] {i.get('conclusion')}"
                missing = i.get("missing") or []
                if missing:
                    txt += f"（缺: {'、'.join(missing)}）"
                txt += f"（置信度 {i.get('confidence')}）"
                items.append(txt)
            as_of = max((i.get("created_at_turn", 0) for i in inferred), default=turn)
            blocks.append(f"## 资格判定（截至第 {as_of} 轮）\n" + "\n".join(items))

        return "\n\n".join(blocks)

    def _format_knowledge(self, docs: list) -> str:
        items = []
        for d in docs:
            question = (d.get("question") or d.get("summary") or "").strip()[:200]
            answer = (d.get("answer") or d.get("content") or "").strip().replace("\n", " ")[:self._content_max_len]
            items.append({
                "question": question,
                "answer": answer,
                "score": round(float(d.get("score", 0.0) or 0.0), 4),
            })
        return json.dumps(items, ensure_ascii=False)

    def _write_last_retrieved_docs(self, ctx: SessionContext, query: str, docs: list) -> None:
        """写本轮检索知识（覆盖写）。

        - `last_retrieved_docs`：reasoner 后台任务读的版本，summary/content 各截 200 字
          （易错点 / 资格判定等 prompt 的体积与既有口径不变）。
        - `last_retrieved_docs_full`：`save_full_docs` 开启时另存一份不截断、保留换行的
          原文，只供 debug 快照 / 跑批 xlsx 排查（`ctx.persistent` 整体透出，无需改快照）。
        """
        self._write_docs_snapshot(ctx, "last_retrieved_docs", query, docs)

    def _write_injected_docs(self, ctx: SessionContext, query: str, docs: list) -> None:
        """写本轮**生成侧实际看到**的参考知识（选择门裁剪之后）。

        与 `last_retrieved_docs` 分开存：选择门可能裁掉检索集里的条目，也可能选进
        候选窗内、判分窗外的第 6~8 条——两者不相等时，复盘必须能分清「召回了什么」
        与「模型看到了什么」。键形状与 `last_retrieved_docs` 完全一致。
        """
        self._write_docs_snapshot(ctx, "last_injected_docs", query, docs)

    def _write_docs_snapshot(self, ctx: SessionContext, key: str,
                             query: str, docs: list) -> None:
        """按 `key` / `key_full` 两个键写本轮文档快照（截断口径见调用方）。"""
        ctx.write(key, {
            "at_turn": ctx.turn_index,
            "query": query,
            "docs": self._normalize_docs(docs),
        })
        if self._save_full_docs:
            ctx.write(key + "_full", {
                "at_turn": ctx.turn_index,
                "query": query,
                "docs": self._normalize_docs(
                    docs, summary_len=0, content_len=self._full_docs_content_len,
                    replace_newlines=False),
            })

    @staticmethod
    def _normalize_docs(docs: list, *, summary_len: int = 200, content_len: int = 200,
                        replace_newlines: bool = True) -> list:
        """归一化检索 docs 为 reasoner 后台任务的最小字段（knowledge_id/summary/content）。

        输出键对齐通用 knowledge_id/summary/content 契约；
        取数回退链保留（主 retriever 的 question/answer 旧 schema 兼容）。
        `summary_len`/`content_len` 为 0 表示不截断（全文版排查用）。
        """
        def _clip(text: str, limit: int) -> str:
            return text if not limit or limit <= 0 else text[:limit]

        out = []
        for d in docs:
            content = (d.get("content") or d.get("answer") or "").strip()
            if replace_newlines:
                content = content.replace("\n", " ")
            out.append({
                "knowledge_id": (d.get("knowledge_id") or d.get("id")
                                 or d.get("question") or d.get("summary") or "").strip(),
                "summary": _clip((d.get("summary") or d.get("question") or "").strip(),
                                 summary_len),
                "content": _clip(content, content_len),
            })
        return out

    @staticmethod
    def _merge_docs(docs: list, extra: list, doc_max: int) -> list:
        """合并补召回 docs（按 knowledge_id/id/question 去重，保持原顺序，限 doc_max）。"""
        out = list(docs)
        seen = {d.get("knowledge_id") or d.get("id") or d.get("question")
                for d in out if d.get("knowledge_id") or d.get("id") or d.get("question")}
        for d in extra:
            if len(out) >= doc_max:
                break
            did = d.get("knowledge_id") or d.get("id") or d.get("question")
            if not did or did in seen:
                continue
            seen.add(did)
            out.append(d)
        return out[:doc_max]

    async def _candidate_extra_docs(self, ctx: SessionContext, query: str) -> tuple[str, list]:
        """凑齐补召回候选 docs（不判相关性，交给合并门）。返回 `(source, docs)`。

        - `recovered`：读状态 `re_retrieved_docs`（reasoner 已检索）
        - `hints`：拿 `retrieve_hints` 现场检索
        只在不完备后的轮次窗口内有效；窗口外/无候选 → `("none", [])`。
        """
        turn = ctx.turn_index
        recovered = ctx.read("re_retrieved_docs") or {}
        rdocs = recovered.get("docs") or []
        if rdocs and self._fresh(recovered.get("at_turn", 0), turn):
            return "recovered", rdocs[: self._doc_max]

        hints = ctx.read("retrieve_hints") or {}
        hs = hints.get("hints") or []
        if hs and self._fresh(hints.get("at_turn", 0), turn):
            extra: list = []
            for h in hs[:3]:
                q = h.get("query")
                if not q:
                    continue
                try:
                    extra.extend(list(await self.retriever.retrieve(q, top_k=3) or []))
                except Exception as e:  # noqa: BLE001 - 单条 hint 失败不阻断
                    logger.warning("KcRagTalker hint retrieve failed (%s): %s", q, e)
            return "hints", (self._merge_docs([], extra, self._doc_max) if extra else [])
        return "none", []

    def _fresh(self, at_turn: int, turn: int, window: Optional[int] = None) -> bool:
        """新鲜度：距写时刻 ≤ 窗口（默认补召回窗口；inferred 用其自身窗口）。"""
        w = self._retrieve_window if window is None else window
        return bool(at_turn) and (turn - at_turn) <= w

    def _build_incomplete_prompt(self, query: str, docs: list, gist: str, history) -> str:
        """拼 KC 不完备回应 prompt（独立方法：respond 记录进 meta 后传入，避免实例状态）。"""
        return (
            self._incomplete_prompt
            .replace("{history}", format_history(history) or "（なし）")
            .replace("{user_input}", query or "")
            .replace("{docs}", format_docs(docs, self._content_max_len))
            .replace("{prev_summary}", gist or "")
        )

    async def _generate_incomplete(self, prompt: str) -> str:
        """KC 不足时的回应：用已拼好的 prompt 生成非事实性说明/澄清/引导，失败兜底固定话术。

        prompt 硬约束禁止断言任何文档之外的事实，保证"说明引导但不编造"。
        """
        if not self._incomplete_prompt:
            return self._incomplete_msg
        try:
            text = (await self._llm.chat(prompt, task_tag="kc_incomplete") or "").strip()
            if text:
                return text
        except Exception as e:  # noqa: BLE001
            logger.warning("KcRagTalker incomplete generation failed: %s", e)
        return self._incomplete_msg


# ══════════════════════════════════════════════════════════════════════
# 工厂：create_talker（单一入口）
# ══════════════════════════════════════════════════════════════════════

def create_talker(config: Dict[str, Any], event_bus=None, retriever=None,
                  global_cache=None, facts_updater=None):
    """从配置创建真实 RAG Talker（单一入口）。

    顶层 `talker` 字段取值 `"smart_talker"` → smart 组件组（综合弹药判分 + 策略
    路由 + 缺陷画像 + 带引证生成，第二/三阶段）；取值 `"talker_shx_test"` → 三链路语义
    缓存变体（KcRagTalker shx 实现，用于对比实验）；否则（`"talker"`，默认）走
    `quality.enable_judge` 为真 → KcRagTalker（检索→KC→生成→相关性），否则 RagTalker。
    `event_bus`（可选）：KcRagTalker 用它 publish KC_INCOMPLETE。
    `retriever`（可选）：复用外部构建的检索器（与 reasoner 共享，避免双实例）；缺省自建。
    `global_cache`（可选）：全局语义缓存（`build_global_cache` 外部构建并加载好；
    不可用传 None → talker 不启用 global 分支）。
    `facts_updater`（可选）：FactsUpdater 实例，talker 前台同步更新 facts（当轮生效）。
    """
    retriever = retriever or build_retriever(config)
    if config.get("talker", "talker") == "smart_talker":
        from examples.tsb_conv.smart_talker import create_smart_talker
        return create_smart_talker(config, event_bus=event_bus, retriever=retriever,
                                   global_cache=global_cache, facts_updater=facts_updater)
    if config.get("talker", "talker") == "talker_shx_test":
        from examples.tsb_conv.talker_shx_test import create_talker_shx
        return create_talker_shx(config, event_bus=event_bus, retriever=retriever,
                                 facts_updater=facts_updater)
    quality = config.get("quality") or {}
    if str(quality.get("kc_type") or "").strip().lower() == "simple_kc":
        # kc_type 只在 smart_talker 的装配里被消费；其余链路（KcRagTalker 二元 KC /
        # RagTalker）不读它。点名提示，避免「配了却以为生效」。
        logger.warning(
            "quality.kc_type=simple_kc 仅在 talker=smart_talker 生效；"
            "当前 talker=%r 不消费该字段。", config.get("talker", "talker"))
    if quality.get("enable_judge", False):
        return _build_kc_rag(config, retriever, event_bus, global_cache=global_cache,
                             facts_updater=facts_updater)
    return _build_rag(config, retriever)


def build_retriever(config: Dict[str, Any]):
    """从配置创建检索器（source: `vector` 内存 / `kg_service` 纯查询 / `es` 外部 ES）。"""
    retriever_cfg = config.get("retriever") or {}
    source = retriever_cfg.get("source", "es")
    top_k = int((config.get("rag") or {}).get("top_k", 5))

    if source == "vector":
        return VectorRetriever(
            embedding=create_embedding(config["embedding"]),
            top_k=top_k,
            embed_field=retriever_cfg.get("embed_field", "question"),
        )
    if source == "kg_service":
        kg = retriever_cfg.get("kg_service") or {}
        return KgServiceRetriever(
            endpoint=kg.get("endpoint", ""),
            top_k=int(kg.get("top_k", top_k)),
            mode=kg.get("mode", "G-global"),
            project_id=kg.get("project_id", "TSB"),
            query_config=kg.get("query_config"),
            timeout=float(kg.get("timeout", 10.0)),
        )

    es = config["es"]
    return EsRetriever(
        index_name=es["index_name"],
        url=es["url"],
        embedding=create_embedding(config["embedding"]),
        min_score=float(es.get("min_score", 0.0)),
    )


def _resolve_db_path(db_jsonl_path: Optional[str]) -> Optional[Path]:
    """解析 global_semantic_cache 的 db_jsonl_path：绝对路径直接用；相对先按 cwd，再按 HOME 兜底。"""
    if not db_jsonl_path:
        return None
    p = Path(db_jsonl_path)
    if p.is_absolute():
        return p
    if p.exists():
        return p
    home_p = Path.home() / p
    if home_p.exists():
        return home_p
    return p


async def build_global_cache(config: Dict[str, Any]) -> Optional[SemanticCacheRetriever]:
    """读 config.semantic_cache.global_semantic_cache，构建并加载全局缓存；不可用返回 None。

    与 build_retriever 平行：在外部（app 组装阶段）构建好，经 create_talker 的 global_cache
    参数传入 KcRagTalker；global_semantic_cache 不在 available_semantic_cache、db_jsonl_path
    缺失时返回 None（talker 内部据此不启用 global 分支）。
    """
    semantic_cfg = config.get("semantic_cache", {}) or {}
    available = semantic_cfg.get("available_semantic_cache", [])
    if "global_semantic_cache" not in available:
        return None
    gcfg = semantic_cfg.get("global_semantic_cache", {}) or {}
    db_path = _resolve_db_path(gcfg.get("db_jsonl_path"))
    if db_path is None or not db_path.exists():
        logger.warning("global_semantic_cache db_jsonl_path 不可用: %s", db_path)
        return None
    cache = SemanticCacheRetriever(
        dimension=int(gcfg.get("dimension", 1024)),
        max_size=int(gcfg.get("max_size", 1500)),
        default_ttl=float(gcfg.get("ttl", 86400)),
        similarity_threshold=float(gcfg.get("similarity_threshold", 0.87)),
    )
    rows = [json.loads(line) for line in db_path.open(encoding="utf-8") if line.strip()]
    for r in rows:
        await cache.put(
            embedding=np.asarray(r["embedding"], dtype=np.float32),
            embedding_type=r.get("embedding_type", EMBEDDING_TYPE_PREDICT),
            knowledge_id=r.get("knowledge_id", ""),
            summary=r.get("summary") or r.get("standard_question", ""),
            content=r.get("content") or r.get("cache_answer", ""),
            content_type=r.get("content_type", CONTENT_TYPE_GENERATED),
            score=float(r.get("score", 1.0)),
        )
    logger.info("global_semantic_cache 已加载 %d 条", cache.size)
    return cache


def _build_rag(config: Dict[str, Any], retriever) -> RagTalker:
    """普通 RagTalker：检索 → 生成（无质检）。

    `llm_generate` 路由（P1-7 按模块替换）：该链无判分器，主 llm 即生成 llm，
    配了 `llm_generate` 块就单换生成；缺省回退主 `llm`。
    """
    llm = create_llm(config.get("llm_generate") or config["llm"])
    rag = config.get("rag", {})
    return RagTalker(
        llm=llm,
        retriever=retriever,
        top_k=int(rag.get("top_k", 5)),
        doc_max=int(rag.get("doc_max", 5)),
        content_max_len=int(rag.get("content_max_len", 800)),
        history_window=int(rag.get("history_window_turns", 0)),
        prompt_template=_load_prompt(rag.get("prompt_file")),
        system_instruction=rag.get("system_instruction"),
        query_rewrite_prompt=_load_prompt(rag.get("query_rewrite_prompt_file")),
        query_rewrite_history_window=int(rag.get("query_rewrite_history_turns", 0)),
    )


def _build_kc_rag(config: Dict[str, Any], retriever, event_bus,
                  global_cache=None, facts_updater=None):
    """KcRagTalker：检索 → KC(生成前) → 生成 → 相关性(生成后)（老链路组件缺省）。"""
    llm = create_llm(config["llm"])
    rag = config.get("rag", {})
    quality = config.get("quality") or {}
    reasoner_cfg = config.get("reasoner") or {}
    kc, relevance = create_quality_judges(config, llm)
    hallucination = create_hallucination_checker(config, llm)
    claim_support = create_claim_support_checker(config, llm)
    # 语义缓存配置：可用列表 + session 子配置 + 知识复用子配置
    semantic_cfg = config.get("semantic_cache", {}) or {}
    available = semantic_cfg.get("available_semantic_cache", [])
    reuse_cfg = semantic_cfg.get("knowledge_reuse_semantic_cache", {}) or {}
    # session 语义缓存抢跑分支：session_semantic_cache 可用 且 enabled_tasks 含
    # semantic_cache / pre_semantic_cache 任一（两者都写同一套双缓存，talker 都应读）
    _enabled = reasoner_cfg.get("enabled_tasks") or []
    enable_sc = ("session_semantic_cache" in available and
                 any(t in _enabled for t in ("semantic_cache", "pre_semantic_cache")))
    # emb_model：session / global / 知识复用 任一缓存分支需要 embedding
    emb_model = create_embedding(config["embedding"]) if (
        enable_sc or "global_semantic_cache" in available
        or "knowledge_reuse_semantic_cache" in available) else None

    common = dict(
        llm=llm,
        retriever=retriever,
        kc=kc,
        relevance=relevance,
        hallucination=hallucination,
        claim_support=claim_support,
        hallucination_fallback_on_fail=bool(
            quality.get("hallucination_fallback_on_fail", False)),
        answer_available_prompt=_load_answer_available_prompt(config),
        event_bus=event_bus,
        facts_updater=facts_updater,
        top_k=int(rag.get("top_k", 5)),
        doc_max=int(rag.get("doc_max", 5)),
        content_max_len=int(rag.get("content_max_len", 800)),
        save_full_docs=bool(rag.get("save_full_retrieved_docs", True)),
        full_docs_content_len=int(rag.get("full_retrieved_docs_content_len", 0)),
        system_instruction=rag.get("system_instruction"),
        incomplete_prompt=_load_prompt(quality.get("incomplete_prompt_file")),
        retrieve_window=int(reasoner_cfg.get("retrieve_window_turns", 2)),
        infer_window=int(rag.get("infer_window_turns", 3)),
        infer_confidence=float(rag.get("infer_confidence", 0.7)),
        history_window=int(rag.get("history_window_turns", 6)),
        emb_model=emb_model,
        semantic_enabled=enable_sc,
        global_cache=global_cache,
        reuse_cache_ttl=float(reuse_cfg.get("ttl", 86400)),
    )
    common["prompt_template"] = _load_prompt(rag.get("prompt_file"))
    return KcRagTalker(**common)


def _load_prompt(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    return Path(path).read_text(encoding="utf-8")


def _load_answer_available_prompt(config: Dict[str, Any]) -> Optional[str]:
    """取缓存答案可用性判断 prompt 文本（未配置 / 文件不存在 → None = 不启用校验）。

    路径来自 `semantic_cache.session_semantic_cache.generated_answer_available_prompt`；
    None 时 Talker 跳过可用性校验，行为同改造前。
    """
    session_cfg = ((config.get("semantic_cache") or {}).get("session_semantic_cache") or {})
    path = session_cfg.get("generated_answer_available_prompt")
    if not path or not Path(path).exists():
        if path:
            logger.warning("generated_answer_available_prompt 不存在: %s，跳过可用性校验", path)
        return None
    return _load_prompt(path)