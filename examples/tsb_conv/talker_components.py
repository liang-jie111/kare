"""Talker 策略组件层：单一编排器（talker.KcRagTalker）的可插拔扩展点。

设计（对应 docs/Talker多人协同扩展架构_从子类派生到组件化.md）：
- 流程骨架只有一份（编排器的 `respond` / `_respond_normal`），任何变体**不再覆写**；
- 变体差异全部下沉为四个策略组件，经构造注入、按配置装配：
  * `MergePolicy`    补召回合并门（ExtraAlone=老 sub-KC 单独判 / MergedFull=smart 合并判）
  * `DefectTracker`  缺陷画像与解决判定（Null=不追踪 / DefectProfile=smart 画像）
  * `ExitPolicy`     不完备出口（HonestExit=老诚实出口 / StrategyRoute=smart 策略路由）
  * `Composer`       完备分支生成组装（FullState=老全量状态块 / GatedAmmunition=smart 裁剪弹药）
- 组件通过 `talker` 回引（首参）复用编排器原语（检索/判分/生成/发布事件），
  与编排器解耦、可独立替换与测试。

多人协作约定：
- 改骨架（respond/_respond_normal）= 改所有变体，需全体 review；
- 改单个组件 = 只影响使用该组件的变体，组件所有者自行负责（配套契约测试）。
"""

from __future__ import annotations

import json
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from kare.core import Message, Role, SessionContext, TalkerResult

from examples.tsb_conv.perf_timing import timing_add

from examples.tsb_conv.quality import (
    AnswerabilityCard,
    format_history,
)

logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════
# 策略常量（smart 策略路由用；route 后缀）
# ══════════════════════════════════════════════════════════════════════

S_DIRECT = "direct"            # 完备→直接作答（带引证）
S_PARTIAL = "partial"          # 部分覆盖→部分作答 + 缺口说明
S_CONDITIONAL = "conditional"  # 需分情形/冲突→条件式作答 + 归属询问
S_CLARIFY = "clarify"          # 缺前提→针对性澄清（单轮一问）
S_VERIFY = "verify"            # 需核查→承诺核查 + 方向性信息
S_HONEST = "honest"            # 确答不了→诚实出口

# 澄清预算：连续追问上限轮次（超过即升级）
CLARIFY_BUDGET = 2


@dataclass
class Resolution:
    """解决判定结果（status: solved / partial / unsolved）。"""

    status: str
    remaining_gaps: list


# ══════════════════════════════════════════════════════════════════════
# 共享弹药块格式化（GatedAmmunitionComposer 与 StrategyExitPolicy 共用）
# ══════════════════════════════════════════════════════════════════════

def docs_block(talker, docs: list, *, heading: bool = True) -> str:
    """候选知识块：每条带编号 + score，供引证引用。

    `heading=False` 只返回载荷（JSON），标题由调用方模板提供。
    """
    items = []
    for i, d in enumerate(docs, 1):
        question = (d.get("question") or d.get("summary") or "").strip()[:200]
        answer = (d.get("answer") or d.get("content") or "").strip().replace("\n", " ")[:talker._content_max_len]
        items.append({
            "no": i,
            "knowledge_id": d.get("knowledge_id") or d.get("id") or "",
            "question": question,
            "answer": answer,
            "score": round(float(d.get("score", 0.0) or 0.0), 4),
        })
    body = json.dumps(items, ensure_ascii=False)
    return "## 検索根拠（文書、引用番号付き）\n" + body if heading else body


def facts_block(ctx: SessionContext, *, heading: bool = True,
                facts: Optional[list] = None) -> str:
    """已确认事实块：用户已确认，可信度等同检索文档。

    只渲染**已确认且取值非空**的条目：待确认条目（status=unconfirmed）value 为空，
    渲染出来只是 `{"key":"印鑑","value":""}` 这类噪音，而块标题写明「断言可」，
    混进去等于把"还缺的信息"当成事实交给生成侧。

    `heading=False` 只返回载荷（JSON），标题由调用方模板提供。
    `facts`：P1-6 facts 抢跑的**快照表**（None = 读 ctx 当前表）——抢跑任务体
    用更新前的旧表组 prompt，与串行（facts 落地后组 prompt）逐字相等的条件
    即「表内容未变」。
    """
    if facts is None:
        facts = ctx.read("facts") or []
    if not facts:
        return ""
    items = [{"key": f.get("key", ""), "value": f.get("value", "")}
             for f in facts
             if f.get("key") and str(f.get("value") or "").strip()
             and f.get("status", "confirmed") == "confirmed"]
    if not items:
        return ""
    body = json.dumps(items, ensure_ascii=False)
    return "## 確認済み事実（ユーザー確認済み、高信頼、断言可）\n" + body if heading else body


def inferred_block(talker, ctx: SessionContext) -> str:
    """资格判定卡片块：经置信度门控（窗口 + 置信度双门槛），须标注 verdict/置信度。

    对齐 42e2389（Infer 收窄为资格判定）：verdict/missing 透出，
    与老链路 talker._state_block 的"资格判定"渲染信息量保持一致。
    """
    turn = ctx.turn_index
    inferred = [i for i in (ctx.read("inferred") or [])
                if i.get("conclusion")
                and talker._fresh(i.get("created_at_turn", 0), turn, talker._infer_window)
                and float(i.get("confidence", 0) or 0) >= talker._infer_confidence]
    if not inferred:
        return ""
    items = [{"verdict": i.get("verdict", "?"),
              "conclusion": i.get("conclusion"),
              "missing": i.get("missing") or [],
              "confidence": i.get("confidence")}
             for i in inferred]
    return "## 資格判定（信頼度閾値以上、verdict/置信度を明記必須）\n" + \
           json.dumps(items, ensure_ascii=False)


def history_block(history_dialog: str) -> str:
    """对话上下文块：用于理解指代/纠正轨迹，不作事实断言依据。"""
    if not history_dialog:
        return ""
    return "## 対話文脈（指代理解用、事実断言の根拠としない）\n" + history_dialog


def confidence_word(confidence: float) -> str:
    """不确定度分档：高/中/低对应措辞指引（第三阶段）。"""
    if confidence >= 0.8:
        return "高（直述、出典付記）"
    if confidence >= 0.5:
        return "中（「現時点の情報では…」「公式ページをご確認ください」）"
    return "低（「確証がありません、ご確認をお勧めします」）"


# ══════════════════════════════════════════════════════════════════════
# 组件一：MergePolicy —— 补召回合并门
# ══════════════════════════════════════════════════════════════════════

class MergePolicy(ABC):
    """补召回合并门：检索后、主判分前的门控策略。

    `apply(talker, ctx, query, docs, facts_task, meta)` 返回
    `(合并后的 docs, 预判 card 或 None, judged)`：
    - `judged=True` 表示判分已完成（编排器跳过主判分）；
      ExtraAlone 命中时 card=None 表示"经由补召回直接视为完备"；
    - 组件负责写自己的 meta 键（extra / merge / kc.via_extra）。
    """

    @abstractmethod
    async def apply(self, talker, ctx: SessionContext, query: str, docs: list,
                    facts_task, meta: dict
                    ) -> Tuple[list, Optional[AnswerabilityCard], bool]:
        raise NotImplementedError


class ExtraAloneMergePolicy(MergePolicy):
    """老链路合并门：sub-KC 判补召回候选**单独**能否答，能答才合并（跳过主 KC）。

    行为对齐重构前 `KcRagTalker._respond_normal` 步骤 2。
    """

    async def apply(self, talker, ctx, query, docs, facts_task, meta):
        if talker._judge is None:
            return docs, None, False
        t0 = time.monotonic()
        extra_source, extra = await talker._candidate_extra_docs(ctx, query)
        timing_add(meta, "retrieval", (time.monotonic() - t0) * 1000,
                   calls=1 if extra_source == "hints" else 0)
        if not extra:
            return docs, None, False
        sub = await talker._judge_card(ctx, query, extra, facts_task=None, meta=meta)
        ok = bool(sub.is_complete) if sub is not None else True
        meta["extra"] = {"source": extra_source, "docs": len(extra), "ok": ok}
        if not ok:
            return docs, None, False
        merged = talker._merge_docs(docs, extra, talker._doc_max)
        meta["kc"] = {"is_complete": True, "via_extra": True}
        return merged, None, True


class MergedFullMergePolicy(MergePolicy):
    """smart 链路合并门（盲区二修复）——兼容薄委托。

    节点2 的语义唯一实现已迁至 `cdbr.py::merged_full_stage`（CDBR 融合模块 =
    节点1 主检索 + 节点2 合并判断；见 docs_gh/CDBR融合计划书.md）。
    本类保留：`apply(talker, ctx, query, docs, facts_task, meta)` 签名/返回
    `(docs, card, judged)`/meta 键（merge/extra）契约与旧调用方完全一致，
    仅函数内 lazy import 委托（保持 merge_policy 组件化接线可用，避免模块级循环）。
    """

    async def apply(self, talker, ctx, query, docs, facts_task, meta):
        from examples.tsb_conv.cdbr import merged_full_stage
        return await merged_full_stage(talker, ctx, query, docs, facts_task, meta)


# ══════════════════════════════════════════════════════════════════════
# 组件二：DefectTracker —— 缺陷画像与解决判定
# ══════════════════════════════════════════════════════════════════════

class DefectTracker(ABC):
    """缺陷画像追踪：轮首解决判定 + 完备归零 + 不完备画像写入。

    编排器在判分后调 `resolve`（轮首，**协程**——反思模式需 await embedding）；
    完备分支调 `on_complete`；`record` 由 ExitPolicy 在不完备出口调用（画像写入属出口职责）。
    """

    async def resolve(self, talker, ctx: SessionContext, card, meta: dict
                      ) -> Tuple[Optional[Resolution], Optional[dict]]:
        return None, None

    def on_complete(self, talker, ctx: SessionContext, meta: dict) -> None:
        return None

    def record(self, talker, ctx: SessionContext, card, resolution, last_defect) -> None:
        return None

    def judge_resolution(self, last_defect: dict, card: AnswerabilityCard) -> Resolution:
        raise NotImplementedError


class NullDefectTracker(DefectTracker):
    """缺省：不追踪（老链路行为——无画像、无解决判定、无 ask_count 记账）。"""


class DefectProfileTracker(DefectTracker):
    """smart 链路：缺陷画像 + 解决判定 + 澄清预算记账（对应文档 §6.3 步骤二/四）。

    `reflective=True`（反思检索模式）时，解决判定改走 `reflective_judge_resolution`
    —— 用 embedding 余弦相似度替代字面量集合运算（LLM 生成的 gap 文案有措辞漂移，
    `set()` 精确比对零容忍，见 branch_2架构流程图.md §10 P0）。
    """

    def __init__(self, *, reflective: bool = False, gap_similar_threshold: float = 0.9,
                 emb_model: Any = None):
        self._reflective = bool(reflective)
        self._gap_similar_threshold = float(gap_similar_threshold)
        self._emb_model = emb_model

    async def resolve(self, talker, ctx, card, meta):
        last_defect = ctx.read("last_defect")
        if not last_defect:
            return None, None
        resolution = (await self.reflective_judge_resolution(last_defect, card)
                      if self._reflective
                      else self.judge_resolution(last_defect, card))
        meta["resolution"] = {"status": resolution.status,
                              "remaining": resolution.remaining_gaps}
        if resolution.status == "solved":
            ctx.write("last_defect", None)   # 清除画像，正常答准
        elif resolution.status == "partial":
            # 更新画像为剩余缺口
            ctx.write("last_defect", {
                "turn": ctx.turn_index,
                "defect_type": last_defect.get("defect_type", ""),
                "missing_prereq": resolution.remaining_gaps,
                "gap_tags": resolution.remaining_gaps,
                "tried_hints": last_defect.get("tried_hints", []),
                "unsolved_count": last_defect.get("unsolved_count", 0),
            })
        return resolution, last_defect

    def on_complete(self, talker, ctx, meta):
        # 完备答准 → 追问结束，澄清预算归零
        ctx.ask_count = 0
        meta["ask_count"] = 0

    def record(self, talker, ctx, card, resolution, last_defect):
        """不完备出口写缺陷画像（供下一轮解决判定 + 慢思考防重复补召回）。"""
        unsolved_count = (last_defect or {}).get("unsolved_count", 0)
        if resolution and resolution.status == "unsolved":
            unsolved_count = unsolved_count + 1
        ctx.write("last_defect", {
            "turn": ctx.turn_index,
            "defect_type": card.defect_type or "unknown",
            "missing_prereq": card.missing_prereq,
            "gap_tags": card.gap_tags,
            "tried_hints": [],   # 本轮已触发的补召回 query（慢思考回填）
            "unsolved_count": unsolved_count,
        })

    def judge_resolution(self, last_defect, card):
        """下一轮解决判定：对比上轮缺口与本轮判分卡（gap_tags 集合运算）。"""
        last_gaps = set(last_defect.get("gap_tags") or last_defect.get("missing_prereq") or [])
        cur_gaps = set(card.gap_tags or card.missing_prereq or [])
        if card.is_complete:
            return Resolution("solved", [])
        # 缺口有减少（部分补全）：真子集
        if last_gaps and (cur_gaps < last_gaps) and cur_gaps:
            return Resolution("partial", list(cur_gaps))
        # 缺口未变（重叠）或新缺口
        overlap = last_gaps & cur_gaps
        if overlap or not cur_gaps:
            return Resolution("unsolved", list(last_gaps))
        return Resolution("partial", list(cur_gaps))

    async def reflective_judge_resolution(self, last_defect, card) -> Resolution:
        """反思模式解决判定：用 embedding 相似度（而非字面量集合）判定 gap 是否解决。

        输入与 `judge_resolution` 一致；但 `last_gaps` **只**取 `last_defect.get("gap_tags")`
        （**不**回退 `missing_prereq`），`cur_gaps` 只取 `card.gap_tags`。

        规则（§5）：
        1. `card.is_complete` → `solved`
        2. `cur_gaps` 中**每条**都能在 `last_gaps` 找到相似 gap（`>= gap_similar_threshold`）
           且 `len(cur_gaps) < len(last_gaps)` → `partial(cur_gaps)`（缺口减少）
        3. `cur_gaps` 与 `last_gaps` 两两相似度**全部**低于阈值（`not any(matched)`）
           → `unsolved(last_gaps + cur_gaps)`（缺口未解决）
        4. 兜底 → `partial(cur_gaps)`
        """
        last_gaps = [str(x).strip() for x in (last_defect.get("gap_tags") or []) if str(x).strip()]
        cur_gaps = [str(x).strip() for x in (card.gap_tags or []) if str(x).strip()]
        if card.is_complete:
            return Resolution("solved", [])

        # 两两相似度：一个取自 last_gaps、一个取自 cur_gaps。任一侧为空 → 无「对」可比，
        # matched 保持全 False，交下面规则按字面判定（不做特例短路）
        matched = [False] * len(cur_gaps)
        if last_gaps and cur_gaps:
            sim = await self._gap_similarity(last_gaps, cur_gaps)   # 仅编码失败时才为 None
            if sim is None:
                logger.warning("reflective gap 相似度不可用 → 回退精确字符串集合判定")
                return self.judge_resolution(last_defect, card)
            matched = [any(sim[i][j] >= self._gap_similar_threshold
                           for j in range(len(last_gaps)))
                       for i in range(len(cur_gaps))]

        # ① 缺口减少（全匹配）：`all([])` 空真——`cur_gaps=[]` 且 last 非空时落到这，语义即
        #    「本轮无缺口、上一轮缺口全部消解」
        if len(cur_gaps) < len(last_gaps) and all(matched):
            return Resolution("partial", list(cur_gaps))
        # ② 缺口未解决：两两相似度均 < 阈值（等价于 cur 没有一条能匹配到 last）
        if not any(matched):
            return Resolution("unsolved", list(last_gaps + cur_gaps))
        # ③ 兜底
        return Resolution("partial", list(cur_gaps))

    async def _gap_similarity(self, last_gaps: list, cur_gaps: list) -> Optional[List[List[float]]]:
        """批量编码 + 两两余弦相似度矩阵（C×L）；仅编码不可用时返回 None（调用方降级）。

        `embed` 已 L2 归一化（kare/tool/embedding.py:104-108），dot 即 cosine。
        """
        emb = self._emb_model
        if emb is None:
            return None
        try:
            vecs = await emb.embed(list(last_gaps) + list(cur_gaps))
        except Exception:  # noqa: BLE001 - embedding 失败不阻断解决判定
            logger.warning("reflective gap embedding 失败", exc_info=True)
            return None
        vecs = np.asarray(vecs, dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape[0] != len(last_gaps) + len(cur_gaps):
            logger.warning("reflective gap embedding 长度不符: got %s, expect %d",
                           getattr(vecs, "shape", None), len(last_gaps) + len(cur_gaps))
            return None
        L = vecs[:len(last_gaps)]
        C = vecs[len(last_gaps):]
        return [[float(np.dot(C[i], L[j])) for j in range(len(last_gaps))]
                for i in range(len(cur_gaps))]


# ══════════════════════════════════════════════════════════════════════
# 组件三：ExitPolicy —— 不完备出口
# ══════════════════════════════════════════════════════════════════════

class ExitPolicy(ABC):
    """不完备出口：判分卡 is_complete=False 时的应对策略。"""

    @abstractmethod
    async def exit(self, talker, ctx: SessionContext, query: str, docs: list,
                   card, resolution, last_defect, meta: dict,
                   facts_task, cancel_others) -> TalkerResult:
        raise NotImplementedError


class HonestExitPolicy(ExitPolicy):
    """老链路出口：publish KC_INCOMPLETE + 生成不完备回应（失败兜底固定话术）。

    行为对齐重构前 `KcRagTalker._respond_normal` 不完备分支。
    """

    async def exit(self, talker, ctx, query, docs, card, resolution, last_defect,
                   meta, facts_task, cancel_others):
        if cancel_others is not None:         # 主 KC 不完备 → 等并发分支结束再取消（见 talker._b2_cancel_others）
            t0 = time.monotonic()
            await cancel_others()
            timing_add(meta, "cancel_wait", (time.monotonic() - t0) * 1000)
        talker._publish_kc_incomplete(ctx, query, docs)
        prompt = talker._build_incomplete_prompt(query, docs, ctx.gist, ctx.history)
        meta["prompt"] = prompt
        t0 = time.monotonic()
        incomplete_msg = await talker._generate_incomplete(prompt)
        timing_add(meta, "generate", (time.monotonic() - t0) * 1000, calls=1)
        # facts 更新落定（本轮新事实供下轮累积；即使走不完备也不取消）
        await talker._await_facts(facts_task)
        return TalkerResult(
            message=Message(role=Role.ASSISTANT, content=incomplete_msg),
            route="kc_incomplete",
            quality_ok=False,
            meta=meta,
        )


class StrategyExitPolicy(ExitPolicy):
    """smart 链路出口：判分卡查表选策略 + 澄清预算记账 + 写画像 + 策略生成。

    策略 prompt 同样按判分卡 use_* 标志裁剪注入弹药（开放问题 §4.2 的做法）。
    """

    def __init__(self, strategy_prompts: Optional[Dict[str, str]] = None,
                 tracker: Optional[DefectTracker] = None):
        self._strategy_prompts = strategy_prompts or {}
        self._tracker = tracker

    def route(self, card, ctx: SessionContext, resolution, last_defect) -> str:
        """判分卡查表选对话策略（纯规则，非 LLM；对应文档 §4.3 策略库）。"""
        # 反复未解决（同一缺口连续 N 轮未解决）→ 升级诚实出口，终止补召回循环
        if last_defect and resolution and resolution.status == "unsolved":
            if last_defect.get("unsolved_count", 0) >= CLARIFY_BUDGET:
                return S_HONEST
        # 冲突严重 → 条件式作答
        if card.conflict == "severe":
            return S_CONDITIONAL
        # 缺前提 → 针对性澄清（受澄清预算约束）
        if card.missing_prereq:
            ask_count = getattr(ctx, "ask_count", 0)
            if ask_count >= CLARIFY_BUDGET:
                return S_VERIFY if card.coverage == "partial" else S_HONEST
            return S_CLARIFY
        # 部分覆盖 → 部分作答
        if card.coverage == "partial":
            return S_PARTIAL
        # 无覆盖但相关 → 承诺核查
        if card.coverage == "none" and card.relevance in ("high", "low"):
            return S_VERIFY
        # 兜底：诚实出口
        return S_HONEST

    async def exit(self, talker, ctx, query, docs, card, resolution, last_defect,
                   meta, facts_task, cancel_others):
        await talker._await_facts(facts_task, meta)

        # 判分卡查表选策略（非 LLM）
        strategy = self.route(card, ctx, resolution, last_defect)
        meta["strategy"] = strategy

        # 澄清预算记账：走 clarify 才递增 ask_count（连续追问计数），其他策略归零
        if strategy == S_CLARIFY:
            ctx.ask_count = getattr(ctx, "ask_count", 0) + 1
        else:
            ctx.ask_count = 0
        meta["ask_count"] = ctx.ask_count

        # 写缺陷画像到 Memory（供下一轮解决判定 + 慢思考防重复补召回）
        if self._tracker is not None:
            self._tracker.record(talker, ctx, card, resolution, last_defect)

        # 触发慢思考补召回（携带缺陷画像；cancel_others 等语义缓存并发分支结束后取消它们）
        if cancel_others is not None:
            t0 = time.monotonic()
            await cancel_others()
            timing_add(meta, "cancel_wait", (time.monotonic() - t0) * 1000)
        talker._publish_kc_incomplete(ctx, query, docs,
                                      defect_type=card.defect_type,
                                      gap_tags=card.gap_tags)

        # 按策略生成（策略 prompt 仍带弹药选择裁剪 + 引证）；
        # 策略模板自带角色定义，不带 system_instruction（对齐老链路不完备分支口径）
        history_dialog = format_history(tuple(ctx.history)[-talker._history_window:])
        prompt = self._build_strategy_prompt(talker, strategy, query, docs, ctx, card,
                                             history_dialog)
        meta["prompt"] = prompt
        t0 = time.monotonic()
        reply = await talker._generate(prompt, with_system_instruction=False)
        timing_add(meta, "generate", (time.monotonic() - t0) * 1000, calls=1)
        if not reply:
            reply = talker._incomplete_msg
        return TalkerResult(
            message=Message(role=Role.ASSISTANT, content=reply),
            route=f"smart_{strategy}",
            quality_ok=False,
            meta=meta,
        )

    def _build_strategy_prompt(self, talker, strategy: str, query, docs, ctx,
                               card, history_dialog: str = "") -> str:
        """不完备分支：按策略选 prompt 模板，仍带弹药选择裁剪 + 缺口信息。"""
        template = self._strategy_prompts.get(strategy)
        if not template:
            # 无策略模板 → 兜底用诚实出口
            template = self._strategy_prompts.get(S_HONEST, "")
        if not template:
            return ""  # _generate 兜底返回 incomplete_msg
        blocks = []
        if card.use_docs:
            blocks.append(docs_block(talker, docs))
        if card.use_facts:
            blocks.append(facts_block(ctx))
        if card.use_inferred:
            blocks.append(inferred_block(talker, ctx))
        if card.use_history:
            blocks.append(history_block(history_dialog))
        ammunition = "\n\n".join(b for b in blocks if b)
        return (
            template
            .replace("{user_input}", query or "")
            .replace("{ammunition}", ammunition or "（なし）")
            .replace("{missing_prereq}", ", ".join(card.missing_prereq) or "（なし）")
            .replace("{gap_tags}", ", ".join(card.gap_tags) or "（なし）")
            .replace("{confidence_level}", confidence_word(card.confidence))
            .replace("{history}", format_history(ctx.history) or "（なし）")
            .replace("{prev_summary}", ctx.gist or "")
        )


# ══════════════════════════════════════════════════════════════════════
# 组件四：Composer —— 完备分支生成组装
# ══════════════════════════════════════════════════════════════════════

class Composer(ABC):
    """完备分支生成组装：把 docs/状态/弹药渲染进生成 prompt 模板。

    `complete_route`：完备分支的 route 名（编排器直接采用——route 身份随组件走，
    保证各链路 meta/route 与重构前一致）。
    """

    complete_route: str = "kc_rag"

    @abstractmethod
    def compose(self, talker, ctx: SessionContext, query: str, docs: list,
                card, facts: Optional[list] = None) -> str:
        raise NotImplementedError


class FullStateComposer(Composer):
    """老链路组装：候选知识 + 全类型状态块（质量门控）+ 易错点 + 最近对话历史。

    行为对齐重构前 `KcRagTalker._gen_prompt`。
    """

    complete_route = "kc_rag"

    def compose(self, talker, ctx, query, docs, card, facts=None):
        history_dialog = format_history(tuple(ctx.history)[-talker._history_window:])
        return talker._build_gen_prompt(query, docs, ctx.gist,
                                        talker._state_block(ctx, facts=facts),
                                        talker._pitfall_block(ctx),
                                        history_dialog=history_dialog)


class GatedAmmunitionComposer(Composer):
    """smart 链路组装（完备分支）：固定注入候选知识 + 已确认事实 + 对话历史。

    生成侧**不读取判分卡的 `use_*` 弹药选择**：判分卡只用于策略路由与记账，
    三块输入各占模板中的一个独立占位符：
    - `{candidate_kg}`：知识选择后的候选知识（调用方传入的 `inject_docs`）
    - `{confirmed_facts}`：已确认事实
    - `{history_dialog}`：最近对话历史（指代理解用，不作事实断言依据）
    块标题由模板提供，这里只填载荷，避免标题重复。
    `card` 参数保留以兼容 Composer 接口，仅用于 `{confidence_level}` 分档。
    """

    complete_route = "smart_direct"

    def compose(self, talker, ctx, query, docs, card, facts=None):
        history_dialog = format_history(tuple(ctx.history)[-talker._history_window:])
        confidence = card.confidence if card is not None else 0.0
        return (
            talker._prompt
            .replace("{user_input}", query or "")
            .replace("{candidate_kg}",
                     docs_block(talker, docs, heading=False) if docs else "（候補知識なし）")
            .replace("{confirmed_facts}",
                     facts_block(ctx, facts=facts, heading=False) or "（確認済み事実なし）")
            .replace("{history_dialog}", history_dialog or "（対話履歴なし）")
            .replace("{prev_summary}", ctx.gist or "")
            .replace("{confidence_level}", confidence_word(confidence))
        )


# ══════════════════════════════════════════════════════════════════════
# 完备生成抢跑句柄（首判/复判 ∥ 主生成；P1-6 起含 facts 投机）
# ══════════════════════════════════════════════════════════════════════

@dataclass
class SpecGenHandle:
    """完备生成抢跑句柄：生成与首判/复判**并行**发起，判分卡出来后再守门消费。

    等价性约定（谁改谁负责）：
    - 抢跑任务体（`KcRagTalker._speculative_gen`）只做「旧表快照组 prompt →
      立即生成 → facts 落地比对 →（变了）取消重发」（P1-6 facts 抢跑），
      **不写 meta、不落任何副作用**（缓存写/注入观测都在消费点之后，
      与串行时序一致）；
    - 消费守门（`KcRagTalker._consume_spec_gen`）：判分卡**完备**才可用，且
      抢跑 prompt 必须与串行 prompt **逐字相等**（Composer 读 card 的模板
      / 选择门收窄注入 / facts 表变化后重发仍不等时不等 → 弃用回退串行
      生成）——逻辑效果与串行等价；
    - 判分**不完备** → 就地 `_discard`（白跑一次生成，只计成本不改行为）。

    `phase`：抢跑发起点（"first"=首判旁 / "rejudge"=复判旁），供报表归因。
    `fallback` 非 "" 即未采用：discarded_incomplete / prompt_mismatch /
    empty / error / cancelled。
    P1-6 投机观测（任务体返回后由消费方 `apply_info` 并入；被弃用/取消的轮次
    无值，保持 meta 形状稳定）：
    - `facts_changed`：facts 落地后 prompt 有变（表变了）→ 取消在途 + 重发；
    - `gen_before_facts`：生成发起时刻 < facts 完成时刻（真并发证明；False
      且 facts_wait_ms>0 提示等待未解耦的回归）；
    - `facts_wait_ms`：任务体内 facts 汇合等待墙钟（与 gen 并行，仅当 facts
      慢于生成时才推迟任务体返回，p95 尾部观测）。
    """

    task: Any                    # asyncio.Task → (prompt, answer, gen_ms, info)
    phase: str = "first"
    used: bool = False
    fallback: str = ""
    facts_changed: bool = False
    gen_before_facts: Optional[bool] = None
    facts_wait_ms: Optional[float] = None

    def apply_info(self, info: Optional[dict]) -> None:
        """并入任务体返回的 P1-6 投机观测（facts 投机轮才非 None）。"""
        if not isinstance(info, dict):
            return
        if info.get("facts_changed"):
            self.facts_changed = True
        if info.get("gen_before_facts") is not None:
            self.gen_before_facts = bool(info["gen_before_facts"])
        if info.get("facts_wait_ms") is not None:
            self.facts_wait_ms = float(info["facts_wait_ms"])

    def as_meta(self) -> dict:
        d = {"phase": self.phase, "used": self.used, "fallback": self.fallback}
        if self.facts_changed:
            d["facts_changed"] = True
        if self.gen_before_facts is not None:
            d["gen_before_facts"] = self.gen_before_facts
        if self.facts_wait_ms is not None:
            d["facts_wait_ms"] = round(self.facts_wait_ms, 1)
        return d


def record_spec_gen(meta: Optional[dict], spec: SpecGenHandle) -> None:
    """把抢跑结果记入 `meta["spec_gen"][phase]`（一轮 first/rejudge 各至多一条）。

    发射方（SimpleReflectiveRetrieval，不完备就地弃用）与消费方
    （`KcRagTalker._consume_spec_gen`）各自在决策点调用——报表可按
    phase×used×fallback 统计采用率/白跑率/回退原因。
    """
    if not isinstance(meta, dict):
        return
    meta.setdefault("spec_gen", {})[spec.phase] = spec.as_meta()