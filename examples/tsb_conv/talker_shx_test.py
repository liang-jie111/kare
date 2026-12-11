"""KARE 版 shx_test talker：三链路语义缓存并发变体（demand_talker_shx_test.md 落地）。

**架构说明**：本模块曾以派生类覆写 `respond` 实现（流程分叉根源）。现已改为
**仅覆写外层并发钩子 `_run_semantic`**（组件化架构中语义缓存的唯一扩展点）：
主流程 `_respond_normal`、判分/合并门/出口/组装组件、facts 前台并行等全部直接
复用唯一编排器（talker.KcRagTalker），父类骨架改动自动生效。

按 CONTENT_TYPE_* 严格分流重做出三条链路，并以「raw 分支 → branch_2 的观测通道
（broker）」支持跨分支观测与合并。本模块是一个独立的对比实验实现，生产默认走
`talker`；把 config 顶层 `talker` 切到 `"talker_shx_test"` 后，经 `create_talker()`
创建。

与编排器默认 `_respond_semantic` 的差异（按需求文档逐条改造）：
1. **raw 严格筛选**：`content_type == CONTENT_TYPE_RAW`（默认是 `!= CONTENT_TYPE_GENERATED`）；
2. **relevance 仅记录不弃权**：gen/raw 命中后跑 relevance 但不过也照常返回（写进 meta 并决定 quality_ok）；
3. **raw 分支合并补召回**：raw top5 与 `_candidate_extra_docs` 结果 merge；
4. **raw → branch_2 观测通道（_RawBroker）**：b_raw 的 merge 结果与 KC 判定写入 broker，
   b2 的远程 KC 不过时可观测 raw 分支判定；
5. **branch_2 改造**：远程 docs 与 raw merge 单次 KC；通过 → `kc_rag`；不通过 → 观测 raw 判定，
   raw 通过则弃权（raw 抢占），raw 也不通过 → publish KC_INCOMPLETE → `kc_incomplete`；
6. **meta/ctx.write 置于 return 前一步**：多 KC/prompt 用不同键区分（kc_remote/kc_merged、
   prompt/prompt_incomplete）。
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Optional

logger = logging.getLogger(__name__)

from kare.core import (
    Message,
    Role,
    SessionContext,
    TalkerResult,
)
from kare.tool.semantic_cache_retriever import (
    CONTENT_TYPE_GENERATED,
    CONTENT_TYPE_RAW,
)

from examples.tsb_conv.quality import format_history_w_cur_q
# _KcRagTalkerBase 仅是本文件内的 import 别名：本模块新类沿用同名 KcRagTalker（type(obj).__name__ 对外不变），
# 用别名避免本文件内父类与子类 self-shadow；talker.py 的 KcRagTalker 类本身不动。
from examples.tsb_conv.talker import KcRagTalker as _KcRagTalkerBase  # noqa: F401


# ══════════════════════════════════════════════════════════════════════
# 共享观测通道（b_raw → b2）：merge 结果 + KC 判定，供 branch_2 观测
# ══════════════════════════════════════════════════════════════════════

class _RawBroker:
    """b_raw 的结果通道：merged 就绪与 raw KC 判完是两个独立时机（供 branch_2 观测/借召回）。"""

    def __init__(self) -> None:
        self.merged: list = []
        self.merged_ready = asyncio.Event()      # raw merged 组装完成即 set（b2 merge 前提，不等 KC）
        self.kc_ok: Optional[bool] = None         # raw 分支 KC 结果；None = 未判定/异常
        self.kc_done = asyncio.Event()            # raw KC 判完即 set（b2 观测 raw 判定时等它）


class KcRagTalker(_KcRagTalkerBase):
    """三链路语义缓存变体：b_gen / b_raw / b2 并发 + raw→b2 共享观测。

    仅覆写外层并发钩子 `_run_semantic`（→ `_respond_shx`），**不覆写 respond 与
    主流程**（判分/合并门/出口/组装组件全部复用编排器）。

    与父类同名（`type(talker).__name__` 仍为 'KcRagTalker'），仅语义并发策略不同：
    - gen/raw 命中后 relevance 仅记录照返（不做弃权门）；
    - raw 分支合并 `_candidate_extra_docs`；
    - b2 第一遍 KC 判纯远程 docs，不过等 raw merged 就绪后 merge 二判，二判不过再等 raw KC 观测，
      分派到 kc_rag / 弃权 / kc_incomplete（broker 双事件 merged_ready / kc_done）。
    """

    async def _run_semantic(self, ctx: SessionContext, user_input: Message,
                            facts_task=None) -> TalkerResult:
        """外层并发钩子覆写：恒走三链路 _respond_shx（broker 观测版）。"""
        return await self._respond_shx(ctx, user_input, facts_task=facts_task)

    async def _respond_shx(self, ctx: SessionContext, user_input: Message,
                           facts_task=None) -> TalkerResult:
        """三链路并发入口：b_gen / b_raw / b2 三路抢跑 + raw→b2 共享观测。

        公共前置先做一次 embed + retrieve（两条缓存分支共用），失败/无结果则退回父类
        原逻辑；否则三路并发：gen（generated 零延迟直回）、raw（raw 知识 merge→KC→
        Gen→Relevance）、b2（远程知识库两级 KC→Gen→Relevance，含 raw 双事件观测）。
        各自命中即取消其余两路返回；meta/ctx.write 均在 return 前一步完成。
        """
        query = user_input.content
        cache = (getattr(ctx, "runtime", None) or {}).get("semantic_cache")
        if cache is None:
            return await self._respond_normal(ctx, user_input, facts_task=facts_task)

        # 公共前置：编码 + 召回（缓存分支共用；失败/空 → 直接退回父类原逻辑）
        try:
            qemb = await self._emb_model.embed_single(query)
            results = await cache.retrieve(qemb, top_k=10)
        except Exception as e:  # noqa: BLE001 - 编码/检索失败退回父类原逻辑
            logger.warning("semantic_cache branch embed/retrieve failed: %s", e)
            return await self._respond_normal(ctx, user_input, facts_task=facts_task)
        if not results:
            return await self._respond_normal(ctx, user_input, facts_task=facts_task)

        broker = _RawBroker()

        # 闭包延迟绑定互相取消：三个 task 赋值后才被调度执行，lambda 内引用已存在
        b_gen = b_raw = b2 = None

        def _cancel_except(keep):
            for t in (b_gen, b_raw, b2):
                if t is not None and t is not keep and not t.done():
                    t.cancel()

        async def _wrap_gen():
            return await self._branch_gen(ctx, user_input, results, cache, facts_task,
                cancel_others=lambda: _cancel_except(b_gen))

        async def _wrap_raw():
            return await self._branch_raw(ctx, user_input, results, cache, facts_task,
                broker, cancel_others=lambda: _cancel_except(b_raw))

        async def _wrap_b2():
            return await self._branch_b2(ctx, user_input, facts_task, broker,
                cancel_others=lambda: _cancel_except(b2))

        b_gen = asyncio.create_task(_wrap_gen())
        b_raw = asyncio.create_task(_wrap_raw())
        b2 = asyncio.create_task(_wrap_b2())

        # 仲裁：等第一个返回有效结果（非 None）的分支，取消其余并返回。
        pending = {b_gen, b_raw, b2}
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
                    return r
        # 兜底：全部弃权（理论不达，branch_2 恒返回有效结果）
        return await self._respond_normal(ctx, user_input, facts_task=facts_task)

    async def _branch_gen(self, ctx: SessionContext, user_input: Message,
                          results, cache, facts_task, cancel_others) -> Optional[TalkerResult]:
        """branch_1_gen：top10 内筛所有 generated 取 top1 → Relevance 仅记录 → 直回。

        弃权（返回 None）：无 generated / 内容为空。
        relevance 结果写入 meta 并决定 quality_ok，但不作弃权门（与默认实现不同）。
        """
        query = user_input.content
        gens = [d for d in results if d.get("content_type") == CONTENT_TYPE_GENERATED]
        if not gens:
            return None
        top1 = max(gens, key=lambda d: float(d.get("score", 0.0) or 0.0))
        answer = (top1.get("content") or "").strip()
        if not answer:
            return None
        cancel_others()                       # 暂停 branch_1_raw / branch_2
        # 答非所问检测：history 末尾追加当前轮 query（仅记录，不作弃权门）
        is_relevant = True
        if self._relevance is not None:
            rv = await self._relevance.check(
                format_history_w_cur_q(ctx.history, query), answer)
            is_relevant = rv.is_relevant
        # meta 在 return 前一步（倒数第二步）
        meta: dict = {
            "branch": "branch_1_gen",
            "gen": {
                "count": len(gens),
                "items": [{"knowledge_id": (d.get("knowledge_id") or ""),
                            "content": (d.get("content") or ""),
                            "score": float(d.get("score", 0.0) or 0.0)} for d in gens],
            },
            "semantic_cache_knowledges": results,
            "semantic_cache_hit_rate": cache._metrics.cache_hit_rate,
            "is_relevant": is_relevant,
        }
        return TalkerResult(
            message=Message(role=Role.ASSISTANT, content=answer),
            route="kc_rag_cache_generated",
            quality_ok=bool(answer) and is_relevant,
            meta=meta,
        )

    async def _branch_raw(self, ctx: SessionContext, user_input: Message,
                          results, cache, facts_task, broker: _RawBroker,
                          cancel_others) -> Optional[TalkerResult]:
        """branch_1_raw：raw top5 + 补召回 extra merge → KC → Gen → Relevance 仅记录。

        KC 判定结果与 merge 后 docs 先写入 broker（供 b2 观测），无论通过与否都 set done。
        弃权（返回 None）：KC 不过（此时 merged 已在 broker，b2 可继续合并）。
        relevance 结果写入 meta 并决定 quality_ok，但不作弃权门（与默认实现不同）。
        """
        query = user_input.content
        raws = [d for d in results if d.get("content_type") == CONTENT_TYPE_RAW][:5]
        src, extra = await self._candidate_extra_docs(ctx, query)
        merged = self._merge_docs(raws, extra, self._doc_max)
        # merged 组装完即可供 b2 merge（不等 KC）
        broker.merged = merged
        broker.merged_ready.set()
        kc_ok = True
        if self._judge is not None:
            card = await self._judge_card(ctx, query, merged, facts_task=None)
            kc_ok = bool(card.is_complete) if card is not None else True
        # KC 判完后再分别设 kc_ok 与 kc_done（供 b2 观测）
        broker.kc_ok = kc_ok
        broker.kc_done.set()
        if not kc_ok:
            return None                       # raw 知识不足 → 交 b2 决定（已观测到 merged）
        # 命中：按 merge 后知识生成（raw 无补召回 extra 时 merged=raws）
        cancel_others()                       # 暂停 branch_1_gen / branch_2
        await self._await_facts(facts_task)
        prompt = self._gen_prompt(ctx, query, merged)
        answer = await self._generate(prompt)
        # 相关性生成后（答非所问检测，仅记录，不作弃权门）
        is_relevant = True
        if self._relevance is not None:
            rv = await self._relevance.check(format_history_w_cur_q(ctx.history, query), answer)
            is_relevant = rv.is_relevant
        route = "kc_rag_cache_raw" if len(raws) > 0 else "kc_rag"
        # meta 与 ctx.write 在 return 前一步（倒数第二步）
        meta: dict = {
            "branch": "branch_1_raw",
            "cache": {"raw_count": len(raws), "extra_source": src,
                      "extra_count": len(extra), "merged_count": len(merged)},
            "kc": {"is_complete": kc_ok},
            "prompt": prompt,
            "is_relevant": is_relevant,
            "semantic_cache_knowledges": results,
            "semantic_cache_hit_rate": cache._metrics.cache_hit_rate,
        }
        self._write_last_retrieved_docs(ctx, query, merged)
        return TalkerResult(
            message=Message(role=Role.ASSISTANT, content=answer or ""),
            route=route,
            quality_ok=bool(answer) and is_relevant,
            meta=meta,
        )

    async def _branch_b2(self, ctx: SessionContext, user_input: Message,
                         facts_task, broker: _RawBroker,
                         cancel_others) -> Optional[TalkerResult]:
        """branch_2：远程知识库主链路，两级 KC + raw 双事件观测。

        远程检索 → 第一遍 KC 判纯远程 docs；通过 → 生成返回 kc_rag。不通过 →
        等 raw merged 就绪（merged_ready，不等 raw KC）→ merge → 第二遍 KC；通过 →
        生成返回 kc_rag。仍不通过 → 等 raw KC 判完（kc_done）→ raw 通过则弃权（raw 已抢占），
        raw 也不通过则 publish KC_INCOMPLETE → kc_incomplete。
        """
        query = user_input.content
        try:
            docs = list(await self.retriever.retrieve(query, top_k=self._top_k) or [])
        except Exception:  # noqa: BLE001
            docs = []
        docs = docs[: self._doc_max]
        meta: dict = {"branch": "branch_2", "docs": len(docs)}

        # ── 第一遍 KC：纯远程 docs ──
        kc_remote_ok = True
        if self._judge is not None:
            card = await self._judge_card(ctx, query, docs, facts_task=None)
            kc_remote_ok = bool(card.is_complete) if card is not None else True
        meta["kc_remote"] = {"is_complete": kc_remote_ok}
        if kc_remote_ok:
            return await self._b2_finish(ctx, query, docs, meta, facts_task, cancel_others)

        # ── 第一遍不过：借 raw merged（只等 merged，不等 raw KC）──
        try:
            await asyncio.wait_for(broker.merged_ready.wait(), timeout=5.0)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            pass                                  # raw 未就绪/被抢占 → 按无 raw 处理
        merged = self._merge_docs(docs, broker.merged, self._doc_max)
        meta["cache"] = {"raw_count_in_broker": len(broker.merged),
                         "merged_count": len(merged)}

        # ── 第二遍 KC：merged ──
        kc_ok = True
        if self._judge is not None:
            card = await self._judge_card(ctx, query, merged, facts_task=None)
            kc_ok = bool(card.is_complete) if card is not None else True
        meta["kc"] = {"is_complete": kc_ok}
        if kc_ok:
            return await self._b2_finish(ctx, query, merged, meta, facts_task, cancel_others)

        # ── 第二遍不过：观测 raw KC（等 kc_done）──
        try:
            await asyncio.wait_for(broker.kc_done.wait(), timeout=5.0)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            pass                                  # raw 未判完/被抢占 → kc_ok 视为 False
        if broker.kc_ok is True:
            return None                           # raw 能答 → raw 抢占返回，本分支弃权
        # raw 也不过 → 不完备出口
        cancel_others()
        self._publish_kc_incomplete(ctx, query, merged)
        prompt = self._build_incomplete_prompt(query, merged, ctx.gist, ctx.history)
        meta["prompt_incomplete"] = prompt
        incomplete_msg = await self._generate_incomplete(prompt)
        await self._await_facts(facts_task)
        # ctx.write 在 return 前一步（倒数第二步）
        self._write_last_retrieved_docs(ctx, query, merged)
        return TalkerResult(
            message=Message(role=Role.ASSISTANT, content=incomplete_msg),
            route="kc_incomplete",
            quality_ok=False,
            meta=meta,
        )

    async def _b2_finish(self, ctx: SessionContext, query: str, docs: list,
                         meta: dict, facts_task, cancel_others) -> TalkerResult:
        """branch_2 的 KC 通过出口：生成 → relevance 仅记录 → route kc_rag（共用，供两级 KC 复用）。"""
        cancel_others()
        await self._await_facts(facts_task)
        prompt = self._gen_prompt(ctx, query, docs)
        meta["prompt"] = prompt
        answer = await self._generate(prompt)
        is_relevant = True
        if self._relevance is not None:
            rv = await self._relevance.check(format_history_w_cur_q(ctx.history, query), answer)
            is_relevant = rv.is_relevant
        meta["is_relevant"] = is_relevant
        # ctx.write 在 return 前一步（倒数第二步）
        self._write_last_retrieved_docs(ctx, query, docs)
        return TalkerResult(
            message=Message(role=Role.ASSISTANT, content=answer or ""),
            route="kc_rag",
            quality_ok=bool(answer) and is_relevant,
            meta=meta,
        )


# ══════════════════════════════════════════════════════════════════════
# 工厂：create_talker_shx（talker_shx_test 分支专用）
# ══════════════════════════════════════════════════════════════════════

def create_talker_shx(config: dict, event_bus=None, retriever=None,
                      facts_updater=None):
    """从配置创建 shx_test 三链路 talker（config.talker == "talker_shx_test"）。

    与 `create_smart_talker` 平行的入口：quality.enable_judge=False 时退回普通 RagTalker；
    否则创建本模块的 `KcRagTalker`（三链路语义缓存变体），恒启用语义缓存分支
    （semantic_enabled=True）并注入 emb_model。判分/合并门/出口/组装用编排器缺省组件
    （老链路行为），仅外层并发换 shx 三链路。
    """
    from kare.tool import create_embedding, create_llm
    from examples.tsb_conv.talker import build_retriever, _build_rag, _load_prompt
    from examples.tsb_conv.quality import (create_claim_support_checker,
                                           create_hallucination_checker,
                                           create_quality_judges)

    retriever = retriever or build_retriever(config)
    quality = config.get("quality") or {}
    if not quality.get("enable_judge", False):
        return _build_rag(config, retriever)      # 无质检退回普通 RagTalker（同 smart）

    llm = create_llm(config["llm"])
    rag = config.get("rag", {})
    reasoner_cfg = config.get("reasoner") or {}
    kc, relevance = create_quality_judges(config, llm)
    # 幻觉检测器只喂给基类完备分支 `_respond_complete`（本变体的缓存分支
    # `_b2_finish` 按设计不接）；缓存未命中退回 `_respond_normal` 时走到那里才生效。
    hallucination = create_hallucination_checker(config, llm)
    # 断言支持度核验器：同样只在基类 `_respond_complete` 生效（`_b2_finish` 不接）。
    claim_support = create_claim_support_checker(config, llm)

    return KcRagTalker(
        llm=llm,
        retriever=retriever,
        kc=kc,
        relevance=relevance,
        hallucination=hallucination,
        claim_support=claim_support,
        event_bus=event_bus,
        facts_updater=facts_updater,
        top_k=int(rag.get("top_k", 5)),
        doc_max=int(rag.get("doc_max", 5)),
        content_max_len=int(rag.get("content_max_len", 800)),
        prompt_template=_load_prompt(rag.get("prompt_file")),
        system_instruction=rag.get("system_instruction"),
        incomplete_prompt=_load_prompt(quality.get("incomplete_prompt_file")),
        retrieve_window=int(reasoner_cfg.get("retrieve_window_turns", 2)),
        infer_window=int(rag.get("infer_window_turns", 3)),
        infer_confidence=float(rag.get("infer_confidence", 0.7)),
        history_window=int(rag.get("history_window_turns", 6)),
        emb_model=create_embedding(config["embedding"]),
        semantic_enabled=True,
    )