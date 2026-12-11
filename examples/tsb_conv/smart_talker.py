"""第二/三阶段 Talker：smart 组件组装配（单一编排器 + 策略组件）。

**架构说明**：本模块曾以派生类覆写 `respond` 实现（流程分叉的根源——父类主流程
改动无法传导至此）。现已改为**组件化装配**：`SmartKcRagTalker` 向唯一编排器
`KcRagTalker`（talker.py）注入 smart 组件组，**不再覆写任何流程方法**：

- `AnswerabilityJudge`（quality.py）：综合弹药判分（docs+facts+高置信 inferred+补召回）
  + 弹药选择 use_*（judge_kind="answerability"）
- `CdbrModule`（cdbr.py）：有界补召回循环模块（v2：主检索 → 判分 → 不完备则模块内
  补检索 → 融合 → 再判，一次 run() 自包含；默认注入；
  `cdbr.enable=false` 时不注入，退回 MergedFullMergePolicy 老链路两节点）
- `MergedFullMergePolicy`：兼容薄委托（语义唯一实现迁至 cdbr.merged_full_stage）
- `DefectProfileTracker`：缺陷画像 + 解决判定 + 澄清预算记账
- `StrategyExitPolicy`：不完备出口改策略路由（六策略查表 + 画像写入）
- `GatedAmmunitionComposer`：完备生成分支固定注入候选知识 + 已确认事实 + 对话历史（不读判分卡 use_*）

父类骨架（facts 前台并行/检索/语义缓存三链路/相关性检查等）的全部改动自动生效。

`SmartKcRagTalker` 类仅为**兼容外壳**保留（旧测试/调用方直接构造此类）；
`create_smart_talker` 是配置装配入口（config 顶层 `talker="smart_talker"`）。

时延与老链路基本持平：判分卡复用 KC 调用（不增 LLM），弹药选择是判分卡附加输出
（零额外 LLM），策略路由/解决判定是查表/规则对比（零开销），生成仍是一次 LLM。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

from examples.tsb_conv.talker import (
    KcRagTalker,
    _DEFAULT_INCOMPLETE_MSG,
    _load_answer_available_prompt,
    _load_prompt,
)
from examples.tsb_conv.talker_components import (  # noqa: F401  （re-export 兼容旧导入）
    CLARIFY_BUDGET,
    S_CLARIFY,
    S_CONDITIONAL,
    S_DIRECT,
    S_HONEST,
    S_PARTIAL,
    S_VERIFY,
    DefectProfileTracker,
    GatedAmmunitionComposer,
    MergedFullMergePolicy,
    Resolution,
    StrategyExitPolicy,
)

logger = logging.getLogger(__name__)

# 推理结论注入置信度下限（与 KcRagTalker 默认一致）
_DEFAULT_INFER_CONFIDENCE = 0.7

# 策略 prompt 文件表：策略 → (legacy 配置键, 缺省 prompt 路径)。
# 三级查找（高→低）：quality.route_strategy_prompts[策略] → quality[legacy 键] → 缺省路径。
_STRATEGY_PROMPT_FILES = {
    S_PARTIAL: ("strategy_partial_file",
                "examples/tsb_conv/prompts/talker/strategy_partial.md"),
    S_CONDITIONAL: ("strategy_conditional_file",
                    "examples/tsb_conv/prompts/talker/strategy_conditional.md"),
    S_CLARIFY: ("strategy_clarify_file",
                "examples/tsb_conv/prompts/talker/strategy_clarify.md"),
    S_VERIFY: ("strategy_verify_file",
               "examples/tsb_conv/prompts/talker/strategy_verify.md"),
    S_HONEST: ("strategy_honest_file",
               "examples/tsb_conv/prompts/talker/strategy_honest.md"),
}


def _int_or_none(v):
    """配置键可选整数：缺失/None → None（CdbrModule 回引默认）；否则 int()。"""
    if v is None or v == "":
        return None
    return int(v)

# 兼容别名：旧实现记录/测试以 _Resolution 引用解决判定结果
_Resolution = Resolution


class SmartKcRagTalker(KcRagTalker):
    """smart 组件组兼容外壳：仅装配组件，不覆写任何流程方法。

    组件装配表（对应文档 §6.3 步骤一~五 + §6.4）：
    - 步骤一：judge_kind="answerability" + AnswerabilityJudge（综合弹药 + 弹药选择）
    - 步骤二：StrategyExitPolicy（判分卡查表选策略 + 写缺陷画像）
    - 步骤三：CdbrModule 有界补召回循环模块（v2：一次 run() 自包含「主检索 → 判分 →
              不完备则模块内补检索 → 融合 → 再判」，cdbr.py）；
             未注入时由 MergedFullMergePolicy 兼容薄委托兜底（老链路两节点）
    - 步骤四：DefectProfileTracker（下一轮读上轮画像做解决判定）
    - 步骤五 + 第三阶段：GatedAmmunitionComposer（固定注入候选知识 + 已确认事实 + 对话历史）
    """

    def __init__(
        self,
        llm: Any,
        retriever: Any,
        *,
        judge: Any,
        relevance: Optional[Any] = None,
        hallucination: Optional[Any] = None,   # 幻觉质检器（完备分支生成后与相关性并行）
        claim_support: Optional[Any] = None,   # 断言支持度核验器（仅坏 case 跑；None=不检测）
        hallucination_fallback_on_fail: bool = False,  # 幻觉判坏即兜底（跳过断言级修链）
        answer_available_prompt: Optional[str] = None,   # 缓存答案可用性判断 prompt（None=不校验）
        event_bus=None,
        system_instruction: Optional[str] = None,
        gen_prompt: Optional[str] = None,
        strategy_prompts: Optional[Dict[str, str]] = None,
        incomplete_msg: str = _DEFAULT_INCOMPLETE_MSG,
        top_k: int = 5,
        doc_max: int = 5,
        content_max_len: int = 800,
        save_full_docs: bool = True,
        full_docs_content_len: int = 0,
        retrieve_window: int = 2,
        infer_window: int = 3,
        infer_confidence: float = _DEFAULT_INFER_CONFIDENCE,
        facts_updater=None,
        history_window: int = 6,
        emb_model: Any = None,
        semantic_enabled: bool = False,
        global_cache: Optional[Any] = None,   # 全局语义缓存（外部构建；None=未启用）
        reuse_cache_ttl: float = 86400.0,     # 知识复用缓存条目 ttl
        cdbr: Optional[Any] = None,     # CDBR 融合模块（可选；None → 老链路节点1+2）
        reflective_retrieval: Optional[Any] = None,  # 反思检索模块（可选；与 cdbr 互斥）
        selector: Optional[Any] = None,  # 知识选择门（可选；None → 完备分支注入全量）
        reflective_judge: bool = False,   # 解决判定是否走 embedding 相似度（反思模式）
        gap_similar_threshold: float = 0.9,
        # ── 组件覆盖（None/缺省 = 现有 smart 组件组；simple_kc 链路用）──
        judge_kind: str = "answerability",
        merge_policy: Optional[Any] = None,
        exit_policy: Optional[Any] = None,
        defect_tracker: Optional[Any] = None,
        composer: Optional[Any] = None,
    ):
        # smart 组件组（骨架组件缺省即老链路行为，这里全部替换为 smart 实现；
        # 显式传入的组件优先——simple_kc 链路只换组件、不覆写流程）
        tracker = defect_tracker
        if tracker is None:
            tracker = DefectProfileTracker(reflective=reflective_judge,
                                           gap_similar_threshold=gap_similar_threshold,
                                           emb_model=emb_model)
        super().__init__(
            llm=llm,
            retriever=retriever,
            kc=None,
            judge=judge,
            judge_kind=judge_kind,
            relevance=relevance,
            hallucination=hallucination,
            claim_support=claim_support,
            hallucination_fallback_on_fail=hallucination_fallback_on_fail,
            answer_available_prompt=answer_available_prompt,
            event_bus=event_bus,
            system_instruction=system_instruction,
            prompt_template=gen_prompt,
            incomplete_prompt=None,
            incomplete_msg=incomplete_msg,
            top_k=top_k,
            doc_max=doc_max,
            content_max_len=content_max_len,
            save_full_docs=save_full_docs,
            full_docs_content_len=full_docs_content_len,
            retrieve_window=retrieve_window,
            infer_window=infer_window,
            infer_confidence=infer_confidence,
            facts_updater=facts_updater,
            history_window=history_window,
            emb_model=emb_model,
            semantic_enabled=semantic_enabled,
            global_cache=global_cache,
            reuse_cache_ttl=reuse_cache_ttl,
            merge_policy=merge_policy if merge_policy is not None
            else MergedFullMergePolicy(),
            exit_policy=exit_policy if exit_policy is not None
            else StrategyExitPolicy(strategy_prompts, tracker),
            defect_tracker=tracker,
            composer=composer if composer is not None else GatedAmmunitionComposer(),
            cdbr=cdbr,
            reflective_retrieval=reflective_retrieval,
            selector=selector,
        )

    # ── 兼容委托（旧测试直接调用；新代码请直接使用组件） ──

    def _route_strategy(self, card, ctx, resolution, last_defect) -> str:
        """委托 StrategyExitPolicy.route（判分卡查表选策略）。"""
        return self._exit_policy.route(card, ctx, resolution, last_defect)

    def _judge_resolution(self, last_defect: dict, card):
        """委托 DefectProfileTracker.judge_resolution（解决判定）。"""
        return self._defect_tracker.judge_resolution(last_defect, card)

    @staticmethod
    def _confidence_word(confidence: float) -> str:
        """委托 confidence_word（不确定度分档：高/中/低对应措辞指引）。"""
        from examples.tsb_conv.talker_components import confidence_word
        return confidence_word(confidence)


# ══════════════════════════════════════════════════════════════════════
# 工厂
# ══════════════════════════════════════════════════════════════════════

def create_smart_talker(config: Dict[str, Any], event_bus=None, retriever=None,
                        global_cache=None, facts_updater=None):
    """从配置创建 smart 组件组 Talker（config 顶层 `talker == "smart_talker"`）。

    `quality.enable_judge=False` 时退回普通 RagTalker（无质检）。
    语义缓存读侧与 base 链路同规则：仅当 `session_semantic_cache` 在
    `available_semantic_cache` 且 `reasoner.enabled_tasks` 含 `semantic_cache`/
    `pre_semantic_cache` 时启用 session 抢跑分支（config 默认已开，同时写侧后台预取任务一并启用）；
    `global_semantic_cache` 可用则叠加 global 分支（由 `build_global_cache` 外部构建后传入）。
    """
    from kare.tool import create_llm
    from examples.tsb_conv.talker import build_retriever

    retriever = retriever or build_retriever(config)
    if not (config.get("quality") or {}).get("enable_judge", False):
        # 未开质检 → 退回普通 RagTalker
        from examples.tsb_conv.talker import _build_rag
        return _build_rag(config, retriever)

    llm = create_llm(config["llm"])
    # 生成专用 LLM 路由（P1-7 按模块替换，Phase 2 预留）：顶层 `llm_generate` 块存在
    # → talker 自持调用（主生成/语义缓存判定/不完备回应）单独用它，判分/queries/
    # 质检器仍用主 `llm`；缺省不配置 → 共用同一实例 = 历史行为。
    gen_block = config.get("llm_generate")
    if gen_block:
        gen_llm = create_llm(gen_block)
        logger.info("[llm_route] 生成单独走 llm_generate 块：%s（判分/queries 仍用主 llm）",
                    gen_block.get("model_name") or gen_block.get("model_id"))
    else:
        gen_llm = llm
    rag = config.get("rag", {})
    quality = config.get("quality") or {}
    reasoner_cfg = config.get("reasoner") or {}

    # 完备性判分链路：answerabilitycard（判分卡，缺省）| simple_kc（轻量完备性 + 补检索）
    kc_type = str(quality.get("kc_type", "answerabilitycard")).strip().lower()
    if kc_type not in ("answerabilitycard", "simple_kc"):
        raise ValueError(
            f"quality.kc_type 须为 answerabilitycard|simple_kc， got {kc_type!r}")
    simple_kc = kc_type == "simple_kc"

    # 语义缓存抢跑分支：与 base `_build_kc_rag` 同规则——session_semantic_cache 可用
    # 且 enabled_tasks 含 semantic_cache / pre_semantic_cache 时启用
    semantic_cfg = config.get("semantic_cache", {}) or {}
    available = semantic_cfg.get("available_semantic_cache", [])
    reuse_cfg = semantic_cfg.get("knowledge_reuse_semantic_cache", {}) or {}
    _enabled = reasoner_cfg.get("enabled_tasks") or []
    enable_sc = ("session_semantic_cache" in available and
                 any(t in _enabled for t in ("semantic_cache", "pre_semantic_cache")))
    # 反思检索开关（三态装配在下方 CDBR 段一并做；此处提前算，emb_model 条件需要它）
    refl_cfg = config.get("reflective_retrieval") or {}
    refl_enable = bool(refl_cfg.get("enable", False))
    emb_model = None
    if (enable_sc or "global_semantic_cache" in available
            or "knowledge_reuse_semantic_cache" in available
            or (refl_enable and not simple_kc)):  # 反思模式：跨轮解决判定要 embedding 算 gap 相似度
        from kare.tool import create_embedding
        emb_model = create_embedding(config["embedding"])

    infer_confidence = float(rag.get("infer_confidence", _DEFAULT_INFER_CONFIDENCE))
    if simple_kc:
        # 轻量完备性检测：只判「能否完整回答」，替代判分卡（不产出 use_*）；
        # 检索 query 由并发的 SimpleQueriesDetector 单独产出
        from examples.tsb_conv.simple_kc import SimpleKcDetector
        judge = SimpleKcDetector(
            llm,
            quality.get("simple_kc_prompt_file")
            or "examples/tsb_conv/prompts/talker/simple_kc.md",
            content_max_len=int(rag.get("content_max_len", 800)),
        )
    else:
        from examples.tsb_conv.quality import create_answerability_judge
        judge = create_answerability_judge(config, llm, infer_confidence=infer_confidence)

    # 相关性检查（复用质检工厂；smart 判分走 AnswerabilityJudge，KC 用不上）；
    # 幻觉检测走独立工厂（`create_quality_judges` 返回 2 元组，不便加返回值）
    from examples.tsb_conv.quality import (create_claim_support_checker,
                                           create_hallucination_checker,
                                           create_knowledge_selector,
                                           create_quality_judges)
    kc, relevance = create_quality_judges(config, llm)
    hallucination = create_hallucination_checker(config, llm)
    claim_support = create_claim_support_checker(config, llm)
    # 知识选择门（生成前，与判分卡并行；缺省关 → 返回 None = 不裁剪）
    # simple_kc 链同样装配：选择门只看 docs/query/facts，不读判分卡字段；
    # 是否收窄注入由 SimpleReflectiveRetrieval 在该轮判完备时决定。
    knowledge_select = create_knowledge_selector(config, llm)

    # 检索融合模块三态装配（`cdbr.enable` 与 `reflective_retrieval.enable` **互斥**，
    # 两个模块作为 talker 的并列字段分别注入）：
    #   ① reflective_retrieval.enable=true → ReflectiveRetrieval（反思检索；
    #      主检索∥要点级 gap 校对并发、循环补检索、embedding 相似度解决判定；
    #      该模式下 cdbr 段的数值让位）；
    #   ② cdbr.enable=true（缺省）→ CdbrModule（CDBR v2 有界补召回循环，现有逻辑逐字不动）；
    #   ③ 二者同为 false → 都不注入（MergedFullMergePolicy 老链路节点1+2）。
    # 同时为 true → ValueError（fail-fast，对齐 KcRagTalker.__init__ 的 judge_kind 校验惯例）。
    cdbr_cfg = config.get("cdbr") or {}
    cdbr_enable = bool(cdbr_cfg.get("enable", True))
    if simple_kc and cdbr_enable:
        raise ValueError(
            "quality.kc_type=simple_kc 与 cdbr.enable=true 不能同时启用"
            "（simple_kc 的补检索由 `reflective_retrieval.simple` 承担；请设 cdbr.enable=false）")
    if refl_enable and cdbr_enable:
        raise ValueError("reflective_retrieval.enable 与 cdbr.enable 不能同时为 true"
                         "（二者互斥；同为 false 时不注入，走 MergedFullMergePolicy 老链路两节点）")
    reflective_retrieval = None
    cdbr = None
    exit_policy = None
    if simple_kc:
        # ── simple_kc 链路：只换组件，流程仍由 KcRagTalker 编排 ──
        from examples.tsb_conv.simple_kc import (
            SimpleIncompleteExitPolicy,
            SimpleQueriesDetector,
            SimpleReflectiveRetrieval,
        )
        simple_cfg = refl_cfg.get("simple") or {}
        content_max_len = int(rag.get("content_max_len", 800))
        incomplete_prompt = _load_optional_prompt(
            quality.get("simple_incomplete_prompt_file")
            or "examples/tsb_conv/prompts/talker/simple_incomplete_gen.md",
            "simple_incomplete_gen")
        if refl_enable:
            # 简单补召回：queries 检测∥主检索 → 首判 → 一次并发补召回 →
            # 主/补召回去重合并 → simple_kc ∥ simple_incomplete_gen
            reflective_retrieval = SimpleReflectiveRetrieval(
                retriever=retriever,
                queries_detector=SimpleQueriesDetector(
                    llm,
                    quality.get("simple_queries_prompt_file")
                    or "examples/tsb_conv/prompts/talker/simple_queries_detector.md",
                ),
                gen_prompt_template=incomplete_prompt,
                wait_time=float(simple_cfg.get("wait_time", 3.0)),
                top_k=int(simple_cfg.get("top_k", 5)),
                # 垫词：兼容旧键 message_prefix
                hold_message=str(simple_cfg.get("hold_message")
                                 or simple_cfg.get("message_prefix") or ""),
                # 选择门候选窗（缺省 = 判分卡看到的全部主检索弹药）
                selection_pool_top_k=(
                    int(refl_cfg["selection_pool_top_k"])
                    if refl_cfg.get("selection_pool_top_k") is not None
                    else None),
                # P0-2-2 补召回闸门：补检索 HTTP 等首判确认不完备才出发
                #（完备轮白打的 KG 调用归零；缺省 False = 历史行为）
                supplement_gate=bool(simple_cfg.get("supplement_gate", False)),
                # 完备生成抢跑：docs 就绪即在首判/复判旁并行发起主生成，
                # 判分完备由骨架守门消费（prompt 逐字相等才用，见
                # talker._consume_spec_gen）；缺省 False = 历史串行行为
                speculative_gen=bool(simple_cfg.get("speculative_gen", False)),
            )
        exit_policy = SimpleIncompleteExitPolicy(
            incomplete_prompt,
            content_max_len=content_max_len,
            handoff_message=str(simple_cfg.get("handoff_message") or ""),
        )
    elif refl_enable:
        from examples.tsb_conv.reflective_retrieval import ReflectiveRetrieval
        # 主检索 / 补检索各持一个 retriever（同端点，仅 query_config 不同）
        main_refl_retriever, supp_refl_retriever = _build_reflective_retriever(refl_cfg)
        reflective_retrieval = ReflectiveRetrieval(
            retriever=main_refl_retriever,
            supplement_retriever=supp_refl_retriever,
            reflective_retrieval_num=int(refl_cfg.get("reflective_retrieval_num", 2)),
            main_retrieval_top_k=int(refl_cfg.get("main_retrieval_top_k", 20)),
            reflective_retrieval_top_k=int(refl_cfg.get("reflective_retrieval_top_k", 8)),
            main_used_top_k=int(refl_cfg.get("main_used_top_k", 5)),
            selection_pool_top_k=(int(refl_cfg["selection_pool_top_k"])
                                  if refl_cfg.get("selection_pool_top_k") is not None
                                  else None),
            max_fuse_docs=int(refl_cfg.get("max_fuse_docs", 20)),
            max_main_fuse_docs=int(refl_cfg.get("max_main_fuse_docs", 6)),
            gap_evaluate_generate_prompt=_load_prompt(
                refl_cfg.get("gap_evaluate_generate_prompt_file")
                or "examples/tsb_conv/prompts/talker/gap_evaluate_generate.md"),
            gap_evaluate_generate_v2_prompt=_load_prompt(
                refl_cfg.get("gap_evaluate_generate_v2_prompt_file")
                or "examples/tsb_conv/prompts/talker/gap_evaluate_generate_v2.md"),
            gap_complete_prompt=_load_prompt(
                refl_cfg.get("gap_complete_prompt_file")
                or "examples/tsb_conv/prompts/talker/gap_complete.md"),
            # 复用 M4（query_understanding）当轮原子诉求替代要点拆解；缺省关闭
            use_query_understanding=bool(refl_cfg.get("use_query_understanding", False)),
            retry_times=int(refl_cfg.get("retry_times", 1)),
            time_interval=float(refl_cfg.get("time_interval", 0.5)),
            message_prefix=str(refl_cfg.get("message_prefix") or ""),
        )
    elif cdbr_enable:
        # CDBR 有界补召回循环模块（现有逻辑，逐字不动）：一次 run() 自包含完成
        # 「主检索 → 判分 → 不完备则模块内补检索 → 融合 → 再判」（v2，cdbr.py）。
        # 数值取自**顶层 cdbr 段**（缺省用模块默认）；top_k / doc_max 仍回引 rag 段。
        # expand 扩容（Q7 修复）：cdbr.fuse_cap > doc_max → 补检命中可扩容判定窗。
        from examples.tsb_conv.cdbr import CdbrModule
        cdbr = CdbrModule(
            retriever=retriever,
            judge=judge,
            top_k=int(rag.get("top_k", 5)),
            doc_max=int(rag.get("doc_max", 5)),
            retrieval_rounds=_int_or_none(cdbr_cfg.get("retrieval_rounds")),
            extra_top_k=_int_or_none(cdbr_cfg.get("extra_top_k")),
            candidate_top_k=_int_or_none(cdbr_cfg.get("candidate_top_k")),
            fuse_cap=_int_or_none(cdbr_cfg.get("fuse_cap")),
            incremental_prompt_file=(cdbr_cfg.get("incremental_prompt_file")
                                     or None),
        )

    # 知识选择门挂在 CdbrModule 与 ReflectiveRetrieval 上（调用点都在各自链路的轮1 判分卡
    # 旁）。只有老链路两节点没有这个结构 → 装配了但走老链路时它一次都不会被执行，注入退回
    # 全量。这不是"没开"，是"开了但这条路不经过它"，启动时点名以免整批跑下来才发现
    # （每轮另有 meta["knowledge_select"]={"skipped": "legacy_path"} 记账，跑批产物里可筛）。
    if knowledge_select is not None and cdbr is None and reflective_retrieval is None:
        logger.warning(
            "知识选择门已装配（quality.enable_knowledge_select=true），但检索融合走的是老链路"
            "两节点，而选择门的调用点在 CdbrModule 与 ReflectiveRetrieval 内 → 它本轮**不会"
            "被执行**，注入退回全量。要让它生效：`cdbr.enable=true` 或 "
            "`reflective_retrieval.enable=true`（二者互斥，只开其一）。"
        )

    # 策略 prompt 模板：route_strategy_prompts[策略] → quality[旧键] → 内置缺省路径
    if simple_kc:
        strategy_prompts = {}   # simple 模式不装配策略路由（出口固定为 simple_incomplete）
    else:
        route_prompts = quality.get("route_strategy_prompts")
        strategy_prompts = {
            strategy: _load_strategy_prompt(quality, legacy_key, default_path,
                                            route_prompts, strategy)
            for strategy, (legacy_key, default_path) in _STRATEGY_PROMPT_FILES.items()
        }


    # simple_kc 组件覆盖：不做补召回合并（主检索原样进判分）、不写缺陷画像/策略路由，
    # 不完备出口固定走 simple_incomplete_gen；完备分支仍沿用 GatedAmmunitionComposer。
    component_kwargs: Dict[str, Any] = {}
    if simple_kc:
        from examples.tsb_conv.simple_kc import NoMergePolicy
        from examples.tsb_conv.talker_components import NullDefectTracker
        component_kwargs = {
            "judge_kind": "simple",
            "merge_policy": NoMergePolicy(),
            "defect_tracker": NullDefectTracker(),
            "exit_policy": exit_policy,
            "composer": GatedAmmunitionComposer(),
        }

    return SmartKcRagTalker(
        llm=gen_llm,
        retriever=retriever,
        judge=judge,
        relevance=relevance,
        hallucination=hallucination,
        claim_support=claim_support,
        hallucination_fallback_on_fail=bool(
            quality.get("hallucination_fallback_on_fail", False)),
        answer_available_prompt=_load_answer_available_prompt(config),
        event_bus=event_bus,
        system_instruction=rag.get("system_instruction"),
        gen_prompt=_load_prompt(rag.get("smart_gen_prompt_file")
                                or "examples/tsb_conv/prompts/talker/rag_gen_smart.md"),
        strategy_prompts=strategy_prompts,
        incomplete_msg=_DEFAULT_INCOMPLETE_MSG,
        top_k=int(rag.get("top_k", 5)),
        doc_max=int(rag.get("doc_max", 5)),
        content_max_len=int(rag.get("content_max_len", 800)),
        save_full_docs=bool(rag.get("save_full_retrieved_docs", True)),
        full_docs_content_len=int(rag.get("full_retrieved_docs_content_len", 0)),
        retrieve_window=int(reasoner_cfg.get("retrieve_window_turns", 2)),
        infer_window=int(rag.get("infer_window_turns", 3)),
        infer_confidence=infer_confidence,
        facts_updater=facts_updater,
        history_window=int(rag.get("history_window_turns", 6)),
        emb_model=emb_model,
        semantic_enabled=enable_sc,
        global_cache=global_cache,
        reuse_cache_ttl=float(reuse_cfg.get("ttl", 86400)),
        cdbr=cdbr,
        reflective_retrieval=reflective_retrieval,
        selector=knowledge_select,
        reflective_judge=refl_enable,
        gap_similar_threshold=float(refl_cfg.get("gap_similar_threshold", 0.9)),
        **component_kwargs,
    )


def _build_reflective_retriever(refl_cfg: dict):
    """从 `config.reflective_retrieval.retriever`（**扁平** dict）构造反思检索的**两个**
    KgServiceRetriever（返回值 `(主检索, 补检索)`）。

    指向同一反思检索接口（`/query_reflect`），不走 `build_retriever`、也不复用顶层
    `retriever.kg_service` 的嵌套配置 —— 反思检索是独立端点，二者互斥装配。

    二者**只有服务端检索调参不同**（endpoint / mode / project_id / timeout 共用）：
    - `main_query_config`：反思模式**主检索**（`is_supplement_retrieval=False`）；
    - `reflective_query_config`：反思模式**补检索**（`is_supplement_retrieval=True`）。

    拆成两个实例是因为服务端的检索调参随请求体 `config` 下发（kare 不内置业务默认值），
    而两路对 `edge_top_k` 之类的诉求不同（主检索要 `main_retrieval_top_k` 条候选，
    补检索每 gap 只留 `reflective_retrieval_top_k` 条），共用一份配置会互相牵制。
    """
    from kare.tool import KgServiceRetriever
    rr = (refl_cfg or {}).get("retriever") or {}
    common = dict(
        endpoint=rr.get("endpoint", ""),
        top_k=-1,   # reflective_retrieve 每次调用显式传 top_k，实例级不截断
        mode=rr.get("mode", "G-global"),
        project_id=rr.get("project_id", "TSB"),
        timeout=float(rr.get("timeout", 10.0)),
    )
    return (
        KgServiceRetriever(query_config=rr.get("main_query_config"), **common),
        KgServiceRetriever(query_config=rr.get("reflective_query_config"), **common),
    )


def _load_optional_prompt(path: str, name: str) -> str:
    """读取可选 prompt；缺失返回 ""（调用方降级为内置兜底话术）并告警。"""
    p = Path(path)
    if not p.exists():
        logger.warning("%s prompt 缺失: %s（将退化为兜底话术）", name, path)
        return ""
    return p.read_text(encoding="utf-8")


def _load_strategy_prompt(quality: dict, key: str, default_path: str,
                          route_prompts: Optional[dict] = None,
                          strategy: Optional[str] = None) -> str:
    """加载策略 prompt：route_strategy_prompts[策略] → quality[key] → default_path。

    前两级取值非 str（误配成 list/null 等）视同未配置，逐级回退；
    文件不存在返回 ""（最终降级到 incomplete_msg）。
    """
    path = route_prompts.get(strategy) if isinstance(route_prompts, dict) else None
    if not isinstance(path, str) or not path:
        path = quality.get(key, default_path)
    p = Path(path)
    if not p.exists():
        logger.warning("策略 prompt 缺失: %s（策略 %s 将退化为兜底话术）", path, strategy)
        return ""
    return p.read_text(encoding="utf-8")