"""TSB 风格真实实现：真实 RAG Talker（LLM + KG 检索服务）+ Reasoner 调度 + 完整对话。

运行：
    python -m examples.tsb_conv.app          # 在 kare 仓库根
    # 或 python examples/tsb_conv/app.py

演示内容：
1. 业务方注入三层到 Agent（**真实 Guard** / **真实 RAG Talker** / reasoner）
2. Guard = TSB 风格非业务意图识别（4 路 LLM 并行：is_banking / is_complained /
   is_finished / is_safe），结束→收尾；抱怨/不安全/非银行→转人工
3. Talker 从 config.json 创建：kare.tool 的 LLM + 检索器（config.retriever.source，
   正式 = kg_service 对接 KG 检索服务；vector/es 仅本地测试用）→ Talker
4. 检索源：kg_service 纯查询服务（无需灌库）；vector/es 走 demo 灌库（仅本地测试）
5. 三轮对话：
   - 第 1 轮：用户说"口座を開設したいです" → Guard PASS → KG 检索 → LLM 生成
   - 第 2 轮：用户说"ウェブでやりたい" → 新检索 + 上一轮 Reasoner 写的 facts
   - 第 3 轮：用户说"ありがとう" → Guard is_finished → END 短路收尾
6. 展示 SessionContext 轮间累积（快慢解耦生效）

依赖真实基础设施：KG 检索服务（config.retriever.kg_service.endpoint）、LLM。
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# 让 kare 包可导入（kare 仓库根）
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kare.core import AgentConfig, EventBus, create_agent
from kare.tool import KgServiceRetriever, VectorRetriever, create_llm
from kare.tool.semantic_cache_retriever import SemanticCacheRetriever
from kare.utils import load_config

from examples.tsb_conv.facts import DEFAULT_FACTS, FactsUpdater
from examples.tsb_conv.guard import create_tsb_guard
from examples.tsb_conv.talker import build_global_cache, build_retriever, create_talker
from examples.tsb_conv.reasoner import TsbReasoner, _load_prompt
from examples.tsb_conv.store import InMemoryStore

CONFIG_PATH = Path(__file__).resolve().parent / "config.json"


# ══════════════════════════════════════════════════════════════════════
# ClarifyGuard 中间结果审计埋点（全部组合式实现，不改 kare/ 框架）
#
# 现状缺口：ClarifyGuard **短路轮**（追问/反问/混合）本来就把引擎 AgentResult
# 全量放 GuardDecision.payload.clarify（turn_log 埋点自动携带）；缺的是**放行轮**
# （引擎跑过但判定「不澄清」）——原实现只带 {clarify_decision, source}，引擎的
# 评分（s_followup/s_confirm）/缺槽（missing_slots）/触发信号等中间结果全丢，
# 且 ParallelGuard/ChainedGuard 在子 Guard 全放行时只保留 label→action 映射、
# 连这点 payload 也丢弃。而「该问不问」（clarify_missing）类 badcase 的根因
# 恰恰在放行轮的引擎中间结果里（引擎看到了缺槽却放行直答）。
#
# 补法（本文件内两层包装 + 一个组合外壳）：
#   1. _ClarifyAuditEngine 包装引擎：按 trace_id（=session_id）暂存每轮
#      run_dialog 的 AgentResult.to_dict()；
#   2. _ClarifyAuditGuard 包装组合后的 Guard：决策返回后把暂存的引擎结果补进
#      payload.sub_payloads.clarify（短路轮 payload 已含 clarify，不重复补）。
# debug.guard.payload → turn_log 埋点自动携带，step1' 关联 → step2 根因分析
# 可直接引用（eval_pipeline_external 的 _clarify_payload_digest / 规则引擎
# 引擎侧 clarify_missing 触发均已适配该字段）。
# ══════════════════════════════════════════════════════════════════════

class _ClarifyAuditEngine:
    """clarify 引擎包装（鸭子类型）：记录每轮 run_dialog 的 AgentResult 中间结果。"""

    def __init__(self, inner):
        self._inner = inner
        self.last: dict = {}          # trace_id → AgentResult.to_dict()

    async def run_dialog(self, latest, state, other_context=None, trace_id=""):
        result = await self._inner.run_dialog(
            latest, state, other_context=other_context, trace_id=trace_id)
        try:
            to_dict = getattr(result, "to_dict", None)
            self.last[trace_id] = (to_dict() if callable(to_dict)
                                   else {"decision": str(getattr(result, "decision", ""))})
        except Exception:  # noqa: BLE001 - 审计记录失败不影响主链路
            pass
        return result


class _ClarifyAuditGuard:
    """组合 Guard 外壳：把引擎中间结果补进**放行轮**的 GuardDecision.payload。

    内层组合（ParallelGuard/ChainedGuard）在子 Guard 全放行时只保留 label→action
    映射、丢弃子 payload——放行轮的 clarify 引擎中间结果随之丢失。本外壳在决策
    返回后补 payload.sub_payloads.clarify = {clarify_decision, source, clarify}；
    短路轮 payload 本就含 clarify（结构对齐），不重复补。
    """

    def __init__(self, composed, audit: "_ClarifyAuditEngine"):
        self._inner = composed
        self._audit = audit

    async def decide(self, ctx, user_input):
        d = await self._inner.decide(ctx, user_input)
        rec = self._audit.last.pop(ctx.session_id, None)
        if rec is not None:
            pl = d.payload if isinstance(d.payload, dict) else {}
            if "clarify" not in pl:            # 短路轮已含引擎全量，跳过
                sub = dict(pl.get("sub_payloads") or {})
                sub["clarify"] = {
                    "clarify_decision": rec.get("decision"),
                    "source": rec.get("source"),
                    "clarify": rec,
                }
                d.payload = {**pl, "sub_payloads": sub}
        return d


def _maybe_compose_clarify_guard(tsb_guard, cfg: dict):
    """按 config.clarify 段决定是否把 ClarifyGuard 组合进 Guard 链。

    config.json 的 clarify 段（缺省关闭，不影响既有行为）:
        {
          "enabled": true,
          "compose": "parallel" | "chain",  # 组合方式（缺省 parallel）
          "llm": {...,},          # 缺省自动复用顶层 cfg["llm"]（openai 兼容）
          "agent": {...},         # UnifiedClarifyAgent 参数（可选）
          "rule_config": {...}    # 高风险词/预检（可选，透传 clarify_agent）
        }

    也可经 **cdbr 体系内开关**开启（smart 链路）：`cdbr.enable=true` 且
    `cdbr.clarify_enabled=true` → ClarifyGuard（追问/反问/混合识别）同样组合进
    Guard 链。参数仍取顶层 clarify 段（compose/llm/agent/rule_config）；两个
    开关是 OR 关系（任一开启即组合，向后兼容）。`cdbr.clarify_enabled=true`
    但 `cdbr.enable=false` 时开关不生效（开关在 cdbr 体系内），点名提示。

    组合语义（parallel，缺省）：
        ParallelGuard(TsbGuard, ClarifyGuard)
        - TsbGuard 与 ClarifyGuard **并行执行**，组合延迟 ≈ max 而非之和
        - 合并优先级：BLOCK > TRANSFER_HUMAN > END > CLARIFY > PASS
          （TsbGuard 的 END/转人工自动压过 ClarifyGuard 的 CLARIFY）
    compose="chain" 时退回 ChainedGuard（顺序：先 Tsb 后 Clarify）。
    clarify_agent 不可导入 / LLM 构造失败 → 工厂自动降级为 PASS Guard
    （不影响 TsbGuard 既有行为）。
    """
    clarify_cfg = cfg.get("clarify") or {}
    cdbr_cfg = cfg.get("cdbr") or {}
    cdbr_on = bool(cdbr_cfg.get("enable", True))
    via_cdbr = cdbr_on and bool(cdbr_cfg.get("clarify_enabled", False))
    via_top = bool(clarify_cfg.get("enabled"))
    if cdbr_cfg.get("clarify_enabled") and not cdbr_on:
        print("  - [clarify] cdbr.clarify_enabled=true 但 cdbr.enable=false → 开关不生效"
              "（该开关在 cdbr 体系内）")
    if not (via_top or via_cdbr):
        return tsb_guard
    try:
        from kare.template.clarify import (
            ChainedGuard,
            ParallelGuard,
            create_clarify_guard,
        )
    except ImportError:  # pragma: no cover - 模板不可用时跳过组合
        return tsb_guard

    if via_cdbr:
        # 经 cdbr 开关开启时，顶层 clarify 段可能 enabled=false——工厂会据此降级成
        # 全 PASS Guard，这里强制置 True（参数仍走顶层 clarify 段，只有开关来源不同）
        clarify_cfg = {**clarify_cfg, "enabled": True}

    # 复用顶层 llm 配置（openai 兼容字段 → clarify_agent OpenAIClient 字段）
    if not isinstance(clarify_cfg.get("llm"), dict) and isinstance(cfg.get("llm"), dict):
        top_llm = cfg["llm"]
        clarify_cfg = {**clarify_cfg, "llm": {
            "model": top_llm.get("model_name") or top_llm.get("model_actual", ""),
            "base_url": top_llm.get("model_url", ""),
            "api_key": top_llm.get("api_key", "EMPTY"),
            "timeout": 30.0,
            "max_retries": 2,
        }}

    clarify_guard = create_clarify_guard(clarify_cfg)
    compose = clarify_cfg.get("compose", "parallel")
    src = "cdbr.clarify_enabled" if (via_cdbr and not via_top) else "clarify.enabled"
    # 引擎包装：记录每轮 AgentResult 中间结果（放行轮审计，见 _ClarifyAuditEngine）
    audit = None
    engine = getattr(clarify_guard, "engine", None)
    if engine is not None:
        audit = _ClarifyAuditEngine(engine)
        clarify_guard.engine = audit
    if compose == "chain":
        guard = ChainedGuard(tsb_guard, clarify_guard)
        print(f"  - [clarify] 已嵌入澄清决策 Guard（开关：{src}；顺序链：Tsb → Clarify → 放行）")
    else:
        guard = ParallelGuard(("tsb", tsb_guard), ("clarify", clarify_guard))
        print(f"  - [clarify] 已嵌入澄清决策 Guard（开关：{src}；并行合并：延迟=max，"
              "BLOCK/转人工/END > CLARIFY > PASS）")
    if audit is not None:
        # 组合外壳：放行轮把引擎中间结果补进 payload.sub_payloads.clarify
        # （turn_log 埋点自动携带，供该问不问类 badcase 的根因分析）
        guard = _ClarifyAuditGuard(guard, audit)
    return guard

# 本地测试知识库：仅 `retriever.source=vector/es` 时灌库用；正式源 kg_service 直接查服务端
_DEMO_KB = [
    {"question": "口座開設に必要なもの",
     "answer": "口座開設には本人確認書類（運転免許証など）と印鑑が必要です。"},
    {"question": "ウェブで口座開設できますか",
     "answer": "ウェブ口座開設はスマートフォンとマイナンバーカードが必要です。"},
    {"question": "口座維持手数料はかかりますか",
     "answer": "口座維持手数料は無料です。"},
]


def _resolve_guard_llm(cfg: dict, main_llm):
    """Guard 专用 LLM 路由（P1-7 按模块替换，第 8 步 C 臂 / Phase 1）。

    顶层 `llm_guard` 块存在 → Guard（4 路非业务意图识别）单独用它（如换 46 机 a3b），
    facts / reasoner 仍用主 `llm`（不随 Guard 换模型）；缺省不配置 → 返回 `main_llm`
    本身，Guard 与 facts/reasoner 共用同一实例 = 历史行为。
    """
    block = cfg.get("llm_guard")
    if not block:
        return main_llm
    guard_llm = create_llm(block)
    print(f"  - [llm_route] Guard 单独走 llm_guard 块："
          f"{block.get('model_name') or block.get('model_id')}（facts/reasoner 仍用主 llm）")
    return guard_llm


async def build_agent(config_path: str = str(CONFIG_PATH)):
    """创建 Agent：Guard / 真实 RAG Talker / 后台任务，框架接管组装。

    返回 (agent, talker, cfg)——检索器经 talker.retriever 访问（灌库/清理）。
    """
    cfg = load_config(config_path)
    store = InMemoryStore()
    # 共享事件总线：KcRagTalker（KC 不足时 publish KC_INCOMPLETE）与 Agent 用同一个
    event_bus = EventBus()

    # 业务角色：真实 Guard（内嵌 4 路 LLM 非业务意图识别）+ 真实 RAG talker
    # llm_guard 路由（P1-7）：不配置 = Guard 与 facts/reasoner 共用主 llm（历史行为）
    main_llm = create_llm(cfg["llm"])
    guard_llm = _resolve_guard_llm(cfg, main_llm)
    guard = create_tsb_guard(cfg.get("non_biz_intent", {}), guard_llm)
    # 可选：clarify_agent 澄清决策嵌入（config.clarify.enabled=true 时组合）。
    # 顺序：TsbGuard（END/转人工短路）→ ClarifyGuard（澄清短路）→ 放行。
    guard = _maybe_compose_clarify_guard(guard, cfg)
    # 检索器共享：talker（主检索）+ reasoner（C 组补召回再检索）用同一个实例
    retriever = build_retriever(cfg)
    # 全局语义缓存：外部构建（读 global_semantic_cache.jsonl → faiss），不可用返回 None
    global_cache = await build_global_cache(cfg)
    # facts 前台更新器：facts 由 talker 当轮维护（f 与生成并行，见 talker.respond）
    # default_facts：首轮进线预置的默认已确认事实（可被用户推翻）。
    # `reasoner.default_facts` 缺省用代码常量（**现为空 = 不预置**，见 facts.DEFAULT_FACTS），
    # 要重新启用某条默认在 config 里配列表即可。
    reasoner_cfg = cfg.get("reasoner") or {}
    _facts_prompt = _load_prompt(reasoner_cfg.get(
        "facts_state_prompt_file", "examples/tsb_conv/prompts/reasoner/facts_state.md"))
    facts_updater = FactsUpdater(main_llm, _facts_prompt,
                                 default_facts=reasoner_cfg.get("default_facts", DEFAULT_FACTS))
    talker = create_talker(cfg, event_bus=event_bus, retriever=retriever,
                           global_cache=global_cache, facts_updater=facts_updater)  # 单一入口
    reasoner = TsbReasoner(cfg, llm=main_llm, retriever=retriever)   # 任务自持 llm（摘要等真实 LLM 任务用）

    # 每会话运行时附件工厂：语义缓存（SessionContext.runtime，随会话销毁、不持久化）。
    # 框架只透传 dict、不解读内容；"raw_semantic_cache"/"generated_semantic_cache" 名字只在本文件出现：
    # raw 存放 SemanticCacheTask 远程召回的原始知识；generated 存放「预测问题→预生成答案」。
    # "knowledge_reuse_semantic_cache" 存放 branch_2 判定完备后生成答案所用的知识点，
    # 供后续相似问题优先复用（跳过远程 KG 召回）；三者相互独立，各自按名字开关创建。
    semantic_cfg = cfg.get("semantic_cache", {}) or {}
    available = semantic_cfg.get("available_semantic_cache", [])
    session_cfg = semantic_cfg.get("session_semantic_cache", {}) or {}
    reuse_cfg = semantic_cfg.get("knowledge_reuse_semantic_cache", {}) or {}

    def _session_runtime(session_id: str) -> dict:
        rt = {}
        if session_cfg and "session_semantic_cache" in available:
            avail = session_cfg.get("available", ["raw", "generated"])
            dim = session_cfg.get("dimension")
            thr = session_cfg.get("similarity_threshold", 0.75)
            max_size = int(session_cfg.get("max_size", 1000))
            ttl = float(session_cfg.get("ttl", 300))
            if "raw" in avail:
                rt["raw_semantic_cache"] = SemanticCacheRetriever(
                    dimension=dim, similarity_threshold=thr, max_size=max_size, default_ttl=ttl)
            if "generated" in avail:
                rt["generated_semantic_cache"] = SemanticCacheRetriever(
                    dimension=dim, similarity_threshold=thr, max_size=max_size, default_ttl=ttl)
        if reuse_cfg and "knowledge_reuse_semantic_cache" in available:
            rt["knowledge_reuse_semantic_cache"] = SemanticCacheRetriever(
                dimension=int(reuse_cfg.get("dimension", 1024)),
                similarity_threshold=float(reuse_cfg.get("similarity_threshold", 0.8)),
                max_size=int(reuse_cfg.get("max_size", 100)),
                default_ttl=float(reuse_cfg.get("ttl", 86400)),
            )
        return rt

    agent = create_agent(
        guard=guard,
        talker=talker,
        background=reasoner.build_tasks(),   # 后台任务列表（框架自动调度）
        store=store,
        config=AgentConfig(g_total=100_000, g_main=60_000,
                           session_runtime_factory=_session_runtime),
        event_bus=event_bus,                 # 与 talker 共享，KC 事件才路由得动
    )
    return agent, talker, cfg


async def _ensure_demo_index(retriever, cfg: dict) -> None:
    """按检索源处理灌库：kg_service 纯查询无需灌库；vector/es 仅本地测试灌 demo。

    kg_service 是正式检索源（数据在服务端），直接查询即可。
    """
    if isinstance(retriever, KgServiceRetriever):
        print("  - kg_service 正式检索源，直接查询服务，无需本地灌库")
        return
    demo_docs = [
        {"question": d["question"], "answer": d["answer"]}
        for d in _DEMO_KB
    ]
    if isinstance(retriever, VectorRetriever):
        await retriever.build_index(demo_docs)
        print(f"  - 内存向量索引已构建（{len(demo_docs)} 条 demo 知识）")
        return
    # ES 路径：count==0 才写入
    try:
        if await retriever.count() == 0:
            written = await retriever.build_index(demo_docs,
                                                  vector_dims=int(cfg["es"]["vec_dims"]))
            print(f"  - 已灌入 {written} 条 demo 知识到 ES 索引")
        else:
            print("  - ES 索引已有数据，跳过灌库")
    except Exception as e:  # noqa: BLE001 - 基础设施不可达时仅提示，不阻断演示
        print(f"  - 跳过灌库（需 ES 可达）: {e}")


async def main() -> None:
    agent, talker, cfg = await build_agent()
    agent.start()                             # 启动后台调度循环
    await _ensure_demo_index(talker.retriever, cfg)

    print("=" * 60)
    print("TSB 真实实现：三轮对话演示（真实 RAG: LLM + KG 检索服务）")
    print("=" * 60)

    turns = [
        "口座を開設したいです",
        "ウェブでやりたいです",
        "ありがとうございました",
    ]

    for i, text in enumerate(turns, 1):
        outcome = await agent.handle("demo-session-1", text)
        # 让后台调度循环推进 Reasoner 任务（真实场景不阻塞；这里为展示下一轮读取）
        await asyncio.sleep(0.05)

        print(f"\n[第{i}轮] 用户: {text}")
        reply = outcome.reply.content
        print(f"        坐席: {reply or '（无可信知识，走诚实出口）'}")
        print(f"        route: {outcome.turn.route}  guard: {outcome.guard.action.value}")
        if i < 3:
            facts = _read_facts(agent, "demo-session-1")
            print(f"        ctx.facts: {facts}")

    await agent.stop()                    # 停止后台调度循环
    await talker.retriever.close()

    # 收尾统计
    print("\n" + "=" * 60)
    print("演示结束：")
    facts = _read_facts(agent, "demo-session-1")
    print(f"  - ctx.facts: {facts}")
    # 显式落盘（演示：持久化时机由调用方决定，而非每轮自动）
    agent.save("demo-session-1")
    print("  - 已显式 save")
    print("  - 总结: 真实 RAG Talker 检索+生成，Reasoner 后台维护，Guard 短路收尾")


def _read_facts(agent, session_id: str) -> list:
    """读 session 的 facts（Agent 不直接暴露 ctx，通过 get_or_create 内部拿）。"""
    ctx = agent.get_or_create(session_id)
    return ctx.read("facts", [])


if __name__ == "__main__":
    asyncio.run(main())