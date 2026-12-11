"""轮级时延观测：统一口径层（纯函数、无 IO，新旧埋点格式双兼容）。

在整条 pipeline 中的位置（时延与精度并列的常设观测维度）：
- 服务侧埋点（talker/cdbr/reflective 的 meta["timing"]、框架 guard/talker ms、
  ParallelGuard parallel_ms、clarify 引擎 latency_ms）→ turn_log debug 全量落盘；
- step1'（eval_external/sim_server）用本模块提取轮级时延 → turns/episodes 产物列；
- step3（eval_pipeline_external）用本模块做批次统计 → 报告时延章节 + meta 持久化；
- 质检健康度（quality_health_stats）：parse_ok fail-open 兜底监控（P0-3 重试
  收敛的配套观测），与时延同路径进报告附录与 A/B 对比。

口径（全链路一致，勿在此之外另行计算）：
- **单位一律 ms**（报告层再格式化为 s）；
- **分位数 = 线性插值法**（numpy 默认口径：k=(n-1)*p，端点插值）；
- **直方图固定区间分桶、左闭右开**（0~0.5s、0.5~1s、…、30~60s，末桶为
  溢出桶「≥60s」；桶边界跨批次恒定，不做动态区间）；
- **并行段各计各的**：Guard ∥ Talker、判分 ∥ gap ∥ 选择门、相关性 ∥ 幻觉、
  首判 ∥ 抢跑生成 ∥ facts落地（simple，第 6/7 步起）——Σ模块耗时可大于整轮
  总耗时，占比看分摊而非求和守恒；
- **对账恒等式**：duration_ms ≈ max(guard_ms, talker_ms) + 残差（残差=调度/序列化
  开销，batch_latency_stats.reconcile 给残差分布，异常放大说明计时缺口）；
- **超时轮不计入分位数**：http 层超时轮 duration 未知（仅知 ≥ timeout），只在
  timeouts 计数（右删失口径，硬塞进分布会拉偏右尾）；
- **旧埋点批次**（时延埋点上线前）仅有 duration_ms → 模块/对账统计自动缺省。

模块耗时键（meta["timing"] / debug 提取后的规范名，与 perf_timing 写入名一致）：
retrieval/judge/gap/generate/quality/repair/selector/embed/facts_wait/resolve/
merge/cancel_wait/supplement + *_calls 调用数；框架侧 guard/talker/clarify_detect 另计。

单轮时间线（render_turn_timeline，2026-10-28 起；2026-10-29 重构读法；2026-12-01
simple 链路并行感知重构）：
- **数据驱动降级**：模块计时是累计值（非起止时间戳），时间线按链路已知骨架
  **逻辑重构**，链路自动识别（timeline_ctx.chain）——
  · reflective（smart 反思链路）：检索 → [facts汇合→判分卡 ∥ gap ∥ 选择门]（并行段）
    →（反思补检索轮）→ 生成 → 质检 → 修复；
  · simple（simple_kc 链路）：检索 → [首判 ∥ 抢跑生成 ∥ facts落地]（并行段，
    第 6/7 步起；形态由 spec_gen 记账识别，timeline_ctx.spec_gen）→ 完备则守门
    消费 / 不完备→补召回→[复判 ∥ 再抢跑 ∥ 不完备生成（竞速）]——**非全串行**；
    旧批次无 spec_gen 记账（第 6 步前）→ 按串行骨架展示（queries 并行注记）；
    补检索 2026-11-17 起单独计时（supplement，P0-2-2 闸门配套），旧批次无该键
    （计入残差）；
  短路轮/旧批次仅框架层两行；
- **×N 语义**：模块值为该模块 N 次调用的墙钟**合计**（「×2」≠ 单次值×2）；
  质检的 ×2 = 相关性×1∥幻觉×1 两道**并行**，值≈并行段墙钟（两道较大者）；
- **总耗时构成**：整轮 = max(guard, talker) + 残差（框架层并行，用户等待=慢的一路）；
  talker ≈ 串行段 Σ + 并行段 max + 残差（reflective）/ simple 链路按形态分解——
  完备直答 = 检索 + max(首判, 抢跑生成, facts落地)（表变 = max(首判,
  facts落地+重发生成)）、复判完备 = 检索 + 判分×2 + 补召回 + 抢跑生成 − 并行遮蔽
  （复判与抢跑生成并行，较快一路被遮蔽；首判/复判未单独计时）、不完备兜底 =
  检索 + 判分×2 + 补召回 + 生成余量（与复判同时起跑、按 wait_time 竞速）——
  s8d 批 325 轮逐轮验证，误差中位 ≤2ms（timeout 竞速轮最大 ~0.3s）；
- 典型轮选取（typical_turns）：批次 p50 取耗时最接近的 **3 轮**（中位附近多例
  对照单轮偶然性）、p25/p75 各 1 轮（锚点间去重，不足自然降级）——回答「正常轮
  长什么样」，与 Top 慢轮（异常长什么样）互补。
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional

# timing 键 → 报告显示名（顺序 = 报告模块表的行序：先框架侧再编排侧）
MODULE_LABELS: Dict[str, str] = {
    "guard": "Guard意图识别（4路LLM，与Talker并行）",
    "clarify_detect": "澄清检测（ClarifyGuard引擎语义分类）",
    "retrieval": "检索（远程召回/复用缓存）",
    "judge": "判分卡（弹药完备性判定）",
    "queries": "query改写/提取（补全/指代消解/探索型复合）",
    "supplement": "补召回检索（queries 补检 KG；闸门模式下首判不完备才出发）",
    "gap": "反思检索gap判定（要点拆解/缺口）",
    "generate": "答案生成（完备直答/策略生成）",
    "quality": "质检（相关性/幻觉/可用性）",
    "repair": "断言核验与修复（重写+复检）",
    "selector": "知识选择门（注入裁剪）",
    "embed": "向量编码（query embedding）",
    "facts_wait": "facts汇合等待（并行短板暴露）",
    "resolve": "缺陷解决判定（反思模式含embedding）",
    "merge": "合并门（老链路补召回）",
    "cancel_wait": "缓存分支收尾等待",
    "talker": "Talker整体（编排墙钟）",
}

# 模块表中需要 Σ 调用数的键（其余模块无 *_calls 记账）
_CALL_KEYS = ("retrieval", "judge", "queries", "supplement", "gap", "generate",
              "quality", "selector", "embed")

# Guard 短路动作 → 路由路径显示名（对齐 kare GuardAction.value）
_GUARD_ROUTE_LABELS = {
    "guard_clarify_followup": "Guard短路·澄清追问",
    "guard_clarify_confirm": "Guard短路·澄清反问",
    "guard_clarify_mixed": "Guard短路·澄清混合",
    "guard_end": "Guard短路·会话结束",
    "guard_transfer_human": "Guard短路·转人工",
    "guard_block": "Guard短路·安全拦截",
}

# talker route → 路由路径显示名
_TALKER_ROUTE_LABELS = {
    "kc_rag_session_cache_generated": "语义缓存·会话预生成命中",
    "kc_rag_session_cache_raw": "语义缓存·会话原文命中",
    "kc_rag_global_cache_generated": "语义缓存·全局命中",
    "smart_direct": "Talker·完备直答（检索→判分→生成→质检）",
    "direct": "Talker·完备直答（检索→判分→生成→质检）",
    "kc_rag_cache": "Talker·完备直答（检索→判分→生成→质检）",
    "smart_clarify": "Talker·策略出口·澄清",
    "smart_partial": "Talker·策略出口·部分作答",
    "smart_conditional": "Talker·策略出口·条件作答",
    "smart_verify": "Talker·策略出口·承诺核查",
    "smart_honest": "Talker·策略出口·诚实兜底",
}

# 澄清检测「疑似接近超时线」的启发式阈值（ms）——semantic_timeout 默认 3000ms，
# 计时到 2.5s 以上即接近/撞线，单独计数供报告提示（非精确超时判定）
_CLARIFY_TIMEOUT_HINT_MS = 2500.0

# 时间线阶段的短显示名（紧凑排版用；报告模块表仍用 MODULE_LABELS 全名）
_TIMELINE_LABELS: Dict[str, str] = {
    "embed": "query编码", "retrieval": "检索", "facts_wait": "facts汇合",
    "judge": "判分卡", "queries": "query改写", "supplement": "补召回",
    "gap": "gap判定", "selector": "选择门",
    "resolve": "缺陷判定", "generate": "生成", "quality": "质检",
    "repair": "修复", "merge": "合并门", "cancel_wait": "收尾等待",
}

# 时间线模块的行内功能说明（模块是什么、在链路里做什么——逐行短注）
_TIMELINE_MODULE_DESC: Dict[str, str] = {
    "embed": "query 向量编码",
    "retrieval": "远程知识召回 top-k",
    "facts_wait": "等待 facts 后台抽取任务汇合",
    "judge": "判检索弹药能否完整回答",
    "queries": "补全/指代消解/扩展检索query",
    "supplement": "queries 补检索 KG（闸门模式下首判不完备才出发）",
    "gap": "拆解客户诉求、找知识缺口",
    "selector": "裁剪注入生成侧的知识",
    "resolve": "反思模式缺陷解决判定",
    "generate": "带引证 RAG 生成回复",
    "quality": "回复质检：相关性∥幻觉",
    "repair": "断言级核验→重写→复检",
    "merge": "老链路补召回合并",
    "cancel_wait": "缓存分支胜出后收尾",
}

# 链路骨架（timeline_ctx.chain → 时间线头部一行，交代串并行结构）
_CHAIN_SKELETON = {
    "reflective": "smart 反思链路：检索 → [facts汇合→判分卡 ∥ gap ∥ 选择门]（并行段）"
                  "→ (补检索→复判)* → 生成 → 质检 → 修复",
    "simple": "simple_kc 链路：检索 ∥ query改写 → [首判 ∥ 抢跑生成(旧表) ∥ facts落地]"
              "（并行段）→ 完备守门消费；不完备→补召回→[复判 ∥ 再抢跑∥不完备生成（竞速）]",
}

# 串行段模块（依次进关键路径求和）；并行段三分支另算（facts+判分 / gap / 选择门）
_TIMELINE_SERIAL = ("embed", "retrieval", "resolve", "generate", "quality",
                    "repair", "merge", "cancel_wait")

# facts 汇合等待达到该值即标注「汇合短板」（reflective=判分前汇合；simple=判分后
# 消费点汇合——_note 按链路自动区分）
_FACTS_WAIT_HINT_MS = 2000.0

# 轮耗时直方图固定分桶边界（s，用户指定口径，跨批次恒定，勿动态调整）：
# 14 个区间桶 + 「≥60s」溢出桶，左闭右开 [lo, hi)
_HIST_EDGES_S = (0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 7, 10, 15, 20, 30, 60)


def route_path(debug: Optional[dict]) -> str:
    """轮 debug → 路由路径显示名（用户可见的链路分类，与 debug 字段一一映射）。"""
    if not isinstance(debug, dict) or not debug:
        return "无日志"
    route = str(((debug.get("talker") or {}).get("route")) or "")
    if route in _GUARD_ROUTE_LABELS:
        return _GUARD_ROUTE_LABELS[route]
    if route in _TALKER_ROUTE_LABELS:
        return _TALKER_ROUTE_LABELS[route]
    if route.startswith("guard_"):
        return f"Guard短路·{route[6:]}"
    if route:
        return f"Talker·{route}"
    return "无日志"


def _clarify_latency(debug: dict) -> Optional[float]:
    """clarify 引擎墙钟（AgentResult.latency_ms）：短路轮 payload.clarify 直取，
    放行轮经审计埋点 payload.sub_payloads.clarify.clarify。旧批次无此字段 → None。"""
    pl = (debug.get("guard") or {}).get("payload")
    if not isinstance(pl, dict):
        return None
    for cand in (pl.get("clarify"), (pl.get("sub_payloads") or {}).get("clarify")
                 if isinstance(pl.get("sub_payloads"), dict) else None):
        if isinstance(cand, dict):
            v = cand.get("latency_ms")
            if v is None and isinstance(cand.get("clarify"), dict):
                v = cand["clarify"].get("latency_ms")
            if isinstance(v, (int, float)):
                return round(float(v), 1)
    return None


def _timeline_ctx(debug: dict) -> dict:
    """轮 debug → 时间线重构所需的上下文（骨架形态学：链路/短路/反思轮数/修复处置）。

    只取渲染要用的字段（体量受控，随 stats 持久化到 pipeline_meta.json 可审计）；
    旧批次无这些字段时全空 dict，时间线自然降级为纯模块排版。

    chain（链路识别，决定串并行骨架）：
    - "reflective"：meta.reflective（smart 反思链路，判分∥gap∥选择门 并行段）；
    - "simple"：meta.simple_reflective（simple_kc 链路；第 6/7 步起首判∥抢跑生成∥
      facts落地 并行，形态由 spec_gen 识别）；补检索计时见 supplement 键
      （2026-11-17 起）；
    - ""：无链路标记（旧批次/模板链路）——有 gap/选择门计时则按 reflective 骨架，
      否则按串行展示。

    spec_gen（完备生成抢跑记账，第 6/7 步起；时间线形态识别用）：
    - first_used / facts_changed / first_facts_wait_ms（检索返回 → facts 落地）：
      完备直答两形态——表未变 = 检索 + max(首判, 抢跑生成, facts落地)、
      表变 = 检索 + max(首判, facts落地 + 重发生成)；
    - rejudge_used：经补召回后复判完备（首判/复判未单独计时，judge_ms 为两次合计）；
    - first_fallback=discarded_incomplete：复判仍不完备 → 不完备生成兜底（竞速）。
    """
    tk = debug.get("talker") or {}
    meta = tk.get("meta") if isinstance(tk.get("meta"), dict) else {}
    refl = meta.get("reflective") if isinstance(meta.get("reflective"), dict) else {}
    srefl = (meta.get("simple_reflective")
             if isinstance(meta.get("simple_reflective"), dict) else {})
    specg = meta.get("spec_gen") if isinstance(meta.get("spec_gen"), dict) else {}
    first = specg.get("first") if isinstance(specg.get("first"), dict) else {}
    rej = specg.get("rejudge") if isinstance(specg.get("rejudge"), dict) else {}
    rep = meta.get("repair") if isinstance(meta.get("repair"), dict) else {}
    cs = (meta.get("claim_support")
          if isinstance(meta.get("claim_support"), dict) else {})
    card = meta.get("card") if isinstance(meta.get("card"), dict) else {}
    chain = "reflective" if refl else ("simple" if srefl else "")
    return {
        "blocked": bool(tk.get("blocked")),
        "route": str(tk.get("route") or ""),
        "chain": chain,
        "reflective": ({k: refl.get(k) for k in ("rounds", "retried", "stop")}
                       if refl else {}),
        "simple_reflective": ({**{k: srefl.get(k) for k in ("rounds", "stop")},
                               "n_queries": len(srefl.get("queries") or []),
                               "n_supplement": int(srefl.get("n_supplement") or 0),
                               "wait_time": srefl.get("wait_time"),
                               "queries_discarded": bool(srefl.get("queries_discarded")),
                               "supplement_gated": bool(srefl.get("supplement_gated"))}
                              if srefl else {}),
        "spec_gen": ({"first_used": bool(first.get("used")),
                      "first_fallback": str(first.get("fallback") or ""),
                      "facts_changed": bool(first.get("facts_changed")),
                      "first_facts_wait_ms": first.get("facts_wait_ms"),
                      "rejudge_used": bool(rej.get("used"))}
                     if specg else {}),
        "claim_support": ({k: cs.get(k) for k in ("n_claims", "n_judged", "mode")}
                          if cs else {}),
        "repair": ({k: rep.get(k) for k in ("attempted", "ok", "mode", "trigger",
                                            "n_kept", "n_deleted", "gate")}
                   if rep else {}),
        "card_complete": card.get("is_complete"),
    }


def extract_turn_perf(debug: Optional[dict]) -> Dict[str, Any]:
    """轮 debug → 规范化时延 dict（旧埋点仅 duration，其余键为 None/{}）。

    返回键：duration_ms / guard_ms / talker_ms / clarify_detect_ms / route_path /
    modules（meta.timing 原样）/ guard_parallel（ParallelGuard 分路耗时，可缺）/
    timeline_ctx（时间线重构上下文，render_turn_timeline 消费）/
    llm_usage（meta.llm_usage：模块→{calls,in_tok,out_tok,model}，新埋点批次才有）/
    prompt_chars（生成 prompt 字符数，旧批次输入 token 估算用）。
    """
    empty = {"duration_ms": None, "guard_ms": None, "talker_ms": None,
             "clarify_detect_ms": None, "route_path": "无日志",
             "modules": {}, "guard_parallel": {}, "timeline_ctx": {},
             "llm_usage": {}, "prompt_chars": None}
    if not isinstance(debug, dict) or not debug:
        return empty
    g = debug.get("guard") or {}
    tk = debug.get("talker") or {}
    meta = tk.get("meta") if isinstance(tk.get("meta"), dict) else {}
    timing = meta.get("timing") if isinstance(meta.get("timing"), dict) else {}
    parallel = {}
    pl = g.get("payload") if isinstance(g.get("payload"), dict) else {}
    if isinstance(pl.get("parallel_ms"), dict):
        parallel = {str(k): v for k, v in pl["parallel_ms"].items()
                    if isinstance(v, (int, float))}
    llm_usage = meta.get("llm_usage") if isinstance(meta.get("llm_usage"), dict) else {}
    prompt = meta.get("prompt")
    return {
        "duration_ms": _num(debug.get("duration_ms")),
        "guard_ms": _num(g.get("ms")),
        "talker_ms": _num(tk.get("ms")),
        "clarify_detect_ms": _clarify_latency(debug),
        "route_path": route_path(debug),
        "modules": dict(timing),
        "guard_parallel": parallel,
        "timeline_ctx": _timeline_ctx(debug),
        "llm_usage": dict(llm_usage),
        "prompt_chars": len(prompt) if isinstance(prompt, str) and prompt else None,
    }


def _num(v: Any) -> Optional[float]:
    return round(float(v), 1) if isinstance(v, (int, float)) else None


# ══════════════════════════════════════════════════════════════════════
# 统计原语：分位数（线性插值）/ 分布摘要 / 直方图（左闭右开）
# ══════════════════════════════════════════════════════════════════════

def percentile(values: List[float], p: float) -> Optional[float]:
    """线性插值分位数（k=(n-1)*p；空列表 → None；单点直接返回）。"""
    if not values:
        return None
    s = sorted(float(v) for v in values)
    if len(s) == 1:
        return round(s[0], 1)
    k = (len(s) - 1) * p / 100.0
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return round(s[int(k)], 1)
    return round(s[f] + (s[c] - s[f]) * (k - f), 1)


def dist(values: Iterable[float]) -> Dict[str, Any]:
    """ms 序列 → 分布摘要（mean/p50/p80/p90/p95/p99/max/min；空 → n=0 其余 None）。"""
    v = [float(x) for x in values if isinstance(x, (int, float))]
    if not v:
        return {"n": 0, "mean": None, "p50": None, "p80": None, "p90": None,
                "p95": None, "p99": None, "max": None, "min": None}
    return {
        "n": len(v),
        "mean": round(sum(v) / len(v), 1),
        "p50": percentile(v, 50), "p80": percentile(v, 80),
        "p90": percentile(v, 90), "p95": percentile(v, 95), "p99": percentile(v, 99),
        "max": round(max(v), 1), "min": round(min(v), 1),
    }


def histogram(values: Iterable[float]) -> Dict[str, Any]:
    """ms 序列 → 频率分布（固定区间分桶，左闭右开 [lo,hi)；含 ASCII bar 字段）。

    桶边界固定（_HIST_EDGES_S，用户指定口径）：0~0.5s、0.5~1s、1~1.5s、1.5~2s、
    2~2.5s、2.5~3s、3~4s、4~5s、5~7s、7~10s、10~15s、15~20s、20~30s、30~60s，
    超出全进溢出桶「≥60s」——不做动态区间，跨批次对比口径恒定。
    返回 {bins: [{label, lo, hi, n, pct, bar}], overflow: {…}|None}。
    """
    v = [float(x) for x in values if isinstance(x, (int, float))]
    n = len(v)
    if not n:
        return {"bins": [], "overflow": None}
    bins = []
    lo = 0.0
    for hi_s in _HIST_EDGES_S:
        hi = hi_s * 1000.0
        cnt = sum(1 for x in v if lo <= x < hi)
        bins.append({
            "label": f"{lo / 1000:g}~{hi_s:g}s",
            "lo": lo, "hi": hi, "n": cnt,
            "pct": round(cnt / n, 4),
            "bar": _bar(cnt, n),
        })
        lo = hi
    overflow_ms = _HIST_EDGES_S[-1] * 1000.0
    overflow_n = sum(1 for x in v if x >= overflow_ms)
    overflow = None
    if overflow_n:
        overflow = {
            "label": "≥60s", "lo": overflow_ms, "hi": None,
            "n": overflow_n, "pct": round(overflow_n / n, 4),
            "bar": _bar(overflow_n, n),
        }
    return {"bins": bins, "overflow": overflow}


def _bar(cnt: int, total: int, width: int = 24) -> str:
    """频率条（█ 重复，宽度按占比缩放；至少 1 格）。"""
    if total <= 0 or cnt <= 0:
        return ""
    return "█" * max(1, round(width * cnt / total))


# ══════════════════════════════════════════════════════════════════════
# 批次级统计（step3 报告与 pipeline_meta 的权威数据源）
# ══════════════════════════════════════════════════════════════════════

def _module_values(perfs: List[dict], key: str) -> List[float]:
    """全部轮的某模块耗时序列（timing 键名 = key，值类型过滤）。"""
    out = []
    for p in perfs:
        v = p["modules"].get(f"{key}_ms")
        if isinstance(v, (int, float)):
            out.append(float(v))
    return out


def _module_calls(perfs: List[dict], key: str) -> int:
    return sum(int(p["modules"].get(f"{key}_calls") or 0) for p in perfs)


def top_modules_str(perf: dict, top: int = 3) -> str:
    """单轮的主要耗时模块（降序 top N，报告慢轮列表用）：「生成2.1s/判分1.3s」。

    仅统计编排侧 meta.timing 模块；澄清检测不计入——它已在别处单独展示
    （_turn_latency_line 的 guard 括号、批次模块表的 clarify_detect 行），避免重复。
    """
    items = []
    for k in ("retrieval", "judge", "queries", "supplement", "gap", "generate",
              "quality", "repair", "selector", "embed", "facts_wait", "resolve",
              "merge", "cancel_wait"):
        v = perf["modules"].get(f"{k}_ms")
        if isinstance(v, (int, float)) and v >= 100:
            items.append((float(v), k))
    items.sort(reverse=True)
    return "/".join(f"{k} {_v / 1000:.1f}s" for _v, k in items[:top])


def _tok_fmt(n) -> str:
    """token 数格式化：None/≤0 → —；<1000 → 原数；≥1000 → 1.2k。"""
    if not isinstance(n, (int, float)) or n <= 0:
        return "—"
    return f"{n / 1000:.1f}k" if n >= 1000 else f"{int(n)}"


# 反思链路终态（stop）的人类可读解释
_REFLECT_STOP_GLOSS = {
    "complete_main": "首轮判分即完备", "complete_reflect": "补召回后复判完备",
    "incomplete_gen": "复判仍不完备，输出不完备生成回复",
    "timeout": "不完备生成超时，转人工",
    "complete_rejudge": "补检索后二次判分完备", "complete_gap_eval": "gap 评估判完备",
    "complete_gap_complete": "gap 补全判定完备",
    "exhausted": "补检索轮次耗尽仍不完备", "no_query": "判分卡未给补检索query",
    "no_gap": "未发现知识缺口", "no_judge": "未装配判分卡",
}


def render_turn_timeline(perf: dict, bar_width: int = 34,
                         model_map: Optional[dict] = None) -> str:
    """单轮时间线（ASCII，多行；数据驱动降级）：guard∥talker 框架层 + Talker 内部阶段。

    **逻辑重构口径**（模块计时是累计值、非起止时间戳，按链路已知骨架排相）：
    - 框架层：guard 与 talker **同刻并行发起**（agent.py 两个 create_task；guard
      短路→取消 talker，PASS→等 talker），用户等待 ≈ 慢的一路；短路轮 talker 被取消，
      其耗时是被浪费的并行工作量而非用户等待；
    - 链路骨架见 _CHAIN_SKELETON（timeline_ctx.chain 自动识别：reflective 有并行段
      [facts汇合→判分卡 ∥ gap ∥ 选择门]；simple 第 6/7 步起首判∥抢跑生成∥facts落地
      并行——形态由 timeline_ctx.spec_gen 识别，旧批次（无 spec_gen）按串行展示）；
    - **×N 语义**：模块值为该模块 N 次调用的墙钟**合计**（`2.86s×2` 即两次共 2.86s、
      均 1.43s/次，**不是** 2.86×2=5.72s）；×1 = 单次请求耗时（≈模型推理+网络往返）；
      质检的 ×2 = 相关性×1∥幻觉×1 两道**并行**，值≈并行段墙钟（两道较大者，非求和）；
    - **模型与 token**：新埋点批次（llm_usage）展示每次请求的模型与输入/输出 token；
      旧批次退回 config 静态模型映射（model_map），生成侧另按 prompt 字符数估 token
      （1字符≈0.7tok，估算口径非计费值）；
    - **本轮实况**：检索反思修正（判不完备→补检索→复判）与生成反思修正（质检判坏
      →断言级重写→复检）的轮数与结果，逐 case 标注；
    - **总耗时构成**（尾部显式加法）：整轮 = max(guard, talker) + 残差；
      talker ≈ 串行段 Σ + 并行段 max + 残差（reflective）/ simple 链路按 spec_gen
      形态分解（完备直答 max(首判, 抢跑生成, facts落地)、复判完备含并行遮蔽项、
      不完备兜底按竞速余量——见模块 docstring，s8d 批 325 轮逐轮验证误差中位 ≤2ms）。

    降级：无模块埋点（旧批次/模板链路/短路轮）→ 仅框架层两行 + 提示。
    """
    m = perf.get("modules") or {}
    ctx = perf.get("timeline_ctx") or {}
    dur, g, tk = perf.get("duration_ms"), perf.get("guard_ms"), perf.get("talker_ms")
    ref = tk if isinstance(tk, (int, float)) else (dur if isinstance(dur, (int, float)) else 0)
    blocked = bool(ctx.get("blocked"))
    chain = str(ctx.get("chain") or "")
    llm_usage = perf.get("llm_usage") or {}

    def s(ms) -> str:
        return f"{ms / 1000:.2f}s" if isinstance(ms, (int, float)) else "—"

    def bar(ms) -> str:
        if not ref or not isinstance(ms, (int, float)) or ms <= 0:
            return ""
        return "█" * max(1, round(bar_width * ms / ref))

    out: List[str] = []
    if g is None and tk is None and not m:
        return ""                      # 零数据轮（无 debug）：无时间线可画
    # 框架层：guard 与 talker 同刻 create_task 并行（agent.py），标注瓶颈与快路
    if g is not None:
        if blocked:
            tag = "← 短路出口（用户实际等待；Talker 被取消）"
        elif isinstance(g, (int, float)) and isinstance(tk, (int, float)) and g < tk:
            tag = (f"∥ 与 Talker 完全并行（同刻发起）；本路快→非瓶颈"
                   f"（快 {s(tk - g)}，完成后用户只等 Talker）")
        else:
            tag = "∥ 与 Talker 完全并行（同刻发起；PASS 后等 Talker，短路则取消之）"
        out.append((f"guard  {s(g):>7} {bar(g)} {tag}").rstrip())
    if tk is not None:
        if blocked:
            zombie = (isinstance(g, (int, float)) and g > 0 and tk > 2 * g)
            tag = ("被取消（并行浪费，非用户等待）"
                   + (" ⚠ 仍跑满全程＝僵尸轮特征（取消泄漏）" if zombie else ""))
        elif isinstance(g, (int, float)) and g < tk:
            tag = f"← 瓶颈：慢的一路（比 guard 慢 {s(tk - g)}），用户等待全程在本路"
        else:
            tag = "← 慢的一路（用户等待主体）"
        out.append((f"talker {s(tk):>7} {bar(tk)} {tag}").rstrip())
    if not m:
        out.append("（无模块埋点：旧批次/模板链路/短路轮，仅框架层计时）")
        return "\n".join(out)

    refl = ctx.get("reflective") or {}
    srefl = ctx.get("simple_reflective") or {}
    rep = ctx.get("repair") or {}
    cs = ctx.get("claim_support") or {}
    rounds = int(refl.get("rounds") or srefl.get("rounds") or 0)

    # ── 值 + 请求次数/类型/模型/token 括注（回答「耗时为什么这么多」）──
    def _val(k: str) -> str:
        v, c = m.get(f"{k}_ms"), m.get(f"{k}_calls")
        base = s(v)
        if k in ("retrieval", "supplement"):   # 检索走远程服务，非 LLM
            if isinstance(c, (int, float)) and c:
                n = int(c)
                if n > 1 and isinstance(v, (int, float)):
                    return f"{base}（{n}次检索服务调用合计，均{v / c / 1000:.2f}s/次）"
                return f"{base}（{n}次检索服务调用）"
            return base
        if not isinstance(c, (int, float)) or not c:
            return base
        n = int(c)
        u = llm_usage.get(k) or {}
        model = u.get("model") or (model_map or {}).get(k) or ""
        tok = ""
        if u:
            per = u.get("calls") or n
            in_per = (u.get("in_tok") or 0) / max(1, per)
            out_per = (u.get("out_tok") or 0) / max(1, per)
            tok = f"，输入~{_tok_fmt(in_per)}"
            tok += (f"/输出~{_tok_fmt(out_per)}" if isinstance(out_per, (int, float))
                    and out_per > 0 else "")
            tok += " tok/次" if n > 1 else " tok"
        elif k == "generate" and n == 1 and perf.get("prompt_chars"):
            ch = perf["prompt_chars"]   # 旧批次：按 prompt 字符估算（非计费口径）
            tok = f"，输入≈{ch}字符≈{int(ch * 0.7)} tok（估）"
        model_txt = f"，模型={model}" if model else ""
        if k == "quality":
            head = (f"{base}（2道并行：相关性×1∥幻觉×1，值≈较大者"
                    if n == 2 else f"{base}（{n}道并行")
            per_tok = tok.replace("/次", "/道") if n > 1 else tok
            return head + model_txt + per_tok + "）"
        per = f"，均{v / c / 1000:.2f}s/次" if (n > 1 and isinstance(v, (int, float))) else ""
        head = (f"{base}（{n}次LLM请求合计{per}" if n > 1 else f"{base}（{n}次LLM请求")
        return head + model_txt + tok + "）"

    def _note(k: str) -> str:
        if k == "retrieval":
            if chain == "simple":
                # 实际补检索次数优先；旧批次无 n_supplement 时回退 queries 条数
                nq = int(srefl.get("n_supplement") or srefl.get("n_queries") or 0)
                if rounds:
                    if isinstance(m.get("supplement_ms"), (int, float)):
                        return f"仅主检索计时；补检索 {nq} 次见 supplement 行"
                    return f"仅主检索计时；补检索 {nq} 次未单独计时（计入残差）"
                return ""
            if refl.get("rounds"):
                return f"含反思补检索 {refl['rounds']} 轮（累计值）"
        if k == "facts_wait":
            fw = m.get("facts_wait_ms")
            if isinstance(fw, (int, float)) and fw >= _FACTS_WAIT_HINT_MS:
                if chain == "simple":
                    return "⚠ 判分后汇合等待（facts 后台任务完成晚于判分，短板暴露）"
                return "⚠ 判分前等待（facts 后台任务汇合短板）"
        if k == "judge" and isinstance(m.get("judge_calls"), (int, float)) \
                and int(m["judge_calls"]) > 1:
            if chain == "simple" and ctx.get("spec_gen"):
                peer = "不完备生成" if simple_shape == "incomplete" else "抢跑生成"
                return (f"×N=首轮判不完备→补召回→复判的累计"
                        f"（两次互不重叠；复判与{peer}并行发起）")
            return "×N=首轮判不完备→补检索→复判的累计（两次发生在不同时段，墙钟上串行叠加）"
        if k == "queries":
            if (srefl.get("stop") == "complete_main"
                    and isinstance(m.get("queries_ms"), (int, float))
                    and m["queries_ms"] > 0):
                if srefl.get("supplement_gated"):
                    return "→ 首判完备即弃（闸门已拦下补召回，KG 零调用）"
                return "→ 首判完备即弃（浪费工作量）"
            if srefl.get("rounds"):
                if isinstance(m.get("supplement_ms"), (int, float)):
                    return "→ 已发起补召回（耗时见 supplement 行）"
                return "→ 已发起补召回（补检索耗时计入残差）"
            if srefl.get("n_queries"):
                return "→ queries 仅原 query（上下文已自足），不重复召回"
        if k == "gap":
            if (refl.get("stop") == "complete_main"
                    and isinstance(m.get("gap_ms"), (int, float)) and m["gap_ms"] > 0):
                return "→ 主判分完备即弃（浪费工作量）"
            if refl.get("rounds"):
                return f"（拆解+复判，反思 {refl['rounds']} 轮）"
        if k == "quality" and m.get("quality_calls") == 2:
            return "两道同时发起：相关性判「答非所问」、幻觉判「无据编造」"
        if k == "repair" and rep:
            if rep.get("attempted"):
                verdict = "重写过复检" if rep.get("ok") else "复检未过→兜底"
                return (f"（{rep.get('trigger') or '?'}触发，"
                        f"keep{rep.get('n_kept')}/删{rep.get('n_deleted')}，{verdict}）")
            return f"（未重写：{rep.get('gate') or rep.get('mode') or 'skip'}）"
        return ""

    def _ann(k: str) -> str:
        parts = [p for p in (_TIMELINE_MODULE_DESC.get(k, ""), _note(k)) if p]
        return f"（{'；'.join(parts)}）" if parts else ""

    # ── 本轮实况：检索反思修正 / 生成反思修正（有没有修、哪种、结果）──
    def _gloss(stop) -> str:
        return _REFLECT_STOP_GLOSS.get(str(stop or ""), str(stop or "—"))

    live: List[str] = []
    if chain == "simple":
        nq = int(srefl.get("n_supplement") or srefl.get("n_queries") or 0)
        if rounds:
            done = "复判完备" if srefl.get("stop") == "complete_reflect" else "复判仍不完备"
            live.append(f"检索反思修正 {rounds} 轮：KC判不完备→按queries补召回 "
                        f"{nq} 次→{done}（终态：{_gloss(srefl.get('stop'))}）")
        elif srefl.get("stop") == "complete_main":
            if srefl.get("supplement_gated"):
                live.append("无检索反思修正（首判即完备；补召回被闸门拦下，KG 零调用）")
            elif srefl.get("queries_discarded") and nq:
                live.append(f"无检索反思修正（首判即完备；queries/补召回已执行 {nq} 次但被丢弃）")
            elif srefl.get("queries_discarded") and srefl.get("queries"):
                live.append("无检索反思修正（首判即完备；queries 已产出被丢弃，补召回未完成）")
            else:
                live.append("无检索反思修正（判分卡首轮即完备）")
        else:
            live.append("无补召回（queries 仅原 query，上下文已自足）→ 直接复判∥生成")
    elif chain == "reflective":
        if rounds:
            live.append(f"检索反思修正 {rounds} 轮：主判分判不完备→按 gap 缺口补检索"
                        f"→二次判分（终态：{_gloss(refl.get('stop'))}）")
        else:
            live.append("无检索反思修正（主判分首轮即完备）")
    if rep:
        if rep.get("attempted"):
            verdict = "重写版过复检" if rep.get("ok") else "复检未过→兜底话术"
            req = ""
            n_claims = cs.get("n_claims")
            if isinstance(n_claims, (int, float)) and n_claims:
                nj = (cs.get("n_judged") if isinstance(cs.get("n_judged"), (int, float))
                      else n_claims)
                per = 2 if "+" in str(cs.get("mode") or "") else 1
                n_req = 1 + int(nj) * per + 1 + 2    # 拆句+逐条判+重写+复检2道
                req = (f"，LLM请求≈1拆句+{int(nj) * per}逐条判"
                       f"+1重写+2复检={n_req}次")
            live.append(f"生成反思修正：{rep.get('trigger') or '?'}触发→断言级核验→重写"
                        f"→{verdict}（keep{rep.get('n_kept')}/删{rep.get('n_deleted')}{req}）")
        else:
            live.append(f"生成反思修正：断言级核验后未重写"
                        f"（{rep.get('gate') or rep.get('mode') or 'skip'}）")
    else:
        route = str(ctx.get("route") or "")
        if route == "simple_incomplete":
            live.append("无生成反思修正（simple_incomplete 出口不做质检/修复）")
        elif route.startswith("smart_") and route != "smart_direct":
            live.append("无生成反思修正（策略出口不做质检）")
        elif "quality_ms" in m:
            live.append("无生成反思修正（质检通过，未触发）")
        else:
            live.append("无生成反思修正")
    if live:
        out += ["", "本轮实况: " + "；".join(live[:1])]
        for line in live[1:]:
            out.append("         " + line)

    out += ["", f"Talker 内部（{_CHAIN_SKELETON.get(chain, '链路未知：按串行展示')}）:"]

    order = ["embed", "retrieval", "facts_wait", "judge", "queries", "supplement",
             "gap", "selector", "resolve", "generate", "quality", "repair",
             "merge", "cancel_wait"]
    present = [k for k in order if f"{k}_ms" in m]
    # 并行段仅 reflective 骨架（或带 gap/选择门计时的无名链路）存在；
    # simple 链路（第 6/7 步起）另有自己的并行段，按 spec_gen 形态渲染
    use_par = (chain != "simple"
               and any(f"{k}_ms" in m for k in ("judge", "gap", "selector")))

    # simple 链路形态（spec_gen 记账，第 6/7 步起；None = 无记账 → 串行骨架）：
    # direct=首判即完备·表未变 / changed=首判即完备·表变重发 / rejudge=补召回后
    # 复判完备 / incomplete=复判仍不完备·不完备生成兜底（与复判竞速）
    sg = ctx.get("spec_gen") or {}
    fw_first = sg.get("first_facts_wait_ms")
    fw_first = float(fw_first) if isinstance(fw_first, (int, float)) else None
    if sg.get("rejudge_used"):
        simple_shape = "rejudge"
    elif sg.get("first_used"):
        simple_shape = "changed" if sg.get("facts_changed") else "direct"
    elif (sg.get("first_fallback") == "discarded_incomplete"
          or str(ctx.get("route") or "") == "simple_incomplete"):
        simple_shape = "incomplete"
    else:
        simple_shape = None

    def _stage_line(conn: str, k: str) -> str:
        return f" {conn} {_TIMELINE_LABELS[k]} {_val(k)} {bar(m.get(f'{k}_ms'))} {_ann(k)}".rstrip()

    # 并行段支路（reflective 骨架）：facts汇合→判分卡 ∥ gap ∥ 选择门，各计各的
    branches: List[tuple] = []          # (支路名, 支路墙钟, 行正文)
    if use_par:
        if "judge" in present:
            fw = float(m.get("facts_wait_ms") or 0) if "facts_wait" in present else None
            name = "facts汇合→判分卡" if fw is not None else "判分卡"
            wall = float(m["judge_ms"]) + (fw or 0)
            if fw is not None:
                fw_note = _note("facts_wait")
                fw_txt = (f"facts汇合 {fw / 1000:.2f}s"
                          + (f"（{fw_note}）" if fw_note else "") + " + ")
            else:
                fw_txt = ""
            branches.append((name, wall,
                             f"{fw_txt}判分卡 {_val('judge')} "
                             f"{bar(m.get('judge_ms'))} {_ann('judge')}"))
        if "gap" in present:
            branches.append(("gap判定", float(m["gap_ms"]),
                             f"gap判定 {_val('gap')} "
                             f"{bar(m.get('gap_ms'))} {_ann('gap')}"))
        if "selector" in present:
            branches.append(("选择门", float(m["selector_ms"]),
                             f"选择门 {_val('selector')} "
                             f"{bar(m.get('selector_ms'))} {_ann('selector')}"))

    if use_par:
        pre = [k for k in ("embed", "retrieval") if f"{k}_ms" in m]
        post = [k for k in ("resolve", "generate", "quality", "repair", "merge",
                            "cancel_wait") if f"{k}_ms" in m]
        for k in pre:
            out.append(_stage_line("├─", k))
        out.append(" ├─ 并行段（以下支路同时发起，墙钟≈最慢支路）:")
        marks = "①②③④"
        for i, (_, _, body) in enumerate(branches):
            conn = "└" if i == len(branches) - 1 else "├"
            out.append(f" │   {conn}{marks[i]} {body}".rstrip())
        wall_txt = " ∥ ".join(
            f"{marks[i]}{name} {wall / 1000:.2f}s"
            for i, (name, wall, _) in enumerate(branches))
        winner = max(branches, key=lambda b: b[1])
        wmark = marks[branches.index(winner)]
        out.append(f" │   → 并行段 wall = max({wall_txt}) = "
                   f"{winner[1] / 1000:.2f}s（瓶颈={wmark}{winner[0]}）")
        for i, k in enumerate(post):
            out.append(_stage_line("└─" if i == len(post) - 1 else "├─", k))
    else:
        # simple/未知链路：串行前缀（embed/检索）+ 按 spec_gen 形态的并行段
        for k in ("embed", "retrieval"):
            if f"{k}_ms" in m:
                out.append(_stage_line("├─", k))
        marks = "①②③④"
        if simple_shape in ("direct", "changed"):
            # 完备直答：检索返回后 [首判 ∥ 抢跑生成 ∥ facts落地] 并行
            br: List[tuple] = []          # (支路名, 支路墙钟|None, 行正文)
            if "judge" in present:
                br.append(("判分卡", float(m["judge_ms"]),
                           f"判分卡 {_val('judge')} {bar(m.get('judge_ms'))} {_ann('judge')}"))
            if "generate" in present:
                if simple_shape == "changed" and fw_first is not None:
                    wall2 = fw_first + float(m["generate_ms"])
                    br.append(("facts落地+重发生成", wall2,
                               f"facts落地 {fw_first / 1000:.2f}s + 重发生成 {_val('generate')}"
                               f"（表变了：旧表首发被取消，重发从新表落地起算）"
                               f" {bar(wall2)}"))
                else:
                    br.append(("抢跑生成", float(m["generate_ms"]),
                               f"抢跑生成 {_val('generate')}（不等 facts、旧表起跑）"
                               f" {bar(m.get('generate_ms'))}"))
            if simple_shape == "direct" and fw_first is not None:
                br.append(("facts落地", fw_first,
                           f"facts落地 {fw_first / 1000:.2f}s"
                           f"（表更新后台任务，从检索返回起算）{bar(fw_first)}"))
            if "queries" in present:
                br.append(("query改写", None,
                           f"query改写 {_val('queries')} {bar(m.get('queries_ms'))}"
                           f" {_ann('queries')}（并行支路：首判完备即在途取消，"
                           f"不进关键路径）"))
            out.append(" ├─ 并行段（检索返回后同时发起，墙钟≈最慢支路）:")
            for i, (_, _, body) in enumerate(br):
                conn = "└" if i == len(br) - 1 else "├"
                out.append(f" │   {conn}{marks[i]} {body}".rstrip())
            walls = [(i, nm, w) for i, (nm, w, _) in enumerate(br)
                     if w is not None]
            if walls:
                wtxt = " ∥ ".join(f"{marks[i]}{nm} {w / 1000:.2f}s"
                                  for i, nm, w in walls)
                wi, wnm, wv = max(walls, key=lambda x: x[2])
                out.append(f" │   → 并行段 wall = max({wtxt}) = {wv / 1000:.2f}s"
                           f"（瓶颈={marks[wi]}{wnm}）")
            post = [k for k in ("resolve", "quality", "repair", "merge", "cancel_wait")
                    if isinstance(m.get(f"{k}_ms"), (int, float))
                    and float(m[f"{k}_ms"]) > 0]
            for i, k in enumerate(post):
                out.append(_stage_line("└─" if i == len(post) - 1 else "├─", k))
        elif simple_shape in ("rejudge", "incomplete"):
            # 补召回链：首判不完备 → 补召回 → [复判 ∥ 再抢跑/不完备生成（竞速）]
            bodies: List[str] = []
            if "queries" in present:
                bodies.append(_stage_line("", "queries").strip()
                              + "（与检索/首判并行发起）")
            if "judge" in present:
                bodies.append(f"判分卡 {_val('judge')} {bar(m.get('judge_ms'))}"
                              f" {_ann('judge')}".rstrip())
            if "supplement" in present:
                bodies.append(_stage_line("", "supplement").strip()
                              + "（出发晚点=等首判确认不完备）")
            if "generate" in present:
                if simple_shape == "rejudge":
                    tail = "（与复判并行发起、复判被遮蔽——见总耗时构成）"
                else:
                    tail = ("（不完备生成：与复判同时起跑、按 wait_time 预算竞速；"
                            "值=复判完成后的剩余等待）")
                bodies.append(f"生成 {_val('generate')} {bar(m.get('generate_ms'))}"
                              f" {tail}".rstrip())
            for k in ("resolve", "quality", "repair", "merge", "cancel_wait"):
                v = m.get(f"{k}_ms")
                if isinstance(v, (int, float)) and v > 0:
                    bodies.append(_stage_line("", k).strip())
            for i, body in enumerate(bodies):
                out.append(f" {'└─' if i == len(bodies) - 1 else '├─'} {body}".rstrip())
        else:
            # 旧批次/无 spec 记账：串行骨架（关闭的质检等 0 值尾段不占行）
            tail_keys = ("resolve", "quality", "repair", "merge", "cancel_wait")
            vis = [k for k in present
                   if not (k in tail_keys
                           and (not isinstance(m.get(f"{k}_ms"), (int, float))
                                or float(m[f"{k}_ms"]) <= 0))]
            for i, k in enumerate(vis):
                out.append(_stage_line("└─" if i == len(vis) - 1 else "├─", k))

    # 对账：Σ模块 vs talker（并行段各计各的，Σ≥talker 属预期）
    total_mods = sum(float(v) for v in (m.get(f"{k}_ms") for k in present)
                     if isinstance(v, (int, float)))
    if isinstance(ref, (int, float)) and ref:
        out += ["",
                f"Σ模块 {total_mods / 1000:.2f}s vs talker {s(tk)}"
                f"（并行段各计各的，Σ 可大于总耗时；构成关系见下方「总耗时构成」）"]

    # ── 总耗时构成（显式加法：整轮怎么由各模块加出来）──
    comp: List[str] = ["总耗时构成（加法）:"]
    if isinstance(dur, (int, float)) and (g is not None or tk is not None):
        gm = g if isinstance(g, (int, float)) else None
        tm = tk if isinstance(tk, (int, float)) else None
        mx = max(x for x in (gm, tm) if x is not None)
        res = round((dur - mx) / 1000, 2) + 0.0
        slow = "guard" if (tm is None or (gm is not None and gm >= tm)) else "talker"
        fast_note = ""
        if gm is not None and tm is not None:
            fast, fv = ("guard", gm) if tm >= gm else ("talker", tm)
            fast_note = (f"；快的一路 {fast} {s(fv)} 先完成，不增加用户等待")
        comp.append(f"  整轮 {dur / 1000:.2f}s = max(guard {s(gm)} ∥ talker {s(tm)})"
                    f" + 残差 {res:.2f}s"
                    f"（guard 与 talker 同刻并行发起，用户等待=慢的一路 {slow}{fast_note}）")
    if isinstance(tk, (int, float)):
        if branches:
            marks = "①②③④"
            serial_keys = [k for k in _TIMELINE_SERIAL if f"{k}_ms" in m]
            serial = sum(float(m[f"{k}_ms"]) for k in serial_keys)
            serial_txt = "+".join(f"{_TIMELINE_LABELS[k]}"
                                  f"{float(m[f'{k}_ms']) / 1000:.2f}" for k in serial_keys)
            winner = max(branches, key=lambda b: b[1])
            wmark = marks[branches.index(winner)]
            est = serial + winner[1]
            comp.append(f"  talker {s(tk)} ≈ 串行段Σ {serial / 1000:.2f}s"
                        f"（{serial_txt}）+ 并行段max {winner[1] / 1000:.2f}s"
                        f"（{wmark}{winner[0]}支路）+ 残差 {(tk - est) / 1000:.2f}s"
                        f"（调度开销/计时缺口；判分×N 时并行段取累计值为近似）")
        elif simple_shape in ("direct", "changed") and "retrieval_ms" in m \
                and ("judge_ms" in m or "generate_ms" in m):
            # 完备直答：检索 + max(首判 ∥ 抢跑生成 ∥ facts落地)（表变=落地+重发）
            r = float(m["retrieval_ms"])
            segs: List[tuple] = []
            if "judge_ms" in m:
                segs.append(("判分", float(m["judge_ms"])))
            if "generate_ms" in m:
                if simple_shape == "changed" and fw_first is not None:
                    segs.append(("facts落地+重发生成",
                                 fw_first + float(m["generate_ms"])))
                else:
                    segs.append(("抢跑生成", float(m["generate_ms"])))
            if simple_shape == "direct" and fw_first is not None:
                segs.append(("facts落地", fw_first))
            wall = max(w for _, w in segs)
            est = r + wall
            stxt = " ∥ ".join(f"{nm} {w / 1000:.2f}s" for nm, w in segs)
            comp.append(f"  talker {s(tk)} ≈ 检索 {r / 1000:.2f}s"
                        f" + 并行段max {wall / 1000:.2f}s（max({stxt})，"
                        f"检索返回后同时发起、墙钟=最慢一路）"
                        f" + 残差 {(tk - est) / 1000:.2f}s（调度开销）")
        elif simple_shape == "rejudge" and "retrieval_ms" in m:
            # 复判完备：检索 + 首判 + 补召回 + max(复判, 抢跑生成)；复判未单独计时
            # （judge_ms=两次合计），与关键路径并行的复判被生成遮蔽 → 恒等式反解
            r = float(m["retrieval_ms"])
            j = float(m.get("judge_ms") or 0)
            gen = float(m.get("generate_ms") or 0)
            sp = float(m["supplement_ms"]) if "supplement_ms" in m else 0.0
            terms = [f"检索 {r / 1000:.2f}s",
                     f"判分×2 {j / 1000:.2f}s（首判/复判未单独计时，两次合计）"]
            if "supplement_ms" in m:
                terms.append(f"补召回 {sp / 1000:.2f}s")
            terms.append(f"抢跑生成 {gen / 1000:.2f}s")
            ov = (r + j + sp + gen) - tk
            tail = (f" − 并行遮蔽 {ov / 1000:.2f}s（复判与抢跑生成并行发起，"
                    f"较快一路被遮蔽、不进关键路径）" if ov >= 0 else
                    f" + 残差 {-ov / 1000:.2f}s（补召回出发需等 query改写产出的汇合差等）")
            comp.append(f"  talker {s(tk)} ≈ {' + '.join(terms)}{tail}")
        elif simple_shape == "incomplete" and "retrieval_ms" in m:
            # 不完备兜底：检索 + 判分×2 + 补召回 + 生成余量（与复判竞速）
            r = float(m["retrieval_ms"])
            j = float(m.get("judge_ms") or 0)
            gen = float(m.get("generate_ms") or 0)
            sp = float(m["supplement_ms"]) if "supplement_ms" in m else 0.0
            terms = [f"检索 {r / 1000:.2f}s", f"判分×2 {j / 1000:.2f}s"]
            if "supplement_ms" in m:
                terms.append(f"补召回 {sp / 1000:.2f}s")
            terms.append(f"生成余量 {gen / 1000:.2f}s（不完备生成与复判同时起跑、"
                         f"按 wait_time 预算竞速；生成值=复判完成后的剩余等待）")
            est = r + j + sp + gen
            res_note = "调度开销/竞速截断差"
            if chain == "simple" and rounds and "supplement_ms" not in m:
                res_note += "；含未计时的补检索"
            comp.append(f"  talker {s(tk)} ≈ {' + '.join(terms)}"
                        f" + 残差 {(tk - est) / 1000:.2f}s（{res_note}）")
        else:
            # 旧批次/无 spec 记账：串行段求和（query改写并行、不计入）
            serial_keys = [k for k in ("embed", "retrieval", "judge", "supplement",
                                       "facts_wait", "generate", "quality", "repair",
                                       "resolve", "merge", "cancel_wait")
                           if f"{k}_ms" in m]
            serial = sum(float(m[f"{k}_ms"]) for k in serial_keys
                         if isinstance(m[f"{k}_ms"], (int, float)))
            serial_txt = "+".join(f"{_TIMELINE_LABELS[k]}"
                                  f"{float(m[f'{k}_ms']) / 1000:.2f}" for k in serial_keys)
            res = round((tk - serial) / 1000, 2) + 0.0    # +0.0 归一 -0.0
            parts = ["调度开销"]
            if "queries_ms" in m:
                parts.append(f"并行支路遮蔽：query改写"
                             f" {float(m['queries_ms']) / 1000:.2f}s（与检索/判分并行）")
            if chain == "simple" and rounds and "supplement_ms" not in m:
                parts.append("未计时的补检索")
            comp.append(f"  talker {s(tk)} ≈ 串行段Σ {serial / 1000:.2f}s"
                        f"（{serial_txt}）+ 残差 {res:.2f}s（{'；'.join(parts)}）")
    out += [""] + comp
    out += ["",
            "读法: 模块值=N 次调用墙钟合计（×1=单次请求耗时≈模型推理+网络往返；"
            "「2次合计，均1.43s/次」≠ 2.86×2）；质检×2=相关性×1∥幻觉×1 并行；",
            "     guard 与 talker 同刻并行发起（guard 短路则取消 talker）；"
            "simple 链路检索返回后首判∥抢跑生成∥facts落地 并行（第 6/7 步），"
            "总耗时构成按形态分解；",
            "     模型/token 有运行时数据用实测，否则按 config 标模型、生成侧按字符估算"]
    return "\n".join(out)


def batch_latency_stats(episodes: List[dict], join_report: Optional[dict] = None,
                        timeout_hint_ms: float = _CLARIFY_TIMEOUT_HINT_MS,
                        model_map: Optional[dict] = None) -> dict:
    """episodes（_normalize_episode 结构，turns 带 debug）→ 批次时延统计（JSON 安全）。

    join_report 提供 per-session timed_out_turns（http 层超时轮，右删失单列）。
    episodes 的 passed/dur_sec 附加字段（_attach_external_metrics 注入）用于
    效果×时延分组与端到端对照，缺省自然降级。
    model_map：模块→模型标注（config 静态推导，见 eval_pipeline_external.
    _module_model_map）——旧批次无 llm_usage 运行时数据时，时间线按它标模型。
    """
    perfs: List[dict] = []
    rows: List[dict] = []          # perfs 的行上下文（seq/seed/turn/passed）
    for ep in episodes:
        for t in ep.get("turns") or []:
            perf = extract_turn_perf(t.get("debug"))
            perfs.append(perf)
            rows.append({
                "seq": ep.get("seq"), "seed_index": ep.get("seed_index"),
                "turn": t.get("turn"), "passed": ep.get("passed"),
                "persona": ep.get("persona") or "",
            })

    n_turns = len(perfs)
    # timed 与行上下文**同源配对**（2026-10-28 修复：此前 rows 未随 duration 过滤，
    # top_slow 的 seq/turn 标签与 first/later/badcase 分组在含未计时轮的批次里整体错位
    # ——耗时与模块值正确、行标签张冠李戴）
    timed_pairs = [(p, r) for p, r in zip(perfs, rows)
                   if p["duration_ms"] is not None]
    timed = [p for p, _ in timed_pairs]
    timed_rows = [r for _, r in timed_pairs]
    durations = [p["duration_ms"] for p in timed]
    total_wall = sum(durations)

    # 模块表（框架侧 guard/talker/clarify_detect + 编排侧 timing 键）
    modules: Dict[str, dict] = {}
    for key in MODULE_LABELS:
        if key == "guard":
            vals = [p["guard_ms"] for p in timed if p["guard_ms"] is not None]
        elif key == "talker":
            vals = [p["talker_ms"] for p in timed if p["talker_ms"] is not None]
        elif key == "clarify_detect":
            vals = [p["clarify_detect_ms"] for p in timed
                    if p["clarify_detect_ms"] is not None]
        else:
            vals = _module_values(perfs, key)
        if not vals:
            continue
        d = dist(vals)
        d["sum"] = round(sum(vals), 1)
        d["share"] = round(sum(vals) / total_wall, 4) if total_wall else None
        if key in _CALL_KEYS:
            d["calls"] = _module_calls(perfs, key)
        if key == "clarify_detect":
            d["timeout_like_n"] = sum(1 for x in vals if x >= timeout_hint_ms)
        modules[key] = d

    # Guard 分路耗时（ParallelGuard.parallel_ms：tsb / clarify 各自墙钟，
    # 回答「Guard 里哪路慢」；组合为并行，guard_ms ≈ 慢的一路）
    guard_par: Dict[str, List[float]] = {}
    for p in timed:
        for k, v in p["guard_parallel"].items():
            guard_par.setdefault(k, []).append(v)
    guard_parallel = {k: dist(v) for k, v in sorted(guard_par.items())}

    # 路由路径分组
    by_route_groups: Dict[str, List[float]] = {}
    for p in timed:
        by_route_groups.setdefault(p["route_path"], []).append(p["duration_ms"])
    by_route = [
        {"route_path": k, **dist(v), "turn_share": round(len(v) / len(timed), 4)}
        for k, v in sorted(by_route_groups.items(),
                           key=lambda kv: -len(kv[1]))
    ]

    # 首轮 vs 后续轮（首轮无历史缓存/语义缓存冷，典型更慢）
    first = [p["duration_ms"] for p, r in zip(timed, timed_rows) if r["turn"] == 1]
    later = [p["duration_ms"] for p, r in zip(timed, timed_rows)
             if r["turn"] is not None and r["turn"] > 1]

    # 语义缓存命中 vs 未命中
    cache = [p["duration_ms"] for p in timed
             if p["route_path"].startswith("语义缓存")]
    no_cache = [p["duration_ms"] for p in timed
                if not p["route_path"].startswith("语义缓存")]

    # 效果 × 时延（badcase 会话 vs 通过会话的轮耗时；样本不平衡时仍可比）
    badcase = [p["duration_ms"] for p, r in zip(timed, timed_rows)
               if r["passed"] is False]
    passed = [p["duration_ms"] for p, r in zip(timed, timed_rows)
              if r["passed"] is True]

    # 对账残差：duration - max(guard, talker)（恒等式校验，异常放大=计时缺口）
    others = []
    for p in timed:
        g, t = p["guard_ms"], p["talker_ms"]
        if g is not None or t is not None:
            others.append(p["duration_ms"] - max(
                x for x in (g, t) if x is not None))

    # 每轮 LLM/检索调用数（judge/gap/generate/quality/selector/embed 的 *_calls 合计）
    calls_per_turn = []
    for p in perfs:
        c = sum(int(p["modules"].get(f"{k}_calls") or 0) for k in _CALL_KEYS)
        if c:
            calls_per_turn.append(c)

    # 慢轮 Top（全批次轮池）+ 典型轮（p25/p50/p75 各取最接近的 1 轮，去重）
    def _turn_entry(p: dict, r: dict, **extra) -> dict:
        e = {
            "seq": r["seq"], "seed_index": r["seed_index"], "turn": r["turn"],
            "route_path": p["route_path"], "duration_ms": p["duration_ms"],
            "guard_ms": p["guard_ms"], "talker_ms": p["talker_ms"],
            "modules_top": top_modules_str(p),
            "timeline": render_turn_timeline(p, model_map=model_map),
        }
        e.update(extra)
        return e

    order = sorted(range(len(timed)),
                   key=lambda i: -timed[i]["duration_ms"])[:10]
    top_slow = [_turn_entry(timed[i], timed_rows[i]) for i in order]

    # 典型轮：p50 目标值上取耗时最接近的 3 轮（中位附近多例对照单轮偶然性）、
    # p25/p75 各 1 轮（锚点间去重；样本不足自然降级）——回答「正常轮长什么样」，
    # 与 Top 慢轮互补。选取顺序 p50 先行（样本稀缺时优先保中位带）。
    typical_turns = []
    used = set()
    for label, pv, k_picks in (("p50", 50, 3), ("p25", 25, 1), ("p75", 75, 1)):
        target = percentile(durations, pv)
        if target is None:
            continue
        for j in range(k_picks):
            best = None
            for i, d in enumerate(durations):
                if i in used:
                    continue
                gap_ = abs(d - target)
                if best is None or gap_ < best[0]:
                    best = (gap_, i)
            if best is None:
                break
            used.add(best[1])
            anchor = label if k_picks == 1 else f"{label}-{j + 1}"
            typical_turns.append(
                _turn_entry(timed[best[1]], timed_rows[best[1]], anchor=anchor))
    typical_turns.sort(key=lambda t: ("p25", "p50-1", "p50-2", "p50-3", "p75")
                       .index(t.get("anchor")) if t.get("anchor") in
                       ("p25", "p50-1", "p50-2", "p50-3", "p75") else 99)

    # 会话级：服务侧每会话 Σduration vs 外部端到端 对话耗时(秒)（含用户模拟打字）
    sess_ms = []
    for ep in episodes:
        ms = sum(p["duration_ms"] for p in
                 (extract_turn_perf(t.get("debug")) for t in ep.get("turns") or [])
                 if p["duration_ms"] is not None)
        if ms:
            sess_ms.append(ms)
    ext_durs = [float(ep["dur_sec"]) for ep in episodes
                if isinstance(ep.get("dur_sec"), (int, float))]

    timeouts = 0
    if join_report:
        timeouts = sum(s.get("timed_out_turns") or 0
                       for s in join_report.get("sessions") or [])

    return {
        "n_turns": n_turns,
        "n_timed_turns": len(timed),
        "coverage": round(len(timed) / n_turns, 4) if n_turns else None,
        "total": dist(durations),
        "guard": dist([p["guard_ms"] for p in timed if p["guard_ms"] is not None]),
        "talker": dist([p["talker_ms"] for p in timed if p["talker_ms"] is not None]),
        "clarify_detect": modules.get("clarify_detect") or dist([]),
        "modules": modules,
        "guard_parallel": guard_parallel,
        "by_route": by_route,
        "histogram": histogram(durations),
        "first_turn": dist(first),
        "later_turns": dist(later),
        "cache_hit": dist(cache),
        "cache_miss": dist(no_cache),
        "badcase_turns": dist(badcase),
        "passed_turns": dist(passed),
        "reconcile": {**dist(others),
                      "n_over_500ms": sum(1 for x in others if x > 500)},
        "llm_calls_per_turn": dist(calls_per_turn),
        "top_slow": top_slow,
        "typical_turns": typical_turns,
        "session": {
            "n": len(sess_ms),
            "avg_server_ms": round(sum(sess_ms) / len(sess_ms), 1) if sess_ms else None,
            "avg_external_sec": round(sum(ext_durs) / len(ext_durs), 2) if ext_durs else None,
            "agent_share": (round(sum(sess_ms) / len(sess_ms)
                                  / (sum(ext_durs) / len(ext_durs) * 1000), 4)
                            if sess_ms and ext_durs else None),
        },
        "timeouts": {"n_timeout_turns": timeouts},
    }


# ══════════════════════════════════════════════════════════════════════
# 质检健康度（P0-3 fail-open 兜底监控；与时延并列的常设观测维度）
# ══════════════════════════════════════════════════════════════════════

def llm_usage_totals(episodes: List[dict]) -> Dict[str, Any]:
    """episodes → 批级 LLM 调用规模（纯函数、无 IO）。

    汇总每轮 meta.llm_usage（模块→{calls,in_tok,out_tok,...}，新埋点批次才有）：
    总调用数 / 总输入输出 token / 模块级 calls 分布——重试收敛（P0-3）与
    连接复用（P0-1）验收的过程观测（兜底率分母 = 总调用数）。旧批次无
    llm_usage 埋点时 calls=0（渲染层显示「—」）。
    """
    out: Dict[str, Any] = {"calls": 0, "in_tok": 0, "out_tok": 0,
                           "by_module": {}}
    for ep in episodes:
        for t in ep.get("turns") or []:
            usage = extract_turn_perf(t.get("debug")).get("llm_usage") or {}
            for mod, u in usage.items():
                if not isinstance(u, dict):
                    continue
                c = int(u.get("calls") or 0)
                out["calls"] += c
                out["in_tok"] += int(u.get("in_tok") or 0)
                out["out_tok"] += int(u.get("out_tok") or 0)
                out["by_module"][mod] = out["by_module"].get(mod, 0) + c
    out["by_module"] = dict(sorted(out["by_module"].items(), key=lambda kv: -kv[1]))
    return out


def quality_health_stats(episodes: List[dict]) -> dict:
    """episodes（turns 带 debug）→ 质检健康度统计（JSON 安全、纯函数、无 IO）。

    背景（时延优化 P0-3 重试收敛）：质检类 LLM 调用瞬时失败会 fail-open 静默
    放行（幻觉判官失败=默认无幻觉），`meta[*].parse_ok=false` 是这类静默降级的
    唯一外显锚点（quality.py 判官装配处注释预警；2026-11 基线三批口径 0/3873
    干净——非 0 即重试收敛的副作用，超阈值应告警）。

    口径：
    - covered = 该质检器该轮带 parse_ok 字段（Guard 短路/策略出口轮无质检，
      分母用 covered 而非总轮数）；
    - parse_false = parse_ok 显式为 False（fail-open 已放行，效果上等于没检）；
    - unfaithful = 幻觉判官判 is_faithful=False（幻觉检出；fail-open 默认
      faithful，故该项必然 parse 成功）；
    - blocked = talker 整轮被质检闸门拦截；
    - routes = route_path 分布（含「无日志」——关联失败轮，分母透明化）。
    """
    out: Dict[str, Any] = {
        "n_turns": 0, "n_no_debug": 0, "blocked": 0,
        "hall": {"covered": 0, "parse_false": 0, "unfaithful": 0},
        "card": {"covered": 0, "parse_false": 0},
        "relevance": {"covered": 0, "parse_false": 0},
        "routes": {},
    }
    routes: Dict[str, int] = {}
    for ep in episodes:
        for t in ep.get("turns") or []:
            out["n_turns"] += 1
            debug = t.get("debug")
            if not isinstance(debug, dict) or not debug:
                out["n_no_debug"] += 1
                routes["无日志"] = routes.get("无日志", 0) + 1
                continue
            rp = route_path(debug)
            routes[rp] = routes.get(rp, 0) + 1
            tk = debug.get("talker") or {}
            if not isinstance(tk, dict):
                continue
            if tk.get("blocked"):
                out["blocked"] += 1
            meta = tk.get("meta") if isinstance(tk.get("meta"), dict) else {}
            h = meta.get("hallucination")
            if isinstance(h, dict) and "parse_ok" in h:
                out["hall"]["covered"] += 1
                if h.get("parse_ok") is False:
                    out["hall"]["parse_false"] += 1
                if h.get("is_faithful") is False:
                    out["hall"]["unfaithful"] += 1
            for mk in ("card", "relevance"):
                m = meta.get(mk)
                if isinstance(m, dict) and "parse_ok" in m:
                    out[mk]["covered"] += 1
                    if m.get("parse_ok") is False:
                        out[mk]["parse_false"] += 1
    out["routes"] = dict(sorted(routes.items(), key=lambda kv: -kv[1]))
    return out


def episode_latency_summary(turns: List[dict]) -> str:
    """一通会话的轮耗时摘要串（episodes 产物列；无时延数据 → 空串）。"""
    vals = [extract_turn_perf(t.get("debug"))["duration_ms"]
            for t in turns or []]
    vals = [v for v in vals if v is not None]
    if not vals:
        return ""
    d = dist(vals)
    return (f"n={d['n']} avg={d['mean'] / 1000:.1f}s "
            f"p95={(d['p95'] or 0) / 1000:.1f}s max={d['max'] / 1000:.1f}s")


def latency_digest(stats: dict) -> str:
    """批次时延 → 报告 prompt 概览 digest（给 LLM 解读的短版；权威表在附录）。"""
    t = (stats or {}).get("total") or {}
    if not t.get("n"):
        return ""
    mods = (stats.get("modules") or {})
    ranked = sorted(
        ((k, v) for k, v in mods.items()
         if v.get("share") is not None and k != "talker"),
        key=lambda kv: -(kv[1]["share"] or 0))[:3]
    mod_txt = "、".join(
        f"{MODULE_LABELS.get(k, k)} {v['share']:.0%}" for k, v in ranked)
    to = stats.get("timeouts") or {}
    lines = [
        f"- 时延样本 {t['n']}/{stats.get('n_turns')} 轮：轮均 {t['mean'] / 1000:.1f}s，"
        f"p50/p80/p95 = {t['p50'] / 1000:.1f}/{t['p80'] / 1000:.1f}/"
        f"{t['p95'] / 1000:.1f}s（max {t['max'] / 1000:.1f}s）",
        f"- 耗时占比前三（Σ模块/Σ总墙钟，并行段可叠算）：{mod_txt or '（无模块埋点）'}",
    ]
    if to.get("n_timeout_turns"):
        lines.append(f"- ⚠️ http 层超时轮 {to['n_timeout_turns']} 个（未计入分布，右删失）")
    return "\n".join(lines)


def latency_compare(cur: Optional[dict], prev: Optional[dict]) -> List[dict]:
    """本次 vs 上次评测的时延对比行（mean/p50/p80/p90/p95/max + Guard/Talker p95）。"""
    if not cur or not prev:
        return []

    def _row(name: str, c, p):
        def fmt(v):
            return f"{v / 1000:.1f}s" if v is not None else "—"

        def delta(c_v, p_v):
            if c_v is None or p_v is None:
                return "—"
            d = c_v - p_v
            arrow = "↑" if d > 0 else ("↓" if d < 0 else "=")
            pct = (d / p_v * 100) if p_v else None
            return (f"{arrow} {d / 1000:+.1f}s"
                    + (f"（{pct:+.0f}%）" if pct is not None else ""))

        return {"metric": name, "cur": fmt(c), "prev": fmt(p),
                "delta": delta(c, p)}

    _TOTAL_LABELS = {"mean": "整轮均值", "p50": "整轮p50", "p80": "整轮p80",
                     "p90": "整轮p90", "p95": "整轮p95", "max": "整轮max"}
    rows = []
    ct, pt = cur.get("total") or {}, prev.get("total") or {}
    for m in ("mean", "p50", "p80", "p90", "p95", "max"):
        rows.append(_row(_TOTAL_LABELS[m], ct.get(m), pt.get(m)))
    for key, label in (("guard", "Guard p95"), ("talker", "Talker p95")):
        rows.append(_row(label, (cur.get(key) or {}).get("p95"),
                         (prev.get(key) or {}).get("p95")))
    return rows