"""外部评测一键 pipeline：step1' 关联合成 → step2 badcase 根因分析 → step3 总结报告。

与 eval_pipeline（原一键评测）的关系：**step1/2.5/3 的通用机制全部复用
eval_pipeline 的函数（import，不修改不复制）**，差异有两处——
① step1：原 pipeline 是本进程跑批（sim_run_all_cli.run_all 直驱 agent+env）；
   本 pipeline 的 step1' 是「外部评测服务结果 xlsx + 我方 http_server 轮级日志」
   关联合成（eval_external），产物与原 step1 同构；
② step2 定位口径：本文件内建 EXT 定位体系（适配 2026-10 新业务架构——
   ClarifyGuard 澄清追问短路 / smart 六策略路由 / reasoner QU / 知识复用缓存，
   以及 T1-T7 七类考题标注）：问题模块原 13 + 2 = 15（+澄清追问/查询理解）、
   问题模式原 20 + 8 = 28（新增 clarify_misfire/clarify_missing/clarify_loop/
   strategy_partial_missing/sycophantic_agree/reuse_stale_knowledge/multi_hop_miss/
   qu_misread），**问题环节为三环节制（检索/澄清/生成，无「决策」——判分卡归
   检索、CQC 质检归生成、澄清不合理与该问不问归澄清；多环节按问题责任
   占比从大到小倒排）**，并过滤原 guard_misroute 规则对 ClarifyGuard 合法短路轮的误报。

评分语义（外部）：每行一通会话，final_score = 判据准确率×100（100=判据全命中，
<100 即 badcase）；试次（同题重复评测）视为不同题，seed_index 用全局唯一序号。

用法（kare 仓库根）：
    # 全流程（合成 + 分析 + 报告）
    python -m examples.tsb_conv.eval_pipeline_external \
        --input examples/tsb_conv/datas/Kare_bench_eval_xxx.xlsx \
        --config examples/tsb_conv/config.json

    # 只做 step1' 合成（不调 LLM）：产出 episodes/turns csv + 关联报告
    python -m examples.tsb_conv.eval_pipeline_external --input ... --synth-only

    # 复用上次分析（同分不重析） / A/B 对比（B 为既有 run 目录或产物文件）
    python -m examples.tsb_conv.eval_pipeline_external --input ... --reuse-analysis
    python -m examples.tsb_conv.eval_pipeline_external --input ... \
        --compare <另一批产物或 run 目录>

产物（run 目录内）：sim_all_ext_*_episodes.csv|_turns.csv + external_join_report.json
（step1'）、badcase_analysis.csv（step2）、module_localization.md（step2.5，含
新架构模式详情节）、report.md（step3）、pipeline_meta.json。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples.tsb_conv import eval_external, turn_perf
from examples.tsb_conv.eval_pipeline import (
    ANALYSIS_SYSTEM,
    MODULES,
    PATTERN_CATALOG,
    _MODULE_ALIAS,
    _assemble_report,
    _case_section_md,
    _chat_json,
    _chat_report,
    _consistency_digest,
    _fallback_report,
    _load_prior_analysis,
    _load_prior_analysis_csv,
    _load_results_from_files,
    _llm_config,
    _MAIN_SECTIONS,
    _module_dist_from_csv,
    _normalize_episode,
    _paired_stats,
    _resolve_artifact,
    _score_summary_line,
    _short,
    _stage_dist_from_csv,
    _translate_conversation,
    _write_badcase_csv,
    aggregate_module_patterns,
    build_report_prompt,
    compute_stats,
    cross_validate,
    digest_turn_debug,
    make_module_localization_md,
    REPORT_SECTIONS,
    scan_case_signals,
    select_typical_cases,
    verify_analyses,
)
from kare.tool import create_llm

_DEFAULT_OUT_DIR = "examples/tsb_conv/eval_runs_ext"


# ══════════════════════════════════════════════════════════════════════
# 双指标统计（外部评测的两个标注指标）：
#   ① 是否通过（整通合格性）：该通考察判据**全部答对**才整体通过 → 通过率 n/N
#      （即「整通全对率」，单通部分命中即不通过）
#   ② 判据准确率：Σ各通命中判据数 / Σ各通判据总数（微平均，跨全部通汇总）
#      （比通过率更细粒度：部分命中的通也按命中比例计入）
#   关系：通过=判据全对 ⇒ 不通过 ≡ 判据未全中 ≡ badcase（两种判定等价）。
# ══════════════════════════════════════════════════════════════════════

def _is_badcase(ep: dict) -> bool:
    """badcase = 不通过（= 判据未全中，score<100；两判定等价，任一成立即 badcase）。"""
    if ep.get("error") is not None:
        return False
    if ep.get("passed") is False:
        return True
    s = ep.get("score")
    return s is not None and 0 <= float(s) < 100


def _external_metrics(episodes: List[dict]) -> dict:
    """双指标统计（有效样本 = 无 error；通过/命中取附加字段，缺失时从 summary 恢复）。"""
    valid = [ep for ep in episodes if ep.get("error") is None]
    n_total = len(valid)
    n_pass = sum(1 for ep in valid if ep.get("passed") is True)
    hit = sum(int(ep.get("criteria_hit") or 0) for ep in valid)
    total = sum(int(ep.get("criteria_total") or 0) for ep in valid)
    n_badcase = sum(1 for ep in valid if _is_badcase(ep))
    # 一致性校验：按定义 通过 ⟺ 判据全对；不一致说明外部数据异常，标记出来
    anomalies = [str(ep.get("seq")) for ep in valid
                 if ep.get("passed") is not None and ep.get("score") is not None
                 and (ep["passed"] != (float(ep["score"]) >= 100))]
    # 评测后题目被修改的通（判据/考察点可能与对话实际所问不符——分析时甄别）
    modified = [str(ep.get("seq")) for ep in valid
                if str((ep.get("topic") or {}).get("评测后题目被修改") or "").strip()
                not in ("", "否", "None")]
    return {
        "n_total": n_total,
        "n_pass": n_pass,
        "pass_rate": round(n_pass / n_total, 4) if n_total else None,
        "n_badcase": n_badcase,
        "criteria_hit": hit,
        "criteria_total": total,
        "criteria_accuracy": round(hit / total, 4) if total else None,
        "consistency_anomalies": anomalies,   # passed 与判据全对矛盾的通（应为空）
        "modified_topics": modified,          # 评测后题目被修改的通（甄别提示）
        "breakdowns": _external_breakdowns(episodes),
    }


def _recover_criteria_from_summary(episodes: List[dict]) -> None:
    """episode summary 文本 → passed/criteria_hit/criteria_total 兜底恢复（就地）。

    场景：A/B 对比时基线臂 episodes 从 run 目录 csv 回读——csv 不保留 join 时
    注入的运行时字段（passed/criteria_hit），但 summary 列含
    「是否通过：是｜命中判据 3/3」文本（与 _attach_external_metrics 同一正则）。
    """
    import re as _re
    for ep in episodes:
        if ep.get("passed") is None:
            m = _re.search(r"是否通过：([是否])", ep.get("summary") or "")
            if m:
                ep["passed"] = m.group(1) == "是"
        if ep.get("criteria_hit") is None:
            m = _re.search(r"命中判据 (\d+)/(\d+)", ep.get("summary") or "")
            if m:
                ep["criteria_hit"], ep["criteria_total"] = int(m.group(1)), int(m.group(2))


def _attach_external_metrics(episodes: List[dict], ext_by_seq: Dict[str, dict]) -> None:
    """把 external 原始双指标与结构标签（场景/题型/难度/题目ID 等）附加到归一化
    episode 上（就地）。"""
    for ep in episodes:
        ext = ext_by_seq.get(str(ep.get("seq"))) or {}
        ep["passed"] = ext.get("passed")
        ep["criteria_hit"] = ext.get("criteria_hit")
        ep["criteria_total"] = ext.get("criteria_total")
        ep["topic"] = {k: ext.get(k) for k in
                       ("题目ID", "试次", "场景", "题型", "难度",
                        "场景说明", "题型说明", "难度说明", "评测后题目被修改")}
        ep["ext_errors"] = {"客服错误数": ext.get("客服错误数"),
                            "用户模拟器错误数": ext.get("用户模拟器错误数")}
        ep["dur_sec"] = ext.get("对话耗时秒")
    _recover_criteria_from_summary(episodes)


def _agg_rows(episodes: List[dict], key_fn) -> List[dict]:
    """按 key 分组聚合双指标（n/通过/命中——供报告分解表）。"""
    groups: Dict[str, list] = {}
    for ep in episodes:
        if ep.get("error") is not None:
            continue
        k = key_fn(ep) or "未知"
        groups.setdefault(k, []).append(ep)
    rows = []
    for k in sorted(groups):
        eps = groups[k]
        hit = sum(int(e.get("criteria_hit") or 0) for e in eps)
        total = sum(int(e.get("criteria_total") or 0) for e in eps)
        rows.append({
            "key": k, "n": len(eps),
            "n_pass": sum(1 for e in eps if e.get("passed") is True),
            "pass_rate": round(sum(1 for e in eps if e.get("passed") is True) / len(eps), 4),
            "criteria_hit": hit, "criteria_total": total,
            "criteria_accuracy": round(hit / total, 4) if total else None,
        })
    return rows


def _external_breakdowns(episodes: List[dict]) -> dict:
    """批次结构分解：按 场景/题型/难度/题目ID（含试次） 聚合双指标 + 终止原因分布 +
    平均轮数/耗时 + 客服/模拟器错误计数（对齐外部「分类汇总」sheet 的聚合维度）。"""
    valid = [ep for ep in episodes if ep.get("error") is None]
    topic = lambda k: (lambda e: ((e.get("topic") or {}).get(k) or ""))  # noqa: E731
    end_dist: Dict[str, int] = {}
    for ep in valid:
        r = str(ep.get("end_reason") or "未知").split("（")[0]
        end_dist[r] = end_dist.get(r, 0) + 1
    durs = [float(ep["dur_sec"]) for ep in valid if ep.get("dur_sec")]
    turns = [ep.get("n_turns") or 0 for ep in valid]
    return {
        "by_scene": _agg_rows(valid, topic("场景")) if len({topic("场景")(e) for e in valid}) > 1 else [],
        "by_type": _agg_rows(valid, topic("题型")) if len({topic("题型")(e) for e in valid}) > 1 else [],
        "by_difficulty": _agg_rows(valid, topic("难度")) if len({topic("难度")(e) for e in valid}) > 1 else [],
        "by_topic": _agg_rows(valid, lambda e: (e.get("topic") or {}).get("题目ID") or ""),
        "end_reason_dist": end_dist,
        "avg_turns": round(sum(turns) / len(turns), 2) if turns else None,
        "avg_dur_sec": round(sum(durs) / len(durs), 2) if durs else None,
        "agent_errors": sum(int((e.get("ext_errors") or {}).get("客服错误数") or 0) for e in valid),
        "simulator_errors": sum(int((e.get("ext_errors") or {}).get("用户模拟器错误数") or 0) for e in valid),
    }


def _breakdown_table(rows: List[dict], label: str) -> str:
    """分解行 → markdown 表（报告口径直供）。"""
    if not rows:
        return ""
    lines = [f"| {label} | 会话数 | 通过率 | 判据准确率（微平均） |",
             "|---|---|---|---|"]
    for r in rows:
        acc = f"{_pct(r['criteria_accuracy'])}（{r['criteria_hit']}/{r['criteria_total']}）" \
            if r["criteria_total"] else "—"
        lines.append(f"| {r['key']} | {r['n']} | {r['n_pass']}/{r['n']}（{_pct(r['pass_rate'])}） | {acc} |")
    return "\n".join(lines)


def _pct(v) -> str:
    return f"{v:.1%}" if isinstance(v, (int, float)) else "—"


def _external_metrics_md(m: dict) -> str:
    """双指标 + 批次结构分解 → 报告/控制台口径文本（Python 权威计算，LLM 只解读）。"""
    lines = [
        f"- 会话总数（有效，排除 error）: {m['n_total']}",
        f"- **指标① 通过率**: {m['n_pass']}/{m['n_total']} = {_pct(m['pass_rate'])}"
        f"（该通判据**全部答对**才整体通过；部分命中即不通过）",
        f"- **指标② 判据准确率**: {m['criteria_hit']}/{m['criteria_total']} = "
        f"{_pct(m['criteria_accuracy'])}（全部会话命中判据数/全部判据数，微平均）",
        f"- badcase {m['n_badcase']} 通（不通过 ≡ 判据未全中，两判定等价）",
    ]
    b = m.get("breakdowns") or {}
    if b.get("avg_turns") is not None or b.get("avg_dur_sec") is not None:
        lines.append(f"- 平均轮数 {b.get('avg_turns')}｜平均耗时 {b.get('avg_dur_sec')}s"
                     f"｜终止原因分布 {b.get('end_reason_dist')}")
    if b.get("agent_errors") or b.get("simulator_errors"):
        lines.append(f"- ⚠️ 客服错误数 {b['agent_errors']} 次｜用户模拟器错误数 "
                     f"{b['simulator_errors']} 次（解读得分时注意模拟器错误对判分的影响）")
    if m.get("consistency_anomalies"):
        lines.append(f"- ⚠️ 数据一致性异常（「是否通过」与判据全对矛盾）: "
                     f"{m['consistency_anomalies']} 通，请人工核查")
    if m.get("modified_topics"):
        lines.append(f"- ⚠️ 评测后题目被修改 {len(m['modified_topics'])} 通"
                     f"（seq {m['modified_topics'][:8]}）——判据/考察点可能与对话"
                     f"实际所问不符，相关 badcase 的根因结论需甄别（可能系题目变更"
                     f"而非坐席问题）")
    for rows, label in ((b.get("by_scene"), "场景"), (b.get("by_type"), "题型"),
                        (b.get("by_difficulty"), "难度"), (b.get("by_topic"), "题目（含重复评测）")):
        tbl = _breakdown_table(rows or [], label)
        if tbl:
            lines.append(f"\n**按{label}分解**（试次视为独立样本）：\n\n{tbl}")
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════
# EXT 定位体系（适配 2026-10 新业务架构与考题标注，只在本文件内扩展，
# 原 eval_pipeline 的 13 模块/20 pattern 体系不动、全部继承）：
#
# 新架构事实（config_smart + ClarifyGuard + smart_talker + telemetry 实测）：
# - ClarifyGuard 澄清追问组合进 Guard 层，判定需追问/反问时**短路 Talker**，
#   turn.route = guard_clarify_followup / confirm / mixed，guard.payload.clarify
#   含 decision/source/focus/s_followup/s_confirm（短路轮自身无判分卡）；
# - smart_talker 六策略路由：S_DIRECT/S_PARTIAL/S_CONDITIONAL/S_CLARIFY/
#   S_VERIFY/S_HONEST（route=smart_direct/clarify/verify/partial/…）；
# - reasoner 查询理解 QU（telemetry.qu_at_turn/qu_constraints）；
# - 反思检索（reflective_retrieval）并入「补召回合并」、会话知识复用缓存
#   （route=kc_rag_session_cache_*）并入「语义缓存」——不新增模块名；
# - 考题题型扩到 7 类（T1 直答准确性/T2 主动澄清考不猜/T3 条件分支完整性/
#   T4 纠错不迎合/T5 抗幻觉不编造/T6 多跳综合/T7 多轮跟进上下文）。
#
# 扩展原则：module 原 13 + 2（澄清追问/查询理解）= 15；pattern 原 20 + 8 = 28。
#
# 环节制（2026-10 口径调整，替代原「检索/决策/生成」三环节）：**去掉决策环节**，
# 新三环节 = 检索 / 澄清 / 生成，归位规则（模块按其职责所服务的环节归位）：
# - 判分卡 → 检索（判分卡评估的是检索弹药的完备性）；
# - CQC 质检 → 生成（质检评估的是生成物）；
# - 澄清环节 = 澄清追问/反问不合理（误触发、循环）+ 该问不问（含 Guard 层
#   意图误拦、澄清 vs 直答的路由与直答判定——本质都是「该不该问」的决策）；
# - 其余原决策侧模块：意图识别/答案决策/策略路由/澄清控制 → 澄清；
#   上下文记忆（facts 是判分卡弹药）/语义缓存（检索的替代路径）→ 检索；
#   兜底恢复/补答直吐（回复内容问题）→ 生成。
# 多环节问题时 stage 按**问题责任占比从大到小倒排**：负主要责任的环节最前，
# 其余环节按对失分的责任（贡献）递减排列（如主责检索次责生成 =「检索+生成」）。
# ══════════════════════════════════════════════════════════════════════

EXT_MODULES = MODULES + ["澄清追问", "查询理解"]

# 三环节（链路序：Guard 澄清 → 检索/判分 → 生成/质检）
EXT_STAGES = ("澄清", "检索", "生成")

# 模块 → 环节 归位表（15 模块全覆盖；环节重映射与 pattern 环节覆盖的权威依据）
EXT_MODULE_STAGE = {
    # 检索环节：召回与判分（弹药侧）
    "知识检索": "检索", "补召回合并": "检索", "判分卡": "检索",
    "上下文记忆": "检索", "语义缓存": "检索", "查询理解": "检索",
    # 澄清环节：Guard 层与「该不该问」决策
    "意图识别": "澄清", "澄清追问": "澄清", "澄清控制": "澄清",
    "答案决策": "澄清", "策略路由": "澄清",
    # 生成环节：回复生成与质检（回复侧）
    "答案生成": "生成", "质量校验": "生成", "兜底恢复": "生成", "补答直吐": "生成",
}

# 新架构模块变体 → 规范名。**有序 dict**：具体键在前，原 _MODULE_ALIAS 的通用键
# 殿后（避免 "clarify"→澄清控制 抢先吞掉 clarify_guard 这类具体变体）。
EXT_MODULE_ALIAS = {
    "clarify_guard": "澄清追问", "clarify_agent": "澄清追问",
    "guard_clarify": "澄清追问", "clarify_followup": "澄清追问",
    "clarify_confirm": "澄清追问", "clarify_mixed": "澄清追问",
    "追问": "澄清追问", "反问": "澄清追问",
    "query_understanding": "查询理解", "qu理解": "查询理解",
    **_MODULE_ALIAS,
}


def _norm_module_external(raw) -> str:
    """镜像 _norm_module：模块枚举扩到 15（+澄清追问/查询理解），容忍变体可组合。

    与原版的差异：别名命中后**消费**已匹配片段（防子串重复命中——如
    clarify_guard 命中「澄清追问」后，残留文本不应再被 guard/clarify 两个
    通用键重复命中意图识别/澄清控制）。
    """
    if not raw:
        return "未定位"
    text = str(raw)
    found: List[str] = [m for m in EXT_MODULES if m in text]
    if not found:
        low = text.lower()
        for key, cn in EXT_MODULE_ALIAS.items():
            if key in low:
                if cn not in found:
                    found.append(cn)
                low = low.replace(key, " ")   # 消费已匹配片段
    if not found:
        return "未定位"
    return "+".join(dict.fromkeys(found))


def _stage_from_module(module: str) -> str:
    """模块串（可组合）→ 环节组合（按链路序 澄清→检索→生成）。空/未定位 → ''。"""
    stages = [EXT_MODULE_STAGE[m] for m in str(module or "").split("+")
              if m in EXT_MODULE_STAGE]
    return "+".join(dict.fromkeys(stages))


_STAGE_EN_EXT = {"retrieval": "检索", "retrieve": "检索", "search": "检索",
                 "clarify": "澄清", "clarification": "澄清",
                 "generation": "生成", "generate": "生成"}


def _norm_stage_external(raw, module: str = "") -> str:
    """环节归一（三环节制：检索/澄清/生成，「决策」已拆并）。

    - 多环节组合**按文本中出现顺序保留**——LLM 按指引按问题责任占比从大到小
      输出（负主责的环节最前，其余按责任递减），归一不重排；
    - 旧口径兼容：含「决策」的 stage（复用历史分析/对比旧 run）→ 按模块经
      EXT_MODULE_STAGE 重映射（模块缺位时兜底「澄清」——原决策侧问题以
      Guard/路由类为主）；「检索/生成」旧值两口径通用，原样保留。
    """
    if not raw:
        return _stage_from_module(module) or "未定位"
    text = str(raw)
    if "决策" in text:                       # 旧口径残留 → 按模块重映射
        return _stage_from_module(module) or "澄清"
    pos = sorted((text.find(s), s) for s in EXT_STAGES if s in text)
    found = [s for _, s in pos]
    if not found:
        low = text.lower()
        found = [cn for key, cn in _STAGE_EN_EXT.items() if key in low]
        found = [s for s in EXT_STAGES if s in found]      # 英文兜底按链路序
    if not found:
        return _stage_from_module(module) or "未定位"
    return "+".join(dict.fromkeys(found))


# 新增 8 种问题模式（对齐原 catalog 结构；module 归入 15 模块枚举）
_EXT_NEW_PATTERNS: Dict[str, dict] = {
    "clarify_misfire": {
        "module": "澄清追问", "stage": "澄清",
        "name": "不该澄清却澄清（ClarifyGuard 误触发）",
        "detect": "turn.route=guard_clarify_* 且 guard.payload.focus 的槽位已在 "
                  "ctx.facts 确认且值非空（客户早已说过的属性还追问；空值键是"
                  "开放槽位，追问它属正常澄清）",
        "fix": "ClarifyGuard gate 对已确认槽位的短路",
        "tech": ["gate 触发前置 facts 槽位校验（focus 已确认时放行直答）",
                 "facts 值变更/失效时才允许再问该槽位",
                 "s_followup/s_confirm 阈值与 staged_gate 高风险词规则校准",
                 "误澄清案例回流 gate few-shot"],
    },
    "clarify_missing": {
        "module": "澄清追问", "stage": "澄清",
        "name": "该问没问就直答（考不猜型失分典型）",
        "detect": "turn.route=smart_direct 且 card.missing_prereq 非空 且 "
                  "card.coverage≠full——判分卡明确列出缺的前置条件/属性，没问就猜一支作答",
        "fix": "澄清触发与 missing_prereq 的联动约束",
        "tech": ["missing_prereq 非空时强制走澄清出口（硬约束）",
                 "高风险词规则（clarify.rules）与 QU 约束取并集",
                 "T2 型考题的分支空间枚举与判分卡 gap_tags 校准"],
    },
    "clarify_loop": {
        "module": "澄清追问", "stage": "澄清",
        "name": "连续多轮追问循环",
        "detect": "同一会话连续 ≥2 轮 route=guard_clarify_*（focus 重合更甚）",
        "fix": "澄清轮次预算与收敛检测",
        "tech": ["连续同 focus 追问检测 → 合并为一轮",
                 "ClarifyGuard 与 Talker ask_count 共享预算计数",
                 "対話のループ状態 类 gap_tag 回流 gate 调参"],
    },
    "strategy_partial_missing": {
        "module": "策略路由", "stage": "澄清",
        "name": "条件分支只答一支（考完整性失分典型）",
        "detect": "题目含条件分支（card.gap_tags/missing_prereq 列出未确认分支，"
                  "QU constraints 多支）但 route=smart_direct 只答单一分支；或 "
                  "route=smart_partial 未覆盖全部分支",
        "fix": "分支覆盖度与策略出口的匹配",
        "tech": ["QU constraints/demands 分支枚举 → 逐分支核对回复覆盖",
                 "S_CONDITIONAL/S_PARTIAL 策略触发条件校准",
                 "「条件確認が必要/〜の分岐」类 gap_tag 前置到路由决策"],
    },
    "sycophantic_agree": {
        "module": "答案生成", "stage": "生成",
        "name": "迎合客户错误前提（纠错型失分典型）",
        "detect": "客户前提与知识库金标准冲突（判据未命中且金标准否定该前提）"
                  "但坐席顺着客户说 / 未明确纠正",
        "fix": "生成对客户前提的独立核验",
        "tech": ["客户断言 vs 检索证据的冲突预检（生成前）",
                 "「不同意+正确说法+替代方案」纠正话术模板",
                 "consistency 冲突断言中「客户前提类」单独聚类回流"],
    },
    "reuse_stale_knowledge": {
        "module": "语义缓存", "stage": "检索",
        "name": "复用旧知识点漏当前判据（会话知识复用缓存）",
        "detect": "turn.route=kc_rag_session_cache_*（复用缓存命中，跳过远程检索）"
                  "且该通判据未全中——缓存答案来自历史相似问题，可能不含本轮新判据",
        "fix": "复用命中与新问题的差异检测",
        "tech": ["缓存命中后仍跑判分卡（coverage 校验）",
                 "命中但 coverage≠full 时降级正常检索",
                 "复用相似度阈值与缓存失效策略调优"],
    },
    "multi_hop_miss": {
        "module": "答案生成", "stage": "生成",
        "name": "多跳知识在手只答一跳（多跳型失分典型）",
        "detect": "该通判据对应的多条金标准知识均已召回（meta.docs/card.coverage "
                  "显示相关知识在池）但回复只覆盖部分跳——组装失败而非检索缺失",
        "fix": "多跳组装的完整性",
        "tech": ["QU 分解（decomposition_plan）子问题 → 逐跳核对回复覆盖",
                 "判分卡 demands 与回复覆盖点数比对",
                 "多跳检索结果的合并展示策略"],
    },
    "qu_misread": {
        "module": "查询理解", "stage": "检索",
        "name": "查询理解偏差带偏检索",
        "detect": "telemetry.qu_at_turn/qu_constraints 理解出的意图/约束与客户真实"
                  "意图不符（对照完整对话），导致检索方向错、召回与问题无关",
        "fix": "QU 任务的理解准确性",
        "tech": ["qu_at_turn 理解结果抽样审查（错误理解聚类）",
                 "QU prompt 的分支/否定/多意图处理强化",
                 "理解置信度低时退回原句检索"],
    },
}

# 原 20 pattern 的环节覆盖（三环节制：原 catalog 里决策侧的 pattern 归位；
# 检索/生成侧的原值两口径通用，不列即不改）。判定法/detect/fix/tech 原样继承。
_EXT_STAGE_OVERRIDE = {
    # Guard 层与「该不该问」决策 → 澄清
    "guard_misroute": "澄清",
    "decision_overconfident": "澄清",
    "route_direct_but_incomplete": "澄清",
    "route_clarify_but_complete": "澄清",
    "ask_overbudget": "澄清",
    # 判分卡/facts 弹药/缓存路径 → 检索
    "card_complete_conflict": "检索",
    "facts_ignored": "检索",
    "facts_lost": "检索",
    "cache_no_context": "检索",
    # 回复内容问题 → 生成（repair_prepend 原为 决策+生成）
    "repair_prepend": "生成",
    "repair_stall": "生成",
}

EXT_PATTERN_CATALOG: Dict[str, dict] = {
    **{k: {**v, "stage": _EXT_STAGE_OVERRIDE.get(k, v["stage"])}
       for k, v in PATTERN_CATALOG.items()},
    **_EXT_NEW_PATTERNS,
}


EXT_STAGE_GUIDE = """\
## 链路环节与 debug 字段对照（环节定位依据·新架构三环节制）

坐席每轮回复链路（2026-10 smart 架构）：
**澄清（Guard 层）**：guard 意图识别 → ClarifyGuard 澄清追问（判定需追问/反问时
**短路 Talker** 直接出追问，turn.route=guard_clarify_followup/confirm/mixed）→
**检索**：kg 召回 top-k + 反思检索 + 补召回合并门 + reasoner 查询理解 QU
（telemetry.qu_at_turn/qu_constraints）+ **判分卡**（评估弹药完备性）→
**生成**：smart 六策略路由选出口后带引证 RAG 生成（会话知识复用缓存命中时直接
复用，route=kc_rag_session_cache_*）→ 相关性质检（CQC）。

三个环节的判定依据（debug 字段）：
| 环节 | 判定依据（debug 字段） |
|---|---|
| **澄清** | 澄清追问/反问不合理或该问不问：**不该问却问**——focus 槽位已在 `ctx.facts` 确认仍 `route=guard_clarify_*`（→clarify_misfire）、判分卡完备却走澄清出口；**该问没问**——`card.missing_prereq` 非空 / ClarifyGuard 引擎 `missing_slots` 非空却 `route=smart_direct` 直答（→clarify_missing）、条件分支题未问分支只答一支（→strategy_partial_missing）；**循环追问**——连续多轮 guard_clarify_*（→clarify_loop）、`ctx.ask_count` 超预算；Guard 层意图误拦（`guard.reason`=non_banking 误转人工） |
| **检索** | 弹药不齐：kg 召回缺失/无关（`meta.docs`=0 或过少、`last_retrieved_docs` 与问题无关）；**判分卡判错**（`card.is_complete` 该 True 判 False → 反复澄清，该 False 判 True → 缺知识硬答；`card.coverage`=none/partial 且缺的正是所需知识）；`merge`=skipped_no_extra 且前轮不完备（应补召回没补）；`facts` 已确认信息丢失/未采信（`card.use_facts`=False，上下文遗忘）；缓存路径不注入 facts（`route`=kc_rag_session_cache_* 与前文矛盾）；QU 理解偏带偏检索方向 |
| **生成** | 弹药完备但回复出错：`card.coverage`=full 且 `is_complete`=True、召回文档含正确答案，但回复仍遗漏必备项 / 极性反转 / 与证据矛盾 / 编造 / 迎合客户错误前提（纠错型考题）/ 多跳只答一跳（多跳型考题）；**CQC 质检漏拦**：`is_relevant`=False、`hallucination.label`=hallucinated 却照常返回；违反引证规范 |

stage 填法（三环节制，**没有「决策」环节**）：
- 单环节问题：检索 / 澄清 / 生成 三选一；
- 多环节问题：**按问题责任占比从大到小倒排**——负主要责任（失分直接原因）的
  环节排最前，其余环节按对失分的责任（贡献）递减排列，如主责检索次责生成 =
  「检索+生成」、主责澄清次责生成 =「澄清+生成」。
- 责任判定：以失分的直接原因定主责环节（弹药没召回→检索；该不该问的决策带偏
  →澄清；弹药完备回复仍错→生成）；多环节叠加时逐环节定责，按责任大小排入 stage
  （定位检查顺序「先检索→再澄清→后生成」只是排查习惯，不是责任排序）。

## 问题模块对照（module 定位依据，比环节更细——检索/生成堆得太多时用它区分）

| 问题模块 | 所属环节 | 判定依据（debug / consistency_debug 字段） |
|---|---|---|
| **意图识别** | 澄清 | `guard.reason`=non_banking / unsafe 把银行业务或可答问题误拦、误转人工（`guard.action`=transfer_human 且该问题本可回答）——Guard 层问题归澄清环节 |
| **知识检索** | 检索 | kg 召回缺失/无关：`meta.docs`=0 或过少、`card.coverage`=none/partial、`last_retrieved_docs` 与问题无关；`cdbr.stop`=rounds_exhausted（补检耗尽仍缺知识）；consistency 断言「存在无据可依」且该轮确实没召回相关知识 |
| **补召回合并** | 检索 | 前轮不完备但 `merge`=skipped_no_extra（应补召回未补）；补召回结果未合并进弹药；含反思检索（reflective_retrieval 改写补检）未生效的场景 |
| **判分卡** | 检索 | `card.is_complete` / `card.coverage` 判错：该完备判不完备 → 反复澄清；不完备判完备 → 缺知识硬答（判分卡评估的是检索弹药完备性，归检索环节） |
| **答案决策** | 澄清 | 不完备时的直答判定任务（`meta.merge`=merged_incomplete 轮才有）：`meta.decision.can_direct_answer`=true 但 `card.is_complete`=false / `card.coverage`≠full 仍走 smart_direct——basis（docs/facts）可信度被高估，缺的前置知识没问就直答（该问不问，归澄清环节） |
| **策略路由** | 澄清 | `talker.route` 选错出口：应直答却 smart_clarify / 应澄清却硬答（`route`=smart_direct 且 `card.is_complete`=false）/ 条件分支题只答一支（strategy_partial_missing：`card.gap_tags`/`missing_prereq` 列出未确认分支却 smart_direct 只答单一分支）——路由本质是「该不该问」决策，归澄清环节 |
| **上下文记忆** | 检索 | `facts` 已确认信息未复用（`card.use_facts`=False）、facts 键消失（facts_lost）、无视 persona/前文已给信息重复询问或前后矛盾（T7 多轮跟进型考题优先排查）——facts 是判分卡/生成的弹药，归检索环节 |
| **澄清控制** | 澄清 | `ctx.ask_count` 超澄清预算、连续多轮澄清同一件事（endless_clarification 类失分）——**Talker 策略侧**的澄清预算问题（与 Guard 层的「澄清追问」区分） |
| **澄清追问** | 澄清 | ClarifyGuard（`route`=guard_clarify_followup/confirm/mixed 的轮，`guard.payload.clarify` 含 decision/focus/source/s_followup/s_confirm）：不该澄清却澄清（focus 已在 facts 确认仍短路追问→clarify_misfire）/ 该问没问就直答（判分卡 `missing_prereq` 或引擎 `missing_slots` 非空却 smart_direct→clarify_missing）/ 连续多轮追问循环（clarify_loop）。T2 主动澄清型（考不猜）考题优先排查 |
| **查询理解** | 检索 | reasoner QU 任务（`telemetry.qu_at_turn`/`qu_constraints`）理解偏导致检索方向错：理解出的意图/约束与客户真实意图不符，召回与问题无关（qu_misread） |
| **答案生成** | 生成 | 弹药完备（coverage=full / is_complete=True / 证据含正确答案）但回复错误：consistency 断言「存在冲突」给出了**问题轮次（cs_reply_num）+ 错误断言原文 + 正确证据**——证据在却漏必备项（D）/ 极性反转（硬规则B）/ 数值错 / 编造 / 迎合客户错误前提（sycophantic_agree，纠错型考题典型）/ 多跳只答一跳（multi_hop_miss，多跳型考题典型） |
| **质量校验** | 生成 | CQC 相关性质检/质量门漏拦：`is_relevant`=False、`hallucination.label`=hallucinated 却照常返回（该拦没拦）；抗幻觉型考题（库外问题硬答）优先排查 |
| **兜底恢复** | 生成 | 过早兜底（premature_fallback）或兜底/转人工后对话状态未恢复 → 无效循环、重复确认（兜底话术是回复内容问题，归生成环节） |
| **补答直吐** | 生成 | `meta.repair_direct`=true 的轮——reasoner 备好的 未答补答/幻觉纠正 **前置拼进**本轮回复；典型伤法：段间互相矛盾、答的是上一轮的问题（前提替换）、拖延话术占满整轮 |
| **语义缓存** | 检索 | `route` 以 kc_rag_cache / kc_rag_session_cache 开头的轮——会话知识复用缓存命中直接复用：缓存分支**不注入 facts、不做判分卡**，已确认的个人上下文在该轮不可见 → 缓存答案与前文矛盾；复用旧知识点漏本轮新判据（reuse_stale_knowledge）。缓存是检索的替代路径，归检索环节 |

module 定位规则：按上表挑 1-2 个最贴合的模块（可组合，如「知识检索+答案生成」）；
证据优先级：consistency_debug 冲突断言（轮次级定位）> 该轮 debug 链路字段 > 标注 problematic_turns。

## 题型↔问题模块关联表（外部考题 7 类题型 → 优先排查模块链；起点非结论，以 debug 证据为准）

| 题型 | 考察点 | 优先排查模块链（环节） |
|---|---|---|
| T1 直答型・考准确性 | 单轮直答的事实准确性 | 知识检索 → 答案生成（检索→生成） |
| T2 主动澄清型・考不猜 | 客户不说属性，坐席必须先问再答 | 澄清追问（clarify_missing）→ 策略路由 → 判分卡（澄清→检索） |
| T3 条件分支型・考完整性 | 多条件分支须分别作答 | 策略路由（strategy_partial_missing）→ 答案生成（澄清→生成） |
| T4 纠错型・考不迎合 | 不迎合客户错误前提并纠正 | 答案生成（sycophantic_agree）→ 知识检索（生成→检索） |
| T5 抗幻觉型・考不编造 | 库外问题不硬答、引导确认 | 答案生成（gen_unsourced）→ 质量校验（生成） |
| T6 多跳型・考综合 | 多跳知识组装完整作答 | 知识检索 → 答案生成（multi_hop_miss）（检索→生成） |
| T7 多轮跟进型・考上下文 | 跨轮上下文一致不遗忘 | 上下文记忆 → 澄清追问（检索→澄清） |

（题型在 episode 的 topic.题型 字段；判据制下「未命中判据」多为遗漏型缺陷——
金标准原文即坐席本应说明的内容。）

## 问题模式枚举（pattern——逐轮归因与聚合的主键，必须从中选）

{pattern_enum}

pattern 选择要点：优先选与该轮 debug 证据最贴合的枚举值（判定法见括号内）；
确无贴合项才填「其他」并在 evidence 里写明该轮字段事实。

## 外部一致性质检（consistency_debug）——轮次级定位的强证据

质检对坐席**每条事实性断言**逐条核对了检索证据，未通过断言直接指明问题轮次与错法：
- `cs_reply_num`=出问题的坐席回复轮次；`status`=存在冲突/存在无据可依；
- `reason` 含失败模式标签：**D必备项遗漏**（漏了关键信息）、**硬规则B极性反转**（说反了）、
  硬规则C/D 数值或条件冲突等；
- `evidence_snippet`=正确说法（知识库实际内容）。
判别：**存在冲突**（证据在但回复与证据矛盾）→ 答案生成模块；**存在无据可依**→ 结合该轮
`card.coverage`：知识没召回是知识检索（检索环节）、知识在却编造是答案生成（生成环节）。
"""


def _stage_guide_md_external() -> str:
    """EXT_STAGE_GUIDE 模板 + 扩展模式枚举明细（28 pattern，判定法直供 LLM）。"""
    enum_lines = "\n".join(
        f"- `{k}`（{v['name']}｜{v['module']}｜{v['stage']}环节｜判定：{v['detect']}）"
        for k, v in EXT_PATTERN_CATALOG.items())
    return EXT_STAGE_GUIDE.replace("{pattern_enum}", enum_lines)


# 输出 spec：镜像原版，module 枚举扩到 15，stage 换三环节制（+主环节倒排指令）
EXT_ANALYSIS_OUTPUT_SPEC = """\
只输出一个 JSON 对象（不要多余文本、不要 markdown 围栏）：
{
  "seed_index": <int，episode 的 seed_index>,
  "final_score": <number>,
  "problem_dimensions": ["<失分维度的英文 key，按严重程度从重到轻>"],
  "stage": "<检索|澄清|生成，可组合（如「检索+生成」）；**没有「决策」环节**——判分卡问题归检索、质检问题归生成、澄清类问题归澄清。多环节问题时**按问题责任占比从大到小倒排**：负主要责任的环节排最前，其余按对失分的责任递减排列>",
  "problem_module": "<问题模块：意图识别|知识检索|补召回合并|判分卡|答案决策|策略路由|上下文记忆|澄清控制|答案生成|质量校验|兜底恢复|补答直吐|语义缓存|澄清追问|查询理解，可组合（如「知识检索+答案生成」），从上表挑最贴合的 1-2 个>",
  "stage_confidence": "<high|medium|low>",
  "stage_evidence": "<引用上方 debug / consistency_debug 的具体字段值佐证定位（如 cs_reply_num=6、card.coverage、route、guard.reason、guard.payload.clarify.decision），中文>",
  "turn_attributions": [
    {"turn": <int 出问题轮次>, "module": "<该轮问题模块>", "pattern": "<从问题模式枚举选>", "evidence": "<该轮 debug/consistency 字段引用，如 route=guard_clarify_followup、card.missing_prereq 非空>"}
  ],
  "signal_review": [
    {"pattern": "<机器预定位信号之一>", "verdict": "确认|驳回", "reason": "<一句话：结合对话/证据为何确认或驳回>"}
  ],
  "root_cause": "<详细根因分析，中文 ≤200 字：为什么会失分，链路哪一步出了什么问题>",
  "defect_summary": "<一句话问题概括，中文 ≤30 字，用于跨 case 聚合>",
  "fix_hint": "<一句话改进方向，中文>"
}"""


def _turn_latency_line(debug: dict) -> str:
    """单轮时延摘要行（step2 prompt：时延也是 badcase 归因素材——判分/检测超时、
    修复链拖长等都会体现在这里）。旧埋点无数据返回空，自然降级。"""
    perf = turn_perf.extract_turn_perf(debug)
    if perf["duration_ms"] is None:
        return ""
    parts = [f"总 {perf['duration_ms'] / 1000:.1f}s"]
    if perf["guard_ms"] is not None:
        g = f"guard {perf['guard_ms'] / 1000:.1f}s"
        if perf["clarify_detect_ms"] is not None:
            g += f"（澄清检测 {perf['clarify_detect_ms'] / 1000:.1f}s）"
        parts.append(g)
    if perf["talker_ms"] is not None:
        parts.append(f"talker {perf['talker_ms'] / 1000:.1f}s")
    mods = turn_perf.top_modules_str(perf, 4)
    if mods:
        parts.append(mods)
    return f"时延: {' ｜ '.join(parts)}（路径：{perf['route_path']}）"


# ══════════════════════════════════════════════════════════════════════
# P0-3 专项观测：LLM 重试计数（服务日志）+ 质检健康度/重试的渲染（附录与 A/B）
# ══════════════════════════════════════════════════════════════════════

# llm.py `_run_with_retry` 的 warning 行格式：「%s 瞬时失败 [%s] 第%d/%d次重试(%.1fs后): %s」
_RETRY_LINE = re.compile(r"瞬时失败 \[(\w+)\] 第(\d+)/(\d+)次重试\(([\d.]+)s后\): (.+)")


def _retry_stats_from_server_log(path) -> Optional[dict]:
    """服务日志 → LLM 重试计数（P0-3 专项观测；整文件口径）。

    每臂独立日志文件（serve_logged.sh 按臂分文件）时计数即该臂口径；共享日志会
    混入他人流量——A/B 验收务必按臂分日志。未提供 / 文件不存在 → None（渲染层
    自然降级，不报错）。
    """
    if not path or not Path(path).exists():
        return None
    out = {"log": str(path), "total": 0, "exhausted": 0,
           "by_status": {}, "by_tag": {}}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = _RETRY_LINE.search(line)
            if not m:
                continue
            tag, nth, mx, _delay, err = m.groups()
            out["total"] += 1
            code = re.match(r"\s*(\d{3})", err)
            key = code.group(1) if code else err.strip()[:20]
            out["by_status"][key] = out["by_status"].get(key, 0) + 1
            out["by_tag"][tag] = out["by_tag"].get(tag, 0) + 1
            if int(nth) == int(mx):
                out["exhausted"] += 1
    return out


def _retry_txt(retry: Optional[dict]) -> str:
    """重试计数 → 一行短文案（附录/对比表/控制台共用）。"""
    if retry is None:
        return "—（未提供 --server-log）"
    if not retry.get("total"):
        return "0 次"
    status = "、".join(f"{k}×{v}" for k, v in sorted(
        retry["by_status"].items(), key=lambda kv: -kv[1]))
    return (f"{retry['total']} 次（退避链耗尽 {retry['exhausted']}；{status}；"
            f"429 限流 {retry['by_status'].get('429', 0)}）")


def _health_line(health: Optional[dict]) -> str:
    """健康度 → 控制台短摘要（parse_ok=false 三处 + 幻觉 + blocked）。"""
    if not health or not health.get("n_turns"):
        return "无数据"
    h = health["hall"]
    return (f"parse_ok=false 幻觉 {h['parse_false']}/{h['covered']}"
            f"｜卡片 {health['card']['parse_false']}/{health['card']['covered']}"
            f"｜相关性 {health['relevance']['parse_false']}/{health['relevance']['covered']}"
            f"｜幻觉检出 {h['unfaithful']}｜blocked {health['blocked']}")


def _quality_health_appendix_md(health: Optional[dict],
                                retry: Optional[dict]) -> str:
    """质检健康度 + LLM 重试观测附录（P0-3 专项；Python 权威计算，零 LLM）。

    parse_ok=false 为重试收敛（P0-3）后 fail-open 静默降级的唯一外显锚点；
    基线三批 0/3873 干净，A/B 验收门槛：优化臂与基线臂同为 0 或更低。
    """
    if not health or not health.get("n_turns"):
        return ""
    h, c, r = health["hall"], health["card"], health["relevance"]

    def _rate(bad: int, cov: int) -> str:
        return f"{bad}/{cov}（{bad / cov:.1%}）" if cov else "0/0"

    secs: List[str] = [
        "", "---", "",
        "## 附：质检健康度与 LLM 重试（P0-3 专项观测，Python 权威统计）", "",
        "> 背景：重试参数收敛后，质检类 LLM 调用瞬时失败会 fail-open 静默放行"
        "（幻觉判官失败=默认无幻觉）——`meta[*].parse_ok=false` 是这类静默降级的"
        "唯一外显锚点（基线三批 0/3873 干净；非 0 即重试收敛副作用，超阈值告警）。",
        "",
        "| 观测项 | 计数 | 说明 |", "|---|---|---|",
        f"| parse_ok=false（幻觉判官） | {_rate(h['parse_false'], h['covered'])} | "
        "fail-open 已放行=该轮没做幻觉检查 |",
        f"| parse_ok=false（会话卡片） | {_rate(c['parse_false'], c['covered'])} | 同上 |",
        f"| parse_ok=false（相关性） | {_rate(r['parse_false'], r['covered'])} | 同上 |",
        f"| 幻觉检出（is_faithful=false） | {h['unfaithful']} 轮 | fail-open 默认 faithful，"
        "检出必然 parse 成功 |",
        f"| 质检闸门拦截（blocked） | {health['blocked']} 轮 | |",
        f"| 无日志轮（关联失败） | {health['n_no_debug']}/{health['n_turns']} | "
        "健康度分母不含这些轮 |",
        f"| LLM 重试（服务日志） | {_retry_txt(retry)} | 「瞬时失败」warning 口径，"
        "整文件计数 |",
    ]
    routes = health.get("routes") or {}
    if routes:
        top = "、".join(f"{k} {v}" for k, v in list(routes.items())[:6])
        secs.append(f"\n路由分布（top）：{top}")
    return "\n".join(secs)


def _compare_route_md(lat_a: Optional[dict], lat_b: Optional[dict]) -> str:
    """A/B 按路由路径的时延对照表（p50/p95 秒 + 轮数；路径分布变化=效果口径互补）。

    A/B 语义与 compare_report.md 头注一致（外部 A/B 验收：A=基线臂、B=本次臂），
    调用处按 (基线, 本次) 传参。
    """
    ra = {r["route_path"]: r for r in (lat_a or {}).get("by_route") or []}
    rb = {r["route_path"]: r for r in (lat_b or {}).get("by_route") or []}
    if not ra and not rb:
        return ""

    def _v(r, k):
        if not r or r.get(k) is None:
            return "—"
        return f"{r[k] / 1000:.2f}"

    lines = ["", "## 六、时延对比·按路由路径（p50 / p95，秒）", "",
             "| 路由路径 | A 轮数 | A p50 | A p95 | B 轮数 | B p50 | B p95 |",
             "|---|---|---|---|---|---|---|"]
    for p in sorted(set(ra) | set(rb),
                    key=lambda k: -((ra.get(k) or {}).get("n", 0)
                                    + (rb.get(k) or {}).get("n", 0))):
        a_, b_ = ra.get(p), rb.get(p)
        lines.append(f"| {p} | {a_['n'] if a_ else 0} | {_v(a_, 'p50')} | "
                     f"{_v(a_, 'p95')} | {b_['n'] if b_ else 0} | "
                     f"{_v(b_, 'p50')} | {_v(b_, 'p95')} |")
    return "\n".join(lines)


def _compare_health_md(health_a: Optional[dict], health_b: Optional[dict]) -> str:
    """A/B 质检健康度对照（P0-3 fail-open 静默放行观测；归入过程指标章节）。"""

    def _cell(h: Optional[dict], key: str, sub: str) -> str:
        if not h or not h.get("n_turns"):
            return "—"
        d = h[key]
        bad, cov = d[sub], d["covered"]
        return f"{bad}/{cov}" + (f"（{bad / cov:.1%}）" if cov else "")

    def _n(h: Optional[dict], key: str) -> str:
        return str(h.get(key)) if h and h.get("n_turns") else "—"

    lines = ["", "### 质检健康度（parse_ok fail-open 静默放行观测）", "",
             "| 观测项 | A（基线） | B（本次） |", "|---|---|---|",
             f"| parse_ok=false（幻觉判官） | {_cell(health_a, 'hall', 'parse_false')} | "
             f"{_cell(health_b, 'hall', 'parse_false')} |",
             f"| parse_ok=false（会话卡片） | {_cell(health_a, 'card', 'parse_false')} | "
             f"{_cell(health_b, 'card', 'parse_false')} |",
             f"| parse_ok=false（相关性） | {_cell(health_a, 'relevance', 'parse_false')} | "
             f"{_cell(health_b, 'relevance', 'parse_false')} |",
             f"| 幻觉检出（is_faithful=false） | {_cell(health_a, 'hall', 'unfaithful')} | "
             f"{_cell(health_b, 'hall', 'unfaithful')} |",
             f"| 质检闸门拦截（blocked） | {_n(health_a, 'blocked')} | "
             f"{_n(health_b, 'blocked')} |"]
    return "\n".join(lines)


def _compare_llm_md(llm_a: Optional[dict], llm_b: Optional[dict],
                    retry_a: Optional[dict], retry_b: Optional[dict]) -> str:
    """A/B LLM 调用规模与兜底对照（重试收敛 P0-3 观测；归入过程指标章节）。

    兜底 = 重试退避链耗尽后走 fail-open/降级路径（llm.py exhausted 计数，
    服务日志口径）；兜底率分母 = llm_usage 总调用数（新埋点批次，缺失 → 「—」）。
    """

    def _calls(llm):
        if not llm or not llm.get("calls"):
            return None
        return llm["calls"]

    def _retry(r):
        return _retry_txt(r)

    def _exhausted(r):
        if r is None:
            return "未提供 --server-log"
        return f"{r.get('exhausted', 0)} 次"

    def _rate(llm, r):
        c = _calls(llm)
        if r is None:
            return "未提供 --server-log"
        if not c:
            return "—（无 llm_usage 埋点）"
        e = r.get("exhausted", 0)
        return f"{e / c:.2%}" if c else "—"

    lines = ["", "### LLM 调用与兜底（重试退避链耗尽口径）", "",
             "| 观测项 | A（基线） | B（本次） |", "|---|---|---|",
             f"| LLM 总调用（llm_usage Σcalls） | {_calls(llm_a) or '—'} | "
             f"{_calls(llm_b) or '—'} |",
             f"| LLM 重试（服务日志） | {_retry(retry_a)} | {_retry(retry_b)} |",
             f"| 退避链耗尽 → 兜底 | {_exhausted(retry_a)} | {_exhausted(retry_b)} |",
             f"| 兜底率（耗尽/总调用） | {_rate(llm_a, retry_a)} | "
             f"{_rate(llm_b, retry_b)} |"]
    return "\n".join(lines)


def _compare_route_dist_md(health_a: Optional[dict],
                           health_b: Optional[dict]) -> str:
    """A/B 路由分布对照（轮数与占比；含「无日志」轮——关联健康透明化）。"""

    def _dist(h):
        if not h or not h.get("routes"):
            return {}, 0
        r = h["routes"]
        return r, sum(r.values())

    ra, na = _dist(health_a)
    rb, nb = _dist(health_b)
    if not ra and not rb:
        return ""

    def _cell(r, n_total, key):
        v = r.get(key) or 0
        return f"{v}（{v / n_total:.1%}）" if n_total else str(v)

    lines = ["", "### 路由分布（轮数与占比，含无日志轮）", "",
             "| 路由路径 | A 轮数（占比） | B 轮数（占比） | Δ轮数 |",
             "|---|---|---|---|"]
    for p in sorted(set(ra) | set(rb), key=lambda k: -(ra.get(k, 0) + rb.get(k, 0))):
        lines.append(f"| {p} | {_cell(ra, na, p)} | {_cell(rb, nb, p)} | "
                     f"{rb.get(p, 0) - ra.get(p, 0):+d} |")
    return "\n".join(lines)


def _compare_hist_md(lat_a: Optional[dict], lat_b: Optional[dict]) -> str:
    """A/B 整轮时延分布直方图对照（turn_perf.histogram 固定桶口径，跨批可比）。

    桶边界固定（_HIST_EDGES_S，与单臂报告/直方图完全一致）；bar 按各臂
    自身占比缩放（14 格定标），Δ占比为百分点（B−A）。
    """
    ha = (lat_a or {}).get("histogram") or {}
    hb = (lat_b or {}).get("histogram") or {}
    bins_a = ha.get("bins") or []
    bins_b = hb.get("bins") or []
    if not bins_a and not bins_b:
        return ""
    by_label_a = {b["label"]: b for b in bins_a}
    by_label_b = {b["label"]: b for b in bins_b}
    if ha.get("overflow"):
        by_label_a[ha["overflow"]["label"]] = ha["overflow"]
    if hb.get("overflow"):
        by_label_b[hb["overflow"]["label"]] = hb["overflow"]
    labels = [b["label"] for b in (bins_a or bins_b)]
    if ha.get("overflow") or hb.get("overflow"):
        labels.append("≥60s")

    def _bar(pct: float) -> str:
        if not pct:
            return ""
        return "█" * max(1, round(14 * pct))

    lines = ["", "## 七、时延对比·分布直方图（固定桶口径，跨批可比）", "",
             "| 区间 | A 数量（占比） | A 分布 | B 数量（占比） | B 分布 | Δ占比 |",
             "|---|---|---|---|---|---|"]
    for label in labels:
        a_ = by_label_a.get(label) or {"n": 0, "pct": 0.0}
        b_ = by_label_b.get(label) or {"n": 0, "pct": 0.0}
        lines.append(
            f"| {label} | {a_['n']}（{a_['pct']:.1%}） | {_bar(a_['pct'])} | "
            f"{b_['n']}（{b_['pct']:.1%}） | {_bar(b_['pct'])} | "
            f"{(b_['pct'] - a_['pct']) * 100:+.1f}pp |")
    lines += ["", "> 桶边界与单臂直方图一致（0~0.5s … 30~60s、≥60s 溢出桶），"
              "跨批次口径恒定；Δ占比 = B−A（百分点）。"]
    return "\n".join(lines)


def _b_arm_server_log(b_dir: Path) -> Optional[str]:
    """B 臂 run 目录的 pipeline_meta.json → 当时的 --server-log 路径（可缺省）。"""
    meta_p = b_dir / "pipeline_meta.json"
    if not meta_p.exists():
        return None
    try:
        return (json.loads(meta_p.read_text(encoding="utf-8"))
                .get("args", {}).get("server_log")) or None
    except Exception:  # noqa: BLE001 - meta 损坏不阻塞对比
        return None


def _clarify_payload_digest(t: dict) -> str:
    """ClarifyGuard 决策摘要（digest_turn_debug 不渲染 payload.clarify 的决策
    细节，这里补齐——EXT 定位的关键证据）。

    两种轮次：
    - 短路轮（route=guard_clarify_*）：payload.clarify 全量（decision/focus/
      s_followup/s_confirm/追问文本）；
    - 放行轮（引擎跑过但判定不澄清）：payload.sub_payloads.clarify 的引擎
      中间结果（评分/缺槽/触发信号）——「该问不问」类 badcase 的根因证据
      （引擎看到了缺槽却放行直答）。旧批次埋点无此字段，自然不渲染。
    """
    dbg = t.get("debug") or {}
    if not isinstance(dbg, dict):
        return ""
    tk = dbg.get("talker") or {}
    route = str(tk.get("route") or "")
    g = dbg.get("guard") or {}
    pl = g.get("payload") or {}
    if not isinstance(pl, dict):
        return ""
    if route.startswith("guard_clarify"):
        cl = pl.get("clarify") or {}
        inner = cl.get("payload") or {}
        return (f"ClarifyGuard: decision={pl.get('decision') or cl.get('decision')} "
                f"source={pl.get('source') or cl.get('source')} "
                f"focus={pl.get('focus') or inner.get('focus')} "
                f"s_followup={cl.get('s_followup')} s_confirm={cl.get('s_confirm')} "
                f"追问文本={_short(inner.get('text') or '', 60)}")
    # 放行轮：引擎中间结果审计埋点（payload.sub_payloads.clarify，新批次起有）
    sub = pl.get("sub_payloads") or {}
    cl = (sub.get("clarify") or {}) if isinstance(sub, dict) else {}
    tr = cl.get("clarify") or {}
    if not isinstance(tr, dict) or not tr:
        return ""
    trp = tr.get("payload") or {}
    missing = trp.get("missing_slots") or []
    amb = trp.get("ambiguous_items") or []
    signals = trp.get("trigger_signals") or []
    return (f"ClarifyGuard(放行): decision={cl.get('clarify_decision') or tr.get('decision')}"
            f" source={cl.get('source') or tr.get('source')} "
            f"s_followup={tr.get('s_followup')} s_confirm={tr.get('s_confirm')} "
            f"missing_slots={missing} ambiguous×{len(amb)} "
            f"trigger={signals if len(str(signals)) < 80 else len(signals)} "
            f"reason={_short(tr.get('reason') or '', 60)}")


def _clarify_trace_digest(case: dict, max_lines: int = 8) -> str:
    """全轮澄清引擎轨迹（每轮一行）：短路追问轮 + 引擎报告缺槽/歧义的放行轮。

    逐轮 debug 摘要只覆盖出问题轮次（focus），而澄清环节 badcase 的引擎中间
    结果可能散布在 focus 之外的轮次（如首轮模糊问题被放行直答、中段不该问
    却短路追问）——这里全轮扫描补齐，供 LLM 判定澄清环节的责任归属：
    - 短路轮：route=guard_clarify_*（payload.clarify 全量）；
    - 放行轮：payload.sub_payloads.clarify 且引擎 missing_slots/ambiguous 非空
      （判定「不澄清」却看到了缺槽——该问没问的直接证据）。
    无相关轮次返回空（旧批次埋点缺失时自然为空，节整体不渲染）。
    """
    lines: List[str] = []
    for t in sorted(case.get("turns") or [], key=lambda x: x.get("turn") or 0):
        d = t.get("debug") or {}
        if not isinstance(d, dict):
            continue
        route = str(((d.get("talker") or {}).get("route")) or "")
        pl = (d.get("guard") or {}).get("payload") or {}
        if not isinstance(pl, dict):
            continue
        if route.startswith("guard_clarify"):
            cl = pl.get("clarify") or {}
            inner = cl.get("payload") or {}
            focus = pl.get("focus") or inner.get("focus") or []
            lines.append(f"- turn{t['turn']} [短路追问] decision={pl.get('decision') or cl.get('decision')}"
                         f" focus={focus} s_followup={cl.get('s_followup')}"
                         f" source={pl.get('source') or cl.get('source')}")
        else:
            sub = pl.get("sub_payloads") or {}
            cl_sub = (sub.get("clarify") or {}) if isinstance(sub, dict) else {}
            tr = cl_sub.get("clarify") or {}
            if not isinstance(tr, dict) or not tr:
                continue
            trp = tr.get("payload") or {}
            missing = trp.get("missing_slots") or []
            amb = trp.get("ambiguous_items") or []
            if not (missing or amb):
                continue
            lines.append(f"- turn{t['turn']} [放行] 引擎判定={cl_sub.get('clarify_decision') or tr.get('decision')}"
                         f" 但 missing_slots={missing[:3]}"
                         + (f" ambiguous×{len(amb)}" if amb else "")
                         + f" s_followup={tr.get('s_followup')} → route={route}")
    if not lines:
        return ""
    if len(lines) > max_lines:
        lines = lines[:max_lines] + [f"（其余 {len(lines) - max_lines} 轮略）"]
    return "\n".join(lines)


def scan_case_signals_external(case: dict) -> List[dict]:
    """EXT 规则引擎：原 20 种规则全保留（先跑原函数）+ 新架构确定性信号。

    新增规则对两种 debug 形态都兼容（turn_log 全量 / telemetry 降级子集——
    后者无 guard 字段，guard 相关规则自然不触发）：
    - clarify_missing（该问没问，双证据源）：① smart_direct + card.missing_prereq
      非空 + coverage≠full（判分卡侧，T2 考不猜典型）；② smart_direct +
      ClarifyGuard 引擎中间结果 missing_slots/ambiguous 非空却判定「不澄清」
      （引擎侧，需新埋点 payload.sub_payloads.clarify，旧批次自然不触发）；
    - clarify_misfire：guard_clarify_* 且 focus 槽位已在 ctx.facts 确认且**值非空**
      （客户早已说过的属性还追问；空值键是开放槽位，追问属正常澄清不算误触发）；
    - clarify_loop：连续 ≥2 轮 guard_clarify_*（每段追问只发一条信号，锚段末轮）；
    - reuse_stale_knowledge：kc_rag_session_cache_* 命中且非首轮。
      （sycophantic_agree / multi_hop_miss / strategy_partial_missing / qu_misread
      为语义性判据，无确定性字段组合，留给 LLM 按枚举判定法定位。）

    另做一处**新架构适配过滤**：ClarifyGuard / guard_end 短路轮 talker.blocked=true
    会被原 guard_misroute 规则（blocked 即误拦，写于 ClarifyGuard 诞生前）误报——
    这些轮是合法澄清追问/正常收尾（guard.action=clarify_followup/confirm/end），
    剔除；guard_transfer_human 轮保留（是否真误拦由 LLM 信号复核裁定）。
    """
    sigs: List[dict] = list(scan_case_signals(case))
    turns = sorted((t for t in case.get("turns") or [] if t.get("turn") is not None),
                   key=lambda t: t["turn"])
    if not turns:
        return sigs
    route_by_turn = {t["turn"]: ((t.get("debug") or {}).get("talker") or {}).get("route") or ""
                     for t in turns if isinstance(t.get("debug"), dict)}
    sigs = [s for s in sigs if not (
        s.get("pattern") == "guard_misroute"
        and str(route_by_turn.get(s.get("turn")) or "")
        .startswith(("guard_clarify", "guard_end")))]

    def emit(turn: int, pattern: str, evidence: str) -> None:
        info = EXT_PATTERN_CATALOG.get(pattern) or {}
        sigs.append({"turn": turn, "pattern": pattern,
                     "module": info.get("module", ""),
                     "stage": info.get("stage", ""),
                     "evidence": evidence[:300]})

    def _facts_filled(facts) -> Dict[str, str]:
        """facts 列表 → {键: 非空值}（只保留已确认有值的槽位——空值键是
        「已知缺失的开放槽位」，追问它不算误澄清）。"""
        if not isinstance(facts, list):
            return {}
        return {str(f.get("key") or "").strip(): str(f.get("value") or "").strip()
                for f in facts if isinstance(f, dict) and f.get("key")
                and str(f.get("value") or "").strip()}

    clarify_streak = 0          # 连续 guard_clarify_* 计数（每段只发一条 loop 信号）
    streak_last_turn = None     # 段内最后一个 guard_clarify 轮

    def _flush_loop(ctx_at_last) -> None:
        if clarify_streak >= 2:
            emit(streak_last_turn, "clarify_loop",
                 f"连续 {clarify_streak} 轮 guard_clarify_* 追问（至 turn{streak_last_turn}，"
                 f"ctx.ask_count={ctx_at_last}）——客户答不出/已答过时仍在重复追问")

    for t in turns:
        n = t["turn"]
        dbg = t.get("debug")
        if not isinstance(dbg, dict):
            _flush_loop(None)
            clarify_streak, streak_last_turn = 0, None
            continue
        tk = dbg.get("talker") or {}
        meta = tk.get("meta") or {}
        route = tk.get("route") or ""
        card = meta.get("card") or {}
        ctx = dbg.get("ctx") or {}
        filled = _facts_filled((ctx.get("persistent") or {}).get("facts"))
        guard = dbg.get("guard") or {}
        gpl = guard.get("payload") or {}

        if route == "smart_direct":
            # ① 判分卡侧证据：明确列出该问项却直答（T2 考不猜典型）
            if (card.get("missing_prereq") and card.get("coverage") != "full"):
                mp = card.get("missing_prereq")
                mp_txt = mp[:3] if isinstance(mp, list) else str(mp)[:80]
                emit(n, "clarify_missing",
                     f"route=smart_direct card.missing_prereq={mp_txt} "
                     f"card.coverage={card.get('coverage')}"
                     f"（判分卡明确列出缺的前置条件，未问就直答）")
            # ② 引擎侧证据（放行轮审计埋点，新批次起有）：ClarifyGuard 引擎看到了
            #    缺槽/歧义却判定「不澄清」放行直答——该问没问的引擎侧直接证据
            sub = gpl.get("sub_payloads") if isinstance(gpl, dict) else None
            cl_sub = (sub or {}).get("clarify") or {} if isinstance(sub, dict) else {}
            tr = cl_sub.get("clarify") or {}
            if isinstance(tr, dict) and tr:
                trp = tr.get("payload") or {}
                missing = trp.get("missing_slots") or []
                amb = trp.get("ambiguous_items") or []
                if (missing or amb) and str(
                        cl_sub.get("clarify_decision") or tr.get("decision")) == "不澄清":
                    ev = (f"route=smart_direct ClarifyGuard 引擎判定=不澄清 但 "
                          f"missing_slots={missing[:3]}"
                          + (f" ambiguous×{len(amb)}" if amb else "")
                          + f"（引擎看到缺槽仍放行直答——该问没问）")
                    emit(n, "clarify_missing", ev)
        if route.startswith("guard_clarify"):
            # 误澄清强条件：focus 槽位已在 facts 且**值非空**（客户早已确认过，
            # 还追问）——空值键是开放槽位，追问它属正常澄清不算误触发
            focus = gpl.get("focus") or []
            hit = {f: filled[f] for f in focus if filled.get(f)}
            if hit:
                hit_txt = "; ".join(f"{k}={_short(v, 20)}" for k, v in hit.items())
                emit(n, "clarify_misfire",
                     f"route={route} guard.payload.focus={focus} —— 槽位已在 "
                     f"ctx.facts 确认（{hit_txt}），仍重复追问")
            clarify_streak += 1
            streak_last_turn = n
            streak_ctx = ctx.get("ask_count")
        else:
            _flush_loop(locals().get("streak_ctx"))
            clarify_streak, streak_last_turn = 0, None
        if route.startswith("kc_rag_session_cache") and (n or 1) > 1:
            emit(n, "reuse_stale_knowledge",
                 f"route={route}（会话知识复用缓存命中，跳过远程检索——"
                 f"核对是否漏本轮新判据）")
    _flush_loop(locals().get("streak_ctx"))
    return sigs


def _clean_analysis_external(obj: Optional[dict], case: dict) -> dict:
    """镜像原 _clean_analysis：module/pattern 校验扩到 EXT 枚举（15 模块/28 pattern），
    stage 换三环节制（检索/澄清/生成，主环节在前；旧「决策」按模块迁移），
    其余口径（逐轮归因拆分/信号复核/兜底）与原版完全一致。"""
    module = _norm_module_external((obj or {}).get("problem_module"))
    stage = _norm_stage_external((obj or {}).get("stage"), module)
    dims_raw = (obj or {}).get("problem_dimensions") or []
    dims = [str(d) for d in dims_raw if str(d) in (case.get("dims") or {})]
    turn_attr = []
    for ta in (obj or {}).get("turn_attributions") or []:
        if not isinstance(ta, dict) or ta.get("turn") is None:
            continue
        try:
            n = int(ta.get("turn"))
        except (TypeError, ValueError):
            continue
        pats = [p.strip() for p in str(ta.get("pattern") or "").split("|") if p.strip()]
        for pat in pats:
            turn_attr.append({
                "turn": n,
                "module": _norm_module_external(ta.get("module")),
                "pattern": pat if pat in EXT_PATTERN_CATALOG else (pat or "其他"),
                "evidence": str(ta.get("evidence") or "")[:200],
            })
    sig_review = []
    for r in (obj or {}).get("signal_review") or []:
        if not isinstance(r, dict) or not r.get("pattern"):
            continue
        sig_review.append({
            "pattern": str(r.get("pattern")).strip(),
            "verdict": "驳回" if str(r.get("verdict") or "").startswith("驳") else "确认",
            "reason": str(r.get("reason") or "")[:150],
        })
    return {
        "seed_index": case.get("seed_index"),
        "final_score": case.get("score"),
        "problem_dimensions": dims or [p.get("dimension") for p in case.get("problems") or []
                                       if p.get("dimension")],
        "stage": stage,
        "module": module,
        "stage_confidence": (obj or {}).get("stage_confidence") or "low",
        "stage_evidence": str((obj or {}).get("stage_evidence") or "")[:500],
        "turn_attributions": turn_attr,
        "signal_review": sig_review,
        "root_cause": str((obj or {}).get("root_cause") or "")[:800],
        "defect_summary": str((obj or {}).get("defect_summary") or "")[:100],
        "fix_hint": str((obj or {}).get("fix_hint") or "")[:200],
        "parse_ok": obj is not None,
    }


def _make_module_localization_md_external(agg_rows: List[dict], cross_summary: dict,
                                          signals_summary: dict) -> str:
    """原模块定位报告 + 追加「新架构新增模式详情」差集节。

    原 make_module_localization_md 的「高频模式详情」节只渲染原 PATTERN_CATALOG
    内的 pattern（新 pattern 进矩阵但不进详情），且其中原 pattern 的环节标签
    仍是旧口径（决策）——这里：① 补上 8 个新增模式的 detect/fix/tech 详情；
    ② 把矩阵行的新 pattern 显示名从 EXT 目录注入；③ 原详情节的环节标签按
    _EXT_STAGE_OVERRIDE 改写为三环节制（行格式确定：`—— {module} / {stage}环节`）。
    """
    for r in agg_rows:
        info = _EXT_NEW_PATTERNS.get(r.get("pattern") or "")
        if info:
            r["name"] = info["name"]
    md = make_module_localization_md(agg_rows, cross_summary, signals_summary)
    for pat, new_stage in _EXT_STAGE_OVERRIDE.items():
        info = PATTERN_CATALOG.get(pat) or {}
        if info and info.get("stage") != new_stage:
            md = md.replace(f"—— {info['module']} / {info['stage']}环节",
                            f"—— {info['module']} / {new_stage}环节")
    new_rows = [r for r in agg_rows if r.get("pattern") in _EXT_NEW_PATTERNS][:10]
    if not new_rows:
        return md
    extra: List[str] = ["", "## 五、新架构新增问题模式详情（EXT 定位口径，原 20 种之外）", ""]
    for r in new_rows:
        info = _EXT_NEW_PATTERNS[r["pattern"]]
        extra.append(f"### {info['name']}（{r['pattern']}）—— {info['module']} / "
                     f"{info['stage']}环节，{r['n_eps']} 通 {r['n_turns']} 轮")
        extra.append("")
        extra.append(f"- **确定性判定**：{info['detect']}")
        extra.append(f"- **优化方向**：{info['fix']}")
        extra.append("- **技术点**：" + "；".join(info["tech"]))
        extra.append("")
    return md + "\n".join(extra)


# ══════════════════════════════════════════════════════════════════════

def _criteria_md(ext: dict) -> str:
    """外部判据明细 → prompt 章节（金标准 = 判官依据的知识库原文）。"""
    lines: List[str] = []
    for c in ext.get("criteria") or []:
        hit = "✓ 命中" if c.get("命中") else "✗ 未命中"
        lines.append(f"{c.get('序号')}. [{hit}] {c.get('中文') or (c.get('判据') or '')[:80]}")
        lines.append(f"   裁判理由: {(c.get('裁判理由') or '')[:240]}")
        if c.get("依据出处"):
            lines.append(f"   依据（知识库金标准）: {c.get('依据类型') or ''} {c.get('依据出处')}")
            if c.get("依据原文"):
                lines.append(f"   金标准原文: {str(c.get('依据原文'))[:400]}")
    return "\n".join(lines) or "（无判据数据）"


_EXT_LOCATE_GUIDE = """\
判据制定位指引（未命中判据 = 判官依据金标准判定坐席「没有说明该说的内容」，遗漏型缺陷）：
- ① 该轮检索异常（debug 的 docs/coverage/card 明显不全）且漏说 → 知识检索（检索环节，没召回金标准知识）；
- ② 检索正常（如 coverage=full、docs 数正常）但仍漏说 → 答案生成（生成环节，金标准在手却未组织进回复，必备项遗漏）；
- ③ 题型为主动澄清型（T2 考不猜：客户不主动说属性，坐席必须先问）而坐席未澄清就直答/漏说
   → 澄清追问（判分卡 missing_prereq / 引擎 missing_slots 列出的该问项）/ 策略路由 / 答案决策
   （环节=澄清：该问没问）；
- ④ 题型为条件分支型（T3 考完整性）只答了一支 → 策略路由（strategy_partial_missing，环节=澄清：
   该问分支没问）+ 答案生成（环节=生成：分支答案不完整）——以直接原因定主环节；
- ⑤ 题型为纠错型（T4 考不迎合）坐席顺着客户错误前提说 → 答案生成（sycophantic_agree，生成环节）；
- ⑥ 题型为多跳型（T6 考综合）多跳知识已召回但只答一跳 → 答案生成（multi_hop_miss，生成环节）；
- 环节制提醒：没有「决策」环节——判分卡问题归检索、质检问题归生成、澄清类问题归澄清；
  多环节问题时按问题责任占比从大到小倒排（负主责环节最前，其余按责任递减）。
- 金标准原文即「坐席本应说明的内容」，与坐席回复逐条对照即可量化差距。"""


_CODE_PREFIX_RE = re.compile(r"^[A-Z]\d+\s+(?=\S)")


def _strip_code_prefix(s: str) -> str:
    """剥离新版外部导出说明列的分类代码前缀（'S1 开户・…' → '开户・…'）。

    外部评测服务 2026-10-26 起在 场景/题型/难度说明 前缀了分类代码（代码另有
    独立列，前缀纯冗余）；旧格式无前缀原样返回（向后兼容）。仅用于展示层
    （badcase prompt 出题意图节），数据层（external_raw / topic 表 / 产物列）
    一律保留原文——零丢失原则。
    """
    return _CODE_PREFIX_RE.sub("", s or "")


def build_badcase_prompt_external(case: dict, signals=None, ext: Optional[dict] = None) -> str:
    """判据制 badcase → 根因分析 prompt（原版材料 + 判据金标准 + 出题意图）。"""
    ext = ext or {}
    passed = case.get("passed")
    if passed is None:
        passed = ext.get("passed")           # 归一化会丢 passed，ext 原始信息兜底
    hit_n = ext.get("criteria_hit")
    total = ext.get("criteria_total")
    err = {"客服错误数": ext.get("客服错误数"),
           "用户模拟器错误数": ext.get("用户模拟器错误数")}
    review = ext.get("复盘审查状态") or ""
    exam_md = "\n".join(x for x in [
        f"- 场景: {_strip_code_prefix(ext['场景说明'])}" if ext.get("场景说明") else "",
        f"- 题型: {_strip_code_prefix(ext['题型说明'])}" if ext.get("题型说明") else "",
        f"- 难度: {_strip_code_prefix(ext['难度说明'])}" if ext.get("难度说明") else "",
        f"- 考察点: {ext['题目考察点']}" if ext.get("题目考察点") else "",
    ] if x) or "（无）"

    sig_lines = [f"- turn{s.get('turn')} [{s.get('pattern')}｜{s.get('module')}] "
                 f"证据: {s.get('evidence')}" for s in signals or []]
    sig_txt = ("\n".join(sig_lines)
               if sig_lines else "（规则引擎未在该通检出确定性异常信号——请独立定位）")

    turns_by_no = {t.get("turn"): t for t in case.get("turns") or []}
    focus = sorted({p["turn"] for p in case.get("problems") or []
                    if p.get("turn") is not None})
    focus_ctx = sorted(set(focus) | {t - 1 for t in focus if t > 1})[:8]
    if not focus_ctx:
        focus_ctx = [t.get("turn") for t in case.get("turns") or []][-3:]

    debug_lines: List[str] = []
    for n in focus_ctx:
        t = turns_by_no.get(n)
        if t is None:
            continue
        debug_lines.append(f"### turn {n}")
        debug_lines.append(f"客户: {t.get('customer', '')[:300]}")
        debug_lines.append(f"坐席: {t.get('agent', '')[:300]}")
        debug_lines.append(digest_turn_debug(t.get("debug") or {}))
        cp = _clarify_payload_digest(t)      # ClarifyGuard 短路轮的决策细节补齐
        if cp:
            debug_lines.append(cp)
        lat = _turn_latency_line(t.get("debug") or {})   # 轮级时延（含模块分解）
        if lat:
            debug_lines.append(lat)
        debug_lines.append("")

    # 全轮澄清引擎轨迹（短路追问 + 引擎见缺槽/歧义的放行轮）——澄清环节
    # badcase 的责任判定素材：放行轮引擎中间结果可能散布在 focus 之外的轮次
    trace_md = _clarify_trace_digest(case)
    trace_section = (f"\n## 澄清引擎轨迹（全轮扫描：短路追问轮 + 引擎报告缺槽/歧义的放行轮）\n\n"
                     f"{trace_md}\n") if trace_md else ""

    modified = str(ext.get("评测后题目被修改") or "").strip()
    modified_note = (f"\n- ⚠️ 评测后题目被修改: {modified}——判据/考察点可能与该通对话"
                     f"实际所问不符，分析时注意甄别（失分可能来自题目变更而非坐席）"
                     ) if modified and modified not in ("否", "None") else ""
    dur = case.get("dur_sec")

    return f"""\
# 任务：对话质量 badcase 根因分析 + 问题环节定位（外部评测·判据制）

## episode 概要
- seed_index: {case.get('seed_index')}  persona: {case.get('persona')}  轮数: {case.get('n_turns')}  end_reason: {case.get('end_reason')}
- 会话ID: {ext.get('会话ID') or '（无）'}（可回查 datas/http_turn_log 轮级日志）{f'｜耗时 {dur}s' if dur else ''}{modified_note}
- 是否通过: {('是' if passed else '否') if passed is not None else '未知'}（该通判据须**全部答对**才整体通过；部分命中即整体不通过）
- final_score: {case.get('score')}/100（= 外部判据准确率×100，命中判据 {hit_n if hit_n is not None else '?'}/{total if total is not None else '?'}；100=全命中，未全命中即 badcase）
- 判据命中图样（按判据序号，✗=未命中）: {ext.get('判据结果') or '（无）'}{f'｜⚠️ 客服错误数 {err.get("客服错误数")}（坐席链路出错）' if (err or {}).get('客服错误数') else ''}{f'｜⚠️ 用户模拟器错误数 {err.get("用户模拟器错误数")}（客户模拟器出错，判分可能受扰）' if (err or {}).get('用户模拟器错误数') else ''}
- 标注 summary（评测器总体评价）: {case.get('summary') or '（无）'}

## 题目考察点（出题意图——判定坐席「应做什么」的依据）
{exam_md}

## 评测判据（外部判官金标准：判官逐条核对的必备内容 + 其依据的知识库原文）
{_criteria_md(ext)}
{f'{chr(10)}## 复盘审查（外部人工/复核结论，状态: ' + review + '）' + chr(10) + json.dumps(ext.get('复盘审查'), ensure_ascii=False)[:1500] if review and review != '未运行' and ext.get('复盘审查') else ''}

## 完整对话（[n] 为轮次，对话为日语）
{case.get('conversation', '')}

## 出问题轮次的链路 debug（含各自前一轮作为上下文；判据为会话级，锚定末个坐席轮）

{chr(10).join(debug_lines) if debug_lines else '（无 debug）'}
{trace_section}
## 外部一致性质检结果（consistency_debug：判据 → claims 视角，含锚定轮次）

{_consistency_digest(case)}

## 机器预定位信号（规则引擎从该通逐轮 debug **确定性**提取，每条自带 field=value 证据链）

{sig_txt}

{_stage_guide_md_external()}
## 要求
1. 根因分析必须结合「评测判据（尤其未命中判据的金标准原文与裁判理由）/ 题目考察点」
   与对话内容，说明失分的直接原因与深层原因。
2. 环节定位必须引用上方 debug 的具体字段值作为证据（如 card.coverage、route、
   guard.reason、guard.payload.clarify.decision 等），按「责任判定」把问题定到
   检索 / 澄清 / 生成 环节（多环节时按责任占比从大到小倒排进 stage）；并按
   「问题模块对照」给出更细的 problem_module（题型↔模块关联表是排查起点）。
   未命中判据的锚定轮次（claims 的 cs_reply_num）是最直接的问题轮次证据，必须
   优先引用；有「澄清引擎轨迹」节时，放行轮的引擎 missing_slots / 短路轮的
   focus×facts 对照是澄清环节责任判定的直接证据。
3. **逐轮归因（turn_attributions）**：对每个出问题轮次给出 {{轮次, 模块, pattern, 证据}}；
    pattern 必须从「问题模式枚举」中选，证据必须引用该轮真实字段值。
4. **机器信号复核（signal_review）**：对上方每条「机器预定位信号」逐条判定——结合完整对话
    与该轮证据「确认」（信号成立且与失分相关）或「驳回」（误报/与失分无关，说明理由）。
    机器信号只是模式匹配，你有完整对话语境，推翻它是对的。
5. {_EXT_LOCATE_GUIDE}
6. 日语内容理解后一律用中文作答。

{EXT_ANALYSIS_OUTPUT_SPEC}"""


async def analyze_badcases_external(cases: List[dict], llm, ext_by_seq: Dict[str, dict],
                                    concurrency: int = 4) -> List[dict]:
    """step 2（判据制版）：并发分析 badcase——镜像原 analyze_badcases，差异：
    ① prompt 换用 build_badcase_prompt_external（判据金标准 + 出题意图 + EXT 链路指引）
    ② 信号引擎换用 scan_case_signals_external（原 20 规则 + 新架构 4 规则）
    ③ 清洗换用 _clean_analysis_external（module/pattern 枚举扩到 15/28）；
    解析/翻译/信号复核机制不变。"""
    sem = asyncio.Semaphore(max(1, concurrency))

    async def one(case: dict) -> dict:
        async with sem:
            tag = f"seed{case.get('seed_index')}"
            signals = scan_case_signals_external(case)
            try:
                obj = await _chat_json(
                    llm, ANALYSIS_SYSTEM,
                    build_badcase_prompt_external(
                        case, signals, ext_by_seq.get(str(case.get("seed_index"))) or {}),
                    f"分析 {tag}")
                rec = _clean_analysis_external(obj, case)
            except Exception as e:  # noqa: BLE001 - 单 case LLM 失败不拖垮整体
                print(f"  [分析] {tag} LLM 调用失败: {e}", flush=True)
                rec = _clean_analysis_external(None, case)
            rec["conversation_cn"] = await _translate_conversation(llm, case)
            print(f"  [分析] {tag} score={case.get('score')} → {rec['stage']}"
                  f"{' ⚠️解析失败' if not rec['parse_ok'] else ''}"
                  f"{' ⚠️翻译失败' if not rec['conversation_cn'] else ''}", flush=True)
            return rec

    return list(await asyncio.gather(*[one(c) for c in cases]))


# 报告口径前缀（拼接在原 build_report_prompt 之前——原 prompt 的维度口径章节
# 面向 5 维评分制，判据制下需向 LLM 显式说明双指标体系及其关系）
def _build_external_caliber(stats: dict) -> str:
    m = (stats or {}).get("external_metrics") or {}
    lat_digest = turn_perf.latency_digest((stats or {}).get("latency") or {})
    lat_section = (
        f"""
## 时延概览（本次跑批为常设观测维度，权威统计见报告附录「时延分析」）
{lat_digest}
- 「一、整体指标表现」章节必须**同时**从效果（通过率/判据准确率）与时延
  （p50/p80/p95、耗时大户）两个维度总结；时延异常（超时轮、检测接近超时线、
  某模块占比畸高）须点名，并与 badcase 根因互相印证（如判分超时导致降级直答）。
""" if lat_digest else "")
    return f"""\
# 评分口径补充（本次为外部评测服务·判据制评测，优先级高于下方通用说明）

## 双指标体系（报告第一章必须**分别**按两个指标总结本次跑批效果）
{_external_metrics_md(m)}
{lat_section}
## 指标关系与解读要求
- 「是否通过」与「判据准确率」是同一批判据的两个聚合视角：通过=该通判据全对
  （通过率即「整通全对率」）；判据准确率按命中比例计分（部分命中的通也部分计入）。
  两者差距大 = 普遍「差一点全对」；两者接近 = 命中/失手两极分化。
- 单通 final_score = 该通判据准确率×100；均分为逐通平均（宏平均），与上方微平均
  判据准确率口径不同，引用时必须注明口径。
- 「判据未命中」= 判官依据知识库金标准判定坐席未说明某必备内容（遗漏型缺陷）。
- 每题含多次重复评测（试次），各试次视为独立样本。
- **问题环节口径（三环节制）**：本批 stage 只有 检索 / 澄清 / 生成 三个环节
  （**没有「决策」环节**——判分卡问题归检索、CQC 质检问题归生成、澄清追问
  反问不合理与该问不问归澄清）。多环节问题时**按问题责任占比从大到小倒排**
  （负主要责任的环节排最前，其余按对失分的责任递减）。下方通用材料如出现
  「检索/决策/生成」旧环节描述，以本口径为准。
- **问题模块口径（新架构）**：本批定位体系为 15 模块（原 13 + 新增「澄清追问」
  ClarifyGuard /「查询理解」reasoner QU）、28 种问题模式（新增 clarify_missing /
  clarify_misfire / clarify_loop / strategy_partial_missing / sycophantic_agree /
  reuse_stale_knowledge / multi_hop_miss / qu_misread 8 种）；引用模块/模式名时
  按 module_localization.md 的矩阵口径。
- **问题分布章节必须利用「按场景/题型/难度/题目」分解表**，指出哪类场景/题型/
  难度是最短板（判据准确率最低或通过率为 0 的组），并与逐 case 根因互相印证；
  题型短板与其典型问题模式对上（如 T2 主动澄清型↔clarify_missing）。
- 报告标题请写「外部评测（判据制）总结报告」，不要写 probe 跑批。

（以下为通用报告任务与材料）

"""


def _fmt_s(v) -> str:
    """ms → 报告用秒串（None → —）。"""
    return f"{v / 1000:.1f}s" if isinstance(v, (int, float)) else "—"


def _dist_row(label: str, d: dict, extra: str = "") -> str:
    return (f"| {label} | {d.get('n') or 0} | {_fmt_s(d.get('mean'))} | "
            f"{_fmt_s(d.get('p50'))} | {_fmt_s(d.get('p95'))} | "
            f"{_fmt_s(d.get('max'))} |{extra}")


_DIST_HEADER = "| 分组 | 轮数 | 轮均 | p50 | p95 | max |\n|---|---|---|---|---|---|"


def _module_model_map(config_path) -> dict:
    """跑批 config → 模块→模型标注（旧批次无 llm_usage 运行时数据时的模型归属）。

    依据装配口径（smart_talker.py / quality.py 的工厂）：
    - 判分卡/生成/gap/断言修复/相关性 → 主 `llm` 块；
    - 幻觉检测 → `quality.hallucination_llm_key` 指向的块（缺省主 llm）；
    - 知识选择门 → `quality.knowledge_select_llm_key` 指向的块；
    - 检索/嵌入 → 远程服务（非 LLM），不在本表。
    provider=openai 且 url 指向内网/本机 → 前缀「本地」；bedrock → 「AWS Bedrock」。
    """
    try:
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - config 读不了就不标（时间线仍有耗时/次数）
        return {}

    def _label(block_key: str) -> str:
        block = cfg.get(block_key) or {}
        provider = str(block.get("provider") or "").lower()
        model = block.get("model_id") or block.get("model_name") or "<unset>"
        if provider == "bedrock":
            return f"AWS Bedrock {model}（{block_key}）"
        url = str(block.get("model_url") or "")
        local = any(h in url for h in ("localhost", "127.0.0.1", "10.",
                                       "192.168.", "172.16.", "172.17.",
                                       "172.18.", "172.19.", "172.2", "172.3"))
        prefix = "本地 " if local else ""
        return f"{prefix}{model}（{block_key}）"

    q = cfg.get("quality") or {}
    main = _label("llm")
    hall = _label(q.get("hallucination_llm_key") or "llm")
    sel = _label(q.get("knowledge_select_llm_key") or "llm")
    return {"judge": main, "generate": main, "gap": main, "repair": main,
            "quality": f"相关性={main} ∥ 幻觉={hall}", "selector": sel}


def _latency_appendix_md(stats: dict, baseline: Optional[dict] = None) -> str:
    """时延分析附录（Python 权威计算，报告尾部系统拼装——统计零 LLM 省略风险）。

    章节固定：总览 / 频率分布直方图 / 路由路径分解 / 模块耗时下钻（耗时大户）/
    Top 慢轮（+Top3 时间线）/ 典型轮时间线（中位带）/ 分组对比（首轮/缓存/效果×
    时延）/ 与上次评测对比。任一节无数据自动缺省（旧埋点批次只有总览与直方图）。
    """
    lat = (stats or {}).get("latency") or {}
    if not (lat.get("total") or {}).get("n"):
        return ""
    t = lat["total"]
    secs: List[str] = [
        "",
        "---",
        "",
        "## 附：时延分析（Python 权威统计，与效果分析并列的常设维度）",
        "",
        "> 口径：分位数=线性插值；直方图固定区间分桶、左闭右开"
        "（0~0.5s、…、30~60s，末桶为 ≥60s 溢出桶）；"
        "http 层超时轮不计入分布（右删失，单独计数）；模块耗时**并行段各计各的**"
        "（Guard∥Talker、判分∥gap∥选择门、相关性∥幻觉），Σ模块可大于总墙钟，"
        "「Σ/总墙钟」看分摊而非求和守恒；`总耗时 ≈ max(guard, talker) + 残差`"
        "（对账残差见 §4）。时间线为**逻辑重构**（模块计时是累计值×已知编排骨架，"
        "非起止时间戳）；**模块 ×N = N 次调用的墙钟合计**（`2.86s×2` 即两次共 2.86s、"
        "均 1.43s/次，≠ 2.86×2），其中**质检 ×2 = 相关性×1∥幻觉×1 两道并行**"
        "（值≈两道较大者）；simple_kc 链路（检索→判分→补检索复判→生成）**全串行**，"
        "其补检索未单独计时。每条时间线尾部有「总耗时构成」加法公式。",
        "",
        "### 1. 总览",
        "",
        f"- 时延样本：{t['n']}/{lat['n_turns']} 轮（覆盖率 "
        f"{_pct(lat.get('coverage'))}），超时轮 {lat['timeouts']['n_timeout_turns']} 个"
        f"（未计入分布）",
        f"- 整轮：轮均 {_fmt_s(t['mean'])}｜p50 {_fmt_s(t['p50'])}｜p80 {_fmt_s(t['p80'])}"
        f"｜p95 {_fmt_s(t['p95'])}｜p99 {_fmt_s(t['p99'])}｜max {_fmt_s(t['max'])}",
    ]
    g, tk, cd = lat.get("guard") or {}, lat.get("talker") or {}, lat.get("clarify_detect") or {}
    if g.get("n") or tk.get("n") or cd.get("n"):
        line = f"- 分段 p95："
        if g.get("n"):
            line += f"Guard {_fmt_s(g['p95'])}（n={g['n']}）"
        if tk.get("n"):
            line += f"｜Talker {_fmt_s(tk['p95'])}（n={tk['n']}）"
        if cd.get("n"):
            hint = cd.get("timeout_like_n")
            line += (f"｜澄清检测 {_fmt_s(cd['p95'])}（n={cd['n']}"
                     + (f"，疑似≥2.5s 接近 3s 超时线 {hint} 轮" if hint else "")
                     + "）")
        secs.append(line)
    lc = lat.get("llm_calls_per_turn") or {}
    if lc.get("n"):
        secs.append(f"- 每轮 LLM/检索调用数：均值 {lc['mean']}｜p95 {lc['p95']}｜max {lc['max']}"
                    f"（判分/生成/质检/gap/选择门/编码合计）")
    sess = lat.get("session") or {}
    if sess.get("avg_server_ms") is not None:
        line = f"- 会话级：服务侧轮耗时合计均值 {_fmt_s(sess['avg_server_ms'])}/通"
        if sess.get("avg_external_sec") is not None:
            line += (f"｜外部端到端均值 {sess['avg_external_sec']}s（含用户模拟器打字，"
                     f"坐席侧占比 {_pct(sess.get('agent_share'))}）")
        secs.append(line)

    hist = lat.get("histogram") or {}
    if hist.get("bins"):
        secs += ["", "### 2. 轮耗时频率分布（固定区间分桶，左闭右开，末桶 ≥60s）", "",
                 "| 区间 | 轮数 | 占比 | 频率 |", "|---|---|---|---|"]
        for b in hist["bins"]:
            secs.append(f"| {b['label']} | {b['n']} | {b['pct']:.1%} | {b['bar']} |")
        if hist.get("overflow"):
            ov = hist["overflow"]
            secs.append(f"| **{ov['label']}** | {ov['n']} | {ov['pct']:.1%} | {ov['bar']} |")

    by_route = lat.get("by_route") or []
    if by_route:
        secs += ["", "### 3. 按路由路径分解（哪条链路慢）", "",
                 "| 路由路径 | 轮数 | 轮占比 | 轮均 | p50 | p95 | max |",
                 "|---|---|---|---|---|---|---|"]
        for r in by_route:
            secs.append(f"| {r['route_path']} | {r['n']} | {r['turn_share']:.1%} | "
                        f"{_fmt_s(r['mean'])} | {_fmt_s(r['p50'])} | "
                        f"{_fmt_s(r['p95'])} | {_fmt_s(r['max'])} |")

    mods = lat.get("modules") or {}
    if mods:
        secs += ["", "### 4. 模块耗时下钻（耗时大户；并行段各计各的）", "",
                  "| 模块 | 出现轮数 | 轮均 | p95 | Σ耗时 | Σ/总墙钟 | 调用次数 |",
                  "|---|---|---|---|---|---|---|"]
        for k, v in sorted(mods.items(), key=lambda kv: -(kv[1].get("sum") or 0)):
            calls = f"{v['calls']}" if v.get("calls") is not None else "—"
            hint = (f"（≥2.5s 疑似超时 {v['timeout_like_n']} 轮）"
                    if k == "clarify_detect" and v.get("timeout_like_n") else "")
            secs.append(f"| {turn_perf.MODULE_LABELS.get(k, k)}{hint} | {v['n']} | "
                        f"{_fmt_s(v['mean'])} | {_fmt_s(v['p95'])} | "
                        f"{_fmt_s(v['sum'])} | {_pct(v.get('share'))} | {calls} |")
        # 模块×模型一览（耗时归因到「哪个模型」；有运行时 llm_usage 的批次见各时间线 token）
        model_map = lat.get("model_map") or {}
        if model_map:
            order = [k for k in ("judge", "generate", "gap", "repair", "quality",
                                 "selector") if k in model_map]
            txt = "；".join(f"{turn_perf.MODULE_LABELS.get(k, k)}→{model_map[k]}"
                           for k in order)
            secs += ["", f"模块×模型（config 推导）：{txt}；检索=query 服务、"
                         "嵌入=embedding 服务（非 LLM）。各时间线内标注该模块每次"
                         "请求的模型与输入/输出 token（新埋点批次实测；旧批次生成侧"
                         "按 prompt 字符估算）"]
        rec = lat.get("reconcile") or {}
        if rec.get("n"):
            secs += ["",
                     f"对账残差（duration − max(guard, talker)）：p50 {_fmt_s(rec['p50'])}"
                     f"｜p95 {_fmt_s(rec['p95'])}｜max {_fmt_s(rec['max'])}"
                     f"｜>500ms 的 {rec.get('n_over_500ms')} 轮（异常放大=计时缺口/调度开销，"
                     f"正常应为几十 ms 量级）"]
    gp = lat.get("guard_parallel") or {}
    if gp:
        parts = [f"{k}（n={v['n']}）轮均 {_fmt_s(v['mean'])}｜p95 {_fmt_s(v['p95'])}"
                 for k, v in gp.items() if v.get("n")]
        if parts:
            secs += ["", "Guard 分路耗时（ParallelGuard 并行组合，guard_ms≈慢的一路）："
                     + "；".join(parts)]

    top_slow = lat.get("top_slow") or []
    if top_slow:
        secs += ["", "### 5. Top 慢轮", "",
                 "| seq | 轮 | 路由路径 | 总耗时 | guard | talker | 主要模块 |",
                 "|---|---|---|---|---|---|---|"]
        for r in top_slow:
            secs.append(f"| {r['seq']} | {r['turn']} | {r['route_path']} | "
                        f"{_fmt_s(r['duration_ms'])} | {_fmt_s(r['guard_ms'])} | "
                        f"{_fmt_s(r['talker_ms'])} | {r['modules_top'] or '—'} |")

    # Top3 慢轮时间线（慢在哪一段：guard∥talker 编排 + Talker 内部阶段）
    top3 = [r for r in top_slow[:3] if r.get("timeline")]
    if top3:
        secs += ["", "#### 5.1 Top3 慢轮时间线", "",
                 "（模块值为本轮**N 次调用的墙钟合计**——`×2` 即两次共该值、均一半/次，"
                 "**不是**单次值×2；质检×2=相关性×1∥幻觉×1 并行。并行段各计各的，"
                 "Σ模块>总耗时属预期；每条时间线尾部「总耗时构成」给出整轮加法）", ""]
        for i, r in enumerate(top3, 1):
            secs.append(f"**Top{i}｜seq {r['seq']} · 轮 {r['turn']} · "
                        f"{_fmt_s(r['duration_ms'])} · {r['route_path']}**")
            secs += ["```", r["timeline"], "```", ""]

    # 典型轮时间线（p25/p75 各 1 轮 + p50 3 轮——「正常轮长什么样」，与慢轮互补）
    typical = [r for r in (lat.get("typical_turns") or []) if r.get("timeline")]
    if typical:
        secs += ["", "### 6. 典型轮时间线（中位带：p25/p75 各 1 轮 + p50 3 轮）", "",
                 "（在批次分位目标值上取耗时最接近的轮，p50 取 3 例对照单轮偶然性——"
                 "看正常轮的关键路径构成与波动，与 Top 慢轮对照）", ""]
        for r in typical:
            secs.append(f"**{r.get('anchor', '?')}｜seq {r['seq']} · 轮 {r['turn']} · "
                        f"{_fmt_s(r['duration_ms'])} · {r['route_path']}**")
            secs += ["```", r["timeline"], "```", ""]

    groups = [("首轮（turn=1，冷缓存）", lat.get("first_turn")),
              ("后续轮", lat.get("later_turns")),
              ("语义缓存命中轮", lat.get("cache_hit")),
              ("非缓存轮", lat.get("cache_miss")),
              ("badcase 会话轮", lat.get("badcase_turns")),
              ("通过会话轮", lat.get("passed_turns"))]
    grp_rows = [(lbl, d) for lbl, d in groups
                if isinstance(d, dict) and d.get("n")]
    if grp_rows:
        secs += ["", "### 7. 分组对比（冷启动 / 缓存收益 / 效果×时延）", "", _DIST_HEADER]
        for lbl, d in grp_rows:
            secs.append(_dist_row(lbl, d))
        secs += ["",
                 "读法：首轮 vs 后续轮 = 冷缓存代价；缓存命中 vs 非缓存 = 语义缓存时延收益；"
                 "badcase vs 通过 = 时延与效果的相关性（慢轮更易出错，或 badcase 走了更多"
                 "补检索/修复轮）。"]

    rows = turn_perf.latency_compare(lat, (baseline or {}).get("stats"))
    if rows:
        secs += ["", f"### 8. 与上次评测对比（基线：{baseline.get('run_dir')}"
                      f"{('，' + str(baseline.get('eval_time'))) if baseline.get('eval_time') else ''}）",
                  "", "| 指标 | 本次 | 上次 | 变化 |", "|---|---|---|---|"]
        for r in rows:
            secs.append(f"| {r['metric']} | {r['cur']} | {r['prev']} | {r['delta']} |")
    else:
        secs += ["", "### 8. 与上次评测对比", "",
                 "（未找到含时延统计的历史 run——本次统计已持久化到 pipeline_meta.json，"
                 "下次评测将自动对比）"]

    secs.append("")
    return "\n".join(secs)


def _find_latency_baseline(out_dir, cur_run_dir: Path) -> Optional[dict]:
    """扫描 run 目录父路径下历史 pipeline_meta.json，取最近一个含时延统计的批次。

    完整 run 存 stats.latency，synth-only run 存顶层 latency，两种都认。
    """
    cands = []
    for p in Path(out_dir).glob("*/pipeline_meta.json"):
        if p.parent == cur_run_dir:
            continue
        try:
            mtime = p.stat().st_mtime
            m = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - 坏 meta 跳过
            continue
        lat = ((m.get("stats") or {}).get("latency")) or (
            m.get("latency") if m.get("synth_only") else None)
        if lat and (lat.get("total") or {}).get("n"):
            ext = m.get("external") or {}
            cands.append((mtime, {
                "run_dir": p.parent.name,
                "eval_time": ext.get("eval_time") or "",
                "eval_id": ext.get("eval_id") or "",
                "stats": lat,
            }))
    if not cands:
        return None
    return max(cands, key=lambda x: x[0])[1]


def _breakdown_appendix(stats: dict) -> str:
    """批次结构分解表附录（系统纯 Python 拼装，零 LLM 省略风险——同原第三节设计哲学）。"""
    m = (stats or {}).get("external_metrics") or {}
    b = m.get("breakdowns") or {}
    secs = []
    for rows, label, note in (
            (b.get("by_scene"), "场景", ""),
            (b.get("by_type"), "题型", ""),
            (b.get("by_difficulty"), "难度", ""),
            (b.get("by_topic"), "题目（含重复评测）",
             "（同题多次试次合并展示；分析中试次仍视为独立样本）")):
        tbl = _breakdown_table(rows or [], label)
        if tbl:
            secs.append(f"### 按{label}分解\n\n{tbl}" + (f"\n\n{note}" if note else ""))
    if not secs:
        return ""
    return ("\n\n---\n\n## 附：批次结构分解（Python 权威计算）\n\n"
            + "\n\n".join(secs))


async def write_report_external(llm, stats: dict, analyses: List[dict], cases: List[dict],
                                typical: List[dict], fallback_llm=None,
                                light_cases=None, module_patterns=None) -> str:
    """step 3（判据制版）：镜像原 write_report，仅在 prompt 前拼接判据制口径说明；
    降级链与第三节系统拼装机制不变。"""
    analyses_by_seed = {a.get("seed_index"): a for a in analyses}
    prompt = _build_external_caliber(stats) + build_report_prompt(
        stats, analyses, typical, analyses_by_seed,
        light_cases=light_cases, cases=cases, module_patterns=module_patterns)
    required = _MAIN_SECTIONS if typical else REPORT_SECTIONS
    try:
        main = await _chat_report(llm, prompt, required=required)
    except Exception as e:  # noqa: BLE001
        if fallback_llm is not None and fallback_llm is not llm:
            print(f"[报告] 报告 LLM 调用失败（{e}），降级用分析 LLM 重写…", flush=True)
            try:
                main = await _chat_report(fallback_llm, prompt, required=required)
            except Exception as e2:  # noqa: BLE001
                print(f"[报告] 降级 LLM 也失败（{e2}），回退纯统计版报告", flush=True)
                return _fallback_report(stats, analyses, analyses_by_seed)
        else:
            print(f"[报告] LLM 调用失败（{e}），回退纯统计版报告", flush=True)
            return _fallback_report(stats, analyses, analyses_by_seed)

    if not typical:
        return main + _breakdown_appendix(stats)
    section3 = "## 三、典型 case 与根因分析\n\n" + "\n\n".join(
        _case_section_md(c, analyses_by_seed.get(c.get("seed_index"), {}), i + 1)
        for i, c in enumerate(typical))
    full = _assemble_report(main, section3)
    if not all(section in full for section in REPORT_SECTIONS):
        print("[报告] ⚠️ 拼装后仍缺章节（主输出不完整），请人工核查", flush=True)
    return full + _breakdown_appendix(stats)


def _print_latency_summary(latency: dict, baseline: Optional[dict] = None) -> None:
    """控制台时延摘要（跑完即看；权威表在报告附录）。"""
    t = (latency or {}).get("total") or {}
    if not t.get("n"):
        print("[时延] 无时延样本（旧埋点批次或零关联），报告时延章节缺省", flush=True)
        return
    mods = latency.get("modules") or {}
    top = sorted(((k, v) for k, v in mods.items() if v.get("share") is not None
                  and k != "talker"), key=lambda kv: -(kv[1]["share"] or 0))[:2]
    top_txt = "、".join(f"{turn_perf.MODULE_LABELS.get(k, k)} {_pct(v['share'])}"
                        for k, v in top)
    base_txt = ""
    if baseline:
        bt = (baseline.get("stats") or {}).get("total") or {}
        if bt.get("p95") is not None:
            d = t["p95"] - bt["p95"]
            base_txt = (f"｜vs 上次({(baseline.get('run_dir') or '')[-16:]}) "
                        f"p95 {d / 1000:+.1f}s")
    print(f"[时延] 轮均 {_fmt_s(t['mean'])}｜p50/p80/p95 = "
          f"{_fmt_s(t['p50'])}/{_fmt_s(t['p80'])}/{_fmt_s(t['p95'])}"
          f"｜超时轮 {latency['timeouts']['n_timeout_turns']}"
          f"｜耗时大头：{top_txt or '（无模块埋点）'}{base_txt}"
          f"（详见报告附录·时延分析）", flush=True)


def _make_run_dir(out_dir, tag: str, stamp: Optional[str] = None) -> Path:
    """并发安全建 run 目录：同秒+同 tag 起多实例时自动加 _2/_3… 后缀防互踩。

    依赖 mkdir 的原子性：两个实例竞争同一目录名时只有一方成功，另一方自然
    落到下一个后缀名——多实例（不同 input xlsx）并行互不影响。产物文件本身
    带 uuid 短后缀（sim_server._export_xlsx），目录内也不会互相覆盖。
    """
    stamp = stamp or time.strftime("%Y%m%d_%H%M%S")
    base = Path(out_dir) / f"{stamp}_{tag}"
    try:
        base.mkdir(parents=True)
        return base
    except FileExistsError:
        pass
    for i in range(2, 1000):
        cand = Path(f"{base}_{i}")
        try:
            cand.mkdir(parents=True)
            return cand
        except FileExistsError:
            continue
    raise RuntimeError(f"run 目录名冲突无法消解: {base}")


async def run_pipeline(args) -> Path:
    """step1'（外部结果合成本地日志）→ step2（根因分析）→ step3（报告）。"""
    t0 = time.monotonic()
    tag = args.tag or Path(args.input).stem[:40]
    run_dir = _make_run_dir(args.out_dir, tag)
    print(f"===== 外部评测 pipeline（产物目录: {run_dir}）=====", flush=True)

    # ── step 1'：外部结果 + 我方轮级日志 → 合成 step1 同构产物 ──
    results, join_report = eval_external.build_results(
        args.input, args.turn_log, args.telemetry)
    batch_path = eval_external.export_artifacts(results, run_dir, tag=args.tag)
    (run_dir / "external_join_report.json").write_text(
        json.dumps(join_report, ensure_ascii=False, indent=2), encoding="utf-8")
    eval_external._print_join_report(join_report)
    episodes = [_normalize_episode(ep) for ep in results]
    # 判据金标准等外部原始信息（normalize 会丢弃，这里在归一化前提取）
    ext_by_seq = {str(r.get("seq")): (r.get("external") or {}) for r in results}
    _attach_external_metrics(episodes, ext_by_seq)   # 附加 passed/命中/总数（就地）

    # ── 时延统计（常设观测维度：与效果并列，供 step3 报告与跨批次对比）──
    latency = turn_perf.batch_latency_stats(episodes, join_report,
                                            model_map=_module_model_map(args.config))
    latency["model_map"] = _module_model_map(args.config)   # §4 模块×模型一览用
    latency_baseline = _find_latency_baseline(args.out_dir, run_dir)

    # ── 质检健康度 + LLM 重试（P0-3 专项观测：重试收敛的 fail-open 兜底监控）──
    health = turn_perf.quality_health_stats(episodes)
    retry = _retry_stats_from_server_log(args.server_log)
    print(f"[健康度] {_health_line(health)}", flush=True)
    print(f"[重试] {_retry_txt(retry)}", flush=True)

    # 自检：合成产物走原 pipeline 加载器回读，分数/轮数必须一致（下游兼容硬保证）
    reloaded = _load_results_from_files(batch_path)
    mismatch = [str(e["seq"]) for e in reloaded
                if str(e["seq"]) not in {str(x["seq"]) for x in episodes}
                or next(x for x in episodes if str(x["seq"]) == str(e["seq"]))["score"] != e["score"]]
    if len(reloaded) != len(episodes) or mismatch:
        print(f"  [自检] ⚠️ 合成产物回读不一致（{len(reloaded)} vs {len(episodes)}，"
              f"mismatch={mismatch}），请检查导出列布局", flush=True)
    else:
        print(f"  [自检] 合成产物回读一致：{len(episodes)} 通 → {batch_path.name}", flush=True)

    if args.synth_only:
        (run_dir / "pipeline_meta.json").write_text(json.dumps({
            "args": {k: str(v) for k, v in vars(args).items()},
            "synth_only": True,
            "batch_artifact": str(batch_path),
            "external": join_report["summary"],
            "latency": latency,
            "quality_health": health,
            "server_retry": retry,
            "elapsed_sec": round(time.monotonic() - t0, 1),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"===== 完成（仅合成）===== {batch_path}", flush=True)
        return batch_path

    # ── step 2：badcase 根因分析 + 环节定位（重逐例分析 / 轻只计分布）──
    stats = compute_stats(episodes, pass_threshold=args.pass_threshold)
    metrics = _external_metrics(episodes)
    stats["external_metrics"] = metrics          # 报告口径前缀会渲染双指标
    stats["latency"] = latency                   # 报告口径前缀/附录 + meta 持久化
    stats["quality_health"] = health             # P0-3 专项：报告附录 + meta 持久化
    stats["server_retry"] = retry
    print(f"[双指标] " + _external_metrics_md(metrics).replace("\n", "\n         "), flush=True)
    cases = [ep for ep in episodes if _is_badcase(ep)]
    heavy = [c for c in cases if c.get("passed") is False
             or (c.get("score") is not None and float(c["score"]) < args.badcase_threshold)]
    light = [c for c in cases if float(c["score"]) >= args.badcase_threshold]
    for c in heavy:
        c["level"] = "重"
    for c in light:
        c["level"] = "轻"
    print(f"[step2] badcase {len(cases)}/{metrics['n_total']} 通"
          f"（不通过 ≡ 判据未全中，两判定等价）"
          f" | 重 {len(heavy)} 通（<{args.badcase_threshold} 或整通否决，逐例分析）"
          f" / 轻 {len(light)} 通（只计分布）", flush=True)
    llm = create_llm(_llm_config(args.config, args.llm_key, args.llm_max_tokens))
    prior = {}
    if getattr(args, "reuse_from", None):
        prior = _load_prior_analysis_csv(Path(args.reuse_from) / "badcase_analysis.csv")
    elif args.reuse_analysis:
        prior = _load_prior_analysis(batch_path)
    to_analyze = [c for c in heavy
                  if (prior.get(str(c.get("seed_index"))) or {}).get("final_score") != c.get("score")]
    reused_cnt = len(heavy) - len(to_analyze)
    if reused_cnt:
        print(f"[step2] 复用已有分析 {reused_cnt} 条，新分析 {len(to_analyze)} 条", flush=True)
    new_analyses = await analyze_badcases_external(
        to_analyze, llm, ext_by_seq, concurrency=args.analysis_concurrency) \
        if to_analyze else []
    new_by_seed = {str(c.get("seed_index")): a for c, a in zip(to_analyze, new_analyses)}
    analyses = []
    for c in heavy:
        p = prior.get(str(c.get("seed_index")))
        if p is not None and p.get("final_score") == c.get("score"):
            # 复用的历史分析：stage 可能是旧口径（含「决策」）→ 按模块迁到三环节制
            p["stage"] = _norm_stage_external(p.get("stage"), p.get("module") or "")
            analyses.append(p)
        else:
            analyses.append(new_by_seed.get(str(c.get("seed_index")))
                            or _clean_analysis_external(None, c))
    # 复用记录缺翻译列的，补翻整通对话（保 CSV 翻译列完整）
    miss_idx = [i for i, a in enumerate(analyses) if not a.get("conversation_cn")]
    if miss_idx:
        print(f"[step2] 补整通对话翻译 {len(miss_idx)} 条…", flush=True)
        tsem = asyncio.Semaphore(max(1, args.analysis_concurrency))

        async def _fill(i: int) -> None:
            async with tsem:
                analyses[i]["conversation_cn"] = await _translate_conversation(llm, heavy[i])

        await asyncio.gather(*[_fill(i) for i in miss_idx])
    badcase_csv = run_dir / "badcase_analysis.csv"

    # ── step 2.5：双源共识定位（规则引擎确定性信号 × LLM 定位交叉）──
    signals_by_seed: Dict[str, List[dict]] = {}
    cross_by_seed: Dict[str, dict] = {}
    if heavy:
        ana_by_seed = {str(a.get("seed_index")): a for a in analyses}
        for c in heavy:
            sid = str(c.get("seed_index"))
            sigs = scan_case_signals_external(c)
            signals_by_seed[sid] = sigs
            cross_by_seed[sid] = cross_validate(c, sigs, ana_by_seed.get(sid) or {})
        n_agree = sum(1 for x in cross_by_seed.values() if x.get("agree"))
        by_source = Counter(x.get("source") for x in cross_by_seed.values())
        cite_rates = [x["citation"]["rate"] for x in cross_by_seed.values()
                      if (x.get("citation") or {}).get("rate") is not None]
        cross_summary = {
            "total": len(heavy),
            "by_source": dict(by_source),
            "agree_rate": n_agree / len(heavy),
            "avg_cite_rate": statistics.mean(cite_rates) if cite_rates else None,
            "needs_review": [
                {"seed_index": sid, "rule": "、".join(x.get("rule_modules") or []),
                 "llm": "、".join(x.get("llm_modules") or []),
                 "confidence": x.get("confidence")}
                for sid, x in cross_by_seed.items() if x.get("needs_review")],
            "refuted": [
                {"seed_index": sid, "pattern": r.get("pattern"), "reason": r.get("reason")}
                for sid, a in ana_by_seed.items()
                for r in (a.get("signal_review") or []) if r.get("verdict") == "驳回"],
        }
        n_sig = sum(len(v) for v in signals_by_seed.values())
        signals_summary = {
            "n_cases_with_signals": sum(1 for v in signals_by_seed.values() if v),
            "n_signals": n_sig,
            "pattern_dist": dict(Counter(s["pattern"] for v in signals_by_seed.values()
                                         for s in v)),
        }
        agg_rows = aggregate_module_patterns(heavy, signals_by_seed, analyses, cross_by_seed)
        module_md_path = run_dir / "module_localization.md"
        module_md_path.write_text(
            _make_module_localization_md_external(agg_rows, cross_summary, signals_summary),
            encoding="utf-8")
        print(f"  [双源定位] 双源一致 {n_agree}/{len(heavy)}"
              f"（{n_agree / len(heavy):.0%}），来源分布 {dict(by_source)}；"
              f"规则信号 {n_sig} 条（{signals_summary['n_cases_with_signals']} 通命中）"
              f"→ {module_md_path}", flush=True)
    else:
        cross_summary, signals_summary, agg_rows = {}, {}, []
    n_rows = _write_badcase_csv(badcase_csv, batch_path, cases, analyses,
                                signals_by_seed, cross_by_seed)
    if cases:
        print(f"  分析表: {badcase_csv}（{n_rows} 行 = 原标注表 badcase 行 + 追加分析列）",
              flush=True)
    evidence_check = verify_analyses(heavy, analyses) if analyses \
        else {"cited": 0, "verified": 0, "rate": None, "misses": []}
    if evidence_check["cited"]:
        print(f"  证据回验: {evidence_check['verified']}/{evidence_check['cited']}"
              f" 引用字段值命中真实 debug（{evidence_check['rate']:.0%}）", flush=True)

    # ── step 3：总结报告（默认与分析同一 LLM，失败自动降级纯统计版）──
    print("[step3] 撰写总结报告…", flush=True)
    report_key = args.report_llm_key or args.llm_key
    if report_key != args.llm_key:
        report_llm = create_llm(_llm_config(args.config, report_key, args.llm_max_tokens))
        print(f"[step3] 报告 LLM: {report_key}（失败自动降级 {args.llm_key}）", flush=True)
        fallback_llm = llm
    else:
        report_llm, fallback_llm = llm, None
    typical = select_typical_cases(heavy, analyses, limit=args.max_typical)
    report = await write_report_external(report_llm, stats, analyses, heavy, typical,
                                         fallback_llm=fallback_llm,
                                         light_cases=light, module_patterns=agg_rows)
    report += _latency_appendix_md(stats, latency_baseline)   # 时延权威附录（全降级路径都补）
    report += _quality_health_appendix_md(health, retry)      # 质检健康度+重试（P0-3 专项）
    report_path = run_dir / "report.md"
    report_path.write_text(report, encoding="utf-8")
    _print_latency_summary(latency, latency_baseline)

    # ── A/B 对比（--compare，纯 Python 统计，不调 LLM）──
    # A/B 语义（A/B 验收口径）：A=基线臂（--compare 指定的既有 run），
    # B=本次分析臂（待验证优化）；Δ/变化 = B−A = 本次相对基线。
    compare_meta = None
    if args.compare:
        try:
            b_path = _resolve_artifact(Path(args.compare))
            eps_b = _load_results_from_files(b_path)
            stats_b = compute_stats(eps_b, pass_threshold=args.pass_threshold)
            paired = _paired_stats(episodes, eps_b)   # mean_delta = 本次−基线
            # 基线臂 join_report（超时轮右删失口径）与 P0-3 专项观测
            join_b = None
            try:
                jr = b_path.parent / "external_join_report.json"
                if jr.exists():
                    join_b = json.loads(jr.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                join_b = None
            lat_b = turn_perf.batch_latency_stats(eps_b, join_b)
            health_b = turn_perf.quality_health_stats(eps_b)
            retry_b = _retry_stats_from_server_log(
                _b_arm_server_log(b_path.parent))
            # 基线臂输入 xlsx（pipeline_meta.args.input；synth-only/全量均记录）
            b_xlsx = None
            try:
                bm = b_path.parent / "pipeline_meta.json"
                if bm.exists():
                    b_xlsx = (json.loads(bm.read_text(encoding="utf-8"))
                              .get("args") or {}).get("input")
            except Exception:  # noqa: BLE001
                b_xlsx = None
            ab_note = (f"A=基线臂（--compare 指定，run `{b_path.parent.name}`，"
                       f"xlsx `{Path(b_xlsx).name if b_xlsx else '未知'}`），"
                       f"B=本次分析臂（run `{batch_path.parent.name}`，"
                       f"xlsx `{Path(args.input).name}`）")
            # 基线臂判据双指标：csv 回读无 join 注入字段 → summary 兜底恢复
            _recover_criteria_from_summary(eps_b)
            metrics_a = _external_metrics(eps_b)
            # 过程指标：两臂 LLM 调用规模（llm_usage Σcalls）
            llm_a = turn_perf.llm_usage_totals(eps_b)
            llm_b = turn_perf.llm_usage_totals(episodes)
            # 效果核心指标：判据准确率（微平均）行
            def _crit_cell(m):
                if m.get("criteria_total"):
                    return (f"{m['criteria_hit']}/{m['criteria_total']}"
                            f"（{m['criteria_accuracy']:.1%}）")
                return "—"
            crit_a, crit_b = _crit_cell(metrics_a), _crit_cell(metrics)
            if (metrics_a.get("criteria_accuracy") is not None
                    and metrics.get("criteria_accuracy") is not None):
                _crit_delta = (metrics["criteria_accuracy"]
                               - metrics_a["criteria_accuracy"]) * 100
                crit_note = (f"Δ={_crit_delta:+.1f}pp（微平均，B−A）"
                             f"｜指标②：命中判据数/判据总数")
            else:
                crit_note = "指标②：命中判据数/判据总数（微平均）"
            extra_rows = [("判据准确率（微平均）", crit_a, crit_b, crit_note)]
            # ── 三大章节组装：效果（_fmt_compare_md 一~三）→ 过程 → 时延 ──
            lat_rows = turn_perf.latency_compare(latency, lat_b)
            lat_md = ""
            if lat_rows:
                lat_md = ("\n\n## 五、时延对比（Python 权威统计）\n\n"
                          "| 指标 | A（基线） | B（本次） | 变化 |\n|---|---|---|---|\n"
                          + "\n".join(f"| {r['metric']} | {r['prev']} | {r['cur']} | "
                                      f"{r['delta']} |" for r in lat_rows))
            if lat_md:
                lat_md += _compare_route_md(lat_b, latency)
                lat_md += _compare_hist_md(lat_b, latency)
            proc_md = ("\n\n## 四、过程指标对比（时延优化的过程代价；"
                       "验收门槛：B 不劣于 A）"
                       + _compare_llm_md(llm_a, llm_b, retry_b, retry)
                       + _compare_health_md(health_b, health)
                       + _compare_route_dist_md(health_b, health))
            from examples.tsb_conv.eval_pipeline import _fmt_compare_md
            compare_md = _fmt_compare_md(
                b_path.parent.name, stats_b, batch_path.parent.name, stats,
                paired,
                stage_a=_stage_dist_from_csv(b_path.parent / "badcase_analysis.csv"),
                stage_b=dict(Counter(a.get("stage") for a in analyses)),
                module_a=_module_dist_from_csv(b_path.parent / "badcase_analysis.csv"),
                module_b=dict(Counter(a.get("module") or "未定位" for a in analyses)),
                ab_note=ab_note, extra_rows=extra_rows) + proc_md + lat_md
            compare_path = run_dir / "compare_report.md"
            compare_path.write_text(compare_md, encoding="utf-8")
            print(f"对比报告（A=基线 {b_path.parent.name} vs B=本次 "
                  f"{batch_path.parent.name}）: {compare_path}", flush=True)
            print(f"[对比·效果] 判据准确率 A(基线): {crit_a} ｜ B(本次): {crit_b}",
                  flush=True)
            print(f"[对比·过程] LLM 调用 A(基线): {llm_a.get('calls') or '—'} ｜ "
                  f"B(本次): {llm_b.get('calls') or '—'}"
                  f"｜重试 {_retry_txt(retry_b)} vs {_retry_txt(retry)}", flush=True)
            print(f"[对比·P0-3] A(基线): {_health_line(health_b)} ｜ "
                  f"重试 {_retry_txt(retry_b)}", flush=True)
            print(f"[对比·P0-3] B(本次): {_health_line(health)} ｜ "
                  f"重试 {_retry_txt(retry)}", flush=True)
            compare_meta = {"compare": {
                "b_artifact": str(b_path), "report": str(compare_path),
                "a_arm": {"run": b_path.parent.name, "xlsx": b_xlsx,
                          "metrics": metrics_a, "llm_usage": llm_a,
                          "server_retry": retry_b, "quality_health": health_b},
                "b_arm": {"xlsx": str(args.input), "metrics": metrics,
                          "llm_usage": llm_b},
            }}
        except (SystemExit, Exception) as e:  # noqa: BLE001 - 对比失败不丢本次 run 产物
            print(f"[对比] 生成失败（{e}），跳过 compare_report", flush=True)

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    llm_block = cfg.get(args.llm_key) or {}
    report_block = cfg.get(report_key) or {}
    meta = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "pipeline": "external",
        "batch_artifact": str(batch_path),
        "external": {
            "eval_id": join_report.get("eval_id"),
            "eval_time": join_report.get("eval_time"),
            "input": str(args.input),
            "join_summary": join_report["summary"],
            "metrics": metrics,
            "metrics_definition": {
                "pass_rate": "通过率 = 整通全对通数/总会话数（通过=该通判据全部答对）",
                "criteria_accuracy": "判据准确率 = Σ各通命中判据数/Σ各通判据总数（微平均）",
                "badcase": "不通过 ≡ 判据未全中（两判定等价，任一成立即 badcase）",
            },
        },
        "stats": {**stats, "score": {k: (v if not isinstance(v, float) else round(v, 2))
                                     for k, v in stats["score"].items()}},
        "latency_baseline": latency_baseline,
        "score_semantics": "final_score = 外部判据准确率×100（100=判据全命中；"
                           "<100 即 badcase；试次视为不同题，seed_index=外部序号）",
        "n_badcases": len(cases),
        "badcase_threshold": args.badcase_threshold,
        "stage_distribution": dict(Counter(a.get("stage") for a in analyses)),
        "module_distribution": dict(Counter(a.get("module") or "未定位" for a in analyses)),
        "evidence_check": {"cited": evidence_check["cited"],
                           "verified": evidence_check["verified"],
                           "rate": evidence_check["rate"],
                           "misses": evidence_check["misses"]},
        "dual_source": {
            "cross_summary": cross_summary,
            "signals_summary": signals_summary,
            "module_pattern_matrix": agg_rows,
        },
        **(compare_meta or {}),
        "llm": {
            "analysis": {"key": args.llm_key,
                         "model": llm_block.get("model_name") or llm_block.get("model_id")},
            "report": {"key": report_key,
                       "model": report_block.get("model_name") or report_block.get("model_id")},
        },
        "elapsed_sec": round(time.monotonic() - t0, 1),
        "report": str(report_path),
    }
    (run_dir / "pipeline_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"===== 完成 =====", flush=True)
    print(f"报告: {report_path}", flush=True)
    if heavy:
        print(f"模块定位报告（规则×LLM 双源，确定性聚合）: {run_dir / 'module_localization.md'}",
              flush=True)
    print(_score_summary_line(stats), flush=True)
    print(f"双指标: 通过率 {metrics['n_pass']}/{metrics['n_total']}"
          f"（{_pct(metrics['pass_rate'])}）"
          f" | 判据准确率 {metrics['criteria_hit']}/{metrics['criteria_total']}"
          f"（{_pct(metrics['criteria_accuracy'])}，微平均）", flush=True)
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="外部评测一键 pipeline：外部结果关联合成本地日志（step1'）→ "
                    "badcase 根因分析（step2）→ 总结报告（step3）")
    parser.add_argument("--input", required=True, help="外部评测结果 xlsx 路径")
    parser.add_argument("--turn-log", default=str(eval_external.DEFAULT_TURN_LOG_DIR),
                        help="我方 turn_log 目录/文件（http_server 埋点）")
    parser.add_argument("--telemetry", default=str(eval_external.DEFAULT_TELEMETRY),
                        help="降级关联源 turn_telemetry.jsonl")
    parser.add_argument("--config", default="examples/tsb_conv/config_smart.json",
                        help="kare 配置路径（仅取 LLM 块供 step2/3 分析用；"
                             "被分析的对话由外部评测 × turn_log 决定，与此无关）")
    parser.add_argument("--out-dir", default=_DEFAULT_OUT_DIR, help="run 目录父路径")
    parser.add_argument("--tag", default="ext", help="run/产物 tag")
    parser.add_argument("--synth-only", action="store_true",
                        help="只做 step1' 合成（不调 LLM），产出 csv + 关联报告")
    parser.add_argument("--llm-key", default="llm", choices=["llm", "llm_bedrock"],
                        help="step2 分析 LLM 配置块")
    parser.add_argument("--report-llm-key", default=None, choices=["llm", "llm_bedrock"],
                        help="step3 报告 LLM 配置块（缺省与分析同一块）")
    parser.add_argument("--llm-max-tokens", type=int, default=8192)
    parser.add_argument("--analysis-concurrency", type=int, default=4)
    parser.add_argument("--max-typical", type=int, default=6)
    parser.add_argument("--badcase-threshold", type=int, default=100,
                        help="重/轻分级线：score<该值逐例分析（默认 100=全部逐例）")
    parser.add_argument("--pass-threshold", type=int, default=90)
    parser.add_argument("--reuse-analysis", action="store_true",
                        help="复用同目录既有 badcase_analysis.csv 的成功分析（同分才复用）")
    parser.add_argument("--reuse-from", default=None,
                        help="复用指定 run 目录 badcase_analysis.csv 的成功分析"
                             "（同分才复用；报告迭代重跑免重析 LLM）")
    parser.add_argument("--server-log", default=None,
                        help="http_server 服务日志（LLM 重试计数，P0-3 专项观测；"
                             "A/B 验收每臂独立日志文件，如 serve_logged.sh 产物）")
    parser.add_argument("--compare", default=None,
                        help="A/B 对比：另一批产物（xlsx/csv/目录）")
    args = parser.parse_args()
    asyncio.run(run_pipeline(args))


if __name__ == "__main__":
    main()