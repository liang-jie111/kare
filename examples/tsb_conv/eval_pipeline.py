"""一键评测 pipeline：跑批 → badcase 根因分析（LLM）→ 总结报告（LLM）。

三步串联，一条命令完成「跑批评测 + 分析 + 总结」：

    # 全流程（跑批 + 分析 + 报告）
    python -m examples.tsb_conv.eval_pipeline --config examples/tsb_conv/config_smart.json \\
        --persona-index 0 --seed-start 0 --seed-end 20 --max-turns 15

    # 只分析已有跑批产物（xlsx 或 *_episodes.csv，自动配对 turns 文件）
    python -m examples.tsb_conv.eval_pipeline --skip-run --input xlsx_ab_smart_15

三步说明：
Step 1  跑批：复用 sim_run_all_cli.run_all（probe 多轮批量），xlsx/csv 写入 run 目录，
        同时把内存 results（episode dict，含每轮 debug + eval）传给后续步骤。
Step 2  根因分析 + 环节定位：final_score != 100 的有效 episode 逐个送 LLM——
        - 根因：参考 eval 的 problematic_turns / summary + 完整对话
        - 环节：按出问题轮次读该轮 debug（guard / route / docs / merge / card /
          last_retrieved_docs / facts ...），定位 检索 / 决策 / 生成 哪个环节的问题
        - **模块级定位（双源共识，可信度优先）**：规则引擎先从逐轮 debug 确定性提取
          「模块异常信号」（16 种问题模式，每条自带 field=value 证据链）→ 随 prompt
          送 LLM 逐条确认/驳回并独立做逐轮归因 → 双源交叉（模块集交集）+ LLM 引用
          逐例核验 → 定位来源（双源一致/仅规则/仅LLM/双源冲突）与综合置信度由机器
          裁定，不由 LLM 自评；双源冲突 case 进人工复核清单
        落盘为 badcase 分析表：原跑批标注表（csv/xlsx）筛出全部 badcase 行，
        根因分析与环节定位结果拆成固定列（环节定位/证据/根因/问题概括/失分维度/
        改进方向/定位轮次/规则信号/定位来源/综合置信度/证据核验/优化技术点…）
        追加在行尾；另落 module_localization.md（模块×问题模式矩阵 + 可信度总览 +
        优化技术点 + 人工复核清单，纯 Python 确定性聚合，不经 LLM）。
Step 3  总结报告：Python 先算统一口径统计（final_score 与质量型维度：均分 / 满分率 /
        合格率 / badcase 率，排除 error 与 -1 哨兵；factual_consistency 单独用
        「知识正确率」口径——得分=本通知识回复正确比例，聚合只看均分，不用满分率/
        合格率衡量），连同 step2 逐 case 结果交 LLM 撰写 Markdown 报告（整体指标 /
        问题分布 / 典型case与根因（日语附中文翻译）/ 改进建议 / 总体结论）。

产物（run 目录内）：sim_all_*.xlsx|csv（step1）、badcase_analysis.csv（step2，
原标注表 + 追加分析列）、report.md（step3）、pipeline_meta.json（参数快照 + 统计 +
耗时）。
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples.tsb_conv.sim_run_all_cli import run_all as _run_batch
from examples.tsb_conv.sim_server import _eval_dims
from kare.tool import create_llm

_DEFAULT_ENV = "http://10.112.2.46:8095"

# ══════════════════════════════════════════════════════════════════════
# 常量：评分维度（probe）中文名；分析 LLM 输出 JSON schema
# ══════════════════════════════════════════════════════════════════════

DIM_CN = {
    "endless_clarification": "反复澄清",
    "multi_turn_consistency": "多轮一致性",
    "premature_fallback": "过早兜底",
    "context_forgetting": "上下文遗忘",
    "factual_consistency": "事实一致性",
}

# factual_consistency（事实一致性）的得分含义与其它维度不同，统计口径单独处理：
# 该维度得分 = 本通会话「知识回复正确比例」（90 分 = 每10个知识问题约9个回复正确），
# 各通得分取平均即为智能客服的知识回复正确率；不用满分率/合格率衡量——一通会话全部
# 知识回复零失误才算满分，口径过严，满分率恒低，会严重低估知识正确性并误导主要问题
# 排序。其余维度得分 = 质量/缺陷程度（100=无问题，越低越严重），维持满分率/合格率口径。
RATIO_DIM = "factual_consistency"

# 判分卡（AnswerabilityCard）摘要字段（digest 输出顺序）
_CARD_KEYS = ["coverage", "relevance", "conflict", "missing_prereq",
              "is_complete", "confidence", "defect_type", "gap_tags",
              "use_docs", "use_facts", "use_inferred", "use_history", "parse_ok"]

STAGES = ("检索", "决策", "生成")


# ══════════════════════════════════════════════════════════════════════
# 结果归一化：内存 episode dict 与 落盘文件（csv/xlsx）统一成同一结构
# ══════════════════════════════════════════════════════════════════════

def _episode_score(ev: dict) -> Optional[float]:
    """episode 总分：final_score → average_score → score（与 xlsx 导出口径一致）。"""
    if ev.get("final_score") is not None:
        return ev["final_score"]
    if ev.get("average_score") is not None:
        return ev["average_score"]
    return ev.get("score")


def _normalize_episode(ep: dict) -> dict:
    """内存 episode dict → 归一化结构（统一 eval 嵌套 / 维度 / 问题轮次）。"""
    ev = ep.get("eval") or {}
    problems: List[dict] = []
    raw = ev.get("issues") or ev.get("critical_issues") or ev.get("problematic_turns") or []
    for p in raw:
        if isinstance(p, dict):
            problems.append({
                "turn": p.get("turn_id", p.get("turn")),
                "dimension": p.get("dimension") or "",
                "detail": (p.get("detail") or p.get("reason") or "").strip(),
            })
        else:
            problems.append({"turn": None, "dimension": "", "detail": str(p)})
    turns = [{
        "turn": t.get("turn"),
        "customer": t.get("customer") or "",
        "agent": t.get("agent") or "",
        "debug": t.get("debug") or {},
    } for t in ep.get("turns", [])]
    return {
        "seq": ep.get("seq"),
        "seed_index": ep.get("seed_index"),
        "persona": ep.get("persona"),
        "first_query": ep.get("first_query"),
        "n_turns": len(turns),
        "end_reason": ep.get("end_reason"),
        "error": ep.get("error"),
        "score": _episode_score(ev),
        "dims": _eval_dims(ev),
        "confidence": ev.get("confidence"),
        "summary": ev.get("summary") or "",
        "problems": problems,
        "turns": turns,
        "conversation": _fmt_conversation(turns),
        "consistency_debug": _norm_consistency(ev.get("consistency_debug")),
    }


def _norm_consistency(raw) -> dict:
    """外部一致性质检结果 → dict（容忍 json 字符串 / 缺失 / 非法）。"""
    if not raw:
        return {}
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return {}
    return raw if isinstance(raw, dict) else {}


def _fmt_conversation(turns: List[dict], utt_cap: int = 500) -> str:
    """轮次列表 → 对话文本（[n] 客户 / 坐席，每句截断）。"""
    lines = []
    for t in turns:
        lines.append(f"[{t.get('turn')}] 客户: {t.get('customer', '')[:utt_cap]}")
        lines.append(f"     坐席: {t.get('agent', '')[:utt_cap]}")
    return "\n".join(lines)


def _to_float(v: Any) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _to_int(v: Any) -> Optional[int]:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _seed_index(v: Any) -> Any:
    """seed_index 容错解析：probe 为整数 → int；journey 链路 ID（如 open_account_003）
    等非整数值保留原字符串——_to_int 会把它们抹成 None，导致 --skip-run 重载后
    分析复用、规则信号、双源定位全挤到同一个 "None" 键下。
    """
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        return s


def _parse_problems_text(text: str) -> List[dict]:
    """episodes 落盘列 problematic_turns 文本 → 结构化问题列表。

    生成格式为 `turn{id}[{dimension}] {detail}` 以 "\\n" 连接；detail 自身可含换行，
    故按 `turnN[` 前瞻切分而非按行切。
    """
    probs: List[dict] = []
    for part in re.split(r"(?=turn\d+\[)", text or ""):
        part = part.strip()
        if not part:
            continue
        m = re.match(r"turn(\d+)\[(\w+)\]\s*(.*)", part, flags=re.S)
        if m:
            probs.append({"turn": int(m.group(1)), "dimension": m.group(2),
                          "detail": m.group(3).strip()})
        else:
            probs.append({"turn": None, "dimension": "", "detail": part})
    return probs


def _find_turns_file(episodes_path: Path) -> Optional[Path]:
    """episodes 文件 → 姊妹 turns 文件（xlsx 自带 turns sheet；csv 按 `_episodes`→`_turns`）。"""
    if episodes_path.suffix == ".xlsx":
        return episodes_path
    name = episodes_path.name
    if "_episodes" in name:
        return episodes_path.with_name(name.replace("_episodes", "_turns"))
    return None


def _load_table_rows(path: Path) -> List[dict]:
    """episodes/turns 文件 → list[dict]（xlsx 需 openpyxl，csv 走标准库）。"""
    if path.suffix == ".xlsx":
        try:
            import openpyxl
        except ImportError:
            raise SystemExit(f"读取 xlsx 需要 openpyxl（pip install openpyxl），或改用 csv: {path}")
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        ws = wb.active
        rows = list(ws.iter_rows(values_only=True))
        header = [str(h) for h in rows[0]]
        return [dict(zip(header, r)) for r in rows[1:]]
    csv.field_size_limit(min(sys.maxsize, 2 ** 31 - 1))
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _resolve_artifact(path) -> Path:
    """跑批产物解析：目录 → 最新 episodes csv/xlsx；文件原样返回（不存在报错）。"""
    p = Path(path)
    if p.is_dir():
        cands = sorted(list(p.glob("*_episodes.csv")) + list(p.glob("*.xlsx")),
                       key=lambda x: x.stat().st_mtime, reverse=True)
        if not cands:
            raise SystemExit(f"{p} 下未找到跑批产物（*_episodes.csv 或 *.xlsx）")
        return cands[0]
    if not p.exists():
        raise SystemExit(f"跑批产物不存在: {p}")
    return p


def _load_results_from_files(path) -> List[dict]:
    """跑批产物（xlsx 或 *_episodes.csv；目录则取最新）→ 归一化 episode 列表。"""
    p = _resolve_artifact(path)

    ep_rows = _load_table_rows(p)
    turns_by_seq: Dict[str, List[dict]] = {}
    turns_path = _find_turns_file(p)
    if turns_path is not None and turns_path.exists():
        for r in _load_table_rows(turns_path):
            try:
                debug = json.loads(r.get("debug") or "{}")
            except (json.JSONDecodeError, TypeError):
                debug = {}
            turns_by_seq.setdefault(str(r.get("seq")), []).append({
                "turn": _to_int(r.get("turn")),
                "customer": r.get("customer") or "",
                "agent": r.get("agent") or "",
                "route": r.get("route") or "",
                "guard": r.get("guard") or "",
                "merge": r.get("merge") or "",
                "debug": debug,
            })

    header = list(ep_rows[0].keys()) if ep_rows else []
    try:
        dim_cols = header[header.index("final_score") + 1: header.index("confidence")]
    except ValueError:
        dim_cols = []
    dim_cols = [c for c in dim_cols if c not in ("problematic_turns", "summary", "conversation")]

    eps = []
    for r in ep_rows:
        ev = {
            "final_score": _to_float(r.get("final_score")),
            "dimension_scores": {k: _to_float(r.get(k)) for k in dim_cols},
            "confidence": _to_float(r.get("confidence")),
            "summary": r.get("summary") or "",
            "problematic_turns": _parse_problems_text(r.get("problematic_turns") or ""),
            "consistency_debug": r.get("consistency_debug") or None,
        }
        eps.append({
            "seq": r.get("seq"),
            "seed_index": _seed_index(r.get("seed_index")),
            "persona": r.get("persona"),
            "first_query": r.get("first_query"),
            "end_reason": r.get("end_reason"),
            "turns": turns_by_seq.get(str(r.get("seq")), []),
            "eval": ev,
            "error": None,
        })
    return [_normalize_episode(e) for e in eps]


# ══════════════════════════════════════════════════════════════════════
# 统计（step 3 的权威口径：排除 error 与 <0 哨兵；维度排除 -1 未评估哨兵）
# ══════════════════════════════════════════════════════════════════════

# 分数档位（区分轻扣/重扣，维度分布与 overall 共用）
_BAND_ORDER = ("100", "90-99", "80-89", "<80")


def _band_of(v: float) -> str:
    return "100" if v >= 100 else "90-99" if v >= 90 else "80-89" if v >= 80 else "<80"


def compute_stats(episodes: List[dict], pass_threshold: int = 90) -> dict:
    """统一口径统计：final_score + 各维度均分/满分率/合格率/badcase率。

    双层阈值（针对外部一致性质检普遍严格导致的"未满分常态"）：
    - 满分率 = ==100 占比
    - 合格率 = >= pass_threshold（默认 90；轻扣 90-99 计合格，重扣 <90 单独看）

    factual_consistency 例外（知识正确率口径，见 RATIO_DIM）：各通得分=知识回复正确
    比例，聚合只看均分；满分率/合格率仍按通用逻辑计算（保持结构一致），但报告与
    对比口径不使用（渲染层跳过，见 _fmt_stats_md / _fmt_compare_md）。
    """
    errors = sentinels = 0
    valid: List[dict] = []
    for ep in episodes:
        if ep.get("error"):
            errors += 1
            continue
        if ep.get("score") is None or float(ep["score"]) < 0:
            sentinels += 1
            continue
        valid.append(ep)

    scores = [float(ep["score"]) for ep in valid]
    dim_keys: List[str] = []
    for ep in valid:
        for k in ep.get("dims") or {}:
            if k not in dim_keys:
                dim_keys.append(k)

    bands = Counter()
    for s in scores:
        bands[_band_of(s)] += 1
    full = sum(1 for s in scores if s >= 100)
    passed = sum(1 for s in scores if s >= pass_threshold)

    dims = []
    for k in dim_keys:
        vals = [float(ep["dims"][k]) for ep in valid
                if ep.get("dims", {}).get(k) is not None and float(ep["dims"][k]) >= 0]
        skipped = sum(1 for ep in valid
                      if ep.get("dims", {}).get(k) is None or float(ep["dims"][k]) < 0)
        if not vals:
            dims.append({"key": k, "cn": DIM_CN.get(k, k), "evaluated": 0, "skipped": skipped,
                         "mean": None, "full_rate": None, "pass_rate": None,
                         "bad_rate": None, "min": None, "bands": {}})
            continue
        dim_bands = Counter(_band_of(v) for v in vals)
        d_full = sum(1 for v in vals if v >= 100)
        d_pass = sum(1 for v in vals if v >= pass_threshold)
        dims.append({"key": k, "cn": DIM_CN.get(k, k), "evaluated": len(vals), "skipped": skipped,
                     "mean": sum(vals) / len(vals), "full": d_full, "full_rate": d_full / len(vals),
                     "pass": d_pass, "pass_rate": d_pass / len(vals),
                     "bad": len(vals) - d_full, "bad_rate": (len(vals) - d_full) / len(vals),
                     "min": min(vals), "bands": dict(dim_bands)})

    return {
        "total": len(episodes), "errors": errors, "sentinels": sentinels, "valid": len(valid),
        "score": {
            "mean": sum(scores) / len(scores) if scores else None,
            "median": statistics.median(scores) if scores else None,
            "min": min(scores) if scores else None, "max": max(scores) if scores else None,
            "full": full, "full_rate": full / len(scores) if scores else None,
            "pass": passed, "pass_rate": passed / len(scores) if scores else None,
            "pass_threshold": pass_threshold,
            "bad": len(scores) - full, "bad_rate": (len(scores) - full) / len(scores) if scores else None,
            "bands": dict(bands),
        },
        "dims": dims,
        "n_badcases": len(scores) - full,
    }


def _pct(v: Optional[float]) -> str:
    return "—" if v is None else f"{v:.1%}"


def _num(v: Optional[float]) -> str:
    return "—" if v is None else f"{v:.2f}"


def _bands_txt(bands: dict) -> str:
    return " | ".join(f"{b}×{bands.get(b, 0)}" for b in _BAND_ORDER) if bands else "—"


def _fmt_stats_md(stats: dict) -> str:
    """统计 → markdown 表（报告 prompt 直接引用，保证数字与 Python 计算一致）。"""
    o = stats["score"]
    pt = o.get("pass_threshold")
    lines = [
        f"有效样本 {stats['valid']}（排除 error {stats['errors']} + 哨兵(<0) {stats['sentinels']}）"
        f" | 均分 {_num(o['mean'])} | 中位数 {o['median']} | 最低 {o['min']}",
        f"final_score 满分（100）{o['full']} 通（{_pct(o['full_rate'])}）"
        + (f" | 合格（≥{pt}）{o.get('pass')} 通（{_pct(o.get('pass_rate'))}）" if pt is not None else "")
        + f" | badcase（<100）{o['bad']} 通（{_pct(o['bad_rate'])}）",
        f"分数分布: {_bands_txt(o.get('bands') or {})}",
        "",
        "| 维度 | 中文 | 有效样本 | 均分 | 满分率 | 合格率 | badcase率(<100) | 最低 | 未评估(-1) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for d in stats["dims"]:
        if d["key"] == RATIO_DIM:
            # 知识正确率口径：满分率/合格率/badcase率不适用（见表下专项说明），只看均分
            lines.append(f"| {d['key']} | {d['cn']} | {d['evaluated']} | {_num(d['mean'])} "
                         f"| —¹ | —¹ | —¹ | "
                         f"{'—' if d['min'] is None else d['min']} | {d['skipped']} |")
        else:
            lines.append(f"| {d['key']} | {d['cn']} | {d['evaluated']} | {_num(d['mean'])} "
                         f"| {_pct(d['full_rate'])} | {_pct(d.get('pass_rate'))} | {_pct(d['bad_rate'])} | "
                         f"{'—' if d['min'] is None else d['min']} | {d['skipped']} |")
    fd = next((d for d in stats["dims"] if d["key"] == RATIO_DIM), None)
    if fd and fd.get("mean") is not None:
        n_ok, n_bad = fd["mean"] / 10.0, (100 - fd["mean"]) / 10.0
        lines += ["",
                  f"¹ 事实一致性（{RATIO_DIM}）为**知识正确率口径**，与其它维度（质量分，"
                  "100=无问题）含义不同，不用满分率/合格率衡量：",
                  "  - 得分含义：本通会话知识回复的正确比例（90 分 = 每10个知识问题约9个"
                  "回复正确）；",
                  f"  - 知识回复正确率 = **均分 {fd['mean']:.2f}**：平均每10个知识问题约 "
                  f"{n_ok:.1f} 个回复正确、约 {n_bad:.1f} 个有问题"
                  f"（{fd['evaluated']} 通有知识回复参与评估，另 {fd['skipped']} 通无知识"
                  "回复未评估）；",
                  "  - 满分要求一通会话全部知识回复零失误，口径过严，该维度是否为短板"
                  f"**只看均分**；每通分数分布仅作离散度参考: "
                  f"{_bands_txt(fd.get('bands') or {})}"]
    # 维度分数分布（区分轻扣 90-99 与重扣 <90，供质检严格度校准讨论）
    if any(d.get("bands") for d in stats["dims"]):
        lines += ["", "维度分数分布（区分轻扣/重扣；factual_consistency 为每通正确率分布，"
                  "仅作参考）:"]
        for d in stats["dims"]:
            if d.get("bands"):
                lines.append(f"- {d['key']}: {_bands_txt(d['bands'])}")
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════
# step 2：badcase 根因分析 + 环节定位（检索 / 决策 / 生成）
# ══════════════════════════════════════════════════════════════════════

def _short(v: Any, cap: int = 80) -> str:
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    return s[:cap]


def _repair_note(rp: dict) -> str:
    """`meta["repair"]` → 一行处置去向（接在"本轮生成过坏断言"后面，免得读者把报出来的
    病当成没处理）。

    `mode=fallback` 有两种来路，都兜底但过程不同，不能一律说成"重写未过复检"：
    - `gate=hall`/`rel`：重写版出来了、复检没过；
    - `gate=unchanged`：整条回复被判该删、重写又没产出（压根没有候选版可复检）。
    """
    if rp.get("mode") == "fallback" and rp.get("gate") == "unchanged":
        return "（重写无产出 → 兜底话术）"
    return {"rewrite": "（已重写并通过复检）",
            "fallback": "（重写未过复检 → 兜底话术）"}.get(
        rp.get("mode"), f"（未重写：{rp.get('gate') or 'n/a'}）")


def _judge_reason_note(block: dict) -> str:
    """判官判定块 → 证据串后缀「；判官理由：…」；判官没给理由时返回空串。

    理由只在判坏时产出（判好/解析失败都为空），空着还往证据里塞就是噪音。
    用「判官理由」这个 CJK 前缀而不是 `reason=`：证据串后面要过 citation 回验
    （`_VERIFIABLE_KEYS` 的 ascii key=value 白名单），别让日文理由被当成待核验引用。
    """
    reason = ((block or {}).get("reason") or "").strip()
    return f"；判官理由：{_short(reason, 150)}" if reason else ""


def digest_turn_debug(debug: dict) -> str:
    """单轮 debug dict → 紧凑摘要（供 LLM 环节定位），剥离 prompt 等超长字段。

    字段语义与 examples/tsb_conv/talker.py 主流程一一对应：
    guard（意图守卫）→ docs/merge（检索+补召回合并门）→ card（判分卡）→
    route（策略路由）→ ctx（facts/inferred/召回文档）→ tasks（后台推理）。
    """
    if not debug:
        return "（本轮无 debug 信息）"
    lines: List[str] = []
    g = debug.get("guard") or {}
    gp = g.get("payload") or {}
    lines.append(f"guard: reason={g.get('reason')} action={g.get('action')} "
                 f"is_banking_intent={gp.get('is_banking_intent')}")
    tk = debug.get("talker") or {}
    meta = tk.get("meta") or {}
    blocked = tk.get("blocked")
    lines.append(f"route: {tk.get('route')}"
                 + ("  ← talker 被 guard 拦截（无检索/判分/生成）" if blocked else "")
                 + f" | quality_ok: {tk.get('quality_ok')} | is_relevant: {meta.get('is_relevant')}")
    # 回复级两道质检的判定 + 判官理由（判好时判官不产理由，这段就省略）。理由只做
    # 诊断：让"为什么判坏""两次重跑为什么翻转"事后读得出，不参与任何分支。
    qc = []
    for name in ("hallucination", "relevance"):
        blk = meta.get(name) or {}
        if not blk:
            continue
        seg = f"{name}={blk.get('label')}"
        reason = (blk.get("reason") or "").strip()
        if reason:
            seg += f" 理由={_short(reason, 150)}"
        qc.append(seg)
    if qc:
        lines.append("质检: " + " | ".join(qc))
    lines.append(f"检索: docs数={meta.get('docs')} merge={meta.get('merge')}")
    card = meta.get("card")
    if card:
        brief = {k: card.get(k) for k in _CARD_KEYS}
        lines.append(f"判分卡(card): {json.dumps(brief, ensure_ascii=False)}")
        reason = (card.get("reason") or "").strip()
        if reason:
            lines.append(f"判分卡理由: {reason[:300]}")
    else:
        lines.append("判分卡(card): （无——guard 拦截轮或未触发判分）")
    ctx = debug.get("ctx") or {}
    persistent = ctx.get("persistent") or {}
    facts = persistent.get("facts") or []
    lines.append(f"ctx: ask_count={ctx.get('ask_count')} facts数={len(facts)} "
                 f"inferred数={len(persistent.get('inferred') or [])}")
    if facts:
        lines.append("已确认事实: " + "; ".join(
            f"{f.get('key')}={_short(f.get('value'), 50)}" for f in facts[:5]))
    lrd = persistent.get("last_retrieved_docs") or {}
    if lrd:
        docs = lrd.get("docs") or []
        brief = " | ".join(_short(d.get("summary") or d.get("question"), 50) for d in docs[:5])
        lines.append(f"本轮检索query: {lrd.get('query')} → 召回{len(docs)}篇: {brief}")
    tasks = debug.get("tasks") or []
    if tasks:
        lines.append("后台任务: " + "; ".join(
            f"{t.get('task_id')}→{_short(t.get('outputs'), 60)}" for t in tasks[:6]))
    return "\n".join(lines)


_CONFLICT_STATUSES = ("存在冲突", "存在无据可依", "无据可依", "存在风险", "部分有据")


def _conflict_claims(cd: dict) -> List[dict]:
    """consistency_debug → 未通过核验的断言列表（存在冲突 / 无据可依等）。"""
    return [c for c in (cd.get("claims_detail") or [])
            if any(s in str(c.get("status") or "") for s in _CONFLICT_STATUSES)]


def _consistency_digest(case: dict, max_claims: int = 8) -> str:
    """episode 的外部一致性质检摘要（总评 + 未通过断言逐条），供分析 prompt / 报告材料。

    每条断言给出：出问题的坐席回复轮次（cs_reply_num）、断言原文、质检状态、
    核验理由（含质检失败模式标签，如「D必备项遗漏」「硬规则B极性反转」）、正确证据。
    """
    cd = case.get("consistency_debug") or {}
    if not cd:
        return "（本通无一致性质检记录）"
    lines = [f"总评: status={cd.get('status')} score={cd.get('score')} "
             f"final_status={cd.get('final_status')} knowledge_source={cd.get('knowledge_source')}"]
    claims = _conflict_claims(cd)
    if not claims:
        lines.append("全部断言均「完全有据可依」——失分不来自事实冲突，重点看其它维度")
        return "\n".join(lines)
    lines.append(f"未通过核验断言 {len(claims)} 条（全部断言 {len(cd.get('claims_detail') or [])} 条）:")
    for c in claims[:max_claims]:
        lines.append(
            f"- turn{c.get('cs_reply_num')} [{c.get('status')}] 断言: {_short(c.get('text'), 120)}\n"
            f"  核验: {_short(c.get('reason'), 200)}\n"
            f"  正确证据: {_short(c.get('evidence_snippet'), 100)}")
    if len(claims) > max_claims:
        lines.append(f"（其余 {len(claims) - max_claims} 条略）")
    return "\n".join(lines)


STAGE_GUIDE = """\
## 链路环节与 debug 字段对照（环节定位依据）

坐席每轮回复链路：guard 意图识别 → 检索（kg 召回 top-k + 补召回合并门）→ 判分/决策
（AnswerabilityCard 判分卡 + 策略路由）→ 生成（带引证 RAG 生成）→ 相关性质检。

| 环节 | 判定依据（debug 字段） |
|---|---|
| **检索** | 该轮召回文档里根本没有回答所需知识：`meta.docs`=0 或过少；`card.coverage`=none/partial 且缺的正是所需知识；`last_retrieved_docs` 中各 doc 摘要与问题无关；`merge`=skipped_no_extra 且前轮不完备（应补召回却没补上） |
| **决策** | 知识在但决策带偏：客户问银行业务却被 `guard.reason=non_banking` 误转人工；判分卡判错（`card.is_complete` 该 True 判 False → 反复澄清 `smart_clarify`；该 False 判 True → 缺知识硬答）；`facts` 里已有答案但 `card.use_facts`=False（上下文遗忘）；`ask_count` 超澄清预算；路由选择错误 |
| **生成** | 弹药完备但没用好：`card.coverage`=full 且 `is_complete`=True、召回文档含正确答案，但最终回复仍遗漏必备项 / 极性反转 / 与证据矛盾 / 编造；`is_relevant`=False（答非所问）；违反引证规范 |

定位优先级：先看知识是否被召回（检索），再看判分/路由是否带偏（决策），最后看
弹药完备时回复是否正确（生成）。多环节叠加时逐一指出，stage 填组合（如「检索+生成」）。

## 问题模块对照（module 定位依据，比环节更细——决策/生成堆得太多时用它区分）

| 问题模块 | 所属环节 | 判定依据（debug / consistency_debug 字段） |
|---|---|---|
| **意图识别** | 决策 | `guard.reason`=non_banking / unsafe 把银行业务或可答问题误拦、误转人工（`guard.action`=transfer_human 且该问题本可回答） |
| **知识检索** | 检索 | kg 召回缺失/无关：`meta.docs`=0 或过少、`card.coverage`=none/partial、`last_retrieved_docs` 与问题无关；`cdbr.stop`=rounds_exhausted（CDBR 补检耗尽仍缺知识）；consistency 断言「存在无据可依」且该轮确实没召回相关知识 |
| **补召回合并** | 检索 | 前轮不完备但 `merge`=skipped_no_extra（应补召回未补）；补召回结果未合并进弹药 |
| **判分卡** | 决策 | `card.is_complete` / `card.coverage` 判错：该完备判不完备 → 反复澄清；不完备判完备 → 缺知识硬答 |
| **答案决策** | 决策 | 不完备时的直答判定任务（`meta.merge`=merged_incomplete 轮才有）：`meta.decision.can_direct_answer`=true 但 `card.is_complete`=false / `card.coverage`≠full 仍走 smart_direct——basis（docs/facts）可信度被高估，缺的前置知识没问就直答 |
| **策略路由** | 决策 | `talker.route` 选错出口：应直答却 smart_clarify / 应澄清却硬答（`route`=smart_direct 且 `card.is_complete`=false）/ 不该转人工却转 |
| **上下文记忆** | 决策 | `facts` 已确认信息未复用（`card.use_facts`=False）、无视 persona/前文已给信息重复询问或前后矛盾（context_forgetting 类失分的典型模块） |
| **澄清控制** | 决策 | `ctx.ask_count` 超澄清预算、连续多轮澄清同一件事（endless_clarification 类失分） |
| **答案生成** | 生成 | 弹药完备（coverage=full / is_complete=True / 证据含正确答案）但回复错误：consistency 断言「存在冲突」给出了**问题轮次（cs_reply_num）+ 错误断言原文 + 正确证据**——证据在却漏必备项（D）/ 极性反转（硬规则B）/ 数值错 / 编造 / 引证违规 |
| **质量校验** | 生成 | 相关性质检/质量门漏拦：`is_relevant`=False、`hallucination.label`=hallucinated 却照常返回（该拦没拦） |
| **兜底恢复** | 决策 | 过早兜底（premature_fallback）或兜底/转人工后对话状态未恢复 → 无效循环、重复确认 |
| **补答直吐** | 决策+生成 | `meta.repair_direct`=true 的轮——reasoner 备好的 未答补答/幻觉纠正 **前置拼进**本轮回复（幻觉纠正+补答+新答 一条多段消息）；典型伤法：段间互相矛盾、答的是上一轮的问题（前提替换）、拖延话术占满整轮（確認しております/少々お待ちください） |
| **语义缓存** | 决策 | `route`=kc_rag_cache_raw / kc_rag_cache_generated 的轮——缓存分支**不注入 facts、不做判分卡**（判分传 facts_task=None），已确认的个人上下文（国籍/证件/办理方式）在该轮完全不可见 → 缓存答案与前文矛盾 |

module 定位规则：按上表挑 1-2 个最贴合的模块（可组合，如「知识检索+答案生成」）；
证据优先级：consistency_debug 冲突断言（轮次级定位）> 该轮 debug 链路字段 > 标注 problematic_turns。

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
`card.coverage`：知识没召回是知识检索、知识在却编造是答案生成。
"""

ANALYSIS_SYSTEM = "你是 KARE 日系银行客服机器人（多轮 RAG 对话坐席）的评测分析专家，用中文作答。"

ANALYSIS_OUTPUT_SPEC = """\\
只输出一个 JSON 对象（不要多余文本、不要 markdown 围栏）：
{
  "seed_index": <int，episode 的 seed_index>,
  "final_score": <number>,
  "problem_dimensions": ["<失分维度的英文 key，按严重程度从重到轻>"],
  "stage": "<检索|决策|生成|检索+决策|检索+生成|决策+生成>",
  "problem_module": "<问题模块：意图识别|知识检索|补召回合并|判分卡|答案决策|策略路由|上下文记忆|澄清控制|答案生成|质量校验|兜底恢复|补答直吐|语义缓存，可组合（如「知识检索+答案生成」），从上表挑最贴合的 1-2 个>",
  "stage_confidence": "<high|medium|low>",
  "stage_evidence": "<引用上方 debug / consistency_debug 的具体字段值佐证定位（如 cs_reply_num=6、card.coverage、route、guard.reason），中文>",
  "turn_attributions": [
    {"turn": <int 出问题轮次>, "module": "<该轮问题模块>", "pattern": "<从问题模式枚举选>", "evidence": "<该轮 debug/consistency 字段引用，如 route=kc_rag_cache_raw、repair_direct=true>"}
  ],
  "signal_review": [
    {"pattern": "<机器预定位信号之一>", "verdict": "确认|驳回", "reason": "<一句话：结合对话/证据为何确认或驳回>"}
  ],
  "root_cause": "<详细根因分析，中文 ≤200 字：为什么会失分，链路哪一步出了什么问题>",
  "defect_summary": "<一句话问题概括，中文 ≤30 字，用于跨 case 聚合>",
  "fix_hint": "<一句话改进方向，中文>"
}"""


def _stage_guide_md() -> str:
    """STAGE_GUIDE 模板 + 问题模式枚举明细（判定法直供 LLM，选择零歧义）。"""
    enum_lines = "\n".join(
        f"- `{k}`（{v['name']}｜{v['module']}｜判定：{v['detect']}）"
        for k, v in PATTERN_CATALOG.items())
    return STAGE_GUIDE.replace("{pattern_enum}", enum_lines)


def build_badcase_prompt(case: dict, signals: Optional[List[dict]] = None) -> str:
    """badcase → 根因分析 prompt（对话 + 标注 + 出问题轮次 debug 摘要 + 机器预定位信号）。"""
    dims_txt = "  ".join(
        f"{k}({DIM_CN.get(k, k)})={v}" for k, v in (case.get("dims") or {}).items())
    probs_txt = "\n".join(
        (f"- turn{p['turn']}[{p['dimension']}] {p['detail']}"
         if p.get("turn") is not None else f"- {p['detail']}")
        for p in case.get("problems") or []) or "（无）"

    # 机器预定位信号（规则引擎确定性提取，供 LLM 逐条确认/驳回）
    sig_lines: List[str] = []
    for s in signals or []:
        sig_lines.append(
            f"- turn{s.get('turn')} [{s.get('pattern')}｜{s.get('module')}] "
            f"证据: {s.get('evidence')}")
    sig_txt = ("\n".join(sig_lines)
               if sig_lines else "（规则引擎未在该通检出确定性异常信号——请独立定位）")

    turns_by_no = {t.get("turn"): t for t in case.get("turns") or []}
    focus = sorted({p["turn"] for p in case.get("problems") or []
                    if p.get("turn") is not None})
    # 出问题轮次 + 各自前一轮（决策依赖上轮状态），去重后截断
    focus_ctx = sorted(set(focus) | {t - 1 for t in focus if t > 1})[:8]
    if not focus_ctx:   # 标注未给轮次 → 兜底取最后 3 轮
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
        debug_lines.append("")

    return f"""\
# 任务：对话质量 badcase 根因分析 + 问题环节定位

## episode 概要
- seed_index: {case.get('seed_index')}  persona: {case.get('persona')}  轮数: {case.get('n_turns')}  end_reason: {case.get('end_reason')}
- final_score: {case.get('score')}/100（未满 100 分 → badcase）
- 各维度得分: {dims_txt or '（无）'}（-1 表示该项未评估，忽略）
- 标注 summary（评测器总体评价）: {case.get('summary') or '（无）'}
- 标注 problematic_turns（出问题的轮次及描述）:
{probs_txt}

## 完整对话（[n] 为轮次，对话为日语）
{case.get('conversation', '')}

## 出问题轮次的链路 debug（含各自前一轮作为上下文）

{chr(10).join(debug_lines) if debug_lines else '（无 debug）'}

## 外部一致性质检结果（consistency_debug：逐断言核对坐席回复与检索证据，轮次级定位的强证据）

{_consistency_digest(case)}

## 机器预定位信号（规则引擎从该通逐轮 debug **确定性**提取，每条自带 field=value 证据链）

{sig_txt}

{_stage_guide_md()}
## 要求
1. 根因分析必须结合「标注 problematic_turns / summary」与对话内容，说明失分的直接原因与深层原因。
2. 环节定位必须引用上方 debug 的具体字段值作为证据（如 card.coverage、route、guard.reason 等），
   按「定位优先级」判断问题出在 检索 / 决策 / 生成 哪个环节；并按「问题模块对照」给出更细的
   problem_module。consistency_debug 的冲突断言（cs_reply_num=轮次 + 失败模式）是最直接的问题轮次证据，
   有冲突断言时必须优先引用（如「cs_reply_num=6 存在冲突（D必备项遗漏）」）。
3. **逐轮归因（turn_attributions）**：对每个出问题轮次给出 {{轮次, 模块, pattern, 证据}}；
   pattern 必须从「问题模式枚举」中选，证据必须引用该轮真实字段值。
4. **机器信号复核（signal_review）**：对上方每条「机器预定位信号」逐条判定——结合完整对话
   与该轮证据「确认」（信号成立且与失分相关）或「驳回」（误报/与失分无关，说明理由）。
   机器信号只是模式匹配，你有完整对话语境，推翻它是对的。
5. 日语内容理解后一律用中文作答。

{ANALYSIS_OUTPUT_SPEC}"""


def _parse_json_obj(text: str) -> Optional[dict]:
    """宽容解析 LLM 输出的 JSON 对象（容忍围栏 / 前后缀文本）。"""
    text = (text or "").strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    if start >= 0:
        try:
            obj, _ = json.JSONDecoder().raw_decode(text[start:])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


async def _chat_json(llm, system: str, prompt: str, task_tag: str,
                     max_attempts: int = 2) -> Optional[dict]:
    """LLM 调用 → JSON 对象；解析失败带提醒重试一次。"""
    reminder = ""
    for attempt in range(1, max_attempts + 1):
        text = await llm.chat(prompt + reminder, system_instruction=system,
                              task_tag=task_tag)
        obj = _parse_json_obj(text)
        if obj is not None:
            return obj
        reminder = "\n\n（上次输出无法解析为 JSON。严格按 schema 只输出一个 JSON 对象，不要任何其他文本。）"
    return None


_STAGE_EN = {"retrieval": "检索", "retrieve": "检索",
             "decision": "决策", "decision/judge": "决策", "guard": "决策",
             "generation": "生成", "generate": "生成"}


def _norm_stage(raw: Any) -> str:
    """LLM 的 stage 输出 → 规范环节值。

    容忍：中文/英文、括号注释（「决策（意图识别）」）、分隔符（+ / 、 / ，）、
    大小写。多环节输出按 首次出现顺序 组合（如「检索+生成」）。
    """
    if not raw:
        return "未定位"
    text = str(raw)
    found: List[str] = [s for s in STAGES if s in text]
    if not found:
        low = text.lower()
        found = [cn for key, cn in _STAGE_EN.items() if key in low]
    if not found:
        return "未定位"
    return "+".join(dict.fromkeys(found))


MODULES = ["意图识别", "知识检索", "补召回合并", "判分卡", "答案决策",
           "策略路由", "上下文记忆", "澄清控制", "答案生成", "质量校验", "兜底恢复",
           "补答直吐", "语义缓存"]


# LLM 常见变体 → 规范模块名（英文/俗称/链路名）
_MODULE_ALIAS = {
    "guard": "意图识别", "intent": "意图识别", "意图": "意图识别",
    "retrieval": "知识检索", "retrieve": "知识检索", "检索": "知识检索", "召回": "知识检索",
    "merge": "补召回合并", "补召回": "补召回合并", "合并": "补召回合并",
    "card": "判分卡", "判分": "判分卡", "answerability": "判分卡",
    "decision": "答案决策", "answer_decision": "答案决策", "直答判定": "答案决策",
    "答案判定": "答案决策", "can_direct": "答案决策",
    "route": "策略路由", "routing": "策略路由", "路由": "策略路由", "策略": "策略路由",
    "facts": "上下文记忆", "context": "上下文记忆", "记忆": "上下文记忆", "上下文": "上下文记忆",
    "clarify": "澄清控制", "ask": "澄清控制", "澄清": "澄清控制",
    "generation": "答案生成", "generate": "答案生成", "生成": "答案生成", "gen": "答案生成",
    "quality": "质量校验", "relevance": "质量校验", "质检": "质量校验", "校验": "质量校验",
    "fallback": "兜底恢复", "兜底": "兜底恢复", "转人工": "兜底恢复",
    "repair": "补答直吐", "直吐": "补答直吐", "补答": "补答直吐", "补件": "补答直吐",
    "cache": "语义缓存", "semantic_cache": "语义缓存", "缓存": "语义缓存",
}


def _norm_module(raw: Any) -> str:
    """LLM 的 problem_module 输出 → 规范问题模块值（容忍变体/分隔符，可组合）。"""
    if not raw:
        return "未定位"
    text = str(raw)
    found: List[str] = [m for m in MODULES if m in text]
    if not found:
        low = text.lower()
        for key, cn in _MODULE_ALIAS.items():
            if key in low and cn not in found:
                found.append(cn)
    if not found:
        return "未定位"
    return "+".join(dict.fromkeys(found))


def _clean_analysis(obj: Optional[dict], case: dict) -> dict:
    """LLM 输出 → 规范 analysis 记录（截断 + 字段校验 + 兜底）。"""
    stage = _norm_stage((obj or {}).get("stage"))
    module = _norm_module((obj or {}).get("problem_module"))
    dims_raw = (obj or {}).get("problem_dimensions") or []
    dims = [str(d) for d in dims_raw if str(d) in (case.get("dims") or {})]
    # 逐轮归因：{turn, module, pattern, evidence}——pattern 校验到枚举（未命中保留原文）；
    # LLM 偶发 `a|b` 组合 pattern → 拆成多条（evidence 共用）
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
                "module": _norm_module(ta.get("module")),
                "pattern": pat if pat in PATTERN_CATALOG else (pat or "其他"),
                "evidence": str(ta.get("evidence") or "")[:200],
            })
    # 机器信号复核：{pattern, verdict, reason}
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


# ══════════════════════════════════════════════════════════════════════
# step 2 增强：模块异常规则引擎（确定性信号）+ 双源共识定位（可信度量化）
# ══════════════════════════════════════════════════════════════════════
#
# 可信度设计（三道防线，全部可量化、可复核）：
# 1. 规则引擎从逐轮 debug 确定性提取「模块异常信号」（零 LLM、零幻觉，每条自带
#    field=value 证据链）——第一意见；
# 2. LLM 拿到机器信号后逐条「确认/驳回」并独立定位——第二意见 + 对抗校验；
# 3. 双源交叉：模块集有交集=双源一致，无交集=双源冲突（进人工复核清单）；
#    LLM 引用的 key=value 再与该通出问题轮次的真实 debug 逐例核验。
# 置信度由 双源一致性 × 逐例核验率 机器裁定，不再由 LLM 自评。

# 问题模式目录：pattern → 模块/环节/描述/确定性判定法/优化方向/技术点。
# pattern 是聚合主键（LLM 输出也从该枚举里选）——聚合统计零歧义。
PATTERN_CATALOG: Dict[str, dict] = {
    "guard_misroute": {
        "module": "意图识别", "stage": "决策",
        "name": "业务问题误拦/误转人工",
        "detect": "guard.action=transfer_human 或 talker.blocked=true；payload.is_safe=false → 安全分类误判、payload.is_banking_intent=false → 银行意图分类误判",
        "fix": "guard 误拦率监控 + 非业务判据阈值校准（按 payload 细分安全/意图两个子判据）",
        "tech": ["non_biz_intent 4 路 LLM 判据的阈值/温度校准",
                 "is_safe=false 单独复核（安全词误命中）",
                 "误拦案例回流 guard few-shot", "转人工前增加一次业务词兜底规则"]},
    "retrieval_exhausted": {
        "module": "知识检索", "stage": "检索",
        "name": "CDBR 补检耗尽仍不完备",
        "detect": "cdbr.stop=rounds_exhausted/no_clue 且 card.coverage=none/partial",
        "fix": "补检轮数/线索生成质量/知识库覆盖",
        "tech": ["cdbr.retrieval_rounds 与 cdbr.extra_top_k 调参", "线索（query 改写）prompt 优化",
                 "该类 query 的知识库缺口盘点（offline 补库）"]},
    "retrieval_empty": {
        "module": "知识检索", "stage": "检索",
        "name": "该轮零召回",
        "detect": "meta.docs=0",
        "fix": "召回查询构造与 kg 召回阈值",
        "tech": ["query 归一化/同义改写", "kg_service cosine_threshold 与 topk 复核"]},
    "card_relevance_low": {
        "module": "知识检索", "stage": "检索",
        "name": "有文档但与问题不相关（召回未命中真知识）",
        "detect": "card.relevance=low/off（出问题轮）：判分卡明确判定检索文档与用户问题不相关，card.reason 记录了文档缺什么",
        "fix": "召回查询改写与排序质量、知识库内容缺口",
        "tech": ["card.reason 聚类 → 知识库缺口清单（offline 补库）",
                 "查询改写（口语→检索式）+ 混合召回（BM25+向量）",
                 "召回结果 rerank 后再入判分卡"]},
    "decision_overconfident": {
        "module": "答案决策", "stage": "决策",
        "name": "直答判定过度自信（不完备仍放行直答）",
        "detect": "decision.can_direct_answer=true 且 card.is_complete=false（route=smart_direct）",
        "fix": "answer_decision 与判分卡结论的仲裁一致性",
        "tech": ["can_direct_answer 的 basis（docs/facts）可信度打分校准",
                 "coverage=none 时禁止 direct 判定（硬约束）",
                 "missing_prereq 非空时强制走 ask_prereq"]},
    "route_direct_but_incomplete": {
        "module": "策略路由", "stage": "决策",
        "name": "判分卡不完备却直答（应澄清硬答）",
        "detect": "route=smart_direct 且 card.is_complete=false",
        "fix": "路由出口与判分卡结论的一致性约束",
        "tech": ["路由前置 is_complete 硬校验（不一致走 clarify）",
                 "answer_decision 分支与判分卡结论仲裁"]},
    "route_clarify_but_complete": {
        "module": "策略路由", "stage": "决策",
        "name": "判分卡完备却澄清（该答不答）",
        "detect": "route∈{talker_ask_prereq,smart_clarify,talker_clarify_intent} 且 card.is_complete=true",
        "fix": "同上（方向相反）",
        "tech": ["澄清出口前置 completeness 校验", "missing_prereq 判据收紧"]},
    "card_complete_conflict": {
        "module": "判分卡", "stage": "决策",
        "name": "判完备但该轮回复与证据冲突",
        "detect": "card.is_complete=true 且该轮(cs_reply_num)一致性质检「存在冲突」",
        "fix": "判分卡 coverage 误判（判完备其实缺关键知识）与生成错误的区分",
        "tech": ["card 判分 prompt 注入证据完整性清单", "coverage=full 的置信门槛提高",
                 "冲突断言回流 card few-shot"]},
    "facts_ignored": {
        "module": "上下文记忆", "stage": "决策",
        "name": "facts 非空但判分卡未采信",
        "detect": "card.use_facts=false 且 ctx.persistent.facts 非空（出问题轮）",
        "fix": "判分卡/路由对 facts 的强制采信",
        "tech": ["use_facts 判据收紧（facts 有相关键时默认 true）",
                 "facts 注入 card 判分 prompt 的完整性"]},
    "facts_lost": {
        "module": "上下文记忆", "stage": "决策",
        "name": "已确认事实键消失（回退/覆盖）",
        "detect": "ctx.persistent.facts 键集合较上一轮减少",
        "fix": "facts 并发 read-modify-write 覆盖问题",
        "tech": ["facts 更新改写时合并（ops 语义）或加版本号",
                 "缓存路径不 await facts_task 导致的竞态收口"]},
    "ask_overbudget": {
        "module": "澄清控制", "stage": "决策",
        "name": "澄清预算超限",
        "detect": "ctx.ask_count≥3",
        "fix": "澄清预算与升级策略",
        "tech": ["ask_count 上限后强制转人工/直答", "连续同因澄清检测"]},
    "gen_conflict": {
        "module": "答案生成", "stage": "生成",
        "name": "回复与证据冲突（极性反转/漏必备项等）",
        "detect": "该轮(cs_reply_num)一致性质检「存在冲突」",
        "fix": "带引证生成的忠实性",
        "tech": ["生成后断言级核验（对照弹药逐条）", "极性/逻辑词约束进生成 prompt 硬规则",
                 "冲突断言 badcase 回流 few-shot"]},
    "gen_unsourced": {
        "module": "答案生成", "stage": "生成",
        "name": "无据可依断言（编造）",
        "detect": "该轮(cs_reply_num)一致性质检「存在无据可依」；card.coverage≠full 时归知识检索。"
                  "evidence 尾注带处置去向（已重写通过复检 / 未过则兜底）",
        "fix": "「没有引用就不能断言」约束执行",
        "tech": ["生成后无据断言检测器", "弹药不足时强制缓冲话术",
                 "检出后按支持度 keep/delete 重写，重写版再过双质检"]},
    "gen_hallucinated": {
        "module": "质量校验", "stage": "生成",
        "name": "幻觉检出仍放行",
        "detect": "meta.hallucination.label=hallucinated（出问题轮），quality_ok=false 但回复照常返回；"
                  "已跑断言级修复的轮，检测条件落在 meta.repair.mode/ok 上（重写通过复检则不报）",
        "fix": "幻觉闸门缺失/放行策略过松",
        "tech": ["hallucinated → 断言级 keep/delete 重写 + 复检，未过则降级兜底",
                 "幻觉与相关性双闸的取舍策略评审"]},
    "gen_quality_reject": {
        "module": "答案生成", "stage": "生成",
        "name": "答案类回复未过质量闸（非幻觉因素）",
        "detect": "route=smart_direct/kc_rag_cache 且 talker.quality_ok=false 且 hallucination.label≠hallucinated（出问题轮）——空答案/兜底话术占轮或闸门其他未检因素",
        "fix": "quality_ok=false 的处置链路（重生成/降级话术质量）",
        "tech": ["quality_ok=false 时触发一次带证据重生成而非直接放行",
                 "兜底固定话术带上轮结论摘要避免断片",
                 "闸门失败原因枚举埋点（空答案/不相关/幻觉）分离统计"]},
    "relevance_miss": {
        "module": "质量校验", "stage": "生成",
        "name": "答非所问检出仍放行",
        "detect": "meta.relevance.label=non_sequitur 或 is_relevant=false（出问题轮）",
        "fix": "相关性质检未拦截",
        "tech": ["non_sequitur → 重生成一次", "直吐候选同样过相关性闸"]},
    "gen_off_topic": {
        "module": "答案生成", "stage": "生成",
        "name": "回复含离题断言",
        "detect": "自产断言核验（meta.claim_support，trigger=relevance）把该轮断言判成 "
                  "off_topic（离题路径，与出处路径共用拆分）；"
                  "evidence 带处置去向（已重写通过复检 / 未过则兜底）",
        "fix": "离题时按相关性三档 keep/delete 重写（删 off_topic）",
        "tech": ["答非所问触发断言级拆分（复用 claim_split）",
                 "逐条判 direct/support/off_topic，删离题那档后重写",
                 "重写版过双质检才展示，未过降级兜底"]},
    "repair_prepend": {
        "module": "补答直吐", "stage": "决策+生成",
        "name": "补答/纠正前置拼接（拼接体回复）",
        "detect": "meta.repair_direct=true（出问题轮）——幻觉纠正+未答补答+本轮回复 拼成一条",
        "fix": "直吐闸门与拼接一致性",
        "tech": ["拼接后整体过幻觉/相关性闸，段间矛盾即丢弃",
                 "absorbed 判定收紧（用户已在问相关话题时融入而非前置）",
                 "补答候选与新一轮回答的冲突消解（同题以新答为准）"]},
    "repair_stall": {
        "module": "补答直吐", "stage": "决策+生成",
        "name": "拖延话术占满整轮",
        "detect": "回复命中拖延话术（確認しております/少々お待ちください 等）且该轮被判问题轮",
        "fix": "直吐候选质量门槛",
        "tech": ["非结论性话术不直吐", "拖延轮并入下一轮回答"]},
    "cache_no_context": {
        "module": "语义缓存", "stage": "决策",
        "name": "缓存路径不注入 facts/判分卡",
        "detect": "route 以 kc_rag_cache 开头 且 ctx facts 非空 且 prompt 无確認済み事実段",
        "fix": "缓存分支的上下文注入",
        "tech": ["branch_raw 判分卡传 facts_task（而非 None）",
                 "branch_gen（生成缓存直回）至少带 facts 过相关性检查",
                 "含个人属性 query 禁用 raw 直回/降级相似度阈值"]},
}

PATTERN_NAMES = {k: v["name"] for k, v in PATTERN_CATALOG.items()}

# 拖延话术（repair_stall 的确定性判定素材，源自真实 badcase）
_STALL_RE = re.compile(r"確認しております|少々お待ちください|しばらくお待ち|改めて確認")


def _facts_keys(facts: Any) -> set:
    """facts 列表 → 键集合（空值键也计入，消失才算回退）。"""
    if not isinstance(facts, list):
        return set()
    return {str(f.get("key") or "").strip() for f in facts
            if isinstance(f, dict) and f.get("key")}

def scan_case_signals(case: dict) -> List[dict]:
    """规则引擎：case → 逐轮确定性「模块异常信号」列表。

    信号结构：{turn, pattern, module, stage, evidence}；evidence 为可直接复核的
    field=value 串。多数规则只在「出问题轮次」（标注 problematic_turns ∪
    一致性质检 cs_reply_num，含各自前一轮）上触发以控噪声；结构性强的
    （guard 转人工 / CDBR 补检耗尽 / 路由与判分卡矛盾 / facts 回退）全轮触发。
    """
    turns = sorted((t for t in case.get("turns") or [] if t.get("turn") is not None),
                   key=lambda t: t["turn"])
    if not turns:
        return []
    focus = {p["turn"] for p in case.get("problems") or [] if p.get("turn") is not None}
    cd = case.get("consistency_debug") or {}
    conflict_turns: Dict[int, List[dict]] = {}
    unsourced_turns: Dict[int, List[dict]] = {}
    offtopic_turns: Dict[int, List[dict]] = {}
    for c in _conflict_claims(cd):
        n = c.get("cs_reply_num")
        if n is None:
            continue
        st = str(c.get("status") or "")
        if "冲突" in st:
            conflict_turns.setdefault(n, []).append(c)
        elif "无据" in st:
            unsourced_turns.setdefault(n, []).append(c)
    # 自产断言核验（talker.meta.claim_support）：外部 consistency_debug 缺席时，
    # 我们自己的跑批产出的 claim 级数据走同一条分流。必须在 focus 定稿前扫，
    # 否则下面 `if in_focus:` 的门控会把问题轮信号整体吞掉。
    # talker 侧按**触发原因**分两路判分，标签落同一个 `status` 字段：
    # 幻觉触发的出处路径（unsupport → unsourced_turns）与离题触发的相关性路径
    # （off_topic → offtopic_turns）。二值表达不了"与依据相矛盾"，
    # 故本通路不产 conflict。
    # 两路同坏时一条断言带两份结论：出处落 `status`、相关性落 `rel`
    # （见 quality.partition_claims_union）。两个值域不重叠，一条断言可以同时进两个桶。
    for t in turns:
        dbg_t = t.get("debug")
        if not isinstance(dbg_t, dict):
            continue
        cs = ((dbg_t.get("talker") or {}).get("meta") or {}).get("claim_support") or {}
        for c in cs.get("claims") or []:
            n = c.get("cs_reply_num")
            if n is None:
                continue
            for st in (str(c.get("status") or ""), str(c.get("rel") or "")):
                if st == "unsupport":
                    unsourced_turns.setdefault(n, []).append(
                        {**c, "source": "claim_support", "verdict": st})
                elif st in ("off_topic", "redundant"):
                    # `redundant` 档已于 2026-10-10 删除（见 quality.CLAIM_OFF_TOPIC 处注释）；
                    # 留着只为读得懂旧 run 的历史 trace，新判分不会再产出该值。
                    offtopic_turns.setdefault(n, []).append(
                        {**c, "source": "claim_support", "verdict": st})
    focus |= set(conflict_turns) | set(unsourced_turns) | set(offtopic_turns)
    focus |= {n - 1 for n in focus if n > 1}

    sigs: List[dict] = []

    def emit(turn: int, pattern: str, evidence: str) -> None:
        info = PATTERN_CATALOG.get(pattern) or {}
        sigs.append({"turn": turn, "pattern": pattern,
                     "module": info.get("module", ""),
                     "stage": info.get("stage", ""),
                     "evidence": evidence[:300]})

    prev_keys: Optional[set] = None
    for t in turns:
        n = t["turn"]
        dbg = t.get("debug") or {}
        if not isinstance(dbg, dict):
            continue
        tk = dbg.get("talker") or {}
        meta = tk.get("meta") or {}
        guard = dbg.get("guard") or {}
        ctx = dbg.get("ctx") or {}
        persistent = ctx.get("persistent") or {}
        card = meta.get("card") or {}
        route = tk.get("route") or ""
        in_focus = n in focus

        # ── 结构性强信号（全轮触发）──
        if guard.get("action") == "transfer_human" or tk.get("blocked"):
            pl = guard.get("payload") or {}
            sub = ("安全分类误判" if pl.get("is_safe") is False else
                   "银行意图分类误判" if pl.get("is_banking_intent") is False else "综合判据")
            emit(n, "guard_misroute",
                 f"guard.action={guard.get('action')} guard.reason={guard.get('reason')} "
                 f"payload.is_safe={pl.get('is_safe')} is_banking_intent={pl.get('is_banking_intent')}"
                 f"（{sub}） talker.blocked={tk.get('blocked')}")
        cdbr = meta.get("cdbr") or {}
        if cdbr.get("stop") in ("rounds_exhausted", "no_clue"):
            emit(n, "retrieval_exhausted",
                 f"cdbr.stop={cdbr.get('stop')} card.coverage={card.get('coverage')} "
                 f"cdbr.rounds={cdbr.get('rounds')}")
        if route == "smart_direct" and card.get("is_complete") is False:
            dec = meta.get("decision") or {}
            if dec.get("can_direct_answer") is True:
                emit(n, "decision_overconfident",
                     f"decision.can_direct_answer=true basis={dec.get('basis')} "
                     f"card.is_complete=false coverage={card.get('coverage')}"
                     f"（直答判定放行，缺项没问就答）")
            else:
                emit(n, "route_direct_but_incomplete",
                     f"route=smart_direct card.is_complete=false coverage={card.get('coverage')}")
        if (route in ("talker_ask_prereq", "smart_clarify", "talker_clarify_intent")
                and card.get("is_complete") is True):
            emit(n, "route_clarify_but_complete", "route=%s card.is_complete=true" % route)
        keys = _facts_keys(persistent.get("facts"))
        if prev_keys is not None and (prev_keys - keys):
            emit(n, "facts_lost",
                 f"facts 键 {sorted(prev_keys - keys)} 在 turn{n} 消失"
                 f"（turn{n-1}={sorted(prev_keys)} → turn{n}={sorted(keys)}）")
        if (ctx.get("ask_count") or 0) >= 3:
            emit(n, "ask_overbudget", f"ask_count={ctx.get('ask_count')}")

        # ── 问题轮信号 ──
        if in_focus:
            if meta.get("docs") == 0:
                emit(n, "retrieval_empty", "meta.docs=0")
            if card and card.get("relevance") in ("low", "off"):
                emit(n, "card_relevance_low",
                     f"card.relevance={card.get('relevance')} coverage={card.get('coverage')} "
                     f"use_docs={card.get('use_docs')} meta.docs={meta.get('docs')} "
                     f"card.reason={_short(card.get('reason') or '', 80)}")
            if card and card.get("is_complete") is True and n in conflict_turns:
                emit(n, "card_complete_conflict",
                     f"card.is_complete=true 但 turn{n} 质检「存在冲突」×{len(conflict_turns[n])}")
            if card.get("use_facts") is False and keys:
                emit(n, "facts_ignored",
                     f"card.use_facts=false 但 ctx.facts 非空（{sorted(keys)[:5]}）")
            if n in conflict_turns:
                c0 = conflict_turns[n][0]
                src_note = " [生产自检]" if c0.get("source") == "claim_support" else ""
                emit(n, "gen_conflict",
                     f"turn{n} 断言[{_short(c0.get('text'), 60)}] 质检=存在冲突 "
                     f"核验:{_short(c0.get('reason'), 80)}{src_note}")
            if n in unsourced_turns:
                mod_note = ("" if card.get("coverage") == "full"
                            else "（card.coverage=%s → 亦可归知识检索）" % card.get("coverage"))
                src_note = (" [生产自检]"
                            if unsourced_turns[n][0].get("source") == "claim_support" else "")
                # 自产通路才有 repair：报"本轮生成过无据断言"的同时带上它被怎么处置了，
                # 免得读者把"报出来的病"当成"没处理"。
                rep_note = ""
                if src_note:
                    rp = meta.get("repair") or {}
                    rep_note = _repair_note(rp)
                emit(n, "gen_unsourced",
                     f"turn{n} 质检=存在无据可依{mod_note}{src_note}{rep_note}")
            hall = meta.get("hallucination") or {}
            rep = meta.get("repair") or {}
            if rep.get("mode") == "fallback":
                # 修复链路走了但复检没过 → 兜底话术。顶层幻觉结论仍是首轮原判，
                # 不能当成"检出仍放行"（放行的是原话术，这里是兜底），故单列一支。
                # `gate=unchanged` 是另一支：重写没产出就兜底了，没有"复检"可言。
                how = (f"全删空且重写无产出（{rep.get('unchanged_reason')}）"
                       if rep.get("gate") == "unchanged"
                       else f"断言级重写→复检未过({rep.get('gate')})")
                # 兜底轮的顶层结论仍是首轮原判，理由优先从 before 原件取
                before_hall = (rep.get("before") or {}).get("hallucination") or {}
                note = _judge_reason_note(before_hall) or _judge_reason_note(hall)
                emit(n, "gen_hallucinated",
                     f"turn{n} 检出幻觉→{how}→兜底话术 "
                     f"n_deleted={rep.get('n_deleted')} "
                     f"原判={before_hall.get('label')}{note}")
            elif hall.get("label") == "hallucinated" or hall.get("is_faithful") is False:
                # 重写通过复检的轮**不进这里**：顶层结论已被复检结论覆盖（faithful），
                # 信号如实变成"本轮最终回复是好的"，原件存底在 meta.repair.before。
                emit(n, "gen_hallucinated",
                     f"hallucination.label={hall.get('label')} quality_ok={tk.get('quality_ok')}"
                     f"（检出仍放行）{_judge_reason_note(hall)}")
            elif (route == "smart_direct" or route.startswith("kc_rag_cache")) \
                    and tk.get("quality_ok") is False:
                rel2 = meta.get("relevance") or {}
                emit(n, "gen_quality_reject",
                     f"route={route} quality_ok=false hallucination.label={hall.get('label')} "
                     f"relevance.label={rel2.get('label')}"
                     f"（非幻觉因素：空答案/兜底话术或未检因素）"
                     f"{_judge_reason_note(hall)}{_judge_reason_note(rel2)}")
            rel = meta.get("relevance") or {}
            if rel.get("label") == "non_sequitur" or meta.get("is_relevant") is False:
                emit(n, "relevance_miss",
                     f"relevance.label={rel.get('label')} "
                     f"is_relevant={meta.get('is_relevant')}{_judge_reason_note(rel)}")
            if n in offtopic_turns:
                # 自产离题通路才进得来：逐条判分把回复标出 off_topic 断言。
                # 带上处置去向（已重写通过复检 / 未过则兜底），免得读者把"报出来的病"
                # 当成"没处理"。
                c0 = offtopic_turns[n][0]
                rp = meta.get("repair") or {}
                rep_note = _repair_note(rp)
                emit(n, "gen_off_topic",
                     f"turn{n} 断言[{_short(c0.get('text'), 60)}] "
                     f"判={c0.get('verdict') or c0.get('status')}"
                     f"×{len(offtopic_turns[n])} [生产自检]{rep_note}")
            if meta.get("repair_direct"):
                multi = "\n\n" in (t.get("agent") or "")
                emit(n, "repair_prepend",
                     f"repair_direct=true（前置拼接{'，多段拼接体' if multi else ''}）")
            agent = t.get("agent") or ""
            if _STALL_RE.search(agent):
                emit(n, "repair_stall",
                     f"回复命中拖延话术：{_short(agent, 60)}")
            if route.startswith("kc_rag_cache") and keys:
                prompt = meta.get("prompt") or ""
                if "確認済み事実" not in prompt:
                    emit(n, "cache_no_context",
                         f"route={route} ctx.facts={sorted(keys)[:4]} 但生成 prompt 无 facts 段")

        prev_keys = keys
    return sigs


def _check_text_citations(text: str, pairs: set) -> Tuple[int, int]:
    """文本中可回验字段的引用数与命中数（与 verify_analyses 同口径，逐例版）。"""
    n = hit = 0
    for k, v in _KV_TOKEN_RE.findall(text or ""):
        k = k.lower().rstrip(":")
        if k not in _VERIFIABLE_KEYS:
            continue
        n += 1
        if f"{k}={_norm_value(v)}" in pairs:
            hit += 1
    return n, hit


def cross_validate(case: dict, signals: List[dict], rec: dict) -> dict:
    """双源共识：规则信号 × LLM 定位 → 定位来源/一致模块/综合置信度 + 逐例证据核验。

    - 模块交集非空 → 双源一致（高/中，按 LLM 引用核验率定档）
    - 双方非空但无交集 → 双源冲突（低，进人工复核清单）
    - 仅一方 → 单源（中/低）
    - 均空 → 无定位（低）
    LLM 对机器信号的驳回（signal_review）附在结果里：被驳回的规则信号从共识
    候选中剔除，但保留原证据供人工复核。
    """
    # 规则侧模块集（问题轮上的信号）
    rule_modules = {s["module"] for s in signals if s.get("module")}
    rule_patterns = {s["pattern"] for s in signals}

    # LLM 侧模块集（主定位 + 逐轮归因）
    llm_modules: set = set()
    if rec:
        for m in str(rec.get("module") or "").split("+"):
            m = m.strip()
            if m and m != "未定位":
                llm_modules.add(m)
        for ta in rec.get("turn_attributions") or []:
            for m in str(ta.get("module") or "").split("+"):
                m = m.strip()
                if m and m != "未定位":
                    llm_modules.add(m)
    llm_patterns = {ta.get("pattern") for ta in (rec.get("turn_attributions") or [])
                    if ta.get("pattern")}

    # LLM 驳回的规则信号
    refuted = {r.get("pattern") for r in (rec.get("signal_review") or [])
               if str(r.get("verdict") or "").startswith("驳")}
    rule_modules_eff = {s["module"] for s in signals
                        if s.get("module") and s["pattern"] not in refuted}

    inter = rule_modules_eff & llm_modules if (rule_modules_eff and llm_modules) else set()

    # 逐例证据核验：LLM 引用的 key=value vs 该通出问题轮真实 debug
    focus = {p["turn"] for p in case.get("problems") or [] if p.get("turn") is not None}
    cd = case.get("consistency_debug") or {}
    focus |= {c.get("cs_reply_num") for c in _conflict_claims(cd)
              if c.get("cs_reply_num") is not None}
    focus |= {n - 1 for n in focus if n > 1}
    pairs: set = set()
    for t in case.get("turns") or []:
        if not focus or t.get("turn") in focus:
            pairs |= _debug_kv_pairs(t.get("debug") or {})
    for c in _conflict_claims(cd):
        n = c.get("cs_reply_num")
        if n is not None:
            pairs.add(f"cs_reply_num={_norm_value(str(n))}")
    ev_text = f"{rec.get('stage_evidence') or ''} {rec.get('root_cause') or ''}"
    cited, verified = _check_text_citations(ev_text, pairs)
    cite_rate = (verified / cited) if cited else None

    if rule_modules_eff and llm_modules:
        if inter:
            source, agree = "双源一致", True
        else:
            source, agree = "双源冲突", False
    elif rule_modules_eff or llm_modules:
        source, agree = ("仅规则" if rule_modules_eff else "仅LLM"), False
    else:
        source, agree = "无定位", False

    cite_ok = cite_rate is None or cite_rate >= 0.5
    if source == "双源一致":
        confidence = "高" if cite_ok else "中"
    elif source == "双源冲突":
        confidence = "低"
    elif source == "仅规则":
        confidence = "中"
    elif source == "仅LLM":
        confidence = "中" if (cite_ok and cited) else "低"
    else:
        confidence = "低"

    consensus_modules = sorted(inter) or sorted(llm_modules) or sorted(rule_modules_eff)
    return {
        "source": source,
        "agree": agree,
        "confidence": confidence,
        "consensus_modules": consensus_modules,
        "rule_modules": sorted(rule_modules_eff) or sorted(rule_modules),
        "llm_modules": sorted(llm_modules),
        "rule_patterns": sorted(rule_patterns),
        "llm_patterns": sorted(llm_patterns),
        "refuted_patterns": sorted(refuted),
        "citation": {"cited": cited, "verified": verified, "rate": cite_rate},
        "needs_review": source in ("双源冲突", "无定位")
                        or (source == "仅LLM" and confidence == "低"),
    }


def aggregate_module_patterns(heavy: List[dict], signals_by_seed: Dict[str, List[dict]],
                              analyses: List[dict], cross_by_seed: Dict[str, dict]) -> List[dict]:
    """聚合：模块 × 问题模式 → 通数/轮次/双源一致占比/核验率/典型 seed。

    行按 (module, pattern) 主键聚合——pattern 来自确定性的规则枚举或 LLM 从
    枚举中选择的值，聚合零歧义。
    """
    ana_by_seed = {str(a.get("seed_index")): a for a in analyses}
    rows: Dict[Tuple[str, str], dict] = {}
    for c in heavy:
        sid = str(c.get("seed_index"))
        sigs = signals_by_seed.get(sid) or []
        ana = ana_by_seed.get(sid) or {}
        cross = cross_by_seed.get(sid) or {}
        # 规则信号行
        for s in sigs:
            key = (s["module"], s["pattern"])
            r = rows.setdefault(key, {"module": s["module"], "pattern": s["pattern"],
                                      "source": "规则+LLM" if cross.get("agree") else "规则",
                                      "eps": set(), "turns": set(), "seeds": [],
                                      "confident": set()})
            r["eps"].add(sid)
            r["turns"].add((sid, s["turn"]))
            if len(r["seeds"]) < 3:
                r["seeds"].append(f"seed{sid}#t{s['turn']}")
            if cross.get("confidence") == "高":
                r["confident"].add(sid)
        # LLM 逐轮归因中、规则未覆盖的 pattern（仅 LLM 源；pattern 按 | 拆分去组合）
        rule_pats = {s["pattern"] for s in sigs}
        for ta in ana.get("turn_attributions") or []:
            for pat in str(ta.get("pattern") or "").split("|"):
                pat = pat.strip()
                if not pat or pat in rule_pats:
                    continue
                key = (ta.get("module") or "未定位", pat)
                r = rows.setdefault(key, {"module": key[0], "pattern": pat,
                                          "source": "仅LLM", "eps": set(), "turns": set(),
                                          "seeds": [], "confident": set()})
                r["eps"].add(sid)
                r["turns"].add((sid, ta.get("turn")))
                if len(r["seeds"]) < 3:
                    r["seeds"].append(f"seed{sid}#t{ta.get('turn')}")
                if cross.get("confidence") == "高":
                    r["confident"].add(sid)
    out = []
    for r in rows.values():
        n_eps = len(r["eps"])
        out.append({"module": r["module"], "pattern": r["pattern"],
                    "name": PATTERN_CATALOG.get(r["pattern"], {}).get("name", r["pattern"]),
                    "source": r["source"], "n_eps": n_eps, "n_turns": len(r["turns"]),
                    "confident_share": len(r["confident"]) / n_eps if n_eps else 0.0,
                    "seeds": r["seeds"]})
    return sorted(out, key=lambda x: (-x["n_eps"], -x["n_turns"]))


def make_module_localization_md(agg_rows: List[dict], cross_summary: dict,
                                signals_summary: dict) -> str:
    """确定性模块定位报告（纯 Python 拼装，不经 LLM——可信度锚点）。

    cross_summary: {total, by_source: {...}, agree_rate, avg_cite_rate,
                    needs_review: [...], refuted: [...]}
    signals_summary: {n_cases_with_signals, n_signals, pattern_dist: {...}}
    """
    lines: List[str] = []
    lines.append("# 模块级问题定位报告（规则引擎 × LLM 双源共识，确定性聚合）")
    lines.append("")
    lines.append("> 本报告的模块×问题模式矩阵、可信度指标、复核清单均由 Python 从逐轮 debug 字段")
    lines.append("> 确定性计算生成，不经 LLM（LLM 仅参与单 case 根因解读，且其定位经双源交叉")
    lines.append("> 与引用核验后才计入）。pattern 判定法与优化技术点见文末目录。")
    lines.append("")
    lines.append("## 一、定位可信度总览")
    lines.append("")
    total = cross_summary.get("total") or 0
    by_source = cross_summary.get("by_source") or {}
    lines.append(f"- 分析 badcase {total} 通，双源一致率 "
                 f"**{cross_summary.get('agree_rate', 0):.0%}**"
                 f"（规则引擎与 LLM 模块定位有交集的占比）")
    src_txt = "、".join(f"{k} {v} 通" for k, v in sorted(by_source.items())) or "（无）"
    lines.append(f"- 定位来源分布：{src_txt}")
    avg_cite = cross_summary.get("avg_cite_rate")
    if avg_cite is not None:
        lines.append(f"- LLM 定位证据逐例核验率（引用 key=value 命中真实 debug）："
                     f"**{avg_cite:.0%}**（逐例核验，非批次口径；<50% 的 case 置信度降档）")
    ss = signals_summary or {}
    lines.append(f"- 规则引擎：{ss.get('n_cases_with_signals', 0)}/{total} 通命中确定性异常信号，"
                 f"共 {ss.get('n_signals', 0)} 条（每条自带 field=value 证据链，可逐条复核）")
    lines.append("")
    lines.append("## 二、模块 × 问题模式矩阵")
    lines.append("")
    lines.append("| 模块 | 问题模式（pattern） | 通数 | 轮次 | 定位来源 | 高置信占比 | 典型位置 |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in agg_rows:
        lines.append(f"| {r['module']} | {r['name']}（{r['pattern']}） | {r['n_eps']} "
                     f"| {r['n_turns']} | {r['source']} | {r['confident_share']:.0%} "
                     f"| {'、'.join(r['seeds'])} |")
    if not agg_rows:
        lines.append("| （无信号） | | | | | | |")
    lines.append("")
    lines.append("## 三、高频问题模式详情（判定法与优化技术点）")
    lines.append("")
    top = [r for r in agg_rows if r["pattern"] in PATTERN_CATALOG][:10]
    for r in top:
        info = PATTERN_CATALOG[r["pattern"]]
        lines.append(f"### {info['name']}（{r['pattern']}）—— {info['module']} / "
                     f"{info['stage']}环节，{r['n_eps']} 通 {r['n_turns']} 轮")
        lines.append("")
        lines.append(f"- **确定性判定**：{info['detect']}")
        lines.append(f"- **优化方向**：{info['fix']}")
        lines.append("- **技术点**：" + "；".join(info["tech"]))
        lines.append("")
    lines.append("## 四、双源冲突人工复核清单")
    lines.append("")
    nr = cross_summary.get("needs_review") or []
    if not nr:
        lines.append("（无——本轮规则引擎与 LLM 定位无冲突 case）")
    else:
        lines.append("| seed | 规则引擎定位（证据） | LLM 定位 | 置信 |")
        lines.append("|---|---|---|---|")
        for it in nr[:30]:
            lines.append(f"| seed{it.get('seed_index')} | {it.get('rule')} | "
                         f"{it.get('llm')} | {it.get('confidence')} |")
        if len(nr) > 30:
            lines.append(f"（其余 {len(nr) - 30} 条略——完整清单见 badcase_analysis.csv"
                         f"「定位来源=双源冲突」行）")
    refuted = cross_summary.get("refuted") or []
    if refuted:
        lines.append("")
        lines.append("### LLM 驳回的规则信号（驳回理由已落分析表，建议抽样复核）")
        lines.append("")
        for it in refuted[:15]:
            lines.append(f"- seed{it.get('seed_index')}：驳回 `{it.get('pattern')}`"
                         f"（{it.get('reason')}）")
    lines.append("")
    return "\n".join(lines)


_TRANSLATE_SYSTEM = "你是日中翻译，专注银行客服对话，译文准确、术语规范、格式与原文严格一致。"


def _turns_covered(out: str, want: set) -> bool:
    """文本是否覆盖了全部轮次（按行首 [n] 标记检查，容忍加粗符号）。"""
    if not want:
        return True
    got = {int(m) for m in re.findall(r"^\**\[(\d+)\]", out or "", flags=re.M)}
    return want <= got


def _parse_transcript(text: str) -> Dict[int, dict]:
    """`[n] 客户: …` / `坐席: …` 格式文本 → {turn: {"customer","agent"}}。

    宽容处理：行首加粗符号、中英文冒号、`客户（中文）` 类 speaker 变体、多行续行。
    """
    out: Dict[int, dict] = {}
    cur, field = None, None
    for raw in (text or "").splitlines():
        line = raw.strip()
        m = re.match(r"^\**\[(\d+)\]\s*(.*)$", line)
        if m:
            cur, field = int(m.group(1)), "customer"
            body = re.sub(r"^客户[^:：]{0,8}[:：]\s*", "", m.group(2))
            out[cur] = {"customer": body.strip().rstrip("*").strip(), "agent": ""}
            continue
        m2 = re.match(r"^\**坐席[^:：]{0,8}[:：]\s*(.*)$", line)
        if m2 and cur is not None:
            field = "agent"
            out[cur]["agent"] = m2.group(1).strip().rstrip("*").strip()
            continue
        if cur is not None and line:
            out[cur][field] = (out[cur][field] + " " + line).strip()
    return out


# 整通翻译输出可能很长（15 轮长句），统一给足输出预算：翻译 prompt 小（~3K token），
# 16K 输出仍在 32K 上下文内；也避免 --llm-max-tokens 过大时 prompt+max_tokens 超上下文
_TRANSLATE_MAX_TOKENS = 16384

# 整通翻译两次未通过（模型偶发漏轮/自行重编号）时的分块兜底大小（轮）
_TRANSLATE_CHUNK = 8


async def _translate_once(llm, case: dict, turns: List[dict]) -> str:
    """一段对话（整通或分块）→ 中文翻译；缺轮次重试一次，仍失败返回空串。"""
    want = {t.get("turn") for t in turns if t.get("turn") is not None}
    src = "\n".join(f"[{t.get('turn')}] 客户: {t.get('customer') or ''}\n坐席: {t.get('agent') or ''}"
                    for t in turns)
    prompt = (f"# 任务：把下方整通银行客服对话翻译为中文\n\n{src}\n\n"
              "## 翻译要求\n"
              "- 输出格式与输入完全一致：每轮 `[n] 客户: 译文` 一行，紧跟 `坐席: 译文` 一行；\n"
              "- **轮次编号 [n] 照抄输入，不得合并、跳过或重新编号**；\n"
              "- 只输出翻译结果，不要任何解释、标题或代码块；\n"
              "- 数字、金额、机构名、制度名（如在留卡/健康保险证/个人编号卡）保持准确；\n"
              "- 一轮都不能少。")
    for attempt in (1, 2):
        try:
            out = (await llm.chat(prompt, system_instruction=_TRANSLATE_SYSTEM,
                                  task_tag=f"翻译 seed{case.get('seed_index')}") or "").strip()
        except Exception as e:  # noqa: BLE001 - 翻译失败不拖垮分析
            print(f"[翻译] seed{case.get('seed_index')} LLM 调用失败（{e}）", flush=True)
            continue
        if out.startswith("```"):
            out = re.sub(r"^```[a-z]*\n?|\n?```\s*$", "", out).strip()
        if _turns_covered(out, want):
            return out
        print(f"[翻译] seed{case.get('seed_index')} 输出缺轮次"
              f"{'，重试一次' if attempt == 1 else '，本段放弃'}…", flush=True)
    return ""


async def _translate_conversation(llm, case: dict) -> str:
    """整通会话 → 中文翻译文本（保持 `[n] 客户/坐席` 行结构）。

    先整通翻译（缺轮次重试一次）；仍未通过（模型偶发漏轮/自行重编号）则分块兜底
    （_TRANSLATE_CHUNK 轮一块，块内编号照抄，拼接后缺失轮次由报告标注「未翻译」）。
    """
    turns = sorted(case.get("turns") or [], key=lambda t: t.get("turn") or 0)
    if not turns:
        return ""
    impl = getattr(llm, "_impl", None)
    old = getattr(impl, "max_tokens", None)
    if old is not None:
        impl.max_tokens = _TRANSLATE_MAX_TOKENS
    try:
        out = await _translate_once(llm, case, turns)
        if out:
            return out
        print(f"[翻译] seed{case.get('seed_index')} 整通翻译未通过，分块兜底…", flush=True)
        parts = []
        for i in range(0, len(turns), _TRANSLATE_CHUNK):
            chunk = turns[i:i + _TRANSLATE_CHUNK]
            cout = await _translate_once(llm, case, chunk)
            if cout:
                parts.append(cout)
                continue
            # 块内仍有漏轮（模型偶发合并相似轮次）→ 逐轮兜底（单轮调用必然可对齐）
            for t in chunk:
                tout = await _translate_once(llm, case, [t])
                if tout:
                    parts.append(tout)
                else:
                    print(f"[翻译] seed{case.get('seed_index')} turn{t.get('turn')}"
                          f" 逐轮兜底仍失败，该轮将标注未翻译", flush=True)
        return "\n".join(parts)
    finally:
        if old is not None:
            impl.max_tokens = old


async def analyze_badcases(cases: List[dict], llm, concurrency: int = 4) -> List[dict]:
    """step 2：并发分析全部 badcase → analysis 记录列表（与 cases 同序，含整通对话中文翻译）。

    每通先跑规则引擎（scan_case_signals）产出确定性「机器预定位信号」，随 prompt
    一并送 LLM 做对抗复核（signal_review）——双源共识在 run_pipeline 的
    cross_validate 汇总（含复用记录）。
    """
    sem = asyncio.Semaphore(max(1, concurrency))

    async def one(case: dict) -> dict:
        async with sem:
            tag = f"seed{case.get('seed_index')}"
            signals = scan_case_signals(case)
            try:
                obj = await _chat_json(llm, ANALYSIS_SYSTEM,
                                       build_badcase_prompt(case, signals), f"分析 {tag}")
                rec = _clean_analysis(obj, case)
            except Exception as e:  # noqa: BLE001 - 单 case LLM 失败不拖垮整体
                print(f"  [分析] {tag} LLM 调用失败: {e}", flush=True)
                rec = _clean_analysis(None, case)
            rec["conversation_cn"] = await _translate_conversation(llm, case)
            print(f"  [分析] {tag} score={case.get('score')} → {rec['stage']}"
                  f"{' ⚠️解析失败' if not rec['parse_ok'] else ''}"
                  f"{' ⚠️翻译失败' if not rec['conversation_cn'] else ''}", flush=True)
            return rec

    return list(await asyncio.gather(*[one(c) for c in cases]))


# 追加在原标注表尾部的固定分析列（顺序即列序）；分析级别区分 重（逐例分析）/轻（只计分布）
# 「定位轮次/规则信号/定位来源/综合置信度/证据核验/优化技术点」为双源共识定位新增列：
# 规则引擎（确定性）× LLM 交叉——定位来源=双源一致/仅规则/仅LLM/双源冲突/无，
# 综合置信度由 双源一致性 × 逐例引用核验率 机器裁定。
ANALYSIS_COLS = ["环节定位", "问题模块", "定位置信度", "环节定位证据", "根因分析",
                 "问题概括", "失分维度", "改进方向", "对话中文翻译", "LLM解析", "分析级别",
                 "定位轮次", "规则信号", "定位来源", "综合置信度", "证据核验", "优化技术点"]

# 复用校验只需核心 8 列（旧版 CSV 无新增列时仍可复用，双源列由本次运行重算补齐）
_REUSE_REQUIRED_COLS = ["环节定位", "定位置信度", "环节定位证据", "根因分析",
                        "问题概括", "失分维度", "改进方向", "LLM解析"]


def _attribution_cell(rec: dict) -> str:
    """LLM 逐轮归因 → 单元格文本（t4 答案生成·gen_conflict; t7 语义缓存·cache_no_context）。"""
    parts = []
    for ta in rec.get("turn_attributions") or []:
        parts.append(f"t{ta.get('turn')} {ta.get('module')}·{ta.get('pattern')}")
    return "; ".join(parts)


def _signals_cell(signals: List[dict]) -> str:
    """规则信号 → 单元格文本（t3 cache_no_context; t4 repair_prepend）。"""
    return "; ".join(f"t{s.get('turn')} {s.get('pattern')}" for s in signals or [])


def _tech_cell(rec: dict, signals: List[dict]) -> str:
    """该 case 命中的 pattern → 优化技术点（目录确定性映射，可多 pattern 去重拼接）。"""
    pats: List[str] = []
    for s in signals or []:
        if s.get("pattern") in PATTERN_CATALOG and s["pattern"] not in pats:
            pats.append(s["pattern"])
    for ta in rec.get("turn_attributions") or []:
        p = ta.get("pattern")
        if p in PATTERN_CATALOG and p not in pats:
            pats.append(p)
    outs = []
    for p in pats:
        info = PATTERN_CATALOG[p]
        outs.append(f"{info['name']}: {'；'.join(info['tech'])}")
    return "\n".join(outs)[:1500]


def _badcase_table_rows(batch_artifact: Path, cases: List[dict],
                        analyses: List[dict],
                        signals_by_seed: Optional[Dict[str, List[dict]]] = None,
                        cross_by_seed: Optional[Dict[str, dict]] = None):
    """原跑批 episodes 标注表的 badcase 行 + 追加分析列。

    以落盘的标注 csv/xlsx 为基础（原列名与列序原样保留），只筛 final_score<100
    的行，分析结果按固定列追加在行尾：
    - 重 badcase（<分级线）：LLM 分析结果 + LLM解析=成功/失败 + 分析级别=重
      + 双源共识列（定位轮次/规则信号/定位来源/综合置信度/证据核验/优化技术点）
    - 轻 badcase（≥分级线且<100）：分析列留空 + LLM解析=未分析 + 分析级别=轻
    """
    base_rows = _load_table_rows(Path(batch_artifact))
    ana_by_seq = {str(a.get("seed_index")): a for a in analyses}
    case_by_seq = {str(c.get("seq")): c for c in cases}
    signals_by_seed = signals_by_seed or {}
    cross_by_seed = cross_by_seed or {}
    rows = []
    for r in base_rows:
        if str(r.get("seq")) not in case_by_seq:
            continue
        c = case_by_seq[str(r.get("seq"))]
        level = c.get("level") or "重"
        if level == "轻":
            rows.append(list(r.values())
                        + [""] * (len(ANALYSIS_COLS) - 2) + ["未分析", "轻"])
            continue
        sid = str(c.get("seed_index"))
        a = ana_by_seq.get(sid) or {}
        sig = signals_by_seed.get(sid) or []
        cross = cross_by_seed.get(sid) or {}
        cite = cross.get("citation") or {}
        cite_txt = (f"{cite.get('verified')}/{cite.get('cited')}"
                    if cite.get("cited") else "")
        rows.append(list(r.values()) + [
            a.get("stage") or "",
            a.get("module") or "",
            a.get("stage_confidence") or "",
            a.get("stage_evidence") or "",
            a.get("root_cause") or "",
            a.get("defect_summary") or "",
            ", ".join(DIM_CN.get(d, d) for d in a.get("problem_dimensions") or []),
            a.get("fix_hint") or "",
            a.get("conversation_cn") or "",
            "成功" if a.get("parse_ok") else "失败",
            "重",
            _attribution_cell(a),
            _signals_cell(sig),
            cross.get("source") or "",
            cross.get("confidence") or "",
            cite_txt,
            _tech_cell(a, sig),
        ])
    header = (list(base_rows[0].keys()) + ANALYSIS_COLS) if base_rows else ANALYSIS_COLS
    return header, rows


def _write_badcase_csv(path: Path, batch_artifact: Path, cases: List[dict],
                       analyses: List[dict],
                       signals_by_seed: Optional[Dict[str, List[dict]]] = None,
                       cross_by_seed: Optional[Dict[str, dict]] = None) -> int:
    """badcase 分析表落盘（utf-8-sig，Excel 直开），返回写入行数。"""
    header, rows = _badcase_table_rows(batch_artifact, cases, analyses,
                                       signals_by_seed, cross_by_seed)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return len(rows)


# ══════════════════════════════════════════════════════════════════════
# step 2 落盘：分析复用（--reuse-analysis）与 证据回验
# ══════════════════════════════════════════════════════════════════════

def _load_prior_analysis(batch_artifact: Path) -> Dict[str, dict]:
    """复用跑批产物同目录的 badcase_analysis.csv（LLM解析=成功 的记录）。"""
    return _load_prior_analysis_csv(Path(batch_artifact).parent / "badcase_analysis.csv")


def _load_prior_analysis_csv(csv_path: Path) -> Dict[str, dict]:
    """复用指定 badcase_analysis.csv（LLM解析=成功 的记录）。

    返回 {seed_index_str: analysis 记录}；复用是否可用由调用方按 seed+score 校验
    （重跑分数变了则该条分析过期，须重新分析）。外部 pipeline --reuse-from
    用它复用既有 run 的分析（报告格式迭代重跑免重析 LLM）。
    """
    prior_path = Path(csv_path)
    if not prior_path.exists():
        return {}
    rows = _load_table_rows(prior_path)
    if not rows:
        return {}
    if not all(c in rows[0] for c in _REUSE_REQUIRED_COLS):
        return {}
    out: Dict[str, dict] = {}
    for r in rows:
        if r.get("LLM解析") != "成功":
            continue
        dims = [s.strip() for s in (r.get("失分维度") or "").split(",") if s.strip()]
        out[str(r.get("seed_index"))] = {
            "seed_index": _seed_index(r.get("seed_index")),
            "final_score": _to_float(r.get("final_score")),
            "problem_dimensions": dims,
            "stage": r.get("环节定位") or "未定位",
            "module": _norm_module(r.get("问题模块") or "") or "未定位",
            "stage_confidence": r.get("定位置信度") or "low",
            "stage_evidence": r.get("环节定位证据") or "",
            "root_cause": r.get("根因分析") or "",
            "defect_summary": r.get("问题概括") or "",
            "fix_hint": r.get("改进方向") or "",
            "conversation_cn": r.get("对话中文翻译") or "",
            "parse_ok": True, "reused": True,
        }
    return out


# LLM 证据文本里可回验的字段（key=value 引用）；值均为枚举/数字/布尔（ascii）
_VERIFIABLE_KEYS = {
    "guard.reason", "guard.action", "reason", "action", "route", "quality_ok",
    "blocked", "merge", "is_relevant", "ask_count", "meta.docs", "docs",
    "is_banking_intent", "is_complained", "is_finished", "is_safe",
    "cs_reply_num", "repair_direct", "hallucination.label", "is_faithful",
    "relevance.label", "cdbr.stop", "cdbr.rounds", "decision.can_direct_answer",
    "decision.route", "meta.pool", "pool", "semantic_cache",
    "claim_support.n_claims", "claim_support.parse_ok", "claim_support.trigger",
    "claim_support.mode",
    "claim_support.n_judged", "claim_support.split_ok",
    "claim_support.n_kept", "claim_support.n_deleted",
    "repair.ok", "repair.mode", "repair.gate", "repair.trigger",
    "repair.n_kept", "repair.n_deleted", "repair.unchanged_reason",
} | {f"card.{k}" for k in _CARD_KEYS} | (set(_CARD_KEYS) - {"confidence"})

# 证据文本中的 key=value 引用（值按 ascii 枚举/数字截取，避开中日文正文粘连）
_KV_TOKEN_RE = re.compile(r"([a-zA-Z_][a-zA-Z0-9_.]{1,40})\s*[=：:＝]\s*([A-Za-z0-9_.\-]+)")


def _norm_value(v: str) -> str:
    v = v.lower().strip("。；;，,. ")
    if v in ("true", "是"):
        return "true"
    if v in ("false", "否"):
        return "false"
    if v in ("none", "null", "无"):
        return "none"
    return v


def _debug_kv_pairs(debug: dict) -> set:
    """单轮 debug dict → 可回验 key=value 串集合（带前缀与裸键两种形态）。"""
    pairs: set = set()

    def add(key: str, v) -> None:
        if v is None:
            return
        if isinstance(v, (list, dict)):
            v = json.dumps(v, ensure_ascii=False)
        pairs.add(f"{key}={_norm_value(str(v))}")

    g = debug.get("guard") or {}
    gp = g.get("payload") or {}
    add("guard.reason", g.get("reason")); add("reason", g.get("reason"))
    add("guard.action", g.get("action")); add("action", g.get("action"))
    for k, v in gp.items():
        add(k, v)
    tk = debug.get("talker") or {}
    meta = tk.get("meta") or {}
    add("route", tk.get("route"))
    add("blocked", tk.get("blocked")); add("quality_ok", tk.get("quality_ok"))
    add("meta.docs", meta.get("docs")); add("docs", meta.get("docs"))
    add("merge", meta.get("merge")); add("is_relevant", meta.get("is_relevant"))
    add("repair_direct", meta.get("repair_direct"))
    add("meta.pool", meta.get("pool")); add("pool", meta.get("pool"))
    hall = meta.get("hallucination") or {}
    add("hallucination.label", hall.get("label")); add("is_faithful", hall.get("is_faithful"))
    rel = meta.get("relevance") or {}
    add("relevance.label", rel.get("label"))
    cs = meta.get("claim_support") or {}
    add("claim_support.n_claims", cs.get("n_claims"))
    add("claim_support.n_judged", cs.get("n_judged"))
    add("claim_support.parse_ok", cs.get("parse_ok"))
    add("claim_support.split_ok", cs.get("split_ok"))
    add("claim_support.trigger", cs.get("trigger"))
    add("claim_support.mode", cs.get("mode"))
    add("claim_support.n_kept", cs.get("n_kept"))
    add("claim_support.n_deleted", cs.get("n_deleted"))
    rp = meta.get("repair") or {}
    add("repair.ok", rp.get("ok")); add("repair.mode", rp.get("mode"))
    add("repair.gate", rp.get("gate")); add("repair.trigger", rp.get("trigger"))
    add("repair.n_kept", rp.get("n_kept")); add("repair.n_deleted", rp.get("n_deleted"))
    add("repair.unchanged_reason", rp.get("unchanged_reason"))
    cdbr = meta.get("cdbr") or {}
    add("cdbr.stop", cdbr.get("stop")); add("cdbr.rounds", cdbr.get("rounds"))
    dec = meta.get("decision") or {}
    add("decision.can_direct_answer", dec.get("can_direct_answer"))
    add("decision.route", dec.get("route"))
    if isinstance(meta.get("semantic_cache_knowledges"), list):
        add("semantic_cache", len(meta["semantic_cache_knowledges"]))
    card = meta.get("card") or {}
    for k, v in card.items():
        add(f"card.{k}", v)
        if k != "confidence":
            add(k, v)
    ctx = debug.get("ctx") or {}
    add("ask_count", ctx.get("ask_count"))
    return pairs


def verify_analyses(cases: List[dict], analyses: List[dict]) -> dict:
    """回验环节定位证据：LLM 引用的 key=value 字段值是否存在于该 case 真实 debug。

    只统计可回验字段（枚举/数字/布尔，见 _VERIFIABLE_KEYS）；返回汇总 +
    有引用未命中的 case 明细（供 meta 落盘与人工抽查）。
    """
    cited = verified = 0
    misses: List[dict] = []
    for case, a in zip(cases, analyses):
        focus = {p["turn"] for p in case.get("problems") or [] if p.get("turn") is not None}
        debugs = [t.get("debug") or {} for t in case.get("turns") or []
                  if not focus or t.get("turn") in focus]
        pairs: set = set()
        for d in debugs:
            pairs |= _debug_kv_pairs(d)
        # 一致性质检冲突断言的轮次也可回验（LLM 常引 cs_reply_num=N 定位问题轮）
        for c in _conflict_claims(case.get("consistency_debug") or {}):
            n = c.get("cs_reply_num")
            if n is not None:
                pairs.add(f"cs_reply_num={_norm_value(str(n))}")
        ev = f"{a.get('stage_evidence') or ''} {a.get('root_cause') or ''}"
        n = hit = 0
        for k, v in _KV_TOKEN_RE.findall(ev):
            k = k.lower().rstrip(":")
            if k not in _VERIFIABLE_KEYS:
                continue
            n += 1
            if f"{k}={_norm_value(v)}" in pairs:
                hit += 1
        cited += n
        verified += hit
        if n and hit < n:
            misses.append({"seed_index": a.get("seed_index"),
                           "cited": n, "verified": hit})
    return {"cited": cited, "verified": verified,
            "rate": verified / cited if cited else None, "misses": misses}


# ══════════════════════════════════════════════════════════════════════
# step 3：总结报告（Python 统计 + LLM 撰写）
# ══════════════════════════════════════════════════════════════════════

def select_typical_cases(cases: List[dict], analyses: List[dict],
                         limit: int = 6) -> List[dict]:
    """选典型 badcase：先保证每个环节至少一例（取该环节最低分），再按分数从低到高补足。"""
    if len(cases) <= limit:
        return sorted(cases, key=lambda c: c.get("score") or 0)
    stage_of = {a.get("seed_index"): a.get("stage") or "未定位" for a in analyses}
    pool = sorted(cases, key=lambda c: c.get("score") or 0)
    picked: List[dict] = []
    for stage in dict.fromkeys(stage_of.get(c.get("seed_index"), "未定位") for c in pool):
        for c in pool:
            if c not in picked and stage_of.get(c.get("seed_index")) == stage:
                picked.append(c)
                break
        if len(picked) >= limit:
            break
    for c in pool:
        if len(picked) >= limit:
            break
        if c not in picked:
            picked.append(c)
    return picked


def _dims_severity_md(case: dict) -> str:
    """失分维度一行文本：按严重程度倒排（分数最低=最严重在前）；满分不入列；-1 转未评估。"""
    dims = case.get("dims") or {}
    failed = sorted(((k, v) for k, v in dims.items()
                     if v is not None and 0 <= float(v) < 100),
                    key=lambda kv: float(kv[1]))
    txt = "  ".join(f"{k}={v}" for k, v in failed)
    unaudited = [k for k, v in dims.items() if v is not None and float(v) < 0]
    if unaudited:
        txt += f"（未评估: {','.join(unaudited)}）"
    return txt or "—"


def _md_cell(s: str) -> str:
    """markdown 表格单元格安全文本（管道符转全角，换行转空格）。"""
    return (s or "").replace("|", "｜").replace("\n", " ").strip()


def _case_section_md(case: dict, analysis: dict, idx: int) -> str:
    """典型 case → 报告三节小节（纯 Python 拼装，结构上保证零省略）。

    完整会话以日中对照表呈现：每轮一行，左列日文原文、右列 step2 落盘的中文翻译
    （analysis 的 conversation_cn），问题轮次整行加粗。
    """
    focus = {p["turn"] for p in case.get("problems") or [] if p.get("turn") is not None}
    turns = sorted(case.get("turns") or [], key=lambda t: t.get("turn") or 0)
    cn = _parse_transcript(analysis.get("conversation_cn") or "")
    rows = []
    for t in turns:
        n = t.get("turn")
        c = cn.get(n) or {}
        cn_c = c.get("customer") or "（未翻译）"
        cn_a = c.get("agent") or "（未翻译）"
        if n in focus:
            jp = f"**▶[{n}] 客户: {_md_cell(t.get('customer'))}**<br>**坐席: {_md_cell(t.get('agent'))}**"
            zh = f"**客户：{_md_cell(cn_c)}**<br>**坐席：{_md_cell(cn_a)}**"
        else:
            jp = f"[{n}] 客户: {_md_cell(t.get('customer'))}<br>坐席: {_md_cell(t.get('agent'))}"
            zh = f"客户：{_md_cell(cn_c)}<br>坐席：{_md_cell(cn_a)}"
        rows.append(f"| {jp} | {zh} |")
    if not turns:
        conv = _md_cell((case.get("conversation") or "")[:3000])
        rows.append(f"| {conv} | （未翻译） |")
    return f"""\
### Case {idx}：seed {case.get('seed_index')}（final_score={case.get('score')}，定位环节：{analysis.get('stage') or '未定位'}，问题模块：{analysis.get('module') or '未定位'}）

**失分维度（按严重程度倒排）**: {_dims_severity_md(case)}

**完整会话**（左：日文原文；右：中文翻译；**加粗行为问题轮次**）

| 日文原文 | 中文翻译 |
|---|---|
{chr(10).join(rows)}

**根因分析**: {analysis.get('root_cause') or '—'}（证据: {analysis.get('stage_evidence') or '—'}）

**一致性质检**: {_consistency_digest(case, max_claims=4)}"""


REPORT_SYSTEM = "你是软件评测报告撰写专家，用中文撰写结构清晰的 Markdown 报告。"

# 三节两种模式：有典型 case 时由系统纯 Python 拼装（日中对照表 + 根因，不再走 LLM，
# 结构上保证零省略）；无 badcase 时主 LLM 一句话带过
_S3_SYSTEM = """\
3. `## 三、典型 case 与根因分析`：**本节由系统逐 case 自动生成后拼入，你不要撰写、
   也不要输出本节的标题或内容**；报告按 一、二、四、五 编号直接衔接（系统会保证三节在
   四节之前）；撰写二、四节时可参考逐 badcase 清单中典型 seed 的根因与问题概括。"""

_S3_EMPTY = """\
3. `## 三、典型 case 与根因分析`：本次无重 badcase，一句话说明即可（如「本次无重 badcase，
   逐 case 清单见上」）。"""

REPORT_SPEC = """\
## 报告结构（必须包含以下各节）
1. `## 一、整体指标表现`：直接使用上方统计表数据（不得改动数字）。final_score 与
   **质量型维度**（除 factual_consistency 外，得分=质量，100=无问题）用 **满分率与
   合格率分层解读**（满分率=100 分占比；合格率=≥合格线占比），结合「维度分数分布」
   区分轻扣（合格线-99）与重扣（<合格线）；**factual_consistency 只用均分解读**——
   按「维度口径」换算为「平均每10个知识问题约 X 个回复正确」，明确给出系统的知识
   回复正确率，禁止用满分率/合格率/badcase 率评价该维度。
2. `## 二、问题分布`：按环节（检索 / 决策 / 生成）与按**问题模块**统计 + 按维度统计 +
   典型问题模式归纳；每个模式/模块还须**补充具体表现描述**——该问题在实际对话中长什么样
   （客户问了什么、坐席答错/漏答/跑偏/口径不一的具体形态，涉及哪些轮次与 seed），
   避免只有抽象归类；说明重/轻 badcase 的构成（分级线以下逐例分析，以上只计分布）。
   **主要问题/短板判定必须用「主要问题判定材料」的多信号综合方法**（频次×严重度×
   聚集度交叉验证），给出主要问题 TOP N 及判定理由（各信号证据）；不同维度分数口径
   不同、横向不可比，禁止只按维度得分/满分率最低直接排序定论，也不得因满分率低或
   计数多就把 factual_consistency 判为头号问题（其能力只看均分）。
{s3}
4. `## 四、改进建议`：按环节（检索 / 决策 / 生成）与维度给出可执行的具体改进建议，
   优先级与「二、问题分布」的多信号综合判定一致——优先修 频次×严重度×聚集度 综合
   高的问题（同类聚集、双源共识的模式一个根因修一片，杠杆最高）；factual_consistency
   是否重点投入看均分水平（均分≥90 即每10个知识问题至多约1个有问题，属较好；
   80-90 约1-2个；<80 超过2个），其余维度看满分率/合格率与重扣构成；轻扣占主导的
   质量型维度优先考虑「质检口径校准」与「高频必备项清单」类低成本改进。
5. `## 五、总体结论`：总体表现评价、主要风险、下一步重点；知识正确性能力用
   「均分 → 平均每10个知识问题约 X 个回复正确」表述。

全文中文；统计数字只用「统计结果」一节给出的数字；典型 case 不超过 {{max_typical}} 个。"""


# 逐 case 清单超过此数时，根因仅给典型 case（其余一行带过），防 111 通量级 prompt 稀释
_DIGEST_ROOT_CAUSE_CAP = 15

# 主要问题判定的高频问题模式条数上限（信号③）
_TOP_PATTERNS = 8

def _main_issue_signals_md(cases: List[dict], light_cases: Optional[List[dict]],
                           analyses: List[dict], stats: dict,
                           module_patterns: Optional[List[dict]]) -> Optional[str]:
    """主要问题判定材料：多信号聚合（纯 Python 计算，LLM 只解读不计算）。

    不同维度的分数口径不同（质量分 vs 正确率），横向不可比，单看维度得分/满分率
    排序定主要问题不科学——本函数把判定所需的交叉信号聚合好：
      信号① 维度失分频次 × 严重度（重+轻 badcase 合并，一通可涉多维度）
      信号② 问题模块聚集度（step2 模块定位 → 通数 + 主要关联失分维度）
      信号③ 高频问题模式（规则×LLM 双源共识矩阵 top N，同类问题聚集度）
      信号④ 环节分布（检索 / 决策 / 生成）
    无 badcase 明细（cases/light 均空）时返回 None。
    """
    heavy = list(cases or [])
    light = list(light_cases or [])
    if not heavy and not light:
        return None
    n_bad = len(heavy) + len(light)
    dim_eps: Counter = Counter()
    dim_hard: Counter = Counter()
    for c in heavy + light:
        for k, v in (c.get("dims") or {}).items():
            if v is None or float(v) < 0 or float(v) >= 100:
                continue
            dim_eps[k] += 1
            if float(v) < 90:
                dim_hard[k] += 1
    if not dim_eps:
        return None
    stats_dims = {d.get("key"): d for d in stats.get("dims", [])}

    lines = ["## 主要问题判定材料（Python 多信号聚合；主要问题判定必须综合使用）", "",
             "**判定方法（多信号综合，禁止只按单一维度分数/满分率排序——不同维度分数"
             "口径不同，横向不可比）**：",
             "1) **频次**：该问题（维度/模块/模式）涉及多少通 badcase（覆盖面大小）；",
             "2) **严重度**：质量型维度看重扣（<90）通数与最低分；factual_consistency "
             "按均分换算（每10个知识问题错误个数），其涉及通数只代表瑕疵覆盖面；",
             "3) **聚集度**：同类问题是否集中在同一模块/根因（一个根因修一片，"
             "改进杠杆高，双源共识的模式可信度更高）。",
             "输出主要问题时须给出各信号证据与综合判定理由。", "",
             f"### 信号① 按维度：失分频次 × 严重度（重 {len(heavy)} + 轻 {len(light)}"
             f" = {n_bad} 通 badcase，一通可涉多维度）", "",
             "| 维度 | 失分涉及通数(占比) | 其中重扣(<90)通数 | 均分 | 最低 |",
             "|---|---|---|---|---|"]
    for k in sorted(dim_eps, key=lambda x: (-dim_eps[x], x)):
        d = stats_dims.get(k) or {}
        min_txt = "—" if d.get("min") is None else d["min"]
        if k == RATIO_DIM:
            lines.append(f"| {k}（知识正确率口径） | {dim_eps[k]}（{dim_eps[k] / n_bad:.0%}）"
                         f" | —（严重度看均分） | {_num(d.get('mean'))} | {min_txt} |")
        else:
            lines.append(f"| {k} | {dim_eps[k]}（{dim_eps[k] / n_bad:.0%}）"
                         f" | {dim_hard.get(k, 0)} | {_num(d.get('mean'))} | {min_txt} |")

    mod_dims: Dict[str, Counter] = {}
    for a in analyses:
        mod_dims.setdefault(a.get("module") or "未定位", Counter()).update(
            a.get("problem_dimensions") or [])
    if mod_dims:
        lines += ["", "### 信号② 按问题模块聚集度（重 badcase 的 step2 模块定位）", "",
                  "| 问题模块 | 通数 | 主要关联失分维度 |", "|---|---|---|"]
        for m in sorted(mod_dims, key=lambda x: (-sum(mod_dims[x].values()), x)):
            dims_txt = "、".join(f"{DIM_CN.get(k, k)}×{c}"
                                 for k, c in mod_dims[m].most_common(2))
            lines.append(f"| {m} | {sum(mod_dims[m].values())} | {dims_txt or '—'} |")

    if module_patterns:
        lines += ["", "### 信号③ 高频问题模式（规则×LLM 双源共识矩阵，同类聚集度与"
                  f"可信度，top {_TOP_PATTERNS}）", ""]
        for r in module_patterns[:_TOP_PATTERNS]:
            seeds = "、".join((r.get("seeds") or [])[:3])
            lines.append(f"- {r.get('n_eps')}通/{r.get('n_turns')}轮 | {r.get('module')} | "
                         f"{r.get('name') or r.get('pattern')} | 来源:{r.get('source')}"
                         f" | 高置信占比{r.get('confident_share', 0):.0%} | 例:{seeds}")

    stage_counts = Counter(a.get("stage") for a in analyses)
    if stage_counts:
        lines += ["", "### 信号④ 按环节分布（重 badcase）", "",
                  "、".join(f"{s}×{n}" for s, n in stage_counts.most_common())]
    return "\n".join(lines)


def build_report_prompt(stats: dict, analyses: List[dict], typical: List[dict],
                        analyses_by_seed: Dict[int, dict],
                        light_cases: Optional[List[dict]] = None,
                        cases: Optional[List[dict]] = None,
                        module_patterns: Optional[List[dict]] = None) -> str:
    """统计 + 逐 case 分析 → 报告主调用 prompt（一/二/四/五）。

    典型 case 的完整会话（日中对照表）由系统纯 Python 拼入三节，不经本 prompt——
    会话材料体量大，且翻译已在 step2 落盘（badcase_analysis.csv 的 对话中文翻译 列）。
    light_cases：轻 badcase（≥分级线且<100，未逐例分析），只列一行计分布。
    cases：重 badcase 明细（dims 齐全），与 light_cases 一起聚合「主要问题判定材料」。
    module_patterns：aggregate_module_patterns 的双源矩阵行，供信号③。
    """
    stage_counts = Counter(a.get("stage") for a in analyses)
    stage_txt = "、".join(f"{s}×{n}" for s, n in stage_counts.most_common()) or "—"
    module_counts = Counter(a.get("module") or "未定位" for a in analyses)
    module_txt = "、".join(f"{m}×{n}" for m, n in module_counts.most_common()) or "—"
    dim_counts = Counter(d for a in analyses for d in a.get("problem_dimensions") or [])
    dim_txt = "、".join(f"{DIM_CN.get(d, d)}({d})×{n}" for d, n in dim_counts.most_common()) or "—"

    typical_seeds = {c.get("seed_index") for c in typical}
    digest_lines = []
    for a in analyses:
        line = "- seed {seed} | {score}分 | 环节: {stage} | 模块: {module} | 维度: {dims} | {ds}".format(
            seed=a.get("seed_index"), score=a.get("final_score"), stage=a.get("stage"),
            module=a.get("module") or "未定位",
            dims=", ".join(a.get("problem_dimensions") or []) or "—",
            ds=a.get("defect_summary") or "—")
        if len(analyses) <= _DIGEST_ROOT_CAUSE_CAP or a.get("seed_index") in typical_seeds:
            line += f"\n  根因: {a.get('root_cause') or '—'}"
        digest_lines.append(line)
    digest = "\n".join(digest_lines) or "（无 badcase 分析记录）"

    light_lines = [f"- seed {c.get('seed_index')} | {c.get('score')}分 "
                   f"| 失分维度: " + ", ".join(DIM_CN.get(k, k) for k, v in (c.get("dims") or {}).items()
                                              if v is not None and float(v) < 100) or "—"
                   for c in (light_cases or [])]
    light_txt = (f"（共 {len(light_cases or [])} 条，未逐例分析，只计分布，不纳入环节统计）\n"
                 + "\n".join(light_lines)) if light_cases \
        else "（无——本次全部分析）"

    if typical:
        typical_section = (
            f"## 典型 case 材料（已按环节代表性 + 最低分挑选，共 {len(typical)} 个）\n\n"
            "（第三节由系统逐 case 自动生成拼入——完整会话日中对照表 + 根因分析，"
            "本 prompt 不含会话材料；上方逐 badcase 清单已给出各 case 的根因与问题概括，可直接引用）")
    else:
        typical_section = "## 典型 case 材料\n\n（本次跑批无 badcase，无需典型 case）"

    spec = REPORT_SPEC.format(max_typical=len(typical),
                              s3=_S3_SYSTEM if typical else _S3_EMPTY)
    fd = next((d for d in stats.get("dims", []) if d["key"] == RATIO_DIM), None)
    fd_line = ""
    if fd and fd.get("mean") is not None:
        fd_line = (f"- factual_consistency（事实一致性）：得分=本通会话「知识回复正确比例」"
                   f"（90 分=每10个知识问题约9个回复正确），本次均分 {fd['mean']:.2f} → "
                   f"平均每10个知识问题约 {fd['mean'] / 10:.1f} 个回复正确；"
                   f"**只用均分衡量，禁止用满分率/合格率/出现次数衡量**（一通全部知识回复"
                   f"零失误才满分，口径过严，满分率恒低，会严重低估知识正确性）。\n")
    caliber = (
        "## 维度口径（判定主要问题时必须遵守）\n"
        f"{fd_line}"
        "- 其余各维度（多轮一致性/过早兜底/反复澄清/上下文遗忘等）：得分=质量/缺陷程度"
        "（100=无问题，越低问题越重）→ 用满分率/合格率衡量，低=问题严重。\n"
        "- 主要问题/短板判定：用「主要问题判定材料」的 频次×严重度×聚集度 多信号综合"
        "判断；维度指标（质量型的满分率/合格率、事实一致性的均分）只是严重度信号之一，"
        "不得只按单一指标排序定论（不同维度分数口径不同，横向不可比）。逐 badcase 清单、"
        "轻 badcase 行与各材料中 factual_consistency 的分数与计数"
        "（=存在知识回复瑕疵（含轻微）的会话数）只作事实参考，衡量其能力只用均分。")
    signals_md = _main_issue_signals_md(cases, light_cases, analyses, stats,
                                        module_patterns)
    # 信号①已按 分数口径 聚合维度分布（重+轻合并），旧「维度分布」行仅在其缺席时保留
    dim_line = "" if signals_md else f"- 维度分布: {dim_txt}\n"
    return f"""\
# 任务：撰写本次 probe 跑批评测总结报告

## 统计结果（Python 计算，权威口径：排除 error 与 <0 哨兵；维度排除 -1 未评估）
{_fmt_stats_md(stats)}

{caliber}

{signals_md or ""}

## 逐 badcase 根因分析（step 2 输出，共 {len(analyses)} 条，均为重 badcase）
- 环节分布: {stage_txt}
- 问题模块分布: {module_txt}
{dim_line}
{digest}

## 轻 badcase（分级线以上、未满分，未逐例分析）
{light_txt}

{typical_section}

{spec}"""


REPORT_SECTIONS = ("一、整体指标表现", "二、问题分布", "三、典型 case 与根因分析",
                   "四、改进建议", "五、总体结论")

# 三节逐 case 分写模式下，主调用只需一/二/四/五（三由系统拼入）
_MAIN_SECTIONS = ("一、整体指标表现", "二、问题分布", "四、改进建议", "五、总体结论")


def _report_complete(text: str, required=REPORT_SECTIONS) -> bool:
    """报告是否包含全部必需章节（防 max_tokens 截断）。"""
    return all(section in (text or "") for section in required)


async def _chat_report(llm, prompt: str, required=REPORT_SECTIONS) -> str:
    """单 LLM 生成报告：输出缺章节（疑似 max_tokens 截断）则翻倍上限重试一次。"""
    report = await llm.chat(prompt, system_instruction=REPORT_SYSTEM, task_tag="总结报告")
    if _report_complete(report, required):
        return report
    impl = getattr(llm, "_impl", None)
    old = getattr(impl, "max_tokens", None)
    if old is not None and old < 32768:
        impl.max_tokens = min(old * 2, 32768)
        print(f"[报告] 输出疑似截断，max_tokens {old}→{impl.max_tokens} 重试…", flush=True)
        try:
            report = await llm.chat(prompt, system_instruction=REPORT_SYSTEM,
                                    task_tag="总结报告")
        finally:
            if old is not None:
                impl.max_tokens = old
    return report


def _assemble_report(main: str, section3: str) -> str:
    """主输出（一/二/四/五）+ 系统生成的三节 → 完整报告。

    剥除主输出可能误写的三节残段，把系统三节插到四节之前（无四节则追加文末）。
    """
    stripped = re.sub(r"(?ms)^#{2,4}\s*三、.*?(?=^#{2,4}\s|\Z)", "", main or "")
    m = re.search(r"(?m)^#{2,4}\s*四、", stripped)
    if m:
        return (stripped[:m.start()].rstrip("\n") + "\n\n" + section3 + "\n\n"
                + stripped[m.start():].lstrip("\n"))
    return stripped.rstrip("\n") + "\n\n" + section3


async def write_report(llm, stats: dict, analyses: List[dict], cases: List[dict],
                       typical: List[dict], fallback_llm=None,
                       light_cases: Optional[List[dict]] = None,
                       module_patterns: Optional[List[dict]] = None) -> str:
    """step 3：LLM 撰写总结报告 markdown。

    典型 case 非空时：主调用只写 一/二/四/五；三节由系统纯 Python 拼装
    （完整会话日中对照表——翻译直接取 step2 落盘结果——+ 根因分析），结构上保证
    零省略、零翻译调用。失败降级链：主 LLM（缺章节翻倍 max_tokens 重试）→
    fallback LLM → 纯统计版。
    """
    analyses_by_seed = {a.get("seed_index"): a for a in analyses}
    prompt = build_report_prompt(stats, analyses, typical, analyses_by_seed,
                                 light_cases=light_cases, cases=cases,
                                 module_patterns=module_patterns)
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
        return main
    section3 = "## 三、典型 case 与根因分析\n\n" + "\n\n".join(
        _case_section_md(c, analyses_by_seed.get(c.get("seed_index"), {}), i + 1)
        for i, c in enumerate(typical))
    full = _assemble_report(main, section3)
    if not _report_complete(full):
        print("[报告] ⚠️ 拼装后仍缺章节（主输出不完整），请人工核查", flush=True)
    return full


def _fallback_report(stats: dict, analyses: List[dict],
                     analyses_by_seed: Dict[int, dict]) -> str:
    """LLM 不可用时的兜底报告：统计 + 逐 case 分析原文（无解读）。"""
    stage_counts = Counter(a.get("stage") for a in analyses)
    lines = ["# 跑批评测总结报告（LLM 不可用，兜底纯统计版）", "",
             "## 一、整体指标表现", "", _fmt_stats_md(stats), "",
             "## 二、问题分布", "",
             "环节分布: " + ("、".join(f"{s}×{n}" for s, n in stage_counts.most_common()) or "—"),
             "",
             "## 三、逐 badcase 根因分析", ""]
    for a in analyses:
        lines.append(f"- **seed {a.get('seed_index')}**（{a.get('final_score')}分，环节 {a.get('stage')}）"
                     f" {a.get('defect_summary', '')}\n  根因: {a.get('root_cause', '')}"
                     f"\n  改进: {a.get('fix_hint', '')}")
    lines += ["", "## 四、总体结论", "", "（LLM 不可用，请人工解读上方统计与分析。）"]
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════
# 历史趋势（--trend）与 A/B 对比（--compare）
# ══════════════════════════════════════════════════════════════════════

def make_trend_md(out_root: Path) -> str:
    """扫描 out_root 下各 run 目录的 pipeline_meta.json → 趋势汇总 markdown。"""
    metas: List[tuple] = []
    for d in sorted(Path(out_root).iterdir()):
        mp = d / "pipeline_meta.json"
        if not d.is_dir() or not mp.exists():
            continue
        try:
            metas.append((d.name, json.loads(mp.read_text(encoding="utf-8"))))
        except (json.JSONDecodeError, OSError):
            continue
    if not metas:
        return f"{out_root} 下无含 pipeline_meta.json 的 run 目录"

    dim_keys: List[str] = []
    for _, m in metas:
        for dd in m.get("stats", {}).get("dims", []):
            if dd.get("key") not in dim_keys:
                dim_keys.append(dd["key"])

    lines = ["# 跑批历史趋势", "",
             f"共 {len(metas)} 次 run（目录 `{out_root}`）", "",
             "| run | 有效 | 均分 | 满分率 | 合格率 | badcase率 | badcase数 | "
             + " | ".join(DIM_CN.get(k, k) for k in dim_keys) + " |",
             "|---|" + "---|" * (7 + len(dim_keys))]
    for name, m in metas:
        s = m.get("stats", {})
        sc = s.get("score", {})
        dims = {d.get("key"): d for d in s.get("dims", [])}
        cells = [_num((dims.get(k) or {}).get("mean")) for k in dim_keys]
        lines.append(f"| {name} | {s.get('valid')} | {_num(sc.get('mean'))} "
                     f"| {_pct(sc.get('full_rate'))} | {_pct(sc.get('pass_rate'))} "
                     f"| {_pct(sc.get('bad_rate'))} "
                     f"| {m.get('n_badcases')} | " + " | ".join(cells) + " |")

    for metric, key in (("满分率", "full_rate"), ("合格率", "pass_rate")):
        lines += ["", f"## 各维度{metric}", "",
                  "| run | " + " | ".join(DIM_CN.get(k, k) for k in dim_keys) + " |",
                  "|---|" + "---|" * len(dim_keys)]
        for name, m in metas:
            dims = {d.get("key"): d for d in m.get("stats", {}).get("dims", [])}
            cells = ["—" if k == RATIO_DIM else _pct((dims.get(k) or {}).get(key))
                     for k in dim_keys]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    if RATIO_DIM in dim_keys:
        lines += ["", "> 注：事实一致性（factual_consistency）为知识正确率口径"
                      "（得分=知识回复正确比例），只用均分衡量（见上表均分列），"
                      "满分率/合格率不适用。"]

    lines += ["", "## badcase 环节分布", ""]
    for name, m in metas:
        sd = m.get("stage_distribution") or {}
        if sd:
            dist = "、".join(f"{s}×{n}" for s, n in sorted(sd.items(), key=lambda x: -x[1]))
            lines.append(f"- {name}: {dist}")
    if not any(m.get("stage_distribution") for _, m in metas):
        lines.append("（无环节分布记录）")

    lines += ["", "## badcase 问题模块分布", ""]
    for name, m in metas:
        md = m.get("module_distribution") or {}
        if md:
            dist = "、".join(f"{s}×{n}" for s, n in sorted(md.items(), key=lambda x: -x[1]))
            lines.append(f"- {name}: {dist}")
    if not any(m.get("module_distribution") for _, m in metas):
        lines.append("（无问题模块分布记录）")

    if len(metas) >= 2:
        (na, ma), (nb, mb) = metas[-2], metas[-1]
        sa, sb = ma.get("stats", {}).get("score", {}), mb.get("stats", {}).get("score", {})
        dm = (_num2(sb.get("mean")) - _num2(sa.get("mean"))) \
            if sa.get("mean") is not None and sb.get("mean") is not None else 0
        df = ((sb.get("full_rate") or 0) - (sa.get("full_rate") or 0))
        db = ((sb.get("bad_rate") or 0) - (sa.get("bad_rate") or 0))
        lines += ["", "## 最近两次对比",
                  f"- {nb} vs {na}：均分 {dm:+.2f}，满分率 {df:+.1%}，badcase 率 {db:+.1%}"]
    return "\n".join(lines)



def _num2(v) -> float:
    return float(v) if v is not None else 0.0


def _two_prop_z(fa: int, na: int, fb: int, nb: int):
    """两组满分率的双比例 z 检验 → (z, p)；样本不足返回 (None, None)。"""
    if na <= 0 or nb <= 0:
        return None, None
    p = (fa + fb) / (na + nb)
    se = math.sqrt(p * (1 - p) * (1 / na + 1 / nb))
    if se == 0:
        return None, None
    z = (fa / na - fb / nb) / se
    return z, math.erfc(abs(z) / math.sqrt(2))


def _paired_stats(eps_a: List[dict], eps_b: List[dict]) -> dict:
    """按 seed_index 配对两臂分数 → Δ 均值 / 胜负平 / 配对 t（p 用正态近似）。"""
    def valid_scores(eps):
        return {ep.get("seed_index"): float(ep["score"]) for ep in eps
                if not ep.get("error") and ep.get("score") is not None
                and float(ep["score"]) >= 0}
    sa, sb = valid_scores(eps_a), valid_scores(eps_b)
    common = sorted(set(sa) & set(sb))
    diffs = [sa[s] - sb[s] for s in common]
    n = len(diffs)
    if n == 0:
        return {"n": 0}
    mean = sum(diffs) / n
    wins = sum(1 for d in diffs if d > 0)
    losses = sum(1 for d in diffs if d < 0)
    t = None
    if n >= 2:
        var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
        if var > 0:
            t = mean / (var / n) ** 0.5
    p = math.erfc(abs(t) / math.sqrt(2)) if t is not None else None
    return {"n": n, "mean_delta": mean, "wins": wins, "losses": losses,
            "ties": n - wins - losses, "t": t, "p_approx": p}


def _dist_from_csv(analysis_csv: Path, col: str):
    """另一臂的 badcase_analysis.csv → 指定列取值分布（无则 None）。"""
    p = Path(analysis_csv)
    if not p.exists():
        return None
    try:
        rows = _load_table_rows(p)
    except SystemExit:
        return None
    if not rows or col not in rows[0]:
        return None
    return dict(Counter(r.get(col) for r in rows if r.get(col)))


def _stage_dist_from_csv(analysis_csv: Path):
    """另一臂的 badcase_analysis.csv → 环节定位分布（无则 None）。"""
    return _dist_from_csv(analysis_csv, "环节定位")


def _module_dist_from_csv(analysis_csv: Path):
    """另一臂的 badcase_analysis.csv → 问题模块分布（无则 None）。"""
    return _dist_from_csv(analysis_csv, "问题模块")


def _fmt_compare_md(tag_a: str, stats_a: dict, tag_b: str, stats_b: dict,
                    paired: dict, stage_a=None, stage_b=None,
                    module_a=None, module_b=None,
                    ab_note: str = "A=本次分析臂，B=`--compare` 指定臂",
                    latency_a: Optional[dict] = None,
                    latency_b: Optional[dict] = None,
                    extra_rows: Optional[List[tuple]] = None) -> str:
    """两臂统计对比 → markdown（Python 计算，数字不经 LLM）。

    ab_note：报告头注（A/B 语义说明；外部 A/B 验收场景传
    「A=基线臂（--compare 指定），B=本次分析臂」+ 各臂 xlsx 标注）。
    latency_a/latency_b：可选，两臂 batch_latency_stats 产物——提供时
    「一、效果对比」追加轮均/p50/p80/p90/p95 时延行（Δ = B−A）。
    extra_rows：可选，[(label, A值, B值, 备注)]——插在有效样本之后的效果
    指标行（外部 A/B 验收传判据准确率等外部评测核心指标）。
    """
    sa, sb = stats_a["score"], stats_b["score"]

    def row(label, va, vb, note=""):
        return f"| {label} | {va} | {vb} | {note} |"

    lines = [f"# A/B 对比报告：{tag_a}（A） vs {tag_b}（B）", "",
             f"> {ab_note}。口径与单臂统计一致"
             f"（排除 error 与 <0 哨兵）。", "",
             "## 一、效果对比", "",
             "| 指标 | A | B | 备注 |", "|---|---|---|---|",
             row("有效样本", stats_a["valid"], stats_b["valid"])]
    for label, va, vb, note in (extra_rows or []):
        lines.append(row(label, va, vb, note))
    lines += [
             row("均分", _num(sa.get("mean")), _num(sb.get("mean")),
                 f"Δ={(_num2(sb.get('mean')) - _num2(sa.get('mean'))):+.2f}"),
             row("中位数", sa.get("median"), sb.get("median")),
             row("最低分", sa.get("min"), sb.get("min")),
             row("满分通数", f"{sa.get('full')}（{_pct(sa.get('full_rate'))}）",
                 f"{sb.get('full')}（{_pct(sb.get('full_rate'))}）", "见满分率检验"),
             row("合格率", _pct(sa.get("pass_rate")), _pct(sb.get("pass_rate"))),
             row("badcase 率", _pct(sa.get("bad_rate")), _pct(sb.get("bad_rate"))),
             row("分数分布", json.dumps(sa.get("bands"), ensure_ascii=False),
                 json.dumps(sb.get("bands"), ensure_ascii=False))]
    if latency_a or latency_b:
        ta = (latency_a or {}).get("total") or {}
        tb = (latency_b or {}).get("total") or {}

        def _lat_row(label, key):
            va, vb = ta.get(key), tb.get(key)
            fmt = lambda v: f"{v / 1000:.1f}s" if v is not None else "—"
            if va is None or vb is None:
                note = "—"
            else:
                d, pct = vb - va, (vb - va) / va * 100 if va else None
                arrow = "↑" if d > 0 else ("↓" if d < 0 else "=")
                note = (f"{arrow} {d / 1000:+.1f}s"
                        + (f"（{pct:+.0f}%）" if pct is not None else ""))
            return row(label, fmt(va), fmt(vb), note)

        for label, key in (("轮均时延", "mean"), ("时延p50", "p50"),
                           ("时延p80", "p80"), ("时延p90", "p90"),
                           ("时延p95", "p95")):
            lines.append(_lat_row(label, key))
    if paired.get("n"):
        z, p = _two_prop_z(sa.get("full") or 0, stats_a["valid"],
                           sb.get("full") or 0, stats_b["valid"])
        sig = f"z={z:.2f}，p≈{p:.3f}" + ("（显著）" if p is not None and p < 0.05 else "（不显著）") \
            if z is not None else "样本不足"
        ttxt = (f"Δ={paired['mean_delta']:+.2f}，t={paired['t']:+.2f}"
                + (f"，p≈{paired['p_approx']:.3f}（正态近似）" if paired.get("p_approx") is not None else "")
                + f"，胜{paired['wins']}/负{paired['losses']}/平{paired['ties']}（n={paired['n']}）") \
            if paired.get("t") is not None else f"胜{paired['wins']}/负{paired['losses']}/平{paired['ties']}（n={paired['n']}）"
        lines += [row("满分率检验", "—", "—", sig), row("配对检验", "—", "—", ttxt)]

    lines += ["", "## 二、维度对比", "",
              "| 维度 | A均分 | B均分 | Δ均分 | A满分率 | B满分率 | A合格率 | B合格率 | A badcase率 | B badcase率 |",
              "|---|" + "---|" * 9]
    dims_a = {d.get("key"): d for d in stats_a.get("dims", [])}
    dims_b = {d.get("key"): d for d in stats_b.get("dims", [])}
    for k in [d.get("key") for d in stats_a.get("dims", [])]:
        da, db = dims_a.get(k) or {}, dims_b.get(k) or {}
        if k == RATIO_DIM:
            # 知识正确率口径：只用均分对比（A/B/Δ均分），满分率/合格率不适用
            lines.append(
                f"| {DIM_CN.get(k, k)}({k}) | {_num(da.get('mean'))} | {_num(db.get('mean'))} "
                f"| {(_num2(db.get('mean')) - _num2(da.get('mean'))):+.2f} "
                f"| — | — | — | — | — | — |")
        else:
            lines.append(
                f"| {DIM_CN.get(k, k)}({k}) | {_num(da.get('mean'))} | {_num(db.get('mean'))} "
                f"| {(_num2(db.get('mean')) - _num2(da.get('mean'))):+.2f} "
                f"| {_pct(da.get('full_rate'))} | {_pct(db.get('full_rate'))} "
                f"| {_pct(da.get('pass_rate'))} | {_pct(db.get('pass_rate'))} "
                f"| {_pct(da.get('bad_rate'))} | {_pct(db.get('bad_rate'))} |")
    if any(d.get("key") == RATIO_DIM for d in stats_a.get("dims", [])):
        lines += ["", "> 注：事实一致性（factual_consistency）为知识正确率口径"
                      "（得分=知识回复正确比例，90=每10个知识问题约9个正确），"
                      "只用均分对比（Δ均分=知识回复正确率变化），满分率/合格率不适用；"
                      "其余维度为质量分口径，满分率/合格率正常解读。"]

    lines += ["", "## 三、badcase 环节 / 问题模块分布", ""]

    def dist_txt(sd):
        return "、".join(f"{s}×{n}" for s, n in sorted(sd.items(), key=lambda x: -x[1])) \
            if sd else "（无分析记录）"

    lines.append(f"- A（{tag_a}）: {dist_txt(stage_a)}")
    lines.append(f"- B（{tag_b}）: {dist_txt(stage_b)}")
    lines.append("")
    lines.append("> 来源：两臂 badcase 环节/问题模块分布；`--compare` 臂取其 run 目录"
                 "的 badcase_analysis.csv（synth-only 未分析则「无分析记录」），"
                 "本次臂为本次 step2 分析结果。")
    lines.append("")
    lines.append("问题模块（智能客服系统实际模块口径，粒度细于环节）：")
    lines.append(f"- A（{tag_a}）: {dist_txt(module_a)}")
    lines.append(f"- B（{tag_b}）: {dist_txt(module_b)}")
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════
# 主流程：一键串联（step1 跑批 → step2 分析 → step3 报告）
# ══════════════════════════════════════════════════════════════════════

def _run_tag(args) -> str:
    if getattr(args, "skip_run", False):
        return "skip_run"
    tag = "J" if args.simulator == "journey" else f"p{args.persona_index}"
    lo = args.seed_start if args.seed_start is not None else ""
    hi = args.seed_end if args.seed_end is not None else ""
    return f"{tag}_s{lo}-{hi}"


def _llm_config(config_path: str, llm_key: str, max_tokens: int) -> dict:
    """从 kare config 取指定 LLM 块（llm / llm_bedrock），覆盖 max_tokens。"""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    block = cfg.get(llm_key)
    if not isinstance(block, dict):
        raise SystemExit(f"config 中未找到 LLM 配置块: {llm_key}")
    llm_cfg = dict(block)
    llm_cfg["max_tokens"] = max_tokens
    llm_cfg.setdefault("temperature", 0.1)
    return llm_cfg


async def run_pipeline(args) -> Path:
    """三步串联，返回报告路径。"""
    t0 = time.monotonic()
    run_dir = Path(args.out_dir) / f"{time.strftime('%Y%m%d_%H%M%S')}_{_run_tag(args)}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"===== 评测 pipeline（产物目录: {run_dir}）=====", flush=True)

    # ── step 1：跑批 ──
    if args.skip_run:
        batch_path = _resolve_artifact(Path(args.input))
        episodes = _load_results_from_files(batch_path)
        print(f"[step1 跳过] 从已有产物加载 {len(episodes)} 个 episode: {batch_path}", flush=True)
    else:
        results: List[dict] = []
        batch_path = await _run_batch(_batch_namespace(args, run_dir), results_out=results)
        episodes = [_normalize_episode(ep) for ep in results]

    # ── step 2：badcase 根因分析 + 环节定位（分级：重逐例分析 / 轻只计分布）──
    stats = compute_stats(episodes, pass_threshold=args.pass_threshold)
    cases = [ep for ep in episodes
             if ep.get("error") is None and ep.get("score") is not None
             and 0 <= float(ep["score"]) < 100]
    heavy = [c for c in cases if float(c["score"]) < args.badcase_threshold]
    light = [c for c in cases if float(c["score"]) >= args.badcase_threshold]
    for c in heavy:
        c["level"] = "重"
    for c in light:
        c["level"] = "轻"
    print(f"[step2] badcase {len(cases)}/{stats['valid']} 通（final_score<100）"
          f" | 重 {len(heavy)} 通（<{args.badcase_threshold}，逐例分析）"
          f" / 轻 {len(light)} 通（只计分布）", flush=True)
    llm = create_llm(_llm_config(args.config, args.llm_key, args.llm_max_tokens))
    prior = _load_prior_analysis(batch_path) if args.reuse_analysis else {}
    to_analyze = [c for c in heavy
                  if (prior.get(str(c.get("seed_index"))) or {}).get("final_score") != c.get("score")]
    reused_cnt = len(heavy) - len(to_analyze)
    if reused_cnt:
        print(f"[step2] 复用已有分析 {reused_cnt} 条，新分析 {len(to_analyze)} 条", flush=True)
    new_analyses = await analyze_badcases(to_analyze, llm, concurrency=args.analysis_concurrency) \
        if to_analyze else []
    new_by_seed = {str(c.get("seed_index")): a for c, a in zip(to_analyze, new_analyses)}
    analyses = []
    for c in heavy:
        p = prior.get(str(c.get("seed_index")))
        if p is not None and p.get("final_score") == c.get("score"):
            analyses.append(p)
        else:
            analyses.append(new_by_seed.get(str(c.get("seed_index")))
                            or _clean_analysis(None, c))
    # 复用旧版记录（无翻译列）或缺翻译的，补翻整通对话（保 CSV 翻译列完整）
    miss_idx = [i for i, a in enumerate(analyses) if not a.get("conversation_cn")]
    if miss_idx:
        print(f"[step2] 补整通对话翻译 {len(miss_idx)} 条（复用记录缺翻译列）…", flush=True)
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
            sigs = scan_case_signals(c)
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
            make_module_localization_md(agg_rows, cross_summary, signals_summary),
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

    # ── step 3：总结报告（默认 deepseek 撰写，失败自动降级本地 Qwen → 纯统计版）──
    print("[step3] 撰写总结报告…", flush=True)
    report_key = args.report_llm_key or args.llm_key
    try:
        report_llm = (llm if report_key == args.llm_key
                      else create_llm(_llm_config(args.config, report_key, args.llm_max_tokens)))
    except SystemExit as e:
        print(f"[step3] {e}，报告退回 {args.llm_key}", flush=True)
        report_key, report_llm = args.llm_key, llm
    if report_key != args.llm_key:
        print(f"[step3] 报告 LLM: {report_key}（失败自动降级 {args.llm_key}）", flush=True)
    typical = select_typical_cases(heavy, analyses, limit=args.max_typical)
    report = await write_report(report_llm, stats, analyses, heavy, typical,
                                fallback_llm=None if report_llm is llm else llm,
                                light_cases=light, module_patterns=agg_rows)
    report_path = run_dir / "report.md"
    report_path.write_text(report, encoding="utf-8")

    # ── A/B 对比（--compare，纯 Python 统计，不调 LLM）──
    compare_meta = None
    if args.compare:
        try:
            b_path = _resolve_artifact(Path(args.compare))
            eps_b = _load_results_from_files(b_path)
            stats_b = compute_stats(eps_b, pass_threshold=args.pass_threshold)
            paired = _paired_stats(episodes, eps_b)
            tag_a = batch_path.parent.name
            tag_b = b_path.parent.name
            compare_md = _fmt_compare_md(
                tag_a, stats, tag_b, stats_b, paired,
                stage_a=dict(Counter(a.get("stage") for a in analyses)),
                stage_b=_stage_dist_from_csv(b_path.parent / "badcase_analysis.csv"),
                module_a=dict(Counter(a.get("module") or "未定位" for a in analyses)),
                module_b=_module_dist_from_csv(b_path.parent / "badcase_analysis.csv"))
            compare_path = run_dir / "compare_report.md"
            compare_path.write_text(compare_md, encoding="utf-8")
            print(f"对比报告（A={tag_a} vs B={tag_b}）: {compare_path}", flush=True)
            compare_meta = {"compare": {"b_artifact": str(b_path), "report": str(compare_path)}}
        except (SystemExit, Exception) as e:  # noqa: BLE001 - 对比失败不丢本次 run 的产物
            print(f"[对比] 生成失败（{e}），跳过 compare_report", flush=True)

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    llm_block = cfg.get(args.llm_key) or {}
    report_block = cfg.get(report_key) or {}
    meta = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "batch_artifact": str(batch_path),
        "stats": {**stats, "score": {k: (v if not isinstance(v, float) else round(v, 2))
                                     for k, v in stats["score"].items()}},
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
    return report_path


def _score_summary_line(stats: dict) -> str:
    o = stats["score"]
    return (f"score: 有效 {stats['valid']} | 均分 {_num(o['mean'])} | "
            f"满分 {o['full']}（{_pct(o['full_rate'])}）| badcase {o['bad']}"
            f"（{_pct(o['bad_rate'])}）| 排除 error {stats['errors']} + 哨兵(<0) {stats['sentinels']}")


def _batch_namespace(args, run_dir: Path) -> argparse.Namespace:
    """pipeline 参数 → sim_run_all_cli.run_all 所需 Namespace（跑批产物统一进 run 目录）。"""
    return argparse.Namespace(
        config=args.config, env=args.env, simulator=args.simulator,
        persona_index=args.persona_index, max_turns=args.max_turns,
        concurrency=args.concurrency, seed_start=args.seed_start,
        seed_end=args.seed_end, seed=args.seed, out_dir=str(run_dir),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="KARE 一键评测 pipeline：probe 跑批 → badcase 根因分析（LLM）→ 总结报告（LLM）",
        epilog="示例:\n"
               "  python -m examples.tsb_conv.eval_pipeline --config examples/tsb_conv/config_smart.json \\\n"
               "      --seed-start 0 --seed-end 111 --max-turns 15\n"
               "  python -m examples.tsb_conv.eval_pipeline --skip-run --input xlsx_ab_smart_15\n",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    # ── step1 跑批参数（与 sim_run_all_cli 对齐）──
    parser.add_argument("--config", default="examples/tsb_conv/config.json", help="kare 配置路径")
    parser.add_argument("--env", default=_DEFAULT_ENV,
                        help="UserSimEnv 标注接口地址（默认 8095：final_score + 5 维 + issues + 外部一致性质检）")
    parser.add_argument("--simulator", choices=["probe", "journey"], default="probe",
                        help="probe=自由客户(画像+首问) / journey=剧本客户(chain)")
    parser.add_argument("--persona-index", type=int, default=0, help="画像下标（probe）")
    parser.add_argument("--max-turns", type=int, default=12, help="每 episode 步数上限")
    parser.add_argument("--concurrency", type=int, default=4, help="并行 episode 数")
    parser.add_argument("--seed-start", type=int, default=None, help="首问下标范围起点（含）")
    parser.add_argument("--seed-end", type=int, default=None, help="首问下标范围终点（不含）")
    parser.add_argument("--seed", type=int, default=42, help="reset 随机种子")
    # ── pipeline 参数 ──
    parser.add_argument("--skip-run", action="store_true",
                        help="跳过跑批，分析 --input 指定的已有跑批产物")
    parser.add_argument("--input", default=None,
                        help="--skip-run 时的产物路径：xlsx / *_episodes.csv / 目录（取最新）")
    parser.add_argument("--out-dir", default="examples/tsb_conv/eval_runs",
                        help="pipeline 产物根目录（其下自动建时间戳 run 目录）")
    parser.add_argument("--llm-key", default="llm", choices=["llm", "llm_bedrock"],
                        help="step2 根因分析/环节定位用 config 里的哪个 LLM 块")
    parser.add_argument("--report-llm-key", default="llm_bedrock", choices=["llm", "llm_bedrock"],
                        help="step3 总结报告用哪个 LLM 块（默认 llm_bedrock=deepseek，"
                             "长文撰写质量更好；调用失败自动降级 --llm-key 再退纯统计版）")
    parser.add_argument("--llm-max-tokens", type=int, default=8192,
                        help="分析/报告调用的 max_tokens 覆盖值（报告截断时自动翻倍重试）")
    parser.add_argument("--analysis-concurrency", type=int, default=4,
                        help="step2 并发分析 badcase 数")
    parser.add_argument("--max-typical", type=int, default=6,
                        help="报告典型 case 上限")
    parser.add_argument("--badcase-threshold", type=int, default=100,
                        help="重/轻 badcase 分级线：<该值逐例 LLM 分析（重），"
                             ">=该值且<100 只计分布（轻，不进环节统计与典型 case）；默认 100=全部分析")
    parser.add_argument("--pass-threshold", type=int, default=90,
                        help="合格线：统计合格率（>=该值占比），与满分率（=100）双层呈现；默认 90")
    parser.add_argument("--reuse-analysis", action="store_true",
                        help="复用产物目录已有的 badcase_analysis.csv（seed+score 匹配的"
                             "记录跳过 LLM 分析，只分析新增/分数变化的 case）")
    parser.add_argument("--compare", default=None,
                        help="A/B 对比：另一臂跑批产物（xlsx / *_episodes.csv / 目录），"
                             "生成 compare_report.md（配对检验 + 维度对比，纯 Python 统计）")
    parser.add_argument("--trend", action="store_true",
                        help="不跑 pipeline：扫描 --out-dir 下历史 run 的 pipeline_meta.json，"
                             "生成趋势汇总 trend.md 并退出")
    args = parser.parse_args()
    if args.trend:
        md = make_trend_md(Path(args.out_dir))
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        trend_path = Path(args.out_dir) / "trend.md"
        trend_path.write_text(md, encoding="utf-8")
        print(md)
        print(f"\n已保存: {trend_path}")
        return
    if args.skip_run and not args.input:
        parser.error("--skip-run 需要 --input（xlsx / *_episodes.csv / 目录）")
    asyncio.run(run_pipeline(args))


if __name__ == "__main__":
    main()