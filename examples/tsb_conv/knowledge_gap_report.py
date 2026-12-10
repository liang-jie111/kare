"""M10-A 知识缺口报告：离线聚合脚本（v3 §3 M10-A 路，纯离线不占会话预算）。

用法：
    python -m examples.tsb_conv.knowledge_gap_report <turn_telemetry.jsonl> \
        [--baseline baseline_report.json] [--kb-version v2025.10] [--out report.json]

输出（JSON 报告 + 控制台人读摘要）：
- **缺口聚合**：按 gap_tag / qu_constraint（M4 约束缺口，一手信号）/ missing_prereq
  / defect_type 归并——"缺什么知识、影响多少会话/轮次、占比、例证 query、
  建议补什么条目（模板草稿）"；
- **qu_constraint 聚合口径（F11-2）**：键优先用 fact_key（M4 prompt 注入事实表
  对照、相对受控，记作 `fact:xxx`）；无 fact_key 用 statement 归一（去空白/
  标点/词尾语气词）作兜底键——statement 是 LLM 自由陈述，跨轮措辞漂移大，
  直接按原文归并会把同一缺口拆成多个簇；
- **双源交叉验证**：同一轮 gap_tag 与约束缺口并存 → `cross_turns` 计数
  （同轮共现 ≠ 同一缺口，优先级仅供参考——F5-2 口径）；
- **闭环跟踪**：`--baseline`（补库前的同名报告）→ 同名缺口占比对比（按
  `kb_version` 对齐），回答"补了是否真的少了"（收敛率）。

零 LLM：建议条目为模板草稿（缺口标签 + 例证 query + 建议问法），正式知识
草稿由运营侧人工撰写——报告只负责把"缺什么"讲清楚。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

# statement 归一（F11-2 兜底键）：全角数字/％→半角，去空白与标点，去词尾语气词。
# 只动词尾不动词中（は/が/の 会出现在复合词里，全局删除会把"入学金"变"入金"）。
_FW_DIGITS = str.maketrans("０１２３４５６７８９％", "0123456789%")
_WS_PUNCT_RE = re.compile(r"[\s。、，．,.!！?？「」『』()（）]+")
_TRAIL_RE = re.compile(r"(です|ます|だ|である|ね|よ)+$")


def _norm_statement(s: str) -> str:
    """约束陈述归一：作 statement 兜底聚合键（保守归一，防过度变形）。"""
    s = str(s or "").strip().translate(_FW_DIGITS)
    prev = None
    while prev != s:
        prev = s
        s = _TRAIL_RE.sub("", _WS_PUNCT_RE.sub("", s))
    return s


def _parse_qu_constraints(raw: Any) -> list:
    """解析 qu_constraints（F11-2，兼容两代格式）。

    新格式：`[{fact_key, statement}]`（gap_telemetry 现行）；旧格式：
    `[statement]` 字符串列表（既有遥测数据）。统一返回
    `[{key, fact_key, statement}]`——key 为聚合键（fact_key 优先）。
    """
    out = []
    for c in raw or []:
        if isinstance(c, dict):
            fk = str(c.get("fact_key") or "").strip()
            stmt = str(c.get("statement") or "").strip()
            if not stmt:
                continue
            key = f"fact:{fk}" if fk else (_norm_statement(stmt) or stmt)
            out.append({"key": key, "fact_key": fk, "statement": stmt})
        else:
            stmt = str(c or "").strip()
            if not stmt:
                continue
            out.append({"key": _norm_statement(stmt) or stmt,
                        "fact_key": "", "statement": stmt})
    return out


def load_telemetry(path: str) -> list:
    """读 jsonl 遥测（坏行跳过，不致命）。"""
    records = []
    with open(Path(path), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                records.append(rec)
    return records


def _is_gap_turn(r: dict) -> bool:
    """该轮是否存在缺口信号（判分缺口字段 / quality_ok=False / 约束缺口）。"""
    return bool(
        r.get("gap_tags")
        or r.get("missing_prereq")
        or r.get("qu_constraints")
        or r.get("quality_ok") is False
        or r.get("defect_type")
    )


def _add_gap(gaps: dict, source: str, key: str, r: dict,
             statement: str = "") -> None:
    """聚合计入一个缺口键。"""
    g = gaps.setdefault(key, {
        "source": source,
        "key": key,
        "turns": 0,
        "sessions": set(),
        "example_queries": [],
        "constraint_statements": [],
        "cross_turns": 0,
    })
    g["turns"] += 1
    if r.get("session_id"):
        g["sessions"].add(r["session_id"])
    q = (r.get("query") or "").strip()
    if q and q not in g["example_queries"] and len(g["example_queries"]) < 3:
        g["example_queries"].append(q)
    # 约束缺口：statement 原文存证（同键不同写法的例证，运营判读用）
    if (statement and statement not in g["constraint_statements"]
            and len(g["constraint_statements"]) < 5):
        g["constraint_statements"].append(statement)


def aggregate(records: list, kb_version: Optional[str] = None) -> dict:
    """聚合缺口报告：gap_tag / qu_constraint / missing_prereq / defect_type 归并。"""
    turns = [r for r in records if isinstance(r, dict)]
    sessions = {r.get("session_id") for r in turns if r.get("session_id")}
    gap_turns = [r for r in turns if _is_gap_turn(r)]

    gaps: dict = {}
    for r in gap_turns:
        tags = [str(t).strip() for t in (r.get("gap_tags") or []) if str(t).strip()]
        qucons = _parse_qu_constraints(r.get("qu_constraints"))
        prereqs = [str(p).strip() for p in (r.get("missing_prereq") or []) if str(p).strip()]
        has_tag, has_stmt = bool(tags), bool(qucons)
        for t in tags:
            _add_gap(gaps, "gap_tag", t, r)
        for p in prereqs:
            _add_gap(gaps, "missing_prereq", p, r)
        for c in qucons:
            _add_gap(gaps, "qu_constraint", c["key"], r, statement=c["statement"])
        if not tags and not qucons and not prereqs and r.get("defect_type"):
            _add_gap(gaps, "defect_type", str(r["defect_type"]), r)
        # 双源交叉：同一轮 gap_tag 与约束缺口并存（同指一处 → 补库优先级更高）
        if has_tag and has_stmt:
            for t in tags:
                if t in gaps:
                    gaps[t]["cross_turns"] += 1

    total_gap_turns = max(1, len(gap_turns))
    out_gaps = []
    for g in sorted(gaps.values(), key=lambda x: (-x["turns"], -len(x["sessions"]))):
        out_gaps.append({
            "source": g["source"],
            "key": g["key"],
            "turns": g["turns"],
            "sessions": len(g["sessions"]),
            "share_of_gap_turns": round(g["turns"] / total_gap_turns, 4),
            "example_queries": g["example_queries"],
            "constraint_statements": g["constraint_statements"],
            "cross_turns": g["cross_turns"],
            "priority": "high" if g["cross_turns"] > 0 else ("normal" if g["turns"] >= 3 else "low"),
            # 建议补什么条目：模板草稿（正式草稿由运营人工撰写）
            "suggested_entry": {
                "question": f"{g['key']}に関する記載",
                "note": "補庫対象候補。例证 query 与约束陈述见上，草稿由运营侧人工撰写。",
                "examples": g["example_queries"],
            },
        })

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "kb_version": kb_version,
        "total_turns": len(turns),
        "total_sessions": len(sessions),
        "gap_turns": len(gap_turns),
        "gap_turn_share": round(len(gap_turns) / max(1, len(turns)), 4),
        # F5-2/F11-2：口径显式注明，防运营高估优先级 / 误读聚合键
        "methodology": {
            "qu_constraint_key": (
                "fact_key 优先（fact: 前缀，M4 对照事实表产出、相对受控）；"
                "无 fact_key 用 statement 归一（去空白/标点/词尾语气词）兜底——"
                "同义异写仍可能分裂成多簇，判读时结合 constraint_statements 合并"),
            "cross_turns": (
                "gap_tag 与约束缺口同轮共现计数——同轮共现 ≠ 同一缺口"
                "（该轮可能问了两个不相干的事），优先级仅供参考"),
        },
        "gaps": out_gaps,
    }


def compare_with_baseline(current: dict, baseline: dict) -> dict:
    """闭环跟踪：补库前后同名缺口占比对比（按 kb_version 对齐）。"""
    def _share_map(report: dict) -> dict:
        return {g["key"]: g["share_of_gap_turns"] for g in report.get("gaps", [])}

    cur, base = _share_map(current), _share_map(baseline)
    improved, worsened, new_gaps, closed = [], [], [], []
    for k, v in cur.items():
        if k not in base:
            new_gaps.append({"key": k, "share": v})
        elif v < base[k]:
            improved.append({"key": k, "before": base[k], "after": v,
                             "delta": round(v - base[k], 4)})
        elif v > base[k]:
            worsened.append({"key": k, "before": base[k], "after": v,
                             "delta": round(v - base[k], 4)})
    for k, v in base.items():
        if k not in cur:
            closed.append({"key": k, "before": v})
    return {
        "baseline_kb_version": baseline.get("kb_version"),
        "current_kb_version": current.get("kb_version"),
        "improved": improved,
        "worsened": worsened,
        "new_gaps": new_gaps,
        "closed": closed,
        # 收敛率：改善+消失的缺口数 / 基线缺口数（回答"补了是否真的少了"）
        "convergence_rate": round(
            (len(improved) + len(closed)) / max(1, len(base)), 4),
    }


def _print_summary(report: dict, comparison: Optional[dict]) -> None:
    """控制台人读摘要。"""
    print("=" * 70)
    print(f"知识缺口报告  kb_version={report.get('kb_version') or '-'}  "
          f"generated_at={report['generated_at']}")
    print(f"总轮次 {report['total_turns']} / 会话 {report['total_sessions']} / "
          f"缺口轮 {report['gap_turns']}（占比 {report['gap_turn_share']:.1%}）")
    print("-" * 70)
    for g in report["gaps"][:15]:
        cross = f" 交叉验证×{g['cross_turns']}" if g["cross_turns"] else ""
        print(f"[{g['priority']:6s}] {g['source']:<15s} {g['key'][:40]:<42s} "
              f"turns={g['turns']:<4d} sessions={g['sessions']:<3d} "
              f"share={g['share_of_gap_turns']:.1%}{cross}")
        for q in g["example_queries"][:2]:
            print(f"          例: {q[:60]}")
    if len(report["gaps"]) > 15:
        print(f"  ...（共 {len(report['gaps'])} 个缺口，完整清单见 JSON）")
    if comparison is not None:
        print("-" * 70)
        print(f"闭环跟踪（vs 基线 kb_version={comparison.get('baseline_kb_version') or '-'}）："
              f"改善 {len(comparison['improved'])} / 恶化 {len(comparison['worsened'])} / "
              f"新增 {len(comparison['new_gaps'])} / 消失 {len(comparison['closed'])}，"
              f"收敛率 {comparison['convergence_rate']:.1%}")
        for it in comparison["improved"][:5]:
            print(f"  ↓ {it['key'][:40]}: {it['before']:.1%} → {it['after']:.1%}")
        for it in comparison["worsened"][:5]:
            print(f"  ↑ {it['key'][:40]}: {it['before']:.1%} → {it['after']:.1%}")
    print("=" * 70)


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(
        description="M10-A 知识缺口报告：聚合 turn_telemetry.jsonl，产出缺口清单与闭环对比")
    parser.add_argument("telemetry", help="turn_telemetry.jsonl 路径")
    parser.add_argument("--baseline", default=None,
                        help="补库前的基线报告 JSON（闭环跟踪用）")
    parser.add_argument("--kb-version", default=None, help="当前知识库版本号（闭环对齐用）")
    parser.add_argument("--out", default=None, help="报告输出 JSON 路径（缺省打印到控制台）")
    args = parser.parse_args(argv)

    records = load_telemetry(args.telemetry)
    report = aggregate(records, kb_version=args.kb_version)

    comparison = None
    if args.baseline:
        with open(Path(args.baseline), "r", encoding="utf-8") as f:
            baseline = json.load(f)
        comparison = compare_with_baseline(report, baseline)
        report["comparison"] = comparison

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"报告已写入 {out_path}")
    _print_summary(report, comparison)
    return 0


if __name__ == "__main__":
    sys.exit(main())