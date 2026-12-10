"""外部评测结果对接（step1' 合成器）：xlsx 读取 → 会话ID关联我方轮级日志 → 合成 step1 同构产物。

场景：多轮对话与评测打分由**外部评测服务**完成（其直接调我方 http_server 的
/api/batch_chat，按 H 列「会话ID」= 请求里的 session_id 对话），评测结果以
excel 下载（每行一通会话）。本模块把外部结果与我方坐席侧轮级日志关联，合成
与原一键评测 pipeline step1（sim_run_all_cli → sim_server._export_xlsx）**同构**
的 episodes/turns 产物，供 step2 根因分析与 step3 报告消费
（eval_pipeline_external 一键串联；或手工 `eval_pipeline --skip-run --input`）。

数据来源与关联：
    - 外部 xlsx「结果明细」sheet：每行一通会话；列含 会话ID/序号/题目ID/试次/
      首问/判据准确率/是否通过/判据明细(JSON)/完整对话/终止原因 等
    - 我方轮级日志（按优先级取用，join 明细落 external_join_report.json）：
      1) datas/http_turn_log/turn_log_YYYYMMDD.jsonl —— http_server 同步埋点
         （debug 与原跑批 turns sheet 的 debug 列同构，P1 之后的新批次全量可用）
      2) datas/turn_telemetry.jsonl —— reasoner 后台遥测（best-effort，字段
         子集；历史批次 / 埋点缺失时降级关联，debug 为部分字段）

字段映射（外部 → 内部 episode，供 step2/3 复用）：
    - 序号 → seq / seed_index（试次视为不同题，保证唯一）
    - 判据准确率×100 → final_score（100=判据全命中；<100 即 badcase）
    - 未命中判据 → problematic_turns（轮次锚定末轮，dimension=判据未命中）
    - 判据明细 → consistency_debug.claims_detail（未命中=status「存在无据可依」，
      text/reason/evidence_snippet 对齐 step2 的消费口径；判据为会话级，
      cs_reply_num 取末轮锚定）
    - 完整对话 + 我方日志 → turns（customer/agent/debug）
    - 题目ID/试次/场景/题型/难度 → persona；题目考察点等 → summary
    - **外部原始行全量（34 列原样）→ episode.external_raw → 导出时追加到
      episodes csv/xlsx 行尾（零信息丢失；step2 badcase csv 原样继承）**

用法（kare 仓库根）：
    python -m examples.tsb_conv.eval_external \
        --input examples/tsb_conv/datas/Kare_bench_eval_xxx.xlsx \
        --out-dir examples/tsb_conv/eval_runs_ext/synth_test

产物（out_dir/）：sim_all_ext_*_episodes.csv + _turns.csv（openpyxl 可用时导出
xlsx，否则 csv 回退——与原 step1 一致）+ external_join_report.json。
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from xml.etree import ElementTree as ET

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples.tsb_conv.sim_server import _export_xlsx

DEFAULT_TURN_LOG_DIR = Path(__file__).resolve().parent / "datas" / "http_turn_log"
DEFAULT_TELEMETRY = Path(__file__).resolve().parent / "datas" / "turn_telemetry.jsonl"

# 外部 xlsx「结果明细」必需列（缺失即报错；其余列容忍缺失）
_REQUIRED_COLS = ["会话ID", "序号", "判据准确率", "判据明细(JSON)", "完整对话"]


# ══════════════════════════════════════════════════════════════════════
# xlsx 读取（openpyxl 优先；缺依赖回退标准库 zip/xml 解析，二者值语义一致）
# ══════════════════════════════════════════════════════════════════════

def _read_xlsx_stdlib(path: Path) -> Dict[str, List[List[str]]]:
    """标准库解析 xlsx：{sheet_name: rows}（仅取值，公式/样式忽略）。

    兼容 sharedStrings 与 inlineStr 两种字符串存储；数字/布尔取存的文本值。
    """
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    z = zipfile.ZipFile(path)
    shared: List[str] = []
    if "xl/sharedStrings.xml" in z.namelist():
        root = ET.fromstring(z.read("xl/sharedStrings.xml"))
        for si in root.findall(f"{{{ns}}}si"):
            shared.append("".join(t.text or "" for t in si.iter(f"{{{ns}}}t")))

    def _col_index(ref: str) -> int:
        col = "".join(c for c in ref if c.isalpha())
        n = 0
        for ch in col:
            n = n * 26 + (ord(ch) - 64)
        return n - 1

    wb = ET.fromstring(z.read("xl/workbook.xml"))
    sheets = [(s.get("name"), i + 1) for i, s in enumerate(wb.find(f"{{{ns}}}sheets"))]
    out: Dict[str, List[List[str]]] = {}
    for name, idx in sheets:
        try:
            data = z.read(f"xl/worksheets/sheet{idx}.xml")
        except KeyError:
            continue
        root = ET.fromstring(data)
        rows: List[List[str]] = []
        for r in root.iter(f"{{{ns}}}row"):
            cells: Dict[int, str] = {}
            for c in r.findall(f"{{{ns}}}c"):
                ref, t = c.get("r"), c.get("t")
                v = c.find(f"{{{ns}}}v")
                if t == "s" and v is not None:
                    val = shared[int(v.text)]
                elif t == "inlineStr":
                    is_el = c.find(f"{{{ns}}}is")
                    val = ("".join(x.text or "" for x in is_el.iter(f"{{{ns}}}t"))
                           if is_el is not None else "")
                elif v is not None:
                    val = v.text or ""
                else:
                    val = ""
                cells[_col_index(ref)] = val
            if cells:
                width = max(cells) + 1
                rows.append([cells.get(i, "") for i in range(width)])
        out[name] = rows
    return out


def _read_xlsx_rows(path: Path) -> List[Dict[str, str]]:
    """xlsx → dict 行列表（首行作表头）。openpyxl 优先，回退标准库。"""
    try:
        import openpyxl  # noqa: F401
        from examples.tsb_conv.eval_pipeline import _load_table_rows
        rows = _load_table_rows(Path(path))
        return [{(k or ""): ("" if v is None else str(v)) for k, v in r.items()} for r in rows]
    except ImportError:
        pass
    sheets = _read_xlsx_stdlib(Path(path))
    if "结果明细" in sheets:
        table = sheets["结果明细"]
    else:
        table = next(iter(sheets.values()), [])
    if not table:
        raise SystemExit(f"xlsx 无数据行: {path}")
    header = table[0]
    return [dict(zip(header, row + [""] * (len(header) - len(row)))) for row in table[1:]]


def load_external_rows(path) -> List[Dict[str, str]]:
    """外部评测结果 xlsx → 行 dict 列表（校验必需列；空值归一为空串）。"""
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"外部评测结果文件不存在: {p}")
    rows = _read_xlsx_rows(p)
    if not rows:
        raise SystemExit(f"外部评测结果无数据行: {p}")
    missing = [c for c in _REQUIRED_COLS if c not in rows[0]]
    if missing:
        raise SystemExit(f"外部评测结果缺必需列 {missing}，实际列: {list(rows[0])}")
    return [{k: (v or "").strip() for k, v in r.items()} for r in rows]


# ══════════════════════════════════════════════════════════════════════
# 完整对话解析：【<角色>・第N轮・HH:MM:SS】…
# 角色标签兼容评测服务新旧两版导出（2026-10-26 起客户轮标签「客户」→「用户」）：
# 客户轮 = 客户/用户/顾客；客服轮 = 客服/坐席/机器人/助手；未知标签行跳过（对齐旧正则行为）
_CUSTOMER_WHO = ("客户", "用户", "顾客")
_AGENT_WHO = ("客服", "坐席", "机器人", "助手")
_CONV_LINE = re.compile(r"【([^【】・]+)・第(\d+)轮・(\d{2}:\d{2}:\d{2})】(.*?)(?=\n【|$)", re.S)


def parse_conversation(text: str) -> List[Dict[str, Any]]:
    """完整对话文本 → [{turn, customer, agent}]（客户第N轮与客服第N轮配对）。

    - 角色标签容错：客户轮认「客户/用户/顾客」，客服轮认「客服/坐席/机器人/助手」
      （评测服务 2026-10-26 起把客户轮标签从「客户」改为「用户」，两种都认）；
    - ###STOP### 等终止标记替换为「（客户结束会话）」，该轮 agent 为空串；
    - 客户轮可有客服未应答（终止轮），客服轮缺失时 agent 为空串。
    """
    turns: Dict[int, Dict[str, Any]] = {}
    for m in _CONV_LINE.finditer(text or ""):
        who, n, _ts, body = m.group(1), int(m.group(2)), m.group(3), (m.group(4) or "").strip()
        if who not in _CUSTOMER_WHO and who not in _AGENT_WHO:
            continue                                  # 未知角色标签：跳过（对齐旧正则行为）
        t = turns.setdefault(n, {"turn": n, "customer": "", "agent": ""})
        if who in _CUSTOMER_WHO:
            t["customer"] = body.replace("###STOP###", "（客户结束会话）")
        else:
            t["agent"] = body
    return [turns[k] for k in sorted(turns)]


# ══════════════════════════════════════════════════════════════════════
# 我方轮级日志加载与 debug 构造
# ══════════════════════════════════════════════════════════════════════

def _iter_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def load_turn_logs(source) -> Dict[str, List[dict]]:
    """turn_log jsonl（目录/文件/路径列表）→ {session_id: [record]}（按 ts 排序）。

    目录展开为目录下全部 turn_log_*.jsonl（跨天批次可整体装载）。
    """
    paths: List[Path] = []
    if source is None:
        pass
    elif isinstance(source, (list, tuple)):
        paths = [Path(p) for p in source]
    else:
        p = Path(source)
        if p.is_dir():
            paths = sorted(p.glob("turn_log_*.jsonl"))
        elif p.exists():
            paths = [p]
    by_sid: Dict[str, List[dict]] = {}
    for path in paths:
        for r in _iter_jsonl(path):
            sid = r.get("session_id")
            if sid:
                by_sid.setdefault(sid, []).append(r)
    for rows in by_sid.values():
        rows.sort(key=lambda r: (r.get("ts") or "", r.get("turn_index") or 0))
    return by_sid


def load_telemetry(path) -> Dict[str, List[dict]]:
    """turn_telemetry.jsonl → {session_id: [record]}（按 turn 排序，去重保尾）。"""
    p = Path(path) if path else DEFAULT_TELEMETRY
    if not p.exists():
        return {}
    by_sid: Dict[str, List[dict]] = {}
    for r in _iter_jsonl(p):
        sid = r.get("session_id")
        if sid:
            by_sid.setdefault(sid, []).append(r)
    for rows in by_sid.values():
        rows.sort(key=lambda r: r.get("turn") or 0)
        seen: Dict[int, dict] = {}
        for r in rows:
            seen[r.get("turn")] = r
        rows[:] = [seen[k] for k in sorted(seen)]
    return by_sid


def _telemetry_debug(t: dict) -> dict:
    """turn_telemetry 行 → 部分 debug dict（对齐 debug_snapshot 的 talker/ctx 键位）。

    遥测是 reasoner 后台任务产物（best-effort），无 reply/guard/merge/card 全量
    字段；能用到的信号：route/quality_ok/coverage/docs_count/ask_count 等。
    原始行整体保留在 "telemetry" 键下供 LLM 侧参考。
    """
    card = {
        "coverage": t.get("coverage"),
        "defect_type": t.get("defect_type"),
        "gap_tags": t.get("gap_tags"),
        "missing_prereq": t.get("missing_prereq"),
    }
    return {
        "talker": {
            "route": t.get("route"),
            "quality_ok": t.get("quality_ok"),
            "meta": {"docs": t.get("docs_count"), "card": card},
        },
        "ctx": {"ask_count": t.get("ask_count"), "persistent": {}},
        "telemetry": t,
    }


def _norm_text(s: str) -> str:
    """对齐比对用文本：压空白。"""
    return re.sub(r"\s+", "", s or "")


def _query_matches(log_query: str, conv_text: str, cap: int = 24) -> bool:
    """日志问句与对话文本前缀互匹配（首 cap 字符，忽略空白差异）。"""
    a, b = _norm_text(log_query)[:cap], _norm_text(conv_text)[:cap]
    return bool(a) and bool(b) and (a == b)


# ══════════════════════════════════════════════════════════════════════
# 关联：外部会话 × 我方日志 → turns（customer/agent/debug）
# ══════════════════════════════════════════════════════════════════════

def join_turns(conv_turns: List[dict], log_rows: Optional[List[dict]],
               log_source: str) -> Tuple[List[dict], dict]:
    """对话轮 × 日志行 → (turns, join_detail)。

    两遍匹配：
    1) 轮次号对位（turn_log 取 turn_index、telemetry 取 turn）+「日志问句 vs
       对话客户文本」前缀比对校验；对位失败的日志行进兜底池；
    2) 未匹配的对话轮在兜底池中按文本寻找（处理轮次编号整体错位的场景）。
    两遍都对不上的轮 debug={}（step2 侧显示为无 debug 信息）。
    """
    detail = {"log_source": log_source, "log_turns": 0, "matched": 0,
              "text_mismatch": 0, "missing_in_log": 0, "shifted": 0}
    if not log_rows:
        detail["missing_in_log"] = len(conv_turns)
        return [{**t, "debug": {}} for t in conv_turns], detail

    turn_key = "turn_index" if log_source == "turn_log" else "turn"
    conv_turn_nos = {t["turn"] for t in conv_turns}
    by_turn: Dict[int, dict] = {}
    pool: List[dict] = []                                  # 兜底池：重复轮 / 非对话轮 / 对位失败
    for r in log_rows:
        n = r.get(turn_key)
        try:
            n = int(n) if n is not None else None
        except (TypeError, ValueError):
            n = None
        if n is None:
            continue
        if n in by_turn or n not in conv_turn_nos:
            pool.append(r)                                 # 同轮多次调用（外部重试）或多余轮
        else:
            by_turn[n] = r
    detail["log_turns"] = len(by_turn) + len(pool)

    turns: List[dict] = []
    matched_row: Dict[int, dict] = {}                      # conv turn → log row
    pending: List[dict] = []                               # 对位失败的对话轮，进第二遍
    for t in conv_turns:
        row = by_turn.get(t["turn"])
        if row is not None and not _query_matches(
                row.get("user_input") or row.get("query") or "", t["customer"]):
            pool.append(row)                               # 轮次对位但文本不符 → 兜底池
            row = None
            detail["text_mismatch"] += 1
        if row is not None:
            matched_row[t["turn"]] = row
        else:
            pending.append(t)

    # 第二遍：兜底池按文本匹配（按对话轮顺序，池顺序扫描，命中即出池）
    for t in pending:
        for cand in pool:
            if _query_matches(cand.get("user_input") or cand.get("query") or "",
                              t["customer"]):
                matched_row[t["turn"]] = cand
                pool.remove(cand)
                detail["shifted"] += 1
                break

    for t in conv_turns:
        row = matched_row.get(t["turn"])
        if row is not None:
            debug = row.get("debug") if log_source == "turn_log" else _telemetry_debug(row)
            # timed_out：http 层超时轮标记（duration 未知，时延统计单列右删失）
            turns.append({**t, "debug": debug or {},
                          "timed_out": bool(row.get("timed_out")) if log_source == "turn_log" else False})
            detail["matched"] += 1
        else:
            turns.append({**t, "debug": {}, "timed_out": False})
            detail["missing_in_log"] += 1
    return turns, detail


# ══════════════════════════════════════════════════════════════════════
# 外部行 → 内部 episode（_episode_full 兼容格式，可被 _collect_*_rows 消费）
# ══════════════════════════════════════════════════════════════════════

def _to_float(v: Any) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _to_int(v: Any) -> Optional[int]:
    try:
        return int(str(v).strip())
    except (TypeError, ValueError):
        return None


def _parse_criteria(row: Dict[str, str]) -> List[dict]:
    """判据明细(JSON) → list（容忍缺失/坏 JSON）。"""
    raw = row.get("判据明细(JSON)") or ""
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, list) else []
    except json.JSONDecodeError:
        return []


def _parse_pass(v: Any) -> Optional[bool]:
    """「是否通过」列 → bool（是=通过 / 否=否决；其余视为未知）。"""
    s = str(v or "").strip()
    if s in ("是", "通过", "yes", "true", "True"):
        return True
    if s in ("否", "不通过", "no", "false", "False"):
        return False
    return None


def _parse_json_field(raw: Any):
    """宽容 JSON 字段解析（复盘审查等；空/坏 JSON 返回 None）。"""
    try:
        obj = json.loads(raw) if str(raw or "").strip() else None
        return obj if isinstance(obj, (dict, list)) else None
    except json.JSONDecodeError:
        return None


def build_episode(row: Dict[str, str], turns: List[dict], join_detail: dict) -> dict:
    """外部结果行 + 关联 turns → 内部 episode dict。

    评分语义：final_score = 判据准确率×100（100=判据全命中）；未命中判据即
    badcase（score<100）。试次视为不同题：seq/seed_index 用全局唯一「序号」。
    """
    seq = _to_int(row.get("序号"))
    criteria = _parse_criteria(row)
    hit_n = sum(1 for c in criteria if c.get("命中"))
    total_n = len(criteria)
    if not criteria:                       # 判据明细缺失 → 退回计数控件
        hit_n = _to_int(row.get("命中判据数")) or 0
        total_n = _to_int(row.get("判据总数")) or 0
    acc = _to_float(row.get("判据准确率"))
    if acc is None:
        acc = (hit_n / total_n) if total_n else None
    score = round(acc * 100, 2) if acc is not None else None

    # 判据为会话级（无轮次锚点）：未命中判据锚定末个坐席轮——供 step2 的
    # focus/规则引擎有定位锚，LLM 可结合完整对话自行修正归因。
    anchor = max((t["turn"] for t in turns if t.get("agent")), default=None)
    if anchor is None:
        anchor = _to_int(row.get("客服发言轮数"))

    problems = [{
        "turn_id": anchor,
        "dimension": "判据未命中",
        "detail": (f"判据{c.get('序号')}「{c.get('中文') or (c.get('判据') or '')[:60]}」未命中"
                   f"｜裁判理由：{(c.get('裁判理由') or '')[:200]}"
                   f"｜依据：{c.get('依据出处') or ''}"),
    } for c in criteria if not c.get("命中")]

    claims = [{
        "cs_reply_num": (anchor if not c.get("命中") else None),
        "status": "存在无据可依" if not c.get("命中") else "完全有据可依",
        "text": c.get("中文") or (c.get("判据") or "")[:80],
        "reason": (f"{(c.get('裁判理由') or '')[:300]}"
                   f"（判据为会话级，轮次为末轮锚定；依据类型：{c.get('依据类型') or ''}，"
                   f"出处：{c.get('依据出处') or ''}）"),
        "evidence_snippet": (c.get("依据原文") or "")[:300],
    } for c in criteria]
    consistency = {
        "status": "存在无据可依" if problems else "完全有据可依",
        "score": score,
        "final_status": row.get("是否通过") or "",
        "knowledge_source": "外部评测判据核验",
        "claims_detail": claims,
    } if criteria else {}

    persona = (f"{row.get('题目ID') or ''}·试次{row.get('试次') or '?'}"
               f"·{row.get('场景') or ''}{row.get('题型') or ''}{row.get('难度') or ''}")
    summary = "｜".join(x for x in [
        f"是否通过：{row.get('是否通过')}" if row.get("是否通过") else "",
        f"命中判据 {hit_n}/{len(criteria)}" if criteria else "",
        (f"客服/客户轮数 {row.get('客服发言轮数')}/{row.get('客户发言轮数')}"
         if row.get("客服发言轮数") else ""),
        f"耗时 {row.get('对话耗时(秒)')}s" if row.get("对话耗时(秒)") else "",
        (f"⚠️ 客服错误数 {row.get('客服错误数')}" if (row.get('客服错误数') or '0').strip() not in ("", "0") else ""),
        (f"⚠️ 用户模拟器错误数 {row.get('用户模拟器错误数')}"
         if (row.get('用户模拟器错误数') or '0').strip() not in ("", "0") else ""),
        (f"题目考察点：{row.get('题目考察点')[:400]}"
         if row.get("题目考察点") else ""),
    ] if x)

    ev = {
        "final_score": score,
        "dimension_scores": {},          # 外部无维度分；维度语义由判据明细承担
        "confidence": None,
        "summary": summary,
        "problematic_turns": problems,
        "consistency_debug": consistency,
    }
    return {
        "seq": seq,
        "seed_index": seq,               # 试次视为不同题：全局唯一序号
        "first_query": row.get("首问") or "",
        "persona": persona,
        "terminated": True,
        "truncated": False,
        "end_reason": (f"{row.get('终止原因') or ''}（{row.get('终止原因说明') or ''}）").strip("（）"),
        "turns": turns,
        "session": {"session_id": row.get("会话ID") or ""},
        "eval": ev,
        "error": None,
        "join": join_detail,             # 附加信息：导出时忽略，关联报告用
        # 附加信息：判据金标准等外部原始数据（导出/归一化时忽略，
        # 供 eval_pipeline_external 的判据制分析 prompt 与双指标统计使用）
        "external": {
            "criteria": criteria,
            "passed": _parse_pass(row.get("是否通过")),
            "criteria_hit": hit_n,
            "criteria_total": total_n,
            "题目ID": row.get("题目ID") or "",
            "试次": row.get("试次") or "",
            "场景": row.get("场景") or "",
            "题型": row.get("题型") or "",
            "难度": row.get("难度") or "",
            "场景说明": row.get("场景说明") or "",
            "题型说明": row.get("题型说明") or "",
            "难度说明": row.get("难度说明") or "",
            "题目考察点": row.get("题目考察点") or "",
            "判据结果": row.get("判据结果") or "",
            "是否通过": row.get("是否通过") or "",
            "终止原因": row.get("终止原因") or "",
            "客服错误数": _to_int(row.get("客服错误数")),
            "用户模拟器错误数": _to_int(row.get("用户模拟器错误数")),
            "对话耗时秒": _to_float(row.get("对话耗时(秒)")),
            "复盘审查状态": row.get("复盘审查状态") or "",
            "复盘审查": _parse_json_field(row.get("复盘审查(JSON)")),
            # 追溯与甄别字段（step2 概要行 / 批次统计用；值常量时静默）
            "会话ID": row.get("会话ID") or "",
            "评测后题目被修改": row.get("评测后题目被修改") or "",
            "用户模拟器模型": row.get("用户模拟器模型") or "",
        },
        # 外部 xlsx 原始行全量（原列名原值）——归一化/external 字典都只挑了部分
        # 字段，这里整行保留，导出时追加到 episodes 产物行尾（零信息丢失）
        "external_raw": dict(row),
    }


# ══════════════════════════════════════════════════════════════════════
# 主入口：外部 xlsx + 我方日志 → episodes/turns 产物
# ══════════════════════════════════════════════════════════════════════

def build_results(xlsx_path, turn_log_source=None,
                  telemetry_path=None) -> Tuple[List[dict], dict]:
    """外部结果 + 我方日志 → (results, join_report)。

    join_report：{eval_id, input, sessions: [{seq, session_id, log_source,
    matched/log_turns/…}], summary: {按源分布/关联率}}。
    """
    rows = load_external_rows(xlsx_path)
    turn_logs = load_turn_logs(turn_log_source)
    telemetry = load_telemetry(telemetry_path)

    results: List[dict] = []
    sessions: List[dict] = []
    for row in rows:
        sid = row.get("会话ID") or ""
        conv = parse_conversation(row.get("完整对话") or "")
        if sid in turn_logs:
            turns, detail = join_turns(conv, turn_logs[sid], "turn_log")
        elif sid in telemetry:
            turns, detail = join_turns(conv, telemetry[sid], "telemetry")
        else:
            turns, detail = join_turns(conv, None, "none")
        detail["session_id"] = sid
        detail["seq"] = _to_int(row.get("序号"))
        detail["conv_turns"] = len(conv)
        # http 层超时轮计数（会话内 timed_out=True 的日志行；超时轮 turn_index 为空、
        # 不参与轮级关联，在这里整会话汇总 → 时延统计的右删失口径数据源）
        if sid in turn_logs:
            detail["timed_out_turns"] = sum(
                1 for r in turn_logs[sid] if r.get("timed_out"))
        sessions.append(detail)
        results.append(build_episode(row, turns, detail))

    by_source: Dict[str, int] = {}
    for s in sessions:
        by_source[s["log_source"]] = by_source.get(s["log_source"], 0) + 1
    n_matched = sum(s["matched"] for s in sessions)
    n_conv = sum(s["conv_turns"] for s in sessions) or 1
    join_report = {
        "eval_id": rows[0].get("评测ID") if rows else "",
        "eval_time": rows[0].get("评测时间") if rows else "",
        "input": str(xlsx_path),
        "sessions": sessions,
        "summary": {
            "n_sessions": len(sessions),
            "by_log_source": by_source,
            "turn_match_rate": round(n_matched / n_conv, 4),
            "matched_turns": n_matched,
            "total_conv_turns": n_conv,
        },
    }
    return results, join_report


def export_artifacts(results: List[dict], out_dir, tag: str = "ext") -> Path:
    """合成产物导出（复用 sim_server._export_xlsx：xlsx 优先、csv 回退），
    尾部追加外部原始列（零信息丢失，见 _append_external_columns）。"""
    batch_path = _export_xlsx(tag, results, out_dir=Path(out_dir))
    try:
        _append_external_columns(batch_path, results)
    except Exception as e:  # noqa: BLE001 - 追加失败不废掉主产物
        print(f"[导出] ⚠️ 外部原始列追加失败（{e}），主产物保留", flush=True)
    return batch_path


def _append_external_columns(batch_path: Path, results: List[dict]) -> None:
    """episodes 产物尾部追加外部评测 xlsx 的**全部原始列**（零信息丢失）。

    sim_server 导出的是内部归一化 schema（固定 15 列），外部原始标注
    （评测ID/会话ID/说明列/判据明细 JSON/复盘审查 JSON/完整对话原文等 34 列）
    原本仅存活在内存 external 字典——落盘即丢。这里按外部 xlsx 原列名原列序
    追加到 episodes csv/xlsx 行尾：step2 的 badcase csv（原样继承 episodes
    全部列）与任何下游消费方都能拿到全量外部信息。turns 表不加（外部为
    会话级标注，轮表无对应行）。
    """
    raw_by_seq = {str(r.get("seq")): (r.get("external_raw") or {}) for r in results}
    cols: List[str] = []
    for r in results:
        for k in (r.get("external_raw") or {}):
            if k not in cols:
                cols.append(k)
    if not cols:
        return
    if batch_path.suffix == ".csv":
        csv.field_size_limit(min(sys.maxsize, 2 ** 31 - 1))
        with open(batch_path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            base_fields = list(reader.fieldnames or [])
            rows = list(reader)
        if not rows or not base_fields:
            return
        with open(batch_path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=base_fields + cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                raw = raw_by_seq.get(str(r.get("seq") or "")) or {}
                w.writerow({**r, **{c: raw.get(c, "") for c in cols}})
    else:  # xlsx（openpyxl 可用时 sim_server 走 xlsx 导出）
        import openpyxl
        wb = openpyxl.load_workbook(batch_path)
        ws = wb["episodes"]
        header = [c.value for c in ws[1]]
        seq_col = header.index("seq") + 1
        for j, c in enumerate(cols, start=len(header) + 1):
            ws.cell(row=1, column=j, value=c)
        for i in range(2, ws.max_row + 1):
            raw = raw_by_seq.get(str(ws.cell(row=i, column=seq_col).value)) or {}
            for j, c in enumerate(cols, start=len(header) + 1):
                v = str(raw.get(c, "") or "")
                ws.cell(row=i, column=j, value=v[:32000])   # xlsx 单元格上限 32767
        wb.save(batch_path)


def _print_join_report(join_report: dict) -> None:
    s = join_report["summary"]
    print(f"[关联] 会话 {s['n_sessions']} 通：来源分布 {s['by_log_source']}，"
          f"轮级关联 {s['matched_turns']}/{s['total_conv_turns']}"
          f"（{s['turn_match_rate']:.0%}）", flush=True)
    for d in join_report["sessions"]:
        flag = "" if d["log_source"] != "none" else "  ← ⚠️ 我方日志缺失，debug 为空"
        print(f"  - seq={d.get('seq')} {d.get('session_id')}: {d['log_source']}"
              f" 对话{d['conv_turns']}轮/日志{d['log_turns']}轮"
              f" 匹配{d['matched']}（错位兜底 {d['shifted']}"
              f" 文本不符 {d['text_mismatch']}）{flag}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="外部评测结果对接：xlsx + 我方轮级日志 → 合成 step1 同构产物")
    parser.add_argument("--input", required=True, help="外部评测结果 xlsx 路径")
    parser.add_argument("--turn-log", default=str(DEFAULT_TURN_LOG_DIR),
                        help="我方 turn_log 目录/文件（http_server 埋点；缺省 datas/http_turn_log）")
    parser.add_argument("--telemetry", default=str(DEFAULT_TELEMETRY),
                        help="降级关联源 turn_telemetry.jsonl 路径")
    parser.add_argument("--out-dir", default="examples/tsb_conv/eval_runs_ext",
                        help="产物输出目录")
    parser.add_argument("--tag", default="ext", help="产物文件名 tag")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results, join_report = build_results(args.input, args.turn_log, args.telemetry)
    path = export_artifacts(results, out_dir, tag=args.tag)
    (out_dir / "external_join_report.json").write_text(
        json.dumps(join_report, ensure_ascii=False, indent=2), encoding="utf-8")

    _print_join_report(join_report)
    print(f"完成 {len(results)} 通 → {path}", flush=True)
    print(f"关联报告: {out_dir / 'external_join_report.json'}", flush=True)


if __name__ == "__main__":
    main()