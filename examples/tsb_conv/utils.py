"""TSB 业务通用工具（从 reasoner 提取，被 FactsStateTask / MilestoneTask / InferTask 等共用）。

设计：只放**跨任务复用**的纯函数（不感知 ReasonerTask / SessionContext），
任务独占逻辑留在各自模块（如 facts.py 的 apply_fact_ops）。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def load_prompt(path: str) -> str:
    """读 prompt 文件，`{{`→`{`（兼容 jinja 转义风格；与 reasoner._load_prompt 同语义）。

    供新增独立模块（query_understanding / consistency_review 等）共用，
    避免它们反向依赖 reasoner.py（reasoner 要 import 它们，防循环导入）。
    """
    with open(Path(path), "r", encoding="utf-8") as f:
        content = f.read()
    return content.replace("{{", "{").replace("}}", "}")


def state_json(items: list, key: str) -> str:
    """把状态列表序列化为 prompt 注入的 JSON（id 即 key/facet，稳定身份）。"""
    return json.dumps(items, ensure_ascii=False) if items else "（なし）"


def contains_with_num_boundary(needle: str, haystack: str) -> bool:
    """子串包含判定（带数字边界，F8/F11-3 共用）。

    needle 出现在 haystack 中，且**数字边缘的相邻字符不能还是数字**——
    "5" 不再命中 "155歳" 的一部分（纯文字巧合、非数值相等）。非数字边缘
    （假名/汉字等 CJK 无词边界概念）保持原样包含判定。
    """
    n, h = str(needle or ""), str(haystack or "")
    if not n or not h:
        return False
    first_digit, last_digit = n[0].isdigit(), n[-1].isdigit()
    start = 0
    while True:
        i = h.find(n, start)
        if i < 0:
            return False
        left_ok = not (first_digit and i > 0 and h[i - 1].isdigit())
        right_ok = not (last_digit and i + len(n) < len(h) and h[i + len(n)].isdigit())
        if left_ok and right_ok:
            return True
        start = i + 1


def extract_json(text: str) -> Any:
    """从 LLM 输出提取 JSON（兼容 markdown 围栏、前后多余文字）。"""
    text = (text or "").strip()
    if text.startswith("{"):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except json.JSONDecodeError:
            pass
    return None


# 语义缓存 generated 条目 content 的「答案 + 适用条件」分隔符：写侧（SemanticCacheTask）
# 拼接、读侧（Talker _branch_gen）切分。条件定义见 prompts/reasoner/semantic_cache_gen_v1.md。
ANSWER_CONDITION_SEP = "__condition__"


def join_answer_condition(answer: str, condition: str) -> str:
    """预生成答案 + 适用条件 → 缓存 content（`答案__condition__条件`）。

    条件为空时仍拼分隔符（content 形如 `答案__condition__`），保证读侧切分口径统一。
    """
    return f"{answer}{ANSWER_CONDITION_SEP}{condition or ''}"


def split_answer_condition(content: str) -> tuple:
    """缓存 content → (真答案, 适用条件)。

    按**最后**一个分隔符切分（答案正文若恰好含字面分隔符也能还原）；无分隔符（改造前
    已入缓存的旧条目 / global 缓存条目）→ 条件为空串，content 原样返回。
    """
    text = content or ""
    if ANSWER_CONDITION_SEP in text:
        answer, _, condition = text.rpartition(ANSWER_CONDITION_SEP)
        return answer, condition.strip()
    return text, ""


def format_history(history: tuple) -> str:
    """把 ctx.history（Turn 列表）格式化为 お客様/オペレーター 交替文本。"""
    lines = []
    for t in history:
        if t.user_message is not None:
            lines.append(f"お客様：{t.user_message.content}")
        if t.assistant_message is not None:
            lines.append(f"オペレーター：{t.assistant_message.content}")
    return "\n".join(lines)


def coerce_state_ops(turn: int, data: Any) -> dict:
    """把 LLM 的状态操作 JSON 规整为 {section: {add/update/delete/resolve}}，缺省为空操作。

    通用处理任意 section（facts / pending / milestones / covered_topics / reflection_notes /
    inferred）。`resolve` 供反思笔记（reflection）标记解决用，其他任务忽略。
    调用方按需取 `ops.get("facts")` / `ops.get("pending")` 等 subsection。
    """
    if not isinstance(data, dict):
        return {}
    out = {}
    for section, ops in data.items():
        if not isinstance(ops, dict):
            continue
        out[section] = {
            "add": ops.get("add") or [],
            "update": ops.get("update") or [],
            "delete": ops.get("delete") or [],
            "resolve": ops.get("resolve") or [],
        }
    return out