"""统一输入解析：JSON 文件 / dict → DialogState / InputContext。

沿用 detection main.py 的输入契约（utterance + state + other_context），
供 demo_detection.py / demo_unified.py / evaluate.py 共用。
"""
from __future__ import annotations

import json
from copy import deepcopy
from typing import Any, Optional

from ..core.types import InputContext
from ..detection.labels import ClarifyLabel, DialogState
from .bridge import dialog_state_to_context

STATE_FIELDS = {
    "history", "intent", "slots", "required_slots", "candidate_entities",
    "system_facts", "confirmed", "risk_level", "last_agent_question",
    "rule_config",
}

VALID_LABELS = {label.value for label in ClarifyLabel}


def validate_rule_config(cfg: Any) -> None:
    """校验 rule_config 合法性，发现错误直接抛 ValueError。

    * pre_check 每条规则必须含 patterns（非空字符串列表）
    * pre_check 每条规则的 label 必须是有效的 ClarifyLabel
    * low_confidence_threshold 必须是 0–1 之间的数字
    * high_risk_words 必须是字符串列表
    """
    if not isinstance(cfg, dict):
        raise ValueError(f"rule_config 必须是对象，实际类型: {type(cfg).__name__}")

    for i, rule in enumerate(cfg.get("pre_check", [])):
        if not isinstance(rule, dict):
            raise ValueError(
                f"rule_config.pre_check[{i}] 必须是对象，实际: {type(rule).__name__}"
            )

        patterns = rule.get("patterns", [])
        if (
            not isinstance(patterns, list)
            or not patterns
            or not all(isinstance(p, str) for p in patterns)
        ):
            raise ValueError(
                f"rule_config.pre_check[{i}] 缺少有效的 patterns（非空字符串列表）"
            )

        label = rule.get("label", "")
        if label not in VALID_LABELS:
            raise ValueError(
                f"rule_config.pre_check[{i}] label 无效: '{label}'，"
                f"可选: {sorted(VALID_LABELS)}"
            )

        conf = rule.get("confidence")
        if conf is not None:
            try:
                fconf = float(conf)
                if not 0 <= fconf <= 1:
                    raise ValueError
            except (ValueError, TypeError):
                raise ValueError(
                    f"rule_config.pre_check[{i}] confidence 必须是 0-1 之间的数字"
                )

    threshold = cfg.get("low_confidence_threshold")
    if threshold is not None:
        try:
            t = float(threshold)
            if not 0 <= t <= 1:
                raise ValueError
        except (ValueError, TypeError):
            raise ValueError("rule_config.low_confidence_threshold 必须是 0-1 之间的数字")

    high_words = cfg.get("high_risk_words")
    if high_words is not None:
        if not isinstance(high_words, list) or not all(
            isinstance(w, str) for w in high_words
        ):
            raise ValueError("rule_config.high_risk_words 必须是字符串列表")


def dialog_state_from_dict(d: Optional[dict]) -> DialogState:
    """从 JSON dict 构造 DialogState（字段与 DialogState 一一对应）。"""
    state = DialogState()
    if not d:
        return state

    for field in STATE_FIELDS:
        if field in d:
            setattr(state, field, deepcopy(d[field]))

    if not isinstance(state.slots, dict):
        state.slots = {}
    if not isinstance(state.required_slots, list):
        state.required_slots = []
    if not isinstance(state.candidate_entities, list):
        state.candidate_entities = []
    if not isinstance(state.system_facts, dict):
        state.system_facts = {}
    if not isinstance(state.history, list):
        state.history = []
    if not isinstance(state.rule_config, dict):
        state.rule_config = {}
    return state


def load_input_file(path: str) -> dict:
    """从 JSON 文件加载统一输入。

    格式（顶层对象）::

        {
          "utterance": "把那个订单退了",          # 必填
          "state": { ...DialogState 字段... },     # 可选
          "other_context": { "session_id": ... }   # 可选，注入 system_facts
        }
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if not isinstance(raw, dict):
        raise ValueError(f"输入文件必须为 JSON 对象，实际类型: {type(raw).__name__}")

    utterance = raw.get("utterance")
    if not utterance or not isinstance(utterance, str):
        raise ValueError("JSON 中必须提供 'utterance' 字段（字符串类型）")

    state_dict = raw.get("state", {})
    if isinstance(state_dict, dict) and "rule_config" in state_dict:
        validate_rule_config(state_dict["rule_config"])

    return {
        "utterance": utterance,
        "state": state_dict if isinstance(state_dict, dict) else {},
        "other_context": raw.get("other_context", {}) or {},
    }


def parsed_to_context(parsed: dict, trace_id: str = "") -> InputContext:
    """load_input_file 的返回值 → core InputContext（走统一流水线用）。"""
    state = dialog_state_from_dict(parsed.get("state"))
    other = parsed.get("other_context") or {}
    if isinstance(other, dict):
        for k, v in other.items():
            state.system_facts.setdefault(k, v)
    return dialog_state_to_context(
        parsed["utterance"], state, other_context=None, trace_id=trace_id
    )


def parsed_to_dialog_state(parsed: dict) -> tuple[str, DialogState]:
    """load_input_file 的返回值 → (latest, DialogState)（走 detection 流水线用）。"""
    state = dialog_state_from_dict(parsed.get("state"))
    other = parsed.get("other_context") or {}
    if isinstance(other, dict):
        for k, v in other.items():
            state.system_facts.setdefault(k, v)
    return parsed["utterance"], state