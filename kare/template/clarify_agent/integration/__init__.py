"""integration · core × detection 融合层。

- bridge:       两套数据契约互转（枚举 / 上下文 / 决策 / 结果）
- rules:        detection 规则融入 core 硬门控（DG1 高风险关键词 + 自定义预检）
- adapters:     detection LLM 能力接入 core 插槽（语义检查 / 灰区仲裁 / 回复增强）
- pipeline:     UnifiedClarifyAgent 统一流水线
- input_utils:  JSON 输入解析（utterance + state + other_context）
- config:       配置文件驱动入口（llm/agent/request/probes/dialog 全量入 JSON）
"""
from .adapters import (
    DetectionArbiter,
    DetectionEngine,
    LLMReplyExecutor,
    PRONOUN_HINTS,
    UnifiedDirectExecutor,
    UnifiedMixedExecutor,
    arbiter_llm_from_client,
    bridged_coref_fn,
    classification_to_semantic,
    detection_semantic_llm,
    raw_semantic_llm,
    unified_executors,
)
from .bridge import (
    clarify_decision_to_core,
    context_to_dialog_state,
    decision_to_label,
    dialog_state_to_context,
    history_to_turns,
    label_str_to_decision,
    label_to_decision,
    result_to_clarify_decision,
    risk_float_to_str,
    risk_str_to_float,
    turns_to_history,
)
from .config import (
    AGENT_PARAM_KEYS,
    ConfigError,
    agent_kwargs_from_config,
    build_agent_from_config,
    build_llm_from_config,
    context_from_request,
    dialog_case_from_config,
    load_config,
    probe_context,
)
from .input_utils import (
    STATE_FIELDS,
    VALID_LABELS,
    dialog_state_from_dict,
    load_input_file,
    parsed_to_context,
    parsed_to_dialog_state,
    validate_rule_config,
)
from .pipeline import UnifiedClarifyAgent, build_default_collectors
from .rules import UnifiedHardGate, detection_gate_rules, unified_gate_rules

__all__ = [
    # pipeline
    "UnifiedClarifyAgent",
    "build_default_collectors",
    # rules
    "UnifiedHardGate",
    "unified_gate_rules",
    "detection_gate_rules",
    # adapters
    "DetectionArbiter",
    "DetectionEngine",
    "detection_semantic_llm",
    "raw_semantic_llm",
    "arbiter_llm_from_client",
    "LLMReplyExecutor",
    "UnifiedMixedExecutor",
    "UnifiedDirectExecutor",
    "unified_executors",
    "bridged_coref_fn",
    "classification_to_semantic",
    "PRONOUN_HINTS",
    # bridge
    "label_to_decision",
    "decision_to_label",
    "label_str_to_decision",
    "risk_float_to_str",
    "risk_str_to_float",
    "turns_to_history",
    "history_to_turns",
    "context_to_dialog_state",
    "dialog_state_to_context",
    "clarify_decision_to_core",
    "result_to_clarify_decision",
    # input utils
    "dialog_state_from_dict",
    "load_input_file",
    "validate_rule_config",
    "parsed_to_context",
    "parsed_to_dialog_state",
    "STATE_FIELDS",
    "VALID_LABELS",
    # config
    "ConfigError",
    "load_config",
    "build_llm_from_config",
    "agent_kwargs_from_config",
    "build_agent_from_config",
    "context_from_request",
    "probe_context",
    "dialog_case_from_config",
    "AGENT_PARAM_KEYS",
]