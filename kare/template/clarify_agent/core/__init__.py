"""澄清决策智能体包入口。

对外统一出口：使用方只需 from clarify_agent import ClarifyAgent 即可。
"""
from .agent import ClarifyAgent
from .arbiter import LLMArbiter
from .collectors import (
    AffectCollector,
    BaseCollector,
    CorefCollector,
    ExtrasCollector,
    FactsCollector,
    NLUCollector,
    SchemaCollector,
    SemanticCheckCollector,
    default_collectors,
    gather_features,
)
from .executors import (
    BaseExecutor,
    ConfirmExecutor,
    DirectExecutor,
    FollowupExecutor,
    MixedExecutor,
    default_executors,
)
from .gate import (
    COREF_CANDIDATE_DIFF,
    HIGH_RISK_ACTIONS,
    NLU_LOW_CONF,
    GateRule,
    HardGate,
    default_gate_rules,
)
from .scorer import (
    DEFAULT_W_CONFIRM,
    DEFAULT_W_FOLLOWUP,
    DualChannelScorer,
    ScoreConfig,
    decide_by_threshold,
    extract_signals,
    is_gray,
)
from .semantic import DEFAULT_SEMANTIC, SemanticCheckSkill
from .types import (
    AgentResult,
    Decision,
    DecisionType,
    FeaturePacket,
    GateResult,
    InputContext,
    Turn,
)
from .utils import maybe_await, num, sigmoid

__all__ = [
    # ---------- 主流程 ----------
    "ClarifyAgent",

    # ---------- 基础类型 ----------
    "AgentResult",
    "Decision",
    "DecisionType",
    "FeaturePacket",
    "GateResult",
    "InputContext",
    "Turn",

    # ---------- 特征采集 ----------
    "BaseCollector",
    "NLUCollector",
    "CorefCollector",
    "AffectCollector",
    "SchemaCollector",
    "FactsCollector",
    "ExtrasCollector",
    "SemanticCheckCollector",
    "default_collectors",
    "gather_features",

    # ---------- 硬规则门控 ----------
    "HardGate",
    "GateRule",
    "default_gate_rules",
    "HIGH_RISK_ACTIONS",
    "COREF_CANDIDATE_DIFF",
    "NLU_LOW_CONF",

    # ---------- 双通道评分 ----------
    "DualChannelScorer",
    "ScoreConfig",
    "DEFAULT_W_FOLLOWUP",
    "DEFAULT_W_CONFIRM",
    "extract_signals",
    "is_gray",
    "decide_by_threshold",

    # ---------- LLM 灰区仲裁 ----------
    "LLMArbiter",

    # ---------- LLM 语义检查 Skill ----------
    "SemanticCheckSkill",
    "DEFAULT_SEMANTIC",

    # ---------- 决策执行器 ----------
    "BaseExecutor",
    "FollowupExecutor",
    "ConfirmExecutor",
    "MixedExecutor",
    "DirectExecutor",
    "default_executors",

    # ---------- 通用工具 ----------
    "num",
    "sigmoid",
    "maybe_await",
]