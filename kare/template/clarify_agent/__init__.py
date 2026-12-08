"""ClarifyAgent · 多轮对话澄清决策智能体（合并版）。

本包由两个原始项目融合而成：

- ``clarify_agent.core``        —— 确定性决策框架：硬规则门控 + 双通道评分 +
                                   LLM 灰区仲裁 + 决策执行器（异步、可无 LLM 运行）
- ``clarify_agent.detection``   —— LLM 澄清策略判别器：ClarifyClassifier +
                                   RuleGuard + ReplyGenerator（同步、需 LLM/Mock）
- ``clarify_agent.integration`` —— 融合层：类型桥接 + 适配器 + UnifiedClarifyAgent

最常用的三个入口::

    from clarify_agent import ClarifyAgent          # core 框架（向后兼容）
    from clarify_agent import UnifiedClarifyAgent   # 融合统一体（推荐）
    from clarify_agent.detection import ClarifyAgent as DetectionAgent  # 纯 detection

快速上手见仓库根目录 README.md。
"""
# ---- core：确定性框架（向后兼容 from clarify_agent import ClarifyAgent）----
from .core import (  # noqa: F401
    AgentResult,
    BaseCollector,
    ClarifyAgent,
    CorefCollector,
    Decision,
    DecisionType,
    DualChannelScorer,
    FeaturePacket,
    GateResult,
    GateRule,
    HIGH_RISK_ACTIONS,
    HardGate,
    InputContext,
    LLMArbiter,
    ScoreConfig,
    SemanticCheckSkill,
    Turn,
    default_collectors,
    default_executors,
    default_gate_rules,
    gather_features,
)
from .core import ClarifyAgent as CoreClarifyAgent  # noqa: F401  (显式别名)

# ---- detection：LLM 判别器 ----
from . import detection  # noqa: F401
from .detection import (  # noqa: F401
    ClarifyDecision,
    ClarifyLabel,
    DialogState,
    DialogStateTracker,
    LLMClient,
    MockLLMClient,
    OpenAIClient,
    ReplyGenerator,
    RuleGuard,
)
from .detection import ClarifyAgent as DetectionClarifyAgent  # noqa: F401

# ---- integration：融合层 ----
from . import integration  # noqa: F401
from .integration import (  # noqa: F401
    DetectionArbiter,
    UnifiedClarifyAgent,
    UnifiedHardGate,
    context_to_dialog_state,
    decision_to_label,
    dialog_state_to_context,
    label_to_decision,
    load_input_file,
    result_to_clarify_decision,
    unified_gate_rules,
)

__version__ = "0.3.0"

__all__ = [
    # core
    "ClarifyAgent",
    "CoreClarifyAgent",
    "AgentResult",
    "Decision",
    "DecisionType",
    "FeaturePacket",
    "GateResult",
    "GateRule",
    "HardGate",
    "InputContext",
    "Turn",
    "LLMArbiter",
    "DualChannelScorer",
    "ScoreConfig",
    "SemanticCheckSkill",
    "BaseCollector",
    "CorefCollector",
    "HIGH_RISK_ACTIONS",
    "default_collectors",
    "default_executors",
    "default_gate_rules",
    "gather_features",
    # detection
    "detection",
    "DetectionClarifyAgent",
    "ClarifyDecision",
    "ClarifyLabel",
    "DialogState",
    "DialogStateTracker",
    "LLMClient",
    "MockLLMClient",
    "OpenAIClient",
    "ReplyGenerator",
    "RuleGuard",
    # integration
    "integration",
    "UnifiedClarifyAgent",
    "DetectionArbiter",
    "UnifiedHardGate",
    "dialog_state_to_context",
    "context_to_dialog_state",
    "label_to_decision",
    "decision_to_label",
    "load_input_file",
    "result_to_clarify_decision",
    "unified_gate_rules",
    "__version__",
]