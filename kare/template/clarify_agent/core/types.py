"""基础数据类型：贯穿各模块的纯数据结构。"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class DecisionType(str, Enum):
    FOLLOWUP   = "追问"
    CONFIRM    = "反问"
    MIXED      = "混合"
    NO_CLARIFY = "不澄清"


@dataclass
class Turn:
    role: str
    text: str
    ts: float = 0.0


@dataclass
class InputContext:
    """输入：U_t + 历史 + 状态 + 画像"""
    utterance: str
    history: list[Turn] = field(default_factory=list)
    state: dict[str, Any] = field(default_factory=dict)     # DST / 对话状态
    profile: dict[str, Any] = field(default_factory=dict)   # 用户画像
    trace_id: str = ""


@dataclass
class FeaturePacket:
    """并行特征采集的汇聚包"""
    nlu: dict[str, Any] = field(default_factory=dict)
    coref: dict[str, Any] = field(default_factory=dict)
    affect: dict[str, Any] = field(default_factory=dict)
    schema: dict[str, Any] = field(default_factory=dict)
    facts: dict[str, Any] = field(default_factory=dict)
    semantic: dict[str, Any] = field(default_factory=dict)   # 新增：LLM 语义检查结果
    extras: dict[str, Any] = field(default_factory=dict)
    latency_ms: dict[str, float] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def to_summary(self) -> dict:
        return {
            "nlu": self.nlu, "coref": self.coref, "affect": self.affect,
            "schema": self.schema, "facts": self.facts, "semantic": self.semantic,
        }


@dataclass
class GateResult:
    hit: bool = False
    decision: Optional[DecisionType] = None
    rule_id: str = ""
    kind: str = ""
    reason: str = ""


@dataclass
class Decision:
    type: DecisionType
    payload: dict = field(default_factory=dict)
    source: str = ""          # gate / threshold / llm / threshold_fallback
    reason: str = ""
    confidence: float = 0.0


@dataclass
class AgentResult:
    decision: DecisionType
    payload: dict
    source: str
    reason: str
    s_followup: float
    s_confirm: float
    trace: dict
    latency_ms: float

    def to_dict(self) -> dict:
        return {
            "decision": self.decision.value,
            "payload": self.payload,
            "source": self.source,
            "reason": self.reason,
            "s_followup": round(self.s_followup, 4),
            "s_confirm": round(self.s_confirm, 4),
            "latency_ms": round(self.latency_ms, 2),
            "trace": self.trace,
        }