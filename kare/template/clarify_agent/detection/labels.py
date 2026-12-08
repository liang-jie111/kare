"""标签体系与数据结构。"""
from enum import Enum
from dataclasses import dataclass, field, asdict
from typing import Any, Optional


class ClarifyLabel(str, Enum):
    FOLLOWUP = "clarify_followup"   # 澄清追问
    CONFIRM = "clarify_confirm"     # 澄清反问
    MIXED = "mixed_clarify"         # 混合追问反问
    NONE = "no_clarify"             # 不澄清


@dataclass
class DialogState:
    intent: Optional[str] = None
    slots: dict = field(default_factory=dict)
    required_slots: list = field(default_factory=list)  # 完成任务必需的槽位名列表
    candidate_entities: list = field(default_factory=list)
    system_facts: dict = field(default_factory=dict)
    confirmed: bool = False
    risk_level: str = "low"          # low | medium | high
    last_agent_question: Optional[str] = None
    history: list = field(default_factory=list)  # [{"role": "user"/"agent", "content": str}]
    rule_config: dict = field(default_factory=dict)
    """RuleGuard 规则配置（可选），支持字段：

    .. code-block:: json

        {
          "high_risk_words": ["删除", "退款", "取消"],
          "low_confidence_threshold": 0.55,
          "pre_check": [
            {"patterns": ["确认", "是的", "对"],   "label": "no_clarify", "why": "用户确认"},
            {"patterns": ["订单A", "方案B"],         "label": "no_clarify", "why": "用户明确指认"}
          ]
        }

    - ``high_risk_words`` — 覆盖默认高风险词列表
    - ``low_confidence_threshold`` — 覆盖默认低置信度阈值
    - ``pre_check`` — 预检规则，在调用 LLM 前匹配；命中则直接输出指定 label，跳过 LLM
    """

    def to_prompt_dict(self) -> dict:
        d = {
            "intent": self.intent,
            "slots": self.slots,
            "candidate_entities": self.candidate_entities,
            "system_facts": self.system_facts,
            "confirmed": self.confirmed,
            "risk_level": self.risk_level,
            "last_agent_question": self.last_agent_question,
        }
        if self.required_slots:
            # 仅非空时注入 prompt：clariQ 等无槽位信息的评测场景保持
            # prompt 逐字节不变，保护既有评测基线（67.56% / F1 72.96%）
            d["required_slots"] = list(self.required_slots)
        return d


@dataclass
class ClarifyDecision:
    label: ClarifyLabel
    confidence: float = 0.0
    trigger_signals: list = field(default_factory=list)
    missing_slots: list = field(default_factory=list)
    ambiguous_items: list = field(default_factory=list)
    suspicious_premises: list = field(default_factory=list)
    risk_level: str = "low"
    why: str = ""
    next_reply: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["label"] = self.label.value
        return d