"""双通道评分：S_followup / S_confirm 与灰区/阈值判定。"""
from __future__ import annotations

from dataclasses import dataclass, field

from .types import DecisionType, FeaturePacket, InputContext
from .utils import num, sigmoid

DEFAULT_W_FOLLOWUP: dict[str, float] = {
    "missing_slot_ratio":      3.0,
    "asr_low_conf":            1.5,
    "intent_low_conf":         1.2,
    "coref_ambiguity":         2.0,
    "coref_multi_antecedent":  1.0,
    "business_uncertainty":    0.8,
    "user_burden":            -1.2,
    "user_impatience":        -1.0,
    "repeat_ask":             -1.5,
}

DEFAULT_W_CONFIRM: dict[str, float] = {
    "risk_level":              3.0,
    "irreversible":            2.5,
    "business_uncertainty":    2.0,
    "coref_ambiguity":         1.5,
    "intent_low_conf":         1.0,
    "missing_slot_ratio":      0.5,
    "user_burden":            -1.0,
    "user_impatience":        -1.0,
    "repeat_ask":             -0.8,
}


@dataclass
class ScoreConfig:
    w_followup: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_W_FOLLOWUP))
    w_confirm:  dict[str, float] = field(default_factory=lambda: dict(DEFAULT_W_CONFIRM))
    b_followup: float = -1.4
    b_confirm:  float = -2.0
    tau_low: float = 0.40
    tau_high: float = 0.62
    margin: float = 0.10
    decide_threshold: float = 0.50


def extract_signals(ctx: InputContext, packet: FeaturePacket) -> dict[str, float]:
    """把 FeaturePacket 摊平成统一的标量信号，供两个通道共享。"""
    nlu, coref, affect = packet.nlu, packet.coref, packet.affect
    schema, facts = packet.schema, packet.facts

    slots = nlu.get("slots") or {}
    required = schema.get("required_slots") or []
    missing = [s for s in required if not slots.get(s)]

    return {
        "missing_slot_ratio":     len(missing) / max(len(required), 1),
        "asr_low_conf":           1.0 - num(nlu.get("asr_confidence"), 1.0),
        "intent_low_conf":        1.0 - num(nlu.get("intent_confidence"), 1.0),
        "coref_ambiguity":        num(coref.get("ambiguity_score")),
        "coref_multi_antecedent": 1.0 if len(coref.get("candidates") or []) > 1 else 0.0,
        "risk_level":             num(schema.get("risk_level")),
        "irreversible":           1.0 if schema.get("irreversible") else 0.0,
        "business_uncertainty":   num(facts.get("uncertainty")),
        "user_burden":            num(affect.get("burden")),
        "user_impatience":        num(affect.get("impatience")),
        "repeat_ask":             min(num(schema.get("already_asked_times")) / 3.0, 1.0),
        "dialogue_depth":         min(len(ctx.history) / 10.0, 1.0),
    }


class DualChannelScorer:
    def __init__(self, cfg: ScoreConfig | None = None):
        self.cfg = cfg or ScoreConfig()

    def score(self, signals: dict[str, float]) -> tuple[float, float]:
        s_followup = sigmoid(
            sum(w * signals.get(k, 0.0) for k, w in self.cfg.w_followup.items())
            + self.cfg.b_followup
        )
        s_confirm = sigmoid(
            sum(w * signals.get(k, 0.0) for k, w in self.cfg.w_confirm.items())
            + self.cfg.b_confirm
        )
        return s_followup, s_confirm


def is_gray(sf: float, sc: float, cfg: ScoreConfig) -> bool:
    """灰区判定：任一分数落在灰带，或两通道过于接近且量级不低。"""
    for s in (sf, sc):
        if cfg.tau_low <= s <= cfg.tau_high:
            return True
    return abs(sf - sc) <= cfg.margin and max(sf, sc) >= cfg.tau_low


def decide_by_threshold(sf: float, sc: float, cfg: ScoreConfig) -> DecisionType:
    th = cfg.decide_threshold
    if sf >= th and sc >= th:
        if abs(sf - sc) <= cfg.margin:
            return DecisionType.MIXED
        return DecisionType.FOLLOWUP if sf > sc else DecisionType.CONFIRM
    if sf >= th and sf > sc:
        return DecisionType.FOLLOWUP
    if sc >= th and sc > sf:
        return DecisionType.CONFIRM
    return DecisionType.NO_CLARIFY