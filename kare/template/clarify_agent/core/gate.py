"""硬规则门控：11 条澄清追问/反问规则。

优先级约定（数字越小越优先）：
  5   ~  20  禁止类（避免打扰、允许直接执行）
  30  ~  70  反问类（高风险、矛盾、前提冲突、指代多候选、NLU 低置信）
  100 ~ 150  追问类（槽位缺失、指代不明、意图不完整、开放目标、模糊、多义）
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

from .types import DecisionType, FeaturePacket, GateResult, InputContext
from .utils import num

GatePredicate = Callable[[InputContext, FeaturePacket], bool]


# ------------------------------------------------------------
# 常量
# ------------------------------------------------------------

HIGH_RISK_ACTIONS: set[str] = {
    # 英文
    "delete", "pay", "payment", "refund", "reschedule", "change_flight",
    "mass_send", "transfer", "withdraw", "cancel_order", "unsubscribe",
    # 中文
    "删除", "支付", "付款", "退款", "改签", "群发", "转账", "退订", "注销",
}

COREF_CANDIDATE_DIFF = 0.1          # 指代多候选：Top1 与 Top2 分数差阈值
NLU_LOW_CONF = 0.5                  # NLU 低置信阈值


# ------------------------------------------------------------
# 代码规则辅助函数
# ------------------------------------------------------------

def _sem(packet: FeaturePacket, key: str) -> bool:
    return bool((packet.semantic or {}).get(key))


def _has_missing_required_slot(packet: FeaturePacket) -> bool:
    """关键槽位缺失：required 中的槽位既未填、也无默认值。"""
    schema = packet.schema or {}
    nlu = packet.nlu or {}
    required = schema.get("required_slots") or []
    if not required:
        return False
    slots = nlu.get("slots") or {}
    defaults = schema.get("slot_defaults") or {}
    for s in required:
        v = slots.get(s)
        if v not in (None, "", [], {}):
            continue
        if s in defaults:
            continue
        return True
    return False


def _has_multi_candidate_coref(packet: FeaturePacket) -> bool:
    """指代多候选：候选 ≥ 2 且 Top1/Top2 分数差 < 0.1。"""
    cands = (packet.coref or {}).get("candidates") or []
    if len(cands) < 2:
        return False
    scores = sorted((num(c.get("score")) for c in cands), reverse=True)
    return (scores[0] - scores[1]) < COREF_CANDIDATE_DIFF


def _is_high_risk(packet: FeaturePacket) -> bool:
    """高风险不可逆：动作词表命中 / irreversible / risk_level ≥ 0.7。"""
    schema = packet.schema or {}
    nlu = packet.nlu or {}
    action = schema.get("action") or nlu.get("intent") or ""
    if action in HIGH_RISK_ACTIONS:
        return True
    if schema.get("irreversible"):
        return True
    if num(schema.get("risk_level")) >= 0.7:
        return True
    return False


def _low_conf_multi_intent(packet: FeaturePacket) -> bool:
    """NLU 低置信且多意图。"""
    nlu = packet.nlu or {}
    conf = num(nlu.get("intent_confidence"), 1.0)
    intents = nlu.get("multi_intents") or []
    return conf < NLU_LOW_CONF and len(intents) >= 2


def _user_wants_no_ask(packet: FeaturePacket) -> bool:
    """用户负担过高或明确拒绝追问。"""
    if num((packet.affect or {}).get("burden")) >= 0.85:
        return True
    return bool((packet.extras or {}).get("user_said_dont_ask"))


def _action_ready(packet: FeaturePacket) -> bool:
    return bool((packet.extras or {}).get("action_ready")) and bool(
        (packet.schema or {}).get("slots_complete")
    )


# ------------------------------------------------------------
# 规则与门控
# ------------------------------------------------------------

@dataclass
class GateRule:
    rule_id: str
    kind: str                       # force | forbid | execute
    predicate: GatePredicate
    decision: Optional[DecisionType] = None
    reason: str = ""
    priority: int = 100
    needs_semantic: bool = False    # True=依赖 packet.semantic（LLM 语义标记），
                                    # 统一流水线两段式门控中归入第二阶段


class HardGate:
    def __init__(self, rules: list[GateRule]):
        self.rules = sorted(rules, key=lambda r: r.priority)

    def evaluate(self, ctx: InputContext, packet: FeaturePacket) -> GateResult:
        for r in self.rules:
            try:
                if not r.predicate(ctx, packet):
                    continue
            except Exception:           # 规则异常不阻塞后续
                continue
            if r.kind in ("forbid", "execute"):
                return GateResult(True, DecisionType.NO_CLARIFY, r.rule_id, r.kind, r.reason)
            return GateResult(True, r.decision, r.rule_id, r.kind, r.reason)
        return GateResult()


def default_gate_rules() -> list[GateRule]:
    return [
        # ========== 禁止类 ==========
        GateRule(
            "D01_user_burden_or_opt_out", "forbid",
            lambda c, p: _user_wants_no_ask(p),
            None, "用户负担过高或明确拒绝追问，禁止澄清", priority=5,
        ),
        GateRule(
            "D02_direct_execute", "execute",
            lambda c, p: _action_ready(p),
            None, "槽位完整且动作就绪，直接执行", priority=10,
        ),

        # ========== 澄清反问类 ==========
        GateRule(
            "C01_high_risk_irreversible", "force",
            lambda c, p: _is_high_risk(p),
            DecisionType.CONFIRM, "高风险不可逆操作，需反问确认", priority=30,
        ),
        GateRule(
            "C02_multi_candidate_coref", "force",
            lambda c, p: _has_multi_candidate_coref(p),
            DecisionType.CONFIRM, "指代多候选且难分伯仲，需反问确认", priority=40,
        ),
        GateRule(
            "C03_contradiction", "force",
            lambda c, p: _sem(p, "contradiction"),
            DecisionType.CONFIRM, "前后矛盾，需反问澄清", priority=50, needs_semantic=True,
        ),
        GateRule(
            "C04_premise_conflict", "force",
            lambda c, p: _sem(p, "premise_conflict"),
            DecisionType.CONFIRM, "前提与系统事实冲突，需反问澄清", priority=60, needs_semantic=True,
        ),
        GateRule(
            "C05_low_conf_multi_intent", "force",
            lambda c, p: _low_conf_multi_intent(p),
            DecisionType.CONFIRM, "NLU 低置信且多意图，需反问确认", priority=70,
        ),

        # ========== 澄清追问类 ==========
        GateRule(
            "F01_missing_required_slot", "force",
            lambda c, p: _has_missing_required_slot(p),
            DecisionType.FOLLOWUP, "关键槽位缺失，需追问补充", priority=100,
        ),
        GateRule(
            "F02_pronoun_unresolved", "force",
            lambda c, p: _sem(p, "pronoun_unresolved"),
            DecisionType.FOLLOWUP, "指代不明，需追问指定", priority=110, needs_semantic=True,
        ),
        GateRule(
            "F03_intent_incomplete", "force",
            lambda c, p: _sem(p, "intent_incomplete"),
            DecisionType.FOLLOWUP, "意图不完整，需追问补齐", priority=120, needs_semantic=True,
        ),
        GateRule(
            "F04_open_goal_no_constraint", "force",
            lambda c, p: _sem(p, "open_goal_no_constraint"),
            DecisionType.FOLLOWUP, "开放目标无约束，需追问边界", priority=130, needs_semantic=True,
        ),
        GateRule(
            "F05_vague_time_quantity", "force",
            lambda c, p: _sem(p, "vague_time_quantity"),
            DecisionType.FOLLOWUP, "时间/数量/范围模糊，需追问明确", priority=140, needs_semantic=True,
        ),
        GateRule(
            "F06_polysemy_ambiguity", "force",
            lambda c, p: _sem(p, "polysemy_ambiguity"),
            DecisionType.FOLLOWUP, "多义歧义，需追问消歧", priority=150, needs_semantic=True,
        ),
    ]


def _user_wants_no_ask(packet):
    extras = packet.extras or {}
    affect = packet.affect or {}
    if extras.get("user_said_dont_ask"):
        return True
    if num(affect.get("burden")) >= 0.85:
        return True
    # VIP + 中等负担 → 也视为拒绝追问
    if extras.get("vip") and num(affect.get("burden")) >= 0.6:
        return True
    return False