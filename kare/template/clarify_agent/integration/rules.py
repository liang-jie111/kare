"""规则融合：把 detection 的 RuleGuard 预检能力融入 core 的硬规则门控。

core 原有 13 条门控规则（D01/D02 + C01~C05 + F01~F06），本模块追加：

- DG1_high_risk_keyword（priority=20）
    detection RuleGuard 的高风险关键词预检：话语含"删除/退款/取消/支付…"
    且用户未确认 → 强制反问。补齐了 core C01 只看 schema.action/risk_level、
    不扫描话语关键词的盲区。位置在 D01/D02（禁止/直接执行）之后、C01 之前，
    遵循 core"禁止类最优先"的原则（用户说"别问了直接退款"时仍不澄清）。

- UnifiedHardGate
    在 core HardGate 之上叠加 detection 风格的自定义预检
    （state.rule_config.pre_check，patterns 命中直接出 label，跳过后续规则与 LLM）。

统一规则表 = core default_gate_rules() + detection_gate_rules()，
仍按 priority 全局排序，数字越小越先命中。
"""
from __future__ import annotations

from typing import Optional

from ..core.gate import GateRule, HardGate, default_gate_rules
from ..core.types import DecisionType, FeaturePacket, GateResult, InputContext
from ..detection.labels import ClarifyLabel
from ..detection.rule_guard import DEFAULT_HIGH_RISK_WORDS
from .bridge import label_to_decision


def _rule_config(ctx: InputContext) -> dict:
    return dict((ctx.state or {}).get("rule_config") or {})


def _high_risk_words(ctx: InputContext) -> list:
    words = _rule_config(ctx).get("high_risk_words")
    if isinstance(words, list) and words:
        return [w for w in words if isinstance(w, str)]
    return list(DEFAULT_HIGH_RISK_WORDS)


def _is_high_risk_keyword(ctx: InputContext, packet: FeaturePacket) -> bool:
    """话语命中高风险关键词且用户未确认（detection RuleGuard 规则 1）。"""
    if (ctx.state or {}).get("confirmed"):
        return False
    latest = ctx.utterance or ""
    return any(w and w in latest for w in _high_risk_words(ctx))


def detection_gate_rules() -> list[GateRule]:
    """detection 派生的门控规则（每次调用返回新实例，可安全增删改）。"""
    return [
        GateRule(
            rule_id="DG1_high_risk_keyword",
            kind="force",
            predicate=_is_high_risk_keyword,
            decision=DecisionType.CONFIRM,
            reason="话语含高风险关键词且未确认（detection 规则），需反问确认",
            priority=20,
        ),
    ]


def unified_gate_rules() -> list[GateRule]:
    """统一规则表：core 13 条 + detection 派生规则。"""
    return default_gate_rules() + detection_gate_rules()


class UnifiedHardGate(HardGate):
    """core HardGate + detection 自定义预检（rule_config.pre_check）。

    预检在所有规则之前运行（对应 detection 中 pre_check 先于 LLM 的语义）：
    patterns 任一命中 → 直接输出规则指定 label。

    与 core 哲学的融合：预检产出"澄清类"label 时，若特征采集已判定用户
    明确拒绝追问（extras.user_said_dont_ask，即 D01 语义），则跳过该预检，
    交回 core 规则链处理 —— 保证"打扰最低"原则不被业务自定义规则破坏。
    """

    def evaluate(self, ctx: InputContext, packet: FeaturePacket) -> GateResult:
        pre = self._custom_precheck(ctx, packet)
        if pre is not None:
            return pre
        return super().evaluate(ctx, packet)

    # -- detection 风格自定义预检 --
    def _custom_precheck(
        self, ctx: InputContext, packet: FeaturePacket
    ) -> Optional[GateResult]:
        latest = ctx.utterance or ""
        opt_out = bool((packet.extras or {}).get("user_said_dont_ask"))

        for rule in _rule_config(ctx).get("pre_check") or []:
            if not isinstance(rule, dict):
                continue
            patterns = rule.get("patterns") or []
            if not any(isinstance(p, str) and p and p in latest for p in patterns):
                continue
            try:
                label = ClarifyLabel(str(rule.get("label", "no_clarify")))
            except ValueError:
                continue

            # 用户明确拒绝追问时，澄清类预检让位于 core D01
            if label != ClarifyLabel.NONE and opt_out:
                continue

            dtype = label_to_decision(label)
            kind = "forbid" if label == ClarifyLabel.NONE else "force"
            why = str(rule.get("why") or f"自定义预检命中: {label.value}")
            return GateResult(True, dtype, f"PRE_{label.value}", kind, why)
        return None