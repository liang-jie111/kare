"""规则守卫：高风险强制确认、缺槽位 + 歧义合并为混合、低置信度兜底。

流程分为两阶段：
1. pre_check  — 在调用 LLM 之前运行；命中则直接输出，跳过 LLM
2. apply      — 在 LLM 分类之后运行；修正/兜底 LLM 的输出

两阶段的规则均可通过 ``state.rule_config`` 自定义。
"""
from .labels import ClarifyLabel, DialogState, ClarifyDecision


# ── 默认配置 ──────────────────────────────────────

DEFAULT_HIGH_RISK_WORDS = [
    "删除", "退款", "退订", "取消", "支付", "转账",
    "生产数据库", "注销", "永久", "全部删除", "退",
]

DEFAULT_LOW_CONFIDENCE_THRESHOLD = 0.55


# ── 工具函数 ──────────────────────────────────────

def _cfg(state: DialogState, key: str, default):
    """从 state.rule_config 读取配置，不存在则返回默认值。"""
    cfg = state.rule_config or {}
    return cfg.get(key, default)


# =============================================================
#  RuleGuard
# =============================================================

class RuleGuard:

    # ── 预检：在 LLM 之前 ─────────────────────────

    def pre_check(self, latest: str, state: DialogState) -> ClarifyDecision | None:
        """在 LLM 分类前运行的预检规则。

        **命中条件**（按优先级依次检查）：

        1. ``rule_config.pre_check`` 中的自定义规则
        2. ``rule_config.high_risk_words`` 匹配且用户未确认

        **自定义规则格式**：

        .. code-block:: json

            {"patterns": ["关键词"], "label": "no_clarify",
             "why": "说明", "confidence": 0.85}

        - ``patterns`` — 命中任一即触发
        - ``label`` — 直接输出该标签
        - ``confidence`` — 可选，默认 1.0（设置后 apply 规则 3 仍能兜底）
        - ``reply`` — 可选，自定义回复（若为空则走 ReplyGenerator 兜底模板）
        """
        high_risk_words = _cfg(state, "high_risk_words", DEFAULT_HIGH_RISK_WORDS)

        # ── 1. 自定义预检规则 ──
        for rule in _cfg(state, "pre_check", []):
            patterns = rule.get("patterns", [])
            if not patterns:
                continue
            if any(p in latest for p in patterns):
                label_str = rule.get("label", "no_clarify")
                label = ClarifyLabel(label_str)
                conf = float(rule.get("confidence", 1.0))
                decision = ClarifyDecision(
                    label=label,
                    confidence=conf,
                    trigger_signals=[f"预检规则: {rule.get('why', '')}"],
                    risk_level="low",
                    why=rule.get("why", f"预检规则命中: {patterns[0]}"),
                )
                # 自定义回复（若规则里写了就带上，responder 会优先使用）
                decision.next_reply = rule.get("reply", "")
                return decision

        # ── 2. 高风险预检（原 apply 规则 1） ──
        if self._is_high_risk(latest, high_risk_words) and not state.confirmed:
            return ClarifyDecision(
                label=ClarifyLabel.CONFIRM,
                confidence=1.0,
                trigger_signals=["高风险操作"],
                risk_level="high",
                why=f"高风险操作，预检拦截: {latest}",
            )

        return None

    # ── 后检：在 LLM 之后 ─────────────────────────

    def apply(self, decision: ClarifyDecision, latest: str,
              state: DialogState) -> ClarifyDecision:
        """在 LLM 分类后运行的后检规则。

        规则 1（高风险）已提前到 pre_check，此处只保留规则 2/3/4。
        """
        low_conf_threshold = _cfg(state, "low_confidence_threshold",
                                  DEFAULT_LOW_CONFIDENCE_THRESHOLD)

        # 规则 2（原规则 2）：缺槽位 + 歧义 = 混合
        if decision.missing_slots and decision.ambiguous_items:
            decision.label = ClarifyLabel.MIXED
            if decision.risk_level == "low":
                decision.risk_level = "medium"

        # 规则 3（原规则 3）：低置信度且原本不澄清 → 转为确认
        if decision.confidence < low_conf_threshold \
                and decision.label == ClarifyLabel.NONE:
            decision.label = ClarifyLabel.CONFIRM
            if not decision.why:
                decision.why = "置信度低，转为确认"

        # 规则 4（原规则 4）：无候选实体但存在指代不明 → 降级为追问
        if decision.ambiguous_items and not state.candidate_entities \
                and decision.label == ClarifyLabel.CONFIRM:
            decision.label = ClarifyLabel.FOLLOWUP

        return decision

    # ── 工具 ──────────────────────────────────────

    @staticmethod
    def _is_high_risk(text: str, word_list: list) -> bool:
        return any(w in text for w in word_list)