"""类型桥接：把 core 与 detection 两套数据契约互转。

core（确定性框架）           detection（LLM 识别器）
─────────────────────       ─────────────────────
DecisionType（中文枚举）  ↔   ClarifyLabel（英文枚举）
InputContext             ↔   DialogState
Turn(role=user/assistant)↔   history[{role=user/agent}]
AgentResult              ↔   ClarifyDecision
state.risk_level: float  ↔   state.risk_level: low/medium/high
"""
from __future__ import annotations

from typing import Any, Optional

from ..core.types import (
    AgentResult,
    Decision,
    DecisionType,
    FeaturePacket,
    InputContext,
    Turn,
)
from ..detection.labels import ClarifyDecision, ClarifyLabel, DialogState

# ------------------------------------------------------------
# 枚举桥接
# ------------------------------------------------------------

_LABEL_TO_DECISION: dict[ClarifyLabel, DecisionType] = {
    ClarifyLabel.FOLLOWUP: DecisionType.FOLLOWUP,
    ClarifyLabel.CONFIRM:  DecisionType.CONFIRM,
    ClarifyLabel.MIXED:    DecisionType.MIXED,
    ClarifyLabel.NONE:     DecisionType.NO_CLARIFY,
}
_DECISION_TO_LABEL: dict[DecisionType, ClarifyLabel] = {
    v: k for k, v in _LABEL_TO_DECISION.items()
}


def label_to_decision(label: ClarifyLabel) -> DecisionType:
    return _LABEL_TO_DECISION.get(label, DecisionType.NO_CLARIFY)


def decision_to_label(dtype: DecisionType) -> ClarifyLabel:
    return _DECISION_TO_LABEL.get(dtype, ClarifyLabel.NONE)


def label_str_to_decision(value: str) -> DecisionType:
    """英文标签字符串（如 'clarify_followup'）→ DecisionType。"""
    try:
        return label_to_decision(ClarifyLabel(str(value).strip()))
    except ValueError:
        return DecisionType.NO_CLARIFY


# ------------------------------------------------------------
# 风险等级桥接：float(core) ↔ str(detection)
# ------------------------------------------------------------

def risk_float_to_str(r: Any) -> str:
    try:
        rf = float(r)
    except (TypeError, ValueError):
        return str(r) if r in ("low", "medium", "high") else "low"
    if rf >= 0.7:
        return "high"
    if rf >= 0.4:
        return "medium"
    return "low"


def risk_str_to_float(s: Any) -> float:
    return {"high": 0.9, "medium": 0.5, "low": 0.1}.get(str(s).lower(), 0.1)


# ------------------------------------------------------------
# 历史桥接
# ------------------------------------------------------------

def _norm_role(role: str) -> str:
    """统一成 detection 的 user/agent。"""
    role = (role or "").lower()
    if role in ("assistant", "agent", "bot", "ai"):
        return "agent"
    return "user"


def turns_to_history(turns: list[Turn]) -> list[dict]:
    return [{"role": _norm_role(t.role), "content": t.text} for t in (turns or [])]


def history_to_turns(history: list[dict]) -> list[Turn]:
    out: list[Turn] = []
    for h in history or []:
        role = "assistant" if _norm_role(h.get("role", "")) == "agent" else "user"
        out.append(Turn(role=role, text=str(h.get("content", ""))))
    return out


# ------------------------------------------------------------
# InputContext → DialogState
# ------------------------------------------------------------

def context_to_dialog_state(
    ctx: InputContext,
    packet: Optional[FeaturePacket] = None,
) -> DialogState:
    """把 core 的 InputContext（+ 已采集特征）转成 detection 的 DialogState。

    - core.state 里的 task/intent/slots/required_slots/candidate_entities/
      system_facts/confirmed/risk_level 会被尽量映射到 DialogState 字段。
    - required_slots 走 DialogState 显式字段（非空时进入 LLM prompt，
      帮助分类器精准判断 missing_slots）；兼容旧约定
      system_facts["_required_slots"]（读取后弹出，避免 prompt 重复）。
    - 若给了 packet，则用采集到的 nlu/facts 补全缺失字段。
    """
    st: dict[str, Any] = dict(ctx.state or {})
    packet = packet or FeaturePacket()
    nlu = packet.nlu or {}
    facts_pkt = packet.facts or {}

    history = turns_to_history(ctx.history)

    intent = st.get("intent") or nlu.get("intent")
    if intent in (None, "unknown"):
        intent = st.get("task") if st.get("task") not in (None, "unknown") else intent

    slots = st.get("slots")
    if not slots:
        slots = nlu.get("slots") or {}

    candidates = st.get("candidate_entities")
    if not candidates:
        # 从 coref 采集结果里借候选
        coref_cands = (packet.coref or {}).get("candidates") or []
        candidates = [
            {"id": str(i), "desc": c.get("text", ""), "score": c.get("score")}
            for i, c in enumerate(coref_cands)
        ]

    system_facts: dict[str, Any] = dict(st.get("system_facts") or {})
    # required_slots 走显式字段；兼容旧约定 system_facts["_required_slots"]
    required = st.get("required_slots") or system_facts.pop("_required_slots", None) or []
    if ctx.profile:
        system_facts.setdefault("_profile", ctx.profile)
    for k, v in (facts_pkt.get("items") or {}).items() if isinstance(
        facts_pkt.get("items"), dict
    ) else []:
        system_facts.setdefault(k, v)

    last_q = st.get("last_agent_question")
    if last_q is None:
        for h in reversed(history):
            if h["role"] == "agent":
                last_q = h["content"]
                break

    return DialogState(
        intent=intent,
        slots=dict(slots or {}),
        required_slots=list(required) if isinstance(required, (list, tuple)) else [],
        candidate_entities=list(candidates or []),
        system_facts=system_facts,
        confirmed=bool(st.get("confirmed", False)),
        risk_level=risk_float_to_str(st.get("risk_level", "low")),
        last_agent_question=last_q,
        history=history,
        rule_config=dict(st.get("rule_config") or {}),
    )


# ------------------------------------------------------------
# DialogState → InputContext
# ------------------------------------------------------------

def dialog_state_to_context(
    latest: str,
    state: Optional[DialogState] = None,
    other_context: Optional[dict] = None,
    trace_id: str = "",
) -> InputContext:
    """detection 风格输入（latest + DialogState + other_context）→ core InputContext。"""
    state = state or DialogState()
    other = dict(other_context or {})

    system_facts = dict(state.system_facts or {})
    # other_context 注入 system_facts（与 detection main.py 行为一致）
    for k, v in other.items():
        system_facts.setdefault(k, v)

    # required_slots 优先显式字段，兼容旧约定 system_facts["_required_slots"]
    required = list(
        getattr(state, "required_slots", None)
        or system_facts.get("_required_slots")
        or []
    )
    profile = dict(system_facts.get("_profile") or {})

    core_state: dict[str, Any] = {
        "task": state.intent or "unknown",
        "intent": state.intent,
        "slots": dict(state.slots or {}),
        "required_slots": required,
        "candidate_entities": list(state.candidate_entities or []),
        "system_facts": system_facts,
        "confirmed": bool(state.confirmed),
        "risk_level": risk_str_to_float(state.risk_level),
        "last_agent_question": state.last_agent_question,
        "rule_config": dict(state.rule_config or {}),
    }
    # 槽位完整性：有 required 且全部命中 → slots_complete
    if required and all(
        (state.slots or {}).get(s) not in (None, "", [], {}) for s in required
    ):
        core_state["slots_complete"] = True

    return InputContext(
        utterance=latest,
        history=history_to_turns(state.history),
        state=core_state,
        profile=profile,
        trace_id=trace_id,
    )


# ------------------------------------------------------------
# ClarifyDecision → core Decision
# ------------------------------------------------------------

def clarify_decision_to_core(
    cd: ClarifyDecision,
    source: str = "detection_llm",
) -> Decision:
    """detection 的结构化决策 → core Decision（保留全部结构化信息到 payload）。"""
    focus = list(cd.missing_slots or [])
    for item in cd.ambiguous_items or []:
        surf = item.get("surface") if isinstance(item, dict) else str(item)
        if surf and surf not in focus:
            focus.append(surf)

    return Decision(
        type=label_to_decision(cd.label),
        payload={
            "question": cd.next_reply or "",
            "focus": focus,
            "reason": cd.why or "",
            # detection 特有的结构化信号，便于下游/评测使用
            "label": cd.label.value,
            "confidence": cd.confidence,
            "trigger_signals": list(cd.trigger_signals or []),
            "missing_slots": list(cd.missing_slots or []),
            "ambiguous_items": list(cd.ambiguous_items or []),
            "suspicious_premises": list(cd.suspicious_premises or []),
            "risk_level": cd.risk_level,
        },
        source=source,
        reason=cd.why or f"detection LLM 判定：{cd.label.value}",
        confidence=max(0.0, min(1.0, float(cd.confidence or 0.0))),
    )


# ------------------------------------------------------------
# AgentResult → ClarifyDecision（统一结果回桥 detection 契约）
# ------------------------------------------------------------

def result_to_clarify_decision(result: AgentResult) -> ClarifyDecision:
    """把统一流水线的 AgentResult 还原为 detection 的 ClarifyDecision。

    便于评测脚本 / 下游系统用同一套结构化契约消费两种引擎的输出。
    """
    p = result.payload or {}
    trace = result.trace or {}
    gate_info = trace.get("gate") or {}

    signals = list(p.get("trigger_signals") or [])
    if not signals and gate_info.get("hit") and gate_info.get("rule"):
        signals = [f"gate:{gate_info['rule']}"]
    if not signals and result.source.startswith("threshold"):
        signals = [f"threshold:sf={result.s_followup:.3f},sc={result.s_confirm:.3f}"]

    try:
        confidence = float(p.get("confidence", max(result.s_followup, result.s_confirm)))
    except (TypeError, ValueError):
        confidence = 0.0

    return ClarifyDecision(
        label=decision_to_label(result.decision),
        confidence=round(confidence, 4),
        trigger_signals=signals,
        missing_slots=list(p.get("missing_slots") or p.get("focus") or []),
        ambiguous_items=list(p.get("ambiguous_items") or []),
        suspicious_premises=list(p.get("suspicious_premises") or []),
        risk_level=str(p.get("risk_level") or "low"),
        why=result.reason or "",
        next_reply=str(p.get("text") or p.get("question") or ""),
    )