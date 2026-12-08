"""SessionContext → clarify_agent 输入适配（kare.template.clarify）。

把 kare 的会话状态（SessionContext）映射为 clarify_agent 的 detection 风格
DialogState dict（字段名与 detection/labels.py::DialogState 对应），供
`UnifiedClarifyAgent.run_dialog(latest, state, ...)` 消费。

映射来源（SessionContext，见 kare/core/context.py）：
- `history`             → state["history"]（user/agent 交替文本）
- `primary_intent`      → state["intent"]（A3 ContextSummaryTask 当轮意图）
- `persistent["facts"]` → state["slots"]（已确认事实）+ state["required_slots"]
                          （待确认项 key）+ state["system_facts"]["facts"]
- `persistent["milestones"]` → state["system_facts"]["milestones"]
- `persistent["last_retrieved_docs"]` → state["candidate_entities"]
- `persistent["risk_level"]` → state["risk_level"]
- `config`（业务侧）    → state["rule_config"] / confirmed / risk_level 覆盖

映射缺失的字段一律安全降级（空值/默认值），clarify_agent 对缺省字段
本身也是"宿主有什么给什么"的设计（见 clarify_agent readme §接入指南）。
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from kare.core.context import SessionContext
from kare.core.message import Role

# ──────────────────────────────────────────────────────────────────────
# history 展平
# ──────────────────────────────────────────────────────────────────────

def turns_to_history(ctx: SessionContext, max_turns: int = 20) -> list[dict]:
    """把 ctx.history（Turn 列表）展平为 clarify_agent 的 history 格式。

    输出: [{"role": "user"|"agent", "text": ...}, ...]
    - user_message     → role="user"
    - assistant_message→ role="agent"
    - role 映射对齐 clarify_agent bridge（assistant ↔ agent）
    - 工具调用（tool_calls）不进入历史（clarify 决策不消费工具轨迹）
    """
    out: list[dict] = []
    for t in ctx.history:
        if t.user_message is not None and t.user_message.content:
            out.append({"role": "user", "text": t.user_message.content})
        if t.assistant_message is not None and t.assistant_message.content:
            out.append({"role": "agent", "text": t.assistant_message.content})
    return out[-max_turns:]


# ──────────────────────────────────────────────────────────────────────
# facts → slots / required_slots / system_facts
# ──────────────────────────────────────────────────────────────────────

def facts_to_state(facts: Optional[list]) -> dict:
    """把 kare persistent["facts"] 拆成 clarify_agent 可消费的字段。

    facts 条目结构（examples/tsb_conv/facts.py）:
        {"id": key, "key": key, "value": ..., "status": "confirmed"|"unconfirmed",
         "why_needed": ..., "precedence": ...}
    映射:
        - status=confirmed → slots[key] = value
        - status=unconfirmed → required_slots 追加 key（待确认 = 需要的槽位）
        - 全量条目 → system_facts["facts"]
    """
    slots: dict[str, str] = {}
    required: list[str] = []
    items: list[dict] = []
    for f in facts or []:
        if not isinstance(f, dict):
            continue
        key = str(f.get("key") or f.get("id") or "")
        if not key:
            continue
        items.append(f)
        if f.get("status") == "unconfirmed":
            required.append(key)
        else:
            value = f.get("value")
            if value not in (None, ""):
                slots[key] = str(value)
    return {"slots": slots, "required_slots": required, "facts": items}


# ──────────────────────────────────────────────────────────────────────
# last_retrieved_docs → candidate_entities
# ──────────────────────────────────────────────────────────────────────

def docs_to_candidates(docs: Optional[list], max_candidates: int = 5) -> list[dict]:
    """把最近一轮检索到的知识（last_retrieved_docs）映射为候选实体。

    docs 条目含 knowledge_id / id / summary / content / question 之一即可；
    clarif_agent 的 C02 指代反问用 candidate_entities 构造选择问句
    （"您是指 A，还是 B？"），故候选需要可辨识的 desc。

    **兼容两种存储形态**（last_retrieved_docs 的历史格式不统一）：
    - dict 包裹：`{"at_turn": N, "query": ..., "docs": [...]}`（Talker/主线规范格式，
      reasoner 与 consistency_review 同口径，见 talker.py 写点）→ 取 `["docs"]`；
    - 裸 list：`[{...}, ...]`（测试/早期写入）→ 直接迭代。
    """
    if isinstance(docs, dict):
        docs = docs.get("docs") or []
    out: list[dict] = []
    for d in docs or []:
        if not isinstance(d, dict):
            continue
        cid = d.get("knowledge_id") or d.get("id") or d.get("question") or ""
        desc = d.get("summary") or d.get("content") or d.get("question") or ""
        if not cid or not desc:
            continue
        out.append({"id": str(cid)[:100], "desc": str(desc)[:200]})
        if len(out) >= max_candidates:
            break
    return out


# ──────────────────────────────────────────────────────────────────────
# 主映射：SessionContext → DialogState dict
# ──────────────────────────────────────────────────────────────────────

def ctx_to_dialog_state(
    ctx: SessionContext,
    config: Optional[dict] = None,
    *,
    risk_level_fn: Optional[Callable[[SessionContext], str]] = None,
) -> dict:
    """把 kare SessionContext 映射为 clarify_agent DialogState dict。

    Args:
        ctx: kare 会话上下文（Guard.decide 入参）。
        config: 业务配置（如 config.json 的 "clarify" 段）：
            - config["rule_config"]: 透传给 clarify_agent 的规则配置
              （high_risk_words / pre_check / low_confidence_threshold）
            - config["confirmed"]: 用业务信号覆盖 confirmed（默认 False，
              由业务方在用户确认高风险动作后置 True，DG1 豁免）
            - config["risk_level"]: 固定风险等级字符串（low/medium/high），
              显式给出时优先于 risk_level_fn
        risk_level_fn: 每轮从 ctx 计算风险等级的钩子
            （如按 intent 查表: payment/booking → "high"）。返回
            "low"/"medium"/"high" 之一；未提供或异常时 fallback "low"。

    Returns:
        DialogState 的 dict 形态（可直接传给 run_dialog 的 state 参数）。
    """
    cfg = config or {}
    facts_state = facts_to_state(ctx.read("facts"))

    state: dict[str, Any] = {
        "history": turns_to_history(ctx),
        "intent": ctx.primary_intent or ctx.read("intent") or "unknown",
        "slots": facts_state["slots"],
        "required_slots": facts_state["required_slots"],
        "candidate_entities": docs_to_candidates(ctx.read("last_retrieved_docs")),
        "system_facts": {
            "facts": facts_state["facts"],
            "milestones": ctx.read("milestones") or [],
        },
        "confirmed": False,
        "risk_level": "low",
        "last_agent_question": _last_agent_question(ctx),
        "rule_config": dict(cfg.get("rule_config") or {}),
    }

    # confirmed：业务信号覆盖（用户已确认高风险动作 → DG1 豁免）
    if "confirmed" in cfg:
        state["confirmed"] = bool(cfg["confirmed"])

    # risk_level：先显式配置，再风险钩子，最后默认 low
    if cfg.get("risk_level") in ("low", "medium", "high"):
        state["risk_level"] = cfg["risk_level"]
    elif risk_level_fn is not None:
        try:
            rl = risk_level_fn(ctx)
            if rl in ("low", "medium", "high"):
                state["risk_level"] = rl
        except Exception:  # noqa: BLE001 - 风险钩子失败不阻断澄清决策
            pass
    persistent_risk = ctx.read("risk_level")
    if persistent_risk in ("low", "medium", "high"):
        state["risk_level"] = persistent_risk

    return state


def _last_agent_question(ctx: SessionContext) -> str:
    """取最近一轮坐席发言（last_agent_question，clarify_agent 判追问用）。"""
    for t in reversed(ctx.history):
        if t.assistant_message is not None and t.assistant_message.content:
            return t.assistant_message.content
    return ""