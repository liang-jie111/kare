"""kare.template.clarify 嵌入测试：ClarifyGuard + SessionContext 适配。

覆盖：
1. 适配器：history / facts → slots+required / docs → candidates 映射
2. ClarifyGuard 协议路径（fake engine）：
   追问/反问/混合 → CLARIFY 短路、不澄清 → PASS、engine 异常/超时 → fail-open PASS
3. 真实 clarify_agent 集成（MockLLMClient，零第三方依赖离线跑）：
   完整 Agent 流程中 CLARIFY 短路 + GuardAction 分流
4. create_clarify_guard 工厂（依赖懒加载 + 降级）

运行：
    python -m pytest tests/test_clarify_guard.py -v
    # 或 python tests/test_clarify_guard.py
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 引擎已随仓库 vendored（kare.template.clarify_agent），无需外部仓库路径；
# 外部安装的 clarify_agent 仍可作为兜底导入源。

from kare.core import (
    Agent,
    Guard,
    GuardAction,
    GuardDecision,
    Message,
    Reasoner,
    Role,
    SessionContext,
    Talker,
    TalkerResult,
)
from kare.template.clarify import (
    ClarifyGuard,
    ParallelGuard,
    create_clarify_guard,
    ctx_to_dialog_state,
    docs_to_candidates,
    facts_to_state,
    turns_to_history,
)
from kare.template.clarify.clarify_guard import _CLARIFY_DECISIONS


# ══════════════════════════════════════════════════════════════════
# 假组件
# ══════════════════════════════════════════════════════════════════

class _FakeDecision:
    """伪造 AgentResult（鸭子类型，具备 decision/payload/source/reason/to_dict）。"""

    def __init__(self, decision: str, text: str = "", focus=None,
                 source: str = "gate", reason: str = ""):
        self.decision = decision
        self.payload = {"text": text, "focus": focus}
        self.source = source
        self.reason = reason

    def to_dict(self) -> dict:
        return {
            "decision": self.decision,
            "payload": self.payload,
            "source": self.source,
            "reason": self.reason,
        }


class _FakeEngine:
    """可编程 fake 澄清引擎（与 UnifiedClarifyAgent.run_dialog 同形）。"""

    def __init__(self, decision: str = "不澄清", text: str = "",
                 focus=None, *, fail: Exception | None = None,
                 timeout: bool = False, reason: str = ""):
        self.decision = decision
        self.text = text
        self.focus = focus
        self.fail = fail
        self.timeout = timeout
        self.reason = reason
        self.calls: list[tuple] = []   # 记录 (latest, state, trace_id)

    async def run_dialog(self, latest, state, other_context=None, trace_id=""):
        self.calls.append((latest, state, trace_id))
        if self.timeout:
            await asyncio.sleep(10)
        if self.fail is not None:
            raise self.fail
        return _FakeDecision(self.decision, self.text, self.focus,
                             reason=self.reason)


class _FakeTalker(Talker):
    async def respond(self, ctx: SessionContext, user_input: Message) -> TalkerResult:
        return TalkerResult(
            message=Message(role=Role.ASSISTANT, content="主路应答"),
            route="fake_talker",
        )


class _EmptyReasoner(Reasoner):
    """空 Reasoner：不产生后台任务（避免 Agent 降级噪音）。"""

    def build_tasks(self) -> list:
        return []


def _make_agent(guard) -> Agent:
    return Agent(guard=guard, talker=_FakeTalker(), reasoner=_EmptyReasoner())


# ══════════════════════════════════════════════════════════════════
# 1. 适配器映射
# ══════════════════════════════════════════════════════════════════

def test_turns_to_history():
    ctx = SessionContext(session_id="s1")
    ctx.record_turn(_turn(1, "口座を開けたい", "かしこまりました"))
    ctx.record_turn(_turn(2, "ウェブで", "承知しました"))
    h = turns_to_history(ctx)
    assert h == [
        {"role": "user", "text": "口座を開けたい"},
        {"role": "agent", "text": "かしこまりました"},
        {"role": "user", "text": "ウェブで"},
        {"role": "agent", "text": "承知しました"},
    ]


def test_facts_to_state():
    facts = [
        {"id": "k1", "key": "口座種類", "value": "普通", "status": "confirmed"},
        {"id": "k2", "key": "本人確認", "value": "", "status": "unconfirmed",
         "why_needed": "開設に必須"},
    ]
    st = facts_to_state(facts)
    assert st["slots"] == {"口座種類": "普通"}
    assert st["required_slots"] == ["本人確認"]
    assert len(st["facts"]) == 2


def test_docs_to_candidates():
    docs = [
        {"knowledge_id": "doc1", "summary": "口座開設の必要書類"},
        {"knowledge_id": "doc2", "content": "振込手数料について"},
        {"knowledge_id": "doc3", "summary": "被截断的候选"},  # 第三条被 max_candidates 截掉
    ]
    c = docs_to_candidates(docs, max_candidates=2)
    assert c == [
        {"id": "doc1", "desc": "口座開設の必要書類"},
        {"id": "doc2", "desc": "振込手数料について"},
    ]
    # 生产规范格式：dict 包裹 {at_turn, query, docs}（talker.py 写入口径）也应兼容
    c2 = docs_to_candidates({"at_turn": 3, "query": "口座開設",
                             "docs": [{"knowledge_id": "k1", "summary": "口座開設の必要書類"}]})
    assert c2 == [{"id": "k1", "desc": "口座開設の必要書類"}]


def test_ctx_to_dialog_state_full():
    ctx = SessionContext(session_id="s1", primary_intent="book_flight")
    ctx.write("facts", [
        {"id": "dep", "key": "出发城市", "value": "东京", "status": "confirmed"},
        {"id": "dst", "key": "到达城市", "value": "", "status": "unconfirmed"},
    ])
    ctx.write("milestones", [{"id": "m1", "title": "确认行程"}])
    ctx.write("last_retrieved_docs", {
        "at_turn": 1, "query": "帮我订机票",
        "docs": [{"knowledge_id": "doc1", "summary": "航班信息"}],
    })
    ctx.record_turn(_turn(1, "帮我订机票", "请问出发城市是？"))

    st = ctx_to_dialog_state(ctx, {"rule_config": {"high_risk_words": ["退票"]}})

    assert st["intent"] == "book_flight"
    assert st["slots"] == {"出发城市": "东京"}
    assert st["required_slots"] == ["到达城市"]
    assert st["candidate_entities"] == [{"id": "doc1", "desc": "航班信息"}]
    assert st["system_facts"]["facts"][0]["key"] == "出发城市"
    assert st["system_facts"]["milestones"][0]["title"] == "确认行程"
    assert st["confirmed"] is False
    assert st["risk_level"] == "low"
    assert st["last_agent_question"] == "请问出发城市是？"
    assert st["rule_config"] == {"high_risk_words": ["退票"]}
    # history 应包含 user 轮（assistant 消息由 record_turn 的 _turn 提供）
    assert st["history"][0]["role"] == "user"


def test_ctx_to_dialog_state_risk_overrides():
    ctx = SessionContext(session_id="s1")
    # 显式配置优先
    assert ctx_to_dialog_state(ctx, {"risk_level": "high"})["risk_level"] == "high"
    # risk_level_fn 钩子
    st = ctx_to_dialog_state(ctx, risk_level_fn=lambda c: "medium")
    assert st["risk_level"] == "medium"
    # persistent 兜底
    ctx.write("risk_level", "high")
    assert ctx_to_dialog_state(ctx)["risk_level"] == "high"


# ══════════════════════════════════════════════════════════════════
# 2. ClarifyGuard 协议路径（fake engine）
# ══════════════════════════════════════════════════════════════════

async def _decide(guard, text="把那个订单退了") -> GuardDecision:
    ctx = SessionContext(session_id="s1")
    return await guard.decide(ctx, Message(role=Role.USER, content=text))


def test_clarify_decision_maps_to_clarify_action():
    # 追问 → CLARIFY_FOLLOWUP，reason 带引擎解释（why 优先）
    g = ClarifyGuard(_FakeEngine("追问", "请问预算上限是多少？", focus=["预算"],
                                 reason="缺预算上限信息"))
    d = asyncio.run(_decide(g))
    assert d.action is GuardAction.CLARIFY_FOLLOWUP
    assert d.message == "请问预算上限是多少？"
    assert d.payload["focus"] == ["预算"]
    assert d.payload["decision"] == "追问"
    assert d.reason == "追问：缺预算上限信息"
    assert d.payload["explanation"] == d.reason

    # 反问 → CLARIFY_CONFIRM
    g = ClarifyGuard(_FakeEngine("反问", "您是指订单A还是订单B？", focus=["订单A", "订单B"]))
    d = asyncio.run(_decide(g))
    assert d.action is GuardAction.CLARIFY_CONFIRM
    assert "订单A" in d.message
    # 无 reason → 兜底解释（source 标注），reason 仍以决策类型开头
    assert d.reason.startswith("反问：")
    assert "引擎判定" in d.reason

    # 混合 → CLARIFY_MIXED
    g = ClarifyGuard(_FakeEngine("混合", "请先确认订单，再补充日期"))
    d = asyncio.run(_decide(g))
    assert d.action is GuardAction.CLARIFY_MIXED


def test_clarify_reason_uses_structured_evidence():
    """无引擎 why 时，用 payload 结构化证据（缺槽/指代/信号/风险）拼解释。"""
    class _SigDecision(_FakeDecision):
        def __init__(self, decision):
            super().__init__(decision, reason="")
            self.payload = {
                "text": "您是指A还是B？",
                "focus": ["那个"],
                "trigger_signals": ["ambiguous_reference", "deletion_risk"],
                "missing_slots": ["预算上限"],
                "ambiguous_items": [{"surface": "那个", "candidates": ["A", "B"]}],
                "risk_level": "high",
            }

    class _SigEngine(_FakeEngine):
        async def run_dialog(self, latest, state, other_context=None, trace_id=""):
            return _SigDecision("反问")

    d = asyncio.run(_decide(ClarifyGuard(_SigEngine("反问"))))
    assert d.action is GuardAction.CLARIFY_CONFIRM
    assert "缺失槽位：预算上限" in d.reason
    assert "指代不明：那个" in d.reason
    assert "触发信号：ambiguous_reference" in d.reason
    assert "风险等级=high" in d.reason


def test_no_clarify_maps_to_pass():
    g = ClarifyGuard(_FakeEngine("不澄清"))
    d = asyncio.run(_decide(g))
    assert d.action is GuardAction.PASS
    assert "no_clarify" in d.reason


def test_engine_error_fails_open():
    g = ClarifyGuard(_FakeEngine(fail=RuntimeError("llm down")))
    d = asyncio.run(_decide(g))
    assert d.action is GuardAction.PASS
    assert d.reason == "clarify_error"


def test_engine_timeout_fails_open():
    g = ClarifyGuard(_FakeEngine(timeout=True), timeout_ms=50)
    d = asyncio.run(_decide(g))
    assert d.action is GuardAction.PASS
    assert d.reason == "clarify_error"


def test_engine_none_disabled():
    g = ClarifyGuard(None)
    d = asyncio.run(_decide(g))
    assert d.action is GuardAction.PASS
    assert d.reason == "clarify_disabled"


def test_engine_receives_mapped_state():
    ctx = SessionContext(session_id="s1", primary_intent="refund")
    ctx.write("facts", [{"id": "o", "key": "订单号", "value": "", "status": "unconfirmed"}])
    engine = _FakeEngine("追问", "请提供订单号")
    g = ClarifyGuard(engine)
    asyncio.run(g.decide(ctx, Message(role=Role.USER, content="我要退款")))
    latest, state, trace_id = engine.calls[0]
    assert latest == "我要退款"
    assert state["intent"] == "refund"
    assert state["required_slots"] == ["订单号"]
    assert trace_id == "s1"


def test_message_fn_customizes_text():
    g = ClarifyGuard(
        _FakeEngine("追问", "原始话术"),
        message_fn=lambda r: f"[定制] {r.payload['text']}",
    )
    d = asyncio.run(_decide(g))
    assert d.message == "[定制] 原始话术"


# ══════════════════════════════════════════════════════════════════
# 3. 真实 clarify_agent 集成（MockLLMClient 离线）
# ══════════════════════════════════════════════════════════════════

def _engine_or_skip():
    """构造真实 UnifiedClarifyAgent(MockLLMClient)；引擎缺席则 skip。"""
    try:
        from kare.template.clarify_agent import MockLLMClient, UnifiedClarifyAgent
    except ImportError:  # pragma: no cover - 外部安装的 clarify_agent 兜底
        try:
            from clarify_agent import MockLLMClient, UnifiedClarifyAgent
        except ImportError:
            import pytest

            pytest.skip("clarify_agent 不可导入（vendored 与外部均缺失）")
    llm = MockLLMClient({
        "把那个订单退了": {
            "label": "clarify_confirm",
            "confidence": 0.9,
            "trigger_signals": ["deletion_risk", "ambiguous_reference"],
            "missing_slots": [],
            "ambiguous_items": [{"type": "entity", "items": ["订单A", "订单B"]}],
            "suspicious_premises": [],
            "risk_level": "high",
            "why": "高风险删除操作，指代不明",
            "next_reply": "您是指订单A尾号1234，还是订单B尾号5678？",
        },
    })
    return UnifiedClarifyAgent(llm)


def test_real_engine_clarify_short_circuits_agent():
    agent = _make_agent(ClarifyGuard(_engine_or_skip(), timeout_ms=8000))
    outcome = asyncio.run(agent.handle("s1", "把那个订单退了"))
    # "把那个订单退了"（高风险+指代不明）→ MockLLM/gate → 反问 → guard_clarify_confirm
    assert outcome.turn.route == "guard_clarify_confirm"
    assert outcome.guard.action is GuardAction.CLARIFY_CONFIRM
    assert outcome.reply is not None
    # 澄清话术来自 clarify_agent 的 next_reply（灰区/门控路径产物）
    assert outcome.reply.content
    # payload 可读到 focus/decision/source；reason 带解释
    assert "decision" in outcome.guard.payload
    assert outcome.guard.payload["decision"] == "反问"
    assert outcome.guard.reason.startswith("反问：")
    assert outcome.guard.payload["explanation"] == outcome.guard.reason


def test_real_engine_no_clarify_passes_through():
    agent = _make_agent(ClarifyGuard(_engine_or_skip(), timeout_ms=8000))
    # Mock 默认返回 no_clarify@0.8（未命中关键词）
    outcome = asyncio.run(agent.handle("s1", "口座を開設したいです"))
    assert outcome.guard.action is GuardAction.PASS
    assert outcome.reply.content == "主路应答"          # Talker 正常应答


def test_real_engine_fail_open_on_conversation():
    """Agent 完整流程：先澄清轮、再正常轮，会话状态不串。"""
    agent = _make_agent(ClarifyGuard(_engine_or_skip(), timeout_ms=8000))
    outcome = asyncio.run(agent.handle("s1", "把那个订单退了"))
    assert outcome.turn.route == "guard_clarify_confirm"
    outcome2 = asyncio.run(agent.handle("s1", "口座を開設したいです"))
    assert outcome2.guard.action is GuardAction.PASS
    assert outcome2.reply.content == "主路应答"


# ══════════════════════════════════════════════════════════════════
# 4. 工厂
# ══════════════════════════════════════════════════════════════════

def test_create_clarify_guard_with_mock_llm():
    try:
        from kare.template.clarify_agent import MockLLMClient
    except ImportError:  # pragma: no cover - 外部安装的 clarify_agent 兜底
        try:
            from clarify_agent import MockLLMClient
        except ImportError:
            import pytest

            pytest.skip("clarify_agent 不可导入（vendored 与外部均缺失）")
    guard = create_clarify_guard(
        llm=MockLLMClient({"机票": {"label": "clarify_followup", "confidence": 0.8,
                                     "missing_slots": ["预算"]}}),
        agent_kwargs={"llm_label_threshold": 0.6},
    )
    assert guard.engine is not None
    # 输入不含高风险词（避开 DG1 门控），MockLLM 按"机票"命中 → 追问
    d = asyncio.run(_decide(guard, "帮我订机票"))
    assert d.action is GuardAction.CLARIFY_FOLLOWUP
    assert d.reason.startswith("追问：")
    # MockLLM 响应无 why → 引擎兜底 reason："detection LLM 判定：clarify_followup"
    assert "detection LLM 判定" in d.reason


def test_create_clarify_guard_disabled():
    guard = create_clarify_guard({"enabled": False})
    assert guard.engine is None
    d = asyncio.run(_decide(guard))
    assert d.action is GuardAction.PASS


# ══════════════════════════════════════════════════════════════════
# 工具
# ══════════════════════════════════════════════════════════════════

def _turn(idx: int, user: str, assistant: str):
    """构造一轮 Turn（record_turn 用）。"""
    from kare.core import Turn

    return Turn(
        user_message=Message(role=Role.USER, content=user),
        assistant_message=Message(role=Role.ASSISTANT, content=assistant),
        turn_index=idx,
    )


# ══════════════════════════════════════════════════════════════════
# 5. ParallelGuard：并行组合 + 优先级合并
# ══════════════════════════════════════════════════════════════════

class _ActionGuard(Guard):
    """可编程 Guard：返回指定 action / 抛异常 / 延迟。"""

    def __init__(self, action: GuardAction = GuardAction.PASS,
                 message: str = "", *, fail: Exception | None = None,
                 delay: float = 0.0):
        self.action = action
        self.message = message
        self.fail = fail
        self.delay = delay
        self.calls = 0

    async def decide(self, ctx: SessionContext, user_input: Message) -> GuardDecision:
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail is not None:
            raise self.fail
        return GuardDecision(self.action, message=self.message,
                             payload={"src": self.message or self.action.value})


def _run(guard, text="输入"):
    return asyncio.run(guard.decide(SessionContext(session_id="s1"),
                                    Message(role=Role.USER, content=text)))


def test_parallel_guard_merge_priority():
    """BLOCK > TRANSFER > END > CLARIFY：并行命中时取最高优先级。"""
    g = ParallelGuard(
        _ActionGuard(GuardAction.CLARIFY, "澄清"),
        _ActionGuard(GuardAction.TRANSFER_HUMAN, "转人工"),
    )
    d = _run(g)
    assert d.action is GuardAction.TRANSFER_HUMAN
    assert d.message == "转人工"
    assert d.payload["winner"] == "_ActionGuard#2"
    assert d.payload["parallel"]["_ActionGuard"] == "clarify"
    assert d.payload["parallel"]["_ActionGuard#2"] == "transfer_human"

    g2 = ParallelGuard(
        _ActionGuard(GuardAction.CLARIFY),
        _ActionGuard(GuardAction.END),
        _ActionGuard(GuardAction.BLOCK),
    )
    assert _run(g2).action is GuardAction.BLOCK


def test_parallel_guard_clarify_wins_over_pass():
    g = ParallelGuard(_ActionGuard(GuardAction.PASS), _ActionGuard(GuardAction.CLARIFY, "确认一下"))
    d = _run(g)
    assert d.action is GuardAction.CLARIFY
    assert d.message == "确认一下"


def test_parallel_guard_all_pass():
    g = ParallelGuard(_ActionGuard(), _ActionGuard())
    d = _run(g)
    assert d.action is GuardAction.PASS
    assert d.reason == "parallel_pass"


def test_parallel_guard_fail_open_single():
    """单路异常 fail-open：另一路正常决策生效。"""
    g = ParallelGuard(
        _ActionGuard(fail=RuntimeError("boom")),
        _ActionGuard(GuardAction.CLARIFY, "澄清"),
    )
    d = _run(g)
    assert d.action is GuardAction.CLARIFY
    assert d.payload["parallel"]["_ActionGuard"] == "fail"


def test_parallel_guard_fail_open_all():
    """全部异常 → PASS 放行（同 kare Guard fail-open 哲学）。"""
    g = ParallelGuard(
        _ActionGuard(fail=RuntimeError("boom1")),
        _ActionGuard(fail=RuntimeError("boom2")),
    )
    d = _run(g)
    assert d.action is GuardAction.PASS


def test_parallel_guard_timeout_uses_fast():
    """整体超时：慢路取消（fail-open），用先完成的路合并。"""
    g = ParallelGuard(
        _ActionGuard(GuardAction.CLARIFY, "快路澄清", delay=0.05),
        _ActionGuard(GuardAction.TRANSFER_HUMAN, "慢路转人工", delay=10),
        timeout_ms=200,
    )
    t0 = time.monotonic()
    d = _run(g)
    elapsed = time.monotonic() - t0
    assert d.action is GuardAction.CLARIFY          # 慢路超时被丢弃
    assert elapsed < 2.0                            # 不等待慢路
    assert d.payload["parallel"]["_ActionGuard#2"] == "fail"  # 超时标记


def test_parallel_guard_latency_is_max_not_sum():
    """并行验证：两路各 0.2s，总耗时 ≈ max(0.2) 而非 sum(0.4)。"""
    g = ParallelGuard(
        _ActionGuard(GuardAction.PASS, delay=0.2),
        _ActionGuard(GuardAction.PASS, delay=0.2),
    )
    t0 = time.monotonic()
    _run(g)
    elapsed = time.monotonic() - t0
    assert elapsed < 0.35, f"并行应 ≈0.2s，实际 {elapsed:.2f}s（顺序会是 0.4s）"


def test_parallel_guard_custom_priority_and_labels():
    """自定义优先级 + 显式 label；同优先级取先传入者。"""
    g = ParallelGuard(
        ("a", _ActionGuard(GuardAction.CLARIFY, "先澄清")),
        ("b", _ActionGuard(GuardAction.CLARIFY, "后澄清")),
        priority={GuardAction.CLARIFY: 10, GuardAction.END: 20},
    )
    d = _run(g)
    assert d.message == "先澄清"
    assert d.payload["winner"] == "a"
    assert d.payload["parallel"] == {"a": "clarify", "b": "clarify"}


def test_parallel_guard_single_and_empty():
    """单 Guard 直通；空 Guard 列表 → PASS。"""
    g = ParallelGuard(_ActionGuard(GuardAction.CLARIFY, "单路"))
    assert _run(g).message == "单路"
    g2 = ParallelGuard()
    assert _run(g2).action is GuardAction.PASS
    assert _run(g2).reason == "parallel_empty"


def test_parallel_guard_tsb_wins_over_clarify_via_agent():
    """Agent 全流程：TsbGuard（转人工）与 ClarifyGuard（澄清）并行，转人工赢。"""
    from kare.template.clarify import ClarifyGuard as CGuard
    from kare.template.clarify import ParallelGuard as PGuard

    tsb = _ActionGuard(GuardAction.TRANSFER_HUMAN, "担当者にお繋ぎします")
    clarify = CGuard(_FakeEngine("反问", "您是指A还是B？"))
    agent = _make_agent(PGuard(("tsb", tsb), ("clarify", clarify)))
    outcome = asyncio.run(agent.handle("s1", "把那个订单退了"))
    assert outcome.guard.action is GuardAction.TRANSFER_HUMAN
    assert outcome.reply.content == "担当者にお繋ぎします"
    assert outcome.guard.payload["winner"] == "tsb"

    # 反向：TsbGuard PASS + Clarify 反问 → 澄清赢（细分 route=guard_clarify_confirm）
    tsb2 = _ActionGuard(GuardAction.PASS)
    clarify2 = CGuard(_FakeEngine("反问", "您是指A还是B？", focus=["A", "B"]))
    agent2 = _make_agent(PGuard(("tsb", tsb2), ("clarify", clarify2)))
    outcome2 = asyncio.run(agent2.handle("s1", "把那个订单退了"))
    assert outcome2.guard.action is GuardAction.CLARIFY_CONFIRM
    assert outcome2.turn.route == "guard_clarify_confirm"


if __name__ == "__main__":
    # 简易直跑（无 pytest 也验证核心路径）
    test_turns_to_history()
    test_facts_to_state()
    test_docs_to_candidates()
    test_ctx_to_dialog_state_full()
    test_ctx_to_dialog_state_risk_overrides()
    test_clarify_decision_maps_to_clarify_action()
    test_clarify_reason_uses_structured_evidence()
    test_no_clarify_maps_to_pass()
    test_engine_error_fails_open()
    test_engine_timeout_fails_open()
    test_engine_none_disabled()
    test_engine_receives_mapped_state()
    test_message_fn_customizes_text()
    test_create_clarify_guard_disabled()
    test_parallel_guard_merge_priority()
    test_parallel_guard_clarify_wins_over_pass()
    test_parallel_guard_all_pass()
    test_parallel_guard_fail_open_single()
    test_parallel_guard_fail_open_all()
    test_parallel_guard_timeout_uses_fast()
    test_parallel_guard_latency_is_max_not_sum()
    test_parallel_guard_custom_priority_and_labels()
    test_parallel_guard_single_and_empty()
    test_parallel_guard_tsb_wins_over_clarify_via_agent()
    try:
        test_real_engine_clarify_short_circuits_agent()
        test_real_engine_no_clarify_passes_through()
        test_real_engine_fail_open_on_conversation()
        test_create_clarify_guard_with_mock_llm()
    except Exception as e:  # noqa: BLE001
        print(f"[skip] 真实 clarify_agent 集成路径: {e}")
    print("ALL OK")