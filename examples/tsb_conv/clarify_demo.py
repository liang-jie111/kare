"""clarify_agent 嵌入演示（离线可跑，MockLLM 无需真实网络）。

演示 kare 的 Guard 层嵌入 clarify_agent 澄清决策后的完整流程：

1. **澄清输入**（如"把那个订单退了"——高风险 + 指代不明）
   → ClarifyGuard 判定 反问（clarify_confirm）→ GuardAction.CLARIFY 短路
   → Agent 取消 Talker，把澄清话术回给用户（route=guard_clarify）
2. **正常输入** → 不澄清（no_clarify）→ PASS 放行 → Talker 主路应答

离线设计：用 clarify_agent 的 MockLLMClient（纯标准库，关键词→预置分类），
不需要真实 LLM / KG 检索服务。真实接入方式见 app.py::_build_agent
（config.clarify.enabled=true 时自动 ChainedGuard(TsbGuard, ClarifyGuard)）。

运行（kare 仓库根）:
    python -m examples.tsb_conv.clarify_demo
    # 引擎已随仓库 vendored（kare.template.clarify_agent），无需外部仓库
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
# 引擎已随仓库 vendored（kare.template.clarify_agent），无需外部仓库路径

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
from kare.template.clarify import ClarifyGuard, ParallelGuard


# ══════════════════════════════════════════════════════════════════
# 演示用假组件（真实 tsb 场景：TsbGuard 4 路检测 + KcRagTalker + reasoner，
# 见 examples/tsb_conv/app.py::build_agent —— 此处只聚焦 clarify 链路）
# ══════════════════════════════════════════════════════════════════

class _PassGuard(Guard):
    """占位业务 Guard：演示 ChainedGuard 组合（真实场景为 TsbGuard）。"""

    async def decide(self, ctx: SessionContext, user_input: Message) -> GuardDecision:
        return GuardDecision(GuardAction.PASS, reason="demo_pass")


class _EchoTalker(Talker):
    async def respond(self, ctx: SessionContext, user_input: Message) -> TalkerResult:
        return TalkerResult(
            message=Message(role=Role.ASSISTANT, content=f"（主路应答）{user_input.content}"),
            route="demo_talker",
        )


class _EmptyReasoner(Reasoner):
    def build_tasks(self) -> list:
        return []


# ══════════════════════════════════════════════════════════════════
# 主流程
# ══════════════════════════════════════════════════════════════════

def _build_clarify_engine():
    """MockLLM：关键词 → 预置 classify JSON（与 clarify_agent 契约一致）。"""
    from kare.template.clarify_agent import MockLLMClient, UnifiedClarifyAgent

    llm = MockLLMClient({
        "把那个订单退了": {
            "label": "clarify_confirm",
            "confidence": 0.9,
            "trigger_signals": ["deletion_risk", "ambiguous_reference"],
            "missing_slots": [],
            "ambiguous_items": [{"type": "entity", "items": ["订单A", "订单B"]}],
            "suspicious_premises": [],
            "risk_level": "high",
            "why": "高风险删除操作且指代不明",
            "next_reply": "您是指订单A尾号1234，还是订单B尾号5678？",
        },
        "那个方案怎么样": {
            "label": "clarify_confirm",
            "confidence": 0.9,
            "trigger_signals": ["ambiguous_reference"],
            "missing_slots": [],
            "ambiguous_items": [{"type": "entity", "items": ["方案A", "方案B"]}],
            "suspicious_premises": [],
            "risk_level": "medium",
            "why": "指代不明",
            "next_reply": "您是指方案A，还是方案B？",
        },
    })
    return UnifiedClarifyAgent(llm, llm_label_policy="adopt", llm_label_threshold=0.65)


async def main() -> None:
    from kare.core import GuardAction

    try:
        engine = _build_clarify_engine()
    except ImportError as e:  # pragma: no cover
        print(f"[前置缺失] 无法导入 clarify_agent：{e}")
        print("请确认 /home/jianyu.chai/projects/clarify_agent 存在，或 pip install clarify_agent")
        return

    # 组合：业务 Guard（占位）∥ ClarifyGuard 并行执行，按优先级合并
    # （BLOCK/转人工/END > CLARIFY > PASS；tsb 场景 TsbGuard 的 END/转人工
    #  自动压过 ClarifyGuard 的 CLARIFY，且两路 LLM 并行、延迟=max）
    guard = ParallelGuard(("biz", _PassGuard()), ("clarify", ClarifyGuard(engine, timeout_ms=8000)))
    agent = Agent(guard=guard, talker=_EchoTalker(), reasoner=_EmptyReasoner())

    print("=" * 64)
    print("clarify_agent 嵌入 kare Guard 层 · 离线演示（MockLLM）")
    print("=" * 64)

    cases = [
        ("把那个订单退了", "高风险 + 指代不明 → 门控快路径反问（零 LLM）"),
        ("那个方案怎么样", "指代不明 → LLM 分类直通反问（llm_label）"),
        ("口座を開設したいです", "正常业务输入 → 不澄清放行"),
        ("帮我查一下余额", "普通查询 → 不澄清放行"),
    ]
    for text, expect in cases:
        outcome = await agent.handle("demo-session", text)
        route = outcome.turn.route
        action = outcome.guard.action
        reply = outcome.reply.content if outcome.reply else ""
        print(f"\n用户: {text}")
        print(f"  预期: {expect}")
        print(f"  route: {route}   guard: {action.value}")
        print(f"  坐席: {reply}")
        if action.value.startswith("clarify"):
            print(f"  reason: {outcome.guard.reason}")
            print(f"  focus: {outcome.guard.payload.get('focus')}")
            print(f"  source: {outcome.guard.payload.get('source')}")

    print("\n" + "=" * 64)
    print("演示说明：真实接入请开 config.json 的 clarify.enabled=true")
    print("（app.py::build_agent 会自动组合 ChainedGuard(TsbGuard, ClarifyGuard)）")
    print("=" * 64)


if __name__ == "__main__":
    asyncio.run(main())