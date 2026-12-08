"""主入口：编排预检(规则) → 分类(LLM) → 后检(规则) → 回复生成。"""
from copy import deepcopy
from typing import List, Optional

from .labels import DialogState, ClarifyDecision
from .llm_client import LLMClient
from .classifier import ClarifyClassifier
from .rule_guard import RuleGuard
from .responder import ReplyGenerator
from .state_tracker import CONFIRM_WORDS


class ClarifyAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm
        self.classifier = ClarifyClassifier(llm)
        self.guard = RuleGuard()
        self.responder = ReplyGenerator(llm)

    def run(self, latest: str, state: DialogState) -> ClarifyDecision:
        # Stage 1: 规则预检（在 LLM 之前）
        decision = self.guard.pre_check(latest, state)
        if decision is not None:
            # pre_check 的输出仍走 apply() 规则 3（低置信度兜底）
            # 规则 2/4 因 pre_check 没有 missing_slots/ambiguous_items 自动跳过
            decision = self.guard.apply(decision, latest, state)
            decision.next_reply = self.responder.generate(decision, state, latest)
            return decision

        # Stage 2: LLM 分类
        decision = self.classifier.classify(latest, state)

        # Stage 3: 规则后检（修正/兜底 LLM 输出）
        decision = self.guard.apply(decision, latest, state)

        # Stage 4: 回复生成
        decision.next_reply = self.responder.generate(decision, state, latest)
        return decision

    # ──────────────────────────────────────────────
    #  多轮对话处理
    # ──────────────────────────────────────────────

    def process_conversation(self, turns: list,
                              initial_state: Optional[DialogState] = None) -> List[ClarifyDecision]:
        """处理完整多轮对话，逐句判断每个 user turn 的澄清需求。"""
        state = deepcopy(initial_state) if initial_state is not None else DialogState()
        decisions = []

        for i, turn in enumerate(turns):
            role = turn.get("role", "")
            content = turn.get("content", "")

            if role == "user":
                decision = self.run(content, state)
                decisions.append(decision)

                state.history.append({"role": "user", "content": content})

                if self._is_user_confirmation(content):
                    state.confirmed = True

                if decision.risk_level:
                    state.risk_level = decision.risk_level

            elif role == "agent":
                state.history.append({"role": "agent", "content": content})
                state.last_agent_question = content

        return decisions

    @staticmethod
    def _is_user_confirmation(text: str) -> bool:
        return any(w in text for w in CONFIRM_WORDS)