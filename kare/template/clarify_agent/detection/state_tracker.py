"""多轮对话状态跟踪：维护历史、候选实体、确认状态。"""
from typing import List, Optional
from .labels import DialogState


CONFIRM_WORDS = ["确认", "是的", "对的", "对", "好", "可以", "没问题", "同意", "ok", "OK"]


class DialogStateTracker:
    def __init__(self, state: Optional[DialogState] = None):
        self.state = state or DialogState()

    # ---- 状态注入 ----
    def set_intent(self, intent: str) -> None:
        self.state.intent = intent

    def set_slots(self, slots: dict) -> None:
        self.state.slots.update(slots)

    def set_candidates(self, candidates: List[dict]) -> None:
        """candidates: [{"id": "A", "desc": "订单尾号1234"}...]"""
        self.state.candidate_entities = candidates

    def set_system_facts(self, facts: dict) -> None:
        self.state.system_facts.update(facts)

    # ---- 轮次更新 ----
    def update_user(self, utterance: str) -> None:
        self.state.history.append({"role": "user", "content": utterance})

    def update_agent(self, utterance: str) -> None:
        self.state.history.append({"role": "agent", "content": utterance})
        self.state.last_agent_question = utterance

    # ---- 辅助判断 ----
    def is_confirmation(self, utterance: str) -> bool:
        return any(w in utterance for w in CONFIRM_WORDS)

    def mark_confirmed(self) -> None:
        self.state.confirmed = True

    def reset_confirmed(self) -> None:
        self.state.confirmed = False

    def get_state(self) -> DialogState:
        return self.state