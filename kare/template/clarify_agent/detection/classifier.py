"""LLM 策略分类器：将对话映射到四种澄清标签。"""
from .labels import ClarifyLabel, DialogState, ClarifyDecision
from .llm_client import LLMClient
from .prompts import build_prompt
from .utils import parse_json_output


_LABEL_MAP = {l.value: l for l in ClarifyLabel}


class ClarifyClassifier:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def classify(self, latest: str, state: DialogState) -> ClarifyDecision:
        prompt = build_prompt(state.history, latest, state)
        raw_text = self.llm.chat(prompt, temperature=0.0)

        try:
            raw = parse_json_output(raw_text)
        except Exception:
            # 解析失败：保守地走确认兜底
            return ClarifyDecision(
                label=ClarifyLabel.CONFIRM,
                confidence=0.3,
                why="LLM 输出无法解析，进入确认兜底",
                risk_level="medium",
            )

        label = _LABEL_MAP.get(str(raw.get("label", "")).strip(), ClarifyLabel.NONE)
        return ClarifyDecision(
            label=label,
            confidence=float(raw.get("confidence", 0.0) or 0.0),
            trigger_signals=list(raw.get("trigger_signals") or []),
            missing_slots=list(raw.get("missing_slots") or []),
            ambiguous_items=list(raw.get("ambiguous_items") or []),
            suspicious_premises=list(raw.get("suspicious_premises") or []),
            risk_level=str(raw.get("risk_level", "low") or "low"),
            why=str(raw.get("why", "") or ""),
            next_reply=str(raw.get("next_reply", "") or ""),
        )