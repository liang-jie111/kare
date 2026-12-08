"""回复生成器：优先使用 LLM 在分类时出具的 next_reply，否则用 LLM 生成。"""
import logging

from .labels import DialogState, ClarifyDecision
from .llm_client import LLMClient

logger = logging.getLogger(__name__)

_REPLY_SYSTEM_PROMPT = """你是一个对话助手，请根据【分析结果】和【对话上下文】生成对用户的下一句回复。

要求：
- 自然、简洁、友好
- 若是追问（clarify_followup）：请直接问缺失的信息
- 若是反问（clarify_confirm）：请让用户确认/选择
- 若是混合（mixed_clarify）：请同时包含确认和追问
- 若无需澄清（no_clarify）：直接告诉用户正在处理或确认执行即可
- 不要多余的解释，一句话以内
- 回复语言必须与【当前用户话语】相同（用户用日语则日语，用中文则中文）
"""


REPLY_FEW_SHOT = """【示例】
当前用户话语：帮我订去上海的票
策略：clarify_followup
回复：请问您从哪个城市出发？坐高铁还是飞机？

当前用户话语：把那个订单退了
策略：clarify_confirm
歧义：那个 → 订单A, 订单B
回复：您是指订单A尾号1234，还是订单B尾号5678？

当前用户话语：好的，退订单A
策略：no_clarify
回复：已为您取消订单A。

当前用户话语：帮我查一下余额
策略：no_clarify
回复：好的，正在为您查询账户余额。
"""


class ReplyGenerator:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def generate(self, decision: ClarifyDecision,
                 state: DialogState, latest: str) -> str:
        # 优先使用分类 LLM 已在 JSON 中出具的 next_reply
        if decision.next_reply:
            return decision.next_reply
        # 否则用 LLM 根据完整上下文生成回复
        return self._generate_with_llm(decision, state, latest)

    def _generate_with_llm(self, decision: ClarifyDecision,
                           state: DialogState, latest: str) -> str:
        prompt = self._build_reply_prompt(decision, state, latest)
        raw = self.llm.chat(prompt, temperature=0.3)
        raw = raw.strip().strip('"').strip("'")
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        # MockLLM 返回的是 JSON（分类结果）而非自然语言
        if raw.startswith("{") and "label" in raw:
            return ""
        return raw

    def _build_reply_prompt(self, decision: ClarifyDecision,
                            state: DialogState, latest: str) -> str:
        history_lines = []
        for turn in state.history[-5:]:
            role = "用户" if turn.get("role") == "user" else "智能体"
            history_lines.append(f"{role}：{turn.get('content', '')}")
        history_text = "\n".join(history_lines) or "（无）"

        amb_text = ""
        if decision.ambiguous_items:
            parts = []
            for item in decision.ambiguous_items:
                s = item.get("surface", "")
                cands = item.get("candidates", [])
                if cands:
                    parts.append(f"{s} → {', '.join(cands)}")
                else:
                    parts.append(s)
            amb_text = "歧义：" + "；".join(parts)

        slot_text = ""
        if decision.missing_slots:
            slot_text = "缺失信息：" + "、".join(decision.missing_slots)

        prompt = (
            f"{_REPLY_SYSTEM_PROMPT}\n\n"
            f"{REPLY_FEW_SHOT}\n\n"
            f"【对话历史】\n{history_text}\n\n"
            f"【当前用户话语】\n{latest}\n\n"
            f"【分析结果】\n"
            f"策略：{decision.label.value}\n"
            f"理由：{decision.why}\n"
        )
        if slot_text:
            prompt += f"{slot_text}\n"
        if amb_text:
            prompt += f"{amb_text}\n"
        prompt += "请只输出回复内容，不要输出其他文字。"
        return prompt