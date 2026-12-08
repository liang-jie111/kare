"""构建 ClarifyAgent 的提示词。"""
import json
from .labels import DialogState


# 被 llm_client.py 引用的标记常量，修改 prompt 格式时需同步
LATEST_UTT_MARKER = "【用户最新话语】"
HISTORY_MARKER = "【对话历史】"
STATE_MARKER = "【对话状态】"


SYSTEM_PROMPT = """你是 ClarifyAgent，一个对话澄清策略判别智能体。你的任务不是直接回答用户，
而是判断智能体下一轮应该采用哪种澄清策略，并生成回复。

【标签定义】
1. clarify_followup：澄清追问。用户信息缺失、意图不完整、约束模糊，需要主动提问补充。核心：缺什么问什么。
2. clarify_confirm：澄清反问。智能体理解不确定，或发现指代、多义、矛盾、可疑前提、高风险、反讽，
   需要用户确认、否认或选择。核心：我理解成 X，对吗？是 X 还是 Y？
3. mixed_clarify：混合追问反问。同时需要“确认理解/高风险确认”和“补充缺失信息”。
4. no_clarify：不澄清。信息足够、意图明确、低风险、上下文可解析、用户已确认，直接回答或执行。

【决策优先级】
- 高风险/不可逆/权限操作：必须 clarify_confirm；若同时缺槽位，用 mixed_clarify。
- 事实矛盾、可疑前提、低置信度、多候选意图、情绪反讽：clarify_confirm；若缺槽位，mixed_clarify。
- 指代不明：有候选实体时用 clarify_confirm 让用户二选一；无候选时用 clarify_followup 让用户补充。
- 多义词：clarify_confirm，给出候选含义。
- 槽位缺失、模糊时间/数量/范围、开放需求：clarify_followup。
- 信息足够且低风险：no_clarify。
- 不要询问已知信息；能从上下文推断的不要问；一次最多问 2-3 个关键问题。

【输出格式：严格 JSON】
{
  "label": "clarify_followup|clarify_confirm|mixed_clarify|no_clarify",
  "confidence": 0.0,
  "trigger_signals": ["..."],
  "missing_slots": ["..."],
  "ambiguous_items": [{"surface": "那个", "candidates": ["A", "B"], "type": "指代"}],
  "suspicious_premises": ["..."],
  "risk_level": "low|medium|high",
  "why": "一句话理由",
  "next_reply": "给用户的下一轮回复"
}

【输出语言】
- next_reply 与 why 必须使用与【用户最新话语】相同的语言生成。
- 用户用日语则用日语，用中文则用中文，其他语言同理。
- 上面示例仅为格式示范，语言一律跟随用户。
"""


FEW_SHOT = """【示例】
用户：帮我订去上海的票。
输出：{"label":"clarify_followup","confidence":0.9,"trigger_signals":["槽位缺失"],"missing_slots":["出发城市","出发日期","交通方式"],"ambiguous_items":[],"suspicious_premises":[],"risk_level":"low","why":"订票缺出发城市、日期、交通方式","next_reply":"请问您从哪个城市出发？哪天出发？坐高铁还是飞机？"}

用户：把那个订单退了。（历史存在订单A和订单B）
输出：{"label":"clarify_confirm","confidence":0.88,"trigger_signals":["指代不明","高风险退款"],"missing_slots":[],"ambiguous_items":[{"surface":"那个","candidates":["订单A尾号1234","订单B尾号5678"],"type":"指代"}],"suspicious_premises":[],"risk_level":"high","why":"指代不明且退款不可逆","next_reply":"您是指订单A尾号1234，还是订单B尾号5678？退款不可撤销，请确认。"}

用户：把那个便宜点的方案取消，尽快。
输出：{"label":"mixed_clarify","confidence":0.9,"trigger_signals":["指代不明","范围模糊","高风险取消"],"missing_slots":["预算上限"],"ambiguous_items":[{"surface":"那个","candidates":["方案A","方案B"],"type":"指代"}],"suspicious_premises":[],"risk_level":"high","why":"同时存在指代不明、模糊范围与高风险取消","next_reply":"您是指方案A还是方案B？另外“便宜点”是指预算低于多少？确认取消后不可恢复。"}

用户：帮我订明天上午9点从北京到上海的高铁票，1人。
输出：{"label":"no_clarify","confidence":0.95,"trigger_signals":[],"missing_slots":[],"ambiguous_items":[],"suspicious_premises":[],"risk_level":"low","why":"信息足够","next_reply":"好的，我为您查询并预订。"}
"""


def build_prompt(history: list, latest: str, state: DialogState) -> str:
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"{FEW_SHOT}\n\n"
        f"【对话历史】\n{_fmt_history(history)}\n\n"
        f"【对话状态】\n{json.dumps(state.to_prompt_dict(), ensure_ascii=False, indent=2)}\n\n"
        f"【用户最新话语】\n{latest}\n\n"
        f"请只输出 JSON，不要输出其他文字。"
    )


def _fmt_history(history: list) -> str:
    if not history:
        return "（无）"
    lines = []
    for turn in history[-10:]:  # 只保留最近 10 轮
        role = "用户" if turn.get("role") == "user" else "智能体"
        lines.append(f"{role}：{turn.get('content', '')}")
    return "\n".join(lines)