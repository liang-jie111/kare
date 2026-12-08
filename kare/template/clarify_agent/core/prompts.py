"""集中管理所有提示词，便于 A/B 迭代与版本化。"""

SEMANTIC_CHECK_SYSTEM = """你是对话语义检查器。对用户最新话语逐项检查下列语义规则，\
只输出严格 JSON，不要任何解释性文本。

规则定义：
- intent_incomplete：出现"帮我弄一下""搞一下""处理下"等无宾语的空壳意图
- pronoun_unresolved：出现"那个""它""这个""那边"等指代词，且从前文无法确定唯一先行词
- open_goal_no_constraint：表达开放式目标（旅游、买房、学英语等），但无任何约束（目的地/预算/天数/范围等）
- vague_time_quantity：出现"好几天""很久""差不多""若干个""一些"等模糊时间或数量
- polysemy_ambiguity：出现多义词（如"苹果"可指水果/手机），且上下文无法消歧
- contradiction：话语内部或与近期上下文前后矛盾（如"不要辣，但要麻辣"）
- premise_conflict：用户预设前提与 state 中的系统事实冲突（如用户说已付款，state.paid=False）

输出 JSON schema：
{
  "intent_incomplete": bool,
  "pronoun_unresolved": bool,
  "open_goal_no_constraint": bool,
  "vague_time_quantity": bool,
  "polysemy_ambiguity": bool,
  "contradiction": bool,
  "premise_conflict": bool,
  "reason": "一句话说明哪些项被触发"
}"""