import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ════════════════════════════════════════════════════════════════
# 配置数据类
# ════════════════════════════════════════════════════════════════

@dataclass
class RuleConfig:
    reference_markers: List[str] = field(default_factory=lambda: [
        "それ", "あれ", "これ", "その", "この", "さっき", "どっち", "どちら",
        "它", "那个", "这个", "之前说的", "那个东西"
    ])
    ambiguous_words: Dict[str, List[str]] = field(default_factory=lambda: {
        "苹果": ["水果", "公司"],
        "下单": ["购买", "下订单"],
        "查一下": ["查询", "检查"]
    })
    slot_definitions: Dict[str, List[str]] = field(default_factory=lambda: {
        "book_flight": ["departure_city", "destination_city", "date"],
        "book_hotel": ["city", "check_in_date", "check_out_date"],
        "order_food": ["food_name", "quantity"]
    })
    out_of_scope_keywords: List[str] = field(default_factory=lambda: [
        "写代码", "查天气", "播放音乐", "讲笑话"
    ])
    topic_shift_threshold: float = 0.3

@dataclass
class ValidatorConfig:
    reference_markers: List[str] = field(default_factory=lambda: [
        "それ", "あれ", "これ", "その", "この", "さっき", "どっち", "どちら",
        "它", "那个", "这个", "之前说的"
    ])

@dataclass
class DecisionConfig:
    high_error_cost_intents: List[str] = field(default_factory=lambda: ["payment", "booking", "order"])
    clarify_threshold: float = 0.6
    trigger_cost: Dict[str, float] = field(default_factory=lambda: {
        "ambiguous_reference": 0.8,
        "missing_slot": 0.9,
        "semantic_ambiguity": 0.7,
        "topic_shift": 0.5,
        "logical_conflict": 0.9,
        "out_of_scope": 0.6,
    })
    # 动态阈值调整参数
    threshold_increase_per_clarify: float = 0.1   # 每次澄清后阈值增加
    max_threshold: float = 0.9                    # 阈值上限

@dataclass
class PipelineConfig:
    rule_config: RuleConfig = field(default_factory=RuleConfig)
    validator_config: ValidatorConfig = field(default_factory=ValidatorConfig)
    decision_config: DecisionConfig = field(default_factory=DecisionConfig)

# ════════════════════════════════════════════════════════════════
# 数据结构
# ════════════════════════════════════════════════════════════════

class TriggerType:
    AMBIGUOUS_REFERENCE = "ambiguous_reference"
    MISSING_SLOT = "missing_slot"
    SEMANTIC_AMBIGUITY = "semantic_ambiguity"
    TOPIC_SHIFT = "topic_shift"
    LOGICAL_CONFLICT = "logical_conflict"
    OUT_OF_SCOPE = "out_of_scope"

@dataclass
class Trigger:
    hit: bool = False
    evidence: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0
    source: str = ""                 # 'rule', 'llm', 'merged'
    invalid: bool = False
    invalid_reason: str = ""
    suppressed: bool = False
    suppress_reason: str = ""

@dataclass
class TriggerResult:
    triggers: Dict[str, Trigger] = field(default_factory=dict)
    def fired_triggers(self) -> List[str]:
        return [t for t, tr in self.triggers.items() if tr.hit]

@dataclass
class ContextSummary:
    primary_intent: str = ""
    confirmed_facts: Dict[str, Any] = field(default_factory=dict)
    pending_questions: List[str] = field(default_factory=list)
    covered_topics: List[str] = field(default_factory=list)
    gist: str = ""
    recent_entities: List[str] = field(default_factory=list)
    # 新增：跟踪对话轮次和澄清历史
    turn_count: int = 0
    clarify_count: int = 0
    user_impatience_signal: bool = False   # 用户是否表现出不耐烦

@dataclass
class ClarifyDecision:
    should_clarify: bool = False
    clarify_question: str = ""
    triggered_types: List[str] = field(default_factory=list)
    reason: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)

# ════════════════════════════════════════════════════════════════
# ① 规则快速扫描层
# ════════════════════════════════════════════════════════════════

class RuleFastScanner:
    def __init__(self, config: RuleConfig):
        self.config = config

    def scan(self, user_input: str, context: ContextSummary,
             nlu_result: Optional[Dict[str, Any]] = None) -> TriggerResult:
        result = TriggerResult()
        for t in [TriggerType.AMBIGUOUS_REFERENCE, TriggerType.MISSING_SLOT,
                  TriggerType.SEMANTIC_AMBIGUITY, TriggerType.TOPIC_SHIFT,
                  TriggerType.LOGICAL_CONFLICT, TriggerType.OUT_OF_SCOPE]:
            result.triggers[t] = Trigger()

        # 1. 指代歧义
        ref_markers_found = [m for m in self.config.reference_markers if m in user_input]
        if ref_markers_found and len(context.recent_entities) >= 2:
            trig = result.triggers[TriggerType.AMBIGUOUS_REFERENCE]
            trig.hit = True
            trig.evidence = {"span": ref_markers_found[0], "candidates": context.recent_entities[-2:]}
            trig.confidence = 0.7
            trig.source = "rule"

        # 2. 信息缺失
        intent = nlu_result.get("intent", "") if nlu_result else context.primary_intent
        if intent in self.config.slot_definitions:
            required = self.config.slot_definitions[intent]
            filled = set()
            if nlu_result:
                filled.update(nlu_result.get("slots", {}).keys())
            filled.update(context.confirmed_facts.keys())
            missing = [s for s in required if s not in filled]
            if missing:
                trig = result.triggers[TriggerType.MISSING_SLOT]
                trig.hit = True
                trig.evidence = {"slot_names": missing}
                trig.confidence = 0.9
                trig.source = "rule"

        # 3. 语义模糊
        for word, meanings in self.config.ambiguous_words.items():
            if word in user_input:
                trig = result.triggers[TriggerType.SEMANTIC_AMBIGUITY]
                trig.hit = True
                trig.evidence = {"word": word, "possible_meanings": meanings}
                trig.confidence = 0.6
                trig.source = "rule"
                break

        # 4. 话题跳跃
        if context.covered_topics:
            last_topic = context.covered_topics[-1]
            # 使用词级 Jaccard 相似度（简单实现）
            words1 = set(user_input.lower().split())
            words2 = set(last_topic.lower().split())
            if words2:
                jaccard = len(words1 & words2) / len(words2)
            else:
                jaccard = 0.0
            if jaccard < self.config.topic_shift_threshold:
                trig = result.triggers[TriggerType.TOPIC_SHIFT]
                trig.hit = True
                trig.evidence = {"from_topic": last_topic, "to_topic": user_input[:20]}
                trig.confidence = 0.5
                trig.source = "rule"

        # 5. 逻辑冲突（支持数值和简单实体变化）
        for key, value in context.confirmed_facts.items():
            if isinstance(value, (int, float)):
                numbers = re.findall(r'\d+', user_input)
                for num_str in numbers:
                    num = float(num_str)
                    if abs(num - value) > value * 0.5:
                        trig = result.triggers[TriggerType.LOGICAL_CONFLICT]
                        trig.hit = True
                        trig.evidence = {"fact_key": key, "old_value": value, "new_value": num}
                        trig.confidence = 0.8
                        trig.source = "rule"
                        break
            elif isinstance(value, str):
                # 简单检测：用户提到与已确认事实不同的实体
                # 此处仅演示，实际需结合NER
                if value in context.recent_entities and value not in user_input:
                    # 若最近实体中某实体未在用户输入中出现，且用户提到了新实体，可能冲突
                    pass  # 省略复杂逻辑
            if result.triggers[TriggerType.LOGICAL_CONFLICT].hit:
                break

        # 6. 超出能力
        for kw in self.config.out_of_scope_keywords:
            if kw in user_input:
                trig = result.triggers[TriggerType.OUT_OF_SCOPE]
                trig.hit = True
                trig.evidence = {"keyword": kw}
                trig.confidence = 0.95
                trig.source = "rule"
                break

        return result

# ════════════════════════════════════════════════════════════════
# ② 轻量 LLM 检测层（模拟，实际应替换为真实异步调用）
# ════════════════════════════════════════════════════════════════

class LLMDetector:
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}

    async def detect(self, user_input: str, context: ContextSummary,
                     history: List[Dict[str, str]]) -> TriggerResult:
        # 模拟 LLM 延迟和可能的异常
        try:
            await asyncio.sleep(0.3)  # 模拟 300ms
            # 实际中应调用 LLM API，并处理返回 JSON
            result = TriggerResult()
            for t in [TriggerType.AMBIGUOUS_REFERENCE, TriggerType.MISSING_SLOT,
                      TriggerType.SEMANTIC_AMBIGUITY, TriggerType.TOPIC_SHIFT,
                      TriggerType.LOGICAL_CONFLICT, TriggerType.OUT_OF_SCOPE]:
                result.triggers[t] = Trigger()

            # 模拟 LLM 输出：能够发现一些隐式歧义
            if "那个" in user_input or "それ" in user_input:
                amb = result.triggers[TriggerType.AMBIGUOUS_REFERENCE]
                amb.hit = True
                amb.evidence = {
                    "span": "那个" if "那个" in user_input else "それ",
                    "candidates": ["商品A", "商品B"]
                }
                amb.confidence = 0.85
                amb.source = "llm"

            # 模拟 LLM 检测到语义模糊（规则层未覆盖）
            if "苹果" in user_input and "水果" not in context.gist:
                sem = result.triggers[TriggerType.SEMANTIC_AMBIGUITY]
                sem.hit = True
                sem.evidence = {"word": "苹果", "possible_meanings": ["水果", "公司"]}
                sem.confidence = 0.75
                sem.source = "llm"

            return result
        except Exception as e:
            logger.warning(f"LLM detection failed: {e}", exc_info=True)
            # 返回空触发器
            empty = TriggerResult()
            for t in [TriggerType.AMBIGUOUS_REFERENCE, TriggerType.MISSING_SLOT,
                      TriggerType.SEMANTIC_AMBIGUITY, TriggerType.TOPIC_SHIFT,
                      TriggerType.LOGICAL_CONFLICT, TriggerType.OUT_OF_SCOPE]:
                empty.triggers[t] = Trigger()
            return empty

# ════════════════════════════════════════════════════════════════
# ③ 确定性校验与仲裁层
# ════════════════════════════════════════════════════════════════

class ValidatorArbiter:
    def __init__(self, config: ValidatorConfig):
        self.config = config

    def validate_and_arbitrate(self, trigger_result: TriggerResult,
                               user_input: str,
                               rewritten_query: Optional[str] = None,
                               nlu_result: Optional[Dict[str, Any]] = None,
                               context: Optional[ContextSummary] = None) -> TriggerResult:
        self._l1_validate(trigger_result, user_input)
        self._l2_arbitrate(trigger_result, user_input, rewritten_query, nlu_result, context)
        return trigger_result

    def _l1_validate(self, result: TriggerResult, user_input: str):
        # 指代歧义校验
        amb = result.triggers.get(TriggerType.AMBIGUOUS_REFERENCE)
        if amb and amb.hit:
            span = str(amb.evidence.get("span", "")).strip()
            if not span or span not in user_input:
                amb.hit = False
                amb.invalid = True
                amb.invalid_reason = "span_not_verbatim"
            else:
                cands = [str(c).strip() for c in amb.evidence.get("candidates", []) if str(c).strip()]
                uniq = list(dict.fromkeys(cands))
                if len(uniq) < 2:
                    amb.hit = False
                    amb.invalid = True
                    amb.invalid_reason = "candidates_lt_2"

        # 话题跳跃校验
        ts = result.triggers.get(TriggerType.TOPIC_SHIFT)
        if ts and ts.hit:
            from_t = str(ts.evidence.get("from_topic", "")).strip()
            to_t = str(ts.evidence.get("to_topic", "")).strip()
            if not from_t or not to_t or from_t == to_t:
                ts.hit = False
                ts.invalid = True
                ts.invalid_reason = "topic_fields_invalid"

        # 信息缺失校验：槽位名必须在定义的槽位集合中
        ms = result.triggers.get(TriggerType.MISSING_SLOT)
        if ms and ms.hit:
            slot_names = ms.evidence.get("slot_names", [])
            # 这里假设有一个全局槽位定义，实际应从配置获取
            all_slots = {"departure_city", "destination_city", "date", "city", "check_in_date", "check_out_date", "food_name", "quantity"}
            if not all(isinstance(s, str) and s in all_slots for s in slot_names):
                ms.hit = False
                ms.invalid = True
                ms.invalid_reason = "invalid_slot_names"

    def _l2_arbitrate(self, result: TriggerResult, user_input: str,
                      rewritten_query: Optional[str], nlu_result: Optional[Dict[str, Any]],
                      context: Optional[ContextSummary]):
        # 指代歧义仲裁
        amb = result.triggers.get(TriggerType.AMBIGUOUS_REFERENCE)
        if amb and amb.hit:
            if not any(m in user_input for m in self.config.reference_markers):
                amb.hit = False
                amb.suppressed = True
                amb.suppress_reason = "no_reference_marker"
            elif rewritten_query and not any(m in rewritten_query for m in self.config.reference_markers):
                amb.hit = False
                amb.suppressed = True
                amb.suppress_reason = "reference_resolved_by_query_rewrite"
            # 若 rewritten_query 为空，保留（fail-safe）

        # 信息缺失仲裁：检查槽位是否已通过 rewrite 或 NLU 填充
        ms = result.triggers.get(TriggerType.MISSING_SLOT)
        if ms and ms.hit:
            missing = set(ms.evidence.get("slot_names", []))
            # 从 rewritten_query 或 nlu_result 中提取已填充的槽位（简化：假设 rewrite 包含所有槽位信息）
            if rewritten_query:
                # 实际应使用 NER 或槽位填充器，此处简化判断：若 rewrite 中含有槽位名，则认为已填充
                for slot in list(missing):
                    # 简单检查：槽位名出现在 rewritten_query 中（仅演示）
                    if slot.replace("_", " ") in rewritten_query.lower():
                        missing.remove(slot)
            if nlu_result:
                nlu_slots = nlu_result.get("slots", {})
                for slot in list(missing):
                    if slot in nlu_slots and nlu_slots[slot]:
                        missing.remove(slot)
            if not missing:
                ms.hit = False
                ms.suppressed = True
                ms.suppress_reason = "slots_filled_by_system"
            else:
                ms.evidence["slot_names"] = list(missing)

        # 语义模糊仲裁：若上下文中已有明确解释则压制
        sem = result.triggers.get(TriggerType.SEMANTIC_AMBIGUITY)
        if sem and sem.hit:
            word = sem.evidence.get("word", "")
            if context and word in context.gist:
                # 假设 gist 包含消歧信息
                sem.hit = False
                sem.suppressed = True
                sem.suppress_reason = "disambiguated_by_context"

        # 话题跳跃仲裁：若对话管理模块已确认话题不变则压制
        # （这里简化，假设 context 中有 covered_topics，且无新话题指示）
        ts = result.triggers.get(TriggerType.TOPIC_SHIFT)
        if ts and ts.hit:
            if context and context.covered_topics:
                # 若当前用户输入与最近话题相似度不低，则压制（实际应重新计算）
                # 此处仅为演示，不重复计算，直接根据规则层证据判断
                pass

# ════════════════════════════════════════════════════════════════
# ④ 澄清决策与生成层
# ════════════════════════════════════════════════════════════════

class DecisionMaker:
    def __init__(self, config: DecisionConfig):
        self.config = config

    def decide(self, trigger_result: TriggerResult,
               context: ContextSummary,
               nlu_result: Optional[Dict[str, Any]] = None) -> ClarifyDecision:
        fired = trigger_result.fired_triggers()
        decision = ClarifyDecision()
        if not fired:
            return decision

        # 计算基础风险分数
        total_risk = 0.0
        intent = nlu_result.get("intent", context.primary_intent) if nlu_result else context.primary_intent
        intent_high_cost = intent in self.config.high_error_cost_intents

        for t in fired:
            trig = trigger_result.triggers[t]
            cost = self.config.trigger_cost.get(t, 0.5)
            confidence = trig.confidence
            risk = cost * confidence
            if intent_high_cost:
                risk *= 1.2
            total_risk += risk

        # 动态阈值调整：根据对话轮次和澄清历史
        dynamic_threshold = self.config.clarify_threshold
        dynamic_threshold += context.clarify_count * self.config.threshold_increase_per_clarify
        dynamic_threshold = min(dynamic_threshold, self.config.max_threshold)
        if context.user_impatience_signal:
            dynamic_threshold += 0.1  # 用户不耐烦时提高阈值

        decision.meta["dynamic_threshold"] = dynamic_threshold
        decision.meta["total_risk"] = total_risk

        if total_risk >= dynamic_threshold:
            decision.should_clarify = True
            decision.triggered_types = fired
            decision.reason = f"risk={total_risk:.2f} >= threshold={dynamic_threshold:.2f}"
            generator = ClarifyQuestionGenerator()
            decision.clarify_question = generator.generate(fired, trigger_result, context)
        else:
            decision.should_clarify = False
            decision.reason = f"risk={total_risk:.2f} < threshold={dynamic_threshold:.2f}"

        return decision

class ClarifyQuestionGenerator:
    def __init__(self):
        self.templates = {
            TriggerType.AMBIGUOUS_REFERENCE: "您说的“{span}”是指 {candidates} 中的哪一个？",
            TriggerType.MISSING_SLOT: "请问您能提供 {slots} 信息吗？",
            TriggerType.SEMANTIC_AMBIGUITY: "您说的“{word}”是指 {meanings} 吗？",
            TriggerType.TOPIC_SHIFT: "您是想切换话题到“{to_topic}”吗？",
            TriggerType.LOGICAL_CONFLICT: "您之前提到 {key} 为 {old}，现在又说 {new}，请问以哪个为准？",
            TriggerType.OUT_OF_SCOPE: "抱歉，我目前无法处理“{keyword}”相关的问题，您可以换个问法吗？"
        }

    def generate(self, fired_types: List[str], trigger_result: TriggerResult,
                 context: ContextSummary) -> str:
        if not fired_types:
            return ""
        # 简单合并：将所有触发器的问题拼接（用分号分隔）
        questions = []
        for t in fired_types:
            trig = trigger_result.triggers[t]
            template = self.templates.get(t, "请问您能再详细说明一下吗？")
            ev = trig.evidence
            try:
                if t == TriggerType.AMBIGUOUS_REFERENCE:
                    candidates = " 或 ".join([str(c) for c in ev.get("candidates", [])])
                    q = template.format(span=ev.get("span", ""), candidates=candidates)
                elif t == TriggerType.MISSING_SLOT:
                    slots = "、".join(ev.get("slot_names", []))
                    q = template.format(slots=slots)
                elif t == TriggerType.SEMANTIC_AMBIGUITY:
                    meanings = " 或 ".join(ev.get("possible_meanings", []))
                    q = template.format(word=ev.get("word", ""), meanings=meanings)
                elif t == TriggerType.TOPIC_SHIFT:
                    q = template.format(to_topic=ev.get("to_topic", ""))
                elif t == TriggerType.LOGICAL_CONFLICT:
                    q = template.format(key=ev.get("fact_key", ""), old=ev.get("old_value", ""), new=ev.get("new_value", ""))
                elif t == TriggerType.OUT_OF_SCOPE:
                    q = template.format(keyword=ev.get("keyword", ""))
                else:
                    q = "请问您能再详细说明一下吗？"
                questions.append(q)
            except KeyError:
                questions.append("请问您能再详细说明一下吗？")
        return "；".join(questions)

# ════════════════════════════════════════════════════════════════
# ⑤ 协调管道
# ════════════════════════════════════════════════════════════════

class ClarifyTriggerPipeline:
    def __init__(self, config: PipelineConfig = None):
        self.config = config or PipelineConfig()
        self.rule_scanner = RuleFastScanner(self.config.rule_config)
        self.llm_detector = LLMDetector()
        self.validator_arbiter = ValidatorArbiter(self.config.validator_config)
        self.decision_maker = DecisionMaker(self.config.decision_config)

    async def process(self,
                      user_input: str,
                      context: ContextSummary,
                      history: List[Dict[str, str]],
                      nlu_result: Optional[Dict[str, Any]] = None,
                      rewritten_query: Optional[str] = None) -> ClarifyDecision:
        start = time.monotonic()

        # 1. 并行执行规则扫描和 LLM 检测
        rule_task = asyncio.create_task(self._run_rule_scan(user_input, context, nlu_result))
        llm_task = asyncio.create_task(self.llm_detector.detect(user_input, context, history))
        rule_result, llm_result = await asyncio.gather(rule_task, llm_task)

        # 2. 融合：取并集，保留来源信息（若两者都命中，优先采用置信度高的）
        merged = TriggerResult()
        for t in [TriggerType.AMBIGUOUS_REFERENCE, TriggerType.MISSING_SLOT,
                  TriggerType.SEMANTIC_AMBIGUITY, TriggerType.TOPIC_SHIFT,
                  TriggerType.LOGICAL_CONFLICT, TriggerType.OUT_OF_SCOPE]:
            rule_trig = rule_result.triggers[t]
            llm_trig = llm_result.triggers[t]
            if rule_trig.hit and llm_trig.hit:
                # 选择置信度较高的，并合并证据（取并集）
                if llm_trig.confidence >= rule_trig.confidence:
                    chosen = llm_trig
                    # 合并证据：不覆盖已有键
                    for k, v in rule_trig.evidence.items():
                        if k not in chosen.evidence:
                            chosen.evidence[k] = v
                else:
                    chosen = rule_trig
                    for k, v in llm_trig.evidence.items():
                        if k not in chosen.evidence:
                            chosen.evidence[k] = v
                chosen.source = "merged"
                merged.triggers[t] = chosen
            elif rule_trig.hit:
                merged.triggers[t] = rule_trig
            elif llm_trig.hit:
                merged.triggers[t] = llm_trig
            else:
                merged.triggers[t] = Trigger()   # 未命中
        logger.debug(f"Merged triggers: {merged.fired_triggers()}")

        # 3. 校验仲裁
        self.validator_arbiter.validate_and_arbitrate(
            merged, user_input, rewritten_query, nlu_result, context
        )
        logger.debug(f"After validation: {merged.fired_triggers()}")

        # 4. 决策生成
        decision = self.decision_maker.decide(merged, context, nlu_result)
        decision.meta["latency_ms"] = int((time.monotonic() - start) * 1000)
        logger.info(
            f"Clarify decision: should={decision.should_clarify}, "
            f"triggers={decision.triggered_types}, reason={decision.reason}, "
            f"latency={decision.meta['latency_ms']}ms"
        )
        return decision

    async def _run_rule_scan(self, user_input, context, nlu_result):
        # 规则扫描是同步的，但为了统一并行，这里直接返回结果
        return self.rule_scanner.scan(user_input, context, nlu_result)

# ════════════════════════════════════════════════════════════════
# 示例使用与简单测试
# ════════════════════════════════════════════════════════════════

async def run_example():
    config = PipelineConfig()
    pipeline = ClarifyTriggerPipeline(config)

    # 构造上下文
    ctx = ContextSummary(
        primary_intent="book_flight",
        confirmed_facts={"departure_city": "东京", "date": "2025-01-15"},
        covered_topics=["订机票"],
        recent_entities=["东京", "大阪", "北京"],
        turn_count=1,
        clarify_count=0,
        user_impatience_signal=False
    )

    # 示例1：指代歧义已被 rewrite 解析，且缺目的地
    user_input = "那我要去那里的话，什么时候出发？"
    nlu_result = {"intent": "book_flight", "slots": {}}
    rewritten_query = "我要去大阪的话，什么时候出发？"
    dec = await pipeline.process(user_input, ctx, [], nlu_result, rewritten_query)
    print("\n示例1:")
    print(f"输入: {user_input}")
    print(f"是否澄清: {dec.should_clarify}, 问题: {dec.clarify_question}")
    print(f"原因: {dec.reason}")

    # 示例2：信息缺失明显
    user_input2 = "帮我订张机票"
    nlu_result2 = {"intent": "book_flight", "slots": {"departure_city": "东京"}}  # 缺目的地和日期
    dec2 = await pipeline.process(user_input2, ctx, [], nlu_result2, None)
    print("\n示例2:")
    print(f"输入: {user_input2}")
    print(f"是否澄清: {dec2.should_clarify}, 问题: {dec2.clarify_question}")
    print(f"原因: {dec2.reason}")

    # 示例3：无歧义完整信息
    user_input3 = "从东京到大阪的机票，1月15日出发"
    nlu_result3 = {"intent": "book_flight", "slots": {"departure_city": "东京", "destination_city": "大阪", "date": "2025-01-15"}}
    dec3 = await pipeline.process(user_input3, ctx, [], nlu_result3, None)
    print("\n示例3:")
    print(f"输入: {user_input3}")
    print(f"是否澄清: {dec3.should_clarify}, 问题: {dec3.clarify_question}")
    print(f"原因: {dec3.reason}")

if __name__ == "__main__":
    asyncio.run(run_example())