# README.md

```markdown
# ClarifyAgent · 多轮对话澄清决策智能体

一个用于**多轮对话**场景的澄清决策框架：判断智能体是否需要对用户最新话语发起
**澄清追问 / 澄清反问 / 混合提问 / 不澄清**，并给出最终执行的输出。

框架融合了 **硬规则门控 + 双通道评分 + LLM 灰区仲裁** 三层机制，兼顾确定性、可解释性与
语义泛化能力。

---

## 目录

- [核心思想](#核心思想)
- [整体流程](#整体流程)
- [目录结构](#目录结构)
- [快速开始](#快速开始)
- [模块详解](#模块详解)
- [决策规则表](#决策规则表)
- [配置与定制](#配置与定制)
- [输出格式](#输出格式)
- [扩展指南](#扩展指南)
- [常见问题](#常见问题)

---

## 核心思想

传统澄清策略要么全是**规则**（快但不泛化），要么全靠**大模型**（泛化但慢且不可控）。
本框架采用**分层混合决策**：

```
硬规则门控 ──(命中)──► 直接输出决策
    │
  (未命中)
    ▼
双通道评分 ──(清晰)──► 阈值决策
    │
  (灰区)
    ▼
LLM 灰区仲裁 ──(超时/失败)──► 回退阈值决策
```

**设计原则**

1. **安全第一**：高风险、不可逆、矛盾、前提冲突，优先反问确认。
2. **打扰最低**：用户明确拒绝追问时，一律不澄清。
3. **快慢分离**：绝大多数场景由代码规则与评分秒级决策；只有灰区才调用 LLM。
4. **失败可降级**：任何 LLM 环节超时或异常，都回退到确定性路径，不阻塞用户。

---

## 整体流程

```mermaid
flowchart TB
  A["输入：U_t + 历史 + 状态 + 画像"] --> B["并行特征采集"]
  B --> B1["NLU/DST"]
  B --> B2["指代链 Coref"]
  B --> B3["情绪/负担"]
  B --> B4["任务Schema/风险表"]
  B --> B5["业务事实API"]
  B --> B6["LLM语义检查 Skill"]

  B1 --> C["特征包 Feature Packet"]
  B2 --> C
  B3 --> C
  B4 --> C
  B5 --> C
  B6 --> C

  C --> D["硬规则门控<br/>直接触发/直接禁止/直接执行"]
  D -->|命中| H["输出决策"]
  D -->|未命中| E["双通道评分<br/>S_followup / S_confirm"]

  E --> F{"是否灰区？"}
  F -->|否| G["阈值决策"]
  F -->|是| L["LLM灰区仲裁<br/>超时300ms"]
  L --> L1["结构化JSON校验"]
  L1 --> H
  G --> H

  H --> I{"决策类型"}
  I -->|追问| J1["追问执行器"]
  I -->|反问| J2["反问执行器"]
  I -->|混合| J3["先反问后追问"]
  I -->|不澄清| J4["直接回答/执行"]
```

---

## 目录结构

```
clarify_agent/
├── __init__.py         # 包出口，统一导出所有公共符号
├── types.py            # 数据类 & 枚举（无依赖）
├── utils.py            # 通用工具：num / sigmoid / maybe_await
├── prompts.py          # 提示词集中管理
├── semantic.py         # LLM 语义检查 Skill
├── collectors.py       # 6 路并行特征采集
├── gate.py             # 硬规则门控：11 条规则
├── scorer.py           # 双通道评分 + 灰区判定
├── arbiter.py          # LLM 灰区仲裁 + JSON 校验
├── executors.py        # 4 种决策执行器
└── agent.py            # 主流程编排 ClarifyAgent
main.py                 # 入口示例，覆盖全部规则的可运行 demo
README.md
```

**依赖方向（严格单向，无循环）**

```
types ──► utils ──► semantic ──► collectors ──► gate ──► scorer ──► arbiter ──► executors
                                                                              │
                                                                              ▼
                                                                           agent
                                                                              │
                                                                              ▼
                                                                        __init__
```

---

## 快速开始

### 环境要求

- Python 3.9+
- 无第三方依赖（标准库即可跑通 demo）

### 最小示例

```python
import asyncio
from clarify_agent import ClarifyAgent, InputContext, Turn

async def main():
    agent = ClarifyAgent()          # 无 LLM，纯规则 + 评分也能跑

    ctx = InputContext(
        utterance="帮我订张机票",
        history=[Turn("user", "在吗"), Turn("assistant", "您好")],
        state={
            "task": "book_flight",
            "required_slots": ["出发地", "目的地", "日期"],
            "slots": {},
        },
        trace_id="demo-001",
    )
    result = await agent.run(ctx)
    print(result.decision.value)    # "追问"
    print(result.payload)           # {"text": "能再具体说一下...", ...}

asyncio.run(main())
```

### 完整示例

```bash
python main.py
```

会依次跑 13 个 case，覆盖全部 11 条硬规则 + 2 条禁止/直接执行规则。

---

## 模块详解

### `types.py` — 数据契约

| 类型 | 用途 |
|---|---|
| `InputContext` | 输入：`utterance + history + state + profile` |
| `FeaturePacket` | 6 路特征汇聚包 |
| `Decision` | 中间决策对象 |
| `AgentResult` | 最终返回，含 `decision / payload / trace` |
| `DecisionType` | 枚举：`追问 / 反问 / 混合 / 不澄清` |
| `GateResult` | 门控命中结果 |

### `collectors.py` — 并行特征采集

6 个采集器并行执行，**单路失败/超时不影响主流程**：

| 采集器 | 产出 | 默认超时 |
|---|---|---|
| `NLUCollector` | 意图、槽位、置信度 | 800ms |
| `CorefCollector` | 指代链、歧义度、候选 | 800ms |
| `AffectCollector` | 情绪、认知负担、急躁度 | 800ms |
| `SchemaCollector` | 必填槽、风险等级、可逆性 | 800ms |
| `FactsCollector` | 业务事实、不确定度 | 800ms |
| `SemanticCheckCollector` | 7 项 LLM 语义标记 | 500ms |

### `gate.py` — 硬规则门控

11 条规则，按优先级排序，**数字越小越先命中**。

### `scorer.py` — 双通道评分

- **S_followup**：倾向"追问"的分数
- **S_confirm**：倾向"反问"的分数

将特征包摊平为**统一标量信号**（如 `missing_slot_ratio`、`risk_level`），
通过两套权重线性加权 + sigmoid 得到两个分数。

**灰区判定**：任一分数落入 `[tau_low, tau_high]`，或两通道过于接近且量级不低。

### `arbiter.py` — LLM 灰区仲裁

- **仅灰区触发**
- **300ms 超时**（可配）
- **严格 JSON 校验**，任何失败都回退阈值决策
- 输出 schema 固定：`decision / confidence / reason / focus / question`

### `semantic.py` — LLM 语义检查 Skill

把 7 条"人类一眼能看出但规则写不完"的语义规则封装成一个可复用技能，
超时/异常/JSON 无效都返回**全 False 默认值**（等价于规则未命中）。

### `executors.py` — 决策执行器

| 决策 | 执行器 | 行为 |
|---|---|---|
| 追问 | `FollowupExecutor` | 输出追问句 |
| 反问 | `ConfirmExecutor` | 输出确认句 |
| 混合 | `MixedExecutor` | 先反问再追问 |
| 不澄清 | `DirectExecutor` | 走直接回答/执行 |

---

## 决策规则表

### A. 澄清追问（引导用户补充必要信息）

> 核心：**缺什么，问什么；不清楚，补清楚。**

| ID | 规则 | 判断方式 | 优先级 |
|---|---|---|---|
| F01 | 关键槽位缺失 | 代码：required 槽位为空且无默认值 | 100 |
| F02 | 指代不明 | LLM：`pronoun_unresolved` | 110 |
| F03 | 意图不完整 | LLM：`intent_incomplete` | 120 |
| F04 | 开放目标无约束 | LLM：`open_goal_no_constraint` | 130 |
| F05 | 时间/数量/范围模糊 | LLM：`vague_time_quantity` | 140 |
| F06 | 多义歧义 | LLM：`polysemy_ambiguity` | 150 |

### B. 澄清反问（把理解返回给用户，请其确认/否认/修正）

> 核心：**我理解成 X，对吗？是 X 还是 Y？您真的要这样吗？**

| ID | 规则 | 判断方式 | 优先级 |
|---|---|---|---|
| C01 | 高风险不可逆 | 代码：动作词表 / irreversible / risk≥0.7 | 30 |
| C02 | 指代多候选 | 代码：候选≥2 且 Top1/Top2 差<0.1 | 40 |
| C03 | 前后矛盾 | LLM：`contradiction` | 50 |
| C04 | 前提冲突 | LLM：`premise_conflict` | 60 |
| C05 | NLU 低置信且多意图 | 代码：conf<0.5 且 intents≥2 | 70 |

### C. 禁止 / 直接执行

| ID | 规则 | 判断方式 | 优先级 |
|---|---|---|---|
| D01 | 用户负担高或拒绝追问 | 代码：burden≥0.85 或 `user_said_dont_ask` | 5 |
| D02 | 槽位完整且动作就绪 | 代码：`action_ready` & `slots_complete` | 10 |

### 优先级顺序

```
D01(5) < D02(10) < C01(30) < ... < C05(70) < F01(100) < ... < F06(150)
```

**禁止类最优先**：用户明确拒绝打扰时，再高风险也不澄清。
**反问先于追问**：涉及不可逆/矛盾/前提冲突，宁可先确认再补充信息。

---

## 配置与定制

### 1. 注入语义检查 LLM

```python
from clarify_agent import ClarifyAgent

async def my_semantic_llm(prompt: dict) -> str:
    # prompt 结构见 SemanticCheckSkill.build_prompt
    resp = await call_your_llm(prompt)
    return resp  # 必须是 JSON 字符串

agent = ClarifyAgent(semantic_llm=my_semantic_llm, semantic_timeout_ms=500)
```

### 2. 注入灰区仲裁 LLM

```python
from clarify_agent import LLMArbiter

agent = ClarifyAgent(
    arbiter=LLMArbiter(call_your_arbiter_llm, timeout_ms=300),
)
```

### 3. 替换特征采集器

```python
from clarify_agent import CorefCollector

async def my_coref(ctx):
    return {
        "ambiguity_score": 0.55,
        "candidates": [
            {"text": "订单A", "score": 0.52},
            {"text": "订单B", "score": 0.48},
        ],
    }

agent = ClarifyAgent()
agent.collectors[1] = CorefCollector(fn=my_coref)   # index 1 = Coref
```

或直接构造：

```python
from clarify_agent import ClarifyAgent, NLUCollector, CorefCollector

agent = ClarifyAgent(collectors=[
    NLUCollector(fn=my_nlu),
    CorefCollector(fn=my_coref),
    # ...
])
```

### 4. 调整评分权重

```python
from clarify_agent import ScoreConfig, DualChannelScorer, DEFAULT_W_FOLLOWUP

custom = {**DEFAULT_W_FOLLOWUP, "coref_ambiguity": 3.0}
scorer = DualChannelScorer(ScoreConfig(w_followup=custom))
agent = ClarifyAgent(scorer=scorer)
```

### 5. 增删门控规则

```python
from clarify_agent import HardGate, GateRule, DecisionType

rules = default_gate_rules()
rules.append(GateRule(
    rule_id="X01_custom",
    kind="force",
    predicate=lambda ctx, p: "特殊词" in ctx.utterance,
    decision=DecisionType.CONFIRM,
    reason="业务自定义规则",
    priority=80,
))
agent = ClarifyAgent(gate=HardGate(rules))
```

### 6. 扩展高风险动作词表

```python
from clarify_agent import HIGH_RISK_ACTIONS
HIGH_RISK_ACTIONS.add("批量删除")
HIGH_RISK_ACTIONS.add("批量发送")
```

### 7. 自定义执行器

```python
from clarify_agent import BaseExecutor, DecisionType, default_executors

class MyFollowup(BaseExecutor):
    async def run(self, ctx, packet, d):
        return {"text": f"想问一下：{d.payload.get('focus')}"}

executors = default_executors()
executors[DecisionType.FOLLOWUP] = MyFollowup()
agent = ClarifyAgent(executors=executors)
```

---

## 输出格式

`AgentResult.to_dict()` 返回：

```json
{
  "decision": "追问",
  "payload": {
    "text": "您想订去哪个城市的机票呢？",
    "focus": ["目的地"]
  },
  "source": "gate",
  "reason": "关键槽位缺失，需追问补充",
  "s_followup": 0.0,
  "s_confirm": 0.0,
  "latency_ms": 53.21,
  "trace": {
    "trace_id": "case-F01",
    "feature_errors": [],
    "feature_latency_ms": { "nlu": 0.05, "semantic": 51.8 },
    "semantic": { "intent_incomplete": false, "...": "..." },
    "gate": {
      "hit": true,
      "rule": "F01_missing_required_slot",
      "kind": "force",
      "reason": "关键槽位缺失，需追问补充"
    },
    "decision": "追问",
    "source": "gate"
  }
}
```

**`source` 取值说明**

| 值 | 含义 |
|---|---|
| `gate` | 硬规则门控直接命中 |
| `threshold` | 评分后阈值决策 |
| `threshold_fallback` | 灰区仲裁失败后回退阈值 |
| `llm` | 灰区 LLM 仲裁成功 |

**`trace` 是黑盒探针**，用于：

- 可解释性：为什么走到这个决策
- 线上排障：用户投诉"为什么又问了一遍"
- 离线评测：跑批后对比每次改动的 case 级影响
- 提示词迭代：只看 `trace.semantic` 判断新版提示词效果

如对 trace 体积敏感，可在 `run()` 里改成只写命中项：

```python
trace["semantic_hits"] = [
    k for k, v in (packet.semantic or {}).items()
    if isinstance(v, bool) and v
]
```

---

## 扩展指南

### 新增一条语义规则

1. `prompts.py` 中补充规则定义。
2. `semantic.py` 的 `DEFAULT_SEMANTIC` 里加入新的 key。
3. `gate.py` 中加一条 `GateRule`。

### 接入向量数据库 / 外部 KB

`FactsCollector(fn=my_fn)` 里同步或异步访问外部服务即可，超时由
`per_collector_timeout` 兜底。

### 多语言

- 提示词在 `prompts.py` 按 locale 拆分或字典化。
- 高风险动作词表按语言切分。

### 上线观测

- `trace` 直接打印到日志/上报到 APM 即可。
- 关键指标：`route=gray` 比例、`gray_fallback` 次数、`feature_errors` 频次。
- 灰度对比时，可对 `packet.semantic` 与最终 `decision` 做交叉统计。

---

## 常见问题

### Q1：一定要接 LLM 吗？

不需要。`ClarifyAgent()` 不传任何 LLM 也能跑——此时：

- 语义检查全 False，7 条语义规则不命中。
- 灰区仲裁不可用，直接走阈值决策。

**纯规则 + 评分** 已经能覆盖 F01、C01、C02、C05、D01、D02 六条规则。

### Q2：为什么 `source=gate` 时 `s_followup` 是 0？

门控命中会跳过评分环节，`s_followup / s_confirm` 保持初值 0.0 属正常。
如果业务需要看到"假如没命中门控会打多少分"，可在 `_finalize` 前补一段
"影子评分"（不影响决策，只写 trace）。

### Q3：LLM 超时/挂了会怎样？

三重降级：

- 语义检查：`超时/异常/JSON 无效` → 全 False（等价未命中）
- 灰区仲裁：`超时/异常/JSON 无效` → 回退阈值决策

用户侧**不会感知到任何失败**，最多是"少一次澄清"或"多一次澄清"。

### Q4：怎么调"要不要问得那么勤"？

主开关是评分阈值：

```python
from clarify_agent import ScoreConfig
cfg = ScoreConfig(
    tau_low=0.45,
    tau_high=0.70,
    decide_threshold=0.55,   # 越大越不容易澄清
)
```

- `tau_*` 影响灰区范围（越大 → 越少走 LLM）
- `decide_threshold` 影响最终是否澄清（越大 → 越少澄清）

### Q5：为什么 C02（指代多候选）在 demo 里不命中？

因为 `CorefCollector` 默认是占位实现（返回空候选）。接入真实指代解析
后即会命中，见 [配置与定制](#配置与定制) 第 3 条。

### Q6：`MIXED` 什么时候会出？

两种路径：

- 阈值决策：`sf ≥ th 且 sc ≥ th 且 |sf − sc| ≤ margin`
- LLM 灰区仲裁直接返回"混合"

---

## 许可证

内部框架，按项目实际协议执行。

## 版本

- **v0.1.0**：主体框架 + 11 条硬规则 + LLM 语义 Skill
```