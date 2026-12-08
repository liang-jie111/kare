# clarify_agent 嵌入 KARE 方案

> 把澄清决策引擎 **clarify_agent**（`UnifiedClarifyAgent`，**已随仓库 vendored**：
> `kare/template/clarify_agent/`，离线可用；外部安装的 clarify_agent 仍可作为
> 兜底导入源）嵌入 KARE 的 **Guard 层**，让机器人能识别"该澄清追问/
> 反问"的轮次，并在回答前用澄清话术短路主路。
>
> 状态：已实现（`kare/template/clarify/` + 引擎 vendored + tsb_conv 接线示例）。

---

## 1. 为什么嵌在 Guard 层

KARE 的三层架构（Guard/Talker/Reasoner）中，Guard 本来就是为"低延迟打断/短路"
设计的（`kare/core/protocols.py`）：

- 协议自带 `GuardAction.CLARIFY` 及细分动作 `CLARIFY_FOLLOWUP`（追问）/
  `CLARIFY_CONFIRM`（反问）`CLARIFY_MIXED`（混合）（语义：话题切换/指代歧义
  → 澄清；细分 action 让路由可直接区分澄清类型）
- `Agent._run_turn` 对非 PASS 的 Guard 决定自动短路：取消并行中的 Talker，
  把 `guard.message` 直接回给用户（`kare/core/agent.py`）
- Guard 的 fail-open 哲学（检测失败放行）与 clarify_agent 的"四重静默降级"
  天然一致

对比其他嵌入点：

| 嵌入点 | 优劣 |
|:--|:--|
| **Guard 层（本方案）** | 协议槽位现成、短路机制现成；输入侧歧义（指代/缺槽/高风险）在进 RAG 前拦截，省一次完整的检索+生成 |
| Talker 层（tsb 现有 S_CLARIFY） | 管"知识侧不完备"（缺前提追问），与 Guard 层**互补**而非替代 |
| Reasoner 后台任务 | 澄清是"当轮动作"，等后台产出就晚了 |

**与 tsb 现有澄清的定位差异**：tsb 的 `strategy_clarify.md` + `S_CLARIFY`
是 Talker 判"知识不够答"之后的出口策略；clarify_agent 判的是"用户输入本身
歧义/有风险"——两者可以同时开（Guard 澄清兜底 + Talker 知识澄清）。

---

## 2. 架构总览

```
用户输入
  │
  ▼
Guard.decide(ctx, user_input)              ← kare 协议（每轮）
  │
  ├─ ParallelGuard（可选组合，tsb 接线，并行执行）───────────┐
  │    ├─ TsbGuard（4 路非业务意图）→ END/转人工短路          │
  │    └─ ClarifyGuard（本方案）────────────────────┐        │
  │         │                                       │        │
  │         ├─ ctx_to_dialog_state(ctx, config)     │        │
  │         │    SessionContext → DialogState dict   │        │
  │         │    （history/facts/intent/候选实体/…）   │        │
  │         ▼                                       │        │
  │         UnifiedClarifyAgent.run_dialog(...)      │        │
  │         │  Phase A 特征采集（零 LLM）              │        │
  │         │  Phase B 代码门控命中 → 毫秒级返回（零 LLM）│        │
  │         │  Phase C LLM 分类（至多 1 次）            │        │
  │         │  Phase E/F 决策 + 话术生成              │        │
  │         ▼                                       │        │
  │         AgentResult                             │        │
  │         追问 → CLARIFY_FOLLOWUP（guard_clarify_followup）│        │
  │         反问 → CLARIFY_CONFIRM（guard_clarify_confirm）│        │
  │         混合 → CLARIFY_MIXED（guard_clarify_mixed）    │        │
  │         不澄清 → PASS 放行                        │        │
  │    ▼ 合并（优先级：BLOCK>转人工>END>CLARIFY*>PASS）      │        │
  └───────────────────────────────────────────────┘
  ▼
Agent._run_turn：非 PASS → 取消 Talker，回 guard.message
                   PASS  → 正常走 Talker 主路
```

**关键性质**（继承自 clarify_agent 分段式流水线）：

- **快路径真零 LLM**：Phase B 代码规则（DG1 高风险词 / F01 缺槽 / D01 拒绝追问
  等）命中即返回，毫秒级
- **至多 1 次 LLM 调用**：Phase C 分类 + 灰区仲裁共享分类缓存
- **LLM 主导，规则做安全网**：默认 `llm_label_policy="adopt"`，高置信标签直通；
  Phase B 门控永远优先
- **失败可降级**：任何 LLM 超时/异常 → 静默回退确定性路径 → 最坏 PASS 放行

**延迟语义**：`Agent._run_turn` 中 Guard 与 Talker **并行启动**（agent.py:184），
ClarifyGuard 的耗时与 Talker 的 RAG 生成重叠；只有判定澄清时才取消 Talker。
多 Guard 组合时优先用 **`ParallelGuard`（并行合并）**——TsbGuard 与
ClarifyGuard 同时跑，组合延迟 ≈ max 而非之和；合并优先级
`BLOCK > 转人工 > END > CLARIFY* > PASS`（`CLARIFY*` 含 CLARIFY 及
CLARIFY_FOLLOWUP/CONFIRM/MIXED 三个细分，同为 40 档），任何一路异常/超时
fail-open 不阻塞其他路。若业务需要严格顺序语义，可退回 `ChainedGuard`（配置
`clarify.compose="chain"`）。

---

## 3. 代码结构

```
kare/template/clarify/
├── __init__.py          # 导出：ClarifyGuard / ChainedGuard / ParallelGuard /
│                         #   create_clarify_guard / 适配器
├── adapters.py          # SessionContext → DialogState 数据适配
│                         #   turns_to_history / facts_to_state / docs_to_candidates
│                         #   ctx_to_dialog_state（主入口）
└── clarify_guard.py     # ClarifyGuard（Guard 协议）+ ChainedGuard（顺序组合）
                          #   + ParallelGuard（并行组合，优先级合并）+ 工厂

examples/tsb_conv/
├── app.py               # build_agent：clarify.enabled=true 时组合 ParallelGuard
│                         #   （compose="chain" 可退回 ChainedGuard）
├── config.json          # clarify 段（默认 enabled=false，缺省关闭不影响既有行为）
└── clarify_demo.py      # 离线演示（MockLLM，无需真实 LLM 网络，并行组合）

tests/
└── test_clarify_guard.py  # 适配映射 + Guard 协议 + ParallelGuard + 真实集成 + 工厂
```

---

## 4. 数据映射：SessionContext → DialogState

clarify_agent 的消费契约是 `DialogState`（detection 风格，字段见
`dialog_state_from_dict` 的 STATE_FIELDS）；KARE 侧数据全部来自
`SessionContext`（`kare/core/context.py`）：

| clarify_agent 字段 | KARE 来源 | 适配函数 |
|:--|:--|:--|
| `utterance` | 本轮用户输入 `Message.content` | Guard 入参 |
| `history` | `ctx.history`（Turn → {role: user/agent, text}） | `turns_to_history` |
| `intent` | `ctx.primary_intent`（A3 ContextSummaryTask 写）或 `persistent["intent"]` | `ctx_to_dialog_state` |
| `slots` | `persistent["facts"]` 中 status=confirmed 的 {key: value} | `facts_to_state` |
| `required_slots` | `persistent["facts"]` 中 status=unconfirmed 的 key（待确认=缺槽） | `facts_to_state` |
| `candidate_entities` | `persistent["last_retrieved_docs"]`（knowledge_id+summary） | `docs_to_candidates` |
| `system_facts` | `persistent["facts"]` 全量 + `persistent["milestones"]` | `facts_to_state` |
| `confirmed` | 业务信号（config 覆盖，默认 False；DG1 豁免用） | config |
| `risk_level` | config → `risk_level_fn(ctx)` → `persistent["risk_level"]` 降序取 | config/钩子 |
| `last_agent_question` | `ctx.history[-1]` 的 assistant_message | `_last_agent_question` |
| `rule_config` | 业务 config（高风险词表/预检规则，逐请求下发） | config |

**缺失字段安全降级**：clarify_agent 本身是"宿主有什么给什么"的设计（readme
接入指南），所有缺省字段给空值/默认值不影响链路。

**强协同点**：KARE 的 A3 `ContextSummaryTask` 已产出 `ctx.triggers`
（`topic_shift` / `ambiguous_reference`，见 reasoner.py `_empty_triggers`）——
与 clarify_agent 的 TriggerType 同名同构。本适配目前未消费该字段
（clarify_agent 的 coref/话题信号由其自身采集），后续可直接透传做交叉验证。

---

## 5. 接入方式

### 5.1 最小接入（进程内直调，模板层）

```python
from kare.template.clarify_agent import UnifiedClarifyAgent, OpenAIClient
from kare.template.clarify import ClarifyGuard
from kare.core import create_agent

engine = UnifiedClarifyAgent(OpenAIClient(
    model="/home/models/Qwen3-30B-A3B",
    base_url="http://10.112.2.46:30000/v1",
    api_key="EMPTY",
))
guard = ClarifyGuard(engine, config={"rule_config": {"high_risk_words": [...]}})

agent = create_agent(guard=guard, talker=..., background=...)
# 每轮自动：澄清 → 细分 CLARIFY 短路（followup/confirm/mixed，route 区分）；
# 不澄清 → PASS 放行
```

### 5.2 配置驱动工厂（推荐）

```python
from kare.template.clarify import create_clarify_guard

# config: {"enabled": true, "llm": {...}, "agent": {...}, "rule_config": {...}}
guard = create_clarify_guard(config)
# clarify_agent 不可导入 / enabled=false → 自动降级为全 PASS 的 Guard
```

### 5.3 与业务 Guard 组合（tsb 接线，并行）

```python
from kare.template.clarify import ParallelGuard, create_clarify_guard

guard = ParallelGuard(
    ("tsb", tsb_guard),
    ("clarify", create_clarify_guard(clarify_cfg)),
)
# 语义：TsbGuard 与 ClarifyGuard **并行执行**（延迟=max 而非之和），
# 按优先级合并：BLOCK > 转人工 > END > CLARIFY*（含三个细分）> PASS
# 任意一路异常/超时 fail-open，不影响其他路；全部 PASS 才放行主路
```

需要严格顺序语义时用 `ChainedGuard`（前一个 PASS 才跑下一个）：
```python
from kare.template.clarify import ChainedGuard, create_clarify_guard

guard = ChainedGuard(tsb_guard, create_clarify_guard(clarify_cfg))
```

tsb 示例已内置：`examples/tsb_conv/app.py::build_agent` 在
`config.json` 的 `clarify.enabled=true` 时自动组合（缺省 `compose="parallel"`
走 ParallelGuard；`compose="chain"` 退回顺序链；llm 复用顶层配置，
无需额外配置外部端点）。

### 5.4 关键参数

| 参数 | 默认 | 说明 |
|:--|:--|:--|
| `enabled` | false | 总开关（tsb config） |
| `semantic_mode` | detection | off=纯规则（零 LLM）/ detection / raw |
| `llm_label_policy` | adopt | adopt=LLM 主导 / trace=规则优先留痕 / off |
| `llm_label_threshold` | 0.65 | adopt 判定阈值 |
| `staged_gate` | true | 分段门控（Phase B 零 LLM 快路径） |
| `timeout_ms`（ClarifyGuard） | 5000 | 引擎调用超时，超时 fail-open PASS |

---

## 6. 行为与降级

| 场景 | 行为 |
|:--|:--|
| 追问（缺槽/信息不足） | `GuardAction.CLARIFY_FOLLOWUP`（value=`clarify_followup`），route=`guard_clarify_followup` |
| 反问（高风险/指代不明） | `GuardAction.CLARIFY_CONFIRM`（value=`clarify_confirm`），route=`guard_clarify_confirm` |
| 混合（先确认再追问） | `GuardAction.CLARIFY_MIXED`（value=`clarify_mixed`），route=`guard_clarify_mixed` |
| 以上三种统一 | `message`=澄清话术（默认取 payload.text，可用 `message_fn` 定制）；`reason`=针对对话内容的解释（引擎 why / gate 规则理由优先，缺失槽位/指代项/触发信号/风险等级结构化证据兜底）；`payload` 带 focus/decision/source/explanation/全量 trace |
| 不澄清 | `GuardAction.PASS`，reason=`no_clarify:*` |
| engine 为 None / 未启用 | 全部 PASS（reason=`clarify_disabled`），主链路零影响 |
| 引擎超时 / 异常 | fail-open PASS（reason=`clarify_error`），与 KARE Guard 哲学一致 |
| LLM 超时 / 解析失败 | clarify_agent 内部四重降级（语义标记全 False → 回退阈值 → 保留模板） |

`/debug` trace：GuardDecision.payload.clarify 携带 `AgentResult.to_dict()`
全量（trace_id / staged / gate / semantic / source / latency），可直接入
KARE 的轮次 trace 审计。

---

## 7. 已实现优化 / 后续可做

**已实现：并行 Guard 合并（ParallelGuard）**——`kare/template/clarify/clarify_guard.py`：
TsbGuard 与 ClarifyGuard **并行执行**，组合延迟从"两 Guard 之和"降为
"两 Guard 之 max"；按优先级合并（`BLOCK > TRANSFER_HUMAN > END >
CLARIFY* > PASS`（CLARIFY* 含 CLARIFY_FOLLOWUP/CONFIRM/MIXED，可配置）；单路异常/整体超时 fail-open（超时路取消并弃权）；
命中决策 payload 附加 `parallel`（各路 label→action）与 `winner` 诊断。
tsb 接线默认走并行（`clarify.compose="parallel"`），`compose="chain"` 可退回顺序。

后续可做：

1. **triggers 透传**：把 `ctx.triggers`（topic_shift/ambiguous_reference）
   注入 clarify_agent 的 other_context，做规则交叉验证，降低 LLM 调用率。
2. **confirmed 生命周期自动化**：检测用户确认语（"是的/对/确认"）自动置
   `confirmed=True`（DG1 豁免），动作完成后复位——readme 的
   `process_conversation` 有内置参考实现。
3. **话术本地化**：TSB 日语场景用 `message_fn` 或 clarify_agent 自定义
   executors 产出日语澄清话术（当前默认模板为中文）。

---

## 8. 验证

- 单元测试：`tests/test_clarify_guard.py`（适配映射、Guard 协议、
  ParallelGuard 优先级合并/fail-open/超时/并行延迟、真实 clarify_agent +
  MockLLM 集成、工厂降级）
- 离线演示：`python -m examples.tsb_conv.clarify_demo`
  （覆盖：门控快路径反问 / LLM 决策反问 / 正常放行，并行组合）
- 全量回归：`tests/test_core.py` 24/24、`tests/test_scheduler.py` 26/26、
  `tests/test_llm.py` 11/11 及全部现有测试通过