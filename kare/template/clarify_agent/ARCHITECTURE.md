# ClarifyAgent Detection 架构与工作流程

## 项目概述

**ClarifyAgent Detection** 是一个**对话澄清策略判别智能体**，用于判断 AI 助手的下一轮回复应该采用哪种澄清策略——是追问用户补充信息、反问用户确认理解、混合策略，还是直接回答。

---

## 1. 整体架构图

![整体架构](assets/architecture_overview.png)

**核心流水线分 3 个阶段**：

1. **Stage 1: ClarifyClassifier** — LLM 分类器：构造 Prompt → 调用 LLM → 解析 JSON → 生成 `ClarifyDecision`
2. **Stage 2: RuleGuard** — 规则守卫：4 条硬规则修正 LLM 的输出
3. **Stage 3: ReplyGenerator** — 回复生成器：优先用 LLM 生成的回复，否则使用模板兜底

---

## 2. 四种澄清标签

![四种澄清标签](assets/labels.png)

| 标签 | 中文 | 适用场景 |
|:----:|:----:|:---------|
| `no_clarify` | 不澄清 | 信息足够、意图明确、低风险 |
| `clarify_followup` | 澄清追问 | 槽位缺失、意图不完整、约束模糊 |
| `clarify_confirm` | 澄清反问 | 指代不明、高风险操作、可疑前提、多义词 |
| `mixed_clarify` | 混合追问反问 | 同时需要确认和补充信息 |

---

## 3. 详细工作流程（时序图）

![工作流程时序图](assets/workflow.png)

**关键流程**：

1. 用户发送话语 + 对话状态 → `ClarifyAgent.run()`
2. `ClarifyClassifier.classify()` → 构造 Prompt → 调用 LLM → 解析 JSON
3. `RuleGuard.apply()` → 4 条规则依次判断并修正标签
4. `ReplyGenerator.generate()` → 优先使用 LLM 回复，否则模板兜底
5. 返回最终 `ClarifyDecision`（含 `next_reply`）

---

## 4. 核心模块详解

### 4.1 `labels.py` — 数据结构定义

```
ClarifyLabel (Enum)           DialogState (dataclass)        ClarifyDecision (dataclass)
┌──────────────────────┐     ┌──────────────────────────┐   ┌──────────────────────────┐
│ FOLLOWUP = "clarify_ │     │ intent: str?             │   │ label: ClarifyLabel      │
│   followup"          │     │ slots: dict              │   │ confidence: float        │
│ CONFIRM  = "clarify_ │     │ candidate_entities: list │   │ trigger_signals: list    │
│   confirm"           │     │ system_facts: dict       │   │ missing_slots: list      │
│ MIXED    = "mixed_   │     │ confirmed: bool          │   │ ambiguous_items: list    │
│   clarify"           │     │ risk_level: str          │   │ suspicious_premises:list │
│ NONE     = "no_      │     │ last_agent_question: str?│   │ risk_level: str          │
│   clarify"           │     │ history: list            │   │ why: str                 │
└──────────────────────┘     └──────────────────────────┘   │ next_reply: str          │
                                                            └──────────────────────────┘
```

### 4.2 `agent.py` — 主入口编排

```python
class ClarifyAgent:
    def run(self, latest, state) -> ClarifyDecision:
        decision = self.classifier.classify(latest, state)   # Stage 1: LLM 分类
        decision = self.guard.apply(decision, latest, state) # Stage 2: 规则修正
        decision.next_reply = self.responder.generate(...)   # Stage 3: 回复生成
        return decision
```

### 4.3 `prompts.py` — 提示词设计

- **System Prompt**: 定义 4 种标签的含义和决策优先级
- **Few-shot Examples**: 4 条典型示例（覆盖所有标签类型）
- **动态上下文**: 拼接对话历史（最近 10 轮）+ 对话状态 + 当前用户话语

### 4.4 `llm_client.py` — LLM 客户端抽象

```
LLMClient (ABC)
    ├── MockLLMClient: 关键字匹配，离线 Mock 测试
    └── OpenAIClient: 真实 LLM 调用（兼容 SGLang / vLLM / DeepSeek / Qwen）
```

### 4.5 `rule_guard.py` — 规则守卫逻辑

| 规则 | 条件 | 动作 |
|:----|:----|:-----|
| 高风险确认 | 含高风险词（删除/退款/取消/支付等）且未确认 | `risk_level=high`, 强制 CONFIRM 或 MIXED |
| 缺槽位+歧义 | 同时有 `missing_slots` 和 `ambiguous_items` | 合并为 MIXED 标签 |
| 低置信度兜底 | `confidence < 0.55` 且原标签为 NONE | 转为 CONFIRM |
| 无候选实体降级 | 有歧义但无候选实体 | 从 CONFIRM 降级为 FOLLOWUP |

### 4.6 `state_tracker.py` — 多轮状态管理

```python
class DialogStateTracker:
    # 维护: history, intent, slots, candidate_entities, 
    #       system_facts, confirmed, last_agent_question
    # 方法: set_intent(), set_slots(), set_candidates()
    #       update_user(), update_agent()
    #       is_confirmation(), mark_confirmed()
```

### 4.7 `responder.py` — 回复生成器

- **优先**: 使用 LLM 返回的 `next_reply`
- **兜底模板**:
  - FOLLOWUP → "为了帮您处理，请补充：{slots}。"
  - CONFIRM → "请确认我的理解是否正确..."
  - MIXED → 组合 "请先确认..." + "并补充..."
  - NONE → "好的。"

---

## 5. 决策逻辑（RuleGuard 规则引擎）

![决策逻辑](assets/decision_logic.png)

**4 条规则的详细逻辑**：

1. **高风险确认**：用户话语中包含"删除、退款、取消、支付"等高风险关键词时，强制转为 `clarify_confirm`；如果同时有缺失槽位，则转为 `mixed_clarify`
2. **缺槽+歧义合并**：如果 LLM 同时标记了 `missing_slots` 和 `ambiguous_items`，则合并为 `mixed_clarify`
3. **低置信度兜底**：如果 LLM 置信度 < 0.55 且标签为 `no_clarify`，转为 `clarify_confirm`
4. **无候选降级**：如果有歧义但系统没有提供候选实体，从 `clarify_confirm` 降为 `clarify_followup`

---

## 6. 项目结构

![项目结构](assets/project_structure.png)

```
# detection 子包（合并后位于 clarify_agent/detection/）
clarify_agent/
├── detection/                 # 本子项目（原 clarify_agent_detection）
│   ├── __init__.py            # 包入口，导出所有公开类
│   ├── agent.py               # 主入口编排 (ClarifyAgent)
│   ├── classifier.py          # LLM 策略分类器
│   ├── labels.py              # 标签体系与数据结构
│   ├── prompts.py             # System Prompt + Few-shot 示例
│   ├── llm_client.py          # LLM 客户端抽象 (Mock/OpenAI，_vendor 自动加载)
│   ├── rule_guard.py          # 规则守卫 (RuleGuard)
│   ├── responder.py           # 回复生成器 (ReplyGenerator)
│   ├── state_tracker.py       # 多轮对话状态跟踪
│   └── utils.py               # JSON 解析工具
├── core/                      # 兄弟子项目：确定性决策框架（详见 docs/CORE_README.md）
├── integration/               # 融合层：UnifiedClarifyAgent（详见根 readme.md）
├── demo_detection.py          # detection 演示入口（原 main.py，Mock / 真实 LLM）
├── evaluate.py                # 评测脚本（clariQ，--engine detection|unified）
├── generate_diagrams.py       # 架构图生成（.pylib 自动加载）
├── Data/                      # clariQ 数据集
│   ├── data_all.csv           # 合并后 299 条数据
│   ├── train.tsv              # 训练集
│   ├── dev.tsv                # 验证集
│   └── test_with_labels.tsv   # 测试集
├── output/                    # 评测输出
│   ├── test_results_*.csv     # 详细测试结果
│   ├── 数据分析报告.md         # clariQ 数据集分析
│   └── 评估报告.md             # 模型评估报告
├── test/                      # Notebook 分析
│   └── dataRead.ipynb
├── assets/                    # 架构图图片（本文档引用）
│   ├── architecture_overview.png
│   ├── labels.png
│   ├── workflow.png
│   ├── decision_logic.png
│   └── project_structure.png
├── _vendor/                   # vendored openai 包
└── .pylib/                    # vendored svgwrite/cairosvg（架构图生成）
```

> 注：本文档是 detection 子项目的原始架构说明。合并后 detection 的三段流水线
> 既可通过 `demo_detection.py` 独立运行，也作为 `integration/UnifiedClarifyAgent`
> 的「灰区仲裁」与「语义检查」引擎被复用——见根目录 `readme.md`。


---

## 7. 评测体系

### 评测流程

```
Data (data_all.csv) → 逐条执行 ClarifyAgent → 对比 true_label vs pred_label → 输出统计
```

### 评估结果摘要

| 配置 | 准确率 | 宏平均 F1 | 加权 F1 | 平均耗时 |
|:----|:-----:|:---------:|:-------:|:-------:|
| ❌ 传 topic_desc | 41.81% | 39.10% | 48.76% | 0.635s |
| ✅ **不传 topic_desc** | **67.56%** | **55.85%** | **72.96%** | 0.728s |

### 关键指标（不传 topic_desc，推荐配置）

| 类别 | 精确率 | 召回率 | F1 分数 |
|:----:|:-----:|:------:|:-------:|
| 不澄清 (类别 1) | 22.22% | 64.86% | 33.10% |
| 需澄清 (类别 2) | 93.19% | 67.94% | 78.59% |

---

## 8. 运行方式

```bash
# 离线 Mock 演示（默认，仓库根目录执行）
python demo_detection.py

# 使用真实 LLM（Qwen3-30B-A3B via SGLang；_vendor 自动加载，无需 PYTHONPATH）
python demo_detection.py --real

# 测试单条话语
python demo_detection.py --real --single "帮我订去上海的票"

# JSON 输入（utterance + state + other_context）
python demo_detection.py --input sample_input.json

# 运行完整评测（detection 引擎 / 统一流水线引擎）
python evaluate.py --engine detection
python evaluate.py --engine unified

# 统一流水线演示（core × detection 融合，见根 readme.md）
python demo_unified.py
```

---

## 架构图生成

项目中的架构图由 `generate_diagrams.py` 自动生成，保存在 `assets/` 目录下。如需重新生成：

```bash
python3 generate_diagrams.py   # .pylib 内置 svgwrite/cairosvg，自动加载
```

## 架构设计原则

1. **分层解耦**：分类器、规则守卫、回复生成器各自独立，便于测试和替换
2. **LLM 抽象**：支持 Mock 和多种真实 LLM，方便离线开发调试
3. **规则兜底**：RuleGuard 作为安全网，防止 LLM 输出偏差
4. **可评测**：内置评测脚本，可在 clariQ 等数据集上量化评估