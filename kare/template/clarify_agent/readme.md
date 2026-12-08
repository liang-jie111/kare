# ClarifyAgent · 多轮对话澄清决策智能体（合并版）

一个用于**多轮对话**场景的澄清决策系统：判断智能体对用户最新话语应该采取
**澄清追问 / 澄清反问 / 混合提问 / 不澄清**，并生成最终回复。

本项目由两个互补的子项目融合而成：

| 子包 | 来源项目 | 定位 | 机制 |
|---|---|---|---|
| `core/` | 原 `clarify_agent` | **如何合理地澄清**——确定性决策框架 | 硬规则门控（13 条）+ 双通道评分 + LLM 灰区仲裁 + 决策执行器；异步、可零 LLM 运行 |
| `detection/` | 原 `clarify_agent_detection` | **识别是否需要澄清**——LLM 判别器 | LLM 分类 → 规则守卫 → 回复生成；结合对话信息与外部信息（状态/候选实体/系统事实/规则配置）输出结构化决策 |
| `integration/` | 新增融合层 | **把两者拼成一条链路** | 分段式门控 + 类型桥接 + 规则融合 + 共享 LLM 引擎 + `UnifiedClarifyAgent` 统一流水线 |

**设计原则**（继承并强化自两个子项目）：

1. **安全第一**：高风险、不可逆、矛盾、前提冲突，优先反问确认；LLM 不能绕过硬门控。
2. **打扰最低**：用户明确拒绝追问时，一律不澄清。
3. **快慢分离**：代码规则毫秒级先行，命中即返回（零 LLM 调用）；其余请求由 LLM 主导决策（1 次分类调用），评分与仲裁只做低置信兜底。
4. **失败可降级**：任何 LLM 环节超时或异常，都回退确定性路径，用户无感知。
5. **LLM 主导，规则做安全网**：高置信 LLM 标签默认直通决策（adopt）；代码门控是不可绕过的安全底线，语义规则改写需显式开启（semantic_gate）且分歧必留痕。

---

## 目录

- [合并后架构](#合并后架构)
- [目录结构](#目录结构)
- [快速开始](#快速开始)
- [UnifiedClarifyAgent 统一流水线](#unifiedclarifyagent-统一流水线)
- [融合点详解](#融合点详解)
- [决策规则表](#决策规则表)
- [并入宿主程序（接入指南）](#并入宿主程序接入指南)
- [配置与定制](#配置与定制)
- [输出格式](#输出格式)
- [评测](#评测)
- [子项目文档](#子项目文档)
- [常见问题](#常见问题)

---

## 合并后架构

分段式流水线（staged gating）：代码规则先行，LLM 后置且全程至多一次分类调用。

```
输入（两种风格任选，integration.bridge 双向互转）
  ├─ core 风格:      InputContext(utterance + history + state + profile)
  └─ detection 风格: latest + DialogState(intent/slots/required_slots/候选实体/
                     系统事实/rule_config) + other_context
        ▼
┌─────────────────────────  UnifiedClarifyAgent  ─────────────────────────┐
│                                                                          │
│  Phase A · 并行快速特征采集（零 LLM，毫秒级）                               │
│      NLU / 指代(←候选实体桥接) / 情绪 / Schema / 事实 / 旁路                │
│                     ▼                                                    │
│  Phase B · 代码规则门控（零 LLM）                                          │
│      PRE 自定义预检 → D01/D02 → DG1 高风险关键词 → C01/C02/C05 → F01       │
│      命中 → 立即返回（整条流水线 0 次 LLM 调用）                            │
│                     ▼ 未命中                                              │
│  Phase C · LLM 语义检查（本请求唯一一次分类调用，写入共享缓存）               │
│      detection 分类器 → 映射 7 项语义布尔标记（默认只进 trace 观测）      │
│                     ▼                                                    │
│  Phase D · 语义门控（可选，默认关闭——LLM 主导）                          │
│      semantic_gate=True 时 C03/C04/F02–F06 才可改写决策（分歧留痕）      │
│                     ▼                                                    │
│  Phase E · 决策（LLM 主导）                                              │
│      ├─ 【默认】adopt：高置信(≥0.65) LLM 标签守卫修正后直通              │
│      ├─ 低置信灰区 → DetectionArbiter（复用分类缓存，零新增调用）        │
│      └─ 兜底 → 双通道评分阈值决策                                        │
│                     ▼                                                    │
│  Phase F · 执行器（core 模板 + focus 回退补全 + detection 回复增强）         │
│      追问/反问执行器从特征包回退补出具体 focus 与选择问句                    │
└──────────────────────────────────────────────────────────────────────────┘
                     ▼
AgentResult(decision + payload + source + trace 全链路可解释，
            含 llm_conflict 分歧留痕 / staged 标记 / 逐段耗时)
```

---

## 目录结构

```
clarify_agent/
├── __init__.py             # 根包出口：统一导出 core / detection / integration
├── pyproject.toml          # pip 安装支持（包名 clarify-agent；_vendor 随包分发）
├── core/                   # ① 确定性决策框架（原 clarify_agent）
│   ├── types.py            #    数据类 & 枚举
│   ├── utils.py            #    num / sigmoid / maybe_await
│   ├── prompts.py          #    语义检查提示词
│   ├── semantic.py         #    LLM 语义检查 Skill（7 项布尔标记）
│   ├── collectors.py       #    7 路并行特征采集（collect(ctx, packet) 就地契约）
│   ├── gate.py             #    硬规则门控（13 条；GateRule.needs_semantic 分段标记）
│   ├── scorer.py           #    双通道评分 + 灰区判定
│   ├── arbiter.py          #    LLM 灰区仲裁（简版）
│   ├── executors.py        #    4 种决策执行器
│   └── agent.py            #    ClarifyAgent 主流程编排
├── detection/              # ② LLM 澄清策略判别器（原 clarify_agent_detection）
│   ├── labels.py           #    ClarifyLabel / DialogState(含 required_slots) / ClarifyDecision
│   ├── prompts.py          #    分类 System Prompt + Few-shot
│   ├── llm_client.py       #    LLMClient 抽象（Mock 兼容 dict/str 响应；OpenAI，_vendor 自动加载）
│   ├── classifier.py       #    ClarifyClassifier LLM 分类器（解析失败→CONFIRM@0.3 兜底）
│   ├── rule_guard.py       #    RuleGuard 预检 + 后检规则
│   ├── responder.py        #    ReplyGenerator 回复生成器
│   ├── state_tracker.py    #    DialogStateTracker 多轮状态
│   ├── agent.py            #    detection ClarifyAgent 三段流水线
│   └── utils.py            #    健壮 JSON 解析
├── integration/            # ③ 融合层（新增）
│   ├── bridge.py           #    枚举/上下文/决策/结果 双向桥接（required_slots 显式字段）
│   ├── rules.py            #    UnifiedHardGate + DG1 规则融合
│   ├── adapters.py         #    DetectionEngine(分类缓存) / 分段仲裁 / 语义映射 / 增强执行器 / 指代桥接
│   ├── input_utils.py      #    JSON 输入解析（utterance + state + other_context）
│   ├── config.py           #    配置文件驱动入口（llm/agent/request/probes/dialog）
│   └── pipeline.py         #    UnifiedClarifyAgent 分段式统一流水线
├── main.py                 # demo①：core 框架 13 条规则演示（离线）
├── demo_detection.py       # demo②：detection 三段流水线演示（Mock/真实 LLM）
├── demo_unified.py         # demo③：分段流水线演示（A/A'/A''/B/B'/C/D 七组用例）
├── demo_full_input.py      # demo④：配置文件驱动——全部外部数据从 JSON 注入
├── evaluate.py             # clariQ 评测（--engine detection|unified）
├── generate_diagrams.py    # 架构图生成（.pylib 自动加载）
├── sample_input.json       # detection 风格 JSON 输入示例
├── config/
│   └── full_input_demo.json # 全量外部数据契约示例（demo_full_input.py 消费）
├── Data/                   # clariQ 数据集（299 条）
├── output/                 # 评测输出与报告
├── assets/                 # 架构图（ARCHITECTURE.md 引用）
├── test/                   # 数据分析 Notebook
├── _vendor/                # vendored openai 及其依赖（真实 LLM 免安装）
├── .pylib/                 # vendored svgwrite/cairosvg（架构图生成用）
├── ARCHITECTURE.md         # detection 架构详解（原项目文档）
├── docs/
│   ├── CORE_README.md      # core 框架原文档（归档）
│   └── DETECTION_README.md # detection 原文档（归档）
└── readme.md               # 本文档
```

---

## 快速开始

### 环境要求

- Python 3.10+（detection 使用 `X | None` 运行时注解）
- 离线演示/评测：**零第三方依赖**（标准库即可，Mock LLM）
- 真实 LLM：仓库内置 `_vendor/`（openai 及依赖），**自动加载，无需 pip**
- 评测脚本需要 `pandas`

以下命令均在仓库根目录执行。

### 三个演示入口

```bash
# ① core 框架：13 条硬规则全量演示（纯离线，毫秒级）
python main.py

# ② detection：LLM 分类 + 规则守卫 + 回复生成
python demo_detection.py                          # 离线 Mock
python demo_detection.py --real                   # 真实 LLM（Qwen3-30B-A3B via SGLang）
python demo_detection.py --multi                  # 多轮对话演示
python demo_detection.py --input sample_input.json

# ③ 统一流水线：分段门控 / 灰区仲裁 / LLM 标签策略 / 双引擎对比 / 多轮
python demo_unified.py                            # 离线 Mock
python demo_unified.py --real                     # 真实 LLM

# ④ 配置文件驱动：全部外部消费数据从 JSON 注入（数据契约示例）
python3 demo_full_input.py                    # 默认 config/full_input_demo.json
python3 demo_full_input.py --real             # 覆盖为真实 LLM
```

### clariQ 数据集评测

```bash
python evaluate.py --mock --limit 20 --engine detection   # Mock 快速验证
python evaluate.py --engine detection                     # 真实 LLM 评测纯 detection
python evaluate.py --engine unified                       # 真实 LLM 评测统一流水线
```

### 最小代码示例

```python
import asyncio
from clarify_agent import UnifiedClarifyAgent, MockLLMClient, DialogState

agent = UnifiedClarifyAgent(MockLLMClient())     # 生产环境换 OpenAIClient

# 高风险关键词 → Phase B 门控命中，全程零 LLM 调用，毫秒级返回
result = asyncio.run(agent.run_dialog(
    "把那个订单退了",
    DialogState(candidate_entities=[
        {"id": "A", "desc": "订单A尾号1234"},
        {"id": "B", "desc": "订单B尾号5678"},
    ]),
))
print(result.decision.value)   # "反问"
print(result.source)           # "gate"
print(result.payload["text"])  # "您是指订单A尾号1234，还是订单B尾号5678？"（候选自动构造）

# required_slots 显式桥接：detection 风格输入也能触发 core F01
result = asyncio.run(agent.run_dialog(
    "帮我订去上海的票",
    DialogState(intent="book_ticket",
                required_slots=["出发城市", "出发日期", "交通方式"],
                slots={"目的地": "上海"}),
))
print(result.payload["focus"]) # ['出发城市', '出发日期', '交通方式']
```

三个子系统的原生入口完全保留（向后兼容）：

```python
from clarify_agent import ClarifyAgent, InputContext        # core 框架（可不带 LLM）
from clarify_agent.detection import ClarifyAgent as DetectionAgent   # 纯 detection
from clarify_agent import UnifiedClarifyAgent               # 统一流水线（推荐）
```

---

## UnifiedClarifyAgent 统一流水线

### 三种运行入口

| 入口 | 输入 | 输出 | 说明 |
|---|---|---|---|
| `await run(ctx)` | core `InputContext` | `AgentResult` | 完整统一流水线（含 trace） |
| `await run_dialog(latest, state, other_context)` | detection 风格（`DialogState` 或 dict，含 `required_slots`） | `AgentResult` | 桥接后走统一流水线；另有 `run_dialog_sync` / `run_dialog_clarify`（返回 `ClarifyDecision`） |
| `await run_detection(latest, state)` | detection 风格 | `ClarifyDecision` | 纯 detection 三段流水线（对比/回归用） |

多轮对话：`process_conversation(turns, initial_state, use_unified=True)` 逐句判断每个
user turn 并自动流转状态（history / confirmed / risk_level，required_slots 跨轮保持）。

### 决策路由（source 字段）

| source | 含义 | LLM 调用 |
|---|---|---|
| `llm_label` | **默认主路径**：高置信(≥0.65) LLM 标签直通（adopt，守卫修正后采纳，跳过评分） | 1 次分类（缓存内） |
| `gate` | 门控命中：Phase B 代码规则（PRE/DG1/D01/D02/C01/C02/C05/F01，安全底线）；Phase D 语义规则需 `semantic_gate=True` 显式开启 | Phase B：0 次；Phase D：1 次分类 |
| `llm` | 低置信灰区 → DetectionArbiter（复用分类缓存 + 守卫 + 回复） | 1 次分类（缓存命中，0 新增） |
| `threshold` | 双通道评分清晰区，阈值决策 | 至多 1 次分类 |
| `threshold_fallback` | 灰区仲裁超时/失败 → 回退阈值决策 | 失败降级 |

**分段式门控（默认开启）的延迟含义**：Phase B 命中的请求全程零 LLM 调用（毫秒级）；
只有代码规则判不了的请求才支付 1 次分类调用——该调用默认直接产生决策（adopt 直通），
低置信时由灰区仲裁（复用缓存）或评分阈值兜底。

### 构造参数

```python
UnifiedClarifyAgent(
    llm=None,                        # detection LLMClient；None=纯规则模式
    semantic_mode="detection",       # 语义检查: detection(LLM映射7标记)/raw/off
    staged_gate=True,                # 分段式门控：代码规则先行，语义 LLM 后置
    semantic_gate=False,             # 语义门控(Phase D)：默认关闭，LLM 主导
    llm_label_policy="adopt",        # 高置信 LLM 标签策略: off/trace/adopt
    llm_label_threshold=0.65,        # adopt/conflict 判定的置信度阈值
    llm_reply=False,                 # 追问/反问快路径是否也调 LLM 生成自然回复
    semantic_timeout_ms=3000,        # 语义检查超时（超时→全False降级）
    arbiter_timeout_ms=8000,         # 灰区仲裁超时（超时→回退阈值）
    reply_timeout_ms=5000,           # 回复增强超时（超时→保留模板）
    enable_gray_arbitration=True,    # 是否启用灰区仲裁
    collectors/gate/scorer/executors=None,   # 组件级整体替换（自定义 gate 时分段自动关闭）
    per_collector_timeout=0.8,       # 采集器超时（非分段+语义LLM时自动抬高）
)
```

---

## 融合点详解

`integration/` 在九个点上把两个项目焊接成一条链路：

| # | 融合点 | 位置 | 说明 |
|---|---|---|---|
| 1 | **枚举桥接** | `bridge.py` | `DecisionType`(追问/反问/混合/不澄清) ↔ `ClarifyLabel`(clarify_followup/confirm/mixed/no_clarify) 双向映射 |
| 2 | **上下文桥接** | `bridge.py` | `InputContext` ↔ `DialogState`：history 角色映射(assistant↔agent)、风险等级映射(float↔low/medium/high)、**required_slots 显式字段双向直通**（非空时同步进入 LLM prompt，帮助分类器精准判断 missing_slots）、candidate_entities/rule_config 透传；`AgentResult` → `ClarifyDecision` 回桥 |
| 3 | **规则融合** | `rules.py` | detection RuleGuard 的预检能力并入 core 门控：**DG1 高风险关键词**(priority=20，话语含"删除/退款/取消/支付…"且未确认→强制反问，补齐 core C01 只看 schema 的盲区)；**UnifiedHardGate** 支持 `rule_config.pre_check` 自定义预检(最高优先级，但用户拒绝追问时让位 D01) |
| 4 | **分段式门控** | `pipeline.py` + `core/gate.py` | `GateRule.needs_semantic` 把规则分成两段：代码规则(Phase B，零 LLM)先行——**门控快路径真·毫秒级**；语义规则(Phase D)**默认关闭**（`semantic_gate=False`），LLM 主导决策 |
| 5 | **共享 LLM 引擎** | `adapters.py` | `DetectionEngine`：语义检查与灰区仲裁共享同一分类器+守卫+回复生成器，分类结果按 (话语, 状态) LRU 缓存——**同一请求至多 1 次分类调用**（修复前灰区要调 2 次） |
| 6 | **语义检查适配** | `adapters.py` | `classification_to_semantic`：detection 分类输出 → 7 项语义布尔标记，**只消费结构化字段**（ambiguous_items 类型 / missing_slots 槽位名 / suspicious_premises），不 grep 自由文本（why/trigger_signals）——杜绝 LLM 措辞差异误触发；标记默认仅入 trace 观测；失败→全 False 降级 |
| 7 | **LLM 标签直通（默认）** | `pipeline.py` | `llm_label_policy="adopt"`：置信度≥阈值(0.65)的标签（含 no_clarify）经 RuleGuard 修正后直接成为决策（source=llm_label，跳过评分）——**LLM 主导**；`=trace` 改为规则优先、分歧写入 `trace["llm_conflict"]` 供审计；任何模式下 **Phase B 代码门控永远优先，LLM 绕不过安全底线** |
| 8 | **回复/执行增强** | `adapters.py` | 灰区仲裁产出的 `next_reply` 直接成为最终 `payload.text`；`UnifiedFollowupExecutor` 从特征包回退补全缺失槽位 focus（"能再具体说一下您的出发城市、出发日期吗？"），`UnifiedConfirmExecutor` 用候选实体自动构造选择问句（"您是指订单A，还是订单B？"）；`llm_reply=True` 时快路径也追加 ReplyGenerator（超时→保留模板） |
| 9 | **指代桥接** | `adapters.py` | `bridged_coref_fn`：detection 的 `state.candidate_entities` 在话语含指代线索词("那个/它/刚才…")时桥接为 core coref 多候选特征，触发 C02 反问；已明确指认("退订单A")不误触发 |

**异步/同步缝合**：core 全异步、detection 全同步——所有 detection 调用经
`asyncio.to_thread` 进入线程池，外层 `asyncio.wait_for` 控超时，不阻塞事件循环。

---

## 决策规则表

统一门控 = core 13 条 + detection 融合规则，全局按 priority 排序（越小越先命中）。
**阶段**列标注分段式流水线的评估时机：B=代码规则（零 LLM，始终生效），D=语义规则（**默认关闭**，`semantic_gate=True` 时经 Phase C 分类后评估）。

### 禁止 / 直接执行（最优先——打扰最低）

| ID | 规则 | 判断方式 | 优先级 | 阶段 |
|---|---|---|---|---|
| PRE_* | 自定义预检 | `rule_config.pre_check` patterns 命中 → 指定 label（detection 融合） | 最先 | B |
| D01 | 用户负担高或拒绝追问 | burden≥0.85 或 `user_said_dont_ask`（澄清类 PRE 对其让位） | 5 | B |
| D02 | 槽位完整且动作就绪 | `action_ready` & `slots_complete` | 10 | B |

### 澄清反问（安全优先）

| ID | 规则 | 判断方式 | 优先级 | 阶段 |
|---|---|---|---|---|
| DG1 | 高风险关键词 | 话语含 删除/退款/取消/支付… 且未确认（词表可由 `rule_config.high_risk_words` 覆盖） | 20 | B |
| C01 | 高风险不可逆 | schema.action 词表 / irreversible / risk≥0.7 | 30 | B |
| C02 | 指代多候选 | coref 候选≥2 且 Top1/Top2 差<0.1（含候选实体桥接） | 40 | B |
| C03 | 前后矛盾 | LLM 语义：`contradiction` | 50 | D |
| C04 | 前提冲突 | LLM 语义：`premise_conflict` | 60 | D |
| C05 | NLU 低置信且多意图 | conf<0.5 且 intents≥2 | 70 | B |

### 澄清追问

| ID | 规则 | 判断方式 | 优先级 | 阶段 |
|---|---|---|---|---|
| F01 | 关键槽位缺失 | required 槽位为空且无默认值（detection 输入的 `required_slots` 经桥接生效） | 100 | B |
| F02 | 指代不明 | LLM 语义：`pronoun_unresolved` | 110 | D |
| F03 | 意图不完整 | LLM 语义：`intent_incomplete` | 120 | D |
| F04 | 开放目标无约束 | LLM 语义：`open_goal_no_constraint` | 130 | D |
| F05 | 时间/数量/范围模糊 | LLM 语义：`vague_time_quantity` | 140 | D |
| F06 | 多义歧义 | LLM 语义：`polysemy_ambiguity` | 150 | D |

### detection 后检规则（守卫内，修正 LLM 输出）

| 规则 | 条件 | 动作 |
|---|---|---|
| 缺槽+歧义合并 | 同时有 missing_slots 和 ambiguous_items | → MIXED |
| 低置信度兜底 | confidence < 0.55 且 label=NONE | → CONFIRM |
| 无候选降级 | 有歧义但无候选实体且 label=CONFIRM | → FOLLOWUP |

未命中任何规则：评分灰带 → **DetectionArbiter**（缓存复用）；`adopt` 策略下高置信
标签直通；评分清晰 → 阈值决策。

---

## 并入宿主程序（接入指南）

框架按**纯进程内库**设计：无后台服务、无外部存储、无跨轮状态（仅 128 条
LRU 分类缓存）。宿主集成有三个层次：进程内直调（最常见）、配置文件驱动装配、
HTTP 微服务包装（跨语言宿主）。

### 引入方式

```bash
# 方式一：pip 安装（包名 clarify-agent；_vendor 随包分发，离线可用）
pip install /path/to/clarify_agent

# 方式二：拷贝目录 / PYTHONPATH 指向其父目录
cp -r clarify_agent /your/project/libs/
```

纯规则与 Mock 模式**零第三方依赖**；真实 LLM 所需的 openai 全栈已内置
`_vendor/`（导入失败时自动加载），pip 安装后同样生效。

### 最小集成（进程内调用）

```python
# ---- 宿主启动时：构建单例（进程内共享，分类缓存带锁线程安全）----
from clarify_agent import UnifiedClarifyAgent, OpenAIClient

agent = UnifiedClarifyAgent(OpenAIClient(      # 或 llm=None → 纯规则模式（零 LLM）
    model="/home/models/Qwen3-30B-A3B",
    base_url="http://10.112.2.46:30000/v1",
    api_key="EMPTY",
    timeout=30.0,                              # HTTP 超时（默认 30s，防挂起占线程）
))

# ---- 每轮调用（异步宿主）----
from clarify_agent import InputContext, Turn

r = await agent.run(InputContext(
    utterance=user_text,                       # 唯一必填
    history=[Turn(role="user", text=...), ...],# 也接受原始 dict {"role","text"}
    state={                                    # 宿主有什么给什么，缺省安全降级
        "intent": ..., "slots": ..., "required_slots": [...], "slot_defaults": {...},
        "risk_level": 0.2, "confirmed": False,
        "rule_config": {"high_risk_words": [...]},   # 可逐请求下发，零代码定制
    },
    profile={"vip": True},
    trace_id=request_id,
))

# ---- 同步宿主：run_sync / run_dialog_sync（事件循环内调用亦安全）----
r = agent.run_sync(ctx)
r = agent.run_dialog_sync(latest=user_text, state={...}, other_context={...})

# ---- 宿主分支 ----
if r.decision.value == "不澄清":                # 放行，走宿主原有逻辑
    execute_action()
else:                                          # 追问 / 反问 / 混合
    send_to_user(r.payload["text"])            # 澄清话术
    # r.payload["focus"]: 缺失槽位或候选实体，可用于渲染选项按钮
```

### 返回契约（AgentResult）

| 字段 | 内容 | 宿主用法 |
|---|---|---|
| `decision.value` | `不澄清 / 追问 / 反问 / 混合` | 主分支 |
| `payload` | `text`（话术）+ `focus`（槽位/候选）或 `mode` | 直接播给用户 |
| `source` | `gate`（零 LLM）/ `llm_label`（直通）/ `llm`（灰区仲裁）/ `threshold` | 成本归因、AB |
| `latency_ms` / `s_followup` / `s_confirm` | 延迟与双通道评分 | 监控 |
| `trace` | route / 命中规则 / 12 项信号 / 语义标记 / llm_conflict | 排查审计 |
| `to_dict()` | JSON 可序列化全量 | 落日志 / 消息队列 |

### 包成 HTTP 微服务（跨语言宿主）

```python
from fastapi import FastAPI
from clarify_agent.integration.config import (
    load_config, build_agent_from_config, context_from_request)

cfg = load_config("clarify_config.json")   # llm/agent 参数全在配置（见 §7）
agent = build_agent_from_config(cfg)
app = FastAPI()

@app.post("/clarify")
async def clarify(body: dict):             # body 即 request 段格式（配置契约）
    r = await agent.run(context_from_request(body))
    return r.to_dict()
```

任何语言的宿主 POST `{utterance, history, state, profile}` 即可；
`config/full_input_demo.json` 是 body 格式的全字段示例。

### 宿主须知（运行时特性）

- **无状态**：框架不存对话，宿主每轮全量传 state → 天然水平扩容；单进程共享
  一个实例即可，多进程各建一个
- **无异常契约**：LLM 超时/挂掉/输出不可解析一律**静默降级**到规则与阈值路径，
  不向宿主抛异常（错误记录在 `trace["feature_errors"]`，如 `semantic:timeout`）
- **延迟分层**：门控命中 ms 级零 LLM；LLM 路径秒级。三个超时旋钮
  （`semantic_timeout_ms` / `arbiter_timeout_ms` / `reply_timeout_ms`）+
  OpenAIClient 的 HTTP `timeout`/`max_retries` 共同兜底
- **同步封装嵌套安全**：`run_sync` / `run_dialog_sync` / `process_conversation_sync`
  检测到已处于事件循环内时自动改在独立线程开新循环执行（FastAPI 同步端点 /
  Jupyter 可直接用，代价一次毫秒级线程切换）
- **`confirmed` 生命周期归宿主**：用户确认后置 `True`（DG1 豁免），动作执行完
  置回 `False`（框架不自动重置）；`process_conversation` 内置确认词检测可参考
- **安全底线**：LLM 输出永远压不过 Phase B 代码门控（高风险动作/确认状态），
  宿主无需担心提示注入改变放行逻辑
- **深度定制索引**：构造参数（§构造参数）、逐请求 `rule_config`（§4）、
  组件替换（§5）、配置文件驱动（§7）

---

## 配置与定制

### 1. 接入真实 LLM

```python
from clarify_agent import UnifiedClarifyAgent
from clarify_agent.detection import OpenAIClient

llm = OpenAIClient(
    model="/home/models/Qwen3-30B-A3B",       # 任意 OpenAI 兼容模型
    base_url="http://10.112.2.46:30000/v1",   # SGLang / vLLM / DeepSeek / Qwen API
    api_key="EMPTY",
)
agent = UnifiedClarifyAgent(llm)
```

`_vendor/` 内置 openai 依赖，`OpenAIClient` 会自动加载，无需 pip install。

离线测试用 `MockLLMClient(responses)`：`responses` 为 `{话语关键词: 分类JSON}`，
值可以是 dict（自动序列化）或 JSON 字符串；未命中关键词默认返回 no_clarify@0.8。
Mock 内置 `calls` 列表记录全部 prompt，便于断言 LLM 调用次数。

### 2. 延迟与能力的三档取舍

| 档位 | 配置 | 每请求 LLM 调用 | 适用 |
|---|---|---|---|
| 极速 | `semantic_mode="off"` | 0 次（仅灰区仲裁，无 LLM 时也没有） | 高 QPS、规则可覆盖的场景 |
| 均衡（默认） | `semantic_mode="detection"` + `staged_gate=True` | 代码规则命中：0 次；其余：1 次分类（adopt 直通 / 仲裁复用缓存） | LLM 主导决策，规则做安全网 |
| 全量 | 再加 `llm_reply=True` | 上述基础上 +1 次回复生成 | 全自然语言回复的体验型场景 |

### 3. LLM 标签策略（决策权分配）

```python
UnifiedClarifyAgent(llm)                             # 默认 adopt@0.65：LLM 主导
UnifiedClarifyAgent(llm, llm_label_policy="trace",   # 规则优先，分歧只留痕
                    semantic_gate=True)              # 语义规则(Phase D)恢复改写权
```

- `adopt`（**默认**）：置信度 ≥ 阈值(0.65)的标签（含 no_clarify——"不澄清"
  同样是 LLM 的合法判断）经 RuleGuard 修正后直接成为决策（source=`llm_label`，
  跳过评分裁决）；**Phase B 代码门控命中时
  仍然让位给规则**——安全底线不可被 LLM 绕过
- `trace`：LLM 只贡献语义标记与灰区仲裁，最终决策与高置信标签不一致时
  `trace["llm_conflict"]` 记录 `{llm_label, llm_confidence, final_decision}`
- `off`：分类 label 丢弃，纯评分/仲裁路径
- `semantic_gate=True`：语义规则 C03/C04/F02–F06 恢复评估权（可改写 LLM 判断，
  配合 trace 审计映射失真面）；默认 False——布尔映射是有损的，LLM 完整标签更可信

### 4. 业务自定义规则（detection rule_config，随请求下发）

```python
state = DialogState(
    intent="refund_order",
    required_slots=["订单号"],                        # 显式桥接 core F01 + 进 LLM prompt
    rule_config={
        "high_risk_words": ["删除", "退款", "批量发送"],  # 覆盖 DG1 词表
        "low_confidence_threshold": 0.55,               # detection 后检阈值
        "pre_check": [                                   # 自定义预检（跳过 LLM）
            {"patterns": ["确认", "是的"], "label": "no_clarify", "why": "用户已确认"},
            {"patterns": ["订单A"], "label": "no_clarify", "why": "已明确指认"},
        ],
    },
)
```

### 5. core 侧组件级定制（门控/评分/采集器/执行器）

`UnifiedClarifyAgent(collectors=..., gate=..., scorer=..., executors=...)` 可整体替换
（传入自定义 `gate` 时分段式门控自动关闭，回退单段流水线）；权重、阈值、词表等
细粒度定制见 [docs/CORE_README.md](docs/CORE_README.md)「配置与定制」一节。

### 6. 自定义语义映射

`integration.adapters.classification_to_semantic` 是 detection 分类输出 → 7 项语义
标记的映射（**只消费结构化字段**：ambiguous_items 类型 / missing_slots 槽位名 /
suspicious_premises，不 grep 自由文本），业务可重写（接受分类 dict 或
`ClarifyDecision` 对象）。默认这些标记仅写入 trace 观测；`semantic_gate=True`
时才参与门控。

### 7. 配置文件驱动入口（integration/config.py）

把**全部外部消费数据 + LLM/agent 参数**装进一份 JSON，代码只做装配与运行。
`config/full_input_demo.json` 是可直接运行的全量数据契约示例（`demo_full_input.py`
消费它），六个段各司其职：

| 段 | 内容 |
|---|---|
| `llm` | `mode: mock\|real\|none`；mock 的 `responses`（关键词→分类JSON）；real 的 OpenAI 兼容端点参数 |
| `agent` | UnifiedClarifyAgent 标量构造参数（`AGENT_PARAM_KEYS` 白名单校验，未知键报错） |
| `request` | 主请求：`utterance`（唯一必填）/ `history` / `state`（全部状态键）/ `profile` / `expect` |
| `probes` | 探针矩阵：`state_over`/`utterance`/`profile` 增量覆盖 + `expect_source/rule/llm_calls` 自校验 |
| `dialog` | detection 风格入口：DialogState 十字段 + `other_context` |
| `services` | 注入函数通道读数（affect 情绪基线 / facts 业务事实），`state._burden` 等可逐请求覆盖 |

编程接口（`clarify_agent.integration.config`）：`load_config` /
`build_llm_from_config` / `build_agent_from_config` / `context_from_request` /
`probe_context` / `dialog_case_from_config`；组件级定制（collectors/gate/scorer/
executors）仍走代码注入，不进配置。

---

## 输出格式

统一流水线返回 core 的 `AgentResult`，`to_dict()` 示例（灰区仲裁命中）：

```json
{
  "decision": "追问",
  "payload": {
    "text": "方便告诉我这次的预算上限吗？我好匹配合适的推广渠道。",
    "focus": ["预算上限"],
    "label": "clarify_followup",
    "confidence": 0.62,
    "trigger_signals": ["预算待定"],
    "missing_slots": ["预算上限"],
    "ambiguous_items": [],
    "suspicious_premises": [],
    "risk_level": "low",
    "engine": "detection"
  },
  "source": "llm",
  "reason": "推广方向已明确，但预算尚未确定",
  "s_followup": 0.573,
  "s_confirm": 0.161,
  "latency_ms": 812.4,
  "trace": {
    "trace_id": "B-gray",
    "staged": true,
    "feature_errors": [],
    "feature_latency_ms": {"nlu": 0.05, "semantic": 802.3},
    "semantic": {"intent_incomplete": false, "...": "..."},
    "gate": {"hit": false, "rule": "", "kind": "", "reason": ""},
    "signals": {"missing_slot_ratio": 0.5, "...": "..."},
    "scores": {"s_followup": 0.573, "s_confirm": 0.161},
    "route": "gray",
    "decision": "追问",
    "source": "llm"
  }
}
```

- `source ∈ {gate, llm_label, llm, threshold, threshold_fallback}`——决策来自哪一层
- `trace.staged` 标记分段式流水线；Phase B 命中时无 `semantic` 段（LLM 未执行）
- `trace.llm_conflict`（出现时）：高置信 LLM 标签与最终决策的分歧记录
- `payload` 在灰区/直通路径携带 detection 的全部结构化信号；门控路径的 `focus`/`text`
  由增强执行器从特征包回退补全
- 需要 detection 原生契约时用 `integration.result_to_clarify_decision(result)`
  还原为 `ClarifyDecision`（evaluate.py 的 unified 引擎即如此对齐两套输出）

---

## 评测

`evaluate.py` 在 clariQ 数据集（`Data/data_all.csv`，299 条）上支持双引擎对比：

```bash
python evaluate.py --engine detection [--mock] [--limit N] [--output PATH]
python evaluate.py --engine unified   [--mock] [--limit N] [--output PATH]
```

- 统一二分类口径：`no_clarify`→1，其余三种澄清→2（与 detection 原评测一致）
- unified 引擎额外输出 **决策来源分布**（gate/threshold/llm/llm_label 占比），直接
  量化「快慢分离」效果：多少请求被规则层零 LLM 消化
- 结果 CSV 落盘 `output/test_results_<engine>.csv`
- detection 引擎历史成绩（Qwen3-30B-A3B，不传 topic_desc）：准确率 **67.56%**，
  加权 F1 **72.96%**；详见 `output/评估报告.md` 与 [ARCHITECTURE.md](ARCHITECTURE.md) §7
- 注意：clariQ 数据只有裸话语（无对话状态/槽位），unified 引擎的门控与评分通道
  发挥受限，两引擎在该数据集上的差异主要反映 LLM 分类路径本身

---

## 子项目文档

| 文档 | 内容 |
|---|---|
| [docs/CORE_README.md](docs/CORE_README.md) | core 框架原文档：模块详解、评分权重、7 种扩展示例、FAQ |
| [docs/DETECTION_README.md](docs/DETECTION_README.md) | detection 原文档：四种标签、评测结果 |
| [ARCHITECTURE.md](ARCHITECTURE.md) | detection 架构详解（含 assets/ 架构图：整体架构、时序、决策逻辑） |

架构图重新生成：`python3 generate_diagrams.py`（`.pylib/` 内置 svgwrite/cairosvg，自动加载）。

---

## 常见问题

### Q1：一定要接 LLM 吗？

不需要。三种离线形态：
- `ClarifyAgent()`（core）：纯规则+评分，覆盖 F01/C01/C02/C05/D01/D02 六条代码规则；
- `UnifiedClarifyAgent(MockLLMClient())`：离线演示全链路（含分段门控与灰区仲裁）；
- `UnifiedClarifyAgent(llm=None)`：关闭灰区仲裁与语义检查，core 规则 + DG1 + 自定义预检仍生效。

### Q2：统一流水线会不会每轮都调 LLM，失去"快"的优势？

不会——这正是分段式门控（默认开启）解决的问题：代码规则在 Phase B 先行，命中即
返回，**全程 0 次 LLM 调用**（高风险 DG1、缺槽 F01、自定义预检等都在此列）；只有
代码规则判不了的请求才支付 1 次分类调用（Phase C），灰区仲裁复用该结果不新增调用。
仍嫌慢可设 `semantic_mode="off"`——语义类规则(F02~F06/C03/C04)改由灰区仲裁兜底。

### Q3：LLM 超时/挂了会怎样？

四重降级，用户无感知：
- 语义检查超时/异常/JSON 无效 → 7 项标记全 False（等价规则未命中）
- 灰区仲裁超时/异常 → 回退阈值决策（source=threshold_fallback）
- 回复增强超时/异常 → 保留 core 模板文案
- detection 分类 JSON 解析失败 → CONFIRM@0.3 保守兜底（再经后检规则修正）

### Q4：LLM 的判断和规则打架了怎么办？

v0.3 起默认 **LLM 主导**：高置信(≥0.65)标签直通决策（`llm_label_policy="adopt"`），
唯一永远压过 LLM 的是 Phase B 代码门控（高风险 DG1/C01、缺槽 F01、拒绝追问 D01
等安全底线——提示注入/模型漂移都绕不过）。语义规则想改写 LLM 判断需显式
`semantic_gate=True`，且 `trace` 模式下分歧写入 `trace["llm_conflict"]`
（llm_label/llm_confidence/final_decision）供审计。两种决策权的对比演示见
`demo_unified.py` B' 用例。

### Q5：为什么门控命中时回复是模板文案而不是 LLM 生成的？

门控是零 LLM 的快路径，默认不追加回复生成调用。但增强执行器会用特征包把模板
"具体化"：追问自动填充缺失槽位 focus（"能再具体说一下您的出发城市、出发日期吗？"），
反问用候选实体构造选择问句（"您是指订单A，还是订单B？"）。想要全自然语言回复：
`llm_reply=True`（快路径追加 ReplyGenerator，超时回退模板），或走灰区路径（天然
携带 LLM `next_reply`）。Mock LLM 只产出分类 JSON，回复增强会识别并静默回退——
自然回复需真实 LLM。

### Q6：`run_dialog` 和 `run` 该用哪个？

- 上游已有 DST/特征体系 → `run(InputContext)`，可注入自定义 collectors；
- 上游是 detection 风格的对话状态 → `run_dialog(latest, state, other_context)`：
  `DialogState.required_slots` 显式桥接 core F01 与缺失率评分（非空时同步进入
  LLM prompt），`rule_config`、候选实体、系统事实全量透传；
- 只要 detection 原生行为做对比/回归 → `run_detection(latest, state)`。

### Q7：多轮对话中"确认"状态如何流转？

`process_conversation` 自动维护：user turn 含确认词（确认/是的/对/好/ok…）→
`state.confirmed=True`（后续 DG1 不再拦截）；agent turn → 更新
`last_agent_question`；决策产出的 risk_level 回写状态；required_slots 跨轮保持。

### Q8：同步接口（run_sync / run_dialog_sync 等）有什么限制？

嵌套安全：无事件循环时直接 `asyncio.run`；已处于循环内（FastAPI 同步端点 /
Jupyter）时自动改在独立线程中开新事件循环执行，不会抛 RuntimeError——代价是
嵌套场景多一次线程切换（毫秒级）。异步宿主仍建议直接 `await run(...)` /
`run_dialog(...)`，省掉切换开销。

---

## 许可证

内部框架，按项目实际协议执行。

## 版本

- **v0.3.0**：**LLM 主导，规则做安全网**——`llm_label_policy` 默认 `adopt@0.65`
  （高置信标签经守卫修正后直通）；语义门控(Phase D)降为可选（`semantic_gate=False`
  默认）；语义映射只消费结构化字段（不再 grep 自由文本，杜绝措辞误触发）；
  adopt 路径的冲突判定改用守卫修正后的标签；新增配置文件驱动入口
  （integration/config.py + config/full_input_demo.json 全量数据契约示例）；
  集成增强：新增 run_sync、*_sync 嵌套安全（事件循环内调用自动转独立线程）、
  history 容错原始 dict、OpenAIClient HTTP 超时/重试参数、pip 安装支持
  （pyproject.toml，_vendor 随包分发）、readme 接入指南
- v0.2.1：分段式门控（代码规则先行，快路径真零 LLM）；DetectionEngine 共享
  分类缓存（每请求至多 1 次分类调用）；`llm_label_policy` 高置信标签直通/冲突留痕；
  `DialogState.required_slots` 显式桥接（进 core F01/评分 + LLM prompt）；增强执行器
  （focus 回退补全、候选选择问句）；MockLLMClient 兼容 dict 响应体
- v0.2.0：合并 clarify_agent 与 clarify_agent_detection；新增 integration
  融合层（UnifiedClarifyAgent、统一门控、语义桥接、灰区仲裁升级、双引擎评测）
- v0.1.0：core 主体框架 + 11 条硬规则 + LLM 语义 Skill（原 clarify_agent）
- detection：3 阶段判别流水线 + clariQ 评测（原 clarify_agent_detection）