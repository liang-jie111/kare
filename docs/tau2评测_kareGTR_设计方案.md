# KARE × τ²-Bench：用 GTR 架构做 τ 评测的方案设计

> 一句话总览：**把本目录 KARE 的 Guard-Talker-Reasoner（GTR）会话引擎当作 τ²-Bench 的
> 「被测 Agent」接入，让 τ 的 domain_policy + 环境工具充当 Talker 的知识源与动作出口，
> Reasoner 慢思考状态照常注入生成层，从而在 τ 的官方评分（DB×COMMUNICATE）之外，
> 叠加 KARE 的 route / guard / facts / reasoner 消融诊断。**
>
> 状态：设计方案（尚未实现）。术语对齐：`tau2-bench` = `../tau2-bench` 仓库；
> 被测侧在本目录 `kare/`。

---

## 0. TL;DR

| 项 | 结论 |
|:--|:--|
| 接入点 | τ²-Bench 的 `HalfDuplexAgent` 工厂——注册一个 `KareTauAgent`，τ 的 orchestrator 完全不动 |
| 核心改动 | **KARE 侧主要是 Talker**：不完备分支从「诚实出口」换成「工具决策出口」；框架只需给 `TalkerResult` 加一个可空 `tool_calls` 字段（additive，不改骨架） |
| Guard | **默认 pass-through**（τ 的 task 天然在业务域内、由 user simulator 决定结束），预留策略风险开关 |
| Reasoner | TSB 的 8 个任务**近乎原样复用**（ContextSummary / Milestones / Facts / Reflection / Infer / NextStep / KnowledgePitfall / RetrieveHint），`enabled_tasks` 消融即实验变量 |
| 工具决策 | Talker 不完备时由 `ToolPlanner`（新策略组件）输出 `{decision: tool|ask|answer, tool_name, args}`，经适配器转成 τ 的 `AssistantMessage(tool_calls)` 走官方 orchestrator 执行——**保证轨迹与 DB 终态完整** |
| 检索 | airline/retail/telecom 的「候选知识」= policy 静态文本 + 工具观测；`banking_knowledge` 把 KB_search 工具做成 kare Retriever 接入现有 RAG 骨架 |
| 评测产物 | τ 官方 reward ⊆（reward_basis）+ KARE 诊断（route 分布 / 工具调用率 / facts 保真度 / ablation 矩阵 / xlsx+json） |
| 关键风险 | kare 后台 asyncio 循环 × τ 同步 orchestrator 的**事件循环桥**；每 task 一个 session 的预算/成本；prompt 语言（τ 是英文场景） |

---

## 1. 背景与目标

- **τ²-Bench**（`../tau2-bench`，Sierra 出品）是客服 Agent 评测基准：域＝`mock / airline /
  retail / telecom / banking_knowledge`，半双工文本为主。每个 task 有 `user_scenario`
  （用户模拟器的剧本）、`domain_policy`（政策文本）、`evaluation_criteria`
  （默认 `reward_basis = [DB, COMMUNICATE]`：终态 DB 哈希一致 × 必要话术命中）。
- **KARE**（本目录）是客服会话引擎：**Guard（快判断）→ Talker（RAG 检索+判分+生成）→
  Reasoner（后台慢思考状态供给）**，已在 TSB 银行客服场景验证（8096 全量 111 条 probe
  均分 96.94）。
- **目标**：把 KARE 当被测对象接入 τ 的框架，回答三类问题：
  1. **能力**：GTR 架构（状态维护 + 慢思考增益 + 补召回）能不能在 τ 的「政策 + 工具 +
     数据库终态」偏动作型任务上达到/超过标准 LLM tool-calling agent；
  2. **定位**：GTR 各层（Guard/Talker/Reasoner 各任务）对 τ 得分**各自贡献多少**
     （消融）——反哺 TSB 的架构决策；
  3. **诊断**：τ 只有 reward 一个数，KARE 能给出 route / guard / facts / 工具轨迹等
     per-turn 可解释信号。

> 边界：**KARE 框架层不做业务设计**（CLAUDE.md 约束），τ 的所有适配都落在
> **应用层**（新建 `examples/tau_conv/`）；对 kare/ 框架仅允许「additive 字段」级别的
> 改动（见 §4.2 与 §10）。

---

## 2. 两套系统的接口盘点

### 2.1 τ²-Bench 侧（被测侧，几乎不改）

| 组件 | 接口 | 关键点（文件） |
|:--|:--|:--|
| Agent | `HalfDuplexAgent(tools: list[Tool], domain_policy: str)`；实现 `get_init_state(message_history)` 与 `generate_next_message(message, state) -> (AssistantMessage, state)` | `src/tau2/agent/base_agent.py` |
| 消息 | `UserMessage`（用户文本）/ `ToolMessage`（工具结果，`id` 对应 tool_call，`content` 为结果原文）/ `MultiToolMessage` / `AssistantMessage`（**文本 XOR `tool_calls`**） | `src/tau2/data_model/message.py` |
| 工具 | `as_tool(func)` 包装域 API；`tool.openai_schema` 生成 function-calling schema | `src/tau2/environment/tool.py` |
| 编排循环 | 半双工：agent 文本→user；agent `tool_calls`→环境执行→`ToolMessage` 回 agent；直到 stop / `max_steps` / `max_errors` | `src/tau2/orchestrator/orchestrator.py` `step()` |
| 环境 | `env.get_response(tool_call) -> ToolMessage`，数据库状态在 env 内；**DB 终态哈希是评分的唯一真相**（`EnvironmentEvaluator`） | `src/tau2/environment/` |
| 评测 | `reward = Π reward_basis`；诊断项 `partial_action_reward`（对 reference actions 的相似度）、`nl_assertions`（LLM 断言） | `docs/evaluation.md` |
| 注册 | `registry.register_agent_factory(factory, "名字")`；factory 签名 `factory(tools, domain_policy, **kwargs)` | `src/tau2/registry.py` |
| 运行 | Level3 `build_orchestrator / run_simulation`（自定义 agent 的推荐入口）；Level2 `run_domain(TextRunConfig)` | `docs/running_simulations.md` |

**τ 侧无需任何改动**——`KareTauAgent` 以官方工厂形式注册即可。

### 2.2 KARE 侧（本目录）

| 层 | 抽象 | 现在的能力（TSB 实例） |
|:--|:--|:--|
| Guard | `decide(ctx, user_input) -> GuardDecision`，动作 PASS/CLARIFY/TRANSFER_HUMAN/BLOCK/END | TSB 4 路并行（banking/complained/finished/safe），LLM 判定 fail-open |
| Talker | `respond(ctx, user_input) -> TalkerResult(message, route, quality_ok, meta)`；骨架 `KcRagTalker`（检索→Merge→判分→完备生成/不完备出口） | 检索（kg_service/vector/es）→ KC 二元/answerability 判分 → 完备：Composer 组装生成 + Relevance；不完备：HonestExit / StrategyExit（六策略）；语义缓存三链路可关 |
| Reasoner | `Reasoner.build_tasks() -> list[ReasonerTask]`；调度器 per-session 触发/准入/降级/记账 | 8 任务：ContextSummary / Milestones / Reflection / Infer / NextStep / KnowledgePitfall / RetrieveHint（+ semantic_cache，语义缓存三链路） |
| 状态 | `SessionContext.persistent` 读写；`ctx.write(键,值)`；Talker `_state_block()` 注入 | facts（已确认/待确认）、milestones、inferred、reflection_notes、knowledge_pitfalls、next_step、re_retrieved_docs |
| 入口 | `create_agent(guard, talker, background=..., event_bus=...)`；`agent.handle(session_id, text)` 一轮 | `examples/tsb_conv/app.py` `build_agent` |

**映射直觉**：τ 的「上一轮已获取的工具结果」≈ KARE 的「候选知识 + facts」；
τ 的 `KC 完备性` ≈ KARE 的「是否有充分依据执行政策动作」。GTR 的骨架语义**天然对得上**
——只是 τ 的「知识」里多了一类叫做「环境工具状态」的输入，且 Talker 需要能**主动发起工具调用**。

---

## 3. 总体架构：桥接模型

```
 τ²-Bench（被测框架）                        KARE（被测引擎，本目录）
 ───────────────────────                    ──────────────────────────────
 domain_policy（政策文本） ──► TauApp 配置 ──► ppl 注入：（ttt）系统指令 + 候选知识块
 tools（域 API）           ──► TauApp 持有 ──► ttt 工具决策时经适配器发出 tool_calls
 tasks（user_scenario）    ──► UserSimulator（τ 自带，模拟客户） ◄── 最终文本回复
 ───────────────────────                    ──────────────────────────────
 orchestrator.step()                       Agent（TauApp 包装 create_agent）
   │ user 文本 ───────────────► KareTauAgent.generate_next_message
   │                              └─ user 轮：guard 快判 + ttt 一轮完整流程
   │                                  ↓ ttt 决策 = tool_call？
   │  ◄──────────── AssistantMessage(tool_calls)（无文本）
   ▼ 环境执行 → ToolMessage ─► KareTauAgent.generate_next_message（子轮）
   │                              └─ 工具子轮：ttt 继续（tap 不推进用户轮次）
   │                                  ↓ 决策 = answer
   │  ◄──────────── AssistantMessage(文本)（唯一发给用户的回复）
   │
   └─ 直到 user_stop / max_steps
 reward = DB哈希 × COMMUNICATE（τ 官方） + KARE debug 明细（可选 xlsx）
```

### 关键决策点

1. **工具调用必须走 τ orchestrator**（适配器返回 `AssistantMessage(tool_calls)`），
   而不是 KARE 内部直接调 env。原因：官方 `SimulationRun.messages` 轨迹才完整、
   DB 写操作经 env 落库、`partial_action_reward` 等诊断才有意义。**唯一例外**是
   纯只读的 KB 检索（见 §6），行为等价可内联，默认仍走官方路径。
2. **同一用户轮内的工具链是「子轮」**：不推进 `ctx.turn_index`、不重复触发 per-turn
   reasoner 任务、不进 ctx.history 的 user 侧（避免污染摘要/历史注入）。工具观测写
   入 `ctx.persistent`（`tau_tool_observations` 环形槽）。
3. **回答用户=工具链终结**：适配器只在 ttt 给出**文本**时把该文本交给 τ user simulator；
   工具子轮里 ttt 若有文本但带 `tool_calls` 永不共存（协议强制 XOR），子轮文本即终答。

---

## 4. GTR 三层在 τ 域的角色与适配

### 4.1 Guard：默认 pass-through，策略风险开关可选

τ 的 task 都是业务域内合法诉求（机票改签、售后、电信套餐），由 user simulator
控制结束时机；TSB 的「非业务意图 / finished」分流在 τ 里**没有对应物**，误触发反而
会拦断任务（参见 `docs/probe_111_gtr_0904_分析报告.md` 模式 A：guard 过宽扣分）。

- **默认**：`TauGuard` 恒 PASS（`reason="tau_pass"`），payload 携带计数与判定 trace，
  保证 debug 链路照常记录——TestGuard 只留一个**可开关**的策略风险判定
  （`config.tau_guard.risk_check`，默认 false）：对「要求违规操作 / 辱骂」判
  TRANSFER_HUMAN，并把该判定作为 signal，不拦正常流程。
- 对照组：`enable_guard=false` 时不挂 Guard 直接比——这是消融的一个维度（§8）。

### 4.2 Talker：核心改动（新策略组件，框架只加一个 additive 字段）

TSB 现有骨架 `_respond_normal` 的分支已经够用：完备 → Composer 生成文本；不完备 →
**ExitPolicy**。τ 域只是把「不完备」的语义从「知识不足 → 诚实出口」换成
「依据不足 → 决定下一步动作（查工具 / 追问用户）」。

#### 4.2.1 框架 additive 改动（仅一处）

`kare/core/protocols.py` 的 `TalkerResult` 增加可空字段：

```python
@dataclass
class TalkerResult:
    message: Message
    route: str = "talker"
    quality_ok: bool = True
    meta: dict[str, Any] = field(default_factory=dict)
    tool_calls: list[dict] | None = None    # ← 新增：路由到环境执行的动作请求（None=常规文本回复）
```

`tool_calls` 形如 `[{"name": "get_reservation_details", "arguments": {...}}]`，
与 τ 的 `ToolCall` 字段对齐。**不改骨架**：现有 TSB Talker 永远不填该字段，行为零变化。

#### 4.2.2 应用层：TauKcRagTalker（`examples/tau_conv/talker_tau.py`）

复用 `KcRagTalker` 骨架，**只换策略组件、不覆写流程方法**（遵守单一编排器约定）：

| 组件 | 实现 | 说明 |
|:--|:--|:--|
| Judge | `TauCompletenessJudge`（新 prompt：given 政策 + 工具观测 + facts，能否完成政策动作/回答） | 判分卡 `is_complete` 驱动完备/不完备分支，语义同 TSB |
| ExitPolicy | `ToolPlannerExitPolicy`（新，替代 HonestExit） | 不完备时调用 **ToolPlanner**（LLM 结构化输出），不再是生成「诚实话术」 |
| ToolPlanner | 内置组件：`{decision: "tool"|"ask"|"answer", tool_name, arguments, reply_text, reason}` | 决策出口：工具→`TalkerResult(tool_calls=...)`（route=`tau_tool_call`）；ask/answer→文本回复 |
| MergePolicy | 沿用 `ExtraAloneMergePolicy`（off 或保留补召回，见 §4.3 RetrieveHint） | 补召回=追加工具观测/检索增量 |
| Composer | 修改 prompt 模板：候选知识块 = policy 相关段落 + 已获取工具结果 + facts | `{candidate_kg}` 复用现有占位符 |
| Relevance | 沿用（生成后答非所问检测） | — |

流程（与 `_respond_normal` 一一对应）：

```
respond(ctx, user_input)
  0. （facts 前台更新，沿用）                                  # FactsUpdater 若启用
  1. 检索：policy 检索器（§6） top-k；空→视作候选知识不足
  2. MergePolicy.apply（补召回/工具观测候选）
  3. 写 last_retrieved_docs（reasoner 读）
  4. _judge_card → TauCompletenessJudge → card
  5. DefectTracker.resolve（沿用）
  6. 完备      → composer 生成文本（route=tau_reply）→ Relevance → TalkerResult(文本)
    不完备    → ToolPlannerExitPolicy.exit → ToolPlanner 决策
               tool  → TalkerResult(tool_calls=[...], route="tau_tool_call", quality_ok=False)
               ask   → 文本回复（追问用户，route=tau_ask）
               answer→ 文本回复（route=tau_answer）
```

**ToolPlanner 的 prompt 输入**：当前 query + 已调工具观测 + facts（reservation_id /
user_id 等）+ policy 相关段落 + milestones/next_step。输出确定性 JSON，解析失败
fail-open → 转 answer（提醒依据不足请用户补充）——与 reasoner 任务同一套
`utils.extract_json` / `coerce_state_ops` fail-open 哲学。

**工具决策的去重与轮次控制**：ToolPlanner 决策查某个工具时，先查 `tau_tool_observations`
是否已有同一 `(tool_name, 参数)` 的观测，命中则改走 `ask`（防死循环）；
同一不完备连续出现 ≥2 次 → 强制 `ask`（对应 TSB StrategyExit 的 `CLARIFY_BUDGET`）。

> 语义缓存三链路：**τ 评测默认关闭**（`reasoner.enabled_tasks` 不含 `semantic_cache`，
> `semantic_enabled=False`）。依据：8094/8096 两轮实验均显示 cache gen 直回会固化错误口径
> （见 `docs/probe_111_gtr_0904_分析报告.md` 模式 B），且 τ 是动作型任务、缓存收益低。

### 4.3 Reasoner：TSB 8 任务近乎原样复用，消融变量

| 任务 | 分组 | 在 τ 域的语义 | 复用 | 备注 |
|:--|:--|:--|:--|:--|
| ContextSummaryTask | A | 当轮 gist/intent（如「改签 2024-05-16 到 LAX」） | ✅ 原样 | Guard/Talker 读 |
| MilestoneTask | A 每2轮 | 任务推进台账（已查预约/已确认操作/待确认），`action_to_take` 直接喂 ToolPlanner | ✅ 原样 | 与 τ 政策步骤天然对应 |
| FactsUpdater（前台） | — | 关键信息表：`reservation_id / user_id / 目标日期` 等；unconfirmed=待向用户收集 | ✅ 原样 | 状态注入核心 |
| ReflectionTask | B | 漏查/漏问上一轮 | ✅ 原样 | |
| InferTask | B 120s节流 | 政策适用性推断（如「gift card 不能补退现」） | ✅ 原样 | 需 τ 文本，prompt 微调 |
| NextStepTask | B | 建议下一步（查哪个工具/问哪条信息） | ✅ 原样 | 与 ToolPlanner 同源，可互为校验 |
| KnowledgePitfallTask | B | **政策易错点**（条款组合/条件分支） | ⚠️ prompt 微调 | 政策文本是静态的，`last_retrieved_docs` 喂小段政策 |
| RetrieveHintTask | C | KC 不足 → 建议再查的工具/检索 query | ⚠️ prompt 微调 | 产 `retrieve_hints`；下轮 MergePolicy 消费 |

**消融即实验变量**：`config.json` 的 `reasoner.enabled_tasks` 决定哪些任务启用（框架
fail-open，不启用的任务只是少写状态键）。这天然支持「全开 vs 无 reasoner vs 只开
facts+summary」等消融（§8）。

### 4.4 facts / 状态注入

沿用 `_state_block()`（已确认事实 / 待确认信息 / milestones / reflection / inferred），
只是生成 prompt 的措辞从银行日语改成 τ 的英文政策语境。facts 在 τ 里的价值最大：
`reservation_id`、`user_id`、变更目标等跨轮携带，避免重复追问（τ user simulator
对重复追问会不耐烦，影响较长的信息收集型 task）。

---

## 5. Agent 适配器（KareTauAgent）与事件循环桥

### 5.1 消息映射

| τ 输入 | 处理 | τ 输出 |
|:--|:--|:--|
| `UserMessage(content=文本)` | kare user 轮（guard + ttt） | `tool_calls` → `AssistantMessage(content=None, tool_calls=…)`；文本 → `AssistantMessage(content=…)` |
| `ToolMessage` / `MultiToolMessage` | kare 工具子轮：观测入 ctx → ttt 继续 | 同上（子轮文本=最终回复）|

### 5.2 事件循环桥（关键工程点）

τ orchestrator 的 `step()` 是**同步**循环，而 kare 的 SessionManager 后台循环 +
talker/guard/reasoner 都是 asyncio。桥接策略：

```python
class KareTauAgent(HalfDuplexAgent["KareTauState"]):
    def __init__(self, tools, domain_policy, tau_config_path, *, llm=None):
        super().__init__(tools=tools, domain_policy=domain_policy)
        self._loop = asyncio.new_event_loop()      # 专用 kare 事件循环
        self._thread = Thread(target=self._run_loop, daemon=True); self._thread.start()
        # 在该循环内 build TauApp + agent.start()（后台调度循环一起起）
        self._app = run_coro_sync(self._loop, _build_tau_app(tools, domain_policy, tau_config_path))

    def generate_next_message(self, message, state):
        return run_coro_sync(self._loop, self._a_generate(message, state))

    def stop(self, message=None, state=None):
        run_coro_sync(self._loop, self._app.shutdown())   # save_all + manager.stop
```

`run_coro_sync` = `asyncio.run_coroutine_threadsafe(coro, loop).result(timeout)`。
要点：
- 每个 `KareTauAgent` 一个常驻循环线程；`agent.start()` 只在首个 task 前起一次；
- 逐个 task 是**同一进程内串行**跑，session 以 `task.id` 为 session_id，`stop()` 时
  `save` + `drop_session`（预算回收）；
- τ 的 `max_concurrency`（多进程/多线程并发）暂时**不做**：kare 后台任务 + es/kb 连接
  按单个 agent 实例挂载，多并发需先做资源隔离（列入后续）。

### 5.3 会话生命周期与成本

- `session_id = f"{domain}:{task.id}:{trial}"`；
- `KareTauState` 存 `session_id / app / pending_query`，下一轮恢复；
- **成本记账**：kare 的 LLM 调用不经过 τ 的 `generate()`，`SimulationRun.agent_cost`
  默认为 0。方案：TauApp 内做 usage 计数（reasoner 记账已有 `actual_tokens` 校准），
  评测脚本按 token 估算换算成 cost 写进结果文件；τ 官方 cost 字段标注「不含 kare」。

### 5.4 与 run_episode / HttpEnvClient 的关系

TSB 现有的 `run_episode` + `HttpEnvClient` 对接的是外部 UserSimEnv HTTP 服务，
**与本方案无关**——τ 自带 in-process env + user simulator，适配器只走
τ 的 `orchestrator`。新的 tau 评测脚本不复用 `sim_run_all_cli`，但复用它的
`_export_xlsx` / debug 快照口味写 tau 的产物（§7）。

---

## 6. 域映射与检索接入

### 6.1 候选知识的两种来源

| 来源 | 做法 | 适用域 |
|:--|:--|:--|
| **静态政策** | 实现一个 `PolicyRetriever`：把 `domain_policy` 按「## 节」切块、按 query 相似度（复用 `embedding`）取 top-k | airline / retail / telecom / mock |
| **工具状态** | ToolPlanner 决策出的工具调用 → 观测进 `tau_tool_observations` → 下个子轮作为候选知识 | 全部 |
| **KB 检索** | `banking_knowledge` 的 `KB_search*` 工具包成 `KbToolRetriever`（只读工具经 τ 环境执行，结果格式化成 docs） | banking_knowledge |

> airline/retail/telecom 的 policy 明确「不得使用用户/工具之外的信息」——所以政策段落
> 只是「规则」，工具观测才是「数据」；这与 TSB「知识即候选、生成严格遵循」完全同构。

### 6.2 域矩阵

| 域 | 检索源 | 工具特点 | 备注 |
|:--|:--|:--|:--|
| mock | 政策（短） | 读写都少 | **首个接入/冒烟目标** |
| airline | 政策 | `get_*`（只读查）+ `book/cancel/update_*`（写）| 写前要用户确认（政策）→ ToolPlanner 的 `ask` 分支很关键 |
| retail | 政策 | 订单/商品/退款 | 同上 |
| telecom | 政策 | 套餐/账单/业务变更 | 政策长，检索切块收益大 |
| banking_knowledge | KB_search（bm25/dense）+ 政策头 | KB 工具 + 少量 DB 工具 | 与 TSB RAG 形态最像，KARE 主场 |

### 6.3 检索器实现注意

- `PolicyRetriever` 实现 kare 的 `retrieve(query, top_k) -> list[doc]` 鸭子类型即可
  （Key：`question`/`answer`/`score`，复读 KcRagTalker 的 `_format_knowledge`）；
- `KbToolRetriever` 内部确定性地按固定 query 调 KB 工具并格式化——**只读**，可内联
  执行（不进 τ 官方轨迹），也可走官方 tool_call 路径（推荐，若要 ACTION 诊断）。

---

## 7. 评测与指标

### 7.1 官方指标（τ 直接给）

- `reward`（= DB×COMMUNICATE，按 `reward_basis`）；`termination_reason`
  （USER_STOP / MAX_STEPS / TOO_MANY_ERRORS 是最直接的失败信号）；
- 诊断：`partial_action_reward`（对 reference actions 的匹配率，read/write 分列）、
  nl_assertions（若有）。

### 7.2 KARE 诊断指标（新增，per-turn + per-episode）

| 维度 | 指标 |
|:--|:--|
| route | `tau_reply / tau_ask / tau_answer / tau_tool_call / guard_*` 分布 |
| 工具行为 | 每 task 工具调用数、只读/写 比例、`ToolPlanner.decision` 分布、死循环率（同一工具重复观测数） |
| 状态保真度 | facts 里 `reservation_id / user_id` 等关键键是否**正确**提取（对 reference actions 的参数做回测） |
| 慢思考 | reasoner 各任务触发/短路/失败统计；`inferred/next_step` 与 ToolPlanner 的一致性 |
| 质量 | `quality_ok / is_relevant / kc_is_complete` 比率；不完备轮占比 |
| 成本 | 每 task token 估算、reasoner 记账 overrun |

**记录通路**：per-turn 的 kare debug 快照沿用 `debug_snapshot`（agent_env.py），在
适配器里与 τ 的 `AssistantMessage.meta`/`raw_data` 合并，写进 τ 的 `SimulationRun`
消息或独立的 `tau_runs.jsonl`；评测脚本汇总成 `xlsx`（复用 `sim_run_all_cli`
的 `_export_xlsx` 思路）+ `summary.json`。

### 7.3 结果对比口径

- 同 task 同 seed：官方 `llm_agent`（基线）vs `kare_tau_agent` 全开；
- 判读：reward 提升是「动作做对」，`termination_reason=MAX_STEPS` 下降 = 动作推进更高效。

---

## 8. 对照实验 / 消融矩阵

```
                reasoner.enabled_tasks             guard    semantic_cache
A  基线          llm_agent（τ 原生）                  —        —
B  Kare全开       全部任务                             on        off（默认）
C  无慢思考        []（关全部，facts 也关）             on        off        → Reasoner 整体贡献
D  仅状态       context_summary+milestones+facts      on        off        → 状态维护 vs 智能增益
E  仅增益       reflection+infer+next_step+pitfall    on        off
F  补召回        B 全开 ± retrieve_hint               on        off        → 补召回链路是否接上（_merge_stats）
G  无Guard      B 但 guard 不挂                       off       off        → Guard 干扰（预期≈0）
```

每个 ×3 seeds / ×N trials，输出每格 `reward(avg/std) + 分布`；另把 TSB 侧结论
（cache gen 放大口径错误、guard 过宽扣分）在 τ 域复核。

---

## 9. 落地步骤（里程碑）

| 里程碑 | 内容 | 验收 |
|:--|:--|:--|
| **M1** | (1) `protocols.py` 加 `TalkerResult.tool_calls`（additive，跑 TSB 冒烟保证零回归）；(2) 建 `examples/tau_conv/` 骨架（config + PolicyRetriever + TauGuard pass-through） | TSB 原用例照常；`t import` 可过 |
| **M2** | ToolPlanner + TauKcRagTalker + `KareTauAgent` 适配器 + 事件循环桥；在 **mock** 域跑通完整循环（user→guard→talker→tool_call→env→talker→reply） | mock 域 reward 与 llm_agent 可比、轨迹含 tool_calls |
| **M3** | airline / retail / telecom 三域接入；reasoner 全开；诊断 xlsx/json 落盘 | 三域 reward + termination_reason 对比基线；`_merge_stats` 可读 |
| **M4** | 消融矩阵全量跑（§8）+ banking_knowledge KB 检索接入 + 调优（prompt 英文、budget、成本核算） | M4 报告：每个消融格的 reward 与归因结论 |

参考 TSB 的 `sim_run_all_cli` 组织一个 `tau_run_all_cli.py`：`--domain --tasks-range
--trials --config --out-dir`。

---

## 10. 风险与未决问题

| # | 风险/问题 | 对策 |
|:--|:--|:--|
| 1 | **事件循环桥**：τ 同步循环 × kare asyncio，死锁/超时 | 专用线程 + `run_coroutine_threadsafe().result(timeout)`；`Agent.handle` 已有 `duration_ms` 可监控 |
| 2 | **每轮多次 LLM 成本**（judge + planner + compose + reasoner ≤ 每用户轮 4–6 次） | `TextRunConfig` 限 task 数先跑小集；reasoner 任务按 τ 域剪枝（关 infer/pitfall 看成本-收益）；预算 `g_total/g_main` 调大 |
| 3 | **prompt 语言**：τ 场景英文、TSB prompt 日文/中文 | τ 域独立一套英文 prompt（policy 即英文），按域放 `prompts/tau/<domain>/` |
| 4 | **guard 语义错位**：τ 无「非业务意图」 | 默认 pass-through（§4.1），对照组验证不引入干扰 |
| 5 | **multi_tool / 并行工具调用**：τ 政策「一次一个工具调用」，ToolPlanner 只产单个 tool_call | 强制 `tool_calls` 长度=1（与应用政策一致）；意外多调用由适配器截断 |
| 6 | **工具结果过长**：`search_*` 返回大 JSON | 观测入 ctx 前裁到 `content_max_len`；ToolPlanner prompt 给摘要而非原文 |
| 7 | **ACTION reward_basis**（banking_knowledge 约 9 个 task 用） | 推荐路径=官方 tool_call（保留轨迹）；ACTION 判定需要 tool_call 名称完全匹配，ToolPlanner 输出名与 τ 工具名一致即可 |
| 8 | **多线程并发 task** | 本期串行；并发需按 worker 隔离 kare 实例（future work） |
| 9 | **`TalkerResult.tool_calls` 是框架协议改** | 只加字段不改行为，additive；需在 CLAUDE.md 记一笔「框架无业务设计」边界透传 |

---

## 11. 参考文件索引

- τ²-Bench：`../tau2-bench/src/tau2/agent/README.md`（Agent Developer Guide）、
  `docs/evaluation.md`（reward_basis 语义）、`docs/running_simulations.md`（runner 三层）、
  `src/tau2/agent/base_agent.py`、`src/tau2/orchestrator/orchestrator.py`、
  `src/tau2/knowledge/README.md`（banking_knowledge 检索配置）、`examples/agents/*`。
- KARE（本目录）：`docs/kare_架构全景.md`、`docs/reasoner_架构与现状.md`、
  `docs/talker_整体逻辑.md`、`docs/pending_设计分析.md`、`docs/probe_111_gtr_0904_分析报告.md`、
  `kare/core/protocols.py`、`kare/core/agent.py`、`kare/core/agent_env.py`、
  `examples/tsb_conv/{app,guard,talker,talker_components,reasoner,facts}.py`。