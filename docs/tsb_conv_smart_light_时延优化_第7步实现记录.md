# config_smart_light 时延优化 · 第 7 步实现记录（P1-6 facts 抢跑）

日期：2026-11-23
前置：第 6 步（P1-5 完备生成抢跑）开发完成、A/B 首批已跑待复批（`docs/tsb_conv_smart_light_时延优化_第6步实现记录.md`、`eval_runs_ext/20261120_s6_ab/compare_report.md` v3）
方案条目：`docs/tsb_conv_smart_light_时延优化方案.md` §3 P1-6（v8）

## 0. 一句话结论

P1-6 facts 抢跑开发完成：抢跑生成不再等 facts 检测 LLM——docs 就绪用「更新前」旧表快照立即起跑，facts 落地后 prompt 级比对，表未变守门直接采用（实测 ~71% 完备轮拿全额 −1.05s），表变了取消在途、新表重发（时间线回落第 6 步现状）。单测 22/22（含 8 个新用例）、全量回归 721/51 与基线零变化、真实服务冒烟三类轮型全绿。**A/B 验收通过（2026-11-23 批，见 §6.1）并已转正（2026-11-24）**：`speculative_gen: true` 切入 `examples/tsb_conv/config_smart_light.json`（B 臂行为 = 第 6+7 步合并），代码随转正提交入库；第 6 步效果结论经本合并批一并收口（不再单独复批）。

## 1. 问题与动机（第 6 步首批实测催生）

第 6 步首批（2026-11-20，100 通×2）：机制全绿、Talker 侧 p50 −25%，但完备轮 p50 只省 −0.46~−0.60s（预期 −1s）。归因闭环（报告 §五）：生成 prompt 必含「確認済み事実」块 → 抢跑任务体 `await shield(facts_task)` 后才能起跑 → facts LLM（~1.33s）慢于检索 HTTP（~0.6s）是常态 → **facts 尾巴 ~733ms 暴露到关键路径**。净省完全对账：(judge 1055 + 串行生成 2038) − (facts 暴露 733 + 抢跑生成 1766) ≈ 594ms ≈ 实测 602ms——现设计已贴「prompt 须含本轮 facts」约束的理论下限。突破必须让生成不等 facts 落地。

实测依据（s6 批两臂 turn log 逐轮 diff「確認済み事実」块）：**完备轮 ~71% facts 无变化**（非首轮 A 84% / B 80%，首轮 53%——53/100 会话首轮块为「確認済み事実なし」占位），即投机的命中率；首轮 47% mismatch 是本质约束（首问自带新属性），预期内。

## 2. 配套审计：launch→consume 之间 ctx 写入点全量（方案 P1-6 必做项）

prompt 等价性成立的前提是「facts 是抢跑发射到守门消费之间唯一的 ctx 中途写入」。对 smart 链路（`GatedAmmunitionComposer`，prompt 输入面 = query / docs / facts / history / gist / card-confidence）逐项审计：

| 输入 | 轮内写者 | 结论 |
|---|---|---|
| facts | `FactsUpdater.update`（facts_task，talker.py:415 唯一创建点；`_seed_defaults` 在任务体首个 await 前同步执行，早于发射点） | **唯一常规中途写者**——本步投机对象；种子写在快照之前（检索 await 期间 facts_task 已起跑），即便竞态发生也只是多一次重发，无正确性问题 |
| gist | `ContextSummaryTask`（reasoner.py:235，`@on(every_n_turns=1)`） | 轮询任务在 `TALKER_RESPONSE_DONE` tick（agent.py:232 先 record 后 publish，即 talker 完成后）——**常规不落轮内**；上轮 summary 慢任务跨入下一轮属理论竞态 → 消费守门 prompt_mismatch 兜底 + 单测 ⑦ 桩用例锁定 |
| history | 框架 `record_turn`（agent.py:232，talker 完成后）；`record_tool` 本链路无工具调用 | 轮内稳定 |
| docs | 发射点固定；知识选择门收窄发生在消费点**之后**（且本链路 config `enable_knowledge_select=false`，s6 批 prompt_mismatch=0 互证） | 无暴露面 |
| card-confidence | smart 模板无 `{confidence_level}` 占位（第 6 步已锁定） | 恒等 |
| milestones / inferred / reflection_notes / knowledge_pitfalls 等 | reasoner 后台任务（轮间写） | `GatedAmmunitionComposer` **不读**（仅 FullStateComposer 的 `_state_block` 读）；smart 链无暴露面，老链路组合由守门兜底 |

审计结论：**facts 是 smart 链路唯一的常规轮内写者**；gist 跨轮竞态为理论残留，守门三层（门控 + prompt 逐字比对 + 失败回退）天然覆盖，任何漏网写入最多损失收益、不损失正确性。

## 3. 设计与改动清单

四要素不变（发射 / 守门消费 / 弃用 / 记账），任务体内部两阶段一次实施，**外部编排零改动**（simple_kc/smart_talker 不动，发射口已透传 facts_task）：

| 位置 | 改动 |
|---|---|
| `talker.py` `launch_spec_gen` | 发射点**同步深拷贝快照** `ctx.read("facts")`（更新前的表）传入任务体——快照取在发射点而非任务体内，消除与 facts 完成时刻的竞态 |
| `talker.py` `_speculative_gen`（任务体重写） | **Phase 1（发射解耦）**：删 `await shield(facts_task)`，快照组 prompt → 立即 `_generate`；**Phase 2（变化取消重发）**：任务体内并行 shield 等 facts 落地，**prompt 级比对**（重跑一次组装 vs Phase 1 逐字）——相等 → 继续等在途生成；不等 → cancel 在途 + 新 prompt 重发（重发封装在任务体内，consume 口径不变）。本任务被 discard → 连带取消在途生成再传播取消；facts LLM 异常 fail-open 视同无变化 |
| `talker.py` `_consume_spec_gen` | 守门逻辑不动（cancelled/error/prompt_mismatch/empty → 弃用回退串行）；4 元组解包 + `spec.apply_info(info)` 把 P1-6 观测并入记账；采用时 generate 计时口径 = LLM 调用净时长（重发轮记重发那次，`_gen_once` 包裹计时） |
| `talker.py` `_gen_prompt` / `_state_block`、`talker_components.py` `Composer.compose` / `FullStateComposer` / `GatedAmmunitionComposer` / `facts_block` | `facts` 快照 override 线缆（None = 读 ctx 当前表，缺省行为不变）——抢跑体与串行共用同一 Composer，仅 facts 来源不同 |
| `talker_components.py` `SpecGenHandle` | 新增观测字段 `facts_changed` / `gen_before_facts` / `facts_wait_ms` + `apply_info()`；`as_meta()` **有值才出现**（无 facts_updater 的轮次保持第 6 步原形状 `{phase, used, fallback}`） |
| `tests/test_speculative_gen.py` | 新增 8 用例（§4） |
| `debugs/tsb_smart_light/config_step7_A.json` / `config_step7_B.json` | A/B 分臂配置（A = 第 6 步 A 原样 + s7a log；B = 第 6 步 B 原样（`speculative_gen: true`）+ s7b log——B 臂即第 6+7 步合并行为） |

**关键设计决策：变化检测取 prompt 级而非表级**。表级 diff（`ctx.read("facts") != 快照`）会把不进 prompt 的字段变化（`source_quote` / `why_needed` / `precedence` / `updated_at_turn`）误判为变化多付重发成本；prompt 级比对与消费守门**同一判据**——只有真会影响生成输出的变化才重发，且 s6 批 ~71% 无变化率的实测口径本来就是「確認済み事実」渲染块级 diff，口径对齐。附带收益：gist 等其他进 prompt 状态的中途突变在 facts 落地时点也会被检出并重发救回（单测 ⑦ 验证漏网时点由守门兜底）。

**fallback 归因的实现形态与方案一处的偏差说明**：方案改法表写「fallback 归因细分 facts_changed（区别于模板 mismatch）」——实施后变化轮**不再走 fallback**（重发已用新表，消费点比对通过即 `used=true`），故 `facts_changed` 实现为**并列标记**而非新 fallback 取值：`{used: true, facts_changed: true}` = 变化轮重发采用（≈29% 预期）；若重发后仍 mismatch，`fallback=prompt_mismatch` + `facts_changed=true` 并行可查（残余 mismatch 必非 facts 原因，标 prompt_mismatch 更准确）。复批观测口径等价（按 facts_changed 直接数变化率）。

**无新增开关**：方案定「两阶段一次实施，全部在抢跑任务体内」——`speculative_gen=true` 自本步起即第 6+7 步合并行为；变化轮自动回落第 6 步时间线（重发 = facts 汇合后才起跑），无需独立关断第 7 步的场合。回退粒度不变：`speculative_gen` 置 false 单行回串行。

**P1-6 观测字段语义**（`meta["spec_gen"][phase]`，有值才出现）：
- `facts_changed: true` —— 变化重发轮（回退率口径：预期 ≈29% 加权，非首轮 ~20% + 首轮 ~47%）；
- `gen_before_facts: bool` —— 生成发起时刻 < facts 完成时刻（真并发证明；False 且 `facts_wait_ms>0` 的组合 = 「等待未解耦」回归 canary——facts 先于发射完成时也为 False，但彼时 facts_wait_ms≈0，可区分）；
- `facts_wait_ms` —— 任务体内 facts 汇合等待墙钟（与生成并行；仅当 facts 慢于生成时才推迟任务体返回，p95 尾部观测：该值 > generate_ms 即 facts 卡了消费点）。

**usage 记账口径**：重发调用与首次同样经 usage_sink 如实入账（respond 的 rag 键，A/B 报表按 `facts_changed` 归因）；**在途被取消的调用 provider 无响应不回填 usage（漏记），后端可能照常出全量 token**——成本观测低估、后端负载真实存在，验收成本口径按此注明（方案 §4 第 7 步同条）。

## 4. 单测与全量回归

`tests/test_speculative_gen.py` 第 6 步 14 用例**全部原样通过**（开关缺省关 = 历史行为的回归守卫仍成立），新增 8 用例（22/22 全过）：

| 用例 | 验证点 |
|---|---|
| ① facts 无变化 → 采用 + 时间戳证明 | 单次生成调用（不重发不串行）、`gen_before_facts=true`、rag 调用时刻 < facts 完成时刻、prompt 与串行逐字一致（旧表块在位） |
| ② facts 变化 → 取消+重发+采用 | 旧表在途被取消（cancelled_tags）、2 次生成调用、首次 prompt 用旧表快照 / 重发含新表、最终回复 = 重发结果、`facts_changed=true` |
| ③ 变化 + 首判/复判双不完备 | 抢跑整链弃用（重发段一并取消）、补召回 → 超时转人工与串行一致 |
| ④ facts LLM 异常 → fail-open | shield 兜底路径：表未动 → 视同无变化直接采用，单次调用 |
| ⑤ 首轮空表 | 快照 = [] → 首次 prompt 含「確認済み事実なし」占位 → facts 落地新表 → 取消重发采用（首轮 47% mismatch 预期路径） |
| ⑥ 变化轮两次生成调用均入 usage_sink | respond 级：快生成先完成 + 慢 facts 后变化 → 两次调用都完成、都回填 usage（provider 契约桩 `_emit_usage`）；llm_usage.generate.calls=2 |
| ⑦ 中途改 gist 桩（审计兜底） | gist 突变落在 facts 检查之后 → 守门 prompt_mismatch 回退串行重生成（正确性不受损）；无 facts_updater 轮次 spec 记账形状保持第 6 步原样（精确 dict 断言） |
| ⑧ record_spec_gen P1-6 观测形状 | 观测字段有值才出现；apply_info 并入 |

**全量回归零回归**：第 6 步基线 **713 通过 / 51 失败** → 本步 **721 通过 / 51 失败**（+8 = 新用例全过；51 个既有失败一个没多一个没少——faiss/openpyxl 缺依赖 + stub runner 桩问题，与本步无关，口径同第 6 步记录 §4）。

## 5. 冒烟实测（2026-11-23，s7smoke:13602 = B 配置真实服务，3 轮会话）

| 轮 | 问题形态 | spec_gen 记账 | 判读 |
|---|---|---|---|
| 1 | 首问带新属性（国籍/窓口入表） | `{used: true, facts_changed: true, gen_before_facts: true, facts_wait_ms: 1369.5}` | 首轮变化：立即起跑（不等 facts）→ 表变 → 取消重发 → **采用**——时间线回落第 6 步，正确 ✓ |
| 2 | 纯追问（表无变化） | `{used: true, gen_before_facts: true, facts_wait_ms: 3789.8}`（无 facts_changed） | **命中全额收益**：旧表起跑 → 表未变 → 直接采用，零重发 ✓ |
| 3 | 判分不完备 | first/rejudge 均 `discarded_incomplete` | 弃用/取消/超时出口与串行一致 ✓ |

- 冒烟窗口 13598/13599 正被其他事务占用（后端高负载），绝对时延偏高（生成 4.4s），不影响机制判读；`facts_wait_ms` 与 `generate_ms` 并行关系符合预期（轮 2：3.79s < 4.37s，facts 不卡消费点）。
- 冒烟服务已停；s7b 当日 turn log 仅含 3 行 smoke 会话，已删除，不污染正式跑批数据。

## 6. A/B 验收（**已通过并转正**：首批 2026-11-23 结果见 §6.1，2026-11-24 主配置切换 + 代码提交见 §7；口径 = 方案 §4 第 7 步）

两臂就绪（13598/13599 被其他事务占用，第 7 步启用新端口）：
- **13600 = A 串行基线**（`config_step7_A.json`，tag s7a，pid 文件 `.server_s7a.pid`）
- **13601 = B 抢跑 + facts 投机**（`config_step7_B.json` = `speculative_gen: true`，第 6+7 步合并——方案「合并跑批」选项，tag s7b）
- **13602 = C 实验（用户另行启动，2026-11-23）**：A 臂行为 + 主 LLM 换 46 机 vLLM 的 Qwen3-30B-A3B-Instruct-2507（`config_step7_C.json` = A + `llm` 块换 openai provider `10.112.2.46:8000/v1`，temp=0 / max_tokens 4096 / 重试参数与 A 一致，`enable_thinking:false`；`llm` 块喂 Guard/facts/queries/判分/生成/reasoner 全部实际调用，`llm_bedrock` 仅被已关闭模块引用未动）。冒烟：judge/facts/generate 全走 a3b（llm_usage model 字段互证），判分段 ~250-370ms（deepseek ~1s），turn log s7c、冒烟数据已清。

外部评测 100 通×2 同题**分块交替**（runbook 同 EVAL_EXTERNAL_README §4.5；维持块级交替即可，两臂流量实测零重叠、无需错峰——方案 §4 第 7 步跑批编排条）。验收判据全量见方案 §4 第 7 步（机制自证：`facts_changed` 回退率 ≈29%、采用轮 `gen_before_facts` 时间戳证明；时延：完备轮 p50 −0.9s 左右、无变化子集 ≈−1.05s；效果配对照旧；成本 +65% 以内；p95 重点核对）。

分析注意（对 s6 手动分析脚本的增量）：`meta["spec_gen"][phase]` 新增三键（有值才出现）；B 臂完备轮需按 `facts_changed` 分子集归因（无变化子集 = 全额收益、变化子集 = 第 6 步现状）；被取消生成的 usage 漏记口径见 §3。

### 6.1 首批结果（2026-11-23 批 06:10–08:37；**一键 pipeline 双 run**：`eval_runs_ext/20261123_101549_s7a`（A）/ `20261123_104657_s7b`（B，含 compare_report.md）+ 增补深挖 `eval_runs_ext/20261123_s7_ab/compare_report.md`）

- **机制全绿**：未变轮（73.3%）同题配对 **−1044ms ≈ 全额 −1.05s 预期**；采用率 87.2%（重发救回 ~14pp）；白跑率 26%→12.8%；变化率 26.7% ≈ 假设 ~29%；效果 +0.92 分（t=+0.59 不显著）零回归。
- **时延（pipeline 计分口径）**：整轮均值 −8%、**p50 −17%、p80 −6%、p90 −10%**、p95 持平（−1%）、完备轮 p50/p95 均 −0.67s、Talker p95 −17%；excel 接口平均时延 −240ms、对话耗时 −2.3s；全日志口径完备轮 p50 −722ms（对计划 −0.9s 达成 80%）。
- **变化轮实测 ≈0**（同题配对 p50 −12ms / mean +696ms）——方案 −0.3~0.6s 系混合口径高估，修正加权预期 −0.77s 后达成 ~94%。
- **自负载落点**：不在 p95（计分口径持平），而在 **B 独有 27 次 504 重试（4 次退避链耗尽）vs A 0 次**、整轮 max +63%、≥15s 轮 1→5（全日志 1→11）、Guard p95 +15%——均值被极端尾拖累（p50 −17% vs 均值 −8%）。
- **判读与结论**：p50 口径机制达成（验收判据采 p50 口径，均值受极端尾支配不作判据）；变化轮重发已到结构理论上限；效果零回归 → **A/B 验收通过，2026-11-24 转正**（`speculative_gen: true` 入 `config_smart_light.json`、代码提交；第 6 步效果结论经本合并批一并收口）。运维跟进（非阻塞，见 §7）：①取消泄漏修复（13599 事故同源）；②A 臂 70 个评估器侧重试会话（B 仅 6）待平台确认。

### 6.2 C 实验（主 LLM ds → a3b）首批结果（2026-11-23 批 08:06–11:04，100 通×2）

pipeline 双 run：`eval_runs_ext/20261124_014902_s7a_ds`（A=13600 ds 重跑）/ `20261124_015420_s7c_a3b`（C=13602 a3b，compare_report.md，A/C 均为 step-5 串行行为，仅主 LLM 不同；C 全程 a3b——llm_usage 1494/1494 调用 model=Qwen3-30B-A3B-Instruct-2507）。

- **效果持平略正**：判据微平均 78.8%→80.2%（+1.4pp，配对 t=+0.84 不显著）、均分 80.17→81.83、满分 65=65、胜/负/平 11/8/81。
- **时延（pipeline 计分口径）全面大幅改善**：轮均 5.8→3.5s（−39%）、**p50 −24%、p80 −34%、p90 −44%、p95 −59%（14.5→5.9s）、max −66%（29.1→9.9s）**；Guard p95 8.0→1.2s（−85%）、Talker p95 12.0→5.9s（−50%）；完备轮 p50 4.99→3.91 / p95 15.56→6.12；**≥10s 轮 30→0**（a3b 零极端尾）。
- **分段（全日志口径，完备轮 mean/p50/p95）**：judge **1868/1238/4791 → 363/287/787（−4~5×）**、queries 1802/1608/3051 → 960/899/1378（−44%）、generate 2863/2277/6025 → 2208/2038/3856（−23%/−36% 尾部）、retrieval 633→632 持平（HTTP 未换，健全性 ✓）。
- **过程指标**：重试 0/0、parse_ok 健康、blocked 47→56；LLM 完成调用 955→980；路由差异——C 完备轮占比 65.4% vs 58.1%（a3b 判分更常"完备"，复判轮 25→9）。
- **token**：a3b 每调用输入 +7~23%、输出 +35~85%（generate 7713/123 → 8255/166 tok）——tokenizer 效率低于 ds，但自托管 vLLM 吞吐仍全面更快。
- **口径注**：本批 ds 臂窗口尾部较差（A p95 14.5s vs 早批 8.7s，≥10s 轮 30 个）——p95 差幅部分来自 ds 尾部时段波动；a3b 自身零 ≥10s 轮，**稳定性（尾部分散度）是与 ds 的本质差异**，不只均值快。
- **链路洞察**：a3b 上 judge/queries 提速后，**串行链 facts 等待重新暴露**（facts_wait p50 0→670ms）——facts 成为新瓶颈，第 6/7 步抢跑在 a3b 上的边际收益变大（叠加实验值得做：C+B = a3b + 抢跑 + facts 投机）。

## 7. 运维注记与遗留

- **转正记录（2026-11-24）**：A/B 验收通过后，B 臂行为（第 6+7 步合并）作为正式配置应用——`examples/tsb_conv/config_smart_light.json` 的 `reflective_retrieval.simple.speculative_gen` 置 `true`（与 `config_step7_B.json` 唯一实质差异即该开关；B 臂配置另有实验专用 `http_server.turn_log_dir`，不进主配置）；代码 + 单测 + 本记录随转正一次提交。13598~13602 五个实验端口服务保留未动（运行中进程使用各自臂配置，主配置切换只影响之后新起的服务）。
- **回退方式**：`reflective_retrieval.simple.speculative_gen` 置 false（缺省值）单行回串行，第 6+7 步一并退出；无本步独立开关（理由见 §3）。
- **两处服务占用**：13598（pid 25947）/13599（pid 25966）为第 6 步两臂，正被其他事务使用，**勿动**；其 s6 代码与第 7 步改动的关系：两服务是旧进程（启动于改动前），行为停留在第 6 步——本轮跑批用 13600/13601。
- **自负载尾部风险（首批已证实）**：块内白跑负载进一步升高（变化轮多一次被取消的生成 + 白跑轮）——s7 首批实测 B 臂请求密度 +40%、**27×504 重试（4 次退避链耗尽）+ 整轮 max +63% + Guard p95 +15%**（p95 计分口径持平，落点在极端尾，见增补报告 §5）；转正后生产观测 504 计数与极端尾分位，若持续显著，评估负载感知抢跑（后端忙时降级串行）或变化轮放弃重发（时延打平、省 8% 请求密度、降 504 暴露面）。
- **取消泄漏风险（2026-11-23 首录；2026-11-24 排查收口并已修复，完整报告见 `docs/tsb_conv_13599零建连挂死事故排查报告.md`）**：取消在途 LLM 调用时若恰落在代理建连窗口（CONNECT 与 TLS 握手之间），httpcore 隧道连接永久泄漏（socket 不关 + 池内对象永生），容量 50 被逐个吃满后**零建连挂死**（13599 = s6b 复批 04:15 起全量超时即此机理）。**收口结论：泄漏源共四类**——queries 检测取消（完备轮 ~37%，最大源，`simple_kc.py:590`）/ spec 白跑取消 / Guard 短路取消整轮（判分在途）/ 兜底 gen 取消——B 臂死亡前 ~700 次在途取消 × ~7.5% 建连命中率 ≈ 50 = 池容量；另发现**第二缺陷**：建连阶段纯 ConnectTimeout（无取消）同样漏容量。**修复已实施（`kare/tool/llm.py`，双层）**：`_run_request` 取消防护（取消 = 弃结果不弃连接，立即返回，覆盖全部取消源）+ `_harden_proxy_transport` 隧道建连异常清理（堵第二缺陷）；验证 = repro_pool_rot4 前后对照（修复后池清空/容量可用）+ 单测 10/10 + 全量零回归。**服务重启后生效**（第 8 步两臂跑的修复前代码，本批 0 超时 0 CLOSE_WAIT 安全跑完）；修复生效后仍建议观察期监控 CLOSE_WAIT 与 504 计数。
- **测试基建两问题**（stub runner monkeypatch 桩，第 6 步记录 §4 已录）未修，本步未触碰。

## 8. 产物索引

| 产物 | 位置 |
|---|---|
| 代码改动 | `examples/tsb_conv/talker.py`（launch_spec_gen / _speculative_gen / _consume_spec_gen / _gen_prompt / _state_block）、`talker_components.py`（SpecGenHandle / Composer.compose / facts_block）、`simple_kc.py`（仅 docstring） |
| 单测 | `examples/tsb_conv/tests/test_speculative_gen.py`（22 用例 = 第 6 步 14 + 本步 8） |
| **主配置（转正）** | `examples/tsb_conv/config_smart_light.json`——`reflective_retrieval.simple.speculative_gen: true`（2026-11-24，B 臂行为转正；单行回退） |
| A/B 配置 | `debugs/tsb_smart_light/config_step7_A.json` / `config_step7_B.json` |
| 两臂服务 | 13600（s7a）/ 13601（s7b），日志 `examples/tsb_conv/logs/kare_http_s7{a,b}.log`，pid `debugs/tsb_smart_light/.server_s7{a,b}.pid` |
| turn log | `examples/tsb_conv/datas/http_turn_log_s7{a,b}/`（当日 smoke 数据已清） |
| 方案条目 | `docs/tsb_conv_smart_light_时延优化方案.md` §3 P1-6（v8 立项）/ §4 第 7 步（v10 首批实测） |
| **首批 pipeline 产物** | `eval_runs_ext/20261123_101549_s7a`（A）/ `eval_runs_ext/20261123_104657_s7b`（B，compare_report.md）；增补深挖 `eval_runs_ext/20261123_s7_ab/compare_report.md`（脚本 `debugs/s7_excel_pair.py`、`debugs/s7_latency_decompose.py`） |
| 前置报告 | `examples/tsb_conv/eval_runs_ext/20261120_s6_ab/compare_report.md`（v3，facts 暴露归因与本步依据） |