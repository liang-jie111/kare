# config_smart_light 时延优化 · 第 6 步实现记录（完备生成抢跑）

> **日期**：2026-11-20
> **范围**：主生成与首判/复判**并行**发起（完备生成抢跑，speculative generation）——docs 就绪即抢跑主生成，判分卡出来后**守门消费**（完备且 prompt 逐字相等才采用）；新增开关 `reflective_retrieval.simple.speculative_gen`（缺省 false = 历史串行行为）
> **前置**：第 5 步（关闭生成后在线质检）验收通过（commit `4d86e83`，主配置已切换）；第 3 步 slim 模板、第 2 步补召回闸门均在用
> **状态**：架构盘点 + 等价性分析 + 开发 + 单测（14/14）+ 全量回归（**零回归**）+ 冒烟 + A/B 臂部署完成；A/B 首批已跑（2026-11-20）。**✅ 已收口转正（2026-11-24）**：效果结论经第 7 步合并批（B 臂 = 第 6+7 步行为）一并收口——首批 Δ−3.2pp（t=−1.30）与合并批 +0.92 分（t=+0.59）均不显著、方向相消 → 不再单独复批；`speculative_gen: true` 已入主配置、代码随第 7 步提交入库（详见第 7 步实现记录 §6/§7 与方案 v11）
> **动机**：第 5 步后完备轮关键路径剩 `主检索 → 首判(judge_ms p50 ~1.06s) → 主生成` 两段串行 LLM。首判对生成只是**门控**（完备才放行）而非**数据流**依赖（生成输入 = 检索知识 + 历史 + facts + 问题，不含判分卡）→ 抢跑可把首判墙钟完全遮蔽，完备轮省整段 ~1s；复判旁同理（救回轮是长尾轮，正处 p95 区间）。

---

## 1. 架构盘点：链路可并行点全量 review（2026-11-20）

逐段核对 `agent.py` / `talker.py` / `simple_kc.py` / `smart_talker.py`：

| 环节 | 盘点时现状 | 结论 |
|---|---|---|
| Guard ∥ Talker | `agent.py` 并行启动，判坏取消 Talker 短路 | 已并行（不动） |
| facts / queries 检测 / 主检索 | `respond` 入口同时发起 | 已并行（不动） |
| **首判 → 主生成** | **串行**：`_judge_card` await 完才进 `_respond_complete` 组 prompt 生成 | **本次并行（发射点 1）** |
| **复判 → 主生成** | **串行**：复判完备才回骨架生成路径 | **本次并行（发射点 2）** |
| 复判 ∥ 兜底生成 | `simple_kc` 内 `create_task` 竞速（`wait_time` 封顶） | 已并行（不动） |
| 双质检 | 第 5 步已下线 | — |
| 补召回解除闸门（抢跑带动？） | queries 补召回 HTTP 等首判「不完备」才出发（第 2 步机制） | **明确不做**：提前放行会退回「完备轮白打 KG」（第 2 步已消，19.4%→0），零收益纯回退 |

## 2. 等价性分析（判分对生成是门控，不是数据流）

**生成输入逐项排查**（`_gen_prompt(ctx, query, docs, card)`）：

| 依据 | 位置 | 结论 |
|---|---|---|
| card 进 Composer 的唯一消费点 | `GatedAmmunitionComposer` | 只用于 `{confidence_level}` 分档占位 |
| 生产生成模板 | `prompts/talker/rag_gen_smart_slim.md` | **无** `{confidence_level}` 占位符 |
| `AnswerabilityCard.confidence` | `quality.py` | 缺省 0.0，与 card=None 组装路径**同值** |
| → 抢跑（card=None 组装）与串行 prompt | 冒烟实测 | **逐字相等**（两臂同题 md5 一致，§5） |
| 消费守门兜底 | `talker._consume_spec_gen` | `sprompt != prompt` → `prompt_mismatch` 弃用回退串行——**等价性不依赖模板内容**（将来模板加占位/选择门收窄注入，只会损失收益，不会损失正确性） |

**副作用时序**（白跑轮不污染任何状态）：抢跑任务体（`_speculative_gen`）只做「facts 汇合 → card=None 组 prompt → `_generate`」，**零 meta 写、零副作用**——缓存写（`_write_injected_docs` / `_spawn_reuse_cache_put`）、inject 观测、prompt 记账全部留在判分确认之后的 `_respond_complete`，时序与串行一致。

**facts 汇合**：抢跑体内 `await asyncio.shield(facts_task)`——与串行 `_await_facts` 是**同一个 task 同一份结果**，仅提前发生；shield 保证本任务被 discard 时不连带取消 facts（cancel 透明传播）。facts 失败 fail-open（吞异常继续），同串行口径。

**成本归账**：抢跑 task 在 `respond` 的 usage_sink contextvar 作用域内创建（contextvar 按**创建时刻**继承）→ 白跑的生成调用**如实计入**本轮 rag 用量，A/B 报表可按 `meta["spec_gen"]` 逐轮归因，不会漏记。

**最坏情况 = 白跑一次生成**（多花 token），不改任何行为正确性：不完备 → 就地取消 + 弃用，走原补召回/复判/兜底路径，与串行分毫一致。

## 3. 设计与改动清单

四要素：**发射**（docs 就绪、判分 LLM 发出前）/ **守门消费**（判分完备 + prompt 逐字相等 + 非空）/ **弃用**（不完备就地取消，异常路径同样取消）/ **记账**（`meta["spec_gen"][phase]`，`phase ∈ {first, rejudge}`）。

| 文件 | 改动 |
|---|---|
| `examples/tsb_conv/talker_components.py` | 新增 `SpecGenHandle`（task/phase/used/fallback，`as_meta()`）+ `record_spec_gen()`（`meta["spec_gen"][phase]` 记账，一轮 first/rejudge 各至多一条） |
| `examples/tsb_conv/talker.py` | 新增 `launch_spec_gen`（:913，create_task 发射）/ `_speculative_gen`（:928，任务体：shield facts → card=None 组 prompt → 生成，返回 `(prompt, answer, gen_ms)`）/ `_consume_spec_gen`（:953，守门：cancelled/error/prompt_mismatch/empty → 弃用回 None，调用方串行重生成；采用时 `timing_add(generate)` 与串行同口径仅 LLM 段）；`_respond_complete` 加 `spec_gen` 参数（:994，组完串行 prompt 后先消费抢跑，:1040-1048）；`_respond_normal` 从 `SimpleOutcome` 取 `spec_gen` 透传（:475/:487/:538） |
| `examples/tsb_conv/simple_kc.py` | `SimpleOutcome` 加 `spec_gen` 字段（:312）；`SimpleReflectiveRetrieval` 加 `speculative_gen` 开关（:349，缺省 false）+ `_launch_spec` 发射辅助（:386，开关关/骨架无入口 → None）；首判旁发射（:557）、复判旁发射（:628）；不完备就地 `_discard_spec(..., "discarded_incomplete")`（:598/:651）、判分异常路径取消（:565/:634）；模块级 `_discard_spec`（:79，cancel + 记账） |
| `examples/tsb_conv/smart_talker.py` | 工厂接线 `reflective_retrieval.simple.speculative_gen`（:346，缺省 false，其他链路零影响） |
| `examples/tsb_conv/tests/test_speculative_gen.py` | 新增 14 用例（§4） |
| `examples/tsb_conv/tests/test_knowledge_selector.py` | `_cap` 桩签名加 `spec_gen=None`（:1366-1367，既有桩适配非行为改动） |
| `debugs/tsb_smart_light/config_step6_A.json` / `config_step6_B.json` | A/B 分臂配置（B = A + `speculative_gen: true` + turn_log_dir s6b；A = 生产原样 + turn_log_dir s6a） |

数据流：`SimpleReflectiveRetrieval.run` 发射 → 句柄挂 `SimpleOutcome.spec_gen` → 骨架 `_respond_normal` 透传 → 判分完备分支 `_respond_complete` 组串行 prompt → `_consume_spec_gen` 逐字比对守门。判分不完备/异常：句柄**不进** outcome，SimpleReflectiveRetrieval 内就地取消记账。

## 4. 单测与全量回归

**14 用例全过**（`tests/test_speculative_gen.py`，覆盖矩阵）：

| 用例 | 验证点 |
|---|---|
| 工厂开关缺省关 / 显式开 | `_speculative_gen` 标志随 config |
| 生产模板下抢跑 prompt = 串行 prompt（逐字） | 等价性核心断言 |
| 模板读 card 时能检出 mismatch | 守门兜底有效（换模板不失效） |
| 完备轮采用·单次生成调用 | 抢跑被采用不得串行重生成 |
| 抢跑与首判真实并行（时间戳证明） | `rag 调用发起时刻 < judge 完成时刻` |
| 首判不完备弃用 + 复判救回采用 | `first.fallback=discarded_incomplete`、`rejudge.used=true`、垫词前缀/合并知识正确 |
| 双不完备超时 | 两段均弃用，`stop=timeout` 垫词+转人工与串行一致 |
| prompt_mismatch / empty / cancelled 回退串行 | 三类 fallback 路径 + 重生成次数 |
| 开关关闭行为 = 历史 | 无 `spec_gen` 键、单次调用 |
| 开/关输出逐字一致（同 LLM 桩） | message/route/prompt 全等 |
| `record_spec_gen` meta 形状 | `{"phase","used","fallback"}` |

**全量回归零回归**：HEAD（`4d86e83`）基线 **699 通过 / 51 失败** → 改后 **713 通过 / 51 失败**（+14 = 新用例全过；51 个既有失败一个没多一个没少：faiss/openpyxl 缺依赖 23 个 + stub runner 桩问题 28 个，均与本步无关）。

**过程中发现的两处测试基建问题（`tests/_no_pytest_runner.py`，未修）**：
1. `_MonkeyPatch.setattr` 不支持 pytest 两参字符串形式——`setattr("kare.tool.create_llm", fn)` 会把 fn 绑到 `name` 参数、value=None，把属性设成 **None**；
2. 异步测试函数的 `mp.undo()` 在协程对象返回时立即执行（早于 `asyncio.run`），异步测试内的 patch **永不回滚** → `test_semantic_cache_smart` 的异步用例把 `kare.tool.create_llm` 泄漏成 None，污染同进程后续文件（本测试文件全量跑时工厂用例因此挂）。

应对：新测试用 `_pin_create_llm(monkeypatch)` 辅助——对象形式 setattr，从**未被 patch 的** `kare.tool.llm` 子模块取真实实现钉回。基建本身属共享基础设施，修复会改变既有失败基线，记录在案不在本步动。

## 5. 冒烟实测（2026-11-20，s6ref:13602 = A 串行 / s6smoke:13601 = B 抢跑，真实服务对打）

- **等价性最硬证据**：同题对比，A 臂串行 prompt 与 B 臂抢跑 prompt **md5 逐字节一致**（`b3afcd221f018888193e7bedc6e0522a`）；
- **完备轮**：`spec_gen.first.used=true` 全采用、单次生成调用，整轮时延 **3.3~4.2s → 2.7~3.1s**（省值 ≈ 首判段，与 judge_ms p50 ~1.06s 吻合）；
- **不完备轮**（取历史跑批数据中的真实不完备问题）：first/rejudge 两段抢跑正确弃用（`discarded_incomplete`）、在途任务取消，超时走垫词+转人工，**行为与串行一致**；
- 同题两次回答措辞有差（LLM 非确定性 + 检索波动，两臂各自重跑亦然）——属正常，结论以跑批统计为准。
- 冒烟服务已停，turn log 已归档（`http_turn_log_s6{a,b}/archived_smoke_20261120/`），不污染正式跑批数据。

## 6. A/B 验收口径（待跑；runbook 同 EVAL_EXTERNAL_README §4.5）

两臂已就绪：**13598 = A 基线串行**（pid 25947，`config_step6_A.json`）/ **13599 = B 抢跑**（pid 25966，`config_step6_B.json`），健康检查通过、session_count=0 数据干净（旧 s5 臂已 kill）。外部评测 100 通×2 同题分块交替；分析 pipeline：A 臂 `--synth-only`，B 臂全量 `--compare <A run dir>`。

| 维度 | 判据 |
|---|---|
| 效果持平 | 判据准确率配对 t 检验不显著；方向为负需复批确认（对齐第 3/5 步两批惯例）；均分/胜负平/满分率/badcase 率同口径对照 |
| 时延 | 完备轮省首判段：整轮/Talker p50 **−~1s**；p95 方向看复判旁抢跑对救回长尾轮的遮蔽 |
| 机制自证 | B 臂 `spec_gen` 记账健全：first 采用率 ≈ 首判完备率（11-19 批口径 ~83% 轮）、rejudge 采用 ≈ 救回轮、`discarded_incomplete` 分布与完备率互证；`prompt_mismatch`/`empty`/`error`/`cancelled` ≈ 0 |
| 成本核对 | 生成调用 +~26%（首判旁白跑 ~17% + 复判旁 ~9%，11-19 批完备率口径）——白跑成本符合预期即接受，显著超出则查因 |
| 过程 | 无超时轮；parse_ok 不升；blocked/路由分布（complete_main : complete_reflect : simple_incomplete）两臂同形态 |

## 7. 运维注记与遗留

- **回退方式**：`reflective_retrieval.simple.speculative_gen` 置 false（缺省值）单行回退，代码无需回退；开关只在本链路 `SimpleReflectiveRetrieval` 构造读取，cdbr/老链路/其他 config 零影响。
- **验收通过后收尾**：~~切 `config_smart_light.json` → 补验收实测 → 方案升版 → 提交代码~~ **已完成（2026-11-24）**——`speculative_gen: true` 入主配置、方案升 v11、第 6+7 步代码与两份实现记录一次提交；首批验收实测与归因见 `eval_runs_ext/20261120_s6_ab/compare_report.md`（v3），效果收口依据见第 7 步合并批（第 7 步记录 §6.1）。第 3 步跨批时延差异分析等会话内分析文档未随本次提交（与第 6/7 步机制无直接归属）。
- **观测口径**：spec 采用时 `generate_ms` = 抢跑 LLM 段墙钟（与串行同口径，仅 LLM 段、不含 facts 等待）；白跑轮的 rag 调用/ token 照记入本轮用量（usage_sink 按创建时刻继承）——A/B 报表按 `meta["spec_gen"]` 归因白跑/采用。
- **验收不通过时**：按 `spec_gen` 逐轮记账归因（phase × used × fallback + prompt 比对结果），修复或回退，不带病上线。
- **过程卫生**：本步改动逐文件 `git diff` 复核后定稿（会话中一次编辑工具模糊匹配曾误删相邻类，`git checkout` 恢复重做；后续所有编辑后先 diff 验证）。

## 8. 产物索引

| 产物 | 路径 |
|---|---|
| 单元测试 | `examples/tsb_conv/tests/test_speculative_gen.py`（14 用例，含 `_pin_create_llm`） |
| 分臂配置 | `debugs/tsb_smart_light/config_step6_A.json` / `config_step6_B.json`（服务 pid：`.server_s6a.pid` / `.server_s6b.pid`，日志 `examples/tsb_conv/logs/kare_http_s6{a,b}.log`） |
| 冒烟 turn log（已归档） | `examples/tsb_conv/datas/http_turn_log_s6{a,b}/archived_smoke_20261120/` |
| 跑批 turn log（待写） | `examples/tsb_conv/datas/http_turn_log_s6a/` / `http_turn_log_s6b/`（会话 ID 关联，tau2_*） |
| A/B 对照报告（待产出） | `examples/tsb_conv/eval_runs_ext/<ts>_s6b/compare_report.md`（B 臂全量 + `--compare <A run dir>`） |
| 状态报告（会话内） | `debugs/tsb_smart_light/第6步状态报告_20261120.md` |