# 一键评测 Pipeline 使用说明（跑批评测 + 根因分析 + 总结报告）

> 入口：`python -m examples.tsb_conv.eval_pipeline`（代码：`examples/tsb_conv/eval_pipeline.py`）
>
> 一条命令完成三步：**① 多轮 probe 跑批 → ② badcase 根因分析与问题环节定位（LLM）→ ③ 总结报告（LLM）**。
> 所有产物集中在一个时间戳 run 目录，方便归档与事后审计。

---

## 1. 功能概览

| 步骤 | 做什么 | 怎么做 |
|---|---|---|
| **Step 1 跑批** | 多轮 probe 批量模拟（画像 × 首问 × max_turns 轮） | 复用 `sim_run_all_cli.run_all`（纯逻辑，不经 HTTP），结果写 xlsx/csv；同时把内存 results（含每轮 debug + eval）直传后续步骤，免二次解析文件 |
| **Step 2 根因分析 + 问题定位** | 对 `final_score < 100` 的每个 badcase：分析失分根因，定位问题出在**检索 / 决策 / 生成**哪个环节 + **具体问题模块**（13 模块口径，含 答案决策 / 补答直吐 / 语义缓存）+ **逐轮归因（turn_attributions，19 种问题模式）**，并以**双源共识**（规则信号引擎 × LLM 对抗复核）给出定位来源与综合置信度 | 每个 badcase：**规则引擎先从逐轮 debug 确定性提取模块异常信号**（每条自带 field=value 证据链）→ 连同 根因参考（`problematic_turns` / `summary`）+ 完整对话 + **外部一致性质检（`consistency_debug`）** 送 LLM；LLM 须**逐条确认/驳回机器信号（signal_review）**并独立逐轮归因 → Python 对两源模块集求交集与引用核验，得 定位来源（双源一致/仅规则/仅LLM/双源冲突/无）与 综合置信度（高/中/低，机器判定非 LLM 自评） |
| **Step 3 总结报告** | 生成 Markdown 总结报告 | Python 先按统一口径统计（final_score 与质量型维度：均分/满分率/合格率/badcase 率；事实一致性单独用「知识正确率」口径——得分=知识回复正确比例，聚合只看均分），连同 step2 逐 case 结果交 LLM 撰写；**典型 case 章节由系统纯 Python 拼装**（完整会话日中对照表——直接取 step2 落盘的整通翻译——+ 根因分析，不经 LLM，结构上零省略），主调用只写其余章节；缺章节自动翻倍重试 |

评测各环节 LLM（默认：**Step 2 分析用本地 Qwen3-30B-A3B（config `llm` 块），Step 3 报告用 deepseek v3（config `llm_bedrock` 块）**）；两者可分别指定：分析用 `--llm-key`，报告用 `--report-llm-key`（如 `--report-llm-key llm` 报告退回本地 Qwen）。报告 LLM 调用失败时自动降级：deepseek → 本地 Qwen → 纯统计版报告，不会因代理不可达丢报告。注意区分：跑批时坐席 agent 用的 LLM 是**被测系统**的模型（也来自 config `llm` 块），与本评测工具用的分析 LLM 无关。

**模型能力评估**（两次实跑 32 个 badcase 的实测）：本地 Qwen3-30B-A3B 对结构化分析完全够用——JSON 解析 32/32 成功、环节定位 32/32 成功且证据引用与真实 debug 字段一致；报告数字由 Python 计算直供，LLM 只做解读，不存在算错风险。报告默认用 deepseek（行文更精炼、细节引用更准）；对环节定位一致性要求高时也可 `--llm-key llm_bedrock` 全切 deepseek（走代理较慢）。

---

## 2. 快速开始

```bash
# kare 仓库根目录执行

# ① 一键全流程：跑批 + 分析 + 报告（smart 链路，111 通全量 × 15 轮，标注接口 8095）
#    默认推荐配置即：probe 模式 + 111 通全量 + 8095 标注接口（--simulator/--env/seed 范围不传即为默认）
python -m examples.tsb_conv.eval_pipeline \
    --config examples/tsb_conv/config_smart.json \
    --env http://10.112.2.46:8095 \
    --persona-index 0 --seed-start 0 --seed-end 111 --max-turns 15

# ② 只分析已有跑批产物（跳过跑批）：xlsx / *_episodes.csv / 目录（取最新）均可
python -m examples.tsb_conv.eval_pipeline --skip-run --input xlsx_ab_smart_15

# ③ 查看全部参数
python -m examples.tsb_conv.eval_pipeline --help
```

跑完控制台会打印分数摘要与报告路径，例如：

```
===== 完成 =====
报告: examples/tsb_conv/eval_runs/20260908_012135_p0_s0-20/report.md
score: 有效 20 | 均分 96.80 | 满分 1（5.0%）| badcase 19（95.0%）| 排除 error 0 + 哨兵(<0) 0
```

---

## 3. 命令行参数

### 3.1 Step 1 跑批参数（与 `sim_run_all_cli` 对齐）

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--config` | `examples/tsb_conv/config.json` | kare 配置路径（smart 链路用 `config_smart.json`，old 链路用 `config_old.json`） |
| `--env` | `http://10.112.2.46:8095` | UserSimEnv **标注接口**（默认即推荐）：final_score + 5 维分 + issues + 外部一致性质检（`consistency_debug`）。8094 为旧版 4 维口径；8096 为上一轮批次（口径不同，跨批次不可直接比） |
| `--simulator` | `probe` | **默认推荐 probe**（自由客户：画像+首问）；`journey`=剧本客户（维度口径不同，分析以 probe 为主） |
| `--persona-index` | `0` | 画像下标（probe） |
| `--max-turns` | `12` | 每 episode 步数上限（多轮跑批常用 15） |
| `--concurrency` | `4` | 并行 episode 数 |
| `--seed-start` / `--seed-end` | 全量 | 首问下标范围（含/不含）；**默认全量（当前 111 通）即推荐**，如 `--seed-start 0 --seed-end 111` |
| `--seed` | `42` | reset 随机种子 |

### 3.2 Pipeline 参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--skip-run` | 关 | 跳过跑批，直接分析 `--input` 指定的已有产物（配合 `--input` 使用） |
| `--input` | — | 已有跑批产物路径：`.xlsx` / `*_episodes.csv` / 目录（取目录下最新一份，自动配对 `_turns.csv`） |
| `--out-dir` | `examples/tsb_conv/eval_runs` | 产物根目录，其下自动建时间戳 run 目录（如 `20260908_012135_p0_s0-20/`） |
| `--llm-key` | `llm` | **Step 2 根因分析/环节定位**用 config 里哪个 LLM 块：`llm`（本地 Qwen3-30B-A3B）/ `llm_bedrock`（deepseek v3） |
| `--report-llm-key` | `llm_bedrock` | **Step 3 总结报告**用的 LLM 块（默认 deepseek，长文撰写质量更好；失败自动降级 `--llm-key` 再退纯统计版） |
| `--llm-max-tokens` | `8192` | LLM 调用 max_tokens；报告输出被截断时自动翻倍重试（上限 32768） |
| `--analysis-concurrency` | `4` | Step 2 并发分析 badcase 数 |
| `--max-typical` | `6` | 报告典型 case 上限（按环节代表性 + 最低分挑选，仅从重 badcase 中选） |
| `--badcase-threshold` | `100` | 重/轻分级线：<值逐例分析（重），≥值且<100 只计分布（轻） |
| `--pass-threshold` | `90` | 合格线：合格率 = ≥该值占比，与满分率双层统计 |
| `--reuse-analysis` | 关 | 复用产物目录已有 `badcase_analysis.csv`（seed+score 匹配的记录跳过 LLM 分析，只分析新增/分数变化的 case；缺失翻译的复用记录自动补翻） |
| `--compare` | — | A/B 对比：另一臂跑批产物（xlsx / `*_episodes.csv` / 目录），生成 `compare_report.md`（配对 t 检验 + 满分率双比例 z 检验 + 维度 Δ + 双臂环节/问题模块分布，纯 Python 统计不调 LLM） |
| `--trend` | 关 | 不跑 pipeline：扫描 `--out-dir` 下历史 run 的 `pipeline_meta.json`，生成趋势汇总 `trend.md` 后退出 |

---

## 4. 三步详解

### 4.1 Step 2：根因分析 + 问题环节定位

**输入**（每个 badcase 一个 prompt，全部来自跑批结果）：

- episode 概要：`final_score`、5 维得分、`confidence`、`end_reason`
- 标注信息：`problematic_turns`（出问题轮次及描述）、`summary`（评测器总体评价）
- 完整对话（客户/坐席逐轮）
- 出问题轮次（含各自前一轮）的 `debug` 摘要——由分轮结果中该轮的 debug JSON 剥离超长字段（如生成 prompt）后紧凑呈现
- **外部一致性质检结果**（`consistency_debug`，episodes 表同名列）：总评 + 未通过核验断言逐条
  （`cs_reply_num` 出问题的坐席回复轮次、断言原文、质检状态、核验理由含失败模式标签如
  「D必备项遗漏」「硬规则B极性反转」、正确证据）——把事实性失分直接定位到轮次

**问题定位两级口径**（debug 字段 ↔ 对照表，prompt 内置）：

- **环节**（粗）：检索 / 决策 / 生成——口径不变，跨版本可比
- **问题模块**（细，`problem_module` 新增字段）：智能客服系统实际模块——意图识别(guard) /
  知识检索 / 补召回合并 / 判分卡(AnswerabilityCard) / 答案决策(answer_decision) /
  策略路由 / 上下文记忆(facts) / 澄清控制(ask_count) / 答案生成 / 质量校验(relevance) /
  兜底恢复 / 补答直吐(repair_direct) / 语义缓存(kc_rag_cache)；可组合（如 `知识检索+答案生成`）；
  一致性断言「存在冲突」→ 答案生成，「存在无据可依」→ 知识检索或答案生成（结合 `card.coverage` 区分）

| 环节 | 判定依据 |
|---|---|
| **检索** | 该轮召回文档里根本没有回答所需知识：`meta.docs`=0 或过少；`card.coverage`=none/partial 且缺的正是所需知识；`last_retrieved_docs` 各文档摘要与问题无关；`merge`=skipped_no_extra 且前轮不完备（应补召回却没补上） |
| **决策** | 知识在但决策带偏：银行业务问题被 `guard.reason=non_banking` 误转人工；判分卡判错（`card.is_complete` 该 True 判 False → 反复澄清；该 False 判 True → 缺知识硬答）；`facts` 里已有答案但 `use_facts=False`（上下文遗忘）；澄清预算超限；路由选择错误 |
| **生成** | 弹药完备但没用好：`card.coverage`=full 且 `is_complete`=True、召回文档含正确答案，但回复仍遗漏必备项 / 极性反转 / 与证据矛盾 / 编造；`is_relevant=False`（答非所问） |

多环节叠加时输出组合（如 `检索+生成`）；LLM 输出中英文环节/模块名、括号注释、俗称变体
（如 generation/guard/retrieval）等表述均自动归一化。

**输出**（`badcase_analysis.csv`）：**以原跑批标注表（episodes csv/xlsx）为基础，筛出全部 badcase 行（final_score<100），根因分析与环节定位结果拆成固定列追加在行尾**——原列名与列序原样保留（含对话、维度分、`problematic_turns`、`summary` 等标注字段），可直接用 Excel 筛选分析。

追加的固定列：

| 追加列 | 内容 |
|---|---|
| `环节定位` | 检索 / 决策 / 生成（多环节组合如 `检索+生成`） |
| `问题模块` | 系统实际模块（意图识别 / 知识检索 / 补召回合并 / 判分卡 / 策略路由 / 上下文记忆 / 澄清控制 / 答案生成 / 质量校验 / 兜底恢复，可组合；旧版复用记录为 `未定位`） |
| `定位置信度` | high / medium / low |
| `环节定位证据` | 引用该轮 debug 字段值 / `cs_reply_num` 一致性断言的定位依据（如 `card.coverage=full 但回复漏必备项`） |
| `根因分析` | 中文详细根因（≤200 字） |
| `问题概括` | 一句话问题概括（≤30 字，便于跨 case 聚合） |
| `失分维度` | 该 case 失分的评分维度（中文名） |
| `改进方向` | 一句话改进建议 |
| `对话中文翻译` | **整通会话的中文翻译**（保持 `[n] 客户/坐席` 轮次结构，与日语原文逐轮对应；step2 翻译落盘，报告三节直接取用。翻译降级链：整通→缺轮重试→8 轮分块→逐轮，仍失败的轮次在报告标注「未翻译」） |
| `LLM解析` | 成功 / 失败 / 未分析（轻 badcase 未逐例分析） |
| `分析级别` | 重（<分级线，逐例分析）/ 轻（≥分级线，只计分布） |
| `定位轮次` | LLM 逐轮归因摘要（如 `t4 答案生成·gen_conflict; t7 语义缓存·cache_no_context`） |
| `规则信号` | 规则引擎确定性信号（如 `t3 cache_no_context; t4 repair_prepend`），每条可在 module_localization.md 查到 field=value 证据 |
| `定位来源` | **双源一致**（规则×LLM 模块交集非空）/ 仅规则 / 仅LLM / 双源冲突（进人工复核）/ 无 |
| `综合置信度` | 高（双源一致且引用核验过半）/ 中 / 低——机器按 双源共识 × 引用核验率 判定，非 LLM 自评 |
| `证据核验` | LLM 证据文本中 `key=value` 引用的命中数（如 `9/10`），对照该通真实 debug 逐条回验 |
| `优化技术点` | 命中模式 → 目录化技术方案（确定性映射，见 module_localization.md 模式目录） |

**双源定位机制**（可信度的三道防线，全部可量化）：

1. **规则引擎第一意见**（`scan_case_signals`）：从逐轮 debug 确定性提取 19 种问题模式信号
   （guard 误拦含 payload 子分类、CDBR 补检耗尽、检索零召回/低相关、直答判定放行、路由×判分卡矛盾、
   facts 丢失/未采信、幻觉检出仍放行、质量闸失败、补答直吐、缓存无上下文注入等），零 LLM、零随机性，
   每条信号自带 `field=value` 证据链——多数规则只在出问题轮次（problematic_turns ∪ cs_reply_num ∪ 前一轮）触发控噪声；
2. **LLM 第二意见 + 对抗复核**：机器信号注入 prompt，LLM 必须逐条 `signal_review`（确认/驳回+理由，
   驳回即推翻——机器只是模式匹配，LLM 有完整对话语境），并独立输出逐轮归因 `turn_attributions`
   （pattern 必须从固定枚举选，证据必须引用该轮真实字段值）；
3. **双源共识 + 逐例引用核验**（`cross_validate`，纯 Python）：两源模块集求交集 → 定位来源；
   LLM 证据文本中的 `key=value` 引用逐条对照该通真实 debug 回验 → 命中率决定置信度档位；
   双源冲突的 case 进 `module_localization.md` 人工复核清单，不强行仲裁。

**容错**：单 case LLM 调用失败或 JSON 解析失败（重试一次后仍失败）不拖垮整体，该 case 行保留、`LLM解析=失败`；`--reuse-analysis` 复用旧版 CSV（无翻译列）时自动对缺失翻译的记录补翻。

### 4.2 Step 3：总结报告

**统计口径**（Python 计算，报告中的数字以此为权威，LLM 只解读不计算）：

- 有效样本 = 无 error 且 `final_score ≥ 0`（`-1` 哨兵 = env 跳评，排除）
- 维度统计排除 `-1`（未评估哨兵，如外部一致性质检未触发的 `factual_consistency`）
- **质量型维度**（多轮一致性/过早兜底/反复澄清/上下文遗忘等，得分=质量，100=无问题）：
  每维度单独统计 均分 / 满分率（=100）/ **合格率（≥合格线，`--pass-threshold` 默认 90）** /
  badcase 率（<100）/ 最低分 / 未评估数 / 分数分布（区分轻扣 90-99 与重扣 <90）；
  **双层阈值**：满分率与合格率分层呈现 + 轻扣/重扣分布，用于区分「系统真差」与
  「质检口径过严」
- **事实一致性（factual_consistency）单独用「知识正确率」口径**：得分含义与其它维度
  不同——本通会话「知识回复正确比例」（90 分 = 每10个知识问题约9个回复正确），
  **聚合只看均分**（均分 88 = 平均每10个知识问题约8.8个回复正确）；不用满分率/合格率
  衡量（一通全部知识回复零失误才满分，口径过严，满分率恒低，会严重低估知识正确性并
  把主要问题误判到该维度）。报告 prompt 内置「维度口径」一节，主要问题排序按此执行：
  质量型维度按满分率/合格率，事实一致性按均分

**badcase 分级**（`--badcase-threshold`，默认 100=全部逐例分析）：

- **重 badcase**（<分级线）：逐例 LLM 根因分析 + 环节定位，进环节统计与典型 case
- **轻 badcase**（≥分级线且<100）：只计分布，不进环节统计与典型 case；
  分析表中标 `分析级别=轻`、`LLM解析=未分析`，报告中单列一行清单

**报告结构**（至少以下五节）：

1. `一、整体指标表现`——final_score + 各维度分层分析（质量型维度看满分率/合格率；
   事实一致性只看均分，换算为「平均每10个知识问题约 X 个回复正确」）
2. `二、问题分布`——按环节（检索/决策/生成）、**按问题模块**、按维度统计 + 典型问题模式归纳
   （每个模式/模块**附具体表现描述**：该问题在对话中实际长什么样、涉及哪些轮次与 seed）；
   **主要问题判定 = 多信号综合**（Python 预聚合「主要问题判定材料」：信号① 维度失分
   频次×严重度（重+轻合并，含重扣通数/最低分）、信号② 问题模块聚集度（模块→通数+关联
   维度）、信号③ 高频问题模式（规则×LLM 双源共识矩阵 top8，通数/轮数/置信度）、
   信号④ 环节分布），LLM 按频次×严重度×聚集度交叉判定 TOP N 并给出各信号证据——
   不同维度分数口径不同横向不可比，禁止只按维度得分/满分率最低排序定论
3. `三、典型 case 与根因分析`——典型 case（环节代表性 + 最低分挑选）**完整会话日中对照表**
   （每轮一行：左列日文原文、右列 step2 落盘的整通中文翻译；**问题轮整行加粗**；失分维度按
   严重程度倒排）——本节由系统纯 Python 拼装，不经 LLM，结构上保证零省略、零轮次丢失
4. `四、改进建议`——按环节/模块与维度给可执行建议
5. `五、总体结论`——总体评价、主要风险、下一步重点

LLM 调用失败时的降级链：主报告 LLM（默认 deepseek）→ 分析 LLM（本地 Qwen）→ 纯统计版报告
（统计 + 逐 case 根因原文，不丢数据）；三节为 Python 拼装不受 LLM 可用性影响
（翻译缺失时右列标「未翻译」，左列日文原文始终完整）。

---

## 5. 产物目录

一次运行的所有产物集中在 `--out-dir/<时间戳>_<参数标签>/` 下：

```
examples/tsb_conv/eval_runs/20260908_012135_p0_s0-20/
├── sim_all_p0_*_episodes.csv    # Step 1 跑批结果（episodes；装有 openpyxl 时为 xlsx，
├── sim_all_p0_*_turns.csv       #   含 episodes + turns 两个 sheet）
├── badcase_analysis.csv         # Step 2 badcase 分析表（原标注表 badcase 行 + 追加 17 个分析列，
│                                #   含双源定位 6 列：定位轮次/规则信号/定位来源/综合置信度/证据核验/优化技术点）
├── module_localization.md       # Step 2 确定性模块定位报告（纯 Python 拼装不经 LLM——可信度锚点）：
│                                #   模块×问题模式矩阵（通数/轮次/双源一致占比/典型seed）+ 双源共识指标
│                                #   （一致率/平均引用核验率）+ 人工复核清单（双源冲突/被驳回信号）+ 19 模式目录
├── report.md                    # Step 3 总结报告（最终交付物）
└── pipeline_meta.json           # 运行参数快照 + 统计 + 环节/问题模块分布 + 双源共识汇总 + 分析/报告所用 LLM 模型 + 耗时（可审计）
```

> 跑批开始时会打印环境快照（git 指纹 + config dump + 运行参数），随日志落盘，保证任意两组 run 可事后审计（与 `sim_run_all_cli` 一致）。

---

## 6. 常见场景

```bash
# A/B 对比后只分析某一臂的已有结果（目录下有多份产物时自动取最新）
python -m examples.tsb_conv.eval_pipeline --skip-run --input xlsx_ab_smart_15 \
    --config examples/tsb_conv/config_smart.json

# 全量 111 通跑批 + 分析 + 报告（默认已是：probe + 111 通 + 8095 标注接口 + 分析 Qwen + 报告 deepseek）
python -m examples.tsb_conv.eval_pipeline --config examples/tsb_conv/config_smart.json \
    --env http://10.112.2.46:8095 --seed-start 0 --seed-end 111 --max-turns 15

# 对环节定位一致性要求高：分析+报告全切 deepseek（走代理较慢）
python -m examples.tsb_conv.eval_pipeline --skip-run --input xlsx_ab_smart_15 --llm-key llm_bedrock

# 报告退回本地 Qwen（无代理环境）
python -m examples.tsb_conv.eval_pipeline --skip-run --input xlsx_ab_smart_15 --report-llm-key llm

# 调大分析并发与报告 token 上限（badcase 多时）
python -m examples.tsb_conv.eval_pipeline --skip-run --input <产物> \
    --analysis-concurrency 8 --llm-max-tokens 16384
```

---

## 7. 依赖与注意事项

- **Python 依赖**：`httpx`（必装）；`openpyxl`（仅读取/导出 xlsx 需要，缺省时跑批自动回退 csv，pipeline 分析 csv 对即可）
- **服务依赖**：跑批需要 UserSimEnv 服务 + config 中的 LLM / embedding / 检索服务可达；`--skip-run` 只需 LLM 服务可达
- **评分器选择**：5 维度评分（含 `factual_consistency` 外部一致性质检）依赖新评分器，`--env` 默认 **8095 标注接口**（111 通全量批次实测口径）；8094 为旧 4 维口径，维度统计会按实际返回的维度自适应；8096 为上一轮批次，跨批次口径不同不可直接比
- **耗时参考**：20 通 × 15 轮跑批约 20-35 分钟；每个 badcase 分析约 10-30 秒（并发 4）；报告 1-3 分钟。20 通全流程约 35 分钟；**111 通 × 15 轮全流程实测约 2 小时 50 分**（并发 4，跑批占大头），`--skip-run --reuse-analysis` 重出报告约 3.5 分钟
- **LLM 输出鲁棒性**：JSON 解析失败自动重试并提醒；环节名（中英文/带注释/组合）自动归一化；单 case 失败不拖垮整体
- **llm_bedrock 依赖**：deepseek 走 Bedrock + 代理（config `llm_bedrock` 块的 `proxy`），需代理可达；报告失败自动降级（deepseek → 本地 Qwen → 纯统计版），分析失败落兜底行（`LLM解析=失败`）
- **环节定位的跑批间抖动**：Qwen 对 borderline case（如 决策 vs 生成 边界）存在少量跑批间翻转（实测 19 例中 1-2 例），对一致性敏感的场景用 `--llm-key llm_bedrock`

---

## 8. 相关文件

| 文件 | 说明 |
|---|---|
| `examples/tsb_conv/eval_pipeline.py` | pipeline 本体（三步串联 + 统计 + prompt + 容错） |
| `examples/tsb_conv/sim_run_all_cli.py` | Step 1 复用的跑批 CLI（`run_all` 支持 `results_out` 回传内存结果） |
| `examples/tsb_conv/sim_server.py` | `_eval_dims` / `_export_xlsx` / `_run_all_episodes` 等共享逻辑 |
| `examples/tsb_conv/tests/test_eval_pipeline.py` | 纯逻辑单测（47 项：归一化 / 解析 / 统计（双阈值）/ debug 摘要 / 环节与问题模块归一化 / consistency_debug 透传与 prompt 摘要 / 整通翻译（重试+分块+逐轮兜底）与转录解析 / 典型 case 日中对照表与严重度倒排 / 证据回验（含 cs_reply_num）/ 典型 case 挑选 / 分析表追加列与分级（含翻译列）/ **规则信号引擎（细粒度模式：直答判定放行/检索低相关/质量闸失败/guard payload 子分类/缓存无上下文/补答直吐/facts 丢失）** / **双源共识四分支 + 驳回剔除 + 引用核验** / **模块×模式聚合与 module_localization.md** / **逐轮归因与信号复核解析** / **prompt 信号注入与模式枚举** / LLM 配置块选取 / 报告降级链 / 报告三节系统拼装 / 复用 / A/B 对比（模块分布）/ 趋势 / 报告瘦身 / 轻 badcase 清单）。`pytest` 或直接 `python examples/tsb_conv/tests/test_eval_pipeline.py` 均可 |
| `examples/tsb_conv/eval_runs/` | 默认产物根目录 |