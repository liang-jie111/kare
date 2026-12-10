# 外部评测结果一键分析使用手册（对话服务埋点 + 关联合成 + 根因分析 + 报告）

> 入口：`python -m examples.tsb_conv.eval_pipeline_external`（代码：`examples/tsb_conv/eval_pipeline_external.py`、`examples/tsb_conv/eval_external.py`）
>
> 适用场景：**多轮对话与评测打分由外部评测服务完成**（外部直接调我方 `http_server` 的
> `/api/batch_chat`，评测结果以 excel 下载，每行一通会话，H 列为会话ID）。本手册覆盖
> 从起服务到出报告的完整操作链路。
>
> 与原一键评测（`EVAL_PIPELINE_README.md`）的关系：**step2/2.5/3 完全复用原 pipeline
> 的函数与 prompt（不修改、不复制）**，仅 step1 数据来源不同——原 pipeline 在本进程跑批，
> 本 pipeline 用「外部结果 xlsx × 我方轮级日志」关联合成同构产物。

---

## 1. 功能概览

| 步骤 | 做什么 | 怎么做 |
|---|---|---|
| **埋点（服务侧）** | 对话服务每轮同步落「轮级日志」 | `http_server.py` 的 batch_chat / eval_chat / ws 每轮（含超时）追加 `datas/http_turn_log/turn_log_YYYYMMDD.jsonl`：session_id / trace_id / turn_index / 问答原文 / **debug**（`kare.core.debug_snapshot`，与原跑批 turns sheet 的 debug 列逐字段同构）。fail-open：写失败仅告警，不影响对话 |
| **Step 1' 关联合成** | 外部 xlsx × 我方日志 → step1 同构产物 | 按 **H 列会话ID = 请求 session_id** 关联：turn_log（全量 debug，优先）→ turn_telemetry（字段子集，降级）→ 无日志（debug 留空）；两遍匹配（轮次对位 + 问句文本校验 → 文本兜底），产物 episodes/turns csv（或 xlsx）与原跑批同 schema |
| **Step 2 根因分析** | badcase 逐例分析 + 环节/模块定位 | `final_score < 100`（= 判据未全命中）即 badcase；**判据制专属分析 prompt**（`build_badcase_prompt_external`：喂入判据金标准原文 / 题目考察点·题型难度 / 判据制定位指引 / ClarifyGuard 决策摘要）；**EXT 定位体系**（详见 1.1 节）：问题模块 15 个、问题模式 28 种、题型↔模块关联表；规则信号×LLM 对抗复核机制与原版一致；重/轻分级（`--badcase-threshold`） |
| **Step 3 总结报告** | Markdown 总结报告 | `write_report_external`：prompt 前拼接判据制评分口径说明（均分=判据命中率等 + 15 模块口径），其余复用 `eval_pipeline` 的报告机制：统计 Python 权威计算 + LLM 撰写，典型 case 日中对照由系统拼装 |

**评分语义（双指标体系）**：外部评测对每通会话标注两个指标——
- **① 是否通过**（整通合格性）：该通考察的判据**全部答对**才整体通过 → 批次口径为**通过率 n/N**（即"整通全对率"，部分命中即不通过）；
- **② 判据准确率**：每通拆成多个考核点（判据）逐条核对 → 批次口径为**微平均准确率**（Σ各通命中判据数 / Σ各通判据总数）。

两者关系：通过 = 判据全对，故**不通过 ≡ 判据未全中 ≡ badcase**（两种判定等价，任一成立即 badcase，重点分析问题模块与根因）。报告第一章分别按两个指标总结，两者差距大 = 普遍"差一点全对"。单通 `final_score` = 该通判据准确率×100；**试次 = 不同题**：同题多次重复评测各行独立分析，`seed_index` 取全局唯一「序号」列。

### 1.1 EXT 定位体系（新架构适配，2026-10 起）

`eval_pipeline_external` 内建**扩展定位口径**（原 `eval_pipeline` 的 13 模块/20 模式体系不动、全部继承，在其上扩展），适配 smart 架构与 T1-T7 七类考题标注：

- **问题环节：三环节制（检索 / 澄清 / 生成，无「决策」）**——判分卡问题归**检索**（评估弹药完备性）、CQC 质检问题归**生成**（评估生成物）、澄清追问/反问不合理与该问不问归**澄清**（含 Guard 层意图误拦、澄清 vs 直答的路由/直答判定）；其余原决策侧模块按职责归位：上下文记忆（facts 是弹药）/语义缓存（检索替代路径）→ 检索，兜底恢复/补答直吐（回复内容）→ 生成。多环节问题时 stage **按问题责任占比从大到小倒排**——对失分负主要责任（直接原因）的环节排最前，其余环节按对失分的责任（贡献）递减排列，与链路顺序无关。旧口径「决策」值在归一/复用时按模块自动迁移。
- **问题模块 15 个** = 原 13 + **澄清追问**（ClarifyGuard：`route=guard_clarify_followup/confirm/mixed` 短路轮，`guard.payload.clarify` 含 decision/focus/source；与 Talker 侧「澄清控制」区分）+ **查询理解**（reasoner QU：`telemetry.qu_at_turn/qu_constraints`）。反思检索并入「补召回合并」、会话知识复用缓存（`route=kc_rag_session_cache_*`）并入「语义缓存」——不另立模块名。
- **问题模式 28 种** = 原 20 + 8 个新架构模式：`clarify_misfire`（focus 槽位已在 facts 确认且值非空仍追问）、`clarify_missing`（该问没问就直答，双证据源：判分卡 `missing_prereq` 非空 / 引擎 `missing_slots` 非空却判定「不澄清」，T2 考不猜典型）、`clarify_loop`（连续 ≥2 轮追问循环）、`strategy_partial_missing`（条件分支只答一支，T3 典型）、`sycophantic_agree`（迎合客户错误前提，T4 典型）、`reuse_stale_knowledge`（复用缓存漏新判据）、`multi_hop_miss`（多跳只答一跳，T6 典型）、`qu_misread`（QU 理解偏带偏检索）。原 20 pattern 的环节标签按覆盖表迁移到三环节制。
- **题型↔模块关联表**（进分析 prompt）：T1 直答→知识检索→答案生成；T2 考不猜→澄清追问→策略路由；T3 条件分支→策略路由→答案生成；T4 纠错→答案生成(sycophantic_agree)→知识检索；T5 抗幻觉→答案生成(gen_unsourced)→质量校验；T6 多跳→知识检索→答案生成(multi_hop_miss)；T7 多轮跟进→上下文记忆→澄清追问。关联表是排查起点，最终以 debug 证据为准。
- **规则引擎适配**（`scan_case_signals_external`）：原 20 规则全保留 + 上述 4 条确定性新规则（clarify_missing 含引擎侧证据源）+ **过滤原 `guard_misroute` 规则对 ClarifyGuard/guard_end 合法短路轮（`talker.blocked=true`）的误报**（真转人工轮保留，交 LLM 复核）。telemetry 降级 debug（无 guard 字段）下 guard 相关规则自然不触发。
- **模块定位报告**（`module_localization.md`）：矩阵中新 pattern 显示名由 EXT 目录注入，原详情节的旧环节标签（决策）改写为三环节制，并追加「五、新架构新增问题模式详情」差集节。

### 1.2 澄清环节中间结果埋点（放行轮审计）

ClarifyGuard **短路轮**（追问/反问/混合）本来就把引擎 AgentResult 全量放 `guard.payload.clarify`，turn_log 埋点自动携带；**放行轮**（引擎跑过但判定「不澄清」）原本只带极简字段，且 ParallelGuard 合并放行时子 payload 全丢——而「该问不问」类 badcase 的根因恰在放行轮的引擎中间结果（评分/缺槽/触发信号）。现已补齐（`app.py` 的 `_ClarifyAuditEngine` + `_ClarifyAuditGuard`，组合式实现、不改 kare/ 框架）：

- 放行轮 `debug.guard.payload.sub_payloads.clarify` = `{clarify_decision, source, clarify: {decision/s_followup/s_confirm/missing_slots/trigger_signals/reason/...}}`；
- step1' 关联自动携带（turn debug 原样透传），step2 的 `_clarify_payload_digest` 渲染进分析 prompt、规则引擎据引擎侧 `missing_slots` 触发 `clarify_missing`——针对澄清环节 badcase 的根因分析/环节定位直接可用；
- **全轮「澄清引擎轨迹」节**（`_clarify_trace_digest`）：逐轮 debug 摘要只覆盖出问题轮次（focus），而澄清类 badcase 的引擎中间结果可能散布在 focus 之外（首轮模糊被放行直答、中段不该问却短路追问）——step2 prompt 以独立章节全轮扫描（短路追问轮 + 引擎见缺槽/歧义的放行轮，每轮一行、上限 8 行），作为澄清环节责任判定的直接证据；无相关轮次（旧批次埋点缺失）时节整体不渲染；
- 旧批次（埋点上线前）无此字段，相关规则/摘要自然降级不触发。

### 1.3 字段零丢失（step1 产物 → step2 分析表）

- **step1 episodes 产物**（csv/xlsx）：内部归一化列（14 列）+ **外部评测 xlsx 全部原始列（34 列，原列名原值原序）追加在行尾**——评测ID/会话ID/说明列/判据明细 JSON/复盘审查 JSON/完整对话原文等全部保留（`external_raw` → `_append_external_columns`）。
- **step2 badcase_analysis.csv**：原样继承 episodes 产物全部列（含外部 34 列）+ 追加分析列——step1 的信息一路带到 step2 输出，零丢失。

### 1.4 新字段在 step2 分析中的实际利用

零丢失补齐后，step2 对新增可用字段的利用（有值才渲染、批次无值自然降级）：

| 字段 | step2 用途 |
|---|---|
| 会话ID | prompt 概要行（提示可回查 `datas/http_turn_log` 轮级日志，逐轮核验） |
| 对话耗时 | prompt 概要行（异常长/短对话的甄别参考） |
| 评测后题目被修改 | 单通 prompt 概要 ⚠️ 甄别提示 + 批次统计 `modified_topics` 计数与报告提示行（失分可能来自题目变更而非坐席） |
| 澄清引擎中间结果（全轮） | 「澄清引擎轨迹」节（见 §1.2）——澄清环节责任判定直接证据 |
| 判据明细 / 考察点 / 题型 / 复盘审查 / 终止原因 / 错误数 | 原有利用不变（判据金标准原文/题型关联表/复盘结论等） |

批次级元数据（评测ID/评测时间/客服接口地址/用户模拟器模型）无单通分析价值，只在 join 报告/产物中留档；完整对话逐轮时间戳与 turn_log `duration_ms` 冗余，取 debug 侧。

---

## 2. 整体链路

```
                    ① 起服务（新代码，含埋点）
                    python examples/tsb_conv/http_server.py -c ... --port 8357
                                      │
外部评测服务 ── POST /api/batch_chat ─┤  每轮同步写
（客户模拟+判官）   {session_id:...}  ▼
    │              ② 跑评测批次   datas/http_turn_log/turn_log_YYYYMMDD.jsonl
    │                                  （写：服务端固定写这里，与启动目录无关）
    │ ③ 评测完下载结果 xlsx
    ▼                                  （读：pipeline 默认读同一目录，跨天自动装载）
datas/Kare_bench_eval_*.xlsx ──► ④ python -m examples.tsb_conv.eval_pipeline_external
                                        --input <xlsx>
                                              │
                                              ▼
                        ⑤ run 目录产物：episodes/turns csv + external_join_report.json
                           + badcase_analysis.csv + module_localization.md + report.md
                           + pipeline_meta.json
```

---

## 3. 快速开始

```bash
# kare 仓库根目录执行

# ① 重启对话服务（★ 必须用新版 http_server.py 重启，旧进程没有埋点）
#    运行日志（uvicorn 输出）重定向到仓库内 logs/ 目录（/var/log 普通用户无写权限）
mkdir -p examples/tsb_conv/logs
nohup python examples/tsb_conv/http_server.py -c examples/tsb_conv/config_smart.json \
    --host 0.0.0.0 --port 8357 >> examples/tsb_conv/logs/kare_http.log 2>&1 &

# ② 外部评测服务跑一批（或手工 curl 模拟，见 §4.2）

# ③ 拿到结果 xlsx 后一键全流程（合成 + 分析 + 报告）
python -m examples.tsb_conv.eval_pipeline_external \
    --input examples/tsb_conv/datas/Kare_bench_eval_xxx.xlsx

# 只做合成验证关联（不调 LLM，秒级）：
python -m examples.tsb_conv.eval_pipeline_external --input ... --synth-only

# 多实例并行：不同 input xlsx 可同时起，互不影响（产物目录秒级时间戳+tag 隔离，
# 同秒同 tag 冲突自动加 _2 后缀；turn_log/telemetry 只读共享）。
# 建议 --tag 各异便于区分；LLM 并发 = --analysis-concurrency × 实例数，注意端点容量。
python -m examples.tsb_conv.eval_pipeline_external --input A.xlsx --tag batchA &
python -m examples.tsb_conv.eval_pipeline_external --input B.xlsx --tag batchB &

# 查看全部参数
python -m examples.tsb_conv.eval_pipeline_external --help
```

跑完控制台打印关联明细与分数摘要：

```
[关联] 会话 2 通：来源分布 {'turn_log': 2}，轮级关联 4/4（100%）
  - seq=1 tau2_demo_001: turn_log 对话2轮/日志2轮 匹配2（错位兜底 0 文本不符 0）
  [自检] 合成产物回读一致：2 通 → sim_all_ext_..._episodes.csv
[双指标] - 会话总数（有效，排除 error）: 2 ...
[step2] badcase 1/2 通（不通过 ≡ 判据未全中，两判定等价） | 重 1 通（<100 或整通否决，逐例分析） / 轻 0 通
===== 完成 =====
报告: examples/tsb_conv/eval_runs_ext/20261020_122605_ext/report.md
score: 有效 6 | 均分 55.55 | 满分 2（33.3%）| badcase 4（66.7%）| 排除 error 0 + 哨兵(<0) 0
双指标: 通过率 2/6（33.3%） | 判据准确率 12/20（60.0%，微平均）
```

---

## 4. 操作步骤详解

### 4.1 第一步：启动对话服务

```bash
cd <kare 仓库根>
mkdir -p examples/tsb_conv/logs
nohup python examples/tsb_conv/http_server.py -c examples/tsb_conv/config_smart.json \
    --host 0.0.0.0 --port 8357 >> examples/tsb_conv/logs/kare_http.log 2>&1 &
curl http://localhost:8357/api/health   # 确认 agent_initialized: true
tail -f examples/tsb_conv/logs/kare_http.log   # 看服务运行日志
```

**两类日志，不要混淆**：

| 日志 | 位置 | 内容 | 用途 |
|---|---|---|---|
| **轮级日志 turn_log**（本次新增） | `examples/tsb_conv/datas/http_turn_log/turn_log_YYYYMMDD.jsonl`（按天滚动，**路径由代码位置解析，与启动目录无关**） | 每轮一行 JSON：session_id / trace_id / turn_index / user_input / reply / duration_ms / **debug**（guard/talker/ctx 全量中间结果） | pipeline 关联分析的**数据源** |
| 服务运行日志 | `examples/tsb_conv/logs/kare_http.log`（启动时 nohup 重定向，先 `mkdir -p examples/tsb_conv/logs`；目录已被 .gitignore 排除） | uvicorn 访问日志、启动信息 | 排查服务本身问题 |

**埋点开关**（config 的 `http_server` 段，默认即开启，无需配置）：

```json
{
  "http_server": {
    "turn_log_enabled": true,
    "turn_log_dir": "examples/tsb_conv/datas/http_turn_log"
  }
}
```

改了 `turn_log_dir` 的话，跑 pipeline 时要传 `--turn-log <同目录>`，两边保持一致。

> A/B 双臂验收（基线臂 × 优化臂，双服务 + 分目录 turn_log + `--compare` 一键对比）
> 的完整流程见 **§4.5**。

**依赖提示**：服务端启用语义缓存（config `available_semantic_cache` 非空）时需要 `faiss`（`pip install faiss-cpu`），否则首个请求 500。

### 4.2 第二步：跑评测批次

外部评测服务正常调 `/api/batch_chat` 即可，唯一要求：**每通会话固定一个 `session_id`**
（请求体 `session_id` 字段或 `X-Trace-Id` header 均可，外部 xlsx 的 H 列会话ID 会与之对应）。

手工模拟（测试用）：

```bash
curl -X POST http://localhost:8357/api/batch_chat -H 'Content-Type: application/json' \
     -d '{"user_input": "外国籍なのですが、WEBで口座開設はできますか", "session_id": "tau2_mytest01"}'
# 多轮：同 session_id 连续调（有状态）；或无状态每轮带 history 数组
```

**确认落盘**（跑完一通后）：

```bash
ls examples/tsb_conv/datas/http_turn_log/
tail -1 examples/tsb_conv/datas/http_turn_log/turn_log_$(date +%Y%m%d).jsonl \
    | python -m json.tool | head -20
# 应看到 session_id / trace_id / turn_index / user_input / reply / debug{guard,talker,ctx,...}
```

### 4.3 第三步：运行一键 pipeline

```bash
python -m examples.tsb_conv.eval_pipeline_external \
    --input examples/tsb_conv/datas/Kare_bench_eval_xxx.xlsx
```

**全部参数**：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--input` | （必填） | 外部评测结果 xlsx 路径（「结果明细」sheet，每行一通会话） |
| `--turn-log` | `examples/tsb_conv/datas/http_turn_log` | 我方轮级日志：目录（glob 全部 `turn_log_*.jsonl`，跨天批次自动装载）/ 文件 / 路径列表 |
| `--telemetry` | `examples/tsb_conv/datas/turn_telemetry.jsonl` | 降级关联源（session 在 turn_log 找不到时查这里） |
| `--config` | `examples/tsb_conv/config_smart.json` | kare 配置（**仅取 LLM 块**供 step2/3 分析；被分析对话由 xlsx × turn_log 决定，与服务端用哪个 config 跑出来的无关） |
| `--out-dir` | `examples/tsb_conv/eval_runs_ext` | run 目录父路径（每次运行建 `<时间戳>_<tag>` 子目录） |
| `--tag` | `ext` | run 目录与产物文件名 tag |
| `--synth-only` | off | 只做 step1' 合成（不调 LLM），产出 csv + 关联报告 |
| `--llm-key` | `llm` | step2 分析 LLM 配置块（`llm` 本地 Qwen / `llm_bedrock` deepseek） |
| `--report-llm-key` | 同 `--llm-key` | step3 报告 LLM 配置块（失败自动降级纯统计版报告） |
| `--llm-max-tokens` | `8192` | 分析/报告 LLM 输出上限 |
| `--analysis-concurrency` | `4` | step2 并发分析数 |
| `--max-typical` | `6` | 报告典型 case 数上限 |
| `--badcase-threshold` | `100` | 重/轻分级线：score < 该值逐例分析（100 = 全部逐例） |
| `--pass-threshold` | `90` | 合格线（统计用） |
| `--reuse-analysis` | off | 复用同目录既有 `badcase_analysis.csv` 的成功分析（同分才复用，增量跑批省 LLM） |
| `--reuse-from` | — | 复用指定 run 目录 `badcase_analysis.csv` 的成功分析（同分才复用；报告/对比格式迭代重跑免重析 LLM） |
| `--server-log` | — | http_server 服务日志路径（LLM 重试计数，**P0-3 专项观测**：grep「瞬时失败」warning，按状态码/任务/退避链耗尽统计；A/B 验收每臂用独立日志——`debugs/tsb_smart_light/serve_logged.sh` 按臂分文件并打 git/config 指纹） |
| `--compare` | — | A/B 对比：另一批产物（xlsx / csv / run 目录均可，作为 **A=基线臂**），额外产 `compare_report.md`（**A=基线、B=本次，Δ=B−A，头注标注两臂 run 与输入 xlsx**；三大章节：效果（**判据准确率微平均**+配对检验）/ 过程指标（LLM 总调用/重试/**兜底率**/健康度/路由分布）/ 时延（含 **p90 与分布直方图对照**）；A 臂 server log 自动从其 run 目录 meta 读取） |

### 4.4 产物说明（run 目录内）| 文件 | 来源 | 内容 |
|---|---|---|
| `sim_all_ext_*_episodes.csv`（+ `_turns.csv`） | step1' | **与原跑批 step1 同构**：episodes 每通一行（final_score/维度/problems/summary/conversation/consistency_debug）+ **外部 xlsx 全部原始列（34 列）追加在行尾**（评测ID/会话ID/判据明细 JSON/复盘审查/完整对话原文等，零信息丢失，见 §1.3）；turns 每轮一行（customer/agent/route/guard/quality_ok/merge/debug）。openpyxl 可用时导出 xlsx，否则 csv 回退（内容一致） |
| `external_join_report.json` | step1' | **关联健康报告**（见 §5） |
| `badcase_analysis.csv` | step2 | episodes 表 badcase 行（**原样继承全部列，含外部 34 列**）+ 追加 17 个分析列（环节定位/问题模块/根因/翻译/双源共识列…）——step1 信息零丢失带到最后 |
| `module_localization.md` | step2.5 | 模块 × 问题模式矩阵（三环节制：15 模块/28 模式）+ 可信度总览 + 人工复核清单 + 「五、新架构新增问题模式详情」差集节 |
| `report.md` | step3 | 五章总结报告（整体指标/问题分布/典型 case 日中对照/改进建议/总体结论）+「附：时延分析」八节权威附录（总览/直方图/路由分解/模块下钻/Top 慢轮+Top3 时间线/典型轮时间线/分组对比/基线对比，口径与读法见 §6）+「附：质检健康度与 LLM 重试」（P0-3 专项：parse_ok fail-open 兜底监控 + 重试计数，见 §6.7） |
| `compare_report.md` | `--compare` | A/B 对比报告（纯 Python 统计，**A=基线臂、B=本次臂，头注标注两臂 run 与 xlsx**），三大章节：效果（**判据准确率微平均** + 均分配对 t 检验 + 满分率 z 检验 + 维度 Δ + 环节/模块分布）｜过程指标（LLM 总调用/重试/**退避链耗尽兜底率** + parse_ok/幻觉检出/blocked + 路由分布）｜时延（轮均/p50/p80/p90/p95 + 路径 p50/p95 + **分布直方图对照**） |
| `pipeline_meta.json` | — | 参数快照 + 统计（含 quality_health / server_retry）+ 外部批次信息 + 关联摘要 + 耗时（`--trend` 类历史扫描可直接用） |

### 4.5 A/B 双臂验收跑批（基线臂 × 优化臂）

> 适用：工程优化项的验收（LLM 重试收敛、检索连接复用、模板瘦身等）。两臂 = **同代码、
> 不同 config**（A 基线 / B 待验证），外部评测服务**同题分块交替**请求两臂（A 做题
> 1~10 → B 做同题 1~10 → A 做 11~20 → …），同一时刻只有一臂接流量（无负载放大、
> 时段漂移由块级交错防御），跑完产出两份 xlsx。

**① 准备臂配置**：两臂 config 差异只放待验证项；另各加 `http_server.turn_log_dir`
分目录（两臂不同进程不混写，见 §4.1 埋点开关注——分析时 `--turn-log` 各自指定）：

```json
{ "http_server": { "turn_log_dir": "examples/tsb_conv/datas/http_turn_log_s1a" } }
```

**② 起双服务**（`bash debugs/tsb_smart_light/serve_logged.sh <tag> <port> <config>`，
即 §4.1 启动命令的带指纹封装：日志头部记 UTC 时间 + git HEAD + 工作区差异 + config
md5，pid 落 `debugs/tsb_smart_light/.server_<tag>.pid`，默认 `--host 0.0.0.0`）：

```bash
bash debugs/tsb_smart_light/serve_logged.sh s1a 13595 <A臂config>
bash debugs/tsb_smart_light/serve_logged.sh s1b 13596 <B臂config>
curl localhost:13595/api/health && curl localhost:13596/api/health   # agent_initialized: true
# 停止：kill $(cat debugs/tsb_smart_light/.server_s1a.pid) $(cat debugs/tsb_smart_light/.server_s1b.pid)
```

部署位置二选一（`/workspace` 为 .46 宿主机目录挂载，两处写同一份仓库文件）：
- **.46 宿主机直接起**（历史惯例）：评测服务配 `localhost:13595` / `localhost:13596`；
- **容器内起**（192.168.0.9）：评测服务必须配 `http://192.168.0.9:13595` / `:13596`
  ——容器不是 .46 的回环，`localhost` 到不了。

**③ 评测跑批**：外部评测服务同题分块交替跑完 → xlsx_A / xlsx_B。

**④ 一键分析对比**（A 臂先跑，B 臂带 `--compare`）：

```bash
# A 臂（基线）
python -m examples.tsb_conv.eval_pipeline_external \
    --input <xlsx_A> --config examples/tsb_conv/config_smart.json \
    --turn-log examples/tsb_conv/datas/http_turn_log_s1a \
    --server-log examples/tsb_conv/logs/kare_http_s1a.log --tag s1a
# B 臂（待验证，--compare 指向 A 臂 run 目录）
python -m examples.tsb_conv.eval_pipeline_external \
    --input <xlsx_B> --config examples/tsb_conv/config_smart.json \
    --turn-log examples/tsb_conv/datas/http_turn_log_s1b \
    --server-log examples/tsb_conv/logs/kare_http_s1b.log \
    --compare examples/tsb_conv/eval_runs_ext/<A臂run目录> --tag s1b
```

**⑤ 读 B 臂 run 目录 `compare_report.md`**（三大章节）：报告约定 **A=基线臂
（`--compare` 指定的既有 run，头注自动标注其 run 名与输入 xlsx 文件名）、B=本次
分析臂（优化，标注本次 xlsx）**，Δ/变化 = B−A（本次相对基线）。

- **一~三、效果对比**（核心：**判据准确率（微平均）**首行 + 均分/满分率 +
  配对 t 检验/满分率 z 检验 + 维度 Δ + 环节/问题模块分布）；
- **四、过程指标对比**（时延优化的过程代价；验收门槛 B 不劣于 A）：LLM 总调用
  （llm_usage Σcalls）与**重试/退避链耗尽兜底率**｜质检健康度（parse_ok
  fail-open 三处 + 幻觉检出 + blocked）｜路由分布（轮数与占比，含无日志轮）；
- **五~七、时延对比**：总量级（轮均/p50/p80/p90/p95/max + Guard/Talker p95，
  变化=Δ%）+ 按路由路径 p50/p95 + **分布直方图对照**（与单臂直方图同固定桶
  口径，Δ占比百分点）。

首轮实例：`docs/tsb_conv_smart_light_时延优化_第1步实现记录.md`。

---

## 5. 关联报告怎么读（external_join_report.json）

```json
{
  "summary": {
    "n_sessions": 2,                    // xlsx 总通数
    "by_log_source": {"turn_log": 2},   // 每通的数据源分布（健康标准：全为 turn_log）
    "turn_match_rate": 1.0,             // 轮级关联率（健康标准：接近 1.0）
    "matched_turns": 4, "total_conv_turns": 4
  },
  "sessions": [
    {"seq": 1, "session_id": "tau2_demo_001", "log_source": "turn_log",
     "conv_turns": 2, "log_turns": 2, "matched": 2,
     "shifted": 0, "text_mismatch": 0, "missing_in_log": 0}
  ]
}
```

| 字段 | 含义 | 异常时怎么办 |
|---|---|---|
| `log_source: turn_log` | 用上了全量埋点（debug 完整） | ✅ 目标状态 |
| `log_source: telemetry` | 该 session 走了降级源（debug 为字段子集） | 服务是旧代码跑的 / 埋点缺失 → 重启服务后新批次即恢复 |
| `log_source: none` | 我方日志完全找不到该 session | 核对 xlsx 会话ID 与请求 session_id 是否一致；服务是否在评测时段内运行 |
| `shifted > 0` | 轮次号对不上、靠问句文本兜底匹配成功 | 一般无害（已正确对齐）；大量出现时核对双方轮次编号口径 |
| `text_mismatch > 0` | 轮次对位但问句文本不符（进兜底池） | 同上，看关联率是否受影响 |
| `missing_in_log > 0` | 对话里有轮次但日志缺（多为 guard 拦截轮/超时轮） | 少量属正常；大量出现检查服务超时配置（`http_server.batch_timeout_default`） |

**健康标准**：`by_log_source` 全为 `turn_log` 且 `turn_match_rate` 接近 100%。
对照：埋点前的历史批次只能到 telemetry 降级源（实测轮级关联约 33%，且无 guard/merge/card/facts 字段，step2 的规则信号与证据核验覆盖率会明显下降）。

---

## 6. 时延附录怎么读（report.md「附：时延分析」，含 Top 慢轮口径）

> 权威口径层：`examples/tsb_conv/turn_perf.py`（分位数/直方图/对账/模块统计一律经它，勿在别处另行计算）；
> 模块埋点：`examples/tsb_conv/perf_timing.py`（`timing_add`/`timed_await` → `meta["timing"][<模块>_ms/_calls]`）。
> 本节回答两个高频问题：**「总耗时从什么时候算到什么时候」「gap/repair/judge 各代表什么」**（以 20261028 批 Top1 慢轮 31.7s 为例）。

### 6.1 「总耗时」的起止点（三层耗时体系）

| 层 | 报告列（字段） | 从什么时候 → 到什么时候 |
|---|---|---|
| 整轮 | 总耗时（`duration_ms`） | 服务侧 `agent.handle()` 进入（收到该轮用户输入）→ 编排完成返回回复（`kare/core/agent.py:145-150`）。**不含** HTTP 传输与外部用户模拟器打字——外部端到端均值 44.2s vs 服务侧 43.2s，差值即打字时间 |
| 并行段 | guard / talker（`guard_ms`/`talker_ms`） | Guard（意图识别，4 路 LLM）与 Talker（应答编排）**并行启动、各自计时**（`agent.py:187-188`）→ `总耗时 ≈ max(guard, talker) + 残差`（对账残差见附录 §4，正常几十 ms） |
| 模块 | 主要模块（`meta["timing"]`） | Talker 内部各模块**每次 LLM/检索调用 await 前后的墙钟**，`timing_add` **累计**进 `<模块>_ms`，调用次数记 `<模块>_calls` |

### 6.2 模块耗时两条铁律

1. **是本轮累计值，不是单次调用耗时**：如 `judge 8.8s` 配 `judge_calls=2` = 初始判分 + 补检索后再判**两次**调用墙钟之和。看模块耗时先看 `*_calls`。
2. **并行段各计各的**：判分卡 ∥ gap 判定 ∥ 选择门、相关性 ∥ 幻觉，并行调用各自全额记账 → **Σ模块可大于整轮总耗时**（占比看分摊而非求和守恒）。

### 6.3 gap / repair / judge 及各模块含义

| 模块键 | 含义 | 时机与串并行关系 |
|---|---|---|
| **judge**（判分卡·弹药完备性判定） | LLM 对照检索知识+会话 facts，判断弹药够不够答当前问题（产出 `card`：is_complete/coverage/missing_prereq） | 主检索后；与 gap、选择门**并行**；补检索后有二次判分（rejudge），多次累计 |
| **gap**（反思检索 gap 判定） | LLM 把用户问题拆成要点、对照已有知识找**缺口**，缺则产出补检索 query/keywords（gap_evaluate_generate）；补检索后的复判（gap_complete）**同键累计** | 与判分卡**并行**飞出；主判分不完备才消费其结果，判完备则丢弃（计时照记＝浪费掉的工作量） |
| **repair**（断言核验与修复） | **仅在质检判坏（幻觉/离题）时触发**：回复拆断言→逐条判有据/切题→按判定最小删改重写→复检，不过则兜底话术 | **串行**追加在 生成+质检 之后；好 case 零开销（不触发不计时） |
| generate | 答案生成 LLM 调用（完备直答/策略出口生成） | 质检前 |
| quality | 质检：相关性+幻觉两路**并行**（一次墙钟） | 生成后；判坏才引出 repair |
| retrieval | 检索：主检索 + 每轮补检索（远程召回/复用缓存），累计 | 判分前 + 补检索循环 |
| selector | 知识选择门（判完备时对注入知识裁剪） | 与判分卡并行；判不完备就地取消 |
| facts_wait | Talker 等待 facts 后台任务（reasoner 抽取的已确认事实）汇合 | 判分前；暴露并行短板，不叠进 judge_ms |
| resolve / embed / merge / cancel_wait | 缺陷解决判定 / query 向量编码 / 老链路合并门 / 缓存分支收尾等待 | — |

### 6.4 实例：Top1 慢轮 31.7s 的时间线（seq 14 / turn 3，本批 20261028；报告附录 §5.1 自动生成同款）

真实 timing：retrieval 1.06s(2次) + facts_wait 0.97s + **judge 8.77s(2次)** + **gap 10.88s(2次)** + generate 3.60s + quality 2.05s + **repair 13.55s**（Σ=40.9s > 31.7s，并行段叠算属预期）：

```
guard 1.1s  ━━━━━━━━━━━━━━━━━━━━━ ┐ 并行，用户等慢的一路
talker 31.7s ─┬─ 主检索 1.06s → facts 汇合等待 0.97s
              ├─ [判分卡① ∥ gap要点拆解①]          ← 并行，各记各的
              ├─ 判分①不完备 → 按 gap① 的 query 补检索
              ├─ [二次判分② ∥ gap复判②] → 判完备    ← 又一对并行
              ├─ 生成 3.60s → 双质检 2.05s → 幻觉判坏（trigger=hallucination）
              └─ 断言修复 13.55s（keep 2 / delete 1，重写复检未过 → 兜底）
```

所以：**gap 10.9s = 首轮要点拆解 + 补检后复判 两次 LLM 调用之和**；judge 8.8s 同理是两次判分之和；repair 出现即该轮质检判坏过（时延与质量双信号）。这轮慢是「反思补检索循环 ×2 调用 + 判分 ×2 调用 + 修复链」全踩中。

### 6.5 常读陷阱

- 模块耗时先配 `*_calls` 看，别当单次调用耗时；
- Σ模块 > 总耗时属预期（§6.2 铁律 2），不是计时 bug；
- 判完备的轮 gap 也有计时（结果被丢弃）——记的是浪费掉的工作量；
- repair 只在质检判坏轮出现——它同时是质量坏味道信号；
- http 层超时轮 duration 未知（右删失），不计入分布，只在 timeouts 计数；
- Top 慢轮「主要模块」列只显示 ≥100ms 的模块、按耗时降序取 top3；
- **2026-10-28 修复前的历史 run**（≤`20261028_135324_ext`）：Top 慢轮表与 meta 的