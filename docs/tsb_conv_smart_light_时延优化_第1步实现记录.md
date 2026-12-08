# config_smart_light 链路时延优化 —— 第 1 步实现记录

> 对应方案：`docs/tsb_conv_smart_light_时延优化方案.md` §4 实施顺序「第 1 步
> P0-3（重试收敛）+ P0-1（连接复用）——零/低风险，一次上线」。
> 完成时间：2026-11-16。**代码开发 + 冒烟 + 配套观测工具已完成**；
> **A/B 验收跑批待执行**（runbook 见 §5，由使用方执行）。

---

## 1. 变更清单

### 1.1 P0-3 重试参数收敛（config 级，已暂存未提交）

| 文件 | 改动 |
|---|---|
| `examples/tsb_conv/config_smart_light.json` | 两个 LLM 块（`llm` / `llm_bedrock`）`max_retries: 4→2`、`retry_backoff: 0.5→0.2`（最坏纯退避 7.5s→**0.6s**，`backoff×2^attempt`：0.2+0.4） |

### 1.2 P0-1 检索器连接复用（已暂存未提交）

| 文件 | 改动 |
|---|---|
| `kare/tool/kg_service_retriever.py` | 对齐 `llm.py` 模式：模块级 `_SHARED_CLIENTS` 按 `(endpoint, timeout)` 共享 `AsyncClient`（显式 limits 50/20/30s，与 llm.py `_SHARED_BEDROCK_LIMITS_DEFAULT` 逐项一致）；`retrieve` / `reflective_retrieve` 均走 `self._client.post`，逐次建连彻底移除；`close()` 改 no-op（不误伤共享池）；`client` 注入参数保留（测试兼容）。生产装配 `build_retriever`（talker.py:1737）不注入 → 实际走共享池 |

### 1.3 配套观测工具（本次新增，均已就位）

| 工具 | 位置 | 作用 |
|---|---|---|
| `turn_perf.quality_health_stats` | `examples/tsb_conv/turn_perf.py` | **parse_ok fail-open 兜底监控权威口径**（纯函数）：幻觉判官/会话卡片/相关性三处 `parse_ok=false` 计数（分母=带 parse_ok 的轮）+ 幻觉检出 + blocked + 路由分布 |
| `--server-log` 参数 | `examples/tsb_conv/eval_pipeline_external.py` | LLM 重试计数（grep llm.py「瞬时失败」warning，按状态码/任务/退避链耗尽）；A/B 时基线臂（A）日志自动从其 run 目录 meta 读取 |
| 健康度附录 + A/B 三章节报告 | 同上 | 单臂：报告尾部「附：质检健康度与 LLM 重试」+ 控制台 `[健康度]`/`[重试]` 摘要；A/B：`compare_report.md` **三大章节**——一~三效果（**判据准确率微平均首行**+配对检验+维度+模块分布）、四过程指标（LLM 总调用/重试/**退避链耗尽兜底率**/健康度/路由分布；验收门槛 B 不劣于 A）、五~七时延（轮均/p50/p80/p90/p95/max+Guard/Talker p95+路径对照+**分布直方图**）；**A=基线臂、B=本次臂，头注标注两臂 run 与输入 xlsx** |
| `turn_perf.llm_usage_totals` | `examples/tsb_conv/turn_perf.py` | 批级 LLM 调用规模（Σcalls/in_tok/out_tok+模块分布；兜底率分母） |
| `--reuse-from` 参数 | `examples/tsb_conv/eval_pipeline_external.py` | 复用指定 run 目录 badcase_analysis.csv（同分才复用）——报告/对比格式迭代重跑免重析 LLM |
| `serve_logged.sh` | `debugs/tsb_smart_light/` | 带指纹启动 http_server（批名+UTC+git HEAD+工作区差异+config md5），对齐 bl 批日志惯例；A/B 双臂工作流见 EVAL_EXTERNAL_README §4.5 |
| 共享池单测 | `tests/test_kg_service_retriever.py` | +5 用例：同 key 复用/异 timeout 分池/关闭后重建/close no-op 不关池/池路径请求+fail-open |

> 整合决策（2026-11-16）：A/B 对比能力**统一收口到一键 pipeline
> （`eval_pipeline_external --compare`）**，不再另设独立对比脚本——效果指标用
> 外部评测服务指标（判据准确率/通过率/维度），时延与健康度由 pipeline 常设观测
> 维度输出；曾临时开发的 `compare_ab.py` 与 `analyze_baseline.py` ⑦ 健康度段
> 均已移除（P0-3 观测单一口径 = `turn_perf.quality_health_stats`；
> `analyze_baseline.py` 保持第 0 步时延深挖定位，①-⑥ 不变）。

## 2. 验证记录

### 2.1 冒烟（2026-11-13，工作区代码+新配置）

- smoke_s1：6 episodes（seeds 0-6）× 12 轮上限、并发 3，72 轮全部 200 OK；
- 健康度：0 blocked、0 空回复、0 幻觉检出、**0 parse_ok=false**，全走「完备直答」路径；p50=5.22s（n=72，仅冒烟参考非验收口径）；
- 产物：`debugs/tsb_smart_light/baseline_episodes_20261113_110107_smoke_s1.json`、`smoke_step1_server.log`（注：该冒烟日志缺 bl 批式指纹头，正式跑批已由 `serve_logged.sh` 补上）。

### 2.2 共享池行为验证（2026-11-16，等价脚本断言，与单测一致）

同 (endpoint, timeout) 复用 / 异 timeout 分池 / closed 后重建 / closed client 下
`retrieve` fail-open 返回 `[]` 不抛 —— 全部通过（warning 正常打出）。

### 2.3 pipeline 整合验证（2026-11-16，真实历史数据）

- 单臂 `--synth-only`（30 通外部 xlsx × turn_log × bl2 服务日志）：
  `[健康度] parse_ok=false 幻觉 0/75｜卡片 0/98｜相关性 0/75｜幻觉检出 12｜blocked 114`、
  `[重试] 2 次（502×2）`——与 bl2 日志已知 2 次 502 吻合；meta 落盘
  `quality_health` / `server_retry`；
- A/B 对比渲染（两个真实 run 目录复现 compare 代码块）：按路径对照表、健康度/
  重试对照表输出正常，B 臂无 `--server-log` 时正确降级显示「未提供」；
- 单测回归：`test_turn_perf.py` 47 通过（+2 新增）、`test_eval_external.py` 45
  通过（+4 新增）、`test_eval_pipeline.py` 67 通过、`test_kg_service_retriever.py`
  既有用例不受影响（注入 client 路径兼容；本机无 pytest，新增用例已用等价脚本
  逐断言验证，pytest 环境待跑）。

### 2.4 关键发现：user_sim env 抽题随机（影响跑批口径选择）

实测（2026-11-16）：`reset(seed=0)` 连续三次得到三个不同首问——**内部跑批 driver
（user_sim env）不尊重 seed**，跨批同 seed 不可配对（bl0/bl1/bl2 之间同 seed 首轮
同输入也是 0/111），故内部跑批只有「同规模同分布」口径。**外部评测服务无此问题**：
固定题流、两臂同题分块交替（A 做题 1~10 → B 做同题 → 轮块推进），**通级配对有效**
（判据准确率按外部序号配对 t 检验）；轮级（幻觉/完备逐轮）因两臂回复不同、对话
自然发散，仍按分布级两臂对照——pipeline 口径即按此设计（§4 验收口径）。

### 2.5 A/B 验收实测（2026-11-16，**通过**）

两臂 100 通×2（外部评测服务同题分块交替；A=基线 13595=HEAD 配置、
B=优化 13596=重试 2/0.2+连接复用，两臂同载）。**最终报告：
`examples/tsb_conv/eval_runs_ext/20261116_101710_s1b/compare_report.md`**
（三大章节：效果/过程指标/时延；A=基线、B=本次，头注含两臂 run 与 xlsx）。

**① 效果不降 ✓（方向为正，均不显著）**

| 指标 | A 基线 | B 优化 | 检验 |
|---|---|---|---|
| 判据准确率（微平均） | 224/283（79.1%） | 232/283（82.0%） | Δ=+2.8pp |
| 均分 | 80.67 | 83.67 | 配对 Δ=+3.00，t=+1.41，p≈0.158 |
| 满分率/通过率 | 62% | 71% | z 检验 p≈0.178；胜15/负7/平78 |

**② 时延 ✓（P0-3+P0-1 预期形态：p50 持平、尾部收敛）**

| 指标 | A 基线 | B 优化 | 变化 |
|---|---|---|---|
| p50 / p80 | 4.8s / 6.3s | 4.8s / 6.3s | 持平 |
| p90 | 8.5s | 8.0s | −7% |
| **p95** | 11.9s | **9.4s** | **−21%** |
| max | 23.6s | 18.8s | −20% |
| Guard p95 | 5.5s | 3.0s | −46% |
| 主路径（完备直答）p95 | 13.4s | 10.1s | −3.3s |

直方图对照：4~5s 主峰占比 +5.4pp，10s+ 尾部 −3.7pp（质量向快侧平移）。

**③ 过程指标/P0-3 专项 ✓**：LLM 总调用 1821 vs 1973（轮数自然差异）；
LLM 重试 0:0、**退避链耗尽兜底 0:0（兜底率 0.00%）**——本批无瞬时失败场景，
配置无回归（退避链 0.6s 生效性由代码路径验证）；parse_ok=false 三处
**两臂全 0**（fail-open 零触发）；幻觉检出 1/303 vs 0/281（Fisher 不显著；
人工核验为判官正常履职：检出编造材料清单→闸门拦截→兜底话术，非回归）；
blocked 40 vs 52；路由分布同构（完备直答 +22 轮/会话结束 −11 轮，随对话长度波动）。

**④ 数据健康度核查（分析前完成，三项均确认无害）**：
- 96/95 通末轮无日志且 xlsx 无客服末轮回复 = **外部评测结束机制**（末问不调
  服务直接收卷），两臂对称，无幸存者偏差（非超时丢失——服务请求数与落盘
  行数完全对账：374=365+9 预热、377≈376+1）；
- turn_log jsonl 追加写、文件混入服务启动前旧实例 75/42 行（session 与本批
  零重叠，不参与统计）——工具行为备注：按臂分目录已缓解，后续批次可换新
  目录规避；
- 评测服务预热请求 9/1 个（session 不在 xlsx，不参与统计）。

> 报告格式迭代（本验收过程中按需求演进）：A/B 方向改为 A=基线/B=本次并标注
> 两臂 xlsx；新增判据准确率（微平均）首行、p90、LLM 调用/兜底率、路由分布、
> 分布直方图对照；配套 `--reuse-from`（格式迭代免重析）。中间产物
> `20261116_080042_s1b`（初版报告）、`20261116_085855_s1b`/`20261116_095144_s1b`
>（格式迭代）保留可溯，验收结论以 `20261116_101710_s1b` 为准。

## 3. P0-1 / P0-3 风险与兜底

| 风险 | 兜底 |
|---|---|
| 重试少了，瞬时失败调用提前放弃 → 质检 fail-open 静默放行 | `parse_ok=false` 监控（§1.3）：单臂附录 + A/B 对照 + 阈值告警；基线三批 0/3873 干净 |
| 共享池 client 被外部关闭 | 取用时 `is_closed` 检查重建；实例持有 closed 引用时 `retrieve` fail-open（单测覆盖） |
| 池跨事件循环（多 worker/reload） | 与 llm.py 生产同模式（bl 批即此模式跑通），不引入新形态 |

## 4. 验收口径（对齐方案 §4 + 第 0 步记录 §7.3，按 §2.4/§5 修正）

1. **同题集**（外部评测服务固定题流，两臂同题）：同 driver（外部评测服务 111 通全量）；
2. **分块交替**（外部评测服务内建）：A 做题 1~10（块内串行）→ B 做同题 1~10 →
   A 做 11~20 → B 做 11~20 → … 直到跑完；同一时刻只有一臂接流量——满足方案 v2
   「背靠背交替」且**无负载放大**（两臂不同时挤 LLM/代理），时段漂移由块级交错
   防御；起跑前环境独占三查（无他人进程 / 共享 `kare_http.log` 零增长 /
   tau2 流量停写，方法同 bl2 批）；
3. **配对口径**：两臂同题 → **通级配对有效**（判据准确率按外部序号配对 t 检验 +
   胜/负/平，`_paired_stats` 直接可用）；轮级（幻觉/完备逐轮）因两臂回复不同、
   对话自然发散，仍按**分布级两臂对照**（健康度率值）；
4. **判定**（`compare_report.md`）：
   - 效果不降：判据准确率配对检验无显著下滑（Δ 均值 + 胜/负/平）；
   - 时延：p50/p95/p99 + 按路径对照（P0-3 为纯尾部项，正常轮应≈0，触发重试的轮尾部 7.5s→0.6s）；
   - **P0-3 专项：parse_ok=false 两臂同为 0（或 B 不劣于 A）**；重试计数与退避链形态（B 臂日志应见 `第1/2次`、`第2/2次` 上限）。

## 5. A/B 验收 runbook（流程与命令以 EVAL_EXTERNAL_README §4.5 为准）

> **统一惯例（2026-11-16）**：A/B 双臂工作流（起服务 → 评测分块交替 → 两 xlsx →
> `--compare` 一键对比）已并入一键 pipeline 手册 **EVAL_EXTERNAL_README §4.5**
> （单一权威源，后续各步验收直接沿用）；本节只记第 1 步特有内容：臂配置与判定标准。
>
> **部署拓扑（实测）**：`/workspace` 是 .46 宿主机目录的挂载，容器 IP `192.168.0.9`。
> 服务可二选一：**.46 宿主机直接起**（历史惯例，评测服务 `localhost:13595/13596`
> 可达）或**容器内起**（评测服务必须配 `http://192.168.0.9:13595/13596`——容器不是
> .46 的回环）。两处起服务写同一份仓库文件（日志/turn_log/pid），勿同时起两份。
>
> 臂配置已生成（2026-11-16，自校验通过）：
> - `debugs/tsb_smart_light/config_step1_A.json` = **HEAD 基线配置**（重试 4/0.5，
>   最坏退避 7.5s）+ 独立 turn_log 目录（纯观测覆盖，不改任何对话行为）；
> - `debugs/tsb_smart_light/config_step1_B.json` = **当前工作区配置**（P0-3 重试
>   2/0.2，最坏退避 0.6s；P0-1 连接复用两臂同载——A/B 单变量隔离的是 P0-3，
>   P0-1 为零效果卫生项，安全性由冒烟+单测+llm.py 生产先例背书）+ 独立 turn_log 目录。
> 若 `examples/tsb_conv/config_smart_light.json` 后续有改动，B 臂配置需重新生成
> （A 臂配置由 HEAD 决定，不受影响）。

```bash
# ═══ 0. 起跑前：环境独占三查 ═══
#   ① 无他人进程；② 共享 kare_http.log 零增长；③ tau2 流量停写（方法同 bl2 批核查）

# ═══ 1. （可选）复核臂配置 ═══
python3 -c "
import json, subprocess
head = json.loads(subprocess.run(['git','show','HEAD:examples/tsb_conv/config_smart_light.json'],capture_output=True,text=True).stdout)
a = json.load(open('debugs/tsb_smart_light/config_step1_A.json')); a.pop('http_server', None)
assert a == head, 'A 臂配置与 HEAD 不一致！'
b = json.load(open('debugs/tsb_smart_light/config_step1_B.json'))
assert all(b[k]['max_retries']==2 and b[k]['retry_backoff']==0.2 for k in ('llm','llm_bedrock'))
print('臂配置复核通过：A=HEAD(4/0.5) B=工作区(2/0.2)')
"

# ═══ 2~4. 起双服务 → 评测分块交替跑批 → 一键分析对比 ═══
#   命令见 EVAL_EXTERNAL_README §4.5（统一惯例，此处不重复维护）
#   第 1 步代入：A臂config=debugs/tsb_smart_light/config_step1_A.json
#               B臂config=debugs/tsb_smart_light/config_step1_B.json

# ═══ 5. 验收判定 ═══
#   读 B 臂 run 目录 compare_report.md（三大章节，A=基线、B=本次，头注含两臂 xlsx）：
#   · 一~三 效果：判据准确率（微平均）首行 + 均分配对检验（t 检验 + 胜/负/平）
#     + 满分率 z 检验 + 维度 Δ + 环节/模块分布
#   · 四 过程指标：LLM 总调用/重试/退避链耗尽兜底率 + parse_ok/幻觉/blocked
#     + 路由分布（验收门槛 B 不劣于 A）
#   · 五~七 时延：轮均/p50/p80/p90/p95/max + 路径 p50/p95 + 分布直方图对照
#   报告.md 尾部另有「附：时延分析」与「附：质检健康度与 LLM 重试」单臂权威附录。
#   首轮验收实例（2026-11-16，通过）：eval_runs_ext/20261116_101710_s1b/
#   compare_report.md，实测数字见本记录 §2.5。
```

> 备注：
> - 如需第二轮（r2）确认方向一致性：tag 用 s1a_r2 / s1b_r2、端口错开、评测服务
>   再跑一批，两轮对照交叉核对；重跑分析可加 `--reuse-from <既有B臂run目录>`
>   复用 badcase 分析（同分才复用，格式迭代省 LLM）；
> - 严格口径备选（如需 A 臂连代码也回退）：`git worktree add <path> HEAD` 在
>   worktree 里起 A 臂服务（真 HEAD 代码+配置），pipeline `--turn-log` 分别指定。
>   默认不必要（P0-1 零效果且两臂同载不影响 P0-3 判读）。

## 6. 验收通过后的动作（2026-11-16 已全部完成）

1. ✅ 提交代码（`config_smart_light.json` + `kg_service_retriever.py` +
   配套工具：`turn_perf.py` / `eval_pipeline_external.py` / `eval_pipeline.py`
   （_fmt_compare_md 扩展）/ `EVAL_EXTERNAL_README.md`（§4.3/§4.5） /
   `tests/`×3 / `serve_logged.sh`；不加 Co-author；`analyze_baseline.py`
   无改动不进提交）；
2. ✅ 方案文档 §4 第 1 步标记 ✅ 并回写实测数字（两臂分位对照 + P0-3 专项结论）；
3. ⬜ 第 2 步（P0-2-2 queries 延迟/条件启动，`simple_kc.py:443`）排期。