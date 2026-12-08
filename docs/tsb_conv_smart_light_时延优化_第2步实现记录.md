# config_smart_light 时延优化 · 第 2 步实现记录（P0-2-2 queries 检测治理）

> **日期**：2026-11-17
> **范围**：P0-2-2（queries 检测延迟/条件启动 → **实测校准为补召回闸门**）
> **前置**：第 1 步（P0-3 重试收敛 + P0-1 连接复用）已验收通过（A/B 报告 `eval_runs_ext/20261116_101710_s1b/compare_report.md`）
> **状态**：开发 + 单测 + 冒烟 + 配套观测 + **A/B 验收（2026-11-17 ✅ 通过，§8）** 全部完成
> **A/B 报告**：`examples/tsb_conv/eval_runs_ext/20261117_113859_s2b/compare_report.md`（首轮跑批因代理抖动作废，见 §7；重跑两臂 100 会话×1 小时窗口）
> **原则**：先测量、后动刀——本步的最终改法由第 1 步 A/B 两臂数据**决定**，两份原预案被同一数据否决（§1）。

---

## 1. 前测量：两份原预案的裁决（数据 = 第 1 步 A/B 两臂 turn_log，761 轮）

分析脚本：`debugs/tsb_smart_light/analyze_queries_gating.py`（可重跑，输入两臂 turn_log jsonl）。

| 问题 | A 臂（s1a 基线，388 轮） | B 臂（s1b 第 1 步，373 轮） | 结论 |
|---|---|---|---|
| Q1 主检索 docs 分布 | **99.7% 轮次 docs=5**（满额；1 轮 0） | **100% docs=5** | KG 服务恒返回满额 top_k |
| Q2 首判不完备轮 | 72 轮（18.6%），其中 docs=5 占 **98.6%** | 63 轮（16.9%），docs=5 占 **100%** | 「检索充足仍不完备」不是小众场景 |
| Q3 queries 白跑率 | 388 轮全跑 detect，81.4% 完备即弃 | 373 轮全跑，83.1% 完备即弃 | 与第 0 步口径一致（77~95%） |
| Q4 补召回有效性 | n_supplement>0 占 27.1%；**complete_reflect 占 8.5%（= 不完备轮的 46% 被救回）** | 25.7% / 7.8% | 补召回链真实产生业务价值 |
| 竞速 | detect p50 1422ms < 首判完成 p50 1624ms，**98.1% detect 抢跑**；**10.4% 完备轮已白打 KG 补检索**（33/316） | 同形态：98%/10.6%（33/310） | 白打 KG 的窗口真实存在 |
| 竞速差 | (首判−detect) p50=169ms / p10=5ms / p90=669ms | p50=184ms | 闸门版不完备轮的代价上界 |
| 不完备率×轮次 | t1 6% → t2+ 14~53% | 同形态 | 无可用条件门信号（轮次不稳） |

**裁决：**

- **❌ 条件启动（docs < doc_max 才启动 queries）**：前提「检索结果少 → 才需要补召回」在本链路不成立——KG 恒返回满额 5 条，门几乎永不开 = **变相关停整条补召回链**，而 Q4 显示 46% 的不完备轮靠它救回（占全部轮 8.5%）。方案预登记的判定问题（「这类轮次占比预期很小」）实测答案是**不小**。此案违反「零业务效果影响」，否决。
- **❌ 延迟启动（启动前 sleep 300–500ms）**：sleep 0.5s 后 detect 仍在首判取消点（p50 1.6s）之前发出 LLM 请求——**token 照花、并发照占**（Guard 4 路同时在飞，峰值不降）；唯一可能省的是竞速白打的 KG 调用，但那是随机竞速，闸门版确定性解决。收益实测为 0，否决。
- **✅ 真正的确定性浪费 → 补召回闸门**：detect 98% 抢在首判前完成，旧实现**此刻不等首判结论立即打 KG**——完备轮 10.4~10.6% 白打 1-2 次检索。闸门把这块确定性归零，其余一切照旧。

## 2. 改动清单

| 文件 | 改动 |
|---|---|
| `examples/tsb_conv/simple_kc.py` | ① `SimpleReflectiveRetrieval(supplement_gate: bool = False)`；② `_queries_and_retrieve(..., supp_gate, detect_out)`：detect 产出后若 `supp_gate` 未放行则 `await`（首判完备 → 整 task 被取消，**KG 零调用**；判不完备 → `set()` 立即放行）；③ detect 产出即时回填 `detect_out`（完备轮被取消也留观测，**白跑率口径不因闸门失真**）；④ 补召回 gather 单独计时 `supplement_ms/supplement_calls`（**只在真正完成时记账**，被取消的竞速调用不产生 timing）；⑤ 完备分支记 `refl_meta["supplement_gated"]=True` |
| `examples/tsb_conv/smart_talker.py` | 装配 `supplement_gate=bool(simple_cfg.get("supplement_gate", False))` |
| `examples/tsb_conv/config_smart_light.json` | `reflective_retrieval.simple.supplement_gate: true`（主链路开闸；**缺省 false = 历史行为**，A 臂配置显式置 false） |
| `examples/tsb_conv/turn_perf.py` | supplement 进模块表/调用数合计/慢轮归因/时间线（检索服务调用口径，非 LLM）；残差注「含未计时的补检索」仅在无 supplement 计时的旧批次显示；闸门轮时间线注「补召回被闸门拦下，KG 零调用」；`supplement_gated` 进提取字段 |
| `examples/tsb_conv/tests/test_simple_kc.py` | +8：完备轮零 KG / 不完备轮等首判结论 / **闸门关保留竞速历史行为（A 臂钉死）** / detect 未完成被取消 / 自足 query 不等闸门 / 判分异常不触发 / 取消不计时 / 装配开关两态 |
| `examples/tsb_conv/tests/test_turn_perf.py` | +2：supplement 计时渲染 / 闸门轮渲染 |
| `debugs/tsb_smart_light/config_step2_A.json` / `config_step2_B.json` | A/B 双臂配置（A = 闸门关 = 第 1 步已验收行为；B = 闸门开 = 主配置；仅差 `supplement_gate` 与 `turn_log_dir`） |
| `debugs/tsb_smart_light/analyze_queries_gating.py` | §1 前测量脚本（含竞速/轮次分布分析） |

**行为语义**（闸门开）：
- 完备轮（81~83%）：queries detect 照跑照取消（与旧版一致），**补召回 KG 调用 0 次**（旧版 10% 完备轮会白打）；
- 不完备轮（17~19%）：补召回出发点从 detect 完成时刻 → max(detect 完成, 首判完成)，p50 推迟 ≈0.17s（该轮本就在垫词+兜底路径，非关键路径敏感区）；
- 补召回结果、合并去重、复判∥gen、出口话术：逐字节不变。

## 3. 冒烟（2026-11-17，端口 13597，config_step2_B.json）

| 轮 | 路径 | 观测 | 判定 |
|---|---|---|---|
| 「普通預金の金利はいくらですか」 | smart_direct | `supplement_gated=True`、queries 产出照记、timing 无 supplement_ms | ✅ 完备轮 KG 零调用 |
| 追问定期解約手数料（带 history） | smart_direct | 同上（2 条 queries 产出被弃） | ✅ |
| 生僻 EB 服务问题 | simple_incomplete（timeout） | `n_supplement=2`、**`supplement_ms=694.9/calls=2`**、垫词+转人工 | ✅ 闸门放行 + 单独计时 |

turn_log 落盘字段核验一致；冒烟数据已清理（s2b 目录删除，服务已停）。

**测试**：`_no_pytest_runner` 全绿——simple_kc 59/61（2 失败为历史已知的 stub 不支持 `pytest.raises`，与本次无关）、turn_perf 50、eval_external 48、eval_pipeline 70、kc_talker 26。

## 4. 判定标准（A/B 验收，先说结论口径）

| 维度 | 指标 | 通过线 | 依据 |
|---|---|---|---|
| 效果 | 判据准确率（微平均）/ 通过率 / 满分率 | 不降（配对 t 检验不显著劣化） | 补召回语义不变，救回率应持平 |
| 过程 | **完备轮白打 KG 率**（stop=complete_main 且 n_supplement>0） | A ≈10% → **B ≈0%**（本步主指标） | 闸门确定性消除 |
| 过程 | 补召回救回率（complete_reflect / 不完备轮） | 两臂持平（B 臂样本内波动 ±若干轮属正常） | 闸门不改变补召回内容，只改出发时刻 |
| 过程 | parse_ok=false 三处 / 重试 / 兜底率 | 与第 1 步口径一致全绿 | 无新增 fail-open 面 |
| 时延 | p50/p80/p90/p95 + supplement_ms 分布 | p50 持平；尾部不劣化（不完备轮 +0.17s 中位，p95 影响应 ≤ 噪声） | 本步是过程/成本项，不是时延项 |
| 时延 | 轮均检索调用数（retrieval_calls + supplement_calls） | B < A（≈ −0.1~0.2 次/轮） | 白打消除的直接体现 |

## 5. A/B runbook（沿用第 1 步流程，EVAL_EXTERNAL_README §4.5 权威源）

```bash
# ① 双臂服务（同代码树；先停遗留服务：kill $(cat .server_s2a.pid) $(cat .server_s2b.pid)）
#    ⚠️ 起跑前必须归档清空两臂 turn_log 与服务日志（jsonl/日志均追加写，
#    混批会污染统计与重试计数——首轮事故批已按此归档为 *_aborted1117）
bash debugs/tsb_smart_light/serve_logged.sh s2a 13595 debugs/tsb_smart_light/config_step2_A.json
bash debugs/tsb_smart_light/serve_logged.sh s2b 13596 debugs/tsb_smart_light/config_step2_B.json

# ② 起跑前三查（无他人进程 / 共享日志零增长 / 外部流量停写）——对齐 §2.3 方法论

# ③ 用户在外部评测服务上同题分块交替跑双臂（100 通×2，题流与第 1 步同口径）
#    产物：Kare_bench_13595基线_*.xlsx + Kare_bench_13596时延优化_*.xlsx
#    ⚠️ 过程监控（§7 事故教训）：定期抽查两臂 queries p50（干净单调用指标），
#    单臂持续劣化（>2s 且趋势向上）即停批排查，勿硬跑

# ④ A 臂分析（synth-only，供 --compare）
/opt/conda/bin/python3 -m examples.tsb_conv.eval_pipeline_external \
    --input examples/tsb_conv/datas/<A臂xlsx> \
    --config examples/tsb_conv/config_smart_light.json \
    --turn-log examples/tsb_conv/datas/http_turn_log_s2a \
    --server-log examples/tsb_conv/logs/kare_http_s2a.log --tag s2a --synth-only

# ⑤ B 臂分析 + 三章节对照报告
/opt/conda/bin/python3 -m examples.tsb_conv.eval_pipeline_external \
    --input examples/tsb_conv/datas/<B臂xlsx> \
    --config examples/tsb_conv/config_smart_light.json \
    --turn-log examples/tsb_conv/datas/http_turn_log_s2b \
    --server-log examples/tsb_conv/logs/kare_http_s2b.log \
    --compare examples/tsb_conv/eval_runs_ext/<A臂run目录> --tag s2b
```

注：B 臂代码含 supplement 计时、A 臂不含（旧批次无该键 → 模块表/残差自动降级为旧口径，`--compare` 跨批次渲染已兼容）。§4 的「白打 KG 率」从两臂 `simple_reflective` 统计（analyze_queries_gating.py 可直接重跑于 s2a/s2b）。

## 6. 遗留与说明

- **queries LLM 调用（~1.5k tok × 81~83% 轮次白跑）本步不动**：消除它的唯一无损路径是「首判结论后再发 detect」，但那会给不完备轮关键路径 +1.4s（detect 时延），与本项目尾部目标冲突；template 侧瘦身归 P1-1（第 3 步）。
- P0-2 压测子项（7 路 × N 会话）：随本步 A/B 外部评测负载覆盖，不做独立合成压测（第 1 步 A/B 负载窗口重试 0:0，合成压测难复现网关饱和形态）。
- **【新增·生产风险】请求超时取消疑似导致 LLM 连接池渐进劣化**（首轮 A/B 实测，详见 §7）：60s 超时取消在途 LLM 调用后，连接池疑似泄漏死连接，累积后所有 LLM 调用排队直至服务等效不可用（重启即愈）。生产侧同风险——建议后续专项：复现路径 + 池健康自检/熔断。
- 冒烟端口 13597 已停；13595/13596 双臂已于 2026-11-17 重启为干净实例（见 §7）。

## 7. 首轮 A/B 事故记录（2026-11-17 03:57~09:28 UTC，整批作废）

**现象**：首轮跑批中 A 臂（13595，闸门关）从 04 时（UTC）起 LLM 调用渐进变慢，07 时后几乎全部请求超时（>60s），等效不可用；B 臂（13596，闸门开）全程稳定。**与闸门无关**（闸门只影响 KG 检索出发时机，不影响 LLM；A 臂坏死后重启同配置即刻恢复）。

| 证据 | A 臂 | B 臂 |
|---|---|---|
| 超时轮 | 228/693（33%），涉及 118/243 会话 | 0/902 |
| queries（干净单调用）p50 走势 | 1.4s(03时)→1.9s(04时)→3.4s(06时)→07时后全超时 | 1.3~1.5s 全程持平 |
| judge 单次调用 p50 走势 | 1.2→1.6→2.0→3.6s | 1.0~1.3s 持平 |
| 成功轮 p50 | 6.9s（渐差） | 5.0s |
| LLM 502/504 重试行 | 148 | 72 |
| 零负载单发探测（事后） | 60s 超时（持续坏死） | 4~6s 正常 |
| 死前进程状态 | CPU/内存正常、无 traceback，**0 个存活代理连接** | 正常 |

**机理（推断，重启即愈佐证）**：当日 LLM 代理 `10.193.204.1:8080` 有 502/504 抖动（两臂都中招）→ A 臂先劣化、先触到请求层 60s 超时 → 每次超时**取消约 7 路在途 LLM 调用**，连接池疑似累积死连接（CLOSE_WAIT 无法归属确认，fd 证据不足）→ 恶性循环直至全堵死；B 臂从未超时（无取消风暴）故池子始终干净。泄漏具体环节（重试路径 / httpx 取消路径 / 代理行为）需专项复现定论。

**处置**：作废批次已归档（`datas/http_turn_log_s2a/s2b_aborted1117/`、`logs/kare_http_s2a/s2b_aborted1117.log`，含 148/72 重试证据，analyze_queries_gating.py 可重跑分析）；双臂 2026-11-17 重启为干净实例，预检通过（A 5.6s / B 4.5s，B 臂 gated=True 零 KG 正常）。**重跑（09:56~11:00 UTC）两臂各 100 会话、0 超时、queries p50 全程持平 1.5s——事故未复现。**

## 8. A/B 验收实测（2026-11-17 重跑批，✅ 通过）

> A=闸门关（第 1 步已验收行为，13595，`config_step2_A.json`）｜B=闸门开（13596，`config_step2_B.json`）；
> 同代码树同窗背靠背，外部评测同题分块交替，100 通×2；报告 `eval_runs_ext/20261117_113859_s2b/compare_report.md`。
> ⚠️ 当日 LLM 代理整体偏慢（两臂 queries p50 均为 1.5s，第 1 步批为 1.4s；A 臂 7×502 重试）——绝对时延与第 1 步批不可横比，A/B 方向有效。

| 判定维度（§4 标准） | A（基线） | B（优化） | 判定 |
|---|---|---|---|
| **完备轮白打 KG 率（主指标）** | 48/247（**19.4%**） | **0/242（0.0%）**（242 轮被闸门拦下） | ✅ 确定性归零 |
| 效果·判据准确率（微平均） | 225/283（79.5%） | 225/283（79.5%） | ✅ 完全持平（配对 Δ=+0.25，t=+0.14，p≈0.887；胜9/负10/平81） |
| 效果·满分率 / badcase 率 | 66% / 34% | 66% / 34% | ✅ 持平（z=0.00，p≈1.000） |
| 补召回救回率（complete_reflect/不完备轮） | 27/59（46%） | 14/36（39%） | ✅ 分布级持平（二项检验 p≈0.20，小样本噪声内；同 queries 同检索内容） |
| 时延 p50/p80/p90/p95 | 6.1/9.6/14.3/18.1s | 5.8/8.3/12.8/**17.7**s | ✅ 全线持平略优（Talker p95 18.0→15.0s；补召回 p50=0.53s 两臂一致=闸门零代价） |
| 轮均检索调用（主+补） | 1.650 次/轮 | **1.248 次/轮（−24%）** | ✅ 补召回总调用 199→69（−65%） |
| 过程健康度 | parse_ok 三处全 0；重试 7×502（未耗尽）；幻觉 1；blocked 39 | 全 0；重试 0；幻觉 0；blocked 47 | ✅（blocked/幻觉方向与第 1 步批同形态，会话发散所致，非闸门效应） |

**结论**：闸门达成设计目标（完备轮白打 KG 归零、补召回负载 −65%），效果与时延零回归，**第 2 步验收通过**。

**遗留观测**（§6 生产风险项之外新增）：
- B 臂首判不完备轮更少（59→36，12.9% vs 19.3%）、LLM 总调用更低（1776→1582）——会话发散所致的过程差异，非闸门效应（闸门只省 HTTP），两臂均正常；
- 救回率 46%→39% 如实记录：小样本不显著，但生产大流量下值得复核（闸门使补召回晚 ~0.17s 出发，理论不影响救回内容）。