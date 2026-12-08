# config_smart_light 时延优化 · 第 5 步实现记录（关闭生成后在线质检）

> **日期**：2026-11-19
> **范围**：生成模块后的在线质检整体下线——相关性判官（答非所问）+ 幻觉判官 + 断言修复链（含兜底路径）三开关关闭；**知识完备性判分（首判）经依赖分析后保留**（§2）
> **前置**：第 3 步（P1-1 模板瘦身）已验收通过（A/B 报告 `eval_runs_ext/20261119_030527_s3b/compare_report.md`）
> **状态**：依赖分析 + 开发 + 单测 + 冒烟 + **A/B 验收 × 2 批（2026-11-19 ✅ 通过，§6）** 全部完成，主配置已切换
> **A/B 报告**：`eval_runs_ext/20261119_082805_s5b/compare_report.md`（批 1）、`eval_runs_ext/20261119_094353_s5b/compare_report.md`（批 2 复批）
> **动机**：质检器精度不高——幻觉检出长期近零（历史批 0~1/290+）、相关性判坏多为断言级复核推翻（skip 不改答案）；双质检串行在生成后（p50 ~1.0s / p95 ~2.7s 每轮必付），判坏轮再追加修链（p50 ~3.0s 尾长）。关闭换取时延且预期不损效果。

---

## 1. 决策依据：质检 apparatus 的实测行为（11-19 批，生产状态 336 轮）

| 观测 | 数值 | 含义 |
|---|---|---|
| 质检段时延（每完备直答轮必付） | p50 1031ms / p90 1507ms / p95 2657ms / max 10.4s | 串行在生成后、返回前——纯时延成本 |
| 修链触发（判坏才触发） | 12/336 轮（3.6%），repair p50 2983ms / max 5906ms | 尾长主源 |
| 修链实际改答案 | 2/336（重写过检），10/12 为 `mode=skip, gate=no_off_topic`（断言级复核推翻粗判，原样返回） | 质检对输出的净影响 ~0.6% 轮 |
| 幻觉检出 | 0/304（批 2 A 臂 1/269） | 判官近乎不触发 |
| quality_ok=False | 不拦截——答案照常返回（`agent.py` 无阻断路径；blocked 为 Guard 短路口径） | 质检只标注 + 触发修链，非闸门 |

结论：该链路下质检是「高时延、低触发、近零输出影响」的旁路标注器——关闭的机制风险面极小（仅 2/336 轮的重写消失）。

## 2. 知识完备性质检（首判）依赖分析——**保留，不可关**

代码级排查（`simple_kc.py` / `talker.py` / `smart_talker.py`）+ 11-19 批实测：

| 依赖环节 | 位置 | 关掉首判的后果 |
|---|---|---|
| **完备/不完备分支路由** | `talker.py:530`（`card.is_complete`） | 判分器 None → **每轮直答**：知识不足时不再走澄清/转人工出口，硬答——与本步关幻觉闸门叠加，前后两道防线同时拆除，抗幻觉考题（库外硬答）直接失分 |
| **补召回闸门触发**（第 2 步验收机制） | `simple_kc.py`（补检索 HTTP 等 `首判不完备` 才放行；完备则 queries task 取消、KG 零调用） | `stop="no_judge"`、queries task 直接丢弃 → **补召回整体死亡** |
| **复判救回路径** | 合并集复判完备才走正常生成 | 11-19 批 58 轮首判不完备，28 轮（48%）被救回——全靠复判 |
| 知识复用缓存写门槛 | `_respond_complete` 完备分支才写（写不完备轮知识会污染缓存） | 结构性依赖；本 config `available_semantic_cache=[]` 该缓存未启用（休眠） |
| 知识选择门触发点 | 判分卡旁、判完备才收 selection | 休眠依赖（`enable_knowledge_select=false`） |
| 观测口径 | 完备率/救回率/分桶归因读 `meta["card"]`/`meta["simple_reflective"]` | 指标消失 |

实测负载（11-19 批 336 轮）：17.3% 轮由首判送入补召回链（28 轮救回 + 30 轮诚实拒答），`judge_ms` p50 ~1.06s。**首判是主干路由器而非旁路标注器，~1.06s 买的是整个不完备安全网——保留。**

## 3. 改动清单

| 文件 | 改动 |
|---|---|
| `examples/tsb_conv/quality.py` | `create_quality_judges` 新增 `quality.enable_relevance` 开关（缺省 true，其他 config 零影响；false → `(kc, None)`，只关相关性判官，KC 不受影响）+ 未装配时启动日志一行 |
| `examples/tsb_conv/config_smart_light.json` | `quality.enable_relevance/hallucination/claim_support` 三开关置 false（`enable_claim_repair` 留 true 但随 claim_support=None 失效） |
| `examples/tsb_conv/tests/test_quality_factory_switch.py` | 新增 4 用例：缺省双装配 / 只关相关性 / 显式开 / `enable_judge=false` 优先 |
| `debugs/tsb_smart_light/config_step5_A/B.json` | A/B 分臂配置（B = 生产 + 三开关关 + turn_log_dir；A = 生产原样 + turn_log_dir） |

行为路径：`_quality_checks` 两判官均 None → 返回 `(True, True, {})` 零 LLM 调用、`quality_ms≈0`；`_claim_fix` 触发条件（`mode`）恒 None → 修链死代码；`hallucination_fallback_on_fail` 本就 false。语义缓存分支的相关性调用点（`talker.py:1250/1313`）均 `is not None` 守卫且本链路未启用。

## 4. 冒烟（2026-11-19，s5a:13598 / s5b:13599）

- B 臂 meta 无 `relevance`/`hallucination` 块、`quality_ms=0.0`、`quality_calls` 缺省；`card`/`is_relevant=True` 正常
- 同题实测 A 4510ms（judge 993 + gen 1735 + quality 1070）vs B 3512ms（judge 1308 + gen 1706 + quality 0）——省值 = 质检段
- 库外题两臂均 `guard_transfer_human`（Guard 上游，不受影响）；首判路由、补召回闸门行为不变

## 5. 判定标准

效果：判据准确率配对不显著且两批方向一致为通过口径；若方向为负需复批确认（对齐第 3 步两批惯例）。过程：parse_ok（卡片）不升、blocked 同形态、路由同形态、无超时轮。时延：p50/p95 显著下降（机制值 ~1.0s + 修链尾长消除）。

## 6. A/B 验收实测（两批均 ✅ 通过，100 通×2 同题分块交替）

| 指标 | 批 1（08:27） | 批 2 复批（09:43） |
|---|---|---|
| 判据准确率 Δ | 79.1%→77.0%（−2.1pp，p≈0.279 不显著，胜9/负12/平79） | 80.2%→80.9%（**+0.7pp**，p≈0.625 不显著，胜8/负6/平86） |
| 均分 Δ | −2.00（80.67→78.67） | **+0.83**（81.75→82.58） |
| 满分率 | 62%→61% | 65%→67% |
| badcase 率 | 38%→39% | 35%→33% |
| 整轮 p50 | 4.9→3.6s（−27%） | 5.1→4.0s（−23%） |
| 整轮 p95 | 14.7→10.8s（−26%） | 18.8→12.3s（−35%） |
| 整轮 max | 63.8→19.8s（−69%） | 46.4→25.5s（−45%） |
| Talker p95 | 13.9→8.2s（−41%） | 17.2→10.4s（−39%） |
| LLM 总调用 | 1908→1162（−39%） | 1733→1222（−30%） |
| 分布形态 | 质量移入 2.5~4s（+35pp），≥20s 尾 9→0 | 质量移入 2.5~4s（+34.6pp），≥20s 尾 15→5 |
| 过程 | parse_ok 全 0；blocked 43:37；重试 38:33（504 噪声） | 卡片 3/296 vs 2/328（窗口 504 抖动，fail-open 正常）；blocked 41:36 |

两批 Δ 一负一正、均不显著、相互抵消 → **效果持平**；时延两批稳定复现（p50 省 ~1.2s = 质检段实测；p95 省 3.9~6.5s 含修链尾长消除 + 代理争用缓解）。

### 批 1 −2.1pp 的归因（确认非机制性）

1. A 臂修链本批实际只改 5 条答案（重写过检 2、兜底 3），**负 12 通与修链会话零重叠**（按会话 ID 交叉核对）
2. B 失分模式与质检开的上批同形（判据未命中为主，无幻觉型新增类别）
3. 复批 +0.7pp、路由 simple_incomplete 27:26 回到同形态（批 1 的 42:19 为对话发散）——噪声解释成立

## 7. 运维注记与遗留

- **回退方式**：`config_smart_light.json` quality 段三开关单行回退（`enable_relevance`/`enable_hallucination`/`enable_claim_support` 置 true），代码无需回退
- **观测口径变化**：质检关闭后 `meta` 无 `relevance`/`hallucination` 块 → 健康度附录该两行显示 0/0（未检），`quality_ms≈0`；幻觉/相关性相关报表字段自此不可用，效果监控以外部评测（判据准确率/badcase 率）为准
- **服务日志缓冲教训**：uvicorn 访问行（stdout 块缓冲）与重试告警（stderr 即写）在重定向合并后**文件内顺序 ≠ 时间顺序**，跨批混日志的重试计数无法按批切分（批 1 报告的 38 亦混入批 2 头几分钟流量）；后续如需精确重试计数，应在日志行加时间戳或按批轮转日志文件
- **Guard p95 波动**（批 1 −39% / 批 2 +23%）：Guard 四路 LLM 走同一代理，窗口噪声为主；B 臂调用量 −30~39% 的争用缓解方向不变
- 第 4 步（P2 项：判官换快模型/流式输出/Guard 合并）按产品决策暂缓，本步（原 P2 之外的「砍段」类）提前实施——双质检段整体下线后，P2-1（判官换快模型）的收益上限归零，P2 清单需相应复核

## 8. 产物索引

| 产物 | 路径 |
|---|---|
| A/B 对照报告（批 1 / 批 2） | `eval_runs_ext/20261119_082805_s5b/compare_report.md` / `eval_runs_ext/20261119_094353_s5b/compare_report.md` |
| A 臂合成 run | `eval_runs_ext/20261119_082745_s5a/` / `eval_runs_ext/20261119_094337_s5a/` |
| 分臂配置 | `debugs/tsb_smart_light/config_step5_A.json` / `config_step5_B.json` |
| 评测输入 | `datas/Kare_bench_P5基线_20261119_1507.xlsx`、`Kare_bench_P5优化_20261119_1507.xlsx`、`Kare_bench_P5基线重跑_20261119_1620.xlsx`、`Kare_bench_P5优化重跑_20261119_1620.xlsx` |
| turn log（两批混存，会话 ID 精确匹配） | `datas/http_turn_log_s5a/` / `datas/http_turn_log_s5b/` |