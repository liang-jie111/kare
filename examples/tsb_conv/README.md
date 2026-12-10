# TSB 应用（kare 示例）

基于 kare 框架的日系银行客服示例应用：
- **Guard**：TSB 风格非业务意图识别（4 路 LLM 并行：is_banking / is_complained / is_finished / is_safe）
- **Talker**：`SmartKcRagTalker`（smart 装配，config 顶层 `talker="smart_talker"`）——检索 → `AnswerabilityJudge` 综合弹药判分（docs+facts+inferred+summary 一次多产：完备性/缺陷画像/弹药选择）→ 完备生成 / 不完备走策略出口（clarify/verify/honest 等）；CDBR 补召回见下。`talker="talker"` 时退回老链路 `KcRagTalker`（binary KC 仅判 docs + reasoner 跨轮补召回）
- **Reasoner**：7 个后台任务（A1/A2/A3 状态维护 + B1/B2/B3 智能增益 + C 组补召回）
- **检索**：`kg_service`（对接 KG 检索服务，正式源）；`vector`/`es` 仅本地测试

### CDBR 补召回（v2 模块内闭环）

config 顶层 `talker="smart_talker"` 且 `cdbr.enable=true`（默认）时注入
`CdbrModule`（`cdbr.py`）：一次 `run()` 自包含完成「主检索 → 判分 → 不完备则按缺口标签
`gap_tags` 生成补检 query → 模块内再检索 → 并集融合 → 再判」，当轮闭环、不再消费 reasoner
跨轮补召回产物；`cdbr.enable=false` 时不注入，退回 `MergedFullMergePolicy` 老链路两节点
（消费 reasoner `re_retrieved_docs`/`retrieve_hints` 跨轮补召回）。

补检参数（顶层 `cdbr` 段，缺省走模块默认）：

| 键 | 默认 | 含义 |
|:--|:--|:--|
| `enable` | true | 是否注入 CdbrModule（false → 老链路两节点） |
| `clarify_enabled` | false | cdbr 体系内开启 ClarifyGuard（追问/反问/混合识别，见下节；引擎已随仓库 vendored） |
| `retrieval_rounds` | 2 | 总轮次上限（=主检索 + 最多补 1 轮） |
| `extra_top_k` | 3 | 补检每次检索 top_k（小批控延迟） |
| `candidate_top_k` | =doc_max | 主检索候选池扩容上限（判分窗仍 doc_max） |
| `fuse_cap` | =doc_max | 补检命中后的判分窗扩容上限 |
| `incremental_prompt_file` | `answerability_incremental.md` | 补检后「增量再判」的 prompt 文件 |

配置文件：`config.json`（talker / llm / retriever / rag / quality / cdbr / reasoner / non_biz_intent / clarify），
当前已启用 smart_talker + CDBR（`talker="smart_talker"`、`cdbr.enable=true`）。

### clarify_agent 澄清决策嵌入（可选）

**引擎已随仓库 vendored**（`kare/template/clarify_agent/`，离线可用；外部安装
的 `clarify_agent` 仍可作为兜底导入源），无需外部仓库路径。

config 顶层 `clarify.enabled=true` 时，`build_agent` 自动把 ClarifyGuard 组合进
Guard 链（缺省 `compose="parallel"`）：`ParallelGuard(TsbGuard, ClarifyGuard)`——
两路 Guard **并行执行**（组合延迟 ≈ max 而非之和），按优先级合并
（BLOCK/转人工/END > CLARIFY* > PASS，`CLARIFY*` 含三个细分动作），任意一路
异常 fail-open；TsbGuard 判定 END/转人工优先短路，ClarifyGuard 判定
追问/反问/混合 → 细分 CLARIFY 短路（`route=guard_clarify_followup` /
`guard_clarify_confirm` / `guard_clarify_mixed`，澄清话术直接回用户，
`guard.reason` 带针对对话内容的解释），都 PASS 才放行主路。
`compose="chain"` 可退回顺序链 `ChainedGuard`。clarify 的 LLM 默认复用顶层
`llm` 配置（OpenAI 兼容端点），`clarify.agent` 段可调 UnifiedClarifyAgent
参数（分段门控/LLM 标签策略等）。

**cdbr 体系内开关**：smart 链路（`cdbr.enable=true`）下，也可用
`cdbr.clarify_enabled=true` 打开同样的 ClarifyGuard 识别（追问/反问/混合），
无需改顶层 `clarify.enabled`——两个开关是 OR 关系，参数仍取顶层 `clarify` 段。
`cdbr.clarify_enabled=true` 但 `cdbr.enable=false` 时开关不生效（在 cdbr 体系
内），启动时会点名提示。

离线演示（MockLLM，无需真实 LLM 网络）：

```bash
python -m examples.tsb_conv.clarify_demo
```

设计细节与数据映射见 `docs/clarify_agent_嵌入方案.md`。

运行入口有四个，按用途选。

---

## 1. UI —— 对话模拟前端（推荐看效果）

一键跑一轮模拟：驱动用户模拟器（UserSimEnv）客户 + kare agent 坐席对话，逐轮展示对话与 debug，终局给评估。

```bash
# kare 仓库根
python -m examples.tsb_conv.sim_server
# 或 python examples/tsb_conv/sim_server.py [--host 0.0.0.0] [--port 8789]
```

浏览器打开 `http://localhost:8789`：

1. **用户模拟服务地址**：默认 `http://10.112.2.46:8094`（可改，指向 UserSimEnv 服务）
2. 选**画像**（P01~P10，含外国人/法人/投资信托，可区分）、**首问**、**最大轮数**
3. 点 **「▶ 开始一通模拟」** → 逐轮显示客户问 / 坐席答 + 每轮 debug（guard/talker/trace 可折叠）
4. 结束后渲染**终局评估**：score / 4 维条形 / 问题轮次 / summary

**批量跑全部首问并导出 xlsx**（页面底部）：选定画像后点批量按钮，并发跑所有首问
（可设**最大轮数**、并发、首问范围如 `0-20`），逐条进度推送；跑完自动下载 xlsx——
含两个 sheet：`episodes`（每首问一行：对话 + score + 4 维分 + 问题轮次 + summary）和
`turns`（**每轮一行明细**：客户问 / 坐席答 / route / guard / quality / 耗时 / debug JSON，
每行重复带首问 / score / end_reason，便于 Excel 筛选）。

依赖：`fastapi` / `uvicorn` / `httpx` / `openpyxl`。坐席用内置 kare agent（真实 LLM + kg_service）。

---

## 2. CLI —— 命令行对话

```bash
# kare 仓库根
python -m examples.tsb_conv.cli [--config examples/tsb_conv/config.json] [--session cli-session]
```

交互输入文字对话；斜杠命令：

| 命令 | 作用 |
|:--|:--|
| `/ctx` | 看会话状态（facts / milestones / gist / next_step 等业务层展示） |
| `/debug` | 看**最近一轮处理 trace**（guard 4 路检测 / talker 中间结果 / 后台任务 / 耗时） |
| `/stats` | 耗时统计 |
| `/save` | 显式落盘 |
| `/new [sid]` | 切换会话 |
| `/quit` | 退出 |

---

## 3. HTTP 服务 —— 仿 http_server_v3_1 的 REST/WS

```bash
# kare 仓库根
python -m examples.tsb_conv.http_server -c examples/tsb_conv/config.json
# 默认 0.0.0.0:8788（config 无 http_server 段时可 --host/--port 覆盖）
```

| 端点 | 说明 |
|:--|:--|
| `GET /api/health` | 健康检查（agent 状态 / session 数 / uptime） |
| `GET /api/info` | 版本与关键配置（guard/talker/retriever/retrieve_mode） |
| `POST /api/batch_chat` | 单轮对话（stateless，可带 `history`） |
| `POST /api/eval_chat` | 单轮 + 中间输出（guard 检测 / talker meta / reasoner 状态 / trace） |
| `POST /api/batch_run` | 离线跑批（并发，每 case snapshot） |
| `POST /api/batch_run_stream` | 跑批 NDJSON 流式 |
| `WS /ws/dialog` | 请求-响应对话 |

请求示例：

```bash
curl -X POST http://localhost:8788/api/batch_chat \
  -H 'Content-Type: application/json' \
  -d '{"user_input": "口座を開けたいです", "history": []}'
```

依赖：`fastapi` / `uvicorn` / `pydantic`。

---

## 4. 其他

- **CLI 跑批量模拟**（不经 UI）：`python -m examples.tsb_conv.sim_env_run`——按 `EPISODES` 配置跑 3 个画像×首问，结果写 `sim_results.json`（复用框架 `run_episode`）。
- **一键评测 pipeline**（跑批评测 + badcase 根因分析 + 总结报告）：`python -m examples.tsb_conv.eval_pipeline`——三步一条命令，用法见 `EVAL_PIPELINE_README.md`。
- **框架层模拟骨架**：`kare.core.run_episode` + `kare.tool.HttpEnvClient`（见 `docs/` 与 `tests/test_env.py`）。
- 检索源切换：`config.json` 里 `retriever.source = "kg_service" | "es" | "vector"`（`vector`/`es` 会走 demo 灌库，仅本地测试）。