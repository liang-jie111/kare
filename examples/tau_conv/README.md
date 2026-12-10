# τ²-Bench × KARE GTR（最简版）

把本目录 KARE 的 **GTR 会话引擎**当作 τ²-Bench 的**被测 Agent** 接入，在 τ 官方评分
（`reward = DB × COMMUNICATE`）下评测。本目录**不参考 TSB 实现**，是独立的最小可跑版本。

## 三层（G-T-R）在本版本里的形态

| 层 | 实现 | 说明 |
|:--|:--|:--|
| Guard | `app.py::TauGuard` | **恒 PASS**。τ 的 task 天然业务域内、结束由 user simulator 控制 |
| Talker | `talker_tau.py::TauTalker` | **单次 LLM 决策**：给定政策+工具+观测+历史，输出「回复用户」或「调一个工具」的 JSON；确定性解析、fail-open |
| Reasoner | `app.py::build_tau_agent` 的 `background=[]` | R 槽已接好，本期不装后台任务（`enabled_tasks` 消融留待后续） |

工具调用路径：Talker 决策→产出 `TalkerResult.tool_calls`（框架 additive 字段，
`kare/core/protocols.py`）→ 适配器 `agent_tau.py::KareTauAgent` 转成 τ 的
`AssistantMessage(tool_calls)` → τ orchestrator 在官方环境执行（DB 终态/轨迹完整）
→ 结果 `ToolMessage` 回适配器 → `ctx.record_tool(...)` 挂到当前用户轮的
`Turn.tool_calls`（`ToolCallRecord`，不推进 turn_index）→ 子轮继续。

## 运行

前置：`../tau2-bench` 可导入（Python 3.12，`conda activate python312`）。LLM 配置集中在
`config.json`：顶层 `llm`（kare 侧用，AWS Bedrock deepseek，支持 tool call）+ `profiles`
（τ simulator 用，`"aws bedrock"` 即 `ref: llm` 复用同一块，无需重复配 key/端点）。
代理走 `HTTP_PROXY`/`HTTPS_PROXY` 环境变量。

```bash
# 在 kare 仓库根（python312 环境）
HTTP_PROXY=http://10.193.204.1:8080HTTPS_PROXY=http://10.193.204.1:8080\
  python -m examples.tau_conv.tau_run --domain mock --num-tasks 2 --trials 1 \
    --user-llm-profile "aws bedrock"
HTTP_PROXY=http://10.193.204.1:8080HTTPS_PROXY=http://10.193.204.1:8080\
  python -m examples.tau_conv.tau_run --domain airline --task-ids 0 1 \
    --user-llm-profile "aws bedrock"

# 基线对比（llm_agent；AWS 网关对大 prompt 偶发超时，多试 / 减 task）
python -m examples.tau_conv.tau_run --domain airline --task-ids 0 \
    --agent llm_agent --agent-llm-profile "aws bedrock" --user-llm-profile "aws bedrock"
```

- `--user-llm-profile` / `--agent-llm-profile`：读 `config.json` 的 `profiles`，字段缺省
  回退顶层 `llm`（`ref: "llm"`），注入 litellm `api_key / aws_bedrock_runtime_endpoint`（Bearer）。
- airline 等域没有 user_tools，脚本自动兜底（`user_tools=None`）。
- 输出：per-run 打印（reward / termination / tool_calls / kare routes）+ 汇总 json。

## 文件

| 文件 | 内容 |
|:--|:--|
| `talker_tau.py` | TauTalker（决策 JSON → 回复/工具） |
| `app.py` | TauGuard + `TauEventLoopBridge`（τ 同步 ↔ kare asyncio）+ 全局 app（按 config/domain 缓存）+ factory |
| `agent_tau.py` | `KareTauAgent(HalfDuplexAgent)`：消息转译、子轮观测、诊断 stats；`register_kare_tau_agent()` |
| `tau_run.py` | runner 三层评测脚本 |
| `config.json` | LLM 统一配置：顶层 `llm`（kare 用）+ `profiles`（τ simulator/基线用，`ref:"llm"` 复用） |

## 设计要点

- **单事件循环**：`TauEventLoopBridge` 常驻一条 daemon 循环线程，kare 所有调用
  `run_coroutine_threadsafe().result()` 串行执行——httpx 连接池/EventBus 永远落在同一个
  loop，杜绝跨 event loop 复用连接。
- **统一工具记忆**（json-parse 与原生 tool call 兼容）：每次工具调用 = 当前用户轮下
  一条 `ToolCallRecord`（`source`=json/native 只作标注，`request_text` 存决策原文）；
  不新建 Turn、不推进 turn_index、不触发 per-turn 后台任务。`Turn.to_history()`
  可展平成 OpenAI 风格 `assistant(tool_call) + tool(result)`。
- **防死循环**：`TauTalker._plan_tool` 对同一 `(tool_name, arguments)` 已调过则不再调用。
- **成本**：kare 的 LLM 调用不进 τ 的 cost 统计；每 task 一次 `KareTauAgent` 实例、
  一个 `session_id`，`stop()` 释放会话。

## 后续（对照设计方案 `docs/tau2评测_kareGTR_设计方案.md`）

Reasoner 任务接入、`enabled_tasks` 消融矩阵、banking_knowledge KB 检索、多 task 并行等。