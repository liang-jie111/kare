# τ²-Bench 域详情与评测方法

> 本文讲「被测侧」：τ²-Bench 的四个主要域是什么、每域怎么评（reward_basis），
> 以及多 seed / 多 trial 的平均与 Pass^k 怎么算。配套 KARE GTR 接入见
> `docs/tau2评测_kareGTR_设计方案.md` 与 `examples/tau_conv/`。
>
> 数据口径：tau2-bench v1.0.1（τ³ 任务修复合并后）。官方排行榜用 `base` split。

---

## 1. 域总览

| 域 | 业务场景 | 基准集 task 数 | 切分 | agent 工具(读/写) | user 工具 | reward_basis 要点 |
|:--|:--|:--|:--|:--|:--|:--|
| **airline** | 机票预订 / 改签 / 取消 / 退款补偿 | 50 | train 30 · test 20 · **base 50** | 14（8 写） | 无 | 全部 `[DB, COMMUNICATE]` |
| **retail** | 订单管理 / 退货换货 / 地址修改 / 产品信息 | 114 | train 74 · test 40 · **base 114** | 16（7 写） | 无 | 112×`[DB, NL_ASSERTION]` + 2×`[DB]` |
| **telecom** | 手机故障排查 / 欠费缴费 / 停机 / 套餐 | **base 114**（全量 2285 · small 20） | small 20 · train 74 · test 40 · full 2285 · **base 114** | 13（5 写） | **30**（手机端测试工具） | base：94 纯 `[ENV_ASSERTION]` + 20 `[ACTION, ENV_ASSERTION]` |
| **banking_knowledge** | 知识检索式银行客服（账户/信用卡/转账） | 97 | 无切分（全量） | 可发现工具 + KB 检索 + （可选）shell | 看 task | 88×`[DB]` + 9×`[ACTION]` |
| mock | 调试 / 冒烟 | 10 | base 10 | 4 | 2 | 混合（含上述各类型） |

> **重点是 reward_basis 随域差异很大**：airline 是「DB 终态 + 必要话术」，retail 大多加了 LLM 判分
> （NL_ASSERTION），telecom 靠环境断言（DB 初值常不变、`DB` 区分不了行为），banking_knowledge 里
> 9 个 task 直接卡在**固定 tool 轨迹**（ACTION）。→ 四域不是同一种「难」。

---

## 2. 四个域详解

### 2.1 airline（50 task）

- **场景**：管理航班预约——订票、改签（航班/舱位/行李/乘客）、取消、退款与补偿。用户有 profile（会员等级、支付方式、常飞等）。
- **policy 要点**：写库动作（预订/改/取消/升级舱位/改乘客）**必须列明细并取得用户明确确认**；一次只调一个工具；不能提供工具与用户之外的信息；满足条件才可取消（24h 内/航司取消/商务舱/保险覆盖）；补偿仅限特定条件（银/金卡、保险、商务舱），不主动提供。
- **工具（14）**：读 `get_user_details` `get_reservation_details` `get_flight_status` `search_direct/onestop_flight` `list_all_airports`；写 `book_reservation` `cancel_reservation` `update_reservation_{flights,baggages,passengers}` `send_certificate`；其他 `transfer_to_human_agents` `calculate`。
- **无 user_tools**。
- **评估**：全部 `reward = db_reward × communicate_reward`。很多 task 的正确解就是按 policy 拒绝/需用户确认，动作本身就是"别写错 DB"。

### 2.2 retail（114 task）

- **场景**：订单全生命周期——取消/修改待处理订单、已送达订单退货/换货、改用户默认地址、查询订单/产品/配送信息。
- **policy 亮点**：**开场必须先完成身份认证**——用 email 或 name+zip 定位 user_id（即使用户已给 id 也要验）；认证后才给订单/产品/个人信息。
- **工具（16）**：身份 `find_user_id_by_{email,name_zip}` `get_user_details`；读 `get_order/product/item_details` `list_all_product_types`；写 `cancel_pending_order` `modify_pending_order_{address,items,payment}` `modify_user_address` `return/exchange_delivered_order_items`；`transfer_to_human_agents` `calculate`。
- **无 user_tools**。
- **评估**：112/114 用 `[DB, NL_ASSERTION]`——除 DB 终态外，还有 **LLM 判分器检查自然语言断言**（如"agent 确认了退款金额"）。对生成质量敏感（KARE 的钦点测试域）。
- **task_issues**：仓库含 `task_issues/` 目录，部分 task 有已知标注问题，对比时留意。

### 2.3 telecom（base 114 / 全量 2285 / small 20）

- **场景**：手机用户技术故障排查 + 欠费缴费 + 停机/复机 + 套餐。故障排查按 `tech_support_workflow.md` 的**分支流程表**走（这是 τ² 特有的"工作流 policy"型 task）。
- **两个环境**：
  - `telecom`（manual policy）：用 `main_policy.md`，标准动作型；
  - `telecom-workflow`（`get_environment_workflow_policy`）：注入 workflow 表格，agent 按表分支诊断。
- **工具（13 + user 30）**：agent 工具读 `get_customer_by_{phone,id,name}` `get_details_by_id` `get_bills_for_customer` `get_data_usage`，写 `suspend/resume_line` `enable/disable_roaming` `send_payment_request` `refuel_data`；**user_tools 30 个**——`check_status_bar` `run_speed_test` `toggle_airplane_mode` `reseat_sim_card` `set_network_mode_preference` 等，模拟"用户按引导在手机上操作"。
- **评估**：base 里 94 个纯 `[ENV_ASSERTION]`（如"线路已暂停""network mode 已切换"），20 个 `[ACTION, ENV_ASSERTION]`（要求 tool 轨迹严格等于 reference）。注意：**没有 DB 分量**——因为这类 task DB 初值常不变，τ 改用环境断言来判别行为。
- **切分陷阱**：`get_tasks("telecom", task_split_name=None)` 返回**全量 2285**；排行榜口径是 `base`(114)。用 `tau2 run --domain telecom` 默认走 base；我们的 tau_run 传 None（≈全量），跑 telecom 前务必显式限制 task。

### 2.4 banking_knowledge（97 task，τ³ 新增）

- **场景**：知识检索型银行客服，对话覆盖账户开设/管理、信用卡、转账、推荐计划等，答案依据 **700+ 知识文档**（`documents/`，698 条）。
- **与前三域的本质区别**：不是"查 DB 拿事实"，而是**先检索知识库再回答**，且要严格遵循知识（KB 检索工具体现为 agent 的可调用工具）。
- **工具**：
  - 事务 DB 工具（可发现）——`get_user_information_by_{id,name,email}` `get_credit_card_accounts/transactions_by_user` `change_user_email` `log_verification` `give_discoverable_user_tool` `unlock_discoverable_agent_tool`（部分工具**上锁**，须满足前置条件才解锁）；
  - KB 检索工具取决于 `--retrieval-config`（`bm25` / `openai_embeddings` / `qwen_embeddings` / `grep_only` / `terminal_use` / `alltools`……）。
- **评估**：87 个纯 `[DB]`，**9 个 `[ACTION]`**（检索路径被硬化成唯一轨迹——这是四域里仅有的、把 `actions` 当硬要求的集合）。部分 task 带 `user_tools`/`required_documents`。
- **前置**：需 `knowledge` extra（`rank-bm25`、`openai`）；带 `shell` 的 retrieval-config 还要 sandbox-runtime。

### 2.5 mock（10 task，调试用）

最小域：`create_task` `get_users` `update_task_status` `transfer_to_human_agents` + 2 个 user 工具；reward_basis 覆盖 DB/COMMUNICATE/ENV_ASSERTION/NL_ASSERTION/ACTION 的各种组合 → 最适合**链路自测**（我们冒烟就在这）。

---

## 3. 评估方法

### 3.1 单次 episode（一次模拟 = 一个 task × 一个 trial）

半双工 orchestrator：`agent ↔ user simulator ↔ env` 交替，直到：
- user 发 `###STOP###` → `USER_STOP`；
- agent 发 stop → `AGENT_STOP`（KARE 适配器不发，见 §3.5）；
- 步数上限 **max_steps=200**（默认）→ `MAX_STEPS`；
- 工具错误累计 **max_errors=10** → `TOO_MANY_ERRORS`。

每步 agent 二选一：给用户回复 或 调工具；工具由 env 在**内存 DB**上执行（写库即改状态，DB 终态是评分真相）。

### 3.2 reward 怎么算：reward_basis 分量乘积

```python
reward = Π (reward_basis 里的分量)     # 每个分量 ∈ {0,1}，乘积 ∈ {0,1}
```

| 分量 | 判据 |
|:--|:--|
| `DB` | 模拟后**预测环境 DB 哈希 == 目标哈希**。目标 = 新环境 + 重放 `evaluation_criteria.actions`（参考轨迹）。**只要终态等价**，用什么轨迹都行——不是要求抄参考动作 |
| `COMMUNICATE` | `communicate_info` 每个字符串都作为子串出现在 agent 消息里（用户必须被告知的话术） |
| `ENV_ASSERTION` | 预测环境上所有 `env_assertions` 全部成立（如 telecom "线路已暂停"） |
| `NL_ASSERTION` | LLM 判分器逐个判 `nl_assertions` 是否成立（retail 大多用它） |
| `ACTION` | reference `actions` 里每条都出现在 agent 的 tool 轨迹中（**唯一"抄轨迹才给分"的分量**，仅 banking 9 / telecom 20 用） |

> `evaluation_criteria.actions` 默认只是"参考轨迹"（用来算出目标 DB 终态），**不是**对 agent 的要求。
> 判分按 `reward_basis` 门控；`action_checks`、（诊断用）`partial_action_reward` 在评测类型含诊断时也会算。

### 3.3 多 seed / 多 trial 平均

τ 的 runner（`batch.py`）：
```python
random.seed(config.seed)                      # 默认 seed=300
seeds = [random.randint(0, 1_000_000) for _ in range(config.num_trials)]   # 默认 num_trials=1
# 每个 (task, trial) 用 seeds[trial] 跑一次 episode（user simulator 随机性来自它）
```

聚合（`metrics/agent_metrics.py::compute_metrics`）：
- **成功**：`reward == 1.0`（容差 1e-6）。
- **avg_reward** = 全部 episode reward 的均值（所有 task × 所有 trial；`INFRASTRUCTURE_ERROR` 的 episode 剔除）。
- **Pass^k**（来自 τ-bench 论文）：对每个 task，
  `pass^k = C(成功trial数, k) / C(trials, k)`，再对 task 取平均。
  例：n=4、某 task 3 次成功 → pass¹=0.75、pass²=C(3,2)/C(4,2)=0.5、pass³=C(3,3)/C(4,3)=0.25。k 越大要求越"稳定地对"。v1.0.1 的 avg_agent_cost、db_match、termination 分布也在同一结果里。
- **排行榜口径**：每域单独排名；用 **base split**（`--domain airline --task-ids 0 …` 之类过滤禁用）；建议 **≥4 trials**（否则 Pass^k 无意义，且平均方差大）；跨域保持一致 model 配置。

### 3.4 任务集与切分

| 域 | 全量 | base(排行榜) | 说明 |
|:--|:--|:--|:--|
| airline | 50 | 50 | train/test 也是这 50 个的划分 |
| retail | 114 | 114 | — |
| telecom | **2285** | **114** | `small`=20（快速调试）；`train`=74、`test`=40 |
| banking_knowledge | 97 | 97 | 无切分文件，全量即基准 |
| mock | 10 | 10 | — |

`get_tasks(d, task_split_name=None)` 的行为：airline/retail/telecom loader 默认 split 是 `"base"`，但**显式传 None 时 telecom 会返回全量 2285**（airline/retail 全量恰好=base）。

### 3.5 诊断指标（结果文件里取）

- **termination_reason**：`USER_STOP`（正常）／`MAX_STEPS`（推进不足，失败信号）／`TOO_MANY_ERRORS`／`AGENT_ERROR/ USER_ERROR`（协议违规）。KARE 适配器不发 stop，正常结束一定是 `USER_STOP`。
- **partial_action_reward**：对 reference 轨迹的相似度（read/write 分列），仅诊断、不是评分。
- **成本**：`agent_cost`（litellm 结算；KARE 侧 LLM 不经 litellm → 该项为 0，需 kare 侧自计，见 tau_run）。
- **评测类型**：`run_simulation` 默认 `EvaluationType.ALL`（只按 reward_basis 判）；`run_tasks` / CLI 默认 `ALL_WITH_NL_ASSERTIONS`（额外填 `action_checks`/`nl_assertions`，便于诊断）。

---

## 4. 与 `examples/tau_conv/tau_run.py` 的对应

| tau_run 行为 | 官方口径 | 注意 |
|:--|:--|:--|
| `reward_avg = 所有 run reward 的均值` | = 官方 `avg_reward` | 一致 |
| `seed = --seed + trial`（默认 base 42） | runner 用 `random.seed(seed)` 派生 | 换 seed 会变 user 模拟器表现；正式对比固定 seed 列表 |
| `--trials N` | = `num_trials` | ≥4 才谈 Pass^k |
| `get_tasks(domain)`（split=None） | airline/retail=mock 等同 base；**telecom=全量 2285** | **跑 telecom 前必须限定 task / 或加 `--split base`**（tau_run 尚未加该参数） |
| `--num-tasks / --task-ids` | 限子集做开发冒烟 | 排行榜要求全量 base，禁用过滤 |
| mock 冒烟 2/2、airline 0/1 reward=1.0 | — | 链路已验证 |

banking_knowledge 需先装 `rank-bm25`、`openai`（及 sandbox-runtime 若用 shell 型 retrieval-config）。

---

## 5. 参考

- τ²-Bench 源码：`../tau2-bench/src/tau2/{domains,evaluator,metrics,runner}/`
- 评分语义（reward_basis / actions 的坑）：`../tau2-bench/docs/evaluation.md`
- 切分与域结构：`../tau2-bench/src/tau2/domains/README.md`
- 知识域检索配置：`../tau2-bench/src/tau2/knowledge/README.md`
- 排行榜提交口径（≥4 trials、base split）：`../tau2-bench/docs/leaderboard-submission.md`