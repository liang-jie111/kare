"""τ²-Bench × KARE GTR 最简评测脚本（tau2 runner 三层：直接组 Orchestrator + run_simulation）。

在 kare 仓库根运行（需 `../tau2-bench` 可导入）：
    # KARE（默认）：mock 域冒烟
    python -m examples.tau_conv.tau_run --domain mock --num-tasks 2 --trials 1
    # airline 指定 task，用户模拟器用某 litellm 模型
    python -m examples.tau_conv.tau_run --domain airline --task-ids 0 1 --user-llm gpt-4o-mini
    # 基线对比：τ 原生 llm_agent（需 --agent-llm 指向可达模型）
    python -m examples.tau_conv.tau_run --domain airline --task-ids 0 --agent llm_agent --agent-llm gpt-4o-mini

结果：per-run 打印 + 汇总写 `<out_dir>/tau_results.json`。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_TAU2_SRC = PROJECT_ROOT.parent / "tau2-bench" / "src"
for _p in (PROJECT_ROOT, _TAU2_SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DEFAULT_OUT = str(Path(__file__).resolve().parent / "tau_results.json")
DEFAULT_CONFIG = str(Path(__file__).resolve().parent / "config.json")


def _load_profile(name: str, config_path: Optional[str]) -> tuple[Optional[str], Optional[dict]]:
    """从 config.json 取 profile，转成 litellm 可用的 (model, llm_args)。

    profile 字段缺省回退到顶层 `llm` 块（`"ref": "llm"` 即完全复用 kare 那块）——
    LLM 配置集中在一个文件，无需重复配 key/端点。
    """
    import json as _json
    cfg = _json.loads(Path(config_path or DEFAULT_CONFIG).read_text(encoding="utf-8"))
    llm = cfg.get("llm") or {}
    prof = (cfg.get("profiles") or {}).get(name) or {}
    if not prof:
        raise SystemExit(f"config.json 的 profiles 里没有: {name}")

    provider = prof.get("provider") or llm.get("provider", "bedrock")
    model_id = prof.get("model_id") or llm.get("model_id", "")
    base_url = prof.get("base_url") or llm.get("base_url", "")
    api_key = prof.get("api_key") or llm.get("api_key", "")
    model = prof.get("model") or (f"{provider}/{model_id}" if provider == "bedrock" else str(model_id))
    llm_args = {
        "api_key": api_key,
        "aws_bedrock_runtime_endpoint": base_url,
    }
    return model, llm_args


def _build_agent(args, env, task):
    """按 --agent 构造被测 agent。"""
    if args.agent == "kare_tau_agent":
        from examples.tau_conv.agent_tau import create_kare_tau_agent
        return create_kare_tau_agent(
            tools=env.get_tools(),
            domain_policy=env.get_policy(),
            domain=args.domain,
            config_path=args.config,
        )
    from tau2.runner.build import build_agent
    return build_agent(args.agent, env, llm=args.agent_llm,
                        llm_args=args.agent_llm_args, task=task)


def _run_one(domain: str, task, args, trial: int, seed: int) -> Dict:
    from tau2.data_model.message import AssistantMessage
    from tau2.orchestrator.orchestrator import Orchestrator
    from tau2.runner.build import build_environment
    from tau2.runner.simulation import run_simulation
    from tau2.user.user_simulator import UserSimulator

    env = build_environment(domain)
    agent = _build_agent(args, env, task)
    user_llm, user_llm_args = args.user_llm, args.user_llm_args
    if args.user_llm_profile:
        user_llm, user_llm_args = _load_profile(args.user_llm_profile, args.config)
    try:
        user_tools = env.get_user_tools()          # 部分域无 user_tools（如 airline）
    except Exception:  # noqa: BLE001 - 与 tau2 build_user 一致：无 user tools 时给 None
        user_tools = None
    try:
        user = UserSimulator(
            llm=user_llm,
            instructions=str(task.user_scenario),
            tools=user_tools,
            llm_args=user_llm_args,
        )
        orchestrator = Orchestrator(
            domain=domain,
            agent=agent,
            user=user,
            environment=env,
            task=task,
            max_steps=args.max_steps,
            seed=seed,
        )
        result = run_simulation(orchestrator)
    finally:
        agent.stop()
        if hasattr(env, "close"):
            env.close()

    ri = result.reward_info
    tool_calls = sum(
        1 for m in result.messages if isinstance(m, AssistantMessage) and m.is_tool_call()
    )
    stats = getattr(agent, "stats", {})
    return {
        "task_id": task.id,
        "trial": trial,
        "seed": seed,
        "reward": ri.reward if ri else None,
        "reward_breakdown": (ri.reward_breakdown if ri and ri.reward_breakdown else None),
        "termination": str(result.termination_reason),
        "messages": len(result.messages),
        "agent_tool_calls": tool_calls,
        "kare_stats": stats,
    }


def run(domain: str, tasks, args) -> List[Dict]:
    if not tasks:
        raise SystemExit(f"No tasks for domain={domain}")
    runs: List[Dict] = []
    for task in tasks:
        for trial in range(args.trials):
            seed = args.seed + trial
            print(f"\n=== {domain} task={task.id} trial={trial} seed={seed} ===", flush=True)
            try:
                info = _run_one(domain, task, args, trial, seed)
            except Exception as e:  # noqa: BLE001
                print(f"[ERR] task={task.id} trial={trial}: {e}")
                info = {"task_id": task.id, "trial": trial, "seed": seed,
                        "reward": None, "error": str(e)}
            runs.append(info)
            _print_run(info)
    return runs


def _print_run(info: Dict) -> None:
    reward = info.get("reward")
    reward_s = f"{reward:.2f}" if isinstance(reward, (int, float)) else "-"
    print(f"reward={reward_s} termination={info.get('termination')} "
          f"messages={info.get('messages')} tool_calls={info.get('agent_tool_calls')} "
          f"kare_routes={info.get('kare_stats', {}).get('routes')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="τ²-Bench × KARE GTR 最简评测")
    parser.add_argument("--domain", default="mock", help="领域（airline/retail/telecom/banking_knowledge/mock）")
    parser.add_argument("--num-tasks", type=int, default=None, help="随机取前 N 个 task")
    parser.add_argument("--task-ids", nargs="*", default=None, help="指定 task id 列表")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--agent", default="kare_tau_agent",
                        choices=["kare_tau_agent", "llm_agent"],
                        help="被测 agent：kare_tau_agent（默认，GTR） | llm_agent（基线）")
    parser.add_argument("--agent-llm", default=None, help="基线 llm_agent 的 litellm 模型名")
    parser.add_argument("--agent-llm-profile", default=None,
                        help="config.json 的 profiles 名，注入基线的 api_key/端点（如 'aws bedrock'）")
    parser.add_argument("--user-llm", default=os.environ.get("TAU_USER_LLM", "gpt-4o-mini"),
                        help="user simulator 的 litellm 模型名")
    parser.add_argument("--user-llm-profile", default=None,
                        help="config.json 的 profiles 里 profile 名（如 'aws bedrock'），给 user simulator 注入 api_key/端点"
                             "（示例：--user-llm-profile 'aws bedrock'，代理经 HTTP(S)_PROXY 环境变量）")
    parser.add_argument("--config", default=None, help="kare config.json 路径（含 llm / profiles）")
    parser.add_argument("--out", default=DEFAULT_OUT, help="结果 json 输出路径")
    args = parser.parse_args()

    # 解析 profile → 覆盖 llm / 注入 llm_args（与 kare 共用 config.json）
    args.user_llm_args = None
    if args.user_llm_profile:
        args.user_llm, args.user_llm_args = _load_profile(args.user_llm_profile, args.config)
    args.agent_llm_args = None
    if args.agent_llm_profile:
        args.agent_llm, args.agent_llm_args = _load_profile(args.agent_llm_profile, args.config)
    if args.agent == "llm_agent" and not args.agent_llm:
        raise SystemExit("--agent llm_agent 需要 --agent-llm 或 --agent-llm-profile 指定可达的 litellm 模型")

    from tau2.runner.helpers import get_tasks
    tasks = get_tasks(args.domain, task_ids=args.task_ids, num_tasks=args.num_tasks)
    runs = run(args.domain, tasks, args)

    stats = {
        "domain": args.domain,
        "agent": args.agent,
        "num_tasks": len(tasks),
        "trials": args.trials,
        "reward_avg": _avg([r.get("reward") for r in runs]),
        "reward_list": [r.get("reward") for r in runs],
    }
    print("\n=== 汇总 ===")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    Path(args.out).write_text(json.dumps({"stats": stats, "runs": runs},
                                         ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已写: {args.out}")


def _avg(vals) -> float | None:
    nums = [v for v in vals if isinstance(v, (int, float))]
    return round(sum(nums) / len(nums), 4) if nums else None


if __name__ == "__main__":
    main()