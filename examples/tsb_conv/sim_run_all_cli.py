"""跑批 CLI：命令行批量模拟（复用 sim_server 的纯逻辑，不经 HTTP）。

对接 UserSimEnv（客户模拟器）跑全部首问（probe）或全部剧本（journey），
复用框架 `run_episode` + sim_server 的 `_run_all_episodes` / `_write_xlsx`，
结果写 xlsx（episodes + turns 两 sheet，含 debug）。

跑批开始时打印环境快照（git 指纹 + config dump + 运行参数），随日志落盘，
保证任意两组 run 的代码版本 / talker / 语义缓存状态 / 评分环境可事后审计
（A/B 对比的硬前提）；结束时打印统一口径的分数统计（排除 error 与负分哨兵）。

运行（kare 仓库根）：
    python -m examples.tsb_conv.sim_run_all_cli --simulator probe --persona-index 0 \\
        --seed-start 0 --seed-end 20
    python -m examples.tsb_conv.sim_run_all_cli --simulator journey
    python -m examples.tsb_conv.sim_run_all_cli --help
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples.tsb_conv.app import build_agent
from examples.tsb_conv.sim_server import (
    _DEFAULT_ENV,
    _export_xlsx,
    _fetch_items,
    _make_http_env,
    _run_all_episodes,
)


def _git_state() -> str:
    """代码指纹：commit + 工作区是否干净（仅看已跟踪文件，忽略 xlsx 产物）。"""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, cwd=PROJECT_ROOT, timeout=5,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, cwd=PROJECT_ROOT, timeout=5,
        ).stdout.strip()
        return f"{commit[:12]}" + (" (dirty: 有未提交改动)" if dirty else " (clean)")
    except Exception:
        return "unknown（非 git 环境）"


def _run_header(args, cfg: dict) -> str:
    """跑批环境快照：历史批次因 log 不记录版本信息而无法确证两臂代码一致，
    本函数根治该问题——任何两组 run 是否可比，看快照即知。

    semantic_cache 状态单独高亮：判定口径为 available_semantic_cache 是否非空——
    talker 侧（talker.py:985 / smart_talker.py:186）与 reasoner 侧（reasoner.py:1465）
    均以此开关决定是否注册缓存，键存在但为 [] 时两侧一律跳过（仅看
    cfg["semantic_cache"] 是否存在会把 no-cache 对照臂误报为 ON）。
    config.json / config_smart.json 默认开启，config_old.json 关闭；
    若 A/B 对侧与本次不一致（一开一关）会引入单侧差异。
    """
    avail = (cfg.get("semantic_cache") or {}).get("available_semantic_cache") or []
    sc = bool(avail)
    warn = "  ← ⚠️ semantic_cache 已开：A/B 对侧若为 OFF 会引入单侧差异，请两臂一致" if sc else ""
    return (
        "===== 跑批环境快照 =====\n"
        f"git: {_git_state()}\n"
        f"config: {args.config}\n"
        f"talker: {cfg.get('talker', '?')}  semantic_cache: {'ON' if sc else 'OFF'}{warn}\n"
        f"env(UserSimEnv 评分器): {args.env}  simulator: {args.simulator}"
        f"  persona_index: {args.persona_index}\n"
        f"max_turns: {args.max_turns}  concurrency: {args.concurrency}"
        f"  seed: {args.seed}  seed_range: [{args.seed_start}, {args.seed_end})\n"
        f"out_dir: {args.out_dir}\n"
        f"config_dump: {json.dumps(cfg, ensure_ascii=False, sort_keys=True)}\n"
        "======================="
    )


def _episode_brief(ep: dict) -> str:
    """单 episode 进度行：id + 评分（final_score）/ average_score / score + 错误。"""
    idx = ep.get("seed_index")
    ident = f"seed{idx}" if idx is not None else (ep.get("first_query") or "?")
    if ep.get("error"):
        return f"id={ident} [ERR {ep['error'][:60]}]"
    ev = ep.get("eval") or {}
    score = (ev.get("final_score")
             if ev.get("final_score") is not None
             else ev.get("average_score") if ev.get("average_score") is not None
             else ev.get("score"))
    return f"id={ident} score={score}"


def _score_stats(results: List[dict]) -> str:
    """统一口径的分数统计（A/B 报告的唯一权威口径）。

    有效样本 = 无 error 且 score >= 0：
    - error episode（env 网络抖动 ReadError 等 0 轮样本）→ 排除
    - score < 0 的哨兵值（env 端跳过评估，如「座席無応答」）→ 排除
    历史 AB 报告曾出现 0 分计入 case 表、均分按有效条数算、-1 计入均分等
    口径混用（±0.5 分级别影响结论），此处统一。
    """
    valid: List[float] = []
    errors = sentinels = 0
    for ep in results:
        if ep.get("error"):
            errors += 1
            continue
        ev = ep.get("eval") or {}
        score = (ev.get("final_score")
                 if ev.get("final_score") is not None
                 else ev.get("average_score") if ev.get("average_score") is not None
                 else ev.get("score"))
        if score is None or float(score) < 0:
            sentinels += 1
            continue
        valid.append(float(score))
    if not valid:
        return f"score: 无有效 episode（error={errors} 哨兵={sentinels}）"
    mean = sum(valid) / len(valid)
    full = sum(1 for s in valid if s >= 100)
    return (f"score: 有效 {len(valid)} | 均分 {mean:.2f} | 满分 {full}"
            f"（{full / len(valid):.1%}）| 排除 error {errors} + 哨兵(<0) {sentinels}")


def _merge_stats(results: List[dict]) -> str:
    """统计合并判断（盲区二修复）触发情况，供判断后台时序是否接上。

    各状态含义：
    - merged_complete / merged_incomplete：合并判断真正执行（补召回就绪）
    - skipped_no_extra：补召回候选为空、合并判断跳过（核心关注项）
    - skipped_no_judge：未启用判分卡
    """
    from collections import Counter
    counts: Counter = Counter()
    expected = 0   # 前轮不完备、本该期待补召回的轮次
    for ep in results:
        for t in ep.get("turns", []):
            tk = ((t.get("debug") or {}).get("talker") or {})
            merge = (tk.get("meta") or {}).get("merge")
            if merge is None:
                continue
            counts[merge] += 1
            if merge == "skipped_no_extra":
                expected += 1
    total = sum(counts.values())
    if total == 0:
        return "merge: （无 SmartKcRagTalker 轮次，确认已设置 talker=smart_talker）"
    ran = counts.get("merged_complete", 0) + counts.get("merged_incomplete", 0)
    return (f"merge: 共 {total} 轮 | 触发 {ran}（merged_complete={counts.get('merged_complete', 0)} "
            f"merged_incomplete={counts.get('merged_incomplete', 0)}）| "
            f"跳过 {counts.get('skipped_no_extra', 0)}（其中前轮不完备应补召回 {expected}）| "
            f"no_judge={counts.get('skipped_no_judge', 0)} | "
            f"触发率 {ran / total:.0%}")


async def run_all(args, results_out: Optional[List[dict]] = None) -> Path:
    """执行批量跑批，返回 xlsx 路径。

    results_out 非空时，跑批的完整 episode 列表（含轮次 debug + eval）回填到该
    list——eval_pipeline 等下游直接消费内存数据，不必再解析落盘文件。
    """

    agent, talker, cfg = await build_agent(args.config)

    agent.start()
    try:
        print(_run_header(args, cfg), flush=True)
        items: List[dict] = await _fetch_items(args.env, args.simulator,
                                               args.seed_start, args.seed_end)
        total = len(items)
        if total == 0:
            raise SystemExit("资源池为空（检查 --env / --simulator / 范围）")

        results: List[dict] = []
        if results_out is not None:
            results = results_out        # 就地累积，跑完即对下游可见
        async for ep in _run_all_episodes(
            agent,
            env_factory=lambda item, mt: _make_http_env(
                args.env, mt, args.persona_index,
                simulator=args.simulator,
                chain_id=(item.get("chain_id") if args.simulator == "journey" else None),
            ),
            seeds=items, concurrency=args.concurrency, max_turns=args.max_turns,
            seed=args.seed, persona_index=args.persona_index,
        ):
            results.append(ep)
            print(f"[{len(results)}/{total}] {_episode_brief(ep)}", flush=True)

        tag = "J" if args.simulator == "journey" else f"p{args.persona_index}"
        out = Path(args.out_dir)
        path = _export_xlsx(tag, results, out_dir=out)
        print(f"完成 {len(results)} 个 → {path}", flush=True)
        print(_score_stats(results), flush=True)
        print(_merge_stats(results), flush=True)
        return path
    finally:
        await agent.stop()
        await talker.retriever.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="KARE 批量模拟 CLI：probe 跑全部首问 / journey 跑全部剧本，导出 xlsx")
    parser.add_argument("--config", default="examples/tsb_conv/config.json",
                        help="kare 配置路径")
    parser.add_argument("--env", default=_DEFAULT_ENV,
                        help="UserSimEnv 服务地址")
    parser.add_argument("--simulator", choices=["probe", "journey"], default="probe",
                        help="probe=自由客户(画像+首问) / journey=剧本客户(chain)")
    parser.add_argument("--persona-index", type=int, default=0, help="画像下标（probe）")
    parser.add_argument("--max-turns", type=int, default=12, help="每 episode 步数上限")
    parser.add_argument("--concurrency", type=int, default=4, help="并行 episode 数")
    parser.add_argument("--seed-start", type=int, default=None,
                        help="首问下标范围起点（probe，含）")
    parser.add_argument("--seed-end", type=int, default=None,
                        help="首问下标范围终点（probe，不含）")
    parser.add_argument("--seed", type=int, default=42, help="reset 随机种子")
    parser.add_argument("--out-dir", default="examples/tsb_conv/xlsx_out",
                        help="xlsx 输出目录")
    args = parser.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()