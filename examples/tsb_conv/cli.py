"""TSB 命令行对话：注入业务组装，复用 kare.tool 通用对话循环。

用法：
    python -m examples.tsb_conv.cli                  # 默认 config
    python -m examples.tsb_conv.cli --config <path>  # 指定配置

业务只注入自己的特殊逻辑：
- build_agent（TSB 的 guard / talker / reasoner 组装）
- setup（demo 灌库）/ cleanup（关闭检索器）
- ctx_view（/ctx 的业务展示：facts/milestones/reflection 等 TSB 持久层键）
交互循环 / 斜杠命令 / 调试显示全部来自 kare.tool.run_chat_cli。
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any

# 让 kare 包可导入（kare 仓库根）
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kare.tool.cli import run_chat_cli

from examples.tsb_conv.app import _ensure_demo_index, build_agent

CONFIG_PATH = Path(__file__).resolve().parent / "config.json"


# ───────────────────────── /ctx 业务展示 ─────────────────────────

def _fmt_facts(facts: list) -> str:
    """紧凑信息表：已确认 `key=value「quote」`；待确认 `key(待确认 p{precedence})`。"""
    if not facts:
        return "（无）"
    parts = []
    for f in facts:
        if f.get("status") == "unconfirmed":
            parts.append(f"{f.get('key')}(待确认 p{f.get('precedence', 0)})")
            continue
        quote = (f.get("source_quote") or "")[:20]
        parts.append(f"{f.get('key')}={f.get('value')}"
                     + (f"「{quote}」" if quote else "")
                     + (f"[{f.get('status')}]" if f.get("status") not in (None, "confirmed") else ""))
    return " | ".join(parts)


def _fmt_milestones(ms: list) -> str:
    if not ms:
        return "（无）"
    return " | ".join(f"{m.get('label')}[{m.get('status')}]" for m in ms)


def _fmt_covered(covered: list) -> str:
    if not covered:
        return "（无）"
    return " | ".join(
        f"{c.get('topic_id') or c.get('id')}"
        + (f"[{c.get('status')}]" if c.get("status") else "")
        for c in covered)


def _fmt_notes(notes: list) -> str:
    if not notes:
        return "（无）"
    return " | ".join(
        f"[{n.get('severity')}]{n.get('type')}:{n.get('note')[:28]}"
        + ("✓" if n.get("resolved") else "")
        for n in notes)


def _fmt_inferred(inferred: list) -> str:
    if not inferred:
        return "（无）"
    return " | ".join(f"{i.get('conclusion')[:36]}(c{i.get('confidence')})" for i in inferred)


def _fmt_pitfalls(pitfalls: list) -> str:
    if not pitfalls:
        return "（无）"
    return " | ".join(
        f"{p.get('id', '')[:8]}={p.get('pitfall', '')[:40]}"
        + (f"（{len(p.get('knowledge_ids') or [])}条知识"
           f"×{p.get('hit_count', 1)}次）" if p.get("knowledge_ids") else "")
        for p in pitfalls)


def _fmt_next_step(ns: Any) -> str:
    if not ns:
        return "（无）"
    return f"{ns.get('suggested_action')}: {ns.get('reason')}"


def _tsb_ctx_view(agent, sid: str) -> None:
    """TSB 业务 `/ctx`：展示 reasoner 各层持久键（facts/milestones/reflection 等）。"""
    ctx = agent.get_or_create(sid)
    print(f"  会话: {sid} | 轮次: {ctx.turn_index} | 追问: {ctx.ask_count}")
    print(f"  gist: {ctx.gist!r}")
    print(f"  intent: {ctx.primary_intent!r}")
    fired = [k for k, v in ctx.triggers.items() if v.get("hit")]
    print(f"  triggers: {fired if fired else 'none'}")
    print(f"  facts: {_fmt_facts(ctx.read('facts', []))}")
    print(f"  milestones: {_fmt_milestones(ctx.read('milestones', []))}")
    print(f"  covered: {_fmt_covered(ctx.read('covered_topics', []))}")
    print(f"  reflection: {_fmt_notes(ctx.read('reflection_notes', []))}")
    print(f"  inferred: {_fmt_inferred(ctx.read('inferred', []))}")
    print(f"  pitfalls: {_fmt_pitfalls(ctx.read('knowledge_pitfalls', []))}")
    print(f"  next_step: {_fmt_next_step(ctx.read('next_step'))}")
    ls = ctx.read("last_summary")
    if ls:
        print(f"  summary[turn={ls.get('summary_at_turn')} ok={ls.get('parse_ok')}] "
              f"gist={ls.get('gist')!r} intent={ls.get('primary_intent')!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="扮演用户与 kare agent 对话（TSB 业务组装）")
    parser.add_argument("--config", default=str(CONFIG_PATH), help="配置文件路径")
    parser.add_argument("--session", default="cli-session", help="初始 session id")
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    agent, talker, cfg = await build_agent(args.config)   # 业务组装

    await run_chat_cli(
        agent,
        title="TSB 命令行对话（真实 RAG + 非业务意图 Guard）",
        session=args.session,
        setup=lambda a: _ensure_demo_index(a.talker.retriever, cfg),
        cleanup=lambda a: a.talker.retriever.close(),
        ctx_view=_tsb_ctx_view,
    )


if __name__ == "__main__":
    asyncio.run(main())