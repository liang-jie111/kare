"""命令行对话循环（kare.tool）——通用交互工具。

应用只注入自己的特殊逻辑：
- `agent`：已构建的 kare Agent（应用负责组装 guard / talker / manager）
- `setup` / `cleanup`：可选异步钩子（如 demo 灌库、关闭检索器）

循环本身只依赖框架 API（agent.handle / get_or_create / save / start / stop），
不含任何业务逻辑。

用法（应用侧）：
    from kare.tool.cli import run_chat_cli

    async def _setup(agent): ...
    async def _cleanup(agent): ...

    agent = build_my_agent(...)          # 应用组装
    await run_chat_cli(agent, setup=_setup, cleanup=_cleanup, title="My CLI")
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Awaitable, Callable, Optional

if TYPE_CHECKING:
    from kare.core import Agent

_HELP = """\
命令：
  /quit /exit   退出
  /help         显示帮助
  /new [sid]    切换/新建会话
  /ctx          查看当前会话状态（facts / gist / intent / 轮次）
  /debug        查看最近一轮的处理 trace（guard / talker / 后台任务）
  /stats        查看本轮会话耗时统计（总/平均/最慢）
  /save         显式落盘
  其他输入      作为用户消息发给 agent
"""


class _Session:
    """当前会话 id（/new 可切换）。"""

    def __init__(self, sid: str):
        self.sid = sid
        self.auto_count = 0


class _Stats:
    """轮次耗时统计（各轮 duration_ms）。"""

    def __init__(self) -> None:
        self.durations: list[int] = []

    def add(self, ms: Optional[int]) -> None:
        if ms is not None:
            self.durations.append(ms)

    def summary(self) -> str:
        if not self.durations:
            return "尚无对话轮次"
        total = sum(self.durations)
        avg = total / len(self.durations)
        return (f"{len(self.durations)} 轮 | 总耗时 {total}ms | "
                f"平均 {avg:.0f}ms | 最慢 {max(self.durations)}ms")


async def run_chat_cli(
    agent: Agent,
    *,
    title: str = "kare CLI 对话",
    session: str = "cli-session",
    setup: Optional[Callable[[Agent], Awaitable[None]]] = None,
    cleanup: Optional[Callable[[Agent], Awaitable[None]]] = None,
    ctx_view: Optional[Callable[[Agent, str], None]] = None,   # 业务注入：/ctx 的展示逻辑
) -> None:
    """通用命令行对话循环：启动后台循环 → 交互 → 退出时清理。

    `ctx_view(agent, session_id)`：业务可注入 `/ctx` 的展示逻辑（打印自己的持久层键）。
    不传则用通用显示（仅框架字段 gist/intent）。
    """
    agent.start()
    if setup is not None:
        await setup(agent)

    print("=" * 56)
    print(title)
    print(f"  guard  : {type(agent.guard).__name__}")
    talker = agent.talker
    retriever = getattr(talker, "retriever", None)
    print(f"  talker : {type(talker).__name__}"
          + (f"（{type(retriever).__name__}）" if retriever is not None else ""))
    print(f"  session: {session}")
    print("=" * 56)
    print("输入 /help 查看命令，直接输入文字对话，Ctrl-C 退出。")

    sess = _Session(session)
    stats = _Stats()
    try:
        while True:
            try:
                text = await asyncio.to_thread(input, "\n你> ")
            except (EOFError, KeyboardInterrupt):
                print("\n再见！")
                break
            text = text.strip()
            if not text:
                continue
            if text.startswith("/"):
                if await _handle_command(agent, sess, stats, text, ctx_view=ctx_view):
                    break
                continue
            await _handle_turn(agent, sess, stats, text)
    finally:
        await agent.stop()
        if cleanup is not None:
            await cleanup(agent)


async def _handle_turn(agent: Agent, sess: _Session, stats: _Stats, text: str) -> None:
    """一轮对话：发给 agent，显示坐席回复 + 调试信息 + 耗时。"""
    outcome = await agent.handle(sess.sid, text)
    print(f"坐席> {outcome.reply.content or '（无可信知识）'}")
    talker = outcome.talker
    meta = talker.meta if talker is not None else {}
    dur = outcome.meta.get("duration_ms")
    stats.add(dur)
    gd = outcome.guard
    guard_reason = f"（{gd.reason}）" if gd.reason else ""
    print(f"  [route={outcome.turn.route} guard={gd.action.value}{guard_reason}"
          f" quality={talker.quality_ok if talker is not None else None}"
          f" docs={meta.get('docs')}"
          f" 耗时={dur}ms（guard {outcome.meta.get('guard_ms')}ms"
          f" / talker {outcome.meta.get('talker_ms')}ms）]")


async def _handle_command(agent: Agent, sess: _Session, stats: _Stats, cmd: str,
                          ctx_view: Optional[Callable[[Agent, str], None]] = None) -> bool:
    """处理斜杠命令，返回 True 表示退出。"""
    parts = cmd.split(maxsplit=1)
    name = parts[0].lower()
    arg = parts[1] if len(parts) > 1 else ""

    if name in ("/quit", "/exit"):
        return True
    if name == "/help":
        print(_HELP)
    elif name == "/new":
        sess.auto_count += 1
        sess.sid = arg or f"cli-session-{sess.auto_count}"
        print(f"已切换到会话: {sess.sid}")
    elif name == "/ctx":
        (ctx_view or _show_ctx)(agent, sess.sid)
    elif name == "/debug":
        _show_debug(agent, sess.sid)
    elif name == "/stats":
        print(stats.summary())
    elif name == "/save":
        agent.save(sess.sid)
        print(f"已落盘会话: {sess.sid}")
    else:
        print(f"未知命令: {cmd}（/help 查看）")
    return False


def _show_ctx(agent: Agent, sid: str) -> None:
    """通用 `/ctx`：只显示框架字段（会话/轮次/gist/intent）。

    业务自己的持久层键（facts/milestones/reflection 等）由 `run_chat_cli(ctx_view=...)`
    注入业务展示，框架不感知业务 schema。
    """
    ctx = agent.get_or_create(sid)
    print(f"  会话: {sid} | 轮次: {ctx.turn_index} | 追问: {ctx.ask_count}")
    print(f"  gist: {ctx.gist!r}")
    print(f"  intent: {ctx.primary_intent!r}")
    fired = [k for k, v in ctx.triggers.items() if v.get("hit")]
    print(f"  triggers: {fired if fired else 'none'}")


def _show_debug(agent: Agent, sid: str) -> None:
    """最近一轮的处理 trace：guard（含检测 payload）/ talker / 后台任务 / 耗时。

    读 SessionContext.trace（框架每轮单槽覆盖，调度器异步追加任务结果）。
    guard.payload 为业务 Guard 塞的附加检测数据（如 TSB 的 4 路非业务意图），
    框架只透出不解析。
    """
    ctx = agent.get_or_create(sid)
    tr = ctx.trace
    if not tr:
        print("  暂无 trace（还没有处理过一轮）")
        return
    print(f"  ── turn {tr.get('turn')} ──────────────────────────")
    print(f"  输入: {tr.get('user')!r}")
    g = tr.get("guard") or {}
    print(f"  guard: {g.get('action')}（{g.get('reason')}）{g.get('ms')}ms")
    payload = g.get("payload")
    if isinstance(payload, dict) and payload:
        print("    payload: " + " ".join(f"{k}={v}" for k, v in payload.items()))
    tk = tr.get("talker") or {}
    if tk.get("blocked"):
        print("  talker: 被 guard 拦截（未执行）")
    else:
        print(f"  talker: {tk.get('route')} quality={tk.get('quality_ok')} {tk.get('ms')}ms")
        meta = tk.get("meta")
        if meta:
            print(f"    meta: {meta}")
    tasks = (tr.get("tasks") or {}).get(tr.get("turn", 0) - 1, [])
    if tasks:
        print(f"  tasks({len(tasks)}):")
        for t in tasks:
            outs = t.get("outputs") or {}
            brief = " ".join(f"{k}={v}" for k, v in list(outs.items())[:4])
            print(f"    {t.get('task_id')} [{t.get('level')}] {t.get('tokens')}tok {brief}"
                  + (f" err={t.get('error')}" if t.get("error") else ""))
    print(f"  耗时: {tr.get('duration_ms')}ms")