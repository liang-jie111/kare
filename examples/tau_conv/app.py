"""Tau 应用装配：把 KARE 的 GTR 骨架装到 τ²-Bench 域上（最简版，不依赖 TSB 实现）。

三层（G-T-R，全部走 kare 框架协议）：
- Guard    `TauGuard`：默认 pass-through。τ 的 task 天然业务域内、对话结束由 τ 的
  user simulator 控制，Guard 不做任何短路（预留策略风险开关位置）。
- Talker   `TauTalker`：单次 LLM 决策「回复用户 | 调用一个工具」（见 talker_tau.py）。
- Reasoner 本期不装后台任务（`background=[]` 占位）——GTR 的 R 槽已接好，后续只需在
  `build_tau_agent` 里给 `background` 传任务列表。

进程级**复用一条事件循环 + 一个 kare Agent**（httpx 连接池与 EventBus 都绑定单一循环，
避免跨 loop 复用连接；会话按 task 隔离）。kare Agent 按 (config, domain) 缓存。
"""

from __future__ import annotations

import asyncio
import logging
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from kare.core import (
    Guard,
    GuardAction,
    GuardDecision,
    Message,
    SessionContext,
    create_agent,
)
from kare.tool import create_llm
from kare.utils import load_config

from examples.tau_conv.talker_tau import TauTalker

logger = logging.getLogger(__name__)

_DEFAULT_CONFIG = Path(__file__).resolve().parent / "config.json"


# ══════════════════════════════════════════════════════════════════════
# Guard：pass-through
# ══════════════════════════════════════════════════════════════════════

class TauGuard(Guard):
    """最简 Guard：恒 PASS（τ 的 task 在业务域内，不拦正常流程）。"""

    async def decide(self, ctx: SessionContext, user_input: Message) -> GuardDecision:
        return GuardDecision(action=GuardAction.PASS, reason="tau_pass",
                             payload={"guard": "pass-through"})


# ══════════════════════════════════════════════════════════════════════
# 事件循环桥：τ 同步 orchestrator ↔ kare asyncio
# ══════════════════════════════════════════════════════════════════════

class TauEventLoopBridge:
    """专用常驻 asyncio 事件循环（daemon 线程），kare 所有调用经它串行执行。

    `submit(coro)` 阻塞等结果；httpx/EventBus 始终在同一个 loop 上，避免
    跨 event loop 复用连接。
    """

    def __init__(self):
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run, name="kare-tau-loop", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def submit(self, coro) -> Any:
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result()

    def shutdown(self) -> None:
        try:
            self._loop.call_soon_threadsafe(self._loop.stop)
        finally:
            self._thread.join(timeout=3.0)


# ══════════════════════════════════════════════════════════════════════
# 全局 app 装配（进程级缓存）
# ══════════════════════════════════════════════════════════════════════

_LOOPS: Dict[str, TauEventLoopBridge] = {}          # config_path -> bridge
_APPS: Dict[Tuple[str, str], Any] = {}              # (config_path, domain) -> kare Agent


def build_tau_agent(tools: list, policy: str, config_path: Optional[str] = None):
    """装配 kare Agent：pass-through Guard + TauTalker + 暂无后台任务。

    tools / policy 来自 τ 域的 `env.get_tools()` / `env.get_policy()`。
    """
    cfg = load_config(config_path or str(_DEFAULT_CONFIG))
    llm = create_llm(cfg["llm"])
    talker = TauTalker(llm=llm, tools=tools, policy=policy)
    return create_agent(guard=TauGuard(), talker=talker, background=[])


def get_global_tau_app(domain: str, tools: list, policy: str,
                       config_path: Optional[str] = None) -> Tuple[TauEventLoopBridge, Any]:
    """进程级拿 (bridge, app)：bridge 按 config 复用，app 按 (config, domain) 复用。"""
    config_path = config_path or str(_DEFAULT_CONFIG)
    bridge = _LOOPS.get(config_path)
    if bridge is None:
        bridge = _LOOPS[config_path] = TauEventLoopBridge()

    key = (config_path, domain)
    app = _APPS.get(key)
    if app is None:
        app = _APPS[key] = build_tau_agent(tools, policy, config_path)
    return bridge, app