"""KareTauAgent：τ²-Bench 的 `HalfDuplexAgent` 适配器，把 GTR 引擎接入 τ orchestrator。

职责（全是转译，无业务逻辑）：
- `UserMessage`   → kare user 轮（`agent.handle`，Guard+Talker 一轮完整流程）
- `ToolMessage`   → kare 工具子轮：观测写入 ctx → `talker.respond` 继续决策
                    （不推进用户轮次、不 record_turn、不触发 per-turn 后台任务）
- `TalkerResult`  → 转成 τ `AssistantMessage`：
    `tool_calls` → `AssistantMessage(content=None, tool_calls=[...])`（走 τ orchestrator 执行）
    文本回复      → `AssistantMessage.text(content=...)`（唯一发给 user simulator 的文本）

进程级 kare app 由 `app.get_global_tau_app` 缓存（一条事件循环线程），本类只做同步桥接。
"""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass, field
from typing import List, Optional

from kare.core import Message as KMessage
from kare.core import Role

from tau2.agent.base_agent import HalfDuplexAgent
from tau2.data_model.message import (
    AssistantMessage,
    MultiToolMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)

from examples.tau_conv.app import get_global_tau_app

_DEFAULT_DOMAIN = os.environ.get("TAU_DOMAIN", "mock")


@dataclass
class KareTauState:
    """tτ 侧会话状态：session 归属 + 在途工具调用（等结果回填观测）。"""

    session_id: str
    pending: List[dict] = field(default_factory=list)


class KareTauAgent(HalfDuplexAgent["KareTauState"]):
    """GTR 引擎的 τ 适配器。工厂：`create_kare_tau_agent`（注册到 τ registry 或直接调用）。"""

    def __init__(
        self,
        tools: List,
        domain_policy: str,
        *,
        domain: Optional[str] = None,
        config_path: Optional[str] = None,
    ):
        super().__init__(tools=tools, domain_policy=domain_policy)
        self._domain = domain or _DEFAULT_DOMAIN
        self._config_path = config_path
        self._bridge = None
        self._app = None
        # 诊断统计（runner 读取）
        self.stats = {"user_turns": 0, "tool_subturns": 0,
                      "replies": 0, "tool_calls": 0, "routes": {}}

    # ───────────────────────── τ 接口 ─────────────────────────

    def get_init_state(
        self, message_history: Optional[list] = None
    ) -> KareTauState:
        """每个 task 一个 session（kare 侧 ctx 惰性创建）。"""
        return KareTauState(session_id=f"{self._domain}:{uuid.uuid4().hex[:10]}")

    def generate_next_message(
        self, message, state: KareTauState
    ) -> tuple[AssistantMessage, KareTauState]:
        """同步入口：把工作丢到 kare 专用事件循环上执行。返回 (message, state)。"""
        bridge, app = self._bridge_and_app()
        msg = bridge.submit(self._a_generate(app, state, message))
        return msg, state

    def stop(self, message=None, state: Optional[KareTauState] = None) -> None:
        """释放会话（内存 map）。kare app 进程级常驻，不关。"""
        if state is not None and self._app is not None:
            try:
                self._app.drop_session(state.session_id)
            except Exception as e:  # noqa: BLE001
                pass

    # ───────────────────────── kare 侧（在桥循环上跑） ─────────────────────────

    def _bridge_and_app(self):
        if self._bridge is None:
            self._bridge, self._app = get_global_tau_app(
                self._domain, self.tools, self.domain_policy, self._config_path
            )
        return self._bridge, self._app

    async def _a_generate(self, app, state: KareTauState, message) -> AssistantMessage:
        if isinstance(message, UserMessage):
            self.stats["user_turns"] += 1
            outcome = await app.handle(state.session_id, (message.content or "").strip())
            res = outcome.talker
        else:
            self.stats["tool_subturns"] += 1
            res = await self._tool_subturn(app, state, message)
        return self._res_to_message(res, state)

    async def _tool_subturn(self, app, state: KareTauState, message) -> Optional[object]:
        """工具结果 → ctx.record_tool（挂当前用户轮，不推进 turn_index）→ 让 Talker 继续决策。"""
        ctx = app.get_or_create(state.session_id)
        results = message.tool_messages if isinstance(message, MultiToolMessage) else [message]
        for tm in results:
            spec = self._pop_pending(state, tm.id) or {}
            ctx.record_tool(
                spec.get("tool_name") or tm.id,
                spec.get("arguments") or {},
                result=tm.content,
                error=tm.error,
                source=spec.get("source", "json"),
                request_text=spec.get("request_text", ""),
            )
        query = (ctx.read("tau_last_query") or "").strip()
        return await app.talker.respond(ctx, KMessage(role=Role.USER, content=query))

    def _res_to_message(self, res, state: KareTauState) -> AssistantMessage:
        route = (res.route if res is not None else "none") or "none"
        self.stats["routes"][route] = self.stats["routes"].get(route, 0) + 1

        if res is not None and res.tool_calls:
            self.stats["tool_calls"] += 1
            tcs = []
            for spec in res.tool_calls:
                name = spec.get("name")
                args = spec.get("arguments") or {}
                cid = f"k{uuid.uuid4().hex[:8]}"
                tcs.append(ToolCall(id=cid, name=name, arguments=args))
                # 带上决策来源与原始输出，工具结果回来时交给 ctx.record_tool
                state.pending.append({
                    "id": cid,
                    "tool_name": name,
                    "arguments": args,
                    "source": res.meta.get("source", "json"),
                    "request_text": res.meta.get("request_text", ""),
                })
            assert len(tcs) == 1, "τ 政策要求一次只调一个工具"
            return AssistantMessage(role="assistant", content=None, tool_calls=tcs)

        self.stats["replies"] += 1
        text = ((res.message.content if res is not None else "") or "").strip()
        if not text:
            text = "Let me look into that for you."
        return AssistantMessage.text(content=text)

    @staticmethod
    def _pop_pending(state: KareTauState, tool_id: str) -> Optional[dict]:
        for i, p in enumerate(state.pending):
            if p["id"] == tool_id:
                return state.pending.pop(i)
        # 兜底：按顺序取最早在途的调用
        if state.pending:
            return state.pending.pop(0)
        return None


# ───────────────────────── τ registry 工厂 ─────────────────────────

def create_kare_tau_agent(tools, domain_policy, **kwargs):
    """τ 工厂签名：官方 build_agent 会传 tools/domain_policy/llm/llm_args/task/...。

    `domain` / `config_path` 可经 kwargs（如 `--agent-kwargs`）或环境变量
    `TAU_DOMAIN` / `KARE_TAU_CONFIG` 指定；默认 domain=「mock」。
    """
    return KareTauAgent(
        tools=tools,
        domain_policy=domain_policy,
        domain=kwargs.get("domain") or _DEFAULT_DOMAIN,
        config_path=kwargs.get("config_path") or os.environ.get("KARE_TAU_CONFIG"),
    )


def register_kare_tau_agent(name: str = "kare_tau_agent") -> None:
    """注册到 τ registry（供 `tau2 run --agent kare_tau_agent` 使用）。"""
    from tau2.registry import registry
    registry.register_agent_factory(create_kare_tau_agent, name)