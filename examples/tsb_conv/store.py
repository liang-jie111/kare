"""TSB 风格最小 Store：内存持久化后端。

演示 Store 协议（可选持久化后端）：Agent 注入后，跨轮/跨重启恢复
SessionContext。最小实现：进程内 dict。

与旧 Memory 协议的区别：Store 是**纯存储语义**（load 不存在返回 None / save 显式），
不负责创建 ctx——创建与生命周期由 Agent 统一管理。
"""

from __future__ import annotations

from typing import Optional

from kare.core import SessionContext, Store


class InMemoryStore(Store):
    """极简内存 Store：load 返回 None 表示无持久化上下文。"""

    def __init__(self) -> None:
        self.store: dict[str, SessionContext] = {}
        self.save_count = 0

    def load(self, session_id: str) -> Optional[SessionContext]:
        return self.store.get(session_id)

    def save(self, ctx: SessionContext) -> None:
        self.store[ctx.session_id] = ctx
        self.save_count += 1