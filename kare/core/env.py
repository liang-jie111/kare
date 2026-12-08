"""gymnasium 风格环境抽象（通用，无业务设计）。

`Env` 是"agent 打环境"（Bench 模拟骨架）的抽象：reset 开一局、step 走一步，
与 gymnasium 的 5 元组约定对齐（obs / reward / terminated / truncated / info）。
框架只定义协议；HTTP 实现见 `kare.tool.HttpEnvClient`，业务环境自行实现本协议即可。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

Obs = dict[str, Any]
Info = dict[str, Any]


class Env(ABC):
    """gymnasium 风格环境：reset / step / close。

    - `reset(seed, options)` → (obs, info)：开新 episode，obs 含给策略的观察
    - `step(action)` → (obs, reward, terminated, truncated, info)：走一步
      - terminated：对话自然结束；truncated：步数上限
      - info：终局时携带 session / 评估（业务自定义，框架不解析）
    - `close()`：释放（可选，幂等）
    """

    @abstractmethod
    async def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> tuple[Obs, Info]:
        """重置为新的 episode。返回 (obs, info)。"""

    @abstractmethod
    async def step(self, action: str) -> tuple[Obs, float, bool, bool, Info]:
        """执行一步：action 为坐席回复。返回 5 元组。"""

    async def close(self) -> None:
        """关闭释放（可选实现，默认 no-op）。"""