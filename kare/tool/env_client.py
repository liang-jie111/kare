"""HTTP 版 gym 风格环境客户端（kare.tool）——对接远程 Env 服务。

按 gym-remote 风格 REST 约定：
    POST   {base}/v1/env              → 创建实例，取回 env_id
    POST   {base}/v1/env/{id}/reset   → 重置（body: {seed, options}）→ {obs, info}
    POST   {base}/v1/env/{id}/step    → 走一步（body: {action}）→ {obs, reward, terminated, truncated, info}
    DELETE {base}/v1/env/{id}         → 关闭释放

满足 `kare.core.Env` 协议（reset/step/close）；实例化后需先 `create(**kwargs)` 取得 env_id。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import httpx

from kare.core.env import Env

logger = logging.getLogger(__name__)


class HttpEnvClient(Env):
    """HTTP 版 Env：create / reset / step / close（远程无状态，仅 HTTP 往返）。"""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 90.0,
        client: Optional[httpx.AsyncClient] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self._client = client
        self.env_id: Optional[str] = None

    # ---- 客户端 ----
    @property
    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        return self._client

    async def aclose(self) -> None:
        """关闭底层 HTTP 客户端（仅当本实例自建时）。"""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    # ---- 创建 / 关闭 ----
    async def create(self, **kwargs: Any) -> Dict[str, Any]:
        """创建 env 实例。kwargs 为环境参数（如 max_turns / personas / reward）。
        响应含 env_id，供 reset/step 使用。"""
        r = await self._http.post(f"{self.base_url}/v1/env", json=kwargs or {})
        r.raise_for_status()
        data = r.json()
        self.env_id = data.get("env_id")
        return data

    async def close(self) -> None:
        """释放远程实例（幂等）。"""
        if self.env_id is not None:
            try:
                await self._http.delete(f"{self.base_url}/v1/env/{self.env_id}")
            except Exception as e:  # noqa: BLE001 - 关闭失败不致命
                logger.warning("HttpEnvClient: close failed: %s", e)
            self.env_id = None

    # ---- Env 协议 ----
    async def reset(self, seed: Optional[int] = None,
                    options: Optional[dict] = None) -> tuple[dict, dict]:
        if self.env_id is None:
            raise RuntimeError("env not created; call create() first")
        body: Dict[str, Any] = {}
        if seed is not None:
            body["seed"] = seed
        if options is not None:
            body["options"] = options
        r = await self._http.post(f"{self.base_url}/v1/env/{self.env_id}/reset", json=body)
        r.raise_for_status()
        data = r.json()
        return data.get("obs", {}), data.get("info", {})

    async def step(self, action: str) -> tuple[dict, float, bool, bool, dict]:
        if self.env_id is None:
            raise RuntimeError("env not created; call create() first")
        r = await self._http.post(f"{self.base_url}/v1/env/{self.env_id}/step",
                                  json={"action": action})
        r.raise_for_status()
        data = r.json()
        return (
            data.get("obs", {}),
            float(data.get("reward", 0.0)),
            bool(data.get("terminated", False)),
            bool(data.get("truncated", False)),
            data.get("info", {}),
        )