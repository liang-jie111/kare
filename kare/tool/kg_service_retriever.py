"""KgServiceRetriever（kare.tool）——纯查询服务的 KG 知识检索器。

从 tsb_conv 的 KgServiceRetriever 提炼：**不依赖本地索引 / embedding**，
POST 查询服务即可取回知识图谱检索结果。

请求：POST {endpoint}/query
    {"query": query, "mode": mode, "project_id": [...], "config": query_config}
响应：{"KG": [{"id", "summary", "content"}, ...]}

`reflective_retrieve`（反思检索）：POST {endpoint}
    {"retrieval_id": ..., "is_supplement_retrieval": ..., "history_dialog": [...],
     "current_query": ..., "knowledge_gaps": [...], "reference_queries": [...],
     "extInfo": {}, "mode": ..., "project_id": [...], "config": {...}}
响应（主检索 is_supplement_retrieval=False）：{"knowledges": [{knowledge_id, summary, content}, ...]}
响应（补检索 is_supplement_retrieval=True）：{"<gap_id>": [{knowledge_id, summary, content}, ...], ...}

`retrieve` 返回 [{knowledge_id, summary, content, score=0.0}]；
`reflective_retrieve` 返回 Dict[key, [{knowledge_id, summary, content, score=0.0}]]
（score 固定 0.0 占位，KG 服务不提供相关性分数；召回顺序由服务返回列表保证）。
两方法的异常/超时均 fail-open 为 `[]` / `{}`（仅 warning，不抛）。
连接管理对齐 `llm.py`：未注入 client 时走模块级共享池（按 (endpoint, timeout)
复用 AsyncClient，显式 limits），不逐次新建 TCP 连接。

满足 RagTalker 的 retriever 接口（`retrieve(query, top_k)`）。
`query_config` 为服务端检索调参，由调用方在配置中提供（kare 不内置业务默认值）。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import httpx

logger = logging.getLogger(__name__)


# ==================== 共享连接池 ====================

# 对齐 llm.py：模块级按 (endpoint, timeout) 共享 AsyncClient（显式 limits），
# 避免每次检索新建 TCP 连接（高并发短连接的 TIME_WAIT 堆积 + 端口卫生）。
_SHARED_CLIENTS: Dict[Tuple[str, float], "httpx.AsyncClient"] = {}
_SHARED_LIMITS_DEFAULT = {
    "max_connections": 50,
    "max_keepalive_connections": 20,
    "keepalive_expiry": 30,
}


def _get_or_create_client(endpoint: str, timeout: float) -> "httpx.AsyncClient":
    """模块级 AsyncClient 工厂：同 (endpoint, timeout) 复用，新建时应用显式 limits。"""
    key = (endpoint, float(timeout))
    client = _SHARED_CLIENTS.get(key)
    if client is not None and not client.is_closed:
        return client
    client = httpx.AsyncClient(
        timeout=timeout,
        limits=httpx.Limits(**_SHARED_LIMITS_DEFAULT),
    )
    _SHARED_CLIENTS[key] = client
    return client


class KgServiceRetriever:
    """对接 KG 查询服务的检索器（纯查询，无本地状态）。"""

    def __init__(
        self,
        endpoint: str,
        top_k: int = -1,          # -1 / None / <=0 = 不截断
        *,
        mode: str = "G-global",
        project_id: Any = "TSB",  # 标量或 list
        query_config: Optional[Dict[str, Any]] = None,
        timeout: float = 10.0,
        client: Optional[httpx.AsyncClient] = None,   # 可选注入（测试）；None 走模块级共享池
    ):
        self.endpoint = endpoint
        self.top_k = top_k
        self.mode = mode
        self.project_id = project_id
        self.query_config = query_config or {}
        self.timeout = float(timeout)
        self._client = (client if client is not None
                        else _get_or_create_client(endpoint, self.timeout))

    async def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """调用 KG 查询服务，返回 [{knowledge_id, summary, content, score}]。

        top_k 截断；-1 / None / <=0 不截断（KG 服务返回顺序即相关性顺序）。
        """
        if not self.endpoint or not query:
            return []

        payload = {
            "query": query,
            "mode": self.mode,
            "project_id": self.project_id if isinstance(self.project_id, list) else [self.project_id],
            "config": self.query_config,
        }
        try:
            resp = await self._client.post(self.endpoint, json=payload)
            resp.raise_for_status()
            data = resp.json() or {}
        except Exception as e:  # noqa: BLE001 - 查询失败不致命
            logger.warning("KgServiceRetriever: query failed: %s", e)
            return []

        results: List[Dict[str, Any]] = []
        for item in data.get("KG", []) or []:
            kid = item.get("id", "")
            if not kid:
                continue
            results.append({
                "knowledge_id": kid,
                "summary": item.get("summary", "") or "",
                "content": item.get("content", "") or "",
                "score": 0.0,   # KG 服务不提供分数，0.0 占位
            })

        k = top_k if top_k is not None else self.top_k
        if k is not None and k > 0:
            results = results[:k]
        return results

    async def reflective_retrieve(
        self,
        retrieval_id: str,
        is_supplement_retrieval: bool,
        history_dialog: List[Dict[str, Any]],
        current_query: str,
        knowledge_gaps: Optional[List[Dict[str, Any]]] = None,
        reference_queries: Optional[List[Dict[str, Any]]] = None,
        top_k: Optional[int] = None,
        extInfo: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """反思检索接口：POST {endpoint}，返回 Dict[key, [{knowledge_id, summary, content, score}]]。

        响应形态随 `is_supplement_retrieval`：
        - False（主检索）→ {"knowledges": [...]}；
        - True（补检索） → {"<gap_id>": [...], ...}。
        返回统一为 dict（key = 响应顶层 key）；对**每一个 key** 截 `top_k` 条、
        并给每条知识**覆盖 `score: 0.0`**（KG 服务不提供分数，占位统一）。
        `knowledge_id` 为空 / 条目非 dict → 丢弃该条。异常/超时/响应非 dict → {}（fail-open）。

        假设（待接口方确认）：主检索也带 `knowledge_gaps=[]` / `reference_queries=[]`
        与 `current_query`；`retrieval_id` 调用方直接传 session_id。
        """
        if not self.endpoint or not current_query:
            return {}

        payload = {
            "retrieval_id": retrieval_id,
            "is_supplement_retrieval": bool(is_supplement_retrieval),
            "history_dialog": history_dialog or [],
            "current_query": current_query,
            "knowledge_gaps": knowledge_gaps or [],
            "reference_queries": reference_queries or [],
            "extInfo": extInfo or {},
            "mode": self.mode,
            "project_id": self.project_id if isinstance(self.project_id, list) else [self.project_id],
            "config": self.query_config,
        }
        try:
            resp = await self._client.post(self.endpoint, json=payload)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:  # noqa: BLE001 - 查询失败不致命
            logger.warning("KgServiceRetriever: reflective query failed: %s", e)
            return {}
        if not isinstance(data, dict):
            return {}

        k = top_k if top_k is not None else self.top_k
        out: Dict[str, List[Dict[str, Any]]] = {}
        for key, items in data.items():
            docs: List[Dict[str, Any]] = []
            for it in (items or []):
                if not isinstance(it, dict):
                    continue
                kid = str(it.get("knowledge_id") or it.get("id") or "").strip()
                if not kid:
                    continue
                docs.append({
                    "knowledge_id": kid,
                    "summary": it.get("summary", "") or "",
                    "content": it.get("content", "") or "",
                    "score": 0.0,   # 恒 0.0 占位（覆盖响应原值）
                })
            if k is not None and k > 0:
                docs = docs[:k]
            out[key] = docs
        return out

    async def close(self) -> None:
        # 连接由模块级共享池持有（多个实例/端点配置共用，进程生命周期内复用），
        # 实例 close 不关池——避免误伤共享同一 client 的其他实例；注入的 client
        # 归调用方管。no-op（统一接口）。
        pass