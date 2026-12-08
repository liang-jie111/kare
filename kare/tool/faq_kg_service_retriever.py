"""FaqKgServiceRetriever（kare.tool）——纯查询服务的 FAQ 知识库检索器。

对接 krep_search 检索服务（FAQ 知识库，vct 模式 + rerank）：
POST 查询即可取回带相关性的 FAQ 召回结果。

请求：POST {endpoint}（完整 URL，如 http://10.112.2.46:18805/krep_search）
    {"query", "mode", "top_k", "if_rerank", "project_id", "krep_type",
     "bm25_top_k", "vector_top_k", "fuse_top_k"}
响应：{"total", "hits": [{knowledge_id, final_score, recall_source,
       answer, question, krep_type, summary_vector, content_vector, ...}]}

返回 [{knowledge_id, summary, content, score=final_score} + selected_vector 指定的向量字段]
（answer 拆为 summary/content；summary 空→""；content 空→丢弃该条；score 为服务端 rerank 相关性分数）。

满足 RagTalker 的 retriever 接口（`retrieve(query, top_k)`）。
请求体调参字段由调用方构造时提供，默认值按 FAQ 服务的 vct 检索配置。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)

# 默认返回的向量字段白名单（服务端可能返回的向量类字段）
_DEFAULT_SELECTED_VECTOR = ["summary_vector", "content_vector", "fusion_vector", "text_vector"]


def _split_answer(answer: str) -> tuple[str, str]:
    """把 krep_search 的 answer（"summary:<摘要>;content:<正文>"）解析为 (summary, content)。

    - 无 summary 前缀/摘要为空 → summary 返回空串
    - 无 content 标记 → content 返回空串（调用方据此丢弃该知识点）
    """
    text = (answer or "").strip()
    if not text:
        return "", ""
    if ";content:" in text:
        head, content = text.split(";content:", 1)
        content = content.strip()
        summary = head[len("summary:"):].strip() if head.startswith("summary:") else head.strip()
    elif text.startswith("summary:"):
        summary = text[len("summary:"):].strip()
        content = ""
    else:
        summary, content = "", text
    return summary, content


class FaqKgServiceRetriever:
    """对接 krep_search 服务的 FAQ 知识库检索器（纯查询，无本地状态）。"""

    def __init__(
        self,
        endpoint: str,
        *,
        mode: str = "vct",
        top_k: int = 1,                 # 服务端返回条数（请求体字段，非本地截断）
        if_rerank: bool = True,
        project_id: str = "TSBV5",
        krep_type: str = "query",
        bm25_top_k: int = 20,
        vector_top_k: int = 20,
        fuse_top_k: int = 20,
        selected_vector: Optional[List[str]] = None,  # 返回的向量字段白名单；None → 默认四类
        timeout: float = 10.0,
        client: Optional[httpx.AsyncClient] = None,   # 可选注入（测试）；None 每次自建
    ):
        self.endpoint = endpoint
        self.mode = mode
        self.top_k = top_k
        self.if_rerank = if_rerank
        self.project_id = project_id
        self.krep_type = krep_type
        self.bm25_top_k = bm25_top_k
        self.vector_top_k = vector_top_k
        self.fuse_top_k = fuse_top_k
        self.selected_vector = list(selected_vector) if selected_vector is not None else list(_DEFAULT_SELECTED_VECTOR)
        self.timeout = float(timeout)
        self._client = client

    async def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """调用 krep_search，返回 [{knowledge_id, summary, content, score, <向量字段>...}]。

        top_k 覆盖请求体 top_k（服务端返回条数）；None 用构造默认。
        向量字段按 selected_vector 白名单从 hit 取（缺失的跳过）。
        answer 字段按 _split_answer 拆为 summary/content；content 为空的知识点丢弃。
        """
        if not self.endpoint or not query:
            return []

        payload = {
            "query": query,
            "mode": self.mode,
            "top_k": top_k if top_k is not None else self.top_k,
            "if_rerank": self.if_rerank,
            "project_id": self.project_id,
            "krep_type": self.krep_type,
            "bm25_top_k": self.bm25_top_k,
            "vector_top_k": self.vector_top_k,
            "fuse_top_k": self.fuse_top_k,
        }
        try:
            if self._client is not None:
                resp = await self._client.post(self.endpoint, json=payload)
            else:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    resp = await client.post(self.endpoint, json=payload)
            resp.raise_for_status()
            data = resp.json() or {}
        except Exception as e:  # noqa: BLE001 - 查询失败不致命
            logger.warning("FaqKgServiceRetriever: query failed: %s", e)
            return []

        results: List[Dict[str, Any]] = []
        for item in data.get("hits", []) or []:
            kid = item.get("knowledge_id", "")
            if not kid:
                continue
            summary, content = _split_answer(item.get("answer", "") or "")
            if not content:
                continue                      # content 为空 → 丢弃该条知识点
            row = {
                "knowledge_id": kid,
                "summary": summary,           # 空摘要 → ""
                "content": content,
                "score": float(item.get("final_score", 0.0) or 0.0),
            }
            for field in self.selected_vector:
                if field in item:          # hit 里存在该向量字段才带出（缺失跳过）
                    row[field] = item[field]
            results.append(row)
        return results

    async def close(self) -> None:
        # 纯查询服务无本地资源（每次调用独立 httpx client），no-op（统一接口）
        pass