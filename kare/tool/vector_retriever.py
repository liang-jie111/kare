"""VectorRetriever：内存向量检索器（kare.tool）。

从 tsb_conv 的 KnowledgeRetriever 提炼，去掉 xlsx 数据库 / 磁盘缓存 / ReRanker：
- `build_index(docs)`：预计算所有文档向量（幂等重建，覆盖旧索引）
- `retrieve(query, top_k)`：embed(query) → cosine → top_k（每条带 score）

满足 RagTalker 的 retriever 接口（`retrieve(query, top_k)`）。与 EsRetriever 互补：
不需要外部 ES，适合小语料 / 无 ES 环境；语料变化时重建索引即可。

docs 每条含"可嵌入文本"字段 + "答案"字段（如 question/answer 或 summary/content，
按 `embed_field` 取嵌入文本，构建时兼容 summary 回退）。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class VectorRetriever:
    """内存向量检索器：语料预嵌入 + 查询 cosine top-k。"""

    def __init__(self, embedding: Any, *, top_k: int = 5,
                 embed_field: str = "question"):
        self._embedding = embedding       # kare.tool.EmbeddingClient
        self._top_k = top_k
        self._embed_field = embed_field   # docs 中用于嵌入的字段名
        self._docs: List[Dict[str, Any]] = []
        self._vectors: Optional[np.ndarray] = None

    async def build_index(self, docs: List[Dict[str, Any]]) -> None:
        """预计算所有文档向量（幂等重建）。docs 为空则清空索引。"""
        self._docs = list(docs or [])
        texts = [(d.get(self._embed_field) or d.get("summary") or "").strip()
                 for d in self._docs]
        self._vectors = await self._embedding.embed(texts) if texts else None
        logger.info("VectorRetriever: indexed %d docs", len(self._docs))

    async def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """向量检索：embed(query) → cosine → top_k（每条含 score，按相似度降序）。"""
        if self._vectors is None or not self._docs or not query:
            return []
        query_vec = await self._embedding.embed_single(query)
        scores = self._vectors @ query_vec          # 已 L2 归一化，dot 即 cosine
        k = min(top_k or self._top_k, len(scores))
        top = np.argsort(scores)[::-1][:k]
        return [{**self._docs[i], "score": float(scores[i])} for i in top]

    async def close(self) -> None:
        # 内存检索器无外部资源，no-op（与 EsRetriever 保持统一接口，供调用方统一清理）
        pass