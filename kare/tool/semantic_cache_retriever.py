"""语义相似度缓存（适配 KARE）。

从 VoiceAgentRAG/voice_optimized_rag/core/semantic_cache.py 改造而来，作为「预取上下文 → 命中缓存零延迟返回」
的桥梁：上游（如 Slow Thinker）把预取上下文 `put` 进来，下游（如 Fast Talker）用 `retrieve` 按语义相似度命中。
内部用 FAISS `IndexFlatIP` 做 sub-millisecond 余弦相似度检索（向量已 L2 归一化，内积即 cosine）。

用法：
    cache = SemanticCacheRetriever(dimension=128)
    await cache.put(emb, embedding_type="summary_vector", knowledge_id="TSBV5:doc_x",
                    summary="...", content="...", content_type=CONTENT_TYPE_RAW, score=0.9)
    results = await cache.retrieve(query_emb, top_k=3)
    # results: [{embedding_type, knowledge_id, summary, content, content_type, score, ...}]，按 score 降序，不含 embedding
    # 指标见 cache._metrics.summary()（Timer 记录的 cache_lookup 延迟 / cache_hit / cache_miss）
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

try:  # faiss 为可选依赖：不可用时模块仍可导入，仅 SemanticCacheRetriever 实例化/操作时报错
    import faiss
except ImportError:  # pragma: no cover
    faiss = None

from kare.tool.metrics import MetricsCollector, Timer

logger = logging.getLogger(__name__)

# content_type 候选值
CONTENT_TYPE_RAW = "raw"            # 直接来自远程知识库，未加工的知识
CONTENT_TYPE_GENERATED = "generated"  # 针对预生成问题、结合召回知识生成的答案（对应 predict_vector）

# embedding_type 候选值
EMBEDDING_TYPE_SUMMARY = "summary_vector"
EMBEDDING_TYPE_CONTENT = "content_vector"
EMBEDDING_TYPE_FUSION = "fusion_vector"
EMBEDDING_TYPE_TEXT = "text_vector"
EMBEDDING_TYPE_PREDICT = "predict_vector"
EMBEDDING_TYPE_USER_QUERY = "user_query"   # 用户 query 向量（知识复用缓存）


@dataclass
class CachedContext:
    """缓存上下文条目。

    属性释义：
    - embedding：向量（np.ndarray，to_dict 时排除，不可 JSON 序列化）
    - embedding_type：向量类型标签，候选值见 EMBEDDING_TYPE_*（summary_vector/content_vector/
      fusion_vector/text_vector/predict_vector）
    - knowledge_id：知识 ID
    - summary：摘要（知识点标题/问题概述；generated 知识点为其预测问题）
    - content：内容文本
    - content_type：内容类型，候选值 raw（原始知识）/ generated（预生成答案，对应 predict_vector）
    - score：相似度得分
    - created_at：创建时间戳
    - ttl：过期时长（秒），基于 last_accessed 滑动判断
    - access_count：访问次数
    - last_accessed：最后访问时间戳
    """

    embedding: np.ndarray
    embedding_type: str
    knowledge_id: str
    summary: str
    content: str
    content_type: str = CONTENT_TYPE_RAW
    score: float = 1.0
    created_at: float = field(default_factory=time.time)
    ttl: float = 300.0
    access_count: int = 0
    last_accessed: float = field(default_factory=time.time)

    @property
    def is_expired(self) -> bool:
        """滑动过期：距最后访问超过 ttl 秒才过期（热点条目被命中后刷新续期）。"""
        return (time.time() - self.last_accessed) > self.ttl

    def to_dict(self) -> Dict[str, Any]:
        """聚合除 embedding 外的所有属性为字典。"""
        return {
            "embedding_type": self.embedding_type,
            "knowledge_id": self.knowledge_id,
            "summary": self.summary,
            "content": self.content,
            "content_type": self.content_type,
            "score": self.score,
            "created_at": self.created_at,
            "ttl": self.ttl,
            "access_count": self.access_count,
            "last_accessed": self.last_accessed,
        }


class SemanticCacheRetriever:
    """内存语义相似度缓存，FAISS 索引 + 内积检索。"""

    def __init__(
        self,
        dimension: int,
        max_size: int = 1000,
        default_ttl: float = 300.0,
        similarity_threshold: float = 0.75,
    ) -> None:
        self._dimension = dimension
        self._max_size = max_size
        self._default_ttl = default_ttl
        self._similarity_threshold = similarity_threshold
        self._metrics = MetricsCollector()
        self._lock = asyncio.Lock()

        if faiss is None:  # pragma: no cover
            raise ImportError(
                "SemanticCacheRetriever 需要 faiss：pip install faiss-cpu")
        self._entries: List[CachedContext] = []
        self._index = faiss.IndexFlatIP(dimension)  # 内积索引（归一化后即 cosine）

    @property
    def size(self) -> int:
        return len(self._entries)

    async def put(
        self,
        embedding: np.ndarray,
        embedding_type: str,
        knowledge_id: str,
        summary: str,
        content: str,
        content_type: str = CONTENT_TYPE_RAW,
        score: float = 1.0,
        ttl: Optional[float] = None,
    ) -> None:
        """写入一条上下文条目。

        Args:
            embedding: 该上下文对应的向量。
            embedding_type: 向量类型标签（候选值见 EMBEDDING_TYPE_*）。
            knowledge_id: 知识 ID。
            summary: 摘要（知识点标题/问题概述）。
            content: 内容文本。
            content_type: 内容类型（CONTENT_TYPE_RAW / CONTENT_TYPE_GENERATED），默认 raw。
            score: 相关度得分（0-1）。
            ttl: 过期时长（秒），None 用默认。
        """
        async with self._lock:
            # 去重：在索引库中检索 embedding，相似分 >= 0.95 且索引有效且 content 一致时，原地更新
            if self._index.ntotal > 0:
                query = embedding.reshape(1, -1).astype(np.float32).copy()
                faiss.normalize_L2(query)
                scores, indices = self._index.search(query, 1)
                if scores[0][0] >= 0.95 and indices[0][0] != -1:
                    idx = int(indices[0][0])
                    if idx < len(self._entries) and self._entries[idx].content == content:
                        self._entries[idx].embedding = embedding
                        self._entries[idx].embedding_type = embedding_type
                        self._entries[idx].knowledge_id = knowledge_id
                        self._entries[idx].content_type = content_type
                        self._entries[idx].score = score
                        self._entries[idx].created_at = time.time()
                        return

            # 淘汰过期条目
            self._evict_expired()

            # 容量满时淘汰最久未访问条目（LRU）
            if len(self._entries) >= self._max_size:
                self._evict_lru()

            # 新增条目
            emb = embedding.reshape(1, -1).astype(np.float32).copy()
            faiss.normalize_L2(emb)
            self._index.add(emb)
            self._entries.append(CachedContext(
                embedding=embedding,
                embedding_type=embedding_type,
                knowledge_id=knowledge_id,
                summary=summary,
                content=content,
                content_type=content_type,
                score=score,
                ttl=ttl if ttl is not None else self._default_ttl,
            ))

    async def retrieve(
        self,
        query_embedding: np.ndarray,
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """按语义相似度检索缓存上下文，返回 to_dict 列表（按 score 降序）。

        Args:
            query_embedding: 查询向量（np.ndarray，未归一化亦可，内部会 L2 归一化）。
            top_k: 最多返回条数，None 用默认 5。

        Returns:
            List[Dict]，每条为 CachedContext.to_dict()（不含 embedding），按 score 降序。
        """
        with Timer(self._metrics, "semantic_cache", "cache_lookup"):
            k = top_k if top_k is not None else 5

            async with self._lock:
                if self._index.ntotal == 0:
                    self._metrics.increment("cache_miss")
                    return []

                query = query_embedding.reshape(1, -1).astype(np.float32).copy()
                faiss.normalize_L2(query)

                k = min(k, self._index.ntotal)
                scores, indices = self._index.search(query, k)

                results: List[Dict[str, Any]] = []
                now = time.time()
                for score, idx in zip(scores[0], indices[0]):
                    if idx == -1 or idx >= len(self._entries):
                        continue
                    entry = self._entries[idx]
                    if entry.is_expired:
                        continue
                    if score >= self._similarity_threshold:
                        entry.access_count += 1
                        entry.last_accessed = now
                        entry.score = float(score)  # 写入 faiss 检索分
                        results.append(entry.to_dict())

                if results:
                    self._metrics.increment("cache_hit")
                    logger.debug("Cache hit: %d results (best score: %.3f)", len(results), scores[0][0])
                else:
                    self._metrics.increment("cache_miss")
                    logger.debug("Cache miss (best score: %.3f < threshold %.3f)",
                                 scores[0][0], self._similarity_threshold)

                return sorted(results, key=lambda d: d["score"], reverse=True)

    async def clear(self) -> None:
        """清空所有缓存条目。"""
        async with self._lock:
            self._entries.clear()
            self._index = faiss.IndexFlatIP(self._dimension)

    async def clear_stale(self, max_age: Optional[float] = None) -> int:
        """移除过期条目，返回移除数量。"""
        async with self._lock:
            return self._evict_expired(max_age)

    def _evict_expired(self, max_age: Optional[float] = None) -> int:
        """移除过期条目（须在锁内调用）。过期基准为 last_accessed，可选 max_age 额外收紧。"""
        now = time.time()
        to_keep: List[int] = []
        removed = 0

        for i, entry in enumerate(self._entries):
            expired = entry.is_expired
            if max_age is not None:
                expired = expired or (now - entry.last_accessed) > max_age
            if not expired:
                to_keep.append(i)
            else:
                removed += 1

        if removed > 0:
            self._rebuild_index(to_keep)
            logger.debug("Evicted %d expired entries", removed)

        return removed

    def _evict_lru(self) -> None:
        """移除最久未访问条目（须在锁内调用）。"""
        if not self._entries:
            return

        lru_idx = min(range(len(self._entries)), key=lambda i: self._entries[i].last_accessed)
        to_keep = [i for i in range(len(self._entries)) if i != lru_idx]
        self._rebuild_index(to_keep)
        logger.debug("Evicted LRU entry")

    def _rebuild_index(self, keep_indices: List[int]) -> None:
        """仅保留指定条目重建 FAISS 索引（FAISS 扁平索引不支持单条删除）。"""
        kept_entries = [self._entries[i] for i in keep_indices]
        self._entries = kept_entries

        self._index = faiss.IndexFlatIP(self._dimension)
        if kept_entries:
            embeddings = np.stack([e.embedding for e in kept_entries]).astype(np.float32)
            faiss.normalize_L2(embeddings)
            self._index.add(embeddings)