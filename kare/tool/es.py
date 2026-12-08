"""ES 向量检索器（kare.tool）——从 tsb_conv/tool/es.py 提炼。

只保留 RAG 运行时需要的两块：
- `retrieve(query, top_k)`：query → embedding → ES cosine 检索 → top-k 问答
  （**直接满足 RagTalker 的 retriever 接口**）
- `build_index(docs)`：离线/启动期把问答对（embedding 后）写入 ES 索引

去掉：xlsx 加载（离线灌库的 Excel 解析属业务侧，kare 不感知来源）、
索引管理细节（create/delete 索引由调用方用 raw ES 管理）。

用法：
    retriever = EsRetriever(index_name="qa", url="http://127.0.0.1:9200", embedding=emb)
    docs = await retriever.retrieve("口座を開きたい", top_k=5)
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class EsRetriever:
    """ES 向量检索器：query → embedding → cosine top-k 问答。"""

    def __init__(
        self,
        *,
        index_name: str,
        url: str = "http://127.0.0.1:9200",
        embedding: Any = None,        # kare.tool.EmbeddingClient（用于 query/文档编码）
        min_score: float = 0.0,       # 相似度下限，低于则丢弃
    ):
        self.index_name = index_name
        self._url = url
        self._embedding = embedding
        self._min_score = min_score
        self._client = None

    async def _get_client(self):
        if self._client is None:
            from elasticsearch import AsyncElasticsearch   # 延迟导入，避免硬依赖
            self._client = AsyncElasticsearch(hosts=[self._url], request_timeout=30)
        return self._client

    # ---------------------- 运行时检索 ----------------------

    async def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """向量检索：query embedding → ES cosine → top-k 问答（question/answer/score）。

        满足 RagTalker 的 retriever 接口。检索失败返回 []（由 Talker 走知识不足出口）。
        """
        client = await self._get_client()
        query_vector = (await self._embedding.embed_single(query)).tolist()
        body = {
            "size": top_k,
            "query": {
                "script_score": {
                    "query": {"match_all": {}},
                    "script": {
                        "source": "cosineSimilarity(params.query_vector, 'question_vector') + 1.0",
                        "params": {"query_vector": query_vector},
                    },
                },
            },
            "_source": ["question", "answer", "chunk_index"],
        }
        try:
            response = await client.search(index=self.index_name, body=body)
        except Exception as e:  # noqa: BLE001 - 检索失败不致命
            logger.warning("EsRetriever: search failed: %s", e)
            return []

        results: List[Dict[str, Any]] = []
        for hit in response.get('hits', {}).get('hits', []):
            score = hit['_score'] - 1.0   # 还原 cosine similarity
            if score < self._min_score:
                continue
            src = hit.get('_source', {})
            results.append({
                'question': src.get('question', ''),
                'answer': src.get('answer', ''),
                'chunk_index': src.get('chunk_index', 0),
                'score': score,
            })
        return results

    # ---------------------- 离线灌库 ----------------------

    async def count(self) -> int:
        """索引现有文档数（幂等灌库时判空用）。"""
        client = await self._get_client()
        try:
            resp = await client.count(index=self.index_name)
            return int(resp.get('count', 0))
        except Exception as e:  # noqa: BLE001 - 索引不存在等视为 0
            logger.warning("EsRetriever: count failed: %s", e)
            return 0

    async def build_index(self, docs: List[Dict[str, Any]],
                          vector_dims: int, chunk_size: int = 100) -> int:
        """把问答对写入 ES 索引（embedding 后 bulk 写入）。

        Args:
            docs: [{"question", "answer", "chunk_index"?}]——来源（xlsx/CSV/手工）由调用方决定
            vector_dims: 向量维度（建索引时指定）
            chunk_size: 每批写入条数

        Returns:
            成功写入条数
        """
        client = await self._get_client()

        # 确保索引存在（向量 mapping 只建一次）
        mapping = {
            "mappings": {
                "dynamic": "strict",
                "properties": {
                    "question_vector": {
                        "type": "dense_vector", "dims": vector_dims,
                        "index": True, "similarity": "cosine",
                    },
                    "question": {"type": "text"},
                    "answer": {"type": "text"},
                    "chunk_index": {"type": "integer"},
                },
            },
        }
        if not await client.indices.exists(index=self.index_name):
            await client.indices.create(index=self.index_name, body=mapping)

        # 批量嵌入 question
        questions = [(d.get('question') or '').strip() for d in docs]
        vectors = await self._embedding.embed(questions)   # (N, dim)

        written = 0
        for i in range(0, len(docs), chunk_size):
            bulk_body = []
            for d, vec in zip(docs[i:i + chunk_size], vectors[i:i + chunk_size]):
                bulk_body.append({"index": {"_index": self.index_name,
                                            "_id": str(uuid.uuid4())}})
                bulk_body.append({
                    "question_vector": vec.tolist(),
                    "question": (d.get('question') or '').strip(),
                    "answer": (d.get('answer') or '').strip(),
                    "chunk_index": d.get('chunk_index', 0),
                })
            response = await client.bulk(body=bulk_body)
            if response.get('errors'):
                logger.warning("EsRetriever: bulk index 部分错误: %s",
                               [i.get('index', {}).get('error') for i in response.get('items', [])])
            else:
                written += len(docs[i:i + chunk_size])
        return written

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None