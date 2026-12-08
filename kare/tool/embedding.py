"""Embedding 客户端（kare.tool）——OpenAI 兼容 + Bedrock 双 provider。

从 tsb_conv/tool/embedding.py 提炼，保留全部 provider，按 `provider` 字段分发：
- `openai`  → OpenAI 兼容 HTTP 服务（POST {model_url}，body {input, model}）
              或本地 sentence_transformers（model_path / model_name）
- `bedrock` → AWS Bedrock Cohere（cohere.embed-multilingual-v3，body {texts, input_type}）

公共行为：
- **共享连接池**：HTTP 路径复用 kare.tool.llm 的 OpenAI / Bedrock 池（同配置同客户端）
- **批量 + L2 归一化**：分批编码，返回 (N, dim) 归一化向量
- **input_type 语义**（仅 Bedrock Cohere 有意义）：embed → search_document（语料）；
  embed_single → search_query（用户 query）
- **similarity 用 numpy 直接算**（归一化后 dot = cosine），不依赖 sklearn

用法：
    emb = create_embedding({"provider": "bedrock", "model_id": "cohere.embed-multilingual-v3", "api_key": "..."})
    vecs = await emb.embed(["口座開設とは"])        # (1, dim)
    qv = await emb.embed_single("口座を開きたい")     # (dim,)
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from kare.tool.llm import (
    _get_or_create_bedrock_client,
    _get_or_create_openai_client,
    _parse_retry_cfg,
    _run_with_retry,
)

logger = logging.getLogger(__name__)

_COHERE_MAX_BATCH = 96   # Cohere embed v3 单次 texts 上限


# ==================== OpenAI 兼容 Provider ====================

class _OpenAICompatEmbeddingProvider:
    """OpenAI 兼容 HTTP embedding 服务 或 本地 sentence_transformers。"""

    def __init__(self, config: Dict[str, Any]):
        self.model_name = config.get('model_name', 'bge-large-zh')
        self.model_path = config.get('model_path')
        self.model_url = (config.get('model_url') or '').rstrip('/')
        self.api_key = config.get('api_key', '')
        self.batch_size = int(config.get('batch_size', 32))

        self._client = _get_or_create_openai_client(config) if self.model_url else None
        self._retry = _parse_retry_cfg(config)
        self._local_model = None   # 本地 sentence_transformers 延迟加载

    async def embed(self, sentences: List[str],
                    input_type: Optional[str] = None) -> np.ndarray:
        if not sentences:
            return np.zeros((0, 0), dtype=np.float32)
        if self.model_url:
            return await self._embed_http(sentences)
        return await self._embed_local(sentences)

    async def _embed_http(self, sentences: List[str]) -> np.ndarray:
        all_vecs: List[np.ndarray] = []
        for i in range(0, len(sentences), self.batch_size):
            batch = sentences[i:i + self.batch_size]

            async def _do():
                async with self._client.stream(
                    "POST", self.model_url,
                    headers={"Authorization": f"Bearer {self.api_key}",
                             "Content-Type": "application/json"},
                    json={"input": batch, "model": self.model_name},
                ) as resp:
                    resp.raise_for_status()
                    data = json.loads(await resp.aread())
                    try:
                        items = sorted(data["data"], key=lambda x: x.get("index", 0))
                        return np.array([it["embedding"] for it in items], dtype=np.float32)
                    except (KeyError, TypeError) as e:
                        raise ValueError(f"OpenAI embedding 响应格式异常: {e}")

            all_vecs.append(await _run_with_retry(_do, self._retry, "embed", "OpenAI Embedding"))

        return self._normalize(all_vecs)

    async def _embed_local(self, sentences: List[str]) -> np.ndarray:
        model = await self._load_local_model()
        return await asyncio.to_thread(
            lambda: np.asarray(model.encode(sentences, normalize_embeddings=True), dtype=np.float32)
        )

    async def _load_local_model(self):
        if self._local_model is None:
            from sentence_transformers import SentenceTransformer
            self._local_model = await asyncio.to_thread(
                lambda: SentenceTransformer(self.model_path or self.model_name)
            )
        return self._local_model

    @staticmethod
    def _normalize(all_vecs: List[np.ndarray]) -> np.ndarray:
        emb = np.vstack(all_vecs) if len(all_vecs) > 1 else all_vecs[0]
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        return emb / np.where(norms == 0, 1.0, norms)


# ==================== Bedrock Provider ====================

class _BedrockEmbeddingProvider:
    """AWS Bedrock Cohere embedding（cohere.embed-multilingual-v3）。

    endpoint: POST {base_url}/model/{model_id}/invoke，body {texts, input_type, truncate}
    """

    def __init__(self, config: Dict[str, Any]):
        self.base_url = config.get(
            'base_url', 'https://bedrock-runtime.us-west-2.amazonaws.com'
        ).rstrip('/')
        self.model_id = (config.get('model_id')
                         or config.get('model_name')
                         or 'cohere.embed-multilingual-v3')
        self.api_key = config.get('api_key', '')
        self.batch_size = min(max(int(config.get('batch_size', 32)), 1), _COHERE_MAX_BATCH)
        self.truncate = config.get('truncate', 'END')

        self._client = _get_or_create_bedrock_client(config)
        self._retry = _parse_retry_cfg(config)

    async def embed(self, sentences: List[str],
                    input_type: str = "search_document") -> np.ndarray:
        if not sentences:
            return np.zeros((0, 0), dtype=np.float32)

        url = f"{self.base_url}/model/{self.model_id}/invoke"
        all_vecs: List[np.ndarray] = []
        for i in range(0, len(sentences), self.batch_size):
            batch = sentences[i:i + self.batch_size]

            async def _do():
                async with self._client.stream(
                    "POST", url,
                    headers={"Authorization": f"Bearer {self.api_key}",
                             "Content-Type": "application/json",
                             "Accept": "application/json"},
                    json={"texts": batch, "input_type": input_type, "truncate": self.truncate},
                ) as resp:
                    resp.raise_for_status()
                    data = json.loads(await resp.aread())
                    try:
                        return np.array(data["embeddings"], dtype=np.float32)
                    except (KeyError, TypeError) as e:
                        raise ValueError(f"Bedrock embedding 响应格式异常: {e}")

            all_vecs.append(await _run_with_retry(_do, self._retry, "embed", "Bedrock Embedding"))

        emb = np.vstack(all_vecs) if len(all_vecs) > 1 else all_vecs[0]
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        return emb / np.where(norms == 0, 1.0, norms)


# ==================== Facade ====================

class EmbeddingClient:
    """异步 Embedding 处理器 facade：按 provider 分发到 OpenAI 兼容 / Bedrock。"""

    _QUERY_DEFAULT_INPUT_TYPE = "search_query"

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.provider = (config.get('provider') or 'openai').lower()
        if self.provider == 'openai':
            self._impl = _OpenAICompatEmbeddingProvider(config)
        elif self.provider == 'bedrock':
            self._impl = _BedrockEmbeddingProvider(config)
        else:
            raise ValueError(f"未知 embedding provider: {self.provider!r}")

    async def embed(self, sentences: List[str],
                    input_type: Optional[str] = None) -> np.ndarray:
        """批量编码，返回 L2 归一化 shape=(N, dim)。"""
        return await self._impl.embed(sentences, input_type=input_type)

    async def embed_single(self, sentence: str,
                           input_type: Optional[str] = None) -> np.ndarray:
        """编码单句（默认 search_query 语义，供检索侧用）。"""
        it = input_type or self._QUERY_DEFAULT_INPUT_TYPE
        return (await self.embed([sentence], input_type=it))[0]

    @staticmethod
    def similarity(a: np.ndarray, b: np.ndarray) -> float:
        """余弦相似度（向量已 L2 归一化，dot 即 cosine）。"""
        return float(np.dot(np.asarray(a), np.asarray(b)))

    @staticmethod
    def batch_similarity(query_vec: np.ndarray, candidate_vecs: np.ndarray) -> List[float]:
        """query 向量与一批候选向量的余弦相似度列表。"""
        return np.dot(np.asarray(candidate_vecs), np.asarray(query_vec)).tolist()

    async def close(self) -> None:
        # HTTP 连接池与 LLM 共享，不在此关闭；本地模型无需关闭
        pass


def create_embedding(config: Dict[str, Any]) -> EmbeddingClient:
    """从配置创建 EmbeddingClient（provider: openai / bedrock）。"""
    return EmbeddingClient(config)