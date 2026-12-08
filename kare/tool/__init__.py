"""kare.tool: 基础工具层（LLM、Embedding、检索器、CLI 对话等）。"""

from kare.tool.llm import LLMClient, create_llm
from kare.tool.embedding import EmbeddingClient, create_embedding
from kare.tool.es import EsRetriever
from kare.tool.vector_retriever import VectorRetriever
from kare.tool.kg_service_retriever import KgServiceRetriever
from kare.tool.faq_kg_service_retriever import FaqKgServiceRetriever
from kare.tool.semantic_cache_retriever import CachedContext, SemanticCacheRetriever
from kare.tool.env_client import HttpEnvClient
from kare.tool.cli import run_chat_cli

__all__ = [
    "LLMClient",
    "EmbeddingClient",
    "EsRetriever",
    "VectorRetriever",
    "KgServiceRetriever",
    "FaqKgServiceRetriever",
    "SemanticCacheRetriever",
    "CachedContext",
    "HttpEnvClient",
    "run_chat_cli",
    "create_llm",
    "create_embedding",
]