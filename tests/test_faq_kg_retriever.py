"""FaqKgServiceRetriever 测试（krep_search FAQ 检索器）。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx
import pytest

from kare.tool import FaqKgServiceRetriever


ENDPOINT = "http://10.112.2.46:18805/krep_search"

_SAMPLE_HIT = {
    "knowledge_id": "TSBV5:doc_TSBV5_e8cda7e0a22f:KU_0004",
    "final_score": 0.9970703125,
    "recall_source": "vct",
    "answer": "summary:ATM 手数料無料特典;content:スターワン口座をご利用の…",
    "question": "東京スター銀行のスターワン口座と他社銀行のATM手数料無料回数はどう違いますか？",
    "krep_type": "query",
    "summary_vector": [0.1, 0.2],
    "content_vector": [0.3, 0.4],
    "fusion_vector": [0.5, 0.6],
    "text_vector": [0.7, 0.8],
}


def _make_client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_retrieve_builds_payload_and_parses_hits():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["json"] = json.loads(request.content)
        return httpx.Response(200, json={"total": 1, "hits": [_SAMPLE_HIT]})

    async with _make_client(handler) as client:
        retriever = FaqKgServiceRetriever(ENDPOINT, client=client)
        results = await retriever.retrieve("スターワン口座の提携ATM手数料無料利用回数ルール")

    assert captured["method"] == "POST"
    assert captured["url"] == ENDPOINT
    body = captured["json"]
    assert body["query"] == "スターワン口座の提携ATM手数料無料利用回数ルール"
    assert body["mode"] == "vct"
    assert body["top_k"] == 1
    assert body["if_rerank"] is True
    assert body["project_id"] == "TSBV5"
    assert body["krep_type"] == "query"
    assert body["bm25_top_k"] == 20
    assert body["vector_top_k"] == 20
    assert body["fuse_top_k"] == 20

    assert len(results) == 1
    r = results[0]
    assert r["knowledge_id"] == _SAMPLE_HIT["knowledge_id"]
    assert "question" not in r
    assert "answer" not in r
    assert r["summary"] == "ATM 手数料無料特典"              # 从 "summary:...;content:..." 拆出摘要
    assert r["content"] == "スターワン口座をご利用の…"          # 拆出正文
    assert r["score"] == 0.9970703125                     # score = final_score


@pytest.mark.asyncio
async def test_split_answer_boundary_cases():
    """answer 拆分边界：summary/content 缺位时的取值与丢弃规则。"""
    # 无 content 标记 → content 空 → 该条被丢弃
    hit_no_content = {**_SAMPLE_HIT, "answer": "summary:ATM 手数料無料特典"}
    async with _make_client(
            lambda r: httpx.Response(200, json={"total": 1, "hits": [hit_no_content]})) as client:
        retriever = FaqKgServiceRetriever(ENDPOINT, client=client)
        assert await retriever.retrieve("q") == [], "缺 content 的知识点应被丢弃"

    # 纯文本（无 summary 前缀）→ summary 空串、content 为原文 → 保留
    hit_plain = {**_SAMPLE_HIT, "answer": "スターワン口座をご利用の…"}
    async with _make_client(
            lambda r: httpx.Response(200, json={"total": 1, "hits": [hit_plain]})) as client:
        retriever = FaqKgServiceRetriever(ENDPOINT, client=client)
        r = (await retriever.retrieve("q"))[0]
        assert r["summary"] == ""
        assert r["content"] == "スターワン口座をご利用の…"

    # "content:..." 无前缀 → 无 ";content:" 分隔 → 按纯文本保留整串（含 content: 前缀）
    hit_content_prefix = {**_SAMPLE_HIT, "answer": "content:正文のみ"}
    async with _make_client(
            lambda r: httpx.Response(200, json={"total": 1, "hits": [hit_content_prefix]})) as client:
        retriever = FaqKgServiceRetriever(ENDPOINT, client=client)
        r = (await retriever.retrieve("q"))[0]
        assert r["summary"] == ""
        assert r["content"] == "content:正文のみ"


@pytest.mark.asyncio
async def test_retrieve_top_k_overrides_default():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["json"] = json.loads(request.content)
        return httpx.Response(200, json={"total": 0, "hits": []})

    async with _make_client(handler) as client:
        retriever = FaqKgServiceRetriever(ENDPOINT, client=client)
        await retriever.retrieve("q", top_k=5)

    assert captured["json"]["top_k"] == 5


@pytest.mark.asyncio
async def test_selected_vector_default_returns_all_present():
    async with _make_client(lambda r: httpx.Response(200, json={"total": 1, "hits": [_SAMPLE_HIT]})) as client:
        retriever = FaqKgServiceRetriever(ENDPOINT, client=client)
        results = await retriever.retrieve("q")

    r = results[0]
    assert r["summary_vector"] == [0.1, 0.2]
    assert r["content_vector"] == [0.3, 0.4]
    assert r["fusion_vector"] == [0.5, 0.6]
    assert r["text_vector"] == [0.7, 0.8]


@pytest.mark.asyncio
async def test_selected_vector_skips_missing_fields():
    hit = {k: v for k, v in _SAMPLE_HIT.items() if k not in ("fusion_vector", "text_vector")}

    async with _make_client(lambda r: httpx.Response(200, json={"total": 1, "hits": [hit]})) as client:
        retriever = FaqKgServiceRetriever(ENDPOINT, client=client)
        results = await retriever.retrieve("q")

    r = results[0]
    assert "summary_vector" in r and "content_vector" in r
    assert "fusion_vector" not in r and "text_vector" not in r, "缺失向量字段不应产生 key"


@pytest.mark.asyncio
async def test_selected_vector_custom_whitelist():
    async with _make_client(lambda r: httpx.Response(200, json={"total": 1, "hits": [_SAMPLE_HIT]})) as client:
        retriever = FaqKgServiceRetriever(ENDPOINT, client=client, selected_vector=["content_vector"])
        results = await retriever.retrieve("q")

    r = results[0]
    assert r["content_vector"] == [0.3, 0.4]
    assert "summary_vector" not in r
    assert "fusion_vector" not in r and "text_vector" not in r


@pytest.mark.asyncio
async def test_retrieve_failure_returns_empty():
    async with _make_client(lambda r: httpx.Response(500)) as client:
        retriever = FaqKgServiceRetriever(ENDPOINT, client=client)
        assert await retriever.retrieve("q") == []

    async with _make_client(lambda r: (_ for _ in ()).throw(RuntimeError("boom"))) as client:
        retriever = FaqKgServiceRetriever(ENDPOINT, client=client)
        assert await retriever.retrieve("q") == []


@pytest.mark.asyncio
async def test_retrieve_empty_inputs_no_request():
    called = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        called["n"] += 1
        return httpx.Response(200, json={"total": 0, "hits": []})

    async with _make_client(handler) as client:
        retriever = FaqKgServiceRetriever(ENDPOINT, client=client)
        assert await retriever.retrieve("") == []
        assert await retriever.retrieve("q", top_k=1) == []  # 正常路径不触发
        assert called["n"] == 1, "空 query 不应发请求"

    async with _make_client(handler) as client:
        retriever = FaqKgServiceRetriever("", client=client)
        assert await retriever.retrieve("q") == []
        assert called["n"] == 1, "空 endpoint 不应发请求"


@pytest.mark.asyncio
async def test_close_noop():
    async with _make_client(lambda r: httpx.Response(200, json={"total": 0, "hits": []})) as client:
        retriever = FaqKgServiceRetriever(ENDPOINT, client=client)
        await retriever.close()  # 不抛、无副作用