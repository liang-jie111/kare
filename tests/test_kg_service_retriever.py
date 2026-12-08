"""KgServiceRetriever.reflective_retrieve 测试（反思检索接口）+ 共享连接池测试。

对照 spec：`shx_test/kare/reflection_retrieval/demands/demand_branch2_reflection_retrieval.md` §2
与接口样例 `demand_branch2_reflection_retrieval.jsonl`（第 1 行请求体、第 2/3 行两种响应）。
共享连接池部分对应时延优化第 1 步 P0-1（对齐 llm.py 模式）。

运行（cwd = 仓库根）：
    conda run -n py311 python -m pytest tests/test_kg_service_retriever.py -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx
import pytest

from kare.tool import KgServiceRetriever
from kare.tool.kg_service_retriever import _SHARED_CLIENTS, _get_or_create_client


ENDPOINT = "http://10.112.2.46:18805/query_reflect"

# 照抄 demand_branch2_reflection_retrieval.jsonl 第 1 行请求体里的知识点
_KG_1_DOCS = [
    {
        "knowledge_id": "TSBV4:doc_TSBV4_4e221628f508:KU_0002",
        "summary": "外国籍顧客の口座開設時に在留資格別に必要な提出書類",
        "content": "外国籍のお客さまの口座開設時には、在留資格により必要な書類…",
        "score": 0.83,   # 响应若带 score，应被覆盖成 0.0
    },
    {
        "knowledge_id": "TSBV4:doc_TSBV4_21f9db32de83:KU_0002",
        "summary": "在留資格別（永住権有無・特定資格区分）の口座開設提出書類要件と原本提示義務の詳細規定",
        "content": "外国籍のお客さまの口座開設時においては、在留資格に応じ…",
    },
]
_KG_2_DOCS = [
    {
        "knowledge_id": "doc_TSBV2_5caf71c1a507_116",
        "summary": "永住権を有する韩国居住者がウェブでスターワン口座を開設するための条件",
        "content": "下記のいずれかに該当すればウェブで口座開設のお申込みを頂けます…",
    },
]

# 补检索响应（jsonl 第 2 行）：{gap_id: [...]}
_SUPPLEMENT_RESP = {"kg_1": _KG_1_DOCS, "kg_2": _KG_2_DOCS}
# 主检索响应（jsonl 第 3 行）：{"knowledges": [...]}
_MAIN_RESP = {"knowledges": _KG_2_DOCS}

_REQ_KW = dict(
    retrieval_id="kare_abc123",
    is_supplement_retrieval=True,
    history_dialog=[
        {"role": "お客様", "content": "口座を開設したいです"},
        {"role": "オペレーター", "content": "かしこまりました。開設方法はウェブ・郵送・店頭がございます。"},
    ],
    current_query="韓国人ですが、口座を開設したいです",
    knowledge_gaps=[
        {"gap_id": "kg_1", "gap": "外国人の口座開設に必要な在留資格に関する知識項目が不足しています。"},
        {"gap_id": "kg_2", "gap": "外国人の口座開設に必要な在留資格に関する知識項目が不足しています。"},
    ],
    reference_queries=[
        {"gap_id": "kg_1", "query": "外国籍の口座開設に必要な在留資格の要件", "keywords": ["外国籍", "在留資格", "必要書類"]},
        {"gap_id": "kg_2", "query": "外国籍の口座開設に必要な在留資格の要件", "keywords": ["外国籍", "在留資格", "必要書類"]},
    ],
    top_k=8,
)


def _make_client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_supplement_payload_and_per_gap_topk_and_score():
    """补检索：body 带全部反思字段（含 knowledge_gaps / reference_queries），
    响应按每个 gap_id 各截 top_k 条、score 恒 0.0。"""
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["json"] = json.loads(request.content)
        return httpx.Response(200, json=_SUPPLEMENT_RESP)

    async with _make_client(handler) as client:
        r = KgServiceRetriever(ENDPOINT, client=client,
                               mode="G-global", project_id=["TSBV2", "TSBV4"],
                               query_config={"edge_top_k": 30}, timeout=12.0)
        out = await r.reflective_retrieve(**_REQ_KW)

    assert captured["method"] == "POST"
    assert captured["url"] == ENDPOINT
    body = captured["json"]
    assert body["retrieval_id"] == "kare_abc123"
    assert body["is_supplement_retrieval"] is True
    assert body["history_dialog"] == _REQ_KW["history_dialog"]
    assert body["current_query"] == "韓国人ですが、口座を開設したいです"
    assert body["knowledge_gaps"] == _REQ_KW["knowledge_gaps"]
    assert body["reference_queries"] == _REQ_KW["reference_queries"]
    assert body["extInfo"] == {}
    assert body["mode"] == "G-global"
    assert body["project_id"] == ["TSBV2", "TSBV4"]
    assert body["config"] == {"edge_top_k": 30}
    assert "query" not in body and "top_k" not in body

    assert set(out.keys()) == {"kg_1", "kg_2"}
    assert [d["knowledge_id"] for d in out["kg_1"]] == [d["knowledge_id"] for d in _KG_1_DOCS]
    assert [d["knowledge_id"] for d in out["kg_2"]] == [d["knowledge_id"] for d in _KG_2_DOCS]
    for docs in out.values():
        for d in docs:
            assert d["score"] == 0.0, "响应里的 score 应被覆盖成 0.0"
            assert d["summary"] and d["content"]


@pytest.mark.asyncio
async def test_main_payload_and_parse():
    """主检索：is_supplement_retrieval=False，响应 {"knowledges": [...]}。"""
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["json"] = json.loads(request.content)
        return httpx.Response(200, json=_MAIN_RESP)

    async with _make_client(handler) as client:
        r = KgServiceRetriever(ENDPOINT, client=client)
        out = await r.reflective_retrieve(
            retrieval_id="kare_abc123", is_supplement_retrieval=False,
            history_dialog=_REQ_KW["history_dialog"], current_query=_REQ_KW["current_query"],
            top_k=20,
        )

    body = captured["json"]
    assert body["is_supplement_retrieval"] is False
    assert body["knowledge_gaps"] == []
    assert body["reference_queries"] == []
    assert set(out.keys()) == {"knowledges"}
    assert [d["knowledge_id"] for d in out["knowledges"]] == [d["knowledge_id"] for d in _KG_2_DOCS]


@pytest.mark.asyncio
async def test_top_k_per_key_and_nonpositive_means_no_truncation():
    """每个 key 独立按 top_k 截断；top_k<=0 / -1 / None → 不截断。"""
    resp = {"kg_1": _KG_1_DOCS + _KG_2_DOCS, "kg_2": _KG_2_DOCS}  # 3 / 1 条

    async with _make_client(lambda r: httpx.Response(200, json=resp)) as client:
        r = KgServiceRetriever(ENDPOINT, client=client)
        out = await r.reflective_retrieve(**{**_REQ_KW, "top_k": 2})
        assert len(out["kg_1"]) == 2 and len(out["kg_2"]) == 1

    async with _make_client(lambda r: httpx.Response(200, json=resp)) as client:
        r = KgServiceRetriever(ENDPOINT, top_k=-1, client=client)
        out = await r.reflective_retrieve(**{**_REQ_KW, "top_k": None})
        assert len(out["kg_1"]) == 3 and len(out["kg_2"]) == 1, "top_k<=0 不应截断"

    async with _make_client(lambda r: httpx.Response(200, json=resp)) as client:
        r = KgServiceRetriever(ENDPOINT, top_k=5, client=client)   # 实例 top_k 兜底
        out = await r.reflective_retrieve(**{**_REQ_KW, "top_k": None})
        assert len(out["kg_1"]) == 3 and len(out["kg_2"]) == 1


@pytest.mark.asyncio
async def test_malformed_items_dropped():
    """knowledge_id 缺失/空、条目非 dict → 丢弃该条；key 的值非 list → 记为空。"""
    resp = {
        "kg_1": [
            _KG_1_DOCS[0],
            {"summary": "无 id 的条目"},
            {"knowledge_id": ""},
            "not-a-dict",
        ],
        "kg_bad": None,
    }

    async with _make_client(lambda r: httpx.Response(200, json=resp)) as client:
        r = KgServiceRetriever(ENDPOINT, client=client)
        out = await r.reflective_retrieve(**_REQ_KW)

    assert [d["knowledge_id"] for d in out["kg_1"]] == [_KG_1_DOCS[0]["knowledge_id"]]
    assert out["kg_bad"] == []


@pytest.mark.asyncio
async def test_failure_returns_empty_dict():
    async with _make_client(lambda r: httpx.Response(500)) as client:
        r = KgServiceRetriever(ENDPOINT, client=client)
        assert await r.reflective_retrieve(**_REQ_KW) == {}

    async with _make_client(lambda r: (_ for _ in ()).throw(RuntimeError("boom"))) as client:
        r = KgServiceRetriever(ENDPOINT, client=client)
        assert await r.reflective_retrieve(**_REQ_KW) == {}


@pytest.mark.asyncio
async def test_response_not_dict_returns_empty():
    async with _make_client(lambda r: httpx.Response(200, json=[_KG_1_DOCS])) as client:
        r = KgServiceRetriever(ENDPOINT, client=client)
        assert await r.reflective_retrieve(**_REQ_KW) == {}

    async with _make_client(lambda r: httpx.Response(200, json=None)) as client:
        r = KgServiceRetriever(ENDPOINT, client=client)
        assert await r.reflective_retrieve(**_REQ_KW) == {}


@pytest.mark.asyncio
async def test_empty_endpoint_or_query_no_request():
    called = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        called["n"] += 1
        return httpx.Response(200, json=_SUPPLEMENT_RESP)

    async with _make_client(handler) as client:
        r = KgServiceRetriever("", client=client)          # 空 endpoint
        assert await r.reflective_retrieve(**_REQ_KW) == {}
        assert called["n"] == 0

    async with _make_client(handler) as client:
        r = KgServiceRetriever(ENDPOINT, client=client)
        assert await r.reflective_retrieve(**{**_REQ_KW, "current_query": ""}) == {}
        assert called["n"] == 0


@pytest.mark.asyncio
async def test_extinfo_passthrough():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["json"] = json.loads(request.content)
        return httpx.Response(200, json=_MAIN_RESP)

    async with _make_client(handler) as client:
        r = KgServiceRetriever(ENDPOINT, client=client)
        await r.reflective_retrieve(**{**_REQ_KW, "is_supplement_retrieval": False,
                                       "extInfo": {"trace": "t1"}})
    assert captured["json"]["extInfo"] == {"trace": "t1"}


@pytest.mark.asyncio
async def test_close_noop():
    async with _make_client(lambda r: httpx.Response(200, json=_MAIN_RESP)) as client:
        r = KgServiceRetriever(ENDPOINT, client=client)
        await r.close()


# ==================== 共享连接池（P0-1，时延优化第 1 步）====================

_POOL_EP = "http://pool-test:18804/query"   # 仅池测试用，不与 ENDPOINT 混


def _pool_snapshot() -> dict:
    return dict(_SHARED_CLIENTS)


def _pool_restore(snap: dict) -> None:
    _SHARED_CLIENTS.clear()
    _SHARED_CLIENTS.update(snap)


def test_shared_pool_reuse_and_key_isolation():
    """同 (endpoint, timeout) 复用同一 client；不同 timeout 分池（对齐 llm.py 模式）。"""
    snap = _pool_snapshot()
    try:
        c1 = _get_or_create_client(_POOL_EP, 10.0)
        c2 = _get_or_create_client(_POOL_EP, 10.0)
        c3 = _get_or_create_client(_POOL_EP, 12.0)
        assert c1 is c2
        assert c1 is not c3
        r1 = KgServiceRetriever(_POOL_EP, timeout=10.0)   # 不注入 → 走共享池
        r2 = KgServiceRetriever(_POOL_EP, timeout=10.0)
        assert r1._client is c1 and r2._client is c1
        assert not c1.is_closed and not c3.is_closed
    finally:
        _pool_restore(snap)


@pytest.mark.asyncio
async def test_shared_pool_rebuild_after_close():
    """池内 client 被关闭后，下次取用重建新 client（不返回 closed 实例）。"""
    snap = _pool_snapshot()
    try:
        c1 = _get_or_create_client(_POOL_EP, 10.0)
        await c1.aclose()
        c2 = _get_or_create_client(_POOL_EP, 10.0)
        assert c2 is not c1
        assert not c2.is_closed
        await c2.aclose()
    finally:
        _pool_restore(snap)


@pytest.mark.asyncio
async def test_close_noop_keeps_shared_client_open():
    """实例 close() 是 no-op：不关闭共享池 client（避免误伤同池其他实例）。"""
    snap = _pool_snapshot()
    try:
        r = KgServiceRetriever(_POOL_EP, timeout=10.0)
        await r.close()
        assert not r._client.is_closed
        await r._client.aclose()
    finally:
        _pool_restore(snap)


@pytest.mark.asyncio
async def test_retrieve_via_shared_pool_and_fail_open():
    """生产装配路径（不注入 client）经池发请求；池 client 意外关闭 → fail-open 返回 []。"""
    snap = _pool_snapshot()
    called = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        called["n"] += 1
        return httpx.Response(200, json={"KG": [
            {"id": "pool_k1", "summary": "s", "content": "c"}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    _SHARED_CLIENTS[(_POOL_EP, 10.0)] = client   # 预置带 mock 的池 client
    try:
        r = KgServiceRetriever(_POOL_EP, timeout=10.0)
        assert r._client is client
        out = await r.retrieve("q")
        assert [d["knowledge_id"] for d in out] == ["pool_k1"]
        assert called["n"] == 1

        await client.aclose()                     # 模拟池 client 被外部关闭
        assert await r.retrieve("q") == []        # fail-open：warning 不抛
    finally:
        _SHARED_CLIENTS.pop((_POOL_EP, 10.0), None)
        _pool_restore(snap)
        if not client.is_closed:
            await client.aclose()