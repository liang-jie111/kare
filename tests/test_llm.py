"""kare.tool.llm 冒烟测试：验证精简版 LLM 客户端行为。

覆盖：
1. 非流式 chat：请求体/响应解析/去 markdown 围栏
2. 流式 chat_stream：eventstream 解析、delta.text 累积
3. 重试：瞬时错误（ProxyError）自动重试；非瞬时（ValueError）直接抛
4. 连接池共享：同配置复用同一 AsyncClient

用法：
    python -m pytest kare/tests/test_llm.py -v   # 或直接 python kare/tests/test_llm.py
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # kare/tests → kare 仓库根
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kare.tool.llm import (
    _SHARED_BEDROCK_CLIENTS,
    BedrockProvider,
    LLMClient,
    OpenAIProvider,
    _get_or_create_bedrock_client,
    _is_retriable,
    _iter_eventstream_json,
    create_llm,
)

CONFIG = {
    "provider": "bedrock",
    "model_id": "deepseek.v3-v1:0",
    "api_key": "test-key",
    "temperature": 0.0,
    "max_tokens": 100,
    "retry_enabled": False,   # 大部分测试关重试，专注行为；重试单独测
}


# ══════════════════════════════════════════════════════════════════════
# 工具函数
# ══════════════════════════════════════════════════════════════════════

def run_async(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _fake_stream_context(response_body: bytes, status_code: int = 200):
    """构造一个 mock 的 client.stream 上下文。"""
    resp = MagicMock()
    resp.status_code = status_code
    resp.raise_for_status = MagicMock()
    if status_code >= 400:
        resp.raise_for_status.side_effect = Exception(f"HTTP {status_code}")
    resp.aread = AsyncMock(return_value=response_body)

    async def _aiter_bytes():
        for i in range(0, len(response_body), 16):
            yield response_body[i:i + 16]

    resp.aiter_bytes = _aiter_bytes   # 真 async 生成器（AsyncMock 会包 coroutine 导致 async for 报错）
    ctx = MagicMock()
    ctx.__aenter__ = AsyncMock(return_value=resp)
    ctx.__aexit__ = AsyncMock(return_value=False)
    return resp, ctx


def _converse_response(text: str) -> bytes:
    """构造非流式 converse 响应（含 markdown 围栏，验证清理）。"""
    return json.dumps({
        "output": {"message": {"content": [{"text": f"```json\n{text}\n```"}]}}
    }).encode()


# ══════════════════════════════════════════════════════════════════════
# 1. 非流式 chat
# ══════════════════════════════════════════════════════════════════════

def test_chat_basic():
    body = _converse_response("こんにちは")
    resp, ctx = _fake_stream_context(body)
    client = MagicMock()
    client.stream = MagicMock(return_value=ctx)

    provider = BedrockProvider(CONFIG)
    provider._client = client

    result = run_async(provider.chat("hello", system_instruction="你是一个助手"))
    assert result == "こんにちは", f"应清理 markdown 围栏，实际={result!r}"
    # 验证请求体
    called_json = client.stream.call_args.kwargs["json"]
    assert called_json["messages"][0]["content"][0]["text"] == "hello"
    assert called_json["system"][0]["text"] == "你是一个助手"


def test_chat_strips_markdown_fences():
    body = json.dumps({
        "output": {"message": {"content": [{"text": "```json\n{\"a\": 1}\n```"}]}}
    }).encode()
    resp, ctx = _fake_stream_context(body)
    client = MagicMock()
    client.stream = MagicMock(return_value=ctx)

    provider = BedrockProvider(CONFIG)
    provider._client = client
    result = run_async(provider.chat("x", None))
    assert result == '{"a": 1}', f"应去掉 ```json 围栏，实际={result!r}"


# ══════════════════════════════════════════════════════════════════════
# 2. 流式 chat_stream
# ══════════════════════════════════════════════════════════════════════

def _eventstream_frame(text: str, stop: bool = False) -> bytes:
    """构造一个简单的 eventstream JSON 帧（模拟 converse-stream delta）。"""
    if stop:
        return json.dumps({"stopReason": "end_turn", "delta": {"text": ""}}).encode()
    return json.dumps({"delta": {"text": text}}).encode()


def test_chat_stream_accumulates_text():
    chunks = (
        _eventstream_frame("こん"),
        _eventstream_frame("にちは"),
        _eventstream_frame("", stop=True),
    )
    body = b"".join(chunks)
    resp, ctx = _fake_stream_context(body)
    client = MagicMock()
    client.stream = MagicMock(return_value=ctx)

    provider = BedrockProvider(CONFIG)
    provider._client = client

    async def _consume():
        parts = []
        async for tok in provider.chat_stream("hello", None):
            parts.append(tok)
        return "".join(parts)

    result = run_async(_consume())
    assert result == "こんにちは", f"流式应累积 delta.text，实际={result!r}"


# ══════════════════════════════════════════════════════════════════════
# 3. 重试
# ══════════════════════════════════════════════════════════════════════

def test_is_retriable_transport_error():
    import httpx
    assert _is_retriable(httpx.ProxyError("proxy down"), frozenset({502}))
    assert _is_retriable(httpx.ConnectTimeout("timeout"), frozenset({502}))
    # 5xx HTTP 错误可重试
    err = httpx.HTTPStatusError(
        "502", request=MagicMock(), response=MagicMock(status_code=502)
    )
    assert _is_retriable(err, frozenset({502, 503, 504}))
    # 非瞬时（普通 ValueError）不重试
    assert not _is_retriable(ValueError("bad"), frozenset({502}))


def test_chat_retries_transient_error():
    import httpx
    body = _converse_response("ok")
    resp, ctx = _fake_stream_context(body)
    client = MagicMock()
    # 第一次抛 ProxyError，第二次成功
    client.stream = MagicMock(
        side_effect=[httpx.ProxyError("down"), ctx]
    )

    cfg = dict(CONFIG, retry_enabled=True, max_retries=2, retry_backoff=0.01)
    provider = BedrockProvider(cfg)
    provider._client = client

    result = run_async(provider.chat("hello", None))
    assert result == "ok"
    assert client.stream.call_count == 2, f"应重试一次，实际调用了{client.stream.call_count}次"


def test_chat_no_retry_on_non_transient():
    import httpx
    client = MagicMock()
    client.stream = MagicMock(
        side_effect=[httpx.HTTPStatusError(
            "400", request=MagicMock(), response=MagicMock(status_code=400)
        )]
    )
    cfg = dict(CONFIG, retry_enabled=True, max_retries=2, retry_backoff=0.01)
    provider = BedrockProvider(cfg)
    provider._client = client

    try:
        run_async(provider.chat("hello", None))
        assert False, "4xx 不应重试，应抛异常"
    except httpx.HTTPStatusError:
        pass
    assert client.stream.call_count == 1, "4xx 不应触发重试"


# ══════════════════════════════════════════════════════════════════════
# 4. 连接池共享
# ══════════════════════════════════════════════════════════════════════

def test_shared_client_reuse():
    _SHARED_BEDROCK_CLIENTS.clear()   # 清空共享池保证测试独立
    c1 = _get_or_create_bedrock_client(CONFIG)
    c2 = _get_or_create_bedrock_client(CONFIG)
    assert c1 is c2, "同配置应复用同一 AsyncClient（连接池共享）"
    c1.aclose()
    _SHARED_BEDROCK_CLIENTS.clear()


def test_create_llm_facade():
    llm = create_llm(CONFIG)
    assert isinstance(llm, LLMClient)
    assert llm.provider == "bedrock"


def test_create_llm_openai():
    llm = create_llm({"provider": "openai", "model_url": "http://localhost:8080", "model_name": "deepseek"})
    assert isinstance(llm, LLMClient)
    assert llm.provider == "openai"


# ══════════════════════════════════════════════════════════════════════
# 4.5 OpenAI 请求体透传（extra_body）
# ══════════════════════════════════════════════════════════════════════

def _openai_provider(**overrides):
    cfg = {"provider": "openai", "model_url": "http://localhost:8080",
           "model_name": "m", "temperature": 0.0, "max_tokens": 10}
    cfg.update(overrides)
    return OpenAIProvider(cfg)


def test_openai_payload_extra_body_merged():
    """vLLM 的 chat_template_kwargs 等供应商字段由配置透传。"""
    p = _openai_provider(extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    body = p._payload("hi", None)
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["model"] == "m", "透传不应影响基础字段"


def test_openai_payload_without_extra_body():
    """缺省不传额外字段：对严格校验的 OpenAI 服务无副作用。"""
    body = _openai_provider()._payload("hi", None)
    assert set(body) == {"model", "messages", "temperature", "max_tokens"}


def test_openai_payload_extra_body_keeps_stream_flag():
    """透传字段带 stream 时，流式标志仍由调用方决定。"""
    p = _openai_provider(extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    assert p._payload("hi", None, stream=True)["stream"] is True


# ══════════════════════════════════════════════════════════════════════
# 5. eventstream 解析
# ══════════════════════════════════════════════════════════════════════

def test_iter_eventstream_json():
    decoder = json.JSONDecoder()
    buf = b"".join([_eventstream_frame("a"), _eventstream_frame("b")])
    objs, remaining = _iter_eventstream_json(buf, decoder)
    assert len(objs) == 2, f"应解析出 2 个对象，实际 {len(objs)}"
    assert remaining == b""


def test_iter_eventstream_json_partial():
    """半截 JSON 应保留为 remaining，等下一 chunk 补全。"""
    decoder = json.JSONDecoder()
    full = _eventstream_frame("hello")
    partial_buf = full[:len(full) // 2]   # 切半
    objs, remaining = _iter_eventstream_json(partial_buf, decoder)
    assert objs == [], "半截 JSON 不应解析出对象"
    assert len(remaining) > 0, "应保留待补全字节"


# ══════════════════════════════════════════════════════════════════════
# 入口
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed, failed = 0, []
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
            passed += 1
        except Exception as e:
            print(f"FAIL  {fn.__name__}: {e}")
            failed.append(fn.__name__)
    print(f"\n{passed}/{len(fns)} passed")
    if failed:
        print("FAILED:", failed)
        raise SystemExit(1)