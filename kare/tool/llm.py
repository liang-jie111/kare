"""LLM 客户端（kare.tool）。

从 tsb_conv/tool/llm.py 提炼，保留两个 provider：
- **OpenAI provider**（OpenAI 兼容 chat/completions，含流式 SSE）——本地 qwen/deepseek 等
- **Bedrock provider**（Converse API，含流式）
去掉 logprobs / 时延埋点 / 外部日志 / Qwen no_think hack 等历史演进残留。
- **共享连接池**：同 (model_url / proxy+timeout) 配置复用 AsyncClient，显式 limits，避免连接泄漏。
- **统一重试工具**：请求边界对瞬时错误（ProxyError/ConnectError/ReadTimeout/5xx）
  带指数退避重试；流式只在首 token 前重试（吐过 token 不可回滚）。
- **连接泄漏防护**：所有请求用 `async with client.stream(...)`，异常路径也归还连接；
  非流式 chat 再包一层**取消防护**（`_run_request`）——调用方取消 = 弃结果不弃连接，
  底层交换后台走完确定性回池（httpcore 代理建连窗口取消泄漏的统一修复，
  13599 事故根因，见 docs/tsb_conv_13599零建连挂死事故排查报告.md）。
- **Usage 观测**：`usage_sink(sink)` 作用域内，非流式 chat() 响应自动回填
  (task_tag, {model, in_tok, out_tok})——contextvar 归属，零侵入（无 sink 零开销）。

用法：
    llm = create_llm({
        "provider": "openai",            # 或 "bedrock"
        "model_url": "http://...:8080",  # openai
        "model_name": "deepseek",        # openai
        # "model_id": "deepseek.v3-v1:0",  # bedrock
        "api_key": "...",
        "temperature": 0.0,
        "max_tokens": 2048,
    })
    text = await llm.chat("こんにちは", system_instruction="你是一个助手")
    async for tok in llm.chat_stream("こんにちは"):
        ...
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Dict, Iterator, List, Optional, Tuple

import httpx

logger = logging.getLogger(__name__)


# ==================== Usage 观测（token 计数，contextvar 归属当前作用域）====================

# sink 签名：(task_tag, {"model": str, "in_tok": int|None, "out_tok": int|None})
UsageSink = Callable[[str, Dict[str, Any]], None]
_CURRENT_USAGE_SINK: ContextVar[Optional[UsageSink]] = ContextVar(
    "llm_usage_sink", default=None)


@contextmanager
def usage_sink(sink: UsageSink) -> Iterator[None]:
    """把作用域内所有 LLM 调用的 usage 回调给 sink（token 计数观测点）。

    contextvar 随 asyncio task 继承/隔离：respond 内 `create_task` 出去的并行支路
    （判分∥gap∥选择门、相关性∥幻觉）同样被捕获；多会话并发各自持 sink 互不串账。
    零侵入——调用方不改签名，provider 在响应后回填；无 sink 时（未开启观测）零开销。
    流式接口不回填（SSE 需额外开启 usage 帧才可得，当前调用方均为非流式）。
    """
    tok = _CURRENT_USAGE_SINK.set(sink)
    try:
        yield
    finally:
        _CURRENT_USAGE_SINK.reset(tok)


def _emit_usage(task_tag: Optional[str], model: str, usage: Any, *,
                input_key: str, output_key: str) -> None:
    """provider 响应后回填 usage（缺字段/无 sink 静默跳过，不影响主链路）。"""
    sink = _CURRENT_USAGE_SINK.get()
    if sink is None or not isinstance(usage, dict):
        return
    in_tok, out_tok = usage.get(input_key), usage.get(output_key)
    if in_tok is None and out_tok is None:
        return
    sink(task_tag or "unknown",
         {"model": model, "in_tok": in_tok, "out_tok": out_tok})


# ==================== 请求边界重试 ====================

# 可重试的 HTTP 状态码（网关/上游瞬时不可用），可被 config.retry_on_status 覆盖
_RETRIABLE_HTTP_STATUS = frozenset({502, 503, 504})


def _parse_retry_cfg(config: Dict[str, Any]) -> Dict[str, Any]:
    """从 LLM 配置解析重试参数。默认开启，可按 LLM 块覆盖。"""
    statuses = config.get('retry_on_status')
    return {
        'enabled': bool(config.get('retry_enabled', True)),
        'max_retries': int(config.get('max_retries', 2)),
        'backoff': float(config.get('retry_backoff', 0.3)),
        'statuses': frozenset(statuses) if statuses else _RETRIABLE_HTTP_STATUS,
    }


def _status_code_of(e: Exception) -> Optional[int]:
    """从异常里尽量取出 HTTP 状态码。"""
    resp = getattr(e, 'response', None)
    code = getattr(resp, 'status_code', None)
    if code is None:
        code = getattr(e, 'status_code', None)
    return code


def _is_retriable(e: BaseException, statuses) -> bool:
    """判定是否为可重试的瞬时错误（传输层 + 网关 5xx）。"""
    if isinstance(e, (httpx.ProxyError, httpx.ConnectError,
                      httpx.ConnectTimeout, httpx.ReadTimeout)):
        return True
    if isinstance(e, httpx.HTTPStatusError):
        return _status_code_of(e) in statuses
    cause = getattr(e, '__cause__', None)
    if cause is not None and cause is not e:
        return _is_retriable(cause, statuses)
    return False


async def _run_with_retry(op: Callable[[], Any], retry: Dict[str, Any],
                          task_tag: Optional[str], op_name: str) -> Any:
    """对非流式请求执行带退避重试。op 为零参 async 可调用。"""
    attempt = 0
    while True:
        try:
            return await op()
        except Exception as e:
            if (retry['enabled'] and attempt < retry['max_retries']
                    and _is_retriable(e, retry['statuses'])):
                delay = retry['backoff'] * (2 ** attempt)
                logger.warning("%s 瞬时失败 [%s] 第%d/%d次重试(%.1fs后): %s",
                               op_name, task_tag or "unknown", attempt + 1,
                               retry['max_retries'], delay, e)
                attempt += 1
                await asyncio.sleep(delay)
                continue
            raise


# ==================== 取消防护（连接泄漏，13599 事故修复）====================

# 被取消后仍在后台收尾的请求任务：持强引用防 GC 中途拆协程——task 被 GC
# 等价于在任意 await 点注入取消，会重新引入 httpcore 建连窗口泄漏。
_BACKGROUND_REQUESTS: set = set()


def _abandon_to_background(task: "asyncio.Task") -> None:
    """把被取消调用的底层请求任务移交后台收尾（弃结果不弃连接）。

    持强引用直至完成 + 消费异常（防 "exception was never retrieved" 告警）。
    """
    _BACKGROUND_REQUESTS.add(task)

    def _reap(t: "asyncio.Task") -> None:
        _BACKGROUND_REQUESTS.discard(t)
        if not t.cancelled():
            t.exception()  # 消费掉异常，防告警；结果（若有）无人读即丢弃

    task.add_done_callback(_reap)


async def _run_request(op: Callable[[], Any], retry: Dict[str, Any],
                       task_tag: Optional[str], op_name: str) -> Any:
    """带退避重试 + 取消防护的请求边界（非流式 chat 专用）。

    整个请求（含全部重试尝试）在独立任务中运行，调用方取消**立即**收到
    CancelledError（不阻塞调用方，wait_for 超时路径不被拖慢），底层 HTTP
    交换后台走完——连接确定性回池/关闭，而不是在建连窗口被任务取消掐成
    永生僵尸。

    为什么必须（httpcore 1.0.9 缺陷，13599 事故根因，详见
    docs/tsb_conv_13599零建连挂死事故排查报告.md）：取消恰好落在代理隧道
    建连阶段（CONNECT 与 TLS 握手之间）时，隧道连接 socket 不关 + 池内
    对象永生（`_expire_at` 仅 IDLE 归还时才写，keepalive_expiry 不回收），
    池容量被逐个吃满 → 零建连挂死。本链路四类在途取消源（queries 检测
    丢弃 / spec 白跑 / Guard 短路 / 兜底 gen 超时）全部经由此处统一覆盖。

    语义与代价：
    - 取消 = 弃结果不弃连接：结果丢弃、usage 不回填（后端可能照常出全量
      token，观测口径见第 7 步实现记录 §3），连接在交换完成后正常归还；
    - 后台收尾时长有界：connect/read timeout × 重试次数封顶；
    - 正常路径（不取消）零语义变化：返回值 / 异常 / usage 回填 / 重试
      退避与 `_run_with_retry` 原样一致（本函数即其 shield 封装）。

    与 `_harden_proxy_transport` 构成双防线：本层保证任务取消不进 httpcore，
    加固层兜底建连阶段的**自然异常**（ConnectTimeout/TLS 错误同样漏容量，
    见其注记）。
    """
    task = asyncio.ensure_future(_run_with_retry(op, retry, task_tag, op_name))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        _abandon_to_background(task)
        raise


def _patch_tunnel_conn(conn) -> None:
    """给单条代理隧道连接包建连异常清理（`_harden_proxy_transport` 内部用）。"""
    orig = conn.handle_async_request

    async def handle_async_request(request):
        try:
            return await orig(request)
        except BaseException:
            if not getattr(conn, "_connected", True):
                # 建连阶段（CONNECT/TLS）异常：原版不清理——连接以 ACTIVE
                # 永生滞留池内（is_closed/has_expired 恒 False，_assign 清理
                # 周期永不回收）。主动 aclose 使 is_closed()=True → 池侧异常
                # 路径的 _assign 随即将其移除。
                with suppress(BaseException):
                    await conn.aclose()
            raise

    conn.handle_async_request = handle_async_request


def _harden_proxy_transport(transport) -> None:
    """代理隧道建连异常清理加固（httpcore 1.0.9 第二缺陷，13599 排查副产物）。

    `AsyncTunnelHTTPConnection.handle_async_request` 在建连阶段发生**任何**
    异常（ConnectTimeout / TLS 错误 / 任务取消）时既不关闭连接也不改状态
    ——连接以 ACTIVE 永生滞留池内，逐个吃掉 max_connections 容量（纯
    ConnectTimeout 即可复现，无需取消，见
    debugs/tsb_smart_light/pool_rot_repro/repro_pool_rot4.py；直连路径由
    `connection.py` 的 `_connect_failed` 机制自愈，不在此列）。

    加固方式：拦截代理池的 `create_connection`，给产出的每条隧道连接包
    一层 `handle_async_request`——建连阶段抛异常时主动 `aclose()`（状态
    转 closed）→ 池侧 except 路径的 `_assign` 清理随即将其移除。已建连
    后的异常不在其列（http11 层自身善后是干净的）。

    注：依赖 httpcore 1.0.9 内部结构（`_pool.create_connection` /
    `_connected`），升级 httpcore 需回归 repro_pool_rot4 双臂验证。
    """
    pool = getattr(transport, "_pool", None)
    orig_create = getattr(pool, "create_connection", None)
    if pool is None or orig_create is None:
        return

    def create_connection(origin):
        conn = orig_create(origin)
        if getattr(conn, "_connected", None) is False or hasattr(conn, "_proxy_origin"):
            _patch_tunnel_conn(conn)
        return conn

    pool.create_connection = create_connection


def _clean_markdown_fences(text: str) -> str:
    """清理 LLM 响应中的 Markdown 代码围栏标记。"""
    import re
    cleaned = re.sub(r'```json\s*', '', text, flags=re.IGNORECASE)
    cleaned = re.sub(r'```\s*$', '', cleaned)
    cleaned = re.sub(r'```\s*', '', cleaned)
    return cleaned.strip()


# ==================== 流式 eventstream 解析 ====================

def _iter_eventstream_json(buf: bytes,
                           decoder: "json.JSONDecoder") -> "Tuple[List[Dict[str, Any]], bytes]":
    """从 AWS eventstream 二进制缓冲里滚动抽取 JSON 对象。

    返回 (parsed_objs, remaining_buf)。
    eventstream 帧间的 CRC/length 字段是任意字节，可能随机出现 `{` (0x7b)；这里扫描
    所有 `{` 位置，每个尝试 raw_decode；成功消费的范围彻底丢弃，避免卡死在伪 `{` 上。
    """
    parsed: List[Dict[str, Any]] = []
    pos = 0
    earliest_fail: Optional[int] = None
    consumed_until = 0
    while True:
        next_brace = buf.find(b'{', pos)
        if next_brace == -1:
            break
        text_view = buf[next_brace:].decode('utf-8', errors='replace')
        try:
            obj, end = decoder.raw_decode(text_view, 0)
        except json.JSONDecodeError:
            if earliest_fail is None:
                earliest_fail = next_brace
            pos = next_brace + 1
            continue
        consumed_chars = text_view[:end]
        consumed_bytes = len(consumed_chars.encode('utf-8', errors='replace'))
        if consumed_bytes <= 0:
            consumed_bytes = 1
        parsed.append(obj)
        consumed_until = next_brace + consumed_bytes
        if earliest_fail is not None and earliest_fail < consumed_until:
            earliest_fail = None
        pos = consumed_until
    if earliest_fail is not None and earliest_fail >= consumed_until:
        return parsed, buf[earliest_fail:]
    if consumed_until < len(buf):
        return parsed, buf[consumed_until:]
    return parsed, b""


# ==================== 共享连接池 ====================

_SHARED_BEDROCK_CLIENTS: Dict[Tuple, "httpx.AsyncClient"] = {}
_SHARED_BEDROCK_LIMITS_DEFAULT = {
    "max_connections": 50,
    "max_keepalive_connections": 20,
    "keepalive_expiry": 30,
}


def _bedrock_client_key(config: Dict[str, Any]) -> Tuple:
    """按"会影响 TCP 连接形态"的字段生成共享键。"""
    return (
        (config.get('proxy') or '').strip(),
        float(config.get('connect_timeout', 60.0)),
        float(config.get('read_timeout', 180.0)),
        int(config.get('proxy_retries', 3)),
        bool(config.get('proxy_trust_env', False)),
    )


def _get_or_create_bedrock_client(config: Dict[str, Any]) -> "httpx.AsyncClient":
    """模块级 AsyncClient 工厂：同 key 复用，新建时应用显式 limits。"""
    key = _bedrock_client_key(config)
    client = _SHARED_BEDROCK_CLIENTS.get(key)
    if client is not None and not client.is_closed:
        return client

    connect_to = float(config.get('connect_timeout', 60.0))
    read_to = float(config.get('read_timeout', 180.0))
    timeout_obj = httpx.Timeout(read_to, connect=connect_to)
    limits_cfg = dict(_SHARED_BEDROCK_LIMITS_DEFAULT)
    if isinstance(config.get('pool_limits'), dict):
        limits_cfg.update(config['pool_limits'])
    limits = httpx.Limits(**limits_cfg)

    proxy_url = key[0]
    if proxy_url:
        # 显式传 transport 时 limits 必须传给 AsyncHTTPTransport，否则被忽略
        transport = httpx.AsyncHTTPTransport(
            proxy=proxy_url,
            retries=key[3],
            trust_env=key[4],
            limits=limits,
        )
        client = httpx.AsyncClient(transport=transport, timeout=timeout_obj)
        # 隧道建连异常清理加固（httpcore 1.0.9 缺陷，见 _harden_proxy_transport）
        _harden_proxy_transport(transport)
    else:
        client = httpx.AsyncClient(timeout=timeout_obj, limits=limits)

    _SHARED_BEDROCK_CLIENTS[key] = client
    return client


# ==================== OpenAI 兼容 Provider ====================

_SHARED_OPENAI_CLIENTS: Dict[Tuple, "httpx.AsyncClient"] = {}


def _openai_client_key(config: Dict[str, Any]) -> Tuple:
    """按"影响连接形态"的字段生成共享键（model_url + timeout）。"""
    return (
        (config.get('model_url') or '').rstrip('/'),
        float(config.get('connect_timeout', 60.0)),
        float(config.get('read_timeout', 180.0)),
    )


def _get_or_create_openai_client(config: Dict[str, Any]) -> "httpx.AsyncClient":
    """模块级 AsyncClient 工厂：同 key 复用，避免连接泄漏（与 Bedrock 池对称）。"""
    key = _openai_client_key(config)
    client = _SHARED_OPENAI_CLIENTS.get(key)
    if client is not None and not client.is_closed:
        return client
    timeout_obj = httpx.Timeout(key[2], connect=key[1])
    limits_cfg = dict(_SHARED_BEDROCK_LIMITS_DEFAULT)
    client = httpx.AsyncClient(timeout=timeout_obj, limits=httpx.Limits(**limits_cfg))
    _SHARED_OPENAI_CLIENTS[key] = client
    return client


class OpenAIProvider:
    """OpenAI 兼容 chat/completions（含本地 qwen/deepseek 等 HTTP 服务）。

    endpoint: POST {model_url}/chat/completions
    流式：SSE（`data: {json}` / `data: [DONE]`），用 httpx aiter_lines 逐行解析，
    首 token 前可重试瞬时错误；吐过 token 不可回滚。
    """

    def __init__(self, config: Dict[str, Any]):
        self.model_url = (config.get('model_url') or '').rstrip('/')
        self.model_name = config.get('model_name', '')
        if not self.model_name:
            raise ValueError("OpenAI provider 需要 model_name 配置")
        self.api_key = config.get('api_key', 'sk-default')
        self.temperature = config.get('temperature', 0.1)
        self.max_tokens = config.get('max_tokens', 500)
        self.extra_body = dict(config.get('extra_body') or {})

        self._client = _get_or_create_openai_client(config)
        self._retry = _parse_retry_cfg(config)

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def _payload(self, prompt: str, system_instruction: Optional[str],
                 *, stream: bool = False) -> Dict[str, Any]:
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})
        body: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        # 供应商特有的透传字段（如 vLLM/sglang 的 chat_template_kwargs）：只在配置
        # 显式给出时合并，缺省不带，避免对严格校验的 OpenAI 服务造成 400。
        if self.extra_body:
            body.update(self.extra_body)
        if stream:
            body["stream"] = True
        return body

    # ---- 非流式 ----
    async def chat(self, prompt: str, system_instruction: Optional[str],
                   task_tag: Optional[str] = None) -> str:
        url = f"{self.model_url}/chat/completions"
        body = self._payload(prompt, system_instruction)

        async def _do():
            async with self._client.stream("POST", url, headers=self._headers(), json=body) as resp:
                resp.raise_for_status()
                return json.loads(await resp.aread())

        data = await _run_request(_do, self._retry, task_tag, "OpenAI LLM")
        _emit_usage(task_tag, self.model_name, data.get("usage"),
                    input_key="prompt_tokens", output_key="completion_tokens")
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, TypeError, IndexError) as e:
            raise ValueError(f"OpenAI 响应格式异常: {e}")
        return _clean_markdown_fences(text or "")

    # ---- 流式 ----
    async def chat_stream(self, prompt: str, system_instruction: Optional[str],
                          task_tag: Optional[str] = None) -> AsyncIterator[str]:
        """SSE 流式。**取消暴露面注记**：async generator 由消费方驱动迭代，
        无法整体 shield——消费方取消若落在建连窗口仍可能触发 httpcore 隧道
        泄漏（见 `_run_request` 注记）。当前仓库零调用方（全链路非流式），
        启用流式前需先补建连段 shield。"""
        url = f"{self.model_url}/chat/completions"
        body = self._payload(prompt, system_instruction, stream=True)

        retry = self._retry
        attempt = 0
        yielded_any = False
        while True:
            try:
                async with self._client.stream("POST", url, headers=self._headers(), json=body) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        line = line.strip()
                        if not line.startswith("data:"):
                            continue
                        payload = line[len("data:"):].strip()
                        if not payload:
                            continue
                        if payload == "[DONE]":
                            return
                        obj = json.loads(payload)
                        choices = obj.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        text = delta.get("content")
                        if text and isinstance(text, str):
                            yielded_any = True
                            yield text
                return
            except Exception as e:
                if (not yielded_any and retry['enabled']
                        and attempt < retry['max_retries']
                        and _is_retriable(e, retry['statuses'])):
                    delay = retry['backoff'] * (2 ** attempt)
                    logger.warning("OpenAI 流式 瞬时失败 [%s] 第%d/%d次重试(%.1fs后): %s",
                                   task_tag or "unknown", attempt + 1,
                                   retry['max_retries'], delay, e)
                    attempt += 1
                    await asyncio.sleep(delay)
                    continue
                raise


# ==================== Bedrock Provider ====================

class BedrockProvider:
    """AWS Bedrock Converse API（含 deepseek.v3-v1:0 等 Bedrock-managed 模型）。

    使用 Bearer Token 鉴权，endpoint 形如：
https://bedrock-runtime.us-west-2.amazonaws.com/model/{model_id}/converse
https://bedrock-runtime.us-west-2.amazonaws.com/model/{model_id}/converse-stream
    """

    def __init__(self, config: Dict[str, Any]):
        self.base_url = config.get(
            'base_url', 'https://bedrock-runtime.us-west-2.amazonaws.com'
        ).rstrip('/')
        self.model_id = config.get('model_id') or config.get('model_name', '')
        if not self.model_id:
            raise ValueError("Bedrock provider 需要 model_id 配置")
        self.api_key = config.get('api_key', '')
        # 显式缺省/None 时不下发 temperature：kimi-k3 等模型不支持该字段，带上会 400。
        self.temperature = config.get('temperature')
        self.max_tokens = config.get('max_tokens', 2048)
        self.service_tier = config.get('service_tier')
        # 推理强度走 additionalModelRequestFields.reasoning.effort（嵌套字段）；
        # 顶层 reasoning_effort 会被模型静默忽略。None / "default" 均不下发。
        self.reasoning_effort = config.get('reasoning_effort')

        self._client = _get_or_create_bedrock_client(config)
        self._retry = _parse_retry_cfg(config)

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def _payload(self, prompt: str, system_instruction: Optional[str]) -> Dict[str, Any]:
        inference: Dict[str, Any] = {"maxTokens": self.max_tokens}
        if self.temperature is not None:
            inference["temperature"] = self.temperature
        body: Dict[str, Any] = {
            "messages": [
                {"role": "user", "content": [{"text": prompt}]},
            ],
            "inferenceConfig": inference,
        }
        if system_instruction:
            body["system"] = [{"text": system_instruction}]
        if self.service_tier:
            body["service_tier"] = self.service_tier
        if self.reasoning_effort and self.reasoning_effort != "default":
            body["additionalModelRequestFields"] = {
                "reasoning": {"effort": self.reasoning_effort}
            }
        return body

    # ---- 非流式 ----
    async def chat(self, prompt: str, system_instruction: Optional[str],
                   task_tag: Optional[str] = None) -> str:
        url = f"{self.base_url}/model/{self.model_id}/converse"
        body = self._payload(prompt, system_instruction)
        headers = self._headers()

        async def _do():
            # 用 stream + async with：异常路径（raise_for_status 抛错等）下连接也
            # 确定性归还池，避免 CLOSE-WAIT 泄漏累积耗尽连接池（见连接泄漏排查）。
            async with self._client.stream("POST", url, headers=headers, json=body) as resp:
                resp.raise_for_status()
                data = await resp.aread()
                return json.loads(data)

        data = await _run_request(_do, self._retry, task_tag, "Bedrock LLM")
        _emit_usage(task_tag, self.model_id, data.get("usage"),
                    input_key="inputTokens", output_key="outputTokens")

        try:
            content_blocks = data["output"]["message"]["content"]
            text = "".join(b.get("text", "") for b in content_blocks)
        except (KeyError, TypeError) as e:
            raise ValueError(f"Bedrock 响应格式异常: {e}")

        return _clean_markdown_fences(text)

    # ---- 流式 ----
    async def chat_stream(self, prompt: str, system_instruction: Optional[str],
                          task_tag: Optional[str] = None) -> AsyncIterator[str]:
        """流式：converse-stream。首 token 前可重试瞬时错误；吐过 token 不可回滚。

        **取消暴露面注记**：同 OpenAIProvider.chat_stream——async generator
        无法整体 shield，消费方取消落在建连窗口仍可能触发泄漏；当前零调用方。"""
        url = f"{self.base_url}/model/{self.model_id}/converse-stream"
        body = self._payload(prompt, system_instruction)
        headers = self._headers()
        headers["Accept"] = "application/vnd.amazon.eventstream"

        retry = self._retry
        attempt = 0
        yielded_any = False
        while True:
            decoder = json.JSONDecoder()
            try:
                async with self._client.stream("POST", url, headers=headers, json=body) as resp:
                    resp.raise_for_status()
                    buf = b""
                    async for chunk in resp.aiter_bytes():
                        buf += chunk
                        objs, buf = _iter_eventstream_json(buf, decoder)
                        for obj in objs:
                            delta = obj.get("delta") or {}
                            text = delta.get("text")
                            if text and isinstance(text, str):
                                yielded_any = True
                                yield text
                            if obj.get("stopReason") or "messageStop" in obj:
                                return
                return
            except Exception as e:
                if (not yielded_any and retry['enabled']
                        and attempt < retry['max_retries']
                        and _is_retriable(e, retry['statuses'])):
                    delay = retry['backoff'] * (2 ** attempt)
                    logger.warning("Bedrock 流式 瞬时失败 [%s] 第%d/%d次重试(%.1fs后): %s",
                                   task_tag or "unknown", attempt + 1,
                                   retry['max_retries'], delay, e)
                    attempt += 1
                    await asyncio.sleep(delay)
                    continue
                raise


# ==================== Facade ====================

class LLMClient:
    """统一 LLM 接口：按 provider 字段分发（openai / bedrock）。"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        provider = (config.get('provider') or 'bedrock').lower()
        if provider == 'openai':
            self._impl = OpenAIProvider(config)
        elif provider == 'bedrock':
            self._impl = BedrockProvider(config)
        else:
            raise ValueError(f"未知 LLM provider: {provider!r}")
        self.provider = provider
        logger.info("LLMClient 已初始化: provider=%s model=%s",
                    provider, config.get('model_id') or config.get('model_name') or '<unset>')

    async def chat(self, prompt: str,
                   system_instruction: Optional[str] = None,
                   task_tag: Optional[str] = None) -> str:
        return await self._impl.chat(prompt, system_instruction, task_tag)

    async def chat_stream(self, prompt: str,
                          system_instruction: Optional[str] = None,
                          task_tag: Optional[str] = None) -> AsyncIterator[str]:
        async for tok in self._impl.chat_stream(prompt, system_instruction, task_tag):
            yield tok


def create_llm(config: Dict[str, Any]) -> LLMClient:
    """从配置创建 LLMClient（provider: openai / bedrock）。"""
    return LLMClient(config)