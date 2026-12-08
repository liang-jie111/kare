"""LLM 客户端抽象。支持 Mock 和 OpenAI 兼容接口（SGLang / vLLM / DeepSeek / Qwen 等）。"""
import json
import logging
import re
from abc import ABC, abstractmethod
from typing import Optional

from .prompts import LATEST_UTT_MARKER

logger = logging.getLogger(__name__)


class LLMClient(ABC):
    @abstractmethod
    def chat(self, prompt: str, temperature: float = 0.0) -> str:
        """返回模型文本输出。"""


class MockLLMClient(LLMClient):
    """按提示词包含的关键字返回预置 JSON 响应，用于离线测试。

    多轮场景下会自动提取「最新用户话语」来匹配，避免历史内容干扰。
    """

    def __init__(self, responses: Optional[dict] = None):
        self.responses = responses or {}
        self.calls = []

    @staticmethod
    def _extract_latest_utterance(prompt: str) -> str:
        """从构建好的 prompt 中提取最新的用户话语。

        prompt 格式 (prompts.py)：
            ...
            【用户最新话语】
            {latest}
            ...
        """
        # 找 【用户最新话语】 之后的第一个非空行
        match = re.search(
            rf"{LATEST_UTT_MARKER}\s*\n\s*(.+?)(?:\n\s*【|\Z)",
            prompt, re.DOTALL,
        )
        if match:
            return match.group(1).strip()
        # 兜底：取 prompt 最后一个非空行
        lines = [l.strip() for l in prompt.splitlines() if l.strip()]
        return lines[-1] if lines else ""

    def chat(self, prompt: str, temperature: float = 0.0) -> str:
        self.calls.append(prompt)
        # 只针对最新用户话语做关键词匹配（支持多轮）
        latest = self._extract_latest_utterance(prompt)
        for key, resp in self.responses.items():
            if key in latest:
                # 响应体兼容 dict（自动序列化为 JSON 字符串）与预置字符串两种形式
                return resp if isinstance(resp, str) else json.dumps(resp, ensure_ascii=False)
        # 默认返回"不澄清"
        return json.dumps({
            "label": "no_clarify",
            "confidence": 0.8,
            "trigger_signals": [],
            "missing_slots": [],
            "ambiguous_items": [],
            "suspicious_premises": [],
            "risk_level": "low",
            "why": "mock 默认",
            "next_reply": "好的。",
        }, ensure_ascii=False)


class OpenAIClient(LLMClient):
    """OpenAI 兼容接口客户端（适配 SGLang / vLLM / DeepSeek / Qwen 等）。

    默认配置指向本地 SGLang 服务与 Qwen3-30B-A3B 模型。
    """

    def __init__(
        self,
        model: str = "/home/models/Qwen3-30B-A3B",
        api_key: Optional[str] = None,
        base_url: str = "http://10.112.2.46:30000/v1",
        response_format: Optional[dict] = None,
        timeout: float = 30.0,
        max_retries: int = 1,
    ):
        """
        Args:
            model: 模型名称/路径，默认为 Qwen3-30B-A3B。
            api_key: API 密钥。对本地 SGLang 可设为 None 或 "EMPTY"。
            base_url: API 基础地址，需包含 /v1 后缀。
            response_format: 可选，如 {"type": "json_object"}。
            timeout: 单次 HTTP 请求超时（秒，默认 30）。异步流水线另有
                semantic/arbiter 级超时兜底；此值约束底层线程被挂起请求
                占用的时间（openai 库默认 600s，对宿主线程池不友好）。
            max_retries: 连接层重试次数（默认 1；openai 库默认为 2）。
        """
        try:
            from openai import OpenAI
        except ImportError:
            # 自动尝试项目内置的 vendored 包（仓库根目录下的 _vendor/）
            import sys
            from pathlib import Path

            _vendor = Path(__file__).resolve().parents[1] / "_vendor"
            if (_vendor / "openai").is_dir():
                sys.path.insert(0, str(_vendor))
            try:
                from openai import OpenAI
            except ImportError as e:
                raise ImportError(
                    "请先安装 openai 包: pip install openai\n"
                    "或用仓库内置的 vendored 包: PYTHONPATH=_vendor python3 ..."
                ) from e

        self.model = model
        # 请求时使用的 response_format（SGLang 支持 json_object）
        self._response_format = response_format or {"type": "json_object"}
        self.client = OpenAI(
            api_key=api_key or "EMPTY",
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
        )

    def chat(self, prompt: str, temperature: float = 0.0) -> str:
        """调用 LLM 并返回原始文本输出。"""
        messages = [
            {
                "role": "system",
                "content": (
                    "你是一个 JSON 输出助手。请始终根据用户指示输出合法的 JSON 对象，"
                    "不要输出多余的文字、代码块标记或解释。"
                ),
            },
            {"role": "user", "content": prompt},
        ]

        kwargs = dict(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=2048,
        )
        if self._response_format:
            kwargs["response_format"] = self._response_format

        try:
            resp = self.client.chat.completions.create(**kwargs)
            content = resp.choices[0].message.content
            if content is None:
                raise ValueError("LLM 返回了空响应")
            logger.debug("LLM 响应 (前200字符): %s", content[:200])
            return content
        except Exception as e:
            logger.error("LLM 调用失败: %s", e)
            raise