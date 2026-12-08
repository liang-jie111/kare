"""配置文件驱动入口：把全部外部消费数据放进一份 JSON。

一份配置承载五类内容（完整可运行示例见 ``config/full_input_demo.json``）：

    {
      "llm":      LLM 接入      {"mode": "mock|real|none",
                                 "responses": {话语关键词: 分类JSON},   # mock
                                 "real": {model, base_url, api_key,…}}, # real
      "agent":    构造参数       UnifiedClarifyAgent 的标量参数（白名单校验）
      "request":  主请求数据     {"utterance", "history": [{role,text,ts}],
                                 "state": {…core 风格全部状态键…},
                                 "profile": {…}, "trace_id", "expect": {…}}
      "probes":   探针矩阵       [{"name", "utterance"?, "state_over"?,
                                 "profile"?, "expect_source"?, "expect_rule"?,
                                 "expect_llm_calls"?}]
      "dialog":   detection 入口 {"latest", "state": {…DialogState 10 字段…},
                                 "other_context": {…}, "expect_*": …}
      "services": 注入函数读数    {"affect": {emotion,burden,impatience},
                                 "facts":  {uncertainty, items}}

设计原则与 input_utils 一致：只用标准库 JSON、零第三方依赖；除
``request.utterance`` 外全部字段可选，缺省按各契约的安全默认值降级。
组件级定制（collectors/gate/scorer/executors）仍走代码注入，不进配置。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Union

from ..core.types import InputContext, Turn
from ..detection.llm_client import LLMClient, MockLLMClient
from .input_utils import dialog_state_from_dict
from .pipeline import UnifiedClarifyAgent

__all__ = [
    "AGENT_PARAM_KEYS",
    "ConfigError",
    "load_config",
    "build_llm_from_config",
    "agent_kwargs_from_config",
    "build_agent_from_config",
    "context_from_request",
    "probe_context",
    "dialog_case_from_config",
]

# 允许通过配置下发的 UnifiedClarifyAgent 标量构造参数（白名单）
AGENT_PARAM_KEYS = frozenset({
    "semantic_mode",
    "llm_reply",
    "semantic_timeout_ms",
    "arbiter_timeout_ms",
    "reply_timeout_ms",
    "enable_gray_arbitration",
    "per_collector_timeout",
    "staged_gate",
    "semantic_gate",
    "llm_label_policy",
    "llm_label_threshold",
})

_UNSET = object()


class ConfigError(ValueError):
    """配置文件缺失/字段非法。"""


# ------------------------------------------------------------
# 加载与校验
# ------------------------------------------------------------

def load_config(path: Union[str, Path]) -> dict:
    """读取并校验配置文件，返回补全默认段落的 dict。"""
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"配置文件不存在: {p}")
    try:
        cfg = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ConfigError(f"配置文件 JSON 解析失败: {p}: {e}") from e
    if not isinstance(cfg, dict):
        raise ConfigError(f"配置文件根节点必须是对象: {p}")

    req = cfg.get("request")
    if not isinstance(req, dict) or not str(req.get("utterance") or "").strip():
        raise ConfigError(
            f"{p}: 缺少 request.utterance（最新用户话语）——唯一严格必填字段"
        )
    cfg.setdefault("llm", {})
    cfg.setdefault("agent", {})
    cfg.setdefault("probes", [])
    cfg.setdefault("dialog", {})
    cfg.setdefault("services", {})
    if not isinstance(cfg["probes"], list):
        raise ConfigError(f"{p}: probes 必须是数组")
    for i, pr in enumerate(cfg["probes"]):
        if not isinstance(pr, dict) or not str(pr.get("name") or "").strip():
            raise ConfigError(f"{p}: probes[{i}] 必须是含 name 的对象")
    return cfg


# ------------------------------------------------------------
# LLM 与 Agent 装配
# ------------------------------------------------------------

def build_llm_from_config(
    cfg: dict, force_real: bool = False
) -> Optional[LLMClient]:
    """按 llm 段构造客户端：mock（预置响应）/ real（OpenAI 兼容）/ none。"""
    llm_cfg = dict(cfg.get("llm") or {})
    mode = "real" if force_real else str(llm_cfg.get("mode") or "mock").lower()
    if mode == "none":
        return None
    if mode == "real":
        from ..detection.llm_client import OpenAIClient
        kw = dict(llm_cfg.get("real") or {})
        if not kw.get("model") or not kw.get("base_url"):
            raise ConfigError("llm.real 需要 model 与 base_url（OpenAI 兼容端点）")
        return OpenAIClient(**kw)
    if mode != "mock":
        raise ConfigError(f"llm.mode 必须是 mock/real/none，实际: {mode!r}")
    return MockLLMClient(dict(llm_cfg.get("responses") or {}))


def agent_kwargs_from_config(cfg: dict) -> dict:
    """提取 agent 段构造参数（白名单校验，未知键直接报错防手滑）。"""
    agent_cfg = dict(cfg.get("agent") or {})
    unknown = set(agent_cfg) - AGENT_PARAM_KEYS
    if unknown:
        raise ConfigError(
            f"agent 段含不支持的参数: {sorted(unknown)}"
            f"（可用: {sorted(AGENT_PARAM_KEYS)}；组件级定制请走代码注入）"
        )
    return agent_cfg


def build_agent_from_config(
    cfg: dict,
    llm: Any = _UNSET,
    force_real: bool = False,
    collectors: Optional[list] = None,
) -> UnifiedClarifyAgent:
    """按配置装配 UnifiedClarifyAgent；llm 未显式给出时按 llm 段构造。"""
    if llm is _UNSET:
        llm = build_llm_from_config(cfg, force_real=force_real)
    kwargs = agent_kwargs_from_config(cfg)
    if collectors is not None:
        kwargs["collectors"] = collectors
    return UnifiedClarifyAgent(llm, **kwargs)


# ------------------------------------------------------------
# 请求数据 → 运行入口对象
# ------------------------------------------------------------

def _history_to_turns(items: Optional[list]) -> list:
    """配置 history（[{role,text|content,ts?}]）→ core Turn 列表。"""
    turns = []
    for h in items or []:
        if not isinstance(h, dict):
            continue
        try:
            ts = float(h.get("ts") or 0.0)
        except (TypeError, ValueError):
            ts = 0.0
        turns.append(Turn(
            role=str(h.get("role") or "user"),
            text=str(h.get("text") or h.get("content") or ""),
            ts=ts,
        ))
    return turns


def context_from_request(
    request: dict,
    *,
    utterance: Optional[str] = None,
    state_over: Optional[dict] = None,
    profile: Any = _UNSET,
    trace_id: Optional[str] = None,
) -> InputContext:
    """request 段 → InputContext，支持探针增量覆盖。

    - ``state_over`` 浅合并进 request.state（探针翻转单字段用）；
    - ``profile`` 未显式传入时用 request.profile；显式传 ``{}`` 表示清空
      （如非 vip 对照组）。
    """
    state = dict(request.get("state") or {})
    state.update(state_over or {})
    prof = (request.get("profile") or {}) if profile is _UNSET else (profile or {})
    return InputContext(
        utterance=str(
            request.get("utterance") or "" if utterance is None else utterance
        ),
        history=_history_to_turns(request.get("history")),
        state=state,
        profile=dict(prof),
        trace_id=str(
            request.get("trace_id") or "" if trace_id is None else trace_id
        ),
    )


def probe_context(request: dict, probe: dict) -> InputContext:
    """主 request + 单个探针的增量覆盖 → InputContext。"""
    return context_from_request(
        request,
        utterance=probe.get("utterance"),
        state_over=probe.get("state_over"),
        profile=probe["profile"] if "profile" in probe else _UNSET,
        trace_id=str(probe.get("name") or ""),
    )


def dialog_case_from_config(dialog: dict):
    """dialog 段 → (latest, DialogState, other_context)，走 run_dialog 入口。"""
    latest = str(dialog.get("latest") or dialog.get("utterance") or "")
    state = dialog_state_from_dict(dialog.get("state"))
    other = dict(dialog.get("other_context") or {})
    return latest, state, other