"""通用工具函数。"""
from __future__ import annotations

import inspect
import math
from typing import Any


def num(v: Any, default: float = 0.0) -> float:
    """安全转 float。"""
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def sigmoid(x: float) -> float:
    """数值稳定的 sigmoid。"""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


async def maybe_await(v):
    """兼容同步/异步返回值。"""
    if inspect.isawaitable(v):
        return await v
    return v