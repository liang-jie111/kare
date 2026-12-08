"""延迟指标采集（Latency instrumentation and metrics tracking）。

从 VoiceAgentRAG/voice_optimized_rag/utils/metrics.py 完全复用，逻辑保持一致，
仅对类属性补中文释义。提供三类能力：
- `LatencyRecord`：单条延迟测量记录
- `MetricsCollector`：采集并汇总各系统组件的延迟指标与计数器
- `Timer`：计时上下文管理器，包裹一段操作自动记录耗时
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any


@dataclass
class LatencyRecord:
    """单条延迟测量记录。"""

    component: str       # 组件名（如 "semantic_cache"）
    operation: str       # 操作名（如 "cache_lookup"）
    duration_ms: float   # 耗时（毫秒）
    timestamp: float     # 记录时间戳（time.time()）


class MetricsCollector:
    """采集并汇总各系统组件的延迟指标与计数器。"""

    def __init__(self) -> None:
        self._records: list[LatencyRecord] = []          # 延迟记录列表
        self._counters: dict[str, int] = defaultdict(int)  # 计数器映射（如 cache_hit/cache_miss）

    def record_latency(self, component: str, operation: str, duration_ms: float) -> None:
        self._records.append(LatencyRecord(
            component=component,
            operation=operation,
            duration_ms=duration_ms,
            timestamp=time.time(),
        ))

    def increment(self, counter_name: str, amount: int = 1) -> None:
        self._counters[counter_name] += amount

    def get_counter(self, counter_name: str) -> int:
        return self._counters.get(counter_name, 0)

    @property
    def cache_hit_rate(self) -> float:
        hits = self._counters.get("cache_hit", 0)
        misses = self._counters.get("cache_miss", 0)
        total = hits + misses
        return hits / total if total > 0 else 0.0

    def get_avg_latency(self, component: str, operation: str | None = None) -> float:
        filtered = [
            r for r in self._records
            if r.component == component
            and (operation is None or r.operation == operation)
        ]
        if not filtered:
            return 0.0
        return sum(r.duration_ms for r in filtered) / len(filtered)

    def get_p99_latency(self, component: str, operation: str | None = None) -> float:
        filtered = sorted(
            (r.duration_ms for r in self._records
             if r.component == component
             and (operation is None or r.operation == operation))
        )
        if not filtered:
            return 0.0
        idx = int(len(filtered) * 0.99)
        return filtered[min(idx, len(filtered) - 1)]

    def summary(self) -> dict[str, Any]:
        components = {r.component for r in self._records}
        result: dict[str, Any] = {
            "counters": dict(self._counters),
            "cache_hit_rate": f"{self.cache_hit_rate:.1%}",
            "latency": {},
        }
        for comp in sorted(components):
            comp_records = [r for r in self._records if r.component == comp]
            operations = {r.operation for r in comp_records}
            result["latency"][comp] = {}
            for op in sorted(operations):
                result["latency"][comp][op] = {
                    "avg_ms": round(self.get_avg_latency(comp, op), 2),
                    "p99_ms": round(self.get_p99_latency(comp, op), 2),
                    "count": sum(1 for r in comp_records if r.operation == op),
                }
        return result

    def reset(self) -> None:
        self._records.clear()
        self._counters.clear()


class Timer:
    """计时上下文管理器：包裹一段操作，退出时自动记录耗时到采集器。"""

    def __init__(self, metrics: MetricsCollector, component: str, operation: str) -> None:
        self._metrics = metrics        # 归属的指标采集器
        self._component = component    # 组件名
        self._operation = operation    # 操作名
        self._start: float = 0         # 起始 perf_counter 值

    def __enter__(self) -> Timer:
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args: Any) -> None:
        elapsed_ms = (time.perf_counter() - self._start) * 1000
        self._metrics.record_latency(self._component, self._operation, elapsed_ms)
        self.elapsed_ms = elapsed_ms   # 供调用方在 with 语句后读取耗时