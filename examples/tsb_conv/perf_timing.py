"""轮级模块耗时采集（叶子模块，零依赖：仅标准库）。

设计口径（与 eval 报告的时延章节共用同一套语义，见 turn_perf.py）：
- **墙钟耗时**：`perf_counter/monotonic` 秒级精度，各模块 await 前后差值；
- **并行段各计各的**：Guard ∥ Talker、判分卡 ∥ gap 判定 ∥ 选择门、相关性 ∥ 幻觉
  等并行调用各自累计——Σ模块耗时可**大于**整轮总耗时，属预期（看占比而非求和）；
- **计入范围**：仅真正发起并被消费/被取消的调用；fire-and-forget 后台任务
  （如复用缓存写入）不计——不影响用户侧时延；
- **落点**：`meta["timing"][<name>_ms]`（累计值）与 `meta["timing"][<name>_calls]`
  （LLM/检索调用次数），随 TalkerResult.meta → ctx.trace → turn_log debug 全链透出。

用法：
    from examples.tsb_conv.perf_timing import timing_add, timed_await
    t0 = time.monotonic()
    answer = await self._generate(prompt)
    timing_add(meta, "generate", (time.monotonic() - t0) * 1000, calls=1)
    # 或对直控协程：
    card = await timed_await(j.judge(...), meta, "judge", calls=1)
"""

from __future__ import annotations

import time
from typing import Any, Optional


def timing_add(meta: Optional[dict], name: str, ms: float, calls: int = 0) -> None:
    """把模块墙钟耗时累加进 meta['timing']（meta 为 None / 非 dict 时静默跳过）。"""
    if not isinstance(meta, dict):
        return
    t = meta.setdefault("timing", {})
    t[f"{name}_ms"] = round(float(t.get(f"{name}_ms", 0.0)) + float(ms), 1)
    if calls:
        t[f"{name}_calls"] = int(t.get(f"{name}_calls", 0)) + int(calls)


async def timed_await(coro: Any, meta: Optional[dict], name: str, calls: int = 0):
    """await 协程并把墙钟耗时记入 meta['timing'][name]（含异常路径，finally 记账）。"""
    t0 = time.monotonic()
    try:
        return await coro
    finally:
        timing_add(meta, name, (time.monotonic() - t0) * 1000, calls)