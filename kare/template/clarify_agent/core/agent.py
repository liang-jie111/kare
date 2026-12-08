"""主流程：输入 → 特征采集 → 门控 → 双通道评分 → 灰区/阈值 → 执行。"""
from __future__ import annotations

import time
from typing import Any, Optional

from .arbiter import LLMArbiter
from .collectors import BaseCollector, default_collectors, gather_features
from .executors import default_executors
from .gate import HardGate, default_gate_rules
from .scorer import DualChannelScorer, decide_by_threshold, extract_signals, is_gray
from .types import AgentResult, Decision, DecisionType, FeaturePacket, InputContext


class ClarifyAgent:
    def __init__(
        self,
        collectors: Optional[list[BaseCollector]] = None,
        gate: Optional[HardGate] = None,
        scorer: Optional[DualChannelScorer] = None,
        arbiter: Optional[LLMArbiter] = None,
        executors: Optional[dict] = None,
        semantic_llm=None,                       # 新增：注入 LLM 语义检查
        semantic_timeout_ms: int = 500,          # 新增：语义检查超时
        per_collector_timeout: float = 0.8,
        enable_gray_arbitration: bool = True,
    ):
        self.collectors = collectors or default_collectors(
            semantic_llm=semantic_llm,
            semantic_timeout_ms=semantic_timeout_ms,
        )
        self.gate = gate or HardGate(default_gate_rules())
        self.scorer = scorer or DualChannelScorer()
        self.arbiter = arbiter
        self.executors = executors or default_executors()
        self.per_collector_timeout = per_collector_timeout
        self.enable_gray_arbitration = enable_gray_arbitration

    async def run(self, ctx: InputContext) -> AgentResult:
        t0 = time.perf_counter()
        trace: dict[str, Any] = {"trace_id": ctx.trace_id}

        # ---- 1) 并行特征采集 ----
        packet = await gather_features(ctx, self.collectors, self.per_collector_timeout)
        trace["feature_errors"] = packet.errors
        trace["feature_latency_ms"] = {
            k: round(v, 2) for k, v in packet.latency_ms.items()
        }
        trace["semantic"] = packet.semantic          # ← 本次新增的这行

        # ---- 2) 硬规则门控 ----
        gate = self.gate.evaluate(ctx, packet)
        trace["gate"] = {
            "hit": gate.hit,
            "rule": gate.rule_id,
            "kind": gate.kind,
            "reason": gate.reason,
        }
        if gate.hit:
            decision = Decision(
                type=gate.decision,
                source="gate",
                reason=gate.reason,
                confidence=1.0,
            )
            return await self._finalize(ctx, packet, decision, 0.0, 0.0, trace, t0)

        # ---- 3) 双通道评分 ----
        signals = extract_signals(ctx, packet)
        sf, sc = self.scorer.score(signals)
        trace["signals"] = {k: round(v, 4) for k, v in signals.items()}
        trace["scores"] = {"s_followup": round(sf, 4), "s_confirm": round(sc, 4)}

        # ---- 4) 灰区 / 阈值决策 ----
        if (
            self.enable_gray_arbitration
            and self.arbiter
            and is_gray(sf, sc, self.scorer.cfg)
        ):
            trace["route"] = "gray"
            decision = await self.arbiter.arbitrate(ctx, packet, sf, sc)
            if decision is None:
                trace["gray_fallback"] = True
                decision = self._threshold_decision(
                    sf, sc, prefix="threshold_fallback"
                )
        else:
            trace["route"] = "threshold"
            decision = self._threshold_decision(sf, sc)

        return await self._finalize(ctx, packet, decision, sf, sc, trace, t0)

    def _threshold_decision(
        self,
        sf: float,
        sc: float,
        prefix: str = "threshold",
    ) -> Decision:
        dtype = decide_by_threshold(sf, sc, self.scorer.cfg)
        return Decision(
            type=dtype,
            source=prefix,
            reason=f"阈值决策 s_followup={sf:.3f} s_confirm={sc:.3f}",
            confidence=max(sf, sc),
        )

    async def _finalize(
        self,
        ctx: InputContext,
        packet: FeaturePacket,
        decision: Decision,
        sf: float,
        sc: float,
        trace: dict,
        t0: float,
    ) -> AgentResult:
        executor = self.executors.get(decision.type)
        payload: dict = {}
        if executor is not None:
            try:
                payload = await executor.run(ctx, packet, decision) or {}
            except Exception as e:      # noqa: BLE001
                payload = {"error": f"{type(e).__name__}:{e}"}
                trace["executor_error"] = payload["error"]

        merged = {**decision.payload, **payload}
        trace["decision"] = decision.type.value
        trace["source"] = decision.source

        return AgentResult(
            decision=decision.type,
            payload=merged,
            source=decision.source,
            reason=decision.reason,
            s_followup=sf,
            s_confirm=sc,
            trace=trace,
            latency_ms=(time.perf_counter() - t0) * 1000,
        )