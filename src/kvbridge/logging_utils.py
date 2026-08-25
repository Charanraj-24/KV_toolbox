"""Structured logs. Plain dataclasses -> dicts, so `logs` in the public API
is JSON-serializable and easy to aggregate in `evaluate()`."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class StepLog:
    step_name: str
    model_name: str
    prompt_tokens_total: int
    cache_hit_tokens: int         
    prefill_tokens: int           
    generated_tokens: int
    prefill_latency_s: float
    decode_latency_s: float
    cross_model_adapter_fired: bool = False
    adapter_overhead_s: float = 0.0
    fallback_triggered: bool = False
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PipelineLog:
    steps: list[StepLog] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"steps": [s.to_dict() for s in self.steps]}

    @property
    def total_prefill_latency_s(self) -> float:
        return sum(s.prefill_latency_s for s in self.steps)

    @property
    def total_decode_latency_s(self) -> float:
        return sum(s.decode_latency_s for s in self.steps)

    @property
    def total_adapter_overhead_s(self) -> float:
        return sum(s.adapter_overhead_s for s in self.steps)

    @property
    def total_cache_hit_tokens(self) -> int:
        return sum(s.cache_hit_tokens for s in self.steps)

    @property
    def any_fallback_triggered(self) -> bool:
        return any(s.fallback_triggered for s in self.steps)
