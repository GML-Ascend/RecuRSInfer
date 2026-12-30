"""Hardware latency buckets collected from real Ascend executions.

The table is intentionally independent of torch and can be calibrated by a
standalone NPU benchmark, then loaded by the CPU-side placement evaluator.
"""
from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class LatencySample:
    token_count: int
    active_experts: int
    max_expert_tokens: int
    dispatch_tokens: int
    expert_compute_us: float
    dispatch_us: float
    combine_us: float
    critical_path_us: float


class HardwareLatencyTable:
    """Nearest-neighbour bucket table with deterministic interpolation."""

    def __init__(self, samples: list[LatencySample] | None = None) -> None:
        self.samples = list(samples or [])

    def add(self, sample: LatencySample) -> None:
        if min(sample.token_count, sample.active_experts, sample.max_expert_tokens) < 0:
            raise ValueError("latency bucket dimensions must be non-negative")
        if min(sample.expert_compute_us, sample.dispatch_us, sample.combine_us, sample.critical_path_us) < 0:
            raise ValueError("latency values must be non-negative")
        self.samples.append(sample)

    def predict(self, token_count: int, active_experts: int, max_expert_tokens: int, dispatch_tokens: int) -> dict[str, float] | None:
        if not self.samples:
            return None
        query = (token_count, active_experts, max_expert_tokens, dispatch_tokens)
        exact = [
            sample for sample in self.samples
            if (sample.token_count, sample.active_experts, sample.max_expert_tokens, sample.dispatch_tokens) == query
        ]
        if exact:
            return {
                field: float(statistics.median(getattr(sample, field) for sample in exact))
                for field in ("expert_compute_us", "dispatch_us", "combine_us", "critical_path_us")
            }
        ranked = sorted(
            self.samples,
            key=lambda sample: sum(abs(a - b) / max(1, abs(b), 1) for a, b in zip(
                (sample.token_count, sample.active_experts, sample.max_expert_tokens, sample.dispatch_tokens), query
            )),
        )[:2]
        if len(ranked) == 1:
            weight = [1.0]
        else:
            distances = [sum(abs(a - b) for a, b in zip(
                (sample.token_count, sample.active_experts, sample.max_expert_tokens, sample.dispatch_tokens), query
            )) for sample in ranked]
            if distances[0] == 0:
                weight = [1.0, 0.0]
            elif distances[0] == distances[1]:
                weight = [0.5, 0.5]
            else:
                weight = [distances[1] / sum(distances), distances[0] / sum(distances)]
        values = {}
        for field in ("expert_compute_us", "dispatch_us", "combine_us", "critical_path_us"):
            values[field] = sum(getattr(sample, field) * factor for sample, factor in zip(ranked, weight))
        return values

    def to_dict(self) -> dict:
        return {"version": 1, "samples": [asdict(sample) for sample in self.samples]}

    @classmethod
    def from_dict(cls, value: dict) -> "HardwareLatencyTable":
        if value.get("version", 1) != 1:
            raise ValueError("unsupported latency table version")
        return cls([LatencySample(**sample) for sample in value.get("samples", [])])

    def write(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def read(cls, path: str | Path) -> "HardwareLatencyTable":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
