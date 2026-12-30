"""Low-frequency expert routing statistics.

``record`` accepts already materialized router IDs or a compact count vector.
The Ascend adapter calls it after the operator has produced physical expert
counts, so the collector never synchronizes a device for every token.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Mapping


@dataclass(frozen=True)
class LoadSample:
    layer: int
    rank: int
    source_rank: int
    logical: tuple[int, ...]
    physical: tuple[int, ...]
    phase: str
    step: int
    timestamp_ns: int
    compute_us: float | None = None
    dispatch_us: float | None = None
    combine_us: float | None = None


@dataclass
class LoadSnapshot:
    first_step: int
    last_step: int
    samples: int
    logical_by_layer: dict[int, list[int]]
    physical_by_layer_rank: dict[int, dict[int, list[int]]]
    source_by_layer_rank_logical: dict[int, dict[int, dict[int, int]]]
    timings_by_layer_rank: dict[int, dict[int, dict[str, float]]]
    phases: dict[str, int]

    def rank_loads(self, layer: int) -> list[float]:
        return [sum(self.physical_by_layer_rank.get(layer, {}).get(rank, [])) for rank in sorted(self.physical_by_layer_rank.get(layer, {}))]

    def imbalance(self, layer: int) -> float:
        loads = self.rank_loads(layer)
        if not loads or sum(loads) == 0:
            return 0.0
        mean = sum(loads) / len(loads)
        return max(loads) / mean - 1.0


class ExpertLoadCollector:
    def __init__(self, num_layers: int, num_logical_experts: int, window_steps: int = 64) -> None:
        if min(num_layers, num_logical_experts, window_steps) < 1:
            raise ValueError("collector dimensions must be positive")
        self.num_layers = num_layers
        self.num_logical_experts = num_logical_experts
        self.window_steps = window_steps
        self._samples: list[LoadSample] = []
        self._step = -1
        self._logical_totals = defaultdict(lambda: [0] * self.num_logical_experts)
        self._physical_totals = defaultdict(lambda: defaultdict(lambda: [0] * self.num_logical_experts))
        self._source_totals = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        self._timing_totals = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        self._phase_totals = defaultdict(int)

    @property
    def step(self) -> int:
        return self._step

    def record(
        self,
        layer: int,
        rank: int,
        logical: Iterable[int] | Mapping[int, int],
        physical: Iterable[int] | Mapping[int, int] | None = None,
        *,
        phase: str = "mixed",
        step: int | None = None,
        timestamp_ns: int | None = None,
        compute_us: float | None = None,
        dispatch_us: float | None = None,
        combine_us: float | None = None,
        source_rank: int | None = None,
    ) -> None:
        if not 0 <= layer < self.num_layers or rank < 0:
            raise ValueError("invalid layer or rank")
        if phase not in {"prefill", "decode", "mixed", "all"}:
            raise ValueError("invalid load phase")
        self._step = max(self._step, self._step + 1 if step is None else step)
        logical_counts = self._normalize(logical)
        physical_counts = self._normalize(physical if physical is not None else logical, physical=True)
        sample = LoadSample(
            layer, rank, rank if source_rank is None else source_rank,
            tuple(logical_counts), tuple(physical_counts), phase,
            self._step, time.time_ns() if timestamp_ns is None else timestamp_ns,
            compute_us, dispatch_us, combine_us,
        )
        self._samples.append(sample)
        self._update_totals(sample, 1)
        cutoff = self._step - self.window_steps + 1
        expired = [item for item in self._samples if item.step < cutoff]
        if expired:
            self._samples = [item for item in self._samples if item.step >= cutoff]
            for item in expired:
                self._update_totals(item, -1)

    def _update_totals(self, sample: LoadSample, sign: int) -> None:
        logical = self._logical_totals[sample.layer]
        physical = self._physical_totals[sample.layer][sample.rank]
        source = self._source_totals[sample.layer][sample.source_rank]
        for expert, count in enumerate(sample.logical):
            logical[expert] += sign * count
            source[expert] += sign * count
        for expert, count in enumerate(sample.physical):
            if expert >= len(physical):
                physical.extend([0] * (expert + 1 - len(physical)))
            physical[expert] += sign * count
        self._phase_totals[sample.phase] += sign
        for name, value in (("compute_us", sample.compute_us),
                            ("dispatch_us", sample.dispatch_us),
                            ("combine_us", sample.combine_us)):
            if value is not None:
                self._timing_totals[sample.layer][sample.rank][name] += sign * float(value)

    def record_counts(self, layer: int, rank: int, logical_counts: Iterable[int], physical_counts: Iterable[int], **kwargs) -> None:
        self.record(layer, rank, logical_counts, physical_counts, **kwargs)

    def _normalize(self, values: Iterable[int] | Mapping[int, int], *, physical: bool = False) -> list[int]:
        if isinstance(values, Mapping):
            if physical:
                width = max((int(key) for key in values), default=-1) + 1
                result = [0] * max(self.num_logical_experts, width)
            else:
                result = [0] * self.num_logical_experts
            for key, value in values.items():
                if (not physical and not 0 <= int(key) < self.num_logical_experts) or int(value) < 0:
                    raise ValueError("invalid expert count")
                result[int(key)] = int(value)
            return result
        result = [int(v) for v in values]
        if (not physical and len(result) != self.num_logical_experts) or (physical and not result) or any(v < 0 for v in result):
            raise ValueError("expert count vector has an invalid length or value")
        return result

    def snapshot(self, phase: str = "all") -> LoadSnapshot:
        samples = self._samples if phase in {"all", "mixed"} else [s for s in self._samples if s.phase == phase]
        if not samples:
            return LoadSnapshot(self._step, self._step, 0, {}, {}, {}, {}, {})
        if phase in {"all", "mixed"}:
            return LoadSnapshot(
                min(s.step for s in samples), max(s.step for s in samples), len(samples),
                {layer: list(values) for layer, values in self._logical_totals.items()},
                {layer: {rank: list(values) for rank, values in ranks.items()}
                 for layer, ranks in self._physical_totals.items()},
                {layer: {rank: dict(values) for rank, values in ranks.items()}
                 for layer, ranks in self._source_totals.items()},
                {layer: {rank: dict(values) for rank, values in ranks.items()}
                 for layer, ranks in self._timing_totals.items()},
                dict(self._phase_totals),
            )
        logical = defaultdict(lambda: [0] * self.num_logical_experts)
        physical = defaultdict(lambda: defaultdict(lambda: [0] * self.num_logical_experts))
        source = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        timings = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        phases = defaultdict(int)
        for sample in samples:
            phases[sample.phase] += 1
            for expert, count in enumerate(sample.logical):
                logical[sample.layer][expert] += count
                source[sample.layer][sample.source_rank][expert] += count
            for expert, count in enumerate(sample.physical):
                physical[sample.layer][sample.rank][expert] += count
            for name, value in (("compute_us", sample.compute_us), ("dispatch_us", sample.dispatch_us), ("combine_us", sample.combine_us)):
                if value is not None:
                    timings[sample.layer][sample.rank][name] += float(value)
        return LoadSnapshot(
            min(s.step for s in samples), max(s.step for s in samples), len(samples),
            {k: list(v) for k, v in logical.items()},
            {k: {r: list(v) for r, v in ranks.items()} for k, ranks in physical.items()},
            {k: {r: dict(v) for r, v in ranks.items()} for k, ranks in source.items()},
            {k: {r: dict(v) for r, v in ranks.items()} for k, ranks in timings.items()},
            dict(phases),
        )

    def clear(self) -> None:
        self._samples.clear()
        self._logical_totals.clear()
        self._physical_totals.clear()
        self._source_totals.clear()
        self._timing_totals.clear()
        self._phase_totals.clear()
