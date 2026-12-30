"""Bounded, deterministic expert swap search."""
from __future__ import annotations
from dataclasses import dataclass
from .collector import LoadSnapshot
from .evaluator import CandidateEvaluation, LatencyEvaluator
from .placement import Placement

@dataclass(frozen=True)
class Candidate:
    placement: Placement
    evaluation: CandidateEvaluation
    layer: int
    swaps: tuple[tuple[int, int], ...]

    @property
    def is_keep_current(self) -> bool:
        return not self.swaps

class SwapOptimizer:
    def __init__(self, evaluator: LatencyEvaluator, *, target_layers: int = 2, pairs_per_layer: int = 1, budget: int = 64, horizon_steps: int = 64,
                 decision_us: float = 0.0, collection_us: float = 0.0) -> None:
        self.evaluator = evaluator
        self.target_layers = max(1, target_layers)
        self.pairs_per_layer = max(1, pairs_per_layer)
        self.budget = max(1, budget)
        self.horizon_steps = max(1, horizon_steps)
        self.decision_us = max(0.0, decision_us)
        self.collection_us = max(0.0, collection_us)

    def _layer_order(self, snapshot: LoadSnapshot, placement: Placement) -> list[int]:
        return sorted(range(placement.num_layers), key=lambda layer: snapshot.imbalance(layer), reverse=True)

    def _pairs(self, layer: int, placement: Placement, snapshot: LoadSnapshot) -> list[tuple[int, int]]:
        rank_loads = snapshot.rank_loads(layer)
        source = snapshot.source_by_layer_rank_logical.get(layer, {})
        pairs: list[tuple[int, int]] = []
        if rank_loads and len(rank_loads) >= 2 and source:
            overloaded = max(range(len(rank_loads)), key=rank_loads.__getitem__)
            underloaded = min(range(len(rank_loads)), key=rank_loads.__getitem__)
            hot_counts = source.get(overloaded, {})
            cold_counts = source.get(underloaded, {})
            hot = sorted(hot_counts, key=lambda expert: (-hot_counts[expert], expert))
            cold = sorted(cold_counts, key=lambda expert: (cold_counts[expert], expert))
            pairs.extend(
                (first, second)
                for first in hot
                for second in cold
                if first != second
                and overloaded in placement.ranks_for_logical(layer, first)
                and underloaded in placement.ranks_for_logical(layer, second)
            )
        if not pairs:
            loads = snapshot.logical_by_layer.get(layer, [0] * placement.num_logical_experts)
            ranked = sorted(range(placement.num_logical_experts), key=lambda expert: loads[expert], reverse=True)
            hot = ranked[: max(2, self.pairs_per_layer * 2)]
            cold = sorted(range(placement.num_logical_experts), key=lambda expert: loads[expert])
            pairs.extend(
                (first, second)
                for first in hot
                for second in cold
                if first != second and placement.ranks_for_logical(layer, first) != placement.ranks_for_logical(layer, second)
            )
        return pairs[: self.budget]

    def search(self, placement: Placement, snapshot: LoadSnapshot) -> list[Candidate]:
        candidates, examined = [], 0
        for layer in self._layer_order(snapshot, placement)[: self.target_layers]:
            for first, second in self._pairs(layer, placement, snapshot):
                if examined >= self.budget:
                    break
                examined += 1
                candidate_placement = placement.swap(layer, first, second)
                evaluation = self.evaluator.evaluate(
                    placement,
                    candidate_placement,
                    snapshot,
                    horizon_steps=self.horizon_steps,
                    decision_us=self.decision_us,
                    collection_us=self.collection_us,
                )
                candidates.append(Candidate(candidate_placement, evaluation, layer, ((first, second),)))
        return sorted(candidates, key=lambda c: c.evaluation.net_gain_us, reverse=True)

    def keep_current(self, placement: Placement, snapshot: LoadSnapshot) -> Candidate:
        evaluation = self.evaluator.evaluate(
            placement,
            placement,
            snapshot,
            horizon_steps=self.horizon_steps,
            decision_us=self.decision_us,
            collection_us=self.collection_us,
        )
        return Candidate(placement, evaluation, -1, ())

    def best(self, placement: Placement, snapshot: LoadSnapshot) -> Candidate | None:
        values = self.search(placement, snapshot)
        values.append(self.keep_current(placement, snapshot))
        return max(values, key=lambda c: c.evaluation.net_gain_us)
