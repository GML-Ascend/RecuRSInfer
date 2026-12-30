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
            # Do not materialize the full hot x cold Cartesian product.  The
            # old implementation created up to 16,384 pairs before slicing to
            # the configured budget and repeatedly scanned placement rows.
            # The controller only needs a bounded prefix of ranked experts.
            hot = sorted(hot_counts, key=lambda expert: (-hot_counts[expert], expert))
            cold = sorted(cold_counts, key=lambda expert: (cold_counts[expert], expert))
            rank_by_expert = {
                expert: placement.ranks_for_logical(layer, expert)
                for expert in set(hot[: self.budget] + cold[: self.budget])
            }
            for first in hot[: self.budget]:
                if overloaded not in rank_by_expert.get(first, ()):
                    continue
                for second in cold[: self.budget]:
                    if first == second or underloaded not in rank_by_expert.get(second, ()):
                        continue
                    pairs.append((first, second))
                    if len(pairs) >= self.budget:
                        return pairs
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

    def search(self, placement: Placement, snapshot: LoadSnapshot, prepared: dict | None = None) -> list[Candidate]:
        candidates, examined = [], 0
        ordered_layers = self._layer_order(snapshot, placement)[: self.target_layers]
        prepared = prepared if prepared is not None else self.evaluator.prepare_incremental(
            placement, snapshot, ordered_layers
        )
        baseline = (
            self.evaluator.evaluation_from_prepared(
                prepared, horizon_steps=self.horizon_steps,
                decision_us=self.decision_us, collection_us=self.collection_us,
            ) if prepared is not None else self.evaluator.evaluate(
                placement, placement, snapshot, horizon_steps=self.horizon_steps,
                decision_us=self.decision_us, collection_us=self.collection_us,
            )
        )
        for layer in ordered_layers:
            for first, second in self._pairs(layer, placement, snapshot):
                if examined >= self.budget:
                    break
                examined += 1
                candidate_placement = placement.swap(layer, first, second)
                evaluation = self.evaluator.evaluate_swap(
                    placement,
                    candidate_placement,
                    snapshot,
                    horizon_steps=self.horizon_steps,
                    decision_us=self.decision_us,
                    collection_us=self.collection_us,
                    baseline=baseline,
                    prepared=prepared,
                    changed_logicals=(first, second),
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
        ordered_layers = self._layer_order(snapshot, placement)[: self.target_layers]
        prepared = self.evaluator.prepare_incremental(placement, snapshot, ordered_layers)
        values = self.search(placement, snapshot, prepared)
        if prepared is not None:
            values.append(Candidate(
                placement,
                self.evaluator.evaluation_from_prepared(
                    prepared, horizon_steps=self.horizon_steps,
                    decision_us=self.decision_us, collection_us=self.collection_us,
                ),
                -1, (),
            ))
        else:
            values.append(self.keep_current(placement, snapshot))
        return max(values, key=lambda c: c.evaluation.net_gain_us)
