"""Latency and migration-cost model for candidate placements."""
from __future__ import annotations
from dataclasses import dataclass, field
from .collector import LoadSnapshot
from .calibration import HardwareLatencyTable
from .placement import Placement

@dataclass(frozen=True)
class HardwareProfile:
    """Measured bucket model. Values are microseconds per scheduling step."""
    expert_fixed_us: float = 0.0
    expert_token_us: float = 1.0
    dispatch_fixed_us: float = 0.0
    dispatch_token_us: float = 0.0
    combine_fixed_us: float = 0.0
    combine_token_us: float = 0.0
    communication_token_us: float = 0.0
    migration_byte_us: float = 0.0
    mapping_update_us: float = 0.0
    measured: bool = False

@dataclass(frozen=True)
class PlacementEstimate:
    rank_compute_us: dict[int, float]
    rank_communication_us: dict[int, float]
    critical_path_us: float
    migration_us: float
    decision_us: float = 0.0
    collection_us: float = 0.0
    @property
    def total_us(self) -> float:
        return self.critical_path_us + self.migration_us + self.decision_us + self.collection_us

@dataclass(frozen=True)
class CandidateEvaluation:
    before: PlacementEstimate
    after: PlacementEstimate
    horizon_steps: int
    gross_gain_us: float
    net_gain_us: float
    changed_experts: tuple[tuple[int, int, int], ...] = field(default_factory=tuple)
    collection_us: float = 0.0

class LatencyEvaluator:
    def __init__(self, profile: HardwareProfile | None = None, *, bytes_per_expert: int = 0,
                 latency_table: HardwareLatencyTable | None = None) -> None:
        self.profile = profile or HardwareProfile()
        self.bytes_per_expert = bytes_per_expert
        self.latency_table = latency_table

    def _estimate(self, placement: Placement, snapshot: LoadSnapshot, layer: int | None = None) -> PlacementEstimate:
        layers = range(placement.num_layers) if layer is None else (layer,)
        rank_compute: dict[int, float] = {}
        rank_comm: dict[int, float] = {}
        for current_layer in layers:
            rank_load = {rank: 0.0 for rank in range(placement.ep_size)}
            rank_comm_tokens = {rank: 0.0 for rank in range(placement.ep_size)}
            rank_expert_counts: dict[int, list[float]] = {rank: [] for rank in range(placement.ep_size)}
            source = snapshot.source_by_layer_rank_logical.get(current_layer, {})
            for logical, total in enumerate(snapshot.logical_by_layer.get(current_layer, [])):
                ranks = placement.ranks_for_logical(current_layer, logical)
                if not ranks:
                    continue
                per_replica = float(total) / len(ranks)
                for target_rank in ranks:
                    rank_load[target_rank] += per_replica
                    rank_expert_counts[target_rank].append(per_replica)
                    for source_rank, source_counts in source.items():
                        moved = float(source_counts.get(logical, 0)) / len(ranks)
                        if source_rank != target_rank:
                            rank_comm_tokens[target_rank] += moved
            for rank in rank_load:
                table_prediction = self.latency_table.predict(
                    int(rank_load[rank]),
                    sum(tokens > 0 for tokens in rank_expert_counts[rank]),
                    int(max(rank_expert_counts[rank], default=0)),
                    int(rank_comm_tokens[rank]),
                ) if self.latency_table else None
                if table_prediction is None:
                    compute = self.profile.expert_fixed_us + rank_load[rank] * self.profile.expert_token_us
                    dispatch = self.profile.dispatch_fixed_us + rank_comm_tokens[rank] * self.profile.dispatch_token_us
                    combine = self.profile.combine_fixed_us + rank_comm_tokens[rank] * self.profile.combine_token_us
                else:
                    compute = table_prediction["expert_compute_us"]
                    dispatch = table_prediction["dispatch_us"]
                    combine = table_prediction["combine_us"]
                rank_compute[rank] = rank_compute.get(rank, 0.0) + compute
                rank_comm[rank] = rank_comm.get(rank, 0.0) + dispatch + combine + rank_comm_tokens[rank] * self.profile.communication_token_us
        critical = max((rank_compute[r] + rank_comm.get(r, 0.0) for r in rank_compute), default=0.0)
        return PlacementEstimate(rank_compute, rank_comm, critical, 0.0)

    @staticmethod
    def _expert_contribution(snapshot: LoadSnapshot, layer: int, logical: int,
                            ranks: tuple[int, ...]) -> tuple[dict[int, float], dict[int, float]]:
        """Return per-Rank load and communication contribution for one expert."""
        if not ranks:
            return {}, {}
        total = float(snapshot.logical_by_layer.get(layer, [])[logical])
        divisor = float(len(ranks))
        source = snapshot.source_by_layer_rank_logical.get(layer, {})
        loads = {rank: total / divisor for rank in ranks}
        comm = {
            rank: sum(float(counts.get(logical, 0)) / divisor
                      for source_rank, counts in source.items() if source_rank != rank)
            for rank in ranks
        }
        return loads, comm

    def prepare_incremental(self, placement: Placement, snapshot: LoadSnapshot,
                            layers: list[int] | tuple[int, ...] | None = None) -> dict | None:
        """Precompute linear-model Rank features shared by all swap candidates."""
        if self.latency_table is not None:
            return None
        compute = {rank: 0.0 for rank in range(placement.ep_size)}
        comm = {rank: 0.0 for rank in range(placement.ep_size)}
        parts: dict[tuple[int, int], tuple[dict[int, float], dict[int, float]]] = {}
        selected_layers = tuple(range(placement.num_layers) if layers is None else layers)
        for layer in selected_layers:
            values = snapshot.logical_by_layer.get(layer, [])
            source = snapshot.source_by_layer_rank_logical.get(layer, {})
            source_totals = [0.0] * len(values)
            for counts in source.values():
                for logical, count in counts.items():
                    if logical < len(source_totals):
                        source_totals[logical] += float(count)
            layer_load = {rank: 0.0 for rank in range(placement.ep_size)}
            layer_comm = {rank: 0.0 for rank in range(placement.ep_size)}
            for logical in range(len(values)):
                ranks = placement.ranks_for_logical(layer, logical)
                divisor = float(len(ranks)) if ranks else 1.0
                total = float(values[logical]) / divisor if ranks else 0.0
                contribution = (
                    {rank: total for rank in ranks},
                    {rank: (source_totals[logical] - float(source.get(rank, {}).get(logical, 0))) / divisor
                     for rank in ranks},
                )
                parts[(layer, logical)] = contribution
                for rank, value in contribution[0].items():
                    layer_load[rank] += value
                for rank, value in contribution[1].items():
                    layer_comm[rank] += value
            for rank in compute:
                compute[rank] += self.profile.expert_fixed_us + layer_load[rank] * self.profile.expert_token_us
                comm[rank] += (
                    self.profile.dispatch_fixed_us + self.profile.combine_fixed_us
                    + layer_comm[rank] * (self.profile.dispatch_token_us
                                          + self.profile.combine_token_us
                                          + self.profile.communication_token_us)
                )
        return {"compute": compute, "comm": comm, "parts": parts,
                "critical": self._aggregate_critical(compute, comm)}

    def _linear_critical(self, loads: dict[int, float], comm: dict[int, float]) -> float:
        return max(
            self.profile.expert_fixed_us + value * self.profile.expert_token_us
            + self.profile.dispatch_fixed_us + comm[rank] * self.profile.dispatch_token_us
            + self.profile.combine_fixed_us + comm[rank] * self.profile.combine_token_us
            + comm[rank] * self.profile.communication_token_us
            for rank, value in loads.items()
        ) if loads else 0.0

    @staticmethod
    def _aggregate_critical(compute: dict[int, float], comm: dict[int, float]) -> float:
        return max((compute[rank] + comm.get(rank, 0.0) for rank in compute), default=0.0)

    def evaluation_from_prepared(self, prepared: dict, *, horizon_steps: int,
                                 decision_us: float = 0.0,
                                 collection_us: float = 0.0) -> CandidateEvaluation:
        critical = prepared["critical"]
        before = PlacementEstimate(prepared["compute"], prepared["comm"], critical, 0.0)
        after = PlacementEstimate(prepared["compute"], prepared["comm"], critical, 0.0,
                                  decision_us, collection_us)
        return CandidateEvaluation(before, after, horizon_steps, 0.0,
                                   -decision_us - collection_us, (), collection_us)

    def _fast_swap_critical_path(self, current: Placement, candidate: Placement,
                                 snapshot: LoadSnapshot, layer: int,
                                 prepared: dict | None = None,
                                 changed_logicals: tuple[int, ...] | None = None) -> tuple[float, float] | None:
        """Evaluate a one-layer swap without rebuilding every candidate layout.

        The fast path is intentionally limited to the linear profile model.
        Hardware table lookups can be nonlinear in expert shape, so they keep
        the conservative full evaluator until a table-specific incremental
        implementation is calibrated.
        """
        if self.latency_table is not None:
            return None
        prepared = prepared or self.prepare_incremental(current, snapshot)
        if prepared is None:
            return None
        before_compute = prepared["compute"]
        before_comm = prepared["comm"]
        after_compute = dict(before_compute)
        after_comm = dict(before_comm)
        changed = changed_logicals or tuple(
            logical for logical in range(current.num_logical_experts)
            if current.ranks_for_logical(layer, logical) != candidate.ranks_for_logical(layer, logical)
        )
        for logical in changed:
            old_load, old_comm = prepared["parts"][layer, logical]
            new_load, new_comm = self._expert_contribution(snapshot, layer, logical,
                                                           candidate.ranks_for_logical(layer, logical))
            for rank in before_compute:
                after_compute[rank] += (new_load.get(rank, 0.0) - old_load.get(rank, 0.0)) * self.profile.expert_token_us
                after_comm[rank] += (new_comm.get(rank, 0.0) - old_comm.get(rank, 0.0)) * (
                    self.profile.dispatch_token_us + self.profile.combine_token_us
                    + self.profile.communication_token_us
                )

        return prepared["critical"], self._aggregate_critical(after_compute, after_comm)

    def evaluate(self, current: Placement, candidate: Placement, snapshot: LoadSnapshot, *, horizon_steps: int = 1,
                 decision_us: float = 0.0, collection_us: float = 0.0,
                 migration_bytes_per_expert: int | None = None) -> CandidateEvaluation:
        before = self._estimate(current, snapshot)
        after_base = self._estimate(candidate, snapshot)
        changed = []
        for layer, (old_row, new_row) in enumerate(zip(current.rows, candidate.rows)):
            for physical, (old, new) in enumerate(zip(old_row, new_row)):
                if old != new:
                    changed.append((layer, old, new))
        unique_changes = len({(layer, min(old, new), max(old, new)) for layer, old, new in changed})
        migration_bytes = self.bytes_per_expert if migration_bytes_per_expert is None else migration_bytes_per_expert
        migration_us = unique_changes * migration_bytes * self.profile.migration_byte_us + (self.profile.mapping_update_us if unique_changes else 0.0)
        after = PlacementEstimate(
            after_base.rank_compute_us,
            after_base.rank_communication_us,
            after_base.critical_path_us,
            migration_us,
            decision_us,
            collection_us,
        )
        gross = (before.critical_path_us - after.critical_path_us) * max(1, horizon_steps)
        net = gross - migration_us - decision_us - collection_us
        return CandidateEvaluation(
            before, after, horizon_steps, gross, net, tuple(changed), collection_us
        )

    def evaluate_swap(self, current: Placement, candidate: Placement, snapshot: LoadSnapshot, *,
                      horizon_steps: int = 1, decision_us: float = 0.0,
                      collection_us: float = 0.0, baseline: CandidateEvaluation | None = None,
                      prepared: dict | None = None,
                      changed_logicals: tuple[int, ...] | None = None) -> CandidateEvaluation:
        """Evaluate a candidate with incremental Rank accounting when possible."""
        changed = []
        if changed_logicals is not None:
            layer = next((index for index, (old, new) in enumerate(zip(current.rows, candidate.rows)) if old != new), 0)
            changed = [(layer, changed_logicals[0], changed_logicals[1]),
                       (layer, changed_logicals[1], changed_logicals[0])]
        else:
            for layer, (old_row, new_row) in enumerate(zip(current.rows, candidate.rows)):
                for physical, (old, new) in enumerate(zip(old_row, new_row)):
                    if old != new:
                        changed.append((layer, old, new))
        fast = None
        if changed:
            fast = self._fast_swap_critical_path(current, candidate, snapshot, changed[0][0], prepared,
                                                 tuple(item[1] for item in changed))
        if fast is None:
            return self.evaluate(current, candidate, snapshot, horizon_steps=horizon_steps,
                                 decision_us=decision_us, collection_us=collection_us)
        before_critical, after_critical = fast
        if baseline is not None:
            before_critical = baseline.before.critical_path_us
        before = PlacementEstimate({}, {}, before_critical, 0.0)
        unique_changes = len({(layer, min(old, new), max(old, new)) for layer, old, new in changed})
        migration_us = unique_changes * self.bytes_per_expert * self.profile.migration_byte_us
        if unique_changes:
            migration_us += self.profile.mapping_update_us
        after = PlacementEstimate({}, {}, after_critical, migration_us, decision_us, collection_us)
        gross = (before_critical - after_critical) * max(1, horizon_steps)
        net = gross - migration_us - decision_us - collection_us
        return CandidateEvaluation(before, after, horizon_steps, gross, net, tuple(changed), collection_us)
