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
