"""Runtime L2-EPLB controller."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
from typing import Any
from .collector import ExpertLoadCollector, LoadSnapshot
from .calibration import HardwareLatencyTable
from .config import EplbConfig
from .evaluator import HardwareProfile, LatencyEvaluator
from .experience import ExperienceStore
from .migration import MigrationBackend, MigrationResult
from .optimizer import Candidate, SwapOptimizer
from .placement import Placement

class EplbController:
    """Collect, search, decide and commit at a drained safe point."""
    def __init__(self, config: EplbConfig, *, placement: Placement | None = None, profile: HardwareProfile | None = None,
                 backend: MigrationBackend | None = None, run_dir: str | Path | None = None, workload_key: str = "",
                 latency_table: HardwareLatencyTable | None = None) -> None:
        self.config = config
        self.placement = placement or Placement.round_robin(config.num_layers, config.num_logical_experts, config.ep_size)
        self.placement.validate(); self.original = self.placement
        self.collector = ExpertLoadCollector(config.num_layers, config.num_logical_experts, config.window_steps)
        self.evaluator = LatencyEvaluator(
            profile,
            bytes_per_expert=config.migration_bytes_per_expert,
            latency_table=latency_table,
        )
        self.optimizer = SwapOptimizer(self.evaluator, target_layers=config.target_layers, pairs_per_layer=config.swap_pairs_per_layer,
                                       budget=config.search_budget, horizon_steps=config.horizon_steps,
                                       decision_us=config.decision_cost_us, collection_us=config.collection_cost_us)
        self.backend, self.workload_key = backend, workload_key
        self.last_snapshot: LoadSnapshot | None = None; self.last_candidate: Candidate | None = None
        self._snapshot_dirty = True
        self.last_decision_reason = ""
        self.experience = ExperienceStore(Path(run_dir) / "decision_log.jsonl") if run_dir else None

    def record(self, *args: Any, **kwargs: Any) -> None:
        if self.config.enabled:
            self.collector.record(*args, **kwargs)
            self._snapshot_dirty = True
    def snapshot(self) -> LoadSnapshot:
        if self.last_snapshot is None or self._snapshot_dirty:
            self.last_snapshot = self.collector.snapshot(self.config.phase)
            self._snapshot_dirty = False
        return self.last_snapshot
    def decide(self, snapshot: LoadSnapshot | None = None) -> Candidate | None:
        snapshot = snapshot or self.snapshot()
        if snapshot.samples < self.config.min_windows or snapshot.last_step - snapshot.first_step + 1 < self.config.min_windows or not snapshot.logical_by_layer:
            return None
        reused = self._reuse_historical_layout()
        if reused is not None:
            self.last_candidate = reused
            self.last_decision_reason = "historical_layout_reused"
            if self.experience:
                self.experience.append({
                    "event": "decision", "accepted": True, "reason": self.last_decision_reason,
                    "workload_key": self.workload_key,
                    "current": self.placement.to_snapshot(),
                    "candidate": reused.placement.to_snapshot(),
                    "predicted_net_gain_us": reused.evaluation.net_gain_us,
                })
            return reused
        if self._has_negative_history():
            self.last_decision_reason = "historical_candidate_was_negative"
            return None
        candidate = self.optimizer.best(self.placement, snapshot); self.last_candidate = candidate
        current_layer = max(snapshot.logical_by_layer, key=snapshot.imbalance)
        current_imbalance = snapshot.imbalance(current_layer)
        reason = "accepted"
        if candidate is None:
            reason = "no_candidate"
        elif candidate.is_keep_current:
            reason = "keep_current_is_best"
        else:
            historical_gain = self._historical_net_gain(candidate)
            if historical_gain is not None and historical_gain <= 0:
                reason = "historical_candidate_was_negative"
        if reason == "accepted":
            # The remaining gates are evaluated only when history did not
            # reject the candidate.  Keeping them in one branch avoids a
            # second full ExperienceStore read on every decision.
            if current_imbalance <= self.config.imbalance_threshold:
                reason = "current_imbalance_below_threshold"
            elif candidate.evaluation.gross_gain_us <= self.config.prediction_margin_us:
                reason = "predicted_gross_gain_below_margin"
            elif candidate.evaluation.net_gain_us < max(self.config.min_net_gain_us, self.config.prediction_margin_us):
                reason = "predicted_net_gain_not_positive"
            elif candidate.evaluation.before.critical_path_us <= candidate.evaluation.after.critical_path_us:
                reason = "candidate_critical_path_not_faster"
            elif (
                self.config.max_break_even_steps > 0
                and candidate.evaluation.before.critical_path_us > candidate.evaluation.after.critical_path_us
                and candidate.evaluation.after.migration_us
                / (candidate.evaluation.before.critical_path_us - candidate.evaluation.after.critical_path_us)
                > self.config.max_break_even_steps
            ):
                reason = "break_even_exceeds_limit"
        if reason != "accepted":
            self.last_decision_reason = reason
            if self.experience and candidate is not None:
                self.experience.append({"event": "decision", "accepted": False, "reason": reason,
                                        "workload_key": self.workload_key, "current": self.placement.to_snapshot(),
                                        "candidate": candidate.placement.to_snapshot(),
                                        "predicted_gross_gain_us": candidate.evaluation.gross_gain_us,
                                        "predicted_net_gain_us": candidate.evaluation.net_gain_us,
                                        "predicted_before_us": candidate.evaluation.before.critical_path_us,
                                        "predicted_after_us": candidate.evaluation.after.critical_path_us,
                                        "predicted_migration_us": candidate.evaluation.after.migration_us})
            return None
        self.last_decision_reason = reason
        if self.experience:
            self.experience.append({"event": "decision", "accepted": True, "workload_key": self.workload_key, "current": self.placement.to_snapshot(),
                                    "candidate": candidate.placement.to_snapshot(), "predicted_net_gain_us": candidate.evaluation.net_gain_us})
        return candidate

    def _historical_net_gain(self, candidate: Candidate) -> float | None:
        """Return the most recent measured gain for the same workload/layout."""
        if self.experience is None:
            return None
        target = candidate.placement.to_snapshot()
        for record in reversed(self.experience.read()):
            if (
                record.get("event") == "outcome"
                and record.get("workload_key") == self.workload_key
                and record.get("candidate") == target
                and "actual_net_gain_us" in record
            ):
                return float(record["actual_net_gain_us"])
        return None

    def _matching_outcomes(self) -> list[dict[str, Any]]:
        if self.experience is None:
            return []
        current = self.placement.to_snapshot()
        return [record for record in self.experience.read()
                if record.get("event") == "outcome"
                and record.get("workload_key") == self.workload_key
                and record.get("current") == current]

    def _has_negative_history(self) -> bool:
        outcomes = self._matching_outcomes()
        return bool(outcomes) and float(outcomes[-1].get("actual_net_gain_us", 0.0)) <= 0.0

    def _reuse_historical_layout(self) -> Candidate | None:
        outcomes = self._matching_outcomes()
        if not outcomes:
            return None
        record = outcomes[-1]
        if float(record.get("actual_net_gain_us", 0.0)) <= 0.0:
            return None
        try:
            placement = Placement.from_snapshot(record["candidate"])
        except (KeyError, TypeError, ValueError):
            return None
        swaps: list[tuple[int, int]] = []
        for old_row, new_row in zip(self.placement.rows, placement.rows):
            old_values = [old for old, new in zip(old_row, new_row) if old != new]
            new_values = [new for old, new in zip(old_row, new_row) if old != new]
            swaps.extend(zip(old_values, new_values))
        if not swaps:
            return None
        before_us = float(record.get("actual_before_us", 0.0))
        after_us = float(record.get("actual_after_us", 0.0))
        migration_us = float(record.get("actual_migration_us", 0.0))
        horizon = max(1, int(record.get("effective_steps", self.config.horizon_steps)))
        from .evaluator import PlacementEstimate, CandidateEvaluation
        evaluation = CandidateEvaluation(
            PlacementEstimate({}, {}, before_us, 0.0),
            PlacementEstimate({}, {}, after_us, migration_us),
            horizon, horizon * (before_us - after_us), float(record.get("actual_net_gain_us", 0.0)),
        )
        return Candidate(placement, evaluation, 0, tuple(swaps))
    def apply_candidate(self, candidate: Candidate | None = None, *, safe_point: bool = False) -> MigrationResult | None:
        candidate = candidate or self.last_candidate
        if candidate is None: return None
        if not safe_point: raise RuntimeError("EPLB migration is allowed only at a drained safe point")
        if self.backend is None: raise RuntimeError("no migration backend is configured")
        old = self.placement; result = self.backend.apply(old, candidate.placement)
        if result.applied: self.placement = candidate.placement
        if self.experience:
            self.experience.append({"event": "commit", "workload_key": self.workload_key, "old": old.to_snapshot(),
                                    "new": self.placement.to_snapshot(), "predicted_net_gain_us": candidate.evaluation.net_gain_us,
                                    "migration": asdict(result), "kept": result.applied})
        return result

    def record_outcome(
        self,
        candidate: Candidate,
        *,
        actual_before_us: float,
        actual_after_us: float,
        actual_migration_us: float = 0.0,
        actual_decision_us: float = 0.0,
        actual_collection_us: float = 0.0,
        effective_steps: int | None = None,
        kept: bool | None = None,
    ) -> dict[str, float | bool]:
        """Persist measured feedback for the selected or rejected candidate.

        ``decide`` only has a model estimate.  This method is called after a
        paired hardware replay and stores the observed net gain so future
        ``ExperienceStore.best_for`` lookups do not confuse a prediction with
        an executed result.
        """
        steps = max(1, int(effective_steps or candidate.evaluation.horizon_steps))
        actual_net = steps * (float(actual_before_us) - float(actual_after_us))
        actual_net -= float(actual_migration_us) + float(actual_decision_us) + float(actual_collection_us)
        value: dict[str, float | bool] = {
            "actual_before_us": float(actual_before_us),
            "actual_after_us": float(actual_after_us),
            "actual_migration_us": float(actual_migration_us),
            "actual_decision_us": float(actual_decision_us),
            "actual_collection_us": float(actual_collection_us),
            "effective_steps": steps,
            "actual_net_gain_us": actual_net,
            "kept": bool(candidate.is_keep_current if kept is None else kept),
        }
        if self.experience:
            self.experience.append({
                "event": "outcome",
                "workload_key": self.workload_key,
                "current": self.placement.to_snapshot(),
                "candidate": candidate.placement.to_snapshot(),
                "predicted_net_gain_us": candidate.evaluation.net_gain_us,
                **value,
            })
        return value
    def restore(self, *, safe_point: bool = False) -> MigrationResult | None:
        if self.placement == self.original: return None
        if not safe_point or self.backend is None: raise RuntimeError("restore requires a backend and a drained safe point")
        result = self.backend.restore(self.placement, self.original)
        if result.applied: self.placement = self.original
        return result
    def status(self) -> dict[str, Any]:
        snap = self.last_snapshot or self.snapshot()
        return {"enabled": self.config.enabled, "mapping_version": self.placement.version, "window_steps": [snap.first_step, snap.last_step],
                "samples": snap.samples, "layer_imbalance": {str(layer): snap.imbalance(layer) for layer in snap.logical_by_layer},
                "online_backend": bool(self.backend and self.backend.supports_online)}
