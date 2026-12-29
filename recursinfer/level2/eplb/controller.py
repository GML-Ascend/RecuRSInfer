"""Runtime L2-EPLB controller."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
from typing import Any
from .collector import ExpertLoadCollector, LoadSnapshot
from .config import EplbConfig
from .evaluator import HardwareProfile, LatencyEvaluator
from .experience import ExperienceStore
from .migration import MigrationBackend, MigrationResult
from .optimizer import Candidate, SwapOptimizer
from .placement import Placement

class EplbController:
    """Collect, search, decide and commit at a drained safe point."""
    def __init__(self, config: EplbConfig, *, placement: Placement | None = None, profile: HardwareProfile | None = None,
                 backend: MigrationBackend | None = None, run_dir: str | Path | None = None, workload_key: str = "") -> None:
        self.config = config
        self.placement = placement or Placement.round_robin(config.num_layers, config.num_logical_experts, config.ep_size)
        self.placement.validate(); self.original = self.placement
        self.collector = ExpertLoadCollector(config.num_layers, config.num_logical_experts, config.window_steps)
        self.evaluator = LatencyEvaluator(profile, bytes_per_expert=config.migration_bytes_per_expert)
        self.optimizer = SwapOptimizer(self.evaluator, target_layers=config.target_layers, pairs_per_layer=config.swap_pairs_per_layer,
                                       budget=config.search_budget, horizon_steps=config.horizon_steps)
        self.backend, self.workload_key = backend, workload_key
        self.last_snapshot: LoadSnapshot | None = None; self.last_candidate: Candidate | None = None
        self.experience = ExperienceStore(Path(run_dir) / "decision_log.jsonl") if run_dir else None

    def record(self, *args: Any, **kwargs: Any) -> None:
        if self.config.enabled: self.collector.record(*args, **kwargs)
    def snapshot(self) -> LoadSnapshot:
        self.last_snapshot = self.collector.snapshot(self.config.phase); return self.last_snapshot
    def decide(self, snapshot: LoadSnapshot | None = None) -> Candidate | None:
        snapshot = snapshot or self.snapshot()
        if snapshot.samples < self.config.min_windows or snapshot.last_step - snapshot.first_step + 1 < self.config.min_windows or not snapshot.logical_by_layer:
            return None
        candidate = self.optimizer.best(self.placement, snapshot); self.last_candidate = candidate
        if candidate is None or candidate.evaluation.net_gain_us < self.config.min_net_gain_us or snapshot.imbalance(candidate.layer) <= self.config.imbalance_threshold:
            return None
        if self.experience:
            self.experience.append({"event": "decision", "workload_key": self.workload_key, "current": self.placement.to_snapshot(),
                                    "candidate": candidate.placement.to_snapshot(), "predicted_net_gain_us": candidate.evaluation.net_gain_us})
        return candidate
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
