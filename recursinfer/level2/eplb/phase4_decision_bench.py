"""CPU-side phase-4 decision-cost benchmark.

It uses the same collector, optimizer, evaluator and controller objects as the
runtime path, but keeps NPU work out of the measurement so each component's
cost is visible.  The output is a diagnostic artifact, not a model benchmark.
"""
from __future__ import annotations

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

from .collector import ExpertLoadCollector
from .config import EplbConfig
from .controller import EplbController
from .evaluator import HardwareProfile
from .placement import Placement


def percentile(values: list[float], fraction: float) -> float:
    return sorted(values)[max(0, min(len(values) - 1, int(len(values) * fraction)))]


def build_controller(tokens: int, budget: int, run_dir: str | Path | None, workload: str) -> tuple[EplbController, object]:
    config = EplbConfig(
        num_layers=1, num_logical_experts=256, top_k=8, ep_size=2, dp_size=2,
        window_steps=16, min_windows=1, target_layers=1, swap_pairs_per_layer=1,
        search_budget=budget, horizon_steps=64, imbalance_threshold=0.0,
        prediction_margin_us=0.0, decision_cost_us=0.0, enabled=True,
    )
    controller = EplbController(
        config, placement=Placement.round_robin(1, 256, 2),
        profile=HardwareProfile(expert_token_us=1.0), run_dir=run_dir,
        workload_key=workload,
    )
    for step in range(16):
        for rank in range(2):
            counts = {expert: (10 if rank == 0 and expert < 8 else 1)
                      for expert in range(rank * 128, (rank + 1) * 128)}
            controller.record(0, rank, counts, counts, source_rank=rank, step=step,
                              compute_us=100.0, dispatch_us=1.0, combine_us=1.0)
    return controller, controller.snapshot()


def measure(controller: EplbController, snapshot: object, repeats: int) -> dict[str, dict[str, float]]:
    stages: dict[str, list[float]] = {name: [] for name in
                                      ("snapshot", "pair_generation", "incremental_prepare", "search", "decide")}
    for _ in range(repeats):
        start = time.perf_counter_ns()
        snap = controller.snapshot()
        stages["snapshot"].append((time.perf_counter_ns() - start) / 1e6)
        start = time.perf_counter_ns()
        controller.optimizer._pairs(0, controller.placement, snap)
        stages["pair_generation"].append((time.perf_counter_ns() - start) / 1e6)
        start = time.perf_counter_ns()
        controller.optimizer.evaluator.prepare_incremental(controller.placement, snap)
        stages["incremental_prepare"].append((time.perf_counter_ns() - start) / 1e6)
        start = time.perf_counter_ns()
        controller.optimizer.search(controller.placement, snap)
        stages["search"].append((time.perf_counter_ns() - start) / 1e6)
        start = time.perf_counter_ns()
        controller.decide(snap)
        stages["decide"].append((time.perf_counter_ns() - start) / 1e6)
    return {name: {"mean_ms": statistics.mean(values), "p50_ms": statistics.median(values),
                   "p95_ms": percentile(values, 0.95), "max_ms": max(values)}
            for name, values in stages.items()}


def measure_history_reuse(repeats: int) -> dict[str, float]:
    with tempfile.TemporaryDirectory() as directory:
        first, snapshot = build_controller(256, 16, directory, "phase4-reuse")
        candidate = first.decide(snapshot)
        first.record_outcome(candidate, actual_before_us=1000.0, actual_after_us=850.0,
                             actual_migration_us=1000.0, actual_decision_us=0.0,
                             effective_steps=64, kept=True)
        controller, snap = build_controller(256, 16, directory, "phase4-reuse")
        values = []
        for _ in range(repeats):
            start = time.perf_counter_ns()
            controller.decide(snap)
            values.append((time.perf_counter_ns() - start) / 1e6)
        return {"mean_ms": statistics.mean(values), "p50_ms": statistics.median(values),
                "p95_ms": percentile(values, 0.95), "max_ms": max(values)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("runs/l2-eplb/phase4_decision_profile.json"))
    args = parser.parse_args()
    controller, snapshot = build_controller(256, args.budget, None, "phase4-cold")
    result = {
        "budget": args.budget,
        "repeats": args.repeats,
        "stages": measure(controller, snapshot, args.repeats),
        "history_reuse": measure_history_reuse(args.repeats),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
