#!/usr/bin/env python3
"""Continuous-window phase-4 benchmark using the real EP2 HCCL path.

The benchmark compares a default 64-step window with a previously measured
candidate.  It reports the cold controller decision, the cached-layout
decision, migration cost, and wall-clock net gain separately.
"""
from __future__ import annotations

import json
import hashlib
import os
import time
from pathlib import Path

import torch.distributed as dist

from recursinfer.level2.eplb.adapter import ascend_mapping_callback
from recursinfer.level2.eplb.controller import EplbController
from recursinfer.level2.eplb.evaluator import HardwareProfile
from recursinfer.level2.eplb.migration import CallbackMigrationBackend
from recursinfer.level2.eplb.optimizer import Candidate
from recursinfer.level2.eplb.placement import Placement
from recursinfer.level2.eplb.config import EplbConfig

from recursinfer.level2.eplb.l2_eplb_moe_layer_phase2 import (
    HIDDEN, INTER, RANK, TOKENS, TOPK, WORLD, RealStandaloneState,
    RoutedExpertRunner, init_dist, load_layer, make_route, owner_map,
)


WINDOW = int(os.environ.get("RSI_PHASE4_WINDOW", "64"))
PAIR = tuple(int(value) for value in os.environ.get("RSI_PHASE4_PAIR", "0,130").split(","))
OUT = Path(os.environ.get("RSI_PHASE4_OUT", "runs/l2-eplb/phase4_window.json"))


def gather_metric(metric: dict[str, float]) -> dict[str, float] | None:
    values = [None] * WORLD if RANK == 0 else None
    dist.gather_object(metric, values, dst=0)
    if RANK != 0:
        return None
    return {key: max(float(item[key]) for item in values) for key in metric}


def measure_window(hidden, route, weights, gate_up, down, placement, mapping, warmups: int = 3) -> dict[str, float] | None:
    runner = RoutedExpertRunner(hidden, route, weights, gate_up, down, placement, "grouped")
    for _ in range(warmups):
        runner.run(mapping)
    dist.barrier()
    start = time.perf_counter()
    samples = []
    for _ in range(WINDOW):
        _output, metric, _counts = runner.run(mapping)
        samples.append(metric)
    wall_ms = (time.perf_counter() - start) * 1000.0
    metric = {key: sum(item[key] for item in samples) for key in samples[0]}
    metric["wall_ms"] = wall_ms
    metric["mean_complete_ms"] = metric["complete_ms"] / WINDOW
    metric["window_steps"] = float(WINDOW)
    return gather_metric(metric)


def route_counts(route, placement: Placement) -> list[dict[int, int]]:
    owners = owner_map(placement)
    route_cpu = route.cpu().tolist()
    result = []
    for source_rank in range(WORLD):
        counts = {expert: 0 for expert in range(256)}
        for token in range(source_rank, TOKENS, WORLD):
            for logical in route_cpu[token]:
                counts[int(logical)] += 1
        result.append(counts)
    return result


def controller_for(base, route, baseline, run_dir: Path, workload: str) -> EplbController:
    profile = HardwareProfile(
        expert_token_us=max(1e-6, baseline["compute_ms"] * 1000 / (TOKENS * TOPK)),
        dispatch_token_us=baseline["dispatch_ms"] * 1000 / (TOKENS * TOPK),
        combine_token_us=baseline["combine_ms"] * 1000 / (TOKENS * TOPK),
        migration_byte_us=0.0, measured=True,
    )
    config = EplbConfig(
        num_layers=1, num_logical_experts=256, top_k=TOPK, ep_size=WORLD, dp_size=WORLD,
        window_steps=16, min_windows=1, target_layers=1, swap_pairs_per_layer=1,
        search_budget=int(os.environ.get("RSI_PHASE4_SEARCH_BUDGET", "16")),
        horizon_steps=WINDOW, imbalance_threshold=0.0, prediction_margin_us=0.0,
        decision_cost_us=0.0, max_break_even_steps=WINDOW,
        migration_bytes_per_expert=2 * 128 * 2048 * 2, enabled=True,
    )
    controller = EplbController(config, placement=base, profile=profile,
                                run_dir=run_dir, workload_key=workload)
    counts_by_source = route_counts(route, base)
    for step in range(16):
        for source_rank, counts in enumerate(counts_by_source):
            for target_rank in range(WORLD):
                local = {expert: count for expert, count in counts.items()
                         if owner_map(base)[expert] == target_rank}
                controller.record(0, target_rank, local, local, source_rank=source_rank, step=step,
                                  compute_us=baseline["compute_ms"] * 1000,
                                  dispatch_us=baseline["dispatch_ms"] * 1000,
                                  combine_us=baseline["combine_ms"] * 1000)
    return controller


def main() -> None:
    init_dist()
    gate_up, down = load_layer()
    hidden, route, weights = make_route(0.80, int(os.environ.get("RSI_MOE_SEED_BASE", "20261230")))
    route_signature = hashlib.sha1(route.cpu().numpy().tobytes()).hexdigest()[:16]
    base = Placement.round_robin(1, 256, WORLD)
    base_map = {logical: logical - RANK * 128 for logical in range(RANK * 128, (RANK + 1) * 128)}
    baseline = measure_window(hidden, route, weights, gate_up, down, base, base_map)
    # Only Rank 0 owns the gathered wall-clock metric, so broadcast it to all
    # ranks before constructing the feedback controller.
    holder = [baseline]
    dist.broadcast_object_list(holder, src=0)
    baseline = holder[0]
    candidate = base.swap(0, PAIR[0], PAIR[1])
    state = RealStandaloneState(gate_up, down, dict(base_map), PAIR)
    backend = CallbackMigrationBackend(ascend_mapping_callback(state, None))
    migration = backend.apply(base, candidate)
    candidate_metric = measure_window(hidden, route, weights, gate_up, down, candidate, state.mapping)
    restore = backend.restore(candidate, base)

    run_dir = Path(os.environ.get("RSI_PHASE4_RUN_DIR", str(OUT.parent)))
    if RANK == 0:
        controller = controller_for(base, route, baseline, run_dir, f"phase4-{TOKENS}-0.80-{route_signature}")
        start = time.perf_counter_ns(); cold = controller.decide(); cold_ms = (time.perf_counter_ns() - start) / 1e6
        # Record the independently measured candidate, then measure a fresh
        # controller instance reusing the same positive outcome.
        feedback_candidate = cold
        if feedback_candidate is None or feedback_candidate.placement != candidate:
            evaluation = controller.evaluator.evaluate(
                base, candidate, controller.last_snapshot, horizon_steps=WINDOW,
            )
            feedback_candidate = Candidate(candidate, evaluation, 0, (PAIR,))
        controller.record_outcome(feedback_candidate,
                                  actual_before_us=baseline["mean_complete_ms"] * 1000,
                                  actual_after_us=candidate_metric["mean_complete_ms"] * 1000,
                                  actual_migration_us=migration.elapsed_us,
                                  actual_decision_us=cold_ms * 1000,
                                  effective_steps=WINDOW, kept=True)
        reused_controller = controller_for(base, route, baseline, run_dir, f"phase4-{TOKENS}-0.80-{route_signature}")
        start = time.perf_counter_ns(); reused = reused_controller.decide(); reuse_ms = (time.perf_counter_ns() - start) / 1e6
        result = {
            "tokens": TOKENS, "window_steps": WINDOW, "ratio": 0.80, "pair": PAIR,
            "baseline": baseline, "candidate": candidate_metric,
            "migration_ms": migration.elapsed_us / 1000.0,
            "restore_ms": restore.elapsed_us / 1000.0,
            "cold_decision_ms": cold_ms, "reuse_decision_ms": reuse_ms,
            "cold_reason": controller.last_decision_reason,
            "reuse_reason": reused_controller.last_decision_reason,
            "wall_net_before_decision_ms": baseline["wall_ms"] - candidate_metric["wall_ms"] - migration.elapsed_us / 1000.0,
            "wall_net_ms": baseline["wall_ms"] - candidate_metric["wall_ms"] - migration.elapsed_us / 1000.0 - cold_ms,
            "wall_net_reuse_ms": baseline["wall_ms"] - candidate_metric["wall_ms"] - migration.elapsed_us / 1000.0 - reuse_ms,
            "max_abs_output_delta": None,
        }
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
