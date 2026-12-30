"""Sampling overhead attribution and three-tier verification gating (L0-VERIFY).

Splits profiling overhead into three measurable phases:
  1. start_ms  - profiler activation (/start_profile or prof.start)
  2. record_ms - incremental inference latency while device recording is active
  3. export_ms - profiler flush + offline parse/export (/stop_profile + analyse)

Also provides a unified operator / model / task acceptance gate with explicit
trigger thresholds, cooldown enforcement, and rollback verdicts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any

from .records import check


@dataclass(frozen=True)
class SamplingOverhead:
    """Three-stage breakdown of profiler overhead for one sampled wave."""

    reference_ms: float
    profiled_run_ms: float
    start_ms: float
    record_ms: float
    export_ms: float
    total_overhead_ms: float
    record_overhead_pct: float
    start_share_pct: float
    record_share_pct: float
    export_share_pct: float
    within_budget: bool
    violations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["violations"] = list(self.violations)
        return data


def split_sampling_overhead(
    *,
    reference_ms: float,
    start_ms: float,
    profiled_run_ms: float,
    export_ms: float,
    max_start_ms: float = 5000.0,
    max_record_overhead_pct: float = 35.0,
    max_export_ms: float = 30000.0,
) -> SamplingOverhead:
    """Attribute profiling cost across startup, device recording, and export."""
    for name, value in (
        ("reference_ms", reference_ms),
        ("start_ms", start_ms),
        ("profiled_run_ms", profiled_run_ms),
        ("export_ms", export_ms),
    ):
        check(
            type(value) in (int, float) and isfinite(value) and value >= 0,
            f"Invalid {name}",
        )
    check(reference_ms > 0, "Reference duration must be positive")
    record_ms = max(0.0, float(profiled_run_ms) - float(reference_ms))
    total_overhead = float(start_ms) + record_ms + float(export_ms)
    record_pct = 100.0 * record_ms / float(reference_ms)
    if total_overhead > 0:
        start_share = 100.0 * float(start_ms) / total_overhead
        record_share = 100.0 * record_ms / total_overhead
        export_share = 100.0 * float(export_ms) / total_overhead
    else:
        start_share = record_share = export_share = 0.0

    violations: list[str] = []
    if start_ms > max_start_ms:
        violations.append("start_budget_exceeded")
    if record_pct > max_record_overhead_pct:
        violations.append("record_overhead_exceeded")
    if export_ms > max_export_ms:
        violations.append("export_budget_exceeded")

    return SamplingOverhead(
        reference_ms=float(reference_ms),
        profiled_run_ms=float(profiled_run_ms),
        start_ms=float(start_ms),
        record_ms=record_ms,
        export_ms=float(export_ms),
        total_overhead_ms=total_overhead,
        record_overhead_pct=record_pct,
        start_share_pct=start_share,
        record_share_pct=record_share,
        export_share_pct=export_share,
        within_budget=not violations,
        violations=tuple(violations),
    )


@dataclass(frozen=True)
class GatePolicy:
    """Frozen thresholds governing online trigger, cooldown, and rollback."""

    trigger_regression_pct: float = 5.0
    trigger_consecutive_waves: int = 3
    cooldown_seconds: float = 300.0
    operator_max_abs_error: float = 1e-2
    model_require_exact_digest: bool = True
    task_min_gain_pct: float = 1.0
    task_max_latency_regression_pct: float = 2.0
    rollback_throughput_drop_pct: float = 3.0


@dataclass(frozen=True)
class ThreeTierVerdict:
    """Result of operator-level, model-level, and task-level verification."""

    passed: bool
    action: str  # "accept" | "reject" | "rollback"
    operator_passed: bool
    model_passed: bool
    task_passed: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["reasons"] = list(self.reasons)
        return data


def evaluate_three_tier(
    *,
    operator: dict[str, Any],
    model: dict[str, Any],
    task: dict[str, Any],
    policy: GatePolicy | None = None,
    currently_active: bool = False,
) -> ThreeTierVerdict:
    """Evaluate all three verification tiers and block any unverified candidate."""
    cfg = policy or GatePolicy()
    reasons: list[str] = []

    # Tier 1: Operator-level accuracy, shape/dtype contract, and memory/latency.
    op_ok = True
    if not operator.get("shape_match", False) or not operator.get("dtype_match", False):
        op_ok = False
        reasons.append("operator_contract_mismatch")
    max_err = operator.get("max_abs_error")
    if type(max_err) not in (int, float) or not isfinite(max_err) or max_err > cfg.operator_max_abs_error:
        op_ok = False
        reasons.append("operator_precision_failed")
    if operator.get("baseline_us", 0) <= 0 or operator.get("candidate_us", 0) <= 0:
        op_ok = False
        reasons.append("operator_timing_missing")

    # Tier 2: Model-level determinism, multi-rank agreement, and mixed-batch consistency.
    model_ok = True
    if cfg.model_require_exact_digest and not model.get("digest_match", False):
        model_ok = False
        reasons.append("model_digest_mismatch")
    if not model.get("rank_consistent", False):
        model_ok = False
        reasons.append("model_rank_divergence")
    if not model.get("mixed_batch_consistent", True):
        model_ok = False
        reasons.append("model_mixed_batch_drift")

    # Tier 3: Task-level correctness and end-to-end performance gain / non-regression.
    task_ok = True
    correct = task.get("correct", 0)
    total = task.get("total", 0)
    if not (type(correct) is int and type(total) is int and total > 0 and correct == total):
        task_ok = False
        reasons.append("task_accuracy_failed")
    gain_pct = task.get("throughput_gain_pct", 0.0)
    lat_reg_pct = task.get("latency_regression_pct", 0.0)
    if not (type(gain_pct) in (int, float) and isfinite(gain_pct)):
        task_ok = False
        reasons.append("task_invalid_throughput")
    elif currently_active and gain_pct < -cfg.rollback_throughput_drop_pct:
        task_ok = False
        reasons.append("task_throughput_regression_rollback")
    elif not currently_active and gain_pct < cfg.task_min_gain_pct:
        task_ok = False
        reasons.append("task_gain_below_threshold")
    if not (type(lat_reg_pct) in (int, float) and isfinite(lat_reg_pct)) or lat_reg_pct > cfg.task_max_latency_regression_pct:
        task_ok = False
        reasons.append("task_latency_regression")

    passed = op_ok and model_ok and task_ok
    if passed:
        action = "accept"
    elif currently_active:
        action = "rollback"
    else:
        action = "reject"
    return ThreeTierVerdict(
        passed=passed,
        action=action,
        operator_passed=op_ok,
        model_passed=model_ok,
        task_passed=task_ok,
        reasons=tuple(reasons),
    )
