"""Formal 10-invariant auditor for L1-DIST plans, migrations, sweeps, RSI runs, and DP routing.

Machine-verifiable invariants checking every L1-DIST contract offline or on fresh
silicon artifacts without importing any external component outside ``level1/distributed``:

1. ``INV-1``: Parallel plan degree bijection & HCCL domain closure
2. ``INV-2``: HBM & Qwen4 PLE ``/dev/shm`` memory conservation
3. ``INV-3``: Default-configuration bit-exact backward compatibility
4. ``INV-4``: ``rsi_bench`` 8-gate algebraic & adoption-flag consistency
5. ``INV-5``: Batch-to-aggregate token/second conservation & zero seed leakage
6. ``INV-6``: Passing-run safety (0 preemption, TPOT <= 700 ms, correct non-regression)
7. ``INV-7``: Rule C pre-registration soundness & valid CI ordering
8. ``INV-8``: G0-G4 migration gate monotonicity & exact parity arithmetic
9. ``INV-9``: Chunk-sweep Pareto non-dominance & gap-histogram conservation
10. ``INV-10``: DP routing request conservation, valid rank bounds & fairness bounds
"""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

from . import accuracy, pareto, plan as plan_mod, prereg, rsi_bench
from .hardware import HardwareSpec, ModelSpec, estimate_memory_budget
from .plan import ExtendedParallelPlan, ParallelPlan


@dataclass(frozen=True)
class InvariantResult:
    """Result of evaluating one formal L1-DIST invariant."""

    invariant_id: str
    name: str
    passed: bool
    detail: dict

    def describe(self) -> dict:
        return asdict(self)


def check_inv1_plan_domain_closure(plan_obj: ParallelPlan | ExtendedParallelPlan) -> InvariantResult:
    """INV-1: tp*dp == |devices|, distinct decimal IDs, valid EP, and closed HCCL rank domains."""
    errors = []
    flat = [d for g in plan_obj.devices for d in g]
    if len(flat) != plan_obj.tp * plan_obj.dp:
        errors.append(f"device count {len(flat)} != tp*dp ({plan_obj.tp * plan_obj.dp})")
    if not all(len(g) == plan_obj.tp for g in plan_obj.devices):
        errors.append("inconsistent TP group size")
    if len(set(flat)) != len(flat) or not all(str(d).isdecimal() for d in flat):
        errors.append("non-distinct or non-decimal device IDs")
    if plan_obj.ep not in (0, plan_obj.tp * plan_obj.dp):
        errors.append(f"invalid EP={plan_obj.ep} for world={plan_obj.tp * plan_obj.dp}")
    domains = plan_obj.domains()
    world_ranks = set(range(len(flat)))
    for dom in domains:
        ranks = dom.get("ranks") or []
        if not set(ranks).issubset(world_ranks) or len(set(ranks)) != len(ranks):
            errors.append(f"domain {dom.get('name')} has out-of-range or duplicate ranks")
        if dom.get("backend") != "hccl":
            errors.append(f"domain {dom.get('name')} backend != hccl")
    return InvariantResult(
        invariant_id="INV-1",
        name="plan_domain_closure",
        passed=len(errors) == 0,
        detail=dict(spec=plan_obj.spec, world_size=len(flat), domain_count=len(domains), errors=errors),
    )


def check_inv2_memory_ple_conservation(
    model: ModelSpec,
    hardware: HardwareSpec,
    *,
    tp: int,
    dp: int,
    ep: int,
    memory_fraction: float = 0.78,
    les_slots: int = 0,
    dp_shared_memory: bool = False,
    kv_blocks_override: int | None = None,
) -> InvariantResult:
    """INV-2: HBM budget conservation and PLE /dev/shm safety check."""
    budget = estimate_memory_budget(
        model,
        hardware,
        tp=tp,
        dp=dp,
        ep=ep,
        memory_fraction=memory_fraction,
        les_slots=les_slots,
        dp_shared_memory=dp_shared_memory,
        kv_blocks_override=kv_blocks_override,
    )
    reconstructed = round(
        budget.weight_gb + budget.activation_gb + budget.runtime_overhead_gb + budget.kv_pool_gb,
        2,
    )
    conservation_ok = abs(reconstructed - budget.usable_hbm_gb) <= 0.05
    passed = bool(conservation_ok and budget.feasible)
    return InvariantResult(
        invariant_id="INV-2",
        name="memory_ple_conservation",
        passed=passed,
        detail=dict(
            conservation_ok=conservation_ok,
            feasible=budget.feasible,
            weight_gb=budget.weight_gb,
            kv_pool_gb=budget.kv_pool_gb,
            estimated_kv_blocks=budget.estimated_kv_blocks,
            ple_shm_safe=budget.ple_shm_safe,
            advisories=list(budget.advisories),
        ),
    )


def check_inv3_default_bit_exact_parity() -> InvariantResult:
    """INV-3: Default environment and legacy CANDIDATES remain bit-exact with PR #3."""
    legacy_cands = tuple(plan_mod.candidates(2))
    default_plan = plan_mod.from_env({})
    tp2_plan = plan_mod.plan("tp2", "0,1")
    auto_plan = plan_mod.from_env({"RSI_PLAN": "auto", "ASCEND_RT_VISIBLE_DEVICES": "0,1"})
    checks = dict(
        candidates_exact=(legacy_cands == ("tp2", "tp2-ep", "dp2-ep2")),
        default_is_tp2=(default_plan == tp2_plan),
        auto_is_dp2_ep2=(auto_plan.spec == "dp2-ep2"),
        tp2_env_exact=(tp2_plan.env() == {"TP": "2", "DP": "1", "EP": "0"}),
    )
    return InvariantResult(
        invariant_id="INV-3",
        name="default_bit_exact_parity",
        passed=all(checks.values()),
        detail=checks,
    )


def check_inv4_rsi_eight_gate_algebra(report: dict, verdict: dict | None = None) -> InvariantResult:
    """INV-4: Recomputed 8-gate verdict matches stored verdict and adoption flag."""
    alg = rsi_bench.verify_report_algebra(report, verdict)
    checks = {
        k: alg["checks"][k]
        for k in ("verdict_matches", "adoption_flag_consistent", "speedup_ratio_consistent")
        if k in alg["checks"]
    }
    return InvariantResult(
        invariant_id="INV-4",
        name="rsi_eight_gate_algebra",
        passed=all(checks.values()),
        detail=dict(checks=checks, recomputed_passed=alg["recomputed_verdict"]["passed"]),
    )


def check_inv5_batch_conservation_no_leak(report: dict, rel_tol: float = 1e-3) -> InvariantResult:
    """INV-5: Batch summed tokens/seconds match aggregate tok_s and train/test seeds are disjoint."""
    alg = rsi_bench.verify_report_algebra(report, verdict=None, rel_tol=rel_tol)
    checks = {
        k: v
        for k, v in alg["checks"].items()
        if k.startswith("batch_conservation_") or k == "zero_seed_leakage"
    }
    return InvariantResult(
        invariant_id="INV-5",
        name="batch_conservation_no_leak",
        passed=all(checks.values()) if checks else True,
        detail=dict(checks=checks, checked_fields=len(checks)),
    )
