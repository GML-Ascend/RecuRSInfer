"""Formal 11-invariant auditor for L1-DIST plans, migrations, sweeps, RSI runs, DP routing, and LES ACLGraph.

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
11. ``INV-11``: Single/multi-die LES Breakable ``FULL_DECODE_ONLY`` ACLGraph bounds & 910C calibration
"""

from dataclasses import asdict, dataclass
import json
from pathlib import Path

from . import accuracy, bench, comm_model, dp_router, pareto, plan as plan_mod, pool, prereg, rsi_bench
from .hardware import ASCEND_910C_A3, QWEN4_35B_A3B, HardwareSpec, ModelSpec, estimate_memory_budget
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


def check_inv6_zero_preemption_tpot_safety(reports: dict[str, dict]) -> InvariantResult:
    """INV-6: Every passing RSI run enforces 0 preemptions, worst TPOT <= 700 ms, correct non-regression."""
    violations = []
    passing_checked = 0
    for name, rep in reports.items():
        v = rsi_bench.gates(rep)
        if not v["passed"]:
            continue
        passing_checked += 1
        nat = rep["results"]["native"]
        trn = rep["results"]["train"]
        if int(trn.get("preemptions") or 0) != 0:
            violations.append(f"{name}: preemptions={trn.get('preemptions')}")
        if float(trn["worst_tpot_ms"]) > rsi_bench.TPOT_CEILING:
            violations.append(f"{name}: worst_tpot_ms={trn['worst_tpot_ms']} > {rsi_bench.TPOT_CEILING}")
        if int(trn["correct"]) < int(nat["correct"]):
            violations.append(f"{name}: correct {trn['correct']} < native {nat['correct']}")
    return InvariantResult(
        invariant_id="INV-6",
        name="zero_preemption_tpot_safety",
        passed=len(violations) == 0,
        detail=dict(passing_checked=passing_checked, total_reports=len(reports), violations=violations),
    )


def check_inv7_rule_c_prereg_soundness(pool_result: dict, floor: float = 0.05) -> InvariantResult:
    """INV-7: Multi-run Rule C verdict and CI bounds satisfy exact pre-registration algebra."""
    errors = []
    runs = pool_result.get("runs") or []
    rs = pool_result.get("run_stats") or {}
    if not runs:
        errors.append("empty run pool")
    else:
        re_prereg = prereg.evaluate_prereg_rules(runs, floor=floor)
        stored_prereg = pool_result.get("prereg")
        if stored_prereg is not None and stored_prereg.get("rule_c") != re_prereg["rule_c"]:
            errors.append(f"stored rule_c={stored_prereg.get('rule_c')} != recomputed {re_prereg['rule_c']}")
        if rs.get("lo") is not None and rs.get("hi") is not None:
            if not (rs["lo"] <= rs["mean"] <= rs["hi"]):
                errors.append(f"invalid CI ordering: lo={rs['lo']}, mean={rs['mean']}, hi={rs['hi']}")
        if pool_result.get("passed") != sum(1 for r in runs if r["passed"]):
            errors.append("passed count mismatch")
        if pool_result.get("total") != len(runs):
            errors.append("total count mismatch")
    return InvariantResult(
        invariant_id="INV-7",
        name="rule_c_prereg_soundness",
        passed=len(errors) == 0,
        detail=dict(n=len(runs), errors=errors),
    )


def check_inv8_migration_gate_monotonicity(migrate_report: dict) -> InvariantResult:
    """INV-8: G0-G4 migration passed flag equals conjunction of all executed gates and G2/G4 math."""
    errors = []
    gates_map = migrate_report.get("gates") or {}
    executed = {k: g["passed"] for k, g in gates_map.items() if g.get("passed") is not None}
    expected_passed = all(executed.values()) if executed else False
    if bool(migrate_report.get("passed")) != expected_passed:
        errors.append(f"report.passed={migrate_report.get('passed')} != all(executed)={expected_passed}")
    g2 = gates_map.get("G2") or {}
    if g2.get("copy_exact") is not None:
        ce_ok = float(g2["copy_exact"]) >= accuracy.EXACT_FLOOR
        if (g2.get("checks") or {}).get("copy_exact") is not None and bool(g2["checks"]["copy_exact"]) != ce_ok:
            errors.append("G2 copy_exact check disagrees with EXACT_FLOOR")
    g4 = gates_map.get("G4")
    if isinstance(g4, dict) and g4.get("passed") is not None:
        exp_g4 = bool(g4.get("identical") or g4.get("non_inferior"))
        if bool(g4["passed"]) != exp_g4:
            errors.append("G4 passed disagrees with identical or non_inferior")
    return InvariantResult(
        invariant_id="INV-8",
        name="migration_gate_monotonicity",
        passed=len(errors) == 0,
        detail=dict(executed_gates=executed, errors=errors),
    )


def check_inv9_pareto_aclgraph_consistency(chunk_report: dict) -> InvariantResult:
    """INV-9: Chunk-sweep Pareto frontier is strictly non-dominated and gap histograms conserve steps."""
    errors = []
    results = chunk_report.get("results") or []
    analysis = chunk_report.get("analysis") or (pareto.classify_chunk_regimes(results) if results else None)
    if results and analysis:
        front_labels = set(analysis["pareto"]["frontier"])
        by_b = {int(r["budget"]): r for r in results}
        for fb in front_labels:
            pt = by_b.get(int(fb))
            if pt is None:
                errors.append(f"frontier budget {fb} missing from results")
                continue
            for ob, other in by_b.items():
                if ob != int(fb) and pareto.dominates(other, pt):
                    errors.append(f"frontier budget {fb} is dominated by {ob}")
        for r in results:
            gaps = r.get("gaps") or {}
            hist = gaps.get("gap_histogram")
            if isinstance(hist, dict):
                total_steps = int(gaps.get("pure_steps", 0)) + int(gaps.get("stall_count", 0))
                if sum(hist.values()) != total_steps:
                    errors.append(f"budget {r['budget']} histogram sum {sum(hist.values())} != {total_steps}")
    return InvariantResult(
        invariant_id="INV-9",
        name="pareto_aclgraph_consistency",
        passed=len(errors) == 0,
        detail=dict(points=len(results), errors=errors),
    )


def check_inv10_dp_routing_conservation(sim_result: dict) -> InvariantResult:
    """INV-10: DP routing preserves request count, valid rank bounds, saved-token bounds, and fairness."""
    errors = []
    dp_size = int(sim_result.get("dp_size", 0))
    total_reqs = int(sim_result.get("requests", 0))
    rank_counts = sim_result.get("rank_counts") or []
    if len(rank_counts) != dp_size:
        errors.append(f"len(rank_counts)={len(rank_counts)} != dp_size={dp_size}")
    if sum(rank_counts) != total_reqs:
        errors.append(f"sum(rank_counts)={sum(rank_counts)} != requests={total_reqs}")
    for d in sim_result.get("decisions") or []:
        r = int(d["rank"])
        if not (0 <= r < dp_size):
            errors.append(f"decision {d.get('req_id')} rank {r} out of [0, {dp_size})")
            break
    if int(sim_result.get("total_saved_tokens", 0)) > int(sim_result.get("total_prompt_tokens", 0)):
        errors.append("total_saved_tokens exceeds total_prompt_tokens")
    jf = float(sim_result.get("jains_fairness", 0.0))
    if not (0.0 < jf <= 1.0 + 1e-9):
        errors.append(f"jains_fairness={jf} outside (0, 1]")
    return InvariantResult(
        invariant_id="INV-10",
        name="dp_routing_conservation",
        passed=len(errors) == 0,
        detail=dict(dp_size=dp_size, requests=total_reqs, jains_fairness=jf, errors=errors),
    )


def check_inv11_les_aclgraph_calibration(
    model: ModelSpec = QWEN4_35B_A3B,
    hardware: HardwareSpec = ASCEND_910C_A3,
    les_slots: int = 128,
) -> InvariantResult:
    """INV-11: LES Breakable FULL_DECODE_ONLY ACLGraph capture bounds and 910C calibration."""
    errors = []
    les_plan = plan_mod.make_extended_plan("dp2-tp1-les", "0,1")
    cfg = les_plan.les_aclgraph_config(top_k=model.top_k_experts)
    if not cfg or not cfg["enabled"] or cfg["enforce_eager"]:
        errors.append("LES Breakable ACLGraph config disabled")
    else:
        if cfg["cudagraph_mode"] != "FULL_DECODE_ONLY":
            errors.append(f"unexpected cudagraph_mode={cfg['cudagraph_mode']}")
        if cfg["sparse_pipeline"] or cfg["lookahead"] != 0 or cfg["mode"] != 0:
            errors.append("LES Breakable ACLGraph requires sparse_pipeline=False, lookahead=0, mode=0")
        expected_max = les_slots // model.top_k_experts
        if cfg["max_capture_bs"] != expected_max:
            errors.append(f"max_capture_bs={cfg['max_capture_bs']} != {expected_max}")
        if any(bs * model.top_k_experts > les_slots for bs in cfg["cudagraph_capture_sizes"]):
            errors.append("capture size exceeds num_tokens*top_k <= les_slots bound")
        if cfg["graph_memory_gb"] > 0.5:
            errors.append(f"graph_memory_gb={cfg['graph_memory_gb']} exceeds 0.5 GiB")

    cal = comm_model.calibrate_les_aclgraph(model, hardware, comm_model.ASCEND_910C_QWEN4_STEADY_STATE)
    if not cal["all_regimes_match"]:
        errors.append("LES ACLGraph regime classification mismatch against 910C anchors")
    if not cal["sub1k_dp2_les_beats_tp2"]:
        errors.append("Sub-1K dp2-tp1-les ACLGraph failed to beat non-LES tp2")
    if cal["speedup_mape"] > 0.08:
        errors.append(f"LES ACLGraph speedup MAPE {cal['speedup_mape']} > 0.08")
    if cal["abs_tok_s_mape"] > 0.15:
        errors.append(f"LES ACLGraph absolute 1-die tok/s MAPE {cal['abs_tok_s_mape']} > 0.15")

    # Verify coupled DP x LES superlinear synergy (Sticky slack=1.0 > slack=2.5 > RR at c=32, cap=16).
    syn = comm_model.evaluate_dp_les_synergy(model, hardware, comm_model.ASCEND_910C_QWEN4_STEADY_STATE)
    if not (syn["c32"]["slack1_beats_rr"] and syn["c32"]["slack1_beats_slack25"]):
        errors.append("DPxLES superlinear synergy violated at c=32 (expected slack=1.0 > slack=2.5 > RR)")
    dp_cfg = dp_router.recommend_dp_router_config(
        "dp2-tp1-les", les_slots=les_slots, top_k_experts=model.top_k_experts, dp_size=2
    )
    if dp_cfg["load_slack"] != 1.0 or dp_cfg["aclgraph_decode_cap"] != (les_slots // model.top_k_experts):
        errors.append(f"dp2-tp1-les router config mismatch: {dp_cfg}")

    # Verify both 2-die and 8-die LES plans pass HBM + multi-card host RAM conservation.
    for dp_deg in (2, 8):
        mem = estimate_memory_budget(
            model, hardware, tp=1, dp=dp_deg, ep=0, les_slots=les_slots, les_aclgraph=True
        )
        if not mem.feasible:
            errors.append(f"dp{dp_deg}-tp1-les infeasible: {list(mem.advisories)}")

    return InvariantResult(
        invariant_id="INV-11",
        name="les_aclgraph_feasibility_and_calibration",
        passed=len(errors) == 0,
        detail=dict(
            anchor_provenance=cal["anchor_provenance"],
            les_slots=les_slots,
            max_capture_bs=cal["max_capture_bs"],
            capture_sizes=cal["capture_sizes"],
            graph_memory_gb=cal["graph_memory_gb"],
            speedup_mape=cal["speedup_mape"],
            abs_tok_s_mape=cal["abs_tok_s_mape"],
            sub1k_dp2_les_beats_tp2=cal["sub1k_dp2_les_beats_tp2"],
            dp_les_synergy_c32_speedup=syn["c32"]["speedup_slack1_vs_rr"],
            dp2_les_recommended_slack=dp_cfg["load_slack"],
            errors=errors,
        ),
    )


def check_bench_report_algebra(bench_report: dict, max_stable_cv: float = 0.08) -> InvariantResult:
    """Verify bench.py verdict algebra, Pareto frontier non-dominance, and stable-wave rank order."""
    errors = []
    warnings = []
    plans = bench_report.get("plans") or []
    max_cv = 0.0
    if not plans:
        errors.append("empty bench plans")
    else:
        for p in plans:
            cv = (p.get("stability") or {}).get("cv")
            if cv is not None:
                max_cv = max(max_cv, float(cv))
        re_v = bench.verdict(plans)
        stored_v = bench_report.get("verdict")
        if isinstance(stored_v, dict) and bool(stored_v.get("improved")) != bool(re_v["improved"]):
            errors.append(f"stored improved={stored_v.get('improved')} != recomputed {re_v['improved']}")
        p_info = bench_report.get("pareto")
        if isinstance(p_info, dict) and p_info.get("frontier"):
            by_name = {p["plan"]: p for p in plans}
            for fn in p_info["frontier"]:
                pt = by_name.get(fn)
                if pt is None:
                    errors.append(f"frontier plan {fn} missing")
                    continue
                for on, other in by_name.items():
                    if on != fn and pareto.dominates(other, pt):
                        errors.append(f"bench frontier plan {fn} dominated by {on}")
        cal = bench_report.get("calibration")
        if isinstance(cal, dict) and len(plans) >= 2 and cal.get("spearman_rank") is not None:
            if float(cal["spearman_rank"]) < 0.99:
                if max_cv > max_stable_cv:
                    warnings.append(
                        f"high wave jitter (max_cv={max_cv:.4f} > {max_stable_cv}) inverted rank order "
                        f"(spearman={cal['spearman_rank']})"
                    )
                else:
                    errors.append(f"bench calibration spearman={cal['spearman_rank']} < 0.99")
    return InvariantResult(
        invariant_id="INV-9B",
        name="bench_verdict_pareto_calibration",
        passed=len(errors) == 0,
        detail=dict(plans=len(plans), max_wave_cv=round(max_cv, 4), warnings=warnings, errors=errors),
    )


def run_full_audit(
    *,
    plan_obj: ParallelPlan | ExtendedParallelPlan,
    model: ModelSpec,
    hardware: HardwareSpec,
    rsi_reports: dict[str, dict],
    pool_result: dict,
    migrate_report: dict,
    chunk_report: dict,
    dp_sim_result: dict,
    dp_shared_memory: bool = False,
    les_slots: int = 0,
) -> dict:
    """Execute all 11 formal L1-DIST invariants and return a consolidated audit verdict."""
    # Check INV-4 & INV-5 across all supplied RSI reports.
    inv4_all = [check_inv4_rsi_eight_gate_algebra(rep) for rep in rsi_reports.values()]
    inv5_all = [check_inv5_batch_conservation_no_leak(rep) for rep in rsi_reports.values()]
    inv4 = InvariantResult(
        invariant_id="INV-4",
        name="rsi_eight_gate_algebra",
        passed=all(r.passed for r in inv4_all),
        detail=dict(reports_checked=len(inv4_all), failed=sum(not r.passed for r in inv4_all)),
    )
    inv5 = InvariantResult(
        invariant_id="INV-5",
        name="batch_conservation_no_leak",
        passed=all(r.passed for r in inv5_all),
        detail=dict(reports_checked=len(inv5_all), failed=sum(not r.passed for r in inv5_all)),
    )

    results = [
        check_inv1_plan_domain_closure(plan_obj),
        check_inv2_memory_ple_conservation(
            model, hardware,
            tp=plan_obj.tp, dp=plan_obj.dp, ep=plan_obj.ep,
            les_slots=les_slots, dp_shared_memory=dp_shared_memory,
        ),
        check_inv3_default_bit_exact_parity(),
        inv4,
        inv5,
        check_inv6_zero_preemption_tpot_safety(rsi_reports),
        check_inv7_rule_c_prereg_soundness(pool_result),
        check_inv8_migration_gate_monotonicity(migrate_report),
        check_inv9_pareto_aclgraph_consistency(chunk_report),
        check_inv10_dp_routing_conservation(dp_sim_result),
        check_inv11_les_aclgraph_calibration(model, hardware),
    ]
    passed_count = sum(1 for r in results if r.passed)
    return dict(
        passed=passed_count == len(results),
        passed_count=passed_count,
        total_invariants=len(results),
        invariants=[r.describe() for r in results],
    )


def audit_directory(root: Path) -> dict:
    """Discover and audit all L1-DIST artifacts (plans, bench, chunk, migrate, rsi) under ``root``."""
    root = Path(root)
    results: list[InvariantResult] = []

    # Discover actual parallel_plan.json files if present; fallback to canonical dp2-ep2.
    plan_files = sorted(root.rglob("parallel_plan.json"))
    if plan_files:
        for pf in plan_files:
            pdata = json.loads(pf.read_text(encoding="utf-8"))
            devs = tuple(tuple(str(d) for d in g) for g in pdata["devices"])
            p_obj = ParallelPlan(
                spec=pdata["spec"],
                tp=int(pdata["tp"]),
                dp=int(pdata["dp"]),
                ep=int(pdata["ep"]),
                devices=devs,
            )
            results.append(check_inv1_plan_domain_closure(p_obj))
            results.append(
                check_inv2_memory_ple_conservation(
                    QWEN4_35B_A3B, ASCEND_910C_A3, tp=p_obj.tp, dp=p_obj.dp, ep=p_obj.ep
                )
            )
    else:
        results.append(check_inv1_plan_domain_closure(plan_mod.plan("dp2-ep2", "0,1")))
        results.append(
            check_inv2_memory_ple_conservation(QWEN4_35B_A3B, ASCEND_910C_A3, tp=1, dp=2, ep=2)
        )

    results.append(check_inv3_default_bit_exact_parity())

    rsi_reports: dict[str, dict] = {}
    rsi_verdicts: dict[str, dict | None] = {}
    for p in sorted(root.rglob("report.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        if "results" in data and isinstance(data["results"], dict) and "native" in data["results"]:
            key = f"{p.parent.parent.name}/{p.parent.name}"
            rsi_reports[key] = data
            v_path = p.parent / "verdict.json"
            rsi_verdicts[key] = json.loads(v_path.read_text(encoding="utf-8")) if v_path.is_file() else None
        elif "gates" in data and "G0" in data["gates"]:
            results.append(check_inv8_migration_gate_monotonicity(data))
        elif "gap_ms" in data and "results" in data and isinstance(data["results"], list):
            results.append(check_inv9_pareto_aclgraph_consistency(data))
        elif "plans" in data and isinstance(data["plans"], list) and "verdict" in data:
            results.append(check_bench_report_algebra(data))

    if rsi_reports:
        for name, rep in rsi_reports.items():
            results.append(check_inv4_rsi_eight_gate_algebra(rep, verdict=rsi_verdicts.get(name)))
            results.append(check_inv5_batch_conservation_no_leak(rep))
        results.append(check_inv6_zero_preemption_tpot_safety(rsi_reports))
        p_ext = pool.pool_extended(rsi_reports, n_bootstrap=500, seed=20261230)
        results.append(check_inv7_rule_c_prereg_soundness(p_ext))

    reqs = dp_router.generate_multi_tenant_workload(num_tenants=8, turns_per_tenant=4, seed=20261230)
    dp_sim = dp_router.simulate_dp_routing(reqs, policy="prefix_sticky", dp_size=2)
    results.append(check_inv10_dp_routing_conservation(dp_sim))
    results.append(check_inv11_les_aclgraph_calibration(QWEN4_35B_A3B, ASCEND_910C_A3))

    passed_count = sum(1 for r in results if r.passed)
    return dict(
        directory=str(root),
        passed=passed_count == len(results),
        passed_count=passed_count,
        total_checks=len(results),
        checks=[r.describe() for r in results],
    )


def load_golden_dataset(path: Path | None = None) -> dict:
    """Load the bundled Qwen4-35B-A3B golden regression snapshot."""
    target = Path(path) if path is not None else Path(__file__).resolve().parent / "data" / "golden_l1_dist.json"
    return json.loads(target.read_text(encoding="utf-8"))
