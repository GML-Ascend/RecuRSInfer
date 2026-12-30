"""Unified command-line interface for L1-DIST v2 planning, simulation, and auditing.

Usage examples::

    python -m recursinfer.level1.distributed.cli plan-solve --dies 2 --model Qwen4-35B-A3B
    python -m recursinfer.level1.distributed.cli dp-sim --dp 4 --tenants 15 --turns 6
    python -m recursinfer.level1.distributed.cli audit-golden
    python -m recursinfer.level1.distributed.cli audit-dir --dir runs/l1-dist-v2
"""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

from . import audit, dp_router, hardware, plan, planner, pool, topology


def cmd_plan_solve(args) -> int:
    topo = topology.ascend_a3_topology(num_dies=args.dies, shm_gb=args.shm_gb)
    model = hardware.get_model(args.model)
    hw = hardware.get_hardware(args.hardware)
    constraints = planner.PlannerConstraints(
        max_num_seqs=args.batch_seqs,
        max_num_batched_tokens=args.chunk_budget,
        enable_eplb=args.eplb,
        dp_shared_memory=args.dp_shared_memory,
        include_les=not args.no_les,
    )
    rec = planner.recommend_plan(
        topo, model=model, hardware=hw, constraints=constraints, objective=args.objective
    )
    if args.json:
        print(json.dumps(rec, indent=2, ensure_ascii=False))
    else:
        print(planner.format_recommendation_markdown(rec))
    return 0 if rec["recommended"] is not None else 2


def cmd_dp_sim(args) -> int:
    reqs = dp_router.generate_multi_tenant_workload(
        num_tenants=args.tenants,
        turns_per_tenant=args.turns,
        shared_prefix_tokens=args.prefix_tokens,
        unique_tail_tokens=args.tail_tokens,
        arrival_rate_rps=args.rps,
        seed=args.seed,
    )
    comp = dp_router.compare_dp_policies(reqs, dp_size=args.dp)
    if args.json:
        compact = {k: v for k, v in comp.items() if k != "runs"}
        print(json.dumps(compact, indent=2, ensure_ascii=False))
    else:
        print(f"# DP={args.dp} Prefix-Affinity Routing Comparison ({len(reqs)} requests)")
        print("| policy | token_hit | req_hit | ttft_p95_ms | delta_vs_rr | jains | imbalance |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for r in comp["summary"]:
            print(
                f"| {r['policy']} | {r['token_hit_rate']*100:.1f}% | {r['request_hit_rate']*100:.1f}% | "
                f"{r['ttft_p95_ms']:.1f} | {r['ttft_p95_delta_pct']:+.2f}% | "
                f"{r['jains_fairness']:.4f} | {r['imbalance_ratio']:.3f} |"
            )
    return 0


def cmd_audit_golden(args) -> int:
    golden = audit.load_golden_dataset(Path(args.golden) if args.golden else None)
    rsi_reports = golden["rsi_reports"]
    drain11 = {k: rsi_reports[k] for k in golden["drain11_keys"]}
    p_ext = pool.pool_extended(drain11, n_bootstrap=1000, seed=20261230)
    reqs = dp_router.generate_multi_tenant_workload(num_tenants=8, turns_per_tenant=4, seed=20261230)
    dp_sim = dp_router.simulate_dp_routing(reqs, policy="prefix_sticky", dp_size=2)
    report = audit.run_full_audit(
        plan_obj=plan.plan("dp2-ep2", "0,1"),
        model=hardware.QWEN4_35B_A3B,
        hardware=hardware.ASCEND_910C_A3,
        rsi_reports=rsi_reports,
        pool_result=p_ext,
        migrate_report=golden["migrate"],
        chunk_report=golden["chunk_sweep"],
        dp_sim_result=dp_sim,
    )
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 2


def cmd_audit_dir(args) -> int:
    """Audit silicon artifacts inside a directory against all applicable L1-DIST invariants."""
    root = Path(args.dir)
    results = [
        audit.check_inv1_plan_domain_closure(plan.plan("dp2-ep2", "0,1")),
        audit.check_inv2_memory_ple_conservation(
            hardware.QWEN4_35B_A3B, hardware.ASCEND_910C_A3, tp=1, dp=2, ep=2
        ),
        audit.check_inv3_default_bit_exact_parity(),
    ]
    rsi_reports = {}
    for p in sorted(root.rglob("report.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        if "results" in data and isinstance(data["results"], dict) and "native" in data["results"]:
            rsi_reports[p.parent.name] = data
        elif "gates" in data and "G0" in data["gates"]:
            results.append(audit.check_inv8_migration_gate_monotonicity(data))
        elif "gap_ms" in data and "results" in data and isinstance(data["results"], list):
            results.append(audit.check_inv9_pareto_aclgraph_consistency(data))

    if rsi_reports:
        for name, rep in rsi_reports.items():
            results.append(audit.check_inv4_rsi_eight_gate_algebra(rep))
            results.append(audit.check_inv5_batch_conservation_no_leak(rep))
        results.append(audit.check_inv6_zero_preemption_tpot_safety(rsi_reports))
        p_ext = pool.pool_extended(rsi_reports, n_bootstrap=500, seed=20261230)
        results.append(audit.check_inv7_rule_c_prereg_soundness(p_ext))

    reqs = dp_router.generate_multi_tenant_workload(num_tenants=8, turns_per_tenant=4, seed=20261230)
    dp_sim = dp_router.simulate_dp_routing(reqs, policy="prefix_sticky", dp_size=2)
    results.append(audit.check_inv10_dp_routing_conservation(dp_sim))

    passed_count = sum(1 for r in results if r.passed)
    summary = dict(
        directory=str(root),
        passed=passed_count == len(results),
        passed_count=passed_count,
        total_checks=len(results),
        checks=[r.describe() for r in results],
    )
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["passed"] else 2


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan-solve", help="Solve startup parallel plan constraints")
    p_plan.add_argument("--dies", type=int, default=2)
    p_plan.add_argument("--model", default="Qwen4-35B-A3B")
    p_plan.add_argument("--hardware", default="ascend-910c-a3")
    p_plan.add_argument("--shm-gb", type=float, default=16.0)
    p_plan.add_argument("--batch-seqs", type=int, default=16)
    p_plan.add_argument("--chunk-budget", type=int, default=8192)
    p_plan.add_argument("--objective", default="throughput", choices=planner.OBJECTIVES)
    p_plan.add_argument("--eplb", action="store_true")
    p_plan.add_argument("--dp-shared-memory", action="store_true")
    p_plan.add_argument("--no-les", action="store_true")
    p_plan.add_argument("--json", action="store_true")
    p_plan.set_defaults(func=cmd_plan_solve)

    p_dp = sub.add_parser("dp-sim", help="Simulate DP>1 prefix-affinity routing policies")
    p_dp.add_argument("--dp", type=int, default=2)
    p_dp.add_argument("--tenants", type=int, default=12)
    p_dp.add_argument("--turns", type=int, default=6)
    p_dp.add_argument("--prefix-tokens", type=int, default=1024)
    p_dp.add_argument("--tail-tokens", type=int, default=256)
    p_dp.add_argument("--rps", type=float, default=8.0)
    p_dp.add_argument("--seed", type=int, default=20261230)
    p_dp.add_argument("--json", action="store_true")
    p_dp.set_defaults(func=cmd_dp_sim)

    p_gold = sub.add_parser("audit-golden", help="Run all 10 formal invariants on golden dataset")
    p_gold.add_argument("--golden", default=None)
    p_gold.add_argument("--out", default=None)
    p_gold.set_defaults(func=cmd_audit_golden)

    p_dir = sub.add_parser("audit-dir", help="Run formal invariants on a silicon run directory")
    p_dir.add_argument("--dir", required=True)
    p_dir.add_argument("--out", default=None)
    p_dir.set_defaults(func=cmd_audit_dir)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
