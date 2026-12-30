"""Unified command-line interface for L1-DIST v2 planning, simulation, calibration, and auditing.

Usage examples::

    python -m recursinfer.level1.distributed.cli plan --dies 2 --model Qwen4-35B-A3B
    python -m recursinfer.level1.distributed.cli dp-sim --dp 4 --tenants 15 --turns 6
    python -m recursinfer.level1.distributed.cli pd-solve --dies 8 --decode-mode auto
    python -m recursinfer.level1.distributed.cli les-cal
    python -m recursinfer.level1.distributed.cli prereg --dataset drain11
    python -m recursinfer.level1.distributed.cli audit-golden
    python -m recursinfer.level1.distributed.cli audit-dir --dir runs/l1-dist-v2
"""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

from . import audit, comm_model, dp_router, hardware, pd_model, plan, planner, pool, prereg, topology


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
        les_aclgraph=not args.les_eager,
        require_les_aclgraph_in_bounds=args.require_les_in_bounds,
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
    if args.slack_sweep:
        sw = dp_router.sweep_sticky_slack(
            reqs,
            dp_size=args.dp,
            aclgraph_decode_cap=args.aclgraph_cap,
        )
        if args.json:
            print(json.dumps(sw, indent=2, ensure_ascii=False))
        else:
            print(
                f"# DP={args.dp} Sticky Slack Sweep (aclgraph_cap={args.aclgraph_cap}, "
                f"recommended_slack={sw['recommended_slack']})"
            )
            print("| slack | token_hit | ttft_p95 | tpot_p50 | tok/s | overflows | breaks | ranks |")
            print("|---:|---:|---:|---:|---:|---:|---:|---|")
            for r in sw["rows"]:
                print(
                    f"| {r['load_slack']:.1f} | {r['token_hit_rate']*100:.1f}% | {r['ttft_p95_ms']:.1f} | "
                    f"{r['tpot_p50_ms']:.1f} | {r['estimated_tok_s']:.1f} | {r['graph_overflow_events']} | "
                    f"{r['mixed_batch_graph_breaks']} | {r['rank_counts']} |"
                )
        return 0
    if args.policy != "all":
        res = dp_router.simulate_dp_routing(
            reqs, policy=args.policy, dp_size=args.dp, aclgraph_decode_cap=args.aclgraph_cap
        )
        if args.json:
            compact = {k: v for k, v in res.items() if k != "decisions"}
            print(json.dumps(compact, indent=2, ensure_ascii=False))
        else:
            print(
                f"# DP={args.dp} Policy `{args.policy}` (cap={args.aclgraph_cap}, {len(reqs)} requests): "
                f"token_hit={res['token_hit_rate']*100:.1f}% | ttft_p95={res['ttft_p95_ms']:.1f} ms | "
                f"tpot_p50={res['tpot_p50_ms']:.1f} ms | overflows={res['graph_overflow_events']} | "
                f"breaks={res['mixed_batch_graph_breaks']} | jains={res['jains_fairness']:.4f}"
            )
        return 0
    comp = dp_router.compare_dp_policies(reqs, dp_size=args.dp, aclgraph_decode_cap=args.aclgraph_cap)
    if args.json:
        compact = {k: v for k, v in comp.items() if k != "runs"}
        print(json.dumps(compact, indent=2, ensure_ascii=False))
    else:
        print(f"# DP={args.dp} Prefix-Affinity Routing Comparison (cap={args.aclgraph_cap}, {len(reqs)} requests)")
        print("| policy | token_hit | req_hit | ttft_p95_ms | delta_vs_rr | tpot_p50 | overflows | jains |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in comp["summary"]:
            print(
                f"| {r['policy']} | {r['token_hit_rate']*100:.1f}% | {r['request_hit_rate']*100:.1f}% | "
                f"{r['ttft_p95_ms']:.1f} | {r['ttft_p95_delta_pct']:+.2f}% | "
                f"{r['tpot_p50_ms']:.1f} | {r['graph_overflow_events']} | {r['jains_fairness']:.4f} |"
            )
    return 0


def cmd_pd_solve(args) -> int:
    model = hardware.get_model(args.model)
    hw = hardware.get_hardware(args.hardware)
    res = pd_model.optimize_pd_ratio(
        total_dies=args.dies,
        model=model,
        hardware=hw,
        avg_prompt_tokens=args.prompt_tokens,
        avg_output_tokens=args.output_tokens,
        fabric=args.fabric,
        decode_mode=args.decode_mode,
    )
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(
            f"# PD Disaggregation ({res['model']} @ {res['total_dies']} dies, fabric={res['fabric']}, "
            f"optimal_split=P{res['optimal_split'][0]}/D{res['optimal_split'][1]})"
        )
        print("| P dies | D dies | prefill_plan | decode_plan | tok/s | TTFT ms | TPOT ms | kv_ms | bottleneck |")
        print("|---:|---:|---|---|---:|---:|---:|---:|---|")
        for p in res["partitions"]:
            print(
                f"| {p['prefill_dies']} | {p['decode_dies']} | {p['prefill_plan']} | {p['decode_plan']} | "
                f"{p['system_tok_s']:.2f} | {p['ttft_ms']:.1f} | {p['tpot_ms']:.1f} | "
                f"{p['kv_transfer_ms']:.2f} | {p['bottleneck_stage']} |"
            )
    return 0


def cmd_les_cal(args) -> int:
    model = hardware.get_model(args.model)
    hw = hardware.get_hardware(args.hardware)
    cal = comm_model.calibrate_les_aclgraph(model, hw, comm_model.ASCEND_910C_QWEN4_STEADY_STATE)
    if args.json:
        print(json.dumps(cal, indent=2, ensure_ascii=False))
    else:
        print(
            f"# Ascend 910C LES Breakable FULL_DECODE_ONLY ACLGraph Calibration ({cal['model']})"
        )
        print(
            f"provenance={cal['anchor_provenance']} | max_capture_bs={cal['max_capture_bs']} | "
            f"capture_sizes={cal['capture_sizes']} | graph_memory_gb={cal['graph_memory_gb']} | "
            f"speedup_MAPE={cal['speedup_mape']*100:.2f}% | abs_tok_s_MAPE={cal['abs_tok_s_mape']*100:.2f}% | "
            f"Sub1K dp2-tp1-les > tp2: {cal['sub1k_dp2_les_beats_tp2']}"
        )
        print("| anchor | bs/die | regime | meas 1-die | pred 1-die | abs_err | meas spd | pred spd | spd_err |")
        print("|---|---:|---|---:|---:|---:|---:|---:|---:|")
        for r in cal["rows"]:
            print(
                f"| {r['anchor']} | {r['batch_seqs_per_die']} | {r['regime']} | "
                f"{r['measured_aclgraph_1die']:.2f} | {r['predicted_aclgraph_1die']:.2f} | "
                f"{r['abs_tok_s_rel_error']*100:+.2f}% | {r['measured_speedup']:.3f}x | "
                f"{r['predicted_speedup']:.3f}x | {r['speedup_rel_error']*100:+.2f}% |"
            )
    return 0 if (cal["all_regimes_match"] and cal["sub1k_dp2_les_beats_tp2"]) else 2


def cmd_prereg(args) -> int:
    if args.reports:
        reports = {
            Path(p).parent.name: json.loads(Path(p).read_text(encoding="utf-8"))
            for p in args.reports
        }
    else:
        golden = audit.load_golden_dataset()
        all_rsi = golden["rsi_reports"]
        reports = (
            {k: all_rsi[k] for k in golden["drain11_keys"]}
            if args.dataset == "drain11"
            else all_rsi
        )
    p_ext = pool.pool_extended(reports, n_bootstrap=args.bootstrap, seed=args.seed)
    pwr = prereg.exhaustive_rule_c_power(p_ext["runs"], k=args.k, floor=args.floor)
    out = dict(
        dataset=args.dataset if not args.reports else "custom",
        n=p_ext["run_stats"]["n"],
        mean_speedup=p_ext["run_stats"]["mean"],
        passed=p_ext["passed"],
        total=p_ext["total"],
        prereg=p_ext["prereg"],
        rule_c_power=pwr,
        fragility=p_ext["fragility"],
    )
    if args.json:
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        print(
            f"# L1-DIST Pre-Registration Audit ({out['dataset']}, n={out['n']})\n"
            f"mean_speedup={out['mean_speedup']*100:+.2f}% | passed={out['passed']}/{out['total']} | "
            f"Rule C={out['prereg']['rule_c']} | exhaustive Rule C power (k={args.k})={pwr['rule_c_rate']*100:.2f}%"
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
    summary = audit.audit_directory(Path(args.dir))
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["passed"] else 2


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", aliases=["plan-solve"], help="Solve startup parallel plan constraints")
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
    p_plan.add_argument("--les-eager", action="store_true")
    p_plan.add_argument("--require-les-in-bounds", action="store_true")
    p_plan.add_argument("--json", action="store_true")
    p_plan.set_defaults(func=cmd_plan_solve)

    p_dp = sub.add_parser("dp-sim", help="Simulate DP>1 prefix-affinity routing policies")
    p_dp.add_argument("--dp", type=int, default=2)
    p_dp.add_argument(
        "--policy",
        default="all",
        choices=("all", "round_robin", "least_loaded", "prefix_sticky", "power_of_two_prefix"),
    )
    p_dp.add_argument("--tenants", type=int, default=12)
    p_dp.add_argument("--turns", type=int, default=6)
    p_dp.add_argument("--prefix-tokens", type=int, default=1024)
    p_dp.add_argument("--tail-tokens", type=int, default=256)
    p_dp.add_argument("--rps", type=float, default=8.0)
    p_dp.add_argument("--aclgraph-cap", type=int, default=None)
    p_dp.add_argument("--slack-sweep", action="store_true")
    p_dp.add_argument("--seed", type=int, default=20261230)
    p_dp.add_argument("--json", action="store_true")
    p_dp.set_defaults(func=cmd_dp_sim)

    p_pd = sub.add_parser("pd-solve", help="Optimize multi-card Prefill-Decode disaggregation split")
    p_pd.add_argument("--dies", type=int, default=8)
    p_pd.add_argument("--model", default="Qwen4-35B-A3B")
    p_pd.add_argument("--hardware", default="ascend-910c-a3")
    p_pd.add_argument("--prompt-tokens", type=int, default=1024)
    p_pd.add_argument("--output-tokens", type=int, default=64)
    p_pd.add_argument("--fabric", default="hccs_mesh")
    p_pd.add_argument("--decode-mode", default="auto", choices=("dp2-ep2", "tp1-les", "auto"))
    p_pd.add_argument("--json", action="store_true")
    p_pd.set_defaults(func=cmd_pd_solve)

    p_les = sub.add_parser("les-cal", help="Verify 910C LES Breakable FULL_DECODE_ONLY ACLGraph calibration")
    p_les.add_argument("--model", default="Qwen4-35B-A3B")
    p_les.add_argument("--hardware", default="ascend-910c-a3")
    p_les.add_argument("--json", action="store_true")
    p_les.set_defaults(func=cmd_les_cal)

    p_pre = sub.add_parser("prereg", help="Run Rule A/B/C pre-registration power and fragility audit")
    p_pre.add_argument("--dataset", default="drain11", choices=("drain11", "all18"))
    p_pre.add_argument("--reports", nargs="*", default=None)
    p_pre.add_argument("--k", type=int, default=3)
    p_pre.add_argument("--floor", type=float, default=0.05)
    p_pre.add_argument("--bootstrap", type=int, default=1000)
    p_pre.add_argument("--seed", type=int, default=20261230)
    p_pre.add_argument("--json", action="store_true")
    p_pre.set_defaults(func=cmd_prereg)

    p_gold = sub.add_parser("audit-golden", help="Run all 11 formal invariants on golden dataset")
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
