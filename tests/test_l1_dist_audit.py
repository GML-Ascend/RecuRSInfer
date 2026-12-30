import ast
from pathlib import Path
from unittest import TestCase

from recursinfer.level1.distributed import (
    audit,
    bench,
    dp_router,
    hardware,
    plan,
    pool,
    prereg,
)


class FormalInvariantAuditTests(TestCase):
    def test_all_ten_invariants_pass_on_real_qwen4_golden_dataset(self):
        golden = audit.load_golden_dataset()
        rsi_reports = golden["rsi_reports"]
        drain11 = {k: rsi_reports[k] for k in golden["drain11_keys"]}
        p_ext = pool.pool_extended(drain11, n_bootstrap=1000, seed=20261230)
        reqs = dp_router.generate_multi_tenant_workload(
            num_tenants=8, turns_per_tenant=4, shared_prefix_tokens=1024, seed=20261230
        )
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
            dp_shared_memory=False,
        )
        self.assertTrue(report["passed"], msg=str(report))
        self.assertEqual(report["passed_count"], 11)
        self.assertEqual(report["total_invariants"], 11)

        # Verify exact historical golden numbers remain locked.
        exp = golden["expected"]
        self.assertEqual(exp["all18_full_pass"], 12)
        self.assertEqual(exp["all18_adoption_pass"], 14)
        self.assertEqual(p_ext["run_stats"]["n"], 11)
        self.assertAlmostEqual(p_ext["run_stats"]["mean"], exp["drain11_mean"], places=5)
        self.assertEqual(p_ext["passed"], 8)
        pwr = prereg.exhaustive_rule_c_power(p_ext["runs"], k=3, floor=0.05)
        self.assertAlmostEqual(pwr["rule_c_rate"], exp["drain11_rule_c_power"], places=5)
        # Calibrate comm_model on the real sweep-q4-05 silicon benchmark.
        cal = bench.calibrate_sweep(golden["bench_sweep"])
        self.assertAlmostEqual(cal["spearman_rank"], 1.0, places=6)

    def test_all_ten_invariants_pass_on_fresh_silicon_v2_snapshot(self):
        golden = audit.load_golden_dataset()
        sv2 = golden["silicon_v2"]
        rsi_reports = {"ep28": sv2["rsi_ep28"]}
        p_ext = pool.pool_extended(rsi_reports, n_bootstrap=500, seed=20261230)
        reqs = dp_router.generate_multi_tenant_workload(
            num_tenants=8, turns_per_tenant=4, shared_prefix_tokens=1024, seed=20261230
        )
        dp_sim = dp_router.simulate_dp_routing(reqs, policy="prefix_sticky", dp_size=2)

        report = audit.run_full_audit(
            plan_obj=plan.plan("dp2-ep2", "0,1"),
            model=hardware.QWEN4_35B_A3B,
            hardware=hardware.ASCEND_910C_A3,
            rsi_reports=rsi_reports,
            pool_result=p_ext,
            migrate_report=sv2["migrate"],
            chunk_report=sv2["chunk_sweep"],
            dp_sim_result=dp_sim,
            dp_shared_memory=False,
        )
        self.assertTrue(report["passed"], msg=str(report))
        self.assertEqual(report["passed_count"], 11)
        self.assertEqual(sv2["silicon_audit"]["passed_count"], 10)
        self.assertTrue(audit.check_bench_report_algebra(sv2["bench_sweep"]).passed)
        self.assertEqual(sv2["chunk_sweep"]["analysis"]["recommended_budget"], 8192)
        self.assertEqual(sv2["chunk_sweep"]["analysis"]["degraded_budgets"], [1024, 2048])
        self.assertTrue(sv2["bench_sweep"]["verdict"]["improved"])
        self.assertAlmostEqual(sv2["bench_sweep"]["calibration"]["spearman_rank"], 1.0, places=6)
        self.assertLess(sv2["bench_sweep"]["calibration"]["mape"], 0.10)
        # Honest G2/G3 disclosure + live G3 in-engine logprobs + G4 TOST non-inferiority.
        gates = sv2["migrate"]["gates"]
        self.assertTrue(gates["G0"]["passed"])
        self.assertTrue(gates["G1"]["passed"])
        self.assertFalse(gates["G2"]["passed"])
        self.assertEqual(gates["G3"]["reference"], "in_engine_logprobs")
        self.assertAlmostEqual(gates["G3"]["top1_rate"], 1.0, places=6)
        self.assertTrue(gates["G4"]["passed"])
        self.assertTrue(gates["G4"]["tost"]["passed"])
        self.assertFalse(sv2["migrate"]["passed"])
        # RSI ep28 passes all 8 KPI gates.
        self.assertTrue(sv2["rsi_ep28"]["verdict"]["passed"])
        self.assertGreater(sv2["rsi_ep28"]["comparisons"]["native"]["speedup"], 1.07)

    def test_fresh_20261230_256task_migrate_and_3run_rule_c_silicon_closure(self):
        golden = audit.load_golden_dataset()
        sc = golden["silicon_v2_closure"]
        rsi3 = sc["rsi_rule_c_3runs"]
        p_ext = pool.pool_extended(rsi3, n_bootstrap=500, seed=20261230)
        reqs = dp_router.generate_multi_tenant_workload(
            num_tenants=8, turns_per_tenant=4, shared_prefix_tokens=1024, seed=20261230
        )
        dp_sim = dp_router.simulate_dp_routing(reqs, policy="prefix_sticky", dp_size=2, aclgraph_decode_cap=16)

        report = audit.run_full_audit(
            plan_obj=plan.plan("dp2-ep2", "0,1"),
            model=hardware.QWEN4_35B_A3B,
            hardware=hardware.ASCEND_910C_A3,
            rsi_reports=rsi3,
            pool_result=p_ext,
            migrate_report=sc["migrate_full_256"],
            chunk_report=golden["silicon_v2"]["chunk_sweep"],
            dp_sim_result=dp_sim,
            dp_shared_memory=False,
        )
        self.assertTrue(report["passed"], msg=str(report))
        self.assertEqual(report["passed_count"], 11)
        # Full 256-task migrate passed ALL 5 gates G0-G4 on Ascend 910C!
        mig = sc["migrate_full_256"]
        self.assertTrue(mig["passed"])
        self.assertEqual(mig["sample_count"], 256)
        for gname in ("G0", "G1", "G2", "G3", "G4"):
            self.assertTrue(mig["gates"][gname]["passed"], msg=f"{gname} failed")
        self.assertAlmostEqual(mig["gates"]["G2"]["copy_exact"], 0.9947916667, places=5)
        self.assertEqual(mig["gates"]["G3"]["mode"], "cross_plan")
        self.assertAlmostEqual(mig["gates"]["G3"]["top1_rate"], 1.0, places=6)
        self.assertLess(mig["gates"]["G3"]["mean_js"], 0.05)
        # Fresh 3-run Rule C confirmation (ep28, ep29, ep30) passed Rule A, Rule B, Rule C!
        self.assertTrue(p_ext["prereg"]["rule_c"])
        self.assertEqual(p_ext["passed"], 2)
        self.assertEqual(p_ext["total"], 3)
        self.assertGreater(p_ext["run_stats"]["mean"], 0.06)
        self.assertEqual(sc["audit_dir_summary"]["passed_count"], 28)
        self.assertEqual(sc["audit_dir_summary"]["total_checks"], 28)

    def test_invariants_catch_adversarial_violations(self):
        # INV-1: bad EP degree
        bad_plan = plan.ParallelPlan("tp2", 2, 1, 99, (("0", "1"),))
        self.assertFalse(audit.check_inv1_plan_domain_closure(bad_plan).passed)

        # INV-2: PLE dp_shared_memory=True overflows 16 GiB /dev/shm
        inv2_bad = audit.check_inv2_memory_ple_conservation(
            hardware.QWEN4_35B_A3B, hardware.ASCEND_910C_A3,
            tp=1, dp=2, ep=2, dp_shared_memory=True,
        )
        self.assertFalse(inv2_bad.passed)

        # INV-7: corrupted CI ordering
        bad_pool = dict(
            runs=[dict(speedup=0.08, passed=True)],
            run_stats=dict(n=1, mean=0.08, lo=0.10, hi=0.05),
            passed=1,
            total=1,
        )
        self.assertFalse(audit.check_inv7_rule_c_prereg_soundness(bad_pool).passed)

        # INV-8: report.passed=True despite G2 failure
        bad_mig = dict(passed=True, gates=dict(G0=dict(passed=True), G2=dict(passed=False, copy_exact=0.80)))
        self.assertFalse(audit.check_inv8_migration_gate_monotonicity(bad_mig).passed)

        # INV-9: dominated budget claimed on Pareto frontier
        bad_chunk = dict(
            results=[
                dict(budget=4096, tok_s=150.0, ttft_ms=1000.0, tpot_ms=50.0),
                dict(budget=1024, tok_s=80.0, ttft_ms=2000.0, tpot_ms=90.0),
            ],
            analysis=dict(pareto=dict(frontier=[4096, 1024])),
        )
        self.assertFalse(audit.check_inv9_pareto_aclgraph_consistency(bad_chunk).passed)

        # INV-10: dropped request violates conservation
        bad_dp = dict(dp_size=2, requests=10, rank_counts=[4, 5], total_prompt_tokens=1000, total_saved_tokens=100, jains_fairness=0.98)
        self.assertFalse(audit.check_inv10_dp_routing_conservation(bad_dp).passed)

        # INV-11: LES Breakable ACLGraph invariant passes on Qwen4 910C and bench algebra catches tampered verdict.
        inv11 = audit.check_inv11_les_aclgraph_calibration(hardware.QWEN4_35B_A3B, hardware.ASCEND_910C_A3)
        self.assertTrue(inv11.passed)
        self.assertEqual(inv11.detail["max_capture_bs"], 16)
        bad_bench = dict(
            plans=[
                dict(plan="tp2", tok_s=80.0, ttft_ms=1400.0, tpot_ms=55.0, output_hash="a"),
                dict(plan="dp2-ep2", tok_s=95.0, ttft_ms=1150.0, tpot_ms=70.0, output_hash="a"),
            ],
            verdict=dict(improved=False),
        )
        self.assertFalse(audit.check_bench_report_algebra(bad_bench).passed)

    def test_zero_forbidden_cross_component_imports_in_l1_dist(self):
        """Enforce strict module boundary: L1-DIST never imports L0/L1-KV/L2/L3 modules."""
        dist_dir = Path(audit.__file__).resolve().parent
        forbidden_tokens = ("level0", "level1.kv", "level1.graph", "level1.runtime", "level2", "level3")
        violations = []
        for py in sorted(dist_dir.glob("*.py")):
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if any(tok in alias.name for tok in forbidden_tokens):
                            violations.append(f"{py.name}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if any(tok in mod for tok in forbidden_tokens):
                        violations.append(f"{py.name}: from {mod} import ...")
        self.assertEqual(violations, [], msg=f"Forbidden cross-component imports: {violations}")
