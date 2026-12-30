import unittest

from recursinfer.operator_overhead import (
    GatePolicy,
    evaluate_three_tier,
    split_sampling_overhead,
)


class L0VerifyOverheadAndGateTests(unittest.TestCase):
    def test_split_sampling_overhead_attribution_and_budget(self):
        report = split_sampling_overhead(
            reference_ms=1000.0,
            start_ms=120.0,
            profiled_run_ms=1180.0,
            export_ms=2700.0,
        )
        self.assertAlmostEqual(report.record_ms, 180.0)
        self.assertAlmostEqual(report.total_overhead_ms, 3000.0)
        self.assertAlmostEqual(report.record_overhead_pct, 18.0)
        self.assertAlmostEqual(
            report.start_share_pct + report.record_share_pct + report.export_share_pct, 100.0
        )
        self.assertTrue(report.within_budget)
        self.assertEqual(report.violations, ())

        over = split_sampling_overhead(
            reference_ms=1000.0,
            start_ms=6000.0,
            profiled_run_ms=1600.0,
            export_ms=40000.0,
        )
        self.assertFalse(over.within_budget)
        self.assertEqual(
            set(over.violations),
            {"start_budget_exceeded", "record_overhead_exceeded", "export_budget_exceeded"},
        )

    def test_three_tier_accepts_verified_candidate_and_blocks_bad_ones(self):
        good_op = {
            "shape_match": True,
            "dtype_match": True,
            "max_abs_error": 1e-4,
            "baseline_us": 40.0,
            "candidate_us": 34.0,
        }
        good_model = {
            "digest_match": True,
            "rank_consistent": True,
            "mixed_batch_consistent": True,
        }
        good_task = {
            "correct": 64,
            "total": 64,
            "throughput_gain_pct": 2.4,
            "latency_regression_pct": 0.5,
        }
        v = evaluate_three_tier(operator=good_op, model=good_model, task=good_task)
        self.assertTrue(v.passed)
        self.assertEqual(v.action, "accept")

        # Precision failure at operator tier must block switch.
        bad_op = dict(good_op, max_abs_error=0.25)
        v_op = evaluate_three_tier(operator=bad_op, model=good_model, task=good_task)
        self.assertFalse(v_op.passed)
        self.assertEqual(v_op.action, "reject")
        self.assertIn("operator_precision_failed", v_op.reasons)

        # Mixed-batch drift at model tier must block switch.
        bad_model = dict(good_model, mixed_batch_consistent=False)
        v_mod = evaluate_three_tier(operator=good_op, model=bad_model, task=good_task)
        self.assertFalse(v_mod.passed)
        self.assertIn("model_mixed_batch_drift", v_mod.reasons)

        # Active candidate suffering throughput drop triggers rollback verdict.
        degraded_task = dict(good_task, throughput_gain_pct=-4.2)
        v_rb = evaluate_three_tier(
            operator=good_op,
            model=good_model,
            task=degraded_task,
            policy=GatePolicy(rollback_throughput_drop_pct=3.0),
            currently_active=True,
        )
        self.assertFalse(v_rb.passed)
        self.assertEqual(v_rb.action, "rollback")
        self.assertIn("task_throughput_regression_rollback", v_rb.reasons)


if __name__ == "__main__":
    unittest.main()
