from unittest import TestCase

from recursinfer.level1.distributed.comm_model import (
    CommParams,
    all_reduce_ms,
    all_to_all_ms,
    calibrate_comm_params,
    estimate_step_comm,
    les_offload_ms,
    predict_plan_performance,
    zipf_skew_factor,
)
from recursinfer.level1.distributed.hardware import ASCEND_910C_A3, QWEN4_35B_A3B
from recursinfer.level1.distributed.topology import ascend_a3_topology


class CommModelTests(TestCase):
    def setUp(self):
        self.topo2 = ascend_a3_topology(num_dies=2, devices="0,1")

    def test_zipf_skew_and_collective_monotonicity(self):
        self.assertEqual(zipf_skew_factor(256, 1, 0.72), 1.0)
        self.assertEqual(zipf_skew_factor(256, 2, 0.0), 1.0)
        self.assertGreater(zipf_skew_factor(256, 2, 0.72), 1.0)
        self.assertGreater(zipf_skew_factor(256, 8, 0.72), zipf_skew_factor(256, 2, 0.72))

        self.assertEqual(all_reduce_ms(1024, 1, 392.0, 1.8), 0.0)
        ar2 = all_reduce_ms(1024 * 1024, 2, 392.0, 1.8)
        ar4 = all_reduce_ms(1024 * 1024, 4, 196.0, 3.6)
        self.assertGreater(ar4, ar2)

        self.assertEqual(all_to_all_ms(16, 4096, 2, 8, 0, 392.0, 1.8), 0.0)
        a2a2 = all_to_all_ms(16, 4096, 2, 8, 2, 392.0, 1.8)
        a2a4 = all_to_all_ms(16, 4096, 2, 8, 4, 196.0, 3.6)
        self.assertGreater(a2a4, a2a2)

    def test_tp_ep_interference_exceeds_single_collective_plans(self):
        tp2_c = estimate_step_comm(
            QWEN4_35B_A3B, self.topo2, (("0", "1"),), tp=2, dp=1, ep=0, tokens_per_dp_rank=16
        )
        dp2_c = estimate_step_comm(
            QWEN4_35B_A3B, self.topo2, (("0",), ("1",)), tp=1, dp=2, ep=2, tokens_per_dp_rank=8
        )
        tp2ep_c = estimate_step_comm(
            QWEN4_35B_A3B, self.topo2, (("0", "1"),), tp=2, dp=1, ep=2, tokens_per_dp_rank=16
        )
        self.assertEqual(tp2_c["ep_all_to_all_ms"], 0.0)
        self.assertEqual(dp2_c["tp_all_reduce_ms"], 0.0)
        self.assertGreater(tp2ep_c["tp_ep_interference_ms"], 0.0)
        self.assertGreater(tp2ep_c["total_comm_ms"], tp2_c["total_comm_ms"])

    def test_roofline_ranking_matches_qwen4_silicon_order(self):
        # Silicon truth (Qwen4-35B-A3B, 910C 2-die): dp2-ep2 (95.16) > tp2 (81.63) > tp2-ep (~60.6).
        pred_tp2 = predict_plan_performance(
            QWEN4_35B_A3B, ASCEND_910C_A3, self.topo2, (("0", "1"),),
            plan_spec="tp2", tp=2, dp=1, ep=0,
        )
        pred_dp2 = predict_plan_performance(
            QWEN4_35B_A3B, ASCEND_910C_A3, self.topo2, (("0",), ("1",)),
            plan_spec="dp2-ep2", tp=1, dp=2, ep=2,
        )
        pred_tp2ep = predict_plan_performance(
            QWEN4_35B_A3B, ASCEND_910C_A3, self.topo2, (("0", "1"),),
            plan_spec="tp2-ep", tp=2, dp=1, ep=2,
        )
        self.assertGreater(pred_dp2.predicted_tok_s, pred_tp2.predicted_tok_s)
        self.assertGreater(pred_tp2.predicted_tok_s, pred_tp2ep.predicted_tok_s)
        self.assertGreater(les_offload_ms(QWEN4_35B_A3B, 16, 128), 0.0)

    def test_aclgraph_sub_4096_budget_degrades_throughput_and_tpot(self):
        p4096 = predict_plan_performance(
            QWEN4_35B_A3B, ASCEND_910C_A3, self.topo2, (("0",), ("1",)),
            plan_spec="dp2-ep2", tp=1, dp=2, ep=2, chunk_budget=4096,
        )
        p512 = predict_plan_performance(
            QWEN4_35B_A3B, ASCEND_910C_A3, self.topo2, (("0",), ("1",)),
            plan_spec="dp2-ep2", tp=1, dp=2, ep=2, chunk_budget=512,
        )
        self.assertEqual(p4096.aclgraph_eager_fraction, 0.0)
        self.assertGreater(p512.aclgraph_eager_fraction, 0.0)
        self.assertLess(p512.predicted_tok_s, p4096.predicted_tok_s)
        self.assertGreater(p512.predicted_tpot_ms, p4096.predicted_tpot_ms)

    def test_empirical_calibration_against_qwen4_bench_sweep(self):
        obs = [
            dict(plan="tp2", tp=2, dp=1, ep=0, devices=(("0", "1"),), measured_tok_s=81.63),
            dict(plan="dp2-ep2", tp=1, dp=2, ep=2, devices=(("0",), ("1",)), measured_tok_s=95.16),
            dict(plan="tp2-ep", tp=2, dp=1, ep=2, devices=(("0", "1"),), measured_tok_s=60.60),
        ]
        cal = calibrate_comm_params(obs, QWEN4_35B_A3B, ASCEND_910C_A3, self.topo2)
        self.assertIsInstance(cal["params"], CommParams)
        self.assertAlmostEqual(cal["spearman_rank"], 1.0, places=6)
        self.assertLess(cal["mape"], 0.35)
        self.assertEqual(len(cal["rows"]), 3)
