from unittest import TestCase

from recursinfer.level1.distributed.comm_model import (
    ASCEND_910C_QWEN4_CALIBRATED,
    ASCEND_910C_QWEN4_STEADY_STATE,
    DP_LES_SYNERGY_SILICON_ANCHORS,
    LES_ACLGRAPH_SILICON_ANCHORS,
    CommParams,
    all_reduce_ms,
    all_to_all_ms,
    calibrate_comm_params,
    calibrate_les_aclgraph,
    estimate_step_comm,
    evaluate_dp_les_synergy,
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

    def test_silicon_calibrated_preset_matches_bench_v2_and_sweep_q4_05(self):
        obs_v2 = [
            dict(plan="tp2", tp=2, dp=1, ep=0, devices=(("0", "1"),), measured_tok_s=79.358, chunk_budget=8192),
            dict(plan="dp2-ep2", tp=1, dp=2, ep=2, devices=(("0",), ("1",)), measured_tok_s=94.580, chunk_budget=8192),
            dict(plan="tp2-ep", tp=2, dp=1, ep=2, devices=(("0", "1"),), measured_tok_s=63.849, chunk_budget=8192),
        ]
        obs_h1 = [
            dict(plan="tp2", tp=2, dp=1, ep=0, devices=(("0", "1"),), measured_tok_s=81.63, chunk_budget=4096),
            dict(plan="dp2-ep2", tp=1, dp=2, ep=2, devices=(("0",), ("1",)), measured_tok_s=95.16, chunk_budget=4096),
            dict(plan="tp2-ep", tp=2, dp=1, ep=2, devices=(("0", "1"),), measured_tok_s=60.60, chunk_budget=4096),
        ]
        c_v2 = calibrate_comm_params(
            obs_v2, QWEN4_35B_A3B, ASCEND_910C_A3, self.topo2, base_params=ASCEND_910C_QWEN4_CALIBRATED
        )
        c_h1 = calibrate_comm_params(
            obs_h1, QWEN4_35B_A3B, ASCEND_910C_A3, self.topo2, base_params=ASCEND_910C_QWEN4_CALIBRATED
        )
        self.assertAlmostEqual(c_v2["spearman_rank"], 1.0, places=6)
        self.assertAlmostEqual(c_h1["spearman_rank"], 1.0, places=6)
        self.assertLess(c_v2["mape"], 0.04)
        self.assertLess(c_h1["mape"], 0.06)
        # Direct un-recalibrated predictions with ASCEND_910C_QWEN4_CALIBRATED stay within 6% on bench-v2.
        for obs in obs_v2:
            pred = predict_plan_performance(
                QWEN4_35B_A3B, ASCEND_910C_A3, self.topo2, obs["devices"],
                plan_spec=obs["plan"], tp=obs["tp"], dp=obs["dp"], ep=obs["ep"],
                chunk_budget=obs["chunk_budget"], params=ASCEND_910C_QWEN4_CALIBRATED,
            )
            rel_err = abs(pred.predicted_tok_s - obs["measured_tok_s"]) / obs["measured_tok_s"]
            self.assertLess(rel_err, 0.06, msg=f"{obs['plan']}: {pred.predicted_tok_s} vs {obs['measured_tok_s']}")
            # Calibrated TTFT/TPOT scale consistently with throughput_scale < 1.0 (not clamped to 1.0).
            self.assertGreater(pred.predicted_ttft_ms, 1000.0)
            self.assertGreater(pred.predicted_tpot_ms, 45.0)

    def test_les_breakable_aclgraph_regimes_and_910c_calibration(self):
        self.assertEqual(set(LES_ACLGRAPH_SILICON_ANCHORS), {"agent_2_5k", "sub_1k", "high_c48"})
        cal = calibrate_les_aclgraph(QWEN4_35B_A3B, ASCEND_910C_A3, ASCEND_910C_QWEN4_STEADY_STATE)
        self.assertTrue(cal["all_regimes_match"])
        self.assertTrue(cal["sub1k_dp2_les_beats_tp2"])
        self.assertLess(cal["speedup_mape"], 0.05)
        self.assertLess(cal["abs_tok_s_mape"], 0.12)
        self.assertEqual(cal["anchor_provenance"], "external_vllm_ascend_pr4_910c")
        self.assertEqual(cal["max_capture_bs"], 16)
        self.assertEqual(cal["capture_sizes"], [1, 2, 4, 8, 12, 16])
        self.assertAlmostEqual(cal["graph_memory_gb"], 0.22, places=3)

        # Violating sparse_pipeline=False / lookahead=0 / mode=0 falls back to eager (~2x slower).
        topo1 = ascend_a3_topology(num_dies=1, devices="0")
        in_graph = predict_plan_performance(
            QWEN4_35B_A3B, ASCEND_910C_A3, topo1, (("0",),),
            plan_spec="tp1-les", tp=1, dp=1, ep=0, batch_seqs=12,
            avg_prompt_tokens=800, avg_output_tokens=128, chunk_budget=8192,
            les_slots=128, les_aclgraph=True, params=ASCEND_910C_QWEN4_CALIBRATED,
        )
        bad_sparse = predict_plan_performance(
            QWEN4_35B_A3B, ASCEND_910C_A3, topo1, (("0",),),
            plan_spec="tp1-les", tp=1, dp=1, ep=0, batch_seqs=12,
            avg_prompt_tokens=800, avg_output_tokens=128, chunk_budget=8192,
            les_slots=128, les_aclgraph=True, les_sparse_pipeline=True,
            params=ASCEND_910C_QWEN4_CALIBRATED,
        )
        overflow = predict_plan_performance(
            QWEN4_35B_A3B, ASCEND_910C_A3, topo1, (("0",),),
            plan_spec="tp1-les", tp=1, dp=1, ep=0, batch_seqs=48,
            avg_prompt_tokens=800, avg_output_tokens=128, chunk_budget=8192,
            les_slots=128, les_aclgraph=True, params=ASCEND_910C_QWEN4_CALIBRATED,
        )
        self.assertEqual(in_graph.les_aclgraph_regime, "full_decode_aclgraph")
        self.assertEqual(in_graph.les_graph_cap, 16)
        self.assertEqual(bad_sparse.les_aclgraph_regime, "eager_fallback")
        self.assertEqual(overflow.les_aclgraph_regime, "capture_overflow")
        self.assertGreater(in_graph.predicted_tok_s, bad_sparse.predicted_tok_s * 1.8)

    def test_dp_les_superlinear_synergy_prefix_miss_and_graph_cap(self):
        self.assertIn("agent_9session_c32", DP_LES_SYNERGY_SILICON_ANCHORS)
        syn = evaluate_dp_les_synergy(QWEN4_35B_A3B, ASCEND_910C_A3, ASCEND_910C_QWEN4_STEADY_STATE)
        self.assertEqual(syn["graph_cap"], 16)
        self.assertTrue(syn["c32"]["slack1_beats_rr"])
        self.assertTrue(syn["c32"]["slack1_beats_slack25"])
        # Superlinear synergy at c=32 == 16/Die beats linear gain at c=96 == 48/Die.
        self.assertGreater(syn["c32"]["speedup_slack1_vs_rr"], syn["c96"]["speedup_slack1_vs_rr"])
        self.assertGreater(syn["c32"]["rr_eager_frac"], syn["c32"]["sticky_slack_1_0_eager_frac"])
        self.assertEqual(syn["c96"]["regime"], "capture_overflow")
        self.assertTrue(syn["c96"]["sticky_beats_rr"])
