from unittest import TestCase

from recursinfer.level1.distributed.pareto import (
    classify_chunk_regimes,
    dominance_report,
    dominates,
    knee_point,
    normalized_hypervolume_2d,
    pareto_frontier,
    pareto_layers,
)


class ParetoTests(TestCase):
    def test_dominance_and_layers(self):
        pts = [
            dict(budget=1024, tok_s=95.0, ttft_ms=1900.0, tpot_ms=72.0),
            dict(budget=2048, tok_s=130.0, ttft_ms=1650.0, tpot_ms=65.0),
            dict(budget=4096, tok_s=158.38, ttft_ms=1469.5, tpot_ms=60.5),
            dict(budget=8192, tok_s=194.59, ttft_ms=1550.0, tpot_ms=58.16),
        ]
        self.assertTrue(dominates(pts[2], pts[0]))
        self.assertTrue(dominates(pts[2], pts[1]))
        self.assertFalse(dominates(pts[3], pts[2]))  # 4096 has better TTFT
        self.assertFalse(dominates(pts[2], pts[3]))  # 8192 has better tok_s and TPOT

        front = pareto_frontier(pts)
        self.assertEqual([p["budget"] for p in front], [4096, 8192])

        layers = pareto_layers(pts)
        self.assertEqual(layers[0], [2, 3])
        self.assertEqual(layers[1], [1])
        self.assertEqual(layers[2], [0])

        hv = normalized_hypervolume_2d(pts, "tok_s", True, "tpot_ms", False)
        self.assertGreater(hv, 0.5)
        self.assertLessEqual(hv, 1.0)

        knee = knee_point(pts)
        self.assertIn(knee["budget"], (4096, 8192))

    def test_aclgraph_regime_classifier_flags_sub_4096_cliff(self):
        # Mirrors real Ascend 910C FULL_DECODE_ONLY ACLGraph Qwen4-35B-A3B curve.
        sweep_rows = [
            dict(budget=512, tok_s=52.0, ttft_ms=2600.0, tpot_ms=95.0),
            dict(budget=1024, tok_s=95.5, ttft_ms=1920.0, tpot_ms=71.0),
            dict(budget=2048, tok_s=131.0, ttft_ms=1680.0, tpot_ms=64.0),
            dict(budget=4096, tok_s=158.38, ttft_ms=1469.5, tpot_ms=60.5),
            dict(budget=8192, tok_s=194.59, ttft_ms=1560.0, tpot_ms=58.16),
            dict(budget=12288, tok_s=193.80, ttft_ms=1620.0, tpot_ms=58.40),
        ]
        cls = classify_chunk_regimes(sweep_rows)
        self.assertEqual(cls["degraded_budgets"], [512, 1024, 2048])
        self.assertEqual(cls["regimes"][1024], "aclgraph_degraded")
        self.assertEqual(cls["regimes"][8192], "throughput_plateau")
        self.assertIn(8192, cls["plateau_budgets"])
        self.assertIn(12288, cls["plateau_budgets"])
        self.assertEqual(cls["throughput_optimal"], 8192)
        self.assertEqual(cls["ttft_optimal"], 4096)
        self.assertEqual(cls["tpot_optimal"], 8192)
        self.assertIn(cls["recommended_budget"], (4096, 8192))

    def test_empty_and_single_point_edge_cases(self):
        self.assertEqual(dominance_report([])["frontier"], [])
        self.assertIsNone(knee_point([]))
        cls = classify_chunk_regimes([])
        self.assertIsNone(cls["recommended_budget"])
        single = [dict(budget=4096, tok_s=100.0, ttft_ms=500.0, tpot_ms=30.0)]
        self.assertEqual(classify_chunk_regimes(single)["recommended_budget"], 4096)
