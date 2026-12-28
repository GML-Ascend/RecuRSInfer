from unittest import TestCase

from recursinfer.level2.kv.policy_space import KVPolicy, candidate_kv_policies, score_kv_trial


class KVPolicySpaceTests(TestCase):
    def test_pruning_short_vs_agent_workloads(self):
        short_cands = candidate_kv_policies({"enable_prefix_mode": False}, dp_size=1)
        self.assertEqual(len(short_cands), 1)
        self.assertFalse(short_cands[0].enable_prefix_mode)

        agent_cands = candidate_kv_policies(
            {
                "enable_prefix_mode": True,
                "enable_subblock_checkpoint": False,
                "instant_min": 768,
                "low_min": 512,
                "low_hits": 3,
                "dp_route_slack": 1.5,
            },
            dp_size=4,
        )
        self.assertGreaterEqual(len(agent_cands), 4)
        self.assertTrue(agent_cands[0].enable_prefix_mode)
        self.assertFalse(agent_cands[0].enable_subblock_checkpoint)

    def test_score_kv_trial_enforces_zero_preemption_and_scores_gain(self):
        base = {"tok_s": 102.45, "goodput": 3.172, "ttft_p95_ms": 1556.05, "correct": 190}
        win = {"tok_s": 147.65, "goodput": 4.527, "ttft_p95_ms": 1500.0, "correct": 190, "preemptions": 0}
        res = score_kv_trial(win, base)
        self.assertTrue(res["passed"])
        self.assertGreater(res["score"], 1.40)

        preempted = dict(win, preemptions=1)
        self.assertEqual(score_kv_trial(preempted, base)["score"], 0.0)
        leaked = dict(win, kv_usage_after=0.05)
        self.assertEqual(score_kv_trial(leaked, base)["score"], 0.0)
        with self.assertRaises(ValueError):
            KVPolicy(watermark_mode="invalid")

    def test_chunk_budget_and_les_slots_validation(self):
        p = KVPolicy(chunk_budget=2048, expert_cache_slots=128)
        self.assertEqual((p.chunk_budget, p.expert_cache_slots), (2048, 128))
        with self.assertRaises(ValueError):
            KVPolicy(chunk_budget=1000)  # must be 128-aligned
        with self.assertRaises(ValueError):
            KVPolicy(expert_cache_slots=-1)
