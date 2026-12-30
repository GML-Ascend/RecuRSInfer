import unittest

from recursinfer.level2.scheduling.joint_policy import (
    JointSchedKVPolicy,
    calibrate_joint_policy,
    generate_joint_candidates,
    pareto_frontier,
    score_joint_trial,
)


class JointPolicyTests(unittest.TestCase):
    def test_candidate_generation_prunes_below_4096_under_aclgraph(self):
        cands = generate_joint_candidates(aclgraph_full_decode=True, prefix_hit_ratio=0.4, kv_pool_blocks=56)
        self.assertTrue(cands)
        self.assertTrue(all(c.budget >= 4096 for c in cands))
        self.assertTrue(any(c.rank == "lpm" for c in cands))
        self.assertTrue(all(c.planner_wm_cap <= 0.08 for c in cands))

        # Non-ACLGraph allows 2048 candidate
        cands_eager = generate_joint_candidates(aclgraph_full_decode=False, prefix_hit_ratio=0.0)
        self.assertTrue(any(c.budget == 2048 for c in cands_eager))

    def test_joint_policy_export_to_feedback_and_env(self):
        pol = JointSchedKVPolicy(budget=8192, rank="lpm", slots=4, slack_due=300, tail_guard=256, watermark_mode="full_guard")
        fb = pol.to_feedback_candidate()
        self.assertEqual(fb["rank"], "lpm")
        self.assertEqual(fb["slots"], 4)
        self.assertEqual(fb["slack_due"], 300)
        self.assertEqual(fb["tail_guard"], 256)
        env = pol.to_bridge_env()
        self.assertEqual(env["RSI_KV_BRIDGE"], "1")
        self.assertEqual(env["RSI_KV_FULL_GUARD"], "1")
        self.assertEqual(env["RSI_ACLGRAPH_BUDGET_FLOOR"], "4096")

    def test_score_joint_trial_gates_and_pareto_frontier(self):
        base = dict(tok_s=150.0, goodput=3.8, ttft_p95_ms=3600.0, tpot_p95_ms=80.0, correct=192)
        good = dict(tok_s=164.0, goodput=4.1, ttft_p95_ms=3400.0, tpot_p95_ms=48.0, correct=192, preemptions=0, kv_usage_after=0.0, invariants_passed=True)
        bad_pre = dict(good, preemptions=1)
        bad_inv = dict(good, invariants_passed=False)

        s_good = score_joint_trial(good, base)
        self.assertTrue(s_good["passed"])
        self.assertGreater(s_good["score"], 1.05)
        self.assertEqual(score_joint_trial(bad_pre, base)["reason"], "preemption")
        self.assertEqual(score_joint_trial(bad_inv, base)["reason"], "invariant_violation")

        t_hi_tok = dict(name="8192", tok_s=194.6, goodput=4.8, ttft_p95_ms=1700.0, tpot_p95_ms=58.0, preemptions=0)
        t_lo_ttft = dict(name="4096", tok_s=158.4, goodput=4.2, ttft_p95_ms=1469.0, tpot_p95_ms=80.0, preemptions=0)
        t_dom = dict(name="1024", tok_s=95.5, goodput=2.5, ttft_p95_ms=2100.0, tpot_p95_ms=110.0, preemptions=0)
        t_pre = dict(name="preempt", tok_s=220.0, goodput=5.5, ttft_p95_ms=1000.0, tpot_p95_ms=40.0, preemptions=2)
        front = pareto_frontier([t_hi_tok, t_lo_ttft, t_dom, t_pre])
        self.assertEqual([r["name"] for r in front], ["8192", "4096"])

    def test_calibrate_joint_policy_adapts_tight_vs_wide_kv_pool(self):
        tight = calibrate_joint_policy(avg_prompt_tokens=1500, prefix_hit_ratio=0.05, kv_pool_blocks=56, hybrid_groups=6)
        wide_agent = calibrate_joint_policy(avg_prompt_tokens=2400, prefix_hit_ratio=0.65, kv_pool_blocks=256, hybrid_groups=2, long_chain_p95_decode=1024, dp_size=2)
        self.assertEqual(tight.planner_wm_cap, 0.08)
        self.assertEqual(tight.guard_reserve, 2)
        self.assertEqual(tight.rank, "fifo")
        self.assertEqual(wide_agent.rank, "lpm")
        self.assertEqual(wide_agent.tail_guard, 256)
        self.assertTrue(wide_agent.enable_subblock_checkpoint)
        self.assertEqual(wide_agent.planner_wm_cap, 0.14)


if __name__ == "__main__":
    unittest.main()
