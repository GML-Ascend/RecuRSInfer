import tempfile
import unittest
from pathlib import Path

from recursinfer.level2.kv.experience_bank import KVExperienceBank
from recursinfer.level2.kv.policy_space import KVPolicy
from recursinfer.level3.prefix_reuse.kv_rsi_loop import KVRSILoop, les_graph_capture_sizes, policy_to_launch_config


class TestL301KVRsiLoop(unittest.TestCase):
    def _agent_batch(self):
        # 8 multi-turn requests sharing a 1024-token sub-block prefix (< 1152) with avg_prompt=1280 (>= 1152)
        shared = list(range(1, 1025))
        return [shared + [10000 + i * 300 + j for j in range(256)] for i in range(8)]

    def test_launch_config_enforces_mtp_prereq(self):
        pol = KVPolicy(enable_prefix_mode=True, enable_subblock_checkpoint=True)
        cfg = policy_to_launch_config(pol, block_size=1152, match_unit=128, has_speculative=True)
        self.assertIn("--enable-mamba-shared-prefix-checkpoint", cfg["cli_args"])
        self.assertEqual(cfg["env"]["Q4_FINE_J"], "1")
        with self.assertRaises(ValueError):
            policy_to_launch_config(pol, block_size=1152, match_unit=128, has_speculative=False)

    def test_prepare_candidates_filters_subblock_when_no_mtp(self):
        loop = KVRSILoop(has_speculative=False)
        cal, cands, ctx = loop.prepare_candidates(self._agent_batch())
        self.assertTrue(cal["enable_prefix_mode"])
        self.assertTrue(all(not p.enable_subblock_checkpoint for p in cands))
        self.assertEqual(len(ctx), 6)

    def test_multi_round_loop_adopts_best_and_persists_bank(self):
        baseline = {"tok_s": 102.45, "goodput": 3.173, "ttft_p95_ms": 1363.2, "correct": 192}

        def fake_eval(policy, launch_cfg):
            if policy.enable_subblock_checkpoint and policy.watermark_mode == "dynamic":
                return {"tok_s": 147.65, "goodput": 4.527, "ttft_p95_ms": 1150.0, "correct": 192, "preemptions": 0, "kv_usage_after": 0.0}
            if policy.enable_subblock_checkpoint and policy.watermark_mode == "off":
                # Simulate a preemption under high surge -> must be rejected (score=0.0)
                return {"tok_s": 150.0, "goodput": 4.6, "ttft_p95_ms": 1100.0, "correct": 192, "preemptions": 2, "kv_usage_after": 0.0}
            return {"tok_s": 135.0, "goodput": 4.1, "ttft_p95_ms": 1200.0, "correct": 192, "preemptions": 0, "kv_usage_after": 0.0}

        with tempfile.TemporaryDirectory() as td:
            bank_path = Path(td) / "kv_experience.json"
            loop = KVRSILoop(bank_path=bank_path, has_speculative=True)
            res = loop.run_rounds(self._agent_batch(), baseline, fake_eval, rounds=3)
            self.assertEqual(res["rounds_run"], 3)
            self.assertGreaterEqual(res["adopted_count"], 1)
            self.assertIsNotNone(res["incumbent"])
            self.assertTrue(res["incumbent"]["policy"]["enable_subblock_checkpoint"])
            self.assertEqual(res["incumbent"]["policy"]["watermark_mode"], "dynamic")
            self.assertAlmostEqual(res["incumbent"]["score"], 1.4339, places=3)

            reloaded = KVExperienceBank.load(bank_path)
            self.assertEqual(len(reloaded.records), 3)
            self.assertEqual(reloaded.incumbent["score"], res["incumbent"]["score"])



    def test_launch_config_isolates_aot_cache_per_subblock_mode(self):
        p_apc = KVPolicy(enable_prefix_mode=True, enable_subblock_checkpoint=False)
        p_sub = KVPolicy(enable_prefix_mode=True, enable_subblock_checkpoint=True)
        c_apc = policy_to_launch_config(p_apc, has_speculative=True, cache_root_base="/tmp/vllm_cache")
        c_sub = policy_to_launch_config(p_sub, has_speculative=True, cache_root_base="/tmp/vllm_cache")
        self.assertNotEqual(c_apc["cache_key"], c_sub["cache_key"])
        self.assertEqual(c_apc["env"]["VLLM_CACHE_ROOT"], "/tmp/vllm_cache/native_apc")
        self.assertEqual(c_sub["env"]["VLLM_CACHE_ROOT"], "/tmp/vllm_cache/subblock_on")

if __name__ == "__main__":
    unittest.main()


    def test_stage3_dp_les_aclgraph_launch_config(self):
        self.assertEqual(les_graph_capture_sizes(128, top_k=8), [1, 2, 4, 8, 12, 16])
        self.assertEqual(les_graph_capture_sizes(64, top_k=8), [1, 2, 4, 8])
        pol = KVPolicy(
            enable_prefix_mode=True,
            enable_subblock_checkpoint=False,
            dp_route_slack=1.5,
            chunk_budget=8192,
            expert_cache_slots=128,
            sched_rank="lpm",
            use_aclgraph_les=True,
        )
        cfg = policy_to_launch_config(pol, has_speculative=False)
        self.assertIn("--additional-config", cfg["cli_args"])
        self.assertIn("--compilation-config", cfg["cli_args"])
        self.assertNotIn("--enforce-eager", cfg["cli_args"])
        self.assertEqual(cfg["env"]["RSI_SCHED_RANK"], "lpm")
        self.assertEqual(cfg["env"]["RSI_EXPERT_CACHE_SLOTS"], "128")
        # Multi-replica DP2xTP1-LES candidate generation
        loop = KVRSILoop(dp_size=2, tp_size=1, les_enabled=True, has_speculative=False)
        shared = list(range(1, 2000))
        seqs = [shared + [2000 + i] for i in range(8)]
        cal, cands, ctx = loop.prepare_candidates(seqs)
        self.assertTrue(any(p.expert_cache_slots == 128 and p.use_aclgraph_les for p in cands))
        self.assertTrue(any(p.sched_rank == "lpm" for p in cands))
