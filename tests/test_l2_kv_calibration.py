from unittest import TestCase

from recursinfer.level2.kv.calibration import calibrate_prefix_policy, estimate_batch_prefix_overlap


class PrefixCalibrationTests(TestCase):
    def test_short_copy_workload_disables_prefix_mode(self):
        # Simulate RecuRSInfer short digit-copy (mostly ~60 tok unique prompts)
        seqs = [list(range(i * 100, i * 100 + 64)) for i in range(12)]
        cfg = calibrate_prefix_policy(seqs, block_size=1152, match_unit=128, dp_size=1)
        self.assertFalse(cfg["enable_prefix_mode"])
        self.assertEqual(cfg["stats"]["estimated_hit_ratio"], 0.0)

    def test_multiturn_agent_subblock_workload_enables_full_stack(self):
        # 4 turns sharing a 768-token system prompt + unique 128-token suffixes
        sys_prompt = list(range(1000, 1768))
        seqs = [sys_prompt + list(range(5000 + t * 200, 5000 + t * 200 + 128)) for t in range(4)]
        stats = estimate_batch_prefix_overlap(seqs, match_unit=128)
        self.assertEqual(stats["subblock_hit_count"], 3)
        self.assertGreater(stats["estimated_hit_ratio"], 0.6)

        cfg = calibrate_prefix_policy(seqs, block_size=1152, match_unit=128, dp_size=4)
        self.assertTrue(cfg["enable_prefix_mode"])
        self.assertTrue(cfg["enable_subblock_checkpoint"])
        self.assertTrue(cfg["enable_dp_prefix_route"])
        self.assertEqual((cfg["instant_min"], cfg["low_min"], cfg["low_hits"]), (768, 512, 3))

    def test_sub1k_single_replica_disables_subblock_checkpoint(self):
        # Matches Qwen4-35B-A3B TP=2 Sub-1K + MTP=3 empirical boundary (avg=896 < 1152, dp_size=1)
        sys_prompt = list(range(1000, 1768))
        seqs = [sys_prompt + list(range(5000 + t * 200, 5000 + t * 200 + 128)) for t in range(4)]
        cfg = calibrate_prefix_policy(seqs, block_size=1152, match_unit=128, dp_size=1)
        self.assertTrue(cfg["enable_prefix_mode"])
        self.assertFalse(cfg["enable_subblock_checkpoint"])
        self.assertFalse(cfg["adaptive_gate"])

    def test_calibrate_910c_chunk_budget_and_les_guardrail(self):
        seqs = [list(range(2048)) + [i] for i in range(8)]
        rec_acl = calibrate_prefix_policy(seqs, dp_size=1, aclgraph_full_decode=True, target_concurrency=16)
        self.assertGreaterEqual(rec_acl["chunk_budget"], 4096)
        self.assertEqual(rec_acl["expert_cache_slots"], 0)
        rec_les = calibrate_prefix_policy(seqs, dp_size=2, aclgraph_full_decode=False, target_concurrency=48)
        self.assertEqual(rec_les["expert_cache_slots"], 128)
        self.assertEqual(rec_les["dp_route_slack"], 2.0)
