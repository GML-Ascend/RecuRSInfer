import unittest

from recursinfer.level2.kv.admission_guard import FullPromptAdmissionGuard
from recursinfer.level2.scheduling.hybrid_guard import (
    HybridKVAdmissionGuard,
    compute_cow_guard,
    predict_chunk_stalls,
    to_group_specs,
)


class HybridGuardTests(unittest.TestCase):
    def test_qwen4_six_group_hybrid_guard_catches_ring_and_mamba_blocks(self):
        qwen4_sizes = (None, 1152, 12288, 12288, 12288, 12288)
        specs = to_group_specs(qwen4_sizes)
        self.assertFalse(specs[0].prefix_cacheable)
        self.assertEqual(specs[0].fixed_blocks, 1)
        self.assertEqual(len(specs), 6)

        single = FullPromptAdmissionGuard(block_size=1152, min_free_reserve=4, p90_decode_tokens=64)
        hybrid = HybridKVAdmissionGuard(sizes=qwen4_sizes, min_free_reserve=4, p90_decode_tokens=64)
        # Single-group thinks 1200 tok needs 2 blocks (2+4<=10 -> admits);
        # Hybrid knows Qwen4 needs 1(ring)+2(attn)+4(mamba)=7 blocks (7+4>10 -> defers).
        s_admit, _ = single.select_admissions(10, [(1200, 1200)], [(1200, 0)])
        h_admit, h_defer = hybrid.select_admissions(10, [(1200, 1200)], [(1200, 0)])
        self.assertEqual(s_admit, [0])
        self.assertEqual(h_admit, [])
        self.assertEqual(h_defer, [0])

    def test_shared_prefix_hybrid_guard_unlocks_multi_turn_agent_batch(self):
        qwen4_sizes = (None, 1152, 12288, 12288, 12288, 12288)
        guard = HybridKVAdmissionGuard(sizes=qwen4_sizes, min_free_reserve=2, p90_decode_tokens=64)
        # 1 running (2400 computed) + 2 waiting (2400 uncomputed) sharing 2304-tok prefix.
        # Unshared extra: 8 + 8 = 16 blocks (+ reserve 2 = 18 > free=15 -> only 1 admitted).
        # Shared extra: saves 2 attn blocks per sharer (4 saved) -> 16 - 4 = 12 (+ 2 = 14 <= 15 -> both admitted!).
        u_admit, _ = guard.select_admissions(15, [(2400, 2400)], [(2400, 0), (2400, 0)])
        s_admit, _ = guard.select_admissions_shared(
            15,
            [(2400, 2400)],
            [(2400, 0), (2400, 0)],
            prefix_groups=[(2304, (0, 1, 2))],
            cow_guard=0,
        )
        self.assertEqual(len(u_admit), 1)
        self.assertEqual(len(s_admit), 2)

    def test_compute_cow_guard_distinguishes_full_block_vs_subblock(self):
        # 1152 and 2304 are exact block boundaries -> 0 sub-block CoW tax
        self.assertEqual(compute_cow_guard([1152, 2304], block_size=1152, subblock_min=512), (0, 0))
        # 640 and 1792 (1792 % 1152 = 640 >= 512) trigger dynamic CoW guard
        self.assertEqual(compute_cow_guard([640, 1792], block_size=1152, subblock_min=512), (2, 2))
        # Capped at max_dynamic=4 + base=1 -> 5
        self.assertEqual(
            compute_cow_guard([640] * 10, block_size=1152, subblock_min=512, base_cow_guard=1, max_dynamic=4),
            (5, 10),
        )

    def test_predict_chunk_stalls_flags_aclgraph_dominated_small_budgets(self):
        hi = predict_chunk_stalls([3500, 3500], budget=8192, running_decodes=8)
        lo = predict_chunk_stalls([3500, 3500], budget=1024, running_decodes=8)
        self.assertEqual(hi["mixed_steps"], 1)
        self.assertFalse(hi["aclgraph_dominated"])
        self.assertGreater(lo["mixed_steps"], hi["mixed_steps"])
        self.assertTrue(lo["aclgraph_dominated"])
        self.assertGreater(lo["decode_stall_req_ms"], hi["decode_stall_req_ms"])


if __name__ == "__main__":
    unittest.main()
