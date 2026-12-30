import unittest

from recursinfer.level1.kv.layout import GroupSpec, shared_prefix_savings
from recursinfer.level2.scheduling.prefix_tree import (
    DualEMAPrefixIndex,
    TinyLFUSketch,
    chunk_hashes,
    cluster_by_prefix_affinity,
    decompose_shared_prefix_groups,
    decompose_shared_prefix_groups_hashes,
    detect_shared_junctions,
)


class PrefixTreeTests(unittest.TestCase):
    def test_different_length_prompts_extract_exact_shared_prefix(self):
        shared = list(range(1, 2305))
        p0 = shared + list(range(10_000, 10_096))  # 2400 tokens
        p1 = shared + list(range(20_000, 21_496))  # 3800 tokens
        self.assertEqual(decompose_shared_prefix_groups([p0, p1], unit=128), [(2304, (0, 1))])

    def test_three_level_nested_tree_zero_double_counting_invariant(self):
        sys_p = list(range(1, 1153))          # 1152 tokens = 9 chunks
        ag_a = list(range(10_001, 11_153))    # 1152 extra tokens = 9 chunks
        ag_b = list(range(20_001, 20_641))    # 640 extra tokens = 5 chunks
        seqs = [
            sys_p + ag_a + list(range(30_000, 30_300)),
            sys_p + ag_a + list(range(40_000, 40_500)),
            sys_p + ag_b + list(range(50_000, 50_200)),
            sys_p + ag_b + list(range(60_000, 60_400)),
        ]
        groups = decompose_shared_prefix_groups(seqs, unit=128)
        self.assertEqual(len(groups), 3)
        self.assertIn((1152, (0, 1, 2, 3)), groups)
        self.assertIn((1152, (0, 1)), groups)
        self.assertIn((640, (2, 3)), groups)

        specs_128 = (GroupSpec(block_size=128, kind="attention", prefix_cacheable=True),)
        saved = sum(shared_prefix_savings(specs_128, d, len(m)) for d, m in groups)
        self.assertEqual(saved, 9 * 3 + 9 + 5)

    def test_tinylfu_sketch_increment_and_halving(self):
        sketch = TinyLFUSketch(width=64, reset_threshold=64)
        h_hot = chunk_hashes(list(range(1, 258)), unit=128)[0]
        for _ in range(10):
            sketch.increment(h_hot)
        self.assertEqual(sketch.estimate(h_hot), 10)
        sketch.halve()
        self.assertEqual(sketch.estimate(h_hot), 5)
        self.assertEqual(sketch.resets, 1)

    def test_dual_ema_two_pass_eviction_protects_hot_prefixes(self):
        idx = DualEMAPrefixIndex(unit=128, ttl_s=120.0, max_entries=64, protect_hits=3)
        hot = list(range(1, 258))    # 2 chunks (256 tokens)
        cold = list(range(9001, 9258))
        for t in range(4):
            idx.record(hot, now=10.0 + t)
        idx.record(cold, now=14.0)
        # Evicting 50% (2 of 4 chunks) must evict unprotected cold chunks first!
        removed = idx.evict_oldest_fraction(0.5)
        self.assertEqual(removed, 2)
        self.assertEqual(idx.match_depth(hot, now=15.0), 256)
        self.assertEqual(idx.match_depth(cold, now=15.0), 0)

    def test_detect_shared_junctions_and_prefix_affinity_clustering(self):
        shared_a = list(range(1, 641))  # 640 tokens
        shared_b = list(range(5001, 5641))
        seqs = [
            shared_a + list(range(100, 200)),
            shared_b + list(range(200, 300)),
            shared_a + list(range(300, 400)),
            shared_b + list(range(400, 500)),
        ]
        junctions = detect_shared_junctions(seqs, unit=128, min_junction=512)
        self.assertEqual(junctions, {0: 640, 1: 640, 2: 640, 3: 640})
        groups = decompose_shared_prefix_groups(seqs, unit=128)
        clustered = cluster_by_prefix_affinity([0, 1, 2, 3], groups, live_count=0, pinned_prefix_count=0)
        self.assertEqual(clustered, [0, 2, 1, 3])
        # Pinned urgent head stays untouched
        pinned = cluster_by_prefix_affinity([3, 0, 1, 2], groups, live_count=0, pinned_prefix_count=1)
        self.assertEqual(pinned, [3, 0, 2, 1])

    def test_hash_based_helpers_match_token_based_apis(self):
        sys_p = list(range(1, 1153))
        ag_a = list(range(10_001, 11_153))
        seqs = [
            sys_p + ag_a + list(range(30_000, 30_200)),
            sys_p + ag_a + list(range(40_000, 40_300)),
            sys_p + list(range(50_000, 50_200)),
            [],
        ]
        precomputed = [chunk_hashes(s, unit=128) for s in seqs]
        self.assertEqual(
            decompose_shared_prefix_groups_hashes(precomputed, unit=128),
            decompose_shared_prefix_groups(seqs, unit=128),
        )

        idx_tok = DualEMAPrefixIndex(unit=128, ttl_s=120.0)
        idx_hash = DualEMAPrefixIndex(unit=128, ttl_s=120.0)
        self.assertEqual(idx_tok.record(seqs[0], now=10.0), idx_hash.record_hashes(precomputed[0], now=10.0))
        self.assertEqual(
            idx_tok.match_info(seqs[1], now=11.0),
            idx_hash.match_info_hashes(precomputed[1], now=11.0),
        )
        self.assertEqual(idx_hash.match_info_hashes([], now=11.0), (0, 0.0))
        self.assertEqual(idx_hash.record_hashes([], now=11.0), 0)


if __name__ == "__main__":
    unittest.main()
