from unittest import TestCase

from recursinfer.level2.kv.prefix_gate import (
    PrefixDPIndex,
    ShortPrefixGate,
    audit_eviction_cleanup,
    detect_fork_boundary,
    selective_split_tokens,
)


class PrefixGateTests(TestCase):
    def test_adaptive_gate_thresholds_and_memoization(self):
        gate = ShortPrefixGate(instant_min=768, low_min=512, low_hits=3, ttl_s=60.0)
        toks = list(range(1024))
        # Below low_min is always suppressed.
        self.assertFalse(gate.allow(toks, 384, request_id="r0", now=1.0))
        # Instant threshold passes immediately.
        self.assertTrue(gate.allow(toks, 768, request_id="r1", now=1.0))
        # Low-reuse 512 requires 3 distinct requests; repeated calls for same request_id do not double-count.
        self.assertFalse(gate.allow(toks, 512, request_id="r2", now=2.0))
        self.assertFalse(gate.allow(toks, 512, request_id="r2", now=2.1))
        self.assertFalse(gate.allow(toks, 512, request_id="r3", now=3.0))
        self.assertTrue(gate.allow(toks, 512, request_id="r4", now=4.0))
        self.assertEqual(gate.stats["low_suppress"], 2)
        self.assertEqual(gate.stats["low_allow"], 1)

    def test_selective_split_eliminates_cold_tail_tax(self):
        # Cold request (junction=0) with cold_tail=False runs full count without extra split.
        self.assertEqual(selective_split_tokens(0, 1280, 1280, junction=0, alignment=128, cold_tail=False), 1280)
        # Same cold request with cold_tail=True would split at 1152.
        self.assertEqual(selective_split_tokens(0, 1280, 1280, junction=0, alignment=128, cold_tail=True), 1152)
        # Shared fork at 768 stops cleanly at 768.
        self.assertEqual(selective_split_tokens(0, 1280, 1280, junction=768, alignment=128, cold_tail=False), 768)

    def test_full_grain_fork_detection(self):
        # First 6 blocks (768 tokens) match; block 7 differs at offset > 1.
        self.assertEqual(detect_fork_boundary([1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 9], unit=128), 768)
        self.assertEqual(detect_fork_boundary([1, 2], [1, 2], unit=128, tail_a=(10,), tail_b=(10,)), 0)
        self.assertEqual(detect_fork_boundary([1, 2], [1, 2], unit=128, tail_a=(10,), tail_b=(11,)), 256)

    def test_prefix_dp_routing_affinity_and_load_slack(self):
        idx = PrefixDPIndex(stride=128, min_prefix=256)
        shared = list(range(100, 100 + 768))
        dp0, depth0 = idx.select_dp(shared + [1, 2, 3], loads=[0, 0, 0, 0], now=10.0)
        self.assertEqual((dp0, depth0), (0, 0))
        # Within slack=1.0, second turn sticks to DP0.
        dp1, depth1 = idx.select_dp(shared + [4, 5, 6], loads=[1, 0, 0, 0], slack=1.0, now=11.0)
        self.assertEqual((dp1, depth1), (0, 768))
        # Exceeding slack=1.0 or kv_max spills to least loaded DP.
        dp2, depth2 = idx.select_dp(shared + [7, 8, 9], loads=[3, 0, 1, 1], slack=1.0, now=12.0)
        self.assertEqual((dp2, depth2), (1, 0))
        dp3, _ = idx.select_dp(shared + [10, 11], loads=[0, 0, 0, 0], kv_usages=[0.90, 0.90, 0.10, 0.20], kv_max=0.85, now=13.0)
        self.assertEqual(dp3, 0)  # fallback picks least-loaded rank when affinity candidates exceed kv_max

    def test_eviction_audit_helper(self):
        self.assertTrue(audit_eviction_cleanup(1, 0, None)["clean"])
        self.assertFalse(audit_eviction_cleanup(1, 1, None)["clean"])
        self.assertFalse(audit_eviction_cleanup(1, 0, 12345)["clean"])

    def test_prefix_dp_index_spillover_preserves_warm_owner(self):
        idx = PrefixDPIndex(stride=128, min_prefix=256)
        toks = list(range(512))
        # Seed rank 0 as warm owner
        r0, d0 = idx.select_dp(toks, loads=[0, 0], slack=2.0, now=1.0)
        self.assertEqual((r0, d0), (0, 0))
        # Load spillover redirects to rank 1, but must NOT clobber rank 0 as warm owner
        r1, d1 = idx.select_dp(toks, loads=[10, 0], slack=2.0, now=2.0)
        self.assertEqual((r1, d1), (1, 0))
        # When rank 0 becomes least-loaded again, it is STILL recognized as warm (hit_depth=512)
        r2, d2 = idx.select_dp(toks, loads=[0, 5], slack=2.0, now=3.0)
        self.assertEqual((r2, d2), (0, 512))
