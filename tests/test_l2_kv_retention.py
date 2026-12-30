from unittest import TestCase

from recursinfer.level1.kv.layout import GroupSpec
from recursinfer.level2.kv.retention import DualEMATinyLFUEvictor, kv_pressure, retention_advice, shared_peak_blocks


class RetentionTests(TestCase):
    def test_shared_peak_blocks_deduplicates_agent_prefix(self):
        # Qwen4-like 6-group spec: 1 fixed circular + 5 cacheable 1152-token groups
        specs = (
            GroupSpec(8, kind="CircularBufferManager", fixed_blocks=1, prefix_cacheable=False),
            *(GroupSpec(1152, kind="attention" if i == 0 else "mamba") for i in range(5)),
        )
        # 4 concurrent Agent turns sharing a 2304-token prefix, each generating 64 tokens
        active = [(2432, 64)] * 4
        unshared = shared_peak_blocks(active, specs, prefix_groups=None)
        shared = shared_peak_blocks(active, specs, prefix_groups=[(2304, (0, 1, 2, 3))], cow_guard=4)
        # Unshared: 4 * (1 + 5*3) = 64 blocks; Shared saves 5*2*(4-1)=30 blocks -> 34 + 4 guard = 38
        self.assertEqual(unshared, 64)
        self.assertEqual(shared, 38)

    def test_pressure_and_retention_advice_tiers(self):
        self.assertEqual(kv_pressure(600, 1000), ("normal", 0.4))
        self.assertEqual(kv_pressure(200, 1000), ("elevated", 0.8))
        self.assertEqual(kv_pressure(80, 1000), ("critical", 0.92))

        normal = retention_advice(600, 1000, base_low_hits=3)
        self.assertTrue(normal.allow_subblock_checkpoint)
        self.assertEqual(normal.recommended_low_hits, 3)
        self.assertFalse(normal.evict_cold_partial_first)

        elevated = retention_advice(200, 1000, base_low_hits=3)
        self.assertTrue(elevated.allow_subblock_checkpoint)
        self.assertEqual(elevated.recommended_low_hits, 5)
        self.assertTrue(elevated.evict_cold_partial_first)

        critical = retention_advice(80, 1000, base_low_hits=3)
        self.assertFalse(critical.allow_subblock_checkpoint)
        self.assertGreaterEqual(critical.recommended_watermark_ratio, 0.12)

    def test_dual_ema_tinylfu_protects_hot_and_prefetched_keys(self):
        ev = DualEMATinyLFUEvictor()
        # Hot system prompt accessed repeatedly
        for _ in range(12):
            ev.touch("hot_sys", cost_weight=2.0)
        # One-shot cold scan requests
        ev.touch("cold_1")
        ev.touch("cold_2")
        ev.touch("prefetched_next")

        self.assertGreater(ev.score("hot_sys"), ev.score("cold_1"))
        # Two-pass protection: never evicts active or protected before unprotected cold keys
        victims = ev.select_victims(
            candidates=["hot_sys", "cold_1", "cold_2", "prefetched_next"],
            count=2,
            active={"hot_sys"},
            protected={"prefetched_next"},
        )
        self.assertEqual(set(victims), {"cold_1", "cold_2"})
