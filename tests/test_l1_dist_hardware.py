from unittest import TestCase

from recursinfer.level1.distributed.hardware import (
    ASCEND_910C_A3,
    GLM_5_3_FLASH,
    QWEN4_35B_A3B,
    estimate_memory_budget,
    get_hardware,
    get_model,
    request_kv_blocks,
)


class HardwareModelTests(TestCase):
    def test_profile_lookups_and_validation(self):
        self.assertEqual(get_hardware("910c"), ASCEND_910C_A3)
        self.assertEqual(get_hardware("A3"), ASCEND_910C_A3)
        self.assertEqual(get_model("qwen4"), QWEN4_35B_A3B)
        self.assertEqual(get_model("glm-5.3-flash"), GLM_5_3_FLASH)
        with self.assertRaises(ValueError):
            get_hardware("unknown-npu")
        with self.assertRaises(ValueError):
            get_model("unknown-llm")

    def test_qwen4_six_group_hybrid_kv_block_accounting(self):
        # Short prompt (<= 1152) uses 1 attn block + 1 ring + 4 mamba = 6 hybrid slots.
        short = request_kv_blocks(QWEN4_35B_A3B, 800)
        self.assertEqual(short["attn"], 1)
        self.assertEqual(short["ring"], 1)
        self.assertEqual(short["mamba-0"], 1)
        self.assertEqual(short["total"], 6)

        # Longer sequence spanning 2 attention blocks still keeps fixed mamba/ring blocks.
        longer = request_kv_blocks(QWEN4_35B_A3B, 2000)
        self.assertEqual(longer["attn"], 2)
        self.assertEqual(longer["total"], 7)

        # GLM-5.3-Flash uses 2176-token attention blocks only.
        glm = request_kv_blocks(GLM_5_3_FLASH, 2500)
        self.assertEqual(glm["attn"], 2)
        self.assertEqual(glm["total"], 2)

    def test_hbm_feasibility_distinguishes_tp2_dp2_ep2_plain_dp2_and_les(self):
        tp2 = estimate_memory_budget(QWEN4_35B_A3B, ASCEND_910C_A3, tp=2, dp=1, ep=0)
        self.assertTrue(tp2.feasible)
        self.assertTrue(tp2.fits_hbm)
        self.assertGreater(tp2.estimated_kv_blocks, 48)

        dp2_ep2 = estimate_memory_budget(QWEN4_35B_A3B, ASCEND_910C_A3, tp=1, dp=2, ep=2)
        self.assertTrue(dp2_ep2.feasible)
        self.assertGreater(dp2_ep2.weight_gb, tp2.weight_gb)  # dense replicated on TP=1

        # Plain dp2 without EP or LES replicates full 70 GB BF16 weights on one 64 GB die -> OOM.
        plain_dp2 = estimate_memory_budget(QWEN4_35B_A3B, ASCEND_910C_A3, tp=1, dp=2, ep=0)
        self.assertFalse(plain_dp2.fits_hbm)
        self.assertFalse(plain_dp2.feasible)

        # Enabling LES offloads cold experts and restores single-die feasibility.
        dp2_les = estimate_memory_budget(
            QWEN4_35B_A3B, ASCEND_910C_A3, tp=1, dp=2, ep=0, les_slots=128
        )
        self.assertTrue(dp2_les.fits_hbm)
        self.assertTrue(dp2_les.feasible)
        self.assertGreater(dp2_les.kv_pool_gb, 4.0)

    def test_qwen4_ple_dev_shm_guard_catches_dp_shared_memory_overflow(self):
        unsafe = estimate_memory_budget(
            QWEN4_35B_A3B, ASCEND_910C_A3, tp=1, dp=2, ep=2, dp_shared_memory=True
        )
        self.assertFalse(unsafe.ple_shm_safe)
        self.assertFalse(unsafe.feasible)
        self.assertEqual(unsafe.ple_shm_required_gb, 38.0)
        self.assertTrue(any("RECURSINFER_DISABLE_DP_SHARED_MEMORY=1" in a for a in unsafe.advisories))

        safe = estimate_memory_budget(
            QWEN4_35B_A3B, ASCEND_910C_A3, tp=1, dp=2, ep=2, dp_shared_memory=False
        )
        self.assertTrue(safe.ple_shm_safe)
        self.assertTrue(safe.feasible)

    def test_kv_blocks_override_checks_headroom(self):
        ok = estimate_memory_budget(
            QWEN4_35B_A3B, ASCEND_910C_A3, tp=2, dp=1, ep=0, kv_blocks_override=56
        )
        self.assertTrue(ok.fits_hbm)
        self.assertEqual(ok.estimated_kv_blocks, 56)
        huge = estimate_memory_budget(
            QWEN4_35B_A3B, ASCEND_910C_A3, tp=2, dp=1, ep=0, kv_blocks_override=5000
        )
        self.assertFalse(huge.fits_hbm)
        self.assertLess(huge.hbm_headroom_gb, 0.0)

    def test_les_breakable_aclgraph_capture_capacity_and_multi_card_host_ram(self):
        # 128 LES slots / top-8 => max capture bs=16 => 6 FULL_DECODE_ONLY graphs (0.22 GiB).
        self.assertEqual(QWEN4_35B_A3B.les_aclgraph_max_batch(128), 16)
        self.assertEqual(QWEN4_35B_A3B.les_aclgraph_capture_sizes(128), (1, 2, 4, 8, 12, 16))
        self.assertEqual(GLM_5_3_FLASH.les_aclgraph_max_batch(128), 0)

        les_ag = estimate_memory_budget(
            QWEN4_35B_A3B, ASCEND_910C_A3, tp=1, dp=2, ep=0, les_slots=128, les_aclgraph=True
        )
        les_eager = estimate_memory_budget(
            QWEN4_35B_A3B, ASCEND_910C_A3, tp=1, dp=2, ep=0, les_slots=128, les_aclgraph=False
        )
        self.assertTrue(les_ag.feasible)
        self.assertAlmostEqual(les_ag.les_aclgraph_gb, 0.22, places=3)
        self.assertEqual(les_ag.les_aclgraph_max_bs, 16)
        self.assertEqual(les_ag.les_aclgraph_capture_sizes, (1, 2, 4, 8, 12, 16))
        self.assertAlmostEqual(les_ag.runtime_overhead_gb - les_eager.runtime_overhead_gb, 0.22, places=3)

        # 8-die (4-card) cluster scales host RAM across cards so dp8-tp1-les / dp8-ep8 are feasible.
        dp8_les = estimate_memory_budget(
            QWEN4_35B_A3B, ASCEND_910C_A3, tp=1, dp=8, ep=0, les_slots=128
        )
        self.assertTrue(dp8_les.ple_host_ram_safe)
        self.assertTrue(dp8_les.feasible)
        # Explicit tight host RAM override still catches OOM.
        tight = estimate_memory_budget(
            QWEN4_35B_A3B, ASCEND_910C_A3, tp=1, dp=8, ep=0, les_slots=128, host_ram_gb_override=128.0
        )
        self.assertFalse(tight.ple_host_ram_safe)
        self.assertFalse(tight.feasible)
