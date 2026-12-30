from unittest import TestCase

from recursinfer.level2.kv.admission_guard import FullPromptAdmissionGuard


class FullPromptAdmissionGuardTests(TestCase):
    def test_defers_excess_long_chunked_prefills_but_admits_hot_short_turns(self):
        guard = FullPromptAdmissionGuard(block_size=1152, decode_reserve_per_req=2, min_free_reserve=4)
        running = [(14336, 4096), (14336, 4096)]
        waiting = [(14336, 0), (2432, 2304)]
        admit, defer = guard.select_admissions(free_blocks=30, running=running, waiting=waiting)
        self.assertEqual(admit, [1])
        self.assertEqual(defer, [0])

    def test_deadlock_free_when_running_is_empty(self):
        guard = FullPromptAdmissionGuard(block_size=1152, decode_reserve_per_req=2, min_free_reserve=4)
        admit, defer = guard.select_admissions(free_blocks=5, running=[], waiting=[(14336, 0), (14336, 0)])
        self.assertEqual(admit, [0])
        self.assertEqual(defer, [1])

    def test_forecast_mode_avoids_over_reserving_large_blocks(self):
        # On Qwen4 (block_size=1152), 4 decoding requests at 2432 tokens with p90=128 stay within
        # ceil(2560/1152)=3 blocks (0 extra blocks!), whereas static reserve=3 would hold 12 blocks.
        static_g = FullPromptAdmissionGuard(block_size=1152, decode_reserve_per_req=3, min_free_reserve=4)
        forecast_g = FullPromptAdmissionGuard(block_size=1152, min_free_reserve=4, p90_decode_tokens=128)
        running = [(2432, 2432)] * 4
        waiting = [(14336, 0)]  # needs 13 blocks
        # With 20 free blocks: static needs 0 + 13 + (5*3+4)=32 > 20 (deferred);
        # forecast needs 0 + 13 + 4 = 17 <= 20 (admitted safely!).
        self.assertEqual(static_g.select_admissions(20, running, waiting), ([], [0]))
        self.assertEqual(forecast_g.select_admissions(20, running, waiting), ([0], []))

    def test_hybrid_qwen4_sizes_accounts_for_ring_and_mamba(self):
        qwen4_sizes = (None, 1152, 12288, 12288, 12288, 12288)
        hybrid = FullPromptAdmissionGuard(sizes=qwen4_sizes, min_free_reserve=4, p90_decode_tokens=64)
        single = FullPromptAdmissionGuard(block_size=1152, min_free_reserve=4, p90_decode_tokens=64)
        # Fresh 2400-token prompt needs 1 Ring + 3 Attn + 4 Mamba = 8 blocks vs 3 single-group blocks
        self.assertEqual(hybrid.forecast_extra_blocks(2400, 0), 8)
        self.assertEqual(single.forecast_extra_blocks(2400, 0), 3)
        # With 11 free blocks and 1 active request (0 extra), single admits but hybrid defers (8+4 > 11)
        admit_s, _ = single.select_admissions(11, running=[(1000, 1000)], waiting=[(2400, 0)])
        admit_h, defer_h = hybrid.select_admissions(11, running=[(1000, 1000)], waiting=[(2400, 0)])
        self.assertEqual(admit_s, [0])
        self.assertEqual(admit_h, [])
        self.assertEqual(defer_h, [0])
