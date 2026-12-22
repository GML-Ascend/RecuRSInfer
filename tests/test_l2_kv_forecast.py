from unittest import TestCase

from recursinfer.level2.kv.forecast import (
    effective_prefill_tokens,
    remaining,
    tail_guarded_remaining,
)


class ForecastTests(TestCase):
    def test_effective_prefill_tokens(self):
        self.assertEqual(effective_prefill_tokens(2304, 1152), 1152)
        self.assertEqual(effective_prefill_tokens(1024, 1024), 1)
        self.assertEqual(effective_prefill_tokens(0, 0), 0)

    def test_tail_guarded_remaining_bounds_zero_support(self):
        # All historical samples finished by 40 tokens, but current request is at done=100.
        residuals = [(10, False), (20, False), (30, False)]
        mid, upper, support = remaining(0.0, residuals, prompt=100, done=100, limit=8192)
        self.assertEqual((mid, upper, support), (8092, 8092, 0))

        g_mid, g_upper, g_support = tail_guarded_remaining(
            0.0, residuals, prompt=100, done=100, limit=8192, fallback_horizon=256
        )
        self.assertEqual((g_mid, g_upper, g_support), (128, 256, 0))
