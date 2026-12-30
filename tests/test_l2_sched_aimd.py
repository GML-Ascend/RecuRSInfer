import unittest

from recursinfer.level2.scheduling.aimd import (
    ACLGraphBudgetGuard,
    AdaptiveHeadroomController,
    LESRateLimiter,
)


class AIMDAndRateLimiterTests(unittest.TestCase):
    def test_aimd_multiplicative_increase_relaxation_and_snapshot_restore(self):
        aimd = AdaptiveHeadroomController(min_headroom=0, max_headroom=10, relax_steps=4)
        # Healthy high utilization with 0 preemptions does NOT bump headroom
        self.assertEqual(aimd.observe(preemptions=0, pressure="critical"), 0)
        self.assertEqual(aimd.headroom, 0)
        # Real preemption bumps multiplicatively: 0 -> 2 -> 4
        self.assertEqual(aimd.observe(preemptions=1), 1)
        self.assertEqual(aimd.headroom, 2)
        self.assertEqual(aimd.observe(preemptions=1), 1)
        self.assertEqual(aimd.headroom, 4)

        snap = aimd.snapshot()
        restored = AdaptiveHeadroomController(min_headroom=0, max_headroom=10, relax_steps=4)
        restored.restore(snap)
        self.assertEqual(restored.headroom, 4)
        for _ in range(3):
            self.assertEqual(restored.observe(preemptions=0), 0)
        self.assertEqual(restored.observe(preemptions=0), -1)
        self.assertEqual(restored.headroom, 3)

    def test_aimd_p95_underestimation_triggers_headroom_bump(self):
        aimd = AdaptiveHeadroomController(min_headroom=0, max_headroom=10, relax_steps=8)
        for _ in range(7):
            aimd.observe(preemptions=0, predicted_peak=30, actual_used=33)
        self.assertEqual(aimd.observe(preemptions=0, predicted_peak=30, actual_used=33), 1)
        self.assertEqual(aimd.headroom, 3)

    def test_les_hysteresis_rate_limiter_smooth_damping_and_recovery(self):
        lim = LESRateLimiter(elevated=0.08, critical=0.18, hysteresis=0.02, elevated_damp=0.5)
        seqs, damped, throt = lim.apply(16, running=4, miss_rate=0.04)
        self.assertEqual((seqs, damped, throt), (16, False, False))

        # Elevated (0.10) damps headroom 12 -> 6 => seqs=10
        seqs, damped, throt = lim.apply(16, running=4, miss_rate=0.10)
        self.assertEqual(seqs, 10)
        self.assertTrue(damped)
        self.assertFalse(throt)

        # Hysteresis deadband: 0.07 stays elevated (must drop < 0.08 - 0.02 = 0.06)
        self.assertEqual(lim.update(0.07), "elevated")
        self.assertEqual(lim.update(0.05), "normal")

        # Critical (>= 0.18) hard throttles to running=4
        seqs, damped, throt = lim.apply(16, running=4, miss_rate=0.22)
        self.assertEqual((seqs, damped, throt), (4, False, True))
        # Recovery hysteresis: 0.17 stays critical (< 0.16 drops to elevated)
        self.assertEqual(lim.update(0.17), "critical")
        self.assertEqual(lim.update(0.14), "elevated")

    def test_aclgraph_budget_guard_clamps_and_tracks_decode_ratio(self):
        guard = ACLGraphBudgetGuard(floor=4096)
        self.assertEqual(guard.clamp(8192, 2048), (4096, True))
        self.assertEqual(guard.clamp(8192, 8192), (8192, False))
        # Never exceeds policy ceiling
        self.assertEqual(guard.clamp(2048, 1024), (2048, True))
        self.assertEqual(guard.clamps, 2)

        guard.observe_step([1, 1, 1])
        guard.observe_step([1, 1, 1])
        guard.observe_step([1, 512])
        self.assertAlmostEqual(guard.aclgraph_decode_ratio, 0.6667, places=4)


if __name__ == "__main__":
    unittest.main()
