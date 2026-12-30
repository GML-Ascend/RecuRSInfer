from unittest import TestCase

from recursinfer.level1.distributed.stats import (
    bootstrap_mean_ci,
    detect_series_drift,
    holm_bonferroni,
    leave_one_out_means,
    mean_threshold_power,
    normal_cdf,
    normal_ppf,
    power_curve,
    required_runs_for_power,
    spearman_corr,
    wilcoxon_signed_rank,
)


class StatsEngineTests(TestCase):
    def test_normal_cdf_ppf_roundtrip(self):
        for p in (0.01, 0.025, 0.05, 0.5, 0.8, 0.95, 0.975, 0.99):
            z = normal_ppf(p)
            self.assertAlmostEqual(normal_cdf(z), p, places=6)

    def test_bootstrap_and_loo_on_drain11_silicon_gains(self):
        # Exact 11 strict DRAIN@56 Qwen4 silicon runs (mean +6.77%, sd 3.39%).
        drain11 = [0.1026, 0.0935, 0.0181, 0.1001, 0.0901, 0.0770, 0.0632, 0.0987, 0.0566, 0.0096, 0.0355]
        boot = bootstrap_mean_ci(drain11, n_resamples=2000, threshold=0.05, seed=42)
        self.assertAlmostEqual(boot["mean"], 0.067727, places=4)
        self.assertGreater(boot["pct_lo"], 0.045)
        self.assertGreater(boot["prob_ge_threshold"], 0.95)
        # Deterministic with fixed seed.
        self.assertEqual(boot, bootstrap_mean_ci(drain11, n_resamples=2000, threshold=0.05, seed=42))

        loo = leave_one_out_means(drain11, threshold=0.05)
        self.assertTrue(loo["all_ge_threshold"])
        self.assertGreater(loo["min_loo_mean"], 0.06)

    def test_wilcoxon_holm_and_spearman(self):
        w = wilcoxon_signed_rank([0.10, 0.09, 0.08, 0.07, 0.06, 0.05, 0.04, 0.03])
        self.assertTrue(w["exact"])
        self.assertAlmostEqual(w["p_one_sided"], 1.0 / 256.0, places=6)

        hb = holm_bonferroni([0.005, 0.03, 0.20], alpha=0.05)
        self.assertTrue(hb[0]["reject"])
        self.assertFalse(hb[1]["reject"])  # 0.03 * 2 = 0.06 > 0.05
        self.assertFalse(hb[2]["reject"])

        self.assertAlmostEqual(spearman_corr([1, 2, 3, 4], [10, 20, 30, 40]), 1.0, places=6)
        self.assertAlmostEqual(spearman_corr([1, 2, 3, 4], [40, 30, 20, 10]), -1.0, places=6)

    def test_power_curve_matches_p33_preregistration_math(self):
        # P33: mu=6.77%, sigma=3.39%, floor=5.0% -> n=3 power ~0.817, 80% power requires n=3.
        p3 = mean_threshold_power(0.0677, 0.0339, 3, floor=0.05)
        self.assertGreater(p3, 0.80)
        self.assertEqual(required_runs_for_power(0.0677, 0.0339, 0.80, floor=0.05), 3)
        self.assertEqual(required_runs_for_power(0.0856, 0.0339, 0.80, floor=0.05), 1)
        self.assertIsNone(required_runs_for_power(0.04, 0.0339, 0.80, floor=0.05))
        curve = power_curve(0.0677, 0.0339, ns=(1, 3, 7))
        self.assertLess(curve[0]["power"], curve[1]["power"])
        self.assertLess(curve[1]["power"], curve[2]["power"])

    def test_mann_kendall_drift_detector(self):
        down = detect_series_drift([10.0, 9.2, 8.5, 7.9, 7.1, 6.2, 5.5, 4.8])
        self.assertTrue(down["drift_detected"])
        self.assertEqual(down["direction"], "down")
        self.assertLess(down["slope"], 0.0)

        flat = detect_series_drift([6.1, 6.4, 5.9, 6.2, 6.0, 6.3, 5.8, 6.2])
        self.assertFalse(flat["drift_detected"])
        self.assertEqual(flat["direction"], "none")
