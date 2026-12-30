from unittest import TestCase

from recursinfer.level1.distributed.prereg import (
    audit_invalid_trials,
    evaluate_prereg_rules,
    exhaustive_rule_c_power,
    gate_fragility_profile,
    gate_margins_for_report,
    reconcile_arms,
)


def _mk_report(train_gain, cold_gain=None, preemptions=0, passes=True, trials=None):
    nat = dict(
        tok_s=150.0, goodput=3.5, ttft_ms=4000.0, worst_tpot_ms=90.0, mean_ms=3400.0,
        correct=192, requests=192, preemptions=9,
    )
    trn = dict(
        tok_s=150.0 * (1.0 + train_gain), goodput=3.9 if train_gain > 0.02 else 3.4,
        ttft_ms=3600.0 if train_gain > 0.02 else 4020.0, worst_tpot_ms=33.0,
        mean_ms=3000.0, correct=192, requests=192, preemptions=preemptions,
    )
    res = dict(native=nat, train=trn)
    if cold_gain is not None:
        res["cold"] = dict(trn, tok_s=150.0 * (1.0 + cold_gain), preemptions=0)
    rep = dict(passes=passes, results=res, comparisons=dict(native=dict(speedup=1.0 + train_gain)))
    if trials is not None:
        rep["trials"] = trials
    return rep


class PreregTests(TestCase):
    def test_rule_c_evaluation_and_disagreement(self):
        # Mean >= +5% AND 2/3 pass -> Rule C PASS.
        ok = evaluate_prereg_rules(
            [dict(speedup=0.09, passed=True), dict(speedup=0.07, passed=True), dict(speedup=0.01, passed=False)]
        )
        self.assertTrue(ok["rule_a"])
        self.assertTrue(ok["rule_b"])
        self.assertTrue(ok["rule_c"])

        # Mean >= +5% via one outlier, but only 1/3 pass -> Rule A only, Rule C VETO!
        veto = evaluate_prereg_rules(
            [dict(speedup=0.14, passed=True), dict(speedup=0.03, passed=False), dict(speedup=0.03, passed=False)]
        )
        self.assertTrue(veto["rule_a"])
        self.assertFalse(veto["rule_b"])
        self.assertFalse(veto["rule_c"])
        self.assertEqual(veto["disagreement"], "A_only")

    def test_exhaustive_rule_c_power_reproduces_drain11_p33_p34_exact_counts(self):
        # Exact 11 strict DRAIN@56 gains (8/11 pass, 3 fail: 1.81%, 0.96%, 3.55%).
        gains = [0.1026, 0.0935, 0.0181, 0.1001, 0.0901, 0.0770, 0.0632, 0.0987, 0.0566, 0.0096, 0.0355]
        runs = [dict(speedup=g, passed=(g >= 0.05)) for g in gains]
        pwr = exhaustive_rule_c_power(runs, k=3, floor=0.05)
        self.assertEqual(pwr["total_tuples"], 1331)
        self.assertAlmostEqual(pwr["rule_c_rate"], 1049 / 1331, places=4)
        self.assertAlmostEqual(pwr["rule_b_rate"], 1088 / 1331, places=4)
        self.assertAlmostEqual(pwr["rule_c_veto_rate"], 72 / 1331, places=4)

    def test_gate_fragility_and_adoption_mismatch_detection(self):
        reports = {
            "r1": _mk_report(0.09, passes=True),
            "r2": _mk_report(0.0355, passes=True),  # adoption passes, tok_gain fails (like ep25 4V!)
            "r3": _mk_report(0.0625, preemptions=1, passes=True),  # preempt fails (like ep10 4G!)
        }
        gm = gate_margins_for_report(reports["r2"])
        self.assertFalse(gm["full_pass"])
        self.assertTrue(gm["adoption_vs_full_mismatch"])
        self.assertLess(gm["margins"]["tok_gain_pp"], 0.0)

        prof = gate_fragility_profile(reports)
        self.assertEqual(prof["full_pass"], 1)
        self.assertEqual(prof["adoption_pass"], 3)
        self.assertEqual(set(prof["adoption_pass_but_kpi_fails"]), {"r2", "r3"})

    def test_reconcile_arms_and_invalid_trial_audit(self):
        reports = {
            "a": _mk_report(0.09, cold_gain=0.085, trials=[dict(action="DRAIN", score=1.2), dict(action="FREE4", score=0.0)]),
            "b": _mk_report(0.07, cold_gain=0.075, trials=[dict(action="DRAIN", score=1.1)]),
            "c": _mk_report(0.06, cold_gain=0.065, trials=[dict(action="FREE4", score=1.0, preemptions=1)]),
        }
        rec = reconcile_arms(reports)
        self.assertEqual(rec["runs"], 3)
        self.assertTrue(rec["state_bias_ci_contains_zero"])
        self.assertEqual(rec["two_arm_ge_floor"], 3)

        inv = audit_invalid_trials(reports)
        self.assertEqual(inv["total_trials"], 4)
        self.assertEqual(inv["invalid_trials"], 2)
        self.assertAlmostEqual(inv["invalid_rate"], 0.5)
        self.assertEqual(inv["runs_with_invalid"], 2)
