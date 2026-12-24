import unittest

from recursinfer.level2.streams.policy import calibrate, recommend


def fit(*, cost=1, ms=90, ttft=100):
    report = {
        "width": 64,
        "tokens": 24,
        "noise_pct": 1,
        "pairs": [
            {
                "native": {"e2e_ms": 100, "p95_ttft_ms": 100, "p95_tpot_ms": 2},
                "early": {"e2e_ms": ms, "p95_ttft_ms": ttft, "p95_tpot_ms": 2, "rpc_ms": cost},
            }
        ]
        * 5,
    }
    return calibrate(report, topology="TP2", prompt=44, latency_limit_pct=2)


class PolicyTest(unittest.TestCase):
    def pick(self, policy, **kwargs):
        params = {
            "topology": "TP2",
            "phase": "decode",
            "graph": 64,
            "scheduled": 64,
            "prompt": 44,
            "budget": 24,
            "ready": [(1, "v1"), (0, "v1")],
            "recent_changes": 0,
        }
        return recommend(policy, **(params | kwargs))

    def test_key_and_guards(self):
        p = fit()
        self.assertEqual(self.pick(p)["choice"], "early")
        for change in [
            {"topology": "EP"},
            {"phase": "prefill"},
            {"graph": 16},
            {"scheduled": 63},
            {"prompt": 45},
            {"budget": 25},
        ]:
            row = self.pick(p, **change)
            self.assertEqual(row["choice"], "native")
            self.assertIsNone(row["estimate"])
        for cause, params in [
            ("not_ready", {"ready": []}),
            ("not_ready", {"ready": [(1, "v1")] * 2}),
            ("version_mismatch", {"ready": [(0, "v2"), (1, "v1")]}),
            ("frequent_changes", {"recent_changes": 2}),
        ]:
            self.assertEqual(self.pick(p, **params)["reasons"], [cause])

    def test_calibration_cost_and_tail(self):
        self.assertIn("within_noise", fit(ms=98.5)["blocked"])
        self.assertIn("latency_limit", fit(ttft=102)["blocked"])
        self.assertEqual(self.pick(fit(cost=11))["choice"], "native")
        for cost in (-1, float("nan")):
            with self.assertRaises(ValueError):
                fit(cost=cost)
