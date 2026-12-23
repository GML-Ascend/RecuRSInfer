from unittest import TestCase

from recursinfer.level1.distributed import rsi_bench


def fake_verified(gain=0.10):
    native = dict(
        tok_s=100.0, goodput=5.0, ttft_ms=200.0, worst_tpot_ms=50.0, mean_ms=1500.0,
        correct=188, requests=192, preemptions=None,
    )
    arm = dict(
        tok_s=100.0 * (1.0 + gain), goodput=5.5, ttft_ms=190.0, worst_tpot_ms=48.0,
        mean_ms=1400.0, correct=189, requests=192, preemptions=0,
    )
    return dict(
        passes=True,
        plan={"spec": "tp2"},
        results=dict(native=native, frozen=dict(arm), cold=dict(arm), train=arm),
    )


class BenchTests(TestCase):
    def test_gates_pass_and_fail(self):
        verdict = rsi_bench.gates(fake_verified(0.10))
        self.assertTrue(verdict["passed"])
        self.assertTrue(all(verdict["checks"].values()))
        weak = fake_verified(0.01)
        verdict = rsi_bench.gates(weak)
        self.assertFalse(verdict["passed"])
        self.assertFalse(verdict["checks"]["tok_gain"])
        weak["results"]["train"]["preemptions"] = 3
        self.assertFalse(rsi_bench.gates(weak)["checks"]["no_preemption"])

    def test_markdown_contains_table(self):
        verified = fake_verified(0.10)
        text = rsi_bench.markdown(verified, rsi_bench.gates(verified))
        self.assertIn("| native |", text)
        self.assertIn("| train |", text)
        self.assertIn("+10.00%", text)
        self.assertIn("KPI gates:", text)

class PlanGuardTests(TestCase):
    def test_rejects_multi_scheduler_plan_before_any_work(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "rsi"
            with self.assertRaises(ValueError):
                rsi_bench.bench(out, model="m", plans=("dp2-ep2",))
            self.assertFalse(out.exists())

class GraphFlagTests(TestCase):
    def test_accepts_either_prefix_caching_flag_spelling(self):
        import json
        from recursinfer.level1.graph.execution import validate_execution

        cfg = json.dumps(
            dict(mode=0, cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[1, 2, 4, 8, 12, 16])
        )
        base = ["--compilation-config", cfg, "--no-async-scheduling"]
        obj = dict(active=True, proof=["proof"])
        validate_execution(base + ["--no-enable-prefix-caching"], obj)
        validate_execution(base + ["--disable-prefix-caching"], obj)
        with self.assertRaises(ValueError):
            validate_execution(base, obj)
