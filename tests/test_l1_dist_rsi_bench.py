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
    def test_dp2_plan_is_accepted_and_measured_like_dp1(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        verified = dict(
            passes=True,
            results=dict(
                native=dict(
                    tok_s=100.0, goodput=5.0, ttft_ms=200.0, worst_tpot_ms=50.0,
                    mean_ms=1500.0, correct=188, requests=192, preemptions=None,
                ),
                train=dict(
                    tok_s=110.0, goodput=5.5, ttft_ms=190.0, worst_tpot_ms=48.0,
                    mean_ms=1400.0, correct=189, requests=192, preemptions=0,
                ),
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "rsi"
            with patch.object(rsi_bench, "experience_run", return_value=verified) as run:
                summary = rsi_bench.bench(
                    out, model="m", plans=("dp2-ep2",), rounds=4, test_batches=4
                )
            self.assertTrue(summary["passed"])
            self.assertEqual(run.call_count, 1)
            self.assertEqual(run.call_args.kwargs["episode"], 1)
            self.assertEqual(run.call_args.kwargs["devices"], "0,1")
            self.assertTrue((out / "plan-dp2-ep2" / "report.json").is_file())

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


class MixedWorkloadTests(TestCase):
    def test_mixed_trace_shape_and_slo(self):
        import os
        from unittest.mock import patch

        from recursinfer.experience_io import trace

        with patch.dict(os.environ, {"RSI_WORKLOAD": "mixed"}):
            rows = trace(20000100)
            self.assertEqual(rows, trace(20000100))
        self.assertEqual(len(rows), 24)
        self.assertEqual([r["id"] for r in rows], list(range(24)))
        self.assertEqual({tuple(r["slo"]) for r in rows}, {(3000, 120), (9000, 500)})
        self.assertEqual(sum(r["max_tokens"] == 64 for r in rows), 8)
        self.assertTrue(all(r["at_ms"] >= 0 for r in rows))
        self.assertTrue(all(len(r["prompt"]) > 2000 for r in rows[:12]))

    def test_summary_uses_row_slo(self):
        from recursinfer.replay import summary

        rows = [
            dict(end_ms=1000, correct=True, ttft=50, tpot=10, slo=[100, 20], ids=[1, 2]),
            dict(end_ms=1000, correct=True, ttft=500, tpot=10, slo=[100, 20], ids=[1, 2]),
        ]
        result = summary(rows, (6000, 700))
        self.assertEqual(result["achieved"], 1)
        self.assertEqual(result["total"], 2)


class ChunkSweepTests(TestCase):
    def test_decompose_splits_pure_steps_and_stalls(self):
        from recursinfer.level1.distributed import chunk_sweep

        rows = [
            dict(ttft=100.0, times_ms=[100.0, 122.0, 144.0, 300.0, 322.0]),
            dict(ttft=120.0, times_ms=[120.0, 142.0, 164.0, 186.0, 208.0]),
        ]
        gap = chunk_sweep.decompose(rows)
        self.assertEqual(gap["stall_count"], 1)
        self.assertAlmostEqual(gap["stall_max"], 156.0)
        self.assertAlmostEqual(gap["stall_share"], 156.0 / (156.0 + 7 * 22.0))
        self.assertEqual(gap["pure_steps"], 7)
        self.assertAlmostEqual(gap["pure_median"], 22.0)
        self.assertEqual(gap["ttft_p50"], 100.0)
        self.assertEqual(gap["ttft_p95"], 120.0)

    def test_wave_rows_skips_warmup_waves(self):
        import json
        import tempfile
        from pathlib import Path

        from recursinfer.level1.distributed import chunk_sweep

        with tempfile.TemporaryDirectory() as tmp:
            waves = Path(tmp) / "waves"
            waves.mkdir()
            (waves / "a.json").write_text(json.dumps(dict(label="dp2-ep2-warm0", rows=[dict(id=0)])))
            (waves / "b.json").write_text(json.dumps(dict(label="dp2-ep2-w0", rows=[dict(id=1), dict(id=2)])))
            self.assertEqual([r["id"] for r in chunk_sweep.wave_rows(tmp)], [1, 2])
            self.assertEqual(
                chunk_sweep.summarise(
                    [dict(seconds=1.0, tok_s=10.0, achieved=1, correct=1, total=1, ttft=90.0, tpot=20.0,
                          output_hash="h")],
                    [dict(ttft=100.0, times_ms=[100.0, 122.0, 144.0])],
                )["gaps"]["pure_median"],
                22.0,
            )

    def test_markdown_lists_each_budget(self):
        from recursinfer.level1.distributed import chunk_sweep

        report = dict(
            plan="dp2-ep2", devices="0,1", waves=1, failures=[],
            results=[dict(budget=4096, tok_s=100.0, goodput=3.0, ttft_ms=1000.0, tpot_ms=80.0,
                          correct=16, total=16,
                          gaps=dict(pure_median=22.0, stall_count=3, stall_mean=150.0, stall_share=0.2))],
        )
        text = chunk_sweep.markdown(report)
        self.assertIn("| 4096 | 100.00 |", text)
        self.assertIn("dp2-ep2", text)


class PreflightAndAlgebraTests(TestCase):
    def test_preflight_check_validates_paths_plans_and_ports(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "model"
            model_dir.mkdir()
            ok = rsi_bench.preflight_check(Path(tmp) / "fresh_out", model_dir, plans=("tp2", "dp2-ep2"))
            self.assertTrue(ok["ok"])
            bad = rsi_bench.preflight_check(
                model_dir, Path(tmp) / "missing", plans=("tp4",), port=80, rounds=0, test_batches=6
            )
            self.assertFalse(bad["ok"])
            self.assertGreaterEqual(len(bad["errors"]), 5)
            self.assertTrue(any("multiple of 4" in e for e in bad["errors"]))

    def test_verify_report_algebra_catches_leakage_and_mismatch(self):
        rep = fake_verified(0.10)
        rep["comparisons"] = dict(native=dict(speedup=1.10))
        rep["batches"] = dict(
            native=[dict(tok_s=100.0, seconds=10.0)],
            train=[dict(tok_s=110.0, seconds=10.0)],
        )
        rep["train_seeds"] = [1, 2, 3]
        rep["test_seeds"] = [10, 11]
        v = rsi_bench.gates(rep)
        ok = rsi_bench.verify_report_algebra(rep, v)
        self.assertTrue(ok["ok"])

        # Seed leakage triggers algebraic failure.
        leaked = dict(rep, test_seeds=[3, 11])
        self.assertFalse(rsi_bench.verify_report_algebra(leaked, v)["checks"]["zero_seed_leakage"])
        # Corrupt verdict fails verdict_matches.
        bad_v = dict(v, passed=False)
        self.assertFalse(rsi_bench.verify_report_algebra(rep, bad_v)["checks"]["verdict_matches"])
