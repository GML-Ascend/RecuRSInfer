import json
import tempfile
from pathlib import Path
from unittest import TestCase, mock

from recursinfer.level1.distributed import bench
from recursinfer.level1.distributed.plan import plan as make_plan
from recursinfer.replay import digest


def wave(seconds=10.0, tok_s=100.0, achieved=20, correct=15, ttft=100.0, tpot=10.0, key="a"):
    return dict(
        seconds=seconds, tok_s=tok_s, achieved=achieved, correct=correct, total=16,
        ttft=ttft, tpot=tpot, output_hash=digest(key),
    )


class BenchSweepTests(TestCase):
    def test_traces_are_shared_and_stable(self):
        first = bench.traces(7, waves=2)
        second = bench.traces(7, waves=2)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 2)
        for trace in first:
            self.assertEqual(len(trace), 16)
        self.assertNotEqual(first[0], first[1])

    def test_aggregate_joins_waves(self):
        stats = bench.aggregate([wave(), wave(seconds=30.0, tok_s=50.0, achieved=10, correct=16, ttft=150.0, tpot=12.0, key="b")])
        self.assertAlmostEqual(stats["seconds"], 40.0)
        self.assertAlmostEqual(stats["tok_s"], (100.0 * 10.0 + 50.0 * 30.0) / 40.0)
        self.assertAlmostEqual(stats["goodput"], 30 / 40.0)
        self.assertEqual((stats["correct"], stats["total"]), (31, 32))
        self.assertEqual((stats["ttft_ms"], stats["tpot_ms"]), (150.0, 12.0))
        self.assertEqual(stats["output_hash"], digest([digest("a"), digest("b")]))

    def test_verdict_requires_gain_and_identical_outputs(self):
        base = dict(plan="tp2", tok_s=100.0, output_hash="h")
        better = dict(plan="tp2-ep", tok_s=106.0, output_hash="h")
        result = bench.verdict([base, better])
        self.assertTrue(result["improved"])
        self.assertTrue(result["plans"][1]["passed"])
        self.assertAlmostEqual(result["plans"][1]["gain"], 0.06)
        same = bench.verdict([base, dict(better, output_hash="other")])
        self.assertFalse(same["improved"])
        small = bench.verdict([base, dict(better, tok_s=102.0)])
        self.assertFalse(small["improved"])
        alone = bench.verdict([base])
        self.assertFalse(alone["improved"])

    def test_markdown_reports_gain_and_identity(self):
        report = dict(
            model="m", devices="0,1", waves=6, plans=[dict(plan="tp2", tok_s=100.0, goodput=2.0, ttft_ms=100.0, tpot_ms=10.0, correct=96, total=96, output_hash="h"),
                                                       dict(plan="tp2-ep", tok_s=106.0, goodput=2.1, ttft_ms=90.0, tpot_ms=9.5, correct=96, total=96, output_hash="h")],
            verdict=dict(baseline="tp2", improved=True, plans=[]),
        )
        text = bench.markdown(report)
        self.assertIn("| tp2 |", text)
        self.assertIn("+6.00%", text)
        self.assertIn("一致", text)
        report["plans"][1]["output_hash"] = "other"
        self.assertIn("不同", bench.markdown(report))

    def test_verdict_accepts_non_inferior_parity(self):
        base = dict(plan="tp2", tok_s=100.0, output_hash="h")
        cand = dict(
            plan="dp2-ep2", tok_s=110.0, output_hash="other",
            parity=dict(requests=96, exact_requests=90, delta_pp=0.4, mcnemar_p=0.75, non_inferior=True),
        )
        result = bench.verdict([base, cand])
        self.assertTrue(result["improved"])
        self.assertFalse(result["plans"][1]["identical"])
        self.assertTrue(result["plans"][1]["parity"])
        degraded = dict(
            cand, parity=dict(requests=96, exact_requests=80, delta_pp=-6.0, mcnemar_p=0.01, non_inferior=False)
        )
        self.assertFalse(bench.verdict([base, degraded])["improved"])

    def test_markdown_shows_parity_detail(self):
        report = dict(
            model="m", devices="0,1", waves=6,
            plans=[dict(plan="tp2", tok_s=100.0, goodput=2.0, ttft_ms=100.0, tpot_ms=10.0, correct=87, total=96, output_hash="h"),
                   dict(plan="dp2-ep2", tok_s=110.0, goodput=2.4, ttft_ms=90.0, tpot_ms=9.5, correct=88, total=96, output_hash="o",
                        parity=dict(requests=96, exact_requests=85, delta_pp=1.04, mcnemar_p=1.0, non_inferior=True))],
            verdict=dict(baseline="tp2", improved=True, plans=[]),
        )
        text = bench.markdown(report)
        self.assertIn("非劣", text)
        self.assertIn("Δacc +1.04pp", text)

    def test_sweep_computes_parity_from_wave_receipts(self):
        def fake_run(root, model, devices, spec, port, wave_traces, timeout, warm_traces=()):
            (root / "waves").mkdir(parents=True, exist_ok=True)
            rows = []
            for index, trace in enumerate(wave_traces):
                h = digest(trace)
                reqs = []
                for row in trace:
                    wrong = spec == "dp2-ep2" and index == 0 and row["id"] == 0
                    ids = [9, 9] if wrong else [row["id"], row["id"]]
                    reqs.append(dict(id=row["id"], ids=ids, correct=not wrong))
                (root / "waves" / (h[:12] + ".json")).write_text(json.dumps(dict(trace_hash=h, rows=reqs)))
                rows.append(
                    wave(
                        seconds=10.0, tok_s=100.0 if spec == "tp2" else 110.0, achieved=20,
                        correct=16 - (1 if spec == "dp2-ep2" and index == 0 else 0),
                        ttft=100.0, tpot=10.0, key=f"{spec}-{index}",
                    )
                )
            return make_plan(spec, devices), rows

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(bench, "run_plan", fake_run), mock.patch("builtins.print"):
            out = Path(tmp) / "sweep"
            report = bench.sweep(out, "model", plans=("tp2", "dp2-ep2"), waves=6, warmup=0, timeout=5)
            markdown_text = (out / "report.md").read_text()
        cand = report["plans"][1]
        self.assertEqual(cand["parity"]["requests"], 96)
        self.assertEqual(cand["parity"]["exact_requests"], 95)
        self.assertAlmostEqual(cand["parity"]["delta_pp"], -100.0 / 96.0)
        self.assertTrue(cand["parity"]["non_inferior"])
        self.assertTrue(report["verdict"]["improved"])
        self.assertFalse(report["verdict"]["plans"][1]["identical"])
        self.assertTrue(report["verdict"]["plans"][1]["parity"])
        self.assertIn("非劣", markdown_text)

    def test_sweep_writes_report_with_mocked_run(self):
        calls = []

        def fake_run(root, model, devices, spec, port, wave_traces, timeout, warm_traces=()):
            calls.append((spec, port, len(wave_traces), len(warm_traces)))
            rows = [dict(wave(seconds=10.0, tok_s=100.0 + 10.0 * len(calls)), label=f"{spec}-w0")]
            return make_plan(spec, devices), rows

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(bench, "run_plan", fake_run):
            out = Path(tmp) / "sweep"
            with mock.patch("builtins.print"):
                report = bench.sweep(out, "model", plans=("tp2", "tp2-ep"), waves=3, timeout=5)
            self.assertTrue((out / "report.json").is_file())
            self.assertTrue((out / "report.md").is_file())
            self.assertTrue((out / "plan-tp2" / "waves.json").is_file())
            saved = json.loads((out / "report.json").read_text())
            self.assertEqual([p["plan"] for p in saved["plans"]], ["tp2", "tp2-ep"])
            self.assertEqual([c[1] for c in calls], [18861, 18863])
            self.assertEqual([c[3] for c in calls], [1, 1])  # one shared warm-up wave per plan, not counted
            self.assertEqual(saved["warmup"], 1)
            self.assertIn("chunk_budget", saved)
            self.assertEqual(report["verdict"]["baseline"], "tp2")
            self.assertTrue(report["verdict"]["improved"])
            self.assertEqual(saved["plans"][1]["degrees"], dict(tp=2, dp=1, ep=2))

    def test_sweep_survives_a_plan_that_cannot_start(self):
        def fake_run(root, model, devices, spec, port, wave_traces, timeout, warm_traces=()):
            if spec == "dp2-ep2":
                raise RuntimeError("Server failed to start. See server.log")
            return make_plan(spec, devices), [wave(tok_s=100.0)]

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(bench, "run_plan", fake_run), mock.patch("builtins.print"):
            out = Path(tmp) / "sweep"
            report = bench.sweep(out, "model", plans=("tp2", "dp2-ep2", "tp2-ep"), waves=1, timeout=5)
            saved = json.loads((out / "report.json").read_text())
            self.assertEqual([p["plan"] for p in saved["plans"]], ["tp2", "tp2-ep"])
            self.assertEqual([f["plan"] for f in saved["failures"]], ["dp2-ep2"])
            self.assertTrue((out / "plan-dp2-ep2" / "error.json").is_file())
            self.assertFalse(saved["verdict"]["improved"])
            self.assertIn("启动失败", (out / "report.md").read_text())
            self.assertEqual(report["verdict"]["baseline"], "tp2")

    def test_sweep_refuses_existing_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                bench.sweep(Path(tmp), "model")

    def test_wave_stability_detects_variance_and_drift_slope(self):
        stable = bench.wave_stability([wave(tok_s=100.0), wave(tok_s=100.0), wave(tok_s=100.0)])
        self.assertEqual(stable["cv"], 0.0)
        self.assertEqual(stable["drift_slope"], 0.0)
        drifting = bench.wave_stability([wave(tok_s=100.0), wave(tok_s=95.0), wave(tok_s=90.0)])
        self.assertLess(drifting["drift_slope"], 0.0)
        self.assertGreater(drifting["cv"], 0.0)
        self.assertAlmostEqual(drifting["drift_slope"], -5.0, places=3)

    def test_calibrate_sweep_and_pareto_attached_to_report(self):
        report = dict(
            devices="0,1",
            plans=[
                dict(plan="tp2", tok_s=81.63, ttft_ms=1409.3, tpot_ms=62.3, degrees=dict(tp=2, dp=1, ep=0)),
                dict(plan="dp2-ep2", tok_s=95.16, ttft_ms=1270.6, tpot_ms=89.0, degrees=dict(tp=1, dp=2, ep=2)),
                dict(plan="tp2-ep", tok_s=60.60, ttft_ms=1800.0, tpot_ms=95.0, degrees=dict(tp=2, dp=1, ep=2)),
            ],
        )
        cal = bench.calibrate_sweep(report)
        self.assertEqual(cal["model"], "Qwen4-35B-A3B")
        self.assertAlmostEqual(cal["spearman_rank"], 1.0, places=6)
        self.assertLess(cal["mape"], 0.06)
        self.assertEqual(len(cal["rows"]), 3)

        # Markdown renders stability CV, Pareto frontier, and comm_model calibration when present.
        full_md = bench.markdown(
            dict(
                model="m",
                devices="0,1",
                waves=4,
                warmup=1,
                plans=[
                    dict(plan="tp2", tok_s=79.36, goodput=9.92, ttft_ms=1425.0, tpot_ms=52.5, correct=64, total=64, output_hash="a", stability=dict(cv=0.0191)),
                    dict(plan="dp2-ep2", tok_s=94.58, goodput=11.64, ttft_ms=1174.1, tpot_ms=75.1, correct=64, total=64, output_hash="a", stability=dict(cv=0.0239)),
                ],
                verdict=dict(baseline="tp2", improved=True, plans=[]),
                pareto=dict(frontier=["tp2", "dp2-ep2"], knee="tp2", hypervolume_2d=0.5047),
                calibration=cal,
            )
        )
        self.assertIn("波次稳定度:", full_md)
        self.assertIn("Pareto 前沿:", full_md)
        self.assertIn("通信代价模型校准", full_md)