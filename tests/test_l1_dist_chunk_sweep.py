import json
import os
import tempfile
from pathlib import Path
from unittest import TestCase, mock

from recursinfer.level1.distributed import bench, chunk_sweep
from recursinfer.level1.distributed.plan import plan as make_plan


class ChunkSweepV2Tests(TestCase):
    def test_budget_presets_and_validation(self):
        self.assertEqual(chunk_sweep.resolve_budgets(preset="legacy"), (4096, 2048, 1024, 512))
        self.assertEqual(chunk_sweep.resolve_budgets(preset="pareto"), (8192, 4096, 2048, 1024))
        self.assertIn(16384, chunk_sweep.resolve_budgets(preset="extended"))
        with self.assertRaises(ValueError):
            chunk_sweep.resolve_budgets(preset="nonexistent")
        with self.assertRaises(ValueError):
            chunk_sweep.resolve_budgets(budgets=(64,))

    def test_decompose_computes_stall_burst_and_histogram(self):
        rows = [
            dict(ttft=120.0, times_ms=[120.0, 145.0, 300.0, 520.0, 545.0, 1100.0]),
            dict(ttft=100.0, times_ms=[100.0, 120.0, 160.0, 230.0]),
        ]
        gap = chunk_sweep.decompose(rows)
        # Spans: 25 (<30), 155 (100-250), 220 (100-250), 25 (<30), 555 (>=500);
        #        20 (<30), 40 (30-60), 70 (60-100).
        self.assertEqual(gap["stall_count"], 3)
        self.assertEqual(gap["stall_burst_max"], 2)  # 155 followed immediately by 220
        self.assertEqual(gap["gap_histogram"]["<30"], 3)
        self.assertEqual(gap["gap_histogram"]["30-60"], 1)
        self.assertEqual(gap["gap_histogram"]["60-100"], 1)
        self.assertEqual(gap["gap_histogram"]["100-250"], 2)
        self.assertEqual(gap["gap_histogram"][">=500"], 1)
        self.assertEqual(sum(gap["gap_histogram"].values()), gap["pure_steps"] + gap["stall_count"])

    def test_sweep_integrates_pareto_and_restores_env(self):
        profile = {
            8192: (194.6, 1550.0, 58.2, [100.0, 122.0, 144.0]),
            4096: (158.4, 1469.5, 60.5, [100.0, 124.0, 148.0]),
            2048: (131.0, 1680.0, 64.0, [100.0, 250.0, 275.0]),
            1024: (95.5, 1920.0, 71.0, [100.0, 280.0, 460.0]),
        }

        def fake_run(root, model, devices, spec, port, wave_traces, timeout, warm_traces=()):
            b = int(os.environ["MAX_NUM_BATCHED_TOKENS"])
            tok, ttft, tpot, times = profile[b]
            waves_dir = Path(root) / "waves"
            waves_dir.mkdir(parents=True, exist_ok=True)
            (waves_dir / "w0.json").write_text(
                json.dumps(dict(label=f"{spec}-w0", rows=[dict(id=0, ttft=ttft, times_ms=times)]))
            )
            return make_plan(spec, devices), [
                dict(seconds=10.0, tok_s=tok, achieved=20, correct=16, total=16, ttft=ttft, tpot=tpot, output_hash="h")
            ]

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(bench, "run_plan", fake_run), mock.patch.dict(
            os.environ, {"MAX_NUM_BATCHED_TOKENS": "4096"}
        ):
            out = Path(tmp) / "cs"
            report = chunk_sweep.sweep(out, "m", preset="pareto", waves=1, warmup=0)
            self.assertEqual(os.environ["MAX_NUM_BATCHED_TOKENS"], "4096")
            md = (out / "report.md").read_text()

        analysis = report["analysis"]
        self.assertEqual(analysis["degraded_budgets"], [1024, 2048])
        self.assertEqual(analysis["throughput_optimal"], 8192)
        self.assertEqual(analysis["ttft_optimal"], 4096)
        self.assertIn("Pareto 前沿", md)
        self.assertIn("aclgraph_degraded", md)
