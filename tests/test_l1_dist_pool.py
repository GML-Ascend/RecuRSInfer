import contextlib
import io
import json
import tempfile
from pathlib import Path
from unittest import TestCase

from recursinfer.level1.distributed import pool


def fake_arm(tok_s, goodput=3.5, ttft=4000.0, tpot=60.0, mean_ms=3400.0, preemptions=0):
    return dict(
        tok_s=tok_s, goodput=goodput, ttft_ms=ttft, worst_tpot_ms=tpot, mean_ms=mean_ms,
        correct=192, requests=192, achieved=160, seconds=48.0, preemptions=preemptions,
    )


def fake_report(gain=0.10, base=150.0, passed=True, episode=None, batches=None):
    native = fake_arm(base, preemptions=None)
    train = fake_arm(base * (1.0 + gain), goodput=3.9, ttft=3900.0, tpot=30.0, mean_ms=3200.0)
    report = dict(
        passes=passed,
        results=dict(native=native, train=train),
        comparisons=dict(native=dict(speedup=1.0 + gain, wins=8)),
    )
    if episode is not None:
        report["episode"] = episode
    if batches is not None:
        report["batches"] = batches
    return report


def fake_batches(native_tok, train_tok, native_sec=None, train_sec=None):
    native_sec = native_sec or [10.0] * len(native_tok)
    train_sec = train_sec or [10.0] * len(train_tok)
    return dict(
        native=[dict(tok_s=t, seconds=s) for t, s in zip(native_tok, native_sec)],
        train=[dict(tok_s=t, seconds=s) for t, s in zip(train_tok, train_sec)],
    )


class DescribeTests(TestCase):
    def test_t975_table(self):
        self.assertEqual(pool.t975(1), 12.706)
        self.assertEqual(pool.t975(4), 2.776)
        self.assertEqual(pool.t975(30), 2.042)
        self.assertEqual(pool.t975(200), 2.042)
        with self.assertRaises(ValueError):
            pool.t975(0)

    def test_describe_five_run_speedups(self):
        # the five DRAIN@56 runs, stored aggregate speedups:
        # +10.26%, +6.25%, +9.35%, +1.81%, +10.01%
        stats = pool.describe([0.1026, 0.0625, 0.0935, 0.0181, 0.1001])
        self.assertEqual(stats["n"], 5)
        self.assertAlmostEqual(stats["mean"], 0.0754, places=4)
        self.assertAlmostEqual(stats["sd"], 0.0358, places=4)
        self.assertAlmostEqual(stats["lo"], 0.0309, places=3)
        self.assertAlmostEqual(stats["hi"], 0.1198, places=3)

    def test_describe_single_and_empty(self):
        one = pool.describe([0.05])
        self.assertEqual(one["n"], 1)
        self.assertIsNone(one["sd"])
        self.assertIsNone(one["lo"])
        with self.assertRaises(ValueError):
            pool.describe([])

    def test_sign_p_exact(self):
        self.assertAlmostEqual(pool.sign_p(8, 8), 1.0 / 256)
        self.assertAlmostEqual(pool.sign_p(0, 8), 1.0)
        self.assertAlmostEqual(pool.sign_p(4, 8), 163.0 / 256)
        self.assertAlmostEqual(pool.sign_p(6, 8), 37.0 / 256)  # 0.1445 stored in 4K report
        with self.assertRaises(ValueError):
            pool.sign_p(9, 8)


class PoolTests(TestCase):
    def test_five_trim_reports_run_level(self):
        gains = dict(m08=0.1026, m10=0.0625, m11=0.0935, m12=0.0181, m13=0.1001)
        reports = {
            name: fake_report(gain=g, episode=i + 8, passed=g >= 0.05 or name == "m13")
            for i, (name, g) in enumerate(gains.items())
        }
        result = pool.pool(reports)
        self.assertEqual(result["total"], 5)
        self.assertEqual(result["passed"], 4)  # m12 (+2.42%) is the honest fail here
        self.assertAlmostEqual(result["run_stats"]["mean"], 0.0754, places=4)
        self.assertIsNone(result["batch_stats"])
        text = pool.markdown(result)
        self.assertIn("Run 级（n=5）", text)
        self.assertIn("+7.54%", text)
        self.assertIn("+3.09%", text)
        self.assertIn("+11.98%", text)
        self.assertIn("通过 4/5", text)
        self.assertNotIn("批级", text)

    def test_batch_level_pool(self):
        batches = fake_batches(
            [100.0, 100.0, 100.0, 100.0],
            [110.0, 105.0, 95.0, 102.0],
            native_sec=[10.0, 10.0, 10.0, 10.0],
            train_sec=[9.1, 9.52, 10.5, 9.8],
        )
        reports = dict(a=fake_report(batches=batches), b=fake_report(batches=batches))
        result = pool.pool(reports)
        self.assertEqual(result["runs"][0]["wins"], 3)
        self.assertEqual(result["runs"][0]["batches"], 4)
        for got, want in zip(result["runs"][0]["batch_ratios"], [0.10, 0.05, -0.05, 0.02]):
            self.assertAlmostEqual(got, want, places=9)
        bs = result["batch_stats"]
        self.assertEqual(bs["pairs"], 8)
        self.assertEqual(bs["wins"], 6)
        self.assertEqual(bs["runs_with_batches"], 2)
        self.assertAlmostEqual(bs["mean"], 0.03, places=9)
        self.assertAlmostEqual(bs["sign_p"], 37.0 / 256)
        self.assertLess(bs["lo"], bs["mean"])
        self.assertGreater(bs["hi"], bs["mean"])
        self.assertIn("批级（8 对，来自 2 个带 batches 的 run）", pool.markdown(result))
        self.assertAlmostEqual(result["runs"][0]["batch_mean"], 0.03, places=9)
        br = result["batch_run_stats"]
        self.assertEqual(br["n"], 2)
        self.assertAlmostEqual(br["mean"], 0.03, places=9)
        self.assertIn("逐 run 批均值 [+3.00%, +3.00%]", pool.markdown(result))

    def test_locked_action_unwraps_nested_train_dict_and_extended_markdown(self):
        rep_a = fake_report(gain=0.08, episode=8, passed=True)
        rep_a["locked"] = dict(
            train=dict(pack=10, wait=0, budget=8192, slots=8),
            cold=dict(pack=10, wait=0, budget=8192, slots=8),
        )
        rep_b = fake_report(gain=0.06, episode=9, passed=True)
        rep_b["locked"] = dict(
            train=dict(pack=4, wait=0, budget=8192, slots=3),
            cold=dict(pack=10, wait=0, budget=8192, slots=8),
        )
        self.assertEqual(pool.locked_action_of(rep_a)["slots"], 8)
        filtered = pool.strict_filter(dict(a=rep_a, b=rep_b), required_action=dict(budget=8192, slots=8))
        self.assertEqual(list(filtered.keys()), ["a"])
        ext = pool.pool_extended(dict(a=rep_a, b=rep_b), n_bootstrap=300, seed=7)
        md = pool.markdown(ext)
        self.assertIn("预注册判定", md)
        self.assertIn("Bootstrap BCa 95% CI", md)
        self.assertIn("LOO 敏感度", md)

    def test_batch_run_stats_differs_from_aggregate_speedup(self):
        # aggregate speedup uses summed tokens/seconds, batch_mean weights batches equally
        batches = fake_batches(
            [100.0, 100.0, 100.0, 100.0],
            [120.0, 104.0, 104.0, 100.0],
            native_sec=[10.0, 10.0, 10.0, 10.0],
            train_sec=[10.0, 10.0, 10.0, 10.0],
        )
        report = fake_report(gain=0.07, batches=batches)  # stored aggregate = +7.00%
        result = pool.pool({"x": report})
        self.assertAlmostEqual(result["run_stats"]["mean"], 0.07, places=9)
        self.assertAlmostEqual(result["runs"][0]["batch_mean"], 0.07, places=9)
        self.assertEqual(result["batch_stats"]["pairs"], 4)
        self.assertEqual(result["batch_stats"]["wins"], 3)
        self.assertAlmostEqual(result["batch_stats"]["sign_p"], pool.sign_p(3, 4))

    def test_single_report_only(self):
        result = pool.pool({"solo": fake_report(gain=0.0626, passed=True)})
        self.assertEqual(result["run_stats"]["n"], 1)
        self.assertIsNone(result["run_stats"]["sd"])
        self.assertIn("单次运行，无 CI", pool.markdown(result))

    def test_mismatched_or_missing_batches_are_ignored(self):
        bad = fake_batches([100.0, 100.0, 100.0], [110.0, 105.0])
        self.assertEqual(pool.paired_batches(fake_report(batches=bad)), [])
        self.assertEqual(pool.paired_batches(fake_report()), [])
        trimmed = pool.pool({"x": fake_report(batches=bad)})
        self.assertIsNone(trimmed["batch_stats"])
        self.assertIsNone(trimmed["runs"][0]["wins"])

    def test_load_names_full_and_trim_reports_by_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for run in ("rsi-q4-mix-13", "rsi-q4-mix-14"):
                d = Path(tmp) / run / "plan-tp2"
                d.mkdir(parents=True)
                f = d / "report.json"
                f.write_text(json.dumps(fake_report(gain=0.10, episode=int(run[-1]))), encoding="utf-8")
                paths.append(str(f))
            trim = Path(tmp) / "rsi-q4-mix-09_report.json"
            trim.write_text(json.dumps(fake_report(gain=0.06)), encoding="utf-8")
            paths.append(str(trim))
            loaded = pool.load(paths)
            self.assertEqual(list(loaded), ["rsi-q4-mix-13", "rsi-q4-mix-14", "rsi-q4-mix-09"])
            self.assertEqual(pool.report_name(paths[0]), "rsi-q4-mix-13")
            merged = pool.pool(loaded)
            self.assertEqual(merged["run_stats"]["n"], 3)
            self.assertEqual(merged["batch_stats"], None)

    def test_cli_reads_reports_and_writes_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name, gain in (("r1", 0.10), ("r2", 0.06)):
                path = Path(tmp) / ("%s.json" % name)
                path.write_text(json.dumps(fake_report(gain=gain)), encoding="utf-8")
                paths.append(str(path))
            out_json = Path(tmp) / "pool.json"
            out_md = Path(tmp) / "pool.md"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = pool.main(paths + ["--json", str(out_json), "--md", str(out_md)])
            self.assertEqual(rc, 0)
            self.assertIn("| r1 |", buf.getvalue())
            self.assertIn("+8.00%", buf.getvalue())
            saved = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(saved["run_stats"]["n"], 2)
            self.assertIn("Run 级（n=2）", out_md.read_text(encoding="utf-8"))

    def test_strict_filter_and_pool_extended(self):
        r1 = fake_report(gain=0.09, passed=True)
        r1["locked"] = {"slots": 8, "pack": 10}
        r2 = fake_report(gain=0.07, passed=True)
        r2["locked"] = {"slots": 8, "pack": 10}
        r3 = fake_report(gain=0.06, passed=True)
        r3["locked"] = {"slots": 4, "pack": 4}
        filtered = pool.strict_filter({"r1": r1, "r2": r2, "r3": r3}, required_action={"slots": 8})
        self.assertEqual(set(filtered.keys()), {"r1", "r2"})

        ext = pool.pool_extended(filtered, n_bootstrap=500, seed=7)
        self.assertTrue(ext["prereg"]["rule_c"])
        self.assertGreater(ext["bootstrap"]["prob_ge_threshold"], 0.9)
        self.assertTrue(ext["loo"]["all_ge_threshold"])
        self.assertEqual(ext["fragility"]["full_pass"], 2)