"""Exercise opt-in profiling and original-wave parity without a device or server."""

import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock, patch

from recursinfer.acceptance import compatible
from recursinfer.capture import capture
from recursinfer.exchange import replay_check
from recursinfer.operator_monitor import CapturePolicy, replay_inputs
from recursinfer.operator_run import run
from recursinfer.records import read
from recursinfer.replay import Policy, digest, save


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.row = {"tok_s": 100, "ttft": 100, "tpot": 10, "total": 1, "correct": 1}
        self.now = 0
        self.policy = CapturePolicy(clock=lambda: self.now, cooldown=30, consecutive=2)
        self.submit = Mock()

    def tick(self, **changes):
        return self.policy.observe("short", dict(self.row, **changes), self.submit)

    def test_load_and_cooldown(self):
        self.assertEqual(self.tick(), "new_load")
        self.assertEqual(self.tick(tok_s=80), "cooldown")
        self.assertEqual(self.policy.observe("long", self.row, self.submit), "cooldown")
        self.now = 30
        self.assertEqual(self.tick(), "stable")
        self.assertEqual(self.policy.observe("long", self.row, self.submit), "new_load")
        self.assertEqual(self.submit.call_count, 2)

    def test_same_metric_must_degrade_repeatedly(self):
        self.policy.register("short", self.row)
        self.assertEqual(self.tick(ttft=105, tok_s=95), "stable")
        self.assertEqual(self.tick(ttft=110), "watch")
        self.assertEqual(self.tick(tpot=12), "watch")
        self.assertEqual(self.tick(tok_s=80), "watch")
        self.assertEqual(self.tick(), "stable")
        self.assertEqual(self.tick(tok_s=80), "watch")
        self.assertEqual(self.tick(tok_s=80), "throughput")
        self.submit.assert_called_once()

    def test_default_latency_triggers_and_cooldown_boundary(self):
        for metric in ("ttft", "tpot"):
            with self.subTest(metric=metric):
                self.now = 0
                self.policy = CapturePolicy(clock=lambda: self.now)
                self.policy.register("short", self.row)
                bad = {metric: self.row[metric] * 1.06}
                self.assertEqual([self.tick(**bad) for _ in range(3)], ["watch", "watch", metric])
                self.now = 299
                self.assertEqual(self.tick(**bad), "cooldown")
                self.now = 300
                self.assertEqual(self.tick(**bad), "watch")

    def test_threshold_is_strict_and_metrics_do_not_combine(self):
        self.policy = CapturePolicy(clock=lambda: self.now)
        self.row["tok_s"] = 1000
        self.policy.register("short", self.row)
        for wave in [{"tok_s": 940}, {"ttft": 107}, {"tpot": 11}, {"tok_s": 940}]:
            self.assertEqual(self.tick(**wave), "watch")
        self.assertEqual(self.tick(), "stable")
        self.assertEqual(
            [self.tick(tok_s=x) for x in [950, 940, 930, 945]],
            ["stable", "watch", "watch", "throughput"],
        )
        self.submit.assert_called_once()

    def test_invalid_metrics_and_failed_capture(self):
        for bad in [0, -1, float("nan")]:
            with self.assertRaises(ValueError):
                self.tick(tpot=bad)
        self.submit.side_effect = RuntimeError()
        with self.assertRaises(RuntimeError):
            self.tick()
        self.submit.side_effect = None
        self.assertEqual(self.tick(), "cooldown")
        self.now = 31
        self.assertEqual(self.tick(), "new_load")


class WaveReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.trace = [{"id": "a"}]
        self.row = {
            "tok_s": 100,
            "ttft": 100,
            "tpot": 10,
            "total": 1,
            "correct": 1,
            "trace_hash": digest(self.trace),
            "output_hash": digest([[1, 2]]),
            "peak_kv": 0.5,
            "policy": asdict(Policy(seqs=4)),
        }
        self.wave = dict(self.row, trace=self.trace, rows=[{"ids": [1, 2]}])

    def test_invalid_wave_rejected_before_launch(self):
        for changes, message in (
            ({"trace": []}, "Trace mismatch"),
            ({"output_hash": None}, "Missing output hash"),
            ({"output_hash": ""}, "Missing output hash"),
            ({"rows": [{"ids": [2, 1]}]}, "Output hash mismatch"),
            ({"policy": {"seqs": 0}}, "Invalid policy"),
            ({"correct": 0}, "Invalid wave quality"),
        ):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                replay_inputs("ttft", dict(self.wave, **changes))

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux capture lock")
    def test_repeated_profiles_check_every_wave_and_close(self):
        with (
            patch("recursinfer.capture.inspect_service", return_value={}),
            patch("recursinfer.capture.Replay") as client,
            patch("recursinfer.capture.urlopen") as rpc,
        ):
            opts = replay_inputs("ttft", self.wave)
            for n in (0, 17, True):
                with self.assertRaises(ValueError):
                    capture(self.root, 18149, **opts, repeats=n)
            first = dict(self.row, wave="first")
            second = dict(self.row, wave="second")
            client.return_value.run.side_effect = [
                self.row,
                first,
                dict(second, output_hash="mismatch"),
            ]
            with self.assertRaisesRegex(ValueError, "Profiled wave"):
                capture(self.root, 18149, **opts, repeats=2)
            self.assertEqual(rpc.call_args.args[0].selector, "/stop_profile")
            self.assertFalse((self.root / "profile-run.json").exists())
            client.return_value.run.side_effect = [self.row, first, second]
            capture(self.root, 18149, **opts, repeats=2)
            self.assertEqual(read(self.root / "profile-waves.json"), ["first", "second"])
            self.assertEqual(read(self.root / "profile-run.json")["profile"], second)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux capture lock")
    def test_replay_original_trace_and_stop_even_on_failure(self):
        root, row, wave = self.root, self.row, self.wave
        options = replay_inputs("ttft", wave)
        with (
            patch("recursinfer.capture.inspect_service", return_value={}),
            patch("recursinfer.capture.Replay") as client,
            patch("recursinfer.capture.urlopen") as rpc,
        ):
            client.return_value.run.return_value = dict(row, correct=0)
            with self.assertRaisesRegex(ValueError, "Unprofiled reference quality 0/1"):
                capture(root, 18149, **options)
            client.return_value.run.return_value = dict(row, output_hash="wrong")
            with self.assertRaisesRegex(ValueError, "Unprofiled"):
                capture(root, 18149, **options)
            rpc.assert_not_called()
            client.return_value.run.side_effect = [row, RuntimeError(), row, row]
            with self.assertRaises(RuntimeError):
                capture(root, 18149, **options)
            self.assertEqual(
                [c.args[0].selector for c in rpc.call_args_list],
                ["/start_profile", "/stop_profile"],
            )
            self.assertFalse((root / "profile-run.json").exists())
            capture(root, 18149, **options)
            client.return_value.run.assert_called_with(
                Policy(seqs=4), self.trace, "operator-profile"
            )
            self.assertEqual(read(root / "profile-run.json")["reason"], "ttft")

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux capture lock")
    def test_changed_profile_never_publishes_a_capture(self):
        for changes in ({"policy": asdict(Policy())}, {"output_hash": "other"}, {"peak_kv": 2}):
            with (
                self.subTest(changes=changes),
                patch("recursinfer.capture.inspect_service", return_value={}),
                patch("recursinfer.capture.Replay") as client,
                patch("recursinfer.capture.urlopen") as rpc,
            ):
                client.return_value.run.side_effect = [self.row, dict(self.row, **changes)]
                with self.assertRaisesRegex(ValueError, "Profiled wave"):
                    capture(self.root, 18149, **replay_inputs("ttft", self.wave))
                self.assertEqual(rpc.call_args.args[0].selector, "/stop_profile")
                self.assertFalse((self.root / "profile-run.json").exists())

    def test_original_policy_is_bound_to_capture(self):
        (self.root / "waves").mkdir()
        path = self.root / "waves" / "source.json"
        save(path, dict(self.wave, policy=asdict(Policy())))
        clients = [Mock(identity={"blocks": 48}) for _ in range(2)]
        task = dict(
            self.row, task_id="task", profile_wave="source", constraints={"minimum_gain": 0.05}
        )
        args = (self.root, self.root, "receipt", 5, True, task, clients)
        with self.assertRaisesRegex(ValueError, "Original policy changed"):
            replay_check(*args, sample=self.row)

        def respond(policy, trace, label):
            return dict(
                self.row,
                policy=asdict(policy),
                trace_hash=digest(trace),
                total=len(trace),
                correct=len(trace),
                goodput=1,
                seconds=1,
            )

        for client in clients:
            client.run.assert_not_called()
            client.run.side_effect = respond
        save(path, self.wave)
        result = replay_check(*args, sample=self.row)
        self.assertFalse(result["passed"])
        for client in clients:
            first, *held_out = client.run.call_args_list
            self.assertEqual(first.args, (Policy(seqs=4), self.trace, "operator-parity"))
            self.assertTrue(all(call.args[0] == Policy() for call in held_out))

        for client in clients:
            client.reset_mock()
        scoped = (*args[:2], "original", *args[3:])
        result = replay_check(*scoped, sample=self.row, source_only=True)
        self.assertFalse(result["passed"])
        self.assertEqual(result["scope"], "original-trace-only")
        self.assertEqual(len(result["pairs"]), 5)
        for client in clients:
            self.assertTrue(
                all(c.args[:2] == (Policy(seqs=4), self.trace) for c in client.run.call_args_list)
            )

    def test_capture_command_checks_source_before_launch(self):
        wave = self.wave
        with (
            patch("recursinfer.operator_run.ready") as ready,
            patch("recursinfer.capture.capture") as capture_call,
        ):
            root = self.root
            path = root / "source.json"
            args = ("capture", root, root, "0,1", 18149, None, None)
            save(path, dict(wave, trace_hash="different"))
            with self.assertRaisesRegex(ValueError, "Trace mismatch"):
                run(*args, wave=path, reason="ttft")
            ready.assert_not_called()
            save(path, wave)
            (root / "config.json").touch()
            for rank in ("0", "1"):
                directory = root / "profile" / rank
                directory.mkdir(parents=True)
                (directory / "kernel_details.csv").touch()
            ready.return_value.__enter__.return_value = ([], {})
            run(*args, wave=path, reason="ttft")
            capture_call.assert_called_once_with(root, 18149, **replay_inputs("ttft", wave))

    def test_bad_reference_cannot_pass(self):
        row = dict(self.row, peak_kv=0.5, trace_hash="t", output_hash="o")
        for change in [{"peak_kv": 2}, {"correct": 0}, {"total": 0, "correct": 0}]:
            self.assertFalse(compatible(row, dict(row, **change)))
