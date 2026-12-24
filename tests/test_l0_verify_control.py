"""Exercise offline decisions, worker dispatch and receipt-to-service parity."""

import subprocess
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from recursinfer.exchange import publish_once, receive, replay_check
from recursinfer.level0.operators.cases import Archive
from recursinfer.level0.operators.replay import Case
from recursinfer.level0.operators.switch import StepSwitch
from recursinfer.operator_control import bucket, observe_files
from recursinfer.operator_monitor import CapturePolicy
from recursinfer.operator_watch import Observer
from recursinfer.records import read
from recursinfer.replay import Policy, digest, save


class ControlTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.trace = [{"id": 0}]
        self.wave = {
            "wave": "sample",
            "trace": self.trace,
            "trace_hash": digest(self.trace),
            "rows": [{"prompt_tokens": 65, "ids": [1, 2]}],
            "output_hash": digest([[1, 2]]),
            "policy": asdict(Policy()),
            "peak_running": 1,
            "tok_s": 100,
            "ttft": 80,
            "tpot": 10,
            "correct": 1,
            "total": 1,
            "peak_kv": 0.1,
        }
        self.files = []
        for i, speed in enumerate((100, 90, 90, 90, 90)):
            path = self.root / f"{i}.json"
            save(path, dict(self.wave, tok_s=speed))
            self.files.append(path)

    @patch("recursinfer.operator_watch.subprocess.Popen")
    def test_live_observer(self, launch):
        front = self.root / "front"
        (front / "waves").mkdir(parents=True)
        (front / "devices").write_text("4,5")
        path = front / "waves" / "sample.json"
        save(path, self.wave)
        free = False
        policy = CapturePolicy(cooldown=0)
        options = {
            "port": 19625,
            "device": "device",
            "scope": "test",
            "model": self.root,
            "available": lambda devices: free,
            "policy": policy,
        }
        with self.assertRaises(ValueError):
            Observer(front, self.root / "overlap", devices="5,10", **options)
        job = Observer(front, self.root / "controller", devices="10,11", **options)
        self.assertEqual(job.observe(path), "unavailable")
        self.assertFalse(policy.baselines)
        launch.assert_not_called()
        free = True
        proc = launch.return_value
        proc.pid = 100
        proc.poll.return_value = None
        self.assertEqual(job.observe(path), "new_load")
        self.assertEqual(launch.call_args.kwargs["env"]["ASCEND_RT_VISIBLE_DEVICES"], "10,11")
        proc.wait.assert_not_called()
        other = path.with_name("other.json")
        save(
            other, dict(self.wave, wave="other", rows=[dict(self.wave["rows"][0], prompt_tokens=2)])
        )
        self.assertEqual(job.observe(other), "busy")
        launch.assert_called_once()
        proc.poll.return_value = 1
        self.assertEqual(job.poll(), 1)
        self.assertFalse(policy.baselines)
        self.assertEqual(job.observe(other), "new_load")
        proc.poll.side_effect = [None, -15]
        job.cancel()
        proc.terminate.assert_called_once()
        self.assertIsNone(job.child)
        self.assertFalse(policy.baselines)

    def test_buckets_and_repeatable_decisions(self):
        self.assertEqual(bucket(self.wave)[:3], (1, 128, 2))
        self.assertNotEqual(
            bucket(self.wave), bucket(dict(self.wave, policy=asdict(Policy(seqs=2))))
        )
        with patch("recursinfer.operator_control.subprocess.run") as run:
            a, b = [
                observe_files(self.files, self.root / name, interval=300) for name in ("a", "b")
            ]
            self.assertEqual(a, b)
            self.assertEqual(
                [item["decision"] for item in a],
                ["new_load", "watch", "watch", "throughput", "watch"],
            )
            run.assert_not_called()

    def test_invalid_wave_does_not_launch(self):
        save(self.files[0], dict(self.wave, label="operator-profile"))
        root = self.root / "invalid"
        with patch("recursinfer.operator_control.subprocess.run") as run:
            with self.assertRaisesRegex(ValueError, "unprofiled"):
                observe_files(self.files, root, execute=True, devices="0,1", model=self.root)
            run.assert_not_called()
        self.assertEqual(read(root / "decisions.json")[0]["decision"], "invalid")

    def test_isolated_worker_and_failed_launch(self):
        options = {"execute": True, "devices": "0,1", "model": self.root}
        with patch("recursinfer.operator_control.subprocess.run") as run:
            observe_files(self.files, self.root / "run", **options)
            run.assert_called_once()
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[2:4], ["recursinfer.operator_run", "capture"])
            self.assertEqual(read(Path(cmd[cmd.index("--wave") + 1])), self.wave)
            run.side_effect = subprocess.CalledProcessError(1, "capture")
            with self.assertRaises(subprocess.CalledProcessError):
                observe_files(self.files, self.root / "fail", **options)
            self.assertEqual(read(self.root / "fail/decisions.json")[0]["decision"], "failed")

    def test_archived_receipt_to_service_verdict(self):
        spec = {"op": "Identity", "input_shapes": "2", "input_types": "FLOAT", "output_shapes": "2"}
        body = {
            "schema": 1,
            "operator": spec,
            "device": "cpu",
            "runtime": "numpy",
            "required": [],
            "constraints": {
                "execution": "decode_graph",
                "max_workspace_bytes": 0,
                "minimum_gain": 0.05,
            },
            "profile_wave": "sample",
            "trace_hash": self.wave["trace_hash"],
            "output_hash": self.wave["output_hash"],
        }
        task = dict(body, task_id=digest(body))
        publish_once(self.root / "outbox" / (task["task_id"] + ".json"), task)
        publish_once(self.root / "waves/sample.json", self.wave)
        x = np.ones(2, "f")
        archive = Archive(self.root / "cases")
        case = Case.capture(task, (x,), x, context="ND")
        key = archive.record("w", spec, case=case, phase="decode", rank=0, formats="ND")
        archive.flush()
        archive = Archive(archive.root)
        case = archive.load(key, task)

        def reference(x):
            return x.copy()

        def candidate(x):
            return x

        options = {
            "version": "demo",
            "artifact_sha256": "c" * 64,
            "workspace_bytes": 0,
            "synchronize": lambda: None,
            "repeats": 3,
        }
        with self.assertRaisesRegex(ValueError, "mismatch"):
            archive.evaluate(key, task, reference, lambda v: v + 1, **options)
        times = [0, 5000, 0, 3000, 0, 3000, 0, 5000] * 2
        with patch("recursinfer.level0.operators.replay.perf_counter_ns", side_effect=times):
            receipt = archive.evaluate(key, task, reference, candidate, **options)
        path = self.root / "inbox/receipt.json"
        publish_once(path, receipt)
        entry = receive(self.root, path.name)
        self.assertEqual(entry["status"], "pending_replay")

        class Client:
            def __init__(self, speed, unstable=False):
                self.identity = {"blocks": 48}
                self.speed = speed
                self.unstable = unstable
                self.control = 0

            def run(self, policy, trace, label):
                row = dict(
                    wave,
                    trace_hash=digest(trace),
                    total=len(trace),
                    correct=len(trace),
                    seconds=10 / self.speed,
                    goodput=self.speed,
                )
                if label == "operator-control":
                    self.control += 1
                    if self.unstable and self.control == 2:
                        row["output_hash"] = "changed"
                return row

        wave = self.wave

        def service(name, clients, dry=False):
            return replay_check(
                self.root,
                self.root / name,
                entry["receipt_sha256"],
                5,
                dry,
                task,
                clients,
                sample=wave,
            )

        with self.assertRaisesRegex(ValueError, "Reference outputs"):
            service("unstable", [Client(1, True), Client(1.2)])
        switch = StepSwitch(reference)

        def activate(verdict):
            return switch.activate(
                0, task, case, candidate, path.read_bytes(), verdict, loaded_sha256="c" * 64
            )

        for name, speed, dry in [("slow", 1.01, False), ("exercise", 1.2, True)]:
            verdict = service(name, [Client(1), Client(speed)], dry)
            self.assertTrue(verdict["rejections"])
            with self.assertRaisesRegex(ValueError, "Not accepted"):
                activate(verdict)
        version = activate(service("fast", [Client(1), Client(1.2)]))
        self.assertIs(switch.resolve((x,), context="ND"), candidate)
        switch.rollback(version)
        self.assertIs(switch.resolve((x,), context="ND"), reference)
