import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from recursinfer.acceptance import gate
from recursinfer.exchange import publish_once, receive, replay_check, validate, wait_one
from recursinfer.replay import digest


class AcceptanceTests(unittest.TestCase):
    def test_operator_gate_needs_quality_and_consistent_speedup(self):
        base = dict(trace_hash="t", output_hash="o", correct=16, total=16, peak_kv=0.9, goodput=2.0)
        improved = dict(base, goodput=2.3)
        self.assertTrue(gate([(base, improved)] * 5, 0.05, 0)[0])
        for change in [dict(correct=15), dict(goodput=2.01), dict(output_hash="other")]:
            self.assertFalse(gate([(base, dict(improved, **change))] * 5, 0.05, 0)[0])


class ExchangeTests(unittest.TestCase):
    def setUp(self):
        body = dict(
            operator=dict(op="mock", input_shapes="1,4", input_types="BF16"),
            device="test",
            runtime="test",
            constraints=dict(execution="decode_graph", max_workspace_bytes=10),
            required=["precision_pass", "version", "after_us"],
        )
        self.task = dict(body, task_id=digest(body))
        self.r = dict(
            body["operator"],
            schema=1,
            device="test",
            runtime="test",
            execution="decode_graph",
            workspace_bytes=10,
            before_us=3,
            after_us=2,
            task_id=self.task["task_id"],
            version="test",
            precision_pass=True,
            artifact_sha256="a" * 64,
        )

    def test_untrusted_results(self):
        validate(self.task, self.r)
        for key, value in [
            ("workspace_bytes", 11),
            ("task_id", "bad"),
            ("input_shapes", "8,8"),
            ("precision_pass", False),
            ("input_types", "wrong"),
            ("execution", "eager"),
            ("after_us", 4),
            ("after_us", float("nan")),
            ("version", "../x"),
        ]:
            with self.assertRaises(ValueError):
                validate(self.task, dict(self.r, **{key: value}))

    def test_handoff_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / "outbox" / (self.task["task_id"] + ".json")
            publish_once(file, self.task)
            publish_once(file, self.task)
            with self.assertRaises(ValueError):
                publish_once(file, {})
            publish_once(root / "inbox" / "returned.json", self.r)
            ack = receive(root, "returned.json")
            self.assertEqual(ack["status"], "pending_replay")
            self.assertEqual(receive(root, "returned.json"), ack)
            self.assertFalse((root / "verdicts").exists())
            with self.assertRaises(ValueError):
                receive(root, "../bad.json")

    def test_verdict_gate(self):
        # Deterministic unit fixtures. Real evidence is read separately by review.py.
        class Endpoint:
            identity = {"blocks": 48}

            def __init__(self, speed):
                self.speed = speed

            def run(self, policy, trace, label):
                return dict(
                    trace_hash=digest(trace),
                    output_hash="identical",
                    peak_kv=0.9,
                    total=len(trace),
                    correct=len(trace),
                    seconds=10 / self.speed,
                    goodput=self.speed,
                )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            publish_once(root / "waves/source.json", dict(trace=[1]))
            task = dict(
                profile_wave="source",
                task_id="task",
                trace_hash=digest([1]),
                output_hash="identical",
                constraints={"minimum_gain": 0.05},
            )
            for i, (speed, dry, ok) in enumerate(
                [(1.2, False, True), (1.2, True, False), (1.01, False, False)]
            ):
                result = replay_check(
                    root, root, str(i), 5, dry, task, [Endpoint(1.0), Endpoint(speed)]
                )
                self.assertEqual(result["passed"], ok)

    @unittest.skipUnless(sys.platform.startswith("linux"), "inotify needs Linux")
    def test_wait_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            publish_once(root / "outbox" / (self.task["task_id"] + ".json"), self.task)
            staged = root / "inbox" / "pending.tmp"
            publish_once(staged, self.r)
            read = os.read

            def on_wait(fd, n):
                staged.rename(staged.with_suffix(".json"))
                return read(fd, n)

            with patch("os.read", side_effect=on_wait) as reader:
                self.assertEqual(wait_one(root)["status"], "pending_replay")
                reader.assert_called_once()
