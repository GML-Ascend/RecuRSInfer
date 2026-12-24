"""Offline operator snapshots, receipt validation and step-boundary dispatch."""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from recursinfer.level0.bridge.queue import publish_once, receive
from recursinfer.level0.operators.replay import Case, verify
from recursinfer.level0.operators.switch import StepSwitch
from recursinfer.replay import digest


def ref(x, bias, weight):
    return x @ weight


def alt(x, bias, weight):
    return np.matmul(x, weight)


class OperatorReplayTests(unittest.TestCase):
    def setUp(self):
        task = {
            "schema": 1,
            "device": "cpu",
            "runtime": "numpy",
            "operator": {
                "op": "MatMul",
                "input_shapes": "2,2;;2,1",
                "input_types": "DT_FLOAT;FLOAT;FLOAT",
                "output_shapes": "2,1",
            },
            "constraints": {"execution": "decode_graph", "max_workspace_bytes": 8},
            "required": ["version", "artifact_sha256", "after_us"],
        }
        self.task = dict(task, task_id=digest(task))
        self.inputs = (np.eye(2, dtype="f"), None, np.ones((2, 1), dtype="f"))
        self.case = Case.capture(self.task, self.inputs, ref(*self.inputs), context="ND")
        self.kw = {
            "version": "v1",
            "artifact_sha256": "e" * 64,
            "workspace_bytes": 8,
            "synchronize": lambda: None,
            "repeats": 3,
        }

    def replay(self, fn=alt, *, reference=ref, candidate_ns=3000, **overrides):
        # Warmup, then alternate reference-first and candidate-first.
        times = [0, 5000, 0, candidate_ns, 0, candidate_ns, 0, 5000] * 2
        with patch("recursinfer.level0.operators.replay.perf_counter_ns", side_effect=times):
            return verify(self.task, self.case, reference, fn, **{**self.kw, **overrides})

    def test_snapshot_and_receipt(self):
        self.inputs[0][:] = 0
        receipt = self.replay()
        self.assertEqual((receipt["before_us"], receipt["after_us"]), (5, 3))
        self.assertEqual(receipt["workspace_bytes"], 8)
        self.assertEqual(receipt["max_abs"], 0)

    def test_incompatible_calls(self):
        x, _, w = self.inputs
        for args in [(x, w), (x.astype("d"), None, w), (x[:1], None, w)]:
            with self.assertRaises(ValueError):
                Case.capture(self.task, args, ref(*self.inputs), context="ND")
        with self.assertRaisesRegex(ValueError, "task"):
            Case.capture(dict(self.task, runtime="other"), self.inputs, w, context="ND")

    def test_layout_must_survive_capture_and_replay(self):
        _, _, w = self.inputs
        sliced = np.ones((2, 4), dtype="f")[:, ::2]
        with self.assertRaisesRegex(ValueError, "layout"):
            Case.capture(self.task, (sliced, None, w), w, context="ND")
        self.case.inputs[0].shape = (4, 1)
        with self.assertRaisesRegex(ValueError, "layout"):
            self.replay()

    def test_reference_must_pass_before_candidate_runs(self):
        candidate = Mock()
        with self.assertRaisesRegex(ValueError, "max_abs=1"):
            self.replay(candidate, reference=lambda *args: ref(*args) + 1)
        candidate.assert_not_called()

    def test_no_receipt_without_measured_gain(self):
        for duration in (5000, 6000):
            with self.subTest(duration=duration), self.assertRaisesRegex(ValueError, "gain"):
                self.replay(candidate_ns=duration)

    def test_grouped_matmul_receipt_round_trip(self):
        # Tiny synthetic groups, including an empty expert. No model weights or device timing.
        spec = {
            "op": "GroupedMatmul",
            "input_shapes": "3,2;3,2,1;;;;;;3",
            "input_types": "DT_FLOAT;DT_FLOAT;FLOAT;UINT64;FLOAT;FLOAT16;FLOAT16;INT64",
            "output_shapes": "3,1",
        }
        body = {k: v for k, v in self.task.items() if k != "task_id"}
        body["operator"] = spec
        self.task = dict(body, task_id=digest(body))
        x = np.arange(6, dtype="f").reshape(3, 2)
        weight = np.arange(6, dtype="f").reshape(3, 2, 1)
        counts = np.array([1, 0, 2], dtype=np.int64)
        args = (x, weight, None, None, None, None, None, counts)
        expected = np.vstack([x[:1] @ weight[0], x[1:] @ weight[2]])
        self.case = Case.capture(self.task, args, expected, context="ND;group_list_type=1")
        counts[:] = 1

        def grouped(inputs, weights, *optional):
            parts = np.split(inputs, np.cumsum(optional[-1])[:-1])
            return np.vstack([part @ w for part, w in zip(parts, weights)])

        receipt = self.replay(grouped, reference=grouped)
        with TemporaryDirectory() as tmp:
            queue = Path(tmp)
            publish_once(queue / "outbox" / (self.case.task_id + ".json"), self.task)
            path = queue / "inbox" / "gmm.json"
            publish_once(path, receipt)
            entry = receive(queue, path.name)
            self.assertEqual(entry["status"], "pending_replay")
            self.assertEqual(entry["receipt"]["route_id"], self.case.route_id)
            self.assertEqual(entry["receipt_sha256"], sha256(path.read_bytes()).hexdigest())

    def test_reject_wrong_results_or_workspace(self):
        for result in (
            np.zeros((2, 1), "f"),
            np.ones((2, 1)),
            np.ones(2, "f"),
            np.full((2, 1), np.nan, "f"),
            (self.inputs[2], None),
        ):
            with self.assertRaises(ValueError):
                self.replay(lambda *args, result=result: result)
        with self.assertRaisesRegex(ValueError, "Workspace"):
            self.replay(workspace_bytes=9)

    def test_accepted_switch_and_rollback(self):
        raw = json.dumps(self.replay()).encode()
        verdict = {
            "passed": True,
            "dry_run": False,
            "task_id": self.task["task_id"],
            "receipt_sha256": sha256(raw).hexdigest(),
        }
        switch = StepSwitch(ref)

        def activate(case=self.case, artifact="e" * 64, **changes):
            return switch.activate(
                0, self.task, case, alt, raw, dict(verdict, **changes), loaded_sha256=artifact
            )

        for change in (
            {"dry_run": True},
            {"passed": False},
            {"artifact": "d" * 64},
            {"receipt_sha256": "a" * 64},
            {"task_id": "b" * 64},
            {"case": Case.capture(self.task, self.inputs, ref(*self.inputs), context="NZ")},
        ):
            with self.assertRaises(ValueError):
                activate(**change)
        self.assertIs(switch.resolve(self.inputs, context="ND"), ref)
        self.assertEqual(activate(), 1)
        with self.assertRaisesRegex(ValueError, "Stale"):
            activate()
        old_step = switch.resolve(self.inputs, context="ND")
        self.assertIs(old_step, alt)
        self.assertIs(switch.resolve(self.inputs, context="NZ"), ref)
        x, _, w = self.inputs
        self.assertIs(switch.resolve((x.T, None, w), context="ND"), ref)
        unaligned = np.ndarray((2, 2), "f", buffer=bytearray(20), strides=(9, 4))
        self.assertIs(switch.resolve((unaligned, None, w), context="ND"), ref)
        with self.assertRaisesRegex(ValueError, "Stale"):
            switch.rollback(0)
        self.assertEqual(switch.rollback(1), 2)
        self.assertIs(switch.resolve(self.inputs, context="ND"), ref)
        self.assertIs(old_step, alt)
        np.testing.assert_array_equal(old_step(*self.inputs), ref(*self.inputs))
