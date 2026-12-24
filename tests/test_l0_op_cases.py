"""Check local evidence, referenced weights and complete profiler enumeration."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from recursinfer.level0.operators.cases import Archive
from recursinfer.level0.operators.inventory import inventory
from recursinfer.level0.operators.replay import Case
from recursinfer.replay import digest


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.spec = {
            "op": "GroupedMatmul",
            "input_shapes": "2,2;2,2,1;;;;;;2",
            "input_types": "FLOAT;FLOAT;FLOAT;UINT64;FLOAT;FLOAT16;FLOAT16;INT64",
            "output_shapes": "2,1",
        }
        task = {
            "schema": 1,
            "operator": self.spec,
            "device": "cpu",
            "runtime": "numpy",
            "required": ["route_id"],
            "constraints": {"execution": "decode_graph", "max_workspace_bytes": 8},
        }
        self.task = dict(task, task_id=digest(task))
        self.weight = np.arange(4, dtype="f").reshape(2, 2, 1)
        self.options = {"phase": "decode", "layer": 2, "rank": 0, "formats": "ND"}
        self.archive = Archive(self.path)

    @staticmethod
    def grouped(x, w, *optional):
        parts = np.split(x, np.cumsum(optional[-1])[:-1])
        return np.vstack([part @ matrix for part, matrix in zip(parts, w, strict=True)])

    def record(self, sizes=(1, 1)):
        args = (
            np.eye(2, dtype="f"),
            self.weight,
            None,
            None,
            None,
            None,
            None,
            np.array(sizes, dtype="int64"),
        )
        case = Case.capture(
            self.task, args, self.grouped(*args), context="rank=0;group_list_type=1"
        )
        return self.archive.record("w", self.spec, case=case, weights={1: "layer2"}, **self.options)

    def test_distinct_routes_and_weight_resolution(self):
        first = self.record()
        self.assertEqual(self.record(), first)
        other = self.record((0, 2))
        self.assertNotEqual(first, other)
        self.archive.record("w", self.spec, **self.options)
        self.archive.flush()
        archive = Archive(self.path)
        report = archive.coverage()["w"]
        self.assertEqual(
            (report["observed"], report["saved"], report["unique_saved"], report["missing"]),
            (4, 3, 2, 1),
        )
        self.assertEqual(report["specifications"], 1)
        case = archive.load(other, self.task, {"layer2": self.weight}.__getitem__)
        np.testing.assert_array_equal(case.inputs[-1], [0, 2])
        self.assertEqual(case.inputs[2:7], (None,) * 5)
        with self.assertRaisesRegex(ValueError, "Weight resolver"):
            archive.load(first, self.task)
        with self.assertRaisesRegex(ValueError, "Weight content"):
            archive.load(first, self.task, lambda _: self.weight + 1)

    def test_replay_failure_and_success_are_recorded(self):
        key = self.record()
        self.archive.flush()
        archive = Archive(self.path)
        options = {
            "version": "test",
            "artifact_sha256": "a" * 64,
            "workspace_bytes": 0,
            "workspace_source": "adapter",
            "synchronize": lambda: None,
            "repeats": 3,
            "resolve": lambda _: self.weight,
        }
        with self.assertRaisesRegex(ValueError, "max_abs"):
            archive.evaluate(
                key, self.task, self.grouped, lambda *args: self.grouped(*args) + 1, **options
            )
        self.assertEqual(archive.coverage()["w"]["rejected"], 1)
        times = [0, 5000, 0, 3000, 0, 3000, 0, 5000] * 2
        with patch("recursinfer.level0.operators.replay.perf_counter_ns", side_effect=times):
            receipt = archive.evaluate(key, self.task, self.grouped, self.grouped, **options)
        self.assertEqual(receipt["workspace_source"], "adapter")
        archive.flush()
        self.assertEqual(Archive(self.path).coverage()["w"]["replayed"], 1)

    def test_corrupt_snapshot(self):
        key = self.record()
        next(self.path.glob("*.npz")).write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "Corrupt snapshot"):
            self.archive.load(key, self.task)
        self.archive.entries[key]["sample"]["context"] = "other"
        self.archive.flush()
        with self.assertRaisesRegex(ValueError, "metadata"):
            Archive(self.path)

    def test_inventory_reports_missing_rank(self):
        path = self.path / "rank2.csv"
        path.write_text("Type,Input Shapes\nOther,1\n")
        with self.assertRaisesRegex(ValueError, "rank 2"):
            inventory(self.path / "empty", [(2, path)], "GroupedMatmul", "w", "prefill")

    def test_no_ranking_limit_or_inferred_tensors(self):
        path = self.path / "kernel_details.csv"
        with path.open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["Type", "Input Shapes", "Input Data Types", "Output Shapes"])
            for i in range(1, 16):
                writer.writerow(["GroupedMatmul", str(i), "BF16", str(i)])
            writer.writerow(["Other", "2", "BF16", "2"])
        result = inventory(self.path / "inventory", [(3, path)], "GroupedMatmul", "w", "prefill")[
            "w"
        ]
        self.assertEqual(result["specifications"], 15)
        self.assertEqual(result["missing"], 15)
        self.assertEqual(result["saved"], 0)
