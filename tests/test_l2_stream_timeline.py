"""Hand-computed intervals and an independent discrete-time reference."""

import gzip
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from recursinfer.level2.streams.timeline import hardware, measure


def event(start, end, lane, kind="COMMUNICATION", name="op"):
    return {
        "start_ns": start,
        "duration_ns": end - start,
        "stream": str(lane),
        "type": kind,
        "name": name,
    }


def report(rows, **limits):
    return measure(rows, rank=3, phase="decode", window="test", **limits)


class TimelineTests(unittest.TestCase):
    def test_overlap_union_clipping_and_exclusions(self):
        rows = [
            event(0, 10, 0),
            event(6, 12, 1),
            event(1, 8, 0, "AI_CORE"),
            event(3, 5, 2, "AI_VECTOR_CORE"),
            event(4, 6, 3, "MIX_AIC"),
            event(8, 11, 2, "EVENT WAIT"),
            event(8, 11, 2, "AI_CORE", "MEMCPY_ASYNC"),
            event(8, 11, 2, "AI_VECTOR_CORE", "aclnnInplaceCopy_TensorMoveAiCore_TensorMove"),
        ]
        # Communication [2,11), cross-stream work [3,6) and [6,8).
        result = report(rows, start=2, end=11)
        self.assertEqual(result["communication_ns"], 9)
        self.assertEqual(result["covered_ns"], 5)
        self.assertEqual(result["exposed_ns"], 4)
        self.assertEqual(result["overlap"], 5 / 9)
        self.assertEqual(result["rank"], 3)

    def test_no_communication_or_same_stream(self):
        self.assertIsNone(report([event(0, 2, 1, "AI_CORE")])["overlap"])
        self.assertEqual(report([event(0, 2, 1), event(0, 2, 1, "AI_CORE")])["overlap"], 0)
        with self.assertRaises(ValueError):
            report([], start=2, end=2)
        with self.assertRaises(ValueError):
            report([event(2, 1, 0)])

    def test_insight_input(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "hardware.csv.gz"
            with gzip.open(path, "wt") as f:
                f.write("start_ns,duration_ns,stream,name,type,task,model\n")
                f.write("1798045653511415295,7,1,AivKernel,COMMUNICATION,1,2\n")
                f.write("1798045653511415296,4,2,Fused,AI_CORE,3,2\n")
            self.assertEqual(report(hardware(path))["covered_ns"], 4)

    def test_aicpu_is_a_separate_proxy(self):
        rows = [
            event(0, 3, 0, "AI_CPU", "allreduceAicpuKernel"),
            event(1, 4, 1, "AI_CORE"),
            event(5, 8, 2, "AI_CPU", "metadata"),
        ]
        self.assertIsNone(report(rows)["overlap"])
        self.assertEqual(report(rows, include_aicpu=True)["overlap"], 2 / 3)

    def test_against_integer_grid(self):
        rng = random.Random(72)
        for _ in range(50):
            rows = [
                event(
                    rng.randrange(10),
                    rng.randrange(10, 20),
                    rng.randrange(3),
                    rng.choice(["AI_CORE", "COMMUNICATION"]),
                )
                for _ in range(7)
            ]
            total = covered = 0
            for t in range(20):
                active = [r for r in rows if r["start_ns"] <= t < r["start_ns"] + r["duration_ns"]]
                comm = [r for r in active if r["type"] == "COMMUNICATION"]
                total += bool(comm)
                covered += any(
                    c["stream"] != r["stream"]
                    for c in comm
                    for r in active
                    if r["type"] == "AI_CORE"
                )
            result = report(rows)
            self.assertEqual((result["communication_ns"], result["covered_ns"]), (total, covered))
