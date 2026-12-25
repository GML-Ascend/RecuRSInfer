"""The TP command must be consumed by one eligible scheduler step only."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from recursinfer.level0.operators.identity_command import CommandReader, annotate
from recursinfer.level0.operators.identity_graph import IdentityState, decide


class CommandTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.reader = CommandReader(Path(tmp.name))

    def send(self, counts, mode="quiet"):
        output = SimpleNamespace(
            num_scheduled_tokens=dict(enumerate(counts)), total_num_scheduled_tokens=sum(counts)
        )
        annotate(output, self.reader, mode)
        return getattr(output, "identity_control", None)

    def test_wait_for_decode(self):
        self.assertIsNone(self.reader.read())
        self.reader.path.write_bytes(b'{"epoch":1}')
        self.assertIsNone(self.send([]))
        for shape in [[1, 2], [1] * 7, [2] * 8, [1] * 17]:
            self.assertEqual(self.send(shape), ("quiet", None))
        self.assertEqual(self.send([1] * 8), ("quiet", {"epoch": 1}))
        self.assertEqual(self.send([1] * 16, "audit"), ("audit", None))
        self.reader.path.write_bytes(b'{"epoch":2}')
        self.assertEqual(self.send([1] * 16, "collective"), ("collective", {"epoch": 2}))

    def test_malformed(self):
        for raw in [b"{", b"[]", b"null", b"\xff", b'{"epoch":1}' + b" " * 502]:
            self.reader.path.write_bytes(raw)
            self.assertEqual(self.send([1]), ("quiet", {}))
            self.assertIsNone(self.reader.read())

    def test_full_cohort(self):
        for size in (8, 16):
            cmd = {
                "epoch": 1,
                "slot": 1,
                "session": "tp",
                "size": size,
                "issued_ns": 1,
                "expires_ns": 12,
            }
            votes = [
                {
                    "rank": r,
                    "session": "tp",
                    "epoch": 0,
                    "step": 1,
                    "size": size,
                    "slot": 0,
                    "active": 0,
                    "ready": True,
                    "command": cmd,
                }
                for r in (0, 1)
            ]
            self.assertEqual(decide(votes, now_ns=5), (IdentityState(1, 1), "prepare"))
            for vote in votes:
                vote["size"] = 1
            self.assertEqual(decide(votes, now_ns=5), (IdentityState(), "wrong_target"))
