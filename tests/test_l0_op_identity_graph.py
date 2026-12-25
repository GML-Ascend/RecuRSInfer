"""Check rank agreement independently of the optional NPU test hook."""

import unittest

from recursinfer.level0.operators.identity_graph import (
    IdentityState,
    decide,
    transition,
)


class IdentityGraphTest(unittest.TestCase):
    def setUp(self):
        self.cmd = {
            "epoch": 1,
            "slot": 1,
            "size": 1,
            "issued_ns": 5,
            "expires_ns": 9,
            "session": "abc",
        }
        self.votes = [
            {
                "rank": i,
                "session": "abc",
                "step": 7,
                "epoch": 0,
                "slot": 0,
                "size": 1,
                "active": 0,
                "command": None if i else self.cmd,
                "ready": True,
            }
            for i in range(2)
        ]

    def choose(self, **changes):
        self.votes[0]["command"] = dict(self.cmd, **changes)
        return decide(self.votes, now_ns=6)

    def test_stale_and_invalid(self):
        for reason, changes in [
            ("expired", {"issued_ns": 7}),
            ("expired", {"expires_ns": 6}),
            ("stale_epoch", {"epoch": 0}),
            ("wrong_target", {"size": 2}),
            ("wrong_target", {"slot": 0}),
            ("wrong_session", {"session": "old"}),
            ("malformed", {"epoch": True}),
        ]:
            self.assertEqual(self.choose(**changes), (IdentityState(), reason))
        self.votes[1]["ready"] = False
        self.assertEqual(self.choose(), (IdentityState(), "not_ready"))

    def test_divergence_stops(self):
        for key in ("step", "active", "size", "epoch", "slot", "session"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                decide([self.votes[0], dict(self.votes[1], **{key: 4})], now_ns=6)
        with self.assertRaises(ValueError):
            decide(self.votes[:1], now_ns=6)

    def test_atomic_selection(self):
        def attempt(ready):
            return transition(
                self.votes, now_ns=6, synchronize=lambda: True, gather=lambda v: [v, ready]
            )

        self.assertEqual(attempt(False), (IdentityState(), "prepare_failed"))
        self.assertEqual(attempt(True), (IdentityState(1, 1), "commit"))
        for v in self.votes:
            v.update(slot=1, epoch=1, active=1)
        self.assertEqual(attempt(True), (IdentityState(1, 1), "stale_epoch"))
        self.cmd.update(epoch=2, slot=0)
        self.assertEqual(attempt(True), (IdentityState(2, 0), "commit"))

    def test_runtime_failure_is_fatal(self):
        def fail():
            raise RuntimeError("synchronization")

        with self.assertRaises(RuntimeError):
            transition(self.votes, now_ns=6, synchronize=fail, gather=lambda _: [True, True])


class CounterAuditTest(unittest.TestCase):
    def test_rank_and_counter_evidence(self):
        from recursinfer.level0.operators.identity_audit import audit

        ready = []
        records = []
        for r in (0, 1):
            ready.append({"rank": r, "pid": r + 10, "session": "test", "graphs": [20, 21]})
            header = {"rank": r, "pid": r + 10, "epoch": 0, "slot": 0}
            pre = {**header, "step": 1, "event": "prefill", "order": [["a", 30]], "counts": [0, 0]}
            replay = {
                **header,
                "step": 2,
                "event": "decode",
                "order": [["a", 1]],
                "decision": "hold",
                "command": None,
                "graph": 20,
                "kv_ok": True,
            }
            end = {**pre, "step": 3, "order": [["b", 30]], "counts": [1, 0]}
            records.append([pre, replay, end])
        self.assertEqual(audit(ready, records)["counter_verified"], [1, 0])
        for step, changes in [
            (2, {"counts": [0, 1]}),
            (1, {"slot": 1}),
            (1, {"graph": 21}),
            (1, {"kv_ok": False}),
            (2, {"pid": 12}),
            (1, {"step": 4}),
            (2, {"order": [["a", 30]]}),
        ]:
            corrupt = records[1].copy()
            corrupt[step] = dict(corrupt[step], **changes)
            with self.assertRaises(ValueError):
                audit(ready, [records[0], corrupt])
