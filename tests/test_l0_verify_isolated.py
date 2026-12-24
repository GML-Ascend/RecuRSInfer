"""Confirm that an isolated replay is tied to its original source."""

import unittest
from unittest.mock import Mock

from recursinfer.exchange import replay_check, verify_candidate
from recursinfer.operator_isolated import confirm
from recursinfer.replay import Policy


class IsolatedTest(unittest.TestCase):
    def test_probe_repeats_the_observed_trace(self):
        src = {
            "total": 1,
            "correct": 1,
            "preemptions": 0,
            "output_hash": "a",
            "trace_hash": "b",
            "peak_kv": 0.1,
        }
        opts = {"policy": Policy(), "trace": [{"id": 0}]}
        client = Mock()
        client.run.return_value = src
        self.assertEqual(confirm(client, src, opts), [src] * 3)
        self.assertEqual(
            [call.args[:2] for call in client.run.call_args_list],
            [(opts["policy"], opts["trace"])] * 3,
        )
        for changes in ({"preemptions": 1}, {"correct": 0}, {"output_hash": "c"}):
            client.run.side_effect = [src, dict(src, **changes)]
            with self.assertRaises(ValueError):
                confirm(client, src, opts)

    def test_source_only_cannot_be_promoted(self):
        with self.assertRaisesRegex(ValueError, "rehearsal"):
            verify_candidate(None, None, None, None, source_only=True)
        with self.assertRaisesRegex(ValueError, "rehearsal"):
            replay_check(None, None, None, 5, False, None, None, source_only=True)
