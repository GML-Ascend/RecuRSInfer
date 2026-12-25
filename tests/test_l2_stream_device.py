"""Check backend stream routing and safe fallback without a device dependency."""

import unittest
from contextlib import nullcontext
from unittest.mock import Mock

from recursinfer.level2.streams.device import DeviceExecutor
from recursinfer.level2.streams.schedule import Task


class DeviceTests(unittest.TestCase):
    def setUp(self):
        self.main = Mock(device=0)
        self.aux = Mock(device=0)
        self.runtime = Mock()
        self.runtime.stream.side_effect = nullcontext
        self.runtime.Event.side_effect = Mock
        self.lanes = {"main": self.main, "aux": self.aux}
        self.runner = DeviceExecutor(self.lanes, runtime=self.runtime)
        self.tasks = [Task("comm", stream="aux"), Task("join", ("comm",))]

    def test_fresh_events_and_waits(self):
        ops = {"comm": Mock(), "join": Mock()}
        events = self.runner.step(self.tasks, ops)
        events["inputs"].record.assert_called_once_with(self.main)
        self.aux.wait_event.assert_called_once_with(events["inputs"])
        events["done:comm"].record.assert_called_once_with(self.aux)
        self.main.wait_event.assert_any_call(events["done:comm"])
        self.main.wait_event.assert_any_call(events["join:aux"])
        self.assertIsNot(events["inputs"], self.runner.step(self.tasks, ops)["inputs"])

    def test_no_partial_dispatch_or_retries(self):
        first = Mock(side_effect=RuntimeError("error"))
        with self.assertRaises(ValueError):
            self.runner.step(self.tasks, {"comm": first})
        first.assert_not_called()
        ops = {"comm": first, "join": Mock()}
        with self.assertRaises(RuntimeError):
            self.runner.step(self.tasks, ops)
        with self.assertRaises(ValueError):
            self.runner.step(self.tasks, ops)
        first.assert_called_once()
        ops["join"].assert_not_called()
        self.aux.synchronize.side_effect = RuntimeError("busy")
        with self.assertRaises(RuntimeError):
            self.runner.recover()
        self.assertIsNotNone(self.runner.pending)
        self.aux.synchronize.side_effect = None
        self.runner.recover()
        self.runtime.stream.reset_mock()
        first.side_effect = None
        self.assertEqual(self.runner.step(self.tasks, ops), {})
        self.assertTrue(all(c.args == (self.main,) for c in self.runtime.stream.call_args_list))

    def test_stream_ownership(self):
        for streams in (
            {},
            {"main": self.main, "aux": self.main},
            {"main": self.main, "aux": Mock(device=1)},
        ):
            with self.assertRaises(ValueError):
                DeviceExecutor(streams, runtime=self.runtime)
