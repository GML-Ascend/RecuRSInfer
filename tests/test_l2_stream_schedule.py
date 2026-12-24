"""Run a simulated split/join without device resources."""

import unittest

from recursinfer.level2.streams.schedule import Action, Executor, Task, plan

TASKS = (Task("add", ("left", "right")), Task("left"), Task("right", stream="comm"))


class StreamTests(unittest.TestCase):
    def test_events_and_serial_equivalence(self):
        for streams in [("main",), ("main", "comm")]:
            values, events = {}, set()

            def submit(action, *, values=values, events=events):
                name = action.name
                if action.kind == "record":
                    events.add(name)
                elif action.kind == "wait":
                    self.assertIn(name, events)
                elif name == "add":
                    values[name] = values["left"] + values["right"]
                else:
                    values[name] = {"left": 2, "right": 3}[name]

            actions = Executor(streams).step(TASKS, submit)
            self.assertEqual(values["add"], 5)
            if len(streams) == 1:
                self.assertTrue(all(a.stream == "main" and a.kind == "run" for a in actions))
            else:
                self.assertEqual(
                    actions,
                    (
                        Action("record", "main", "inputs"),
                        Action("wait", "comm", "inputs"),
                        Action("run", "main", "left"),
                        Action("run", "comm", "right"),
                        Action("record", "comm", "done:right"),
                        Action("wait", "main", "done:right"),
                        Action("run", "main", "add"),
                        Action("record", "comm", "join:comm"),
                        Action("wait", "main", "join:comm"),
                    ),
                )

    def test_multiple_auxiliary_and_main_to_auxiliary(self):
        tasks = [Task("in"), Task("b", ("in",), "aux"), Task("c", ("b",), "comm")]
        actions = plan(tasks, ("main", "comm", "aux"))
        self.assertIn(Action("wait", "aux", "done:in"), actions)
        self.assertIn(Action("wait", "comm", "done:b"), actions)
        self.assertIn(Action("wait", "main", "join:aux"), actions)
        self.assertIn(Action("wait", "main", "join:comm"), actions)
        self.assertEqual(plan(tasks, ("main", "aux")), plan(tasks))

    def test_invalid_graph_rejected_before_dispatch(self):
        submitted = []
        for tasks in [
            (Task("a", ("unknown",)),),
            (Task("a", ("b",)), Task("b", ("a",))),
            (Task("a"), Task("a")),
        ]:
            with self.assertRaises(ValueError):
                Executor(("main",)).step(tasks, submitted.append)
        self.assertFalse(submitted)

    def test_failed_step_is_never_retried(self):
        engine = Executor(("main", "comm"))
        submitted = []

        def submit(action):
            if action.kind == "run":
                submitted.append(action.name)
                if action.name == "right":
                    raise RuntimeError("device failure")

        with self.assertRaises(RuntimeError):
            engine.step(TASKS, submit)
        with self.assertRaises(ValueError):
            engine.step(TASKS, submit)

        def fail_drain():
            raise RuntimeError("still in flight")

        with self.assertRaises(RuntimeError):
            engine.recover(fail_drain)
        self.assertTrue(engine.blocked)
        engine.recover(lambda: submitted.append("drained"))
        self.assertEqual(submitted, ["left", "right", "drained"])
        self.assertEqual(engine.step(TASKS, lambda _: None), plan(TASKS))
