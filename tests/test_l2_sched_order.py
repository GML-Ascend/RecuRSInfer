"""Queue orderings and earliest-deadline priority of the feedback scheduler."""

import unittest

from recursinfer.feedback import Feedback, queue_order

BASE = dict(
    slope=1,
    residuals=[[0, False]] * 5,
    anchors=2,
    decode_ms=25,
    decode90_ms=25,
    latency=dict(pure_ms=25, mix_ms=320),
)

# pack=1 switches coalescing off, isolating ordering/deadline behaviour.
ACTION = dict(
    pack=1,
    wait=0,
    reserve=192,
    rank="fifo",
    seqs=16,
    budget=4096,
    watermark=0.0,
    coalesce=True,
    slack=1500,
)


def snapshot(**kw):
    snap = dict(
        live=[[33, 32, 127, 32, 1, 0]],
        pending=[[400, 0, 128, 400, 0, 0], [50, 0, 64, 50, 0, 1]],
        ages=[24, 1],
        slots=16,
        budget=4096,
        cap=10,
        guard=0,
        sizes=[128],
        protected=True,
    )
    snap.update(kw)
    return snap


class QueueOrder(unittest.TestCase):
    def test_ranks(self):
        s = dict(
            pending=[[0, 0, 0, 300, 0, 0], [0, 0, 0, 100, 0, 1], [0, 0, 0, 200, 0, 2]],
            ages=[5, 1, 3],
        )
        self.assertEqual(queue_order(s, "fifo"), [0, 1, 2])
        self.assertEqual(queue_order(s, "short"), [1, 2, 0])
        self.assertEqual(queue_order(s, "long"), [0, 2, 1])


class DeadlinePriority(unittest.TestCase):
    def setUp(self):
        self.model = Feedback(BASE, False)

    def test_urgent_request_jumps_fifo_and_protected_head(self):
        s = snapshot()
        # 1.0 s after arrival nothing is due: FIFO, the protected head stays first.
        early = self.model.decide(s, [0, 0], 1_000_000_000, ACTION)
        self.assertFalse(early["feedback"]["due"])
        self.assertEqual(early["order"][:2], [0, 1])
        # 2.5 s: the 50-token request is 0.5 s from its 3000 ms TTFT deadline.
        late = self.model.decide(s, [0, 0], 2_500_000_000, ACTION)
        self.assertTrue(late["feedback"]["due"])
        self.assertEqual(late["order"][:2], [1, 0])

    def test_deadline_comes_from_arrival_and_prompt_class(self):
        s = snapshot(
            pending=[[400, 0, 128, 400, 0, 0]],
            ages=[1],
            protected=False,
        )
        # Bulk prompt: 9000 ms budget. At 7.6 s only 1.4 s remain -> due; at 7.4 s -> not.
        self.assertTrue(self.model.decide(s, [0, 0], 7_600_000_000, ACTION)["feedback"]["due"])
        self.assertFalse(self.model.decide(s, [0, 0], 7_400_000_000, ACTION)["feedback"]["due"])
        # Missing arrival falls back to ``now``: a fresh request is not due yet.
        self.assertFalse(self.model.decide(s, [], 7_600_000_000, ACTION)["feedback"]["due"])

    def test_disabled_slack_keeps_old_order(self):
        out = self.model.decide(snapshot(), [0, 0], 2_500_000_000, dict(ACTION, slack=0))
        self.assertFalse(out["feedback"]["due"])
        self.assertEqual(out["feedback"]["due_ms"], 0)
        self.assertEqual(out["order"][:2], [0, 1])


if __name__ == "__main__":
    unittest.main()
