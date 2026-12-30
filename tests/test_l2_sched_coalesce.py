"""Slot-gated coalescing and deadline-slack admission (optional action keys)."""

import unittest

from recursinfer.feedback import Feedback

BASE = dict(
    slope=1,
    residuals=[[0, False]] * 5,
    anchors=2,
    decode_ms=25,
    decode90_ms=25,
    latency=dict(pure_ms=25, mix_ms=320),
)


def snapshot(**kw):
    snap = dict(
        live=[[33, 32, 127, 32, 1, 0]],
        pending=[[20, 0, 128, 20, 0, i] for i in range(1, 6)],
        ages=[1] * 5,
        slots=16,
        budget=4096,
        cap=4,
        guard=0,
        sizes=[128],
        protected=False,
    )
    snap.update(kw)
    return snap


ACTION = dict(
    pack=10,
    wait=0,
    reserve=192,
    rank="fifo",
    seqs=16,
    budget=4096,
    watermark=0.0,
    coalesce=True,
    slots=4,
)


class SlotGate(unittest.TestCase):
    def setUp(self):
        self.model = Feedback(BASE, False)

    def test_holds_until_slots_free(self):
        # cap=4 blocks: one live request occupies 1, so only 3 further 20-token prompts fit.
        out = self.model.decide(snapshot(), [0], 1, ACTION)
        self.assertEqual(out["feedback"]["reason"], "slots")
        self.assertEqual(out["feedback"]["free_slots"], 3)
        self.assertTrue(out["feedback"]["hold"])
        self.assertEqual(out["plan"]["admit"], 0)
        self.assertEqual(out["order"], [0, 1, 2, 3, 4])
        # cap=5 leaves 4 free slots: the gate opens and admits the whole fitting batch.
        out = self.model.decide(snapshot(cap=5), [0], 1, ACTION)
        self.assertEqual(out["feedback"]["free_slots"], 4)
        self.assertFalse(out["feedback"]["hold"])
        self.assertEqual(out["plan"]["admit"], 4)

    def test_waits_without_age_ceiling_but_bounded_by_wait(self):
        s = snapshot(ages=[40, 40, 40, 40, 40])
        self.assertTrue(self.model.decide(s, [0], 1, ACTION)["feedback"]["hold"])
        bounded = self.model.decide(s, [0], 1, dict(ACTION, wait=12))
        self.assertFalse(bounded["feedback"]["eligible"])
        self.assertFalse(bounded["feedback"]["hold"])
        self.assertEqual(bounded["plan"]["admit"], 3)

    def test_no_hold_when_waiting_costs_nothing(self):
        model = Feedback(BASE, False)
        model.ticks["mixed"].extend([25.0] * 5)  # mixed == pure -> penalty 0
        self.assertFalse(model.decide(snapshot(), [0], 1, ACTION)["feedback"]["hold"])

    def test_free_slots_walks_queue_order(self):
        pending = [[50, 0, 128, 50, 0, i] for i in range(1, 5)]
        out = self.model.decide(snapshot(pending=pending, ages=[1] * 4), [0], 1, ACTION)
        self.assertEqual(out["feedback"]["free_slots"], 3)

    def test_due_request_releases_hold(self):
        seen = [0] * 6
        action = dict(ACTION, slack=1500)
        # At 1.0 s every short prompt still has more than 1.5 s of TTFT budget: hold.
        early = self.model.decide(snapshot(), seen, 1_000_000_000, action)
        self.assertFalse(early["feedback"]["due"])
        self.assertTrue(early["feedback"]["hold"])
        self.assertEqual(early["plan"]["admit"], 0)
        # At 2.5 s the 3 s deadline is 0.5 s away: due, so the gate opens.
        late = self.model.decide(snapshot(), seen, 2_500_000_000, action)
        self.assertTrue(late["feedback"]["due"])
        self.assertFalse(late["feedback"]["hold"])
        self.assertEqual(late["plan"]["admit"], 3)

    def test_legacy_action_keeps_the_old_report(self):
        action = dict(
            pack=4,
            wait=12,
            reserve=192,
            rank="fifo",
            seqs=16,
            budget=4096,
            watermark=0.0,
            coalesce=True,
        )
        out = self.model.decide(snapshot(), [0], 1, action)
        # main's report is a superset: optional keys stay present but neutral.
        self.assertIsNone(out["feedback"]["free_slots"])
        self.assertFalse(out["feedback"]["due"])
        self.assertEqual(out["feedback"]["due_ms"], 0)


if __name__ == "__main__":
    unittest.main()
