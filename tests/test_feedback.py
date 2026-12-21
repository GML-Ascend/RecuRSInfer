import unittest

from recursinfer.feedback import WINDOW, Feedback
from recursinfer.utility import estimate


class OnlineFeedback(unittest.TestCase):
    def setUp(self):
        self.s = dict(
            live=[[33, 32, 127, 32, 1, 0]],
            pending=[[20, 0, 128, 20, 0, 1]],
            ages=[1],
            slots=16,
            budget=4096,
            cap=47,
            guard=3,
            sizes=[128],
            protected=False,
        )
        self.base = dict(
            slope=1,
            residuals=[[0, False]] * 5,
            anchors=2,
            decode_ms=25,
            decode90_ms=25,
            latency=dict(pure_ms=25, mix_ms=320),
        )
        self.m = Feedback(self.base, True)
        self.f = Feedback(self.base, False)

    def test_same_start_and_rolling_window(self):
        self.assertEqual(self.m.decide(self.s, [1, 2], 3), self.f.decide(self.s, [1, 2], 3))
        base_key = self.f.key
        for _ in range(WINDOW + 1):
            for f in (self.f, self.m):
                f.release(30, 8, 128)
        self.assertEqual(self.m.estimate(30, 0, 128), (8, 8, WINDOW))
        self.assertEqual(self.f.estimate(30, 0, 128), (30, 30, 5))
        self.assertEqual(self.f.key, base_key)
        self.assertNotEqual(self.m.key, base_key)
        self.assertEqual(len(self.base["residuals"]), 5)

    def test_censored_survival(self):
        for _ in range(WINDOW):
            self.m.release(30, 18, 18)
        self.assertEqual(self.m.estimate(30, 0, 128), (128, 128, WINDOW))
        self.assertEqual(self.m.estimate(30, 20, 128), (108, 108, 0))
        self.m.release(30, 0, 128)
        self.assertEqual(self.m.samples, WINDOW)

    def test_prediction_parity_before_adaptation(self):
        base = dict(self.base, residuals=[[4, False], [10, True], [-3, False], [1, False]])
        f = Feedback(base, True)
        for done in range(39):
            x = estimate(base, 25, done, 42)
            self.assertEqual(f.estimate(25, done, 42), (x["p50"], x["p90"], x["support"]))

    def test_latency_after_dispatch_only(self):
        for i in range(6):
            start = i * 2_000_000_000
            for f in (self.m, self.f):
                f.dispatched(start, [1, 2])
                f.start(start + 300_000_000)
                f.start(start + 310_000_000)
                f.dispatched(start + 350_000_000, [1, 1])
                f.start(start + 371_000_000)
                f.dispatched(start + 400_000_000, [250])
                f.start(start + 600_000_000)
        self.assertEqual(self.m.costs(), (21, 300))
        self.assertEqual(self.m.updates, 12)
        self.assertEqual(self.f.costs(), (25, 320))
        self.assertEqual(self.f.updates, 0)

    def test_drain_does_not_update_model(self):
        self.m.dispatched(10_000_000, [1, 1])
        self.assertEqual(self.m.updates, 0)
        self.m.dispatched(30_000_000, [1, 1])
        self.assertEqual(self.m.updates, 1)
        self.assertEqual(list(self.m.ticks["pure"]), [20])
        # A drained wave has no next recorded dispatch. The next model activation
        # disconnects the previous timing interval, preserving the actual samples.
        self.m.last = None
        self.m.dispatched(500_000_000, [1, 12])
        self.assertEqual(self.m.updates, 1)
        self.m.dispatched(800_000_000, [1])
        self.assertEqual(list(self.m.ticks["mixed"]), [300])
        self.assertEqual(self.m.updates, 2)

    def test_multiple_decisions_no_starvation(self):
        for age in (1, 2, 3):
            r = self.m.decide(dict(self.s, ages=[age]), [0, 50_000_000], 50_000_000)
            self.assertTrue(r["feedback"]["hold"])
            self.assertEqual(r["plan"]["admit"], 0)
        for kw in (dict(protected=True), dict(ages=[23]), dict(cap=4)):
            self.assertFalse(self.m.decide(dict(self.s, **kw), [1, 2], 3)["feedback"]["eligible"])
