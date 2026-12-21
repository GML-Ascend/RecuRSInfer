"""Remaining-token estimates, release boundaries and KV admission."""

from unittest import TestCase

from recursinfer.utility import blocks, estimate, optimize, peak_blocks, probability


class UtilityTests(TestCase):
    def setUp(self):
        self.model = dict(
            slope=1, residuals=[[-80, False]] * 6, decode_ms=240, decode90_ms=240, anchors=1
        )

    def test_condition_on_survival(self):
        p = estimate(self.model, 1580, 1000, 2048)
        self.assertEqual(p["p50"], 500)
        self.assertEqual(p["service50_ms"], 120000)
        self.assertEqual(estimate(self.model, 100, 22, 32)["p90"], 10)
        self.assertEqual(estimate(self.model, 1200, 10, 58)["p90"], 48)

    def test_release_boundary(self):
        # Request B finishes before A crosses the next allocation boundary.
        self.assertEqual(peak_blocks([(2, 4), (2, 2)], (4,)), 2)
        self.assertEqual(peak_blocks([(2, 4), (2, 3)], (4,)), 2)
        self.assertEqual(peak_blocks([(2, 4), (2, 4)], (4,)), 4)
        self.assertEqual(peak_blocks([], (4,)), 0)

    def test_pin_and_guard(self):
        snapshot = dict(
            pending=[[n, 0, 2400, n, 0, i] for i, n in enumerate([400, 120, 240, 800])],
            live=[],
            ages=[3, 2, 2, 1],
            cap=12,
            guard=3,
            sizes=[1152, 12288, 12288, 12288],
            protected=False,
            budget=4096,
            slots=16,
        )
        choice = optimize(snapshot, self.model)
        self.assertEqual(choice["order"][:2], [3, 1])
        self.assertLessEqual(choice["plan"]["peak"], 9)
        self.assertEqual(choice["plan"]["admit"], 2)
        snapshot["protected"] = True
        self.assertEqual(optimize(snapshot, self.model)["order"][0], 0)

    def test_empirical_censoring(self):
        self.assertEqual(probability([(5, False), (10, True)], 0.9, 100), 100)
        self.assertEqual(probability([(5, False), (10, True)], 0.5, 100), 5)
        self.assertEqual(probability([(5, True), (10, False)], 0.5, 100), 10)
        self.assertEqual(probability([], 0.5, 123), 123)

    def test_hybrid_allocation(self):
        sizes = (1152, 12288, 12288, 12288)
        self.assertEqual([blocks(sizes, t) for t in [0, 1, 1152, 1153, 8192]], [0, 4, 4, 5, 11])
