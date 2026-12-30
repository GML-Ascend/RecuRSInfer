"""Ordering, pinning, whole-prompt packing and KV admission in admission.optimize."""

import unittest

from recursinfer.level2.scheduling.admission import optimize


def by_prompt(values):
    def estimator(model, prompt, done, limit):
        value = values.get(prompt, 10)
        return dict(p50=1, p90=value, support=5, service50_ms=value, service90_ms=value)

    return estimator


def snap(pending, **kw):
    data = dict(
        live=[],
        pending=pending,
        ages=[1] * len(pending),
        slots=16,
        budget=4096,
        cap=100,
        guard=0,
        sizes=[100],
        protected=False,
    )
    data.update(kw)
    return data


class Admission(unittest.TestCase):
    def test_default_order_pins_anchor_then_shortest_first(self):
        pending = [
            [100, 0, 128, 100, 0, 0],
            [500, 0, 128, 500, 0, 1],
            [50, 0, 128, 50, 0, 2],
        ]
        out = optimize(
            snap(pending), dict(anchors=1), estimator=by_prompt({100: 100, 500: 500, 50: 50})
        )
        self.assertEqual(out["order"], [1, 2, 0])
        self.assertEqual(out["plan"]["admit"], 3)

    def test_protected_head_stays_first(self):
        pending = [[100, 0, 128, 100, 0, 0], [500, 0, 128, 500, 0, 1]]
        out = optimize(
            snap(pending, ages=[24, 1], protected=True),
            dict(anchors=1),
            estimator=by_prompt({100: 100, 500: 500}),
        )
        self.assertEqual(out["order"], [0, 1])

    def test_whole_packing_skips_a_prompt_that_does_not_fit(self):
        pending = [[600, 0, 128, 600, 0, 0], [500, 0, 128, 500, 0, 1], [300, 0, 128, 300, 0, 2]]
        action = lambda: [0, 1, 2]
        out = optimize(
            snap(pending, budget=1000),
            dict(anchors=2),
            estimator=by_prompt({600: 600, 500: 500, 300: 300}),
            priority=action,
            whole=True,
        )
        self.assertEqual(out["order"], [0, 2, 1])
        self.assertEqual(out["plan"]["admit"], 2)
        wider = optimize(
            snap(pending, budget=1500),
            dict(anchors=2),
            estimator=by_prompt({600: 600, 500: 500, 300: 300}),
            priority=action,
            whole=True,
        )
        self.assertEqual(wider["plan"]["admit"], 3)

    def test_kv_cap_limits_the_batch_and_peak_is_reported(self):
        pending = [[500, 0, 128, 500, 0, 0], [500, 0, 128, 500, 0, 1]]
        out = optimize(
            snap(pending, cap=10), dict(anchors=1), estimator=by_prompt({500: 500})
        )
        self.assertEqual(out["plan"]["admit"], 1)
        self.assertEqual(out["plan"]["peak"], 10)

    def test_no_progress_without_live_requests_returns_plan_none(self):
        pending = [[900, 0, 128, 900, 0, 0]]
        out = optimize(
            snap(pending, budget=100, cap=5), dict(anchors=1), estimator=by_prompt({900: 900})
        )
        self.assertIsNone(out["plan"])
        self.assertEqual(out["order"], [0])

    def test_live_requests_block_admission_without_returning_none(self):
        live = [[10, 9, 128, 9, 1, 0]]
        pending = [[900, 0, 128, 900, 0, 1]]
        out = optimize(
            snap(pending, live=live, budget=100, cap=2),
            dict(anchors=1),
            estimator=by_prompt({9: 9, 900: 900}),
        )
        self.assertEqual(out["plan"]["admit"], 0)
        self.assertEqual(out["order"], [0])


if __name__ == "__main__":
    unittest.main()
