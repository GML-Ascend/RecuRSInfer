import unittest

from recursinfer.level2.streams.dispatch import select


class SelectTests(unittest.TestCase):
    def setUp(self):
        self.policies = [
            {
                "version": k,
                "topology": "tp2",
                "phase": "decode",
                "scheduled": 16,
                "graph": 16,
                "prompt": 44,
                "budget": 24,
                "blocked": [],
                "net_ms": g,
                "rpc_ms": 1,
                "gain_pct": 6,
                "noise_pct": 2,
                "wins": 5,
            }
            for k, g in (("serial", 4), ("activation", 8))
        ]
        self.params = {
            "topology": "tp2",
            "width": 16,
            "lengths": [44] * 16,
            "budget": 24,
            "ready": {k: [(0, k), (1, k)] for k in ["serial", "activation"]},
            "recent_changes": 0,
        }

    def pick(self, **kw):
        return select(self.policies, **(self.params | kw))["choice"]

    def test_select(self):
        self.assertEqual(self.pick(), "activation")
        self.policies[1]["blocked"] = ["latency_limit"]
        self.assertEqual(self.pick(), "serial")
        self.policies[0]["blocked"] = ["different_outputs"]
        self.assertEqual(self.pick(), "native")

    def test_fallback(self):
        for params in (
            {"topology": "ep"},
            {"lengths": [44] * 15 + [1024]},
            {"ready": {}},
            {"recent_changes": 2},
        ):
            self.assertEqual(self.pick(**params), "native")
        with self.assertRaises(ValueError):
            self.pick(lengths=[44])
        self.policies.append(self.policies[0])
        with self.assertRaises(ValueError):
            self.pick()
