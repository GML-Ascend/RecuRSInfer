import unittest

from recursinfer.level2.eplb.collector import ExpertLoadCollector
from recursinfer.level2.eplb.evaluator import HardwareProfile, LatencyEvaluator
from recursinfer.level2.eplb.optimizer import SwapOptimizer
from recursinfer.level2.eplb.placement import Placement


class OptimizerTest(unittest.TestCase):
    def test_search_is_bounded_and_deterministic(self):
        placement = Placement.round_robin(1, 8, 2)
        collector = ExpertLoadCollector(1, 8, 4)
        for step in range(4):
            collector.record(0, 0, [10, 9, 8, 7, 0, 0, 0, 0], step=step)
            collector.record(0, 1, [0, 0, 0, 0, 6, 5, 4, 3], step=step)
        snapshot = collector.snapshot()
        optimizer = SwapOptimizer(LatencyEvaluator(HardwareProfile()), target_layers=1, budget=3)
        values = optimizer.search(placement, snapshot)
        self.assertLessEqual(len(values), 3)
        self.assertEqual(values[0].swaps, ((0, 7),))
        self.assertGreater(values[0].evaluation.net_gain_us, 0)

    def test_migration_cost_can_reject_gain(self):
        placement = Placement.round_robin(1, 8, 2)
        collector = ExpertLoadCollector(1, 8, 2)
        collector.record(0, 0, [10, 9, 8, 7, 0, 0, 0, 0], step=0)
        collector.record(0, 1, [0, 0, 0, 0, 6, 5, 4, 3], step=0)
        profile = HardwareProfile(migration_byte_us=1.0, mapping_update_us=1000)
        optimizer = SwapOptimizer(LatencyEvaluator(profile, bytes_per_expert=100), target_layers=1, budget=1)
        self.assertLess(optimizer.best(placement, collector.snapshot()).evaluation.net_gain_us, 0)


if __name__ == "__main__":
    unittest.main()
