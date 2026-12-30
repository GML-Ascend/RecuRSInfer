import unittest
import tempfile

from recursinfer.level2.eplb.collector import ExpertLoadCollector
from recursinfer.level2.eplb.evaluator import HardwareProfile, LatencyEvaluator
from recursinfer.level2.eplb.optimizer import SwapOptimizer
from recursinfer.level2.eplb.placement import Placement
from recursinfer.level2.eplb.calibration import HardwareLatencyTable, LatencySample


class OptimizerTest(unittest.TestCase):
    def test_latency_table_round_trip_and_interpolation(self):
        table = HardwareLatencyTable([LatencySample(64, 8, 8, 32, 100, 10, 11, 110)])
        prediction = table.predict(64, 8, 8, 32)
        self.assertEqual(prediction["critical_path_us"], 110)
        with tempfile.TemporaryDirectory() as directory:
            path = f"{directory}/latency.json"
            table.write(path)
            self.assertEqual(HardwareLatencyTable.read(path).to_dict(), table.to_dict())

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
        candidate = optimizer.best(placement, collector.snapshot())
        self.assertTrue(candidate.is_keep_current)
        self.assertEqual(candidate.evaluation.net_gain_us, 0)

    def test_incremental_swap_matches_full_evaluation(self):
        placement = Placement.round_robin(1, 8, 2)
        collector = ExpertLoadCollector(1, 8, 2)
        collector.record(0, 0, [10, 9, 8, 7, 0, 0, 0, 0], step=0)
        collector.record(0, 1, [0, 0, 0, 0, 6, 5, 4, 3], step=0)
        snapshot = collector.snapshot()
        evaluator = LatencyEvaluator(HardwareProfile(expert_token_us=1.0))
        candidate = placement.swap(0, 0, 7)
        baseline = evaluator.evaluate(placement, placement, snapshot, horizon_steps=64)
        fast = evaluator.evaluate_swap(placement, candidate, snapshot, horizon_steps=64, baseline=baseline,
                                       prepared=evaluator.prepare_incremental(placement, snapshot))
        full = evaluator.evaluate(placement, candidate, snapshot, horizon_steps=64)
        self.assertAlmostEqual(fast.after.critical_path_us, full.after.critical_path_us)
        self.assertAlmostEqual(fast.net_gain_us, full.net_gain_us)


if __name__ == "__main__":
    unittest.main()
