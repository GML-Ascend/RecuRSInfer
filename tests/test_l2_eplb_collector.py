import unittest

from recursinfer.level2.eplb.collector import ExpertLoadCollector


class CollectorTest(unittest.TestCase):
    def test_window_and_conservation(self):
        collector = ExpertLoadCollector(1, 4, window_steps=2)
        for step in range(3):
            collector.record(0, 0, [2, 1, 0, 0], [2, 1, 0, 0], step=step, phase="decode")
            collector.record(0, 1, [0, 0, 1, 1], [0, 0, 1, 1], step=step, phase="decode")
        snapshot = collector.snapshot("decode")
        self.assertEqual(snapshot.samples, 4)
        self.assertEqual(sum(snapshot.logical_by_layer[0]), 10)
        self.assertEqual(sum(snapshot.rank_loads(0)), 10)
        self.assertGreater(snapshot.imbalance(0), 0)

    def test_phase_filter(self):
        collector = ExpertLoadCollector(1, 2, 4)
        collector.record(0, 0, [1, 0], phase="prefill", step=0)
        collector.record(0, 0, [0, 2], phase="decode", step=1)
        self.assertEqual(collector.snapshot("prefill").logical_by_layer[0], [1, 0])
        self.assertEqual(collector.snapshot("decode").logical_by_layer[0], [0, 2])

    def test_source_rank_is_separate_from_physical_rank(self):
        collector = ExpertLoadCollector(1, 4, 8)
        collector.record(0, 1, {2: 3}, {2: 3}, source_rank=0, step=0)
        snapshot = collector.snapshot()
        self.assertEqual(snapshot.source_by_layer_rank_logical[0][0][2], 3)
        self.assertEqual(snapshot.rank_loads(0), [3])


if __name__ == "__main__":
    unittest.main()
