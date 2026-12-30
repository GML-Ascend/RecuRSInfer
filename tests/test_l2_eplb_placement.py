import tempfile
import unittest
from pathlib import Path

from recursinfer.level2.eplb.placement import Placement


class PlacementTest(unittest.TestCase):
    def test_round_robin_and_swap_preserve_capacity(self):
        placement = Placement.round_robin(2, 8, 2)
        candidate = placement.swap(0, 0, 4)
        candidate.validate()
        self.assertEqual(len(candidate.rows[0]), len(placement.rows[0]))
        self.assertEqual(candidate.rows[0][0], 4)
        self.assertEqual(candidate.rows[0][4], 0)
        self.assertEqual(candidate.ranks_for_logical(0, 0), (1,))

    def test_snapshot_round_trip(self):
        placement = Placement.round_robin(1, 8, 2).swap(0, 1, 6)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "placement.json"
            placement.write_snapshot(path)
            loaded = Placement.from_snapshot(__import__("json").loads(path.read_text()))
            self.assertEqual(loaded.rows, placement.rows)


if __name__ == "__main__":
    unittest.main()
