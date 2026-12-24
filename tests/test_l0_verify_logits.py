import tempfile
import unittest
from pathlib import Path

import numpy as np

from recursinfer.operator_logits import compare, locate
from recursinfer.replay import save


class LogitsTests(unittest.TestCase):
    def test_packing(self):
        m = {"lengths": [2, 2], "input_ids": [3, 4, 1, 2], "positions": [0, 1, 0, 1]}
        self.assertEqual(locate(m, [1, 2]), (1, 3))
        for change in [{"input_ids": [1, 2] * 2}, {"lengths": [3, 1]}, {"positions": [0, 1, 2, 3]}]:
            with self.assertRaises(ValueError):
                locate(m | change, [1, 2])

    def test_match_two_ranks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("solo", "trial"):
                for rank in [0, 1]:
                    d = root / name / f"rank{rank}"
                    d.mkdir(parents=True)
                    n = 1 if name == "solo" else 2
                    save(
                        d / "metadata.json",
                        {
                            "rank": rank,
                            "lengths": [2] * n,
                            "input_ids": [1, 2, 3, 4][-2 * n :],
                            "positions": [0, 1] * n,
                        },
                    )
                    np.save(d / "logits.npy", np.array([[3.0, 2.0], [0.0, 4.0]])[:n])
            result = compare(root / "solo", root / "trial")
            self.assertTrue(result["changed"])
            self.assertEqual(result["max_abs"], 3)
            self.assertEqual(result["trial"]["margin"], 4)
            for bad in (np.nan, 4.0):
                np.save(d / "logits.npy", np.array([[3.0, 2.0], [bad, 4.0]]))
                with self.assertRaises(ValueError):
                    compare(root / "solo", root / "trial")
