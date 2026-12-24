import unittest

from recursinfer.level2.streams.paired import compare
from recursinfer.replay import digest


def fixture():
    ids = [[4, 5, 6]]
    rows = []
    for v in [0, 1, 1, 0, 0, 1, 1, 0, 0, 1]:
        end = 10 - v

        def status(n, v=v):
            return {
                "ms": 1,
                "ranks": [
                    {
                        "rank": rank,
                        "pid": 4 + rank,
                        "version": v,
                        "covered": 40,
                        "counts": [0, n] if v else [n, 0],
                    }
                    for rank in [0, 1]
                ],
            }

        rows.append(
            {
                "version": v,
                "ids": ids,
                "ticks": [[2, 6, end]],
                "e2e_ms": end,
                "output": digest(ids),
                "start": status(0),
                "end": status(2),
            }
        )
    return rows


class PairedTest(unittest.TestCase):
    def test_rpc_erases_gain(self):
        stats = compare(fixture(), width=1, tokens=3, layers=40)
        self.assertEqual(stats["wins"], 5)
        self.assertEqual(stats["noise_pct"], 0)
        self.assertAlmostEqual(stats["gain_pct"], 100 / 9)
        self.assertEqual(stats["gain_with_rpc_pct"], 0)
        self.assertEqual(stats["native"]["median_step_ms"], 4)

    def test_reject_invalid_pairs(self):
        for bad in ({"pid": 2}, {"rank": 1}, {"counts": [1, 0]}, {"version": 0}):
            rows = fixture()
            rows[1]["end"]["ranks"][0].update(bad)
            with self.assertRaises(ValueError):
                compare(rows, width=1, tokens=3, layers=40)
        for bad in ({"ticks": [[3, 1, 9]]}, {"output": "bad"}, {"version": 0}):
            rows = fixture()
            rows[1].update(bad)
            with self.assertRaises(ValueError):
                compare(rows, width=1, tokens=3, layers=40)
