import unittest
from collections import Counter

from recursinfer.level2.streams.opportunities import (
    WAIT,
    flag_asymmetry,
    scan,
    shared_windows,
)


class OpportunitiesTest(unittest.TestCase):
    def test_sites_by_stream_and_neighbors(self):
        rows = [
            {"start_ns": i * 10000, "duration_ns": d, "stream": "3", "type": name, "name": name}
            for i, (d, name) in enumerate(
                [(1, "a"), (1000, WAIT), (1, "b"), (1, "a"), (3000, WAIT), (1, "b")]
            )
        ]
        summary = {
            "hardware": dict(Counter(x["name"] for x in rows)),
            "source_slices": 6,
            "insight_slices": 6,
        }
        _, sites = scan(reversed(rows), summary)
        self.assertEqual(
            sites,
            [
                {
                    "before": "a",
                    "after": "b",
                    "stream": "3",
                    "tied": False,
                    "count": 2,
                    "total_us": 4,
                    "median_us": 2,
                    "p95_us": 3,
                }
            ],
        )
        flags = flag_asymmetry([{"rank": 0, "sites": sites}, {"rank": 1, "sites": []}])
        self.assertEqual(flags[0]["reason"], "missing_peer")
        self.assertFalse(
            flag_asymmetry(
                [{"rank": 0, "sites": sites}, {"rank": 1, "sites": [dict(sites[0], stream="4")]}]
            )
        )
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            scan(rows[:-1], summary)
        rows[1]["start_ns"] = 0
        self.assertTrue(any(x["tied"] for x in scan(rows, summary)[1]))
        rows[0]["duration_ns"] = -1
        with self.assertRaisesRegex(ValueError, "Malformed"):
            scan(rows, summary)

    def test_branch_dependency_and_wait_removal(self):
        def lane(names):
            return [(i * 10, i * 10 + 5, n, n) for i, n in enumerate(names)]

        main = lane(
            [
                "aclnnGroupedMatmul",
                "SwiGlu",
                "aclnnGroupedMatmul",
                "cast",
                "abs",
                "MoeTokenUnpermute",
                WAIT,
                "aclnnAdd",
            ]
        )
        shared = lane(
            [WAIT, "SwiGlu", WAIT, "aclnnMatmul", "aclnnMatmul", "aclnnSigmoid", "aclnnMul"]
        )
        for wait in (True, False):
            a = shared.copy()
            a[1] = (16, 19, "SwiGlu", "compute")
            if not wait:
                del a[2]
            row = shared_windows({"0": main, "1": a}, expected=1, tp_only=True)["layer_ns"][0]
            self.assertEqual(row["merge_start"], 55)
            self.assertEqual(row["after"], 5 if wait else 0)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            shared_windows({"0": main}, expected=1, tp_only=True)
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            shared_windows({"0": main, "1": shared}, expected=1, tp_only=True)
