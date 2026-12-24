import unittest

from recursinfer.level2.streams.recurrent import recurrent


class RecurrentTest(unittest.TestCase):
    def setUp(self):
        self.data = [
            {
                "phase": "decode",
                "graph_size": 64,
                "topology": "TP2",
                "ranks": [
                    {
                        "rank": i,
                        "source_sha256": f"{j}-{i}",
                        "sites": [
                            {
                                "before": "matmul",
                                "after": "SwiGlu",
                                "median_us": 90 + j + i,
                                "count": 160,
                                "tied": False,
                            },
                            {
                                "before": "SwiGlu",
                                "after": "down",
                                "median_us": 29 + j + i,
                                "count": 160,
                                "tied": False,
                            },
                        ],
                    }
                    for i in range(2)
                ],
            }
            for j in range(2)
        ]

    def test_common(self):
        found = recurrent(self.data, occurrences=160)
        self.assertEqual([x["floor_us"] for x in found], [90, 29])
        self.assertTrue(all(x["requires_dependency_review"] for x in found))
        last = self.data[-1]["ranks"][1]["sites"]
        last[0]["tied"] = True
        last.append(last[1].copy())
        self.assertEqual(recurrent(self.data, occurrences=160), [])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            recurrent([self.data[0]] * 2, occurrences=160)
        self.data[-1]["graph_size"] = 1
        with self.assertRaises(ValueError):
            recurrent(self.data, occurrences=160)
