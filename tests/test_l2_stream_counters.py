import unittest

from recursinfer.level2.streams.counters import FIELDS, join, nanoseconds


class CountersTest(unittest.TestCase):
    def test_exact_join_and_overlap(self):
        tick = 1798095574386279342
        self.assertEqual(nanoseconds("1798095574386279.342\t"), tick)
        h = []
        ops = []
        for stream, name, shape, ns in [
            ("7", "aclnnGroupedMatmulV5", "512,256;256,256,2048;;", tick),
            ("5", "aclnnMatmul", "64,256;2048,256", tick + 4000),
        ]:
            h.append(
                {
                    "stream": stream,
                    "task": "1",
                    "model": "9",
                    "name": name,
                    "start_ns": ns,
                    "duration_ns": 10000,
                }
            )
            ops.append(
                {
                    "Stream ID": stream,
                    "Op Name": name,
                    "Input Shapes": shape,
                    "Task ID": "1",
                    "Model ID": "9",
                    "Task Start Time(us)": f"{ns // 1000}.{ns % 1000:03d}",
                    "Task Duration(us)": "9.999",
                    **dict.fromkeys(FIELDS, 1),
                }
            )

        def run():
            return join(ops, h, "5", "7", expected=1)

        point = run()[0]
        self.assertEqual(point["overlap_us"], 6)
        self.assertEqual(point["down_outside_gmm2_us"], 4)
        for key, bad in [
            ("aic_total_cycles", 0),
            ("Task ID", "2"),
            ("Task Duration(us)", "9.998"),
            ("Input Shapes", "unknown"),
        ]:
            prev = ops[1][key]
            ops[1][key] = bad
            with self.assertRaises(ValueError):
                run()
            ops[1][key] = prev
        ops.append(ops[-1])
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            run()
