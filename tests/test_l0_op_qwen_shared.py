import unittest

from recursinfer.level0.operators.qwen_shared import segments


class PrefillTest(unittest.TestCase):
    def test_exact_rows_only(self):
        for a, b in (([2706], 2706), ([2706, 60], 2800), ([1] * 16, 16), ([], 0)):
            self.assertEqual(segments(a, b), ())
        for n in (1, 60, 64):
            self.assertEqual(segments([n, 2706], n + 2706), (n, 2706))

    def test_invalid_lengths(self):
        for x in (-1, True, 0, None):
            with self.assertRaises(ValueError):
                segments([x, 2706], 2706)
