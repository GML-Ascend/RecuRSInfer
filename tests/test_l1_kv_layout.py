from unittest import TestCase

from recursinfer.level1.kv.layout import block_override, validate_override


class BlockOverrideTests(TestCase):
    def test_automatic_and_fixed_capacity(self):
        self.assertEqual(block_override(None), "")
        validate_override([], None)
        args = ["--num-gpu-blocks-override", block_override(48)]
        validate_override(args, 48)
        for expected in (None, 24):
            with self.assertRaises(ValueError):
                validate_override(args, expected)
        for invalid in (0, -1, True):
            with self.assertRaises(ValueError):
                block_override(invalid)
