from unittest import TestCase

from recursinfer.level1.kv.layout import (
    GroupSpec,
    block_override,
    blocks,
    inspect_group_specs,
    shared_prefix_savings,
    validate_kv_dtype,
    validate_override,
)


class CircularBufferManager:
    block_size = 8


class RawTailManager:
    block_size = 4


class FullAttentionManager:
    def __init__(self, block_size):
        self.block_size = block_size


class AscendMambaManager:
    def __init__(self, block_size):
        self.block_size = block_size


class BlockOverrideTests(TestCase):
    def test_automatic_and_fixed_capacity(self):
        self.assertEqual(block_override(None), "")
        validate_override([], None)
        args = ["--num-gpu-blocks-override", block_override(48)]
        validate_override(args, 48)
        for expected in (None, 24):
            with self.assertRaises(ValueError):
                validate_override(args, expected)
        # Missing value at end of args must raise ValueError, not IndexError.
        with self.assertRaises(ValueError):
            validate_override(["--num-gpu-blocks-override"], 48)
        for invalid in (0, -1, True):
            with self.assertRaises(ValueError):
                block_override(invalid)

    def test_blocks_non_positive_and_hybrid_specs(self):
        self.assertEqual(blocks((8, 16), 0), 0)
        self.assertEqual(blocks((8, 16), -5), 0)
        self.assertEqual(blocks((8, 16), 9), 3)

        # Qwen4-35B-A3B: 1 CircularBuffer(8) + 1 FullAttention(1152) + 4 AscendMamba(1152)
        qwen4_specs = inspect_group_specs(
            [CircularBufferManager(), FullAttentionManager(1152)] + [AscendMambaManager(1152)] * 4
        )
        # 2304 tokens = 1 fixed ring block + 5 * 2 linear blocks = 11 (NOT 288 + 10 = 298)
        self.assertEqual(blocks(qwen4_specs, 2304), 11)
        self.assertFalse(qwen4_specs[0].prefix_cacheable)

        # GLM-5.3-Flash: 1 FullAttention(2176) + 1 RawTail(4) + 3 AscendMamba(2176)
        glm_specs = inspect_group_specs(
            [FullAttentionManager(2176), RawTailManager()] + [AscendMambaManager(2176)] * 3
        )
        # 2176 tokens = 1 fixed tail block + 4 * 1 linear blocks = 5 (NOT 544 + 4 = 548)
        self.assertEqual(blocks(glm_specs, 2176), 5)

        specs = (
            GroupSpec(8, kind="CircularBufferManager", fixed_blocks=1, prefix_cacheable=False),
            GroupSpec(1152, kind="attention"),
            GroupSpec(1152, kind="mamba"),
        )
        self.assertEqual(shared_prefix_savings(specs, 2304, 4), 12)
        self.assertEqual(shared_prefix_savings(specs, 2304, 1), 0)
        self.assertEqual(validate_kv_dtype("int8"), "int8")
        with self.assertRaises(ValueError):
            validate_kv_dtype("int4")
