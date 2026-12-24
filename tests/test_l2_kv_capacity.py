from types import SimpleNamespace
from unittest import TestCase

from recursinfer.level2.kv.capacity import capacity


class CircularBufferManager:
    block_size = 8


class FullAttentionManager:
    block_size = 1152


class AscendMambaManager:
    block_size = 16


class CapacityTests(TestCase):
    def test_mixed_managers_and_reserved_block(self):
        manager = SimpleNamespace(
            coordinator=SimpleNamespace(
                single_type_managers=[SimpleNamespace(block_size=8), AscendMambaManager()]
            ),
            block_pool=SimpleNamespace(get_num_free_blocks=lambda: 4),
        )
        # Nine computed tokens occupy two 8-token blocks and one 16-token block.
        self.assertEqual(capacity(manager, 20, [[18, 9]]), dict(sizes=[8, 16], cap=7, guard=1))
        self.assertEqual(capacity(manager, 7, [[18, 9]])["cap"], 6)
        self.assertEqual(capacity(manager, 20, [])["cap"], 4)

    def test_circular_buffer_manager_uses_fixed_block_count(self):
        manager = SimpleNamespace(
            coordinator=SimpleNamespace(
                single_type_managers=[CircularBufferManager(), FullAttentionManager()]
            ),
            block_pool=SimpleNamespace(get_num_free_blocks=lambda: 10),
        )
        # 2304 computed tokens = 1 fixed circular block + 2 full-attention blocks = 3 (not 290).
        self.assertEqual(capacity(manager, 100, [[2400, 2304]]), dict(sizes=[None, 1152], cap=13, guard=0))
