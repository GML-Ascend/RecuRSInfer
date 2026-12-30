import unittest

from recursinfer.level2.eplb.adapter import ascend_mapping_callback, placement_to_physical_tensor
from recursinfer.level2.eplb.placement import Placement


class _FakeAscendState:
    def __init__(self):
        self.calls = []

    def apply_expert_placement(self, model_config, mapping, old, new):
        self.calls.append((model_config, mapping.tolist(), old, new))
        return {
            "applied": True,
            "mapping_version": 7,
            "elapsed_us": 12.5,
            "bytes_moved": 1024,
        }


class TestL2EplbAdapter(unittest.TestCase):
    @unittest.skipUnless(__import__('importlib').util.find_spec('torch'), 'torch is only available in the private NPU environment')
    def test_tensor_preserves_global_physical_rows(self):
        placement = Placement.round_robin(num_layers=2, num_logical_experts=4, ep_size=2)
        tensor = placement_to_physical_tensor(placement)
        self.assertEqual(tuple(tensor.shape), (2, 4))
        self.assertEqual(tensor.tolist(), [[0, 1, 2, 3], [0, 1, 2, 3]])

    def test_invalid_capacity_is_rejected_before_backend(self):
        with self.assertRaises(ValueError):
            placement_to_physical_tensor(Placement(1, 4, 2, ((0, 1, 2),)))

    @unittest.skipUnless(__import__('importlib').util.find_spec('torch'), 'torch is only available in the private NPU environment')
    def test_callback_requires_and_records_backend_confirmation(self):
        old = Placement.round_robin(1, 4, 2)
        new = old.swap(0, 1, 2)
        state = _FakeAscendState()
        apply = ascend_mapping_callback(state, model_config='cfg')
        result = apply(old, new)
        self.assertTrue(result.applied)
        self.assertEqual(result.mapping_version, 7)
        self.assertEqual(result.bytes_moved, 1024)
        self.assertEqual(state.calls[0][0], 'cfg')
        self.assertEqual(state.calls[0][1], [list(row) for row in new.rows])


if __name__ == "__main__":
    unittest.main()
