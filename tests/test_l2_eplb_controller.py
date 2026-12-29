import tempfile
import unittest

from recursinfer.level2.eplb.config import EplbConfig
from recursinfer.level2.eplb.controller import EplbController
from recursinfer.level2.eplb.migration import InMemoryMigrationBackend


class ControllerTest(unittest.TestCase):
    def test_commit_and_restore(self):
        config = EplbConfig(num_layers=1, num_logical_experts=8, ep_size=2, enabled=True, min_windows=1, window_steps=2, imbalance_threshold=0)
        with tempfile.TemporaryDirectory() as directory:
            controller = EplbController(config, backend=InMemoryMigrationBackend(), run_dir=directory)
            for step in range(2):
                controller.record(0, 0, [10, 9, 8, 7, 0, 0, 0, 0], step=step)
                controller.record(0, 1, [0, 0, 0, 0, 6, 5, 4, 3], step=step)
            candidate = controller.decide()
            self.assertIsNotNone(candidate)
            result = controller.apply_candidate(candidate, safe_point=True)
            self.assertTrue(result.applied)
            self.assertNotEqual(controller.placement, controller.original)
            restored = controller.restore(safe_point=True)
            self.assertTrue(restored.restored)
            self.assertEqual(controller.placement, controller.original)

    def test_safe_point_is_required(self):
        config = EplbConfig(num_layers=1, num_logical_experts=4, ep_size=2, enabled=True, min_windows=1)
        controller = EplbController(config, backend=InMemoryMigrationBackend())
        controller.record(0, 0, [10, 0, 0, 0], step=0)
        controller.record(0, 1, [0, 0, 1, 1], step=0)
        candidate = controller.decide()
        self.assertIsNotNone(candidate)
        with self.assertRaises(RuntimeError):
            controller.apply_candidate(candidate, safe_point=False)


if __name__ == "__main__":
    unittest.main()
