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
        controller.record(0, 0, [10, 9, 8, 7], step=0)
        controller.record(0, 1, [0, 0, 6, 5], step=0)
        candidate = controller.decide()
        self.assertIsNotNone(candidate)
        with self.assertRaises(RuntimeError):
            controller.apply_candidate(candidate, safe_point=False)

    def test_record_outcome_persists_measured_net_gain(self):
        config = EplbConfig(num_layers=1, num_logical_experts=4, ep_size=2, enabled=True, min_windows=1)
        with tempfile.TemporaryDirectory() as directory:
            controller = EplbController(config, backend=InMemoryMigrationBackend(), run_dir=directory)
            controller.record(0, 0, [10, 9, 8, 7], step=0)
            controller.record(0, 1, [0, 0, 6, 5], step=0)
            candidate = controller.decide()
            self.assertIsNotNone(candidate)
            outcome = controller.record_outcome(
                candidate,
                actual_before_us=1000,
                actual_after_us=900,
                actual_migration_us=200,
                effective_steps=4,
                kept=True,
            )
            self.assertEqual(outcome["actual_net_gain_us"], 200.0)
            records = controller.experience.read()
            self.assertEqual(records[-1]["event"], "outcome")
            self.assertEqual(records[-1]["actual_net_gain_us"], 200.0)

    def test_negative_history_rejects_same_layout(self):
        config = EplbConfig(num_layers=1, num_logical_experts=4, ep_size=2, enabled=True, min_windows=1)
        with tempfile.TemporaryDirectory() as directory:
            controller = EplbController(config, backend=InMemoryMigrationBackend(), run_dir=directory, workload_key="same")
            controller.record(0, 0, [10, 9, 8, 7], step=0)
            controller.record(0, 1, [0, 0, 6, 5], step=0)
            first = controller.decide()
            self.assertIsNotNone(first)
            controller.record_outcome(first, actual_before_us=1000, actual_after_us=1200, effective_steps=1, kept=False)
            second = controller.decide()
            self.assertIsNone(second)
            self.assertEqual(controller.last_decision_reason, "historical_candidate_was_negative")

    def test_positive_history_reuses_layout_without_search(self):
        config = EplbConfig(num_layers=1, num_logical_experts=4, ep_size=2, enabled=True, min_windows=1)
        with tempfile.TemporaryDirectory() as directory:
            first = EplbController(config, backend=InMemoryMigrationBackend(), run_dir=directory, workload_key="reuse")
            first.record(0, 0, [10, 9, 8, 7], step=0)
            first.record(0, 1, [0, 0, 6, 5], step=0)
            candidate = first.decide()
            first.record_outcome(candidate, actual_before_us=1000, actual_after_us=900,
                                 actual_migration_us=100, effective_steps=4, kept=True)

            second = EplbController(config, backend=InMemoryMigrationBackend(), run_dir=directory, workload_key="reuse")
            second.record(0, 0, [10, 9, 8, 7], step=0)
            second.record(0, 1, [0, 0, 6, 5], step=0)
            reused = second.decide()
            self.assertIsNotNone(reused)
            self.assertEqual(second.last_decision_reason, "historical_layout_reused")
            self.assertEqual(reused.placement, candidate.placement)


if __name__ == "__main__":
    unittest.main()
