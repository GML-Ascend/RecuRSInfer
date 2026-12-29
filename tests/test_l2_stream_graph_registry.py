import unittest

from recursinfer.level2.streams.graph_registry import GraphRegistry


class GraphRegistryTest(unittest.TestCase):
    def setUp(self):
        self.registry = GraphRegistry([1, 16, 64])
        for key, variant in self.registry.capture_plan():
            if variant == "native" or key.bucket == 64:
                self.registry.register(key.bucket, variant, f"{key.bucket}-{variant}", query_len=key.query_len)

    def test_plan_and_bucket_padding(self):
        self.assertEqual(len(self.registry.capture_plan()), 6)
        selected = self.registry.select(7, preferred="native")
        self.assertEqual(selected.key.bucket, 16)
        self.assertEqual(selected.padding, 9)
        self.assertEqual(selected.graph, "16-native")

    def test_early_falls_back_until_ready(self):
        selected = self.registry.select(16, preferred="early")
        self.assertEqual(selected.variant, "native")
        self.assertEqual(selected.reason, "preferred_unready")
        selected = self.registry.select(64, preferred="early")
        self.assertEqual(selected.variant, "early")
        self.assertEqual(selected.reason, "selected")

    def test_unsupported_batch_uses_eager_fallback(self):
        selected = self.registry.select(65, preferred="early")
        self.assertFalse(selected.use_graph)
        self.assertEqual(selected.reason, "unsupported_batch")
        self.assertIsNone(selected.key)

    def test_selection_requires_step_boundary(self):
        with self.assertRaises(ValueError):
            self.registry.select(1, at_step_boundary=False)

    def test_snapshot_is_serializable(self):
        snapshot = self.registry.snapshot()
        self.assertEqual(snapshot["buckets"], [1, 16, 64])
        self.assertTrue(snapshot["ready"]["64:1:early"])
