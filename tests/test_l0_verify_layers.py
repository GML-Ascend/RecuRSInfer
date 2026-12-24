"""Qwen4 checkpoint completeness, identity and execution order."""

import unittest

from recursinfer.operator_layers import ordered_sites


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        clean = {"rows": 0, "first": None, "last": 0, "max_abs": 0}
        self.sites = {"layers.1.ple": clean}
        for i in reversed(range(40)):
            kind = "linear_attn" if i % 4 != 3 else "self_attn"
            self.sites[f"layers.{i}.mlp"] = clean
            self.sites[f"layers.{i}.{kind}"] = clean

    def test_order(self):
        ordered = ordered_sites(self.sites, 20)
        self.assertEqual(len(ordered), 81)
        self.assertEqual(ordered[2]["site"], "ple")
        self.assertEqual(ordered[7]["site"], "self_attn")
        self.assertEqual(ordered[20]["layer"], 9)

    def test_reject_missing_site(self):
        del self.sites["layers.3.self_attn"]
        with self.assertRaises(ValueError):
            ordered_sites(self.sites, 20)

    def test_invalid_change(self):
        k = "layers.39.mlp"
        for data in [
            {"rows": 1, "first": 20, "max_abs": 1},
            {"last": 1},
            {"max_abs": float("inf")},
        ]:
            with self.subTest(data=data), self.assertRaises(ValueError):
                ordered_sites({**self.sites, k: dict(self.sites[k], **data)}, 20)
