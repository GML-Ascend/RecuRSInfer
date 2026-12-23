"""Check the same paths that contributors see in docs/TEAM.md."""

from dataclasses import replace
from unittest import TestCase

from tools.scope import ROOT, lookup, read_table, repository_files


class ScopeTests(TestCase):
    def test_coverage(self):
        areas = read_table()
        for path in repository_files():
            with self.subTest(path=path):
                lookup(areas, path)
        for area in areas:
            for path in area.paths:
                if "*" not in path:
                    self.assertTrue((ROOT / path).exists(), path)

    def test_nested_packages_and_test_prefixes(self):
        areas = read_table()
        expected = {
            "recursinfer/level1/kv/__init__.py": "L1-KV",
            "recursinfer/level2/kv/capacity.py": "L2-KV",
            "recursinfer/level2/scheduling/admission.py": "L2-SCHED",
            "recursinfer/scheduler.py": "CORE-ENGINE",
            "tests/test_l2_kv_release.py": "L2-KV",
            "tests/test_l2_sched_order.py": "L2-SCHED",
        }
        for path, key in expected.items():
            self.assertEqual(lookup(areas, path).key, key)

    def test_reject_ambiguous_or_unknown_paths(self):
        areas = read_table()
        area = lookup(areas, "serve.sh")
        with self.assertRaises(ValueError):
            lookup([*areas, replace(area, key="OTHER")], "serve.sh")
        with self.assertRaises(ValueError):
            lookup(areas, "recursinfer/level2/no_component/file.py")
        with self.assertRaises(ValueError):
            lookup(areas, "recursinfer/level2/kv/../scheduling/admission.py")
