import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

from recursinfer.level1.distributed import accuracy, migrate


def fake_checkpoint(root):
    root.mkdir(parents=True)
    (root / "config.json").write_text(
        json.dumps({"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe"})
    )
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "s1.safetensors", "b": "s1.safetensors"}})
    )
    (root / "s1.safetensors").write_bytes(b"x")
    (root / "tokenizer-compat").mkdir()
    (root / "tokenizer-compat" / "tokenizer.json").write_text("{}")
    return root


class AccuracyTests(TestCase):
    def test_tasks_cover_three_kinds(self):
        rows = accuracy.tasks()
        self.assertEqual(len(rows), 256)
        self.assertEqual([sum(r["kind"] == k for r in rows) for k in ("digits", "words", "sums")], [96, 96, 64])
        self.assertEqual(len({r["id"] for r in rows}), 256)
        self.assertTrue(all("<|im_start|>user" in r["prompt"] for r in rows))

    def test_score_and_gates(self):
        rows = [dict(r, text=r["answer"], ids=[1, 2, 3]) for r in accuracy.tasks()[:6]]
        metrics = accuracy.score(rows)
        self.assertEqual(metrics["copy_exact"], 1.0)
        self.assertIsNone(metrics["token_agreement"])
        self.assertEqual(accuracy.gates(metrics), dict(copy_exact=True, token_agreement=None))

        rows = [dict(r, text=r["answer"], ids=[7]) for r in accuracy.tasks()[:100]]
        rows[0]["text"] = "wrong"
        metrics = accuracy.score(rows)
        self.assertAlmostEqual(metrics["copy_exact"], 0.99)
        self.assertTrue(accuracy.gates(metrics)["copy_exact"])
        rows[1]["text"] = "wrong"
        self.assertFalse(accuracy.gates(accuracy.score(rows))["copy_exact"])

    def test_token_agreement(self):
        self.assertEqual(accuracy.token_agreement([1, 2, 3], [1, 2, 3]), 1.0)
        self.assertAlmostEqual(accuracy.token_agreement([1, 2, 3], [1, 2, 4]), 2 / 3)
        self.assertAlmostEqual(accuracy.token_agreement([1, 2], [1, 2, 3]), 2 / 3)
        self.assertEqual(accuracy.token_agreement([], []), 1.0)

    def test_logit_gate(self):
        ref = {"a": -0.1, "b": -2.5, "c": -3.0}
        same = accuracy.logit_gate(ref, ref)
        self.assertTrue(same["passes"])
        self.assertEqual(same["kl"], 0.0)
        self.assertEqual(same["delta"], 0.0)
        bad = accuracy.logit_gate(ref, {"a": -0.5, "b": -1.5, "c": -3.0})
        self.assertTrue(bad["top1"])
        self.assertFalse(bad["passes"])
        self.assertGreater(bad["delta"], accuracy.LOGPROB_CEILING)


def fake_stage(source, target):
    """stage_qwen4.stage without symlinks, so the check runs on any platform."""
    target.mkdir(parents=True)
    config = (source / "config.json").read_text().replace("Qwen4Moe", "Qwen4Exp")
    (target / "config.json").write_text(config)
    for name in ("model.safetensors.index.json", "s1.safetensors"):
        if (source / name).exists():
            (target / name).write_bytes((source / name).read_bytes())
    (target / "tokenizer-compat").mkdir()
    (target / "tokenizer-compat" / "tokenizer.json").write_text("{}")


class GateTests(TestCase):
    def test_gates_merge_metrics_without_duplicate_keys(self):
        rows = [dict(r, text=r["answer"], ids=[1, 2, 3]) for r in accuracy.tasks()[:6]]
        metrics = accuracy.score(rows)
        gates = migrate._gates(dict(view="v", shards=2), ["served"], metrics)
        self.assertEqual(gates["G0"], dict(passed=True, view="v", shards=2))
        self.assertEqual(gates["G1"], dict(passed=True, models=["served"]))
        self.assertTrue(gates["G2"]["passed"])
        self.assertEqual(gates["G2"]["copy_exact"], 1.0)
        self.assertEqual(gates["G2"]["checks"], dict(copy_exact=True, token_agreement=None))
        self.assertIsNone(gates["G3"]["passed"])

    def test_gates_fail_when_copy_exact_below_floor(self):
        rows = [dict(r, text=("wrong" if i < 2 else r["answer"]), ids=[1]) for i, r in enumerate(accuracy.tasks()[:100])]
        gates = migrate._gates(dict(view="v", shards=1), ["served"], accuracy.score(rows))
        self.assertFalse(gates["G2"]["passed"])
        self.assertFalse(gates["G2"]["checks"]["copy_exact"])


class PrepareTests(TestCase):
    def test_prepare_checks_view_structure(self):
        with TemporaryDirectory() as tmp:
            src = fake_checkpoint(Path(tmp) / "src")
            view = Path(tmp) / "view"
            with mock.patch.object(migrate, "stage", fake_stage):
                info = migrate.prepare(src, view)
            cfg = json.loads((view / "config.json").read_text())
            self.assertEqual(cfg["architectures"], ["Qwen4ExpForConditionalGeneration"])
            self.assertEqual(info["shards"], 1)
            with self.assertRaises(ValueError):
                migrate.prepare(src, view)
            with self.assertRaises(ValueError):
                migrate.prepare(Path(tmp), Path(tmp) / "other")

    def test_prepare_rejects_incomplete_shards(self):
        with TemporaryDirectory() as tmp:
            src = fake_checkpoint(Path(tmp) / "src")
            (src / "s1.safetensors").unlink()
            with mock.patch.object(migrate, "stage", fake_stage):
                with self.assertRaises(ValueError):
                    migrate.prepare(src, Path(tmp) / "view")

    @unittest.skipIf(os.name == "nt", "symlink support required")
    def test_prepare_uses_real_stage(self):
        with TemporaryDirectory() as tmp:
            src = fake_checkpoint(Path(tmp) / "src")
            view = Path(tmp) / "view"
            info = migrate.prepare(src, view)
            self.assertTrue((view / "s1.safetensors").is_symlink())
            self.assertEqual(info["shards"], 1)