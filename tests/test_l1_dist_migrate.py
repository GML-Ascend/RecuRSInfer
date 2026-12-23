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

    def test_mcnemar_exact(self):
        self.assertEqual(accuracy.mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(accuracy.mcnemar_exact(1, 0), 1.0)  # 2 * (C(1,0)/2) == 1
        self.assertAlmostEqual(accuracy.mcnemar_exact(5, 4), 1.0)
        self.assertAlmostEqual(accuracy.mcnemar_exact(10, 0), 2.0 / 1024.0)
        self.assertLess(accuracy.mcnemar_exact(8, 1), accuracy.ALPHA)

    def test_paired_identical_and_non_inferior(self):
        base = [dict(id="a", ids=[1, 2, 3], text="1 2", answer="1 2"),
                dict(id="b", ids=[4, 5], text="7", answer="7")]
        same = accuracy.paired(base, base)
        self.assertTrue(same["identical"])
        self.assertTrue(same["non_inferior"])
        flip = [dict(id="a", ids=[9, 9], text="x", answer="1 2"),
                dict(id="b", ids=[4, 5], text="7", answer="7")]
        parity = accuracy.paired(base, flip)
        self.assertFalse(parity["identical"])
        self.assertEqual(parity["exact_requests"], 1)
        self.assertAlmostEqual(parity["delta_pp"], -50.0)
        self.assertFalse(parity["non_inferior"])  # accuracy drops by 50 pp

    def test_paired_accepts_a_small_symmetric_flip(self):
        # 96 tasks: base 87/96, candidate 88/96; 5 base-only vs 6 candidate-only flips -> non-inferior.
        base_correct = lambda i: i < 87
        cand_correct = lambda i: i < 82 or 87 <= i < 93
        base = [dict(id=str(i), ids=[i], correct=base_correct(i)) for i in range(96)]
        cand = [dict(id=str(i), ids=[i if base_correct(i) == cand_correct(i) else i + 1000],
                     correct=cand_correct(i)) for i in range(96)]
        parity = accuracy.paired(base, cand)
        self.assertFalse(parity["identical"])
        self.assertEqual((parity["discordant_base_only"], parity["discordant_cand_only"]), (5, 6))
        self.assertAlmostEqual(parity["delta_pp"], 100.0 / 96.0)
        self.assertTrue(parity["non_inferior"])
        regressed = [dict(id=str(i), ids=[i + 1000], correct=i < 60) for i in range(96)]
        bad = accuracy.paired(base, regressed)
        self.assertFalse(bad["non_inferior"])
        self.assertLess(bad["delta_pp"], -accuracy.ACC_MARGIN * 100.0)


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

    def test_parity_gate_accepts_identical_or_non_inferior(self):
        rows = [dict(r, text=r["answer"], ids=[1, 2]) for r in accuracy.tasks()]
        gate = migrate.parity_gate(rows, rows, "dp2-ep2", copy_exact=1.0)
        self.assertTrue(gate["passed"])
        self.assertTrue(gate["identical"])
        self.assertTrue(gate["non_inferior"])
        self.assertEqual(gate["requests"], 256)
        flipped = [
            dict(r, ids=([3] if i < 10 else [1, 2]), text=("bad" if i < 10 else r["answer"]))
            for i, r in enumerate(rows)
        ]
        degraded = migrate.parity_gate(rows, flipped, "dp2-ep2", copy_exact=1.0)
        self.assertFalse(degraded["passed"])
        self.assertFalse(degraded["identical"])
        self.assertEqual(degraded["discordant_base_only"], 10)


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


class Qwen4PromptTests(TestCase):
    def test_qwen4_shell_keeps_blank_line_think_block(self):
        from recursinfer.replay import QWEN4_SYSTEM, format_prompt

        raw = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        with mock.patch.dict(os.environ, {"RSI_QWEN4": "1"}):
            self.assertEqual(format_prompt(raw), QWEN4_SYSTEM + raw)
            self.assertTrue(format_prompt(raw).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
            self.assertEqual(accuracy._shell("hi"), QWEN4_SYSTEM + raw)
        with mock.patch.dict(os.environ, {"RSI_QWEN4": "0"}):
            self.assertEqual(format_prompt(raw), raw)