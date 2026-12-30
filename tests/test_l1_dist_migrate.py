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


class UpgradedG3G4Tests(TestCase):
    def test_js_divergence_and_logit_parity_gate(self):
        p = {"a": -0.05, "b": -3.1, "c": -4.5}
        q_close = {"a": -0.07, "b": -3.0, "c": -4.4}
        q_bad = {"a": -1.2, "b": -0.4, "c": -4.0}
        self.assertAlmostEqual(accuracy.js_divergence(p, p), 0.0, places=9)
        self.assertAlmostEqual(accuracy.js_divergence(p, q_close), accuracy.js_divergence(q_close, p), places=9)

        ok = accuracy.logit_parity_gate(
            [dict(id="p0", top_logprobs=p), dict(id="p1", top_logprobs=p)],
            [dict(id="p0", top_logprobs=q_close), dict(id="p1", top_logprobs=q_close)],
        )
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["top1_rate"], 1.0)
        self.assertEqual(ok["reference"], "in_engine_logprobs")

        fail = accuracy.logit_parity_gate(
            [dict(id="p0", top_logprobs=p)],
            [dict(id="p0", top_logprobs=q_bad)],
        )
        self.assertFalse(fail["passed"])
        self.assertEqual(fail["top1_rate"], 0.0)

    def test_newcombe_wilson_tost_and_stratified_paired(self):
        # 256 tasks: base 255/256, cand 256/256 (exact migrate-q4-08 real silicon result!)
        rows = [dict(r, text=r["answer"], ids=[1, 2]) for r in accuracy.tasks()]
        base_rows = list(rows)
        base_rows[0] = dict(base_rows[0], text="wrong", ids=[9, 9])
        sp = accuracy.stratified_paired(base_rows, rows)
        self.assertTrue(sp["non_inferior"])
        self.assertTrue(sp["tost"]["passed"])
        self.assertLess(sp["tost"]["p_value"], accuracy.ALPHA)
        self.assertEqual(set(sp["per_kind"].keys()), {"digits", "words", "sums"})
        lo, hi = sp["delta_ci_pp"]
        self.assertLessEqual(lo, sp["delta_pp"])
        self.assertGreaterEqual(hi, sp["delta_pp"])

    def test_migrate_run_populates_g3_in_engine_and_g4_stratified(self):
        tasks = accuracy.tasks()[:8]
        eval_rows = [dict(t, text=t["answer"], ids=[1, 2]) for t in tasks]
        logits = [dict(id=t["id"], top_logprobs={"x": -0.1, "y": -2.5}) for t in tasks[:2]]

        def fake_serve(work, view, devices, spec, port, ts, workers, extra_env=None, g3_prompts=0):
            return dict(models={"data": [{"id": "replay"}]}, rows=eval_rows, metrics=accuracy.score(eval_rows), logits=logits)

        with TemporaryDirectory() as tmp:
            src = fake_checkpoint(Path(tmp) / "src")
            out = Path(tmp) / "work"
            with mock.patch.object(migrate, "stage", fake_stage), mock.patch.object(
                migrate, "serve_and_score", fake_serve
            ), mock.patch("builtins.print"):
                report = migrate.run(out, src, limit=8, parity_plan="dp2-ep2", g3_prompts=2)
            self.assertTrue(report["passed"])
            self.assertTrue(report["gates"]["G3"]["passed"])
            self.assertEqual(report["gates"]["G3"]["prompts"], 2)
            self.assertTrue(report["gates"]["G4"]["passed"])
            self.assertIn("tost", report["gates"]["G4"])

    def test_stratified_subset_g3_cross_plan_mode_and_generic_env_isolation(self):
        sub = accuracy.stratified_subset(accuracy.tasks(), 64)
        self.assertEqual(len(sub), 64)
        counts = {k: sum(1 for r in sub if r["kind"] == k) for k in ("digits", "words", "sums")}
        self.assertEqual(counts, {"digits": 24, "words": 24, "sums": 16})

        # BF16 cross-plan reduction-order drift: same top-1, low JS, higher tail KL.
        p = {"a": -0.08, "b": -2.6, "c": -4.2}
        q_cross = {"a": -0.35, "b": -1.6, "c": -3.9}
        strict = accuracy.logit_parity_gate(
            [dict(id="p0", top_logprobs=p)], [dict(id="p0", top_logprobs=q_cross)], mode="hf_reference"
        )
        cross = accuracy.logit_parity_gate(
            [dict(id="p0", top_logprobs=p)], [dict(id="p0", top_logprobs=q_cross)], mode="cross_plan"
        )
        self.assertFalse(strict["passed"])
        self.assertTrue(cross["passed"])
        self.assertFalse(cross["strict_hf_passed"])

        # Generic HF adapter must NOT leak RSI_QWEN4=1 into serve_and_score.
        seen_envs = []

        def fake_service(cmd, env, log, timeout=3600):
            seen_envs.append(dict(env))

            class _Ctx:
                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    return False

            return _Ctx()

        with TemporaryDirectory() as tmp:
            w = Path(tmp) / "w"
            w.mkdir()
            with mock.patch.object(migrate, "service", fake_service), mock.patch.object(
                migrate, "models", return_value={"data": []}
            ), mock.patch.object(accuracy, "evaluate", return_value=[]):
                migrate.serve_and_score(w, w, "0,1", "tp2", 18891, [], 1, extra_env={})
        self.assertEqual(seen_envs[0]["RSI_QWEN4"], "0")