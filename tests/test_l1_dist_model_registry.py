import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from recursinfer.level1.distributed.model_registry import (
    GENERIC_HF_MIGRATION,
    GLM53_FLASH_MIGRATION,
    QWEN4_MIGRATION,
    detect_migration_spec,
    get_migration_spec,
    stage_and_validate_g0,
)


def _write_checkpoint(root: Path, arch: str, model_type: str, indexed: bool = True, tok_compat: bool = False):
    root.mkdir(parents=True)
    (root / "config.json").write_text(
        json.dumps({"architectures": [arch], "model_type": model_type}), encoding="utf-8"
    )
    (root / "shard-01.safetensors").write_bytes(b"weights")
    if indexed:
        (root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"w": "shard-01.safetensors"}}), encoding="utf-8"
        )
    if tok_compat:
        (root / "tokenizer-compat").mkdir()
        (root / "tokenizer-compat" / "tokenizer.json").write_text("{}", encoding="utf-8")
    else:
        (root / "tokenizer.json").write_text("{}", encoding="utf-8")
    return root


class ModelRegistryTests(TestCase):
    def test_auto_detection_for_qwen4_glm53_and_generic(self):
        with TemporaryDirectory() as tmp:
            q4 = _write_checkpoint(Path(tmp) / "q4", "Qwen4MoeForConditionalGeneration", "qwen4_moe", tok_compat=True)
            glm = _write_checkpoint(Path(tmp) / "glm", "Glm4MoeForCausalLM", "glm4_moe")
            gen = _write_checkpoint(Path(tmp) / "gen", "LlamaForCausalLM", "llama")
            self.assertEqual(detect_migration_spec(q4), QWEN4_MIGRATION)
            self.assertEqual(detect_migration_spec(glm), GLM53_FLASH_MIGRATION)
            self.assertEqual(detect_migration_spec(gen), GENERIC_HF_MIGRATION)
            self.assertEqual(get_migration_spec("glm-5.3-flash"), GLM53_FLASH_MIGRATION)
            with self.assertRaises(ValueError):
                get_migration_spec("does-not-exist")

    def test_stage_and_validate_g0_glm53_flash_and_missing_shard_rejection(self):
        with TemporaryDirectory() as tmp:
            src = _write_checkpoint(Path(tmp) / "glm_src", "Glm4MoeForCausalLM", "glm4_moe", indexed=True)
            view = Path(tmp) / "glm_view"
            info = stage_and_validate_g0(src, view, adapter="auto")
            self.assertEqual(info["adapter"], "glm53-flash")
            self.assertEqual(info["shards"], 1)
            self.assertEqual(info["env"]["RSI_QWEN4"], "0")

            # Remove shard and verify G0 rejects incomplete weights.
            (src / "shard-01.safetensors").unlink()
            with self.assertRaises(ValueError):
                stage_and_validate_g0(src, Path(tmp) / "glm_bad", adapter="glm53-flash")

    def test_stage_and_validate_g0_qwen4_with_custom_stage_fn(self):
        def fake_stage(source, target):
            target.mkdir(parents=True)
            cfg = (source / "config.json").read_text(encoding="utf-8").replace("Qwen4Moe", "Qwen4Exp")
            (target / "config.json").write_text(cfg, encoding="utf-8")
            for f in ("model.safetensors.index.json", "shard-01.safetensors"):
                (target / f).write_bytes((source / f).read_bytes())
            (target / "tokenizer-compat").mkdir()
            (target / "tokenizer-compat" / "tokenizer.json").write_text("{}", encoding="utf-8")

        with TemporaryDirectory() as tmp:
            src = _write_checkpoint(Path(tmp) / "q4", "Qwen4MoeForConditionalGeneration", "qwen4_moe", tok_compat=True)
            info = stage_and_validate_g0(src, Path(tmp) / "view", adapter="auto", stage_fn=fake_stage)
            self.assertEqual(info["adapter"], "qwen4")
            self.assertEqual(info["architecture"], "Qwen4ExpForConditionalGeneration")
            self.assertEqual(info["env"]["RECURSINFER_DISABLE_DP_SHARED_MEMORY"], "1")
