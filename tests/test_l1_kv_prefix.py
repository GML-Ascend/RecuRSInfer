from types import SimpleNamespace
from unittest import TestCase

from recursinfer.level1.kv.prefix import (
    FusedCoWOpSpec,
    chunk_boundary_checkpoint_plan,
    RECOMMENDED_910C_PROFILES,
    detect_full_attention_group,
    prefix_match_args,
    should_enable_prefix_mode,
    validate_match_alignment,
    validate_shared_checkpoint_prereqs,
)


class CircularBufferManager:
    block_size = 8


class FullAttentionManager:
    block_size = 1152


class AscendMambaManager:
    block_size = 1152


class PrefixLayoutTests(TestCase):
    def test_prefix_match_args_and_alignment(self):
        args = prefix_match_args(128)
        self.assertEqual(
            args,
            [
                "--enable-prefix-caching",
                "--prefix-match-unit",
                "128",
                "--enable-mamba-shared-prefix-checkpoint",
                "--enable-prompt-tokens-details",
            ],
        )
        # GLM-5.3-Flash (2176, 4 raw-tail) and Qwen4-35B-A3B (8 circular, 1152 hybrid)
        self.assertEqual(validate_match_alignment([2176, 4, 2176, 2176, 2176], 128), [2176, 2176, 2176, 2176])
        self.assertEqual(validate_match_alignment([8, 1152, 1152, 1152, 1152, 1152], 128), [1152] * 5)
        with self.assertRaises(ValueError):
            validate_match_alignment([1152], 256)
        with self.assertRaises(ValueError):
            prefix_match_args(0)

    def test_detect_full_attention_group(self):
        glm_managers = [FullAttentionManager(), SimpleNamespace(block_size=4), AscendMambaManager()]
        qwen4_managers = [CircularBufferManager(), FullAttentionManager(), AscendMambaManager()]
        self.assertEqual(detect_full_attention_group(glm_managers), 0)
        self.assertEqual(detect_full_attention_group(qwen4_managers), 1)
        self.assertIsNone(detect_full_attention_group([CircularBufferManager(), AscendMambaManager()]))

    def test_recommended_910c_profiles_are_aligned(self):
        for name, cfg in RECOMMENDED_910C_PROFILES.items():
            with self.subTest(profile=name):
                self.assertEqual(cfg["block_size"] % cfg["match_unit"], 0)
                self.assertLessEqual(cfg["low_min"], cfg["instant_min"])
                self.assertFalse(cfg["cpu_offload"])

    def test_should_enable_prefix_mode_boundary(self):
        # RecuRSInfer short digit-copy workload (avg 377 tok, 9.55% hit) -> stay native
        self.assertFalse(should_enable_prefix_mode(377, 0.0955))
        # Multi-turn Agent workload (avg 1024 tok or 23% hit) -> enable prefix mode
        self.assertTrue(should_enable_prefix_mode(1024, 0.0))
        self.assertTrue(should_enable_prefix_mode(400, 0.23))

    def test_validate_shared_checkpoint_prereqs(self):
        self.assertTrue(validate_shared_checkpoint_prereqs(True, 128, 1152, has_speculative=True))
        with self.assertRaises(ValueError):
            validate_shared_checkpoint_prereqs(True, 128, 1152, has_speculative=False)
        with self.assertRaises(ValueError):
            validate_shared_checkpoint_prereqs(False, 128, 1152, has_speculative=True)


    def test_fused_cow_spec_and_chunk_boundary_plan(self):
        spec = FusedCoWOpSpec(src_slots=(10, 11), dst_slots=(20, 21), num_layers=40)
        self.assertTrue(spec.aclgraph_safe)
        self.assertEqual(spec.block_size, 1152)
        with self.assertRaises(ValueError):
            FusedCoWOpSpec(src_slots=(10,), dst_slots=(20, 21), num_layers=40)
        # Exact chunk boundary -> 0 split steps, no extra fused op needed
        p_exact = chunk_boundary_checkpoint_plan(prompt_tokens=6000, junction=4096, chunk_budget=4096)
        self.assertTrue(p_exact["write_checkpoint"])
        self.assertEqual(p_exact["extra_split_steps"], 0)
        self.assertNotIn("requires_fused_checkpoint_op", p_exact)
        # Mid-chunk sub-block junction -> marks fused_in_chunk to avoid +10.9% split tax
        p_mid = chunk_boundary_checkpoint_plan(prompt_tokens=900, junction=780, chunk_budget=4096)
        self.assertTrue(p_mid["write_checkpoint"])
        self.assertEqual(p_mid["aligned_junction"], 768)
        self.assertTrue(p_mid["requires_fused_checkpoint_op"])
