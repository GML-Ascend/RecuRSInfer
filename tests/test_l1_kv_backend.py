import unittest

from recursinfer.level1.kv.backend import (
    estimate_block_table_capacity,
    internal_fragmentation_ratio,
    select_kv_backend,
)


class TestL1KVBackend(unittest.TestCase):
    def test_qwen4_hybrid_mamba_plan_and_capacity(self):
        # Qwen4-35B-A3B: 10 full-attn layers, 4 KV heads, head_dim=256, TP=2, block_size=1152
        plan = select_kv_backend(
            model_family="hybrid_mamba",
            num_attn_layers=10,
            num_kv_heads=4,
            head_dim=256,
            tp=2,
            block_size=1152,
            match_unit=128,
            kv_cache_dtype="bf16",
            enable_prefix_caching=True,
            enable_subblock_checkpoint=True,
            has_speculative=True,
        )
        self.assertEqual(plan.backend, "ASCEND_HYBRID_PAGED")
        self.assertEqual(plan.mamba_cache_mode, "align")
        self.assertIn("--enable-mamba-shared-prefix-checkpoint", plan.cli_args)
        self.assertIn("--prefix-match-unit", plan.cli_args)

        cap = estimate_block_table_capacity(plan, free_hbm_gib=20.0, max_model_len=32768, max_num_seqs=64)
        self.assertGreater(cap["max_blocks"], 400)
        self.assertEqual(cap["max_kv_tokens"], cap["max_blocks"] * 1152)

    def test_hybrid_subblock_without_mtp_fails_fast(self):
        with self.assertRaises(ValueError):
            select_kv_backend(
                model_family="hybrid_mamba",
                num_attn_layers=10,
                num_kv_heads=4,
                head_dim=256,
                tp=2,
                block_size=1152,
                match_unit=128,
                enable_prefix_caching=True,
                enable_subblock_checkpoint=True,
                has_speculative=False,
            )

    def test_mla_and_fragmentation_reduction(self):
        mla = select_kv_backend(
            model_family="mla",
            num_attn_layers=60,
            num_kv_heads=1,
            head_dim=576,
            tp=4,
            block_size=128,
            match_unit=128,
            kv_cache_dtype="fp8",
            kv_lora_rank=512,
            qk_rope_head_dim=64,
        )
        self.assertEqual(mla.backend, "ASCEND_MLA_PAGED")
        self.assertIn("--kv-cache-dtype", mla.cli_args)

        # On 1536-tok prompts, 128-tok match_unit cuts internal fragmentation 9x vs 1152-tok block
        coarse = internal_fragmentation_ratio(1536, block_size=1152)
        fine = internal_fragmentation_ratio(1536, block_size=1152, match_unit=128)
        self.assertAlmostEqual(coarse / fine, 9.0, places=1)


if __name__ == "__main__":
    unittest.main()
