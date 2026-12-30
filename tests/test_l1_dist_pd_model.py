from unittest import TestCase

from recursinfer.level1.distributed.hardware import GLM_5_3_FLASH, QWEN4_35B_A3B
from recursinfer.level1.distributed.pd_model import (
    evaluate_pd_partition,
    kv_transfer_cost,
    optimize_pd_ratio,
)


class PDModelTests(TestCase):
    def test_kv_transfer_cost_scales_with_prompt_and_fabric(self):
        mb_short, ms_hccs = kv_transfer_cost(QWEN4_35B_A3B, 1024, fabric="hccs_mesh")
        mb_long, ms_long = kv_transfer_cost(QWEN4_35B_A3B, 4096, fabric="hccs_mesh")
        _, ms_roce = kv_transfer_cost(QWEN4_35B_A3B, 1024, fabric="roce_inter_node")
        self.assertGreater(mb_long, mb_short)
        self.assertGreater(ms_long, ms_hccs)
        self.assertGreater(ms_roce, ms_hccs)

    def test_evaluate_and_optimize_pd_ratio_on_eight_dies(self):
        part = evaluate_pd_partition(8, 2, model=QWEN4_35B_A3B, avg_prompt_tokens=1024, avg_output_tokens=64)
        self.assertEqual(part.prefill_dies + part.decode_dies, 8)
        self.assertGreater(part.system_tok_s, 0.0)
        self.assertIn(part.bottleneck_stage, ("prefill", "decode", "balanced"))

        opt_short = optimize_pd_ratio(8, model=QWEN4_35B_A3B, avg_prompt_tokens=1024, avg_output_tokens=128)
        opt_long = optimize_pd_ratio(8, model=QWEN4_35B_A3B, avg_prompt_tokens=8192, avg_output_tokens=32)
        # Long-prompt / short-output shifts optimal partition toward more prefill dies.
        self.assertGreaterEqual(opt_long["optimal_split"][0], opt_short["optimal_split"][0])
        self.assertEqual(len(opt_short["partitions"]), 3)

        glm_opt = optimize_pd_ratio(8, model=GLM_5_3_FLASH)
        self.assertEqual(sum(glm_opt["optimal_split"]), 8)
        with self.assertRaises(ValueError):
            evaluate_pd_partition(2, 2)

    def test_pd_decode_pool_supports_les_breakable_aclgraph_and_auto(self):
        les_part = evaluate_pd_partition(
            8, 2, model=QWEN4_35B_A3B, decode_mode="tp1-les", avg_prompt_tokens=1024, avg_output_tokens=64
        )
        self.assertEqual(les_part.decode_plan, "6x(tp1-les)")
        auto_part = evaluate_pd_partition(
            8, 2, model=QWEN4_35B_A3B, decode_mode="auto", avg_prompt_tokens=1024, avg_output_tokens=64
        )
        self.assertIn(auto_part.decode_plan, ("6x(tp1-les)", "3x(dp2-ep2)"))
        self.assertGreater(auto_part.system_tok_s, 0.0)
