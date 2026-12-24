"""Topology and fixed-step evidence checks without device dependencies."""

import sys
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from recursinfer.level0.operators.qwen import task_for
from recursinfer.level0.operators.qwen_batch import batch_rows, validate_call
from recursinfer.level0.operators.qwen_capture import Probe


class QwenTests(unittest.TestCase):
    def test_independent_topologies(self):
        self.assertEqual(task_for(1)["operator"]["output_shapes"], "512,256")
        self.assertEqual(task_for(2)["operator"]["input_shapes"], "512,128;256,128,2048;;;;;;256")
        self.assertEqual(task_for(1, tp=2, rows=8)["operator"]["output_shapes"], "8,512")
        self.assertNotEqual(task_for(1)["task_id"], task_for(1, tp=2)["task_id"])
        for options in [{"rows": 7}, {"rows": 0}, {"tp": 3}]:
            with self.assertRaises(ValueError):
                task_for(1, **options)

    def test_require_complete_steps_and_requests(self):
        batch = {
            "batch": 1,
            "width": 1024,
            "stats": [[160, 80], [160, 80]],
            "prompts": [{"prompt_token_ids": [3] * 1024}],
            "outputs": {"r": [1, 2]},
        }
        self.assertEqual(batch_rows(batch), (8192, 8))
        for changes in [
            {"stats": [[160, 80]]},
            {"width": 1},
            {"outputs": {"r": [1]}},
            {"prompts": []},
            {"batch": 64},
        ]:
            with self.assertRaises(ValueError):
                batch_rows(dict(batch, **changes))

    def test_reject_mixed_step_or_wrong_gmm(self):
        call = {
            "step": 1,
            "layer": 39,
            "gmm": 2,
            "kind": 1,
            "x": [128, 256],
            "w": [256, 256, 2048],
            "y": [128, 2048],
            "format": [2] * 4,
            "strides": [[256, 1], [524288, 2048, 1], [1], [2048, 1]],
        }
        self.assertEqual(validate_call(call, 159, 128), task_for(2, tp=2, rows=128))
        with self.assertRaisesRegex(ValueError, "contiguous ND"):
            validate_call(dict(call, format=[2, 29, 2, 2]), 159, 128)
        for index, rows in [(79, 128), (158, 128), (159, 8)]:
            with self.assertRaises(ValueError):
                validate_call(call, index, rows)

    def test_probe_restored_after_kernel_error(self):
        kernel = Mock(side_effect=RuntimeError("kernel failed"))
        npu = Mock(npu_grouped_matmul=kernel)
        torch = Mock()
        torch.distributed.get_world_size.return_value = 2
        torch.distributed.get_rank.return_value = 0
        modules = {
            "torch": torch,
            "torch_npu": npu,
            "safetensors": Mock(),
            "safetensors.torch": Mock(),
        }
        with TemporaryDirectory() as folder, patch.dict(sys.modules, modules):
            probe = Probe()
            probe.gmm_arm(folder, "b1")
            with self.assertRaisesRegex(ValueError, "active"):
                probe.gmm_arm(folder, "b1")
            with self.assertRaisesRegex(RuntimeError, "kernel failed"):
                npu.npu_grouped_matmul()
            self.assertEqual(probe.gmm_finish(), (0, 0))
            self.assertIs(npu.npu_grouped_matmul, kernel)
            kernel.assert_called_once()
