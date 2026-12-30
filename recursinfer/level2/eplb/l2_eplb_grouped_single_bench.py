#!/usr/bin/env python3
"""Single-Die Qwen4 expert MLP comparison for the phase-3 backend audit."""
from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch_npu
from safetensors import safe_open

from recursinfer.level2.eplb.grouped import AscendGroupedSwiGLUExecutor


MODEL = Path(os.environ["RSI_MODEL"])
TOKENS = int(os.environ.get("RSI_MOE_TOKENS", "256"))
TOPK = int(os.environ.get("RSI_MOE_TOPK", "8"))
HIDDEN = 2048
INTER = 512
LOCAL_EXPERTS = 128
WARMUPS = int(os.environ.get("RSI_MOE_WARMUPS", "20"))
REPEATS = int(os.environ.get("RSI_MOE_REPEATS", "100"))
OUT = Path(os.environ.get("RSI_EPLB_GROUPED_OUT", "runs/l2-eplb/grouped_single_bench.json"))


def read_slice(path: Path, key: str) -> torch.Tensor:
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        return handle.get_slice(key)[:LOCAL_EXPERTS].contiguous()


def load_weights() -> tuple[torch.Tensor, torch.Tensor]:
    gate_up = read_slice(
        MODEL / "model-00011-of-00033.safetensors",
        "model.language_model.layers.0.mlp.experts.gate_up_proj",
    ).to("npu")
    down = read_slice(
        MODEL / "model-00012-of-00033.safetensors",
        "model.language_model.layers.0.mlp.experts.down_proj",
    ).to("npu")
    torch.npu.synchronize()
    return gate_up, down


def build_inputs() -> tuple[torch.Tensor, list[tuple[torch.Tensor, int, int]], torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(20261230)
    hidden = torch.randn((TOKENS * TOPK, HIDDEN), generator=generator, dtype=torch.float32).to("npu").to(torch.bfloat16)
    logical = torch.randint(0, LOCAL_EXPERTS, (TOKENS, TOPK), generator=generator)
    logical = logical.reshape(-1)
    order = torch.argsort(logical)
    sorted_logical = logical.index_select(0, order)
    groups: list[tuple[torch.Tensor, int, int]] = []
    for expert in torch.unique_consecutive(sorted_logical).tolist():
        positions = torch.nonzero(sorted_logical == expert, as_tuple=False).flatten().to("npu")
        groups.append((positions, int(expert), 0))
    weights = torch.full((TOKENS * TOPK,), 1.0 / TOPK, dtype=torch.float32, device="npu")
    return hidden.index_select(0, order.to("npu")), groups, weights.index_select(0, order.to("npu"))


def run_python(hidden, groups, weights, gate_up, down, repeats):
    values = []
    output = None
    for _ in range(repeats):
        start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        start.record()
        output = torch.zeros((hidden.shape[0], HIDDEN), dtype=torch.float32, device="npu")
        for positions, logical, _source in groups:
            x = hidden.index_select(0, positions)
            up = torch.matmul(x, gate_up[logical].transpose(0, 1))
            y = torch.matmul(torch.nn.functional.silu(up[:, :INTER]) * up[:, INTER:], down[logical].transpose(0, 1))
            output.index_copy_(0, positions, y.float() * weights.index_select(0, positions).reshape(-1, 1))
        end.record(); end.synchronize(); values.append(float(start.elapsed_time(end)))
    return output, values


def run_grouped(hidden, groups, weights, gate_up, down, repeats):
    executor = AscendGroupedSwiGLUExecutor(gate_up, down, INTER)
    values = []
    output = None
    for _ in range(repeats):
        start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        start.record(); output, _ = executor.run(hidden, groups, {i: i for i in range(LOCAL_EXPERTS)}, weights)
        end.record(); end.synchronize(); values.append(float(start.elapsed_time(end)))
    return output, values


def summarize(values):
    return {"mean_ms": statistics.mean(values), "p50_ms": statistics.median(values), "p95_ms": sorted(values)[max(0, int(len(values) * 0.95) - 1)]}


def main() -> None:
    torch.npu.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    gate_up, down = load_weights()
    hidden, groups, weights = build_inputs()
    for _ in range(WARMUPS):
        run_python(hidden, groups, weights, gate_up, down, 1)
        run_grouped(hidden, groups, weights, gate_up, down, 1)
    python_out, python_ms = run_python(hidden, groups, weights, gate_up, down, REPEATS)
    grouped_out, grouped_ms = run_grouped(hidden, groups, weights, gate_up, down, REPEATS)
    error = float((python_out - grouped_out).abs().max().cpu())
    result = {
        "backend": "single_die_grouped_matmul",
        "tokens": TOKENS,
        "topk": TOPK,
        "active_experts": len(groups),
        "assignments": TOKENS * TOPK,
        "warmups": WARMUPS,
        "repeats": REPEATS,
        "python": summarize(python_ms),
        "grouped": summarize(grouped_ms),
        "speedup": statistics.mean(python_ms) / statistics.mean(grouped_ms),
        "max_abs_output_delta": error,
        "group_counts": {str(logical): int(pos.numel()) for pos, logical, _ in groups},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
