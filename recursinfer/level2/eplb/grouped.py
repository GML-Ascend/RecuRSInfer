"""Ascend Grouped MatMul expert executor used by the phase-3 benchmark.

The executor deliberately contains no distributed code.  Token dispatch and
combine remain owned by the benchmark so that the Python reference, grouped
path, and future vLLM-Ascend path can share the same routed buffers.
"""
from __future__ import annotations

from typing import Iterable

import torch
import torch_npu


class AscendGroupedSwiGLUExecutor:
    """Run active experts with the same two GMM calls used by vLLM-Ascend."""

    def __init__(self, gate_up: torch.Tensor, down: torch.Tensor, intermediate_size: int) -> None:
        if gate_up.ndim != 3 or down.ndim != 3:
            raise ValueError("expert weights must be [experts, output, input]")
        self.intermediate_size = int(intermediate_size)
        # Qwen checkpoint layout is [E, 2I, H] and [E, H, I].  Ascend's
        # grouped matmul consumes [E, K, N], matching the production loader's
        # transpose_expert_weight_last_two_dims step.
        self.gate_up = gate_up.transpose(1, 2).contiguous()
        self.down = down.transpose(1, 2).contiguous()
        self._weight_cache: dict[tuple[int, ...], tuple[torch.Tensor, torch.Tensor]] = {}

    def _weights_for(self, slots: Iterable[int]) -> tuple[torch.Tensor, torch.Tensor]:
        key = tuple(int(slot) for slot in slots)
        cached = self._weight_cache.get(key)
        if cached is not None:
            return cached
        slots_npu = torch.tensor(key, dtype=torch.long, device=self.gate_up.device)
        weights = (
            self.gate_up.index_select(0, slots_npu),
            self.down.index_select(0, slots_npu),
        )
        self._weight_cache[key] = weights
        return weights

    def run(
        self,
        hidden: torch.Tensor,
        groups: list[tuple[torch.Tensor, int, int]],
        mapping: dict[int, int],
        route_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[int, int]]:
        """Execute grouped experts and restore the original received order."""
        if not groups:
            return torch.zeros_like(hidden, dtype=torch.float32), {}
        positions = []
        logical_ids = []
        slots = []
        counts = []
        expert_counts: dict[int, int] = {}
        for expert_positions, logical, _source in groups:
            if logical not in mapping:
                raise RuntimeError(f"logical expert {logical} has no physical slot")
            positions.append(expert_positions)
            logical_ids.append(logical)
            slots.append(mapping[logical])
            count = int(expert_positions.numel())
            counts.append(count)
            expert_counts[logical] = count
        order = torch.cat(positions, dim=0)
        grouped_hidden = hidden.index_select(0, order)
        gate_up, down = self._weights_for(slots)
        group_list = torch.tensor(counts, dtype=torch.int64, device=hidden.device)
        gate_up_out = torch_npu.npu_grouped_matmul(
            x=[grouped_hidden],
            weight=[gate_up],
            split_item=2,
            # type 1 is per-expert counts.  Type 0 is cumulative prefix sums
            # in the Ascend API and would silently misassign unequal groups.
            group_list_type=1,
            group_type=0,
            group_list=group_list,
        )[0]
        activated = torch_npu.npu_swiglu(gate_up_out)
        grouped_out = torch_npu.npu_grouped_matmul(
            x=[activated],
            weight=[down],
            split_item=2,
            group_list_type=1,
            group_type=0,
            group_list=group_list,
        )[0]
        if route_weights is not None:
            grouped_out = grouped_out.float() * route_weights.index_select(0, order).reshape(-1, 1).float()
        else:
            grouped_out = grouped_out.float()
        output = torch.zeros((hidden.shape[0], grouped_out.shape[1]), dtype=torch.float32, device=hidden.device)
        output.index_copy_(0, order, grouped_out)
        return output, expert_counts
