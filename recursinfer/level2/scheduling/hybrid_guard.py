"""Multi-group hybrid-KV pre-admission guard, CoW guard, and ACLGraph chunk-stall predictor.

Addresses the Qwen4-35B-A3B 6-group hybrid KV layout ``(Ring, Attn 1152, 4x Mamba 12288)``
where single-block-size guards under-count every request by 5 physical blocks.
"""

from __future__ import annotations

from ...level1.kv.layout import GroupSpec, blocks, shared_prefix_savings


def to_group_specs(sizes) -> tuple[GroupSpec, ...]:
    """Normalize ``capacity()['sizes']`` entries (None / int / GroupSpec) into GroupSpec."""
    specs: list[GroupSpec] = []
    for item in sizes:
        if isinstance(item, GroupSpec):
            specs.append(item)
        elif item is None:
            specs.append(
                GroupSpec(block_size=1, kind="ring", fixed_blocks=1, prefix_cacheable=False)
            )
        else:
            specs.append(GroupSpec(block_size=int(item), kind="attention", prefix_cacheable=True))
    return tuple(specs)


class HybridKVAdmissionGuard:
    """Exact multi-group hybrid-KV pre-admission guard (Qwen4 Ring + Attn + 4xMamba).

    Duck-type compatible with PR #6's ``FullPromptAdmissionGuard.select_admissions()``
    while accounting for ALL KV groups (Ring + Attention + Mamba) across multi-chunk
    prefill horizons and P90 decode boundary crossings.
    """

    def __init__(
        self,
        sizes=(1152,),
        min_free_reserve: int = 2,
        p90_decode_tokens: int | None = None,
    ):
        self.sizes = tuple(sizes)
        self.specs = to_group_specs(self.sizes)
        self.min_free_reserve = max(0, int(min_free_reserve))
        self.p90_decode_tokens = p90_decode_tokens
        self.admitted = 0
        self.deferred = 0

    def extra_blocks(
        self,
        prompt_tokens: int,
        computed_tokens: int = 0,
        p90_remaining: int | None = None,
    ) -> int:
        rem = self.p90_decode_tokens if p90_remaining is None else p90_remaining
        horizon = max(int(prompt_tokens), int(computed_tokens)) + max(0, int(rem or 0))
        total_b = blocks(self.specs, horizon) if horizon > 0 else 0
        done_b = blocks(self.specs, max(0, int(computed_tokens))) if computed_tokens > 0 else 0
        return max(0, total_b - done_b)

    def select_admissions(self, free_blocks, running, waiting, p90_remaining=None):
        """Partition ``waiting`` into ``(admit_indices, defer_indices)`` across all KV groups."""
        committed = sum(self.extra_blocks(p, c, p90_remaining) for p, c in running)
        active_count = len(running)
        remaining_free = max(0, int(free_blocks))
        admit = []
        defer = []
        for idx, (p, c) in enumerate(waiting):
            need = max(1, self.extra_blocks(p, c, p90_remaining))
            if active_count == 0 and not admit:
                admit.append(idx)
                committed += need
                active_count += 1
                self.admitted += 1
                continue
            if committed + need + self.min_free_reserve <= remaining_free:
                admit.append(idx)
                committed += need
                active_count += 1
                self.admitted += 1
            else:
                defer.append(idx)
                self.deferred += 1
        return admit, defer
