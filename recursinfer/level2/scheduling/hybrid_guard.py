"""Multi-group hybrid-KV pre-admission guard, CoW guard, and ACLGraph chunk-stall predictor.

Addresses the Qwen4-35B-A3B 6-group hybrid KV layout ``(Ring, Attn 1152, 4x Mamba 12288)``
where single-block-size guards under-count every request by 5 physical blocks.
"""

from __future__ import annotations

from math import ceil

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

    def select_admissions_shared(
        self,
        free_blocks: int,
        running,
        waiting,
        prefix_groups=None,
        cow_guard: int = 0,
        p90_remaining: int | None = None,
    ):
        """Like ``select_admissions``, deducting shared prefix blocks across active+admitted.

        ``prefix_groups`` uses indices into ``list(running) + list(waiting)``.
        Prevents false rejections on high-overlap multi-turn Agent workloads while
        preserving zero-preemption guarantees via ``cow_guard``.
        """
        if not prefix_groups:
            return self.select_admissions(free_blocks, running, waiting, p90_remaining=p90_remaining)

        n_run = len(running)
        raw_committed = sum(self.extra_blocks(p, c, p90_remaining) for p, c in running)
        active_indices: set[int] = set(range(n_run))
        remaining_free = max(0, int(free_blocks))
        admit: list[int] = []
        defer: list[int] = []

        def shared_savings(idx_set: set[int]) -> int:
            saved = 0
            for delta, members in prefix_groups:
                sharers = sum(1 for m in members if m in idx_set)
                saved += shared_prefix_savings(self.specs, delta, sharers)
            return saved

        for idx, (p, c) in enumerate(waiting):
            need = max(1, self.extra_blocks(p, c, p90_remaining))
            row_id = n_run + idx
            if not active_indices:
                admit.append(idx)
                raw_committed += need
                active_indices.add(row_id)
                self.admitted += 1
                continue
            cand_set = active_indices | {row_id}
            net_need = max(0, raw_committed + need - shared_savings(cand_set)) + max(0, int(cow_guard))
            if net_need + self.min_free_reserve <= remaining_free:
                admit.append(idx)
                raw_committed += need
                active_indices.add(row_id)
                self.admitted += 1
            else:
                defer.append(idx)
                self.deferred += 1
        return admit, defer


def compute_cow_guard(
    cached_tokens_list,
    block_size: int = 1152,
    subblock_min: int = 512,
    base_cow_guard: int = 0,
    max_dynamic: int = 4,
) -> tuple[int, int]:
    """Compute ``(total_cow_guard_blocks, subblock_hit_count)`` for active sub-block hits.

    Full-block native APC hits (``cached % block_size == 0``) incur zero CoW tax;
    sub-block checkpoint hits (``(cached % block_size) >= subblock_min``) reserve
    1 dynamic CoW block each (capped at ``max_dynamic``).
    """
    bsize = max(1, int(block_size))
    sub_hits = 0
    for c in cached_tokens_list or ():
        ci = int(c or 0)
        if ci > 0 and (ci % bsize) >= subblock_min:
            sub_hits += 1
    total = max(0, int(base_cow_guard)) + min(max(0, int(max_dynamic)), sub_hits)
    return total, sub_hits


def predict_chunk_stalls(
    uncached_prefill_tokens_list,
    budget: int,
    running_decodes: int = 0,
    pure_ms: float = 25.0,
    mixed_ms: float = 320.0,
) -> dict:
    """Estimate eager mixed-batch steps & decode stall tax under FULL_DECODE_ONLY ACLGraph.

    Under 910C FULL_DECODE_ONLY ACLGraph, every step carrying >= 1 prefill token exits
    ACLGraph into eager mixed-batch mode. Smaller ``budget`` splits long prefills into
    more mixed steps, multiplying total decode stall cost.
    """
    eff_room = max(1, int(budget) - max(0, int(running_decodes)))
    total_uncached = sum(max(0, int(t)) for t in (uncached_prefill_tokens_list or ()))
    mixed_steps = ceil(total_uncached / eff_room) if total_uncached > 0 else 0
    penalty_per_step = max(0.0, float(mixed_ms) - float(pure_ms))
    decode_stall_ms = round(mixed_steps * penalty_per_step * max(0, int(running_decodes)), 2)
    return {
        "total_uncached_tokens": total_uncached,
        "effective_prefill_room": eff_room,
        "mixed_steps": mixed_steps,
        "decode_stall_req_ms": decode_stall_ms,
        "aclgraph_dominated": int(budget) < 4096 and mixed_steps > 1,
    }
