"""High-watermark KV pressure monitoring, shared-prefix peak projection, and retention advice."""

from dataclasses import dataclass

from ...level1.kv.layout import blocks, shared_prefix_savings
from ...records import check


@dataclass(frozen=True)
class RetentionAdvice:
    """Runtime KV retention and checkpoint throttling recommendation for scheduler/gate."""

    pressure: str
    utilization: float
    allow_subblock_checkpoint: bool
    recommended_low_hits: int
    recommended_watermark_ratio: float
    evict_cold_partial_first: bool


def kv_pressure(free_blocks, total_blocks, elevated=0.75, critical=0.88):
    """Classify live KV pool pressure from free/total physical blocks."""
    check(type(total_blocks) is int and total_blocks > 0, "total_blocks")
    check(type(free_blocks) is int and 0 <= free_blocks <= total_blocks, "free_blocks")
    check(0.0 < elevated < critical < 1.0, "pressure thresholds")
    used = 1.0 - (free_blocks / total_blocks)
    if used >= critical:
        return "critical", round(used, 4)
    if used >= elevated:
        return "elevated", round(used, 4)
    return "normal", round(used, 4)


def shared_peak_blocks(active, specs, prefix_groups=None, cow_guard=0):
    """Project peak KV blocks across release boundaries, deduplicating shared prefix blocks.

    `active`: sequence of `(prompt_plus_done, remaining_steps)` pairs.
    `prefix_groups`: optional sequence of `(prefix_tokens, member_indices)` describing
      requests in `active` that share a cached prefix of length `prefix_tokens`.
    `cow_guard`: extra physical blocks reserved for copy-on-write / Mamba state updates.
    """
    if not active:
        return 0
    groups = prefix_groups or ()
    horizons = {end for _, end in active}
    peak = 0
    for t in horizons:
        live_idx = {i for i, (_, end) in enumerate(active) if end >= t}
        raw = sum(blocks(specs, active[i][0] + t - 1) for i in live_idx)
        saved = 0
        for pfx_tokens, members in groups:
            sharers = sum(1 for m in members if m in live_idx)
            saved += shared_prefix_savings(specs, pfx_tokens, sharers)
        peak = max(peak, max(0, raw - saved) + cow_guard)
    return peak


def retention_advice(
    free_blocks,
    total_blocks,
    base_low_hits=3,
    base_watermark=0.05,
    elevated=0.75,
    critical=0.88,
):
    """Recommend sub-block checkpoint gating and retention policy under live KV pressure.

    - `normal` (<75%): keep default sub-block checkpointing (`base_low_hits`).
    - `elevated` (75%-88%): tighten low-reuse frequency threshold (`base_low_hits + 2`)
      and prefer evicting cold partial checkpoints before full native blocks.
    - `critical` (>=88%): pause new sub-block checkpoints to prevent thrashing hot
      full-block prefixes and raise watermark guard for admission control.
    """
    check(type(base_low_hits) is int and base_low_hits >= 1, "base_low_hits")
    level, util = kv_pressure(free_blocks, total_blocks, elevated=elevated, critical=critical)
    if level == "normal":
        return RetentionAdvice(
            pressure=level,
            utilization=util,
            allow_subblock_checkpoint=True,
            recommended_low_hits=base_low_hits,
            recommended_watermark_ratio=base_watermark,
            evict_cold_partial_first=False,
        )
    if level == "elevated":
        return RetentionAdvice(
            pressure=level,
            utilization=util,
            allow_subblock_checkpoint=True,
            recommended_low_hits=base_low_hits + 2,
            recommended_watermark_ratio=max(base_watermark, 0.08),
            evict_cold_partial_first=True,
        )
    return RetentionAdvice(
        pressure=level,
        utilization=util,
        allow_subblock_checkpoint=False,
        recommended_low_hits=base_low_hits + 4,
        recommended_watermark_ratio=max(base_watermark, 0.12),
        evict_cold_partial_first=True,
    )
