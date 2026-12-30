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


class DualEMATinyLFUEvictor:
    """Frequency- and recency-protected evictor combining Dual-EMA and TinyLFU with two-pass protection.

    Synthesizes the eviction heuristics validated in `seppia` (`ema_short=0.9786`,
    `ema_long=0.999965`) and `LES 2.0/3.0` (`active | protected` two-pass victim
    selection) for both KV prefix blocks and tiered MoE expert caches.
    """

    def __init__(
        self,
        ema_short=0.9785720620877001,
        ema_long=0.9999653432599562,
        short_weight=0.65,
        sketch_width=256,
        halve_interval=2048,
    ):
        check(0.0 < ema_short < 1.0, "ema_short")
        check(0.0 < ema_long < 1.0, "ema_long")
        check(0.0 <= short_weight <= 1.0, "short_weight")
        check(type(sketch_width) is int and sketch_width >= 16, "sketch_width")
        check(type(halve_interval) is int and halve_interval >= 16, "halve_interval")
        self.ema_short = float(ema_short)
        self.ema_long = float(ema_long)
        self.short_weight = float(short_weight)
        self.sketch_width = sketch_width
        self.halve_interval = halve_interval
        self._sketch = [0] * sketch_width
        self._ops = 0
        self._tick = 0
        # key -> [short_ema, long_ema, last_tick, cost_weight]
        self._entries = {}

    def _slot(self, key):
        return hash(key) % self.sketch_width

    def touch(self, key, cost_weight=1.0):
        """Record an access to `key` (updating TinyLFU sketch and Dual-EMA scores)."""
        check(cost_weight > 0.0, "cost_weight")
        self._tick += 1
        self._ops += 1
        idx = self._slot(key)
        self._sketch[idx] = min(15, self._sketch[idx] + 1)
        if self._ops >= self.halve_interval:
            self._sketch = [c >> 1 for c in self._sketch]
            self._ops = 0

        prev = self._entries.get(key)
        if prev is None:
            self._entries[key] = [1.0, 1.0, self._tick, float(cost_weight)]
        else:
            dt = max(1, self._tick - prev[2])
            s_val = prev[0] * (self.ema_short ** dt) + 1.0
            l_val = prev[1] * (self.ema_long ** dt) + 1.0
            self._entries[key] = [s_val, l_val, self._tick, float(cost_weight)]

    def score(self, key):
        """Compute current retention value (higher = hotter / more expensive to recompute)."""
        prev = self._entries.get(key)
        if prev is None:
            return 0.0
        dt = max(0, self._tick - prev[2])
        s_val = prev[0] * (self.ema_short ** dt)
        l_val = prev[1] * (self.ema_long ** dt)
        ema_blend = self.short_weight * s_val + (1.0 - self.short_weight) * l_val
        freq = self._sketch[self._slot(key)]
        return round((ema_blend + 0.25 * freq) * prev[3], 6)

    def select_victims(self, candidates, count=1, active=(), protected=()):
        """Select up to `count` eviction victims via two-pass protection.

        Pass 1 excludes both `active` (in-flight) and `protected` (prefetched / hot-pinned)
        keys. Only if Pass 1 yields fewer than `count` victims does Pass 2 fall back to
        evicting `protected` (non-active) keys in ascending retention-score order.
        """
        check(type(count) is int and count >= 0, "count")
        if count == 0 or not candidates:
            return []
        active_set = set(active)
        protected_set = set(protected)

        pass1 = [k for k in candidates if k not in active_set and k not in protected_set]
        pass1.sort(key=lambda k: (self.score(k), self._entries.get(k, (0, 0, 0, 1))[2]))
        victims = pass1[:count]
        if len(victims) < count:
            need = count - len(victims)
            pass2 = [k for k in candidates if k not in active_set and k in protected_set]
            pass2.sort(key=lambda k: (self.score(k), self._entries.get(k, (0, 0, 0, 1))[2]))
            victims.extend(pass2[:need])
        return victims

    def remove(self, key):
        self._entries.pop(key, None)

    def __len__(self):
        return len(self._entries)
