"""Closed-loop L2-KV controller coupling live KV pressure, adaptive gating, and DP prefix routing."""

from ...records import check
from .prefix_gate import PrefixDPIndex, ShortPrefixGate
from .retention import RetentionAdvice, retention_advice


class KVPrefixController:
    """Closes the L2-KV feedback loop with hysteresis to prevent pressure-boundary flapping.

    On every scheduling step (`on_step`), the controller inspects live KV pool utilization
    and transitions between `normal`, `elevated`, and `critical` tiers using a deadband
    (`hysteresis`). The active tier dynamically adjusts sub-block checkpoint gating
    (`ShortPrefixGate`) and exposes structured telemetry (`snapshot()`) for RSI learning.
    """

    def __init__(
        self,
        instant_min=768,
        low_min=512,
        base_low_hits=3,
        ttl_s=180.0,
        dp_stride=128,
        dp_min_prefix=256,
        dp_slack=1.0,
        dp_kv_max=0.85,
        elevated=0.75,
        critical=0.88,
        hysteresis=0.05,
    ):
        check(0.0 < hysteresis < (critical - elevated), "hysteresis")
        self.base_low_hits = base_low_hits
        self.dp_slack = float(dp_slack)
        self.dp_kv_max = float(dp_kv_max)
        self.elevated = float(elevated)
        self.critical = float(critical)
        self.hysteresis = float(hysteresis)

        self.gate = ShortPrefixGate(
            instant_min=instant_min,
            low_min=low_min,
            low_hits=base_low_hits,
            ttl_s=ttl_s,
        )
        self.dp_index = PrefixDPIndex(stride=dp_stride, min_prefix=dp_min_prefix)
        self.pressure = "normal"
        self.advice = RetentionAdvice(
            pressure="normal",
            utilization=0.0,
            allow_subblock_checkpoint=True,
            recommended_low_hits=base_low_hits,
            recommended_watermark_ratio=0.05,
            evict_cold_partial_first=False,
        )
        self.transitions = 0
        self.checkpoints_paused = 0

    def _next_tier(self, util):
        if self.pressure == "normal":
            if util >= self.critical:
                return "critical"
            if util >= self.elevated:
                return "elevated"
            return "normal"
        if self.pressure == "elevated":
            if util >= self.critical:
                return "critical"
            if util < self.elevated - self.hysteresis:
                return "normal"
            return "elevated"
        # Currently critical
        if util < self.elevated - self.hysteresis:
            return "normal"
        if util < self.critical - self.hysteresis:
            return "elevated"
        return "critical"

    def on_step(self, free_blocks, total_blocks):
        """Update pressure tier with hysteresis and tune sub-block checkpoint gate."""
        check(type(total_blocks) is int and total_blocks > 0, "total_blocks")
        check(type(free_blocks) is int and 0 <= free_blocks <= total_blocks, "free_blocks")
        util = round(1.0 - (free_blocks / total_blocks), 4)
        nxt = self._next_tier(util)
        if nxt != self.pressure:
            self.pressure = nxt
            self.transitions += 1

        # Compute base advice for the hysteresis-stabilized tier.
        if nxt == "normal":
            self.advice = retention_advice(total_blocks, total_blocks, base_low_hits=self.base_low_hits)
            self.advice = RetentionAdvice(
                pressure="normal",
                utilization=util,
                allow_subblock_checkpoint=True,
                recommended_low_hits=self.base_low_hits,
                recommended_watermark_ratio=0.05,
                evict_cold_partial_first=False,
            )
        elif nxt == "elevated":
            self.advice = RetentionAdvice(
                pressure="elevated",
                utilization=util,
                allow_subblock_checkpoint=True,
                recommended_low_hits=self.base_low_hits + 2,
                recommended_watermark_ratio=0.08,
                evict_cold_partial_first=True,
            )
        else:
            self.advice = RetentionAdvice(
                pressure="critical",
                utilization=util,
                allow_subblock_checkpoint=False,
                recommended_low_hits=self.base_low_hits + 4,
                recommended_watermark_ratio=0.12,
                evict_cold_partial_first=True,
            )

        self.gate.low_hits = self.advice.recommended_low_hits
        return self.advice

    def should_checkpoint(self, token_ids, junction, request_id=None, now=None):
        """Evaluate whether a sub-block checkpoint at `junction` should be created."""
        if not self.advice.allow_subblock_checkpoint:
            self.checkpoints_paused += 1
            return False
        return self.gate.allow(token_ids, junction, request_id=request_id, now=now)

    def select_dp(self, token_ids, loads, kv_usages=None, now=None):
        """Route a request across DP ranks using live prefix affinity and load/KV guards."""
        return self.dp_index.select_dp(
            token_ids,
            loads,
            kv_usages=kv_usages,
            slack=self.dp_slack,
            kv_max=self.dp_kv_max,
            now=now,
        )


    def watermark_blocks(self, total_blocks, running_reqs=0, decode_guard_per_req=2, max_ratio=0.35):
        """Compute integer `kv_cache_manager.watermark_blocks` to prevent running-req preemptions.

        In vLLM v1, `watermark_blocks` applies ONLY to waiting/new admissions, never to
        already-running decode steps. Scaling reserve blocks with pressure tier + active
        running requests protects in-flight decodes from preemption (zero-preemption RSI gate)
        while staying lightweight (0-5%) under normal load.
        """
        check(type(total_blocks) is int and total_blocks > 0, "total_blocks")
        running = max(0, int(running_reqs))
        base = int(round(total_blocks * self.advice.recommended_watermark_ratio))
        if self.pressure == "normal":
            raw = base
        elif self.pressure == "elevated":
            raw = max(base, running * decode_guard_per_req)
        else:
            raw = max(base, running * (decode_guard_per_req + 1))
        cap = int(total_blocks * max_ratio)
        return max(0, min(raw, cap))

    def snapshot(self):
        """Return structured L2-KV telemetry suitable for engine.jsonl or RSI context features."""
        return {
            "pressure": self.pressure,
            "utilization": self.advice.utilization,
            "allow_subblock_checkpoint": self.advice.allow_subblock_checkpoint,
            "active_low_hits": self.gate.low_hits,
            "recommended_watermark_ratio": self.advice.recommended_watermark_ratio,
            "evict_cold_partial_first": self.advice.evict_cold_partial_first,
            "transitions": self.transitions,
            "checkpoints_paused": self.checkpoints_paused,
            "gate_stats": dict(self.gate.stats),
        }
