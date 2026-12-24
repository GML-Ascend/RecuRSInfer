"""Standalone runtime hook adapter for vLLM 0.34.0 + vLLM-Ascend (not imported by default service)."""

from functools import wraps
import os

from ...level1.kv.prefix import detect_full_attention_group
from ...level2.kv.prefix_gate import PrefixDPIndex, ShortPrefixGate


def wrap_mamba_block_aligned_split(scheduler_cls, gate=None, suppress_cold_tail=True):
    """Wrap Scheduler._mamba_block_aligned_split with selective split and optional adaptive gate."""
    orig = scheduler_cls._mamba_block_aligned_split

    @wraps(orig)
    def selective_split(
        self,
        request,
        num_new_tokens,
        num_new_local_computed_tokens=0,
        num_external_computed_tokens=0,
    ):
        prev_partial = getattr(self, "mamba_partial_cache_hit", False)
        if suppress_cold_tail and prev_partial:
            self.mamba_partial_cache_hit = False

        prev_boundary = getattr(request, "shared_prefix_boundary", 0)
        suppressed = False
        if gate is not None and prev_boundary > 0:
            tids = getattr(request, "prompt_token_ids", None)
            req_id = getattr(request, "request_id", None)
            if not gate.allow(tids, prev_boundary, request_id=req_id):
                request.shared_prefix_boundary = 0
                suppressed = True

        try:
            return orig(
                self,
                request,
                num_new_tokens,
                num_new_local_computed_tokens,
                num_external_computed_tokens,
            )
        finally:
            if suppressed:
                request.shared_prefix_boundary = prev_boundary
            if suppress_cold_tail and prev_partial:
                self.mamba_partial_cache_hit = prev_partial

    scheduler_cls._mamba_block_aligned_split = selective_split
    return scheduler_cls


def build_gate_from_env(env=None):
    """Instantiate ShortPrefixGate from Q4_*/RSI_* environment variables."""
    env = os.environ if env is None else env
    if env.get("Q4_ADAPTIVE_GATE", "0") in ("", "0", "false", "False"):
        return None
    return ShortPrefixGate(
        instant_min=int(env.get("Q4_GATE_INSTANT_MIN", "768")),
        low_min=int(env.get("Q4_GATE_LOW_MIN", "512")),
        low_hits=int(env.get("Q4_GATE_LOW_HITS", "3")),
        ttl_s=float(env.get("Q4_GATE_TTL_S", "180.0")),
    )


def build_dp_index_from_env(env=None):
    """Instantiate PrefixDPIndex from RSI_DP_ROUTE_* environment variables."""
    env = os.environ if env is None else env
    return PrefixDPIndex(
        stride=int(env.get("RSI_DP_ROUTE_STRIDE", "128")),
        min_prefix=int(env.get("RSI_DP_ROUTE_MIN_PREFIX", "256")),
        max_tokens=int(env.get("RSI_DP_ROUTE_MAX_TOKENS", "16384")),
    )


__all__ = [
    "build_dp_index_from_env",
    "build_gate_from_env",
    "detect_full_attention_group",
    "wrap_mamba_block_aligned_split",
]
