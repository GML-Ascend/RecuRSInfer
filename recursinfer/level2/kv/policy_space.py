"""Validated L2-KV policy search space, calibration-based pruner, and RSI trial scorer."""

from dataclasses import dataclass
from math import sqrt

from ...records import check

_SCHED_RANKS = ("fifo", "lpm")
ACLGRAPH_SAFE_MIN_BUDGET = 4096

_WATERMARK_MODES = frozenset({"off", "dynamic", "full_guard"})


@dataclass(frozen=True, order=True)
class KVPolicy:
    """One immutable L1/L2-KV policy candidate for RSI search and replay."""

    enable_prefix_mode: bool = True
    enable_subblock_checkpoint: bool = True
    instant_min: int = 768
    low_min: int = 512
    low_hits: int = 3
    dp_route_slack: float = 1.0
    watermark_mode: str = "dynamic"
    chunk_budget: int = 4096
    expert_cache_slots: int = 0
    sched_rank: str = "fifo"
    use_aclgraph_les: bool = False

    def __post_init__(self):
        check(isinstance(self.enable_prefix_mode, bool), "enable_prefix_mode")
        check(isinstance(self.enable_subblock_checkpoint, bool), "enable_subblock_checkpoint")
        check(type(self.instant_min) is int and self.instant_min > 0, "instant_min")
        check(type(self.low_min) is int and 0 < self.low_min <= self.instant_min, "low_min")
        check(type(self.low_hits) is int and self.low_hits >= 1, "low_hits")
        check(self.dp_route_slack >= 0.0, "dp_route_slack")
        check(self.watermark_mode in _WATERMARK_MODES, "watermark_mode")
        check(type(self.chunk_budget) is int and self.chunk_budget >= 128 and self.chunk_budget % 128 == 0, "chunk_budget")
        check(type(self.expert_cache_slots) is int and self.expert_cache_slots >= 0, "expert_cache_slots")
        check(self.sched_rank in _SCHED_RANKS, "sched_rank")
        check(type(self.use_aclgraph_les) is bool, "use_aclgraph_les")


def candidate_kv_policies(calibration, dp_size=1, les_enabled=False, aclgraph_safe=True):
    """Generate a compact, Pareto-diverse candidate list pruned by workload calibration."""
    if not calibration.get("enable_prefix_mode", False):
        return [
            KVPolicy(
                enable_prefix_mode=False,
                enable_subblock_checkpoint=False,
                watermark_mode="off",
            )
        ]

    has_sub = bool(calibration.get("enable_subblock_checkpoint", False))
    imin = int(calibration.get("instant_min", 768))
    lmin = int(calibration.get("low_min", 512))
    lhits = int(calibration.get("low_hits", 3))
    slacks = (1.0, 1.5) if dp_size > 1 else (1.0,)

    out = []
    # Always include calibrator's primary recommendation first.
    out.append(
        KVPolicy(
            enable_prefix_mode=True,
            enable_subblock_checkpoint=has_sub,
            instant_min=imin,
            low_min=lmin,
            low_hits=lhits,
            dp_route_slack=float(calibration.get("dp_route_slack", 1.0)),
            watermark_mode="dynamic",
        )
    )
    # Add throughput-first (watermark off) and strict zero-preemption (full_guard) variants.
    for wm in ("off", "full_guard"):
        out.append(
            KVPolicy(
                enable_prefix_mode=True,
                enable_subblock_checkpoint=has_sub,
                instant_min=imin,
                low_min=lmin,
                low_hits=lhits,
                dp_route_slack=slacks[0],
                watermark_mode=wm,
            )
        )
    # If sub-block hits exist, also test native-only APC as an ablation; otherwise test sub-block on.
    out.append(
        KVPolicy(
            enable_prefix_mode=True,
            enable_subblock_checkpoint=not has_sub,
            instant_min=imin,
            low_min=lmin,
            low_hits=lhits,
            dp_route_slack=slacks[0],
            watermark_mode="dynamic",
        )
    )
    # Include throughput/TPOT-optimal chunk_budget=8192 candidate (verified on 910C ACLGraph:
    # +22.9% tok/s & -27.8% TPOT over 4096 on 2.5K Agent, trading slightly higher TTFT).
    cb_hi = KVPolicy(
        enable_prefix_mode=True,
        enable_subblock_checkpoint=has_sub,
        instant_min=imin,
        low_min=lmin,
        low_hits=lhits,
        dp_route_slack=float(calibration.get("dp_route_slack", 1.0)),
        watermark_mode="dynamic",
        chunk_budget=8192,
        expert_cache_slots=int(calibration.get("expert_cache_slots", 0)),
    )
    if cb_hi not in out:
        out.append(cb_hi)

    # Add LPM prefix-clustering synergy candidate (verified +8.2x prefix hit rate with L2-SCHED PR #7).
    lpm_cand = KVPolicy(
        enable_prefix_mode=True,
        enable_subblock_checkpoint=has_sub,
        instant_min=imin,
        low_min=lmin,
        low_hits=lhits,
        dp_route_slack=float(calibration.get("dp_route_slack", 1.0)),
        watermark_mode="dynamic",
        chunk_budget=max(ACLGRAPH_SAFE_MIN_BUDGET, int(calibration.get("chunk_budget", 8192))) if aclgraph_safe else int(calibration.get("chunk_budget", 8192)),
        expert_cache_slots=int(calibration.get("expert_cache_slots", 0)),
        sched_rank="lpm",
    )
    if lpm_cand not in out:
        out.append(lpm_cand)

    if dp_size > 1:
        for s in slacks:
            cand = KVPolicy(
                enable_prefix_mode=True,
                enable_subblock_checkpoint=has_sub,
                instant_min=imin,
                low_min=lmin,
                low_hits=lhits,
                dp_route_slack=s,
                watermark_mode="dynamic",
                chunk_budget=max(ACLGRAPH_SAFE_MIN_BUDGET, int(calibration.get("chunk_budget", 4096))) if aclgraph_safe else int(calibration.get("chunk_budget", 4096)),
                expert_cache_slots=int(calibration.get("expert_cache_slots", 0)),
            )
            if cand not in out:
                out.append(cand)

    if les_enabled:
        for slots in (64, 128):
            for budget in (4096, 8192):
                for use_ag in (False, True):
                    cand = KVPolicy(
                        enable_prefix_mode=True,
                        enable_subblock_checkpoint=has_sub,
                        instant_min=imin,
                        low_min=lmin,
                        low_hits=lhits,
                        dp_route_slack=1.5 if dp_size > 1 else 1.0,
                        watermark_mode="dynamic",
                        chunk_budget=budget,
                        expert_cache_slots=slots,
                        sched_rank="lpm",
                        use_aclgraph_les=use_ag,
                    )
                    if cand not in out:
                        out.append(cand)
    return out


def score_kv_trial(candidate, baseline, max_accuracy_drop=0):
    """Score a KV policy trial against a paired baseline using RecuRSInfer's S formula.

    Returns 0.0 if any preemption occurred, KV cache leaked after drain, or correct answers
    dropped by more than `max_accuracy_drop`. Otherwise computes:
      S = sqrt(U * G) * min(1.0, 1.05 / L)
    where U = tok_s ratio, G = goodput ratio, L = TTFT P95 ratio.
    """
    preempt = float(candidate.get("preemptions", 0.0))
    kv_after = float(candidate.get("kv_usage_after", 0.0))
    cand_correct = int(candidate.get("correct", 0))
    base_correct = int(baseline.get("correct", 0))
    if preempt > 0.0 or kv_after > 0.001 or cand_correct < base_correct - max_accuracy_drop:
        return {
            "score": 0.0,
            "passed": False,
            "reason": "preemption" if preempt > 0 else ("kv_leak" if kv_after > 0.001 else "accuracy_drop"),
        }

    u = float(candidate["tok_s"]) / max(1e-9, float(baseline["tok_s"]))
    g = float(candidate["goodput"]) / max(1e-9, float(baseline["goodput"]))
    l_ratio = float(candidate["ttft_p95_ms"]) / max(1e-9, float(baseline["ttft_p95_ms"]))
    penalty = min(1.0, 1.05 / max(1e-9, l_ratio))
    score = round(sqrt(max(0.0, u * g)) * penalty, 4)
    return {
        "score": score,
        "passed": True,
        "u": round(u, 4),
        "g": round(g, 4),
        "l": round(l_ratio, 4),
        "penalty": round(penalty, 4),
    }
