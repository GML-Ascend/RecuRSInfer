"""Joint L2-KV x L2-SCHED policy search space, ACLGraph Pareto pruner, and calibrator.

Unifies PR #6's ``KVPolicy`` knobs (prefix mode, subblock checkpoint, watermark
mode, dp_route_slack, chunk_budget, expert_cache_slots) with L2-SCHED knobs
(slots, slack, slack_due, promote, lookahead, tail_guard, rank, planner_wm_cap,
guard_reserve) under Ascend 910C FULL_DECODE_ONLY ACLGraph Pareto guardrails.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from ...records import check
from .limits import ACLGRAPH_MIN_BUDGET

_VALID_RANKS = frozenset({"fifo", "short", "long", "lpm"})
_VALID_WM_MODES = frozenset({"off", "dynamic", "full_guard"})


@dataclass(frozen=True, order=True)
class JointSchedKVPolicy:
    """Immutable joint L2-KV x L2-SCHED candidate for RSI search and A/B verification."""

    # L2-SCHED action knobs
    seqs: int = 16
    budget: int = 8192
    pack: int = 4
    wait: int = 0
    reserve: int = 192
    rank: str = "fifo"
    coalesce: bool = True
    slots: int = 4
    slack: int = 0
    slack_due: int = 0
    promote: int = 0
    lookahead: int = 0
    tail_guard: int = 0
    kv_reserve: int = 0

    # L2-KV & KVBridge knobs (PR #6 aligned)
    enable_prefix_mode: bool = True
    enable_subblock_checkpoint: bool = False
    watermark_mode: str = "dynamic"
    planner_wm_cap: float = 0.08
    guard_reserve: int = 2
    aimd_enabled: bool = True
    les_elevated_damp: float = 0.75
    dp_route_slack: float = 1.0
    expert_cache_slots: int = 0

    def __post_init__(self) -> None:
        check(type(self.seqs) is int and self.seqs >= 1, "seqs")
        check(type(self.budget) is int and self.budget >= 128 and self.budget % 128 == 0, "budget")
        check(type(self.pack) is int and self.pack >= 1, "pack")
        check(type(self.wait) is int and self.wait >= 0, "wait")
        check(type(self.reserve) is int and self.reserve >= 1, "reserve")
        check(self.rank in _VALID_RANKS, "rank")
        check(type(self.slots) is int and self.slots >= 0, "slots")
        check(type(self.slack) is int and self.slack >= 0, "slack")
        check(type(self.slack_due) is int and self.slack_due >= 0, "slack_due")
        check(self.promote in (0, 1, 2), "promote")
        check(type(self.lookahead) is int and self.lookahead >= 0, "lookahead")
        check(type(self.tail_guard) is int and self.tail_guard >= 0, "tail_guard")
        check(self.watermark_mode in _VALID_WM_MODES, "watermark_mode")
        check(0.0 <= self.planner_wm_cap <= 0.5, "planner_wm_cap")
        check(type(self.guard_reserve) is int and self.guard_reserve >= 0, "guard_reserve")
        check(0.1 <= self.les_elevated_damp <= 1.0, "les_elevated_damp")
        check(self.dp_route_slack >= 0.0, "dp_route_slack")
        check(type(self.expert_cache_slots) is int and self.expert_cache_slots >= 0, "expert_cache_slots")

    def to_feedback_candidate(self) -> dict:
        """Export L2-SCHED candidate action dict consumed by ``Feedback.decide()``."""
        cand = {
            "pack": self.pack,
            "wait": self.wait,
            "reserve": self.reserve,
            "rank": self.rank,
            "seqs": self.seqs,
            "budget": self.budget,
            "watermark": 0.0,
            "coalesce": self.coalesce,
        }
        if self.slots >= 2:
            cand["slots"] = self.slots
        if self.slack > 0:
            cand["slack"] = self.slack
        if self.slack_due > 0:
            cand["slack_due"] = self.slack_due
        if self.promote > 0:
            cand["promote"] = self.promote
        if self.lookahead > 0:
            cand["lookahead"] = self.lookahead
        if self.tail_guard > 0:
            cand["tail_guard"] = self.tail_guard
        if self.kv_reserve > 0:
            cand["kv_reserve"] = self.kv_reserve
        return cand

    def to_bridge_env(self) -> dict[str, str]:
        """Export runtime env variables for ``KVBridgeConfig.from_env()``."""
        return {
            "RSI_KV_BRIDGE": "1",
            "RSI_KV_FULL_GUARD": "1" if self.watermark_mode == "full_guard" else "0",
            "RSI_KV_AIMD": "1" if self.aimd_enabled else "0",
            "RSI_KV_PLANNER_WM_CAP": f"{self.planner_wm_cap:.3f}",
            "RSI_KV_GUARD_RESERVE": str(self.guard_reserve),
            "RSI_LES_ELEVATED_DAMP": f"{self.les_elevated_damp:.2f}",
            "RSI_ACLGRAPH_BUDGET_FLOOR": str(min(self.budget, ACLGRAPH_MIN_BUDGET)),
        }

    def to_dict(self) -> dict:
        return asdict(self)


def generate_joint_candidates(
    aclgraph_full_decode: bool = True,
    prefix_hit_ratio: float = 0.0,
    dp_size: int = 1,
    kv_pool_blocks: int = 56,
    long_tail: bool = False,
) -> list[JointSchedKVPolicy]:
    """Generate a compact, Pareto-diverse joint candidate set pruned for 910C ACLGraph.

    Automatically prunes ``budget < 4096`` when ``aclgraph_full_decode=True`` (proven
    Pareto-dominated on 910C Qwen4-35B-A3B in PR #6) and scales ``planner_wm_cap``
    to avoid double-counting safety margins on tight 56-block hybrid KV pools.
    """
    budgets = (8192, 4096) if aclgraph_full_decode else (8192, 4096, 2048)
    wm_cap = 0.08 if kv_pool_blocks <= 96 else 0.14
    guard_res = 2 if kv_pool_blocks <= 96 else 4
    use_prefix = prefix_hit_ratio >= 0.15
    ranks = ("lpm", "fifo") if use_prefix else ("fifo",)
    tail_h = 256 if long_tail else 0
    dp_slack = 1.5 if dp_size > 1 else 1.0

    out: list[JointSchedKVPolicy] = []
    # Primary anchor: calibrated BIG_FREE4 + full_guard + AIMD at budget=8192
    for b in budgets:
        for r in ranks:
            for wm_mode in ("full_guard", "dynamic"):
                cand = JointSchedKVPolicy(
                    budget=b,
                    rank=r,
                    slots=4,
                    slack_due=300 if r == "lpm" else 0,
                    tail_guard=tail_h,
                    enable_prefix_mode=use_prefix,
                    enable_subblock_checkpoint=use_prefix and prefix_hit_ratio >= 0.35,
                    watermark_mode=wm_mode,
                    planner_wm_cap=wm_cap,
                    guard_reserve=guard_res,
                    dp_route_slack=dp_slack,
                )
                if cand not in out:
                    out.append(cand)
    # Add high-drain BIG_DRAIN + lookahead=8 variant (verified +6.73%..+8.56% in L1-DIST)
    drain = JointSchedKVPolicy(
        budget=8192,
        pack=10,
        slots=8,
        lookahead=8,
        rank="lpm" if use_prefix else "fifo",
        tail_guard=tail_h,
        enable_prefix_mode=use_prefix,
        watermark_mode="full_guard",
        planner_wm_cap=wm_cap,
        guard_reserve=guard_res,
        dp_route_slack=dp_slack,
    )
    if drain not in out:
        out.append(drain)
    return out
