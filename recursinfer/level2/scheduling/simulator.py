"""Deterministic Qwen4 6-group hybrid-KV discrete-event simulator for L2-SCHED audits.

Simulates the physical KV block dynamics of Qwen4-35B-A3B ``(Ring, Attn 1152, 4xMamba 12288)``
and emits ``engine.jsonl``-compatible event streams that can be audited directly by
``recursinfer.level2.scheduling.audit.audit_engine_events()`` for all 10 formal invariants.
"""

from __future__ import annotations

import random
import types

from ...level1.kv.layout import blocks, shared_prefix_savings
from .audit import audit_engine_events
from .feedback import Feedback
from .hybrid_guard import to_group_specs
from .kv_bridge import KVBridge, KVBridgeConfig
from .limits import ACLGRAPH_MIN_BUDGET, scheduling_limits
from .prefix_tree import decompose_shared_prefix_groups

QWEN4_HYBRID_SIZES = (None, 1152, 12288, 12288, 12288, 12288)
QWEN4_MAMBA_GUARD = 4


def _default_decode_model() -> dict:
    return {
        "slope": 0.0,
        "residuals": [[64, False], [96, False], [128, False], [160, False], [192, True]] * 4,
        "anchors": 2,
        "decode_ms": 25.0,
        "decode90_ms": 28.0,
        "latency": {"pure_ms": 25.0, "mix_ms": 320.0},
    }


def _make_mixed_requests(seed: int, count: int = 24, shared_prefix: bool = False) -> list[dict]:
    rng = random.Random(seed)
    shared_pools = [list(range(10000 * g + 1, 10000 * g + 1153)) for g in range(1, 5)]
    reqs = []
    for i in range(count):
        is_short = i % 3 == 0
        if shared_prefix:
            base = shared_pools[i % len(shared_pools)]
            tail_len = rng.randint(128, 384) if is_short else rng.randint(384, 1200)
            toks = base + list(range(500000 + i * 2000, 500000 + i * 2000 + tail_len))
            prompt = len(toks)
        else:
            prompt = rng.randint(128, 280) if is_short else rng.randint(1100, 3200)
            toks = None
        gen = rng.randint(24, 80) if is_short else rng.randint(48, 180)
        reqs.append(
            {
                "id": i,
                "prompt": prompt,
                "tokens_ids": toks,
                "target_gen": gen,
                "max_tokens": 256,
                "arrival": rng.randint(0, 10),
                "computed": 0,
                "generated": 0,
                "age": 0,
                "done": False,
            }
        )
    return reqs


def simulate_qwen4_wave(
    seed: int = 20010200,
    bridge_enabled: bool = True,
    total_blocks: int = 56,
    budget: int = 8192,
    shared_prefix: bool = False,
    expert_miss_schedule=None,
    max_ticks: int = 2000,
) -> dict:
    """Run one deterministic 24-request wave on Qwen4 6-group hybrid KV and audit it."""
    reqs = _make_mixed_requests(seed, count=24, shared_prefix=shared_prefix)
    model = _default_decode_model()
    fb = Feedback(model, True)
    specs = to_group_specs(QWEN4_HYBRID_SIZES)
    policy = {"seqs": 16, "budget": budget, "reserve": 0.0, "rule": "", "planner": "experience"}
    candidate = {
        "pack": 4,
        "wait": 0,
        "reserve": 192,
        "rank": "lpm" if shared_prefix else "fifo",
        "seqs": 16,
        "budget": budget,
        "watermark": 0.0,
        "coalesce": True,
        "slots": 4,
        "tail_guard": 256 if bridge_enabled else 0,
    }
    bridge = (
        KVBridge(
            KVBridgeConfig(
                enabled=True,
                aclgraph_budget_floor=ACLGRAPH_MIN_BUDGET,
                full_guard=True,
                aimd_enabled=True,
                planner_watermark_cap_ratio=0.08,
                guard_min_free_reserve=2,
                prefix_caching_enabled=shared_prefix,
                block_size=1152,
            )
        )
        if bridge_enabled
        else None
    )

    wave_id = f"sim-{seed}"
    events: list[dict] = [
        {
            "event": "applied",
            "wave": wave_id,
            "policy": dict(policy),
            "watermark_blocks": 0,
            "capacity": total_blocks,
        }
    ]
    running: list[dict] = []
    waiting: list[dict] = []
    arrived: set[int] = set()
    preemptions = 0
    max_used = 0
    ticks = 0

    def req_obj(r):
        return types.SimpleNamespace(
            request_id=r["id"],
            num_tokens=r["prompt"] + r["generated"],
            num_prompt_tokens=r["prompt"],
            num_computed_tokens=r["computed"],
            num_output_tokens=r["generated"],
            prompt_token_ids=r["tokens_ids"],
        )

    def physical_used_blocks(active_reqs) -> int:
        raw = sum(blocks(specs, max(1, r["computed"])) for r in active_reqs)
        if not shared_prefix or len(active_reqs) < 2:
            return raw
        seqs = [
            (r["tokens_ids"][: r["computed"]] if r["tokens_ids"] and r["computed"] > 0 else None)
            for r in active_reqs
        ]
        groups = decompose_shared_prefix_groups(seqs, unit=128)
        saved = sum(shared_prefix_savings(specs, d, len(m)) for d, m in groups)
        return max(0, raw - saved)

    while ticks < max_ticks and not all(r["done"] for r in reqs):
        for r in reqs:
            if r["id"] not in arrived and r["arrival"] <= ticks:
                arrived.add(r["id"])
                waiting.append(r)
        if not running and not waiting:
            ticks += 1
            continue

        used_blocks = physical_used_blocks(running)
        free_blocks = max(0, total_blocks - used_blocks)
        before = {"K": int(round(100.0 * used_blocks / total_blocks)), "R": len(running), "Q": len(waiting)}
        action = scheduling_limits(policy, before["R"], total_blocks)
        kv_action = action
        kv_hint = None
        if bridge is not None:
            miss = (
                float(expert_miss_schedule(ticks))
                if callable(expert_miss_schedule)
                else float(expert_miss_schedule or 0.0)
            )
            kv_action, kv_hint = bridge.step_limits(
                policy, before["R"], free_blocks, total_blocks, expert_miss_rate=miss
            )

        lookahead = None
        if waiting:
            for r in waiting:
                r["age"] += 1
            live_rows = [
                [r["prompt"] + r["generated"], r["computed"], max(1, r["max_tokens"] - r["generated"]), r["prompt"], r["generated"], r["id"]]
                for r in running
            ]
            wait_rows = [
                [r["prompt"], r["computed"], r["max_tokens"], r["prompt"], 0, r["id"]]
                for r in waiting[:20]
            ]
            snap = {
                "live": live_rows,
                "pending": wait_rows,
                "ages": [r["age"] for r in waiting[:20]],
                "slots": action["seqs"],
                "budget": action["budget"],
                "cap": total_blocks - 1,
                "guard": QWEN4_MAMBA_GUARD,
                "sizes": list(QWEN4_HYBRID_SIZES),
                "protected": waiting[0]["age"] >= 24,
            }
            if bridge is not None:
                snap = bridge.enrich_snapshot(
                    snap,
                    [req_obj(r) for r in running],
                    [req_obj(r) for r in waiting[:20]],
                    free_blocks=free_blocks,
                )
                if kv_hint is not None:
                    snap["kv_hint"] = kv_hint
            seen_ns = [r["arrival"] * 30_000_000 for r in reqs]
            choice = fb.decide(snap, seen_ns, ticks * 30_000_000, candidate=candidate, watermark=action["watermark"])
            if choice["plan"]:
                waiting = [waiting[i] for i in choice["order"]] + waiting[len(wait_rows) :]
                action["seqs"] = min(action["seqs"], max(1, len(running) + choice["plan"]["admit"]))
            if "full_guard" in snap:
                snap = {k: v for k, v in snap.items() if k != "full_guard"}
            lookahead = dict(**choice, snapshot=snap)

        eff_seqs = min(action["seqs"], kv_action["seqs"])
        eff_budget = bridge.clamp_budget(action["budget"], kv_action["budget"]) if bridge else action["budget"]
        newly_admitted = []
        while len(running) < eff_seqs and waiting:
            r = waiting.pop(0)
            running.append(r)
            newly_admitted.append(req_obj(r))
        if bridge is not None and newly_admitted:
            bridge.record_admitted(newly_admitted)

        rem_budget = eff_budget
        step_costs = []
        for r in list(running):
            if rem_budget <= 0:
                break
            if r["computed"] < r["prompt"]:
                take = min(rem_budget, r["prompt"] - r["computed"])
                r["computed"] += take
                rem_budget -= take
                step_costs.append(take)
            else:
                r["generated"] += 1
                r["computed"] += 1
                rem_budget -= 1
                step_costs.append(1)

        used_blocks = physical_used_blocks(running)
        max_used = max(max_used, used_blocks)
        step_preempts = 0
        while used_blocks > total_blocks and len(running) > 1:
            victim = running.pop()
            victim["computed"] = 0
            victim["generated"] = 0
            waiting.insert(0, victim)
            preemptions += 1
            step_preempts += 1
            used_blocks = physical_used_blocks(running)

        extra = {}
        if bridge is not None:
            bridge.observe_step_outcome(
                preemptions=step_preempts,
                actual_used_blocks=used_blocks,
                per_request_tokens=step_costs,
            )
            extra["kv_hint"] = kv_hint
            extra["kv_action"] = kv_action
            extra["kv_bridge"] = bridge.audit_snapshot()

        still = []
        for r in running:
            if r["computed"] >= r["prompt"] and r["generated"] >= r["target_gen"]:
                r["done"] = True
                fb.release(r["prompt"], r["generated"], r["max_tokens"])
            else:
                still.append(r)
        running = still
        used_after = physical_used_blocks(running)
        events.append(
            {
                "event": "step",
                "wave": wave_id,
                "decision_ns": ticks * 30_000_000,
                "before": before,
                "action": action,
                "effective_budget": eff_budget,
                "lookahead": lookahead,
                "running": len(running),
                "waiting": len(waiting),
                "tokens": sum(step_costs),
                "per_request": step_costs,
                "preemptions": step_preempts,
                "kv": round(used_after / total_blocks, 4),
                **extra,
            }
        )
        fb.dispatched(ticks * 30_000_000, step_costs)
        ticks += 1

    audit = audit_engine_events(events, bridge_enabled=bridge_enabled, aclgraph_floor=ACLGRAPH_MIN_BUDGET)
    return {
        "seed": seed,
        "completed": all(r["done"] for r in reqs),
        "ticks": ticks,
        "preemptions": preemptions,
        "max_used_blocks": max_used,
        "audit": audit,
        "events_count": len(events),
        "telemetry": bridge.telemetry.to_dict() if bridge is not None else None,
    }
