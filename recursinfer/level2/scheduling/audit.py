"""Formal 10-invariant runtime auditor and paired statistical A/B engine for L2-SCHED.

Audits both live Ascend 910C silicon ``engine.jsonl`` logs and offline replays:
  INV-1: Zero preemption (sum(preemptions) == 0)
  INV-2: ACLGraph budget floor (effective_budget >= min(policy_budget, floor))
  INV-3: Zero deadlock (every wave finishes with waiting == 0)
  INV-4: Zero KV leak after drain (kv <= 0.001 when running == 0 & waiting == 0)
  INV-5: Critical throttle compliance (throttle_prefill & R>0 => effective_seqs <= R)
  INV-6: Prefix deduplication soundness (disjoint positive intervals, unique members)
  INV-7: Main parity when disabled (no kv_hint/kv_action/kv_bridge keys when OFF)
  INV-8: receipt() contract compliance (action matches scheduling_limits + lookahead)
  INV-9: AIMD & telemetry boundedness (monotonic steps, headroom within [0, max])
  INV-10: Deterministic replay safety (JSON self-contained lookahead snapshots)
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
import statistics

from .limits import ACLGRAPH_MIN_BUDGET, scheduling_limits


def audit_engine_events(
    events: list[dict],
    bridge_enabled: bool = True,
    aclgraph_floor: int = ACLGRAPH_MIN_BUDGET,
    aimd_max_headroom: int = 12,
) -> dict:
    """Evaluate all 10 formal invariants over parsed ``engine.jsonl`` event dicts."""
    steps = [e for e in events if e.get("event") == "step"]
    applied_map = {e.get("wave"): e for e in events if e.get("event") == "applied"}

    total_preemptions = sum(int(s.get("preemptions", 0) or 0) for s in steps)
    floor_violations = 0
    throttle_violations = 0
    prefix_violations = 0
    parity_violations = 0
    receipt_violations = 0
    aimd_violations = 0
    replay_safety_violations = 0
    prev_bridge_steps = -1

    by_wave: dict[str, list[dict]] = {}
    for s in steps:
        wave = s.get("wave")
        by_wave.setdefault(wave, []).append(s)
        app = applied_map.get(wave) or {}
        policy = app.get("policy") or {}
        cap = app.get("capacity")
        policy_budget = int(policy.get("budget", s.get("action", {}).get("budget", aclgraph_floor)))
        eff_budget = s.get("effective_budget")
        if bridge_enabled and eff_budget is not None:
            expected_floor = min(policy_budget, int(aclgraph_floor))
            if int(eff_budget) < expected_floor:
                floor_violations += 1

        # INV-8: receipt() contract compliance when applied capacity & policy are present
        if policy and cap is not None and "action" in s and "before" in s:
            expected_act = scheduling_limits(policy, int(s["before"]["R"]), int(cap))
            look = s.get("lookahead") or {}
            if policy.get("planner") and look.get("plan"):
                expected_act["seqs"] = min(
                    expected_act["seqs"],
                    max(1, int(s["before"]["R"]) + int(look["plan"]["admit"])),
                )
            if (
                s["action"] != expected_act
                or int(s.get("running", 0)) > expected_act["seqs"]
                or int(s.get("tokens", 0)) > expected_act["budget"]
            ):
                receipt_violations += 1

        # INV-10: Deterministic replay safety (JSON-serializable snapshot without leaked objects)
        look = s.get("lookahead") or {}
        snap = look.get("snapshot")
        if snap is not None:
            if "full_guard" in snap:
                replay_safety_violations += 1
            else:
                try:
                    json.dumps(snap)
                except TypeError:
                    replay_safety_violations += 1

        kv_hint = s.get("kv_hint")
        if bridge_enabled:
            before_r = int(s.get("before", {}).get("R", 0))
            if kv_hint and kv_hint.get("throttle_prefill") and before_r > 0:
                eff_seqs = int((s.get("kv_action") or s.get("action") or {}).get("seqs", 0))
                if eff_seqs > before_r:
                    throttle_violations += 1
            for item in (snap or {}).get("prefix_groups") or []:
                if not isinstance(item, (list, tuple)) or len(item) != 2:
                    prefix_violations += 1
                else:
                    delta, members = item
                    if int(delta) <= 0 or len(members) < 2 or len(set(members)) != len(members):
                        prefix_violations += 1
            kb = s.get("kv_bridge")
            if isinstance(kb, dict) and isinstance(kb.get("telemetry"), dict):
                tel = kb["telemetry"]
                st = int(tel.get("steps", 0))
                hd = int(tel.get("aimd_current_headroom", 0))
                if st < prev_bridge_steps or hd < 0 or hd > aimd_max_headroom:
                    aimd_violations += 1
                prev_bridge_steps = st
        else:
            if "kv_hint" in s or "kv_action" in s or "kv_bridge" in s:
                parity_violations += 1

    undrained_waves = []
    kv_leak_waves = []
    for wave, wsteps in by_wave.items():
        last = wsteps[-1]
        if int(last.get("waiting", 0)) > 0:
            undrained_waves.append(wave)
        elif int(last.get("running", 0)) == 0 and float(last.get("kv", 0.0)) > 0.001:
            kv_leak_waves.append(wave)

    invariants = {
        "INV_1_zero_preemption": total_preemptions == 0,
        "INV_2_aclgraph_budget_floor": floor_violations == 0,
        "INV_3_zero_deadlock": len(undrained_waves) == 0,
        "INV_4_zero_kv_leak": len(kv_leak_waves) == 0,
        "INV_5_critical_throttle_compliance": throttle_violations == 0,
        "INV_6_prefix_dedup_soundness": prefix_violations == 0,
        "INV_7_main_parity_when_disabled": parity_violations == 0,
        "INV_8_receipt_contract_compliance": receipt_violations == 0,
        "INV_9_aimd_telemetry_boundedness": aimd_violations == 0,
        "INV_10_deterministic_replay_safety": replay_safety_violations == 0,
    }
    return {
        "passed": all(invariants.values()),
        "invariants": invariants,
        "metrics": {
            "total_steps": len(steps),
            "waves": len(by_wave),
            "total_preemptions": total_preemptions,
            "floor_violations": floor_violations,
            "throttle_violations": throttle_violations,
            "prefix_violations": prefix_violations,
            "parity_violations": parity_violations,
            "receipt_violations": receipt_violations,
            "aimd_violations": aimd_violations,
            "replay_safety_violations": replay_safety_violations,
            "undrained_waves": undrained_waves,
            "kv_leak_waves": kv_leak_waves,
        },
    }


def audit_engine_jsonl(
    path: str | Path,
    bridge_enabled: bool = True,
    aclgraph_floor: int = ACLGRAPH_MIN_BUDGET,
) -> dict:
    """Load an ``engine.jsonl`` file and evaluate all 10 formal invariants."""
    events = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf8").splitlines()
        if line.strip()
    ]
    return audit_engine_events(
        events,
        bridge_enabled=bridge_enabled,
        aclgraph_floor=aclgraph_floor,
    )


def _sign_test_two_sided(wins: int, total: int) -> float:
    if total <= 0:
        return 1.0
    k = min(wins, total - wins)
    tail = sum(math.comb(total, i) for i in range(k + 1)) / (2 ** total)
    return min(1.0, 2.0 * tail)


def _bootstrap_ci_95(
    values: list[float],
    seed: int = 20261229,
    n_boot: int = 2000,
) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return (round(means[int(0.025 * n_boot)], 4), round(means[int(0.975 * n_boot)], 4))


def _wilcoxon_signed_rank(diffs: list[float]) -> dict:
    """Compute Wilcoxon W+, W-, and normal-approximation z-score on non-zero paired diffs."""
    nz = [(abs(d), 1 if d > 0 else -1) for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return {"n_nonzero": 0, "w_plus": 0.0, "w_minus": 0.0, "z_score": 0.0}
    nz.sort(key=lambda x: x[0])
    # Assign average ranks for ties
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(nz[j + 1][0] - nz[i][0]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * (i + 1 + j + 1)
        for k in range(i, j + 1):
            ranks[k] = avg_rank
        i = j + 1
    w_plus = sum(r for r, (_, s) in zip(ranks, nz) if s > 0)
    w_minus = sum(r for r, (_, s) in zip(ranks, nz) if s < 0)
    mean_w = n * (n + 1) / 4.0
    std_w = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    z = (w_plus - mean_w) / std_w if std_w > 0 else 0.0
    return {
        "n_nonzero": n,
        "w_plus": round(w_plus, 2),
        "w_minus": round(w_minus, 2),
        "z_score": round(z, 4),
    }


def compare_ab_waves(
    baseline_values: list[float],
    candidate_values: list[float],
    higher_is_better: bool = True,
    seed: int = 20261229,
) -> dict:
    """Paired statistical A/B audit with Bootstrap 95% CI, sign test, Wilcoxon, & Cohen's d."""
    if len(baseline_values) != len(candidate_values) or not baseline_values:
        raise ValueError("baseline_values and candidate_values must be non-empty and equal length")
    n = len(baseline_values)
    pct_deltas = []
    raw_diffs = []
    wins = 0
    for b, c in zip(baseline_values, candidate_values):
        diff = (c - b) if higher_is_better else (b - c)
        raw_diffs.append(diff)
        pct = (diff / max(1e-9, abs(b))) * 100.0
        pct_deltas.append(pct)
        if diff > 0:
            wins += 1

    mean_pct = statistics.mean(pct_deltas)
    sd_pct = statistics.stdev(pct_deltas) if n > 1 else 0.0
    mean_raw = statistics.mean(raw_diffs)
    sd_raw = statistics.stdev(raw_diffs) if n > 1 else 0.0
    cohen_d = (mean_raw / sd_raw) if sd_raw > 1e-12 else 0.0
    payload = json.dumps({"b": baseline_values, "c": candidate_values}, sort_keys=True).encode("utf8")
    return {
        "n_pairs": n,
        "wins": wins,
        "win_rate": round(wins / n, 4),
        "mean_gain_pct": round(mean_pct, 4),
        "sd_gain_pct": round(sd_pct, 4),
        "ci95_pct": _bootstrap_ci_95(pct_deltas, seed=seed),
        "sign_test_p": round(_sign_test_two_sided(wins, n), 10),
        "wilcoxon": _wilcoxon_signed_rank(raw_diffs),
        "cohen_d": round(cohen_d, 4),
        "provenance_sha256": hashlib.sha256(payload).hexdigest(),
    }
