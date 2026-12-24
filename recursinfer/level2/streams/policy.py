"""Read-only recommendation for an audited full-batch decode graph pair."""

from math import isfinite
from statistics import median

from ...records import check


def calibrate(report, *, topology, prompt, latency_limit_pct, version="v1"):
    """Freeze one bucket using only paired calibration timings and an explicit latency limit."""
    check(
        topology
        and version
        and prompt > 0
        and isfinite(latency_limit_pct)
        and latency_limit_pct >= 0,
        "Invalid workload or limit",
    )
    pairs = report["pairs"]
    check(
        len(pairs) == 5 and report["width"] > 0 and report["tokens"] >= 2, "Incomplete calibration"
    )
    check(isfinite(report["noise_pct"]) and report["noise_pct"] >= 0, "Invalid noise")
    gains = []
    savings = []
    costs = []
    latency = {}
    for p in pairs:
        base, alt = p["native"], p["early"]
        for sample in (base, alt):
            check(
                all(
                    isfinite(sample[k]) and sample[k] > 0
                    for k in ("e2e_ms", "p95_ttft_ms", "p95_tpot_ms")
                ),
                "Invalid timing",
            )
        cost = alt["rpc_ms"]
        check(isfinite(cost) and cost >= 0, "Invalid switch cost")
        costs.append(cost)
        savings.append(base["e2e_ms"] - alt["e2e_ms"] - cost)
        gains.append(100 * (base["e2e_ms"] / (alt["e2e_ms"] + cost) - 1))
    for metric in ("p95_ttft_ms", "p95_tpot_ms"):
        latency[metric] = median(
            100
            * (
                (p["early"][metric] + (p["early"]["rpc_ms"] if metric == "p95_ttft_ms" else 0))
                / p["native"][metric]
                - 1
            )
            for p in pairs
        )
    reasons = []
    if median(gains) <= report["noise_pct"] or sum(g > 0 for g in gains) < 3:
        reasons.append("within_noise")
    if max(latency.values()) > latency_limit_pct:
        reasons.append("latency_limit")
    return {
        "topology": topology,
        "phase": "decode",
        "graph": report["width"],
        "scheduled": report["width"],
        "prompt": prompt,
        "budget": report["tokens"],
        "version": version,
        "gain_pct": median(gains),
        "noise_pct": report["noise_pct"],
        "wins": sum(g > 0 for g in gains),
        "latency_pct": latency,
        "latency_limit_pct": latency_limit_pct,
        "net_ms": median(savings),
        "rpc_ms": median(costs),
        "blocked": reasons,
    }


def recommend(policy, *, topology, phase, graph, scheduled, prompt, budget, ready, recent_changes):
    """No side effects. A ready entry is a (rank, version) pair for the candidate graph."""
    load = {
        "topology": topology,
        "phase": phase,
        "graph": graph,
        "scheduled": scheduled,
        "prompt": prompt,
        "budget": budget,
    }
    reasons = []
    matched = all(policy[k] == v for k, v in load.items())
    if not matched:
        reasons.append("unknown_load")
    elif len(ready) != 2 or {rank for rank, _ in ready} != {0, 1}:
        reasons.append("not_ready")
    elif any(version != policy["version"] for _, version in ready):
        reasons.append("version_mismatch")
    elif recent_changes >= 2:
        reasons.append("frequent_changes")
    else:
        reasons.extend(policy["blocked"])
    return {
        "load": load,
        "choice": "native" if reasons else "early",
        "reasons": reasons,
        "candidates": ["native", "early"] if matched else ["native"],
        "estimate": {k: policy[k] for k in ("net_ms", "rpc_ms", "gain_pct", "noise_pct", "wins")}
        if matched
        else None,
    }
