"""Audit alternating, fully drained graph experiments. No serving-time changes."""

from itertools import pairwise
from math import isfinite
from statistics import median

from ...records import check
from ...replay import digest, percentile


def metrics(batch, width, tokens):
    ids, ticks = batch["ids"], batch["ticks"]
    check(
        len(ids) == len(ticks) == width
        and all(len(row) == tokens for row in ids + ticks)
        and digest(ids) == batch["output"],
        "Invalid output evidence",
    )
    check(
        all(isfinite(t) and t > 0 for row in ticks for t in row)
        and all(a <= b for row in ticks for a, b in pairwise(row)),
        "Invalid clock",
    )
    elapsed = max(row[-1] for row in ticks)
    check(elapsed == batch["e2e_ms"], "Inconsistent elapsed time")
    cost = batch["start"]["ms"]
    check(isfinite(cost) and cost >= 0, "Invalid selection time")
    return {
        "tok_s": 1000 * width * tokens / elapsed,
        "e2e_ms": elapsed,
        "rpc_ms": cost,
        "p95_ttft_ms": percentile([row[0] for row in ticks]),
        "p95_tpot_ms": percentile([(row[-1] - row[0]) / (tokens - 1) for row in ticks]),
        "median_step_ms": median(b - a for a, b in pairwise([max(step) for step in zip(*ticks)])),
    }


def compare(rows, *, width, tokens, layers):
    """Require five AB/BA pairs and matching per-rank graph replay counters."""
    check(width > 0 and tokens >= 2 and layers > 0, "Invalid workload")
    check([r["version"] for r in rows] == [0, 1, 1, 0, 0, 1, 1, 0, 0, 1], "Incorrect pair order")
    versions = [[], []]
    pids = set()
    for r in rows:
        v = r["version"]
        measurements = metrics(r, width, tokens)
        check(r["ids"] == rows[0]["ids"], "Output mismatch")
        for side in ("start", "end"):
            ranks = r[side]["ranks"]
            check(
                [x["rank"] for x in ranks] == [0, 1]
                and all(x["version"] == v and x["covered"] == layers for x in ranks),
                "Rank mismatch",
            )
            pids.add(tuple(x["pid"] for x in ranks))
        for start, end in zip(r["start"]["ranks"], r["end"]["ranks"], strict=True):
            expected = [0, 0]
            expected[v] = tokens - 1
            check(
                [b - a for a, b in zip(start["counts"], end["counts"], strict=True)] == expected,
                "Replay count mismatch",
            )
        versions[v].append(measurements)
    check(len(pids) == 1, "Worker changed")
    native, early = versions
    pairs = [
        {
            "native": a,
            "early": b,
            "gain_pct": 100 * (b["tok_s"] / a["tok_s"] - 1),
            "gain_with_rpc_pct": 100 * (a["e2e_ms"] / (b["e2e_ms"] + b["rpc_ms"]) - 1),
        }
        for a, b in zip(native, early, strict=True)
    ]

    def center(series):
        return {k: median(r[k] for r in series) for k in series[0]}

    return {
        "tokens": tokens,
        "width": width,
        "output": rows[0]["output"],
        "native": center(native),
        "early": center(early),
        "pairs": pairs,
        "noise_pct": median(100 * abs(b["tok_s"] / a["tok_s"] - 1) for a, b in pairwise(native)),
        "gain_pct": median(x["gain_pct"] for x in pairs),
        "gain_with_rpc_pct": median(x["gain_with_rpc_pct"] for x in pairs),
        "wins": sum(x["gain_pct"] > 0 for x in pairs),
    }
