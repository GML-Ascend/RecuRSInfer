"""Check per-request output and timing, then compute comparable graph trial metrics."""

from statistics import mean

from .records import check, observation, read
from .replay import SLO, Policy, digest, summary


def verify_observation(root, label, trace, policy, native, *, metadata):
    """Compare a saved observation with its wave and recompute client metrics."""
    result = observation(root, label)
    tag = result["wave"]
    saved = read(root / "waves" / (tag + ".json"))
    rows = saved["rows"]
    check(
        result["label"] == label
        and result["native"] == native
        and result["slo_ms"] == list(SLO)
        and Policy(**result["policy"]) == policy,
        tag,
    )
    check(all(result[k] == v for k, v in metadata.items()), tag)
    check(
        result["trace_hash"] == digest(trace) and saved["trace"] == trace and len(rows) == len(trace),
        tag,
    )
    # Only the runner records these fields. All other values must match the wave.
    local = {"start_ns", "mean_ms", *metadata}
    check(all(saved[k] == v for k, v in result.items() if k not in local), tag)
    for task, row in zip(trace, rows):
        times = row["times_ms"]
        check(
            row["id"] == task["id"]
            and row["at_ms"] == task["at_ms"]
            and row["correct"] == (row["text"] == task["answer"])
            and 1 < len(times) == len(row["ids"]) <= task["max_tokens"]
            and times == sorted(times)
            and row["lag_ms"] <= row["ttft"] == times[0]
            and row["end_ms"] >= row["at_ms"] + times[-1]
            and row["tpot"] == (times[-1] - times[0]) / (len(times) - 1),
            tag,
        )
    metrics = summary(rows, SLO)
    metrics["mean_ms"] = mean(row["end_ms"] - row["at_ms"] for row in rows)
    check(all(result[k] == v for k, v in metrics.items()), tag)
    return result, rows
