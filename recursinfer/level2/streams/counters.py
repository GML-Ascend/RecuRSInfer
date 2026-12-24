"""Join Qwen4 TP2 b64 PipeUtilization counters to rank-local Insight intervals."""

import csv
import gzip
from decimal import Decimal
from math import isfinite
from statistics import median

from ...records import check
from ...replay import percentile
from .timeline import hardware

FIELDS = (
    "aicore_time(us)",
    "aic_total_cycles",
    "aic_mac_time(us)",
    "aic_mte2_time(us)",
    "aic_scalar_time(us)",
    "cube_utilization(%)",
)


def nanoseconds(cell):
    value = Decimal(cell.strip()) * 1000
    check(value.is_finite() and value >= 0 and value == int(value), "Invalid microsecond field")
    return int(value)


def join(rows, events, shared, main, *, expected):
    """Replayed model, stream and task IDs repeat. Match on exact start time too."""
    slots = {}
    check(shared != main and expected > 0, "Invalid streams")
    for e in events:
        if e["stream"] not in (shared, main) or "Matmul" not in e["name"]:
            continue
        key = e["model"], e["stream"], e["task"], e["name"], int(e["start_ns"])
        check(key not in slots, "Ambiguous hardware slice")
        slots[key] = int(e["duration_ns"])
    branches = {"down": [], "gmm2": []}
    for r in rows:
        stream, name, shape = r["Stream ID"], r["Op Name"], r["Input Shapes"].strip('"')
        if stream == shared and name.startswith("aclnnMatmul") and shape == "64,256;2048,256":
            branch = "down"
        elif (
            stream == main
            and name.startswith("aclnnGroupedMatmul")
            and shape.startswith("512,256;256,256,2048;")
        ):
            branch = "gmm2"
        else:
            continue
        start = nanoseconds(r["Task Start Time(us)"])
        key = r["Model ID"], stream, r["Task ID"], name, start
        check(key in slots, "Unmatched counter")
        duration = slots.pop(key)
        check(
            duration > 0 and abs(duration - nanoseconds(r["Task Duration(us)"])) <= 1,
            "Duration mismatch",
        )
        metrics = {f: float(r[f]) for f in FIELDS}
        check(
            all(isfinite(x) and x >= 0 for x in metrics.values())
            and metrics["aic_total_cycles"] > 0,
            "Invalid counters",
        )
        branches[branch].append((start, start + duration, metrics))
    for events_for_branch in branches.values():
        check(len(events_for_branch) == expected, "Incomplete branch")
        events_for_branch.sort(key=lambda e: e[0])
    points = []
    for (a, b, down), (c, d, gmm) in zip(branches["down"], branches["gmm2"], strict=True):
        check(not points or min(a, c) >= points[-1]["end_ns"], "Interleaved layers")
        overlap = max(0, min(b, d) - max(a, c))
        points.append(
            {
                "end_ns": max(b, d),
                "overlap_us": overlap / 1000,
                "down_us": (b - a) / 1000,
                "gmm2_us": (d - c) / 1000,
                "down_outside_gmm2_us": (b - a - overlap) / 1000,
                **{"down_" + k: v for k, v in down.items()},
                **{"gmm2_" + k: v for k, v in gmm.items()},
            }
        )
    return points


def summarize(folder, shared):
    with gzip.open(folder / "op_summary.csv.gz", "rt", encoding="utf-8-sig", newline="") as stream:
        points = join(
            csv.DictReader(stream),
            hardware(folder / "hardware.csv.gz"),
            shared["shared_stream"],
            shared["main_stream"],
            expected=160,
        )
    for point, layer in zip(points, shared["layer_ns"], strict=True):
        check(
            round(point["down_us"] * 1000) == layer["down_duration"]
            and round(point["gmm2_us"] * 1000) == layer["gmm2"],
            "Layer mismatch",
        )
    stats = {}
    for k in points[0]:
        if k != "end_ns":
            series = [r[k] for r in points]
            stats[k] = {"median": median(series), "p95": percentile(series)}
    return {
        "count": len(points),
        "overlapping": sum(x["overlap_us"] > 0 for x in points),
        "stats": stats,
    }
