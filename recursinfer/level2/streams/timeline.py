"""Measure cross-stream coverage in a single rank's Insight hardware export."""

import csv
import gzip
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from ...records import check
from ...replay import save

COMPUTE = {"AI_CORE", "AI_VECTOR_CORE", "MIX_AIC", "MIX_AIV"}


def hardware(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        check(
            {"start_ns", "duration_ns", "stream", "type", "name"} <= set(reader.fieldnames or ()),
            "Expected Insight hardware CSV in nanoseconds",
        )
        yield from reader


def measure(rows, *, rank, phase, window, start=None, end=None, include_aicpu=False):
    """Sweep half-open intervals, counting a span at most once even on several streams."""
    check(type(rank) is int and rank >= 0 and phase and window, "Missing rank or phase")
    check(start is None or end is None or start < end, "Empty window")
    changes = []
    collective_count = 0
    for row in rows:
        kind = row["type"].strip().upper()
        name = row["name"].strip().upper()
        collective = kind == "AI_CPU" and name in {"ALLREDUCEAICPUKERNEL", "ALLGATHERAICPUKERNEL"}
        if not collective and kind not in COMPUTE and kind != "COMMUNICATION":
            continue
        if name.startswith(("MEMCPY", "MEMSET", "EVENT", "NOTIFY", "WAIT", "SDMA")) or (
            "TENSORMOVE" in name
        ):
            continue
        stream = row["stream"].strip()
        check(stream, "Missing stream")
        a, duration = int(row["start_ns"]), int(row["duration_ns"])
        check(duration >= 0, "Negative duration")
        b = a + duration
        a = max(a, start) if start is not None else a
        b = min(b, end) if end is not None else b
        if a < b:
            if collective:
                collective_count += 1
                if not include_aicpu:
                    continue
            comm = kind == "COMMUNICATION" or collective
            changes.extend(((a, comm, stream, 1), (b, comm, stream, -1)))
    compute, communication = Counter(), Counter()
    total = covered = last = 0
    for now, comm, stream, delta in sorted(changes):
        if communication and now > last:
            total += now - last
            if compute and (
                len(compute) > 1 or len(communication) > 1 or compute.keys() != communication.keys()
            ):
                covered += now - last
        active = communication if comm else compute
        active[stream] += delta
        if active[stream] == 0:
            del active[stream]
        last = now
    return {
        "rank": rank,
        "phase": phase,
        "window": window,
        "start_ns": start,
        "end_ns": end,
        "aicpu_collectives": collective_count,
        "include_aicpu": include_aicpu,
        "communication_ns": total,
        "covered_ns": covered,
        "exposed_ns": total - covered,
        "overlap": covered / total if total else None,
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--rank-file", nargs=2, action="append", required=True)
    parser.add_argument("--phase", required=True)
    parser.add_argument("--window", required=True)
    parser.add_argument("--start", type=int)
    parser.add_argument("--end", type=int)
    parser.add_argument("--include-aicpu", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = [
        measure(
            hardware(Path(path)),
            rank=int(rank),
            phase=args.phase,
            window=args.window,
            start=args.start,
            end=args.end,
            include_aicpu=args.include_aicpu,
        )
        for rank, path in args.rank_file
    ]
    check(len({r["rank"] for r in results}) == len(results), "Repeated rank")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    save(args.output, results)
