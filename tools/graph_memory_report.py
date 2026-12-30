#!/usr/bin/env python3
"""Summarize NPU graph memory from worker driver logs.

The worker log reports the total graph pool for that process.  Comparing two
otherwise identical runs gives the marginal cost of an added graph variant.
"""

import argparse
import json
import re
from pathlib import Path


MEMORY_RE = re.compile(r"\(([0-9]+) bytes\)\s+for NPU graph memory")
RANK_RE = re.compile(r"Worker_TP([0-9]+)")


def read_graph_memory(path: Path) -> list[dict[str, object]]:
    rows = []
    for line in path.read_text(encoding="utf8", errors="replace").splitlines():
        match = MEMORY_RE.search(line)
        if not match:
            continue
        value = int(match.group(1))
        rank = RANK_RE.search(line)
        row = {"file": str(path), "bytes": value, "gib": value / (1 << 30)}
        if rank:
            row["rank"] = int(rank.group(1))
        rows.append(row)
    return rows


def summarize(baseline: Path, candidate: Path) -> dict[str, object]:
    base = read_graph_memory(baseline)
    current = read_graph_memory(candidate)
    if len(base) != len(current):
        raise ValueError("Baseline and candidate need the same number of rank records")
    if all("rank" in row for row in base + current):
        base_by_rank = {row["rank"]: row for row in base}
        current_by_rank = {row["rank"]: row for row in current}
        if set(base_by_rank) != set(current_by_rank):
            raise ValueError("Baseline and candidate rank records do not match")
        ranks = sorted(base_by_rank)
        base = [base_by_rank[rank] for rank in ranks]
        current = [current_by_rank[rank] for rank in ranks]
    deltas = [now["bytes"] - old["bytes"] for old, now in zip(base, current, strict=True)]
    return {
        "baseline": base,
        "candidate": current,
        "delta_bytes": deltas,
        "delta_mib": [x / (1 << 20) for x in deltas],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = summarize(args.baseline, args.candidate)
    text = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
