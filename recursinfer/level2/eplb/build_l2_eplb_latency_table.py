#!/usr/bin/env python3
"""Build a CPU-side latency bucket table from phase-2 NPU results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from recursinfer.level2.eplb.calibration import HardwareLatencyTable, LatencySample


def add_record(table: HardwareLatencyTable, token_count: int, counts: list[dict], metric: dict) -> None:
    if not counts:
        return
    rank_values = [sum(int(value) for value in row.values()) for row in counts]
    rank = max(range(len(rank_values)), key=rank_values.__getitem__)
    expert_values = [int(value) for value in counts[rank].values() if int(value) > 0]
    table.add(LatencySample(
        token_count=rank_values[rank],
        active_experts=len(expert_values),
        max_expert_tokens=max(expert_values, default=0),
        dispatch_tokens=max(0, rank_values[rank] - min(rank_values)),
        expert_compute_us=float(metric["compute_ms"]) * 1000,
        dispatch_us=float(metric["dispatch_ms"]) * 1000,
        combine_us=float(metric["combine_ms"]) * 1000,
        critical_path_us=float(metric["complete_ms"]) * 1000,
    ))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    table = HardwareLatencyTable()
    for path in args.inputs:
        data = json.loads(path.read_text(encoding="utf-8"))
        for record in data.get("strategies", []):
            token_count = int(data.get("tokens", 0))
            add_record(table, token_count, record.get("baseline_counts", []), record["baseline"])
            add_record(table, token_count, record.get("after_counts", []), record["after"])
    table.write(args.output)
    print(json.dumps({"output": str(args.output), "samples": len(table.samples)}))


if __name__ == "__main__":
    main()
