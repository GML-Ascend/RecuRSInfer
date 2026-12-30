#!/usr/bin/env python3
"""Aggregate phase-2 standalone NPU records without hiding repeated runs."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def infer_seed(path: Path) -> str:
    if "validation" in path.name:
        return "20261240"
    if "conservative" in path.name:
        return "20261240"
    if "offline256" in path.name:
        return "20261230"
    return "20261230-or-unknown"


def record_rows(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for item in data.get("strategies", []):
        before = item.get("baseline", {})
        after = item.get("after", {})
        migration_ms = float(item.get("migration_ms", 0.0) or 0.0)
        decision_ms = item.get("decision_ms")
        saving_us = float(item.get("step_saving_us", 0.0) or 0.0)
        horizon = 64
        net_us = horizon * saving_us - migration_ms * 1000.0 - (float(decision_ms or 0.0) * 1000.0)
        rows.append({
            "source_file": path.name,
            "tokens": data.get("tokens"),
            "ratio": item.get("ratio"),
            "seed": infer_seed(path),
            "strategy": item.get("strategy"),
            "decision_reason": item.get("decision_reason"),
            "pair": json.dumps(item.get("pair"), separators=(",", ":")),
            "before_ms": before.get("complete_ms"),
            "after_ms": after.get("complete_ms"),
            "migration_ms": migration_ms,
            "decision_ms": decision_ms,
            "step_saving_us": saving_us,
            "net_gain_64_steps_us": net_us,
            "max_abs_output_delta": item.get("max_abs_output_delta"),
            "predicted_net_gain_us": item.get("predicted_net_gain_us"),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = sorted(args.directory.glob("phase2_probe*.json"))
    rows = [row for path in files for row in record_rows(path)]
    summary: dict[str, dict[str, int]] = defaultdict(lambda: {
        "total_decisions": 0, "accepted_migrations": 0, "rejected_migrations": 0,
        "positive": 0, "negative": 0, "no_migration_extra_cost": 0,
    })
    for row in rows:
        strategy = row["strategy"]
        if strategy == "default":
            continue
        summary[strategy]["total_decisions"] += 1
        if row["pair"] != "null":
            summary[strategy]["accepted_migrations"] += 1
        else:
            summary[strategy]["rejected_migrations"] += 1
            summary[strategy]["no_migration_extra_cost"] += 1
        if float(row["step_saving_us"] or 0) > 0:
            summary[strategy]["positive"] += 1
        elif float(row["step_saving_us"] or 0) < 0:
            summary[strategy]["negative"] += 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    csv_path = args.output.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    args.output.write_text(json.dumps({
        "files": [path.name for path in files],
        "rows": rows,
        "strategy_summary": summary,
        "measurement_table_samples": sum(
            len(json.loads(path.read_text(encoding="utf-8")).get("samples", []))
            for path in args.directory.glob("phase2_latency_table*.json")
        ),
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"json": str(args.output), "csv": str(csv_path), "rows": len(rows)}))


if __name__ == "__main__":
    main()
