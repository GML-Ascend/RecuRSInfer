"""Aggregate phase-3 real-dispatch JSON files into a reproducible CSV.

The raw JSON files remain the source of truth.  This helper only flattens
per-strategy measurements so reports can be regenerated without copying
values by hand.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path


FIELDS = [
    "source", "tokens", "seed", "backend", "ratio", "strategy", "pair",
    "baseline_complete_ms", "after_complete_ms", "step_saving_us",
    "migration_ms", "decision_ms", "break_even_steps", "net_32_ms",
    "net_64_ms", "net_128_ms", "net_256_ms", "net_512_ms",
    "max_abs_output_delta", "decision_reason",
]


def flatten(path: Path) -> list[dict[str, object]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows: list[dict[str, object]] = []
    for item in data.get("strategies", []):
        baseline = item.get("baseline", {})
        after = item.get("after", {})
        net = item.get("net_gain_by_horizon_ms", {})
        rows.append({
            "source": path.name,
            "tokens": data.get("tokens"),
            "seed": data.get("seed"),
            "backend": data.get("backend"),
            "ratio": item.get("ratio"),
            "strategy": item.get("strategy"),
            "pair": json.dumps(item.get("pair"), separators=(",", ":")),
            "baseline_complete_ms": baseline.get("complete_ms"),
            "after_complete_ms": after.get("complete_ms"),
            "step_saving_us": item.get("step_saving_us"),
            "migration_ms": item.get("migration_ms"),
            "decision_ms": item.get("decision_ms", data.get("decision_cost_us", 0) / 1000),
            "break_even_steps": item.get("break_even_steps"),
            "net_32_ms": net.get("32"),
            "net_64_ms": net.get("64"),
            "net_128_ms": net.get("128"),
            "net_256_ms": net.get("256"),
            "net_512_ms": net.get("512"),
            "max_abs_output_delta": item.get("max_abs_output_delta"),
            "decision_reason": item.get("decision_reason"),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=Path("runs/l2-eplb"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    files = [Path(item) for item in sorted(glob.glob(str(args.run_dir / "phase3*.json")))]
    rows = [row for path in files for row in flatten(path)]
    output = args.output or args.run_dir / "phase3_summary.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"files": len(files), "rows": len(rows), "output": str(output)}))


if __name__ == "__main__":
    main()
