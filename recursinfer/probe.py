"""Native and extension parity check."""

import argparse
from pathlib import Path

from .replay import Policy, Replay, save, workload


def probe():
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--root", default="runs/default", type=Path)
    parser.add_argument("--port", default=18149, type=int)
    args = parser.parse_args()
    service = Replay(args.root, args.port, (3000, 300), native=args.native)
    trace = workload(91, 5)
    service.run(Policy(), trace, "warmup")
    results = [service.run(Policy(), trace, f"reference-{i}") for i in range(2)]
    save(args.root / "probe.json", results)
    if len({(r["trace_hash"], r["output_hash"]) for r in results}) != 1:
        raise RuntimeError("Baseline output differs across passes")
    if not all(r["correct"] == r["total"] for r in results):
        raise RuntimeError("Some copy tasks failed")
    print("REFERENCE_OK", results[0]["output_hash"])


if __name__ == "__main__":
    probe()
