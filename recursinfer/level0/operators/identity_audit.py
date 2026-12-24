"""Verify rank agreement and NPU replay deltas for single-request identity trials."""

import argparse
import json
from pathlib import Path

from ...records import check, read
from ...replay import save


def audit(ready, streams):
    """A prefill observation closes the preceding decode span on both workers."""
    check(
        len(ready) == len(streams) == 2 and len(streams[0]) == len(streams[1]) > 0,
        "Incomplete TP2 evidence",
    )
    check(
        ready[0]["session"] == ready[1]["session"] and ready[0]["pid"] != ready[1]["pid"],
        "Inconsistent session or worker IDs",
    )
    for rank, info in enumerate(ready):
        check(info["rank"] == rank and len(set(info["graphs"])) == 2, "Invalid graph pair")
    epoch = slot = 0
    expected = [0, 0]
    verified = [0, 0]
    commits = []
    failures = []
    request = None
    seen = set()
    for step, pair in enumerate(zip(*streams), 1):
        first, second = pair
        for key in ("step", "order", "event", "epoch", "slot", "decision", "command"):
            check(first.get(key) == second.get(key), f"Rank mismatch at step {step}: {key}")
        for rank, event in enumerate(pair):
            check(
                event["rank"] == rank
                and event["pid"] == ready[rank]["pid"]
                and event["step"] == step,
                "Worker changed or missing step",
            )
        check(len(first["order"]) == 1, "Only single-request evidence is supported")
        rid, n = first["order"][0]
        if first["event"] == "prefill":
            check(n > 1 and rid not in seen, "Invalid or repeated prefill")
            request = rid
            seen.add(rid)
            check(all(e["counts"] == expected for e in pair), "NPU counters differ from replay log")
            verified = expected.copy()
        else:
            check(first["event"] == "decode" and n == 1 and rid == request, "Discontinuous request")
            cmd = first["command"]
            if first["decision"] == "commit":
                epoch += 1
                slot = 1 - slot
                check(
                    cmd["epoch"] == epoch
                    and cmd["slot"] == slot
                    and cmd["size"] == 1
                    and cmd["session"] == ready[0]["session"],
                    "Unexpected commit",
                )
                commits.append(step)
            elif first["decision"] != "hold":
                failures.append({"step": step, "reason": first["decision"]})
            else:
                check(cmd is None, "Unaccounted command")
            for event, info in zip(pair, ready):
                check(
                    event["graph"] == info["graphs"][slot] and event["kv_ok"] is True,
                    "Graph or KV mismatch",
                )
            expected[slot] += 1
        check(first["slot"] == slot and first["epoch"] == epoch, "Unexpected version")
    return {
        "session": ready[0]["session"],
        "requests": len(seen),
        "steps": len(streams[0]),
        "replays": expected,
        "counter_verified": verified,
        "commits": commits,
        "rejections": failures,
        "final_slot": slot,
        "deployable": False,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    root = args.root
    logs = root / "control" if (root / "control").is_dir() else root
    check(not args.output.exists(), "Choose a new audit output")
    save(
        args.output,
        audit(
            [read(root / f"ready-{i}.json") for i in range(2)],
            [
                list(map(json.loads, (logs / f"switch-{i}.jsonl").read_text().splitlines()))
                for i in range(2)
            ],
        ),
    )
