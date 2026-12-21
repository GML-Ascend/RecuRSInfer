"""Recompute the decode-graph operator ranking and audit an isolated queue exercise."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from .exchange import profile_rows, validate
from .operator_graph import MODE, decode_windows, signature
from .records import check, read
from .replay import digest, save, summary, workload


def verify_wave(root, item):
    data = read(root / "waves" / (item["wave"] + ".json"))
    check(all(data[k] == v for k, v in item.items()), item["wave"])
    check(
        digest(data["trace"]) == item["trace_hash"]
        and len(data["trace"]) == len(data["rows"]) == item["total"],
        "Trace mismatch",
    )
    for task, row in zip(data["trace"], data["rows"]):
        check(
            row["correct"] and task["answer"] == row["text"] and task["id"] == row["id"],
            "Answer mismatch",
        )
    check(
        all(item[k] == v for k, v in summary(data["rows"], data["slo_ms"]).items()), "Metrics mismatch"
    )


def read_receipt(sandbox, name, status):
    msg = sandbox / "inbox" / (name + ".json")
    key = sha256(msg.read_bytes()).hexdigest()
    entry = read(sandbox / "received" / (key + ".json"))
    check(entry["receipt_sha256"] == key and entry["status"] == status, "Wrong receipt status")
    return key, read(msg), entry


def verify(source, root, queue):
    info = read(source / "profile-run.json")
    launch = signature(info["runtime"], profiling=True)
    sample = info["profile"]
    for batch in [info["reference"], sample]:
        verify_wave(source, batch)
        check(all(batch[k] == sample[k] for k in ("trace_hash", "output_hash")), "Profile parity")
    windows = decode_windows(source, sample["wave"])
    ranking = profile_rows(source / "profile", windows)
    ranking.update(execution=MODE, graph_signature=launch, profile_wave=sample["wave"])
    check(json.loads(json.dumps(ranking)) == read(source / "operator-ranking.json"), "Ranking mismatch")

    tasks = []
    for path in (queue / "outbox").glob("*.json"):
        task = read(path)
        if task["profile_wave"] != sample["wave"]:
            continue
        check(
            task["task_id"] == path.stem == digest({k: v for k, v in task.items() if k != "task_id"}),
            "Invalid task digest",
        )
        check(
            task["constraints"]["execution"] == MODE
            and task["constraints"]["graph_signature"] == launch,
            "Wrong graph configuration",
        )
        check(all(task[k] == sample[k] for k in ("trace_hash", "output_hash")), "Wrong profile")
        tasks.append(task)
    tasks.sort(key=lambda t: t["priority"])
    check(tasks and [t["priority"] for t in tasks] == list(range(1, len(tasks) + 1)), "Task priorities")
    operators = [t["operator"] for t in tasks]
    check(operators == ranking["compute_shapes"][: len(tasks)], "Hotspot mismatch")

    fixture = root / "fixture"
    sandbox = fixture / "sandbox"
    first = tasks[0]
    check(read(sandbox / "outbox" / (first["task_id"] + ".json")) == first, "Wrong fixture task")
    rejected, invalid, _ = read_receipt(sandbox, "unverified", "rejected")
    key, receipt, entry = read_receipt(sandbox, "transport", "pending_replay")
    check(
        invalid == dict(receipt, precision_pass=False)
        and not (sandbox / "verdicts" / (rejected + ".json")).exists(),
        "Unexpected negative fixture",
    )
    validate(first, receipt)
    check(
        entry["receipt"] == receipt
        and receipt["artifact_sha256"]
        == sha256((fixture / "not-a-kernel.txt").read_bytes()).hexdigest(),
        "Fixture artifact mismatch",
    )
    result = read(sandbox / "verdicts" / (key + ".json"))
    check(
        result["receipt_sha256"] == key
        and result["task_id"] == first["task_id"]
        and result["dry_run"] is True
        and result["passed"] is False,
        "Invalid dry run",
    )
    services = result["services"]
    check(
        len(services) == 2
        and result["graph_signature"] == launch
        and all(signature(s, profiling=False) == launch for s in services),
        "Unmatched replay services",
    )
    independent = services[0]["devices"] != services[1]["devices"]
    if independent:
        check(
            len(set((services[0]["devices"] + "," + services[1]["devices"]).split(","))) == 4,
            "Overlapping devices",
        )
    peer = root.with_name(root.name + "-peer") if independent else root
    for batch in result["controls"]:
        verify_wave(root, batch)
    check(len(result["controls"]) == 2 and len(result["pairs"]) == 5, "Incomplete exercise")
    for i, (a, b) in enumerate([result["original"], *result["pairs"]]):
        verify_wave(root, a)
        verify_wave(peer, b)
        expected = digest(workload(9049 + i, 16, 6, 8, 1100)) if i else sample["trace_hash"]
        check(
            a["trace_hash"] == b["trace_hash"] == expected and a["output_hash"] == b["output_hash"],
            "Paired replay mismatch",
        )
        if not i:
            check(a["output_hash"] == sample["output_hash"], "Profile output mismatch")
    return dict(
        execution=MODE,
        model=first["model"],
        device=first["device"],
        runtime=first["runtime"],
        profile_requests=sample["total"],
        decode_steps=len(windows),
        covered_steps=ranking["covered_steps"],
        operators=operators,
        dry_run=True,
        passed=False,
        distinct_services=independent,
        profiler_during_acceptance=False,
        pairs=len(result["pairs"]),
        matched_requests_per_arm=sum(a["total"] for a, _ in result["pairs"]),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=Path("runs/profile"))
    cli.add_argument("--root", type=Path, default=Path("runs/operator-check"))
    cli.add_argument("--queue", type=Path, default=Path("operator-queue"))
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    report = verify(args.source, args.root, args.queue)
    if args.output:
        save(args.output, report)
    print(json.dumps(report, ensure_ascii=False))
