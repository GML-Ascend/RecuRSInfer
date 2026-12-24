"""File-based operator exchange. Never import, install or run supplied code."""

import re
from argparse import ArgumentParser
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from statistics import median
from uuid import uuid4

from .acceptance import compatible, gate
from .level0.bridge.queue import (
    profile_rows,
    publish,
    publish_once,
    receive,
    validate,
    wait_one,
)
from .operator_graph import MODE, inspect_service, signature
from .records import check as demand
from .records import read
from .replay import SLO, Policy, Replay, digest, save, workload

__all__ = [
    "main",
    "profile_rows",
    "publish",
    "publish_once",
    "receive",
    "replay_check",
    "validate",
    "verify_candidate",
    "wait_one",
]


def verify_candidate(root, queue, sha, deployment, pairs=5, dry=False, *, source_only=False):
    """Trusted local deployment record supplied by operator, not by the inbox."""
    demand(not source_only or dry, "Source-only replay is rehearsal-only")
    demand(re.fullmatch("[a-f0-9]{64}", sha) and pairs >= 5, "Invalid receipt or pair count")
    entry = read(queue / "received" / (sha + ".json"))
    demand(
        entry["status"] == "pending_replay" and entry["receipt_sha256"] == sha, "No valid receipt"
    )
    demand(not (queue / "verdicts" / (sha + ".json")).exists(), "Already replayed")
    r = entry["receipt"]
    demand(re.fullmatch("[a-f0-9]{64}", r["task_id"]), "Bad task ID")
    demand(dry or r["version"] != "identity-test", "Identity receipts are rehearsal-only")
    task = read(queue / "outbox" / (r["task_id"] + ".json"))
    validate(task, r)
    demand(
        not deployment.resolve().is_relative_to(queue.resolve()),
        "Deployment record cannot be from queue",
    )
    cfg = read(deployment)
    for key in ("model", "device", "runtime"):
        demand(cfg[key] == task[key], "Deployment mismatch: " + key)
    demand(
        cfg["version"] == r["version"]
        and cfg["tp"] == task["constraints"]["tp"] == 2
        and cfg["execution"] == task["constraints"]["execution"] == MODE,
        "Deployment mismatch",
    )
    profile = read(root / "profile-run.json")
    launch = signature(profile["runtime"], profiling=True)
    demand(
        launch == task["constraints"]["graph_signature"]
        and profile["profile"]["wave"] == task["profile_wave"],
        "Capture and task mismatch",
    )
    artifact = Path(cfg["artifact"])
    demand(
        artifact.is_file() and not artifact.resolve().is_relative_to(queue.resolve()),
        "Bad trusted artifact",
    )
    with artifact.open("rb") as f:
        checksum = sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            checksum.update(chunk)
    demand(checksum.hexdigest() == r["artifact_sha256"], "Artifact digest mismatch")
    ports = cfg["ports"]
    demand(
        len(ports) == 2 and all(type(p) is int and 1024 <= p <= 65535 for p in ports),
        "Invalid local ports",
    )
    demand(ports[0] != ports[1] or dry, "Separate control and candidate endpoints required")
    roots = [Path(path).resolve() for path in cfg["roots"]]
    demand(len(roots) == 2 and (roots[0] != roots[1] or dry), "Separate engine roots required")
    import fcntl

    with ExitStack() as locks:
        for path in sorted(set(roots)):
            demand(not path.is_relative_to(queue.resolve()), "Engine root cannot be in queue")
            lock = locks.enter_context((path / "lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        services = [
            inspect_service(path, port, profiling=False) for path, port in zip(roots, ports)
        ]
        demand(
            all(signature(s, profiling=False) == launch for s in services),
            "Unmatched engine settings",
        )
        clients = [Replay(path, port, SLO) for path, port in zip(roots, ports)]
        return replay_check(
            root,
            queue,
            sha,
            pairs,
            dry,
            task,
            clients,
            services=services,
            sample=profile["profile"],
            source_only=source_only,
        )


def replay_check(
    root, queue, sha, pairs, dry, task, clients, *, services=None, sample=None, source_only=False
):
    demand(not source_only or dry, "Source-only replay is rehearsal-only")
    demand(
        clients[0].identity and clients[0].identity == clients[1].identity,
        "Cache or engine limits differ",
    )
    source = read(root / "waves" / (task["profile_wave"] + ".json"))
    if sample is not None:
        demand(source.get("policy") == sample.get("policy"), "Original policy changed")
    workload0 = source["trace"]
    policy = Policy(**source.get("policy", {}))
    demand(digest(workload0) == task["trace_hash"], "Wrong original trace")
    originals = [c.run(policy, workload0, "operator-parity") for c in clients]
    demand(
        compatible(originals[1], originals[0])
        and (sample is None or compatible(originals[0], sample))
        and originals[0]["output_hash"] == task["output_hash"],
        "Original request parity failed",
    )
    replay_policy = policy if source_only else Policy()
    ref = workload0 if source_only else workload(9040, 16, 6, 8, 1100)
    checks = [clients[0].run(replay_policy, ref, "operator-control") for _ in range(2)]
    demand(
        all(row["total"] == row["correct"] > 0 for row in checks),
        "Reference quality failed",
    )
    demand(compatible(*checks), "Reference outputs differ")
    noise = abs(checks[0]["goodput"] - checks[1]["goodput"])
    results = []
    for j in range(pairs):
        trace = workload0 if source_only else workload(9050 + j, 16, 6, 8, 1100)
        rows = {
            k: clients[k].run(replay_policy, trace, "operator-replay")
            for k in ([0, 1] if j % 2 == 0 else [1, 0])
        }
        results.append([rows[0], rows[1]])
    floor = task["constraints"]["minimum_gain"]
    passed, reason = gate(results, floor, noise)
    speed = median(a["seconds"] / b["seconds"] for a, b in results)
    failures = [] if passed else [reason]
    if not (speed > 1 + floor and sum(a["seconds"] > b["seconds"] for a, b in results) > pairs / 2):
        failures.append("insufficient paired speedup")
    if dry:
        failures.append("dry run")
    result = {
        "task_id": task["task_id"],
        "receipt_sha256": sha,
        "passed": not failures,
        "rejections": failures,
        "dry_run": dry,
        "original": originals,
        "pairs": results,
        "controls": checks,
        "noise": noise,
        "goodput_gate": reason,
        "speedup": speed,
    }
    if source_only:
        result["scope"] = "original-trace-only"
    if services:
        result.update(services=services, graph_signature=task["constraints"]["graph_signature"])
    publish_once(queue / "verdicts" / (sha + ".json"), result)
    return result


def main():
    p = ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/profile"))
    p.add_argument("--queue", type=Path, default=Path("operator-queue"))
    sub = p.add_subparsers(dest="command", required=True)
    pub = sub.add_parser("publish")
    pub.add_argument("--model", required=True)
    pub.add_argument("--device", required=True)
    pub.add_argument("--runtime", required=True)
    pub.add_argument("--limit", type=int, default=3)
    rec = sub.add_parser("receive")
    sub.add_parser("wait-one")
    rec.add_argument("filename")
    check = sub.add_parser("verify")
    check.add_argument("receipt_sha")
    check.add_argument("--deployment", type=Path, required=True)
    check.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    for name in ("outbox", "inbox", "received", "verdicts"):
        (a.queue / name).mkdir(exist_ok=True, parents=True)
    if a.command == "publish":
        publish(a.root, a.queue, a.limit, a.model, a.device, a.runtime)
    elif a.command == "receive":
        receive(a.queue, a.filename)
    elif a.command == "wait-one":
        wait_one(a.queue)
    else:
        try:
            result = verify_candidate(a.root, a.queue, a.receipt_sha, a.deployment, dry=a.dry_run)
        except Exception as error:
            save(
                a.queue / "verdicts" / ("failure-" + uuid4().hex + ".json"),
                {"passed": False, "reason": str(error), "receipt": a.receipt_sha},
            )
            raise
        print("PASS" if result["passed"] else "NOT_ACCEPTED")


if __name__ == "__main__":
    main()
