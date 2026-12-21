"""File-based operator exchange. Never import, install or run supplied code."""

import csv
import json
import math
import os
import re
from argparse import ArgumentParser
from bisect import bisect_right
from collections import defaultdict
from contextlib import ExitStack
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from statistics import median
from uuid import uuid4

from .acceptance import compatible, gate
from .operator_graph import MODE, decode_windows, inspect_service, signature
from .records import check as demand
from .records import read
from .replay import Policy, Replay, digest, save, workload


def publish_once(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.parent / ("." + uuid4().hex)
    try:
        tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")
        try:
            if os.name == "nt":
                os.rename(tmp, path)  # Windows rename fails if the destination exists
            else:
                os.link(tmp, path)
        except FileExistsError:
            demand(read(path) == obj, "Immutable queue object already exists")
    finally:
        tmp.unlink(missing_ok=True)


def profile_rows(directory, windows=None):
    """Aggregate comparable device work; separate communication from compute."""
    paths = sorted(directory.rglob("kernel_details.csv"))
    demand(paths, "Run the offline torch_npu profiler analysis first")
    if windows is not None:
        demand(windows and len(paths) == 2, "Expected both TP ranks and decode windows")
        starts = [start for start, _ in windows]
        coverage = [set() for _ in paths]
    groups = defaultdict(list)
    by_type = defaultdict(float)
    total = 0.0
    for rank, path in enumerate(paths):
        with path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                us = float(r["Duration(us)"])
                if not math.isfinite(us) or us <= 0:
                    continue
                if windows is not None:
                    ns = int(Decimal(r["Start Time(us)"].strip()) * 1000)
                    i = bisect_right(starts, ns) - 1
                    if i < 0 or ns >= windows[i][1]:
                        continue
                    coverage[rank].add(i)
                kind = r["Type"].strip()
                shapes = r["Input Shapes"].strip('" ')
                dt = r["Input Data Types"].strip('" ')
                output = r["Output Shapes"].strip('" ')
                total += us
                by_type[kind] += us
                if not shapes or shapes in ("N/A", "NULL") or not dt or dt in ("N/A", "NULL"):
                    continue
                if kind.lower().startswith(("hcom", "hccl", "memcpy", "memset", "event")):
                    continue
                groups[(kind, shapes, dt, output)].append((rank, us))
    demand(total > 0 and groups, "Profile lacks operator shapes and timings")
    ranking = []
    for (kind, shapes, dt, output), samples in groups.items():
        if windows is not None and len({rank for rank, _ in samples}) != 2:
            continue
        times = [t for _, t in samples]
        ranking.append(
            dict(
                op=kind,
                input_shapes=shapes,
                input_types=dt,
                output_shapes=output,
                calls=len(times),
                device_us=round(sum(times), 3),
                median_us=round(median(times), 3),
                share=round(sum(times) / total, 7),
                ranks=len(set(d for d, _ in samples)),
            )
        )
    ranking.sort(key=lambda r: -r["device_us"])
    result = dict(
        files=len(paths),
        total_us=round(total, 3),
        by_type=sorted(((k, round(v, 3)) for k, v in by_type.items()), key=lambda p: -p[1])[:12],
        compute_shapes=ranking[:12],
    )
    if windows is not None:
        demand(
            ranking and all(len(s) == len(windows) for s in coverage),
            "Missing shapes or incomplete per-rank decode coverage",
        )
        result.update(decode_steps=len(windows), covered_steps=[len(s) for s in coverage])
    return result


def publish(root, queue, limit, model, device, scope):
    info = read(root / "profile-run.json")
    demand(1 <= limit <= 12, "Choose between 1 and 12 operator tasks")
    runtime = info.get("runtime")
    demand(runtime and runtime["argv"][0] == model, "Missing graph runtime or model mismatch")
    launch = signature(runtime, profiling=True)
    demand(compatible(info["profile"], info["reference"]), "Profile differs from reference")
    profile_wave = read(root / "waves" / (info["profile"]["wave"] + ".json"))
    demand(digest(profile_wave["trace"]) == info["profile"]["trace_hash"], "Trace hash mismatch")
    demand(all(profile_wave[k] == v for k, v in info["profile"].items()), "Mismatched profile wave")
    rank = profile_rows(root / "profile", decode_windows(root, info["profile"]["wave"]))
    rank.update(execution=MODE, graph_signature=launch, profile_wave=info["profile"]["wave"])
    save(root / "operator-ranking.json", rank)
    for position, bottleneck in enumerate(rank["compute_shapes"][:limit], 1):
        body = dict(
            schema=1,
            priority=position,
            operator=bottleneck,
            model=model,
            device=device,
            runtime=scope,
            profile_wave=info["profile"]["wave"],
            trace_hash=info["profile"]["trace_hash"],
            output_hash=info["profile"]["output_hash"],
            constraints=dict(
                no_output_change=True,
                max_workspace_bytes=256 * 1024**2,
                execution=MODE,
                graph_signature=launch,
                phase="decode",
                tp=2,
                minimum_gain=0.05,
                minimum_pairs=5,
            ),
            required=[
                "artifact_sha256",
                "version",
                "op",
                "input_shapes",
                "input_types",
                "device",
                "workspace_bytes",
                "precision_pass",
                "before_us",
                "after_us",
                "runtime",
                "execution",
            ],
        )
        task_id = digest(body)
        publish_once(queue / "outbox" / (task_id + ".json"), dict(task_id=task_id, **body))
        print("PUBLISHED", task_id, bottleneck["op"], bottleneck["device_us"])


def validate(task, r):
    demand(
        task["task_id"] == digest({k: v for k, v in task.items() if k != "task_id"}),
        "Invalid task digest",
    )
    demand(r.get("task_id") == task["task_id"] and r.get("schema") == 1, "Unexpected task/version")
    for key in task["required"]:
        demand(key in r, "Missing " + key)
    for key in ("op", "input_shapes", "input_types"):
        demand(r[key] == task["operator"][key], "Wrong " + key)
    for key in ("device", "runtime"):
        demand(r[key] == task[key], "Wrong " + key)
    demand(r["execution"] == task["constraints"]["execution"], "Unverified execution mode")
    demand(r["precision_pass"] is True, "Failed operator precision")
    demand(
        isinstance(r["version"], str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", r["version"]),
        "Bad version",
    )
    demand(
        isinstance(r["artifact_sha256"], str) and re.fullmatch("[a-f0-9]{64}", r["artifact_sha256"]),
        "Bad digest",
    )
    demand(
        type(r["workspace_bytes"]) is int
        and 0 <= r["workspace_bytes"] <= task["constraints"]["max_workspace_bytes"],
        "Workspace cap exceeded",
    )
    demand(
        all(type(r[k]) in (int, float) and math.isfinite(r[k]) for k in ("before_us", "after_us"))
        and 0 < r["after_us"] < r["before_us"],
        "No measured operator gain",
    )


def receive(queue, filename):
    demand(bool(re.fullmatch(r"[A-Za-z0-9_-]{1,120}\.json", filename)), "Invalid receipt name")
    source = queue / "inbox" / filename
    demand(
        not source.is_symlink() and source.is_file() and source.stat().st_size < 65536,
        "Bad receipt file",
    )
    raw = source.read_bytes()
    sha = sha256(raw).hexdigest()
    result = dict(receipt_sha256=sha)
    try:
        r = json.loads(raw)
        demand(
            isinstance(r, dict)
            and isinstance(r.get("task_id"), str)
            and re.fullmatch("[a-f0-9]{64}", r["task_id"]),
            "Invalid task ID",
        )
        json.dumps(r, allow_nan=False)
        task = read(queue / "outbox" / (r["task_id"] + ".json"))
        validate(task, r)
        demand(task["constraints"]["execution"] == MODE, "Only decode-graph tasks are accepted")
        result.update(status="pending_replay", receipt=r)
    except (ValueError, TypeError, KeyError, OSError, OverflowError, RecursionError) as error:
        result.update(status="rejected", reason=str(error))
    publish_once(queue / "received" / (sha + ".json"), result)
    print("RECEIVED", sha, result["status"])
    return result


def verify_candidate(root, queue, sha, deployment, pairs=5, dry=False):
    """Trusted local deployment record supplied by operator, not by the inbox."""
    demand(re.fullmatch("[a-f0-9]{64}", sha) and pairs >= 5, "Invalid receipt or pair count")
    entry = read(queue / "received" / (sha + ".json"))
    demand(entry["status"] == "pending_replay" and entry["receipt_sha256"] == sha, "No valid receipt")
    demand(not (queue / "verdicts" / (sha + ".json")).exists(), "Already replayed")
    r = entry["receipt"]
    demand(re.fullmatch("[a-f0-9]{64}", r["task_id"]), "Bad task ID")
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
        services = [inspect_service(path, port, profiling=False) for path, port in zip(roots, ports)]
        demand(
            all(signature(s, profiling=False) == launch for s in services), "Unmatched engine settings"
        )
        clients = [Replay(path, port, (6000, 700)) for path, port in zip(roots, ports)]
        return replay_check(root, queue, sha, pairs, dry, task, clients, services=services)


def replay_check(root, queue, sha, pairs, dry, task, clients, *, services=None):
    demand(
        clients[0].identity and clients[0].identity == clients[1].identity,
        "Cache or engine limits differ",
    )
    workload0 = read(root / "waves" / (task["profile_wave"] + ".json"))["trace"]
    demand(digest(workload0) == task["trace_hash"], "Wrong original trace")
    originals = [c.run(Policy(), workload0, "operator-parity") for c in clients]
    demand(
        compatible(originals[1], originals[0]) and originals[0]["output_hash"] == task["output_hash"],
        "Original request parity failed",
    )
    ref = workload(9040, 16, 6, 8, 1100)
    checks = [clients[0].run(Policy(), ref, "operator-control") for _ in range(2)]
    demand(compatible(*checks), "Reference outputs differ")
    noise = abs(checks[0]["goodput"] - checks[1]["goodput"])
    results = []
    for j in range(pairs):
        trace = workload(9050 + j, 16, 6, 8, 1100)
        rows = {
            k: clients[k].run(Policy(), trace, "operator-replay")
            for k in ([0, 1] if j % 2 == 0 else [1, 0])
        }
        results.append([rows[0], rows[1]])
    passed, reason = gate(results, task["constraints"]["minimum_gain"], noise)
    speed = median(a["seconds"] / b["seconds"] for a, b in results)
    passed = (
        passed
        and speed > 1 + task["constraints"]["minimum_gain"]
        and sum(a["seconds"] > b["seconds"] for a, b in results) > pairs / 2
        and not dry
    )
    result = dict(
        task_id=task["task_id"],
        receipt_sha256=sha,
        passed=passed,
        dry_run=dry,
        original=originals,
        pairs=results,
        controls=checks,
        noise=noise,
        goodput_gate=reason,
        speedup=speed,
    )
    if services:
        result.update(services=services, graph_signature=task["constraints"]["graph_signature"])
    publish_once(queue / "verdicts" / (sha + ".json"), result)
    return result


def wait_one(queue):
    """Sleep inside Linux inotify until a complete response is available."""
    import ctypes
    import struct

    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.inotify_init1(os.O_CLOEXEC)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "inotify_init1")
    inbox = queue / "inbox"
    try:
        if libc.inotify_add_watch(fd, os.fsencode(inbox), 0x80 | 0x100 | 0x08) < 0:
            raise OSError(ctypes.get_errno(), "inotify_add_watch")

        def handle(name):
            path = inbox / name
            if (
                not re.fullmatch(r"[A-Za-z0-9_-]{1,120}\.json", name)
                or not path.is_file()
                or path.is_symlink()
                or path.stat().st_size >= 65536
            ):
                return None
            result = queue / "received" / (sha256(path.read_bytes()).hexdigest() + ".json")
            if not result.exists():
                return receive(queue, name)

        for path in sorted(inbox.glob("*.json")):
            if (response := handle(path.name)) is not None:
                return response
        while True:
            data = os.read(fd, 65536)
            pos = 0
            while pos < len(data):
                _, mask, _, n = struct.unpack_from("iIII", data, pos)
                name = os.fsdecode(data[pos + 16 : pos + 16 + n].rstrip(b"\x00"))
                pos += 16 + n
                if mask & 0x4000:
                    raise RuntimeError("inotify overflow; restart listener to reconcile")
                if mask & (0x80 | 0x08) and (response := handle(name)) is not None:
                    return response
    finally:
        os.close(fd)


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
                dict(passed=False, reason=str(error), receipt=a.receipt_sha),
            )
            raise
        print("PASS" if result["passed"] else "NOT_ACCEPTED")


if __name__ == "__main__":
    main()
