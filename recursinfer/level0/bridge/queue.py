"""File-based operator exchange. Never import, install or run supplied code."""

import csv
import json
import math
import os
import re
from bisect import bisect_right
from collections import defaultdict
from decimal import Decimal
from hashlib import sha256
from statistics import median
from uuid import uuid4

from ...acceptance import compatible
from ...operator_graph import MODE, decode_windows, signature
from ...records import check as demand
from ...records import read
from ...replay import digest, save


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
        isinstance(r["artifact_sha256"], str)
        and re.fullmatch("[a-f0-9]{64}", r["artifact_sha256"]),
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
