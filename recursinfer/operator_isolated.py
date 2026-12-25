"""Isolate one observed load, measure replay parity and publish its decode tasks."""

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time_ns

from .acceptance import compatible
from .capture import capture
from .exchange import publish
from .level1.distributed.topology import check_devices
from .operator_graph import inspect_service, signature
from .operator_monitor import CAPTURE_REASONS, replay_inputs
from .records import check, read
from .replay import SLO, Replay, save
from .runtime import graph_env, service


def confirm(client, source, options):
    """Check a specific observed trace. Never substitute a different workload."""
    results = []
    for name in ("warmup", "control-1", "control-2"):
        row = client.run(options["policy"], options["trace"], name)
        check(
            compatible(row, source) and row["preemptions"] == 0,
            f"Source parity failure during {name}",
        )
        results.append(row)
    return results


def export_profiles(folder, env, cpus=None):
    """Build the profiler databases in private local storage, one TP rank at a time."""
    folders = sorted(folder.glob("*_ascend_pt"))
    check(len(folders) == 2, "Expected two raw TP traces")
    if cpus:
        ids = {int(x) for x in cpus.split(",")}
        check(ids and ids <= os.sched_getaffinity(0), "Invalid export CPU list")
    cmd = (["taskset", "-c", cpus] if cpus else []) + [
        sys.executable,
        "-c",
        "import sys; from torch_npu.profiler import profiler; profiler.analyse(sys.argv[1])",
    ]
    for source in folders:
        dest = source / "ASCEND_PROFILER_OUTPUT" / "kernel_details.csv"
        if dest.is_file():
            continue
        with TemporaryDirectory(prefix="rsi-analysis-", dir="/tmp") as scratch:
            rank = Path(scratch) / source.name
            shutil.copytree(
                source,
                rank,
                ignore=shutil.ignore_patterns(
                    "ASCEND_PROFILER_OUTPUT", "mindstudio_profiler_*", "msprof_*.db*"
                ),
            )
            with subprocess.Popen([*cmd, scratch], env=env, start_new_session=True) as proc:
                try:
                    check(proc.wait(timeout=360) == 0, "Profile analysis failed")
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
            csv = rank / "ASCEND_PROFILER_OUTPUT" / dest.name
            check(csv.is_file() and csv.stat().st_size > 0, "Missing kernel details")
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(csv, dest)


def run(
    root,
    port,
    model,
    devices,
    wave,
    reason,
    queue,
    device,
    scope,
    limit,
    repeats=1,
    export_cpus=None,
):
    source = read(wave)
    options = replay_inputs(reason, source)
    front = wave.parent.parent
    check(not source["native"] and source["label"] != "operator-profile", "Invalid capture source")
    check_devices(devices, (front / "devices").read_text().strip())
    check(
        1024 <= port <= 65535 and 1 <= limit <= 12 and (model / "config.json").is_file(),
        "Invalid configuration",
    )
    check(not queue.exists() and not root.exists(), "Fresh capture and queue directories required")
    original = read(front / "runtime.json")
    check(str(port) != original["argv"][original["argv"].index("--port") + 1], "Port collision")
    launch = signature(original, profiling=False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
    root.mkdir(mode=0o700, parents=True)
    (root / "devices").write_text(devices + "\n")
    env = graph_env(root, model, devices, port, False, blocks=48, memory_fraction="0.78")
    env["PROFILE"] = "1"

    def mark(phase):
        with (root / "stages.jsonl").open("a") as stream:
            print(json.dumps({"phase": phase, "time_ns": time_ns()}), file=stream)

    mark("load")
    with service(["bash", "serve.sh"], env, root / "server.log"):
        mark("warmup")
        client = Replay(root, port, SLO)
        controls = confirm(client, source, options)
        save(root / "probe.json", controls)
        actual = inspect_service(root, port, profiling=True)
        check(signature(actual, profiling=True) == launch, "Different launch settings")
        mark("replay")
        for i in range(12):
            row = client.run(options["policy"], options["trace"], f"unprofiled-{i}")
            check(compatible(row, source), "Unprofiled output drift")
        capture(root, port, **options, stage=mark, repeats=repeats)
        mark("shutdown")
    mark("export")
    export_profiles(root / "profile", env, export_cpus)
    mark("publish")
    publish(root, queue, limit, model.name, device, scope)
    mark("complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "model", "queue", "wave"):
        parser.add_argument("--" + option, type=Path, required=True)
    for option in ("devices", "device", "scope"):
        parser.add_argument("--" + option, required=True)
    parser.add_argument("--reason", choices=CAPTURE_REASONS, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--repeats", type=int, choices=range(1, 17), default=1)
    parser.add_argument("--export-cpus", help="Optional comma-separated local CPU IDs")
    parser.add_argument("--limit", type=int, default=4)

    def cancel(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, cancel)
    run(**vars(parser.parse_args()))
