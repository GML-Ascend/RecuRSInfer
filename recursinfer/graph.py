"""Record and verify the native and RSI graph execution settings."""

import json
import re
from hashlib import sha256
from importlib import metadata
from pathlib import Path
from urllib.request import urlopen

from .records import check, read
from .replay import digest


def invocation(folder, port, native):
    pid = int((folder / "server.pid").read_text())
    proc = Path("/proc") / str(pid)
    args = (proc / "cmdline").read_bytes().decode().strip("\x00").split("\x00")
    args = args[args.index("serve") + 1 :]
    model = Path(args[0])
    args[0] = model.name
    env = dict(
        s.split("=", 1) for s in (proc / "environ").read_bytes().decode().split("\x00") if "=" in s
    )
    check(Path(env["RSI_RUN"]).resolve() == folder.resolve(), "Server belongs to another run")
    check(args[args.index("--port") + 1] == str(port), "Port mismatch")
    check(("--scheduler-cls" not in args) == native, "Scheduler mismatch")
    if not native:
        check(
            args[args.index("--scheduler-cls") + 1] == "recursinfer.scheduler.ReplayScheduler",
            "Wrong extension",
        )
    else:
        check(
            not (folder / "engine.jsonl").exists() and not (folder / "active.json").exists(),
            "Not a clean native run",
        )
    devices = env["ASCEND_RT_VISIBLE_DEVICES"]
    check(devices == (folder / "devices").read_text().strip(), "Devices mismatch")
    return dict(
        devices=devices,
        argv=args,
        model_config_sha256=sha256((model / "config.json").read_bytes()).hexdigest(),
    )


def common(args):
    args = list(args)
    for key in ("--port", "--scheduler-cls"):
        if key in args:
            i = args.index(key)
            del args[i : i + 2]
    return args


def counter(port):
    # Snapshot a cumulative counter at experiment boundaries, outside every timed wave.
    with urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as resp:
        lines = resp.read().decode().splitlines()
    values = [float(s.split()[1]) for s in lines if s.startswith("vllm:num_preemptions_total{")]
    return sum(values) if values else None


def engine(root, blocks=48):
    with (root / "engine.jsonl").open() as f:
        event = json.loads(f.readline())
    check(
        event["event"] == "ready" and event["blocks"] == blocks and event["limit"] == [16, 4096],
        "Engine limits",
    )
    return event["execution"]


def validate(obj, native, blocks=48):
    args = obj["argv"]
    check(
        ("--scheduler-cls" not in args) == native and "--enforce-eager" not in args,
        "Scheduler or backend",
    )
    if not native:
        # Archived launch arguments are immutable. Live services are checked in invocation().
        check(
            args[args.index("--scheduler-cls") + 1]
            in ("recursinfer.scheduler.ReplayScheduler", "rsiloop.scheduler.ReplayScheduler"),
            "Unknown scheduler",
        )
    cfg = json.loads(args[args.index("--compilation-config") + 1])
    check(
        cfg
        == dict(mode=0, cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[1, 2, 4, 8, 12, 16])
        and obj["active"]
        and obj["proof"]
        and "--no-async-scheduling" in args
        and "--no-enable-prefix-caching" in args,
        "Graph configuration",
    )
    override = "--num-gpu-blocks-override"
    check(
        args.count(override) == int(blocks is not None)
        and (
            blocks is None
            or (type(blocks) is int and blocks > 0 and args[args.index(override) + 1] == str(blocks))
        ),
        "KV override",
    )
    for flag, val in [
        ("--max-model-len", 12288),
        ("--max-num-seqs", 16),
        ("--max-num-batched-tokens", 4096),
        ("--tensor-parallel-size", 2),
    ]:
        check(args[args.index(flag) + 1] == str(val), flag)
    return common(args), obj["model_config_sha256"], obj["versions"]


def record(root, port, native, blocks=48):
    log = (root / "server.log").read_text(errors="replace")
    proof = re.findall(r"Graph capturing finished in [0-9.]+ secs, took [0-9.]+ GiB", log)
    check(proof and "ACL graph replay is active" in log, "Graph replay was not confirmed")
    check(native or engine(root, blocks) == "decode_graph", "Unexpected backend")
    versions = {k: metadata.version(k) for k in ("vllm", "vllm-ascend", "torch", "torch-npu")}
    obj = dict(**invocation(root, port, native), proof=proof, versions=versions, active=True)
    validate(obj, native, blocks)
    return obj


def check_trial(base, native, trials, blocks=48):
    cfg = read(base / "runtime.json")
    check(cfg["devices"] == (base / "devices").read_text().strip(), base.name)
    if native:
        check(
            not (base / "engine.jsonl").exists() and not (base / "active.json").exists(),
            "Instrumented native service",
        )
    else:
        check(engine(base, blocks) == "decode_graph", "Graph backend required")
    done = read(base / "done.json")
    check(
        done["test_digest"] == digest(trials) and done["start"] < done["end"], "Incomplete experiment"
    )
    return validate(cfg, native, blocks), done, cfg["devices"]
