"""Record and verify the native and RSI graph execution settings."""

import json
import os
from hashlib import sha256
from importlib import metadata
from pathlib import Path
from urllib.request import urlopen

from .level1.distributed.plan import from_argv as parallel_spec
from .level1.graph.execution import replay_proof, validate_execution
from .level1.kv.layout import validate_override
from .records import check, read
from .replay import digest


def token_budget():
    """The ``--max-num-batched-tokens`` the engine was launched with (serve.sh reads the same)."""
    return int(os.environ.get("MAX_NUM_BATCHED_TOKENS", "4096") or "4096")


def kv_blocks():
    """The KV block override the engine was launched with (serve.sh reads ``KV_BLOCKS``)."""
    return int(os.environ.get("KV_BLOCKS", "48") or "48")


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


def engine(root, blocks=None):
    blocks = kv_blocks() if blocks is None else blocks
    with (root / "engine.jsonl").open() as f:
        event = json.loads(f.readline())
    check(
        event["event"] == "ready"
        and event["blocks"] == blocks
        and event["limit"] == [16, token_budget()],
        "Engine limits",
    )
    return event["execution"]


def validate(obj, native, blocks=None):
    blocks = kv_blocks() if blocks is None else blocks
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
    validate_execution(args, obj)
    validate_override(args, blocks)
    parallel_spec(args)
    for flag, val in [
        ("--max-model-len", 12288),
        ("--max-num-seqs", 16),
        ("--max-num-batched-tokens", token_budget()),
    ]:
        check(args[args.index(flag) + 1] == str(val), flag)
    return common(args), obj["model_config_sha256"], obj["versions"]


def record(root, port, native, blocks=None):
    blocks = kv_blocks() if blocks is None else blocks
    log = (root / "server.log").read_text(errors="replace")
    proof = replay_proof(log)
    check(native or engine(root, blocks) == "decode_graph", "Unexpected backend")
    versions = {k: metadata.version(k) for k in ("vllm", "vllm-ascend", "torch", "torch-npu")}
    obj = dict(**invocation(root, port, native), proof=proof, versions=versions, active=True)
    validate(obj, native, blocks)
    return obj


def check_trial(base, native, trials, blocks=None):
    blocks = kv_blocks() if blocks is None else blocks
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
        done["test_digest"] == digest(trials) and done["start"] < done["end"],
        "Incomplete experiment",
    )
    return validate(cfg, native, blocks), done, cfg["devices"]
