"""Bind operator tasks to a verified decode-graph runtime, independent of the profiler."""

import json
from pathlib import Path

from .graph import record, validate
from .level1.graph.execution import MODE as MODE
from .records import check, index
from .replay import digest


def signature(evidence, *, profiling):
    """Match model, library versions and engine settings. Allow different ports/devices."""
    argv = evidence["argv"]
    option = "--num-gpu-blocks-override"
    blocks = int(argv[argv.index(option) + 1]) if option in argv else None
    args, model_hash, versions = validate(evidence, False, blocks)
    flag = "--profiler-config"
    check(not any(a.startswith(flag + "=") for a in args), "Unexpected profiler option")
    check(args.count(flag) == int(profiling), "Profiler must be enabled only for capture")
    if profiling:
        i = args.index(flag)
        cfg = json.loads(args[i + 1])
        check(
            cfg["profiler"] == "torch" and cfg["torch_profiler_record_shapes"] is True,
            "Operator capture requires shapes",
        )
        del args[i : i + 2]
    return digest(dict(launch=args, model=model_hash, versions=versions))


def inspect_service(root, port, *, profiling):
    # record() checks the live PID, owning run directory, scheduler, capture and replay logs.
    with (root / "engine.jsonl").open(encoding="utf8") as stream:
        first = json.loads(stream.readline())
    check(first["execution"] == MODE, "Operator service must use decode_graph")
    evidence = record(root, port, False, blocks=48)
    signature(evidence, profiling=profiling)
    if profiling:
        args = evidence["argv"]
        cfg = json.loads(args[args.index("--profiler-config") + 1])
        check(
            Path(cfg["torch_profiler_dir"]).resolve() == (root / "profile").resolve(),
            "Profiler writes to another run",
        )
    return evidence


def decode_windows(root, wave):
    """Time intervals for steps issuing one token per request on the sampled wave."""
    events = index(root)[wave]
    ticks = [e for e in events if e["event"] in ("step", "release", "evict")]
    windows = []
    for step, end in zip(ticks, ticks[1:]):
        check(step["time_ns"] <= end["time_ns"], "Inconsistent engine timeline")
        if step["event"] != "step" or step["tokens"] == 0:
            continue
        costs = step["per_request"]
        check(sum(costs) == step["tokens"], "Scheduled token count mismatch")
        if costs and all(n == 1 for n in costs):
            windows.append((step["time_ns"], end["time_ns"]))
    check(windows, "No decode intervals in this wave")
    return windows
