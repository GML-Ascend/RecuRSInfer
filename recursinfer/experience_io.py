"""Shared, pre-registered workload and graph replay protocol for joint learning."""

import os
import subprocess
import sys
from statistics import mean
from time import time_ns

from .graph import counter, kv_blocks, record
from .level1.distributed.topology import check_devices
from .records import check, read
from .replay import SLO, Policy, Replay, digest, save, variable
from .runtime import graph_env, service
from .warmup import run_warmup


# Per-class SLOs for the mixed workload (RSI_WORKLOAD=mixed).  Interactive requests
# are short and latency-sensitive; batch requests are long and tolerant.
MIX_SLO = dict(interactive=(3000, 120), batch=(9000, 500))


def mix_trace(seed):
    """Bursty long/short workload with per-request SLOs (RSI_WORKLOAD=mixed).

    24 requests per wave: a 12-request long (batch) burst at t=0 fills 12 of the 16
    engine slots, then at ``gap`` ms a second burst of 4 short, 4 long, 4 short
    arrives so the last slots go to the first short burst and the queue mixes short
    interactive and long batch requests.  The four cohorts (``seed % 4``) vary the
    inter-burst gap.  Every request carries its own (ttft_ms, tpot_ms) SLO.
    """
    short = variable(seed * 2 + 1, 64, [8, 10, 12, 14] * 2)
    long_ = variable(seed * 2 + 2, 128, [40, 44, 48, 52] * 4)
    for r in short:
        r["slo"] = list(MIX_SLO["interactive"])
    for r in long_:
        r["slo"] = list(MIX_SLO["batch"])
        r["prompt"] = r["prompt"].replace("Copy the text", " x" * 960 + "\nCopy the text")
    gap = (120, 400, 800, 1400)[seed % 4]
    rows = []
    for i, r in enumerate(long_[:12]):
        r["at_ms"] = i
        rows.append(r)
    for i, r in enumerate(short[:4] + long_[12:] + short[4:]):
        r["at_ms"] = gap + i
        rows.append(r)
    for i, r in enumerate(rows):
        r["id"] = i
    return rows


def trace(seed):
    """Only the harness sees the seed and expected answers."""
    if os.environ.get("RSI_WORKLOAD", "standard") == "mixed":
        return mix_trace(seed)
    rows = variable(seed, 128, [12, 16, 20, 24, 28, 32, 40, 48] * 2)
    for j, r in enumerate(rows):
        r["at_ms"] = j * (12, 84, 35, 120)[seed % 4]
        if (j + seed) % 3 == 0:
            r["prompt"] = r["prompt"].replace("Copy the text", " x" * 960 + "\nCopy the text")
    return rows


def plan(episode, rounds=8, incumbent=None, test_batches=12):
    check(
        0 <= episode < 100000 and type(rounds) is int and 4 <= rounds <= 32 and rounds % 4 == 0,
        "Use 4 to 32 training batches in complete groups of four",
    )
    # Entirely disjoint namespaces for training and independent evaluation.
    key = episode * 100
    check(
        type(test_batches) is int and 4 <= test_batches <= 32 and test_batches % 4 == 0,
        "Use 4 to 32 test batches in complete groups of four",
    )
    # The manifest is also the hashed input to the engine receipts.
    spec = dict(
        bootstrap=[],
        coalesce=True,
        train=list(range(1000040 + key, 1000040 + key + rounds)),
        test=list(range(20000000 + key, 20000000 + key + test_batches)),
    )
    if incumbent is not None:
        check(isinstance(incumbent, str) and len(incumbent) == 64, "Invalid reference digest")
        spec["incumbent"] = incumbent
    return spec


def measure(client, label, seed, policy):
    root = client.root
    out = root / "observations" / (label + ".json")
    check(not out.exists(), "Duplicate observation")
    requests = trace(seed)
    start = time_ns()
    result = client.run(policy, requests, label)
    rows = read(root / "waves" / (result["wave"] + ".json"))["rows"]
    result.update(seed=seed, start_ns=start, mean_ms=mean(r["end_ms"] - r["at_ms"] for r in rows))
    save(out, result)
    return result


def run_graph(out, model, devices, port, native):
    """Launch exactly one graph service. The two arms may run on separate idle pairs."""
    root = out / ("native" if native else "joint")
    manifest = read(out / "plan.json")
    check_devices(devices)
    check(1024 <= port < 65536 and (model / "config.json").is_file(), "Port or model")
    root.mkdir()
    (root / "devices").write_text(devices + "\n")
    env = graph_env(root, model, devices, port, native, blocks=kv_blocks(), memory_fraction="0.78")
    with service(["bash", "serve.sh"], env, root / "server.log"):
        args = [
            sys.executable,
            "-B",
            "-m",
            "recursinfer.probe",
            "--root",
            str(root),
            "--port",
            str(port),
        ]
        subprocess.run(args + (["--native"] if native else []), env=env, check=True)
        save(root / "runtime.json", record(root, port, native))
        client = Replay(root, port, SLO, native=native)
        run_warmup(root, client, 14999)
        before = counter(port)
        start = time_ns()
        if native:
            for seed in manifest["test"]:
                measure(client, f"native-{seed}", seed, Policy())
        else:
            from .experience_trial import learn

            learn(client, manifest)
        save(
            root / "done.json",
            dict(
                start=start,
                end=time_ns(),
                before=before,
                after=counter(port),
                test_digest=digest(manifest),
            ),
        )
