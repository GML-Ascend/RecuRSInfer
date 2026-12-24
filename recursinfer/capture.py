"""Read-only operator profiling on an isolated loopback test service."""

import argparse
from dataclasses import asdict
from pathlib import Path
from urllib.request import Request, urlopen

from .acceptance import compatible
from .operator_graph import inspect_service
from .records import check
from .replay import SLO, Policy, Replay, digest, save, workload


def capture(root, port, seed=401, *, trace=None, policy=None, reason="manual", expected_hash=None):
    """Record one wave only after both runs match the requested workload."""
    import fcntl

    service = Replay(root, port, SLO)
    if trace is None:
        trace = workload(seed, 3, 8, 8, 420)
    if policy is None:
        policy = Policy()

    def rpc(action):
        req = Request(f"http://127.0.0.1:{port}/{action}_profile", data=b"", method="POST")
        with urlopen(req, timeout=480) as result:
            result.read()

    with (root / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / "profile-run.json").exists() or list(
            (root / "profile").rglob("kernel_details.csv")
        ):
            raise ValueError("Use a fresh profile directory")
        runtime = inspect_service(root, port, profiling=True)
        anchor = service.run(policy, trace, "operator-reference")
        check(
            anchor["correct"] == anchor["total"] == len(trace) > 0
            and anchor["trace_hash"] == digest(trace)
            and anchor["policy"] == asdict(policy)
            and (expected_hash is None or anchor["output_hash"] == expected_hash),
            "Unprofiled reference differs from source wave",
        )
        rpc("start")
        try:
            profile = service.run(policy, trace, "operator-profile")
        finally:
            rpc("stop")
        check(compatible(profile, anchor), "Profiled wave differs from reference")
        save(
            root / "profile-run.json",
            {"reference": anchor, "profile": profile, "runtime": runtime, "reason": reason},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/profile"))
    p.add_argument("--port", type=int, default=18149)
    args = p.parse_args()
    capture(args.root, args.port)
