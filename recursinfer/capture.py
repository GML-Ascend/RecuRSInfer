"""Read-only operator profiling on an isolated loopback test service."""

import argparse
import fcntl
from pathlib import Path
from urllib.request import Request, urlopen

from .operator_graph import inspect_service
from .replay import Policy, Replay, save, workload


def capture(root, port, seed=401):
    service = Replay(root, port, (6000, 700))
    trace = workload(seed, 3, 8, 8, 420)

    def rpc(action):
        req = Request(f"http://127.0.0.1:{port}/{action}_profile", data=b"", method="POST")
        with urlopen(req, timeout=480) as result:
            result.read()

    with (root / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / "profile-run.json").exists() or list((root / "profile").rglob("kernel_details.csv")):
            raise ValueError("Use a fresh profile directory")
        runtime = inspect_service(root, port, profiling=True)
        anchor = service.run(Policy(), trace, "operator-reference")
        rpc("start")
        try:
            profile = service.run(Policy(), trace, "operator-profile")
        finally:
            rpc("stop")
        if anchor["output_hash"] != profile["output_hash"] or profile["correct"] != len(trace):
            raise ValueError("Profiled outputs changed")
        save(root / "profile-run.json", dict(reference=anchor, profile=profile, runtime=runtime))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/profile"))
    p.add_argument("--port", type=int, default=18149)
    args = p.parse_args()
    capture(args.root, args.port)
