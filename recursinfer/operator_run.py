"""Run isolated operator sampling, an unprofiled service, or a non-deployable loopback test."""

import argparse
import signal
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path

from .level1.distributed.topology import check_devices
from .operator_graph import inspect_service
from .operator_monitor import CAPTURE_REASONS, replay_inputs
from .records import check, read
from .runtime import graph_env, service


@contextmanager
def ready(root, model, devices, port, profile):
    root.mkdir(parents=True, exist_ok=False)
    (root / "devices").write_text(devices + "\n")
    env = graph_env(root, model, devices, port, False, blocks=48, memory_fraction="0.78")
    env["PROFILE"] = "1" if profile else "0"
    args = ["--root", str(root), "--port", str(port)]
    with service(["bash", "serve.sh"], env, root / "server.log"):
        subprocess.run(
            [sys.executable, "-B", "-m", "recursinfer.probe", *args], env=env, check=True
        )
        inspect_service(root, port, profiling=profile)
        print("GRAPH_READY", root, "profiler", profile, flush=True)
        yield args, env


def run(
    action, root, model, devices, port, source, queue, peer_devices=None, wave=None, reason=None
):
    check(
        (wave is None and reason is None)
        or (action == "capture" and wave is not None and reason is not None),
        "Use --wave and --reason together for capture only",
    )
    options = replay_inputs(reason, read(wave)) if wave is not None else {}
    check(peer_devices is None or action == "check", "A peer is only used for a dry run")
    check_devices(devices, peer_devices)
    check(
        (model / "config.json").is_file() and 1024 <= port <= 65535 - bool(peer_devices),
        "Invalid model or port",
    )
    if action == "check":
        check(
            (source / "profile-run.json").is_file() and (queue / "outbox").is_dir(),
            "Provide the capture directory and corresponding queue",
        )
    profile = action == "capture"
    with ExitStack() as baseline, ExitStack() as peer:
        extra = []
        if peer_devices:
            peer_root = root.with_name(root.name + "-peer")
            with ThreadPoolExecutor(max_workers=2) as pool:
                a = pool.submit(baseline.enter_context, ready(root, model, devices, port, False))
                b = pool.submit(
                    peer.enter_context, ready(peer_root, model, peer_devices, port + 1, False)
                )
                args, env = a.result()
                b.result()
            extra = ["--peer-root", str(peer_root), "--peer-port", str(port + 1)]
        else:
            args, env = baseline.enter_context(ready(root, model, devices, port, profile))
        if profile:
            from .capture import capture

            capture(root, port, **options)
        elif action == "check":
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "recursinfer.check_exchange",
                    *args,
                    "--fixture",
                    str(root / "fixture"),
                    "--source",
                    str(source),
                    "--queue",
                    str(queue),
                    *extra,
                ],
                env=env,
                check=True,
            )
        else:
            # Stay available for a trusted local deployment. No status polling.
            from threading import Event

            stop = Event()
            for sig in (signal.SIGINT, signal.SIGTERM):
                signal.signal(sig, lambda *_: stop.set())
            stop.wait()
    if profile:
        folder = root / "profile"
        if not list(folder.rglob("kernel_details.csv")):
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import sys; from torch_npu.profiler import profiler; profiler.analyse(sys.argv[1])",
                    str(folder.resolve()),
                ],
                env=env,
                check=True,
            )
        check(len(list(folder.rglob("kernel_details.csv"))) == 2, "Missing profiler output")
        print("PROFILE_READY", root, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("capture", "check", "serve"))
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--port", type=int, default=18149)
    parser.add_argument("--devices", required=True)
    parser.add_argument(
        "--peer-devices", help="Optional second pair for an independent dry-run service"
    )
    parser.add_argument("--source", type=Path, default=Path("runs/profile"))
    parser.add_argument("--queue", type=Path, default=Path("operator-queue"))
    parser.add_argument("--wave", type=Path, help="Trusted local wave file for isolated capture")
    parser.add_argument("--reason", choices=CAPTURE_REASONS)
    run(**vars(parser.parse_args()))
