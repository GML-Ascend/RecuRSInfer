"""Replay completed waves in order. Launch an isolated capture only with --execute."""

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from time import monotonic

from .operator_monitor import CapturePolicy, replay_inputs
from .records import check, read
from .replay import digest, save


def _ceiling(value):
    check(type(value) is int and value > 0, "Invalid token length")
    return 1 << (value - 1).bit_length()


def bucket(wave):
    """Use measured peak concurrency and power-of-two ceilings of actual token lengths."""
    check(isinstance(wave.get("wave"), str) and wave["wave"], "Missing wave identifier")
    options = replay_inputs("new_load", wave)
    rows = wave["rows"]
    peak = wave["peak_running"]
    check(type(peak) is int and 0 < peak <= wave["total"], "Invalid peak concurrency")
    check(
        not wave.get("native") and wave.get("label") != "operator-profile",
        "Expected an unprofiled scheduled wave",
    )
    return (
        peak,
        max(_ceiling(r["prompt_tokens"]) for r in rows),
        max(_ceiling(len(r["ids"])) for r in rows),
        digest(asdict(options["policy"])),
    )


def observe_files(
    files, root, *, interval=60, execute=False, devices=None, model=None, port=18149, **settings
):
    """Serialize bounded replay jobs in a separate controller, never in the inference loop."""
    check(isfinite(interval) and interval >= 0, "Invalid offline interval")
    check(not execute or (model and devices), "Execution needs a model and devices")
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    elapsed = 0
    monitor = CapturePolicy(clock=monotonic if execute else lambda: elapsed, **settings)
    decisions = []
    for index, path in enumerate(files):
        elapsed = index * interval
        try:
            wave = read(path)
            group = bucket(wave)
        except (OSError, KeyError, TypeError, ValueError) as error:
            failure = {"index": index, "decision": "invalid", "error": str(error)}
            save(root / "decisions.json", [*decisions, failure])
            raise
        item = {"index": index, "wave": wave["wave"], "bucket": group, "execute": execute}

        def submit(reason, row, *, item=item, index=index):
            item["reason"] = reason
            if execute:
                source = root / f"source-{index}.json"
                save(source, row)
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "recursinfer.operator_run",
                        "capture",
                        "--root",
                        str(root / f"capture-{index}"),
                        "--port",
                        str(port),
                        "--model",
                        str(model),
                        "--devices",
                        devices,
                        "--wave",
                        str(source),
                        "--reason",
                        reason,
                    ],
                    check=True,
                )

        try:
            item["decision"] = monitor.observe(group, wave, submit)
        except (OSError, subprocess.CalledProcessError) as error:
            item.update(decision="failed", error=str(error))
            save(root / "decisions.json", [*decisions, item])
            raise
        decisions.append(item)
        save(root / "decisions.json", decisions)
    return decisions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--devices")
    parser.add_argument("--port", type=int, default=18149)
    parser.add_argument("--interval", type=float, default=60)
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--consecutive", type=int, default=3)
    parser.add_argument("--cooldown", type=float, default=300)
    print(json.dumps(observe_files(**vars(parser.parse_args())), indent=2))
