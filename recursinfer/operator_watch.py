"""Opt-in single-flight observer for completed waves from a trusted foreground service."""

import json
import os
import subprocess
import sys
from time import time_ns

from .level1.distributed.topology import check_devices
from .operator_control import bucket
from .operator_monitor import CapturePolicy
from .records import check, read


class _Unavailable(Exception):
    pass


class Observer:
    """Run in a serialized controller, outside the inference loop. Own at most one child."""

    def __init__(
        self,
        front,
        directory,
        *,
        devices,
        model,
        port,
        device,
        scope,
        available,
        policy=None,
        limit=4,
        repeats=1,
        export_cpus=None,
    ):
        check_devices(devices, (front / "devices").read_text().strip())
        check(callable(available) and 1024 <= port <= 65535, "Supply a reservation check and port")
        check(1 <= limit <= 12 and 1 <= repeats <= 16, "Invalid capture limits")
        self.front = front
        self.directory = directory
        directory.mkdir(mode=0o700, parents=True, exist_ok=False)
        self.devices = devices
        self.available = available
        self.policy = policy or CapturePolicy()
        self.child = None
        self.options = [
            "--devices",
            devices,
            "--model",
            str(model),
            "--port",
            str(port),
            "--device",
            device,
            "--scope",
            scope,
            "--limit",
            str(limit),
            "--repeats",
            str(repeats),
        ]
        if export_cpus:
            self.options += ["--export-cpus", export_cpus]

    def _log(self, event, **fields):
        with (self.directory / "observer.jsonl").open("a", encoding="utf8") as log:
            print(json.dumps(dict(event=event, time_ns=time_ns(), **fields)), file=log)

    def poll(self):
        if self.child is None:
            return None
        status = self.child.poll()
        if status is not None:
            self._log("exit", status=status, pid=self.child.pid)
            if status and self.reason == "new_load":
                self.policy.baselines.pop(self.key, None)
            self.child = None
        return status

    def cancel(self):
        """Called on an upstream budget violation or controller shutdown."""
        self.poll()
        if self.child is not None:
            self.child.terminate()
            self.child.wait(timeout=180)
            self.poll()

    def observe(self, path):
        """Return immediately after launch. Skip busy devices without queuing stale work."""
        self.poll()
        check(path.resolve().parent == (self.front / "waves").resolve(), "Unrelated wave")
        row = read(path)
        check(path.stem == row["wave"], "Wave name mismatch")
        key = bucket(row)

        def submit(reason, _):
            if self.child is not None:
                raise _Unavailable("busy")
            if self.available(self.devices) is not True:
                raise _Unavailable("unavailable")
            job = self.directory / path.stem
            job.mkdir(mode=0o700)
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "recursinfer.operator_isolated",
                *self.options,
                "--wave",
                str(path),
                "--reason",
                reason,
                "--root",
                str(job / "capture"),
                "--queue",
                str(job / "queue"),
            ]
            with (job / "background.log").open("xb") as log:
                self.child = subprocess.Popen(
                    cmd,
                    env=dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=self.devices),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            self.key, self.reason = key, reason
            self._log("launch", wave=row["wave"], reason=reason, pid=self.child.pid)

        try:
            result = self.policy.observe(key, row, submit)
        except _Unavailable as skip:
            result = str(skip)
        except OSError as error:
            self._log("failed", wave=row["wave"], error=str(error))
            raise
        self._log("decision", wave=row["wave"], result=result)
        return result
