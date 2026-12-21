"""Shared graph trial launch configuration and event-driven server lifetime."""

import os
import subprocess
from contextlib import contextmanager
from threading import Event, Thread

from .records import check


def graph_env(root, model, devices, port, native, *, blocks, memory_fraction=None):
    """Keep native and instrumented launches identical except for scheduler selection."""
    env = dict(
        os.environ,
        MODEL=str(model.resolve()),
        ASCEND_RT_VISIBLE_DEVICES=devices,
        RSI_EXEC="decode_graph",
        RSI_LEARN_TRACE="1",
        MAX_LEN="12288",
        TP="2",
        NATIVE="1" if native else "0",
        PROFILE="0",
        PORT=str(port),
        RSI_RUN=str(root.resolve()),
        KV_BLOCKS="" if blocks is None else str(blocks),
    )
    if memory_fraction is not None:
        env["MEM_FRACTION"] = str(memory_fraction)
    return env


@contextmanager
def service(command, env, log, timeout=900):
    """Block on startup output or EOF. Only manage the server launched here."""
    ready = Event()
    notice = Event()
    with log.open("xb", buffering=0) as dest:
        proc = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

        def forward():
            try:
                for line in proc.stdout:
                    dest.write(line)
                    if b"Application startup complete" in line:
                        ready.set()
                        notice.set()
            finally:
                notice.set()

        reader = Thread(target=forward, daemon=True)
        reader.start()
        try:
            check(notice.wait(timeout) and ready.is_set(), f"Server failed to start. See {log}")
            yield
        finally:
            proc.terminate()
            proc.wait()
            reader.join()
            proc.stdout.close()
