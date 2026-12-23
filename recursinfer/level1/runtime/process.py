"""Own one engine process, including its startup event and shutdown."""

import subprocess
from contextlib import contextmanager
from threading import Event, Thread

from ...records import check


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
