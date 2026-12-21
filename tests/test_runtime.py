import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from recursinfer.runtime import service


class RuntimeTests(unittest.TestCase):
    def test_service_events(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            cmd = [sys.executable, "-B", "-u", "-c"]
            with self.assertRaises(ValueError):
                with service(cmd + ["print('failed')"], os.environ, p / "error", 10):
                    self.fail("EOF was treated as startup")
            with service(
                cmd
                + ["import threading; print('Application startup complete'); threading.Event().wait()"],
                os.environ,
                p / "log",
                10,
            ):
                self.assertIn("startup complete", (p / "log").read_text())
