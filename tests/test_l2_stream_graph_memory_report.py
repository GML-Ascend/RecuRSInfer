import tempfile
import unittest
from pathlib import Path

from tools.graph_memory_report import read_graph_memory, summarize


LINE = "0.29 GiB (311115776 bytes) for NPU graph memory."


class GraphMemoryReportTest(unittest.TestCase):
    def test_read(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "driver.log"
            path.write_text("noise\n" + LINE + "\n", encoding="utf8")
            self.assertEqual(read_graph_memory(path)[0]["bytes"], 311115776)

    def test_delta(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder) / "base.log"
            candidate = Path(folder) / "candidate.log"
            base.write_text(LINE + "\n", encoding="utf8")
            candidate.write_text("0.30 GiB (325402624 bytes) for NPU graph memory.\n", encoding="utf8")
            result = summarize(base, candidate)
            self.assertEqual(result["delta_bytes"], [14286848])

    def test_delta_matches_rank_when_log_order_differs(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder) / "base.log"
            candidate = Path(folder) / "candidate.log"
            base.write_text(
                "(Worker_TP1 pid=1) (100 bytes) for NPU graph memory.\n"
                "(Worker_TP0 pid=0) (200 bytes) for NPU graph memory.\n",
                encoding="utf8",
            )
            candidate.write_text(
                "(Worker_TP0 pid=0) (250 bytes) for NPU graph memory.\n"
                "(Worker_TP1 pid=1) (130 bytes) for NPU graph memory.\n",
                encoding="utf8",
            )
            result = summarize(base, candidate)
            self.assertEqual(result["delta_bytes"], [50, 30])
