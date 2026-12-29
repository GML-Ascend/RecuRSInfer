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
