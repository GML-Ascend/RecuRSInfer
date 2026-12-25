"""Regression checks for the public examples, offline reports and shared launcher."""

import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from xml.etree import ElementTree

from recursinfer.decode import load_policy
from recursinfer.render import write_page
from recursinfer.runtime import graph_env

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


class DocumentationTests(unittest.TestCase):
    def test_relative_links(self):
        for page in [ROOT / "README.md", *(ROOT / "docs").rglob("*.md")]:
            text = page.read_text(encoding="utf8")
            for url in re.findall(r"\]\(([^)\s]+)\)", text):
                if url.startswith(("https://", "http://")):
                    continue
                with self.subTest(page=page.name, link=url):
                    path, _, anchor = url.partition("#")
                    target = (page.parent / path).resolve() if path else page
                    self.assertTrue(target.is_relative_to(ROOT) and target.exists())
                    if anchor and target.suffix == ".md":
                        headings = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf8"), re.M)
                        self.assertIn(
                            anchor,
                            [re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings],
                        )

    def test_readme_matches_current_benchmark(self):
        report = json.loads((EXAMPLES / "benchmark.json").read_text())
        page = (ROOT / "README.md").read_text(encoding="utf8")
        for name, r in report["results"].items():
            self.assertIn(f"{r['tok_s']:.2f}", page)
            if name != "native":
                self.assertIn(f"{r['tok_s'] / report['results']['native']['tok_s'] - 1:+.2%}", page)

    def test_readme_figures(self):
        text = (ROOT / "README.md").read_text(encoding="utf8")
        for name in ("recursinfer-architecture", "recursinfer-loop"):
            base = "docs/figures/" + name
            self.assertIn(f"]({base}.png)]({base}.svg)", text)
            svg = ElementTree.parse(ROOT / (base + ".svg"))
            ids = [node.attrib["id"] for node in svg.iter() if "id" in node.attrib]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertTrue(svg.findall(".//{*}text"))
            self.assertFalse(svg.findall(".//{*}image"))
            self.assertFalse(svg.findall(".//{*}script"))
            self.assertTrue((ROOT / (base + ".png")).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_bundled_calibration(self):
        model = load_policy(EXAMPLES, "decode_graph")
        self.assertEqual(model["n"], len(model["residuals"]))
        self.assertEqual(
            model["digest"], "8171a26c864aaf42c4a7c87baf3b88770e45efaba5cf7003b8529da0e7f6e6f6"
        )


class InfrastructureTests(unittest.TestCase):
    def test_graph_launch_parity(self):
        with patch.dict("os.environ", {"KV_BLOCKS": "48", "RSI_EXEC": "eager"}, clear=True):
            for blocks in (48, 96, None):
                native, custom = [
                    graph_env(ROOT, EXAMPLES, "0,1", 18211, flag, blocks=blocks, memory_fraction="0.78")
                    for flag in (True, False)
                ]
                self.assertEqual(native.pop("NATIVE"), "1")
                self.assertEqual(custom.pop("NATIVE"), "0")
                self.assertEqual(native, custom)
                self.assertEqual(custom["RSI_EXEC"], "decode_graph")
                self.assertEqual(custom["MEM_FRACTION"], "0.78")
                self.assertEqual(custom["KV_BLOCKS"], "" if blocks is None else str(blocks))

    def test_kv_blocks_env_drives_engine_checks(self):
        from recursinfer.graph import kv_blocks

        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(kv_blocks(), 48)
        with patch.dict("os.environ", {"KV_BLOCKS": "64"}, clear=True):
            self.assertEqual(kv_blocks(), 64)

    def test_report_data_cannot_end_script_or_replace_another_field(self):
        with TemporaryDirectory() as folder:
            dest = Path(folder) / "sub" / "page.html"
            write_page("recursinfer-report.html", dest, JOINT=["</script>", "__JOINT_DATA__"])
            text = dest.read_text(encoding="utf8")
            self.assertIn(r'["\u003c/script>","__JOINT_DATA__"]', text)

    def test_report_rejects_missing_fields_and_invalid_numbers(self):
        with TemporaryDirectory() as folder:
            dest = Path(folder) / "invalid.html"
            with self.assertRaises(ValueError):
                write_page("recursinfer-report.html", dest, BAD={})
            with self.assertRaises(ValueError):
                write_page("recursinfer-report.html", dest, JOINT=float("nan"))
            self.assertFalse(dest.exists())
