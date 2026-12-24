"""Completed failed waves can be diagnosed but never promoted."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from recursinfer.operator_diagnose import diagnose
from recursinfer.replay import digest, save


class DiagnoseTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "waves").mkdir()
        self.trace = [{"prompt": "private request"}]
        events = []
        for name, token in [("a", 1), ("b", 2)]:
            save(
                self.root / "waves" / f"{name}.json",
                {
                    "wave": name,
                    "label": "reference",
                    "trace": self.trace,
                    "trace_hash": digest(self.trace),
                    "rows": [{"ids": [token], "prompt_tokens": 11, "correct": token == 1}],
                    "total": 1,
                    "correct": int(token == 1),
                    "output_hash": digest([[token]]),
                    "policy": {},
                },
            )
            for n in [11, 1]:
                events.append({"wave": name, "event": "step", "tokens": n, "per_request": [n]})
        (self.root / "engine.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))

    def test_report_omits_contents_and_keeps_failed_requests(self):
        (group,) = diagnose([self.root])
        self.assertEqual(group["distinct_outputs"], 2)
        self.assertEqual(group["waves"][1]["failed_lengths"], [11])
        self.assertEqual(group["waves"][0]["multi_token_steps"], [[11]])
        self.assertNotIn("private request", json.dumps(group))
        self.assertNotIn("ids", json.dumps(group))
        with self.assertRaisesRegex(ValueError, "Duplicate wave"):
            diagnose([self.root, self.root])

    def test_inconsistent_rows_or_schedule(self):
        path = self.root / "waves/a.json"
        wave = json.loads(path.read_text())
        for changes in [{"trace": []}, {"output_hash": "changed"}, {"correct": 0}]:
            save(path, dict(wave, **changes))
            with self.assertRaises(ValueError):
                diagnose([self.root])
        save(path, wave)
        engine = self.root / "engine.jsonl"
        engine.write_text(engine.read_text().replace("[11]", "[12]"))
        with self.assertRaisesRegex(ValueError, "Invalid schedule"):
            diagnose([self.root])
