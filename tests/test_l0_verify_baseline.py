import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from recursinfer.operator_baseline import admissions, baseline, first_difference
from recursinfer.replay import digest, save


class BaselineTest(unittest.TestCase):
    def test_inference_requires_unambiguous_full_steps(self):
        rows = [{"prompt_tokens": n, "ids": [1, 2]} for n in (8, 9)]
        self.assertEqual(admissions(rows, [[8], [1, 9], [1]]), [1, 2])
        for steps in ([[8], [9, 1], [1]], [[8, 9]], [[8, 4], [1, 5], [1]], [[9, 8], [1, 1]]):
            self.assertIsNone(admissions(rows, steps))
        self.assertIsNone(first_difference([1], {(2,), (3,)}, 1))
        self.assertIsNone(first_difference([1], set(), 1))
        self.assertEqual(first_difference([1], {(1, 3)}, 1), {"token": 2, "step": None})

    def test_controlled_waves(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "waves").mkdir()
            events = []
            for name, gap, passed in [
                ("warmup-one", 0, True),
                ("together", 0, False),
                ("apart", 10, True),
                ("again", 10, True),
            ]:
                trace = [
                    {"id": i, "prompt": "private", "answer": "a", "max_tokens": 2, "at_ms": i * gap}
                    for i in range(2)
                ]
                rows = [
                    {
                        "id": i,
                        "prompt_tokens": 8 + i,
                        "correct": i == 0 or passed,
                        "text": "a" if i == 0 or passed else "b",
                        "ids": [3, 4 if i == 0 or passed else 5],
                    }
                    for i in range(2)
                ]
                wave = {
                    "wave": name,
                    "label": name,
                    "trace": trace,
                    "rows": rows,
                    "policy": {},
                    "trace_hash": digest(trace),
                    "output_hash": digest([r["ids"] for r in rows]),
                    "correct": 1 + passed,
                    "total": 2,
                    "seconds": 1,
                    "tok_s": 4,
                    "goodput": 1,
                    "ttft": 5,
                    "tpot": 3,
                    "peak_running": 2,
                    "peak_kv": 0.1,
                    "preemptions": 0,
                }
                save(root / "waves" / f"{name}.json", wave)
                events.extend(
                    {"wave": name, "event": "arrival", "prompt": 8 + i, "limit": 2}
                    for i in range(2)
                )
                for step in [[8], [1, 9], [1]] if gap else [[8, 9], [1, 1]]:
                    events.append(
                        {"wave": name, "event": "step", "tokens": sum(step), "per_request": step}
                    )
            (root / "engine.jsonl").write_text("".join(json.dumps(x) + "\n" for x in events))
            result = baseline(root)
            self.assertNotIn("private", json.dumps(result))
            self.assertEqual(len(result["warmups"]), 1)
            a, b = result["schedules"]
            self.assertEqual(a["requests_hash"], b["requests_hash"])
            self.assertEqual(
                b["waves"][0]["failures"][0]["first_difference"], {"token": 2, "step": 2}
            )
            self.assertEqual([r["stable_correct"] for r in result["exact_traces"]], [True, False])
