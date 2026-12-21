"""Exercise the real replay, observation writer and audit with a local stream stub."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from recursinfer.records import read
from recursinfer.replay import SLO, Replay, save
from recursinfer.warmup import run_warmup, verify_warmup


def stream(url, task, start):
    return dict(
        id=task["id"],
        at_ms=task["at_ms"],
        text=task["answer"],
        correct=True,
        ids=[7, 8],
        times_ms=[10, 12],
        ttft=10,
        tpot=2,
        lag_ms=1,
        end_ms=task["at_ms"] + 12,
        prompt_tokens=64,
    )


class TestWarmup(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.client = Replay(self.root, 1, SLO, native=True)
        with patch("recursinfer.replay.stream", stream):
            result = run_warmup(self.root, self.client, 14999)
        self.wave = self.root / "waves" / (result["wave"] + ".json")

    def test_round_trip_and_overwrite_guard(self):
        verify_warmup(self.root, None, 14999)
        with self.assertRaises(ValueError):
            run_warmup(self.root, self.client, 14999)
        with self.assertRaises(ValueError):
            verify_warmup(self.root, None, 13999)

    def test_invalid_rows(self):
        for change in (
            dict(lag_ms=11),
            dict(times_ms=[10, 9]),
            dict(text="changed"),
            dict(tpot=1),
            dict(ids=[7, 9]),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                data = read(self.wave)
                data["rows"][0] = dict(stream(None, data["trace"][0], None), **change)
                save(self.wave, data)
                verify_warmup(self.root, None, 14999)
