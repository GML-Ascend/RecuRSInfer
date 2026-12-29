"""Durable JSONL records for decisions and observed outcomes."""
from __future__ import annotations
import json
import time
from pathlib import Path
from typing import Any

class ExperienceStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)
    def append(self, record: dict[str, Any]) -> None:
        value = dict(record); value.setdefault("timestamp_ns", time.time_ns())
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
    def read(self) -> list[dict[str, Any]]:
        if not self.path.exists(): return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines() if line.strip()]
    def best_for(self, workload_key: str) -> dict[str, Any] | None:
        values = [r for r in self.read() if r.get("workload_key") == workload_key and r.get("kept")]
        return max(values, key=lambda r: r.get("actual_net_gain_us", float("-inf")), default=None)
