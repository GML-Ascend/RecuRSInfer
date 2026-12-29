"""Experiment artifact helpers."""
from __future__ import annotations
import json, platform, subprocess, sys
from pathlib import Path
from typing import Any
def environment(path: str | Path, **extra: Any) -> dict[str, Any]:
    result = {"python": sys.version, "platform": platform.platform(), "processor": platform.processor(), "git_commit": _git_commit()}; result.update(extra)
    Path(path).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"); return result
def _git_commit() -> str | None:
    try: return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception: return None
def write_json(path: str | Path, value: Any) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
