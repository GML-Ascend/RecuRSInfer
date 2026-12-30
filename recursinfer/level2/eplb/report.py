"""Small report writers with no plotting dependency."""
from __future__ import annotations
import csv
from pathlib import Path
from typing import Iterable, Mapping
def write_summary_csv(path: str | Path, rows: Iterable[Mapping[str, object]]) -> None:
    rows = list(rows); path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
