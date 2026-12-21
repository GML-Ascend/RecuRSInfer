"""Shared readers for experiment artifacts and per-wave engine events."""

import json
from collections import defaultdict


def check(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def index(root):
    d = defaultdict(list)
    with (root / "engine.jsonl").open() as stream:
        for line in stream:
            item = json.loads(line)
            d[item["wave"]].append(item)
    return d


def observation(root, key):
    return read(root / "observations" / (key + ".json"))
