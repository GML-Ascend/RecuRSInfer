"""Audit first differing Qwen4 checkpoints against actual packed first-token logits."""

import re
from argparse import ArgumentParser
from math import isfinite
from pathlib import Path

from .operator_logits import compare
from .records import check, read
from .replay import save


def ordered_sites(sites, length):
    """Use forward order, not attribute registration or lexicographic order."""
    seen = {}
    for name, row in sites.items():
        m = re.search(r"(?:^|\.)layers\.(\d+)\.(ple|self_attn|linear_attn|mlp)$", name)
        check(m, "Unsupported layer checkpoint")
        layer, kind = int(m[1]), m[2]
        i = {"ple": 0, "self_attn": 1, "linear_attn": 1, "mlp": 2}[kind]
        key = (layer, i)
        check(key not in seen, "Duplicate layer checkpoint")
        expected = "self_attn" if layer % 4 == 3 else "linear_attn"
        check(i != 1 or kind == expected, "Wrong attention type")
        count, first, peak, last = row["rows"], row["first"], row["max_abs"], row["last"]
        check(
            type(count) is int
            and 0 <= count <= length
            and isfinite(peak)
            and 0 <= last <= peak
            and (
                (not count and first is None and peak == 0)
                or (count and type(first) is int and 0 <= first <= length - count and peak > 0)
            ),
            "Inconsistent checkpoint delta",
        )
        seen[key] = {
            "layer": layer,
            "site": kind,
            "first": first,
            "rows": count,
            "max_abs": peak,
            "last": last,
        }
    check(
        set(seen) == {(i, j) for i in range(40) for j in (1, 2)} | {(1, 0)},
        "Incomplete checkpoint set",
    )
    return [seen[k] for k in sorted(seen)]


def audit(reference, trial):
    result = compare(reference, trial)
    ranks = []
    for rank in range(2):
        ref = reference / f"rank{rank}"
        data = read(trial / f"rank{rank}" / "compare.json")
        check(
            data["hash"] == result["prompt_hash"]
            and data["positions"] is True
            and data["index"] == result["worker_row"]
            and data["start"] + result["tokens"] == result["last_flat_index"] + 1
            and Path(data["reference"]).resolve() == ref.resolve(),
            "Wrong reference or worker slice",
        )
        sites = ordered_sites(data["sites"], result["tokens"])
        ranks.append(
            {
                "rank": rank,
                "sites": len(sites),
                "first_changed": next((x for x in sites if x["rows"]), None),
                "first_last_changed": next((x for x in sites if x["last"]), None),
            }
        )
    return {"trial": trial.name, "logits": result, "ranks": ranks}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("trials", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check(not args.output.exists(), "Report exists")
    save(args.output, [audit(args.reference, t) for t in args.trials])
