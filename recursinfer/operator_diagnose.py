"""Compare replay schedules and output stability without exporting request contents."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

from .records import check, index, read
from .replay import digest, save


def observations(root):
    events = index(root)
    for file in sorted((root / "waves").glob("*.json")):
        wave = read(file)
        rows = wave["rows"]
        check(
            file.stem == wave["wave"]
            and file.stem in events
            and digest(wave["trace"]) == wave["trace_hash"]
            and digest([r["ids"] for r in rows]) == wave["output_hash"],
            "Inconsistent replay evidence",
        )
        check(
            len(rows) == len(wave["trace"]) == wave["total"] > 0
            and all(type(r["correct"]) is bool for r in rows)
            and sum(r["correct"] for r in rows) == wave["correct"],
            "Incomplete quality evidence",
        )
        steps = []
        for e in events[file.stem]:
            if e["event"] == "step" and e["tokens"]:
                check(sum(e["per_request"]) == e["tokens"], "Invalid schedule")
                if any(n > 1 for n in e["per_request"]):
                    steps.append(e["per_request"])
        yield {
            "wave": file.stem,
            "label": wave["label"],
            "trace_hash": wave["trace_hash"],
            "policy_hash": digest(wave["policy"]),
            "output_hash": wave["output_hash"],
            "correct": wave["correct"],
            "total": len(rows),
            "failed_lengths": [r["prompt_tokens"] for r in rows if not r["correct"]],
            "multi_token_steps": steps,
        }


def diagnose(roots):
    groups = defaultdict(list)
    seen = set()
    for i, root in enumerate(roots):
        waves = list(observations(root))
        check(waves, "No completed waves")
        for row in waves:
            check(row["wave"] not in seen, "Duplicate wave")
            seen.add(row["wave"])
            key = row.pop("trace_hash"), row.pop("policy_hash")
            groups[key].append({"source": i, **row})
    return [
        {
            "trace_hash": trace,
            "policy_hash": policy,
            "distinct_outputs": len({r["output_hash"] for r in rows}),
            "waves": rows,
        }
        for (trace, policy), rows in groups.items()
    ]


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("roots", type=Path, nargs="+")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    check(not args.output.exists(), "Use a new report path")
    report = diagnose(args.roots)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, report)
