"""Compare a replay with itself, isolating arrival timing and observed scheduling."""

from argparse import ArgumentParser
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path
from statistics import median

from .operator_diagnose import observations
from .records import check, index, read
from .replay import digest, save


def admissions(rows, steps):
    """Infer 1-based starts only for full, ordered prefills and uninterrupted decode."""
    starts = []
    live = 0
    ends = defaultdict(int)
    for step, sizes in enumerate(steps, 1):
        live -= ends[step]
        if sizes[:live] != [1] * live:
            return None
        for n in sizes[live:]:
            if n <= 1 or len(starts) >= len(rows):
                return None
            row = rows[len(starts)]
            if row["prompt_tokens"] != n:
                return None
            starts.append(step)
            live += 1
            ends[step + len(row["ids"])] += 1
    if len(starts) == len(rows) and live == ends[len(steps) + 1]:
        return starts
    return None


def first_difference(actual, references, start):
    if len(references) != 1:
        return None
    expected = next(iter(references))
    for pos, (a, b) in enumerate(zip_longest(actual, expected), 1):
        if a != b:
            return {"token": pos, "step": start + pos - 1 if start and a is not None else None}
    return None


def summarize(values):
    center = median(values)
    return {
        "median": center,
        "minimum": min(values),
        "maximum": max(values),
        "mad": median(abs(x - center) for x in values),
    }


def baseline(root):
    events = index(root)
    groups = defaultdict(list)
    references = defaultdict(set)
    trials = defaultdict(list)
    warmups = []
    for item in observations(root):
        wave = item["wave"]
        w = read(root / "waves" / f"{wave}.json")
        rows = w["rows"]
        requests = [{k: v for k, v in q.items() if k != "at_ms"} for q in w["trace"]]
        check(
            len({q["id"] for q in requests}) == len(rows)
            and all(
                r["id"] == q["id"]
                and r["correct"] == (r["text"] == q["answer"])
                and 0 < len(r["ids"]) <= q["max_tokens"]
                for q, r in zip(requests, rows)
            ),
            "Invalid request evidence",
        )
        if item["label"].startswith("warmup"):
            warmups.append(item)
            continue
        arrivals = [e for e in events[wave] if e["event"] == "arrival"]
        check(len(arrivals) == len(rows), "Missing arrivals")
        aligned = [(e["prompt"], e["limit"]) for e in arrivals] == [
            (r["prompt_tokens"], q["max_tokens"]) for r, q in zip(rows, requests)
        ]
        steps = [e["per_request"] for e in events[wave] if e["event"] == "step" and e["tokens"]]
        check(steps and all(type(n) is int and n > 0 for s in steps for n in s), "Invalid steps")
        starts = admissions(rows, steps) if aligned and not w["preemptions"] else None
        info = dict(
            **item,
            arrival_lengths_match=aligned,
            steps=steps,
            at_ms=[q["at_ms"] for q in w["trace"]],
            failures=[],
            **{
                key: w[key]
                for key in (
                    "seconds",
                    "tok_s",
                    "goodput",
                    "ttft",
                    "tpot",
                    "peak_running",
                    "peak_kv",
                    "preemptions",
                )
            },
        )
        policy = item["policy_hash"]
        for i, (q, r) in enumerate(zip(requests, rows)):
            ref = references[policy, digest(q)]
            if r["correct"]:
                ref.add(tuple(r["ids"]))
            else:
                info["failures"].append(
                    {
                        "id": q["id"],
                        "prompt_tokens": r["prompt_tokens"],
                        "_comparison": (r["ids"], ref, starts[i] if starts else None),
                    }
                )
        groups[policy, digest(requests), aligned, digest(steps)].append(info)
        trials[policy, item["trace_hash"]].append(info)
    check(groups, "No measurement waves")
    schedules = []
    for (policy, requests, aligned, _), waves in groups.items():
        for w in waves:
            for failure in w["failures"]:
                failure["first_difference"] = first_difference(*failure.pop("_comparison"))
        schedules.append(
            {
                "policy_hash": policy,
                "requests_hash": requests,
                "arrival_lengths_match": aligned,
                "repeats": len(waves),
                "all_correct": sum(not x["failures"] for x in waves),
                "distinct_outputs": len({x["output_hash"] for x in waves}),
                "waves": waves,
            }
        )
    repeats = []
    for (policy, trace), waves in trials.items():
        stable = (
            all(not x["failures"] for x in waves) and len({x["output_hash"] for x in waves}) == 1
        )
        repeats.append(
            {
                "policy_hash": policy,
                "trace_hash": trace,
                "labels": sorted({x["label"] for x in waves}),
                "repeats": len(waves),
                "all_correct": sum(not x["failures"] for x in waves),
                "stable_correct": stable and len(waves) > 1,
                "peak_running": max(x["peak_running"] for x in waves),
                "metrics": {
                    k: summarize([w[k] for w in waves])
                    for k in ("seconds", "tok_s", "goodput", "ttft", "tpot")
                },
            }
        )
    return {"warmups": warmups, "schedules": schedules, "exact_traces": repeats}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    output = args.root / "baseline.json"
    check(not output.exists(), "Report exists")
    save(output, baseline(args.root))
