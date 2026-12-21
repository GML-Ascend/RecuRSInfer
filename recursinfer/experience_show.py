"""Inspect RecuRSInfer training records or replay decisions and generate an evaluation report."""

import json
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from .experience import WINDOW, sealed, suggest
from .feedback import TIMINGS
from .feedback import WINDOW as RESIDUALS
from .records import check, read
from .render import write_page

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
BENCHMARK = EXAMPLES / "benchmark.json"


def inspect_memory(path, runs=None):
    """Read a point-in-time snapshot without fitting a model or opening a service."""
    obj = read(path)
    check("bank" in obj and obj == sealed(obj["bank"]), "Missing or damaged experience bank")
    bank = obj["bank"]
    rows, ticks = bank["state"]["rows"], bank["state"]["ticks"]
    history = bank["records"]
    result = {
        "memory": str(path.resolve()),
        "digest": obj["digest"],
        "bank.count": bank["count"],
        "bank.records": {"retained": len(history), "capacity": WINDOW},
        "bank.state.rows": {"retained": len(rows), "capacity": RESIDUALS},
    }
    for kind in ("pure", "mixed"):
        samples = ticks[kind]
        result["bank.state.ticks." + kind] = dict(
            retained=len(samples), capacity=TIMINGS, median_ms=median(samples) if samples else None
        )
    if history:
        last = history[-1]
        result["last_trial"] = dict(
            seed=last["seed"], action=last["action"], score=last["outcome"]["score"]
        )
    if runs is not None:
        from .decode import load_policy
        from .experience import environment, recover
        from .graph import validate

        root = runs / "joint"
        base = load_policy(root, "decode_graph")
        signature = validate(read(root / "runtime.json"), False)
        recover(obj, environment(signature, base), base)
        check(read(root / "next.json") == obj, "This run produced a different snapshot")
        report = read(runs / "verified.json")
        locked = read(root / "locked.json")["train"]
        action = locked["action"] if locked else None
        check(
            report["locked"]["train"] == action and report["learned"] == bank["count"],
            "Run report does not match the saved decision",
        )
        result["matched_run"] = dict(
            path=str(runs.resolve()),
            initial=report["initial"],
            locked_action=action,
            passes=report["passes"],
        )
    return result


def reproduce(report, prior=None):
    """Replay only the causal training prefix at each step. Never use test metrics as labels."""
    train, count = [], 0
    if prior is not None:
        bank = prior["bank"]
        check(prior == sealed(bank), "Damaged prior experience")
        train, count = list(bank["records"]), bank["count"]
    check(count == report["initial"], "Matching prior required")
    check(len(train) == min(report["initial"], WINDOW), "Matching prior required")
    history = {"cold": [], "train": train}
    spec = report["split"]
    order = []
    for i, seed in enumerate(spec["train"]):
        lanes = ("cold", "train") if i % 2 else ("train", "cold")
        order.extend(f"{lane}-{seed}" for lane in lanes)
    check(order == [r["label"] for r in report["trials"]], "Unexpected training split")
    tried = {"cold": [], "train": []}
    for row in report["trials"]:
        group = row["label"].split("-")[0]
        pool = history[group]
        proposed = suggest(pool[-WINDOW:], row["context"], tried[group])
        check(
            proposed["samples"] == row["history"]
            and all(proposed[k] == row[k] for k in ("action", "predicted", "uncertainty")),
            row["label"],
        )
        tried[group].append(row["action"])
        pool.append(row)
    check(report["learned"] == report["initial"] + len(spec["train"]), "Unexpected training count")
    return history


def against_native(report, lane):
    """Recount token throughput and identity on the complete registered holdout."""
    batches, spec = report["batches"], report["split"]
    for key in ("native", lane):
        rows, result = batches[key], report["results"][key]
        check([r["seed"] for r in rows] == spec["test"] and rows, "Unexpected holdout")
        tokens = sum(round(r["tok_s"] * r["seconds"]) for r in rows)
        seconds = sum(r["seconds"] for r in rows)
        check(
            tokens == result["tokens"]
            and seconds == result["seconds"]
            and result["tok_s"] == tokens / seconds
            and result["correct"] == sum(r["correct"] for r in rows),
            "Inconsistent holdout totals",
        )
    pairs = list(zip(batches[lane], batches["native"]))
    check(all(x["trace_hash"] == y["trace_hash"] for x, y in pairs), "Different requests")
    r, n = report["results"][lane], report["results"]["native"]
    return dict(
        gain=r["tok_s"] / n["tok_s"] - 1,
        batches=len(pairs),
        same=sum(x["output_hash"] == y["output_hash"] for x, y in pairs),
        wins=sum(x["seconds"] < y["seconds"] for x, y in pairs),
    )


def show(report, prior=None):
    reproduce(report, prior)
    print("Replayed", len(report["trials"]), "training decisions")
    print("trial          prior    B   W    R  order slots budget KV%  predicted S  measured S")
    for r in report["trials"]:
        a = r["action"]
        pred = f"{r['predicted']['score']:.3f}" if r["predicted"] else "-"
        print(
            f"{r['label']:18} {r['history']:3} {a['pack']:3} {a['wait']:3} {a['reserve']:4}"
            f" {a['rank']:5} {a['seqs']:4} {a['budget']:6} {a['watermark']:4.0%}"
            f" {pred:10} {r['outcome']['score']:12.3f}"
        )
    print("Independent test:  tokens/s   goodput  correct  preemptions")
    for lane, r in report["results"].items():
        print(
            f"{lane:17} {r['tok_s']:8.2f} {r['goodput']:9.3f}"
            f" {r['correct']:4}/{r['requests']}    {r['preemptions']}"
        )
    for lane, comp in report["comparisons"].items():
        print(f"vs {lane}: {comp['token_gain']:+.2%} tokens/s, failed gates: {comp['failed']}")
    for lane in ("train", "incumbent"):
        if lane in report["results"]:
            v = against_native(report, lane)
            print(
                f"{lane} vs native: {v['gain']:+.2%}, faster {v['wins']}/{v['batches']}, "
                f"identical outputs {v['same']}/{v['batches']}"
            )
    print("Adoption baseline:", report["performance_baseline"], "failed:", report["adoption_failed"])
    print("Adoption checks passed:", report["passes"])


def main(argv=None):
    p = ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--summary", type=Path, default=BENCHMARK)
    source.add_argument(
        "--memory",
        type=Path,
        nargs="?",
        const=Path("runs/experience.json"),
        help="Print a read-only JSON summary of the saved learner",
    )
    p.add_argument(
        "--runs", type=Path, help="With --memory, check the originating run and show its locked action"
    )
    p.add_argument("--prior", type=Path, help="Sealed training snapshot saved before this run")
    p.add_argument("--output", type=Path)
    args = p.parse_args(argv)
    if args.memory is not None:
        if args.prior or args.output:
            p.error("--memory is read-only and cannot be combined with --prior or --output")
        try:
            status = inspect_memory(args.memory, args.runs)
        except (OSError, ValueError, KeyError, TypeError) as error:
            p.error(f"Cannot inspect {args.memory}: {error}")
        print(json.dumps(status, indent=2, ensure_ascii=False, allow_nan=False))
        return
    if args.runs:
        p.error("--runs requires --memory")
    output = args.output or Path("runs/recursinfer-report.html")
    from .experience_verify import reassess

    report = reassess(read(args.summary))
    prior = args.prior
    if prior is None and args.summary.resolve() == BENCHMARK:
        prior = EXAMPLES / "experience.json"
    show(report, read(prior) if prior else None)
    write_page("recursinfer-report.html", output, JOINT=report)
    print("Report", output)


if __name__ == "__main__":
    main()
