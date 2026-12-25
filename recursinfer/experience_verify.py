"""Audit every joint decision and reconstruct the experience bank without serving a model."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

from .decode import load_policy
from .experience import empty, engine_policy, environment, recover, sealed
from .experience_io import plan, trace
from .experience_trial import campaign, engine_layout, replay_decisions
from .graph import check_trial, kv_blocks
from .observations import verify_observation
from .records import check, index, read
from .replay import SLO, Policy, receipt
from .warmup import verify_warmup


def aggregate(rows):
    seconds = sum(r["seconds"] for r in rows)
    hits = sum(r["achieved"] for r in rows)
    tokens = sum(round(r["seconds"] * r["tok_s"]) for r in rows)
    return dict(
        requests=sum(r["total"] for r in rows),
        correct=sum(r["correct"] for r in rows),
        achieved=hits,
        tokens=tokens,
        seconds=seconds,
        tok_s=tokens / seconds,
        goodput=hits / seconds,
        ttft_ms=mean(r["ttft"] for r in rows),
        mean_ms=mean(r["mean_ms"] for r in rows),
        worst_tpot_ms=max(r["tpot"] for r in rows),
        preemptions=sum(r["preemptions"] for r in rows) if not rows[0]["native"] else None,
    )


def compare(candidate, control, eligible):
    return _comparison(candidate, control, aggregate(candidate), aggregate(control), eligible)


def _comparison(candidate, control, a, b, eligible):
    check(a["requests"] == b["requests"] > 0, "Different request counts")
    check([r["trace_hash"] for r in candidate] == [r["trace_hash"] for r in control], "Unpaired")
    wins = sum(x["seconds"] < y["seconds"] for x, y in zip(candidate, control))
    mismatch = sum(x["output_hash"] != y["output_hash"] for x, y in zip(candidate, control))
    gates = dict(
        eligible=eligible,
        correct=a["correct"] >= b["correct"],
        no_preemption=a["preemptions"] == 0,
        majority=wins > len(candidate) / 2,
        faster=a["tok_s"] > b["tok_s"],
        goodput=a["goodput"] > b["goodput"],
        latency=a["mean_ms"] <= b["mean_ms"]
        and a["ttft_ms"] <= b["ttft_ms"]
        and a["worst_tpot_ms"] <= SLO[1],
    )
    return dict(
        wins=wins,
        mismatch=mismatch,
        speedup=b["seconds"] / a["seconds"],
        token_gain=a["tok_s"] / b["tok_s"] - 1,
        failed=[k for k, v in gates.items() if not v],
        passes=all(gates.values()),
    )


def reassess(report):
    """Score the same measurements without changing their training history."""
    rows, results = report["batches"], report["results"]
    target = "incumbent" if "incumbent" in report["split"] else "native"
    check(target in rows and "native" in rows, "Missing acceptance baseline")
    comparisons = {}
    for k in rows:
        if k == "train":
            continue
        comp = _comparison(rows["train"], rows[k], results["train"], results[k],
                           report["locked"]["train"] is not None)
        comparisons[k] = comp
    failures = [x for x in comparisons[target]["failed"] if x != "correct"]
    if "correct" in comparisons["native"]["failed"]:
        failures.append("correct")
    return dict(report, comparisons=comparisons, performance_baseline=target,
                adoption_failed=failures, passes=not failures)


def verify(out):
    spec = read(out / "plan.json")
    ep = (spec["test"][0] - 20000000) // 100
    check(
        spec == plan(ep, len(spec["train"]), spec.get("incumbent"), len(spec["test"])),
        "Invalid holdout split",
    )
    n, j = out / "native", out / "joint"
    cfg, native_run, nd = check_trial(n, True, spec)
    other, joint_run, jd = check_trial(j, False, spec)
    check(cfg == other, "Different graph, model or runtime")
    probes = read(n / "probe.json") + read(j / "probe.json")
    check(
        len(probes) == 4
        and len({(r["trace_hash"], r["output_hash"]) for r in probes}) == 1
        and all(r["correct"] == r["total"] for r in probes),
        "Probe parity",
    )
    base = load_policy(j, "decode_graph")
    check(base == read(out / "decode.json"), "Calibration changed")
    env = environment(cfg, base)
    logs = index(j)
    verify_warmup(n, None, 14999)
    verify_warmup(j, logs, 14999)
    initial = recover(read(j / "initial.json"), env, base)
    prior = out / "prior.json"
    check(
        (read(prior) if prior.exists() else sealed(empty(env, base))) == sealed(initial),
        "Unverified initial experience",
    )
    rows = {arm: [] for arm in ("native", "frozen", "cold", "train")}
    incumbent = read(out / "incumbent.json") if "incumbent" in spec else None
    if incumbent:
        rows["incumbent"] = []
    previous = native_run["start"]
    for seed in spec["test"]:
        result, _ = verify_observation(
            n, f"native-{seed}", trace(seed), Policy(), True, metadata=dict(seed=seed)
        )
        check(previous < result["start_ns"] < native_run["end"], "Native timing")
        previous = result["start_ns"]
        rows["native"].append(result)
    native_preemption = (
        native_run["after"] - native_run["before"]
        if None not in (native_run["before"], native_run["after"])
        else None
    )
    previous = joint_run["start"]
    seen = set()
    total_preemptions = 0

    def checkpoint(name, expected):
        actual = read(j / (name + ".json"))
        check(actual == expected, "Replay mismatch: " + name)
        return actual

    def execute(label, seed, msg):
        nonlocal previous, total_preemptions
        pol = engine_policy(msg["action"]) if msg else Policy(planner="frozen")
        r, answers = verify_observation(j, label, trace(seed), pol, False, metadata=dict(seed=seed))
        tag = r["wave"]
        events = logs[tag]
        # DP ranks append to one engine.jsonl concurrently, so order by timestamp.
        times = [e["time_ns"] for e in events]
        check(
            tag not in seen
            and previous <= r["start_ns"] <= min(times)
            and max(times) <= joint_run["end"],
            "Overlapping or reused trial",
        )
        seen.add(tag)
        previous = max(times)
        check(all(r[k] == v for k, v in receipt(events, tag, pol).items()), tag)
        check(r["capacity"] == kv_blocks(), "Capacity changed")
        total_preemptions += r["preemptions"]
        state, stats, releases = replay_decisions(events, msg, base, r, engine_layout(j))
        check(releases == sorted((a["prompt_tokens"], len(a["ids"])) for a in answers), tag)
        if label.startswith("test-"):
            rows[label.split("-")[1]].append(r)
        return r, state, stats

    locked, reports = campaign(spec, initial, base, execute, checkpoint, incumbent)
    if None not in (joint_run["before"], joint_run["after"]):
        check(
            joint_run["after"] - joint_run["before"] == total_preemptions, "Preemption counters differ"
        )
    check(
        read(j / "next.json")["bank"]["count"] == initial["count"] + len(spec["train"]),
        "Holdout leakage",
    )
    results = {arm: aggregate(v) for arm, v in rows.items()}
    results["native"]["preemptions"] = native_preemption
    return reassess(dict(
        episode=ep,
        split=spec,
        initial=initial["count"],
        learned=read(j / "next.json")["bank"]["count"],
        devices=dict(native=nd, joint=jd),
        locked={k: v["action"] if v else None for k, v in locked.items()},
        trials=[
            dict(
                label=r["label"],
                action=r["proposal"]["action"],
                history=r["proposal"]["samples"],
                context=r["proposal"]["context"],
                predicted=r["proposal"]["predicted"],
                uncertainty=r["proposal"]["uncertainty"],
                outcome=r["outcome"],
                stats=r["stats"],
            )
            for r in reports
        ],
        batches={
            k: [
                {
                    key: r[key]
                    for key in (
                        "seed",
                        "seconds",
                        "correct",
                        "achieved",
                        "tok_s",
                        "ttft",
                        "tpot",
                        "mean_ms",
                        "output_hash",
                        "trace_hash",
                    )
                }
                for r in v
            ]
            for k, v in rows.items()
        },
        results=results,
    ))


def count_steps(out, report):
    """Count steps with a multi-token prompt chunk in each RSI test arm."""
    root = out / "joint"
    events = index(root)
    for lane in report["results"]:
        if lane == "native":
            continue
        all_steps = prefills = 0
        for seed in report["split"]["test"]:
            wave = read(root / "observations" / f"test-{lane}-{seed}.json")["wave"]
            steps = [e for e in events[wave] if e["event"] == "step"]
            all_steps += len(steps)
            prefills += sum(max(e["per_request"], default=0) > 1 for e in steps)
        yield lane, prefills, all_steps


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    args = p.parse_args()
    report = verify(args.runs)
    saved = read(args.runs / "verified.json")
    if "adoption_failed" not in saved:
        saved = reassess(saved)
    check(report == saved, "Report differs from original")
    for lane, prefills, total in count_steps(args.runs, report):
        print(f"{lane}: {prefills} steps with multi-token prefill out of {total}")
    print("Verified", report["learned"], "training pairs. Passed adoption:", report["passes"])
