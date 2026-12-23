"""RSI performance automation: native baseline -> training -> lock -> verification -> report."""

import json
import os
import sys
from argparse import ArgumentParser
from pathlib import Path

from ...experience_run import run as experience_run
from .plan import plan as make_plan, write

REPO = Path(__file__).resolve().parents[3]
TOK_GAIN_FLOOR = 1.05
TPOT_CEILING = 700.0
ARMS = ("native", "frozen", "cold", "train")


def gates(verified):
    """Pre-registered KPI gates, relative to the native arm on the same devices."""
    native, arm = verified["results"]["native"], verified["results"]["train"]
    checks = dict(
        tok_gain=arm["tok_s"] >= native["tok_s"] * TOK_GAIN_FLOOR,
        goodput=arm["goodput"] > native["goodput"],
        mean_ms=arm["mean_ms"] <= native["mean_ms"],
        ttft_ms=arm["ttft_ms"] <= native["ttft_ms"],
        worst_tpot_ms=arm["worst_tpot_ms"] <= TPOT_CEILING,
        correct=arm["correct"] >= native["correct"],
        no_preemption=arm["preemptions"] == 0,
        adoption=bool(verified["passes"]),
    )
    return dict(checks=checks, passed=all(checks.values()))


def markdown(verified, verdict):
    lines = [
        "# L1-DIST RSI 性能对比报告",
        "",
        "plan: `%s`" % json.dumps(verified.get("plan", {}), ensure_ascii=False),
        "",
        "| 策略 | 吞吐 tok/s | 相对原生 | goodput req/s | TTFT ms | 最差 TPOT ms | 平均时延 ms | 正确 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    native_tok = verified["results"]["native"]["tok_s"]
    for arm in ARMS:
        if arm not in verified["results"]:
            continue
        r = verified["results"][arm]
        gain = (r["tok_s"] / native_tok - 1.0) * 100.0 if arm != "native" else 0.0
        lines.append(
            "| %s | %.2f | %+.2f%% | %.3f | %.1f | %.1f | %.1f | %d/%d |"
            % (
                arm,
                r["tok_s"],
                gain,
                r["goodput"],
                r["ttft_ms"],
                r["worst_tpot_ms"],
                r["mean_ms"],
                r["correct"],
                r["requests"],
            )
        )
    lines += ["", "KPI gates: " + ", ".join("%s=%s" % kv for kv in verdict["checks"].items())]
    return "\n".join(lines) + "\n"


def bench(out, model, devices="0,1", plans=("tp2",), episode=1, rounds=8, test_batches=12,
          port=18861, source=None):
    """Run the full RSI loop once per plan and summarise the outcome."""
    out = Path(out)
    for spec in plans:
        # The RSI loop verifies one ReplayScheduler decision stream (arrival tags 0..N-1);
        # with dp > 1 every DP rank keeps its own counter, so only dp=1 plans can be replayed.
        # Throughput of data-parallel plans is compared with bench.py instead.
        if make_plan(spec, devices).dp != 1:
            raise ValueError(
                "rsi_bench needs a single-scheduler plan (dp=1); %r has dp>1 -- use bench.py for it"
                % (spec,)
            )
    out.mkdir(parents=True, exist_ok=False)
    source = Path(source) if source else REPO / "examples"
    if not source.is_absolute():
        source = (REPO / source) if (REPO / source).exists() else source.resolve()
    summaries = []
    for index, spec in enumerate(plans):
        plan_obj = make_plan(spec, devices)
        sub = out / ("plan-" + spec)
        sub.mkdir()
        write(sub / "parallel_plan.json", plan_obj)
        os.environ["RSI_PLAN"] = spec
        runs = sub / "runs"
        verified = experience_run(
            out=runs,
            model=Path(model),
            devices=devices,
            port=port + 2 * index,
            episode=episode + index,
            rounds=rounds,
            memory=sub / "experience.json",
            source=source,
            incumbent=None,
            test_batches=test_batches,
        )
        verified["plan"] = plan_obj.describe()
        verdict = gates(verified)
        (sub / "report.json").write_text(json.dumps(verified, indent=2, ensure_ascii=False) + "\n")
        (sub / "report.md").write_text(markdown(verified, verdict))
        (sub / "verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
        native, arm = verified["results"]["native"], verified["results"]["train"]
        summaries.append(
            dict(
                plan=spec,
                passed=verdict["passed"],
                tok_s=arm["tok_s"],
                native_tok_s=native["tok_s"],
                tok_gain=arm["tok_s"] / native["tok_s"] - 1.0,
                goodput=arm["goodput"],
                ttft_ms=arm["ttft_ms"],
                worst_tpot_ms=arm["worst_tpot_ms"],
                mean_ms=arm["mean_ms"],
            )
        )
    ranked = sorted(summaries, key=lambda s: (not s["passed"], -s["tok_s"]))
    summary = dict(plans=summaries, locked_plan=ranked[0]["plan"] if ranked else None,
                   passed=any(s["passed"] for s in summaries))
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--test-batches", type=int, default=12)
    parser.add_argument("--plans", default="tp2")
    parser.add_argument("--port", type=int, default=18861)
    parser.add_argument("--source", type=Path, default=None)
    args = parser.parse_args(argv)
    summary = bench(
        args.out,
        args.model,
        devices=args.devices,
        plans=[s.strip() for s in args.plans.split(",") if s.strip()],
        episode=args.episode,
        rounds=args.rounds,
        test_batches=args.test_batches,
        port=args.port,
        source=args.source,
    )
    sys.exit(0 if summary["passed"] else 2)


if __name__ == "__main__":
    main()