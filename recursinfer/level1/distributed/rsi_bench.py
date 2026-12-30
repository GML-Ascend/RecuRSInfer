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


def preflight_check(
    out,
    model,
    plans=("tp2",),
    devices="0,1",
    port=18861,
    episode=1,
    rounds=8,
    test_batches=12,
):
    """Validate output path, model path, parallel plans, ports, and schedule params before NPU runs."""
    errors = []
    out_p = Path(out)
    if out_p.exists():
        errors.append(f"Output directory already exists: {out_p}")
    model_p = Path(model)
    if not model_p.exists():
        errors.append(f"Model path does not exist: {model_p}")
    if not plans:
        errors.append("Supply at least one plan")
    for spec in plans:
        try:
            make_plan(spec, devices)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Invalid plan {spec} on devices={devices}: {exc}")
    if not (1024 <= int(port) <= 65000):
        errors.append(f"Port {port} outside [1024, 65000]")
    if int(episode) < 0:
        errors.append(f"Episode must be >= 0, got {episode}")
    if int(rounds) < 1:
        errors.append(f"Rounds must be >= 1, got {rounds}")
    tb = int(test_batches)
    if not (4 <= tb <= 32 and tb % 4 == 0):
        errors.append(f"test_batches must be in [4, 32] and a multiple of 4, got {tb}")
    return dict(
        ok=len(errors) == 0,
        errors=errors,
        plans=list(plans),
        devices=devices,
        port=int(port),
        rounds=int(rounds),
        test_batches=tb,
    )


def verify_report_algebra(report, verdict=None, rel_tol=1e-3):
    """Self-consistency algebra check for an rsi_bench report and its 8-gate verdict."""
    recomputed = gates(report)
    checks = dict(
        verdict_matches=True if verdict is None else (verdict == recomputed),
        adoption_flag_consistent=bool(recomputed["checks"]["adoption"]) == bool(report.get("passes")),
    )
    # Check stored comparisons.native.speedup vs train.tok_s / native.tok_s.
    res = report.get("results") or {}
    nat = res.get("native") or {}
    trn = res.get("train") or {}
    comp = (report.get("comparisons") or {}).get("native") or {}
    if nat.get("tok_s") and trn.get("tok_s") and comp.get("speedup") is not None:
        ratio = float(trn["tok_s"]) / float(nat["tok_s"])
        checks["speedup_ratio_consistent"] = abs(ratio - float(comp["speedup"])) <= max(rel_tol, 1e-4)
    # Check per-batch aggregation conservation if full batches are present.
    batches = report.get("batches") or {}
    for arm in ("native", "train"):
        rows = batches.get(arm)
        arm_res = res.get(arm)
        if isinstance(rows, list) and rows and arm_res and arm_res.get("tok_s"):
            tot_sec = sum(float(r["seconds"]) for r in rows if r.get("seconds") is not None)
            tot_tok = sum(float(r["tok_s"]) * float(r["seconds"]) for r in rows if r.get("seconds") is not None)
            if tot_sec > 0:
                re_tok_s = tot_tok / tot_sec
                checks[f"batch_conservation_{arm}"] = (
                    abs(re_tok_s - float(arm_res["tok_s"])) / max(1e-9, float(arm_res["tok_s"])) <= rel_tol
                )
    # Check zero train/test seed overlap when both seed lists are present.
    train_seeds = set(report.get("train_seeds") or [])
    test_seeds = set(report.get("test_seeds") or [])
    if train_seeds and test_seeds:
        checks["zero_seed_leakage"] = len(train_seeds & test_seeds) == 0
    return dict(ok=all(checks.values()), checks=checks, recomputed_verdict=recomputed)


def bench(out, model, devices="0,1", plans=("tp2",), episode=1, rounds=8, test_batches=12,
          port=18861, source=None):
    """Run the full RSI loop once per plan and summarise the outcome."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    source = Path(source) if source else REPO / "examples"
    if not source.is_absolute():
        source = (REPO / source) if (REPO / source).exists() else source.resolve()
    summaries = []
    prev_plan = os.environ.get("RSI_PLAN")
    try:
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
    finally:
        if prev_plan is None:
            os.environ.pop("RSI_PLAN", None)
        else:
            os.environ["RSI_PLAN"] = prev_plan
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
    parser.add_argument("--preflight", action="store_true", help="Run preflight validation only and exit")
    args = parser.parse_args(argv)
    plan_list = [s.strip() for s in args.plans.split(",") if s.strip()]
    if args.preflight:
        res = preflight_check(
            args.out,
            args.model,
            plans=plan_list,
            devices=args.devices,
            port=args.port,
            episode=args.episode,
            rounds=args.rounds,
            test_batches=args.test_batches,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        sys.exit(0 if res["ok"] else 2)
    summary = bench(
        args.out,
        args.model,
        devices=args.devices,
        plans=plan_list,
        episode=args.episode,
        rounds=args.rounds,
        test_batches=args.test_batches,
        port=args.port,
        source=args.source,
    )
    sys.exit(0 if summary["passed"] else 2)


if __name__ == "__main__":
    main()