"""Parallel-plan sweep: the same replay workload on every startup plan, measured and compared.

Each plan is launched through ``serve.sh`` with the stock vLLM scheduler
(``NATIVE=1``) so the only difference between runs is the parallel layout
(TP / DP / EP degrees and the communication domains they imply).
"""

import json
import os
import sys
from argparse import ArgumentParser
from pathlib import Path

from ...replay import SLO, Policy, Replay, digest, workload
from ...runtime import graph_env, service
from .plan import plan as make_plan, write

REPO = Path(__file__).resolve().parents[3]
SPEEDUP_FLOOR = 1.05


def traces(seed, waves=6, count=16):
    """Wave workloads shared by every plan; identical seeds across plans."""
    return [workload(seed + wave, count) for wave in range(waves)]


def aggregate(rows):
    """Join per-wave replay summaries into one plan-level summary."""
    seconds = sum(r["seconds"] for r in rows)
    tokens = sum(r["tok_s"] * r["seconds"] for r in rows)
    achieved = sum(r["achieved"] for r in rows)
    return dict(
        waves=len(rows),
        seconds=seconds,
        tok_s=tokens / seconds if seconds else 0.0,
        goodput=achieved / seconds if seconds else 0.0,
        correct=sum(r["correct"] for r in rows),
        total=sum(r["total"] for r in rows),
        ttft_ms=max(r["ttft"] for r in rows),
        tpot_ms=max(r["tpot"] for r in rows),
        output_hash=digest([r["output_hash"] for r in rows]),
    )


def verdict(plans):
    """Compare every plan with the first (baseline) plan on throughput and outputs."""
    baseline = plans[0]
    rows = []
    for item in plans:
        gain = item["tok_s"] / baseline["tok_s"] - 1.0 if baseline["tok_s"] else 0.0
        identical = item["output_hash"] == baseline["output_hash"]
        rows.append(
            dict(
                plan=item["plan"],
                gain=gain,
                identical=identical,
                passed=bool(item["plan"] != baseline["plan"] and gain + 1.0 >= SPEEDUP_FLOOR and identical),
            )
        )
    return dict(baseline=baseline["plan"], plans=rows, improved=any(r["passed"] for r in rows))


def markdown(report):
    lines = [
        "# L1-DIST 并行计划对比报告",
        "",
        "模型: `%s`  设备: `%s`  工作负载: %d 批 × 16 条请求（replay.workload，另含 %d 批预热不计入），SLO TTFT %d ms / TPOT %d ms"
        % (report["model"], report["devices"], report["waves"], report.get("warmup", 0), SLO[0], SLO[1]),
        "",
    ]
    if not report["plans"]:
        lines.append("没有成功运行的方案。")
    else:
        lines += [
            "| 计划 | tok/s | 相对基线 | goodput req/s | TTFT p95 ms | TPOT p95 ms | 正确 | 输出一致 |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        baseline = report["plans"][0]
        for item in report["plans"]:
            gain = (item["tok_s"] / baseline["tok_s"] - 1.0) * 100.0 if baseline["tok_s"] else 0.0
            lines.append(
                "| %s | %.2f | %+.2f%% | %.3f | %.1f | %.1f | %d/%d | %s |"
                % (
                    item["plan"],
                    item["tok_s"],
                    gain if item is not baseline else 0.0,
                    item["goodput"],
                    item["ttft_ms"],
                    item["tpot_ms"],
                    item["correct"],
                    item["total"],
                    "基线" if item is baseline else ("一致" if item["output_hash"] == baseline["output_hash"] else "不同"),
                )
            )
        lines += [
            "",
            "判定：最优方案相对基线 tok/s 提升 ≥ %.0f%% 且输出逐 token 一致才算通过。improved=%s"
            % ((SPEEDUP_FLOOR - 1.0) * 100.0, report["verdict"]["improved"]),
        ]
    for failure in report.get("failures", []):
        lines += ["", "启动失败: `%s` — %s" % (failure["plan"], failure["error"])]
    return "\n".join(lines) + "\n"


def run_plan(root, model, devices, spec, port, wave_traces, timeout=3600, warm_traces=()):
    """Start one plan with the stock scheduler and replay every wave against it."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    plan_obj = make_plan(spec, devices)
    write(root / "parallel_plan.json", plan_obj)
    os.environ["RSI_PLAN"] = spec
    env = graph_env(root, Path(model), devices, port, True, blocks=48, memory_fraction="0.78")
    with service(["bash", str(REPO / "serve.sh")], env, root / "server.log", timeout=timeout):
        replay = Replay(root, port, SLO, native=True)
        for index, trace in enumerate(warm_traces):
            replay.run(Policy(), trace, f"{spec}-warm{index}")
        rows = [replay.run(Policy(), trace, f"{spec}-w{index}") for index, trace in enumerate(wave_traces)]
    return plan_obj, rows


def sweep(out, model, devices="0,1", plans=("tp2",), port=18861, seed=20261223, waves=6, warmup=1,
          timeout=3600):
    out = Path(out)
    if out.exists():
        raise ValueError(f"Choose a fresh output directory: {out}")
    out.mkdir(parents=True)
    wave_traces = traces(seed, waves)
    warm_traces = traces(seed + 900, warmup) if warmup else []
    summary, failures = [], []
    for index, spec in enumerate(plans):
        sub = out / ("plan-" + spec)
        sub.mkdir(parents=True, exist_ok=True)
        try:
            plan_obj, rows = run_plan(
                sub, model, devices, spec, port + 2 * index, wave_traces, timeout, warm_traces
            )
        except Exception as error:  # noqa: BLE001 - a plan that cannot start must not hide the others
            failure = dict(plan=spec, error=str(error)[:500])
            (sub / "error.json").write_text(json.dumps(failure, indent=2, ensure_ascii=False) + "\n")
            failures.append(failure)
            continue
        stats = aggregate(rows)
        stats["plan"] = spec
        stats["degrees"] = dict(tp=plan_obj.tp, dp=plan_obj.dp, ep=plan_obj.ep)
        (sub / "waves.json").write_text(
            json.dumps(dict(plan=plan_obj.describe(), aggregate=stats, waves=rows), indent=2) + "\n"
        )
        summary.append(stats)
    report = dict(
        model=str(model),
        devices=devices,
        waves=waves,
        warmup=warmup,
        seed=seed,
        plans=summary,
        failures=failures,
        verdict=verdict(summary) if summary else dict(baseline=None, plans=[], improved=False),
    )
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    (out / "report.md").write_text(markdown(report))
    print(json.dumps(report["verdict"], indent=2))
    return report


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plans", default="tp2")
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--port", type=int, default=18861)
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--waves", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args(argv)
    report = sweep(
        args.out,
        args.model,
        devices=args.devices,
        plans=[s.strip() for s in args.plans.split(",") if s.strip()],
        port=args.port,
        seed=args.seed,
        waves=args.waves,
        warmup=args.warmup,
        timeout=args.timeout,
    )
    single = len(report["plans"]) == 1
    sys.exit(0 if (single or report["verdict"]["improved"]) else 2)


if __name__ == "__main__":
    main()