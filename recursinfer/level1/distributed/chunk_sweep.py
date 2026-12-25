"""Chunked-prefill budget sweep on one parallel plan (max_num_batched_tokens).

The same replay workload (identical seeds to ``bench.sweep``) is replayed under
several token budgets.  Each budget is passed to ``serve.sh`` through the
``MAX_NUM_BATCHED_TOKENS`` environment variable; everything else (model, devices,
plan, native scheduler) is unchanged.

Every wave is decomposed into pure decode steps and prefill stalls using the
per-token timestamps of each request, so the report shows *why* a budget helps:
smaller chunks cut the multi-hundred-millisecond stalls that inflate TPOT, at a
possible cost in prefill throughput (TTFT).
"""

import json
import os
import sys
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from ...replay import SLO, percentile
from . import bench
from .plan import plan as make_plan

GAP_MS = 100.0  # inter-token gaps at or above this are prefill-induced stalls


def decompose(rows, gap=GAP_MS):
    """Split inter-token gaps of every row into pure decode steps and prefill stalls."""
    pure, stalls = [], []
    for row in rows:
        times = row["times_ms"]
        for a, b in zip(times, times[1:]):
            span = b - a
            (stalls if span >= gap else pure).append(span)
    return dict(
        pure_steps=len(pure),
        pure_median=median(pure) if pure else None,
        pure_p95=percentile(pure, 0.95) if pure else None,
        stall_count=len(stalls),
        stall_median=median(stalls) if stalls else 0.0,
        stall_max=max(stalls) if stalls else 0.0,
        stall_mean=sum(stalls) / len(stalls) if stalls else 0.0,
        gap_total=sum(pure) + sum(stalls),
        stall_share=(sum(stalls) / (sum(pure) + sum(stalls))) if (pure or stalls) else None,
        ttft_p50=percentile([r["ttft"] for r in rows], 0.5),
        ttft_p95=percentile([r["ttft"] for r in rows], 0.95),
    )


def wave_rows(plan_dir):
    """Per-request rows of the scored waves (warm-up waves stay excluded)."""
    pooled = []
    for path in sorted((Path(plan_dir) / "waves").glob("*.json")):
        data = json.loads(path.read_text())
        if "-warm" in data.get("label", ""):
            continue
        pooled.extend(data["rows"])
    return pooled


def summarise(rows, pooled):
    """Plan-level aggregate plus pooled per-token gap decomposition over all scored waves."""
    stats = bench.aggregate(rows)
    stats["gaps"] = decompose(pooled)
    stats["ttft_ms"] = max(stats["ttft_ms"], stats["gaps"]["ttft_p95"])
    return stats


def sweep(out, model, devices="0,1", spec="dp2-ep2", budgets=(4096, 2048, 1024, 512),
          port=18861, seed=20261223, waves=6, warmup=1, timeout=3600):
    out = Path(out)
    if out.exists():
        raise ValueError(f"Choose a fresh output directory: {out}")
    out.mkdir(parents=True)
    plan_obj = make_plan(spec, devices)
    wave_traces = bench.traces(seed, waves)
    warm_traces = bench.traces(seed + 900, warmup) if warmup else []
    results, failures = [], []
    for index, budget in enumerate(budgets):
        sub = out / ("chunk-" + str(budget))
        sub.mkdir(parents=True, exist_ok=True)
        os.environ["MAX_NUM_BATCHED_TOKENS"] = str(budget)
        try:
            _, rows = bench.run_plan(
                sub, model, devices, spec, port + 2 * index, wave_traces, timeout, warm_traces
            )
        except Exception as error:  # noqa: BLE001 - one bad budget must not hide the others
            failure = dict(budget=budget, error=str(error)[:500])
            (sub / "error.json").write_text(json.dumps(failure, indent=2, ensure_ascii=False) + "\n")
            failures.append(failure)
            continue
        stats = summarise(rows, wave_rows(sub))
        stats["budget"] = budget
        (sub / "waves.json").write_text(
            json.dumps(dict(plan=plan_obj.describe(), budget=budget, aggregate=stats, waves=rows), indent=2) + "\n"
        )
        results.append(stats)
    report = dict(
        model=str(model), devices=devices, plan=plan_obj.describe(), waves=waves, warmup=warmup,
        seed=seed, gap_ms=GAP_MS, results=results, failures=failures,
    )
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    (out / "report.md").write_text(markdown(report))
    return report


def markdown(report):
    lines = [
        "# L1-DIST 分块预算（max_num_batched_tokens）扫描",
        "",
        "计划: `%s`  设备: `%s`  工作负载: %d 批 × 16 条请求（与 bench.sweep 同种子），SLO TTFT %d ms / TPOT %d ms"
        % (report["plan"], report["devices"], report["waves"], SLO[0], SLO[1]),
        "",
        "| chunk | tok/s | goodput req/s | TTFT p95 ms | TPOT p95 ms | 纯解码步中位 ms | 卡顿次数 | 卡顿均值 ms | 卡顿占比 | 正确 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report["results"]:
        g = item["gaps"]
        lines.append(
            "| %d | %.2f | %.3f | %.1f | %.1f | %.1f | %d | %.1f | %.1f%% | %d/%d |"
            % (
                item["budget"], item["tok_s"], item["goodput"], item["ttft_ms"], item["tpot_ms"],
                g["pure_median"] or 0.0, g["stall_count"], g["stall_mean"],
                100.0 * (g["stall_share"] or 0.0), item["correct"], item["total"],
            )
        )
    for failure in report["failures"]:
        lines += ["", "启动失败: chunk=%s — %s" % (failure["budget"], failure["error"])]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", default="dp2-ep2")
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--budgets", default="4096,2048,1024,512")
    parser.add_argument("--port", type=int, default=18861)
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--waves", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args(argv)
    report = sweep(
        args.out, args.model, devices=args.devices, spec=args.plan,
        budgets=[int(x) for x in args.budgets.split(",") if x.strip()], port=args.port,
        seed=args.seed, waves=args.waves, warmup=args.warmup, timeout=args.timeout,
    )
    print(markdown(report))
    sys.exit(0 if report["results"] else 2)


if __name__ == "__main__":
    main()