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
from .pareto import classify_chunk_regimes
from .plan import plan as make_plan

GAP_MS = 100.0  # inter-token gaps at or above this are prefill-induced stalls

BUDGET_PRESETS: dict[str, tuple[int, ...]] = {
    "legacy": (4096, 2048, 1024, 512),
    "pareto": (8192, 4096, 2048, 1024),
    "aclgraph_safe": (16384, 12288, 8192, 4096),
    "extended": (16384, 12288, 8192, 4096, 2048, 1024, 512),
}

_HIST_EDGES = (30.0, 60.0, 100.0, 250.0, 500.0)


def resolve_budgets(budgets=None, preset: str | None = None) -> tuple[int, ...]:
    """Resolve explicit budget list or named preset (defaults to ``pareto`` when preset set)."""
    if preset is not None:
        if preset not in BUDGET_PRESETS:
            raise ValueError(f"Unknown preset {preset}; choose from {', '.join(BUDGET_PRESETS)}")
        return BUDGET_PRESETS[preset]
    if budgets is None:
        return BUDGET_PRESETS["pareto"]
    resolved = tuple(int(b) for b in budgets)
    if not resolved or any(b < 128 for b in resolved):
        raise ValueError("All chunk budgets must be integers >= 128")
    return resolved


def _gap_histogram(spans: list[float]) -> dict[str, int]:
    buckets = {
        "<30": 0,
        "30-60": 0,
        "60-100": 0,
        "100-250": 0,
        "250-500": 0,
        ">=500": 0,
    }
    for s in spans:
        if s < _HIST_EDGES[0]:
            buckets["<30"] += 1
        elif s < _HIST_EDGES[1]:
            buckets["30-60"] += 1
        elif s < _HIST_EDGES[2]:
            buckets["60-100"] += 1
        elif s < _HIST_EDGES[3]:
            buckets["100-250"] += 1
        elif s < _HIST_EDGES[4]:
            buckets["250-500"] += 1
        else:
            buckets[">=500"] += 1
    return buckets


def decompose(rows, gap=GAP_MS):
    """Split inter-token gaps of every row into pure decode steps and prefill stalls."""
    pure, stalls, all_spans = [], [], []
    stall_burst_max = 0
    for row in rows:
        times = row["times_ms"]
        burst = 0
        for a, b in zip(times, times[1:]):
            span = b - a
            all_spans.append(span)
            if span >= gap:
                stalls.append(span)
                burst += 1
                if burst > stall_burst_max:
                    stall_burst_max = burst
            else:
                pure.append(span)
                burst = 0
    ttfts = [r["ttft"] for r in rows]
    gap_total = sum(pure) + sum(stalls)
    return dict(
        pure_steps=len(pure),
        pure_median=median(pure) if pure else None,
        pure_p95=percentile(pure, 0.95) if pure else None,
        pure_p99=percentile(pure, 0.99) if pure else None,
        stall_count=len(stalls),
        stall_median=median(stalls) if stalls else 0.0,
        stall_p95=percentile(stalls, 0.95) if stalls else 0.0,
        stall_p99=percentile(stalls, 0.99) if stalls else 0.0,
        stall_max=max(stalls) if stalls else 0.0,
        stall_mean=sum(stalls) / len(stalls) if stalls else 0.0,
        stall_burst_max=stall_burst_max,
        gap_total=gap_total,
        stall_share=(sum(stalls) / gap_total) if (pure or stalls) else None,
        gap_histogram=_gap_histogram(all_spans),
        ttft_p50=percentile(ttfts, 0.5) if ttfts else None,
        ttft_p90=percentile(ttfts, 0.90) if ttfts else None,
        ttft_p95=percentile(ttfts, 0.95) if ttfts else None,
        ttft_p99=percentile(ttfts, 0.99) if ttfts else None,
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


def sweep(out, model, devices="0,1", spec="dp2-ep2", budgets=(8192, 4096, 2048, 1024),
          port=18861, seed=20261223, waves=6, warmup=1, timeout=3600, preset=None):
    out = Path(out)
    if out.exists():
        raise ValueError(f"Choose a fresh output directory: {out}")
    out.mkdir(parents=True)
    budgets = resolve_budgets(budgets, preset=preset)
    plan_obj = make_plan(spec, devices)
    wave_traces = bench.traces(seed, waves)
    warm_traces = bench.traces(seed + 900, warmup) if warmup else []
    results, failures = [], []
    prev_budget_env = os.environ.get("MAX_NUM_BATCHED_TOKENS")
    try:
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
    finally:
        if prev_budget_env is None:
            os.environ.pop("MAX_NUM_BATCHED_TOKENS", None)
        else:
            os.environ["MAX_NUM_BATCHED_TOKENS"] = prev_budget_env

    analysis = classify_chunk_regimes(results)
    report = dict(
        model=str(model), devices=devices, plan=plan_obj.describe(), waves=waves, warmup=warmup,
        seed=seed, gap_ms=GAP_MS, budgets=list(budgets), results=results, failures=failures,
        analysis=analysis,
    )
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    (out / "report.md").write_text(markdown(report))
    return report


def markdown(report):
    analysis = report.get("analysis") or (
        classify_chunk_regimes(report["results"]) if report.get("results") else None
    )
    regimes = (analysis or {}).get("regimes", {})
    lines = [
        "# L1-DIST 分块预算（max_num_batched_tokens）扫描",
        "",
        "计划: `%s`  设备: `%s`  工作负载: %d 批 × 16 条请求（与 bench.sweep 同种子），SLO TTFT %d ms / TPOT %d ms"
        % (report["plan"], report["devices"], report["waves"], SLO[0], SLO[1]),
        "",
        "| chunk | tok/s | goodput req/s | TTFT p95 ms | TPOT p95 ms | 纯解码步中位 ms | 卡顿次数 | 卡顿均值 ms | 卡顿占比 | 正确 | 区间分类 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for item in report["results"]:
        g = item["gaps"]
        regime = regimes.get(int(item["budget"]), regimes.get(str(item["budget"]), "-"))
        lines.append(
            "| %d | %.2f | %.3f | %.1f | %.1f | %.1f | %d | %.1f | %.1f%% | %d/%d | %s |"
            % (
                item["budget"], item["tok_s"], item["goodput"], item["ttft_ms"], item["tpot_ms"],
                g["pure_median"] or 0.0, g["stall_count"], g["stall_mean"],
                100.0 * (g["stall_share"] or 0.0), item["correct"], item["total"], regime,
            )
        )
    if analysis and analysis.get("recommended_budget") is not None:
        pareto_front = analysis["pareto"]["frontier"]
        degraded = analysis["degraded_budgets"]
        lines += [
            "",
            "Pareto 前沿: `%s` | 推荐拐点: **`%d`** | 吞吐最优: `%s` | TTFT 最优: `%s` | ACLGraph 退化区(<4096): `%s`"
            % (
                pareto_front,
                analysis["recommended_budget"],
                analysis["throughput_optimal"],
                analysis["ttft_optimal"],
                degraded,
            ),
        ]
    for failure in report["failures"]:
        lines += ["", "启动失败: chunk=%s — %s" % (failure["budget"], failure["error"])]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", default="dp2-ep2")
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--budgets", default="8192,4096,2048,1024")
    parser.add_argument("--preset", default=None, choices=sorted(BUDGET_PRESETS))
    parser.add_argument("--port", type=int, default=18861)
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--waves", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args(argv)
    budgets = None if args.preset else [int(x) for x in args.budgets.split(",") if x.strip()]
    report = sweep(
        args.out, args.model, devices=args.devices, spec=args.plan,
        budgets=budgets, preset=args.preset, port=args.port,
        seed=args.seed, waves=args.waves, warmup=args.warmup, timeout=args.timeout,
    )
    print(markdown(report))
    sys.exit(0 if report["results"] else 2)


if __name__ == "__main__":
    main()