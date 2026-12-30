"""Parallel-plan sweep: the same replay workload on every startup plan, measured and compared.

Each plan is launched through ``serve.sh`` with the stock vLLM scheduler
(``NATIVE=1``) so the only difference between runs is the parallel layout
(TP / DP / EP degrees and the communication domains they imply).
"""

import json
import math
import os
import statistics as st
import sys
from argparse import ArgumentParser
from pathlib import Path

from ...replay import SLO, Policy, Replay, digest, workload
from ...runtime import graph_env, service
from . import accuracy
from .comm_model import ASCEND_910C_QWEN4_CALIBRATED, CommParams, calibrate_comm_params
from .hardware import get_hardware, get_model
from .pareto import dominance_report
from .plan import plan as make_plan, write
from .topology import ascend_a3_topology, parse_devices

REPO = Path(__file__).resolve().parents[3]
SPEEDUP_FLOOR = 1.05


def traces(seed, waves=6, count=16):
    """Wave workloads shared by every plan; identical seeds across plans."""
    return [workload(seed + wave, count) for wave in range(waves)]


def wave_stability(rows):
    """Per-wave throughput stability: mean, sd, CV, min/max spread, and linear drift slope."""
    vals = [float(r["tok_s"]) for r in rows]
    n = len(vals)
    if n == 0:
        return dict(waves=0, mean_tok_s=0.0, sd_tok_s=None, cv=None, spread_pct=0.0, drift_slope=0.0)
    mean_v = st.mean(vals)
    sd_v = st.stdev(vals) if n >= 2 else None
    cv = (sd_v / mean_v) if (sd_v is not None and mean_v > 0) else None
    spread = ((max(vals) - min(vals)) / mean_v) if mean_v > 0 else 0.0
    if n >= 2:
        xs = list(range(n))
        mx = (n - 1) / 2.0
        denom = sum((x - mx) ** 2 for x in xs)
        slope = sum((x - mx) * (y - mean_v) for x, y in zip(xs, vals)) / denom if denom else 0.0
    else:
        slope = 0.0
    return dict(
        waves=n,
        mean_tok_s=round(mean_v, 4),
        sd_tok_s=round(sd_v, 4) if sd_v is not None else None,
        cv=round(cv, 4) if cv is not None else None,
        spread_pct=round(spread * 100.0, 3),
        drift_slope=round(slope, 4),
    )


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
        stability=wave_stability(rows),
    )


def calibrate_sweep(
    report,
    model_name="Qwen4-35B-A3B",
    hardware_name="ascend-910c-a3",
    chunk_budget=None,
    base_params=None,
):
    """Calibrate the HCCL/roofline comm model against measured plan rows in a bench report."""
    plans = report.get("plans") or []
    if not plans:
        return None
    dev_ids = parse_devices(report.get("devices", "0,1"))
    topo = ascend_a3_topology(num_dies=len(dev_ids), devices=dev_ids)
    model_spec = get_model(model_name)
    hw_spec = get_hardware(hardware_name)
    eff_budget = int(
        chunk_budget
        if chunk_budget is not None
        else report.get("chunk_budget", int(os.environ.get("MAX_NUM_BATCHED_TOKENS", "4096") or 4096))
    )
    eff_base = (
        base_params
        if base_params is not None
        else (
            ASCEND_910C_QWEN4_CALIBRATED
            if (model_spec.name == "Qwen4-35B-A3B" and hw_spec.name == "ascend-910c-a3")
            else CommParams()
        )
    )
    obs = []
    for item in plans:
        deg = item.get("degrees") or {}
        if not deg:
            p = make_plan(item["plan"], dev_ids)
            tp, dp, ep, groups = p.tp, p.dp, p.ep, p.devices
        else:
            tp, dp, ep = int(deg["tp"]), int(deg["dp"]), int(deg["ep"])
            groups = tuple(tuple(dev_ids[i : i + tp]) for i in range(0, len(dev_ids), tp))
        obs.append(
            dict(
                plan=item["plan"],
                tp=tp,
                dp=dp,
                ep=ep,
                les_slots=int(deg.get("les_slots", 0)),
                chunk_budget=eff_budget,
                devices=groups,
                measured_tok_s=float(item["tok_s"]),
            )
        )
    cal = calibrate_comm_params(obs, model_spec, hw_spec, topo, base_params=eff_base)
    return dict(
        model=model_spec.name,
        hardware=hw_spec.name,
        chunk_budget=eff_budget,
        throughput_scale=cal["throughput_scale"],
        mape=cal["mape"],
        max_abs_rel_error=cal["max_abs_rel_error"],
        spearman_rank=cal["spearman_rank"],
        rows=cal["rows"],
    )


def verdict(plans):
    """Compare every plan with the first (baseline) plan on throughput and outputs.

    A candidate is accepted when its output hashes are identical to the baseline, or
    when ``accuracy.paired`` marks its per-request accuracy as non-inferior.
    """
    baseline = plans[0]
    rows = []
    for item in plans:
        gain = item["tok_s"] / baseline["tok_s"] - 1.0 if baseline["tok_s"] else 0.0
        identical = item["output_hash"] == baseline["output_hash"]
        parity = item.get("parity") or {}
        accepted = bool(identical or parity.get("non_inferior"))
        rows.append(
            dict(
                plan=item["plan"],
                gain=gain,
                identical=identical,
                parity=accepted,
                passed=bool(item["plan"] != baseline["plan"] and gain + 1.0 >= SPEEDUP_FLOOR and accepted),
            )
        )
    return dict(baseline=baseline["plan"], plans=rows, improved=any(r["passed"] for r in rows))


def _consistency(item, baseline):
    """Human-readable output-consistency cell for the markdown table."""
    if item is baseline:
        return "基线"
    if item["output_hash"] == baseline["output_hash"]:
        return "一致"
    parity = item.get("parity") or {}
    if not parity.get("requests"):
        return "不同"
    return "不同·%s(同答 %d/%d, Δacc %+.2fpp, p=%.2f)" % (
        "非劣" if parity.get("non_inferior") else "劣化",
        parity["exact_requests"],
        parity["requests"],
        parity["delta_pp"],
        parity["mcnemar_p"],
    )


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
                    _consistency(item, baseline),
                )
            )
        lines += [
            "",
            "判定：相对基线 tok/s 提升 ≥ %.0f%%，且输出逐 token 一致，或配对精度非劣"
            "（Δacc ≥ −%.0fpp 且 McNemar p ≥ %.2f）才算通过。improved=%s"
            % ((SPEEDUP_FLOOR - 1.0) * 100.0, accuracy.ACC_MARGIN * 100.0, accuracy.ALPHA, report["verdict"]["improved"]),
        ]
        stab_parts = [
            "%s CV=%.2f%%" % (item["plan"], 100.0 * item["stability"]["cv"])
            for item in report["plans"]
            if (item.get("stability") or {}).get("cv") is not None
        ]
        if stab_parts:
            lines.append("波次稳定度: " + " | ".join(stab_parts))
        pareto_info = report.get("pareto")
        if isinstance(pareto_info, dict) and pareto_info.get("frontier"):
            lines.append(
                "Pareto 前沿: `%s` | 推荐拐点: `%s` | 2D 超体积: `%.4f`"
                % (
                    pareto_info["frontier"],
                    pareto_info.get("knee"),
                    float(pareto_info.get("hypervolume_2d") or 0.0),
                )
            )
        cal_info = report.get("calibration")
        if isinstance(cal_info, dict) and cal_info.get("mape") is not None:
            lines.append(
                "通信代价模型校准 (%s): Spearman=`%s` | MAPE=`%.2f%%` | 最大相对误差=`%.2f%%`"
                % (
                    cal_info.get("model", "Qwen4-35B-A3B"),
                    cal_info.get("spearman_rank"),
                    100.0 * float(cal_info["mape"]),
                    100.0 * float(cal_info.get("max_abs_rel_error") or 0.0),
                )
            )
    for failure in report.get("failures", []):
        lines += ["", "启动失败: `%s` — %s" % (failure["plan"], failure["error"])]
    return "\n".join(lines) + "\n"


def run_plan(root, model, devices, spec, port, wave_traces, timeout=3600, warm_traces=()):
    """Start one plan with the stock scheduler and replay every wave against it."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    plan_obj = make_plan(spec, devices)
    write(root / "parallel_plan.json", plan_obj)
    prev_plan = os.environ.get("RSI_PLAN")
    os.environ["RSI_PLAN"] = spec
    try:
        env = graph_env(root, Path(model), devices, port, True, blocks=48, memory_fraction="0.78")
    finally:
        if prev_plan is None:
            os.environ.pop("RSI_PLAN", None)
        else:
            os.environ["RSI_PLAN"] = prev_plan
    with service(["bash", str(REPO / "serve.sh")], env, root / "server.log", timeout=timeout):
        replay = Replay(root, port, SLO, native=True)
        for index, trace in enumerate(warm_traces):
            replay.run(Policy(), trace, f"{spec}-warm{index}")
        rows = [replay.run(Policy(), trace, f"{spec}-w{index}") for index, trace in enumerate(wave_traces)]
    return plan_obj, rows


def request_rows(plan_dir, scored_hashes):
    """Per-request token ids/correctness of the scored waves, keyed by trace + request id."""
    out = []
    for path in sorted((Path(plan_dir) / "waves").glob("*.json")):
        data = json.loads(path.read_text())
        if data.get("trace_hash") not in scored_hashes:
            continue
        for row in data.get("rows", []):
            out.append(
                dict(id="%s:%s" % (data["trace_hash"], row["id"]), ids=row["ids"], correct=row["correct"])
            )
    return out


def sweep(out, model, devices="0,1", plans=("tp2",), port=18861, seed=20261223, waves=6, warmup=1,
          timeout=3600):
    out = Path(out)
    if out.exists():
        raise ValueError(f"Choose a fresh output directory: {out}")
    out.mkdir(parents=True)
    wave_traces = traces(seed, waves)
    warm_traces = traces(seed + 900, warmup) if warmup else []
    scored = {digest(trace) for trace in wave_traces}
    summary, failures, details = [], [], {}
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
        details[spec] = request_rows(sub, scored)
        summary.append(stats)
    if summary:
        base_spec = summary[0]["plan"]
        for stats in summary[1:]:
            base_rows, cand_rows = details.get(base_spec, []), details.get(stats["plan"], [])
            if base_rows and cand_rows:
                stats["parity"] = accuracy.paired(base_rows, cand_rows)
    chunk_budget_env = int(os.environ.get("MAX_NUM_BATCHED_TOKENS", "4096") or 4096)
    report = dict(
        model=str(model),
        devices=devices,
        waves=waves,
        warmup=warmup,
        seed=seed,
        chunk_budget=chunk_budget_env,
        plans=summary,
        failures=failures,
        verdict=verdict(summary) if summary else dict(baseline=None, plans=[], improved=False),
        pareto=dominance_report(summary, label_key="plan") if summary else None,
    )
    if summary:
        report["calibration"] = calibrate_sweep(report)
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