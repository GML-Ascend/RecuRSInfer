"""Pooled multi-run statistics for repeated rsi_bench reports.

One ``rsi_bench`` run yields a single paired train-vs-native speedup on the 8
held-out test batches; run-to-run noise on this single-card A3 box is about
+-2~3%, so a claim of the form "config X lifts tok/s by >= 5%" is only
defensible when it holds across repeated independent runs.  This module
merges any number of ``report.json`` files produced by the same config and
reports

* per-run speedup ``train.tok_s / native.tok_s - 1`` (taken from the stored
  ``comparisons.native.speedup``, i.e. the aggregate ratio of summed tokens to
  summed seconds) and the run-level mean with a 95% Student-t confidence
  interval across runs;
* when the reports are full (they carry ``batches``), the pooled per-batch
  paired ratio (each run contributes its own 8 matched pairs), its t-CI,
  win count and an exact one-sided sign-test p-value.  The mean of the
  per-run batch-ratio means is reported separately (``batch_run_stats``):
  it weights every batch equally and therefore matches the pooled batch
  mean, but it is NOT the same estimand as the stored aggregate speedup;
* a pooled gate table: how many runs pass all pre-registered gates, using the
  very same :func:`recursinfer.level1.distributed.rsi_bench.gates` definition
  as the verifier.

Trimmed archive reports (no ``batches``) are accepted too; the batch section
is then simply omitted.  Pure stdlib, no numpy:

    python -m recursinfer.level1.distributed.pool a.json b.json ...
"""

import json
import math
import statistics as st
from argparse import ArgumentParser
from pathlib import Path

from .prereg import (
    audit_invalid_trials,
    evaluate_prereg_rules,
    gate_fragility_profile,
    reconcile_arms,
)
from .rsi_bench import gates
from .stats import bootstrap_mean_ci, detect_series_drift, leave_one_out_means, wilcoxon_signed_rank

# Two-sided 95% Student-t critical values, df = 1..30 (df > 30 -> normal 1.96
# is too optimistic for the small n we deal with, so we clamp at df=30's 2.042).
_T975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
    15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080,
    22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048,
    29: 2.045, 30: 2.042,
}


def t975(df):
    """Two-sided 95% Student-t critical value for ``df`` degrees of freedom."""
    if df < 1:
        raise ValueError("df must be >= 1")
    return _T975.get(df, 2.042)


def describe(values):
    """Mean, sample sd (ddof=1), standard error and 95% t-CI of ``values``."""
    values = list(values)
    n = len(values)
    if n == 0:
        raise ValueError("no values")
    mean = st.mean(values)
    if n == 1:
        return dict(n=1, mean=mean, sd=None, se=None, half=None, lo=None, hi=None)
    sd = st.stdev(values)
    se = sd / math.sqrt(n)
    half = t975(n - 1) * se
    return dict(n=n, mean=mean, sd=sd, se=se, half=half, lo=mean - half, hi=mean + half)


def sign_p(wins, n):
    """Exact one-sided sign-test p-value P(X >= wins | X ~ Binomial(n, 1/2))."""
    if n <= 0 or wins < 0 or wins > n:
        raise ValueError("need 0 <= wins <= n and n > 0")
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / 2 ** n


def batches_of(report, arm):
    """Return the per-batch rows for ``arm`` when the report is a full one."""
    batches = report.get("batches") or {}
    rows = batches.get(arm)
    return rows if isinstance(rows, list) else []


def paired_batches(report):
    """Per-batch ``train / native - 1`` ratios of one report (empty if trimmed)."""
    train, native = batches_of(report, "train"), batches_of(report, "native")
    if not train or len(train) != len(native):
        return []
    return [t["tok_s"] / b["tok_s"] - 1.0 for t, b in zip(train, native)]


def run_row(name, report):
    """Per-run view: speedup vs native, absolute tok/s and gate summary."""
    native, train = report["results"]["native"], report["results"]["train"]
    speedup = float(report["comparisons"]["native"]["speedup"]) - 1.0
    gate = gates(report)
    ratios = paired_batches(report)
    wins = sum(a < b for a, b in zip((t["seconds"] for t in batches_of(report, "train")),
                                     (b["seconds"] for b in batches_of(report, "native"))))
    return dict(
        name=name,
        episode=report.get("episode"),
        native_tok_s=native["tok_s"],
        train_tok_s=train["tok_s"],
        speedup=speedup,
        wins=wins if ratios else None,
        batches=len(ratios) if ratios else None,
        batch_ratios=ratios,
        batch_mean=st.mean(ratios) if ratios else None,
        passed=bool(gate["passed"]),
        checks=gate["checks"],
    )


def pool(reports):
    """Pool ``{name: report}`` into run-level and batch-level statistics."""
    rows = [run_row(name, report) for name, report in reports.items()]
    run_stats = describe([r["speedup"] for r in rows])
    pooled = [x for r in rows for x in r["batch_ratios"]]
    batch_stats = None
    batch_run_stats = None
    if pooled:
        wins = sum(1 for r in rows for x in r["batch_ratios"] if x > 0)
        batch_stats = dict(
            describe(pooled),
            wins=wins,
            pairs=len(pooled),
            sign_p=sign_p(wins, len(pooled)),
            runs_with_batches=sum(1 for r in rows if r["batch_ratios"]),
        )
        batch_run_stats = describe([r["batch_mean"] for r in rows if r["batch_mean"] is not None])
    return dict(
        runs=rows,
        run_stats=run_stats,
        batch_stats=batch_stats,
        batch_run_stats=batch_run_stats,
        passed=sum(1 for r in rows if r["passed"]),
        total=len(rows),
    )


def _pct(x, digits=2):
    return "%+.*f%%" % (digits, 100.0 * x)


def markdown(result):
    """Render a pooled result as a markdown section."""
    rows = result["runs"]
    out = [
        "| run | episode | native tok/s | train tok/s | speedup | 批胜 | gates |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        out.append("| %s | %s | %.2f | %.2f | %s | %s | %s |" % (
            r["name"], "-" if r["episode"] is None else r["episode"],
            r["native_tok_s"], r["train_tok_s"], _pct(r["speedup"]),
            "-" if r["wins"] is None else "%d/%d" % (r["wins"], r["batches"]),
            "pass" if r["passed"] else "FAIL"))
    rs = result["run_stats"]
    out += ["", "**Run 级（n=%d）**：均值 %s" % (rs["n"], _pct(rs["mean"])), ""]
    if rs["sd"] is not None:
        out[-1] += "，sd %.2f%%（t-CI %s ~ %s），通过 %d/%d" % (
            100.0 * rs["sd"], _pct(rs["lo"]), _pct(rs["hi"]), result["passed"], result["total"])
    else:
        out[-1] += "（单次运行，无 CI），通过 %d/%d" % (result["passed"], result["total"])
    bs = result["batch_stats"]
    if bs:
        out += ["", "**批级（%d 对，来自 %d 个带 batches 的 run）**：均值 %s，sd %.2f%%，t-CI %s ~ %s，胜 %d/%d，符号检验 p=%.4g" % (
            bs["pairs"], bs["runs_with_batches"], _pct(bs["mean"]), 100.0 * bs["sd"],
            _pct(bs["lo"]), _pct(bs["hi"]), bs["wins"], bs["pairs"], bs["sign_p"])]
        br = result["batch_run_stats"]
        out[-1] += "；逐 run 批均值 [%s]" % ", ".join(_pct(r["batch_mean"]) for r in rows if r["batch_mean"] is not None)
        if br["sd"] is not None:
            out[-1] += " → 均值 %s，sd %.2f%%，t-CI %s ~ %s" % (
                _pct(br["mean"]), 100.0 * br["sd"], _pct(br["lo"]), _pct(br["hi"]))
    pr = result.get("prereg")
    if isinstance(pr, dict):
        out += [
            "",
            "**预注册判定**：Rule A=%s | Rule B=%s (%d/%d ≥ %d) | **Rule C=%s**"
            % (pr["rule_a"], pr["rule_b"], pr["passed_runs"], pr["n"], pr["required_passes"], pr["rule_c"]),
        ]
    bt = result.get("bootstrap")
    if isinstance(bt, dict) and bt.get("bca_lo") is not None:
        out.append(
            "**Bootstrap BCa 95%% CI**：%s ~ %s（P(mean ≥ floor)=%.1f%%）"
            % (_pct(bt["bca_lo"]), _pct(bt["bca_hi"]), 100.0 * float(bt.get("prob_ge_threshold") or 0.0))
        )
    loo = result.get("loo")
    if isinstance(loo, dict):
        out.append(
            "**LOO 敏感度**：[%s, %s]，全过门槛=%s"
            % (_pct(loo["min_loo_mean"]), _pct(loo["max_loo_mean"]), loo["all_ge_threshold"])
        )
    return "\n".join(out)


def report_name(path):
    """Run name of a report path: ``<run>/plan-tp2/report.json`` -> ``<run>``."""
    p = Path(path)
    if p.stem == "report":
        return p.parent.parent.name
    if p.stem.endswith("_report"):
        return p.stem[: -len("_report")]
    return p.stem


def load(paths):
    reports = {}
    for path in paths:
        name = report_name(path)
        if name in reports:
            name = str(path)
        reports[name] = json.loads(Path(path).read_text(encoding="utf-8"))
    return reports


def locked_action_of(report):
    """Extract the locked train action dict from a full or trimmed rsi_bench report."""
    for key in ("locked", "action", "locked_action"):
        val = report.get(key)
        if isinstance(val, dict):
            # Full/trimmed rsi_bench reports store {"train": {...}, "cold": {...}}.
            if isinstance(val.get("train"), dict):
                tr = val["train"]
                return tr["action"] if isinstance(tr.get("action"), dict) else tr
            return val
    train = (report.get("results") or {}).get("train") or {}
    if isinstance(train.get("action"), dict):
        return train["action"]
    return {}


def strict_filter(reports, *, required_action=None):
    """Filter ``reports`` to runs whose locked action matches all key/value pairs in ``required_action``."""
    if not required_action:
        return dict(reports)
    out = {}
    for name, rep in reports.items():
        act = locked_action_of(rep)
        if all(act.get(k) == v for k, v in required_action.items()):
            out[name] = rep
    return out


def pool_extended(reports, *, floor=0.05, n_bootstrap=2000, seed=20261230):
    """Extended statistical pool combining t-CI, bootstrap BCa, LOO, Rule C, arms, and fragility."""
    base = pool(reports)
    rows = base["runs"]
    gains = [r["speedup"] for r in rows]
    names = [r["name"] for r in rows]
    prereg = evaluate_prereg_rules(rows, floor=floor)
    boot = bootstrap_mean_ci(gains, n_resamples=n_bootstrap, threshold=floor, seed=seed)
    loo = leave_one_out_means(gains, labels=names, threshold=floor) if len(gains) >= 2 else None
    wilcoxon = wilcoxon_signed_rank([g - floor for g in gains])
    drift = detect_series_drift(gains)
    arms = reconcile_arms(reports, floor=floor)
    fragility = gate_fragility_profile(reports)
    invalid = audit_invalid_trials(reports)
    return dict(
        base,
        prereg=prereg,
        bootstrap=boot,
        loo=loo,
        wilcoxon_vs_floor=wilcoxon,
        drift=drift,
        arms=arms,
        fragility=fragility,
        invalid_trials=invalid,
    )


def main(argv=None):
    ap = ArgumentParser(description="Pool repeated rsi_bench reports of one config")
    ap.add_argument("reports", nargs="+", help="report.json files of the SAME config")
    ap.add_argument("--extended", action="store_true", help="include bootstrap, LOO, Rule C and fragility")
    ap.add_argument("--json", dest="json_out", help="also write the pooled result as JSON")
    ap.add_argument("--md", dest="md_out", help="write the markdown table to this file")
    args = ap.parse_args(argv)
    loaded = load(args.reports)
    result = pool_extended(loaded) if args.extended else pool(loaded)
    text = markdown(result)
    print(text)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.md_out:
        Path(args.md_out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())