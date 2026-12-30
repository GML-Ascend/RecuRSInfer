"""Pre-registered multi-run confirmation protocols (Rule A/B/C), fragility, and arm audits (L1-DIST).

Formalizes the statistical decision rules developed during the 18-episode Qwen4-35B-A3B
RSI campaign into reusable, pure-stdlib verification code:

* **Rule A**: multi-run mean speedup >= ``floor`` (default +5%)
* **Rule B**: at least ``ceil(min_pass_ratio * n)`` runs pass all 8 KPI gates (default >= 2/3)
* **Rule C**: Rule A AND Rule B (eliminating single-run luck and noisy marginal passes)
* Exact ``n^k`` combinatorial power & disagreement analysis, per-gate margin fragility,
  ``train`` vs ``cold`` multi-arm bias reconciliation, and invalid-trial auditing.
"""

from itertools import product
import math
import statistics as st

from ...records import check
from .rsi_bench import TOK_GAIN_FLOOR, TPOT_CEILING, gates


def evaluate_prereg_rules(
    runs: list[dict],
    *,
    floor: float = TOK_GAIN_FLOOR - 1.0,
    min_pass_ratio: float = 2.0 / 3.0,
) -> dict:
    """Evaluate Rule A, Rule B, and Rule C on a sequence of ``run_row``-like dicts.

    Each entry needs ``speedup`` (float, e.g. 0.0677 for +6.77%) and ``passed`` (bool).
    """
    n = len(runs)
    check(n >= 1, "Need at least 1 run for pre-registration evaluation")
    mean_gain = st.mean(float(r["speedup"]) for r in runs)
    passed_runs = sum(1 for r in runs if bool(r["passed"]))
    required_passes = max(1, math.ceil(n * min_pass_ratio - 1e-12))
    rule_a = bool(mean_gain >= floor)
    rule_b = bool(passed_runs >= required_passes)
    rule_c = bool(rule_a and rule_b)
    return dict(
        n=n,
        floor=round(floor, 6),
        mean_speedup=round(mean_gain, 6),
        passed_runs=passed_runs,
        required_passes=required_passes,
        rule_a=rule_a,
        rule_b=rule_b,
        rule_c=rule_c,
        disagreement=(
            "A_only" if (rule_a and not rule_b)
            else "B_only" if (rule_b and not rule_a)
            else "agree"
        ),
    )


def exhaustive_rule_c_power(
    runs: list[dict],
    *,
    k: int = 3,
    floor: float = TOK_GAIN_FLOOR - 1.0,
    min_pass_ratio: float = 2.0 / 3.0,
) -> dict:
    """Exact empirical combinatorial power over all ``n^k`` ordered k-tuples (with replacement)."""
    n = len(runs)
    check(n >= 1 and type(k) is int and 1 <= k <= 5, "Need n >= 1 and 1 <= k <= 5")
    check(n ** k <= 250000, "Combinatorial space exceeds 250k tuples; reduce n or k")
    req_passes = max(1, math.ceil(k * min_pass_ratio - 1e-12))
    gains = [float(r["speedup"]) for r in runs]
    flags = [bool(r["passed"]) for r in runs]

    total = 0
    a_cnt = b_cnt = c_cnt = all_pass_cnt = a_not_b = b_not_a = 0
    tuple_means = []

    for indices in product(range(n), repeat=k):
        total += 1
        m = sum(gains[i] for i in indices) / k
        p = sum(1 for i in indices if flags[i])
        ra = m >= floor
        rb = p >= req_passes
        rc = ra and rb
        a_cnt += int(ra)
        b_cnt += int(rb)
        c_cnt += int(rc)
        all_pass_cnt += int(p == k)
        a_not_b += int(ra and not rb)
        b_not_a += int(rb and not ra)
        tuple_means.append(m)

    tuple_means.sort()
    veto_cnt = a_not_b + b_not_a
    return dict(
        n=n,
        k=k,
        total_tuples=total,
        floor=round(floor, 6),
        required_passes=req_passes,
        rule_a_rate=round(a_cnt / total, 6),
        rule_b_rate=round(b_cnt / total, 6),
        rule_c_rate=round(c_cnt / total, 6),
        all_k_pass_rate=round(all_pass_cnt / total, 6),
        a_and_not_b=a_not_b,
        b_and_not_a=b_not_a,
        rule_c_veto_count=veto_cnt,
        rule_c_veto_rate=round(veto_cnt / total, 6),
        tuple_mean_p05=round(tuple_means[int(0.05 * (total - 1))], 6),
        tuple_mean_p50=round(tuple_means[int(0.50 * (total - 1))], 6),
        tuple_mean_p95=round(tuple_means[int(0.95 * (total - 1))], 6),
    )


def gate_margins_for_report(report: dict) -> dict:
    """Compute signed relative/absolute margins (>= 0 means pass) for all 8 KPI gates."""
    native = report["results"]["native"]
    train = report["results"]["train"]
    verdict = gates(report)
    nat_tok = float(native["tok_s"])
    nat_gp = float(native["goodput"])
    nat_mean = float(native["mean_ms"])
    nat_ttft = float(native["ttft_ms"])

    margins = dict(
        tok_gain_pp=round(((float(train["tok_s"]) / nat_tok) - TOK_GAIN_FLOOR) * 100.0, 4) if nat_tok > 0 else -100.0,
        goodput_pct=round(((float(train["goodput"]) / nat_gp) - 1.0) * 100.0, 4) if nat_gp > 0 else 0.0,
        mean_ms_pct=round(((nat_mean - float(train["mean_ms"])) / nat_mean) * 100.0, 4) if nat_mean > 0 else 0.0,
        ttft_ms_pct=round(((nat_ttft - float(train["ttft_ms"])) / nat_ttft) * 100.0, 4) if nat_ttft > 0 else 0.0,
        worst_tpot_headroom_ms=round(TPOT_CEILING - float(train["worst_tpot_ms"]), 3),
        correct_delta=int(train["correct"]) - int(native["correct"]),
        preemptions=int(train["preemptions"]) if train.get("preemptions") is not None else 0,
        adoption_flag=bool(report.get("passes")),
    )
    # Identify tightest percentage-scale continuous gate among tok_gain, goodput, mean_ms, ttft_ms.
    pct_gates = {
        "tok_gain": margins["tok_gain_pp"],
        "goodput": margins["goodput_pct"],
        "mean_ms": margins["mean_ms_pct"],
        "ttft_ms": margins["ttft_ms_pct"],
    }
    tightest = min(pct_gates, key=pct_gates.get)
    return dict(
        full_pass=verdict["passed"],
        checks=verdict["checks"],
        margins=margins,
        tightest_gate=tightest,
        tightest_margin_pct=pct_gates[tightest],
        adoption_vs_full_mismatch=bool(bool(report.get("passes")) and not verdict["passed"]),
    )


def gate_fragility_profile(reports: dict[str, dict]) -> dict:
    """Summarize per-gate failure counts, tightest-gate frequency, and adoption mismatches."""
    per_run = {}
    fail_counts: dict[str, int] = {}
    tightest_counts: dict[str, int] = {}
    mismatch_runs = []
    full_pass = 0
    adoption_pass = 0

    for name, rep in reports.items():
        gm = gate_margins_for_report(rep)
        per_run[name] = gm
        if gm["full_pass"]:
            full_pass += 1
        if gm["margins"]["adoption_flag"]:
            adoption_pass += 1
        if gm["adoption_vs_full_mismatch"]:
            mismatch_runs.append(name)
        for gate_name, ok in gm["checks"].items():
            if not ok:
                fail_counts[gate_name] = fail_counts.get(gate_name, 0) + 1
        tg = gm["tightest_gate"]
        tightest_counts[tg] = tightest_counts.get(tg, 0) + 1

    binding_gate = max(fail_counts, key=fail_counts.get) if fail_counts else (
        max(tightest_counts, key=tightest_counts.get) if tightest_counts else None
    )
    return dict(
        total_runs=len(reports),
        full_pass=full_pass,
        adoption_pass=adoption_pass,
        adoption_pass_but_kpi_fails=mismatch_runs,
        gate_failure_counts=fail_counts,
        tightest_gate_counts=tightest_counts,
        binding_gate=binding_gate,
        per_run=per_run,
    )
