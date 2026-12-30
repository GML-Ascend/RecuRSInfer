"""Pure-stdlib statistical engine for multi-run L1-DIST inference and drift auditing.

Provides deterministic bootstrap confidence intervals (percentile and BCa),
Leave-One-Out sensitivity, exact Wilcoxon signed-rank tests, Holm-Bonferroni
multiple-testing adjustment, Spearman correlation, power/sample-size curves,
and Mann-Kendall drift detection without external numerical dependencies.
"""

import math
import random
import statistics as st

from ...records import check


def normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def normal_ppf(p: float) -> float:
    """Acklam rational approximation to the standard normal inverse CDF (error < 1.15e-9)."""
    check(0.0 < p < 1.0, "p must lie strictly inside (0, 1)")
    a = (
        -3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
        1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
        6.680131188771972e01, -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
        -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03, 3.224671290700398e-01,
        2.445134137142996e00, 3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def _quantile(sorted_vals: list[float], q: float) -> float:
    n = len(sorted_vals)
    pos = max(0.0, min(float(n - 1), q * (n - 1)))
    lo = int(math.floor(pos))
    hi = min(n - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def bootstrap_mean_ci(
    values: list[float],
    *,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    threshold: float | None = None,
    seed: int = 20261230,
) -> dict:
    """Deterministic percentile & BCa bootstrap CI for the sample mean."""
    vals = [float(v) for v in values]
    n = len(vals)
    check(n >= 1, "Need at least 1 value for bootstrap")
    check(type(n_resamples) is int and n_resamples >= 100, "n_resamples >= 100")
    check(0.0 < alpha < 0.5, "alpha in (0, 0.5)")
    obs = st.mean(vals)
    if n == 1:
        return dict(
            n=1,
            mean=obs,
            pct_lo=obs,
            pct_hi=obs,
            bca_lo=obs,
            bca_hi=obs,
            prob_ge_threshold=(1.0 if (threshold is not None and obs >= threshold) else 0.0)
            if threshold is not None
            else None,
            n_resamples=n_resamples,
        )

    rng = random.Random(seed)
    boot = []
    for _ in range(n_resamples):
        s = sum(vals[rng.randrange(n)] for _ in range(n))
        boot.append(s / n)
    boot.sort()

    pct_lo = _quantile(boot, alpha / 2.0)
    pct_hi = _quantile(boot, 1.0 - alpha / 2.0)

    # Bias-corrected and accelerated (BCa) endpoints.
    less_prop = sum(1 for x in boot if x < obs) / n_resamples
    less_prop = min(1.0 - 1.0 / (2 * n_resamples), max(1.0 / (2 * n_resamples), less_prop))
    z0 = normal_ppf(less_prop)
    jack = [(sum(vals) - vals[i]) / (n - 1) for i in range(n)]
    j_mean = st.mean(jack)
    num = sum((j_mean - j) ** 3 for j in jack)
    den = 6.0 * (sum((j_mean - j) ** 2 for j in jack) ** 1.5)
    acc = (num / den) if den > 0.0 else 0.0

    def bca_q(z_alpha):
        denom = 1.0 - acc * (z0 + z_alpha)
        if abs(denom) < 1e-9:
            return normal_cdf(z_alpha)
        return normal_cdf(z0 + (z0 + z_alpha) / denom)

    z_lo = normal_ppf(alpha / 2.0)
    z_hi = normal_ppf(1.0 - alpha / 2.0)
    bca_lo = _quantile(boot, max(0.0, min(1.0, bca_q(z_lo))))
    bca_hi = _quantile(boot, max(0.0, min(1.0, bca_q(z_hi))))

    prob_ge = None
    if threshold is not None:
        prob_ge = round(sum(1 for x in boot if x >= threshold) / n_resamples, 6)

    return dict(
        n=n,
        mean=round(obs, 6),
        pct_lo=round(pct_lo, 6),
        pct_hi=round(pct_hi, 6),
        bca_lo=round(bca_lo, 6),
        bca_hi=round(bca_hi, 6),
        prob_ge_threshold=prob_ge,
        n_resamples=n_resamples,
    )


def leave_one_out_means(
    values: list[float],
    labels: list[str] | None = None,
    threshold: float = 0.05,
) -> dict:
    """Leave-One-Out mean sensitivity analysis checking robustness to single-run outliers."""
    vals = [float(v) for v in values]
    n = len(vals)
    check(n >= 2, "LOO requires at least 2 observations")
    names = labels if labels is not None else [f"run-{i}" for i in range(n)]
    check(len(names) == n, "labels length must match values length")
    total = sum(vals)
    full_mean = total / n
    rows = []
    for i in range(n):
        loo = (total - vals[i]) / (n - 1)
        rows.append(
            dict(
                omitted=names[i],
                omitted_value=round(vals[i], 6),
                loo_mean=round(loo, 6),
                delta_from_full=round(loo - full_mean, 6),
                ge_threshold=bool(loo >= threshold),
            )
        )
    min_row = min(rows, key=lambda r: r["loo_mean"])
    max_row = max(rows, key=lambda r: r["loo_mean"])
    return dict(
        n=n,
        full_mean=round(full_mean, 6),
        min_loo_mean=min_row["loo_mean"],
        max_loo_mean=max_row["loo_mean"],
        most_influential_positive=min_row["omitted"],
        most_influential_negative=max_row["omitted"],
        all_ge_threshold=all(r["ge_threshold"] for r in rows),
        threshold=threshold,
        rows=rows,
    )


def wilcoxon_signed_rank(diffs: list[float]) -> dict:
    """Exact (n <= 16) or normal-approx one-sided Wilcoxon signed-rank test (H1: median > 0)."""
    nz = [float(d) for d in diffs if abs(float(d)) > 1e-12]
    n = len(nz)
    if n == 0:
        return dict(n=0, w_plus=0.0, p_one_sided=1.0, exact=True)
    ordered = sorted(enumerate(nz), key=lambda kv: abs(kv[1]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(ordered[j + 1][1]) == abs(ordered[i][1]):
            j += 1
        avg_r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[ordered[k][0]] = avg_r
        i = j + 1
    w_plus = sum(r for d, r in zip(nz, ranks) if d > 0)
    if n <= 16:
        # Exact enumeration of 2^n sign assignments.
        total_assign = 1 << n
        ge = 0
        for mask in range(total_assign):
            s = sum(ranks[bit] for bit in range(n) if (mask >> bit) & 1)
            if s >= w_plus - 1e-12:
                ge += 1
        p = ge / total_assign
        return dict(n=n, w_plus=round(w_plus, 4), p_one_sided=round(p, 6), exact=True)
    mean_w = n * (n + 1) / 4.0
    sd_w = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    z = (w_plus - mean_w - 0.5) / sd_w
    return dict(n=n, w_plus=round(w_plus, 4), p_one_sided=round(1.0 - normal_cdf(z), 6), exact=False)


def holm_bonferroni(p_values: list[float], alpha: float = 0.05) -> list[dict]:
    """Holm-Bonferroni step-down adjusted p-values and rejection decisions."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda kv: kv[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        scaled = min(1.0, p * (m - rank))
        running_max = max(running_max, scaled)
        adj[orig_idx] = round(running_max, 6)
    return [
        dict(index=i, p_raw=round(float(p_values[i]), 6), p_adjusted=adj[i], reject=bool(adj[i] < alpha))
        for i in range(m)
    ]


def spearman_corr(xs: list[float], ys: list[float]) -> float | None:
    """Spearman rank correlation coefficient in [-1, 1]."""
    if len(xs) != len(ys) or len(xs) < 2:
        return None

    def to_ranks(arr):
        idx = sorted(enumerate(arr), key=lambda kv: kv[1])
        out = [0.0] * len(arr)
        i = 0
        while i < len(arr):
            j = i
            while j + 1 < len(arr) and idx[j + 1][1] == idx[i][1]:
                j += 1
            r = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                out[idx[k][0]] = r
            i = j + 1
        return out

    rx, ry = to_ranks(xs), to_ranks(ys)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0.0 or dy == 0.0:
        return None
    return round(max(-1.0, min(1.0, num / (dx * dy))), 6)


def mean_threshold_power(mu: float, sigma: float, n: int, floor: float = 0.05) -> float:
    """Probability ``P(X_bar >= floor)`` under ``X_i ~ N(mu, sigma^2)`` for ``n`` runs."""
    check(sigma > 0.0 and type(n) is int and n >= 1, "sigma > 0 and n >= 1 required")
    se = sigma / math.sqrt(n)
    z = (mu - floor) / se
    return round(normal_cdf(z), 6)


def required_runs_for_power(
    mu: float,
    sigma: float,
    target_power: float = 0.80,
    floor: float = 0.05,
    max_n: int = 500,
) -> int | None:
    """Minimum number of independent runs ``n`` achieving ``P(X_bar >= floor) >= target_power``."""
    check(0.5 < target_power < 1.0, "target_power must be in (0.5, 1.0)")
    check(sigma > 0.0, "sigma must be > 0")
    if mu <= floor:
        return None
    z_req = normal_ppf(target_power)
    n_exact = ((z_req * sigma) / (mu - floor)) ** 2
    n = max(1, math.ceil(n_exact))
    return n if n <= max_n else None


def power_curve(
    mu: float,
    sigma: float,
    ns: tuple[int, ...] = (1, 2, 3, 5, 7, 10),
    floor: float = 0.05,
) -> list[dict]:
    """Evaluate statistical power (and false-pass probability when mu < floor) across ``ns``."""
    return [
        dict(n=n, power=mean_threshold_power(mu, sigma, n, floor=floor), se=round(sigma / math.sqrt(n), 6))
        for n in ns
    ]


def detect_series_drift(values: list[float], alpha: float = 0.05) -> dict:
    """Non-parametric Mann-Kendall trend test + OLS slope for session/run drift detection."""
    vals = [float(v) for v in values]
    n = len(vals)
    if n < 3:
        return dict(n=n, mk_s=0, mk_z=0.0, p_two_sided=1.0, slope=0.0, drift_detected=False, direction="none")
    s = 0
    for i in range(n):
        for j in range(i + 1, n):
            if vals[j] > vals[i]:
                s += 1
            elif vals[j] < vals[i]:
                s -= 1
    var_s = n * (n - 1) * (2 * n + 5) / 18.0
    if s > 0:
        z = (s - 1.0) / math.sqrt(var_s)
    elif s < 0:
        z = (s + 1.0) / math.sqrt(var_s)
    else:
        z = 0.0
    p_two = min(1.0, 2.0 * (1.0 - normal_cdf(abs(z))))
    xs = list(range(n))
    mx = (n - 1) / 2.0
    my = st.mean(vals)
    denom = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, vals)) / denom if denom else 0.0
    detected = bool(p_two < alpha)
    direction = ("up" if s > 0 else "down") if detected else "none"
    return dict(
        n=n,
        mk_s=s,
        mk_z=round(z, 4),
        p_two_sided=round(p_two, 6),
        slope=round(slope, 6),
        drift_detected=detected,
        direction=direction,
    )
