"""Multi-objective Pareto frontier, knee-point, and ACLGraph regime analysis (L1-DIST).

Pure-stdlib implementation of N-dimensional non-dominated sorting, 2D normalized
hypervolume indicators, utopia/curvature knee selection, and Ascend 910C
``FULL_DECODE_ONLY`` ACLGraph degradation-cliff detection for chunk/plan sweeps.
"""

import math

from ...records import check

# Default objectives for (tok_s, ttft_ms, tpot_ms): maximize tok_s, minimize latencies.
DEFAULT_OBJECTIVES = (
    ("tok_s", True),
    ("ttft_ms", False),
    ("tpot_ms", False),
)


def dominates(a: dict, b: dict, objectives=DEFAULT_OBJECTIVES, eps: float = 1e-12) -> bool:
    """Return True iff point ``a`` Pareto-dominates ``b`` across all ``objectives``.

    Each entry in ``objectives`` is ``(key, maximize: bool)``.
    """
    better_or_eq = True
    strictly_better = False
    for key, maximize in objectives:
        va, vb = float(a[key]), float(b[key])
        if maximize:
            if va + eps < vb:
                better_or_eq = False
                break
            if va > vb + eps:
                strictly_better = True
        else:
            if va > vb + eps:
                better_or_eq = False
                break
            if va + eps < vb:
                strictly_better = True
    return better_or_eq and strictly_better


def pareto_frontier(points: list[dict], objectives=DEFAULT_OBJECTIVES) -> list[dict]:
    """Return the non-dominated subset preserving input order."""
    frontier = []
    for i, cand in enumerate(points):
        if any(i != j and dominates(other, cand, objectives) for j, other in enumerate(points)):
            continue
        frontier.append(cand)
    return frontier


def pareto_layers(points: list[dict], objectives=DEFAULT_OBJECTIVES) -> list[list[int]]:
    """NSGA-II style non-dominated front ranking returning index layers (front 0 = Pareto)."""
    remaining = list(range(len(points)))
    layers: list[list[int]] = []
    while remaining:
        front = [
            i for i in remaining
            if not any(i != j and dominates(points[j], points[i], objectives) for j in remaining)
        ]
        layers.append(front)
        front_set = set(front)
        remaining = [i for i in remaining if i not in front_set]
    return layers


def normalized_hypervolume_2d(
    points: list[dict],
    x_key: str = "tok_s",
    x_max: bool = True,
    y_key: str = "tpot_ms",
    y_max: bool = False,
) -> float:
    """Compute exact 2D hypervolume in unit-normalized objective space ``[0, 1]^2``.

    Higher values indicate a better-spread frontier pushing closer to the utopia corner ``(1, 1)``.
    """
    if not points:
        return 0.0
    xs = [float(p[x_key]) for p in points]
    ys = [float(p[y_key]) for p in points]
    x_lo, x_hi = min(xs), max(xs)
    y_lo, y_hi = min(ys), max(ys)

    def nx(v):
        if x_hi == x_lo:
            return 1.0
        return (v - x_lo) / (x_hi - x_lo) if x_max else (x_hi - v) / (x_hi - x_lo)

    def ny(v):
        if y_hi == y_lo:
            return 1.0
        return (v - y_lo) / (y_hi - y_lo) if y_max else (y_hi - v) / (y_hi - y_lo)

    front = pareto_frontier(points, objectives=((x_key, x_max), (y_key, y_max)))
    coords = sorted(((nx(float(p[x_key])), ny(float(p[y_key]))) for p in front), key=lambda c: c[0])
    hv = 0.0
    prev_x = 0.0
    # Sweep right-to-left or integrate stair-step area under monotonic decreasing envelope.
    # For sorted x ascending, y on a 2D Pareto front is strictly decreasing.
    for idx, (cx, cy) in enumerate(coords):
        width = cx - prev_x
        # Remaining height from current point to next; integrate exact rectangles from 0..cx.
        if width > 0:
            hv += width * cy
        prev_x = cx
    # If leftmost point has x=0 and y=1, rectangle [0, x_1]*y_1 already captured; clamp [0, 1].
    return round(max(0.0, min(1.0, hv)), 6)


def knee_point(
    points: list[dict],
    objectives=DEFAULT_OBJECTIVES,
    weights: tuple[float, ...] | None = None,
) -> dict | None:
    """Select the Pareto knee point minimizing weighted Euclidean distance to normalized utopia."""
    front = pareto_frontier(points, objectives)
    if not front:
        return None
    if len(front) == 1:
        return front[0]
    w = weights if weights is not None else tuple(1.0 / len(objectives) for _ in objectives)
    check(len(w) == len(objectives), "weights must match objectives length")

    ranges = []
    for key, _ in objectives:
        vals = [float(p[key]) for p in points]
        ranges.append((min(vals), max(vals)))

    def utopia_dist(pt):
        acc = 0.0
        for (key, maximize), (lo, hi), weight in zip(objectives, ranges, w):
            val = float(pt[key])
            if hi == lo:
                norm = 1.0
            else:
                norm = (val - lo) / (hi - lo) if maximize else (hi - val) / (hi - lo)
            acc += weight * ((1.0 - norm) ** 2)
        return math.sqrt(acc)

    return min(front, key=utopia_dist)


def dominance_report(
    points: list[dict],
    label_key: str = "budget",
    objectives=DEFAULT_OBJECTIVES,
) -> dict:
    """Full Pareto analysis: frontier labels, dominated mapping, layers, knee, and 2D HV."""
    layers = pareto_layers(points, objectives)
    front_indices = set(layers[0]) if layers else set()
    dominated_by: dict = {}
    for i, pt in enumerate(points):
        if i in front_indices:
            continue
        doms = [
            points[j][label_key]
            for j in range(len(points))
            if i != j and dominates(points[j], pt, objectives)
        ]
        dominated_by[pt[label_key]] = doms

    knee = knee_point(points, objectives)
    hv = 0.0
    if len(objectives) >= 2 and points:
        hv = normalized_hypervolume_2d(
            points,
            x_key=objectives[0][0],
            x_max=objectives[0][1],
            y_key=objectives[-1][0],
            y_max=objectives[-1][1],
        )
    return dict(
        frontier=[points[i][label_key] for i in sorted(front_indices)],
        layers=[[points[i][label_key] for i in layer] for layer in layers],
        dominated_by=dominated_by,
        knee=knee[label_key] if knee is not None else None,
        hypervolume_2d=hv,
        frontier_count=len(front_indices),
        total_points=len(points),
    )


ACLGRAPH_MIN_BUDGET = 4096


def classify_chunk_regimes(
    results: list[dict],
    *,
    aclgraph_min_budget: int = ACLGRAPH_MIN_BUDGET,
    plateau_tolerance: float = 0.03,
) -> dict:
    """Classify chunked-prefill sweep points into ACLGraph regimes and optimal picks.

    Detects:
    * ``aclgraph_degraded``: budgets ``< aclgraph_min_budget`` dominated by a larger
      chunk or showing both throughput drop (>=10%) and non-improving TPOT.
    * ``throughput_plateau``: budgets within ``plateau_tolerance`` of peak ``tok_s``.
    * ``pareto``: full 3D ``(tok_s, ttft_ms, tpot_ms)`` non-dominated frontier & knee.
    """
    if not results:
        return dict(
            pareto=dominance_report([], label_key="budget"),
            regimes={},
            degraded_budgets=[],
            plateau_budgets=[],
            throughput_optimal=None,
            ttft_optimal=None,
            tpot_optimal=None,
            recommended_budget=None,
            aclgraph_min_budget=aclgraph_min_budget,
        )

    ordered = sorted(results, key=lambda r: int(r["budget"]))
    dom = dominance_report(ordered, label_key="budget", objectives=DEFAULT_OBJECTIVES)
    max_tok = max(float(r["tok_s"]) for r in ordered)
    safe_points = [r for r in ordered if int(r["budget"]) >= aclgraph_min_budget]
    ref_safe_tok = max((float(r["tok_s"]) for r in safe_points), default=max_tok)
    ref_safe_tpot = min((float(r["tpot_ms"]) for r in safe_points), default=min(float(r["tpot_ms"]) for r in ordered))

    regimes: dict[int, str] = {}
    degraded: list[int] = []
    plateau: list[int] = []
    frontier_set = set(dom["frontier"])

    for r in ordered:
        b = int(r["budget"])
        tok = float(r["tok_s"])
        tpot = float(r["tpot_ms"])
        in_plateau = (max_tok > 0 and (max_tok - tok) / max_tok <= plateau_tolerance)
        if in_plateau:
            plateau.append(b)

        is_sub_acl = b < aclgraph_min_budget
        dominated_by_safe = any(
            int(d) >= aclgraph_min_budget for d in dom["dominated_by"].get(b, [])
        )
        cliff_drop = (
            is_sub_acl
            and ref_safe_tok > 0
            and (ref_safe_tok - tok) / ref_safe_tok >= 0.10
            and tpot >= ref_safe_tpot * 0.95
        )
        if is_sub_acl and (dominated_by_safe or cliff_drop):
            regimes[b] = "aclgraph_degraded"
            degraded.append(b)
        elif b not in frontier_set:
            regimes[b] = "dominated"
        elif in_plateau:
            regimes[b] = "throughput_plateau"
        else:
            regimes[b] = "latency_tradeoff"

    # Prefer knee among non-degraded points; fallback to global knee.
    non_degraded = [r for r in ordered if int(r["budget"]) not in set(degraded)]
    rec_pt = knee_point(non_degraded or ordered, objectives=DEFAULT_OBJECTIVES)

    tok_opt = max(ordered, key=lambda r: float(r["tok_s"]))
    ttft_opt = min(ordered, key=lambda r: float(r["ttft_ms"]))
    tpot_opt = min(ordered, key=lambda r: float(r["tpot_ms"]))

    return dict(
        pareto=dom,
        regimes=regimes,
        degraded_budgets=degraded,
        plateau_budgets=plateau,
        throughput_optimal=int(tok_opt["budget"]),
        ttft_optimal=int(ttft_opt["budget"]),
        tpot_optimal=int(tpot_opt["budget"]),
        recommended_budget=int(rec_pt["budget"]) if rec_pt is not None else None,
        aclgraph_min_budget=aclgraph_min_budget,
    )
