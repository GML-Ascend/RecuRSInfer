"""Estimate remaining output lengths and plan admission within KV capacity."""

from functools import lru_cache
from math import ceil


@lru_cache(maxsize=8192)
def blocks(sizes, n):
    return sum((n + b - 1) // b for b in sizes)


def probability(samples, prob, limit):
    """Product-limit quantile. Remaining survival mass is assigned to the public cap."""
    risk = len(samples)
    survival = 1.0
    for value in sorted(set(t for t, c in samples)):
        if value >= limit:
            return limit
        group = [c for t, c in samples if t == value]
        survival *= 1 - (len(group) - sum(group)) / risk
        if 1.0 - survival + 1e-12 >= prob:
            return value
        risk -= len(group)
    return limit


def remaining(slope, residuals, prompt, done, limit):
    """Condition the residual distribution on the request still being active."""
    offset = slope * prompt
    samples = []
    for residual, censored in residuals:
        length = max(2, round(offset + residual))
        if length > done:
            samples.append((length - done, censored))
    cap = max(1, limit - done)
    return probability(samples, 0.5, cap), probability(samples, 0.9, cap), len(samples)


def estimate(model, prompt, done, limit):
    mid, upper, support = remaining(model["slope"], model["residuals"], prompt, done, limit)
    return dict(
        p50=mid,
        p90=upper,
        support=support,
        service50_ms=round(model["decode_ms"] * mid),
        service90_ms=round(model["decode90_ms"] * upper),
    )


def peak_blocks(active, sizes):
    """Check all release boundaries, including the final occupied step.
    Within a fixed active set the occupied block count only grows.
    """
    return max(
        (
            sum(blocks(sizes, n + t - 1) for n, end in active if end >= t)
            for t in {e for _, e in active}
        ),
        default=0,
    )


def optimize(snapshot, model, estimator=estimate, priority=None, whole=False):
    live, pending = snapshot["live"], snapshot["pending"]
    sizes = tuple(snapshot["sizes"])
    n = len(live)
    rows = live + pending
    predictions = [estimator(model, r[3], r[4], r[2] + r[4]) for r in rows]
    if priority is not None:
        order = priority()
    else:
        # Long jobs already decoding count towards the learned number of anchors.
        longest = sorted(range(len(rows)), key=lambda j: -predictions[j]["service50_ms"])[
            : model["anchors"]
        ]
        pin = [j - n for j in longest if j >= n]
        order = pin + sorted(
            (j for j in range(len(pending)) if j not in pin),
            key=lambda j: (predictions[j + n]["service50_ms"], -snapshot["ages"][j]),
        )
    if order and snapshot["protected"]:
        order.remove(0)
        order.insert(0, 0)
    # Earliest possible growth is one token per tick. Prefill is charged up front.
    # Add time for any carry-over prompt chunk. No further arrivals enter
    # this forecast until the scheduler replans from actual progress.
    room = snapshot["budget"] - snapshot["slots"]
    lag = sum(max(0, r[0] - r[1] - 1) for r in live) // max(1, room)
    active = [(r[0], predictions[j]["p90"] + lag) for j, r in enumerate(live)]
    free = snapshot["budget"] - sum(max(1, r[0] - r[1]) for r in live)
    cap = snapshot["cap"] - snapshot["guard"]
    allowed = []
    skipped = []
    for j in order:
        r = pending[j]
        # Fill spare budget with whole prompts. Allow a single oversized first
        # prompt to make progress, and never bypass a protected queue head.
        if (
            whole
            and r[0] - r[1] > free
            and (allowed or (live and r[0] - r[1] <= room and not (j == 0 and snapshot["protected"])))
        ):
            skipped.append(j)
            continue
        extra = ceil(max(0, r[0] - r[1] - free) / max(1, room))
        proposed = active + [(r[0], predictions[n + j]["p90"] + extra)]
        if free > 0 and len(proposed) <= snapshot["slots"] and peak_blocks(proposed, sizes) <= cap:
            active = proposed
            allowed.append(j)
            free -= max(1, r[0] - r[1])
        else:
            skipped.append(j)
            if j == 0 and snapshot["protected"]:
                skipped.extend(k for k in order if k not in allowed and k not in skipped)
                break
    plan = dict(admit=len(allowed), peak=peak_blocks(active, sizes))
    if not live and not allowed:
        # Avoid deadlock when even one job cannot be certified. Leave the native checks on.
        return dict(plan=None, order=list(range(len(pending))), predictions=predictions)
    return dict(plan=plan, order=allowed + skipped, predictions=predictions)
