"""Conditional remaining generation length and lifetime estimates."""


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
