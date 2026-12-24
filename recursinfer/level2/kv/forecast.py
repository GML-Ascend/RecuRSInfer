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


def effective_prefill_tokens(prompt_tokens, cached_tokens=0):
    """Uncached prefill work remaining after prefix cache hit (at least 1 token for last-token logits)."""
    if prompt_tokens <= 0:
        return 0
    cached = max(0, min(cached_tokens, prompt_tokens - 1))
    return prompt_tokens - cached


def tail_guarded_remaining(slope, residuals, prompt, done, limit, fallback_horizon=256):
    """Like `remaining`, but avoids collapsing to full `limit - done` when support == 0.

    On long reasoning chains (e.g. AIME/GPQA) where `done` exceeds every historical sample
    in the rolling window, `remaining()` returns `limit - done` (up to 8k+ tokens), which
    can stall admission. Bounding the zero-support fallback by `fallback_horizon` keeps
    peak_blocks realistic while still reserving safety headroom.
    """
    mid, upper, support = remaining(slope, residuals, prompt, done, limit)
    if support > 0:
        return mid, upper, support
    cap = max(1, limit - done)
    guarded_mid = min(cap, max(1, fallback_horizon // 2))
    guarded_upper = min(cap, max(1, fallback_horizon))
    return guarded_mid, guarded_upper, 0
