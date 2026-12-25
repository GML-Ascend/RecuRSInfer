"""Quality and goodput gates for paired operator replays."""

from statistics import median


def compatible(test, control):
    return (
        test["trace_hash"] == control["trace_hash"]
        and test["output_hash"] == control["output_hash"]
        and test.get("policy") == control.get("policy")
        and test["correct"] == test["total"] == control["correct"] == control["total"] > 0
        and 0 <= control["peak_kv"] <= 1
        and 0 <= test["peak_kv"] <= 1
    )


def gate(pairs, floor, jitter):
    if not pairs or not all(compatible(b, a) for a, b in pairs):
        return False, "trace, quality or cache check failed"
    improvements = [b["goodput"] - a["goodput"] for a, b in pairs]
    ref = median(a["goodput"] for a, _ in pairs)
    threshold = max(floor * ref, jitter)
    if median(improvements) <= threshold or sum(g > 0 for g in improvements) <= len(pairs) / 2:
        return False, "gain below noise or inconsistent"
    return True, "held-out majority and median gain passed"
