"""Translate a policy to per-step limits without changing the launch envelope."""

# Verified on Ascend 910C Qwen4-35B-A3B FULL_DECODE_ONLY ACLGraph (PR #6):
# shrinking max_num_batched_tokens below 4096 increases eager mixed-batch steps
# and degrades both throughput and decode TPOT.
ACLGRAPH_MIN_BUDGET = 4096


def scheduling_limits(policy, running, capacity, kv_hint=None, budget_floor=None):
    """Preserve live requests and apply the configured token and KV limits.

    When ``kv_hint`` (from ``KVPrefixController.scheduling_limits_hint()``) is
    provided, merges its dynamic zero-preemption watermark and critical KV / LES
    ``expert_miss_rate`` prefill-throttling signal without exceeding the launch
    envelope. When ``budget_floor`` is set, prevents dynamic tightening below
    ``min(policy["budget"], budget_floor)``.
    """
    policy_budget = int(policy["budget"])
    seqs = max(running, policy["seqs"])
    budget = policy_budget
    base_watermark = int(capacity * policy["reserve"])
    watermark = base_watermark

    if kv_hint is None:
        if budget_floor is not None:
            floor = min(policy_budget, max(1, int(budget_floor)))
            budget = max(budget, floor)
        return dict(
            seqs=seqs,
            budget=budget,
            watermark=watermark,
            triggered=False,
        )

    hint_wm = int(kv_hint.get("watermark", 0))
    if hint_wm > watermark:
        watermark = min(int(capacity), hint_wm)

    throttle = bool(kv_hint.get("throttle_prefill", False))
    if throttle:
        # Under critical KV or LES expert-miss pressure, halt new prefill admissions
        # while protecting already-running decodes.
        seqs = max(1, int(running))
    elif "seqs" in kv_hint:
        seqs = min(seqs, max(int(running), int(kv_hint["seqs"])))

    if "budget" in kv_hint:
        budget = min(budget, max(1, int(kv_hint["budget"])))

    if budget_floor is not None:
        floor = min(policy_budget, max(1, int(budget_floor)))
        budget = max(budget, floor)

    triggered = bool(kv_hint.get("triggered", False)) or throttle or watermark > base_watermark
    out = dict(
        seqs=seqs,
        budget=budget,
        watermark=watermark,
        triggered=triggered,
    )
    if "throttle_prefill" in kv_hint:
        out["throttle_prefill"] = throttle
    if "pressure" in kv_hint:
        out["pressure"] = kv_hint["pressure"]
    if "expert_miss_rate" in kv_hint:
        out["expert_miss_rate"] = float(kv_hint["expert_miss_rate"])
    return out
