"""Translate a policy to per-step limits without changing the launch envelope."""


def scheduling_limits(policy, running, capacity):
    """Preserve live requests and apply the configured token and KV limits."""
    return dict(
        seqs=max(running, policy["seqs"]),
        budget=policy["budget"],
        watermark=int(capacity * policy["reserve"]),
        triggered=False,
    )
