"""Step-boundary rehearsal for two preloaded identical TP2 graphs. Never approves an artifact."""

from dataclasses import dataclass

from ...records import check


@dataclass(frozen=True)
class IdentityState:
    epoch: int = 0
    slot: int = 0


def decide(votes, *, now_ns):
    """All ranks use the same gathered votes and the coordinator's clock."""
    check(len(votes) == 2 and [v["rank"] for v in votes] == [0, 1], "Incomplete TP2 vote")
    first, second = votes
    for key in ("session", "step", "epoch", "slot", "size"):
        check(first[key] == second[key], f"Inconsistent live {key}")
    current = IdentityState(first["epoch"], first["slot"])
    check(
        current.slot in (0, 1) and current.epoch >= 0 and first["size"] in (1, 8, 16),
        "Invalid live state",
    )
    check(all(v["active"] == current.slot for v in votes), "Graph diverged after commit")
    cmd = first["command"]
    if cmd is None:
        return current, "hold"
    if not isinstance(cmd, dict) or not all(
        type(cmd.get(k)) is int for k in ("epoch", "slot", "size", "issued_ns", "expires_ns")
    ):
        return current, "malformed"
    if cmd.get("session") != first["session"]:
        return current, "wrong_session"
    if cmd["epoch"] != current.epoch + 1:
        return current, "stale_epoch"
    if not cmd["issued_ns"] <= now_ns < cmd["expires_ns"]:
        return current, "expired"
    if cmd["size"] != first["size"] or cmd["slot"] != 1 - current.slot:
        return current, "wrong_target"
    if not all(v["ready"] is True for v in votes):
        return current, "not_ready"
    return IdentityState(cmd["epoch"], cmd["slot"]), "prepare"


def transition(votes, *, now_ns, synchronize, gather):
    """Keep the current slot if either old graph cannot be drained before commit."""
    selected, reason = decide(votes, now_ns=now_ns)
    if reason != "prepare":
        return selected, reason
    responses = gather(synchronize())
    check(len(responses) == 2, "Missing commit response")
    if not all(x is True for x in responses):
        return IdentityState(votes[0]["epoch"], votes[0]["slot"]), "prepare_failed"
    return selected, "commit"
