"""Order and admit requests within the capacity reported by the KV component."""

from math import ceil

from ..kv.capacity import peak_blocks
from ..kv.forecast import estimate
from .hybrid_guard import to_group_specs

try:
    from ..kv.retention import shared_peak_blocks as _shared_peak_blocks
except ImportError:
    _shared_peak_blocks = None


def _project_prefix_groups(prefix_groups, active_row_indices):
    """Remap row-indexed prefix_groups to positions inside ``active``."""
    pos = {row_idx: i for i, row_idx in enumerate(active_row_indices)}
    projected = []
    for pfx_tokens, members in prefix_groups:
        mapped = tuple(pos[m] for m in members if m in pos)
        if len(mapped) >= 2:
            projected.append((pfx_tokens, mapped))
    return projected


def _projected_peak(active, sizes, active_row_indices, prefix_groups=None, cow_guard=0):
    if _shared_peak_blocks is not None and (prefix_groups is not None or cow_guard > 0):
        groups = (
            _project_prefix_groups(prefix_groups, active_row_indices)
            if prefix_groups
            else None
        )
        return _shared_peak_blocks(
            active, to_group_specs(sizes), prefix_groups=groups, cow_guard=cow_guard
        )
    return peak_blocks(active, sizes) + max(0, int(cow_guard))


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
    active_rows = list(range(n))
    free = snapshot["budget"] - sum(max(1, r[0] - r[1]) for r in live)
    cap = snapshot["cap"] - snapshot["guard"]
    prefix_groups = snapshot.get("prefix_groups")
    cow_guard = int(snapshot.get("cow_guard", 0))
    allowed = []
    skipped = []
    for j in order:
        r = pending[j]
        # Fill spare budget with whole prompts. Allow a single oversized first
        # prompt to make progress, and never bypass a protected queue head.
        if (
            whole
            and r[0] - r[1] > free
            and (
                allowed or (live and r[0] - r[1] <= room and not (j == 0 and snapshot["protected"]))
            )
        ):
            skipped.append(j)
            continue
        extra = ceil(max(0, r[0] - r[1] - free) / max(1, room))
        proposed = active + [(r[0], predictions[n + j]["p90"] + extra)]
        proposed_rows = active_rows + [n + j]
        peak = _projected_peak(proposed, sizes, proposed_rows, prefix_groups, cow_guard)
        if free > 0 and len(proposed) <= snapshot["slots"] and peak <= cap:
            active = proposed
            active_rows = proposed_rows
            allowed.append(j)
            free -= max(1, r[0] - r[1])
        else:
            skipped.append(j)
            if j == 0 and snapshot["protected"]:
                skipped.extend(k for k in order if k not in allowed and k not in skipped)
                break
    final_peak = _projected_peak(active, sizes, active_rows, prefix_groups, cow_guard)
    plan = dict(admit=len(allowed), peak=final_peak)
    if not live and not allowed:
        # Avoid deadlock when even one job cannot be certified. Leave the native checks on.
        return dict(plan=None, order=list(range(len(pending))), predictions=predictions)
    return dict(plan=plan, order=allowed + skipped, predictions=predictions)
