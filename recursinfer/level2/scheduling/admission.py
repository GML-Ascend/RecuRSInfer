"""Order and admit requests within the capacity reported by the KV component."""

from math import ceil

from ..kv.capacity import peak_blocks
from ..kv.forecast import estimate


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
            and (
                allowed or (live and r[0] - r[1] <= room and not (j == 0 and snapshot["protected"]))
            )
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
