"""Offline TP2 selection for a drained batch. Native is the default for every graph."""

from ...records import check
from .policy import recommend


def select(policies, *, topology, width, lengths, budget, ready, recent_changes):
    """Return a version name, never an executable or an instruction to change dependencies."""
    check(
        type(width) is int
        and len(lengths) == width > 0
        and all(type(x) is int and x > 0 for x in lengths)
        and type(recent_changes) is int
        and recent_changes >= 0,
        "Invalid load",
    )
    prompt = lengths[0] if len(set(lengths)) == 1 else -1
    reports = {}
    eligible = []
    for item in policies:
        name = item["version"]
        check(name and name != "native" and name not in reports, "Invalid graph version")
        result = recommend(
            item,
            topology=topology,
            phase="decode",
            graph=width,
            scheduled=width,
            prompt=prompt,
            budget=budget,
            ready=ready.get(name, ()),
            recent_changes=recent_changes,
        )
        if result["choice"] != "native":
            check(
                result["choice"] == "early" and result["estimate"]["net_ms"] > 0,
                "Invalid recommendation",
            )
            eligible.append((result["estimate"]["net_ms"], name))
        reports[name] = result["reasons"]
    return {"choice": max(eligible)[1] if eligible else "native", "reports": reports}
