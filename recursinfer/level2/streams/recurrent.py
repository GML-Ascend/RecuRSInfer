"""Find repeatable wait neighborhoods for offline review, never remove dependencies."""

from math import isfinite

from ...records import check


def recurrent(reports, *, occurrences):
    """Require one unambiguous site per TP rank and recording for each retained edge."""
    check(
        len(reports) >= 2 and type(occurrences) is int and occurrences > 0,
        "Multiple recordings required",
    )
    observed = set()
    tables = []
    for report in reports:
        check(
            all(report[k] == reports[0][k] for k in ("topology", "phase", "graph_size"))
            and report["phase"] == "decode",
            "Incompatible captures",
        )
        ranks = report["ranks"]
        check([r["rank"] for r in ranks] == [0, 1], "Incomplete TP2 evidence")
        for rank in ranks:
            source = rank["source_sha256"]
            check(source and source not in observed, "Repeated trace")
            observed.add(source)
            table = {}
            for site in rank["sites"]:
                edge = site["before"], site["after"]
                if site["tied"] or not all(edge) or site["count"] != occurrences:
                    continue
                value = site["median_us"]
                check(isfinite(value) and value >= 0, "Bad wait duration")
                table[edge] = None if edge in table else value
            tables.append(table)
    result = []
    for edge in set.intersection(*(set(t) for t in tables)):
        medians = [t[edge] for t in tables]
        if None not in medians and min(medians) > 0:
            result.append(
                {
                    "before": edge[0],
                    "after": edge[1],
                    "medians_us": medians,
                    "floor_us": min(medians),
                    "requires_dependency_review": True,
                }
            )
    return sorted(result, key=lambda x: (-x["floor_us"], x["before"], x["after"]))
