"""Rank-local wait sites and Qwen4 shared-expert merge timing in Insight exports."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from ...records import check, read
from ...replay import percentile, save
from .timeline import hardware

WAIT = "EVENT WAIT"
RECORD = "EVENT RECORD"


def distribution(ns):
    return {
        "count": len(ns),
        "total_us": sum(ns) / 1000,
        "median_us": median(ns) / 1000,
        "p95_us": percentile(ns) / 1000,
    }


def scan(rows, summary):
    lanes = defaultdict(list)
    names = Counter()
    for r in rows:
        start, duration = int(r["start_ns"]), int(r["duration_ns"])
        check(start >= 0 and duration >= 0 and r["stream"] and r["name"], "Malformed slice")
        names[r["name"]] += 1
        lanes[r["stream"]].append((start, start + duration, r["name"], r["type"]))
    check(
        0 < names.total() == summary["source_slices"] == summary["insight_slices"]
        and dict(names) == summary["hardware"],
        "Incomplete Insight export",
    )
    sites = defaultdict(list)
    for stream, events in lanes.items():
        events.sort(key=lambda r: r[0])
        for i, (start, end, _, kind) in enumerate(events):
            if kind != WAIT:
                continue
            prev = events[i - 1] if i else None
            nxt = events[i + 1] if i + 1 < len(events) else None
            ambiguous = any(e and e[0] == start for e in (prev, nxt))
            before, after = (None, None) if ambiguous else (prev and prev[2], nxt and nxt[2])
            sites[stream, before, after, ambiguous].append(end - start)
    result = [
        dict(stream=s, before=b, after=a, tied=t, **distribution(v))
        for (s, b, a, t), v in sites.items()
    ]
    return lanes, sorted(result, key=lambda x: -x["total_us"])


def flag_asymmetry(ranks):
    """Stream numbers are process-local. Compare neighborhoods across ranks."""
    sites = defaultdict(lambda: defaultdict(float))
    for r in ranks:
        for site in r["sites"]:
            if not site["tied"]:
                sites[site["before"], site["after"]][r["rank"]] += site["total_us"]
    flags = []
    for (before, after), totals in sites.items():
        if len(totals) != len(ranks) or max(totals.values()) > 2 * min(totals.values()):
            flags.append(
                {
                    "before": before,
                    "after": after,
                    "total_us": dict(totals),
                    "reason": "missing_peer" if len(totals) != len(ranks) else "over_2x_total",
                }
            )
    return flags


def shared_windows(lanes, *, expected, tp_only):
    """Match both branches in layer order. Reject other kernel layouts."""
    aux = []
    main = []
    for stream, events in lanes.items():
        # Very short event records may be absent in the export. Use the last
        # producing kernel finish as the anchor, never a synthetic event timestamp.
        events = [x for x in events if x[3] != RECORD and not x[2].startswith("sk_")]
        for i, e in enumerate(events):
            if e[2] != "SwiGlu" or not i:
                continue
            if events[i - 1][3] == WAIT:
                aux.append((stream, events[i - 1 : i + 6]))
            elif events[i - 1][2].startswith("aclnnGroupedMatmul"):
                main.append((stream, events[i - 1 : i + 7]))
    check(
        len(aux) == len(main) == expected > 0
        and len({s for s, _ in aux}) == 1
        and len({s for s, _ in main}) == 1
        and aux[0][0] != main[0][0],
        "Ambiguous SwiGlu streams",
    )
    spans = []
    for (_, a), (_, m) in zip(aux, main):
        check(len(a) >= 6 and len(m) == 8, "Truncated layer")
        waited = a[2][3] == WAIT
        down = 3 if waited else 2
        done = down + 3
        check(
            len(a) > done
            and all(
                a[down + j][2].startswith(name)
                for j, name in enumerate(("aclnnMatmul", "aclnnMatmul", "aclnnSigmoid", "aclnnMul"))
            )
            and m[2][2].startswith("aclnnGroupedMatmul"),
            "Unknown branch layout",
        )
        anchor = m[1][1]
        check(
            anchor <= a[1][0] and (not waited or m[2][1] <= a[down][0]), "Unmatched branch events"
        )
        row = {
            "before": a[0][1] - a[0][0],
            "swiglu": a[1][1] - a[1][0],
            "after": a[2][1] - a[2][0] if waited else 0,
            "after_start": a[2][0] - anchor if waited else a[down][0] - anchor,
            "activation_start": a[1][0] - anchor,
            "down_start": a[down][0] - anchor,
            "down_end": a[down][1] - anchor,
            "down_duration": a[down][1] - a[down][0],
            "shared_ready": a[done][1] - anchor,
            "gmm2": m[2][1] - m[2][0],
        }
        if tp_only:
            check(
                m[5][2] == "MoeTokenUnpermute"
                and m[6][3] == WAIT
                and m[7][2].startswith("aclnnAdd")
                and a[done][1] <= m[7][0],
                "Unverified TP join",
            )
            row.update(
                routed_ready=m[5][1] - anchor,
                merge_wait_start=m[6][0] - anchor,
                merge_wait=m[6][1] - m[6][0],
                merge_start=m[7][0] - anchor,
                merge_end=m[7][1] - anchor,
            )
        spans.append(row)
    return {
        "shared_stream": aux[0][0],
        "main_stream": main[0][0],
        "stats": {k: distribution([r[k] for r in spans]) for k in spans[0]},
        "layer_ns": spans,
    }


def analyze(root, size, *, ep=False):
    info = read(root / f"schedule_b{size}.json")["info"]
    check(
        sorted(x["rank"] for x in info) == [0, 1]
        and all(
            x["sample"] == [size] * 4 and x["schedule"] == [44 * size] + [size] * 8 for x in info
        ),
        "Expected two ranks and four uniform decode steps",
    )
    ranks = []
    for rank in range(2):
        folder = root / "insight" / f"b{size}" / f"rank{rank}"
        meta = read(folder / "summary.json")
        lanes, sites = scan(hardware(folder / "hardware.csv.gz"), meta)
        ranks.append(
            {
                "rank": rank,
                "source_sha256": meta["sha256"],
                "sites": sites,
                "shared": shared_windows(lanes, expected=160, tp_only=not ep),
            }
        )
    return {
        "topology": "TP2+EP" if ep else "TP2",
        "phase": "decode",
        "graph_size": size,
        "ranks": ranks,
        "rank_flags": flag_asymmetry(ranks),
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--ep", action="store_true")
    parser.add_argument("--sizes", nargs="+", type=int, default=[1, 16, 64])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check(not args.output.exists(), "Report exists")
    save(args.output, [analyze(args.root, n, ep=args.ep) for n in args.sizes])
