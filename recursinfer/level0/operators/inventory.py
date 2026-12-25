"""Count all observed specifications in a profiler window without creating queue tasks."""

from argparse import ArgumentParser
from pathlib import Path

from ...records import check
from .cases import Archive, specifications


def inventory(root, files, op, window, phase):
    check(not root.exists(), "Use a new inventory directory")
    archive = Archive(root)
    seen = set()
    for rank, path in files:
        check(rank not in seen, "Duplicate rank")
        seen.add(rank)
        rows = list(specifications(path, op))
        check(rows, f"No matching operator on rank {rank}")
        for spec, formats, count in rows:
            archive.record(window, spec, formats=formats, phase=phase, rank=rank, count=count)
    check(archive.entries, "No matching operator")
    archive.flush()
    return archive.coverage()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--op", required=True)
    parser.add_argument("--window", required=True)
    parser.add_argument("--phase", required=True)
    parser.add_argument("--rank-file", action="append", nargs=2, required=True)
    args = parser.parse_args()
    files = [(int(rank), Path(path)) for rank, path in args.rank_file]
    print(inventory(args.root, files, args.op, args.window, args.phase))
