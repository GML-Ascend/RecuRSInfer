"""Compare the same first-token logits in full Prefill observations on both TP ranks."""

from argparse import ArgumentParser
from pathlib import Path

from .records import check, read
from .replay import digest, save


def locate(metadata, prompt):
    """Resolve actual worker packing without assuming client order or unique lengths."""
    lengths = metadata["lengths"]
    ids = metadata["input_ids"]
    positions = metadata["positions"]
    check(
        prompt
        and all(type(n) is int and n > 0 for n in lengths)
        and len(ids) == len(positions) == sum(lengths),
        "Invalid packing",
    )
    start = 0
    matches = []
    for i, n in enumerate(lengths):
        end = start + n
        if ids[start:end] == prompt:
            check(positions[start:end] == list(range(n)), "Not a full Prefill")
            matches.append((i, end - 1))
        start = end
    check(len(matches) == 1, "Missing or ambiguous prompt")
    return matches[0]


def read_target(folder, prompt):
    import numpy as np

    result = []
    for rank in (0, 1):
        path = folder / f"rank{rank}"
        meta = read(path / "metadata.json")
        check(meta["rank"] == rank, "Rank mismatch")
        i, last = locate(meta, prompt)
        scores = np.load(path / "logits.npy", allow_pickle=False)
        check(
            scores.ndim == 2
            and scores.shape[0] == len(meta["lengths"])
            and scores.shape[1] >= 2
            and scores.dtype.kind == "f"
            and np.isfinite(scores[i]).all(),
            "Invalid logits",
        )
        result.append((i, last, scores[i]))
    check(
        result[0][:2] == result[1][:2] and np.array_equal(result[0][2], result[1][2]),
        "Rank disagreement",
    )
    return result[0]


def compare(reference, trial):
    import numpy as np

    meta = read(reference / "rank0/metadata.json")
    check(len(meta["lengths"]) == 1, "Expected a solo reference")
    prompt = meta["input_ids"]
    _, _, a = read_target(reference, prompt)
    i, last, b = read_target(trial, prompt)
    check(a.shape == b.shape, "Vocabulary mismatch")
    left, right = int(a.argmax()), int(b.argmax())

    def scores(x):
        return {
            "top1": int(x.argmax()),
            "margin": float(x.max() - np.partition(x, -2)[-2]),
            "reference_score": float(x[left]),
            "trial_score": float(x[right]),
        }

    return {
        "prompt_hash": digest(prompt),
        "tokens": len(prompt),
        "worker_row": i,
        "last_flat_index": last,
        "reference": scores(a),
        "trial": scores(b),
        "changed": left != right,
        "max_abs": float(np.abs(a.astype(float) - b).max()),
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("trials", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check(not args.output.exists(), "Report exists")
    save(args.output, [{"trial_name": p.name, **compare(args.reference, p)} for p in args.trials])
