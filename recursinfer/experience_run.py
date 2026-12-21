"""Run the experience-driven controller against native vLLM on matched decode graphs."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfile

from .experience_io import plan, run_graph
from .experience_verify import verify
from .records import check, read
from .replay import save


def commit_experience(out, memory):
    """Verification is required to store samples, not a positive benchmark result."""
    report = verify(out)
    prior = out / "prior.json"
    check(
        (read(memory) if memory.exists() else None) == (read(prior) if prior.exists() else None),
        "Experience changed during the experiment",
    )
    save(out / "verified.json", report)
    save(memory, read(out / "joint/next.json"))
    print("Verified training pairs", report["learned"], "passed adoption", report["passes"])
    return report


def run(out, model, devices, port, episode, rounds, memory, source, incumbent=None, test_batches=12):
    import fcntl

    previous_policy = read(incumbent)["train"] if incumbent else None
    check(not incumbent or (previous_policy and previous_policy["train"] is False), "No locked policy")
    manifest = plan(episode, rounds, previous_policy["digest"] if incumbent else None, test_batches)
    check(1024 <= port <= 65534, "Two consecutive ports required")
    check((source / "decode.json").is_file() and (model / "config.json").is_file(), "Missing inputs")
    memory.parent.mkdir(parents=True, exist_ok=True)
    with memory.with_suffix(".lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir(parents=True, exist_ok=False)
        if memory.exists():
            previous = read(memory)
            check(
                not any(r["seed"] in manifest["train"] for r in previous["bank"]["records"]),
                "Choose a fresh episode number",
            )
            save(out / "prior.json", previous)
        save(out / "plan.json", manifest)
        if incumbent:
            save(out / "incumbent.json", previous_policy)
        copyfile(source / "decode.json", out / "decode.json")
        run_graph(out, model, devices, port, True)
        run_graph(out, model, devices, port + 1, False)
        return commit_experience(out, memory)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--runs", dest="out", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--devices", required=True)
    p.add_argument("--port", type=int, default=18861)
    p.add_argument("--episode", type=int, required=True, help="Use a new number for each run")
    p.add_argument(
        "--rounds", type=int, default=8, help="Training batches per controller, a multiple of four"
    )
    p.add_argument(
        "--test-batches", type=int, default=12, help="Independent batches, a multiple of four"
    )
    p.add_argument(
        "--incumbent", type=Path, help="Previous locked.json to replay on the same test requests"
    )
    p.add_argument("--memory", type=Path, default=Path("runs/experience.json"))
    p.add_argument("--source", type=Path, default=Path("examples"))
    run(**vars(p.parse_args()))
