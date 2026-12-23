"""Automatic migration tool: HF checkpoint -> Qwen4Exp view -> serve -> accuracy gates.

Exit code 0 only when every executed gate passes; 2 otherwise.
"""

import json
import os
import sys
from argparse import ArgumentParser
from pathlib import Path
from urllib.request import urlopen

from ...records import check
from ...runtime import graph_env, service
from ...stage_qwen4 import stage
from . import accuracy
from .plan import plan as make_plan, write

REPO = Path(__file__).resolve().parents[3]


def prepare(source, view):
    """Create the Qwen4Exp view and verify its structure (gate G0)."""
    source, view = Path(source).resolve(), Path(view)
    check((source / "config.json").is_file(), f"Missing config.json under {source}")
    if view.exists():
        raise ValueError(f"Target view already exists: {view}")
    stage(source, view)
    config = json.loads((view / "config.json").read_text())
    check(config["architectures"][0] == "Qwen4ExpForConditionalGeneration", "Unexpected architecture")
    index = json.loads((view / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    check(bool(shards) and all((view / s).is_file() for s in shards), "Incomplete model shards")
    check((view / "tokenizer-compat" / "tokenizer.json").is_file(), "Missing tokenizer-compat")
    return dict(source=str(source), view=str(view), shards=len(shards))


def models(url):
    with urlopen(url.rstrip("/") + "/models", timeout=10) as resp:
        return json.loads(resp.read().decode())


def _gates(info, models, metrics):
    """Assemble the gate block from the staged view, served models and scores."""
    g2 = accuracy.gates(metrics)
    return dict(
        G0=dict(passed=True, **info),
        G1=dict(passed=True, models=models),
        G2=dict(passed=all(v for v in g2.values() if v is not None), **metrics, checks=g2),
        G3=dict(passed=None, reference="unavailable"),
    )


def parity_gate(primary_rows, second_rows, plan, copy_exact=None):
    """G4: cross-plan parity on the same 256 tasks (bitwise identical or non-inferior)."""
    parity = accuracy.paired(primary_rows, second_rows)
    parity.update(
        passed=bool(parity["identical"] or parity["non_inferior"]),
        plan=plan,
        copy_exact=copy_exact,
    )
    return parity


def serve_and_score(work, view, devices, spec, port, tasks, workers):
    """Run one plan on the staged view and score the accuracy tasks."""
    os.environ["RSI_PLAN"] = spec
    env = graph_env(work, view, devices, port, True, blocks=48, memory_fraction="0.78")
    env["RSI_QWEN4"] = "1"
    with service(["bash", str(REPO / "serve.sh")], env, work / "server.log", timeout=3600):
        base = f"http://127.0.0.1:{port}/v1"
        served = models(base)
        rows = accuracy.evaluate(base + "/completions", tasks, workers=workers)
    return dict(models=served, rows=rows, metrics=accuracy.score(rows))


def run(root, source, devices="0,1", plan="tp2", port=18861, limit=None, workers=8, parity_plan=None):
    root = Path(root)
    check(not root.exists(), f"Choose a fresh work directory: {root}")
    root.mkdir(parents=True)
    info = prepare(source, root / "model")
    plan_obj = make_plan(plan, devices)
    write(root / "parallel_plan.json", plan_obj)
    tasks = accuracy.tasks()
    if limit:
        tasks = tasks[:limit]
    primary = serve_and_score(root, root / "model", devices, plan, port, tasks, workers)
    metrics = primary["metrics"]
    gates = _gates(info, primary["models"], metrics)
    report = dict(
        model=info,
        plan=plan_obj.describe(),
        port=port,
        restricted=bool(limit),
        gates=gates,
        samples=[dict(id=r["id"], kind=r["kind"], ok=r["text"].strip() == r["answer"]) for r in primary["rows"]],
    )
    if parity_plan:
        other = make_plan(parity_plan, devices)
        work = root / ("parity-" + parity_plan)
        work.mkdir()
        write(work / "parallel_plan.json", other)
        second = serve_and_score(work, root / "model", devices, parity_plan, port + 1, tasks, workers)
        report["gates"]["G4"] = parity_gate(
            primary["rows"], second["rows"], parity_plan, copy_exact=second["metrics"]["copy_exact"]
        )
    report["passed"] = all(g["passed"] for g in report["gates"].values() if g["passed"] is not None)
    (root / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(
        "G2 copy_exact=%.4f token_agreement=%s -> %s"
        % (
            metrics["copy_exact"] if metrics["copy_exact"] is not None else -1,
            "n/a" if metrics["token_agreement"] is None else "%.4f" % metrics["token_agreement"],
            "PASS" if report["passed"] else "FAIL",
        ),
        flush=True,
    )
    if parity_plan:
        g4 = report["gates"]["G4"]
        print(
            "G4 %s: identical=%s non_inferior=%s (same tokens %d/%d, delta_acc %+.2fpp, "
            "discordant %d/%d, McNemar p=%.3f) -> %s"
            % (
                parity_plan,
                g4["identical"],
                g4["non_inferior"],
                g4["exact_requests"],
                g4["requests"],
                g4["delta_pp"] if g4["delta_pp"] is not None else 0.0,
                g4["discordant_base_only"],
                g4["discordant_cand_only"],
                g4["mcnemar_p"],
                "PASS" if g4["passed"] else "FAIL",
            ),
            flush=True,
        )
    return report


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--plan", default="tp2")
    parser.add_argument("--parity-plan", default=None)
    parser.add_argument("--port", type=int, default=18861)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    report = run(
        args.work,
        args.model,
        devices=args.devices,
        plan=args.plan,
        port=args.port,
        limit=args.limit,
        parity_plan=args.parity_plan,
    )
    sys.exit(0 if report["passed"] else 2)


if __name__ == "__main__":
    main()