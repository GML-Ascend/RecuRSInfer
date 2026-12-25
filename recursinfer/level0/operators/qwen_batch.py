"""Replay fixed, two-step Qwen4 eager TP2 batches on a single isolated logical device."""

import os
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from ...records import check, read
from ...replay import save
from .qwen import compare, counts_for, task_for, weight
from .replay import Case


def batch_rows(batch):
    """Reject split, mixed or incomplete waves instead of inferring phases from M."""
    n, width = batch["batch"], batch["width"]
    check(type(n) is int and 1 <= n <= 64 and type(width) is int and width > 1, "Invalid batch")
    check(n * width <= 4096 and batch["stats"] == [[160, 80]] * 2, "Expected two complete steps")
    prompts, outputs = batch["prompts"], batch["outputs"]
    check(
        len(prompts) == len(outputs) == n
        and all(len(p["prompt_token_ids"]) == width for p in prompts)
        and all(len(ids) == 2 for ids in outputs.values()),
        "Incomplete requests",
    )
    return n * width * 8, n * 8


def validate_call(call, index, rows):
    step, slot = divmod(index, 80)
    layer, op = divmod(slot, 2)
    check(
        (call["step"], call["layer"], call["gmm"]) == (step, layer, op + 1)
        and call["kind"] in (0, 1),
        "Unexpected GMM order",
    )
    task = task_for(op + 1, tp=2, rows=rows)
    shapes = task["operator"]["input_shapes"].split(";")
    check(
        [call["x"], call["w"], call["y"]]
        == [list(map(int, s.split(","))) for s in (*shapes[:2], task["operator"]["output_shapes"])],
        "Unexpected TP2 shapes",
    )
    _, k, n = call["w"]
    check(
        call["format"] == [2] * 4 and call["strides"] == [[k, 1], [k * n, n, 1], [1], [n, 1]],
        "Expected contiguous ND tensors",
    )
    return task


def replay(source, model, root, windows):
    import torch
    from safetensors.torch import load_file

    check(os.getenv("ASCEND_RT_VISIBLE_DEVICES", "").isdecimal(), "Select one logical device")
    check(len(set(windows)) == len(windows) > 0, "Invalid windows")
    root.mkdir(parents=True, exist_ok=False, mode=0o700)
    index = read(model / "model.safetensors.index.json")["weight_map"]
    sizes = {name: batch_rows(read(source / name / "batch.json")) for name in windows}
    calls = {}
    for name in windows:
        for rank in range(2):
            records = read(source / name / f"rank{rank}" / "calls.json")
            check(len(records) == 160, "Incomplete GMM trace")
            calls[name, rank] = records
    results = []
    for layer in range(40):
        routes = {}
        for rank in range(2):
            for gmm in (1, 2):
                key, w = weight(model, index, layer, gmm, tp=2, rank=rank)
                probe = w[:, ::32, ::32].clone()
                w = w.npu()
                for name in windows:
                    for step, phase in enumerate(("prefill", "decode")):
                        i = 80 * step + 2 * layer + gmm - 1
                        call = calls[name, rank][i]
                        rows = sizes[name][step]
                        task = validate_call(call, i, rows)
                        data = load_file(source / name / f"rank{rank}" / f"{i}.safetensors")
                        if not step:
                            check(torch.equal(probe, data["probe"]), "Weight probe mismatch")
                        kind = call["kind"]
                        counts = counts_for(data["gl"], kind, rows)
                        check(routes.setdefault((name, step), counts) == counts, "Routing mismatch")
                        inputs = (data["x"], w, None, None, None, None, None, data["gl"])
                        context = f"tp=2;rank={rank};layer={layer};gmm={gmm};group_list_type={kind}"
                        case = Case.capture(task, inputs, data["y"], context=context)
                        result = compare(case, kind, "npu")
                        results.append(
                            dict(
                                window=name,
                                phase=phase,
                                rank=rank,
                                layer=layer,
                                gmm=gmm,
                                rows=rows,
                                weight=key,
                                group_list_type=kind,
                                **result,
                            )
                        )
                        del case, inputs
                del w
        print("layer", layer, "replayed", len(results), flush=True)
    save(root / "results.json", results)
    summary = Counter(r["window"] + "/" + r["phase"] for r in results)
    save(
        root / "summary.json",
        {
            "replayed": dict(summary),
            "max_abs": max(r["max_abs"] for r in results),
            "rejected": sum("rejected" in r for r in results),
        },
    )
    check(not any("rejected" in r for r in results), "Reference output differs")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--windows", nargs="+", default=["b1", "b16", "b64", "long"])
    replay(**vars(p.parse_args()))
