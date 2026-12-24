"""Reconstruct Qwen4-35B-A3B shards and check historical TP4 rank-zero captures."""

import argparse
import json
import os
from pathlib import Path

from ...records import check, read
from ...replay import digest
from .cases import Archive
from .replay import Case


def task_for(gmm, *, tp=4, rows=512):
    """A local specification only. It cannot produce a queue deployment receipt."""
    check(tp in (2, 4) and gmm in (1, 2), "Unsupported GMM topology")
    check(type(rows) is int and rows > 0 and rows % 8 == 0, "Expected top-8 routing")
    width = 512 // tp
    k, n = {1: (2048, 2 * width), 2: (width, 2048)}[gmm]
    body = {
        "schema": 1,
        "local_only": True,
        "operator": {
            "op": "GroupedMatmul",
            "input_shapes": f"{rows},{k};256,{k},{n};;;;;;256",
            "input_types": "DT_BF16;DT_BF16;FLOAT;UINT64;FLOAT;FLOAT16;FLOAT16;INT64",
            "output_shapes": f"{rows},{n}",
        },
    }
    return dict(body, task_id=digest(body))


def weight(model, index, layer, gmm, *, tp=4, rank=0):
    import torch
    from safetensors import safe_open

    check(tp in (2, 4) and 0 <= rank < tp and gmm in (1, 2), "Invalid shard")
    name = "gate_up_proj" if gmm == 1 else "down_proj"
    key = f"model.language_model.layers.{layer}.mlp.experts.{name}"
    with safe_open(model / index[key], framework="pt", device="cpu") as f:
        raw = f.get_tensor(key)
        start, end = rank * (512 // tp), (rank + 1) * (512 // tp)
        if gmm == 1:
            shard = torch.cat([raw[:, start:end], raw[:, 512 + start : 512 + end]], dim=1)
        else:
            shard = raw[:, :, start:end]
        return key, shard.transpose(1, 2).contiguous()


def counts_for(groups, kind, rows=512):
    import torch

    check(
        kind in (0, 1) and groups.shape == (256,) and groups.dtype == torch.int64,
        "Invalid expert routing",
    )
    counts = groups if kind else torch.diff(groups, prepend=groups.new_zeros(1))
    check(
        counts.min() >= 0 and counts.max() <= rows // 8 and counts.sum() == rows,
        "Invalid group sizes",
    )
    return counts.tolist()


def compare(case, kind, backend):
    """Compare an independent reference without issuing a deployment verdict."""
    import torch

    x, w, *_, groups = case.inputs
    (expected,) = case.expected
    sizes = counts_for(groups, kind, x.shape[0])
    if backend == "npu":
        import torch_npu

        actual = torch_npu.npu_grouped_matmul(
            x=[x.npu()],
            weight=[w.npu()],
            bias=None,
            group_type=0,
            split_item=2,
            group_list=groups.npu(),
            group_list_type=kind,
        )[0].cpu()
    else:
        actual = torch.cat(
            [
                part.float() @ matrix.float()
                for part, matrix in zip(x.split(sizes), w, strict=True)
                if len(part)
            ]
        ).bfloat16()
    check(
        actual.shape == expected.shape
        and expected.dtype == actual.dtype
        and torch.isfinite(actual).all()
        and torch.isfinite(expected).all(),
        "Invalid output",
    )
    diff = (actual.float() - expected.float()).abs()
    result = {
        "backend": backend,
        "different": int(diff.count_nonzero()),
        "max_abs": float(diff.max()),
    }
    if result["different"]:
        result["rejected"] = backend.upper() + " reference differs"
    return result


def audit(source, model, root, layers, backend):
    import torch
    from safetensors import safe_open

    check(not root.exists(), "Use a new archive")
    if backend == "npu":
        check(
            os.getenv("ASCEND_RT_VISIBLE_DEVICES", "").isdecimal(),
            "Select one visible logical device for standalone replay",
        )
    setup = read(source / "setup.json")
    check(
        setup["model"] == "Qwen4-35B-A3B" and setup["tp"] == 4 and setup["mode"] == "capture",
        "Expected Qwen4 TP4 capture",
    )
    index = read(model / "model.safetensors.index.json")["weight_map"]
    archive = Archive(root)
    with safe_open(source / "rank0.safetensors", framework="pt", device="cpu") as f:
        names = set(f.keys())
        for layer in layers:
            routes = {}
            for gmm in (1, 2):
                task = task_for(gmm)
                prefix = f"l{layer}.g{gmm}"
                kind = f.get_tensor(prefix + ".type").item()
                name, w = weight(model, index, layer, gmm)
                check(
                    torch.equal(f.get_tensor(prefix + ".w"), w[:, ::32, ::32]),
                    "Weight probe mismatch",
                )
                context = f"tp=4;rank=0;layer={layer};gmm={gmm};group_list_type={kind};group_type=0;split_item=2"
                for step in range(12):
                    tag = f"{prefix}.s{step}"
                    groups = f.get_tensor(tag + ".gl")
                    counts = counts_for(groups, kind)
                    check(routes.setdefault(step, counts) == counts, "GMM1/GMM2 routing mismatch")
                    options = {
                        "phase": "eager-M512",
                        "rank": 0,
                        "layer": layer,
                        "formats": "logical contiguous CPU",
                        "routing": counts,
                        "step": step,
                    }
                    window = f"rank0-gmm{gmm}"
                    if not {tag + ".x", tag + ".y"} <= names:
                        archive.record(window, task["operator"], **options, reason="routing only")
                        continue
                    args = (f.get_tensor(tag + ".x"), w, None, None, None, None, None, groups)
                    case = Case.capture(task, args, f.get_tensor(tag + ".y"), context=context)
                    key = archive.record(
                        window, task["operator"], case=case, weights={1: name}, **options
                    )
                    del case
                    restored = archive.load(key, task, {name: w}.__getitem__)
                    archive.entries[key]["result"] = compare(restored, kind, backend)
                    del restored
                del w
            archive.flush()
            print("layer", layer, json.dumps(archive.coverage()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--layers", type=int, choices=range(1, 41), default=40)
    parser.add_argument("--backend", choices=("cpu", "npu"), default="cpu")
    args = parser.parse_args()
    audit(args.source, args.model, args.root, range(args.layers), args.backend)
