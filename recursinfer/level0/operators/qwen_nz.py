"""Opt-in TP2 GMM2 NZ candidate replay. No deployment or untrusted artifacts."""

import os
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from ...records import check, read
from ...replay import save
from .qwen import counts_for, weight
from .qwen_batch import batch_rows, validate_call


def pack(w):
    """Use fresh base storage even for a contiguous view of a differently shaped tensor."""
    import torch
    import torch_npu

    check(
        tuple(w.shape) == (256, 256, 2048)
        and w.dtype == torch.bfloat16
        and w.is_contiguous()
        and int(torch_npu.get_npu_format(w)) == 2,
        "Expected ND TP2 GMM2 weights",
    )
    dense = torch.empty(tuple(w.shape), device=w.device, dtype=w.dtype)
    dense.copy_(w.detach())
    packed = torch_npu.npu_format_cast(dense, 29)
    check(
        int(torch_npu.get_npu_format(packed)) == 29
        and torch.equal(torch_npu.npu_format_cast(packed, 2).cpu(), w.detach().cpu()),
        "NZ roundtrip failed",
    )
    return packed


def timing(pair, repeat=40):
    import torch

    def measure(fn):
        start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
        start.record()
        for _ in range(repeat):
            fn()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) * 1000 / repeat

    for fn in pair:
        for _ in range(5):
            fn()
    return [
        {key: measure(pair[i]) for i, key in order}
        for order in [[(0, "nd"), (1, "nz")], [(1, "nz"), (0, "nd")]] * 3
    ]


def graph_timing(pair, ref):
    import torch

    graphs = []
    for fn in pair:
        for _ in range(4):
            fn()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            outputs = [fn() for _ in range(16)]
        graph.replay()
        torch.npu.synchronize()
        check(all(torch.equal(out.cpu(), ref) for out in outputs), "Graph output mismatch")
        graphs.append((graph, outputs))
    samples = timing([g.replay for g, _ in graphs], repeat=8)
    return [{k: v / 16 for k, v in row.items()} for row in samples]


def run(source, model, root, windows, graph=False):
    import torch
    import torch_npu
    from safetensors.torch import load_file

    check(os.getenv("ASCEND_RT_VISIBLE_DEVICES", "").isdecimal(), "Select one logical device")
    check(len(windows) == len(set(windows)) > 0, "Supply distinct windows")
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    index = read(model / "model.safetensors.index.json")["weight_map"]
    rows = {name: batch_rows(read(source / name / "batch.json"))[1] for name in windows}
    calls = {
        (name, r): read(source / name / f"rank{r}" / "calls.json")
        for name in windows
        for r in (0, 1)
    }
    records = []
    for layer in range(40):
        routes = {}
        for rank in (0, 1):
            _, w = weight(model, index, layer, 2, tp=2, rank=rank)
            nd = w.npu()
            nz = pack(nd)
            for name in windows:
                i = 81 + 2 * layer
                call = calls[name, rank][i]
                validate_call(call, i, rows[name])
                data = load_file(source / name / f"rank{rank}" / f"{i}.safetensors")
                counts = counts_for(data["gl"], call["kind"], rows[name])
                check(routes.setdefault(name, counts) == counts, "Routing mismatch")
                x, gl = data["x"].npu(), data["gl"].npu()

                def launch(w, packed, *, x=x, gl=gl, kind=call["kind"]):
                    return torch_npu.npu_grouped_matmul(
                        x=[x],
                        weight=[w],
                        bias=None,
                        split_item=2,
                        group_type=0,
                        group_list=gl,
                        group_list_type=kind,
                        **({"tuning_config": [min(16, x.shape[0])]} if packed else {}),
                    )[0]

                pair = (lambda fn=launch, w=nd: fn(w, False), lambda fn=launch, w=nz: fn(w, True))
                ref, test = [fn().cpu() for fn in pair]
                check(torch.equal(ref, data["y"]) and torch.isfinite(ref).all(), "Reference drift")
                ok = torch.equal(ref, test)
                record = {
                    "window": name,
                    "rank": rank,
                    "layer": layer,
                    "rows": rows[name],
                    "equal": ok,
                    "max_abs": float((ref.float() - test.float()).abs().max()),
                }
                if ok and layer in (0, 9, 19, 29, 39):
                    record["pairs_us"] = graph_timing(pair, ref) if graph else timing(pair)
                records.append(record)
        if layer % 5 == 0:
            print("layer", layer, "cases", len(records), flush=True)
    save(root / "cases.json", records)
    summary = {}
    for name in windows:
        cases = [x for x in records if x["window"] == name]
        pairs = [p for c in cases for p in c.get("pairs_us", [])]
        summary[name] = {
            "cases": len(cases),
            "equal": sum(x["equal"] for x in cases),
            "max_abs": max(x["max_abs"] for x in cases),
            "pairs": len(pairs),
            "nd_us": median(p["nd"] for p in pairs) if pairs else None,
            "nz_us": median(p["nz"] for p in pairs) if pairs else None,
            "median_ratio": median(p["nd"] / p["nz"] for p in pairs) if pairs else None,
            "wins": sum(p["nd"] > p["nz"] for p in pairs),
        }
    save(root / "summary.json", summary)
    print(summary)
    check(all(x["equal"] for x in records), "Candidate mismatch")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("source", "root", "model"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--windows", nargs="+", default=["b1", "b16", "b64"])
    import torch

    torch.npu.config.allow_internal_format = True
    run(**vars(parser.parse_args()))
