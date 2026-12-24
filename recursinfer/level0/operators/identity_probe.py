"""Opt-in TP2 identity rehearsal for an isolated Qwen4 test process, never a loader."""

import json
import os
from pathlib import Path
from time import monotonic_ns

from ...records import check
from ...replay import digest, save
from .identity_graph import IdentityState, transition


def install():
    """Called by the local model-loaded test hook, before any graph capture."""
    import torch
    import torch_npu
    from vllm.config.compilation import CUDAGraphMode
    from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager as Manager

    check(
        os.environ.get("RSI_CAPTURE") == "identity-tp2"
        and torch.distributed.get_world_size() == 2
        and not hasattr(Manager, "_identity_test"),
        "Expected fresh TP2 test workers",
    )
    root = Path(os.environ["RSI_RUN"])
    rank = torch.distributed.get_rank()
    capture = Manager.capture
    compute = torch_npu.npu_grouped_matmul
    slot = None
    scheduled = os.getenv("RSI_SCHEDULED_IDENTITY") == "1"
    sizes = (1, 8, 16) if scheduled else (1,)
    layers = {n: [[], []] for n in sizes}
    counter = torch.zeros(2, dtype=torch.float32, device="npu")

    def marked(*args, **kwargs):
        result = compute(*args, **kwargs)
        if slot is not None and "x" in kwargs and kwargs["x"][0].shape[-1] == 256:
            rows = kwargs["x"][0].shape[0]
            n = rows // 8
            if n not in sizes or n * 8 != rows:
                return result
            w = kwargs["weight"][0]
            check(
                tuple(result[0].shape) == (rows, 2048) and w.dtype == torch.bfloat16,
                "Unexpected GMM2",
            )
            layers[n][slot].append(w.data_ptr())
            if len(layers[n][slot]) % 40 == 0:
                counter[slot].add_(1)
        return result

    def build(manager, *args, **kwargs):
        nonlocal slot
        runner = manager.model_runner
        cfg = runner.vllm_config
        check(
            not cfg.speculative_config
            and not cfg.parallel_config.enable_expert_parallel
            and cfg.model_config.dtype == torch.bfloat16
            and not cfg.scheduler_config.async_scheduling,
            "Unsupported identity configuration",
        )
        full = CUDAGraphMode.FULL
        descs = manager._capture_descs
        targets = [d for d in descs[full] if d.num_tokens in sizes]
        check(sorted(d.num_tokens for d in targets) == list(sizes), "Missing requested graph")
        target = next(d for d in targets if d.num_tokens == 1)
        slot = 0
        try:
            capture(manager, *args, **kwargs)
            if target not in manager.graphs:
                return
            refs = {d: manager.graphs.pop(d) for d in targets}
            ref = refs[target]
            ptr = manager.hidden_states.data_ptr()
            before = [torch.npu.memory_allocated(), torch.npu.memory_reserved()]
            manager._capture_descs = {full: targets}
            manager._graphs_captured = False
            slot = 1
            capture(manager, *args, **kwargs)
            clones = {d: manager.graphs[d] for d in targets}
            candidate = clones[target]
            manager.graphs.update(refs)
            check(
                all(refs[d] is not clones[d] for d in targets)
                and ptr == manager.hidden_states.data_ptr(),
                "Graph or output buffer changed",
            )
            for n, pair in layers.items():
                check(
                    all(len(x) >= 40 and len(x) % 40 == 0 for x in pair)
                    and pair[0][-40:] == pair[1][-40:] == layers[1][0][-40:]
                    and len(set(pair[0][-40:])) == 40,
                    f"Unverified GMM2 layers for {n}: {list(map(len, pair))}",
                )
        finally:
            manager._capture_descs = descs
            slot = None
        counter.zero_()
        torch.npu.synchronize()
        after = [torch.npu.memory_allocated(), torch.npu.memory_reserved()]
        info = {
            "rank": rank,
            "pid": os.getpid(),
            "descriptor": str(target),
            "graph_pairs": {str(d.num_tokens): [id(refs[d]), id(clones[d])] for d in targets},
            "graphs": [id(ref), id(candidate)],
            "memory_before": before,
            "memory_after": after,
            "gmm2_layers": 40,
            "weight_hash": digest(layers[1][0][-40:]),
        }
        attach(manager, (refs, clones), counter, info, root, scheduled)
        save(root / f"ready-{rank}.json", info)
        print("IDENTITY_READY", info, flush=True)

    Manager._identity_test = True
    torch_npu.npu_grouped_matmul = marked
    Manager.capture = build


def attach(manager, graphs, counter, info, root, scheduled):
    import torch
    from vllm.distributed.parallel_state import get_tp_group

    rank = info["rank"]
    runner = manager.model_runner
    group = get_tp_group().cpu_group
    check(torch.distributed.get_world_size(group) == 2, "Expect TP2 CPU control group")
    session = os.environ["RSI_GRAPH_SESSION"]
    if (root / "control").is_dir():
        root = root / "control"
    log = root / f"switch-{rank}.jsonl"
    from .identity_command import CommandReader

    reader = CommandReader(root)
    envelope = None
    execute = runner.execute_model
    replay = manager.run_fullgraph
    state = IdentityState()
    step = 0
    order = []

    def buffers():
        return [table.gpu.data_ptr() for table in runner.block_tables.block_tables]

    initial = buffers()
    check(initial and all(initial), "No KV tables")
    info.update(session=session, kv_tables=digest(initial))

    # One fixed-size CPU collective per vote. No pickle or per-step size negotiation.
    tx = torch.empty(2048, dtype=torch.uint8, device="cpu")
    rx = [torch.empty_like(tx) for _ in range(2)]
    write = memoryview(tx.numpy())
    reads = [memoryview(x.numpy()) for x in rx]

    def gather(value):
        data = json.dumps(value, separators=(",", ":")).encode()
        check(len(data) <= len(write), "Invalid vote length")
        write[:] = data.ljust(len(write), b" ")
        torch.distributed.all_gather(rx, tx, group=group)
        return [json.loads(x.tobytes()) for x in reads]

    def record(**values):
        with log.open("a", encoding="utf8") as stream:
            print(
                json.dumps(
                    {
                        "rank": rank,
                        "pid": os.getpid(),
                        "step": step,
                        "epoch": state.epoch,
                        "slot": state.slot,
                        "time_ns": monotonic_ns(),
                        **values,
                    }
                ),
                file=stream,
            )

    def forward(scheduler_output, *args, **kwargs):
        nonlocal step, order, envelope
        envelope = getattr(scheduler_output, "identity_control", None)
        if scheduler_output.total_num_scheduled_tokens and not kwargs.get("dummy_run", False):
            step += 1
            order = list(scheduler_output.num_scheduled_tokens.items())
            if (not scheduled or envelope is not None and envelope[0] == "audit") and any(
                n > 1 for _, n in order
            ):
                record(event="prefill", counts=counter.cpu().tolist(), order=order)
        return execute(scheduler_output, *args, **kwargs)

    def run(desc):
        nonlocal state
        if desc not in graphs[0]:
            if not scheduled or envelope and envelope[0] == "audit":
                record(event="fallback", size=desc.num_tokens, order=order)
            return replay(desc)
        if scheduled:
            check(envelope is not None, "Missing scheduler control envelope")
            mode, cmd = envelope
        else:
            mode, cmd = "legacy", reader.read() if rank == 0 else None
        check(manager.graphs[desc] is graphs[state.slot][desc], "Graph diverged after commit")
        if scheduled and cmd is None and mode != "collective":
            if mode == "raw":
                check(state.slot == 0, "Raw timing requires original graph")
            if mode == "audit":
                effective = monotonic_ns()
                result = replay(desc)
                record(
                    event="decode",
                    order=order,
                    decision="hold",
                    command=None,
                    effective_ns=effective,
                    graph=id(manager.graphs[desc]),
                    kv_ok=buffers() == initial,
                )
                return result
            return replay(desc)
        active = state.slot
        ready = buffers() == initial and not (root / f"unready-{rank}").exists()
        votes = gather(
            {
                "rank": rank,
                "session": session,
                "epoch": state.epoch,
                "slot": state.slot,
                "active": active,
                "ready": ready,
                "step": step,
                "size": desc.num_tokens,
                "command": cmd,
                "now": monotonic_ns(),
            }
        )

        if scheduled:
            check(votes[0]["command"] == votes[1]["command"], "Different scheduler command")

        def prepare():
            torch.npu.synchronize()
            return (
                not (root / f"fault-{rank}").exists()
                and monotonic_ns() < votes[0]["command"]["expires_ns"]
            )

        selected, reason = transition(
            votes, now_ns=votes[0]["now"], synchronize=prepare, gather=gather
        )
        if reason == "commit":
            manager.graphs.update(graphs[selected.slot])
            state = selected
            check(
                all(gather(all(manager.graphs[k] is g for k, g in graphs[state.slot].items()))),
                "Inconsistent graph commit",
            )
        if scheduled and mode != "audit" and cmd is None:
            return replay(desc)
        effective = monotonic_ns()
        result = replay(desc)
        record(
            event="decode",
            order=order,
            decision=reason,
            command=votes[0]["command"],
            effective_ns=effective,
            graph=id(manager.graphs[desc]),
            kv_ok=buffers() == initial,
        )
        return result

    manager.run_fullgraph = run
    runner.execute_model = forward
