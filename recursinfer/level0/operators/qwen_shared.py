"""Opt-in prefill ablation for the shared branch in a disposable TP2 worker."""

import re

from ...records import check

SITES = ("gate_up_proj", "act_fn", "down_proj")


def segments(lengths, rows):
    """Leave decode, padded input and a single request on the original path."""
    parts = tuple(lengths)
    check(all(type(n) is int and n > 0 for n in parts), "Invalid scheduled token counts")
    if len(parts) < 2 or max(parts) == 1 or sum(parts) != rows:
        return ()
    return parts


def install(runner, *, site):
    """Use on both ranks before serving any requests. Returns an undo function."""
    import torch

    cfg = runner.vllm_config
    check(
        site in (*SITES, "all")
        and cfg.model_config.dtype == torch.bfloat16
        and cfg.parallel_config.tensor_parallel_size == 2
        and not cfg.parallel_config.enable_expert_parallel
        and not cfg.scheduler_config.async_scheduling
        and not cfg.speculative_config
        and torch.distributed.get_world_size() == 2
        and not hasattr(runner, "_rsi_shared_probe"),
        "Expected a fresh synchronous Qwen4 BF16 TP2 test worker",
    )
    modules = {}
    for name, mod in runner.model.named_modules():
        match = re.search(
            r"layers\.(\d+)\.mlp\.shared_expert\.(gate_up_proj|act_fn|down_proj)$", name
        )
        if match:
            key = (int(match[1]), match[2])
            check(key not in modules, "Duplicate shared expert")
            modules[key] = mod
    check(set(modules) == {(i, k) for i in range(40) for k in SITES}, "Incomplete shared branch")
    state = runner.model_state
    prepare = state.prepare_inputs
    counts = ()

    def collect(batch, *args, **kwargs):
        nonlocal counts
        counts = tuple(batch.num_scheduled_tokens[: int(batch.num_reqs)].tolist())
        return prepare(batch, *args, **kwargs)

    def wrap(fn):
        def forward(x, *args, **kwargs):
            parts = segments(counts, len(x))
            if not parts:
                return fn(x, *args, **kwargs)
            check(not args and not kwargs, "Unsupported shared expert signature")
            result = [fn(t.contiguous()) for t in x.split(parts)]
            if isinstance(result[0], tuple):
                check(all(len(y) == 2 and y[1] is None for y in result), "Unexpected shared bias")
                return torch.cat([y[0] for y in result]), None
            return torch.cat(result)

        return forward

    originals = [(mod, mod.forward) for (_, key), mod in modules.items() if site in ("all", key)]

    def restore():
        state.prepare_inputs = prepare
        for mod, fn in originals:
            mod.forward = fn
        del runner._rsi_shared_probe

    runner._rsi_shared_probe = True
    state.prepare_inputs = collect
    for mod, fn in originals:
        mod.forward = wrap(fn)
    return restore
