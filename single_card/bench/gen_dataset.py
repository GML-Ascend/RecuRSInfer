#!/usr/bin/env python3
"""Generate deterministic short / long / mixed request datasets for scheduling benchmarks."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from transformers import AutoTokenizer

CORPUS = """
Distributed inference systems must balance prefill and decode work across heterogeneous accelerators.
A scheduler decides which requests enter the running batch and how many prompt or decode tokens each request receives per engine step.
When long prompts arrive together with short interactive requests, first-come first-served admission can create head-of-line blocking.
Chunked prefill splits a prompt into pieces so decode tokens can interleave with prefill compute and keep inter-token latency stable.
Request admission controls how much work may wait in front of newly arrived requests, which directly shapes tail time-to-first-token.
Dynamic batching adapts the number of sequences and token budgets to the current mix of prompt lengths and decode progress.
Kernel launch overhead, host synchronization, memory bandwidth and communication all interact with the scheduling policy.
An implementation should measure throughput, first-token latency, inter-token latency, queue depth and device memory under repeatable workloads.
Long contexts increase KV cache pressure and can trigger preemption when the active batch grows beyond the available memory blocks.
Aging mechanisms promote old waiting requests so that prioritizing short requests does not starve long ones indefinitely.
Adaptive token budgets trade a small amount of prefill throughput for smoother decode latency under bursty traffic.
Experiments should use fixed random seeds, identical prompts across configurations, and enough requests to reach a steady state.
Metrics should be reported as distributions rather than averages alone, because tail latency often dominates user experience.
The scheduler is a control loop: it observes queue state, running batch shape and recent latency, then chooses an action for the next step.
Simple rules can improve performance when they target the actual bottleneck, such as a long prompt monopolizing the token budget.
We compare a baseline configuration against controlled changes and record every parameter, random seed and measurement window.
The same request stream should be replayed for every variant, and server processes should be restarted to avoid cache contamination.
A reproducible benchmark saves per-request timestamps, aggregate statistics, server metrics and the exact launch command.
Data-parallel ranks coordinate their prefill steps to avoid stragglers, while tensor-parallel ranks exchange activations inside each layer.
Expert parallelism routes tokens to different devices, creating load imbalance when request lengths vary across ranks.
Prefix caching can reuse computed key-value blocks, but cached and uncached requests may have different effective prefill costs.
Speculative decoding adds draft tokens to each decode step and changes the optimal number of scheduled tokens per iteration.
A robust scheduling study isolates one mechanism at a time, then combines the mechanisms and checks for interaction effects.
"""


def build_prompt(i: int, target_tokens: int, tokenizer, rng: random.Random) -> tuple[str, int]:
    ids = tokenizer.encode(CORPUS, add_special_tokens=False)
    # Split into chunks to shuffle content while keeping natural text.
    chunk_size = 64
    chunks = [ids[j : j + chunk_size] for j in range(0, len(ids) - chunk_size + 1, chunk_size)]
    rng.shuffle(chunks)
    seq: list[int] = []
    while len(seq) < target_tokens + 64:
        for ch in chunks:
            seq.extend(ch)
            if len(seq) >= target_tokens + 64:
                break
    start = rng.randrange(0, max(1, len(seq) - target_tokens - 32))
    chosen = seq[start : start + target_tokens]
    text = tokenizer.decode(chosen, skip_special_tokens=True)
    # Correct small tokenization drift by trimming/adding from the same decoded stream.
    ids2 = tokenizer.encode(text, add_special_tokens=False)
    if len(ids2) > target_tokens:
        text = tokenizer.decode(ids2[:target_tokens], skip_special_tokens=True)
    prompt_tokens = len(tokenizer.encode(text, add_special_tokens=False))
    return text, prompt_tokens


def make_entries(dataset: str, n: int, tokenizer, seed: int) -> list[dict]:
    rng = random.Random(seed)
    entries = []
    for i in range(n):
        if dataset == "short":
            label, target = "short", 512
        elif dataset == "long":
            label, target = "long", 4096
        else:
            # Bursty mixed stream: blocks of 8 long followed by 8 short create
            # head-of-line pressure for short requests under FCFS.
            label = "long" if (i // 8) % 2 == 0 else "short"
            target = 4096 if label == "long" else 512
        prompt, ptoks = build_prompt(i, target, tokenizer, rng)
        entries.append({
            "id": f"{dataset}_{i:03d}",
            "label": label,
            "target_tokens": target,
            "prompt_tokens": ptoks,
            "max_tokens": 128,
            "prompt": prompt,
        })
    return entries


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Tokenizer path or HF repo id")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = {
        "short_512": ("short", 64, 1001),
        "long_4096": ("long", 32, 2002),
        "mixed_512_4096": ("mixed", 64, 3003),
    }
    manifest = {"model": args.model, "datasets": {}}
    for name, (kind, n, seed) in specs.items():
        entries = make_entries(kind, n, tokenizer, seed)
        path = out_dir / f"{name}.jsonl"
        with path.open("w") as f:
            for e in entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        pts = [e["prompt_tokens"] for e in entries]
        manifest["datasets"][name] = {
            "n": len(entries),
            "target_tokens": entries[0]["target_tokens"],
            "prompt_tokens_min": min(pts),
            "prompt_tokens_max": max(pts),
            "prompt_tokens_mean": sum(pts) / len(pts),
            "max_tokens": 128,
            "file": str(path),
        }
        print(name, manifest["datasets"][name])
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()