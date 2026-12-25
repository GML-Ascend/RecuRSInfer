#!/usr/bin/env python3
"""R29 dataset: mid-length prompts to test SCHED_LONG_ADMIT_THRESHOLD semantics.

Generates two deterministic files without overwriting existing week1 datasets:
  * mixed_mid_512_1536_4096.jsonl: 96 prompts, bursty blocks of 8 long (4096),
    8 mid (1536), 8 short (512): 32 requests per label.
  * mid_1536.jsonl: 64 pure mid (1536) requests, a work-conserving threshold
    placebo control where short queue is always empty.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from transformers import AutoTokenizer

from gen_dataset import build_prompt


def make_entries(kind: str, n: int, tokenizer, seed: int) -> list[dict]:
    rng = random.Random(seed)
    entries = []
    labels: list[str] = []
    if kind == "mixed_mid":
        pattern = ["long"] * 8 + ["mid"] * 8 + ["short"] * 8
        while len(labels) < n:
            labels.extend(pattern)
        labels = labels[:n]
    elif kind == "mid_only":
        labels = ["mid"] * n
    else:
        raise ValueError(kind)

    targets = {"short": 512, "mid": 1536, "long": 4096}
    for i, label in enumerate(labels):
        target = targets[label]
        prompt, ptoks = build_prompt(i, target, tokenizer, rng)
        entries.append({
            "id": f"{kind}_{i:03d}",
            "label": label,
            "target_tokens": target,
            "prompt_tokens": ptoks,
            "max_tokens": 128,
            "prompt": prompt,
        })
    return entries


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = {
        "mixed_mid_512_1536_4096": ("mixed_mid", 96, 6006),
        "mid_1536": ("mid_only", 64, 7007),
    }
    manifest = {}
    for name, (kind, n, seed) in specs.items():
        entries = make_entries(kind, n, tokenizer, seed)
        path = out_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for e in entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        by_label: dict[str, list[int]] = {}
        for e in entries:
            by_label.setdefault(e["label"], []).append(int(e["prompt_tokens"]))
        summary = {
            "n": len(entries),
            "seed": seed,
            "labels": {
                k: {
                    "n": len(v),
                    "min": min(v),
                    "mean": round(sum(v) / len(v), 1),
                    "max": max(v),
                }
                for k, v in sorted(by_label.items())
            },
        }
        manifest[name] = summary
        print(name, json.dumps(summary, ensure_ascii=False))
    (out_dir / "manifest_r29_mid.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()