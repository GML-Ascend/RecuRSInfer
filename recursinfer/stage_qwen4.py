"""Prepare a separate Qwen4Exp model view for the Ascend backend."""

import argparse
import json
from pathlib import Path


def stage(source, target):
    source = source.resolve()
    if target.resolve().is_relative_to(source):
        raise ValueError("Choose a new directory outside the checkpoint")
    config = (source / "config.json").read_text()
    config = config.replace("Qwen4Moe", "Qwen4Exp").replace("qwen4_moe", "qwen4_exp")
    if json.loads(config)["architectures"][0] != "Qwen4ExpForConditionalGeneration":
        raise ValueError("Expected a Qwen4 MoE checkpoint")
    index = json.loads((source / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    if not shards or not all((source / name).is_file() for name in shards):
        raise ValueError("Incomplete model shards")
    if not (source / "tokenizer-compat/tokenizer.json").is_file():
        raise ValueError("Missing tokenizer-compat")
    target.mkdir(parents=True)
    (target / "config.json").write_text(config)
    for path in source.iterdir():
        if path.name != "config.json":
            (target / path.name).symlink_to(path, target_is_directory=path.is_dir())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    stage(args.source, args.target)
