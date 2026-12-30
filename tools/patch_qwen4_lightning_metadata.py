#!/usr/bin/env python3
"""Patch the installed Qwen4 input adapter for CANN 9.3 metadata validation.

The vllm-ascend Qwen4 adapter omitted ``max_seqlen_q`` when calling the
Lightning Indexer metadata operator.  The pyshim defaults that argument to
``-1``, while the installed CANN 9.3 operator requires a positive value.
This idempotent helper applies the small compatibility patch to the active
Python environment and keeps the source change reproducible.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path


MARKER = (
    'max_seqlen_q=max(1, int(getattr(metadata, "max_query_len", 1) or 1)),',
    'max_seqlen_k=max(1, int(compressed_lengths.max().item())),',
)
TARGET = "vllm_ascend/models/qwen4_exp/input_adapter.py"
OLD = "            batch_size=requests,\n            **common,\n"
NEW = (
    "            batch_size=requests,\n"
    "            # CANN 9.3 rejects the pyshim defaults max_seqlen_q/k=-1.\n"
    "            # Derive positive bounds from the prepared QSA geometry.\n"
    f"            {MARKER[0]}\n"
    f"            {MARKER[1]}\n"
    "            **common,\n"
)


def locate() -> Path:
    spec = importlib.util.find_spec("vllm_ascend")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("vllm_ascend is not importable in the active environment")
    return Path(next(iter(spec.submodule_search_locations))) / "models/qwen4_exp/input_adapter.py"


def patch(path: Path | None = None) -> bool:
    target = locate() if path is None else path
    text = target.read_text(encoding="utf8")
    if all(marker in text for marker in MARKER):
        return False
    if text.count(OLD) != 1:
        raise RuntimeError(f"Unexpected Qwen4 input adapter layout: {target}")
    target.write_text(text.replace(OLD, NEW, 1), encoding="utf8")
    return True


if __name__ == "__main__":
    print(f"patched={patch()} path={locate()}")
