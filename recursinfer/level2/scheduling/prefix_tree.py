"""Hierarchical compressed prefix trie, TinyLFU sketch, and Dual-EMA residency tracker.

Lives strictly inside ``L2-SCHED`` to provide zero-double-counting shared-prefix
block decomposition and warm-prefix residency estimates for LPM ordering,
``effective_prefill_tokens``, and ``shared_peak_blocks``.
"""

from __future__ import annotations

import hashlib
import struct


def chunk_hashes(token_ids, unit: int = 128, max_tokens: int = 32768) -> list[bytes]:
    """Compute cumulative blake2b rolling hashes per ``unit``-token chunk (lookahead=1)."""
    if not token_ids:
        return []
    usable = min(max(0, len(token_ids) - 1), max_tokens)
    n_chunks = usable // unit
    if n_chunks <= 0:
        return []
    out: list[bytes] = []
    acc = hashlib.blake2b(digest_size=12)
    for c in range(n_chunks):
        chunk = token_ids[c * unit : (c + 1) * unit]
        acc.update(struct.pack(f"<{len(chunk)}I", *(int(t) & 0xFFFFFFFF for t in chunk)))
        out.append(acc.digest())
    return out


def decompose_shared_prefix_groups(
    token_sequences,
    unit: int = 128,
    max_tokens: int = 32768,
) -> list[tuple[int, tuple[int, ...]]]:
    """Build a compressed chunk-level prefix trie and emit disjoint incremental intervals.

    Handles prompts of *different* total lengths and *nested* shared prefixes
    with guaranteed zero double-counting:

      If requests (0, 1, 2, 3) share 1152 tokens and (0, 1) additionally share
      2304 tokens, emits ``[(1152, (0, 1, 2, 3)), (1152, (0, 1))]``.
    """
    # Node layout: [children: dict[bytes, node], members: list[int], depth_chunks: int]
    root: list = [{}, [], 0]
    for idx, seq in enumerate(token_sequences):
        hashes = chunk_hashes(seq, unit=unit, max_tokens=max_tokens)
        if not hashes:
            continue
        node = root
        for depth, h in enumerate(hashes, start=1):
            children = node[0]
            nxt = children.get(h)
            if nxt is None:
                nxt = [{}, [], depth]
                children[h] = nxt
            nxt[1].append(idx)
            node = nxt

    groups: list[tuple[int, tuple[int, ...]]] = []

    def walk(node, last_emitted_depth: int) -> None:
        children, members, depth = node
        if len(members) < 2:
            return
        cur = node
        while len(cur[0]) == 1:
            only_child = next(iter(cur[0].values()))
            if len(only_child[1]) == len(members):
                cur = only_child
            else:
                break
        cur_children, cur_members, cur_depth = cur
        delta_tokens = (cur_depth - last_emitted_depth) * unit
        if delta_tokens > 0:
            groups.append((delta_tokens, tuple(cur_members)))
        for child in cur_children.values():
            walk(child, cur_depth)

    for top_child in root[0].values():
        walk(top_child, 0)
    return groups
