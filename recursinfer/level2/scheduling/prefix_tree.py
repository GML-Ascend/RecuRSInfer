"""Hierarchical compressed prefix trie, TinyLFU sketch, and Dual-EMA residency tracker.

Lives strictly inside ``L2-SCHED`` to provide zero-double-counting shared-prefix
block decomposition and warm-prefix residency estimates for LPM ordering,
``effective_prefill_tokens``, and ``shared_peak_blocks``.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
import struct
import time

EMA_SHORT_ALPHA = 0.9786
EMA_LONG_ALPHA = 0.999965


class TinyLFUSketch:
    """4-bit 4-row Count-Min frequency sketch with periodic halving (TinyLFU).

    Mirrors PR #6's ``DualEMATinyLFUEvictor`` frequency sketch so hot multi-tenant
    prefixes survive bursty cold scans in O(1) memory and O(1) time.
    """

    def __init__(self, width: int = 4096, reset_threshold: int = 16384):
        size = 1
        while size < max(64, int(width)):
            size <<= 1
        self.mask = size - 1
        self.reset_threshold = max(size, int(reset_threshold))
        self.rows = [bytearray(size) for _ in range(4)]
        self.adds = 0
        self.resets = 0

    def _indices(self, key: bytes) -> tuple[int, int, int, int]:
        h0 = int.from_bytes(key[:4], "little") & self.mask
        h1 = int.from_bytes(key[4:8], "little") & self.mask
        h2 = int.from_bytes(key[8:12], "little") & self.mask
        h3 = ((h0 * 0x9E3779B1) ^ (h1 * 0x85EBCA77) ^ h2) & self.mask
        return h0, h1, h2, h3

    def increment(self, key: bytes) -> int:
        idxs = self._indices(key)
        est = 15
        for row, idx in zip(self.rows, idxs):
            v = row[idx]
            if v < 15:
                v += 1
                row[idx] = v
            if v < est:
                est = v
        self.adds += 1
        if self.adds >= self.reset_threshold:
            self.halve()
        return est

    def estimate(self, key: bytes) -> int:
        return min(row[idx] for row, idx in zip(self.rows, self._indices(key)))

    def halve(self) -> None:
        for row in self.rows:
            for i in range(len(row)):
                row[i] >>= 1
        self.adds >>= 1
        self.resets += 1


class DualEMAPrefixIndex:
    """Bounded Dual-EMA + TinyLFU two-pass residency index for warm KV prefixes.

    Tracks per-chunk ``(last_ts, hits, ema_short, ema_long, protected)`` and uses
    two-pass eviction (evict unprotected cold entries before protected hot prefixes)
    under critical KV pressure.
    """

    def __init__(
        self,
        unit: int = 128,
        ttl_s: float = 600.0,
        max_entries: int = 32768,
        protect_hits: int = 3,
    ):
        self.unit = max(16, int(unit))
        self.ttl_s = float(ttl_s)
        self.max_entries = max(64, int(max_entries))
        self.protect_hits = max(1, int(protect_hits))
        self.sketch = TinyLFUSketch()
        # hash -> [last_ts, hits, ema_short, ema_long, protected]
        self._warm: OrderedDict[bytes, list] = OrderedDict()
        self.evictions = 0

    def record_hashes(self, hashes, now: float | None = None) -> int:
        """Mark precomputed prefix chunk ``hashes`` warm and update Dual-EMA + TinyLFU heat."""
        if not hashes:
            return 0
        ts = time.monotonic() if now is None else float(now)
        for h in hashes:
            freq = self.sketch.increment(h)
            entry = self._warm.get(h)
            if entry is None:
                self._warm[h] = [
                    ts,
                    1,
                    1.0 - EMA_SHORT_ALPHA,
                    1.0 - EMA_LONG_ALPHA,
                    freq >= self.protect_hits,
                ]
            else:
                dt = max(0.0, ts - entry[0])
                decay_s = EMA_SHORT_ALPHA ** max(1.0, dt)
                decay_l = EMA_LONG_ALPHA ** max(1.0, dt)
                entry[0] = ts
                entry[1] += 1
                entry[2] = entry[2] * decay_s + (1.0 - EMA_SHORT_ALPHA)
                entry[3] = entry[3] * decay_l + (1.0 - EMA_LONG_ALPHA)
                if entry[1] >= self.protect_hits or freq >= self.protect_hits:
                    entry[4] = True
            self._warm.move_to_end(h)
        while len(self._warm) > self.max_entries:
            self._evict_one()
        return len(hashes) * self.unit

    def record(self, token_ids, now: float | None = None) -> int:
        """Mark prefix chunks of ``token_ids`` warm and update Dual-EMA + TinyLFU heat."""
        return self.record_hashes(chunk_hashes(token_ids, unit=self.unit), now=now)

    def _evict_one(self) -> None:
        """Two-pass eviction: drop oldest unprotected entry first, else oldest protected."""
        for k, entry in self._warm.items():
            if not entry[4]:
                del self._warm[k]
                self.evictions += 1
                return
        if self._warm:
            self._warm.popitem(last=False)
            self.evictions += 1

    def match_info_hashes(self, hashes, now: float | None = None) -> tuple[int, float]:
        """Return ``(deepest_warm_tokens, combined_heat_score)`` for precomputed ``hashes``."""
        if not hashes:
            return 0, 0.0
        ts = time.monotonic() if now is None else float(now)
        best = 0
        best_heat = 0.0
        for depth, h in enumerate(hashes, start=1):
            entry = self._warm.get(h)
            if entry is None:
                break
            if ts - entry[0] > self.ttl_s:
                del self._warm[h]
                break
            self._warm.move_to_end(h)
            best = depth * self.unit
            freq_bonus = self.sketch.estimate(h) / 15.0
            best_heat = 0.45 * entry[2] + 0.30 * entry[3] + 0.25 * freq_bonus
        return best, round(best_heat, 6)

    def match_info(self, token_ids, now: float | None = None) -> tuple[int, float]:
        """Return ``(deepest_warm_tokens, combined_heat_score)`` for ``token_ids``."""
        return self.match_info_hashes(chunk_hashes(token_ids, unit=self.unit), now=now)

    def match_depth(self, token_ids, now: float | None = None) -> int:
        depth, _ = self.match_info(token_ids, now=now)
        return depth

    def evict_oldest_fraction(self, fraction: float = 0.25) -> int:
        """Two-pass cold-first eviction under critical KV pressure."""
        target = int(len(self._warm) * max(0.0, min(1.0, fraction)))
        removed = 0
        while removed < target and self._warm:
            self._evict_one()
            removed += 1
        return removed

    @property
    def size(self) -> int:
        return len(self._warm)

    def stats(self) -> dict:
        protected = sum(1 for e in self._warm.values() if e[4])
        return {
            "entries": len(self._warm),
            "protected_entries": protected,
            "evictions": self.evictions,
            "sketch_adds": self.sketch.adds,
            "sketch_resets": self.sketch.resets,
        }


# Backward-compatible alias
PrefixTreeIndex = DualEMAPrefixIndex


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


def decompose_shared_prefix_groups_hashes(
    hash_sequences,
    unit: int = 128,
) -> list[tuple[int, tuple[int, ...]]]:
    """Build a compressed chunk-level prefix trie from precomputed chunk hashes.

    Handles prompts of *different* total lengths and *nested* shared prefixes
    with guaranteed zero double-counting:

      If requests (0, 1, 2, 3) share 1152 tokens and (0, 1) additionally share
      2304 tokens, emits ``[(1152, (0, 1, 2, 3)), (1152, (0, 1))]``.
    """
    # Node layout: [children: dict[bytes, node], members: list[int], depth_chunks: int]
    root: list = [{}, [], 0]
    for idx, hashes in enumerate(hash_sequences):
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


def decompose_shared_prefix_groups(
    token_sequences,
    unit: int = 128,
    max_tokens: int = 32768,
) -> list[tuple[int, tuple[int, ...]]]:
    """Build a compressed chunk-level prefix trie and emit disjoint incremental intervals."""
    return decompose_shared_prefix_groups_hashes(
        (chunk_hashes(seq, unit=unit, max_tokens=max_tokens) for seq in token_sequences),
        unit=unit,
    )


def detect_shared_junctions(
    token_sequences,
    unit: int = 128,
    min_junction: int = 512,
    max_tokens: int = 32768,
) -> dict[int, int]:
    """Identify the deepest shared sub-block/block fork junction per request index.

    Aligns with PR #6's ``detect_fork_boundary`` / ``ShortPrefixGate`` by finding
    each request's deepest shared prefix boundary >= ``min_junction`` across the
    active + pending batch.
    """
    groups = decompose_shared_prefix_groups(token_sequences, unit=unit, max_tokens=max_tokens)
    cum_depth: dict[int, int] = {}
    for delta, members in groups:
        for m in members:
            cum_depth[m] = cum_depth.get(m, 0) + delta
    return {m: d for m, d in cum_depth.items() if d >= min_junction}


def cluster_by_prefix_affinity(
    order: list[int],
    prefix_groups,
    live_count: int = 0,
    pinned_prefix_count: int = 0,
) -> list[int]:
    """Group non-pinned pending indices that share a warm prefix into contiguous waves.

    Preserves ``order[:pinned_prefix_count]`` verbatim (e.g. urgent TTFT ``due``
    requests), and clusters remaining pending requests sharing the deepest common
    prefix together while keeping the first-seen order of each cluster intact.
    """
    if not order or not prefix_groups or pinned_prefix_count >= len(order):
        return list(order)
    pinned = list(order[:pinned_prefix_count])
    rest = list(order[pinned_prefix_count:])

    # Assign each pending index to its deepest (most specific) shared cluster.
    pending_cluster: dict[int, tuple[int, int]] = {}
    for g_id, (delta, members) in enumerate(prefix_groups):
        p_members = [m - live_count for m in members if m >= live_count]
        if len(p_members) < 2:
            continue
        for p in p_members:
            prev = pending_cluster.get(p)
            # Prefer smaller member set (deeper branch in trie), then larger delta
            score = (-len(p_members), delta)
            if prev is None or score > prev[0]:
                pending_cluster[p] = (score, g_id)

    if not pending_cluster:
        return list(order)

    emitted: set[int] = set()
    clustered: list[int] = []
    for idx in rest:
        if idx in emitted:
            continue
        info = pending_cluster.get(idx)
        if info is None:
            clustered.append(idx)
            emitted.add(idx)
            continue
        target_gid = info[1]
        for peer in rest:
            if peer not in emitted:
                p_info = pending_cluster.get(peer)
                if p_info is not None and p_info[1] == target_gid:
                    clustered.append(peer)
                    emitted.add(peer)
    return pinned + clustered
