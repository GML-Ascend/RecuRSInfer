"""Self-contained DP > 1 prefix-affinity routing, load balancing, and simulation (L1-DIST).

Pure-stdlib routing & discrete-event simulation module scoped strictly within
``recursinfer/level1/distributed/`` (zero imports from ``level1/kv`` or ``level2/*``).
Designed to evaluate and drive startup-time ``dp > 1`` replica layouts (such as
``dp2-ep2``, ``dp2-tp1-les``, ``dp4-ep4``) with rolling-hash prefix affinity,
Dual-EMA heat tracking, multi-rank warm-owner preservation under spillover, and
load-bounded routing fairness guarantees.
"""

from collections import OrderedDict
from dataclasses import asdict, dataclass
import hashlib
import math
import struct

from ...records import check


def rolling_prefix_hashes(
    token_ids: tuple[int, ...] | list[int],
    stride: int = 128,
    max_tokens: int = 16384,
    lookahead: int = 1,
) -> list[tuple[bytes, int]]:
    """Compute chained 12-byte blake2b rolling digests at every ``stride``-token boundary.

    Respects ``lookahead`` so the final token(s) are never hashed as reusable prefix.
    Returns ``[(digest_bytes, prefix_len_tokens), ...]`` in ascending prefix-length order.
    """
    check(type(stride) is int and stride > 0, "stride must be a positive int")
    check(type(max_tokens) is int and max_tokens >= stride, "max_tokens >= stride")
    usable = min(len(token_ids) - max(0, lookahead), max_tokens)
    n_chunks = usable // stride
    if n_chunks <= 0:
        return []
    out: list[tuple[bytes, int]] = []
    chain = b"\x00" * 12
    for idx in range(n_chunks):
        chunk = token_ids[idx * stride : (idx + 1) * stride]
        h = hashlib.blake2b(digest_size=12)
        h.update(chain)
        h.update(struct.pack(f"<{stride}I", *(int(t) & 0xFFFFFFFF for t in chunk)))
        chain = h.digest()
        out.append((chain, (idx + 1) * stride))
    return out


@dataclass
class PrefixHeatEntry:
    """Dual-EMA heat record and multi-rank warm-owner set for one prefix digest."""

    prefix_len: int
    owners: dict[int, float]  # rank -> last_seen_time_s
    ema_short: float = 1.0
    ema_long: float = 1.0
    hits: int = 1
    last_time: float = 0.0

    def heat(self) -> float:
        return 0.65 * self.ema_short + 0.35 * self.ema_long


class DualEMAPrefixTrie:
    """Bounded LRU prefix index with Dual-EMA recency/frequency heat and multi-rank owners."""

    def __init__(
        self,
        stride: int = 128,
        min_prefix: int = 256,
        max_tokens: int = 16384,
        ttl_s: float = 600.0,
        max_entries: int = 32768,
        ema_short: float = 0.9786,
        ema_long: float = 0.999965,
    ):
        check(type(stride) is int and stride > 0, "stride must be > 0")
        check(type(min_prefix) is int and min_prefix >= stride, "min_prefix >= stride")
        check(ttl_s > 0.0, "ttl_s must be > 0")
        check(type(max_entries) is int and max_entries >= 1, "max_entries >= 1")
        check(0.0 < ema_short < 1.0 and 0.0 < ema_long < 1.0, "EMA decays must lie in (0, 1)")
        self.stride = stride
        self.min_prefix = min_prefix
        self.max_tokens = max_tokens
        self.ttl_s = float(ttl_s)
        self.max_entries = max_entries
        self.ema_short = float(ema_short)
        self.ema_long = float(ema_long)
        self._entries: OrderedDict[bytes, PrefixHeatEntry] = OrderedDict()
        self.evictions = 0

    def __len__(self) -> int:
        return len(self._entries)

    def _prune_expired(self, entry: PrefixHeatEntry, now: float) -> bool:
        expired = [r for r, ts in entry.owners.items() if (now - ts) > self.ttl_s]
        for r in expired:
            del entry.owners[r]
        return bool(entry.owners)

    def lookup(
        self,
        token_ids: tuple[int, ...] | list[int],
        now: float = 0.0,
    ) -> tuple[int, dict[int, float], float]:
        """Find deepest warm prefix >= ``min_prefix``.

        Returns ``(matched_tokens, {rank: last_seen_ts}, heat_score)``.
        """
        hashes = rolling_prefix_hashes(token_ids, stride=self.stride, max_tokens=self.max_tokens)
        for digest, plen in reversed(hashes):
            if plen < self.min_prefix:
                break
            entry = self._entries.get(digest)
            if entry is None:
                continue
            if not self._prune_expired(entry, now):
                del self._entries[digest]
                continue
            dt = max(0.0, now - entry.last_time)
            decayed_short = entry.ema_short * (self.ema_short ** dt)
            decayed_long = entry.ema_long * (self.ema_long ** dt)
            heat = 0.65 * decayed_short + 0.35 * decayed_long
            return plen, dict(entry.owners), heat
        return 0, {}, 0.0

    def record(
        self,
        token_ids: tuple[int, ...] | list[int],
        rank: int,
        now: float = 0.0,
    ) -> int:
        """Register ``rank`` as a warm owner for all prefix chunks >= ``min_prefix`` without clobbering peers."""
        check(type(rank) is int and rank >= 0, "rank must be non-negative int")
        hashes = rolling_prefix_hashes(token_ids, stride=self.stride, max_tokens=self.max_tokens)
        recorded = 0
        for digest, plen in hashes:
            if plen < self.min_prefix:
                continue
            recorded += 1
            entry = self._entries.get(digest)
            if entry is None:
                self._entries[digest] = PrefixHeatEntry(
                    prefix_len=plen,
                    owners={rank: now},
                    ema_short=1.0,
                    ema_long=1.0,
                    hits=1,
                    last_time=now,
                )
            else:
                self._prune_expired(entry, now)
                dt = max(0.0, now - entry.last_time)
                entry.ema_short = entry.ema_short * (self.ema_short ** dt) + 1.0
                entry.ema_long = entry.ema_long * (self.ema_long ** dt) + 1.0
                entry.hits += 1
                entry.last_time = now
                # Preserve existing warm owners on other ranks (no clobbering on load spillover).
                entry.owners[rank] = now
                self._entries.move_to_end(digest)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
                self.evictions += 1
        return recorded

    def evict_rank(self, rank: int) -> int:
        """Remove ``rank`` from all warm-owner records (e.g. after rank restart or KV flush)."""
        removed = 0
        empty_keys = []
        for digest, entry in self._entries.items():
            if rank in entry.owners:
                del entry.owners[rank]
                removed += 1
                if not entry.owners:
                    empty_keys.append(digest)
        for k in empty_keys:
            del self._entries[k]
        return removed
