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


@dataclass
class RankLoadState:
    """Instantaneous load snapshot for one DP rank."""

    rank: int
    active_seqs: int = 0
    active_tokens: int = 0
    kv_utilization: float = 0.0


@dataclass(frozen=True)
class RouteDecision:
    """Auditable routing decision for one incoming request."""

    rank: int
    reason: str  # "prefix_hit" | "spillover_load" | "spillover_kv" | "cold_least_loaded" | ...
    matched_tokens: int
    heat: float
    min_load: float
    chosen_load: float
    warm_candidates: tuple[int, ...] = ()

    def describe(self) -> dict:
        return asdict(self)


class StickyDPPrefixRouter:
    """Load-bounded prefix-affinity router preserving multi-rank warm owners on spillover.

    A warm rank ``r`` is selected when ``load(r) <= min_load + load_slack`` and
    ``kv_utilization(r) < kv_spillover_ceiling``.  If all warm ranks exceed the
    bound, the request spills to the least-loaded rank while preserving existing
    warm owners in the prefix trie (so future traffic can still hit the warm rank
    once its load subsides).
    """

    def __init__(
        self,
        dp_size: int = 2,
        *,
        stride: int = 128,
        min_prefix: int = 256,
        load_slack: float = 2.0,
        kv_spillover_ceiling: float = 0.88,
        ttl_s: float = 600.0,
        max_entries: int = 32768,
    ):
        check(type(dp_size) is int and dp_size >= 1, "dp_size must be >= 1")
        check(load_slack >= 0.0, "load_slack must be >= 0")
        check(0.1 <= kv_spillover_ceiling <= 1.0, "kv_spillover_ceiling in [0.1, 1.0]")
        self.dp_size = dp_size
        self.load_slack = float(load_slack)
        self.kv_spillover_ceiling = float(kv_spillover_ceiling)
        self.trie = DualEMAPrefixTrie(
            stride=stride, min_prefix=min_prefix, ttl_s=ttl_s, max_entries=max_entries
        )
        self.stats = {
            "total": 0,
            "prefix_hit": 0,
            "spillover_load": 0,
            "spillover_kv": 0,
            "cold_least_loaded": 0,
            "matched_tokens_total": 0,
        }

    def _effective_load(self, state: RankLoadState) -> float:
        return float(state.active_seqs) + state.active_tokens / 4096.0

    def route(
        self,
        token_ids: tuple[int, ...] | list[int],
        loads: list[RankLoadState],
        now: float = 0.0,
        record_after: bool = True,
    ) -> RouteDecision:
        check(len(loads) == self.dp_size, f"Expected {self.dp_size} RankLoadState entries")
        by_rank = {s.rank: s for s in loads}
        check(set(by_rank) == set(range(self.dp_size)), "Rank IDs must cover 0..dp_size-1")

        eff = {r: self._effective_load(by_rank[r]) for r in range(self.dp_size)}
        min_load = min(eff.values())
        least_rank = min(range(self.dp_size), key=lambda r: (eff[r], by_rank[r].kv_utilization, r))

        matched, owners, heat = self.trie.lookup(token_ids, now=now)
        warm_ranks = sorted(r for r in owners if 0 <= r < self.dp_size)

        chosen = least_rank
        reason = "cold_least_loaded"
        hit_tokens = 0

        if matched > 0 and warm_ranks:
            # Filter warm owners within KV ceiling and load slack.
            kv_ok = [r for r in warm_ranks if by_rank[r].kv_utilization < self.kv_spillover_ceiling]
            if not kv_ok:
                chosen = least_rank
                reason = "spillover_kv"
            else:
                load_ok = [r for r in kv_ok if eff[r] <= min_load + self.load_slack]
                if load_ok:
                    # Pick least-loaded among eligible warm owners (tie-break: freshest timestamp).
                    chosen = min(load_ok, key=lambda r: (eff[r], -owners[r], r))
                    reason = "prefix_hit"
                    hit_tokens = matched
                else:
                    chosen = least_rank
                    reason = "spillover_load"

        self.stats["total"] += 1
        self.stats[reason] += 1
        self.stats["matched_tokens_total"] += hit_tokens

        if record_after:
            self.trie.record(token_ids, rank=chosen, now=now)

        return RouteDecision(
            rank=chosen,
            reason=reason,
            matched_tokens=hit_tokens,
            heat=round(heat, 4),
            min_load=round(min_load, 4),
            chosen_load=round(eff[chosen], 4),
            warm_candidates=tuple(warm_ranks),
        )


class RoundRobinDPRouter:
    """Baseline stateless round-robin dispatcher across DP ranks."""

    def __init__(self, dp_size: int = 2, *, stride: int = 128, min_prefix: int = 256):
        check(type(dp_size) is int and dp_size >= 1, "dp_size must be >= 1")
        self.dp_size = dp_size
        self._cursor = 0
        self.trie = DualEMAPrefixTrie(stride=stride, min_prefix=min_prefix)

    def route(
        self,
        token_ids: tuple[int, ...] | list[int],
        loads: list[RankLoadState],
        now: float = 0.0,
        record_after: bool = True,
    ) -> RouteDecision:
        check(len(loads) == self.dp_size, f"Expected {self.dp_size} RankLoadState entries")
        by_rank = {s.rank: s for s in loads}
        eff = {r: float(by_rank[r].active_seqs) + by_rank[r].active_tokens / 4096.0 for r in range(self.dp_size)}
        chosen = self._cursor % self.dp_size
        self._cursor += 1
        matched, owners, heat = self.trie.lookup(token_ids, now=now)
        hit = matched if chosen in owners else 0
        if record_after:
            self.trie.record(token_ids, rank=chosen, now=now)
        return RouteDecision(
            rank=chosen,
            reason="round_robin_hit" if hit > 0 else "round_robin",
            matched_tokens=hit,
            heat=round(heat, 4),
            min_load=round(min(eff.values()), 4),
            chosen_load=round(eff[chosen], 4),
            warm_candidates=tuple(sorted(owners)),
        )


class LeastLoadedDPRouter:
    """Load-only dispatcher selecting the rank with lowest active sequence/token pressure."""

    def __init__(self, dp_size: int = 2, *, stride: int = 128, min_prefix: int = 256):
        check(type(dp_size) is int and dp_size >= 1, "dp_size must be >= 1")
        self.dp_size = dp_size
        self.trie = DualEMAPrefixTrie(stride=stride, min_prefix=min_prefix)

    def route(
        self,
        token_ids: tuple[int, ...] | list[int],
        loads: list[RankLoadState],
        now: float = 0.0,
        record_after: bool = True,
    ) -> RouteDecision:
        check(len(loads) == self.dp_size, f"Expected {self.dp_size} RankLoadState entries")
        by_rank = {s.rank: s for s in loads}
        eff = {r: float(by_rank[r].active_seqs) + by_rank[r].active_tokens / 4096.0 for r in range(self.dp_size)}
        chosen = min(range(self.dp_size), key=lambda r: (eff[r], by_rank[r].kv_utilization, r))
        matched, owners, heat = self.trie.lookup(token_ids, now=now)
        hit = matched if chosen in owners else 0
        if record_after:
            self.trie.record(token_ids, rank=chosen, now=now)
        return RouteDecision(
            rank=chosen,
            reason="least_loaded_hit" if hit > 0 else "least_loaded",
            matched_tokens=hit,
            heat=round(heat, 4),
            min_load=round(min(eff.values()), 4),
            chosen_load=round(eff[chosen], 4),
            warm_candidates=tuple(sorted(owners)),
        )


class PowerOfTwoPrefixRouter:
    """Hybrid Power-of-Two choices router balancing prefix-saved prefill cost vs queue load."""

    def __init__(
        self,
        dp_size: int = 2,
        *,
        stride: int = 128,
        min_prefix: int = 256,
        load_weight: float = 1.0,
        prefix_bonus_per_1k: float = 1.5,
    ):
        check(type(dp_size) is int and dp_size >= 1, "dp_size must be >= 1")
        self.dp_size = dp_size
        self.load_weight = float(load_weight)
        self.prefix_bonus_per_1k = float(prefix_bonus_per_1k)
        self.trie = DualEMAPrefixTrie(stride=stride, min_prefix=min_prefix)

    def route(
        self,
        token_ids: tuple[int, ...] | list[int],
        loads: list[RankLoadState],
        now: float = 0.0,
        record_after: bool = True,
    ) -> RouteDecision:
        check(len(loads) == self.dp_size, f"Expected {self.dp_size} RankLoadState entries")
        by_rank = {s.rank: s for s in loads}
        eff = {r: float(by_rank[r].active_seqs) + by_rank[r].active_tokens / 4096.0 for r in range(self.dp_size)}
        matched, owners, heat = self.trie.lookup(token_ids, now=now)

        # Candidate pair: least-loaded rank vs best warm rank (if any).
        least_rank = min(range(self.dp_size), key=lambda r: (eff[r], by_rank[r].kv_utilization, r))
        candidates = [least_rank]
        warm_ranks = sorted(r for r in owners if 0 <= r < self.dp_size)
        if warm_ranks:
            best_warm = min(warm_ranks, key=lambda r: (eff[r], -owners[r], r))
            if best_warm != least_rank:
                candidates.append(best_warm)

        def score(r):
            bonus = (matched / 1000.0) * self.prefix_bonus_per_1k if r in owners else 0.0
            kv_pen = 4.0 if by_rank[r].kv_utilization >= 0.88 else 0.0
            return self.load_weight * eff[r] + kv_pen - bonus

        chosen = min(candidates, key=lambda r: (score(r), r))
        hit = matched if chosen in owners else 0
        if record_after:
            self.trie.record(token_ids, rank=chosen, now=now)
        return RouteDecision(
            rank=chosen,
            reason="pot_prefix_hit" if hit > 0 else "pot_least_loaded",
            matched_tokens=hit,
            heat=round(heat, 4),
            min_load=round(min(eff.values()), 4),
            chosen_load=round(eff[chosen], 4),
            warm_candidates=tuple(warm_ranks),
        )


ROUTING_POLICIES = ("round_robin", "least_loaded", "prefix_sticky", "power_of_two_prefix")


def build_dp_router(policy: str = "prefix_sticky", dp_size: int = 2, **kwargs):
    """Factory constructing a DP router by policy name."""
    check(policy in ROUTING_POLICIES, f"Unknown DP routing policy {policy}; choose from {ROUTING_POLICIES}")
    if policy == "round_robin":
        return RoundRobinDPRouter(dp_size=dp_size, **kwargs)
    if policy == "least_loaded":
        return LeastLoadedDPRouter(dp_size=dp_size, **kwargs)
    if policy == "power_of_two_prefix":
        return PowerOfTwoPrefixRouter(dp_size=dp_size, **kwargs)
    return StickyDPPrefixRouter(dp_size=dp_size, **kwargs)
