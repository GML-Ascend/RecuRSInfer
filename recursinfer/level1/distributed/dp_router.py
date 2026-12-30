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
        aclgraph_decode_cap: int | None = None,
        ttl_s: float = 600.0,
        max_entries: int = 32768,
    ):
        check(type(dp_size) is int and dp_size >= 1, "dp_size must be >= 1")
        check(load_slack >= 0.0, "load_slack must be >= 0")
        check(0.1 <= kv_spillover_ceiling <= 1.0, "kv_spillover_ceiling in [0.1, 1.0]")
        if aclgraph_decode_cap is not None:
            check(type(aclgraph_decode_cap) is int and aclgraph_decode_cap >= 1, "aclgraph_decode_cap >= 1")
        self.dp_size = dp_size
        self.load_slack = float(load_slack)
        self.kv_spillover_ceiling = float(kv_spillover_ceiling)
        self.aclgraph_decode_cap = aclgraph_decode_cap
        self.trie = DualEMAPrefixTrie(
            stride=stride, min_prefix=min_prefix, ttl_s=ttl_s, max_entries=max_entries
        )
        self.stats = {
            "total": 0,
            "prefix_hit": 0,
            "spillover_load": 0,
            "spillover_kv": 0,
            "spillover_graph_cap": 0,
            "cold_least_loaded": 0,
            "matched_tokens_total": 0,
        }

    def _effective_load(self, state: RankLoadState) -> float:
        # Primary unit is active sequences (so load_slack=1.0 tolerates ~1 active sequence);
        # small token tie-breaker prefers the rank with less queued prompt work at equal seqs.
        return float(state.active_seqs) + 0.05 * (state.active_tokens / 4096.0)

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
            # Filter warm owners within KV ceiling, optional ACLGraph decode cap, and load slack.
            kv_ok = [r for r in warm_ranks if by_rank[r].kv_utilization < self.kv_spillover_ceiling]
            if not kv_ok:
                chosen = least_rank
                reason = "spillover_kv"
            else:
                cap = self.aclgraph_decode_cap
                has_under_cap = (
                    cap is not None
                    and any(by_rank[r].active_seqs < cap for r in range(self.dp_size))
                )
                cap_ok = (
                    [r for r in kv_ok if by_rank[r].active_seqs < cap]
                    if has_under_cap
                    else kv_ok
                )
                if not cap_ok:
                    chosen = least_rank
                    reason = "spillover_graph_cap"
                else:
                    load_ok = [r for r in cap_ok if eff[r] <= min_load + self.load_slack]
                    if load_ok:
                        # Pick least-loaded among eligible warm owners (tie-break: freshest timestamp).
                        chosen = min(load_ok, key=lambda r: (eff[r], -owners[r], r))
                        reason = "prefix_hit"
                    else:
                        chosen = least_rank
                        reason = "spillover_load"

        # Physical KV hit occurs whenever the chosen rank already holds the prefix in cache.
        hit_tokens = matched if (matched > 0 and chosen in owners) else 0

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


@dataclass(frozen=True)
class SimulatedRequest:
    """One synthetic multi-tenant request for DP routing evaluation."""

    req_id: str
    tenant_id: int
    arrival_s: float
    token_ids: tuple[int, ...]
    output_tokens: int = 64


def generate_multi_tenant_workload(
    num_tenants: int = 12,
    turns_per_tenant: int = 6,
    shared_prefix_tokens: int = 1024,
    unique_tail_tokens: int = 256,
    output_tokens: int = 64,
    arrival_rate_rps: float = 8.0,
    seed: int = 20261230,
) -> list[SimulatedRequest]:
    """Generate a shuffled multi-tenant Agent workload with deterministic shared prefixes."""
    import random

    rng = random.Random(seed)
    check(num_tenants >= 1 and turns_per_tenant >= 1, "num_tenants and turns_per_tenant >= 1")
    check(arrival_rate_rps > 0.0, "arrival_rate_rps must be > 0")
    tenant_prefixes = [
        tuple(10000 + t * 2000 + i for i in range(shared_prefix_tokens))
        for t in range(num_tenants)
    ]
    schedule = [(t, turn) for t in range(num_tenants) for turn in range(turns_per_tenant)]
    rng.shuffle(schedule)
    requests = []
    t_now = 0.0
    for idx, (tenant, turn) in enumerate(schedule):
        dt = rng.expovariate(arrival_rate_rps)
        t_now += dt
        tail = tuple(rng.randrange(1, 9000) for _ in range(unique_tail_tokens))
        # Later turns append growing history onto the tenant system prefix.
        history = tuple(50000 + tenant * 100 + k for k in range(turn * 64))
        tokens = tenant_prefixes[tenant] + history + tail
        requests.append(
            SimulatedRequest(
                req_id=f"t{tenant}-r{turn}-{idx}",
                tenant_id=tenant,
                arrival_s=round(t_now, 6),
                token_ids=tokens,
                output_tokens=output_tokens,
            )
        )
    return requests


def jains_fairness_index(values: list[float]) -> float:
    """Jain's fairness index in ``(0, 1]`` (1.0 = perfectly balanced across ranks)."""
    if not values:
        return 1.0
    s = sum(values)
    sq = sum(v * v for v in values)
    if sq == 0.0:
        return 1.0
    return round((s * s) / (len(values) * sq), 6)


def simulate_dp_routing(
    requests: list[SimulatedRequest],
    *,
    policy: str = "prefix_sticky",
    dp_size: int = 2,
    prefill_tok_per_s: float = 12000.0,
    decode_tok_per_s: float = 35.0,
    kv_capacity_tokens_per_rank: int = 65536,
    aclgraph_decode_cap: int | None = None,
    slo: tuple[float, float] = (6000.0, 700.0),
    router_kwargs: dict | None = None,
) -> dict:
    """Discrete-event multi-rank DP replay simulator measuring prefix hit, TTFT, TPOT, and fairness.

    When ``aclgraph_decode_cap`` is provided (e.g. ``16`` for 910C ``dp2-tp1-les`` with
    ``slots=128, top_k=8``), models both graph-cap overflow (``active_seqs + 1 > cap``)
    and prefix-miss mixed-batch ``FULL_DECODE_ONLY`` graph breaks.  Defaults to ``None``
    for 100% backward compatibility with existing simulations.
    """
    check(type(dp_size) is int and dp_size >= 1, "dp_size >= 1")
    if aclgraph_decode_cap is not None:
        check(type(aclgraph_decode_cap) is int and aclgraph_decode_cap >= 1, "aclgraph_decode_cap >= 1")
    rkw = dict(router_kwargs or {})
    if policy == "prefix_sticky" and aclgraph_decode_cap is not None and "aclgraph_decode_cap" not in rkw:
        rkw["aclgraph_decode_cap"] = aclgraph_decode_cap
    router = build_dp_router(policy=policy, dp_size=dp_size, **rkw)
    # Per-rank active job finish events: list of (finish_s, token_footprint).
    active: list[list[tuple[float, int]]] = [[] for _ in range(dp_size)]
    rank_counts = [0] * dp_size
    rank_prefill_tokens = [0] * dp_size
    rank_saved_tokens = [0] * dp_size
    ttfts_ms: list[float] = []
    tpots_ms: list[float] = []
    decisions: list[dict] = []
    total_prompt_tokens = 0
    total_saved_tokens = 0
    total_output_tokens = 0
    max_load_gap = 0.0
    graph_overflow_events = 0
    mixed_batch_graph_breaks = 0
    slo_achieved = 0
    first_arrival: float | None = None
    last_finish = 0.0

    for req in sorted(requests, key=lambda r: r.arrival_s):
        now = req.arrival_s
        if first_arrival is None:
            first_arrival = now
        # Retire completed requests on every rank.
        loads: list[RankLoadState] = []
        for r in range(dp_size):
            active[r] = [(fin, tok) for fin, tok in active[r] if fin > now]
            act_seqs = len(active[r])
            act_toks = sum(tok for _, tok in active[r])
            kv_util = min(1.0, act_toks / max(1, kv_capacity_tokens_per_rank))
            loads.append(RankLoadState(rank=r, active_seqs=act_seqs, active_tokens=act_toks, kv_utilization=kv_util))

        dec = router.route(req.token_ids, loads, now=now)
        prompt_len = len(req.token_ids)
        eff_prefill = max(1, prompt_len - dec.matched_tokens)
        # Queueing + effective prefill latency model (ms).
        rank_load_seqs = loads[dec.rank].active_seqs
        graph_overflow = bool(
            aclgraph_decode_cap is not None and (rank_load_seqs + 1) > aclgraph_decode_cap
        )
        miss_break = bool(
            aclgraph_decode_cap is not None and rank_load_seqs > 0 and eff_prefill >= 256
        )
        if graph_overflow:
            graph_overflow_events += 1
        if miss_break:
            mixed_batch_graph_breaks += 1

        prefill_mult = 1.0 + 0.12 * rank_load_seqs
        decode_mult = 1.0 + 0.04 * rank_load_seqs
        if aclgraph_decode_cap is not None:
            # Breakable FULL_DECODE_ONLY ACLGraph penalties: overflow above bs=cap or mixed-batch miss break.
            if graph_overflow:
                decode_mult *= 1.85
                prefill_mult *= 1.25
            if miss_break:
                miss_ratio = min(1.0, eff_prefill / max(1.0, float(prompt_len)))
                decode_mult *= 1.0 + 2.2 * miss_ratio
                prefill_mult *= 1.0 + 0.65 * miss_ratio

        prefill_s = (eff_prefill / prefill_tok_per_s) * prefill_mult
        decode_s = (req.output_tokens / decode_tok_per_s) * decode_mult
        finish_s = now + prefill_s + decode_s
        last_finish = max(last_finish, finish_s)
        active[dec.rank].append((finish_s, prompt_len + req.output_tokens))

        ttft_ms = prefill_s * 1000.0
        tpot_ms = (decode_s * 1000.0) / max(1, req.output_tokens)
        if ttft_ms <= slo[0] and tpot_ms <= slo[1]:
            slo_achieved += 1

        rank_counts[dec.rank] += 1
        rank_prefill_tokens[dec.rank] += eff_prefill
        rank_saved_tokens[dec.rank] += dec.matched_tokens
        total_prompt_tokens += prompt_len
        total_saved_tokens += dec.matched_tokens
        total_output_tokens += req.output_tokens
        ttfts_ms.append(ttft_ms)
        tpots_ms.append(tpot_ms)
        max_load_gap = max(max_load_gap, dec.chosen_load - dec.min_load)
        decisions.append(
            dict(
                req_id=req.req_id,
                rank=dec.rank,
                reason=dec.reason,
                matched_tokens=dec.matched_tokens,
                prompt_tokens=prompt_len,
                ttft_ms=round(ttft_ms, 3),
                tpot_ms=round(tpot_ms, 3),
                graph_overflow=graph_overflow,
                mixed_batch_break=miss_break,
                load_gap=round(dec.chosen_load - dec.min_load, 4),
            )
        )

    ttfts_sorted = sorted(ttfts_ms)
    tpots_sorted = sorted(tpots_ms)

    def pct(arr, q):
        if not arr:
            return 0.0
        idx = min(len(arr) - 1, max(0, int(math.ceil(q * len(arr))) - 1))
        return round(arr[idx], 3)

    span_s = max(1e-6, (last_finish - (first_arrival or 0.0))) if requests else 0.0
    mean_count = sum(rank_counts) / dp_size if dp_size else 0.0
    imbalance = (max(rank_counts) / mean_count) if mean_count > 0 else 1.0
    hit_requests = sum(1 for d in decisions if d["matched_tokens"] > 0)
    return dict(
        policy=policy,
        dp_size=dp_size,
        requests=len(requests),
        hit_requests=hit_requests,
        request_hit_rate=round(hit_requests / len(requests), 4) if requests else 0.0,
        total_prompt_tokens=total_prompt_tokens,
        total_saved_tokens=total_saved_tokens,
        token_hit_rate=round(total_saved_tokens / total_prompt_tokens, 4) if total_prompt_tokens else 0.0,
        ttft_mean_ms=round(sum(ttfts_ms) / len(ttfts_ms), 3) if ttfts_ms else 0.0,
        ttft_p50_ms=pct(ttfts_sorted, 0.50),
        ttft_p95_ms=pct(ttfts_sorted, 0.95),
        tpot_p50_ms=pct(tpots_sorted, 0.50),
        tpot_p95_ms=pct(tpots_sorted, 0.95),
        estimated_tok_s=round(total_output_tokens / span_s, 3) if span_s > 0 else 0.0,
        goodput_rps=round(slo_achieved / span_s, 3) if span_s > 0 else 0.0,
        aclgraph_decode_cap=aclgraph_decode_cap,
        graph_overflow_events=graph_overflow_events,
        graph_overflow_rate=round(graph_overflow_events / len(requests), 4) if requests else 0.0,
        mixed_batch_graph_breaks=mixed_batch_graph_breaks,
        rank_counts=rank_counts,
        rank_prefill_tokens=rank_prefill_tokens,
        rank_saved_tokens=rank_saved_tokens,
        jains_fairness=jains_fairness_index([float(c) for c in rank_counts]),
        imbalance_ratio=round(imbalance, 4),
        max_load_gap=round(max_load_gap, 4),
        decisions=decisions,
    )


def recommend_dp_router_config(
    plan_spec: str,
    *,
    les_slots: int = 0,
    top_k_experts: int = 8,
    dp_size: int = 2,
) -> dict:
    """Recommend DP routing policy, ``load_slack``, and ``aclgraph_decode_cap`` for a plan.

    Under ``dp{2,4,8}-tp1-les`` with ``FULL_DECODE_ONLY`` Breakable ACLGraph, recommends
    ``policy="prefix_sticky"`` with tight ``load_slack=1.0`` and ``aclgraph_decode_cap =
    les_slots // top_k_experts`` (16 for 128 slots / top-8): preserves ~95.5% prefix hit
    while keeping all dies strictly inside the ``bs <= 16`` ACLGraph sweet spot (avoiding
    the ``slack=2.5`` skew overflow regression observed on 910C).
    """
    is_les = (les_slots > 0) or ("les" in plan_spec.lower())
    eff_slots = les_slots if les_slots > 0 else (128 if is_les else 0)
    if dp_size <= 1:
        return dict(
            plan=plan_spec,
            dp_size=dp_size,
            policy="none",
            load_slack=None,
            aclgraph_decode_cap=None,
            rationale="Single DP rank requires no cross-rank router.",
        )
    if is_les and eff_slots > 0:
        cap = max(1, eff_slots // max(1, top_k_experts))
        return dict(
            plan=plan_spec,
            dp_size=dp_size,
            policy="prefix_sticky",
            load_slack=1.0,
            aclgraph_decode_cap=cap,
            kv_spillover_ceiling=0.88,
            rationale=(
                f"LES Breakable FULL_DECODE_ONLY ACLGraph (cap={cap} seqs/die): tight "
                "load_slack=1.0 preserves ~95.5% prefix hit while keeping every die inside "
                f"bs<={cap} graph sweet spot (prevents slack=2.5 skew overflow)."
            ),
        )
    return dict(
        plan=plan_spec,
        dp_size=dp_size,
        policy="prefix_sticky",
        load_slack=2.0,
        aclgraph_decode_cap=None,
        kv_spillover_ceiling=0.88,
        rationale="Non-LES DP>1 layout: load_slack=2.0 maximizes prefix reuse with bounded skew.",
    )


def sweep_sticky_slack(
    requests: list[SimulatedRequest],
    *,
    dp_size: int = 2,
    slacks: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0),
    aclgraph_decode_cap: int | None = 16,
    **sim_kwargs,
) -> dict:
    """Sweep ``load_slack`` for ``prefix_sticky`` under an optional ``aclgraph_decode_cap``."""
    rows = []
    for sl in slacks:
        rkw = dict(sim_kwargs.get("router_kwargs") or {})
        rkw["load_slack"] = float(sl)
        kw = {k: v for k, v in sim_kwargs.items() if k != "router_kwargs"}
        res = simulate_dp_routing(
            requests,
            policy="prefix_sticky",
            dp_size=dp_size,
            aclgraph_decode_cap=aclgraph_decode_cap,
            router_kwargs=rkw,
            **kw,
        )
        rows.append(
            dict(
                load_slack=float(sl),
                token_hit_rate=res["token_hit_rate"],
                ttft_p95_ms=res["ttft_p95_ms"],
                tpot_p50_ms=res["tpot_p50_ms"],
                estimated_tok_s=res["estimated_tok_s"],
                goodput_rps=res["goodput_rps"],
                graph_overflow_events=res["graph_overflow_events"],
                mixed_batch_graph_breaks=res["mixed_batch_graph_breaks"],
                rank_counts=res["rank_counts"],
                jains_fairness=res["jains_fairness"],
            )
        )
    best = min(rows, key=lambda r: (r["graph_overflow_events"], r["ttft_p95_ms"], -r["token_hit_rate"]))
    return dict(
        dp_size=dp_size,
        aclgraph_decode_cap=aclgraph_decode_cap,
        recommended_slack=best["load_slack"],
        rows=rows,
    )


def compare_dp_policies(
    requests: list[SimulatedRequest],
    dp_size: int = 2,
    policies: tuple[str, ...] = ROUTING_POLICIES,
    **sim_kwargs,
) -> dict:
    """Compare multiple DP routing policies on the identical request trace."""
    runs = {
        p: simulate_dp_routing(requests, policy=p, dp_size=dp_size, **sim_kwargs)
        for p in policies
    }
    base = runs.get("round_robin") or next(iter(runs.values()))
    summary = []
    for p, res in runs.items():
        ttft_delta_pct = (
            (res["ttft_p95_ms"] / base["ttft_p95_ms"] - 1.0) * 100.0
            if base["ttft_p95_ms"] > 0
            else 0.0
        )
        summary.append(
            dict(
                policy=p,
                token_hit_rate=res["token_hit_rate"],
                request_hit_rate=res["request_hit_rate"],
                ttft_p95_ms=res["ttft_p95_ms"],
                ttft_p95_delta_pct=round(ttft_delta_pct, 2),
                tpot_p50_ms=res["tpot_p50_ms"],
                estimated_tok_s=res["estimated_tok_s"],
                graph_overflow_events=res["graph_overflow_events"],
                mixed_batch_graph_breaks=res["mixed_batch_graph_breaks"],
                jains_fairness=res["jains_fairness"],
                imbalance_ratio=res["imbalance_ratio"],
                max_load_gap=res["max_load_gap"],
            )
        )
    best = min(summary, key=lambda r: (r["ttft_p95_ms"], -r["token_hit_rate"]))
    return dict(
        dp_size=dp_size,
        requests=len(requests),
        baseline=base["policy"],
        best_policy=best["policy"],
        summary=summary,
        runs=runs,
    )
