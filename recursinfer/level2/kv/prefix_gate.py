"""Adaptive sub-block checkpoint gating, selective split, fork detection, and DP prefix affinity."""

from collections import OrderedDict
import hashlib
import struct
import time

from ...records import check


class ShortPrefixGate:
    """Frequency-and-threshold gate suppressing low-reuse sub-block checkpoint splits."""

    def __init__(self, instant_min=768, low_min=512, low_hits=3, ttl_s=180.0, max_keys=8192):
        check(type(instant_min) is int and instant_min > 0, "instant_min")
        check(type(low_min) is int and 0 < low_min <= instant_min, "low_min")
        check(type(low_hits) is int and low_hits >= 1, "low_hits")
        check(ttl_s > 0, "ttl_s")
        check(type(max_keys) is int and max_keys >= 1, "max_keys")
        self.instant_min = instant_min
        self.low_min = low_min
        self.low_hits = low_hits
        self.ttl_s = float(ttl_s)
        self.max_keys = max_keys
        self._counts = OrderedDict()
        self._memo = OrderedDict()
        self.stats = {
            "instant_allow": 0,
            "low_allow": 0,
            "low_suppress": 0,
            "below_min_suppress": 0,
        }

    def allow(self, token_ids, junction, request_id=None, now=None):
        """Return True if a checkpoint split at `junction` should be permitted."""
        if junction <= 0:
            return False
        if request_id is not None:
            memo_key = (request_id, junction)
            if memo_key in self._memo:
                return self._memo[memo_key]
        decision = self._evaluate(token_ids, junction, time.monotonic() if now is None else now)
        if request_id is not None:
            self._memo[(request_id, junction)] = decision
            while len(self._memo) > self.max_keys:
                self._memo.popitem(last=False)
        return decision

    def _evaluate(self, token_ids, junction, now):
        if junction >= self.instant_min:
            self.stats["instant_allow"] += 1
            return True
        if junction < self.low_min:
            self.stats["below_min_suppress"] += 1
            return False
        if not token_ids or len(token_ids) < junction:
            self.stats["low_suppress"] += 1
            return False
        h = hashlib.blake2b(digest_size=12)
        chunk = token_ids[:junction]
        h.update(struct.pack(f"<{len(chunk)}I", *(t & 0xFFFFFFFF for t in chunk)))
        key = h.digest()
        prev = self._counts.get(key)
        cnt = prev[0] + 1 if (prev is not None and (now - prev[1]) <= self.ttl_s) else 1
        self._counts[key] = (cnt, now)
        self._counts.move_to_end(key)
        while len(self._counts) > self.max_keys:
            self._counts.popitem(last=False)
        if cnt >= self.low_hits:
            self.stats["low_allow"] += 1
            return True
        self.stats["low_suppress"] += 1
        return False


def selective_split_tokens(
    start,
    count,
    prompt_end,
    junction,
    alignment,
    lookahead=1,
    shared_enabled=True,
    cold_tail=False,
):
    """Clip prefill tokens only at an approved shared-prefix junction (avoiding cold tail_boundary tax)."""
    if alignment <= 0 or count <= 0 or start >= prompt_end:
        return count
    proof_limit = prompt_end - max(1, lookahead)
    stop = min(start + count, prompt_end)
    candidates = []
    if cold_tail:
        candidates.append((proof_limit // alignment) * alignment)
    if shared_enabled and junction > 0:
        candidates.append(junction)
    return min(
        (
            point - start
            for point in candidates
            if start < point < stop and point <= proof_limit and point % alignment == 0
        ),
        default=count,
    )


def detect_fork_boundary(hashes_a, hashes_b, unit=128, tail_a=(), tail_b=()):
    """Find the full-grain sub-block fork boundary by comparing complete unit-token block hashes.

    Comparing full next-block hashes eliminates the 127/128 blind spot where two prompts share
    the first token after a boundary (e.g. chat template wrapper) and diverge later in the block.
    """
    check(type(unit) is int and unit > 0, "unit")
    common = 0
    for ha, hb in zip(hashes_a, hashes_b):
        if ha != hb:
            return common * unit
        common += 1
    if len(hashes_a) != len(hashes_b):
        return common * unit
    if tail_a != tail_b:
        return common * unit
    return 0


class PrefixDPIndex:
    """Rolling-hash prefix index for load-bounded DP prefix-affinity routing."""

    def __init__(self, stride=128, min_prefix=256, max_tokens=16384, ttl_s=600.0, max_entries=32768):
        check(type(stride) is int and stride > 0, "stride")
        check(type(min_prefix) is int and min_prefix >= stride, "min_prefix")
        self.stride = stride
        self.min_chunks = max(1, min_prefix // stride)
        self.max_tokens = max_tokens
        self.ttl_s = float(ttl_s)
        self.max_entries = max_entries
        self._map = OrderedDict()

    def prefix_hashes(self, token_ids):
        if not token_ids:
            return []
        n = min(len(token_ids), self.max_tokens)
        n_chunks = n // self.stride
        if n_chunks < self.min_chunks:
            return []
        out = []
        acc = hashlib.blake2b(digest_size=12)
        for c in range(n_chunks):
            chunk = token_ids[c * self.stride : (c + 1) * self.stride]
            acc.update(struct.pack(f"<{len(chunk)}I", *(t & 0xFFFFFFFF for t in chunk)))
            if c + 1 >= self.min_chunks:
                out.append(acc.digest())
        return out

    def select_dp(self, token_ids, loads, kv_usages=None, slack=1.0, kv_max=0.85, now=None):
        """Select a DP rank balancing deepest prefix hit against load slack and KV watermark."""
        check(len(loads) > 0, "loads")
        now = time.monotonic() if now is None else now
        hashes = self.prefix_hashes(token_ids)
        min_load = min(loads)
        chosen = None
        hit_depth = 0
        for idx in range(len(hashes) - 1, -1, -1):
            entry = self._map.get(hashes[idx])
            if entry is None:
                continue
            # Support multi-rank warm map {rank: ts} so spillover never clobbers warm owners.
            ranks_map = entry if isinstance(entry, dict) else {entry[0]: entry[1]}
            expired = [r for r, ts in ranks_map.items() if now - ts > self.ttl_s]
            for r in expired:
                del ranks_map[r]
            if not ranks_map:
                del self._map[hashes[idx]]
                continue
            eligible = [
                r for r in ranks_map
                if 0 <= r < len(loads)
                and (kv_usages is None or kv_usages[r] < kv_max)
                and loads[r] <= min_load + slack
            ]
            if eligible:
                # Pick least-loaded warm rank (tie-break by most recent hit)
                chosen = min(eligible, key=lambda r: (loads[r], -ranks_map[r], r))
                self._map.move_to_end(hashes[idx])
                hit_depth = (idx + self.min_chunks) * self.stride
                break
        if chosen is None:
            chosen = min(range(len(loads)), key=lambda i: (loads[i], i))
        for h in hashes:
            existing = self._map.get(h)
            if isinstance(existing, dict):
                existing[chosen] = now
            elif existing is not None:
                self._map[h] = {existing[0]: existing[1], chosen: now}
            else:
                self._map[h] = {chosen: now}
            self._map.move_to_end(h)
        while len(self._map) > self.max_entries:
            self._map.popitem(last=False)
        return chosen, hit_depth


def audit_eviction_cleanup(aliases_before, aliases_after, hash_after):
    """Verify an evicted physical block left zero dangling aliases and cleared its block hash."""
    clean = aliases_after == 0 and hash_after is None
    return {
        "aliases_before": aliases_before,
        "aliases_after": aliases_after,
        "hash_after_is_none": hash_after is None,
        "clean": clean,
    }
