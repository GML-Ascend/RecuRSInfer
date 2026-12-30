"""Closed-loop L2-KV x L2-SCHED runtime bridge orchestrator.

Composes modular L2-SCHED subsystems:
  - ``prefix_tree``: rolling-hash compressed trie + TinyLFU Dual-EMA residency index
  - ``hybrid_guard``: Qwen4 6-group hybrid-KV pre-admission guard & CoW calculator
  - ``aimd``: closed-loop AIMD headroom, hysteresis LES limiter, ACLGraph budget guard
with PR #6's ``KVPrefixController`` (with full fallback on ``origin/main``).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
import os

from ...level1.kv.layout import shared_prefix_savings
from .aimd import ACLGraphBudgetGuard, AdaptiveHeadroomController, LESRateLimiter
from .hybrid_guard import HybridKVAdmissionGuard, compute_cow_guard, to_group_specs
from .limits import ACLGRAPH_MIN_BUDGET, scheduling_limits
from .prefix_tree import (
    DualEMAPrefixIndex,
    PrefixTreeIndex,
    chunk_hashes,
    decompose_shared_prefix_groups,
    decompose_shared_prefix_groups_hashes,
)
from .strategies.common import env_bool, env_float, env_int, env_optional_int


@dataclass(frozen=True)
class KVBridgeConfig:
    """Immutable configuration for the L2-KV x L2-SCHED runtime bridge."""

    enabled: bool = False
    aclgraph_budget_floor: int | None = None
    full_guard: bool = False
    cow_guard: int = 0
    les_elevated_damp: float = 0.75
    les_elevated_threshold: float = 0.08
    les_critical_threshold: float = 0.18
    prefix_unit: int = 128
    prefix_ttl_s: float = 600.0
    prefix_max_entries: int = 32768
    subblock_min: int = 512
    block_size: int = 1152
    aimd_enabled: bool = True
    aimd_min_headroom: int = 0
    aimd_max_headroom: int = 12
    aimd_relax_steps: int = 16
    planner_watermark_cap_ratio: float = 0.08
    guard_min_free_reserve: int = 2
    prefix_caching_enabled: bool = True

    @classmethod
    def from_env(
        cls,
        block_size: int = 1152,
        prefix_caching_enabled: bool = True,
    ) -> "KVBridgeConfig":
        enabled = env_bool("RSI_KV_BRIDGE", False)
        explicit_floor = env_optional_int("RSI_ACLGRAPH_BUDGET_FLOOR")
        if explicit_floor is not None:
            floor: int | None = max(1, explicit_floor)
        elif enabled and os.environ.get("RSI_EXEC", "decode_graph") == "decode_graph":
            floor = ACLGRAPH_MIN_BUDGET
        else:
            floor = None
        damp = max(0.1, min(1.0, env_float("RSI_LES_ELEVATED_DAMP", 0.75)))
        return cls(
            enabled=enabled,
            aclgraph_budget_floor=floor,
            full_guard=env_bool("RSI_KV_FULL_GUARD", False),
            cow_guard=max(0, env_int("RSI_KV_COW_GUARD", 0)),
            les_elevated_damp=damp,
            les_elevated_threshold=max(0.0, min(1.0, env_float("RSI_LES_ELEVATED_THRESHOLD", 0.08))),
            les_critical_threshold=max(0.01, min(1.0, env_float("RSI_LES_CRITICAL_THRESHOLD", 0.18))),
            prefix_unit=max(16, env_int("RSI_PREFIX_UNIT", 128)),
            prefix_ttl_s=max(1.0, env_float("RSI_PREFIX_TTL_S", 600.0)),
            prefix_max_entries=max(64, env_int("RSI_PREFIX_MAX_ENTRIES", 32768)),
            subblock_min=max(64, env_int("RSI_SUBBLOCK_MIN", 512)),
            block_size=max(1, int(block_size or 1152)),
            aimd_enabled=env_bool("RSI_KV_AIMD", True),
            aimd_min_headroom=max(0, env_int("RSI_KV_AIMD_MIN", 0)),
            aimd_max_headroom=max(1, env_int("RSI_KV_AIMD_MAX", 12)),
            aimd_relax_steps=max(4, env_int("RSI_KV_AIMD_RELAX_STEPS", 16)),
            planner_watermark_cap_ratio=max(0.0, min(0.5, env_float("RSI_KV_PLANNER_WM_CAP", 0.08))),
            guard_min_free_reserve=max(0, env_int("RSI_KV_GUARD_RESERVE", 2)),
            prefix_caching_enabled=bool(prefix_caching_enabled),
        )


@dataclass
class KVBridgeTelemetry:
    """Auditable per-wave/per-run counters for L2-KV x L2-SCHED bridge decisions."""

    steps: int = 0
    normal_steps: int = 0
    elevated_steps: int = 0
    critical_steps: int = 0
    kv_throttle_steps: int = 0
    les_damp_steps: int = 0
    aclgraph_floor_clamps: int = 0
    full_guard_checks: int = 0
    full_guard_defers: int = 0
    prefix_groups_detected: int = 0
    prefill_tokens_saved: int = 0
    prefix_blocks_saved_est: int = 0
    subblock_cow_guards: int = 0
    aimd_increases: int = 0
    aimd_decreases: int = 0
    aimd_current_headroom: int = 0
    max_watermark_blocks: int = 0
    max_utilization: float = 0.0
    max_expert_miss_rate: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


class KVBridge:
    """Closed-loop runtime bridge coupling L2-KV (PR #6) into L2-SCHED."""

    def __init__(self, config: KVBridgeConfig, controller=None, full_guard=None):
        self.config = config
        self.telemetry = KVBridgeTelemetry()
        self.prefix_index = DualEMAPrefixIndex(
            unit=config.prefix_unit,
            ttl_s=config.prefix_ttl_s,
            max_entries=config.prefix_max_entries,
        )
        self.aimd = (
            AdaptiveHeadroomController(
                min_headroom=config.aimd_min_headroom,
                max_headroom=config.aimd_max_headroom,
                relax_steps=config.aimd_relax_steps,
            )
            if config.aimd_enabled
            else None
        )
        self.les_limiter = LESRateLimiter(
            elevated=config.les_elevated_threshold,
            critical=config.les_critical_threshold,
            elevated_damp=config.les_elevated_damp,
        )
        self.aclgraph_guard = ACLGraphBudgetGuard(floor=config.aclgraph_budget_floor)
        if controller is None and config.enabled:
            from ..kv.controller import KVPrefixController

            controller = KVPrefixController()
        self.controller = controller
        self._explicit_guard = full_guard
        self.full_guard = full_guard
        self.last_hint: dict | None = None
        self._last_predicted_peak: int | None = None
        self._hash_cache: OrderedDict[tuple, list[bytes]] = OrderedDict()
        self._hash_cache_cap: int = 4096
        self._hash_cache_hits: int = 0
        self._hash_cache_misses: int = 0

    def _hashes_for(self, req) -> list[bytes]:
        """Memoize rolling chunk hashes per ``(request_id, len(tokens))`` (bounded LRU)."""
        toks = getattr(req, "prompt_token_ids", None)
        if not toks:
            return []
        req_id = getattr(req, "request_id", None)
        if req_id is None:
            return chunk_hashes(toks, unit=self.config.prefix_unit)
        key = (req_id, len(toks))
        cached = self._hash_cache.get(key)
        if cached is not None:
            self._hash_cache.move_to_end(key)
            self._hash_cache_hits += 1
            return cached
        hashes = chunk_hashes(toks, unit=self.config.prefix_unit)
        self._hash_cache[key] = hashes
        if len(self._hash_cache) > self._hash_cache_cap:
            self._hash_cache.popitem(last=False)
        self._hash_cache_misses += 1
        return hashes

    @classmethod
    def from_env(cls, scheduler=None) -> "KVBridge | None":
        block_size = int(getattr(scheduler, "block_size", 1152) or 1152)
        cache_cfg = getattr(getattr(scheduler, "vllm_config", None), "cache_config", None)
        apc = getattr(cache_cfg, "enable_prefix_caching", True)
        if apc is None:
            apc = True
        cfg = KVBridgeConfig.from_env(block_size=block_size, prefix_caching_enabled=bool(apc))
        if not cfg.enabled and cfg.aclgraph_budget_floor is None and not cfg.full_guard:
            return None
        return cls(cfg)

    def _guard_for_sizes(self, sizes):
        if self._explicit_guard is not None:
            return self._explicit_guard
        if not self.config.full_guard:
            return None
        key = tuple(sizes)
        base_res = self.config.guard_min_free_reserve
        reserve = base_res + (self.aimd.headroom if self.aimd is not None else 0)
        if self.full_guard is None or getattr(self.full_guard, "sizes", None) != key:
            self.full_guard = HybridKVAdmissionGuard(sizes=key, min_free_reserve=reserve)
        else:
            self.full_guard.min_free_reserve = reserve
        return self.full_guard

    def read_expert_miss_rate(self, scheduler) -> float:
        """Read live LES expert_miss_rate from engine/KV manager or env override."""
        for obj in (getattr(scheduler, "kv_cache_manager", None), scheduler):
            if obj is None:
                continue
            val = getattr(obj, "expert_miss_rate", None)
            if val is not None:
                try:
                    return max(0.0, min(1.0, float(val)))
                except (TypeError, ValueError):
                    pass
        raw = os.environ.get("RSI_EXPERT_MISS_RATE")
        if raw:
            try:
                return max(0.0, min(1.0, float(raw)))
            except ValueError:
                pass
        return 0.0

    def step_limits(
        self,
        policy: dict,
        running: int,
        free_blocks: int,
        total_blocks: int,
        expert_miss_rate: float = 0.0,
    ) -> tuple[dict, dict | None]:
        """Advance L2-KV controller and merge limits with LES limiter, AIMD, & ACLGraph floor."""
        if self.controller is None:
            action = scheduling_limits(
                policy,
                running,
                total_blocks,
                budget_floor=self.config.aclgraph_budget_floor,
            )
            self.last_hint = None
            return action, None

        total = max(1, int(total_blocks))
        free = max(0, min(total, int(free_blocks)))
        miss = max(0.0, min(1.0, float(expert_miss_rate)))
        try:
            self.controller.on_step(free, total, expert_miss_rate=miss)
        except TypeError:
            self.controller.on_step(free, total)

        if hasattr(self.controller, "scheduling_limits_hint"):
            hint = dict(self.controller.scheduling_limits_hint(policy, running, total))
        else:
            base_wm = int(total * float(policy.get("reserve", 0.0)))
            dyn_wm = self.controller.watermark_blocks(total, running_reqs=running)
            pressure = getattr(self.controller, "pressure", "normal")
            throttle = pressure == "critical"
            seqs = max(1, int(running)) if throttle else max(int(running), int(policy.get("seqs", 16)))
            hint = {
                "seqs": seqs,
                "budget": int(policy.get("budget", 4096)),
                "watermark": max(base_wm, dyn_wm),
                "triggered": pressure != "normal",
                "throttle_prefill": throttle,
                "pressure": pressure,
                "expert_miss_rate": miss,
            }

        pressure = hint.get("pressure", "normal")
        # When L2-SCHED's peak-block planner is already active, cap the controller's
        # dynamic watermark to a lightweight burst cushion so we do not double-count
        # KV safety margins on tight hybrid-KV pools (e.g. Qwen4 56-block pool).
        if policy.get("planner") and self.config.planner_watermark_cap_ratio > 0:
            base_wm = int(total * float(policy.get("reserve", 0.0)))
            wm_cap = max(base_wm, int(round(total * self.config.planner_watermark_cap_ratio)))
            if int(hint.get("watermark", 0)) > wm_cap:
                hint["watermark"] = wm_cap
        if self.aimd is not None and self.aimd.headroom > 0:
            hint["watermark"] = min(total, int(hint.get("watermark", 0)) + self.aimd.headroom)
            hint["aimd_headroom"] = self.aimd.headroom

        # Apply hysteresis LES rate limiter (smooth elevated damping + critical throttle)
        if not hint.get("throttle_prefill", False):
            adj_seqs, damped, les_throttled = self.les_limiter.apply(hint["seqs"], running, miss)
            if les_throttled:
                hint["seqs"] = adj_seqs
                hint["throttle_prefill"] = True
                hint["pressure"] = "critical"
                pressure = "critical"
            elif damped:
                hint["seqs"] = adj_seqs
                hint["les_damped"] = True
                self.telemetry.les_damp_steps += 1
        else:
            self.les_limiter.update(miss)

        if pressure == "critical":
            self.prefix_index.evict_oldest_fraction(0.25)

        action = scheduling_limits(
            policy,
            running,
            total,
            kv_hint=hint,
            budget_floor=self.config.aclgraph_budget_floor,
        )

        t = self.telemetry
        t.steps += 1
        if pressure == "critical":
            t.critical_steps += 1
        elif pressure == "elevated":
            t.elevated_steps += 1
        else:
            t.normal_steps += 1
        if hint.get("throttle_prefill"):
            t.kv_throttle_steps += 1
        util = round(1.0 - free / total, 4)
        if util > t.max_utilization:
            t.max_utilization = util
        if miss > t.max_expert_miss_rate:
            t.max_expert_miss_rate = round(miss, 4)
        if action["watermark"] > t.max_watermark_blocks:
            t.max_watermark_blocks = int(action["watermark"])
        if self.aimd is not None:
            t.aimd_current_headroom = self.aimd.headroom

        self.last_hint = hint
        return action, hint

    def observe_step_outcome(
        self,
        preemptions: int = 0,
        actual_used_blocks: int | None = None,
        per_request_tokens=None,
    ) -> None:
        """Close the AIMD and ACLGraph feedback loops after engine.schedule() returns."""
        if per_request_tokens is not None:
            self.aclgraph_guard.observe_step(per_request_tokens)
        if self.aimd is None:
            return
        pressure = self.last_hint.get("pressure", "normal") if self.last_hint else "normal"
        delta = self.aimd.observe(
            preemptions=preemptions,
            pressure=pressure,
            predicted_peak=self._last_predicted_peak,
            actual_used=actual_used_blocks,
        )
        if delta > 0:
            self.telemetry.aimd_increases += 1
        elif delta < 0:
            self.telemetry.aimd_decreases += 1
        self.telemetry.aimd_current_headroom = self.aimd.headroom

    def clamp_budget(self, policy_budget: int, candidate_budget: int) -> int:
        """Enforce the ACLGraph Pareto budget floor without exceeding ``policy_budget``."""
        val, clamped = self.aclgraph_guard.clamp(policy_budget, candidate_budget)
        if clamped:
            self.telemetry.aclgraph_floor_clamps += 1
        return val

    def enrich_snapshot(
        self,
        snapshot: dict,
        live_reqs,
        pending_reqs,
        free_blocks: int | None = None,
        now: float | None = None,
    ) -> dict:
        """Inject Dual-EMA prefix hits, hierarchical prefix_groups, CoW guard, & hybrid guard."""
        if (
            self.controller is None
            and not self.config.full_guard
            and self._explicit_guard is None
            and self.config.cow_guard <= 0
        ):
            return snapshot

        enriched = dict(snapshot)
        live_list = list(live_reqs)
        pending_list = list(pending_reqs)
        bsize = max(1, self.config.block_size)
        cached_tokens: list[int] = []
        explicit_cached: list[int] = []
        prefix_heats: list[float] = []
        any_cached = False
        any_explicit_cached = False

        if self.config.prefix_caching_enabled:
            pending_hashes = [self._hashes_for(r) for r in pending_list]
            for req, hashes in zip(pending_list, pending_hashes):
                explicit = getattr(req, "num_cached_tokens", None)
                if explicit is None:
                    explicit = (
                        getattr(req, "num_computed_tokens", 0)
                        if getattr(req, "num_output_tokens", 0) == 0
                        else 0
                    )
                explicit_i = max(0, int(explicit or 0))
                inferred_i, heat = (
                    self.prefix_index.match_info_hashes(hashes, now=now) if hashes else (0, 0.0)
                )
                best = max(explicit_i, inferred_i)
                prompt_len = int(getattr(req, "num_prompt_tokens", getattr(req, "num_tokens", 0)) or 0)
                if prompt_len > 0:
                    best = min(best, max(0, prompt_len - 1))
                    explicit_i = min(explicit_i, max(0, prompt_len - 1))
                cached_tokens.append(best)
                explicit_cached.append(explicit_i)
                prefix_heats.append(heat)
                if best > 0:
                    any_cached = True
                if explicit_i > 0:
                    any_explicit_cached = True

            if any_cached:
                enriched["cached_tokens"] = cached_tokens
                enriched["prefix_heats"] = prefix_heats
                self.telemetry.prefill_tokens_saved += sum(cached_tokens)

            all_hashes = [self._hashes_for(r) for r in live_list] + pending_hashes
            if any(all_hashes):
                groups = decompose_shared_prefix_groups_hashes(all_hashes, unit=self.config.prefix_unit)
                if groups:
                    enriched["prefix_groups"] = groups
                    self.telemetry.prefix_groups_detected += len(groups)
                    specs = to_group_specs(snapshot.get("sizes", (bsize,)))
                    saved_est = sum(
                        shared_prefix_savings(specs, delta, len(members))
                        for delta, members in groups
                    )
                    self.telemetry.prefix_blocks_saved_est += saved_est

        # On tight KV pools (cap <= 128), do not charge dynamic sub-block CoW guard
        # from unverified PrefixTreeIndex inferences when the engine reports no explicit
        # APC hits; prevents phantom +4 block deductions on small hybrid pools.
        cap_blocks = int(snapshot.get("cap", 0) or 0)
        if 0 < cap_blocks <= 128:
            cow_inputs = explicit_cached if any_explicit_cached else ()
        else:
            cow_inputs = cached_tokens if any_cached else ()

        dyn_cow, sub_hits = compute_cow_guard(
            cow_inputs,
            block_size=bsize,
            subblock_min=self.config.subblock_min,
            base_cow_guard=self.config.cow_guard,
        )
        if sub_hits > 0:
            self.telemetry.subblock_cow_guards += 1
        if dyn_cow > 0:
            enriched["cow_guard"] = dyn_cow

        guard = self._guard_for_sizes(snapshot.get("sizes", (bsize,)))
        if guard is not None and free_blocks is not None:
            # Pass the live guard instance so optimize() updates guard.admitted/deferred
            # directly (scheduler.py strips non-JSON "full_guard" before emitting engine.jsonl),
            # while keeping JSON-serializable "full_guard_cfg" for deterministic offline replay.
            enriched["full_guard"] = guard
            guard_sizes = getattr(guard, "sizes", None)
            if guard_sizes is not None:
                enriched["full_guard_cfg"] = {
                    "sizes": list(guard_sizes),
                    "min_free_reserve": int(getattr(guard, "min_free_reserve", 2)),
                }
            enriched["free_blocks"] = int(free_blocks)
            self.telemetry.full_guard_checks += 1
        return enriched

    def record_admitted(self, requests, now: float | None = None) -> None:
        """Record newly admitted requests into the Dual-EMA prefix residency index."""
        if not self.config.prefix_caching_enabled:
            return
        if self.controller is not None and getattr(self.controller, "pressure", "normal") == "critical":
            return
        for req in requests:
            hashes = self._hashes_for(req)
            if hashes:
                self.prefix_index.record_hashes(hashes, now=now)

    def audit_snapshot(self) -> dict:
        """Structured, JSON-serializable telemetry for engine.jsonl & audit reports."""
        if self.full_guard is not None:
            self.telemetry.full_guard_defers = int(getattr(self.full_guard, "deferred", 0))
        out = {
            "telemetry": self.telemetry.to_dict(),
            "prefix_index": self.prefix_index.stats(),
            "prefix_index_entries": self.prefix_index.size,
            "hash_cache": {
                "entries": len(self._hash_cache),
                "hits": self._hash_cache_hits,
                "misses": self._hash_cache_misses,
            },
            "budget_floor": self.config.aclgraph_budget_floor,
            "aclgraph_decode_ratio": self.aclgraph_guard.aclgraph_decode_ratio,
        }
        if self.controller is not None:
            out["controller"] = self.controller.snapshot()
        if self.full_guard is not None:
            out["full_guard"] = {
                "admitted": self.full_guard.admitted,
                "deferred": self.full_guard.deferred,
            }
        return out

    def snapshot_state(self) -> dict:
        """Persist closed-loop AIMD and LES state across replay waves."""
        if self.full_guard is not None:
            self.telemetry.full_guard_defers = int(getattr(self.full_guard, "deferred", 0))
        return {
            "aimd": self.aimd.snapshot() if self.aimd is not None else None,
            "les_tier": self.les_limiter.tier,
            "telemetry": self.telemetry.to_dict(),
        }

    def restore_state(self, state: dict) -> None:
        """Restore persisted AIMD and LES state."""
        if self.aimd is not None and isinstance(state.get("aimd"), dict):
            self.aimd.restore(state["aimd"])
            self.telemetry.aimd_current_headroom = self.aimd.headroom
        if isinstance(state.get("les_tier"), str):
            self.les_limiter.tier = state["les_tier"]


def kv_bridge_from_env(scheduler=None) -> KVBridge | None:
    """Factory returning a ``KVBridge`` when enabled by env, else ``None``."""
    return KVBridge.from_env(scheduler=scheduler)
