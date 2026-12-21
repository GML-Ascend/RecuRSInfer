"""Non-invasive scheduling overlay for vLLM-Ascend 0.34.0 baseline (397f70e).

Loaded only through ``--scheduler-cls sched_overlay.adaptive_scheduler.AdaptiveFairScheduler``
plus ``PYTHONPATH=<this directory>``.  It does NOT modify any file in the vllm-ascend
checkout or site-packages.

Two independent mechanisms (each can be switched off via env for A/B tests):

1. Short-request-first (SRF) waiting queue with aging (reuses vllm_ascend's
   ShortRequestFirstRequestQueue, but works with the synchronous scheduler too).
2. Decode-aware dynamic prefill chunk cap: when decode requests are resident and
   waiting work exists, cap long-prefill chunks so a cold prompt cannot
   monopolize a whole engine step (VelServe / P-PAS motivation).  The cap is
   also nudged by a simple step-time feedback loop when SCHED_TARGET_TBT_MS > 0.
"""
from __future__ import annotations

import logging
import math
import os
import time
import types
from collections import deque
from typing import Any

from vllm.v1.core.sched.async_scheduler import AsyncScheduler as _BaseScheduler
from vllm.v1.core.sched.request_queue import SchedulingPolicy

logger = logging.getLogger("sched_overlay")


def _env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() not in ("0", "false", "no", "off", "")


def _remaining_prompt_tokens(req: Any) -> int:
    total = int(getattr(req, "num_prompt_tokens", 0) or 0)
    if total <= 0:
        pids = getattr(req, "prompt_token_ids", None)
        total = len(pids) if pids else 0
    done = int(getattr(req, "num_computed_tokens", 0) or 0)
    return max(0, total - done)


class AgingRequestQueue:
    """Continuous aging-priority queue (Aging+APC, arXiv:2606.09061 Eq.1/4).

    Priority key (max-heap): K_i = -alpha * a_i - beta * r_i, where a_i is
    enqueue time and r_i is remaining prefill tokens.  Equivalently this is
    alpha*(t-a_i) + beta_neg*r_i with beta_neg=-beta, ignoring the shared
    alpha*t term.  No hard short/long threshold or starvation timeout is used;
    an old long request smoothly overtakes new short requests as its wait grows
    relative to the remaining-work gap.
    """

    def __init__(self, alpha: float = 1000.0, beta: float = 1.0) -> None:
        self.alpha = float(alpha)
        self.beta = float(beta)
        self._t0 = time.monotonic()
        self._entries: list[tuple[Any, float]] = []
        self._arrival_by_id: dict[str, float] = {}

    @staticmethod
    def _rid(req: Any) -> str:
        return str(getattr(req, "request_id", id(req)))

    def _score(self, entry: tuple[Any, float]) -> float:
        req, arrival = entry
        # Shift by t0 to avoid large absolute monotonic timestamps.
        return -self.alpha * (arrival - self._t0) - self.beta * _remaining_prompt_tokens(req)

    def _best_index(self) -> int:
        if not self._entries:
            raise IndexError("AgingRequestQueue is empty")
        best_i = 0
        best_s = self._score(self._entries[0])
        for i in range(1, len(self._entries)):
            s = self._score(self._entries[i])
            if s > best_s:
                best_s = s
                best_i = i
        return best_i

    def add_request(self, request: Any) -> None:
        rid = self._rid(request)
        if any(self._rid(r) == rid for r, _ in self._entries):
            return
        arrival = self._arrival_by_id.get(rid)
        if arrival is None:
            arrival = time.monotonic()
            self._arrival_by_id[rid] = arrival
        self._entries.append((request, arrival))

    def prepend_request(self, request: Any) -> None:
        # Preserve the original enqueue timestamp for fairness if known.
        self.add_request(request)

    def prepend_requests(self, requests: Any) -> None:
        for req in requests:
            self.add_request(req)

    def pop_request(self) -> Any:
        i = self._best_index()
        req, _ = self._entries.pop(i)
        return req

    def peek_request(self) -> Any:
        return self._entries[self._best_index()][0]

    def remove_request(self, request: Any) -> None:
        rid = self._rid(request)
        self._entries = [(r, a) for (r, a) in self._entries if self._rid(r) != rid]

    def remove_requests(self, requests: Any) -> None:
        rids = {self._rid(req) for req in requests}
        self._entries = [(r, a) for (r, a) in self._entries if self._rid(r) not in rids]

    def __bool__(self) -> bool:
        return bool(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self):
        return iter([r for r, _ in self._entries])


class EWSJFRequestQueue:
    """Normalized EWSJF queue (EWSJF, arXiv:2601.21758 Eq.1).

    Paper score: Score(r,q) = q_f * (w_base + w_urgency * C_s
                                      + w_fairness * log(b+1)),
    with C_s = W_t / C_prefill(b).  This engineering variant uses two
    prompt-length queues separated by ``threshold`` and normalizes prompt
    cost in 1024-token units so the three tunable terms stay comparable:
        cost_units = max(0.25, prompt_tokens / 1024)
        C_s        = wait_seconds / cost_units
        q_f        = queue_weight (short=q_short, long=q_long)
        score      = q_f * (w_base + w_urgency*C_s
                            + w_fairness*log1p(cost_units))
    Ties keep the earliest insertion order; all weights are env-tunable.
    Disabled unless SCHED_EWSJF_QUEUE=1.
    """

    def __init__(
        self,
        threshold: int = 1024,
        w_base: float = 1.0,
        w_urgency: float = 2.0,
        w_fairness: float = 0.5,
        q_short: float = 1.2,
        q_long: float = 1.0,
    ) -> None:
        self.threshold = int(threshold)
        self.w_base = float(w_base)
        self.w_urgency = float(w_urgency)
        self.w_fairness = float(w_fairness)
        self.q_short = float(q_short)
        self.q_long = float(q_long)
        self._entries: list[tuple[Any, float]] = []
        self._arrival_by_id: dict[str, float] = {}

    @staticmethod
    def _rid(req: Any) -> str:
        return str(getattr(req, "request_id", id(req)))

    @staticmethod
    def _prompt_tokens(req: Any) -> int:
        total = int(getattr(req, "num_prompt_tokens", 0) or 0)
        if total <= 0:
            pids = getattr(req, "prompt_token_ids", None)
            total = len(pids) if pids else 0
        return max(1, total)

    def _score(self, entry: tuple[Any, float], now: float) -> float:
        req, arrival = entry
        b = self._prompt_tokens(req)
        cost = max(0.25, b / 1024.0)
        wait_s = max(0.0, now - arrival)
        c_s = wait_s / cost
        q_f = self.q_short if b <= self.threshold else self.q_long
        return q_f * (
            self.w_base
            + self.w_urgency * c_s
            + self.w_fairness * math.log1p(cost)
        )

    def _best_index(self, now: float | None = None) -> int:
        if not self._entries:
            raise IndexError("EWSJFRequestQueue is empty")
        if now is None:
            now = time.monotonic()
        best_i = 0
        best_s = self._score(self._entries[0], now)
        for i in range(1, len(self._entries)):
            s = self._score(self._entries[i], now)
            if s > best_s:
                best_s = s
                best_i = i
        return best_i

    def add_request(self, request: Any) -> None:
        rid = self._rid(request)
        if any(self._rid(r) == rid for r, _ in self._entries):
            return
        arrival = self._arrival_by_id.get(rid)
        if arrival is None:
            arrival = time.monotonic()
            self._arrival_by_id[rid] = arrival
        self._entries.append((request, arrival))

    def prepend_request(self, request: Any) -> None:
        self.add_request(request)

    def prepend_requests(self, requests: Any) -> None:
        for req in requests:
            self.add_request(req)

    def pop_request(self) -> Any:
        i = self._best_index()
        req, _ = self._entries.pop(i)
        return req

    def peek_request(self) -> Any:
        now = time.monotonic()
        return self._entries[self._best_index(now)][0]

    def remove_request(self, request: Any) -> None:
        rid = self._rid(request)
        self._entries = [(r, a) for (r, a) in self._entries if self._rid(r) != rid]

    def remove_requests(self, requests: Any) -> None:
        rids = {self._rid(req) for req in requests}
        self._entries = [(r, a) for (r, a) in self._entries if self._rid(r) not in rids]

    def __bool__(self) -> bool:
        return bool(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self):
        return iter([r for r, _ in self._entries])


class AdaptiveFairScheduler(_BaseScheduler):
    """Async Scheduler + SRF waiting queue + decode-aware dynamic prefill cap."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        self._srf_enabled = _env_bool("SCHED_SRF_ENABLED", True)
        self._srf_threshold = int(os.environ.get("SCHED_SRF_THRESHOLD", "1024"))
        self._srf_long_wait_ms = float(os.environ.get("SCHED_SRF_LONG_MAX_WAIT_MS", "2000"))
        # R26 soft admission: limit the number of simultaneously running long
        # prompt prefills without lowering max-num-seqs.  While the limit is
        # reached and short requests are waiting, the waiting queue prefers
        # short work and defers long-request admission; when no short request
        # is waiting it stays work-conserving and admits long work normally.
        self._long_admit_enabled = _env_bool("SCHED_LONG_ADMIT_ENABLED", False)
        self._long_admit_max = int(os.environ.get("SCHED_LONG_ADMIT_MAX", "0"))
        self._long_admit_threshold = int(os.environ.get(
            "SCHED_LONG_ADMIT_THRESHOLD", str(self._srf_threshold)))
        self._long_admit_blocked = 0
        # R32 dynamic soft-admission relief: keep the steady-state active-long
        # prefill cap (usually 1), but temporarily raise it to RELIEF_MAX when
        # an aged long request has waited >= RELIEF_MS or the short queue has
        # drained to <= RELIEF_SHORT_MAX requests.  This is the SRF aging x
        # soft-admission x P-PAS+ fusion for suppressing long-TTFT tails.
        self._long_admit_relief_enabled = _env_bool("SCHED_LONG_ADMIT_RELIEF", False)
        self._long_admit_relief_ms = float(os.environ.get("SCHED_LONG_ADMIT_RELIEF_MS", "2000"))
        self._long_admit_relief_short_max = int(os.environ.get(
            "SCHED_LONG_ADMIT_RELIEF_SHORT_MAX", "-1"))
        self._long_admit_relief_max = int(os.environ.get("SCHED_LONG_ADMIT_RELIEF_MAX", "2"))
        self._long_admit_relief_require_both = _env_bool(
            "SCHED_LONG_ADMIT_RELIEF_REQUIRE_BOTH", False)
        self._long_admit_relief_steps = 0
        # R47 waiting-depth adaptive soft admission: keep the steady-state
        # active-long cap (usually 1) under normal queue depth, but when the
        # waiting queue grows past WAIT_HIGH (deep overload / oversubscription)
        # raise the cap to HIGH_MAX until the queue drains below WAIT_LOW
        # (hysteresis).  Goal: recover the TPOT cost that max1 pays in c48
        # overload while keeping short-request TTFT protection.
        self._long_admit_adapt_enabled = _env_bool("SCHED_LONG_ADMIT_ADAPT", False)
        self._long_admit_wait_high = int(os.environ.get("SCHED_LONG_ADMIT_WAIT_HIGH", "24"))
        self._long_admit_wait_low = int(os.environ.get("SCHED_LONG_ADMIT_WAIT_LOW", "16"))
        self._long_admit_high_max = int(os.environ.get("SCHED_LONG_ADMIT_HIGH_MAX", "2"))
        self._long_admit_high = False
        self._long_admit_adapt_steps = 0
        # R48 strict short priority under deep waiting: when the total SRF
        # waiting depth reaches STRICT_SHORT_WAIT_HIGH, bypass SRF aging
        # promotion of long requests so waiting short requests are always
        # dispatched first; resume normal aging once depth falls to LOW
        # (hysteresis). 0 disables.
        self._strict_short_high = int(os.environ.get("SCHED_STRICT_SHORT_WAIT_HIGH", "0"))
        self._strict_short_low = int(os.environ.get("SCHED_STRICT_SHORT_WAIT_LOW", "0"))
        self._strict_short_on = False
        self._strict_short_steps = 0
        self._aging_enabled = _env_bool("SCHED_AGING_QUEUE", False)
        self._aging_alpha = float(os.environ.get("SCHED_AGING_ALPHA", "1000"))
        self._aging_beta = float(os.environ.get("SCHED_AGING_BETA", "1.0"))
        self._ewsjf_enabled = _env_bool("SCHED_EWSJF_QUEUE", False)
        self._ewsjf_threshold = int(os.environ.get("SCHED_EWSJF_THRESHOLD", "1024"))
        self._ewsjf_w_base = float(os.environ.get("SCHED_EWSJF_W_BASE", "1.0"))
        self._ewsjf_w_urgency = float(os.environ.get("SCHED_EWSJF_W_URGENCY", "2.0"))
        self._ewsjf_w_fairness = float(os.environ.get("SCHED_EWSJF_W_FAIRNESS", "0.5"))
        self._ewsjf_q_short = float(os.environ.get("SCHED_EWSJF_Q_SHORT", "1.2"))
        self._ewsjf_q_long = float(os.environ.get("SCHED_EWSJF_Q_LONG", "1.0"))
        if self._ewsjf_enabled:
            if len(self.waiting):
                raise RuntimeError("EWSJF waiting queue must be installed before admission")
            self.waiting = EWSJFRequestQueue(
                threshold=self._ewsjf_threshold,
                w_base=self._ewsjf_w_base,
                w_urgency=self._ewsjf_w_urgency,
                w_fairness=self._ewsjf_w_fairness,
                q_short=self._ewsjf_q_short,
                q_long=self._ewsjf_q_long,
            )
            logger.info(
                "AdaptiveFairScheduler: EWSJF queue enabled threshold=%d w_base=%.2f "
                "w_urgency=%.2f w_fairness=%.2f q_short=%.2f q_long=%.2f",
                self._ewsjf_threshold, self._ewsjf_w_base,
                self._ewsjf_w_urgency, self._ewsjf_w_fairness,
                self._ewsjf_q_short, self._ewsjf_q_long,
            )
        elif self._aging_enabled:
            if len(self.waiting):
                raise RuntimeError("Aging waiting queue must be installed before admission")
            self.waiting = AgingRequestQueue(alpha=self._aging_alpha, beta=self._aging_beta)
            logger.info(
                "AdaptiveFairScheduler: Aging queue enabled alpha=%.2f beta=%.2f",
                self._aging_alpha, self._aging_beta,
            )
        elif self._srf_enabled and self.policy == SchedulingPolicy.FCFS:
            from vllm_ascend.core.short_request_first_scheduler import (
                ShortRequestFirstRequestQueue,
            )

            if not isinstance(self.waiting, ShortRequestFirstRequestQueue):
                if len(self.waiting):
                    raise RuntimeError("SRF waiting queue must be installed before admission")
                self.waiting = ShortRequestFirstRequestQueue(
                    policy=self.policy,
                    threshold=self._srf_threshold,
                    long_max_wait_ms=self._srf_long_wait_ms,
                    immediate_predicate=None,
                )
            logger.info(
                "AdaptiveFairScheduler: SRF queue enabled threshold=%d long_max_wait_ms=%.1f",
                self._srf_threshold,
                self._srf_long_wait_ms,
            )

        if self._long_admit_enabled and self._long_admit_max > 0:
            if not (hasattr(self.waiting, "_short_queue") and hasattr(self.waiting, "_long_queue")):
                logger.warning(
                    "AdaptiveFairScheduler: SCHED_LONG_ADMIT_ENABLED requires the SRF waiting queue; ignored"
                )
            else:
                queue = self.waiting
                scheduler = self
                orig_select = queue._select_schedulable_queue
                threshold = self._long_admit_threshold
                limit = self._long_admit_max
                relief_enabled = self._long_admit_relief_enabled
                relief_ms = self._long_admit_relief_ms
                relief_short_max = self._long_admit_relief_short_max
                relief_max = max(limit, self._long_admit_relief_max)
                relief_require_both = self._long_admit_relief_require_both
                adapt_enabled = self._long_admit_adapt_enabled
                wait_high = max(1, self._long_admit_wait_high)
                wait_low = max(0, min(self._long_admit_wait_low, wait_high))
                high_max = max(limit, self._long_admit_high_max)
                strict_high = max(0, self._strict_short_high)
                strict_low = max(0, min(self._strict_short_low, strict_high))
                scheduler = self

                def _select_with_soft_long(qself: Any) -> Any:
                    if qself._short_queue and qself._long_queue:
                        active_long = sum(
                            1 for r in scheduler.running
                            if getattr(r, "num_output_tokens", 0) == 0
                            and int(getattr(r, "num_prompt_tokens", 0) or 0) > threshold
                        )
                        limit_now = limit
                        if relief_enabled:
                            age_ok = False
                            short_ok = False
                            if relief_ms > 0:
                                fn = getattr(qself, "_long_head_wait_ms", None)
                                wait_ms = 0.0
                                if callable(fn):
                                    try:
                                        wait_ms = float(fn() or 0.0)
                                    except Exception:
                                        wait_ms = 0.0
                                if wait_ms >= relief_ms:
                                    age_ok = True
                            if relief_short_max >= 0 and len(qself._short_queue) <= relief_short_max:
                                short_ok = True
                            relax = (age_ok and short_ok) if relief_require_both else (age_ok or short_ok)
                            if relax:
                                limit_now = relief_max
                                scheduler._long_admit_relief_steps += 1
                        if adapt_enabled:
                            wlen = len(qself)
                            if scheduler._long_admit_high:
                                if wlen <= wait_low:
                                    scheduler._long_admit_high = False
                            elif wlen >= wait_high:
                                scheduler._long_admit_high = True
                            if scheduler._long_admit_high:
                                limit_now = max(limit_now, high_max)
                                scheduler._long_admit_adapt_steps += 1
                        if strict_high > 0:
                            wlen = len(qself)
                            if scheduler._strict_short_on:
                                if wlen <= strict_low:
                                    scheduler._strict_short_on = False
                            elif wlen >= strict_high:
                                scheduler._strict_short_on = True
                            if scheduler._strict_short_on:
                                scheduler._strict_short_steps += 1
                                return qself._short_queue
                        if active_long >= limit_now:
                            scheduler._long_admit_blocked += 1
                            return qself._short_queue
                    return orig_select()

                queue._select_schedulable_queue = types.MethodType(
                    _select_with_soft_long, queue)
                logger.info(
                    "AdaptiveFairScheduler: soft long admission enabled max_active_long=%d threshold=%d relief=%s max_relief=%d relief_ms=%.1f relief_short_max=%d require_both=%s adapt=%s wait_high=%d wait_low=%d high_max=%d strict_short_high=%d strict_short_low=%d",
                    self._long_admit_max, self._long_admit_threshold,
                    str(self._long_admit_relief_enabled), self._long_admit_relief_max,
                    self._long_admit_relief_ms, self._long_admit_relief_short_max,
                    str(self._long_admit_relief_require_both),
                    str(self._long_admit_adapt_enabled), self._long_admit_wait_high,
                    self._long_admit_wait_low, self._long_admit_high_max,
                    self._strict_short_high, self._strict_short_low,
                )

        self._dyn_cap_enabled = _env_bool("SCHED_DYNAMIC_CAP", True)
        self._cap_max = int(os.environ.get("SCHED_CAP_MAX", "2048"))
        self._cap_min = int(os.environ.get("SCHED_CAP_MIN", "256"))
        self._cap_init = int(os.environ.get("SCHED_CAP_INIT", str(min(self._cap_max, 1024))))
        self._cap = max(self._cap_min, min(self._cap_max, self._cap_init))
        # R49 short-waiting-aware two-level prefill chunk cap: when the SRF
        # waiting queue has short requests, use CAP_SHORT_WAIT (e.g. a smaller
        # chunk to protect short TTFT / decode steps); when no short request is
        # waiting, use CAP_NO_SHORT_WAIT (e.g. a larger chunk so long prompts
        # finish prefill faster and long TTFT tails shrink).  0 keeps the
        # existing static _cap behavior for that state.
        self._cap_short_wait = max(0, int(os.environ.get("SCHED_CAP_SHORT_WAIT", "0")))
        self._cap_no_short_wait = max(0, int(os.environ.get("SCHED_CAP_NO_SHORT_WAIT", "0")))
        # R52: gate the no-short-wait cap on *recent* short-request activity.
        # 0 disables the gate (legacy R49 behavior: no-short cap applies whenever
        # the short queue is empty).  When >0, CAP_NO_SHORT_WAIT is used only if
        # a short request was waiting within the last RECENT_MS milliseconds;
        # otherwise fall back to the static _cap.  This lets mixed workloads keep
        # brief 1536 windows after short bursts while pure-long runs never enter
        # the 1536 path that R50 showed to regress long c8.
        self._cap_no_short_recent_ms = max(
            0, int(os.environ.get("SCHED_CAP_NO_SHORT_RECENT_MS", "0"))
        )
        # R56: load-adaptive guard for the recent-short activity gate.  R55
        # showed the 1536 no-short window helps standard mixed loads but
        # regresses sustained high-backlog mixed c48.  When >0, the recent
        # gate is allowed to relax the cap only while the current waiting
        # queue is shorter than this threshold; under sustained backlog the
        # scheduler falls back to the static _cap (typically 1024).  0 keeps
        # the legacy R52 gate behavior unconditionally.
        self._cap_recent_max_wait = max(
            0, int(os.environ.get("SCHED_CAP_RECENT_MAX_WAIT", "0"))
        )
        # R59 long-tail guard for the recent-short activity gate.  R58 showed
        # the 1536 no-short window helps short TTFT under bursts but amplifies
        # long-request TTFT tails when an aged long request is waiting.  When
        # >0, only relax to CAP_NO_SHORT_WAIT while the oldest waiting long
        # request has waited less than this threshold; otherwise fall back to
        # the static _cap (typically 1024).  0 disables the guard.
        self._cap_recent_long_wait_ms = max(
            0.0, float(os.environ.get("SCHED_CAP_RECENT_LONG_WAIT_MS", "0"))
        )
        # R60 reverse aging release on the cap side: R59 showed that tightening
        # the recent-gate cap to 1024 once a long request had aged made burst
        # 1:4 long TTFT tails worse (the long head needs larger prefill chunks,
        # not smaller ones).  When >0 and the oldest waiting long request has
        # waited at least this many ms, temporarily release the prefill chunk
        # cap to AGED_RELEASE_CAP (e.g. 1536/2048) even if short requests are
        # waiting, so the aged long head can drain faster.  Default 0 disables.
        self._cap_aged_release_ms = max(
            0.0, float(os.environ.get("SCHED_CAP_AGED_RELEASE_MS", "0"))
        )
        self._cap_aged_release_cap = max(
            0, int(os.environ.get("SCHED_CAP_AGED_RELEASE_CAP", "0"))
        )
        # R61 coordinated reverse aging release on the token-budget side: R60
        # showed that raising the aged-long prefill cap to 2048 helps burst
        # mixed/1:1 short TTFT but can crowd short prefill tokens under 1:4
        # because the total step token budget stays at 2048.  When >0 and the
        # oldest waiting long request has waited at least BUDGET_AGED_RELEASE_MS,
        # raise the contention-time token budget to VALUE (e.g. 3072) so the
        # 2048-token aged long chunk still leaves headroom for short prefills
        # and decode tokens.  Default 0 disables.
        self._budget_aged_release_ms = max(
            0.0, float(os.environ.get("SCHED_BUDGET_AGED_RELEASE_MS", "0"))
        )
        self._budget_aged_release_value = max(
            0, int(os.environ.get("SCHED_BUDGET_AGED_RELEASE_VALUE", "0"))
        )
        self._budget_aged_release_steps = 0
        # R69 two-stage reverse aging release: stage 1 (earlier, gentle) raises
        # only the token budget to STAGE1_RELEASE_BUDGET once the oldest waiting
        # long request reaches STAGE1_RELEASE_MS; stage 2 remains the existing
        # cap+budget aged release (typically 2500ms -> cap2048 + budget2560).
        # Default 0 disables the stage-1 tier.
        self._stage1_release_ms = max(
            0.0, float(os.environ.get("SCHED_STAGE1_RELEASE_MS", "0"))
        )
        self._stage1_release_budget = max(
            0, int(os.environ.get("SCHED_STAGE1_RELEASE_BUDGET", "0"))
        )
        self._stage1_release_steps = 0
        # R65 short-queue gate for reverse aging release: R62/R63 showed D
        # (cap2048+budget2560@2500ms) wins standard mixed loads but burst 1:4
        # still pays short TTFT +5.3%.  When >0, aged release (cap and/or
        # budget side) is only allowed while the number of waiting short
        # requests is <= this threshold; under a deep short backlog the
        # scheduler keeps the base cap/budget to protect short TTFT.  0 means
        # no gate (legacy R60/R61 behavior).  Cap and budget gates are
        # independent so a budget-only or cap-only gate can be ablated.
        self._cap_aged_release_max_short = max(
            0, int(os.environ.get("SCHED_CAP_AGED_RELEASE_MAX_SHORT", "0"))
        )
        self._budget_aged_release_max_short = max(
            0, int(os.environ.get("SCHED_BUDGET_AGED_RELEASE_MAX_SHORT", "0"))
        )
        self._cap_aged_release_gated_steps = 0
        self._budget_aged_release_gated_steps = 0
        self._last_short_wait_t: float | None = None
        self._fixed_cap = int(os.environ.get("SCHED_CAP_FIXED", "0"))
        self._target_tbt_ms = float(os.environ.get("SCHED_TARGET_TBT_MS", "0"))
        self._step_mult = float(os.environ.get("SCHED_STEP_MULT", "1.5"))
        # Optional load-adaptive step token budget (0 = disabled).  When decode
        # requests are resident and waiting work exists, temporarily lower the
        # scheduler's total token budget so prefill chunks cannot crowd decode
        # steps.  Model runner buffers remain sized by the server config.
        self._tok_budget = int(os.environ.get("SCHED_TOKEN_BUDGET", "0"))
        # R35 dual-long prefill budget split: when the soft-admission relief (or
        # plain multiple-long admission) lets >=2 long prefills run at once,
        # divide the per-step long-prefill chunk cap among them so total prefill
        # token share stays at the single-prefill level.  Two long prompts then
        # make progress in parallel without delaying resident decodes / waiting
        # short requests as much as full-size chunks would.
        self._long_split_enabled = _env_bool("SCHED_LONG_PREFILL_SPLIT", False)
        self._long_split_div = max(1, int(os.environ.get("SCHED_LONG_PREFILL_SPLIT_DIV", "2")))
        self._long_split_min = int(os.environ.get("SCHED_LONG_PREFILL_SPLIT_MIN", "512"))
        # R36 short-guarded split: only halve the chunk when no short request is
        # waiting, so the throughput/TPOT benefit of two parallel long prefills
        # is kept while short requests never pay for the smaller chunks.
        self._long_split_no_short = _env_bool("SCHED_LONG_PREFILL_SPLIT_SHORT_GUARD", False)
        # R38 decode-slot guard: the real cost of halving long-prefill chunks is
        # that long prefills stay resident longer and keep competing with short
        # DECODES (not with the short waiting queue, which SRF already drains).
        # Split therefore only fires while the number of short requests actively
        # decoding stays at or below this allowance.
        self._long_split_decode_allow = int(
            os.environ.get("SCHED_LONG_PREFILL_SPLIT_DECODE_ALLOW", "-1")
        )
        self._long_split_guard_skips = 0
        self._long_split_steps = 0
        self._tok_budget_short = int(os.environ.get("SCHED_TOKEN_BUDGET_SHORT", "0"))
        self._tok_budget_long = int(os.environ.get("SCHED_TOKEN_BUDGET_LONG", "0"))
        # Queue-pressure-aware two-level budget: use LOW budget when the waiting
        # queue is at least WAIT_HIGH deep, otherwise HIGH budget.  0 disables.
        self._tok_budget_low = int(os.environ.get("SCHED_TOKEN_BUDGET_LOW", "0"))
        self._tok_budget_high = int(os.environ.get("SCHED_TOKEN_BUDGET_HIGH", "0"))
        self._budget_wait_high = int(os.environ.get("SCHED_BUDGET_WAIT_HIGH", "0"))
        # R39 decode-press-aware two-level budget: use LOW budget once the number
        # of active decode requests reaches ND_HIGH, otherwise HIGH budget.  The
        # idea is to keep high prefill budget during the prefill-heavy ramp (few
        # decodes, protects TTFT) and shrink to the low budget in the decode-heavy
        # steady state (protects TPOT / throughput, as static tb1024 did) without
        # paying tb1024's TTFT penalty for the whole run.  0 disables.
        self._budget_nd_high = int(os.environ.get("SCHED_BUDGET_ND_HIGH", "0"))
        self._budget_nd_low_steps = 0
        self._budget_nd_high_steps = 0
        # R42: long-request aging relief on top of the nd>=ND_HIGH low-budget
        # state.  While decode pressure keeps the scheduler in the LOW budget,
        # if the oldest waiting LONG request has already waited at least
        # LOW_LONG_WAIT_MS ms, this step uses the HIGH budget instead so the
        # long prefill can make progress and the long/total TTFT tail does not
        # get pushed out by the low budget.  0 disables.
        self._budget_low_long_wait_ms = float(
            os.environ.get("SCHED_BUDGET_LOW_LONG_WAIT_MS", "0"))
        self._budget_nd_low_relief_steps = 0
        # R43: long-prefill-step relief on top of the nd>=ND_HIGH low-budget
        # state.  The LOW budget (e.g. 1024) is shared with the active decode
        # tokens, so a long prefill chunk (capped at long_prefill_token_threshold
        # = 1024) loses ~nd tokens every step and a 4096-token prompt needs an
        # extra residual step.  When the running batch actually contains an
        # active long prefill (num_output_tokens==0, prompt>threshold,
        # remaining prompt>0), this step uses the HIGH budget so the chunk is
        # not truncated by decode tokens; decode-only steps stay on LOW budget
        # and keep the TPOT/throughput gain.  0/False disables.
        self._budget_low_long_prefill_relief = _env_bool(
            "SCHED_BUDGET_LOW_LONG_PREFILL_RELIEF", False)
        self._budget_nd_low_prefill_relief_steps = 0
        # R43 quota/rate cap on the LOW budget: after LOW_MAX_STREAK consecutive
        # LOW steps, force one HIGH step (then reset the streak).  This bounds
        # the fraction of LOW steps to K/(K+1) without relying on queue signals.
        # 0 disables.
        self._budget_low_max_streak = int(os.environ.get(
            "SCHED_BUDGET_LOW_MAX_STREAK", "0"))
        self._budget_nd_low_streak = 0
        self._budget_nd_low_quota_steps = 0
        self._tok_budget_changes = 0
        # VelServe-style tail-calibrated token budget (arXiv:2611.18392):
        # keep a rolling window of measured iteration latencies, estimate their
        # tail (default P95), and shrink the contention-time token budget when
        # the measured tail exceeds the target; grow it back when the engine
        # has enough latency headroom.  Disabled by default.
        self._velserve_enabled = _env_bool("SCHED_VELSERVE_ENABLED", False)
        self._velserve_target_ms = float(os.environ.get("SCHED_VELSERVE_TARGET_MS", "140"))
        self._velserve_min_budget = int(os.environ.get("SCHED_VELSERVE_MIN_BUDGET", "1024"))
        self._velserve_max_budget = int(os.environ.get("SCHED_VELSERVE_MAX_BUDGET", "2048"))
        self._velserve_window = int(os.environ.get("SCHED_VELSERVE_WINDOW", "128"))
        self._velserve_calib_every = int(os.environ.get("SCHED_VELSERVE_CALIB_EVERY", "32"))
        self._velserve_shrink = int(os.environ.get("SCHED_VELSERVE_SHRINK", "128"))
        self._velserve_grow = int(os.environ.get("SCHED_VELSERVE_GROW", "64"))
        self._velserve_budget = int(os.environ.get(
            "SCHED_VELSERVE_INIT_BUDGET", str(self._velserve_max_budget)))
        self._velserve_budget = max(
            self._velserve_min_budget, min(self._velserve_max_budget, self._velserve_budget))
        self._velserve_latencies: deque[float] = deque(maxlen=max(8, self._velserve_window))
        self._velserve_steps = 0
        self._velserve_late_steps = 0
        self._velserve_budget_changes = 0
        self._velserve_tail_ms = 0.0
        # SLOWeave-style deadline-aware adaptive prefill chunking (arXiv:2609.07883):
        # predict iteration latency T(nd, chunk) = base_per_decode * nd + slope * chunk
        # and cap the step token budget to the largest chunk whose predicted latency
        # stays within SCHED_DEADLINE_TARGET_MS.  The linear cost model is calibrated
        # online from decode-only and prefill iterations; no workload-specific tuning.
        self._deadline_chunk_enabled = _env_bool("SCHED_DEADLINE_CHUNK", False)
        self._deadline_target_ms = float(os.environ.get("SCHED_DEADLINE_TARGET_MS", "90"))
        self._deadline_min_budget = int(os.environ.get("SCHED_DEADLINE_MIN_BUDGET", "512"))
        self._deadline_max_budget = int(os.environ.get("SCHED_DEADLINE_MAX_BUDGET", "2048"))
        self._deadline_base_per_decode_ms = float(os.environ.get(
            "SCHED_DEADLINE_BASE_PER_DECODE_MS", "3.5"))
        self._deadline_slope_ms = float(os.environ.get(
            "SCHED_DEADLINE_SLOPE_MS_PER_TOKEN", "0.035"))
        self._deadline_steps = 0
        self._deadline_chunk_sum = 0
        self._deadline_budget_changes = 0
        self._dl_last_nd = 0
        self._dl_last_budget = 0
        self._dl_last_prefill_work = False
        # R22 combo: when P-PAS+ pressure and VelServe tail-budget are both
        # enabled, let VelServe's P95-calibrated budget drive the pressure cap
        # instead of the fixed PPAS Bcap (P-PAS decides *when*, VelServe *how
        # much*).  Non-pressure steps still use P-PAS Bmax.
        self._ppas_velserve_combo = _env_bool("SCHED_PPAS_VELSERVE_COMBO", False)
        # P-PAS / P-PAS+ prototype (arXiv:2608.15171).  Pressure is evaluated
        # every iteration from scheduler state; under pressure use Bcap, else
        # use Bmax.  P-PAS+: also treat one large running prefill overlapping
        # multiple active decodes as pressure even when the waiting queue is
        # empty.  Disabled by default so the existing overlay is unchanged.
        self._ppas_enabled = _env_bool("SCHED_PPAS_PLUS", False)
        self._ppas_bmax = int(os.environ.get("SCHED_PPAS_BMAX", "8192"))
        self._ppas_bcap = int(os.environ.get("SCHED_PPAS_BCAP", "2048"))
        self._ppas_nth = int(os.environ.get("SCHED_PPAS_NTH", "2"))
        self._ppas_nd_large = int(os.environ.get("SCHED_PPAS_ND_LARGE", "2"))
        self._ppas_tlarge = int(os.environ.get("SCHED_PPAS_TLARGE", "2048"))
        # Modified P-PAS+ extension: when pressure is caused only by long
        # prefills (no short request waiting), allow a larger relief budget so
        # long TTFT tails do not degrade under the small high-pressure cap.
        self._ppas_long_relief = _env_bool("SCHED_PPAS_LONG_RELIEF", False)
        self._ppas_relief_bmax = int(os.environ.get("SCHED_PPAS_RELIEF_BMAX", str(self._ppas_bmax)))
        # R31 aging-aware pressure relief: keep the small P-PAS+ pressure cap
        # for normal operation, but when the oldest waiting long request has
        # already aged past AGE_RELIEF_MS, raise this step's prefill budget to
        # AGE_RELIEF_BUDGET (<= Bmax) so aged long requests can drain and the
        # long-TTFT tail is suppressed.  This is the P-PAS+ x Aging/APC fusion.
        self._ppas_age_relief_enabled = _env_bool("SCHED_PPAS_AGE_RELIEF", False)
        self._ppas_age_relief_ms = float(os.environ.get("SCHED_PPAS_AGE_RELIEF_MS", "3000"))
        self._ppas_age_relief_budget = int(os.environ.get(
            "SCHED_PPAS_AGE_RELIEF_BUDGET", str(min(self._ppas_bmax, 1536))))
        self._ppas_age_relief_steps = 0
        self._ppas_steps = 0
        self._ppas_pressure_steps = 0
        self._ppas_large_steps = 0
        # VelServe-style runtime policy switch: normally use the P-PAS+ Bcap
        # policy (budget=Bcap, no dynamic cap), but when the oldest waiting long
        # request has waited at least HYBRID_LONG_WAIT_MS, temporarily switch to
        # the balanced srf_cap_tb2048 policy (budget=RELIEF_BUDGET + dynamic
        # cap) for that step to drain long TTFT tails.  Requires PPAS enabled
        # or works standalone with default Bcap/Bmax values.
        self._hybrid_switch_enabled = _env_bool("SCHED_HYBRID_SWITCH", False)
        self._hybrid_long_wait_ms = float(os.environ.get("SCHED_HYBRID_LONG_WAIT_MS", "1000"))
        self._hybrid_relief_budget = int(os.environ.get("SCHED_HYBRID_RELIEF_BUDGET", "2048"))
        self._hybrid_relief_active = False
        self._hybrid_steps = 0
        self._hybrid_relief_steps = 0
        if self._ppas_enabled:
            logger.info(
                "AdaptiveFairScheduler: P-PAS+ enabled Bmax=%d Bcap=%d Nth=%d Ndlarge=%d Tlarge=%d",
                self._ppas_bmax, self._ppas_bcap, self._ppas_nth,
                self._ppas_nd_large, self._ppas_tlarge,
            )
            if self._ppas_age_relief_enabled:
                logger.info(
                    "AdaptiveFairScheduler: P-PAS+ age relief enabled wait_ms=%.1f budget=%d",
                    self._ppas_age_relief_ms, self._ppas_age_relief_budget,
                )
        if self._hybrid_switch_enabled:
            logger.info(
                "AdaptiveFairScheduler: hybrid switch enabled long_wait_ms=%.1f relief_budget=%d",
                self._hybrid_long_wait_ms, self._hybrid_relief_budget,
            )
        if self._velserve_enabled:
            logger.info(
                "AdaptiveFairScheduler: VelServe tail budget enabled target_ms=%.1f "
                "budget=[%d,%d] window=%d calib_every=%d combo=%s",
                self._velserve_target_ms, self._velserve_min_budget,
                self._velserve_max_budget, self._velserve_window,
                self._velserve_calib_every,
                str(self._ppas_velserve_combo),
            )
        self._ewma_decode_s: float | None = None
        self._last_schedule_t: float | None = None
        self._last_had_prefill = False
        self._last_had_decode = False
        self._steps = 0
        self._cap_changes = 0
        self._last_stats_t = time.monotonic()
        self._prefill_steps = 0
        self._decode_steps = 0
        logger.info(
            "AdaptiveFairScheduler: dyn_cap=%s cap=[%d,%d] init=%d fixed=%d target_tbt_ms=%.1f",
            self._dyn_cap_enabled,
            self._cap_min,
            self._cap_max,
            self._cap,
            self._fixed_cap,
            self._target_tbt_ms,
        )
        if self._cap_short_wait > 0 or self._cap_no_short_wait > 0:
            logger.info(
                "AdaptiveFairScheduler: two-level cap short_wait=%d no_short_wait=%d "
                "recent_ms=%d recent_max_wait=%d recent_long_wait_ms=%.1f",
                self._cap_short_wait, self._cap_no_short_wait,
                self._cap_no_short_recent_ms, self._cap_recent_max_wait,
                self._cap_recent_long_wait_ms,
            )
        if self._cap_aged_release_ms > 0 and self._cap_aged_release_cap > 0:
            logger.info(
                "AdaptiveFairScheduler: cap aged release enabled wait_ms=%.1f cap=%d",
                self._cap_aged_release_ms, self._cap_aged_release_cap,
            )
        if self._budget_aged_release_ms > 0 and self._budget_aged_release_value > 0:
            logger.info(
                "AdaptiveFairScheduler: budget aged release enabled wait_ms=%.1f budget=%d",
                self._budget_aged_release_ms, self._budget_aged_release_value,
            )
        if self._cap_aged_release_max_short > 0 or self._budget_aged_release_max_short > 0:
            logger.info(
                "AdaptiveFairScheduler: aged release short gate cap_max_short=%d budget_max_short=%d",
                self._cap_aged_release_max_short, self._budget_aged_release_max_short,
            )

    def _decode_running_count(self) -> int:
        return sum(1 for r in self.running if getattr(r, "num_output_tokens", 0) > 0)

    @staticmethod
    def _remaining_prompt_tokens(req: Any) -> int:
        return _remaining_prompt_tokens(req)

    def _ppas_pressure(self) -> tuple[bool, int, int, int, bool]:
        """Return (pressure, n_prefill, n_decode, running_prefill_rem, large_only)."""
        running_prefills = [
            r for r in self.running if getattr(r, "num_output_tokens", 0) == 0
        ]
        n_running_prefill = len(running_prefills)
        n_prefill = n_running_prefill + len(self.waiting)
        n_decode = self._decode_running_count()
        p_count = (n_prefill >= self._ppas_nth) and (n_decode > 0)
        rp = max((self._remaining_prompt_tokens(r) for r in running_prefills), default=0)
        p_large = (
            n_running_prefill == 1
            and n_decode >= self._ppas_nd_large
            and rp >= self._ppas_tlarge
        )
        return (p_count or p_large), n_prefill, n_decode, rp, p_large

    def _effective_cap(self) -> int | None:
        if not self._dyn_cap_enabled and not self._hybrid_relief_active:
            return None
        if self._fixed_cap > 0:
            return self._fixed_cap
        if not self.running or not self.waiting:
            return None  # no contention: let the full MBT through
        if self._decode_running_count() <= 0:
            return None  # cold start / all-prefill wave: maximize prefill throughput
        if self._cap_aged_release_ms > 0 and self._cap_aged_release_cap > 0:
            long_wait_ms = 0.0
            fn = getattr(self.waiting, "_long_head_wait_ms", None)
            if callable(fn):
                try:
                    long_wait_ms = float(fn() or 0.0)
                except Exception:
                    long_wait_ms = 0.0
            if long_wait_ms >= self._cap_aged_release_ms:
                gate_ok = True
                if self._cap_aged_release_max_short > 0:
                    short_waiting = int(getattr(self.waiting, "num_short_requests", 0) or 0)
                    if short_waiting > self._cap_aged_release_max_short:
                        gate_ok = False
                        self._cap_aged_release_gated_steps += 1
                if gate_ok:
                    return min(self._cap_max, max(self._cap, self._cap_aged_release_cap))
        if self._cap_short_wait > 0 or self._cap_no_short_wait > 0:
            short_waiting = int(getattr(self.waiting, "num_short_requests", 0) or 0)
            now = time.monotonic()
            if short_waiting > 0:
                self._last_short_wait_t = now
                if self._cap_short_wait > 0:
                    return self._cap_short_wait
            elif self._cap_no_short_wait > 0:
                recent_ms = self._cap_no_short_recent_ms
                recent_ok = recent_ms > 0 and (
                    self._last_short_wait_t is not None
                    and (now - self._last_short_wait_t) * 1000.0 <= recent_ms
                )
                backlog_ok = (
                    self._cap_recent_max_wait <= 0
                    or len(self.waiting) < self._cap_recent_max_wait
                )
                long_wait_ok = True
                if self._cap_recent_long_wait_ms > 0:
                    long_wait_ms = 0.0
                    fn = getattr(self.waiting, "_long_head_wait_ms", None)
                    if callable(fn):
                        try:
                            long_wait_ms = float(fn() or 0.0)
                        except Exception:
                            long_wait_ms = 0.0
                    long_wait_ok = long_wait_ms < self._cap_recent_long_wait_ms
                if (recent_ms <= 0) or (recent_ok and backlog_ok and long_wait_ok):
                    return self._cap_no_short_wait
        return self._cap

    def schedule(self, throttle_prefills: bool = False) -> Any:
        now = time.monotonic()
        if self._last_schedule_t is not None and self._dyn_cap_enabled and self._fixed_cap <= 0:
            dt = now - self._last_schedule_t
            if 0 < dt < 30.0 and self._last_had_decode:
                if not self._last_had_prefill:
                    self._ewma_decode_s = dt if self._ewma_decode_s is None else (
                        0.9 * self._ewma_decode_s + 0.1 * dt
                    )
                elif self._target_tbt_ms > 0 and self._ewma_decode_s is not None:
                    target = max(self._target_tbt_ms / 1000.0, self._ewma_decode_s * self._step_mult)
                    old = self._cap
                    if dt > target:
                        self._cap = max(self._cap_min, int(self._cap * 0.5))
                    elif dt < self._ewma_decode_s * 1.15:
                        self._cap = min(self._cap_max, int(self._cap * 1.5))
                    if self._cap != old:
                        self._cap_changes += 1
                        logger.debug(
                            "dyn cap %d -> %d (dt=%.3fs ewma_decode=%.3fs target=%.3fs)",
                            old, self._cap, dt, self._ewma_decode_s, target,
                        )

        # VelServe-style tail calibration: measure every iteration that ran
        # decodes, then periodically compare the measured P95 iteration latency
        # with the target and adjust the contention-time token budget.
        if self._velserve_enabled and self._last_schedule_t is not None and self._last_had_decode:
            vs_dt = now - self._last_schedule_t
            if 0.0 < vs_dt < 30.0:
                self._velserve_latencies.append(vs_dt)
                self._velserve_steps += 1
                vals = self._velserve_latencies
                if len(vals) >= 16 and self._velserve_steps % max(1, self._velserve_calib_every) == 0:
                    ordered = sorted(vals)
                    tail_s = ordered[min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))]
                    self._velserve_tail_ms = tail_s * 1000.0
                    old_budget = self._velserve_budget
                    if self._velserve_tail_ms > self._velserve_target_ms:
                        self._velserve_late_steps += 1
                        self._velserve_budget = max(
                            self._velserve_min_budget,
                            self._velserve_budget - self._velserve_shrink,
                        )
                    elif self._velserve_tail_ms < self._velserve_target_ms * 0.85:
                        self._velserve_budget = min(
                            self._velserve_max_budget,
                            self._velserve_budget + self._velserve_grow,
                        )
                    if self._velserve_budget != old_budget:
                        self._velserve_budget_changes += 1
                        logger.debug(
                            "velserve tail=%.1fms target=%.1fms budget %d -> %d",
                            self._velserve_tail_ms, self._velserve_target_ms,
                            old_budget, self._velserve_budget,
                        )

        if self._deadline_chunk_enabled and self._last_schedule_t is not None and self._last_had_decode:
            dl_dt_ms = (now - self._last_schedule_t) * 1000.0
            if 0.0 < dl_dt_ms < 2000.0 and self._dl_last_nd > 0:
                nd_prev = max(1, self._dl_last_nd)
                base_est = self._deadline_base_per_decode_ms * nd_prev
                if self._dl_last_prefill_work and self._dl_last_budget > 0:
                    sample = max(0.0, (dl_dt_ms - base_est) / max(1, self._dl_last_budget))
                    self._deadline_slope_ms = max(
                        0.0005, min(0.25, 0.9 * self._deadline_slope_ms + 0.1 * sample))
                elif not self._dl_last_prefill_work:
                    sample_per = dl_dt_ms / nd_prev
                    self._deadline_base_per_decode_ms = max(
                        0.2, min(20.0, 0.9 * self._deadline_base_per_decode_ms + 0.1 * sample_per))

        self._hybrid_relief_active = False
        if self._hybrid_switch_enabled:
            self._hybrid_steps += 1
            long_wait_ms = 0.0
            fn = getattr(self.waiting, "_long_head_wait_ms", None)
            if callable(fn):
                try:
                    long_wait_ms = float(fn() or 0.0)
                except Exception:
                    long_wait_ms = 0.0
            if self._hybrid_long_wait_ms > 0 and long_wait_ms >= self._hybrid_long_wait_ms:
                self._hybrid_relief_active = True
                self._hybrid_relief_steps += 1

        cap = self._effective_cap()
        if cap is not None and self._long_split_enabled:
            active_long = sum(
                1 for r in self.running
                if getattr(r, "num_output_tokens", 0) == 0
                and int(getattr(r, "num_prompt_tokens", 0) or 0) > self._long_admit_threshold
                and self._remaining_prompt_tokens(r) > 0
            )
            if active_long >= 2:
                short_waiting = int(getattr(self.waiting, "num_short_requests", 0) or 0)
                ok = (not self._long_split_no_short) or short_waiting <= 0
                if ok and self._long_split_decode_allow >= 0:
                    short_decoding = sum(
                        1 for r in self.running
                        if getattr(r, "num_output_tokens", 0) > 0
                        and int(getattr(r, "num_prompt_tokens", 0) or 0)
                        <= self._long_admit_threshold
                    )
                    if short_decoding > self._long_split_decode_allow:
                        ok = False
                        self._long_split_guard_skips += 1
                if ok:
                    cap = max(self._long_split_min, cap // self._long_split_div)
                    self._long_split_steps += 1
        base_threshold = self.scheduler_config.long_prefill_token_threshold
        base_adaptive = self.adaptive_long_prefill_threshold
        if cap is not None:
            self.scheduler_config.long_prefill_token_threshold = cap
            self.adaptive_long_prefill_threshold = False
        base_tok_budget = self.max_num_scheduled_tokens
        ppas_pressure = False
        ppas_large = False
        if self._ppas_enabled:
            ppas_pressure, _np, _nd, _rp, ppas_large = self._ppas_pressure()
            self._ppas_steps += 1
            if ppas_pressure:
                self._ppas_pressure_steps += 1
            if ppas_large:
                self._ppas_large_steps += 1
            ppas_budget = self._ppas_bcap if ppas_pressure else self._ppas_bmax
            if ppas_pressure and self._ppas_velserve_combo and self._velserve_enabled:
                ppas_budget = self._velserve_budget
            if ppas_pressure and self._ppas_long_relief:
                short_waiting = getattr(self.waiting, "num_short_requests", 0)
                if short_waiting <= 0:
                    ppas_budget = self._ppas_relief_bmax
            if ppas_pressure and self._ppas_age_relief_enabled:
                age_wait_ms = 0.0
                fn = getattr(self.waiting, "_long_head_wait_ms", None)
                if callable(fn):
                    try:
                        age_wait_ms = float(fn() or 0.0)
                    except Exception:
                        age_wait_ms = 0.0
                if self._ppas_age_relief_ms > 0 and age_wait_ms >= self._ppas_age_relief_ms:
                    relief_budget = max(
                        self._ppas_bcap,
                        min(self._ppas_bmax, self._ppas_age_relief_budget),
                    )
                    ppas_budget = max(ppas_budget, relief_budget)
                    self._ppas_age_relief_steps += 1
            if self._hybrid_relief_active:
                ppas_budget = max(ppas_budget, self._hybrid_relief_budget)
            if ppas_budget > 0:
                self.max_num_scheduled_tokens = min(base_tok_budget, ppas_budget)
                if self.max_num_scheduled_tokens != base_tok_budget:
                    self._tok_budget_changes += 1
        elif self.running and self.waiting and self._decode_running_count() > 0:
            if self._velserve_enabled:
                budget = self._velserve_budget
            else:
                budget = self._tok_budget
                if self._tok_budget_low > 0 and self._tok_budget_high > 0:
                    # Load-adaptive two-level budget: high queue pressure -> LOW
                    # budget (protect decode/throughput); otherwise HIGH budget
                    # (reduce prefill starvation and TTFT tail latency).
                    nd_now = self._decode_running_count()
                    if self._budget_nd_high > 0 and nd_now >= self._budget_nd_high:
                        relief_wait = False
                        if self._budget_low_long_wait_ms > 0:
                            fn = getattr(self.waiting, "_long_head_wait_ms", None)
                            if callable(fn):
                                try:
                                    lw_ms = float(fn() or 0.0)
                                except Exception:
                                    lw_ms = 0.0
                                if lw_ms >= self._budget_low_long_wait_ms:
                                    relief_wait = True
                        relief_prefill = False
                        if (not relief_wait) and self._budget_low_long_prefill_relief:
                            thr = self._long_admit_threshold
                            for _r in self.running:
                                if (
                                    getattr(_r, "num_output_tokens", 0) == 0
                                    and int(getattr(_r, "num_prompt_tokens", 0) or 0) > thr
                                    and self._remaining_prompt_tokens(_r) > 0
                                ):
                                    relief_prefill = True
                                    break
                        relief_quota = (
                            (not relief_wait)
                            and (not relief_prefill)
                            and self._budget_low_max_streak > 0
                            and self._budget_nd_low_streak >= self._budget_low_max_streak
                        )
                        if relief_wait or relief_prefill or relief_quota:
                            budget = self._tok_budget_high
                            self._budget_nd_low_streak = 0
                            if relief_wait:
                                self._budget_nd_low_relief_steps += 1
                            elif relief_prefill:
                                self._budget_nd_low_prefill_relief_steps += 1
                            else:
                                self._budget_nd_low_quota_steps += 1
                        else:
                            budget = self._tok_budget_low
                            self._budget_nd_low_streak += 1
                            self._budget_nd_low_steps += 1
                    elif self._budget_wait_high > 0 and len(self.waiting) >= self._budget_wait_high:
                        budget = self._tok_budget_low
                    else:
                        budget = self._tok_budget_high
                        self._budget_nd_high_steps += 1
                else:
                    short_waiting = getattr(self.waiting, "num_short_requests", 0)
                    if short_waiting > 0 and self._tok_budget_short > 0:
                        budget = self._tok_budget_short
                    elif short_waiting == 0 and self._tok_budget_long > 0:
                        budget = self._tok_budget_long
            if self._budget_aged_release_ms > 0 and self._budget_aged_release_value > 0:
                lw_ms = 0.0
                fn = getattr(self.waiting, "_long_head_wait_ms", None)
                if callable(fn):
                    try:
                        lw_ms = float(fn() or 0.0)
                    except Exception:
                        lw_ms = 0.0
                if lw_ms >= self._budget_aged_release_ms:
                    gate_ok = True
                    if self._budget_aged_release_max_short > 0:
                        short_waiting = int(getattr(self.waiting, "num_short_requests", 0) or 0)
                        if short_waiting > self._budget_aged_release_max_short:
                            gate_ok = False
                            self._budget_aged_release_gated_steps += 1
                    if gate_ok:
                        budget = max(budget, self._budget_aged_release_value)
                        self._budget_aged_release_steps += 1
            if self._stage1_release_ms > 0 and self._stage1_release_budget > 0:
                s1_ms = 0.0
                fn = getattr(self.waiting, "_long_head_wait_ms", None)
                if callable(fn):
                    try:
                        s1_ms = float(fn() or 0.0)
                    except Exception:
                        s1_ms = 0.0
                if s1_ms >= self._stage1_release_ms:
                    budget = max(budget, self._stage1_release_budget)
                    self._stage1_release_steps += 1
            if budget > 0:
                self.max_num_scheduled_tokens = min(base_tok_budget, budget)
                if self.max_num_scheduled_tokens != base_tok_budget:
                    self._tok_budget_changes += 1
        dl_nd = 0
        dl_prefill_work = False
        if self._deadline_chunk_enabled:
            dl_nd = self._decode_running_count()
            dl_prefill_work = bool(self.waiting) or any(
                getattr(r, "num_output_tokens", 0) == 0 for r in self.running)
            if dl_nd > 0 and dl_prefill_work:
                base_est = self._deadline_base_per_decode_ms * dl_nd
                allow = self._deadline_target_ms - base_est
                if allow <= 0.0:
                    dl_budget = self._deadline_min_budget
                else:
                    dl_budget = int(allow / max(0.0005, self._deadline_slope_ms))
                dl_budget = max(
                    self._deadline_min_budget,
                    min(self._deadline_max_budget, base_tok_budget, dl_budget),
                )
                old_budget = self.max_num_scheduled_tokens
                if dl_budget < old_budget:
                    self.max_num_scheduled_tokens = dl_budget
                    self._deadline_budget_changes += 1
                self._deadline_steps += 1
                self._deadline_chunk_sum += self.max_num_scheduled_tokens
            self._dl_last_nd = dl_nd
            self._dl_last_prefill_work = bool(dl_prefill_work)
            self._dl_last_budget = (
                int(self.max_num_scheduled_tokens) if dl_nd > 0 and dl_prefill_work else 0)
        try:
            out = super().schedule(throttle_prefills)
        finally:
            self.scheduler_config.long_prefill_token_threshold = base_threshold
            self.adaptive_long_prefill_threshold = base_adaptive
            self.max_num_scheduled_tokens = base_tok_budget

        self._steps += 1
        has_new = bool(getattr(out, "scheduled_new_reqs", None))
        has_prefill_chunk = any(getattr(r, "is_prefill_chunk", False) for r in self.running)
        had_prefill = has_new or has_prefill_chunk
        had_decode = self._decode_running_count() > 0 or any(
            getattr(r, "num_output_tokens", 0) > 0 for r in self.running
        )
        self._last_had_prefill = had_prefill
        self._last_had_decode = had_decode
        if had_prefill:
            self._prefill_steps += 1
        elif had_decode:
            self._decode_steps += 1
        self._last_schedule_t = time.monotonic()

        if self._last_schedule_t - self._last_stats_t >= 5.0:
            self._last_stats_t = self._last_schedule_t
            logger.info(
                "AdaptiveFairScheduler stats: steps=%d prefill_steps=%d decode_steps=%d "
                "running=%d waiting=%d cap=%d cap_changes=%d tok_budget=%d tok_budget_changes=%d "
                "ppas_steps=%d ppas_pressure_steps=%d ppas_large_steps=%d "
                "ppas_age_relief_steps=%d "
                "hybrid_steps=%d hybrid_relief_steps=%d ewma_decode_ms=%s long_admit_blocked=%d long_admit_relief_steps=%d strict_short_steps=%d budget_aged_release_steps=%d "
                "dl_steps=%d dl_avg_budget=%d dl_slope=%.5f dl_base_ms=%.2f split_steps=%d split_skips=%d",
                self._steps, self._prefill_steps, self._decode_steps,
                len(self.running), len(self.waiting), self._cap, self._cap_changes,
                self.max_num_scheduled_tokens, self._tok_budget_changes,
                self._ppas_steps, self._ppas_pressure_steps, self._ppas_large_steps,
                self._ppas_age_relief_steps,
                self._hybrid_steps, self._hybrid_relief_steps,
                None if self._ewma_decode_s is None else round(self._ewma_decode_s * 1000, 2),
                self._long_admit_blocked, self._long_admit_relief_steps,
                self._strict_short_steps,
                self._budget_aged_release_steps,
                self._deadline_steps,
                int(self._deadline_chunk_sum / self._deadline_steps) if self._deadline_steps else 0,
                self._deadline_slope_ms, self._deadline_base_per_decode_ms,
                self._long_split_steps, self._long_split_guard_skips,
            )
        return out