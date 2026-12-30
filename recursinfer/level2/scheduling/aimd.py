"""Closed-loop AIMD headroom control, LES rate limiting, and ACLGraph budget guard.

All controllers maintain bounded rolling state with deterministic ``snapshot()`` /
``restore()`` persistence across replay waves.
"""

from __future__ import annotations

from collections import deque
import math


class AdaptiveHeadroomController:
    """Closed-loop AIMD risk-budget headroom controller for zero-preemption control.

    - Multiplicative increase on any real preemption event (``max(2*h, h+2)``).
    - Error-driven increase when rolling P95 KV peak under-estimation exceeds
      current headroom (never bumps on healthy high utilization with 0 preemptions).
    - Additive relaxation (``h - 1``) after ``relax_steps`` consecutive safe steps.
    """

    def __init__(
        self,
        min_headroom: int = 0,
        max_headroom: int = 12,
        relax_steps: int = 16,
        window: int = 32,
        ewma_alpha: float = 0.2,
    ):
        self.min_headroom = max(0, int(min_headroom))
        self.max_headroom = max(self.min_headroom, int(max_headroom))
        self.relax_steps = max(4, int(relax_steps))
        self.window = max(8, int(window))
        self.ewma_alpha = max(0.01, min(1.0, float(ewma_alpha)))
        self.headroom = self.min_headroom
        self.safe_streak = 0
        self.ewma_error = 0.0
        self.errors: deque[int] = deque(maxlen=self.window)
        self.increases = 0
        self.decreases = 0

    def p95_underestimation(self) -> int:
        if len(self.errors) < 8:
            return 0
        ordered = sorted(self.errors)
        return max(0, ordered[max(0, math.ceil(len(ordered) * 0.95) - 1)])

    def observe(
        self,
        preemptions: int = 0,
        pressure: str = "normal",
        predicted_peak: int | None = None,
        actual_used: int | None = None,
    ) -> int:
        """Update dynamic headroom blocks and return ``+1`` (inc), ``-1`` (dec), or ``0``."""
        del pressure  # Only real preemptions or measured P95 under-estimation bump headroom
        if predicted_peak is not None and actual_used is not None:
            err = int(actual_used) - int(predicted_peak)
            self.errors.append(err)
            self.ewma_error = round(
                (1.0 - self.ewma_alpha) * self.ewma_error + self.ewma_alpha * err, 4
            )

        if preemptions > 0:
            self.safe_streak = 0
            nxt = min(self.max_headroom, max(self.headroom * 2, self.headroom + 2))
            if nxt != self.headroom:
                self.headroom = nxt
                self.increases += 1
                return 1
            return 0

        under_est = self.p95_underestimation()
        if under_est > self.headroom:
            self.safe_streak = 0
            nxt = min(self.max_headroom, under_est)
            if nxt > self.headroom:
                self.headroom = nxt
                self.increases += 1
                return 1
            return 0

        self.safe_streak += 1
        if self.safe_streak >= self.relax_steps and self.headroom > self.min_headroom:
            self.safe_streak = 0
            self.headroom -= 1
            self.decreases += 1
            return -1
        return 0

    def snapshot(self) -> dict:
        return {
            "headroom": self.headroom,
            "safe_streak": self.safe_streak,
            "ewma_error": self.ewma_error,
            "errors": list(self.errors),
            "increases": self.increases,
            "decreases": self.decreases,
        }

    def restore(self, state: dict) -> None:
        self.headroom = max(
            self.min_headroom, min(self.max_headroom, int(state.get("headroom", self.min_headroom)))
        )
        self.safe_streak = max(0, int(state.get("safe_streak", 0)))
        self.ewma_error = float(state.get("ewma_error", 0.0))
        self.errors = deque((int(x) for x in state.get("errors", ())), maxlen=self.window)
        self.increases = max(0, int(state.get("increases", 0)))
        self.decreases = max(0, int(state.get("decreases", 0)))


class LESRateLimiter:
    """Hysteresis piecewise-linear LES ``expert_miss_rate`` admission rate limiter.

    - ``normal`` (< elevated): full policy headroom.
    - ``elevated`` ([elevated, critical)): piecewise-linear smooth damping from
      ``1.0`` down to ``elevated_damp`` so TPOT stays flat before hitting critical.
    - ``critical`` (>= critical): hard prefill throttle (``seqs = max(1, running)``).
    Hysteresis deadband prevents tier oscillation at the 0.08 / 0.18 boundaries.
    """

    def __init__(
        self,
        elevated: float = 0.08,
        critical: float = 0.18,
        hysteresis: float = 0.02,
        elevated_damp: float = 0.75,
    ):
        self.elevated = float(elevated)
        self.critical = max(self.elevated + 0.01, float(critical))
        self.hysteresis = max(0.0, min(0.5 * (self.critical - self.elevated), float(hysteresis)))
        self.elevated_damp = max(0.1, min(1.0, float(elevated_damp)))
        self.tier = "normal"
        self.damp_steps = 0
        self.throttle_steps = 0

    def update(self, miss_rate: float) -> str:
        miss = max(0.0, min(1.0, float(miss_rate)))
        if self.tier == "normal":
            if miss >= self.critical:
                self.tier = "critical"
            elif miss >= self.elevated:
                self.tier = "elevated"
        elif self.tier == "elevated":
            if miss >= self.critical:
                self.tier = "critical"
            elif miss < self.elevated - self.hysteresis:
                self.tier = "normal"
        else:
            if miss < self.elevated - self.hysteresis:
                self.tier = "normal"
            elif miss < self.critical - self.hysteresis:
                self.tier = "elevated"
        return self.tier

    def apply(self, seqs: int, running: int, miss_rate: float) -> tuple[int, bool, bool]:
        """Return ``(adjusted_seqs, damped, throttled)`` for current step."""
        tier = self.update(miss_rate)
        if tier == "critical":
            self.throttle_steps += 1
            return max(1, int(running)), False, True
        if tier == "elevated" and seqs > running + 1:
            span = max(1e-6, self.critical - self.elevated)
            frac = max(0.0, min(1.0, (float(miss_rate) - self.elevated) / span))
            # Interpolate smoothly from 1.0 -> elevated_damp across [elevated, critical)
            factor = 1.0 - frac * (1.0 - self.elevated_damp)
            headroom = int(seqs) - int(running)
            damped_headroom = max(1, int(round(headroom * min(factor, self.elevated_damp))))
            if running + damped_headroom < seqs:
                self.damp_steps += 1
                return int(running) + damped_headroom, True, False
        return int(seqs), False, False


class ACLGraphBudgetGuard:
    """Enforces the Ascend 910C FULL_DECODE_ONLY ACLGraph Pareto floor (>= 4096).

    Tracks pure-decode vs mixed-batch step ratio and counts floor clamps triggered
    when dynamic strategies (PPAS / VelServe) attempt to drop below the floor.
    """

    def __init__(self, floor: int | None = 4096):
        self.floor = max(1, int(floor)) if floor is not None else None
        self.clamps = 0
        self.pure_decode_steps = 0
        self.mixed_batch_steps = 0

    def clamp(self, policy_budget: int, candidate_budget: int) -> tuple[int, bool]:
        ceiling = int(policy_budget)
        val = max(1, min(ceiling, int(candidate_budget)))
        if self.floor is not None:
            eff_floor = min(ceiling, self.floor)
            if val < eff_floor:
                self.clamps += 1
                return eff_floor, True
        return val, False

    def observe_step(self, per_request_tokens) -> None:
        if not per_request_tokens:
            return
        if max(per_request_tokens) == 1:
            self.pure_decode_steps += 1
        else:
            self.mixed_batch_steps += 1

    @property
    def aclgraph_decode_ratio(self) -> float:
        total = self.pure_decode_steps + self.mixed_batch_steps
        return round(self.pure_decode_steps / total, 4) if total else 0.0
