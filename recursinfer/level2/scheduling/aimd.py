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
