"""Optional VelServe-inspired tail-calibrated token budget.

Paper: arXiv:2611.18392 (VelServe). Disabled by default; enable with
``RSI_VELSERVE_ENABLE=1``. Maintains a rolling window of decode iteration
latencies and adjusts the token budget toward a configured P95 tail target:
over target -> shrink, with >=15% headroom -> grow. The effective budget is
always clamped to the active RecuRSInfer policy budget.
"""

from __future__ import annotations

import math
from collections import deque

from .common import env_bool, env_float, env_int, env_optional_int


class VelServeStrategy:
    def __init__(
        self,
        target_ms: float = 140.0,
        min_budget: int = 1024,
        max_budget: int = 2048,
        window: int = 128,
        calib_every: int = 32,
        shrink: int = 128,
        grow: int = 64,
        init_budget: int | None = None,
    ) -> None:
        self.target_ms = float(target_ms)
        self.min_budget = int(min(min_budget, max_budget))
        self.max_budget = int(max(min_budget, max_budget))
        self.window = max(8, int(window))
        self.calib_every = max(1, int(calib_every))
        self.shrink = max(0, int(shrink))
        self.grow = max(0, int(grow))
        initial = self.max_budget if init_budget is None else int(init_budget)
        self.current_budget = max(self.min_budget, min(self.max_budget, initial))
        self.latencies: deque[float] = deque(maxlen=self.window)
        self.observations = 0
        self.budget_changes = 0
        self.tail_ms = 0.0

    @classmethod
    def from_env(cls) -> "VelServeStrategy":
        aclgraph_floor = env_optional_int("RSI_ACLGRAPH_BUDGET_FLOOR")
        min_budget = env_int("RSI_VELSERVE_MIN_BUDGET", 1024)
        max_budget = env_int("RSI_VELSERVE_MAX_BUDGET", 2048)
        if aclgraph_floor is not None and aclgraph_floor > 0:
            min_budget = max(min_budget, aclgraph_floor)
            max_budget = max(max_budget, min_budget)
        return cls(
            target_ms=env_float("RSI_VELSERVE_TARGET_MS", 140.0),
            min_budget=min_budget,
            max_budget=max_budget,
            window=env_int("RSI_VELSERVE_WINDOW", 128),
            calib_every=env_int("RSI_VELSERVE_CALIB_EVERY", 32),
            shrink=env_int("RSI_VELSERVE_SHRINK", 128),
            grow=env_int("RSI_VELSERVE_GROW", 64),
            init_budget=env_optional_int("RSI_VELSERVE_INIT_BUDGET"),
        )

    @staticmethod
    def enabled() -> bool:
        return env_bool("RSI_VELSERVE_ENABLE", False)

    def budget(self, policy_budget: int) -> int:
        return max(1, min(int(policy_budget), self.current_budget))

    def observe(self, elapsed_ms: float) -> None:
        if not (0.0 < elapsed_ms < 5000.0):
            return
        self.latencies.append(float(elapsed_ms))
        self.observations += 1
        if len(self.latencies) < min(16, self.window) or self.observations % self.calib_every != 0:
            return
        values = sorted(self.latencies)
        self.tail_ms = values[max(0, math.ceil(len(values) * 0.95) - 1)]
        old = self.current_budget
        if self.tail_ms > self.target_ms:
            self.current_budget = max(self.min_budget, self.current_budget - self.shrink)
        elif self.tail_ms < self.target_ms * 0.85:
            self.current_budget = min(self.max_budget, self.current_budget + self.grow)
        if self.current_budget != old:
            self.budget_changes += 1