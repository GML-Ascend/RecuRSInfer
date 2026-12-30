"""Optional P-PAS / P-PAS+ pressure-aware token-budget strategy.

Paper: arXiv:2608.15171 (P-PAS / P-PAS+). Disabled by default; enable with
``RSI_PPAS_ENABLE=1``. The strategy only tightens the policy budget (never
raises it above the active RecuRSInfer policy), so engine receipts remain valid
without changing the native planner or policy schema.
"""

from __future__ import annotations

from dataclasses import dataclass

from .common import env_bool, env_int, prompt_tokens, remaining_prompt_tokens


@dataclass(frozen=True)
class PPASStrategy:
    bmax: int = 4096
    bcap: int = 2048
    nth: int = 2
    nd_large: int = 2
    tlarge: int = 2048
    long_relief: bool = False
    relief_bmax: int = 4096
    short_threshold: int = 1024
    min_budget: int = 1

    @classmethod
    def from_env(cls) -> "PPASStrategy":
        aclgraph_floor = env_int("RSI_ACLGRAPH_BUDGET_FLOOR", 1)
        return cls(
            bmax=env_int("RSI_PPAS_BMAX", 4096),
            bcap=env_int("RSI_PPAS_BCAP", 2048),
            nth=env_int("RSI_PPAS_NTH", 2),
            nd_large=env_int("RSI_PPAS_ND_LARGE", 2),
            tlarge=env_int("RSI_PPAS_TLARGE", 2048),
            long_relief=env_bool("RSI_PPAS_LONG_RELIEF", False),
            relief_bmax=env_int("RSI_PPAS_RELIEF_BMAX", 4096),
            short_threshold=env_int("RSI_PPAS_SHORT_THRESHOLD", 1024),
            min_budget=env_int("RSI_PPAS_MIN_BUDGET", aclgraph_floor),
        )

    @staticmethod
    def enabled() -> bool:
        return env_bool("RSI_PPAS_ENABLE", False)

    def inspect(self, running, waiting) -> tuple[bool, int, int, int]:
        """Return (pressure, n_prefill, n_decode, max_running_prefill_remaining)."""
        running = list(running)
        waiting = list(waiting)
        running_prefills = [r for r in running if getattr(r, "num_output_tokens", 0) == 0]
        n_running_prefill = len(running_prefills)
        n_prefill = n_running_prefill + len(waiting)
        n_decode = sum(1 for r in running if getattr(r, "num_output_tokens", 0) > 0)
        max_remaining = max(
            (remaining_prompt_tokens(r) for r in running_prefills), default=0
        )
        p_count = self.nth > 0 and n_prefill >= self.nth and n_decode > 0
        p_large = (
            n_running_prefill == 1
            and n_decode >= self.nd_large
            and max_remaining >= self.tlarge
        )
        return (p_count or p_large), n_prefill, n_decode, max_remaining

    def select(self, policy_budget: int, running, waiting) -> tuple[int, bool]:
        """Return (effective_budget, pressure) clamped to ``[min_budget, policy_budget]``."""
        pressure, _np, _nd, _rp = self.inspect(running, waiting)
        candidate = self.bmax
        if pressure:
            candidate = self.bcap
            if self.long_relief:
                waiting = list(waiting)
                short_waiting = sum(
                    1 for r in waiting if prompt_tokens(r) <= self.short_threshold
                )
                if short_waiting == 0:
                    candidate = self.relief_bmax
        ceiling = int(policy_budget)
        floor = min(ceiling, max(1, int(self.min_budget)))
        effective = max(floor, min(ceiling, int(candidate)))
        return effective, pressure