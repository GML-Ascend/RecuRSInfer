"""Optional EWSJF-inspired weighted urgency / fairness queue ordering.

Paper: arXiv:2601.21758 (EWSJF). Disabled by default; enable with
``RSI_EWSJF_ENABLE=1``. This is an engineering variant for RecuRSInfer's
in-memory request objects: prompt cost is normalized to 1024-token units so
waiting urgency and the fairness term remain comparable across prompt sizes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

from .common import effective_prompt_cost, env_bool, env_float, env_int, request_id


@dataclass(frozen=True)
class EWSJFStrategy:
    threshold: int = 1024
    w_base: float = 1.0
    w_urgency: float = 2.0
    w_fairness: float = 0.5
    q_short: float = 1.2
    q_long: float = 1.0

    @classmethod
    def from_env(cls) -> "EWSJFStrategy":
        return cls(
            threshold=env_int("RSI_EWSJF_THRESHOLD", 1024),
            w_base=env_float("RSI_EWSJF_W_BASE", 1.0),
            w_urgency=env_float("RSI_EWSJF_W_URGENCY", 2.0),
            w_fairness=env_float("RSI_EWSJF_W_FAIRNESS", 0.5),
            q_short=env_float("RSI_EWSJF_Q_SHORT", 1.2),
            q_long=env_float("RSI_EWSJF_Q_LONG", 1.0),
        )

    @staticmethod
    def enabled() -> bool:
        return env_bool("RSI_EWSJF_ENABLE", False)

    def score(self, prompt: int, wait_s: float) -> float:
        cost_units = max(0.25, prompt / 1024.0)
        wait_s = max(0.0, float(wait_s))
        c_s = wait_s / cost_units
        q_f = self.q_short if prompt <= self.threshold else self.q_long
        return q_f * (
            self.w_base + self.w_urgency * c_s + self.w_fairness * math.log1p(cost_units)
        )

    def order(
        self,
        requests: Iterable,
        now_s: float,
        seen_s: dict[str, float] | None = None,
    ) -> list:
        pending: Sequence = list(requests)
        seen_s = seen_s or {}
        ranked = []
        for index, request in enumerate(pending):
            rid = request_id(request)
            wait_s = max(0.0, now_s - float(seen_s.get(rid, now_s)))
            ranked.append((-self.score(effective_prompt_cost(request), wait_s), index, request))
        ranked.sort(key=lambda item: (item[0], item[1]))
        return [item[2] for item in ranked]