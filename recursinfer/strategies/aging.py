"""Optional Aging+APC continuous aging priority ordering.

Paper: arXiv:2606.09061 (Aging + APC, Eq. 1/4). Disabled by default; enable
with ``RSI_AGING_ENABLE=1``. Priority key is
``K_i = alpha * wait_seconds - beta * remaining_prompt_tokens`` (equivalent up
to a per-step constant to the paper's ``-alpha * arrival - beta * remaining``
form); no hard short/long threshold or starvation timeout is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .common import env_bool, env_float, prompt_tokens, remaining_prompt_tokens, request_id


@dataclass(frozen=True)
class AgingStrategy:
    alpha: float = 1000.0
    beta: float = 1.0

    @classmethod
    def from_env(cls) -> "AgingStrategy":
        return cls(
            alpha=env_float("RSI_AGING_ALPHA", 1000.0),
            beta=env_float("RSI_AGING_BETA", 1.0),
        )

    @staticmethod
    def enabled() -> bool:
        return env_bool("RSI_AGING_ENABLE", False)

    def score(self, remaining: int, wait_s: float) -> float:
        return self.alpha * max(0.0, float(wait_s)) - self.beta * float(remaining)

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
            remaining = remaining_prompt_tokens(request) or prompt_tokens(request)
            ranked.append((-self.score(remaining, wait_s), index, request))
        ranked.sort(key=lambda item: (item[0], item[1]))
        return [item[2] for item in ranked]