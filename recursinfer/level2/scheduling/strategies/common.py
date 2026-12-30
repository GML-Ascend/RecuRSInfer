"""Shared helpers for optional paper-inspired scheduling strategies."""

from __future__ import annotations

import os


def env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in ("0", "false", "no", "off", "")


def env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return int(default)
    return int(value)


def env_optional_int(name: str) -> int | None:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return None
    return int(value)


def env_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return float(default)
    return float(value)


def request_id(request) -> str:
    return str(getattr(request, "request_id", id(request)))


def prompt_tokens(request) -> int:
    total = int(getattr(request, "num_prompt_tokens", 0) or 0)
    if total <= 0:
        total = int(getattr(request, "num_tokens", 0) or 0)
    if total <= 0:
        prompt_ids = getattr(request, "prompt_token_ids", None)
        total = len(prompt_ids) if prompt_ids else 0
    return max(1, total)


def remaining_prompt_tokens(request) -> int:
    total = int(getattr(request, "num_tokens", 0) or 0)
    if total <= 0:
        total = prompt_tokens(request)
    computed = int(getattr(request, "num_computed_tokens", 0) or 0)
    cached = int(getattr(request, "num_cached_tokens", 0) or 0)
    if cached > computed and total > 0:
        # Honor L2-KV effective_prefill_tokens semantics (keep >=1 token for last logits)
        effective_done = min(cached, max(0, total - 1))
        return max(0, total - effective_done)
    return max(0, total - computed)


def effective_prompt_cost(request) -> int:
    """Uncached prefill tokens for queue-ordering cost estimation (legacy-exact when uncached)."""
    cached = int(getattr(request, "num_cached_tokens", 0) or 0)
    total = prompt_tokens(request)
    if cached <= 0:
        return total
    return max(1, total - min(cached, max(0, total - 1)))