"""Configuration for the latency-aware EPLB controller.

The module deliberately has no vLLM or torch dependency.  A controller can
therefore be configured and tested before the Ascend worker is imported.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from typing import Any


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or int(value) != value or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


@dataclass(frozen=True)
class EplbConfig:
    """Runtime settings shared by the collector, optimizer and adapter."""

    num_layers: int = 40
    num_logical_experts: int = 256
    top_k: int = 8
    ep_size: int = 2
    dp_size: int = 2
    tp_size: int = 1
    window_steps: int = 64
    min_windows: int = 2
    target_layers: int = 2
    swap_pairs_per_layer: int = 1
    search_budget: int = 64
    horizon_steps: int = 64
    imbalance_threshold: float = 0.10
    min_net_gain_us: float = 0.0
    collection_cost_us: float = 0.0
    decision_cost_us: float = 0.0
    prediction_margin_us: float = 0.0
    max_break_even_steps: int = 0
    migration_bytes_per_expert: int = 0
    decision_timeout_ms: float = 20.0
    phase: str = "all"
    enabled: bool = False
    allow_online_migration: bool = False

    def __post_init__(self) -> None:
        for name in (
            "num_layers", "num_logical_experts", "top_k", "ep_size", "dp_size",
            "tp_size", "window_steps", "min_windows", "target_layers",
            "swap_pairs_per_layer", "search_budget", "horizon_steps",
        ):
            _positive_int(getattr(self, name), name)
        if self.phase not in {"all", "prefill", "decode", "mixed"}:
            raise ValueError("phase must be all, prefill, decode or mixed")
        if not 0 <= self.imbalance_threshold:
            raise ValueError("imbalance_threshold must be non-negative")
        if (
            self.min_net_gain_us < 0
            or self.collection_cost_us < 0
            or self.decision_cost_us < 0
            or self.prediction_margin_us < 0
            or self.max_break_even_steps < 0
            or self.decision_timeout_ms <= 0
        ):
            raise ValueError("gain and timeout values must be non-negative")
        if self.num_logical_experts % self.ep_size:
            raise ValueError("num_logical_experts must be divisible by ep_size")

    @classmethod
    def from_model_config(cls, model_config: dict[str, Any], **overrides: Any) -> "EplbConfig":
        """Build settings from a Transformers/vLLM JSON configuration."""
        text = model_config.get("text_config", model_config)
        values = {
            "num_layers": text.get("num_hidden_layers", cls.num_layers),
            "num_logical_experts": text.get("num_experts", cls.num_logical_experts),
            "top_k": text.get("num_experts_per_tok", cls.top_k),
            "migration_bytes_per_expert": int(
                text.get("moe_intermediate_size", 0)
                * text.get("hidden_size", 0)
                * 2 * 2
            ),
        }
        values.update(overrides)
        return cls(**values)

    @classmethod
    def from_env(cls, prefix: str = "RSI_EPLB_") -> "EplbConfig":
        """Read only explicitly supplied environment values."""
        fields = cls.__dataclass_fields__
        values: dict[str, Any] = {}
        for name, field in fields.items():
            raw = os.environ.get(prefix + name.upper())
            if raw is None:
                continue
            if field.type is bool or name in {"enabled", "allow_online_migration"}:
                values[name] = raw.lower() in {"1", "true", "yes", "on"}
            elif name in {
                "imbalance_threshold", "min_net_gain_us", "collection_cost_us",
                "decision_cost_us", "prediction_margin_us", "decision_timeout_ms",
            }:
                values[name] = float(raw)
            elif name == "phase":
                values[name] = raw
            else:
                values[name] = int(raw)
        return cls(**values)

    def with_updates(self, **updates: Any) -> "EplbConfig":
        return replace(self, **updates)
