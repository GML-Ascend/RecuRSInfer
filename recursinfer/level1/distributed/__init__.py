"""L1-DIST: Startup-time parallel planning, migration gates, DP routing, statistics, and auditing."""

import importlib

__all__ = [
    "accuracy",
    "audit",
    "bench",
    "chunk_sweep",
    "cli",
    "comm_model",
    "dp_router",
    "hardware",
    "migrate",
    "model_registry",
    "pareto",
    "pd_model",
    "plan",
    "planner",
    "pool",
    "prereg",
    "rsi_bench",
    "stats",
    "topology",
]


def __getattr__(name: str):
    """PEP 562 lazy submodule loader avoiding circular imports with recursinfer.graph."""
    if name in __all__:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
