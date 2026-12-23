"""Compatibility imports for the original planning API."""

from .level1.kv.layout import blocks
from .level2.kv.capacity import peak_blocks
from .level2.kv.forecast import estimate, probability, remaining
from .level2.scheduling.admission import optimize

__all__ = ["blocks", "peak_blocks", "probability", "remaining", "estimate", "optimize"]
