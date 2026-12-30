"""Explicit migration boundary for vLLM-Ascend expert weights."""
from __future__ import annotations
import time
from dataclasses import dataclass
from typing import Callable, Protocol
from .placement import Placement

@dataclass(frozen=True)
class MigrationResult:
    applied: bool
    restored: bool
    mapping_version: int
    elapsed_us: float
    bytes_moved: int
    message: str = ""

class MigrationBackend(Protocol):
    supports_online: bool
    def apply(self, old: Placement, new: Placement) -> MigrationResult: ...
    def restore(self, current: Placement, original: Placement) -> MigrationResult: ...

class InMemoryMigrationBackend:
    """Invariant-test backend. It does not claim device work."""
    supports_online = True
    def __init__(self, bytes_per_expert: int = 0) -> None:
        self.current, self.bytes_per_expert = None, bytes_per_expert
    def apply(self, old: Placement, new: Placement) -> MigrationResult:
        start = time.perf_counter_ns(); new.validate(); self.current = new
        changed = sum(a != b for x, y in zip(old.rows, new.rows) for a, b in zip(x, y))
        return MigrationResult(True, False, new.version, (time.perf_counter_ns() - start) / 1000, changed * self.bytes_per_expert, "in-memory")
    def restore(self, current: Placement, original: Placement) -> MigrationResult:
        start = time.perf_counter_ns(); original.validate(); self.current = original
        return MigrationResult(True, True, original.version, (time.perf_counter_ns() - start) / 1000, 0, "in-memory restore")

class CallbackMigrationBackend:
    """Production boundary. Callback must complete real weight exchange."""
    supports_online = True
    def __init__(self, apply_callback: Callable[[Placement, Placement], MigrationResult], restore_callback: Callable[[Placement, Placement], MigrationResult] | None = None) -> None:
        self._apply, self._restore = apply_callback, restore_callback or apply_callback
    def apply(self, old: Placement, new: Placement) -> MigrationResult:
        result = self._apply(old, new)
        if not isinstance(result, MigrationResult) or not result.applied:
            raise RuntimeError("migration callback did not confirm a completed weight exchange")
        return result
    def restore(self, current: Placement, original: Placement) -> MigrationResult:
        result = self._restore(current, original)
        if not isinstance(result, MigrationResult) or not result.applied:
            raise RuntimeError("restore callback did not confirm a completed weight exchange")
        return result

class StaticPlacementBackend:
    supports_online = False
    def __init__(self, path: str) -> None: self.path = path
    def apply(self, old: Placement, new: Placement) -> MigrationResult:
        start = time.perf_counter_ns(); new.write_snapshot(self.path)
        return MigrationResult(False, False, new.version, (time.perf_counter_ns() - start) / 1000, 0, "static snapshot written; restart required")
    def restore(self, current: Placement, original: Placement) -> MigrationResult: return self.apply(current, original)
