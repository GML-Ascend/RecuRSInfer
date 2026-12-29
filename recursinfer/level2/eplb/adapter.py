"""Optional vLLM-Ascend integration boundary."""
from __future__ import annotations
from typing import Any, Callable
from .migration import CallbackMigrationBackend, MigrationResult, StaticPlacementBackend
from .placement import Placement

def make_callback_backend(apply_mapping: Callable[[Placement, Placement], MigrationResult], restore_mapping: Callable[[Placement, Placement], MigrationResult] | None = None) -> CallbackMigrationBackend:
    return CallbackMigrationBackend(apply_mapping, restore_mapping)
def make_static_backend(path: str) -> StaticPlacementBackend: return StaticPlacementBackend(path)
def ascend_mapping_callback(state: Any, model_config: Any, to_tensor: Callable[[Placement], Any]) -> Callable[[Placement, Placement], MigrationResult]:
    def apply(old: Placement, new: Placement) -> MigrationResult:
        fn = getattr(state, "apply_expert_placement", None)
        if fn is None:
            raise RuntimeError("this vLLM-Ascend build has no online apply_expert_placement hook; use static reload or a communicator-backed adapter")
        result = fn(model_config, to_tensor(new), old.to_snapshot(), new.to_snapshot())
        if not isinstance(result, MigrationResult): raise RuntimeError("apply_expert_placement must return MigrationResult")
        return result
    return apply
