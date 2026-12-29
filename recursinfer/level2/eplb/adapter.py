"""vLLM-Ascend runtime adapter for L2-EPLB.

The adapter is intentionally thin.  vLLM-Ascend owns the device-side P2P
weight movement and routing-table refresh.  RecuRSInfer supplies a validated
CPU placement and records the returned migration timing.
"""
from __future__ import annotations

from typing import Any, Callable

from .migration import CallbackMigrationBackend, MigrationResult, StaticPlacementBackend
from .placement import Placement


def make_callback_backend(
    apply_mapping: Callable[[Placement, Placement], MigrationResult],
    restore_mapping: Callable[[Placement, Placement], MigrationResult] | None = None,
) -> CallbackMigrationBackend:
    return CallbackMigrationBackend(apply_mapping, restore_mapping)


def make_static_backend(path: str) -> StaticPlacementBackend:
    return StaticPlacementBackend(path)


def placement_to_physical_tensor(placement: Placement, *, device: Any = None) -> Any:
    """Convert rows of logical IDs into the backend's physical-map tensor."""
    placement.validate()
    import torch

    tensor = torch.tensor(placement.rows, dtype=torch.int64, device=device)
    return tensor


def ascend_mapping_callback(
    state: Any,
    model_config: Any,
    to_tensor: Callable[[Placement], Any] = placement_to_physical_tensor,
) -> Callable[[Placement, Placement], MigrationResult]:
    """Build a callback that performs real vLLM-Ascend weight migration.

    The private vLLM-Ascend 0.35 copy must expose
    ``AscendEplbState.apply_expert_placement``.  Falling back to a Python map
    update is forbidden because it would leave expert weights stale.
    """

    def apply(old: Placement, new: Placement) -> MigrationResult:
        fn = getattr(state, "apply_expert_placement", None)
        if fn is None:
            raise RuntimeError(
                "this vLLM-Ascend build has no online apply_expert_placement hook; "
                "use static reload or install the private runtime patch"
            )
        result = fn(model_config, to_tensor(new), old.to_snapshot(), new.to_snapshot())
        if isinstance(result, MigrationResult):
            return result
        if not isinstance(result, dict) or not result.get("applied", False):
            raise RuntimeError("backend did not confirm a completed expert weight exchange")
        return MigrationResult(
            applied=True,
            restored=False,
            mapping_version=int(result.get("mapping_version", new.version)),
            elapsed_us=float(result.get("elapsed_us", 0.0)),
            bytes_moved=int(result.get("bytes_moved", 0)),
            message="vLLM-Ascend P2P rearrange and routing-table refresh completed",
        )

    return apply
