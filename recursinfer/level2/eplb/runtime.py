"""Model/runtime glue kept separate from the pure-Python controller."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
from .config import EplbConfig
from .controller import EplbController
from .migration import StaticPlacementBackend

def read_model_config(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))

def controller_from_checkpoint(model_path: str | Path, *, run_dir: str | Path | None = None, **overrides: Any) -> EplbController:
    model_path = Path(model_path)
    config = EplbConfig.from_model_config(read_model_config(model_path / "config.json"), **overrides)
    return EplbController(config, run_dir=run_dir, workload_key=str(model_path))

def ascend_additional_config(placement_path: str | Path, *, phase: str = "all", mode: str = "static") -> str:
    """Return the vLLM-Ascend JSON for a static, validated placement reload."""
    if mode not in {"static", "dynamic"}:
        raise ValueError("mode must be static or dynamic")
    if mode == "static" and not str(placement_path).endswith(".json"):
        raise ValueError("static placement path must end in .json")
    return json.dumps({"eplb_config": {"mode": mode, "load_collection_phase": phase, "expert_placement_path": str(placement_path)}})

def static_controller(model_path: str | Path, placement_path: str | Path, *, run_dir: str | Path | None = None, **overrides: Any) -> EplbController:
    controller = controller_from_checkpoint(model_path, run_dir=run_dir, **overrides)
    controller.backend = StaticPlacementBackend(str(placement_path))
    return controller
