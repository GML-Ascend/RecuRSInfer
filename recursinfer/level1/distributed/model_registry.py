"""Pluggable model migration adapters for G0 structural staging and verification (L1-DIST).

Decouples :mod:`recursinfer.level1.distributed.migrate` from hardcoded Qwen4-only
checks so both ``Qwen4-35B-A3B`` (with ``stage_qwen4`` + ``tokenizer-compat`` +
PLE ``dp_shared_memory`` guard) and ``GLM-5.3-Flash`` (or generic HF checkpoints)
share one auditable G0 staging contract.
"""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil

from ...records import check
from ...stage_qwen4 import stage as stage_qwen4_view


@dataclass(frozen=True)
class ModelMigrationSpec:
    """Declarative G0 structural contract for a model family."""

    name: str
    source_architectures: tuple[str, ...]
    staged_architectures: tuple[str, ...]
    model_types: tuple[str, ...]
    requires_qwen4_stage: bool = False
    requires_tokenizer_compat: bool = False
    default_env: tuple[tuple[str, str], ...] = ()
    recommended_plan_2die: str = "dp2-ep2"

    def env_dict(self) -> dict[str, str]:
        return dict(self.default_env)

    def describe(self) -> dict:
        return asdict(self)


QWEN4_MIGRATION = ModelMigrationSpec(
    name="qwen4",
    source_architectures=(
        "Qwen4MoeForConditionalGeneration",
        "Qwen4ExpForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
    ),
    staged_architectures=("Qwen4ExpForConditionalGeneration",),
    model_types=("qwen4_moe", "qwen4_exp"),
    requires_qwen4_stage=True,
    requires_tokenizer_compat=True,
    default_env=(("RSI_QWEN4", "1"), ("RECURSINFER_DISABLE_DP_SHARED_MEMORY", "1")),
    recommended_plan_2die="dp2-ep2",
)

GLM53_FLASH_MIGRATION = ModelMigrationSpec(
    name="glm53-flash",
    source_architectures=(
        "Glm4MoeForConditionalGeneration",
        "Glm4MoeForCausalLM",
        "Glm5MoeForCausalLM",
    ),
    staged_architectures=(
        "Glm4MoeForConditionalGeneration",
        "Glm4MoeForCausalLM",
        "Glm5MoeForCausalLM",
    ),
    model_types=("glm4_moe", "glm5_moe", "glm"),
    requires_qwen4_stage=False,
    requires_tokenizer_compat=False,
    default_env=(("RSI_QWEN4", "0"),),
    recommended_plan_2die="dp2-ep2",
)

GENERIC_HF_MIGRATION = ModelMigrationSpec(
    name="generic-hf",
    source_architectures=(),
    staged_architectures=(),
    model_types=(),
    requires_qwen4_stage=False,
    requires_tokenizer_compat=False,
    default_env=(),
    recommended_plan_2die="tp2",
)

MIGRATION_SPECS: dict[str, ModelMigrationSpec] = {
    "qwen4": QWEN4_MIGRATION,
    "qwen4-35b-a3b": QWEN4_MIGRATION,
    "glm53-flash": GLM53_FLASH_MIGRATION,
    "glm-5.3-flash": GLM53_FLASH_MIGRATION,
    "generic-hf": GENERIC_HF_MIGRATION,
    "generic": GENERIC_HF_MIGRATION,
}


def get_migration_spec(name: str) -> ModelMigrationSpec:
    key = name.strip().lower()
    if key in MIGRATION_SPECS:
        return MIGRATION_SPECS[key]
    raise ValueError(f"Unknown migration adapter {name}; choose from {', '.join(sorted(MIGRATION_SPECS))}")


def detect_migration_spec(source: Path) -> ModelMigrationSpec:
    """Auto-detect the appropriate migration adapter from ``source/config.json``."""
    cfg_path = Path(source) / "config.json"
    check(cfg_path.is_file(), f"Missing config.json under {source}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    archs = tuple(cfg.get("architectures") or ())
    mtype = str(cfg.get("model_type") or "").lower()
    for spec in (QWEN4_MIGRATION, GLM53_FLASH_MIGRATION):
        if any(a in spec.source_architectures for a in archs) or (mtype and mtype in spec.model_types):
            return spec
    return GENERIC_HF_MIGRATION


def _discover_shards(directory: Path) -> tuple[list[str], str]:
    """Locate safetensors weight shards via index JSON or direct directory scan."""
    index_path = directory / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        shards = sorted(set((index.get("weight_map") or {}).values()))
        return shards, "indexed"
    direct = sorted(p.name for p in directory.glob("*.safetensors"))
    return direct, "single_or_glob"


def _stage_generic_view(source: Path, view: Path) -> None:
    """Stage a non-Qwen4 HF directory via lightweight copy/symlink view."""
    view.mkdir(parents=True)
    for item in source.iterdir():
        dst = view / item.name
        if item.is_dir():
            shutil.copytree(item, dst)
        else:
            try:
                dst.symlink_to(item)
            except OSError:
                shutil.copy2(item, dst)


def stage_and_validate_g0(
    source: Path,
    view: Path,
    *,
    adapter: str | ModelMigrationSpec = "auto",
    stage_fn=None,
) -> dict:
    """Execute G0 staging and structural validation using the selected model adapter."""
    source, view = Path(source).resolve(), Path(view)
    check((source / "config.json").is_file(), f"Missing config.json under {source}")
    if view.exists():
        raise ValueError(f"Target view already exists: {view}")

    spec = (
        detect_migration_spec(source)
        if adapter == "auto"
        else (adapter if isinstance(adapter, ModelMigrationSpec) else get_migration_spec(adapter))
    )

    if spec.requires_qwen4_stage:
        (stage_fn or stage_qwen4_view)(source, view)
    else:
        (stage_fn or _stage_generic_view)(source, view)

    config = json.loads((view / "config.json").read_text(encoding="utf-8"))
    archs = config.get("architectures") or []
    check(len(archs) >= 1, "Missing architectures list in staged config.json")
    if spec.staged_architectures:
        check(
            archs[0] in spec.staged_architectures,
            f"Unexpected architecture {archs[0]} for adapter {spec.name}",
        )

    shards, shard_mode = _discover_shards(view)
    check(
        bool(shards) and all((view / s).is_file() for s in shards),
        "Incomplete model shards",
    )
    if spec.requires_tokenizer_compat:
        check((view / "tokenizer-compat" / "tokenizer.json").is_file(), "Missing tokenizer-compat")
    else:
        has_tok = (
            (view / "tokenizer.json").is_file()
            or (view / "tokenizer_config.json").is_file()
            or (view / "tokenizer-compat" / "tokenizer.json").is_file()
        )
        check(has_tok, "Missing tokenizer metadata in staged checkpoint")

    return dict(
        source=str(source),
        view=str(view),
        adapter=spec.name,
        architecture=archs[0],
        shards=len(shards),
        shard_mode=shard_mode,
        env=spec.env_dict(),
    )
