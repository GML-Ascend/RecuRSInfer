"""Static L1-KV page-size, block-table layout, HBM budget, and attention backend selector."""

from dataclasses import dataclass

from ...records import check
from .prefix import prefix_match_args, validate_shared_checkpoint_prereqs

_DTYPE_BYTES = {
    "auto": 2,
    "bf16": 2,
    "bfloat16": 2,
    "fp16": 2,
    "float16": 2,
    "fp8": 1,
    "fp8_e4m3": 1,
    "int8": 1,
}

_MODEL_BACKENDS = {
    "hybrid_mamba": "ASCEND_HYBRID_PAGED",
    "gqa": "ASCEND_PAGED",
    "mla": "ASCEND_MLA_PAGED",
}


@dataclass(frozen=True)
class KVBackendPlan:
    """Resolved static L1-KV backend, page/block layout, and HBM capacity plan."""

    model_family: str
    backend: str
    block_size: int
    match_unit: int
    kv_cache_dtype: str
    mamba_cache_mode: str
    bytes_per_block_per_die: int
    block_table_entry_bytes: int
    cli_args: tuple


def select_kv_backend(
    model_family,
    num_attn_layers,
    num_kv_heads,
    head_dim,
    tp=1,
    block_size=128,
    match_unit=128,
    kv_cache_dtype="bf16",
    enable_prefix_caching=True,
    enable_subblock_checkpoint=False,
    has_speculative=False,
    kv_lora_rank=0,
    qk_rope_head_dim=0,
):
    """Select Ascend attention backend, page/block sizing, and launch args for L1-KV.

    Supports three families:
      - `hybrid_mamba`: Hybrid linear/GDN + FullAttention (e.g. Qwen4-35B-A3B, block_size=1152, match_unit=128).
      - `gqa`: Standard GQA/MHA PagedAttention (block_size=128).
      - `mla`: Compressed latent KV (DeepSeek / GLM MLA, uses `kv_lora_rank + qk_rope_head_dim`).
    """
    check(model_family in _MODEL_BACKENDS, "model_family")
    check(type(num_attn_layers) is int and num_attn_layers > 0, "num_attn_layers")
    check(type(tp) is int and tp >= 1, "tp")
    check(type(block_size) is int and block_size > 0, "block_size")
    check(type(match_unit) is int and match_unit > 0 and block_size % match_unit == 0, "match_unit")
    check(kv_cache_dtype in _DTYPE_BYTES, "kv_cache_dtype")

    elem_bytes = _DTYPE_BYTES[kv_cache_dtype]
    if model_family == "mla":
        check(kv_lora_rank > 0 and qk_rope_head_dim > 0, "MLA requires kv_lora_rank and qk_rope_head_dim")
        # MLA stores a single compressed latent + RoPE key vector per token per layer (replicated across TP).
        bytes_per_tok = num_attn_layers * (kv_lora_rank + qk_rope_head_dim) * elem_bytes
    else:
        check(type(num_kv_heads) is int and num_kv_heads > 0, "num_kv_heads")
        check(type(head_dim) is int and head_dim > 0, "head_dim")
        # K and V tensors sharded across TP (clamped to >=1 head per die for replicated small-KV models).
        heads_per_die = max(1, (num_kv_heads + tp - 1) // tp)
        bytes_per_tok = num_attn_layers * 2 * heads_per_die * head_dim * elem_bytes

    bytes_per_block = bytes_per_tok * block_size
    mamba_mode = "align" if (model_family == "hybrid_mamba" and enable_prefix_caching) else "none"

    cli = []
    if model_family == "hybrid_mamba":
        cli.extend(["--mamba-cache-mode", mamba_mode])
    if kv_cache_dtype not in ("auto", "bf16", "bfloat16", "fp16", "float16"):
        cli.extend(["--kv-cache-dtype", kv_cache_dtype])

    if enable_prefix_caching:
        if enable_subblock_checkpoint:
            validate_shared_checkpoint_prereqs(
                enable_prefix_caching=True,
                match_unit=match_unit,
                block_size=block_size,
                has_speculative=has_speculative,
            )
            cli.extend(prefix_match_args(match_unit=match_unit, shared_checkpoint=True, prompt_details=True))
        else:
            cli.extend(["--enable-prefix-caching", "--enable-prompt-tokens-details"])
    else:
        cli.extend(["--no-enable-prefix-caching", "--enable-prompt-tokens-details"])

    return KVBackendPlan(
        model_family=model_family,
        backend=_MODEL_BACKENDS[model_family],
        block_size=block_size,
        match_unit=match_unit,
        kv_cache_dtype=kv_cache_dtype,
        mamba_cache_mode=mamba_mode,
        bytes_per_block_per_die=bytes_per_block,
        block_table_entry_bytes=4,  # int32 physical block ID per slot
        cli_args=tuple(cli),
    )


def estimate_block_table_capacity(plan, free_hbm_gib, max_model_len=32768, max_num_seqs=64):
    """Estimate maximum physical KV blocks, token capacity, and block-table memory per die."""
    check(free_hbm_gib > 0.0, "free_hbm_gib")
    check(type(max_model_len) is int and max_model_len > 0, "max_model_len")
    check(type(max_num_seqs) is int and max_num_seqs > 0, "max_num_seqs")

    free_bytes = int(free_hbm_gib * (1024 ** 3))
    slots_per_seq = (max_model_len + plan.block_size - 1) // plan.block_size
    block_table_bytes = max_num_seqs * slots_per_seq * plan.block_table_entry_bytes
    usable_bytes = max(0, free_bytes - block_table_bytes)
    max_blocks = usable_bytes // plan.bytes_per_block_per_die
    return {
        "max_blocks": int(max_blocks),
        "max_kv_tokens": int(max_blocks * plan.block_size),
        "slots_per_seq": int(slots_per_seq),
        "block_table_bytes": int(block_table_bytes),
        "bytes_per_block_mib": round(plan.bytes_per_block_per_die / (1024 * 1024), 3),
    }


def internal_fragmentation_ratio(avg_prompt_tokens, block_size, match_unit=None):
    """Expected prefix-boundary internal fragmentation fraction for coarse vs sub-block paging.

    Under uniform prompt lengths, expected wasted tail before the next cacheable boundary is
    `(unit / 2) / avg_prompt_tokens`, capped at 1.0.
    """
    check(avg_prompt_tokens > 0, "avg_prompt_tokens")
    check(type(block_size) is int and block_size > 0, "block_size")
    unit = block_size if match_unit is None else match_unit
    check(type(unit) is int and unit > 0 and block_size % unit == 0, "match_unit")
    return round(min(1.0, (0.5 * unit) / float(avg_prompt_tokens)), 4)
