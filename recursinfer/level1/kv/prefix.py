"""Static prefix-caching launch options, hybrid group layout detection, and 910C defaults."""

from ...records import check

RECOMMENDED_910C_PROFILES = {
    "qwen4_35b_a3b_dp4": {
        "tp": 2,
        "dp": 4,
        "ep": True,
        "block_size": 1152,
        "match_unit": 128,
        "shared_checkpoint": True,
        "selective_split": True,
        "instant_min": 768,
        "low_min": 512,
        "low_hits": 3,
        "dp_route_slack": 1.0,
        "dp_route_slack_large_prefix": 1.5,
        "dp_route_kv_max": 0.85,
        "gpu_memory_utilization": 0.80,
        "cpu_offload": False,
    },
    "glm53_flash_online_w4a8_dp2": {
        "tp": 4,
        "dp": 2,
        "ep": True,
        "block_size": 2176,
        "match_unit": 128,
        "shared_checkpoint": True,
        "selective_split": True,
        "instant_min": 1536,
        "low_min": 1024,
        "low_hits": 4,
        "dp_route_slack": 1.0,
        "dp_route_kv_max": 0.85,
        "gpu_memory_utilization": 0.92,
        "cpu_offload": False,
    },
}

_NON_CACHEABLE_MANAGERS = frozenset({"CircularBufferManager", "RawTailManager"})


def prefix_match_args(match_unit, shared_checkpoint=True, prompt_details=True):
    """Build vLLM launch arguments for sub-block prefix matching."""
    check(type(match_unit) is int and match_unit > 0, "prefix match unit")
    args = ["--enable-prefix-caching", "--prefix-match-unit", str(match_unit)]
    if shared_checkpoint:
        args.append("--enable-mamba-shared-prefix-checkpoint")
    if prompt_details:
        args.append("--enable-prompt-tokens-details")
    return args


def validate_match_alignment(group_sizes, match_unit, min_cacheable_block=64):
    """Verify every prefix-cacheable hybrid group block size is divisible by match_unit."""
    check(type(match_unit) is int and match_unit > 0, "prefix match unit")
    cacheable = [s for s in group_sizes if s >= min_cacheable_block]
    check(bool(cacheable), "no prefix-cacheable KV cache groups")
    for size in cacheable:
        check(
            type(size) is int and size % match_unit == 0,
            f"KV group block_size {size} is not divisible by match_unit {match_unit}",
        )
    return cacheable


def detect_full_attention_group(managers):
    """Return the FullAttentionManager group index across hybrid layouts (e.g. GLM gid=0, Qwen4 gid=1)."""
    for gid, mgr in enumerate(managers):
        name = type(mgr).__name__
        if name in _NON_CACHEABLE_MANAGERS:
            continue
        if "FullAttention" in name or getattr(mgr, "is_full_attention", False):
            return gid
    return None
