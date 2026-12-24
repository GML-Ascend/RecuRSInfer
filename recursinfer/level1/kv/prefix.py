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


def should_enable_prefix_mode(avg_prompt_tokens, estimated_hit_ratio=0.0, min_avg_prompt=640, min_hit_ratio=0.15):
    """Decide at launch time whether sub-block prefix caching beats align-mode overhead.

    Empirically verified on Qwen4-35B-A3B TP=2 (RecuRSInfer 192-req digit-copy replay,
    avg_prompt=377, hit_ratio=9.55%): align-mode overhead (-6.2%) outweighs small hits.
    On multi-turn Agent workloads (avg_prompt >= 640 or hit_ratio >= 15%), sub-block
    prefix reuse yields +11% to +32% throughput and -15% to -47% TTFT.
    """
    return avg_prompt_tokens >= min_avg_prompt or estimated_hit_ratio >= min_hit_ratio


def validate_shared_checkpoint_prereqs(enable_prefix_caching, match_unit, block_size, has_speculative=True):
    """Fail fast at launch if sub-block shared checkpoints cannot activate on vLLM-Ascend.

    Verified on Qwen4-35B-A3B TP=2 without MTP: `--enable-mamba-shared-prefix-checkpoint`
    silently stays inactive (0% sub-block hit) unless speculative decoding (MTP) is enabled.
    """
    check(bool(enable_prefix_caching), "shared checkpoint requires --enable-prefix-caching")
    check(type(match_unit) is int and match_unit > 0 and block_size % match_unit == 0, "match_unit alignment")
    check(bool(has_speculative), "shared checkpoint requires MTP/speculative decoding enabled")
    return True
