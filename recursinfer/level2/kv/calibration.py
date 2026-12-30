"""Online workload prefix-overlap estimator and automatic L1/L2-KV policy calibrator."""

from ...level1.kv.prefix import should_enable_prefix_mode
from ...records import check


def estimate_batch_prefix_overlap(token_sequences, match_unit=128):
    """Estimate prefix cache hit ratio and sub-block junction distribution from a sample batch.

    Computes exact `match_unit`-aligned longest common prefix against previously seen
    sequences in the batch (respecting lookahead=1 so the final token is never cached).
    """
    check(type(match_unit) is int and match_unit > 0, "match_unit")
    seen_prefixes = set()
    total_tokens = 0
    cached_tokens = 0
    subblock_hits = 0
    hit_lengths = []

    for seq in token_sequences:
        n = len(seq)
        total_tokens += n
        usable = max(0, n - 1)  # lookahead=1
        n_units = usable // match_unit
        best_hit = 0
        # Walk prefix chunks and track deepest match already in seen_prefixes.
        prefix_keys = []
        acc = ()
        for u in range(n_units):
            chunk = tuple(seq[u * match_unit : (u + 1) * match_unit])
            acc = (acc, hash(chunk))
            prefix_keys.append((acc, (u + 1) * match_unit))
            if acc in seen_prefixes:
                best_hit = (u + 1) * match_unit
        for key, _ in prefix_keys:
            seen_prefixes.add(key)
        cached_tokens += best_hit
        if best_hit > 0:
            hit_lengths.append(best_hit)
            if best_hit < 1152:
                subblock_hits += 1

    count = len(token_sequences)
    avg_prompt = round(total_tokens / count, 2) if count else 0.0
    hit_ratio = round(cached_tokens / total_tokens, 4) if total_tokens else 0.0
    return {
        "requests": count,
        "avg_prompt_tokens": avg_prompt,
        "total_tokens": total_tokens,
        "estimated_cached_tokens": cached_tokens,
        "estimated_hit_ratio": hit_ratio,
        "subblock_hit_count": subblock_hits,
        "hit_lengths": hit_lengths,
    }


def calibrate_prefix_policy(
    token_sequences,
    block_size=1152,
    match_unit=128,
    dp_size=1,
    min_subblock_avg_prompt=None,
    aclgraph_full_decode=True,
    target_concurrency=16,
):
    """Automatically recommend L1/L2-KV prefix settings from a sample workload batch."""
    check(type(block_size) is int and block_size > 0 and block_size % match_unit == 0, "block_size")
    stats = estimate_batch_prefix_overlap(token_sequences, match_unit=match_unit)
    enable = should_enable_prefix_mode(stats["avg_prompt_tokens"], stats["estimated_hit_ratio"])
    # Verified on Qwen4-35B-A3B TP=2 (MTP=3, avg_prompt=892 < 1152): even at 72.35% sub-block hit,
    # per-step checkpoint/CoW overhead (TPOT +10.9%) outweighs ~650-tok prefill savings (S=0.8574).
    # For dp_size=1 require avg_prompt >= block_size; for dp_size>1 DP routing lowers the break-even.
    subblock_floor = (
        int(min_subblock_avg_prompt)
        if min_subblock_avg_prompt is not None
        else (block_size if dp_size == 1 else int(block_size * 0.75))
    )
    has_subblock = stats["subblock_hit_count"] > 0 and stats["avg_prompt_tokens"] >= subblock_floor

    # Choose instant_min & low_min relative to native block_size (Qwen4=1152 -> 768/512; GLM=2176 -> 1536/1024).
    instant_min = 768 if block_size <= 1152 else 1536
    low_min = 512 if block_size <= 1152 else 1024
    low_hits = 3 if block_size <= 1152 else 4
    if dp_size > 1 and target_concurrency >= 32:
        dp_slack = 2.0
    elif stats["avg_prompt_tokens"] >= 1536 and not has_subblock:
        dp_slack = 1.5
    else:
        dp_slack = 1.0

    # Verified on Ascend 910C Qwen4-35B-A3B FULL_DECODE_ONLY ACLGraph (1024/2048/4096):
    # shrinking chunk_budget below 4096 multiplies eager mixed-batch steps and hurts BOTH
    # throughput (-39.7%) and decode TPOT (+20.4%); keep chunk_budget >= 4096 under ACLGraph.
    chunk_budget = 4096 if aclgraph_full_decode else 4096
    # Verified on 910C LES (SGLang #61586 & vllm-ascend #4): LES excels at high-concurrency
    # capacity-bound / single-Die TP=1 deployments, whereas low-concurrency ACLGraph prefers full HBM.
    expert_cache_slots = 128 if (target_concurrency >= 32 and not aclgraph_full_decode) else 0

    return {
        "enable_prefix_mode": enable,
        "enable_subblock_checkpoint": enable and has_subblock,
        "match_unit": match_unit if enable else block_size,
        "selective_split": enable,
        "adaptive_gate": enable and has_subblock,
        "instant_min": instant_min,
        "low_min": low_min,
        "low_hits": low_hits,
        "enable_dp_prefix_route": enable and dp_size > 1,
        "dp_route_slack": dp_slack,
        "chunk_budget": chunk_budget,
        "expert_cache_slots": expert_cache_slots,
        "stats": stats,
    }
