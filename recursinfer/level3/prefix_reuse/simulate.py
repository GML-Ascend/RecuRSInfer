"""Offline trace simulator verifying L1-KV hybrid layout and L2-KV closed-loop controller."""

from ...level1.kv.layout import GroupSpec, blocks
from ...level2.kv.controller import KVPrefixController
from ...level2.kv.retention import shared_peak_blocks


def qwen4_group_specs():
    """6-group Qwen4-35B-A3B layout: 1 CircularBuffer(8) + 1 FullAttention(1152) + 4 AscendMamba(1152)."""
    return (
        GroupSpec(8, kind="CircularBufferManager", fixed_blocks=1, prefix_cacheable=False),
        GroupSpec(1152, kind="attention", prefix_cacheable=True),
        *(GroupSpec(1152, kind="mamba", prefix_cacheable=True) for _ in range(4)),
    )


def run_pressure_wave_simulation(total_blocks=1000):
    """Simulate normal -> elevated -> critical -> recovery KV waves on Qwen4 6-group layout."""
    specs = qwen4_group_specs()
    naive_sizes = (8, 1152, 1152, 1152, 1152, 1152)

    # 1. Compare naive vs hybrid vs shared-prefix peak blocks for 4 concurrent 2304-token Agent turns.
    active = [(2432, 64)] * 4
    naive_peak = sum(blocks(naive_sizes, n + t - 1) for n, t in active)
    hybrid_unshared = shared_peak_blocks(active, specs, prefix_groups=None)
    hybrid_shared = shared_peak_blocks(active, specs, prefix_groups=[(2304, (0, 1, 2, 3))], cow_guard=4)

    # 2. Replay KV pool pressure wave with oscillation around 75% and 88% boundaries.
    ctrl = KVPrefixController(instant_min=768, low_min=512, base_low_hits=3, hysteresis=0.05)
    util_wave = [0.40, 0.72, 0.76, 0.74, 0.80, 0.89, 0.86, 0.81, 0.65]
    tiers = []
    allowed_512 = 0
    paused_under_critical = 0
    toks = list(range(1024))
    for step, util in enumerate(util_wave):
        free = int(round(total_blocks * (1.0 - util)))
        adv = ctrl.on_step(free, total_blocks)
        tiers.append(adv.pressure)
        ok = ctrl.should_checkpoint(toks, 512, request_id=f"req-{step}", now=float(step))
        if ok:
            allowed_512 += 1
        elif not adv.allow_subblock_checkpoint:
            paused_under_critical += 1

    return {
        "naive_peak_blocks": naive_peak,
        "hybrid_unshared_peak_blocks": hybrid_unshared,
        "hybrid_shared_peak_blocks": hybrid_shared,
        "overcount_reduction_x": round(naive_peak / max(1, hybrid_shared), 2),
        "pressure_tiers": tiers,
        "transitions": ctrl.transitions,
        "allowed_512": allowed_512,
        "paused_under_critical": paused_under_critical,
        "snapshot": ctrl.snapshot(),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_pressure_wave_simulation(), indent=2))
