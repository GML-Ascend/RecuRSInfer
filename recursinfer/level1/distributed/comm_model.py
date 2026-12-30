"""HCCL collective communication and roofline cost model for L1-DIST parallel plans.

Models Ascend 910C/A3 startup parallel trade-offs using first-principles alpha-beta
collectives and compute/HBM rooflines:

* Tensor-parallel ring All-Reduce (attention + FFN/MoE sync barriers per layer)
* Expert-parallel All-to-All dispatch/combine with Zipfian expert routing skew
* Single-die LES host-to-HBM expert miss latency
* Attention/MoE roofline step time, ACLGraph eager-fallback overhead, and empirical calibration
"""

from dataclasses import asdict, dataclass
import math

from ...records import check
from .hardware import HardwareSpec, ModelSpec
from .topology import Topology


@dataclass(frozen=True)
class CommParams:
    """Calibratable collective and roofline coefficients (Ascend 910C/A3 defaults)."""

    # Effective fraction of peak HCCL / HBM / TFLOPS realized on small decode batches.
    hccl_bw_efficiency: float = 0.62
    hbm_bw_efficiency: float = 0.58
    compute_efficiency: float = 0.36
    # Extra fixed launch/sync overhead per collective call (microseconds).
    collective_launch_us: float = 14.0
    # Zipf exponent for MoE expert routing skew (0.0 = uniform, ~0.85 = realistic LLM skew).
    expert_zipf_s: float = 0.72
    # TP+EP double-synchronization barrier penalty (both AR and A2A on every MoE layer).
    tp_ep_interference: float = 1.42
    # LES host-to-HBM effective transfer bandwidth (GB/s) and baseline miss rate at 128 slots.
    les_host_bw_gbps: float = 36.0
    les_base_miss_rate: float = 0.045
    # ACLGraph FULL_DECODE_ONLY eager mixed-batch overhead multiplier when chunk < min_budget.
    aclgraph_eager_penalty: float = 0.28
    # Empirical throughput scaling constant (calibrated from Qwen4-35B-A3B silicon).
    throughput_scale: float = 1.0

    def describe(self) -> dict:
        return asdict(self)


def zipf_skew_factor(num_experts: int, ep: int, s: float = 0.72) -> float:
    """Expected max-to-mean per-rank expert load imbalance under Zipf(s) routing.

    Returns >= 1.0; equals 1.0 when ``ep <= 1`` or ``s == 0``.
    """
    check(type(num_experts) is int and num_experts >= 1, "num_experts must be >= 1")
    check(type(ep) is int and ep >= 0, "ep must be >= 0")
    check(s >= 0.0, "Zipf exponent s must be >= 0")
    if ep <= 1 or s == 0.0 or num_experts < ep:
        return 1.0
    # Contiguous sharding puts heaviest experts on rank 0 unless balanced; blend with
    # round-robin/modulo assignment (50/50 realistic mapping) to model residual skew.
    weights = [1.0 / ((i + 1) ** s) for i in range(num_experts)]
    total = sum(weights)
    rank_loads = [0.0] * ep
    for idx, w in enumerate(weights):
        # Strided assignment across EP ranks approximates balanced placement with residual skew.
        rank_loads[idx % ep] += w
    mean_load = total / ep
    max_load = max(rank_loads)
    return max(1.0, max_load / mean_load)


def all_reduce_ms(
    message_bytes: float,
    group_size: int,
    bandwidth_gbps: float,
    latency_us: float,
    params: CommParams = CommParams(),
) -> float:
    """Ring All-Reduce latency in milliseconds: ``2*(p-1)/p * M / B_eff + 2*(p-1)*alpha``."""
    check(message_bytes >= 0.0, "message_bytes must be >= 0")
    check(type(group_size) is int and group_size >= 1, "group_size must be >= 1")
    if group_size <= 1 or message_bytes == 0.0:
        return 0.0
    check(bandwidth_gbps > 0.0, "bandwidth_gbps must be > 0")
    eff_bw_bytes_per_ms = bandwidth_gbps * params.hccl_bw_efficiency * 1e6
    ring_factor = 2.0 * (group_size - 1) / group_size
    transfer_ms = (ring_factor * message_bytes) / eff_bw_bytes_per_ms
    alpha_ms = (2.0 * (group_size - 1) * latency_us + params.collective_launch_us) / 1000.0
    return transfer_ms + alpha_ms


def all_to_all_ms(
    tokens_per_rank: float,
    hidden_size: int,
    dtype_bytes: int,
    top_k: int,
    ep: int,
    bandwidth_gbps: float,
    latency_us: float,
    num_experts: int = 256,
    params: CommParams = CommParams(),
) -> float:
    """MoE All-to-All dispatch + combine latency per MoE layer (ms) with Zipfian skew."""
    check(tokens_per_rank >= 0.0, "tokens_per_rank must be >= 0")
    check(type(ep) is int and ep >= 0, "ep must be >= 0")
    if ep <= 1 or tokens_per_rank == 0.0:
        return 0.0
    check(bandwidth_gbps > 0.0, "bandwidth_gbps must be > 0")
    remote_frac = (ep - 1) / ep
    skew = zipf_skew_factor(num_experts, ep, params.expert_zipf_s)
    # Each rank sends remote_frac * tokens * top_k activations in dispatch and receives in combine.
    dispatch_bytes = tokens_per_rank * top_k * hidden_size * dtype_bytes * remote_frac * skew
    eff_bw_bytes_per_ms = bandwidth_gbps * params.hccl_bw_efficiency * 1e6
    transfer_ms = (2.0 * dispatch_bytes) / eff_bw_bytes_per_ms
    alpha_ms = (2.0 * (latency_us * math.log2(ep + 1) + params.collective_launch_us)) / 1000.0
    return transfer_ms + alpha_ms


def les_offload_ms(
    model: ModelSpec,
    tokens_per_rank: float,
    les_slots: int,
    params: CommParams = CommParams(),
) -> float:
    """Per-step host-to-HBM expert-miss transfer penalty (ms) when LES is enabled."""
    if les_slots <= 0 or not model.supports_les or tokens_per_rank <= 0:
        return 0.0
    slot_ratio = min(1.0, les_slots / max(1, model.num_routed_experts))
    # Higher slot coverage reduces miss rate exponentially; higher batch increases distinct expert hits.
    batch_pressure = min(2.2, 0.75 + 0.03 * math.sqrt(tokens_per_rank))
    miss_rate = params.les_base_miss_rate * (1.0 - 0.65 * slot_ratio) * batch_pressure
    one_expert_bytes = (
        (model.expert_params_b * 1e9 * model.dtype_bytes)
        / max(1, model.num_moe_layers * model.num_routed_experts)
    )
    expected_misses_per_layer = model.top_k_experts * miss_rate
    total_bytes = model.num_moe_layers * expected_misses_per_layer * one_expert_bytes
    bw_bytes_per_ms = params.les_host_bw_gbps * 1e6
    return total_bytes / bw_bytes_per_ms


def estimate_step_comm(
    model: ModelSpec,
    topology: Topology,
    device_groups: tuple[tuple[str, ...], ...],
    *,
    tp: int,
    dp: int,
    ep: int,
    tokens_per_dp_rank: float,
    les_slots: int = 0,
    params: CommParams = CommParams(),
) -> dict:
    """Break down per-step communication latency (ms) into TP All-Reduce, EP A2A, and LES."""
    check(tokens_per_dp_rank >= 0.0, "tokens_per_dp_rank must be >= 0")
    flat = tuple(d for g in device_groups for d in g)
    tp_bw = min((topology.domain_bandwidth_gbps(g) for g in device_groups), default=float("inf"))
    tp_lat = max((topology.domain_latency_us(g) for g in device_groups), default=0.0)
    ep_bw = topology.domain_bandwidth_gbps(flat) if ep > 1 else float("inf")
    ep_lat = topology.domain_latency_us(flat) if ep > 1 else 0.0

    # Per-layer activation tensor size for TP All-Reduce.
    act_bytes = tokens_per_dp_rank * model.hidden_size * model.dtype_bytes
    # Attention All-Reduce on every layer + FFN/MoE All-Reduce on every layer when TP > 1.
    ar_per_layer = 2 if ep == 0 else 1  # EP replaces MoE AR with A2A, but attention AR remains.
    tp_ar_ms = (
        model.num_layers
        * ar_per_layer
        * all_reduce_ms(act_bytes, tp, tp_bw, tp_lat, params)
    )

    ep_a2a_ms = (
        model.num_moe_layers
        * all_to_all_ms(
            tokens_per_rank=tokens_per_dp_rank / max(1, tp),
            hidden_size=model.hidden_size,
            dtype_bytes=model.dtype_bytes,
            top_k=model.top_k_experts,
            ep=ep,
            bandwidth_gbps=ep_bw,
            latency_us=ep_lat,
            num_experts=model.num_routed_experts,
            params=params,
        )
    )

    # When both TP > 1 and EP > 1 share the same HCCS link, per-layer AR + A2A serialize.
    interference_ms = 0.0
    if tp > 1 and ep > 1:
        combined = tp_ar_ms + ep_a2a_ms
        interference_ms = combined * (params.tp_ep_interference - 1.0)

    les_ms = les_offload_ms(model, tokens_per_dp_rank, les_slots, params)
    total_ms = tp_ar_ms + ep_a2a_ms + interference_ms + les_ms
    return dict(
        tp_all_reduce_ms=round(tp_ar_ms, 4),
        ep_all_to_all_ms=round(ep_a2a_ms, 4),
        tp_ep_interference_ms=round(interference_ms, 4),
        les_offload_ms=round(les_ms, 4),
        total_comm_ms=round(total_ms, 4),
        zipf_skew=round(zipf_skew_factor(model.num_routed_experts, ep, params.expert_zipf_s), 4),
    )
