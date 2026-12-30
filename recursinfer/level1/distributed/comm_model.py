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
    # vllm-ascend#4 single-die LES Breakable FULL_DECODE_ONLY ACLGraph vs eager penalties
    # (910C silicon: 2.5K Agent 44.25->92.28 [2.09x], Sub-1K 61.56->122.11 [1.98x], c=48 139.05->154.31 [1.11x]).
    les_eager_penalty: float = 2.28
    les_overflow_penalty: float = 2.00
    # Breakable ACLGraph in-graph hot-expert locality & zero-HCCL-sync decode speedup factor.
    les_aclgraph_decode_factor: float = 0.78
    # ACLGraph FULL_DECODE_ONLY eager mixed-batch overhead multiplier when chunk < min_budget.
    aclgraph_eager_penalty: float = 0.28
    # Empirical throughput scaling constant (calibrated from Qwen4-35B-A3B silicon).
    throughput_scale: float = 1.0

    def describe(self) -> dict:
        return asdict(self)


# Real Ascend 910C silicon calibration anchors for vllm-ascend#4 single-die TP=1 LES
# (slots=128) with FULL_DECODE_ONLY Breakable ACLGraph (sparse_pipeline=False, lookahead=0,
# mode=0, num_tokens*top_k <= 128 => bs=[1,2,4,8,12,16], 0.22 GiB HBM, 191/192 correct, 0 preempt).
LES_ACLGRAPH_SILICON_ANCHORS: dict[str, dict] = {
    "agent_2_5k": dict(
        label="2.5K Agent (in-graph bs<=16)",
        avg_prompt_tokens=2500,
        avg_output_tokens=128,
        batch_seqs_per_die=8,
        les_slots=128,
        eager_tok_s_1die=44.25,
        aclgraph_tok_s_1die=92.28,
        aclgraph_tok_s_2die_eq=184.56,
        measured_speedup=round(92.28 / 44.25, 4),
        expected_regime="full_decode_aclgraph",
    ),
    "sub_1k": dict(
        label="Sub-1K (in-graph bs<=16, beats non-LES TP=2 242.56)",
        avg_prompt_tokens=800,
        avg_output_tokens=128,
        batch_seqs_per_die=12,
        les_slots=128,
        eager_tok_s_1die=61.56,
        aclgraph_tok_s_1die=122.11,
        aclgraph_tok_s_2die_eq=244.22,
        non_les_tp2_2die_tok_s=242.56,
        measured_speedup=round(122.11 / 61.56, 4),
        expected_regime="full_decode_aclgraph",
    ),
    "high_c48": dict(
        label="c=48 high concurrency (overflow bs=48 > slots/top_k=16)",
        avg_prompt_tokens=800,
        avg_output_tokens=128,
        batch_seqs_per_die=48,
        les_slots=128,
        eager_tok_s_1die=139.05,
        aclgraph_tok_s_1die=154.31,
        aclgraph_tok_s_2die_eq=308.62,
        measured_speedup=round(154.31 / 139.05, 4),
        expected_regime="capture_overflow",
    ),
}

# Externally synced 910C silicon anchors (vllm-ascend#4 + Sticky PrefixDPIndex KVRSILoop,
# Qwen4-35B-A3B, NPU 3 Dies 6,7, DP=2 x TP=1 LES slots=128, budget=8192) capturing the
# superlinear synergy between Sticky prefix affinity and FULL_DECODE_ONLY Breakable ACLGraph.
DP_LES_SYNERGY_SILICON_ANCHORS: dict[str, dict] = {
    "agent_9session_c32": dict(
        label="Shuffled 9-Session Agent (216 req, c=32 = 16/Die == graph_cap)",
        provenance="external_vllm_ascend_pr4_kvrsiloop_910c",
        dp_size=2,
        les_slots=128,
        graph_cap=16,
        batch_seqs=32,
        avg_prompt_tokens=2048,
        avg_output_tokens=128,
        round_robin=dict(
            tok_s=103.50, ttft_p95_ms=4317.0, tpot_p50_ms=240.0, hit_rate=0.8759,
        ),
        sticky_slack_1_0=dict(
            tok_s=345.25, speedup_vs_rr=3.34, goodput_rps=10.74, goodput_gain=3.98,
            ttft_p95_ms=1392.0, tpot_p50_ms=48.1, hit_rate=0.9555,
            rank_counts=[112, 104], preemptions=0, score_s=3.6459,
        ),
        sticky_slack_2_5=dict(
            tok_s=304.63, rank_counts=[119, 97],
            note="skew occasionally exceeds bs=16 graph_cap, triggering eager overflow",
        ),
    ),
    "big_batch_15tenant_c96": dict(
        label="Shuffled 15-Tenant Big-Batch (180 req, c=96 = 48/Die > graph_cap)",
        provenance="external_vllm_ascend_pr4_kvrsiloop_910c",
        dp_size=2,
        les_slots=128,
        graph_cap=16,
        batch_seqs=96,
        avg_prompt_tokens=1536,
        avg_output_tokens=128,
        round_robin=dict(tok_s=196.99),
        sticky_slack_1_0=dict(
            tok_s=223.43, speedup_vs_rr=1.134, goodput_gain_pct=36.1,
            ttft_p95_delta_pct=-22.8, score_s=1.2424,
        ),
    ),
}


# Ascend 910C/A3 + Qwen4-35B-A3B empirical preset fitted against RecuRSInfer
# wave-barrier bench sweeps (bench-v2 @ 8192 and sweep-q4-05 @ 4096):
# achieves Spearman=1.000 and 3.13% / 5.09% MAPE across tp2, dp2-ep2, and tp2-ep.
ASCEND_910C_QWEN4_CALIBRATED = CommParams(
    hccl_bw_efficiency=0.50,
    hbm_bw_efficiency=0.62,
    compute_efficiency=0.36,
    collective_launch_us=36.0,
    expert_zipf_s=0.72,
    tp_ep_interference=2.35,
    les_host_bw_gbps=36.0,
    les_base_miss_rate=0.045,
    les_eager_penalty=2.28,
    les_overflow_penalty=2.00,
    les_aclgraph_decode_factor=0.78,
    aclgraph_eager_penalty=0.28,
    throughput_scale=0.189133,
)

# Ascend 910C/A3 + Qwen4-35B-A3B steady-state continuous-batching preset fitted to
# externally synced vllm-ascend#4 910C anchors (128-tok outputs: 2.5K Agent, Sub-1K
# LES vs non-LES TP=2 242.56, and c=48 overflow), matching both absolute 1-die tok/s
# (~9% MAPE) and Breakable ACLGraph speedup ratios (~4% MAPE).
ASCEND_910C_QWEN4_STEADY_STATE = CommParams(
    hccl_bw_efficiency=0.50,
    hbm_bw_efficiency=0.62,
    compute_efficiency=0.36,
    collective_launch_us=36.0,
    expert_zipf_s=0.72,
    tp_ep_interference=2.35,
    les_host_bw_gbps=36.0,
    les_base_miss_rate=0.045,
    les_eager_penalty=2.30,
    les_overflow_penalty=2.035,
    les_aclgraph_decode_factor=0.72,
    aclgraph_eager_penalty=0.28,
    throughput_scale=0.37,
)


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


@dataclass(frozen=True)
class StepCost:
    """Roofline performance prediction for a startup parallel plan on a workload point."""

    plan_spec: str
    tp: int
    dp: int
    ep: int
    les_slots: int
    chunk_budget: int
    prefill_step_ms: float
    decode_step_ms: float
    comm_decode_ms: float
    comm_prefill_ms: float
    aclgraph_eager_fraction: float
    predicted_tok_s: float
    predicted_tpot_ms: float
    predicted_ttft_ms: float
    bottleneck: str  # "memory_bw" | "compute" | "communication"
    les_aclgraph_regime: str = "not_applicable"  # "not_applicable" | "full_decode_aclgraph" | "capture_overflow" | "eager_fallback"
    les_graph_cap: int = 0

    def describe(self) -> dict:
        return asdict(self)


def _active_params_per_rank_bytes(
    model: ModelSpec,
    tp: int,
    ep: int,
    active_tokens: float,
    les_slots: int = 0,
) -> float:
    """Bytes of weights streamed per forward step on one rank for ``active_tokens`` tokens."""
    # Dense weights are read every step, sharded by TP.
    dense_bytes = (model.dense_params_b * 1e9 * model.dtype_bytes) / max(1, tp)
    # Distinct activated experts per layer follow occupancy: E*(1 - (1 - k/E)^tokens).
    e_total = max(1, model.num_routed_experts)
    k = min(e_total, max(1, model.top_k_experts))
    hit_frac = 1.0 - math.pow(1.0 - k / e_total, max(1.0, active_tokens))
    # Under single-die LES, only resident cached slots stream from HBM; misses are charged via les_offload_ms.
    if les_slots > 0 and model.supports_les:
        resident_frac = min(1.0, les_slots / float(e_total))
        hit_frac = min(hit_frac, resident_frac)
    expert_divisor = ep if ep > 0 else tp
    expert_bytes = (model.expert_params_b * 1e9 * model.dtype_bytes * hit_frac) / max(1, expert_divisor)
    return dense_bytes + expert_bytes


def predict_plan_performance(
    model: ModelSpec,
    hardware: HardwareSpec,
    topology: Topology,
    device_groups: tuple[tuple[str, ...], ...],
    *,
    plan_spec: str,
    tp: int,
    dp: int,
    ep: int,
    batch_seqs: int = 16,
    avg_prompt_tokens: int = 900,
    avg_output_tokens: int = 64,
    chunk_budget: int = 4096,
    les_slots: int = 0,
    aclgraph_full_decode: bool = True,
    les_aclgraph: bool = True,
    les_sparse_pipeline: bool = False,
    les_lookahead: int = 0,
    les_compile_mode: int = 0,
    prefix_hit_rate: float | None = None,
    skew_overflow_fraction: float = 0.0,
    params: CommParams = CommParams(),
) -> StepCost:
    """Predict prefill/decode step time, throughput (tok/s), TTFT, and TPOT via Roofline + HCCL.

    When ``prefix_hit_rate`` is supplied (in ``[0, 1]``), models both effective prefill token
    reduction and mixed-batch ``FULL_DECODE_ONLY`` ACLGraph breaking caused by uncached prefix
    misses colliding with in-flight decode steps.  ``skew_overflow_fraction`` (in ``[0, 1]``)
    models the fraction of decode steps where loose DP load slack pushes a die above
    ``graph_cap = les_slots // top_k`` (e.g. ``slack=2.5`` overflowing ``bs=16`` on 910C LES).
    """
    check(batch_seqs >= 1 and avg_prompt_tokens >= 1 and avg_output_tokens >= 1, "Invalid workload")
    check(chunk_budget >= 128, "chunk_budget must be >= 128")
    if prefix_hit_rate is not None:
        check(0.0 <= float(prefix_hit_rate) <= 1.0, "prefix_hit_rate must be in [0, 1]")
    check(0.0 <= float(skew_overflow_fraction) <= 1.0, "skew_overflow_fraction must be in [0, 1]")

    seqs_per_dp = max(1.0, batch_seqs / max(1, dp))
    eff_hbm_bytes_per_ms = hardware.hbm_bw_gbps * params.hbm_bw_efficiency * 1e6
    eff_flops_per_ms = hardware.bf16_tflops * params.compute_efficiency * 1e9  # FLOPs/ms

    # --- Decode step (1 token per active sequence per DP rank) ---
    dec_weight_bytes = _active_params_per_rank_bytes(model, tp, ep, seqs_per_dp, les_slots=les_slots)
    # KV cache read per decode step across all active sequences.
    kv_per_tok_bytes = (
        2 * model.num_layers * max(1, model.num_kv_heads // min(tp, model.num_kv_heads))
        * model.head_dim * model.dtype_bytes
    )
    dec_kv_bytes = seqs_per_dp * (avg_prompt_tokens + avg_output_tokens * 0.5) * kv_per_tok_bytes
    dec_mem_ms = (dec_weight_bytes + dec_kv_bytes) / eff_hbm_bytes_per_ms
    active_flops_per_tok = 2.0 * (
        model.dense_params_b * 1e9 + model.expert_params_b * 1e9 * (model.top_k_experts / max(1, model.num_routed_experts))
    )
    dec_comp_ms = (seqs_per_dp * active_flops_per_tok / max(1, tp)) / eff_flops_per_ms
    dec_comm = estimate_step_comm(
        model, topology, device_groups,
        tp=tp, dp=dp, ep=ep, tokens_per_dp_rank=seqs_per_dp,
        les_slots=les_slots, params=params,
    )
    # Compute/memory roofline + collective communication (partially overlapped at 15%).
    dec_roof_ms = max(dec_mem_ms, dec_comp_ms)
    dec_comm_ms = dec_comm["total_comm_ms"]

    # ACLGraph FULL_DECODE_ONLY penalty: chunks < aclgraph_min_budget force extra eager mixed steps.
    if aclgraph_full_decode and chunk_budget < hardware.aclgraph_min_budget:
        ratio = hardware.aclgraph_min_budget / float(chunk_budget)
        eager_frac = min(0.85, 0.18 * math.log2(ratio))
        eager_mult = 1.0 + params.aclgraph_eager_penalty * (ratio - 1.0) ** 0.55
    else:
        eager_frac = 0.0
        eager_mult = 1.0

    # vllm-ascend#4 single-die LES Breakable FULL_DECODE_ONLY ACLGraph regime model:
    # Requires sparse_pipeline=False, lookahead=0, mode=0 and seqs_per_dp*top_k <= les_slots.
    les_regime = "not_applicable"
    les_decode_mult = 1.0
    graph_cap = 0
    if les_slots > 0 and model.supports_les:
        graph_cap = model.les_aclgraph_max_batch(les_slots)
        les_constraints_ok = bool(
            les_aclgraph
            and not les_sparse_pipeline
            and int(les_lookahead) == 0
            and int(les_compile_mode) == 0
            and graph_cap >= 1
        )
        if les_constraints_ok and seqs_per_dp <= graph_cap:
            les_regime = "full_decode_aclgraph"
            # Even when nominal seqs_per_dp <= graph_cap, loose DP slack (e.g. slack=2.5)
            # can skew a die past bs=graph_cap on a fraction of steps, incurring overflow cost.
            skew_ov = float(skew_overflow_fraction)
            les_decode_mult = params.les_aclgraph_decode_factor * (
                1.0 + (params.les_overflow_penalty - 1.0) * skew_ov
            )
            if skew_ov > 0.0:
                eager_frac = max(eager_frac, round(0.55 * skew_ov, 4))
        elif les_constraints_ok and seqs_per_dp > graph_cap:
            les_regime = "capture_overflow"
            # Above bs = slots/top_k, graph capture overflows to hybrid eager execution.
            overflow_ratio = min(1.0, (seqs_per_dp - graph_cap) / max(1.0, 2.0 * graph_cap))
            les_decode_mult = params.les_aclgraph_decode_factor * (
                1.0 + (params.les_overflow_penalty - 1.0) * overflow_ratio
            )
            eager_frac = max(eager_frac, round(0.55 * overflow_ratio, 4))
        else:
            les_regime = "eager_fallback"
            les_decode_mult = params.les_aclgraph_decode_factor * params.les_eager_penalty
            eager_frac = max(eager_frac, 0.85)

    # Prefix-miss mixed-batch graph-breaking model (when prefix_hit_rate is provided):
    # Uncached prefix misses inject chunked-prefill steps that mix with in-flight decode
    # batches and break FULL_DECODE_ONLY ACLGraph into eager execution.
    eff_prompt_tokens = float(avg_prompt_tokens)
    miss_graph_mult = 1.0
    if prefix_hit_rate is not None:
        miss_rate = max(0.0, min(1.0, 1.0 - float(prefix_hit_rate)))
        # Keep minimum 16 tokens for the non-cached user suffix / turn tail.
        eff_prompt_tokens = max(16.0, float(avg_prompt_tokens) * miss_rate)
        if aclgraph_full_decode and les_regime == "full_decode_aclgraph":
            # Expected miss arrivals per active decode batch on this die.
            miss_pressure = miss_rate * min(seqs_per_dp, float(graph_cap or seqs_per_dp))
            miss_break_frac = min(0.85, 1.0 - math.exp(-0.95 * miss_pressure))
            eager_frac = max(eager_frac, round(miss_break_frac, 4))
            # Mixed-batch graph breaks amplify decode step latency up to ~3.5x on 910C LES.
            miss_graph_mult = 1.0 + 2.6 * miss_break_frac
        elif aclgraph_full_decode and les_regime == "capture_overflow":
            # Already above graph_cap: prefix misses still add modest mixed-batch stall (~0.25x).
            miss_break_frac = min(0.85, 0.45 + 0.40 * miss_rate)
            eager_frac = max(eager_frac, round(miss_break_frac, 4))
            miss_graph_mult = 1.0 + 0.25 * miss_rate

    # Extra fixed runtime/host scheduling floor per decode step (~8 ms on vLLM-Ascend).
    decode_step_ms = (dec_roof_ms + 0.85 * dec_comm_ms + 8.0) * eager_mult * les_decode_mult * miss_graph_mult

    # --- Prefill step (chunked at min(chunk_budget, total prompt tokens on DP rank)) ---
    prefill_toks_per_step = min(float(chunk_budget), seqs_per_dp * eff_prompt_tokens)
    pf_weight_bytes = _active_params_per_rank_bytes(
        model, tp, ep, prefill_toks_per_step, les_slots=les_slots
    )
    pf_mem_ms = pf_weight_bytes / eff_hbm_bytes_per_ms
    pf_comp_ms = (prefill_toks_per_step * active_flops_per_tok / max(1, tp)) / eff_flops_per_ms
    pf_comm = estimate_step_comm(
        model, topology, device_groups,
        tp=tp, dp=dp, ep=ep, tokens_per_dp_rank=prefill_toks_per_step,
        les_slots=les_slots, params=params,
    )
    pf_comm_ms = pf_comm["total_comm_ms"]
    prefill_step_ms = (max(pf_mem_ms, pf_comp_ms) + 0.85 * pf_comm_ms + 12.0) * (1.0 + 0.25 * eager_frac)

    # Wave-level total time for `batch_seqs` requests (prefill chunks + output decode steps).
    total_prefill_tokens_rank = seqs_per_dp * eff_prompt_tokens
    prefill_steps = max(1.0, math.ceil(total_prefill_tokens_rank / max(1.0, prefill_toks_per_step)))
    wave_ms = prefill_steps * prefill_step_ms + avg_output_tokens * decode_step_ms
    total_output_tokens = batch_seqs * avg_output_tokens
    raw_tok_s = (total_output_tokens / (wave_ms / 1000.0)) if wave_ms > 0 else 0.0
    predicted_tok_s = raw_tok_s * params.throughput_scale

    # Physically consistent latency scaling (equals 1.0 when throughput_scale == 1.0;
    # expands smoothly by 1/sqrt(scale) under empirical silicon scale < 1.0).
    lat_scale = (1.0 / math.sqrt(max(0.05, params.throughput_scale))) if params.throughput_scale < 1.0 else (1.0 / params.throughput_scale)
    predicted_ttft_ms = prefill_steps * prefill_step_ms * lat_scale
    predicted_tpot_ms = decode_step_ms * lat_scale

    if dec_comm_ms > dec_roof_ms:
        bottleneck = "communication"
    elif dec_comp_ms > dec_mem_ms:
        bottleneck = "compute"
    else:
        bottleneck = "memory_bw"

    return StepCost(
        plan_spec=plan_spec,
        tp=tp,
        dp=dp,
        ep=ep,
        les_slots=les_slots,
        chunk_budget=chunk_budget,
        prefill_step_ms=round(prefill_step_ms, 3),
        decode_step_ms=round(decode_step_ms, 3),
        comm_decode_ms=round(dec_comm_ms, 3),
        comm_prefill_ms=round(pf_comm_ms, 3),
        aclgraph_eager_fraction=round(eager_frac, 4),
        predicted_tok_s=round(predicted_tok_s, 3),
        predicted_tpot_ms=round(predicted_tpot_ms, 3),
        predicted_ttft_ms=round(predicted_ttft_ms, 3),
        bottleneck=bottleneck,
        les_aclgraph_regime=les_regime,
        les_graph_cap=graph_cap,
    )


def _rank_order(values: list[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda kv: kv[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    rx, ry = _rank_order(xs), _rank_order(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in rx))
    den_y = math.sqrt(sum((b - my) ** 2 for b in ry))
    if den_x == 0.0 or den_y == 0.0:
        return None
    return round(max(-1.0, min(1.0, num / (den_x * den_y))), 6)


def calibrate_comm_params(
    observations: list[dict],
    model: ModelSpec,
    hardware: HardwareSpec,
    topology: Topology,
    base_params: CommParams = CommParams(),
) -> dict:
    """Calibrate ``throughput_scale`` against measured silicon observations and report residuals.

    Each observation dict requires ``plan``, ``tp``, ``dp``, ``ep``, ``devices`` (tuple of tuples),
    and ``measured_tok_s``; optional ``chunk_budget``, ``les_slots``, ``batch_seqs``,
    ``avg_prompt_tokens``, ``avg_output_tokens``.
    """
    check(len(observations) >= 1, "Need at least one observation to calibrate")
    raw_preds = []
    measured = []
    for obs in observations:
        pred = predict_plan_performance(
            model, hardware, topology, obs["devices"],
            plan_spec=obs["plan"], tp=obs["tp"], dp=obs["dp"], ep=obs["ep"],
            batch_seqs=obs.get("batch_seqs", 16),
            avg_prompt_tokens=obs.get("avg_prompt_tokens", 900),
            avg_output_tokens=obs.get("avg_output_tokens", 64),
            chunk_budget=obs.get("chunk_budget", 4096),
            les_slots=obs.get("les_slots", 0),
            params=CommParams(**(base_params.describe() | {"throughput_scale": 1.0})),
        )
        raw_preds.append(pred.predicted_tok_s)
        measured.append(float(obs["measured_tok_s"]))

    # Closed-form multiplicative least-squares scale in log-space (geometric ratio).
    ratios = [m / p for m, p in zip(measured, raw_preds) if p > 0 and m > 0]
    check(len(ratios) == len(observations), "Positive predicted and measured tok/s required")
    scale = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
    calibrated = CommParams(**(base_params.describe() | {"throughput_scale": round(scale, 6)}))

    rows = []
    abs_pct_errors = []
    cal_preds = []
    for obs, raw_p, meas in zip(observations, raw_preds, measured):
        cal_p = raw_p * scale
        err = (cal_p - meas) / meas
        abs_pct_errors.append(abs(err))
        cal_preds.append(cal_p)
        rows.append(
            dict(
                plan=obs["plan"],
                measured_tok_s=round(meas, 3),
                predicted_tok_s=round(cal_p, 3),
                rel_error=round(err, 4),
            )
        )

    return dict(
        params=calibrated,
        throughput_scale=round(scale, 6),
        mape=round(sum(abs_pct_errors) / len(abs_pct_errors), 4),
        max_abs_rel_error=round(max(abs_pct_errors), 4),
        spearman_rank=_spearman(cal_preds, measured),
        rows=rows,
    )


def calibrate_les_aclgraph(
    model: ModelSpec,
    hardware: HardwareSpec,
    params: CommParams = ASCEND_910C_QWEN4_STEADY_STATE,
) -> dict:
    """Validate single/dual-die LES Breakable FULL_DECODE_ONLY ACLGraph against external vllm-ascend#4 910C anchors.

    Note: ``LES_ACLGRAPH_SILICON_ANCHORS`` are externally synced 910C measurements from
    ``vllm-ascend#4`` (not independently re-measured on the stock 0.35.0rc1 container);
    this routine reports both relative speedup fit and absolute 1-die tok/s fit transparently.
    """
    from .topology import ascend_a3_topology

    topo1 = ascend_a3_topology(num_dies=1, devices="0")
    topo2 = ascend_a3_topology(num_dies=2, devices="0,1")
    rows = []
    speedup_errors = []
    abs_errors = []
    for key, anchor in LES_ACLGRAPH_SILICON_ANCHORS.items():
        bs = anchor["batch_seqs_per_die"]
        slots = anchor["les_slots"]
        eager_pred = predict_plan_performance(
            model, hardware, topo1, (("0",),),
            plan_spec="tp1-les", tp=1, dp=1, ep=0,
            batch_seqs=bs,
            avg_prompt_tokens=anchor["avg_prompt_tokens"],
            avg_output_tokens=anchor["avg_output_tokens"],
            chunk_budget=8192,
            les_slots=slots,
            les_aclgraph=False,
            params=params,
        )
        ag_pred = predict_plan_performance(
            model, hardware, topo1, (("0",),),
            plan_spec="tp1-les", tp=1, dp=1, ep=0,
            batch_seqs=bs,
            avg_prompt_tokens=anchor["avg_prompt_tokens"],
            avg_output_tokens=anchor["avg_output_tokens"],
            chunk_budget=8192,
            les_slots=slots,
            les_aclgraph=True,
            params=params,
        )
        pred_speedup = ag_pred.predicted_tok_s / max(1e-9, eager_pred.predicted_tok_s)
        meas_speedup = float(anchor["measured_speedup"])
        spd_err = (pred_speedup - meas_speedup) / meas_speedup
        abs_err = (ag_pred.predicted_tok_s - float(anchor["aclgraph_tok_s_1die"])) / float(anchor["aclgraph_tok_s_1die"])
        speedup_errors.append(abs(spd_err))
        abs_errors.append(abs(abs_err))
        rows.append(
            dict(
                anchor=key,
                label=anchor["label"],
                batch_seqs_per_die=bs,
                regime=ag_pred.les_aclgraph_regime,
                expected_regime=anchor["expected_regime"],
                regime_match=(ag_pred.les_aclgraph_regime == anchor["expected_regime"]),
                measured_eager_1die=anchor["eager_tok_s_1die"],
                measured_aclgraph_1die=anchor["aclgraph_tok_s_1die"],
                predicted_aclgraph_1die=ag_pred.predicted_tok_s,
                abs_tok_s_rel_error=round(abs_err, 4),
                measured_2die_eq=anchor["aclgraph_tok_s_2die_eq"],
                measured_speedup=round(meas_speedup, 4),
                predicted_speedup=round(pred_speedup, 4),
                speedup_rel_error=round(spd_err, 4),
            )
        )

    # Verify Sub-1K dual-die dp2-tp1-les (ACLGraph) surpasses non-LES tp2 (matching 244.22 > 242.56).
    sub1k = LES_ACLGRAPH_SILICON_ANCHORS["sub_1k"]
    dp2_les_sub1k = predict_plan_performance(
        model, hardware, topo2, (("0",), ("1",)),
        plan_spec="dp2-tp1-les", tp=1, dp=2, ep=0,
        batch_seqs=sub1k["batch_seqs_per_die"] * 2,
        avg_prompt_tokens=sub1k["avg_prompt_tokens"],
        avg_output_tokens=sub1k["avg_output_tokens"],
        chunk_budget=8192,
        les_slots=sub1k["les_slots"],
        les_aclgraph=True,
        params=params,
    )
    tp2_sub1k = predict_plan_performance(
        model, hardware, topo2, (("0", "1"),),
        plan_spec="tp2", tp=2, dp=1, ep=0,
        batch_seqs=sub1k["batch_seqs_per_die"] * 2,
        avg_prompt_tokens=sub1k["avg_prompt_tokens"],
        avg_output_tokens=sub1k["avg_output_tokens"],
        chunk_budget=8192,
        les_slots=0,
        params=params,
    )
    return dict(
        model=model.name,
        hardware=hardware.name,
        anchor_provenance="external_vllm_ascend_pr4_910c",
        max_capture_bs=model.les_aclgraph_max_batch(128),
        capture_sizes=list(model.les_aclgraph_capture_sizes(128)),
        graph_memory_gb=model.les_aclgraph_capture_gb,
        speedup_mape=round(sum(speedup_errors) / len(speedup_errors), 4),
        abs_tok_s_mape=round(sum(abs_errors) / len(abs_errors), 4),
        all_regimes_match=all(r["regime_match"] for r in rows),
        sub1k_dp2_les_beats_tp2=(dp2_les_sub1k.predicted_tok_s > tp2_sub1k.predicted_tok_s),
        sub1k_dp2_les_pred_tok_s=dp2_les_sub1k.predicted_tok_s,
        sub1k_tp2_pred_tok_s=tp2_sub1k.predicted_tok_s,
        rows=rows,
    )


def evaluate_dp_les_synergy(
    model: ModelSpec,
    hardware: HardwareSpec,
    params: CommParams = ASCEND_910C_QWEN4_STEADY_STATE,
) -> dict:
    """Evaluate coupled Sticky prefix affinity + LES Breakable ACLGraph superlinear synergy.

    Reproduces the two key phenomena from external 910C ``vllm-ascend#4`` + Sticky
    ``PrefixDPIndex`` runs:
    1. At ``c=32 = 16/Die == graph_cap``, reducing prefix miss rate (87.59% -> 95.55%)
       while keeping ``slack=1.0`` avoids ``FULL_DECODE_ONLY`` mixed-batch graph breaks
       and graph-cap overflow, yielding strong superlinear throughput/TPOT gain over RR
       and outperforming loose ``slack=2.5`` (which occasionally overflows ``bs=16``).
    2. At ``c=96 = 48/Die > graph_cap``, both dies already operate in ``capture_overflow``,
       so Sticky(``slack=1.0``) still beats RR linearly (~10-20%) via prefix prefill savings.
    """
    from .topology import ascend_a3_topology

    topo2 = ascend_a3_topology(num_dies=2, devices="0,1")
    a32 = DP_LES_SYNERGY_SILICON_ANCHORS["agent_9session_c32"]
    rr32 = predict_plan_performance(
        model, hardware, topo2, (("0",), ("1",)),
        plan_spec="dp2-tp1-les", tp=1, dp=2, ep=0,
        batch_seqs=32, avg_prompt_tokens=a32["avg_prompt_tokens"],
        avg_output_tokens=a32["avg_output_tokens"], chunk_budget=8192,
        les_slots=128, les_aclgraph=True,
        prefix_hit_rate=a32["round_robin"]["hit_rate"],
        skew_overflow_fraction=0.0,
        params=params,
    )
    st10 = predict_plan_performance(
        model, hardware, topo2, (("0",), ("1",)),
        plan_spec="dp2-tp1-les", tp=1, dp=2, ep=0,
        batch_seqs=32, avg_prompt_tokens=a32["avg_prompt_tokens"],
        avg_output_tokens=a32["avg_output_tokens"], chunk_budget=8192,
        les_slots=128, les_aclgraph=True,
        prefix_hit_rate=a32["sticky_slack_1_0"]["hit_rate"],
        skew_overflow_fraction=0.0,
        params=params,
    )
    # Loose slack=2.5 ([119, 97] skew) pushes hotter die past bs=16 graph_cap ~22% of steps.
    st25 = predict_plan_performance(
        model, hardware, topo2, (("0",), ("1",)),
        plan_spec="dp2-tp1-les", tp=1, dp=2, ep=0,
        batch_seqs=32, avg_prompt_tokens=a32["avg_prompt_tokens"],
        avg_output_tokens=a32["avg_output_tokens"], chunk_budget=8192,
        les_slots=128, les_aclgraph=True,
        prefix_hit_rate=a32["sticky_slack_1_0"]["hit_rate"],
        skew_overflow_fraction=0.22,
        params=params,
    )

    a96 = DP_LES_SYNERGY_SILICON_ANCHORS["big_batch_15tenant_c96"]
    rr96 = predict_plan_performance(
        model, hardware, topo2, (("0",), ("1",)),
        plan_spec="dp2-tp1-les", tp=1, dp=2, ep=0,
        batch_seqs=96, avg_prompt_tokens=a96["avg_prompt_tokens"],
        avg_output_tokens=a96["avg_output_tokens"], chunk_budget=8192,
        les_slots=128, les_aclgraph=True,
        prefix_hit_rate=0.60,
        params=params,
    )
    st96 = predict_plan_performance(
        model, hardware, topo2, (("0",), ("1",)),
        plan_spec="dp2-tp1-les", tp=1, dp=2, ep=0,
        batch_seqs=96, avg_prompt_tokens=a96["avg_prompt_tokens"],
        avg_output_tokens=a96["avg_output_tokens"], chunk_budget=8192,
        les_slots=128, les_aclgraph=True,
        prefix_hit_rate=0.88,
        params=params,
    )
    return dict(
        provenance="external_vllm_ascend_pr4_kvrsiloop_910c",
        graph_cap=st10.les_graph_cap,
        c32=dict(
            rr_tok_s=rr32.predicted_tok_s,
            rr_eager_frac=rr32.aclgraph_eager_fraction,
            sticky_slack_1_0_tok_s=st10.predicted_tok_s,
            sticky_slack_1_0_eager_frac=st10.aclgraph_eager_fraction,
            sticky_slack_2_5_tok_s=st25.predicted_tok_s,
            sticky_slack_2_5_eager_frac=st25.aclgraph_eager_fraction,
            speedup_slack1_vs_rr=round(st10.predicted_tok_s / max(1e-9, rr32.predicted_tok_s), 3),
            tpot_ratio_rr_vs_slack1=round(rr32.predicted_tpot_ms / max(1e-9, st10.predicted_tpot_ms), 3),
            slack1_beats_slack25=(st10.predicted_tok_s > st25.predicted_tok_s),
            slack1_beats_rr=(st10.predicted_tok_s > rr32.predicted_tok_s),
        ),
        c96=dict(
            regime=st96.les_aclgraph_regime,
            rr_tok_s=rr96.predicted_tok_s,
            sticky_slack_1_0_tok_s=st96.predicted_tok_s,
            speedup_slack1_vs_rr=round(st96.predicted_tok_s / max(1e-9, rr96.predicted_tok_s), 3),
            sticky_beats_rr=(st96.predicted_tok_s > rr96.predicted_tok_s),
        ),
    )

