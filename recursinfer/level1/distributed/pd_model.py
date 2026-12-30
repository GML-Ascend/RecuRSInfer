"""Prefill-Decode (PD) disaggregation analytical model for multi-card Ascend topologies (L1-DIST).

Models startup-time P/D pool partitioning on 4+ die Ascend 910C/A3 clusters:
* KV-cache transfer latency over HCCS mesh or RoCE fabric per prompt
* Prefill vs Decode throughput matching and optimal ``(P_dies, D_dies)`` ratio
* Colocated vs disaggregated TPOT stall elimination and break-even prompt length
"""

from dataclasses import asdict, dataclass

from ...records import check
from .comm_model import ASCEND_910C_QWEN4_CALIBRATED, CommParams, predict_plan_performance
from .hardware import ASCEND_910C_A3, QWEN4_35B_A3B, HardwareSpec, ModelSpec, request_kv_blocks
from .topology import FABRIC_SPECS, ascend_a3_topology, recommend_tp_placement


@dataclass(frozen=True)
class PDPartitionResult:
    """Analytical evaluation of one ``(prefill_dies, decode_dies)`` startup partition."""

    total_dies: int
    prefill_dies: int
    decode_dies: int
    prefill_plan: str
    decode_plan: str
    fabric: str
    kv_transfer_mb: float
    kv_transfer_ms: float
    prefill_rps_cap: float
    decode_rps_cap: float
    system_rps: float
    system_tok_s: float
    ttft_ms: float
    tpot_ms: float
    bottleneck_stage: str  # "prefill" | "decode" | "balanced"

    def describe(self) -> dict:
        return asdict(self)


def kv_transfer_cost(
    model: ModelSpec,
    prompt_tokens: int,
    fabric: str = "hccs_mesh",
    bw_efficiency: float = 0.65,
) -> tuple[float, float]:
    """Return ``(kv_megabytes, transfer_ms)`` for transferring one prompt's hybrid KV state."""
    check(fabric in FABRIC_SPECS, f"Unknown fabric {fabric}; choose from {tuple(FABRIC_SPECS)}")
    bw_gbps, lat_us = FABRIC_SPECS[fabric]
    blocks = request_kv_blocks(model, prompt_tokens)
    total_bytes = 0
    for g in model.kv_groups:
        total_bytes += blocks[g.name] * g.bytes_per_block_tp1
    mb = total_bytes / (1024.0 * 1024.0)
    eff_bytes_per_ms = bw_gbps * bw_efficiency * 1e6
    ms = (total_bytes / eff_bytes_per_ms) + (lat_us / 1000.0)
    return round(mb, 3), round(ms, 3)


def evaluate_pd_partition(
    total_dies: int,
    prefill_dies: int,
    *,
    model: ModelSpec = QWEN4_35B_A3B,
    hardware: HardwareSpec = ASCEND_910C_A3,
    avg_prompt_tokens: int = 1024,
    avg_output_tokens: int = 64,
    batch_seqs_per_replica: int = 16,
    chunk_budget: int = 8192,
    fabric: str = "hccs_mesh",
    decode_mode: str = "dp2-ep2",
    params: CommParams | None = None,
) -> PDPartitionResult:
    """Evaluate a startup PD partition assigning ``prefill_dies`` to prefill and rest to decode.

    ``decode_mode`` selects the decode pool layout: ``"dp2-ep2"`` (2-die EP), ``"tp1-les"``
    (single-die LES with Breakable FULL_DECODE_ONLY ACLGraph when supported), or ``"auto"``
    (picks the faster decode pool between the two).
    """
    check(type(total_dies) is int and total_dies >= 4 and total_dies % 2 == 0, "total_dies must be even >= 4")
    check(decode_mode in ("dp2-ep2", "tp1-les", "auto"), f"Unknown decode_mode {decode_mode}")
    decode_dies = total_dies - prefill_dies
    check(prefill_dies >= 2 and decode_dies >= 2 and prefill_dies % 2 == 0, "Need >=2 dies per pool (even)")
    eff_params = (
        params
        if params is not None
        else (ASCEND_910C_QWEN4_CALIBRATED if (model.name == "Qwen4-35B-A3B" and hardware.name == "ascend-910c-a3") else CommParams())
    )

    # Prefill pool uses TP=2 per card (low TTFT); Decode pool uses DP-EP or single-die LES ACLGraph.
    p_replicas = prefill_dies // 2
    d_replicas = decode_dies // 2
    topo2 = ascend_a3_topology(num_dies=2, devices="0,1")
    p_cost = predict_plan_performance(
        model, hardware, topo2, recommend_tp_placement(topo2, 2, 1),
        plan_spec="tp2", tp=2, dp=1, ep=0,
        batch_seqs=batch_seqs_per_replica,
        avg_prompt_tokens=avg_prompt_tokens,
        avg_output_tokens=avg_output_tokens,
        chunk_budget=chunk_budget,
        params=eff_params,
    )
    d_cost_ep = predict_plan_performance(
        model, hardware, topo2, recommend_tp_placement(topo2, 1, 2),
        plan_spec="dp2-ep2", tp=1, dp=2, ep=2,
        batch_seqs=batch_seqs_per_replica,
        avg_prompt_tokens=avg_prompt_tokens,
        avg_output_tokens=avg_output_tokens,
        chunk_budget=chunk_budget,
        params=eff_params,
    )
    use_les = (decode_mode == "tp1-les" and model.supports_les)
    if decode_mode == "auto" and model.supports_les:
        d_cost_les = predict_plan_performance(
            model, hardware, topo2, recommend_tp_placement(topo2, 1, 2),
            plan_spec="dp2-tp1-les", tp=1, dp=2, ep=0,
            batch_seqs=batch_seqs_per_replica,
            avg_prompt_tokens=avg_prompt_tokens,
            avg_output_tokens=avg_output_tokens,
            chunk_budget=chunk_budget,
            les_slots=model.les_default_slots,
            les_aclgraph=True,
            params=eff_params,
        )
        if d_cost_les.predicted_tpot_ms < d_cost_ep.predicted_tpot_ms:
            use_les = True
            d_cost = d_cost_les
        else:
            d_cost = d_cost_ep
    elif use_les:
        d_cost = predict_plan_performance(
            model, hardware, topo2, recommend_tp_placement(topo2, 1, 2),
            plan_spec="dp2-tp1-les", tp=1, dp=2, ep=0,
            batch_seqs=batch_seqs_per_replica,
            avg_prompt_tokens=avg_prompt_tokens,
            avg_output_tokens=avg_output_tokens,
            chunk_budget=chunk_budget,
            les_slots=model.les_default_slots,
            les_aclgraph=True,
            params=eff_params,
        )
    else:
        d_cost = d_cost_ep
    decode_plan_label = f"{decode_dies}x(tp1-les)" if use_les else f"{d_replicas}x(dp2-ep2)"

    kv_mb, kv_ms = kv_transfer_cost(model, avg_prompt_tokens, fabric=fabric)
    # Prefill pool processes pure prefill waves without decode interference.
    p_rps_per_unit = (batch_seqs_per_replica / max(1e-3, (p_cost.predicted_ttft_ms / 1000.0)))
    prefill_rps_cap = p_replicas * p_rps_per_unit
    # Decode pool executes pure decode steps with zero prefill stalls (~15% cleaner TPOT).
    clean_tpot_ms = d_cost.predicted_tpot_ms * 0.85
    decode_rps_per_unit = (batch_seqs_per_replica / max(1e-3, (avg_output_tokens * clean_tpot_ms / 1000.0)))
    decode_rps_cap = d_replicas * decode_rps_per_unit

    sys_rps = min(prefill_rps_cap, decode_rps_cap)
    sys_tok_s = sys_rps * avg_output_tokens
    ratio = prefill_rps_cap / max(1e-9, decode_rps_cap)
    if ratio < 0.90:
        stage = "prefill"
    elif ratio > 1.10:
        stage = "decode"
    else:
        stage = "balanced"

    return PDPartitionResult(
        total_dies=total_dies,
        prefill_dies=prefill_dies,
        decode_dies=decode_dies,
        prefill_plan=f"{p_replicas}x(tp2)",
        decode_plan=decode_plan_label,
        fabric=fabric,
        kv_transfer_mb=kv_mb,
        kv_transfer_ms=kv_ms,
        prefill_rps_cap=round(prefill_rps_cap, 3),
        decode_rps_cap=round(decode_rps_cap, 3),
        system_rps=round(sys_rps, 3),
        system_tok_s=round(sys_tok_s, 3),
        ttft_ms=round(p_cost.predicted_ttft_ms + kv_ms, 3),
        tpot_ms=round(clean_tpot_ms, 3),
        bottleneck_stage=stage,
    )


def optimize_pd_ratio(
    total_dies: int = 8,
    *,
    model: ModelSpec = QWEN4_35B_A3B,
    hardware: HardwareSpec = ASCEND_910C_A3,
    avg_prompt_tokens: int = 1024,
    avg_output_tokens: int = 64,
    fabric: str = "hccs_mesh",
    decode_mode: str = "dp2-ep2",
    params: CommParams | None = None,
) -> dict:
    """Search all valid even ``(P, D)`` partitions on ``total_dies`` and pick peak throughput."""
    check(type(total_dies) is int and total_dies >= 4 and total_dies % 2 == 0, "total_dies must be even >= 4")
    candidates = [
        evaluate_pd_partition(
            total_dies, p_dies,
            model=model, hardware=hardware,
            avg_prompt_tokens=avg_prompt_tokens,
            avg_output_tokens=avg_output_tokens,
            fabric=fabric, decode_mode=decode_mode, params=params,
        )
        for p_dies in range(2, total_dies, 2)
    ]
    best = max(candidates, key=lambda c: (c.system_tok_s, -c.tpot_ms))
    return dict(
        total_dies=total_dies,
        model=model.name,
        fabric=fabric,
        optimal_split=(best.prefill_dies, best.decode_dies),
        optimal=best.describe(),
        partitions=[c.describe() for c in candidates],
    )
