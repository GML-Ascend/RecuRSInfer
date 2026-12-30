"""Multi-constraint startup parallel plan solver and recommender (L1-DIST).

Synthesizes candidate ``(tp, dp, ep, les_slots)`` layouts for any Ascend multi-die
topology, checks physical/engine/memory/SLO constraints, emits machine-verifiable
feasibility proofs, and ranks feasible plans under configurable objectives.
"""

from dataclasses import asdict, dataclass

from ...records import check
from .comm_model import (
    ASCEND_910C_QWEN4_CALIBRATED,
    CommParams,
    StepCost,
    predict_plan_performance,
)
from .dp_router import recommend_dp_router_config
from .hardware import (
    ASCEND_910C_A3,
    QWEN4_35B_A3B,
    HardwareSpec,
    MemoryBudget,
    ModelSpec,
    estimate_memory_budget,
)
from .plan import ExtendedParallelPlan, extended_candidates, make_extended_plan
from .topology import Topology, ascend_a3_topology, recommend_tp_placement


@dataclass(frozen=True)
class PlannerConstraints:
    """Hard and soft startup constraints evaluated for each candidate plan."""

    memory_fraction: float = 0.78
    min_kv_blocks: int = 32
    max_num_batched_tokens: int = 8192
    max_num_seqs: int = 16
    avg_prompt_tokens: int = 900
    avg_output_tokens: int = 64
    max_tpot_ms: float = 700.0
    max_ttft_ms: float = 6000.0
    enable_eplb: bool = False
    dp_shared_memory: bool = False
    include_les: bool = True
    require_aclgraph_safe: bool = True
    kv_blocks_override: int | None = None
    les_aclgraph: bool = True
    les_sparse_pipeline: bool = False
    les_lookahead: int = 0
    les_compile_mode: int = 0
    require_les_aclgraph_in_bounds: bool = False

    def describe(self) -> dict:
        return asdict(self)


def _default_comm_params(
    model: ModelSpec,
    hardware: HardwareSpec,
    comm_params: CommParams | None,
) -> CommParams:
    if comm_params is not None:
        return comm_params
    if model.name == "Qwen4-35B-A3B" and hardware.name == "ascend-910c-a3":
        return ASCEND_910C_QWEN4_CALIBRATED
    return CommParams()


@dataclass(frozen=True)
class FeasibilityProof:
    """Structured feasibility certificate for one candidate startup parallel plan."""

    plan: ExtendedParallelPlan
    feasible: bool
    checks: dict[str, bool]
    violations: tuple[str, ...]
    memory: MemoryBudget
    cost: StepCost
    placement: dict

    def describe(self) -> dict:
        return dict(
            plan=self.plan.describe(),
            feasible=self.feasible,
            checks=dict(self.checks),
            violations=list(self.violations),
            memory=self.memory.describe(),
            cost=self.cost.describe(),
            placement=dict(self.placement),
        )


def check_plan_feasibility(
    spec: str,
    topology: Topology,
    model: ModelSpec = QWEN4_35B_A3B,
    hardware: HardwareSpec = ASCEND_910C_A3,
    constraints: PlannerConstraints = PlannerConstraints(),
    comm_params: CommParams | None = None,
) -> FeasibilityProof:
    """Evaluate every physical, memory, topology, and SLO constraint for ``spec``."""
    eff_params = _default_comm_params(model, hardware, comm_params)
    raw = make_extended_plan(spec, topology.device_ids())
    groups = recommend_tp_placement(topology, raw.tp, raw.dp)
    placed = ExtendedParallelPlan(
        spec=raw.spec, tp=raw.tp, dp=raw.dp, ep=raw.ep, les_slots=raw.les_slots, devices=groups
    )
    placement = topology.placement_metrics(groups)

    memory = estimate_memory_budget(
        model,
        hardware,
        tp=placed.tp,
        dp=placed.dp,
        ep=placed.ep,
        memory_fraction=constraints.memory_fraction,
        max_num_batched_tokens=constraints.max_num_batched_tokens,
        max_num_seqs=constraints.max_num_seqs,
        les_slots=placed.les_slots,
        les_aclgraph=constraints.les_aclgraph,
        dp_shared_memory=constraints.dp_shared_memory,
        kv_blocks_override=constraints.kv_blocks_override,
    )

    cost = predict_plan_performance(
        model,
        hardware,
        topology,
        groups,
        plan_spec=placed.spec,
        tp=placed.tp,
        dp=placed.dp,
        ep=placed.ep,
        batch_seqs=constraints.max_num_seqs,
        avg_prompt_tokens=constraints.avg_prompt_tokens,
        avg_output_tokens=constraints.avg_output_tokens,
        chunk_budget=constraints.max_num_batched_tokens,
        les_slots=placed.les_slots,
        aclgraph_full_decode=constraints.require_aclgraph_safe,
        les_aclgraph=constraints.les_aclgraph,
        les_sparse_pipeline=constraints.les_sparse_pipeline,
        les_lookahead=constraints.les_lookahead,
        les_compile_mode=constraints.les_compile_mode,
        params=eff_params,
    )

    seqs_per_dp = max(1.0, constraints.max_num_seqs / max(1, placed.dp))
    les_max_bs = model.les_aclgraph_max_batch(placed.les_slots) if placed.les_slots > 0 else 0
    les_ag_ok = True
    if placed.les_slots > 0 and constraints.les_aclgraph:
        les_ag_ok = bool(
            not constraints.les_sparse_pipeline
            and int(constraints.les_lookahead) == 0
            and int(constraints.les_compile_mode) == 0
        )
        if constraints.require_les_aclgraph_in_bounds:
            les_ag_ok = les_ag_ok and (seqs_per_dp <= les_max_bs)

    checks = {
        "head_divisibility": (
            model.num_attention_heads % placed.tp == 0
            and (model.num_kv_heads % placed.tp == 0 or placed.tp % model.num_kv_heads == 0)
        ),
        "expert_divisibility": (
            placed.ep == 0 or model.num_routed_experts % placed.ep == 0
        ),
        "eplb_dp_compatible": not (constraints.enable_eplb and placed.dp > 1),
        "les_supported": (placed.les_slots == 0 or model.supports_les),
        "les_aclgraph_constraints": les_ag_ok,
        "hbm_fits": memory.fits_hbm,
        "kv_blocks_floor": memory.estimated_kv_blocks >= constraints.min_kv_blocks,
        "ple_shm_safe": memory.ple_shm_safe,
        "ple_host_ram_safe": memory.ple_host_ram_safe,
        "aclgraph_budget_safe": (
            not constraints.require_aclgraph_safe
            or constraints.max_num_batched_tokens >= hardware.aclgraph_min_budget
        ),
        "tpot_slo": cost.predicted_tpot_ms <= constraints.max_tpot_ms,
        "ttft_slo": cost.predicted_ttft_ms <= constraints.max_ttft_ms,
    }

    violations = [k for k, ok in checks.items() if not ok]
    return FeasibilityProof(
        plan=placed,
        feasible=len(violations) == 0,
        checks=checks,
        violations=tuple(violations),
        memory=memory,
        cost=cost,
        placement=placement,
    )


def enumerate_feasible_plans(
    topology: Topology | None = None,
    model: ModelSpec = QWEN4_35B_A3B,
    hardware: HardwareSpec = ASCEND_910C_A3,
    constraints: PlannerConstraints = PlannerConstraints(),
    comm_params: CommParams | None = None,
    specs: tuple[str, ...] | None = None,
) -> list[FeasibilityProof]:
    """Evaluate all candidate plans for ``topology`` and return every proof (feasible + infeasible)."""
    topo = topology or ascend_a3_topology(num_dies=2, devices="0,1")
    cand_specs = list(specs) if specs is not None else extended_candidates(
        len(topo.dies), include_les=constraints.include_les
    )
    check(len(cand_specs) > 0, f"No candidate plans for {len(topo.dies)} dies")
    return [
        check_plan_feasibility(
            spec, topo, model=model, hardware=hardware,
            constraints=constraints, comm_params=comm_params,
        )
        for spec in cand_specs
    ]


OBJECTIVES = ("throughput", "tpot", "balanced", "kv_headroom")


def _objective_score(proof: FeasibilityProof, objective: str, all_feasible: list[FeasibilityProof]) -> float:
    """Compute scalar ranking score (higher is better) among feasible candidates."""
    if objective == "throughput":
        return proof.cost.predicted_tok_s
    if objective == "tpot":
        return -proof.cost.predicted_tpot_ms
    if objective == "kv_headroom":
        return float(proof.memory.estimated_kv_blocks)
    # "balanced": normalized 0.55*throughput + 0.25*low_tpot + 0.20*kv_headroom
    toks = [p.cost.predicted_tok_s for p in all_feasible]
    tpots = [p.cost.predicted_tpot_ms for p in all_feasible]
    kvs = [float(p.memory.estimated_kv_blocks) for p in all_feasible]

    def norm_hi(val, arr):
        lo, hi = min(arr), max(arr)
        return 1.0 if hi == lo else (val - lo) / (hi - lo)

    def norm_lo(val, arr):
        lo, hi = min(arr), max(arr)
        return 1.0 if hi == lo else (hi - val) / (hi - lo)

    return (
        0.55 * norm_hi(proof.cost.predicted_tok_s, toks)
        + 0.25 * norm_lo(proof.cost.predicted_tpot_ms, tpots)
        + 0.20 * norm_hi(float(proof.memory.estimated_kv_blocks), kvs)
    )


def recommend_plan(
    topology: Topology | None = None,
    model: ModelSpec = QWEN4_35B_A3B,
    hardware: HardwareSpec = ASCEND_910C_A3,
    constraints: PlannerConstraints = PlannerConstraints(),
    comm_params: CommParams | None = None,
    objective: str = "throughput",
    specs: tuple[str, ...] | None = None,
) -> dict:
    """Solve startup constraints and recommend the optimal feasible parallel plan."""
    check(objective in OBJECTIVES, f"Unknown objective {objective}; choose from {OBJECTIVES}")
    topo = topology or ascend_a3_topology(num_dies=2, devices="0,1")
    proofs = enumerate_feasible_plans(
        topo, model=model, hardware=hardware, constraints=constraints,
        comm_params=comm_params, specs=specs,
    )
    feasible = [p for p in proofs if p.feasible]
    infeasible = [p for p in proofs if not p.feasible]
    ranked = sorted(
        feasible,
        key=lambda p: (
            _objective_score(p, objective, feasible),
            p.cost.predicted_tok_s,
            -p.cost.predicted_tpot_ms,
        ),
        reverse=True,
    )
    best = ranked[0] if ranked else None
    return dict(
        topology=topo.name,
        model=model.name,
        hardware=hardware.name,
        objective=objective,
        recommended=best.plan.spec if best else None,
        feasible_count=len(feasible),
        total_evaluated=len(proofs),
        ranked=[
            dict(
                spec=p.plan.spec,
                score=round(_objective_score(p, objective, feasible), 4),
                predicted_tok_s=p.cost.predicted_tok_s,
                predicted_tpot_ms=p.cost.predicted_tpot_ms,
                predicted_ttft_ms=p.cost.predicted_ttft_ms,
                estimated_kv_blocks=p.memory.estimated_kv_blocks,
                weight_gb=p.memory.weight_gb,
                bottleneck=p.cost.bottleneck,
                les_aclgraph_regime=p.cost.les_aclgraph_regime,
                les_graph_cap=p.cost.les_graph_cap,
                dp_routing=recommend_dp_router_config(
                    p.plan.spec,
                    les_slots=p.plan.les_slots,
                    top_k_experts=model.top_k_experts,
                    dp_size=p.plan.dp,
                ),
                intra_card_ratio=p.placement["intra_card_ratio"],
                proof=p.describe(),
            )
            for p in ranked
        ],
        rejected=[
            dict(
                spec=p.plan.spec,
                violations=list(p.violations),
                advisories=list(p.memory.advisories),
            )
            for p in infeasible
        ],
    )


def sensitivity_matrix(
    topology: Topology | None = None,
    model: ModelSpec = QWEN4_35B_A3B,
    hardware: HardwareSpec = ASCEND_910C_A3,
    batch_sizes: tuple[int, ...] = (8, 16, 32),
    chunk_budgets: tuple[int, ...] = (4096, 8192),
    objective: str = "throughput",
    include_les: bool = False,
    max_ttft_ms: float | None = None,
) -> list[dict]:
    """Sweep ``(batch_size, chunk_budget)`` operating points and record the winning plan."""
    topo = topology or ascend_a3_topology(num_dies=2, devices="0,1")
    rows = []
    for bs in batch_sizes:
        eff_ttft_slo = float(max_ttft_ms) if max_ttft_ms is not None else max(6000.0, bs * 140.0)
        for cb in chunk_budgets:
            c = PlannerConstraints(
                max_num_seqs=bs,
                max_num_batched_tokens=cb,
                max_ttft_ms=eff_ttft_slo,
                include_les=include_les,
            )
            rec = recommend_plan(topo, model=model, hardware=hardware, constraints=c, objective=objective)
            top = rec["ranked"][0] if rec["ranked"] else None
            rows.append(
                dict(
                    batch_seqs=bs,
                    chunk_budget=cb,
                    recommended=rec["recommended"],
                    predicted_tok_s=top["predicted_tok_s"] if top else None,
                    predicted_tpot_ms=top["predicted_tpot_ms"] if top else None,
                    feasible_count=rec["feasible_count"],
                )
            )
    return rows


def format_recommendation_markdown(rec: dict) -> str:
    """Render a startup plan recommendation report as Markdown."""
    lines = [
        f"# L1-DIST 启动期并行规划推荐 ({rec['model']} @ {rec['topology']})",
        "",
        f"目标: `{rec['objective']}` | 可行方案: {rec['feasible_count']}/{rec['total_evaluated']} | "
        f"推荐方案: **`{rec['recommended']}`**",
        "",
        "| 方案 | 预测 tok/s | 预测 TPOT ms | 预测 TTFT ms | 估算 KV 块 | 单 Die 权重 GB | 瓶颈 | LES ACLGraph | 评分 |",
        "|---|---:|---:|---:|---:|---:|---|---|---:|",
    ]
    for r in rec["ranked"]:
        lines.append(
            f"| {r['spec']} | {r['predicted_tok_s']:.2f} | {r['predicted_tpot_ms']:.1f} | "
            f"{r['predicted_ttft_ms']:.1f} | {r['estimated_kv_blocks']} | "
            f"{r['weight_gb']:.2f} | {r['bottleneck']} | {r.get('les_aclgraph_regime', 'not_applicable')} | {r['score']:.4f} |"
        )
    if rec["rejected"]:
        lines += ["", "## 淘汰方案及约束违背"]
        for rej in rec["rejected"]:
            lines.append(f"- `{rej['spec']}`: {', '.join(rej['violations'])}")
    return "\n".join(lines) + "\n"

