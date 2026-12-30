"""Multi-constraint startup parallel plan solver and recommender (L1-DIST).

Synthesizes candidate ``(tp, dp, ep, les_slots)`` layouts for any Ascend multi-die
topology, checks physical/engine/memory/SLO constraints, emits machine-verifiable
feasibility proofs, and ranks feasible plans under configurable objectives.
"""

from dataclasses import asdict, dataclass

from ...records import check
from .comm_model import CommParams, StepCost, predict_plan_performance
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

    def describe(self) -> dict:
        return asdict(self)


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
    comm_params: CommParams = CommParams(),
) -> FeasibilityProof:
    """Evaluate every physical, memory, topology, and SLO constraint for ``spec``."""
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
        params=comm_params,
    )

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
    comm_params: CommParams = CommParams(),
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
