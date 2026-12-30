"""Hardware and model architecture profiles for startup parallel planning (L1-DIST).

Pure-stdlib descriptors for Ascend 910C / Atlas A3 dies and hybrid MoE/Mamba
LLMs (``Qwen4-35B-A3B`` and ``GLM-5.3-Flash``), providing weight sharding,
6-group hybrid KV-cache accounting, and Qwen4 PLE ``/dev/shm`` diagnostics.
"""

from dataclasses import asdict, dataclass

from ...records import check


@dataclass(frozen=True)
class KVGroupSpec:
    """One physical KV-cache memory group in a hybrid attention/SSM architecture."""

    name: str
    kind: str  # "attention" | "mamba" | "ring"
    block_tokens: int
    bytes_per_block_tp1: int
    fixed_per_seq_blocks: int = 0


@dataclass(frozen=True)
class HardwareSpec:
    """Per-die compute, HBM, and host memory specification for an Ascend die."""

    name: str
    soc_arch: str
    hbm_gb: float
    hbm_bw_gbps: float
    bf16_tflops: float
    host_ram_gb: float = 128.0
    shm_gb: float = 16.0
    hccs_intra_gbps: float = 392.0
    hccs_mesh_gbps: float = 196.0
    aclgraph_min_budget: int = 4096

    def usable_hbm_gb(self, memory_fraction: float = 0.78) -> float:
        check(0.1 <= memory_fraction <= 0.98, "memory_fraction out of [0.1, 0.98]")
        return self.hbm_gb * memory_fraction

    def describe(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ModelSpec:
    """Architecture profile used for startup sharding, KV, and roofline modeling."""

    name: str
    architecture: str
    hidden_size: int
    num_layers: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    num_moe_layers: int
    num_routed_experts: int
    top_k_experts: int
    moe_intermediate_size: int
    dense_params_b: float
    expert_params_b: float
    dtype_bytes: int = 2
    ple_host_table_gb: float = 0.0
    kv_block_size: int = 1152
    kv_groups: tuple[KVGroupSpec, ...] = ()
    supports_les: bool = False
    les_default_slots: int = 128
    les_weight_offload_gb_tp1: float = 0.0
    les_aclgraph_capture_gb: float = 0.0

    @property
    def total_params_b(self) -> float:
        return self.dense_params_b + self.expert_params_b

    def les_aclgraph_max_batch(self, les_slots: int | None = None) -> int:
        """Maximum decode batch size capturable by Breakable FULL_DECODE_ONLY ACLGraph.

        On vllm-ascend#4 single-die LES, graph capture requires
        ``num_tokens * top_k <= num_device_experts`` (i.e. ``bs <= les_slots // top_k``).
        """
        slots = self.les_default_slots if les_slots is None else int(les_slots)
        if not self.supports_les or slots <= 0 or self.top_k_experts <= 0:
            return 0
        return slots // self.top_k_experts

    def les_aclgraph_capture_sizes(self, les_slots: int | None = None) -> tuple[int, ...]:
        """Canonical FULL_DECODE_ONLY capture sizes satisfying ``bs * top_k <= les_slots``."""
        max_bs = self.les_aclgraph_max_batch(les_slots)
        if max_bs <= 0:
            return ()
        canonical = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)
        sizes = tuple(bs for bs in canonical if bs <= max_bs)
        return sizes if sizes else (max_bs,)

    def kv_bytes_per_block(self, tp: int = 1) -> int:
        """Total bytes consumed across all KV groups per logical block on one rank."""
        check(type(tp) is int and tp >= 1, "tp must be >= 1")
        total = 0
        for g in self.kv_groups:
            # Attention KV heads shard across TP up to num_kv_heads; SSM/ring scale by tp.
            divisor = min(tp, max(1, self.num_kv_heads)) if g.kind == "attention" else tp
            total += max(1, g.bytes_per_block_tp1 // divisor)
        return total

    def describe(self) -> dict:
        return asdict(self)


ASCEND_910C_A3 = HardwareSpec(
    name="ascend-910c-a3",
    soc_arch="ascend910_9391",
    hbm_gb=64.0,
    hbm_bw_gbps=1600.0,
    bf16_tflops=376.0,
    host_ram_gb=128.0,
    shm_gb=16.0,
    hccs_intra_gbps=392.0,
    hccs_mesh_gbps=196.0,
    aclgraph_min_budget=4096,
)

ASCEND_910B = HardwareSpec(
    name="ascend-910b4",
    soc_arch="ascend910b4",
    hbm_gb=64.0,
    hbm_bw_gbps=1200.0,
    bf16_tflops=280.0,
    host_ram_gb=128.0,
    shm_gb=16.0,
    hccs_intra_gbps=200.0,
    hccs_mesh_gbps=120.0,
    aclgraph_min_budget=4096,
)

HARDWARE_PROFILES: dict[str, HardwareSpec] = {
    ASCEND_910C_A3.name: ASCEND_910C_A3,
    "910c": ASCEND_910C_A3,
    "a3": ASCEND_910C_A3,
    ASCEND_910B.name: ASCEND_910B,
    "910b": ASCEND_910B,
}

# Qwen4-35B-A3B hybrid layout: 1x Ring + 1x Full-Attention (1152) + 4x Mamba SSM (12288),
# 256 routed experts (top-8), plus ~19 GiB host PLE Engram embedding table.
QWEN4_35B_A3B = ModelSpec(
    name="Qwen4-35B-A3B",
    architecture="Qwen4ExpForConditionalGeneration",
    hidden_size=4096,
    num_layers=40,
    num_attention_heads=32,
    num_kv_heads=4,
    head_dim=128,
    num_moe_layers=40,
    num_routed_experts=256,
    top_k_experts=8,
    moe_intermediate_size=1536,
    dense_params_b=3.2,
    expert_params_b=31.8,
    dtype_bytes=2,
    ple_host_table_gb=19.0,
    kv_block_size=1152,
    kv_groups=(
        KVGroupSpec("ring", "ring", 1152, 8 * 1024 * 1024, fixed_per_seq_blocks=1),
        KVGroupSpec("attn", "attention", 1152, 72 * 1024 * 1024, fixed_per_seq_blocks=0),
        KVGroupSpec("mamba-0", "mamba", 12288, 12 * 1024 * 1024, fixed_per_seq_blocks=1),
        KVGroupSpec("mamba-1", "mamba", 12288, 12 * 1024 * 1024, fixed_per_seq_blocks=1),
        KVGroupSpec("mamba-2", "mamba", 12288, 12 * 1024 * 1024, fixed_per_seq_blocks=1),
        KVGroupSpec("mamba-3", "mamba", 12288, 12 * 1024 * 1024, fixed_per_seq_blocks=1),
    ),
    supports_les=True,
    les_default_slots=128,
    les_weight_offload_gb_tp1=29.5,
    les_aclgraph_capture_gb=0.22,
)

# GLM-5.3-Flash MoE profile (second target model on roadmap).
GLM_5_3_FLASH = ModelSpec(
    name="GLM-5.3-Flash",
    architecture="Glm4MoeForConditionalGeneration",
    hidden_size=4096,
    num_layers=40,
    num_attention_heads=32,
    num_kv_heads=4,
    head_dim=128,
    num_moe_layers=38,
    num_routed_experts=128,
    top_k_experts=6,
    moe_intermediate_size=1536,
    dense_params_b=4.5,
    expert_params_b=26.5,
    dtype_bytes=2,
    ple_host_table_gb=0.0,
    kv_block_size=2176,
    kv_groups=(
        KVGroupSpec("attn", "attention", 2176, 96 * 1024 * 1024, fixed_per_seq_blocks=0),
    ),
    supports_les=False,
    les_default_slots=0,
    les_weight_offload_gb_tp1=0.0,
)

MODEL_PROFILES: dict[str, ModelSpec] = {
    "Qwen4-35B-A3B": QWEN4_35B_A3B,
    "qwen4": QWEN4_35B_A3B,
    "qwen4-35b-a3b": QWEN4_35B_A3B,
    "GLM-5.3-Flash": GLM_5_3_FLASH,
    "glm53": GLM_5_3_FLASH,
    "glm-5.3-flash": GLM_5_3_FLASH,
}


def get_hardware(name: str = "ascend-910c-a3") -> HardwareSpec:
    key = name.strip().lower()
    for k, spec in HARDWARE_PROFILES.items():
        if k.lower() == key:
            return spec
    raise ValueError(f"Unknown hardware profile: {name}")


def get_model(name: str = "Qwen4-35B-A3B") -> ModelSpec:
    key = name.strip().lower()
    for k, spec in MODEL_PROFILES.items():
        if k.lower() == key:
            return spec
    raise ValueError(f"Unknown model profile: {name}")


@dataclass(frozen=True)
class MemoryBudget:
    """Per-die HBM and host /dev/shm memory accounting for a startup parallel plan."""

    weight_gb: float
    activation_gb: float
    runtime_overhead_gb: float
    usable_hbm_gb: float
    kv_pool_gb: float
    kv_bytes_per_block: int
    estimated_kv_blocks: int
    fits_hbm: bool
    hbm_headroom_gb: float
    ple_shm_required_gb: float
    ple_shm_available_gb: float
    ple_shm_safe: bool
    ple_host_ram_required_gb: float
    ple_host_ram_safe: bool
    feasible: bool
    advisories: tuple[str, ...] = ()
    les_aclgraph_gb: float = 0.0
    les_aclgraph_max_bs: int = 0
    les_aclgraph_capture_sizes: tuple[int, ...] = ()

    def describe(self) -> dict:
        return asdict(self)


def request_kv_blocks(model: ModelSpec, seq_len: int) -> dict[str, int]:
    """Compute per-group and total logical blocks required by one sequence of length ``seq_len``."""
    check(type(seq_len) is int and seq_len >= 1, "seq_len must be a positive int")
    breakdown: dict[str, int] = {}
    for g in model.kv_groups:
        if g.fixed_per_seq_blocks > 0:
            blocks = g.fixed_per_seq_blocks
        else:
            blocks = (seq_len + g.block_tokens - 1) // g.block_tokens
        breakdown[g.name] = blocks
    breakdown["total"] = sum(breakdown.values())
    return breakdown


def estimate_memory_budget(
    model: ModelSpec,
    hardware: HardwareSpec,
    *,
    tp: int,
    dp: int,
    ep: int,
    memory_fraction: float = 0.78,
    max_num_batched_tokens: int = 8192,
    max_num_seqs: int = 16,
    les_slots: int = 0,
    les_aclgraph: bool = True,
    dp_shared_memory: bool = False,
    kv_blocks_override: int | None = None,
    host_ram_gb_override: float | None = None,
) -> MemoryBudget:
    """Estimate per-die HBM usage, KV block capacity, and PLE /dev/shm feasibility."""
    check(type(tp) is int and tp >= 1, "tp must be >= 1")
    check(type(dp) is int and dp >= 1, "dp must be >= 1")
    check(type(ep) is int and ep >= 0, "ep must be >= 0")
    check(max_num_batched_tokens >= 128, "max_num_batched_tokens must be >= 128")
    check(max_num_seqs >= 1, "max_num_seqs must be >= 1")
    check(type(les_slots) is int and les_slots >= 0, "les_slots must be >= 0")

    advisories: list[str] = []
    usable = hardware.usable_hbm_gb(memory_fraction)

    # Dense weights shard across TP only; MoE expert weights shard across EP (when enabled) or TP.
    dense_gb = (model.dense_params_b * model.dtype_bytes) / tp
    expert_divisor = ep if ep > 0 else tp
    expert_gb = (model.expert_params_b * model.dtype_bytes) / expert_divisor

    if les_slots > 0:
        if not model.supports_les:
            advisories.append(f"Model {model.name} does not declare LES support")
        else:
            # LES retains active/cached expert slots in HBM and offloads cold experts to host RAM.
            keep_ratio = min(1.0, max(0.15, les_slots / max(1, model.num_routed_experts)))
            offload_saved = min(
                expert_gb * (1.0 - keep_ratio),
                model.les_weight_offload_gb_tp1 / max(1, expert_divisor),
            )
            expert_gb = max(0.5, expert_gb - offload_saved)

    weight_gb = round(dense_gb + expert_gb, 3)

    # Activation & workspace buffers scale with batched tokens, hidden dim, and concurrency.
    act_bytes = (
        max_num_batched_tokens * model.hidden_size * model.dtype_bytes * 14
        + max_num_seqs * model.hidden_size * model.dtype_bytes * 8
    ) / max(1, tp)
    activation_gb = round(max(1.2, act_bytes / (1024**3)), 3)

    # ACLGraph capture + HCCL communicator scratchpad per die.
    # On vllm-ascend#4 single-die LES, 6 FULL_DECODE_ONLY Breakable ACLGraphs
    # bs=[1,2,4,8,12,16] consume only 0.22 GiB HBM (verified on Ascend 910C).
    comm_domains = (1 if tp > 1 else 0) + (1 if dp > 1 else 0) + (1 if ep > 0 else 0)
    if les_slots > 0 and model.supports_les and les_aclgraph:
        les_graph_gb = round(model.les_aclgraph_capture_gb, 3)
        les_max_bs = model.les_aclgraph_max_batch(les_slots)
        les_capture_sizes = model.les_aclgraph_capture_sizes(les_slots)
    else:
        les_graph_gb = 0.0
        les_max_bs = 0
        les_capture_sizes = ()
    runtime_overhead_gb = round(1.8 + 0.45 * comm_domains + les_graph_gb, 3)

    fixed_hbm = weight_gb + activation_gb + runtime_overhead_gb
    kv_pool_gb = round(usable - fixed_hbm, 3)
    kv_bpb = model.kv_bytes_per_block(tp=tp)
    if kv_blocks_override is not None:
        check(type(kv_blocks_override) is int and kv_blocks_override >= 1, "kv_blocks_override >= 1")
        req_kv_gb = (kv_blocks_override * kv_bpb) / (1024**3)
        est_blocks = kv_blocks_override
        fits_hbm = kv_pool_gb >= req_kv_gb
        headroom = round(kv_pool_gb - req_kv_gb, 3)
    else:
        est_blocks = max(0, int((kv_pool_gb * (1024**3)) // max(1, kv_bpb))) if kv_pool_gb > 0 else 0
        fits_hbm = kv_pool_gb > 0.5 and est_blocks >= 8
        headroom = round(kv_pool_gb, 3)

    if not fits_hbm:
        advisories.append(
            f"HBM insufficient on {hardware.name}: weights={weight_gb:.2f}G + act={activation_gb:.2f}G "
            f"+ rt={runtime_overhead_gb:.2f}G vs usable={usable:.2f}G"
        )

    # Qwen4 PLE Engram host table /dev/shm check (aclrtHostRegisterV2 rc=107017 guard).
    ranks_per_node = tp * dp
    if model.ple_host_table_gb > 0 and dp > 1 and dp_shared_memory:
        ple_shm_req = round(model.ple_host_table_gb * dp, 2)
        ple_shm_safe = ple_shm_req <= hardware.shm_gb
        if not ple_shm_safe:
            advisories.append(
                f"PLE dp_shared_memory=True requires {ple_shm_req:.1f} GiB /dev/shm "
                f"(> {hardware.shm_gb:.1f} GiB); set RECURSINFER_DISABLE_DP_SHARED_MEMORY=1"
            )
    else:
        ple_shm_req = 0.0
        ple_shm_safe = True

    # hardware.host_ram_gb is per 2-die Atlas A3 card (128 GiB/card); multi-card
    # clusters scale host RAM linearly with card count unless overridden.
    cards = max(1, (ranks_per_node + 1) // 2)
    avail_host_ram = float(host_ram_gb_override) if host_ram_gb_override is not None else hardware.host_ram_gb * cards
    ple_host_req = round(model.ple_host_table_gb * ranks_per_node, 2)
    ple_host_safe = ple_host_req <= avail_host_ram * 0.85
    if not ple_host_safe:
        advisories.append(
            f"PLE private host buffers require {ple_host_req:.1f} GiB (> 85% of {avail_host_ram:.1f} GiB RAM)"
        )

    feasible = bool(fits_hbm and ple_shm_safe and ple_host_safe)
    return MemoryBudget(
        weight_gb=weight_gb,
        activation_gb=activation_gb,
        runtime_overhead_gb=runtime_overhead_gb,
        usable_hbm_gb=round(usable, 3),
        kv_pool_gb=kv_pool_gb,
        kv_bytes_per_block=kv_bpb,
        estimated_kv_blocks=est_blocks,
        fits_hbm=fits_hbm,
        hbm_headroom_gb=headroom,
        ple_shm_required_gb=ple_shm_req,
        ple_shm_available_gb=hardware.shm_gb,
        ple_shm_safe=ple_shm_safe,
        ple_host_ram_required_gb=ple_host_req,
        ple_host_ram_safe=ple_host_safe,
        feasible=feasible,
        advisories=tuple(advisories),
        les_aclgraph_gb=les_graph_gb,
        les_aclgraph_max_bs=les_max_bs,
        les_aclgraph_capture_sizes=les_capture_sizes,
    )

