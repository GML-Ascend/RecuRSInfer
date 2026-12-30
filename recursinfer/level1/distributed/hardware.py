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

    @property
    def total_params_b(self) -> float:
        return self.dense_params_b + self.expert_params_b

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
