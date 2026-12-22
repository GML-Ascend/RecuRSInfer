"""Static block sizes, hybrid group specs, and capacity override, independent of request state."""

from dataclasses import dataclass
from functools import lru_cache

from ...records import check

_FIXED_RING_MANAGERS = frozenset({"CircularBufferManager", "RawTailManager"})
_SUPPORTED_KV_DTYPES = frozenset({"auto", "bfloat16", "float16", "int8", "fp8"})


@dataclass(frozen=True)
class GroupSpec:
    """Static block accounting spec for one hybrid KV cache group."""

    block_size: int
    kind: str = "attention"
    fixed_blocks: int | None = None
    prefix_cacheable: bool = True

    def __post_init__(self):
        check(type(self.block_size) is int and self.block_size > 0, "block_size")
        if self.fixed_blocks is not None:
            check(type(self.fixed_blocks) is int and self.fixed_blocks >= 0, "fixed_blocks")

    def blocks_for(self, num_tokens):
        if num_tokens <= 0:
            return 0
        if self.fixed_blocks is not None:
            return self.fixed_blocks
        return (num_tokens + self.block_size - 1) // self.block_size


def block_override(count):
    if count is None:
        return ""
    check(type(count) is int and count > 0, "KV override")
    return str(count)


def validate_override(args, blocks):
    override = "--num-gpu-blocks-override"
    has_flag = args.count(override) == 1
    if blocks is None:
        check(args.count(override) == 0, "KV override")
        return
    check(type(blocks) is int and blocks > 0 and has_flag, "KV override")
    idx = args.index(override)
    check(idx + 1 < len(args) and args[idx + 1] == str(blocks), "KV override")


def validate_kv_dtype(dtype):
    check(isinstance(dtype, str) and dtype in _SUPPORTED_KV_DTYPES, "KV dtype")
    return dtype


def inspect_group_specs(managers):
    """Build GroupSpec tuple from live vLLM single_type_managers.

    CircularBufferManager (Qwen4 gid=0, block_size=8) and RawTailManager
    (GLM-5.3-Flash gid=1, block_size=4) hold a bounded ring/tail rather than
    growing linearly with sequence length; accounting them as fixed_blocks=1
    avoids 280x-540x overestimation in admission peak_blocks checks.
    """
    specs = []
    for mgr in managers:
        name = type(mgr).__name__
        bsize = int(mgr.block_size)
        if name in _FIXED_RING_MANAGERS:
            specs.append(
                GroupSpec(
                    block_size=bsize,
                    kind=name,
                    fixed_blocks=int(getattr(mgr, "num_fixed_blocks", 1)),
                    prefix_cacheable=False,
                )
            )
        elif "Mamba" in name:
            specs.append(GroupSpec(block_size=bsize, kind="mamba", prefix_cacheable=True))
        else:
            specs.append(GroupSpec(block_size=bsize, kind="attention", prefix_cacheable=True))
    return tuple(specs)


@lru_cache(maxsize=8192)
def blocks(sizes, n):
    """Count total KV blocks for `n` tokens across integer block sizes or GroupSpec entries."""
    if n <= 0:
        return 0
    total = 0
    for item in sizes:
        if isinstance(item, GroupSpec):
            total += item.blocks_for(n)
        else:
            total += (n + item - 1) // item
    return total


def shared_prefix_savings(specs, prefix_tokens, num_sharers):
    """Physical blocks saved when `num_sharers` active requests share `prefix_tokens`."""
    if num_sharers <= 1 or prefix_tokens <= 0:
        return 0
    per_copy = sum(
        prefix_tokens // spec.block_size
        for spec in specs
        if spec.prefix_cacheable and spec.fixed_blocks is None
    )
    return per_copy * (num_sharers - 1)
