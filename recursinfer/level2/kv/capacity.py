"""Read live block availability and project occupancy at release boundaries."""

from ...level1.kv.layout import blocks, inspect_group_specs


def capacity(manager, total, live):
    managers = manager.coordinator.single_type_managers
    sizes = [m.block_size for m in managers]
    specs = inspect_group_specs(managers)
    physical = manager.block_pool.get_num_free_blocks()
    usable = physical + sum(blocks(specs, row[1]) for row in live)
    guard = sum(type(m).__name__ == "AscendMambaManager" for m in managers)
    return dict(sizes=sizes, cap=min(usable, total - 1), guard=guard)


def peak_blocks(active, sizes):
    """Check all release boundaries, including the final occupied step.
    Within a fixed active set the occupied block count only grows.
    `sizes` accepts either tuple[int, ...] or tuple[GroupSpec, ...].
    """
    return max(
        (
            sum(blocks(sizes, n + t - 1) for n, end in active if end >= t)
            for t in {e for _, e in active}
        ),
        default=0,
    )
