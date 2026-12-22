"""Read live block availability and project occupancy at release boundaries."""

from ...level1.kv.layout import blocks


def capacity(manager, total, live):
    managers = manager.coordinator.single_type_managers
    # A ring owns one block throughout a request. Its storage width does
    # not describe how many tokens a page of the growing attention cache holds.
    rings = {"CircularBufferManager", "AscendCircularBufferManager", "RawTailManager"}
    sizes = [None if type(m).__name__ in rings else m.block_size for m in managers]
    physical = manager.block_pool.get_num_free_blocks()
    usable = physical + sum(blocks(tuple(sizes), row[1]) for row in live)
    guard = sum(type(m).__name__ == "AscendMambaManager" for m in managers)
    return dict(sizes=sizes, cap=min(usable, total - 1), guard=guard)


def peak_blocks(active, sizes):
    """Check all release boundaries, including the final occupied step.
    Within a fixed active set the occupied block count only grows.
    `sizes` accepts tuples of None (1-block ring), int, or GroupSpec.
    """
    return max(
        (
            sum(blocks(sizes, n + t - 1) for n, end in active if end >= t)
            for t in {e for _, e in active}
        ),
        default=0,
    )
