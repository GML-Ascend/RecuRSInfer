"""Static block sizes and capacity override, independent of request state."""

from functools import lru_cache

from ...records import check


def block_override(count):
    if count is None:
        return ""
    check(type(count) is int and count > 0, "KV override")
    return str(count)


def validate_override(args, blocks):
    override = "--num-gpu-blocks-override"
    check(
        args.count(override) == int(blocks is not None)
        and (
            blocks is None
            or (
                type(blocks) is int and blocks > 0 and args[args.index(override) + 1] == str(blocks)
            )
        ),
        "KV override",
    )


@lru_cache(maxsize=8192)
def blocks(sizes, n):
    # None marks a one-block ring, including for very long inputs.
    return sum(int(n > 0) if b is None else (n + b - 1) // b for b in sizes)
