"""Compose the launch environment for a paired graph trial."""

import os

from .level1.distributed.topology import TP
from .level1.graph.execution import MODE
from .level1.kv.layout import block_override
from .level1.runtime.process import service as service


def graph_env(root, model, devices, port, native, *, blocks, memory_fraction=None):
    """Keep native and instrumented launches identical except for scheduler selection."""
    env = dict(
        os.environ,
        MODEL=str(model.resolve()),
        ASCEND_RT_VISIBLE_DEVICES=devices,
        RSI_EXEC=MODE,
        RSI_LEARN_TRACE="1",
        MAX_LEN="12288",
        TP=str(TP),
        NATIVE="1" if native else "0",
        PROFILE="0",
        PORT=str(port),
        RSI_RUN=str(root.resolve()),
        KV_BLOCKS=block_override(blocks),
    )
    if memory_fraction is not None:
        env["MEM_FRACTION"] = str(memory_fraction)
    return env
