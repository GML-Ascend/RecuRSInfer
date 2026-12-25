"""Verify the graph configuration and observed replay separately."""

import json
import re

from ...records import check

MODE = "decode_graph"


def validate_execution(args, obj):
    cfg = json.loads(args[args.index("--compilation-config") + 1])
    check(
        cfg
        == dict(
            mode=0, cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[1, 2, 4, 8, 12, 16]
        )
        and obj["active"]
        and obj["proof"]
        and "--no-async-scheduling" in args
        # vLLM >= 0.35 renamed --no-enable-prefix-caching to --disable-prefix-caching;
        # serve.sh picks whichever the installed CLI accepts.
        and ("--no-enable-prefix-caching" in args or "--disable-prefix-caching" in args),
        "Graph configuration",
    )


def replay_proof(log):
    proof = re.findall(r"Graph capturing finished in [0-9.]+ secs, took [0-9.]+ GiB", log)
    check(proof and "ACL graph replay is active" in log, "Graph replay was not confirmed")
    return proof
