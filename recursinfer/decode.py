"""Read the sealed calibration shared by all graph runs."""

import json

from .replay import digest


def load_policy(root, mode):
    model = json.loads((root / "decode.json").read_text())
    key = model.pop("digest")
    if (
        key != digest(model)
        or model["mode"] != mode
        or mode != "decode_graph"
        or not model["residuals"]
        or model["latency"]["pure_ms"] <= 0
    ):
        raise ValueError("Incorrect policy or execution mode")
    return dict(model, digest=key)
