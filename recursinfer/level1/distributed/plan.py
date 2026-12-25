"""Startup-time parallel plan: degrees, device allocation and communication domains (L1-DIST).

The plan is fixed when the service starts.  ``tp2`` is the historical layout
(``topology.TP == 2`` on ``ASCEND_RT_VISIBLE_DEVICES=0,1``) and stays the
default everywhere.  ``RSI_PLAN=auto`` selects :func:`choose`, the layout that
``bench.py`` measured fastest on this hardware (see README §7).
"""

from dataclasses import asdict, dataclass

from ...records import check
from .topology import TP

# spec -> (tensor parallel, data parallel, expert parallel)
CANDIDATES = {
    "tp2": (2, 1, 0),
    "tp2-ep": (2, 1, 2),
    "dp2-ep2": (1, 2, 2),
}

# device count -> best measured plan (910C card = 2 davinci devices, bench sweep).
# TP=1 removes every per-layer all-reduce from attention; the two engines then
# only exchange MoE expert output through one all-to-all per MoE layer.
RECOMMENDED = {2: "dp2-ep2"}


@dataclass(frozen=True)
class ParallelPlan:
    spec: str
    tp: int
    dp: int
    ep: int
    devices: tuple

    def env(self):
        return {"TP": str(self.tp), "DP": str(self.dp), "EP": str(self.ep)}

    def args(self):
        args = ["--tensor-parallel-size", str(self.tp)]
        if self.dp > 1:
            args += ["--data-parallel-size", str(self.dp)]
        if self.ep:
            args += ["--enable-expert-parallel"]
        return args

    def describe(self):
        return asdict(self) | dict(domains=self.domains())

    def domains(self):
        """Communication domains implied by the degrees and device groups."""
        flat = [d for group in self.devices for d in group]
        rank = {d: i for i, d in enumerate(flat)}
        result = []
        if self.tp > 1:
            result.append(
                dict(name="tp", ranks=sorted(rank[d] for d in flat), size=self.tp, backend="hccl")
            )
        if self.dp > 1:
            result.append(dict(name="dp", ranks=list(range(len(flat))), size=self.dp, backend="hccl"))
        if self.ep:
            result.append(dict(name="ep", ranks=list(range(len(flat))), size=self.ep, backend="hccl"))
        return result


def _ids(devices):
    if isinstance(devices, str):
        ids = [part.strip() for part in devices.split(",")]
    else:
        ids = [str(part) for part in devices]
    check(len(ids) > 0 and all(c.isdecimal() for c in ids), "Supply decimal device IDs")
    check(len(set(map(int, ids))) == len(ids), "Supply distinct devices")
    return ids


def plan(spec="tp2", devices="0,1"):
    ids = _ids(devices)
    if spec == "auto":
        spec = choose(len(ids))
    check(spec in CANDIDATES, f"Unknown plan {spec}; choose from {', '.join(CANDIDATES)} or auto")
    tp, dp, ep = CANDIDATES[spec]
    check(len(ids) == tp * dp, f"Plan {spec} needs {tp * dp} devices")
    groups = tuple(tuple(ids[i : i + tp]) for i in range(0, len(ids), tp))
    return ParallelPlan(spec=spec, tp=tp, dp=dp, ep=ep, devices=groups)


def candidates(device_count=2):
    return [name for name, (tp, dp, _) in CANDIDATES.items() if tp * dp == device_count]


def choose(device_count=2):
    """Best measured plan for a device count (``RSI_PLAN=auto``)."""
    check(device_count in RECOMMENDED, f"No measured plan for {device_count} devices")
    return RECOMMENDED[device_count]


def validate(plan_obj):
    check(isinstance(plan_obj, ParallelPlan), "Expected a ParallelPlan")
    check(CANDIDATES.get(plan_obj.spec) == (plan_obj.tp, plan_obj.dp, plan_obj.ep), "Unknown plan")
    flat = [d for group in plan_obj.devices for d in group]
    check(len(flat) == plan_obj.tp * plan_obj.dp, "Device count does not match degrees")
    check(all(len(group) == plan_obj.tp for group in plan_obj.devices), "Device group sizes")
    check(len(set(flat)) == len(flat) and all(d.isdecimal() for d in flat), "Supply distinct devices")
    check(plan_obj.ep in (0, plan_obj.tp * plan_obj.dp), "Expert parallel degree")
    return plan_obj


def from_env(environ):
    """Resolve the plan from service environment.  ``tp2`` when nothing is set.

    ``RSI_PLAN=auto`` resolves to the measured best plan for the device count.
    """
    devices = environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1")
    spec = environ.get("RSI_PLAN")
    if spec:
        check(spec == "auto" or spec in CANDIDATES, f"Unknown RSI_PLAN {spec}")
        return plan(spec, devices)
    tp = environ.get("TP")
    dp = environ.get("DP", "1")
    ep = environ.get("EP", "0")
    if tp is None:
        check(TP == 2, "Unset TP only supported for the paired topology")
        return plan("tp2", devices)
    try:
        degrees = (int(tp), int(dp), int(ep))
    except ValueError:
        raise ValueError("TP / DP / EP must be integers")
    for name, candidate in CANDIDATES.items():
        if candidate == degrees:
            return plan(name, devices)
    raise ValueError(f"Unsupported parallel degrees TP={tp} DP={dp} EP={ep}")


def from_argv(args):
    """Name of the plan encoded in a vLLM command line (raises when unsupported)."""
    args = list(args)

    def value(flag, default="1"):
        return args[args.index(flag) + 1] if flag in args else default

    degrees = (int(value("--tensor-parallel-size")), int(value("--data-parallel-size")), 0)
    if "--enable-expert-parallel" in args:
        degrees = degrees[:2] + (degrees[0] * degrees[1],)
    for name, candidate in CANDIDATES.items():
        if candidate == degrees:
            return name
    raise ValueError(f"Unsupported parallel degrees {degrees}")


def write(path, plan_obj):
    import json

    validate(plan_obj)
    path.write_text(json.dumps(plan_obj.describe(), indent=2) + "\n")
    return path