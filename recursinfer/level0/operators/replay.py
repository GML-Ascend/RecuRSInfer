"""Replay trusted local adapters on a snapshot of one operator invocation."""

from dataclasses import dataclass
from statistics import median
from time import perf_counter_ns

import numpy as np

from ...records import check
from ...replay import digest
from ..bridge.queue import validate


def _task_id(task):
    check(
        task["schema"] == 1
        and task["task_id"] == digest({k: v for k, v in task.items() if k != "task_id"}),
        "Invalid operator task",
    )
    return task["task_id"]


def _dtype(t):
    name = str(t.dtype).removeprefix("torch.").upper()
    return {"FLOAT32": "FLOAT", "BFLOAT16": "BF16", "FLOAT64": "DOUBLE"}.get(name, name)


def _layout(t):
    if isinstance(t, np.ndarray):
        # A fractional element stride cannot match a dense snapshot.
        if not t.itemsize or any(n % t.itemsize for n in t.strides):
            return None
        return tuple(n // t.itemsize for n in t.strides)
    return tuple(t.stride())


def _copy(t):
    if t is None:
        return None
    return t.copy(order="K") if isinstance(t, np.ndarray) else t.detach().clone()


def _signature(inputs):
    return tuple(
        None
        if t is None
        else (tuple(t.shape), _dtype(t), _layout(t), str(getattr(t, "device", "cpu")))
        for t in inputs
    )


def _shapes(tensors):
    return ";".join("" if t is None else ",".join(map(str, t.shape)) for t in tensors)


def _outputs(value):
    return tuple(value) if isinstance(value, (list, tuple)) else (value,)


@dataclass(frozen=True)
class Route:
    """Dispatch key for a fixed task, including the adapter's non-tensor attributes."""

    signature: tuple
    context: str

    def matches(self, inputs, context):
        return self.context == context and self.signature == _signature(inputs)


@dataclass(frozen=True, eq=False)
class Case:
    """One isolated call with copied inputs and independently recorded outputs."""

    task_id: str
    route: Route
    inputs: tuple
    expected: tuple

    @classmethod
    def capture(cls, task, inputs, expected, *, context):
        """Preserve empty argument positions. Context includes attributes and device formats."""
        task_id = _task_id(task)
        spec = task["operator"]
        inputs, outputs = tuple(inputs), _outputs(expected)
        check(isinstance(context, str) and context.strip(), "Missing adapter context")
        check(_shapes(inputs) == spec["input_shapes"], "Wrong input shapes")
        types = spec["input_types"].split(";")
        check(
            len(types) == len(inputs)
            and all(
                t is None or _dtype(t) == dtype.removeprefix("DT_")
                for t, dtype in zip(inputs, types)
            ),
            "Wrong input types",
        )
        check(_shapes(outputs) == spec["output_shapes"], "Wrong output shapes")
        check(
            any(t is not None for t in inputs) and any(t is not None for t in outputs), "Empty case"
        )
        route = Route(_signature(inputs), context)
        copied = tuple(map(_copy, inputs))
        check(route.matches(copied, context), "Snapshot changed input layout")
        return cls(task_id, route, copied, tuple(map(_copy, outputs)))

    @property
    def route_id(self):
        return digest([self.task_id, self.route.context, self.route.signature])


def _array(t):
    if not isinstance(t, np.ndarray):
        t = t.detach().cpu()
        if _dtype(t) == "BF16":
            t = t.float()
        t = t.numpy()
    check(t.dtype.kind in "biuf" and np.isfinite(t).all(), "Unsupported or nonfinite output")
    return t


def _compare(expected, actual):
    values = _outputs(actual)
    check(len(values) == len(expected), "Wrong output count")
    errors = []
    for a, b in zip(expected, values):
        if a is None or b is None:
            check(a is b, "Wrong optional output")
            continue
        check(a.shape == b.shape and _dtype(a) == _dtype(b), "Wrong output shape or dtype")
        left, right = _array(a), _array(b)
        if not np.array_equal(left, right):
            error = np.abs(left.astype(np.float64) - right.astype(np.float64)).max()
            errors.append(float(error))
    check(not errors, f"Output mismatch, max_abs={max(errors, default=0)}")


def verify(
    task,
    case,
    reference,
    candidate,
    *,
    version,
    artifact_sha256,
    workspace_bytes,
    synchronize,
    workspace_source="caller",
    repeats=5,
):
    """Measure both local callables with fresh inputs, excluding clone and output comparison."""
    check(case.task_id == _task_id(task), "Task mismatch")
    check(not task.get("local_only"), "Local audit cannot issue a receipt")
    check(
        isinstance(workspace_source, str) and workspace_source.strip(), "Missing workspace source"
    )
    check(_signature(case.inputs) == case.route.signature, "Snapshot layout changed")
    check(type(repeats) is int and repeats >= 3, "Need at least three pairs")
    check(
        type(workspace_bytes) is int
        and 0 <= workspace_bytes <= task["constraints"]["max_workspace_bytes"],
        "Workspace cap exceeded",
    )
    times = [[], []]
    for i in range(repeats + 1):
        for j in (0, 1) if i % 2 == 0 else (1, 0):
            inputs = tuple(map(_copy, case.inputs))
            fn = (reference, candidate)[j]
            synchronize()
            start = perf_counter_ns()
            result = fn(*inputs)
            synchronize()
            elapsed = (perf_counter_ns() - start) / 1000
            _compare(case.expected, result)
            if i:
                times[j].append(elapsed)
    receipt = {
        "schema": 1,
        "task_id": case.task_id,
        "route_id": case.route_id,
        "device": task["device"],
        "runtime": task["runtime"],
        "execution": task["constraints"]["execution"],
        "version": version,
        "artifact_sha256": artifact_sha256,
        "workspace_bytes": workspace_bytes,
        "workspace_source": workspace_source,
        "precision_pass": True,
        "max_abs": 0,
        "before_us": median(times[0]),
        "after_us": median(times[1]),
    }
    for key in ("op", "input_shapes", "input_types"):
        receipt[key] = task["operator"][key]
    validate(task, receipt)
    return receipt
