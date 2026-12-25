"""A local, per-operator step boundary. No code or import paths come from the queue."""

import json
from hashlib import sha256
from threading import Lock

from ...records import check
from ..bridge.queue import validate


class StepSwitch:
    """Resolve once per step. Previously returned callables remain valid after rollback."""

    def __init__(self, reference):
        check(callable(reference), "Missing reference implementation")
        self._reference = reference
        self._active = None
        self._generation = 0
        self._lock = Lock()

    def _swap(self, generation, entry):
        with self._lock:
            check(generation == self._generation, "Stale generation")
            self._active = entry
            self._generation += 1
            return self._generation

    def activate(self, generation, task, case, candidate, receipt_bytes, verdict, *, loaded_sha256):
        """Bind a trusted callable to its original receipt and formal service verdict."""
        receipt = json.loads(receipt_bytes)
        check(isinstance(receipt, dict), "Invalid operator receipt")
        validate(task, receipt)
        check(case.task_id == task["task_id"] == verdict["task_id"], "Wrong case")
        check(receipt.get("route_id") == case.route_id, "Unverified route")
        check(
            callable(candidate) and receipt["artifact_sha256"] == loaded_sha256,
            "Loaded artifact mismatch",
        )
        check(
            verdict["passed"] is True
            and verdict["dry_run"] is False
            and verdict["receipt_sha256"] == sha256(receipt_bytes).hexdigest(),
            "Not accepted",
        )
        return self._swap(generation, (case.route, candidate))

    def rollback(self, generation):
        return self._swap(generation, None)

    def resolve(self, inputs, *, context):
        """Return the reference when the current call is outside the accepted route."""
        with self._lock:
            entry = self._active
        if entry and entry[0].matches(inputs, context):
            return entry[1]
        return self._reference
