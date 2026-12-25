"""Opt-in profiling decisions from completed, unprofiled replay waves."""

from math import isfinite
from time import monotonic

from .records import check
from .replay import Policy, digest

CAPTURE_REASONS = ("new_load", "throughput", "ttft", "tpot")


def _metrics(row):
    values = tuple(row[key] for key in ("tok_s", "ttft", "tpot"))
    check(
        all(type(x) in (float, int) and isfinite(x) and x > 0 for x in values),
        "Invalid service metrics",
    )
    check(
        type(row["correct"]) is int
        and type(row["total"]) is int
        and row["correct"] == row["total"] > 0,
        "Invalid wave quality",
    )
    return values


class CapturePolicy:
    """One serialized observer per deployment. The caller supplies comparable load buckets."""

    def __init__(self, *, threshold=0.05, consecutive=3, cooldown=300, clock=monotonic):
        check(
            0 < threshold < 1 and type(consecutive) is int and consecutive > 0,
            "Invalid regression policy",
        )
        check(isfinite(cooldown) and cooldown >= 0, "Invalid cooldown")
        self.threshold = threshold
        self.consecutive = consecutive
        self.cooldown = cooldown
        self.clock = clock
        self.ready_at = -float("inf")
        self.baselines = {}
        self.streaks = {}

    def register(self, bucket, baseline):
        """Explicit calibration, also used after a change has been reviewed."""
        self.baselines[bucket] = _metrics(baseline)
        self.streaks.pop(bucket, None)

    def observe(self, bucket, wave, request_capture):
        """On success request_capture(reason, wave) should enqueue a single isolated replay."""
        now = self.clock()
        tok_s, ttft, tpot = _metrics(wave)
        if now < self.ready_at:
            return "cooldown"
        if bucket not in self.baselines:
            reason = "new_load"
        else:
            rate, first, per_token = self.baselines[bucket]
            changes = {
                "throughput": 1 - tok_s / rate,
                "ttft": ttft / first - 1,
                "tpot": tpot / per_token - 1,
            }
            streaks = self.streaks.setdefault(bucket, {})
            for key, delta in changes.items():
                streaks[key] = streaks.get(key, 0) + 1 if delta > self.threshold + 1e-12 else 0
            reason = next((k for k, n in streaks.items() if n >= self.consecutive), None)
            if not reason:
                return "watch" if any(streaks.values()) else "stable"

        # Limit even failed requests. Do not record a failed first capture as known.
        self.ready_at = now + self.cooldown
        self.streaks.clear()
        request_capture(reason, wave)
        if reason == "new_load":
            self.register(bucket, wave)
        return reason


def replay_inputs(reason, wave):
    """Validate a trusted local wave before starting an isolated capture service."""
    check(reason in CAPTURE_REASONS, "Invalid sampling reason")
    _metrics(wave)
    trace = wave["trace"]
    check(
        isinstance(trace, list)
        and len(trace) == wave["total"]
        and digest(trace) == wave["trace_hash"],
        "Trace mismatch",
    )
    expected = wave.get("output_hash")
    check(isinstance(expected, str) and expected.strip(), "Missing output hash")
    if "rows" in wave:
        rows = wave["rows"]
        check(
            len(rows) == len(trace) and digest([r["ids"] for r in rows]) == expected,
            "Output hash mismatch",
        )
    return {
        "trace": trace,
        "policy": Policy(**wave["policy"]),
        "reason": reason,
        "expected_hash": expected,
    }
