"""Online graph recapture, verification gating, atomic commit, and rollback.

Unlike startup dual-graph pre-capture, this controller starts with native
graphs only and captures candidate graphs online at a drained step boundary
after an operator or stream candidate has been discovered at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import monotonic_ns
from typing import Any, Callable, Iterable

from ...level2.streams.graph_registry import GraphRegistry
from ...records import check


@dataclass(frozen=True)
class OnlineGraphState:
    """Replicated live state across all tensor-parallel ranks."""

    epoch: int = 0
    active_variant: str = "native"
    candidate_id: str | None = None
    last_recapture_ns: int = -1


@dataclass(frozen=True)
class RecaptureRequest:
    """Validated online recapture command broadcast to all ranks."""

    session: str
    epoch: int
    candidate_id: str
    buckets: tuple[int, ...]
    issued_ns: int
    expires_ns: int
    memory_budget_bytes: int
    min_gain_pct: float = 0.0
    max_latency_regression_pct: float = 2.0

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RecaptureRequest":
        check(isinstance(payload, dict), "Malformed recapture request")
        session = payload.get("session")
        candidate_id = payload.get("candidate_id")
        buckets = payload.get("buckets")
        check(isinstance(session, str) and bool(session), "Invalid session")
        check(
            isinstance(candidate_id, str) and bool(candidate_id) and candidate_id != "native",
            "Invalid candidate_id",
        )
        check(
            isinstance(buckets, (list, tuple))
            and bool(buckets)
            and all(type(b) is int and b > 0 for b in buckets),
            "Invalid buckets",
        )
        for key in ("epoch", "issued_ns", "expires_ns", "memory_budget_bytes"):
            check(type(payload.get(key)) is int, f"Invalid {key}")
        min_gain = float(payload.get("min_gain_pct", 0.0))
        max_lat = float(payload.get("max_latency_regression_pct", 2.0))
        check(max_lat >= 0.0, "Invalid latency limit")
        return cls(
            session=session,
            epoch=payload["epoch"],
            candidate_id=candidate_id,
            buckets=tuple(sorted(set(buckets))),
            issued_ns=payload["issued_ns"],
            expires_ns=payload["expires_ns"],
            memory_budget_bytes=payload["memory_budget_bytes"],
            min_gain_pct=min_gain,
            max_latency_regression_pct=max_lat,
        )


@dataclass(frozen=True)
class CaptureOutcome:
    """Per-rank result of online candidate graph capture."""

    ok: bool
    graphs: dict[int, Any]
    extra_bytes: int
    capture_ms: float
    hidden_states_ptr: int
    kv_tables_digest: str
    error: str | None = None


@dataclass(frozen=True)
class VerificationOutcome:
    """Pre-commit correctness and performance gate outcome."""

    output_match: bool
    gain_pct: float
    latency_regression_pct: float
    detail: str = ""


@dataclass(frozen=True)
class RecaptureResult:
    """Auditable outcome of one online recapture attempt."""

    state: OnlineGraphState
    decision: str
    reason: str
    extra_bytes: int = 0
    capture_ms: float = 0.0
    rolled_back: bool = False


def admit_recapture(
    votes: list[dict[str, Any]],
    *,
    world_size: int,
    configured_buckets: Iterable[int],
    cooldown_ns: int,
    now_ns: int,
) -> tuple[OnlineGraphState, RecaptureRequest | None, str]:
    """Validate that all ranks agree on live state and can safely recapture."""
    check(
        len(votes) == world_size and [v["rank"] for v in votes] == list(range(world_size)),
        "Incomplete rank vote",
    )
    first = votes[0]
    for key in ("session", "epoch", "active_variant", "candidate_id", "last_recapture_ns"):
        check(all(v[key] == first[key] for v in votes), f"Inconsistent live {key}")
    current = OnlineGraphState(
        epoch=first["epoch"],
        active_variant=first["active_variant"],
        candidate_id=first["candidate_id"],
        last_recapture_ns=first["last_recapture_ns"],
    )
    raw_cmd = first.get("command")
    if any(v.get("command") != raw_cmd for v in votes):
        return current, None, "command_mismatch"
    if raw_cmd is None:
        return current, None, "hold"
    try:
        req = RecaptureRequest.from_dict(raw_cmd)
    except ValueError:
        return current, None, "malformed"

    if req.session != first["session"]:
        return current, None, "wrong_session"
    if req.epoch != current.epoch + 1:
        return current, None, "stale_epoch"
    if not (req.issued_ns <= now_ns < req.expires_ns):
        return current, None, "expired"
    if current.last_recapture_ns >= 0 and (now_ns - current.last_recapture_ns) < cooldown_ns:
        return current, None, "cooldown"
    allowed = set(configured_buckets)
    if not set(req.buckets).issubset(allowed):
        return current, None, "unsupported_buckets"
    if not all(v.get("drained") is True for v in votes):
        return current, None, "not_drained"
    if not all(v.get("kv_ok") is True and v.get("ready") is True for v in votes):
        return current, None, "not_ready"
    return current, req, "admit"


class OnlineRecaptureController:
    """Manage runtime graph recapture, verification gating, commit, and rollback."""

    def __init__(
        self,
        *,
        rank: int,
        world_size: int,
        session: str,
        buckets: Iterable[int],
        initial_kv_digest: str,
        initial_hidden_ptr: int,
        cooldown_ns: int = 30_000_000_000,
    ) -> None:
        check(0 <= rank < world_size, "Invalid rank")
        check(isinstance(session, str) and bool(session), "Invalid session")
        check(cooldown_ns >= 0, "Invalid cooldown")
        self.rank = rank
        self.world_size = world_size
        self.session = session
        self.buckets = tuple(sorted(set(buckets)))
        self.initial_kv_digest = initial_kv_digest
        self.initial_hidden_ptr = initial_hidden_ptr
        self.cooldown_ns = cooldown_ns
        self.registry = GraphRegistry(self.buckets, variants=("native", "candidate"))
        self.state = OnlineGraphState()
        self.history: list[dict[str, Any]] = []

    def register_native(self, graphs_by_bucket: dict[int, Any]) -> None:
        """Register startup-captured native graphs (no candidate pre-capture)."""
        check(set(graphs_by_bucket) == set(self.buckets), "Missing native buckets")
        for bucket, handle in graphs_by_bucket.items():
            self.registry.register(bucket, "native", handle)

    def active_graph(self, requested: int, *, at_step_boundary: bool = True):
        """Select active handle using the registered GraphRegistry."""
        preferred = "candidate" if self.state.active_variant == "candidate" else "native"
        return self.registry.select(
            requested, preferred=preferred, at_step_boundary=at_step_boundary
        )

    def attempt_recapture(
        self,
        command: dict[str, Any] | None,
        *,
        drained: bool,
        ready: bool,
        current_kv_digest: str,
        gather: Callable[[Any], list[Any]],
        capture_fn: Callable[[RecaptureRequest], CaptureOutcome],
        verify_fn: Callable[[RecaptureRequest, dict[int, Any]], VerificationOutcome],
        commit_fn: Callable[[dict[int, Any]], bool],
        release_fn: Callable[[dict[int, Any]], None],
        now_ns: int | None = None,
    ) -> RecaptureResult:
        """Execute one synchronized online recapture transaction across all ranks."""
        ts = monotonic_ns() if now_ns is None else now_ns
        votes = gather(
            {
                "rank": self.rank,
                "session": self.session,
                "epoch": self.state.epoch,
                "active_variant": self.state.active_variant,
                "candidate_id": self.state.candidate_id,
                "last_recapture_ns": self.state.last_recapture_ns,
                "drained": bool(drained),
                "ready": bool(ready),
                "kv_ok": current_kv_digest == self.initial_kv_digest,
                "command": command,
                "now_ns": ts,
            }
        )
        coord_now = votes[0]["now_ns"]
        current, req, decision = admit_recapture(
            votes,
            world_size=self.world_size,
            configured_buckets=self.buckets,
            cooldown_ns=self.cooldown_ns,
            now_ns=coord_now,
        )
        if decision != "admit" or req is None:
            res = RecaptureResult(current, "reject", decision)
            self._record(res, command)
            return res

        # Phase B: Online capture of candidate graphs on every rank.
        outcome = capture_fn(req)
        cap_votes = gather(
            {
                "rank": self.rank,
                "ok": bool(outcome.ok),
                "buckets": sorted(outcome.graphs.keys()) if outcome.ok else [],
                "extra_bytes": outcome.extra_bytes,
                "capture_ms": outcome.capture_ms,
                "ptr_ok": outcome.hidden_states_ptr == self.initial_hidden_ptr,
                "kv_ok": outcome.kv_tables_digest == self.initial_kv_digest,
                "budget_ok": 0 <= outcome.extra_bytes <= req.memory_budget_bytes,
                "error": outcome.error,
            }
        )
        expected_buckets = sorted(req.buckets)
        capture_ok = all(
            v["ok"]
            and v["buckets"] == expected_buckets
            and v["ptr_ok"]
            and v["kv_ok"]
            and v["budget_ok"]
            for v in cap_votes
        )
        if not capture_ok:
            release_fn(outcome.graphs)
            reason = self._classify_capture_failure(cap_votes, expected_buckets)
            res = RecaptureResult(
                current,
                "rollback",
                reason,
                extra_bytes=max(v["extra_bytes"] for v in cap_votes),
                capture_ms=max(v["capture_ms"] for v in cap_votes),
                rolled_back=True,
            )
            self._record(res, command)
            return res

        # Phase C: Pre-commit verification gate (correctness + performance).
        verdict = verify_fn(req, outcome.graphs)
        verify_votes = gather(
            {
                "rank": self.rank,
                "output_match": bool(verdict.output_match),
                "gain_pct": float(verdict.gain_pct),
                "latency_regression_pct": float(verdict.latency_regression_pct),
            }
        )
        if not all(v["output_match"] for v in verify_votes):
            release_fn(outcome.graphs)
            res = RecaptureResult(
                current,
                "rollback",
                "output_mismatch",
                extra_bytes=outcome.extra_bytes,
                capture_ms=outcome.capture_ms,
                rolled_back=True,
            )
            self._record(res, command)
            return res
        if any(
            v["gain_pct"] < req.min_gain_pct
            or v["latency_regression_pct"] > req.max_latency_regression_pct
            for v in verify_votes
        ):
            release_fn(outcome.graphs)
            res = RecaptureResult(
                current,
                "rollback",
                "performance_gate_failed",
                extra_bytes=outcome.extra_bytes,
                capture_ms=outcome.capture_ms,
                rolled_back=True,
            )
            self._record(res, command)
            return res

        # Phase D: Synchronized atomic commit across all ranks.
        committed = commit_fn(outcome.graphs)
        commit_votes = gather(bool(committed))
        if not all(commit_votes):
            # Roll back immediately to native if any rank failed to commit.
            native_handles = {
                b: self.registry.select(b, preferred="native").graph for b in self.buckets
            }
            commit_fn(native_handles)
            release_fn(outcome.graphs)
            res = RecaptureResult(
                current,
                "rollback",
                "commit_failed",
                extra_bytes=outcome.extra_bytes,
                capture_ms=outcome.capture_ms,
                rolled_back=True,
            )
            self._record(res, command)
            return res

        for bucket, handle in outcome.graphs.items():
            self.registry.register(bucket, "candidate", handle)
        self.state = OnlineGraphState(
            epoch=req.epoch,
            active_variant="candidate",
            candidate_id=req.candidate_id,
            last_recapture_ns=coord_now,
        )
        res = RecaptureResult(
            self.state,
            "commit",
            "committed",
            extra_bytes=outcome.extra_bytes,
            capture_ms=outcome.capture_ms,
            rolled_back=False,
        )
        self._record(res, command)
        return res

    def rollback_to_native(
        self,
        *,
        reason: str,
        gather: Callable[[Any], list[Any]],
        commit_fn: Callable[[dict[int, Any]], bool],
        release_fn: Callable[[dict[int, Any]], None],
    ) -> RecaptureResult:
        """Restore native graphs across all ranks and release candidate handles."""
        check(bool(reason), "Missing rollback reason")
        native_handles = {
            b: self.registry.select(b, preferred="native").graph for b in self.buckets
        }
        candidate_handles = {}
        for b in self.buckets:
            if self.registry.ready(b, "candidate"):
                candidate_handles[b] = self.registry.select(b, preferred="candidate").graph
        ok = commit_fn(native_handles)
        votes = gather(bool(ok))
        check(all(votes), "Failed to restore native graphs across ranks")
        if candidate_handles:
            release_fn(candidate_handles)
        # Rebuild registry with native handles only so stale candidate handles cannot be selected.
        fresh = GraphRegistry(self.buckets, variants=("native", "candidate"))
        for b, h in native_handles.items():
            fresh.register(b, "native", h)
        self.registry = fresh
        self.state = OnlineGraphState(
            epoch=self.state.epoch + 1,
            active_variant="native",
            candidate_id=None,
            last_recapture_ns=self.state.last_recapture_ns,
        )
        res = RecaptureResult(self.state, "rollback", reason, rolled_back=True)
        self._record(res, {"rollback_reason": reason})
        return res

    @staticmethod
    def _classify_capture_failure(cap_votes: list[dict[str, Any]], expected_buckets: list[int]) -> str:
        if any(not v["ok"] for v in cap_votes):
            return "capture_error"
        if any(not v["ptr_ok"] for v in cap_votes):
            return "hidden_ptr_changed"
        if any(not v["kv_ok"] for v in cap_votes):
            return "kv_table_changed"
        if any(not v["budget_ok"] for v in cap_votes):
            return "memory_budget_exceeded"
        if any(v["buckets"] != expected_buckets for v in cap_votes):
            return "incomplete_buckets"
        return "capture_failed"

    def _record(self, result: RecaptureResult, command: dict[str, Any] | None) -> None:
        self.history.append(
            {
                "rank": self.rank,
                "epoch": result.state.epoch,
                "active_variant": result.state.active_variant,
                "candidate_id": result.state.candidate_id,
                "decision": result.decision,
                "reason": result.reason,
                "extra_bytes": result.extra_bytes,
                "capture_ms": result.capture_ms,
                "rolled_back": result.rolled_back,
                "command": command,
            }
        )
