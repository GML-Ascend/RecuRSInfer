import unittest

from recursinfer.level0.operators.online_recapture import (
    CaptureOutcome,
    OnlineRecaptureController,
    VerificationOutcome,
)


def _pair_controllers(buckets=(1, 16, 64), cooldown_ns=10_000):
    ctrls = [
        OnlineRecaptureController(
            rank=r,
            world_size=2,
            session="sess-1",
            buckets=buckets,
            initial_kv_digest="kv-hash-0",
            initial_hidden_ptr=0x1000,
            cooldown_ns=cooldown_ns,
        )
        for r in (0, 1)
    ]
    for c in ctrls:
        c.register_native({b: f"native-r{c.rank}-b{b}" for b in buckets})
    return ctrls


def _run_pair(
    ctrls,
    commands,
    *,
    drained=(True, True),
    ready=(True, True),
    kv_digests=("kv-hash-0", "kv-hash-0"),
    capture_fns=None,
    verify_fns=None,
    commit_fns=None,
    now_ns=1000,
):
    """Run synchronized 2-rank transaction using an in-memory barrier."""
    released = [[], []]
    active_maps = [{b: f"native-r{r}-b{b}" for b in ctrls[r].buckets} for r in (0, 1)]

    def default_capture(r):
        def _cap(req):
            return CaptureOutcome(
                ok=True,
                graphs={b: f"{req.candidate_id}-r{r}-b{b}" for b in req.buckets},
                extra_bytes=12 * 1024 * 1024,
                capture_ms=42.0,
                hidden_states_ptr=0x1000,
                kv_tables_digest="kv-hash-0",
            )

        return _cap

    def default_verify(_req, _graphs):
        return VerificationOutcome(output_match=True, gain_pct=3.5, latency_regression_pct=0.2)

    def default_commit(r):
        def _commit(handles):
            active_maps[r].update(handles)
            return True

        return _commit

    cap = capture_fns or [default_capture(0), default_capture(1)]
    ver = verify_fns or [default_verify, default_verify]
    com = commit_fns or [default_commit(0), default_commit(1)]

    # Simulate synchronized collective gather via thread pair.
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    barrier = Barrier(2)
    inbox = [None, None]

    def make_gather(r):
        def _gather(val):
            inbox[r] = val
            barrier.wait()
            out = list(inbox)
            barrier.wait()
            return out

        return _gather

    def worker(r):
        return ctrls[r].attempt_recapture(
            commands[r],
            drained=drained[r],
            ready=ready[r],
            current_kv_digest=kv_digests[r],
            gather=make_gather(r),
            capture_fn=cap[r],
            verify_fn=ver[r],
            commit_fn=com[r],
            release_fn=lambda g, r=r: released[r].append(g),
            now_ns=now_ns,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        f0 = pool.submit(worker, 0)
        f1 = pool.submit(worker, 1)
        results = [f0.result(), f1.result()]
    return results, active_maps, released


class OnlineRecaptureTests(unittest.TestCase):
    def _cmd(self, epoch=1, buckets=(1, 16, 64), **overrides):
        base = {
            "session": "sess-1",
            "epoch": epoch,
            "candidate_id": "early-v2",
            "buckets": list(buckets),
            "issued_ns": 500,
            "expires_ns": 5000,
            "memory_budget_bytes": 64 * 1024 * 1024,
            "min_gain_pct": 1.0,
            "max_latency_regression_pct": 2.0,
        }
        base.update(overrides)
        return base

    def test_startup_native_only_then_online_recapture_and_rollback(self):
        ctrls = _pair_controllers()
        # No candidate graph exists at startup.
        for c in ctrls:
            self.assertFalse(c.registry.ready(64, "candidate"))
            sel = c.active_graph(64)
            self.assertEqual(sel.variant, "native")

        cmd = self._cmd()
        results, active_maps, released = _run_pair(ctrls, [cmd, cmd])
        self.assertTrue(all(r.decision == "commit" and not r.rolled_back for r in results))
        for r, c in enumerate(ctrls):
            self.assertEqual(c.state.active_variant, "candidate")
            self.assertEqual(c.state.candidate_id, "early-v2")
            self.assertEqual(c.active_graph(64).graph, f"early-v2-r{r}-b64")
            self.assertEqual(active_maps[r][64], f"early-v2-r{r}-b64")
            self.assertEqual(released[r], [])

        # Rollback back to native cleanly across both ranks.
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        barrier = Barrier(2)
        inbox = [None, None]
        rb_released = [[], []]

        def rb_worker(r):
            def _gather(v):
                inbox[r] = v
                barrier.wait()
                out = list(inbox)
                barrier.wait()
                return out

            return ctrls[r].rollback_to_native(
                reason="runtime_degradation",
                gather=_gather,
                commit_fn=lambda h, r=r: (active_maps[r].update(h) or True),
                release_fn=lambda g, r=r: rb_released[r].append(g),
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            f0 = pool.submit(rb_worker, 0)
            f1 = pool.submit(rb_worker, 1)
            rb0, rb1 = f0.result(), f1.result()
        self.assertEqual(rb0.decision, "rollback")
        self.assertEqual(rb1.decision, "rollback")
        for r, c in enumerate(ctrls):
            self.assertEqual(c.state.active_variant, "native")
            self.assertFalse(c.registry.ready(64, "candidate"))
            self.assertEqual(active_maps[r][64], f"native-r{r}-b64")
            self.assertEqual(len(rb_released[r]), 1)

    def test_reject_when_not_drained_or_expired_or_cooldown(self):
        ctrls = _pair_controllers(cooldown_ns=10_000)
        cmd = self._cmd()
        results, _, _ = _run_pair(ctrls, [cmd, cmd], drained=(True, False))
        self.assertEqual([r.reason for r in results], ["not_drained", "not_drained"])

        results, _, _ = _run_pair(ctrls, [cmd, cmd], now_ns=9999)
        self.assertEqual([r.reason for r in results], ["expired", "expired"])

        # Commit once at now_ns=1000, then immediate second attempt hits cooldown.
        results, _, _ = _run_pair(ctrls, [cmd, cmd], now_ns=1000)
        self.assertEqual([r.decision for r in results], ["commit", "commit"])
        cmd2 = self._cmd(epoch=2, issued_ns=1500, expires_ns=9000)
        results2, _, _ = _run_pair(ctrls, [cmd2, cmd2], now_ns=2000)
        self.assertEqual([r.reason for r in results2], ["cooldown", "cooldown"])

    def test_rollback_on_single_rank_capture_fault_or_output_mismatch(self):
        ctrls = _pair_controllers()
        cmd = self._cmd()

        def ok_cap(req):
            return CaptureOutcome(True, {b: f"cand-0-{b}" for b in req.buckets}, 1024, 10.0, 0x1000, "kv-hash-0")

        def bad_cap(req):
            return CaptureOutcome(False, {}, 0, 5.0, 0x1000, "kv-hash-0", error="acl error")

        results, _, released = _run_pair(ctrls, [cmd, cmd], capture_fns=[ok_cap, bad_cap])
        self.assertEqual([r.reason for r in results], ["capture_error", "capture_error"])
        self.assertTrue(all(r.rolled_back for r in results))
        self.assertEqual(len(released[0]), 1)
        self.assertEqual(ctrls[0].state.active_variant, "native")

        # Output mismatch on verification gate must reject & release candidate graphs.
        bad_ver = lambda _req, _g: VerificationOutcome(False, 5.0, 0.0, "digest drift")
        results, _, released = _run_pair(ctrls, [cmd, cmd], verify_fns=[bad_ver, bad_ver])
        self.assertEqual([r.reason for r in results], ["output_mismatch", "output_mismatch"])
        self.assertEqual(len(released[0]), 1)
        self.assertEqual(ctrls[0].state.active_variant, "native")

    def test_rollback_on_memory_budget_and_performance_regression(self):
        ctrls = _pair_controllers()
        cmd = self._cmd(memory_budget_bytes=1024)
        results, _, _ = _run_pair(ctrls, [cmd, cmd])
        self.assertEqual([r.reason for r in results], ["memory_budget_exceeded", "memory_budget_exceeded"])

        cmd_ok = self._cmd()
        slow_ver = lambda _req, _g: VerificationOutcome(True, 0.1, 4.5, "tpot regressed")
        results, _, _ = _run_pair(ctrls, [cmd_ok, cmd_ok], verify_fns=[slow_ver, slow_ver])
        self.assertEqual([r.reason for r in results], ["performance_gate_failed", "performance_gate_failed"])


if __name__ == "__main__":
    unittest.main()
