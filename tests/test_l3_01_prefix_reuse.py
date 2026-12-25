from types import SimpleNamespace
from unittest import TestCase

from recursinfer.level3.prefix_reuse.simulate import run_pressure_wave_simulation
from recursinfer.level3.prefix_reuse.hooks import (
    build_dp_index_from_env,
    build_gate_from_env,
    wrap_mamba_block_aligned_split,
)


class FakeScheduler:
    def __init__(self):
        self.mamba_partial_cache_hit = True
        self.seen = []

    def _mamba_block_aligned_split(self, request, num_new_tokens, *args, **kwargs):
        self.seen.append((self.mamba_partial_cache_hit, request.shared_prefix_boundary))
        return request.shared_prefix_boundary or num_new_tokens


class PrefixReuseL3Tests(TestCase):
    def test_selective_split_and_adaptive_gate_hook(self):
        gate = build_gate_from_env({"Q4_ADAPTIVE_GATE": "1", "Q4_GATE_INSTANT_MIN": "768", "Q4_GATE_LOW_MIN": "512", "Q4_GATE_LOW_HITS": "2"})
        cls = type("WrappedScheduler", (FakeScheduler,), {})
        wrap_mamba_block_aligned_split(cls, gate=gate, suppress_cold_tail=True)
        sched = cls()

        # First 512 request is suppressed (cold_tail cleared, boundary temporarily zeroed then restored).
        req1 = SimpleNamespace(request_id="a", shared_prefix_boundary=512, prompt_token_ids=list(range(640)))
        self.assertEqual(sched._mamba_block_aligned_split(req1, 640), 640)
        self.assertEqual(req1.shared_prefix_boundary, 512)
        self.assertTrue(sched.mamba_partial_cache_hit)

        # Second 512 request passes low_hits=2 and stops at 512.
        req2 = SimpleNamespace(request_id="b", shared_prefix_boundary=512, prompt_token_ids=list(range(640)))
        self.assertEqual(sched._mamba_block_aligned_split(req2, 640), 512)
        self.assertEqual(sched.seen, [(False, 0), (False, 512)])

    def test_env_helpers(self):
        self.assertIsNone(build_gate_from_env({"Q4_ADAPTIVE_GATE": "0"}))
        idx = build_dp_index_from_env({"RSI_DP_ROUTE_STRIDE": "128", "RSI_DP_ROUTE_MIN_PREFIX": "256"})
        self.assertEqual(idx.min_chunks, 2)

    def test_pressure_wave_simulation(self):
        res = run_pressure_wave_simulation(total_blocks=1000)
        self.assertGreater(res["overcount_reduction_x"], 30.0)
        self.assertEqual(
            res["pressure_tiers"],
            ["normal", "normal", "elevated", "elevated", "elevated", "critical", "critical", "elevated", "normal"],
        )
        self.assertEqual(res["paused_under_critical"], 2)
