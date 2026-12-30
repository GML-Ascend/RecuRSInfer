import unittest

from recursinfer.level2.scheduling.audit import audit_engine_events, compare_ab_waves
from recursinfer.level2.scheduling.simulator import simulate_qwen4_wave


class FormalAuditAndSimulatorTests(unittest.TestCase):
    def test_10_invariant_auditor_passes_valid_and_catches_violations(self):
        good = [
            {
                "event": "applied",
                "wave": "w1",
                "policy": {"seqs": 16, "budget": 8192, "reserve": 0.0, "planner": "experience"},
                "capacity": 56,
            },
            {
                "event": "step",
                "wave": "w1",
                "before": {"R": 2, "Q": 1},
                "action": {"seqs": 2, "budget": 8192, "watermark": 0, "triggered": False},
                "kv_action": {"seqs": 2, "budget": 8192, "watermark": 4, "triggered": True},
                "effective_budget": 4096,
                "kv_hint": {"throttle_prefill": True, "pressure": "critical"},
                "kv_bridge": {"telemetry": {"steps": 1, "aimd_current_headroom": 2}},
                "lookahead": {"plan": {"admit": 0, "peak": 14}, "snapshot": {"prefix_groups": [[1152, [0, 1]]]}},
                "running": 2,
                "waiting": 0,
                "tokens": 2,
                "preemptions": 0,
                "kv": 0.25,
            },
        ]
        ok = audit_engine_events(good, bridge_enabled=True, aclgraph_floor=4096)
        self.assertTrue(ok["passed"], ok)
        self.assertEqual(len(ok["invariants"]), 10)

        bad = [
            {
                "event": "applied",
                "wave": "w1",
                "policy": {"seqs": 16, "budget": 8192, "reserve": 0.0, "planner": "experience"},
                "capacity": 56,
            },
            {
                "event": "step",
                "wave": "w1",
                "before": {"R": 2, "Q": 1},
                "action": {"seqs": 16, "budget": 2048, "watermark": 99, "triggered": True},
                "effective_budget": 2048,
                "kv_hint": {"throttle_prefill": True, "pressure": "critical"},
                "kv_bridge": {"telemetry": {"steps": 1, "aimd_current_headroom": 99}},
                "lookahead": {"plan": {"admit": 0, "peak": 14}, "snapshot": {"full_guard": object()}},
                "running": 0,
                "waiting": 1,
                "tokens": 9000,
                "preemptions": 1,
                "kv": 0.05,
            },
        ]
        res = audit_engine_events(bad, bridge_enabled=True, aclgraph_floor=4096)
        self.assertFalse(res["passed"])
        self.assertFalse(res["invariants"]["INV_1_zero_preemption"])
        self.assertFalse(res["invariants"]["INV_2_aclgraph_budget_floor"])
        self.assertFalse(res["invariants"]["INV_3_zero_deadlock"])
        self.assertFalse(res["invariants"]["INV_5_critical_throttle_compliance"])
        self.assertFalse(res["invariants"]["INV_8_receipt_contract_compliance"])
        self.assertFalse(res["invariants"]["INV_9_aimd_telemetry_boundedness"])
        self.assertFalse(res["invariants"]["INV_10_deterministic_replay_safety"])

    def test_paired_statistical_ab_comparator(self):
        base = [130.0, 132.0, 134.0, 131.0, 135.0, 133.0, 129.0, 136.0]
        cand = [160.0, 162.0, 164.0, 159.0, 165.0, 161.0, 158.0, 166.0]
        stats = compare_ab_waves(base, cand, higher_is_better=True)
        self.assertEqual(stats["n_pairs"], 8)
        self.assertEqual(stats["wins"], 8)
        self.assertGreater(stats["mean_gain_pct"], 20.0)
        self.assertLess(stats["sign_test_p"], 0.01)
        self.assertGreater(stats["wilcoxon"]["z_score"], 2.0)
        self.assertGreater(stats["cohen_d"], 5.0)
        self.assertEqual(len(stats["provenance_sha256"]), 64)

    def test_qwen4_simulator_passes_all_10_invariants_across_modes(self):
        # 1. Mixed workload with KVBridge ON
        sim_mixed = simulate_qwen4_wave(seed=20010200, bridge_enabled=True, shared_prefix=False)
        self.assertTrue(sim_mixed["completed"])
        self.assertEqual(sim_mixed["preemptions"], 0)
        self.assertTrue(sim_mixed["audit"]["passed"], sim_mixed["audit"])

        # 2. Shared-prefix multi-turn Agent workload with LPM + PrefixTreeIndex
        sim_agent = simulate_qwen4_wave(seed=20010201, bridge_enabled=True, shared_prefix=True)
        self.assertTrue(sim_agent["completed"])
        self.assertEqual(sim_agent["preemptions"], 0)
        self.assertTrue(sim_agent["audit"]["passed"], sim_agent["audit"])
        self.assertGreater(sim_agent["telemetry"]["prefix_groups_detected"], 0)

        # 3. LES expert_miss_rate spike wave
        sim_les = simulate_qwen4_wave(
            seed=20010202,
            bridge_enabled=True,
            expert_miss_schedule=lambda t: 0.22 if 10 <= t < 18 else (0.11 if 5 <= t < 10 else 0.02),
        )
        self.assertTrue(sim_les["completed"])
        self.assertTrue(sim_les["audit"]["passed"], sim_les["audit"])
        self.assertGreater(sim_les["telemetry"]["kv_throttle_steps"], 0)

        # 4. Default-OFF main parity mode
        sim_off = simulate_qwen4_wave(seed=20010200, bridge_enabled=False)
        self.assertTrue(sim_off["completed"])
        self.assertTrue(sim_off["audit"]["invariants"]["INV_7_main_parity_when_disabled"])


if __name__ == "__main__":
    unittest.main()
