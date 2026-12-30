from unittest import TestCase

from recursinfer.level2.kv.controller import KVPrefixController


class KVPrefixControllerTests(TestCase):
    def test_hysteresis_prevents_flapping_and_pauses_checkpoints_at_critical(self):
        ctrl = KVPrefixController(
            instant_min=768, low_min=512, base_low_hits=3, elevated=0.75, critical=0.88, hysteresis=0.05
        )
        toks = list(range(1024))

        # Enter elevated at 76%, stay elevated at 73% (above 75% - 5% = 70% exit band).
        self.assertEqual(ctrl.on_step(240, 1000).pressure, "elevated")
        self.assertEqual(ctrl.gate.low_hits, 5)
        self.assertEqual(ctrl.on_step(270, 1000).pressure, "elevated")
        self.assertEqual(ctrl.transitions, 1)

        # Enter critical at 90% -> pauses sub-block checkpoints even for instant_min=768.
        adv = ctrl.on_step(100, 1000)
        self.assertEqual(adv.pressure, "critical")
        self.assertFalse(ctrl.should_checkpoint(toks, 768, request_id="c1", now=1.0))
        self.assertEqual(ctrl.checkpoints_paused, 1)

        # Drop to 85% (above 88% - 5% = 83%) -> remains critical (no flapping).
        self.assertEqual(ctrl.on_step(150, 1000).pressure, "critical")

        # Drop to 65% (< 70%) -> cleanly recovers to normal and resumes 768 instant checkpoint.
        self.assertEqual(ctrl.on_step(350, 1000).pressure, "normal")
        self.assertTrue(ctrl.should_checkpoint(toks, 768, request_id="c2", now=2.0))
        snap = ctrl.snapshot()
        self.assertEqual(snap["pressure"], "normal")
        self.assertEqual(snap["active_low_hits"], 3)

    def test_controller_dp_routing_integration(self):
        ctrl = KVPrefixController(dp_slack=1.0, dp_kv_max=0.85)
        shared = list(range(1000, 1768))
        dp0, _ = ctrl.select_dp(shared + [1], loads=[0, 0, 0, 0], now=1.0)
        dp1, depth = ctrl.select_dp(shared + [2], loads=[1, 0, 0, 0], now=2.0)
        self.assertEqual((dp0, dp1, depth), (0, 0, 768))

    def test_dynamic_watermark_blocks_scales_with_pressure(self):
        ctrl = KVPrefixController(elevated=0.75, critical=0.88, hysteresis=0.05)
        ctrl.on_step(600, 1000)  # normal (40%)
        w_norm = ctrl.watermark_blocks(100, running_reqs=8)
        ctrl.on_step(200, 1000)  # elevated (80%)
        w_elev = ctrl.watermark_blocks(100, running_reqs=8)
        ctrl.on_step(100, 1000)  # critical (90%)
        w_crit = ctrl.watermark_blocks(100, running_reqs=8)
        self.assertLess(w_norm, w_elev)
        self.assertLess(w_elev, w_crit)
        self.assertLessEqual(w_crit, 38)

    def test_wait_dual_constraint_expert_miss_rate(self):
        ctrl = KVPrefixController()
        # Even at low KV utilization (20%), high expert miss rate (>=18%) triggers critical + throttle_prefill
        ctrl.on_step(free_blocks=80, total_blocks=100, expert_miss_rate=0.20)
        snap = ctrl.snapshot()
        self.assertEqual(snap["pressure"], "critical")
        self.assertTrue(snap["throttle_prefill"])
        self.assertAlmostEqual(snap["expert_miss_rate"], 0.20)

    def test_scheduling_limits_hint_l2_sched_bridge(self):
        ctrl = KVPrefixController()
        base = {"seqs": 32, "budget": 4096, "reserve": 0.05}
        ctrl.on_step(free_blocks=800, total_blocks=1000, expert_miss_rate=0.02)
        h_norm = ctrl.scheduling_limits_hint(base, running=12, capacity=1000)
        self.assertFalse(h_norm["triggered"])
        self.assertEqual(h_norm["seqs"], 32)
        self.assertEqual(h_norm["budget"], 4096)
        # Critical expert miss rate triggers WAIT prefill throttling while keeping running decodes alive
        ctrl.on_step(free_blocks=800, total_blocks=1000, expert_miss_rate=0.22)
        h_crit = ctrl.scheduling_limits_hint(base, running=12, capacity=1000)
        self.assertTrue(h_crit["triggered"])
        self.assertTrue(h_crit["throttle_prefill"])
        self.assertEqual(h_crit["seqs"], 12)
        self.assertGreater(h_crit["watermark"], h_norm["watermark"])

    def test_scheduling_limits_hint_skips_normal_watermark_when_planner_active(self):
        ctrl = KVPrefixController()
        ctrl.on_step(free_blocks=50, total_blocks=84)
        self.assertEqual(ctrl.pressure, "normal")
        # Without planner: normal-tier 5% baseline watermark applies
        h_no_plan = ctrl.scheduling_limits_hint({"seqs": 16, "budget": 8192, "reserve": 0.0}, 4, 84)
        self.assertEqual(h_no_plan["watermark"], 4)
        # With planner active in normal tier: avoid double-counting against P90 planner headroom
        h_plan = ctrl.scheduling_limits_hint(
            {"seqs": 16, "budget": 8192, "reserve": 0.0, "planner": "experience"}, 4, 84
        )
        self.assertEqual(h_plan["watermark"], 0)
        # Once elevated, dynamic watermark engages even with planner active
        ctrl.on_step(free_blocks=16, total_blocks=84)
        self.assertEqual(ctrl.pressure, "elevated")
        h_elev = ctrl.scheduling_limits_hint(
            {"seqs": 16, "budget": 8192, "reserve": 0.0, "planner": "experience"}, 4, 84
        )
        self.assertGreater(h_elev["watermark"], 0)


    def test_controller_dual_ema_evictor_protects_hot_prefixes(self):
        ctrl = KVPrefixController()
        for _ in range(6):
            ctrl.record_prefix_access("hot_tenant", cost_weight=2.0)
        ctrl.record_prefix_access("cold_oneoff", cost_weight=1.0)
        victims = ctrl.evict_cold_prefixes(["hot_tenant", "cold_oneoff"], count=1)
        self.assertEqual(victims, ["cold_oneoff"])
        self.assertEqual(ctrl.snapshot()["evictor_entries"], 2)
