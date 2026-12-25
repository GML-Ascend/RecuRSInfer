import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from recursinfer.level2.scheduling.strategies import (
    order_strategy_from_env,
    ppas_from_env,
    vel_from_env,
)
from recursinfer.level2.scheduling.strategies.aging import AgingStrategy
from recursinfer.level2.scheduling.strategies.ewsjf import EWSJFStrategy
from recursinfer.level2.scheduling.strategies.ppas import PPASStrategy
from recursinfer.level2.scheduling.strategies.velserve import VelServeStrategy


class Req:
    def __init__(self, rid, prompt, output=0, arrival=0.0):
        self.request_id = rid
        self.num_tokens = prompt
        self.num_prompt_tokens = prompt
        self.num_computed_tokens = 0
        self.max_tokens = 256
        self.num_output_tokens = output
        self.arrival_time = arrival
        self.finished = False

    def is_finished(self):
        return self.finished


class MockScheduler:
    def __init__(self):
        self.policy = "fcfs"
        self.max_num_running_reqs, self.max_num_scheduled_tokens = 16, 4096
        self.kv_cache_config = types.SimpleNamespace(num_blocks=48)
        self.kv_cache_manager = types.SimpleNamespace(
            usage=0.8,
            coordinator=types.SimpleNamespace(
                single_type_managers=[types.SimpleNamespace(block_size=1024)]
            ),
            block_pool=types.SimpleNamespace(get_num_free_blocks=lambda: 47),
        )
        self.requests, self.running, self.waiting = {}, [], []
        self.block_size = 1024

    def add_request(self, request):
        self.requests[getattr(request, "request_id", request)] = request
        self.waiting.append(request)

    def schedule(self):
        self.running.extend(self.waiting)
        self.waiting.clear()
        return types.SimpleNamespace(total_num_scheduled_tokens=128, num_scheduled_tokens={"req": 128})

    def _free_request_blocks(self, request):
        return None


class EWSJFTests(unittest.TestCase):
    def test_disabled_by_default(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(EWSJFStrategy.enabled())
            self.assertIsNone(order_strategy_from_env())

    def test_score_prefers_aged_short_over_fresh_long(self):
        strategy = EWSJFStrategy()
        short = strategy.score(512, 1.0)
        long = strategy.score(4096, 0.0)
        self.assertGreater(short, long)

    def test_order_uses_seen_wait_time(self):
        strategy = EWSJFStrategy()
        old_short = Req("s", 512)
        fresh_long = Req("l", 4096)
        ordered = strategy.order([fresh_long, old_short], now_s=10.0, seen_s={"s": 9.0, "l": 10.0})
        self.assertEqual([r.request_id for r in ordered], ["s", "l"])

    def test_scheduler_reorders_without_planner(self):
        parent = types.ModuleType("vllm.v1.core.sched.scheduler")
        parent.Scheduler = MockScheduler
        env = {"RSI_RUN": "", "RSI_EWSJF_ENABLE": "1"}
        with tempfile.TemporaryDirectory() as tmp:
            env["RSI_RUN"] = tmp
            with patch.dict(os.environ, env, clear=False), patch.dict(
                sys.modules, {parent.__name__: parent}
            ):
                from recursinfer.replay import Policy, save
                from recursinfer.scheduler import ReplayScheduler

                scheduler = ReplayScheduler()
                save(Path(tmp) / "active.json", dict(wave="w", policy=vars(Policy())))
                old_short = Req("s", 512)
                fresh_long = Req("l", 4096)
                scheduler.add_request(fresh_long)
                scheduler.add_request(old_short)
                scheduler._strategy_seen_ns["s"] = scheduler._strategy_seen_ns["s"] - 2_000_000_000
                scheduler._strategy_seen_ns["l"] = scheduler._strategy_seen_ns["s"] + 2_000_000_000
                scheduler.schedule()
                self.assertEqual([r.request_id for r in scheduler.running], ["s", "l"])

                events = [
                    json.loads(line)
                    for line in (Path(tmp) / "engine.jsonl").read_text(encoding="utf8").splitlines()
                ]
                step = [e for e in events if e["event"] == "step"][-1]
                self.assertEqual(step["effective_budget"], 4096)

                old_short.finished = True
                scheduler._free_request_blocks(old_short)
                self.assertNotIn("s", scheduler._strategy_seen_ns)
                self.assertIn("l", scheduler._strategy_seen_ns)

    def test_scheduler_uses_vllm_034_admission_counter(self):
        parent = types.ModuleType("vllm.v1.core.sched.scheduler")
        parent.Scheduler = MockScheduler
        with tempfile.TemporaryDirectory() as tmp:
            env = {"RSI_RUN": tmp}
            with patch.dict(os.environ, env, clear=True), patch.dict(
                sys.modules, {parent.__name__: parent}
            ):
                from recursinfer.replay import Policy, save
                from recursinfer.scheduler import ReplayScheduler

                scheduler = ReplayScheduler()
                scheduler.max_num_active_reqs = 16
                save(Path(tmp) / "active.json", dict(wave="w", policy=vars(Policy(seqs=4))))
                scheduler.add_request(Req("single", 512))
                self.assertEqual(scheduler.max_num_active_reqs, 4)
                self.assertEqual(scheduler.max_num_running_reqs, 16)

                # Re-run schedule with an externally raised active-req counter;
                # the scheduler must write back via _set_admission_limit.
                scheduler.max_num_active_reqs = 16
                scheduler.schedule()
                self.assertEqual(scheduler.max_num_active_reqs, 4)
                self.assertEqual(scheduler.max_num_running_reqs, 16)


class AgingTests(unittest.TestCase):
    def test_disabled_by_default(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(AgingStrategy.enabled())

    def test_aged_long_beats_fresh_short(self):
        strategy = AgingStrategy(alpha=1000.0, beta=1.0)
        aged_long = Req("long", 4096)
        fresh_short = Req("short", 512)
        ordered = strategy.order(
            [fresh_short, aged_long],
            now_s=10.0,
            seen_s={"long": 5.0, "short": 10.0},
        )
        self.assertEqual([r.request_id for r in ordered], ["long", "short"])

    def test_young_long_does_not_beat_short(self):
        strategy = AgingStrategy(alpha=1000.0, beta=1.0)
        young_long = Req("long", 4096)
        short = Req("short", 512)
        ordered = strategy.order(
            [young_long, short],
            now_s=10.0,
            seen_s={"long": 9.5, "short": 9.0},
        )
        self.assertEqual([r.request_id for r in ordered], ["short", "long"])

    def test_zero_remaining_keeps_priority_instead_of_using_full_prompt(self):
        strategy = AgingStrategy(alpha=1000.0, beta=1.0)
        prefills_done = Req("done", 4096)
        prefills_done.num_computed_tokens = 4096
        fresh_short = Req("short", 512)
        ordered = strategy.order(
            [fresh_short, prefills_done],
            now_s=10.0,
            seen_s={"done": 10.0, "short": 10.0},
        )
        self.assertEqual([r.request_id for r in ordered], ["done", "short"])

    def test_factory_reads_env(self):
        with patch.dict(os.environ, {"RSI_AGING_ENABLE": "1", "RSI_AGING_ALPHA": "900", "RSI_AGING_BETA": "1.3"}, clear=True):
            strategy = order_strategy_from_env()
            self.assertIsInstance(strategy, AgingStrategy)
            self.assertEqual(strategy.alpha, 900.0)
            self.assertEqual(strategy.beta, 1.3)


class PPASTests(unittest.TestCase):
    def test_disabled_by_default(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(PPASStrategy.enabled())
            self.assertIsNone(ppas_from_env())

    def test_pressure_uses_bcap_and_respects_policy_ceiling(self):
        strategy = PPASStrategy(bmax=4096, bcap=2048, nth=2, nd_large=2, tlarge=2048)
        running = [Req("d1", 128, output=10), Req("d2", 128, output=10)]
        waiting = [Req("w1", 512), Req("w2", 512)]
        budget, pressure = strategy.select(1024, running, waiting)
        self.assertTrue(pressure)
        self.assertEqual(budget, 1024)  # policy ceiling wins over Bcap
        budget2, _ = strategy.select(4096, running, waiting)
        self.assertEqual(budget2, 2048)

    def test_large_prefill_pressure_without_waiting(self):
        strategy = PPASStrategy(tlarge=2048)
        running = [Req("p", 4096, output=0), Req("d1", 128, output=10), Req("d2", 128, output=10)]
        budget, pressure = strategy.select(4096, running, [])
        self.assertTrue(pressure)
        self.assertEqual(budget, 2048)

    def test_non_pressure_uses_bmax_and_long_relief(self):
        strategy = PPASStrategy(bmax=3072, bcap=2048, long_relief=True, relief_bmax=4096)
        running = [Req("d1", 128, output=10)]
        waiting = [Req("w1", 512), Req("w2", 512)]  # 3 prefills incl. running -> pressure
        budget, pressure = strategy.select(4096, running, waiting)
        self.assertTrue(pressure)
        # waiting contains short requests, so long relief does not fire
        self.assertEqual(budget, 2048)
        long_waiting = [Req("w1", 4096), Req("w2", 4096)]
        budget, pressure = strategy.select(4096, running, long_waiting)
        self.assertTrue(pressure)
        self.assertEqual(budget, 4096)  # long relief, clamped to policy 4096
        budget, pressure = strategy.select(4096, [], [])
        self.assertFalse(pressure)
        self.assertEqual(budget, 3072)


class VelServeTests(unittest.TestCase):
    def test_disabled_by_default(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(VelServeStrategy.enabled())
            self.assertIsNone(vel_from_env())

    def test_budget_clamped_to_policy_ceiling(self):
        strategy = VelServeStrategy(min_budget=1024, max_budget=2048, init_budget=2048)
        self.assertEqual(strategy.budget(4096), 2048)
        self.assertEqual(strategy.budget(1024), 1024)
        self.assertEqual(strategy.budget(512), 512)

    def test_tail_calibration_shrinks_and_grows(self):
        strategy = VelServeStrategy(
            target_ms=140.0,
            min_budget=1024,
            max_budget=2048,
            window=16,
            calib_every=16,
            shrink=128,
            grow=64,
            init_budget=2048,
        )
        for _ in range(16):
            strategy.observe(200.0)
        self.assertEqual(strategy.current_budget, 1920)
        self.assertEqual(strategy.budget_changes, 1)
        for _ in range(16):
            strategy.observe(50.0)
        self.assertEqual(strategy.current_budget, 1984)
        self.assertEqual(strategy.budget_changes, 2)

    def test_small_window_still_calibrates(self):
        strategy = VelServeStrategy(
            target_ms=140.0,
            min_budget=1024,
            max_budget=2048,
            window=8,
            calib_every=8,
            shrink=128,
            grow=64,
            init_budget=2048,
        )
        for _ in range(8):
            strategy.observe(200.0)
        self.assertEqual(strategy.current_budget, 1920)
        self.assertEqual(strategy.budget_changes, 1)

    def test_factory_reads_env(self):
        with patch.dict(
            os.environ,
            {"RSI_VELSERVE_ENABLE": "1", "RSI_VELSERVE_TARGET_MS": "120", "RSI_VELSERVE_MIN_BUDGET": "1536"},
            clear=True,
        ):
            strategy = vel_from_env()
            self.assertIsInstance(strategy, VelServeStrategy)
            self.assertEqual(strategy.target_ms, 120.0)
            self.assertEqual(strategy.min_budget, 1536)

    def test_factory_init_budget_defaults_to_max_budget(self):
        with patch.dict(
            os.environ,
            {
                "RSI_VELSERVE_ENABLE": "1",
                "RSI_VELSERVE_MIN_BUDGET": "1024",
                "RSI_VELSERVE_MAX_BUDGET": "4096",
            },
            clear=True,
        ):
            self.assertEqual(vel_from_env().current_budget, 4096)
        with patch.dict(
            os.environ,
            {
                "RSI_VELSERVE_ENABLE": "1",
                "RSI_VELSERVE_MIN_BUDGET": "1024",
                "RSI_VELSERVE_MAX_BUDGET": "4096",
                "RSI_VELSERVE_INIT_BUDGET": "3072",
            },
            clear=True,
        ):
            self.assertEqual(vel_from_env().current_budget, 3072)