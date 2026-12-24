import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from recursinfer.experience import START, decision, empty
from recursinfer.replay import Policy, receipt, save


class MockScheduler:
    """Reproduce the private FCFS field at the vLLM extension boundary."""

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
        if self.policy != "fcfs":
            raise ValueError("Engine policy replaced")
        self.running.extend(self.waiting)
        self.waiting.clear()
        return types.SimpleNamespace(total_num_scheduled_tokens=128, num_scheduled_tokens={"req": 128})


class TestScheduler(unittest.TestCase):
    def test_policy_namespace_and_drain(self):
        parent = types.ModuleType("vllm.v1.core.sched.scheduler")
        parent.Scheduler = MockScheduler
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, RSI_RUN=tmp),
            patch.dict(sys.modules, {parent.__name__: parent}),
        ):
            from recursinfer.scheduler import ReplayScheduler

            folder = Path(tmp)
            scheduler = ReplayScheduler()

            def switch(name, limit):
                save(folder / "active.json", dict(wave=name, policy=vars(Policy(seqs=limit))))

            switch("first", 8)
            scheduler.add_request("req")
            scheduler.schedule()
            self.assertEqual(scheduler.max_num_running_reqs, 8)
            switch("second", 16)
            scheduler.add_request("later")
            scheduler.schedule()
            self.assertEqual(scheduler.seq, "first")
            scheduler.requests.clear()
            scheduler.running.clear()
            scheduler.add_request("new")
            scheduler.schedule()
            self.assertEqual(scheduler.seq, "second")
            self.assertEqual(scheduler.max_num_running_reqs, 16)
            steps = [json.loads(s) for s in (folder / "engine.jsonl").read_text().splitlines()]
            self.assertEqual(receipt(steps, "first", Policy(seqs=8))["steps"], 2)
            self.assertEqual(receipt(steps, "second", Policy())["steps"], 1)


class Queue(list):
    def pop_request(self):
        return self.pop(0)

    def add_request(self, item):
        self.append(item)


class TestGraphPlanner(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        model = json.loads((Path(__file__).parents[1] / "examples/decode.json").read_text())
        save(self.root / "decode.json", model)
        candidate = decision(dict(START, rank="long"), empty("test", model)["state"], model, True)
        save(self.root / "decision.json", candidate)
        parent = types.ModuleType("vllm.v1.core.sched.scheduler")
        parent.Scheduler = MockScheduler
        env = dict(RSI_RUN=tmp.name, RSI_EXEC="decode_graph", RSI_LEARN_TRACE="1")
        settings = patch.dict(os.environ, **env)
        settings.start()
        self.addCleanup(settings.stop)
        with patch.dict(sys.modules, {parent.__name__: parent}):
            from recursinfer.scheduler import ReplayScheduler

            self.engine = ReplayScheduler()
        self.engine.waiting = Queue()
        cache = self.engine.kv_cache_manager
        cache.block_pool = types.SimpleNamespace(get_num_free_blocks=lambda: 47)
        cache.coordinator = types.SimpleNamespace(
            single_type_managers=[types.SimpleNamespace(block_size=1152)]
        )

    def start_wave(self, planner):
        engine = self.engine
        engine.requests.clear()
        engine.running.clear()
        engine.waiting.clear()
        save(self.root / "active.json", dict(wave=planner, policy=vars(Policy(planner=planner))))
        for i, size in enumerate((16, 96)):
            request = types.SimpleNamespace(
                request_id=i,
                arrival_time=1 + i,
                num_tokens=size,
                num_prompt_tokens=size,
                num_computed_tokens=0,
                max_tokens=256,
                num_output_tokens=0,
            )
            engine.add_request(request)

    def test_admission_034_keeps_runner_capacity(self):
        self.engine.max_num_active_reqs = 16
        self.start_wave("experience")
        self.engine.schedule()
        self.assertEqual(self.engine.max_num_running_reqs, 16)
        self.assertEqual(self.engine.max_num_active_reqs, 2)

    def test_qwen4_ring_stays_one_block(self):
        from recursinfer.level1.kv.layout import blocks
        from recursinfer.level2.kv.capacity import capacity, peak_blocks

        ring = type("AscendCircularBufferManager", (), {"block_size": 4})
        mamba = type("AscendMambaManager", (), {"block_size": 12288})
        cache = self.engine.kv_cache_manager
        cache.coordinator.single_type_managers = [
            ring(), types.SimpleNamespace(block_size=1152), *[mamba() for _ in range(4)]
        ]
        layout = capacity(cache, 48, [])
        sizes = tuple(layout["sizes"])
        self.assertEqual(sizes, (None, 1152, 12288, 12288, 12288, 12288))
        self.assertEqual((layout["cap"], layout["guard"]), (47, 4))
        self.assertEqual(blocks(sizes, 0), 0)
        self.assertEqual(blocks(sizes, 1152), 6)
        self.assertEqual(blocks(sizes, 1153), 7)
        self.assertEqual(peak_blocks([(1151, 3), (500, 4)], sizes), 13)

    def test_joint_applies_order_and_restores_engine_guard(self):
        self.start_wave("experience")
        self.engine.schedule()
        self.assertEqual([r.request_id for r in self.engine.running], [1, 0])
        self.assertTrue(self.engine.scheduler_reserve_full_isl)
        log = [json.loads(line) for line in (self.root / "engine.jsonl").read_text().splitlines()]
        self.assertEqual(log[-1]["lookahead"]["snapshot"]["ages"], [1, 1])
        self.assertEqual(receipt(log, "experience", Policy(planner="experience"))["reorders"], 1)

    def test_frozen_state_is_separate(self):
        self.start_wave("experience")
        self.engine._feedback.release(57, 18, 256)
        self.assertEqual(self.engine._feedback.samples, 1)
        self.engine.schedule()
        self.start_wave("frozen")
        self.engine._feedback.release(57, 18, 256)
        self.assertEqual(self.engine._feedback.samples, 0)
        self.engine.schedule()
        self.start_wave("experience")
        self.assertEqual(self.engine._feedback.samples, 0)

    def test_missing_events_and_invalid_planner(self):
        self.engine._collect = False
        with self.assertRaisesRegex(RuntimeError, "Request events required"):
            self.start_wave("experience")
        with self.assertRaises(ValueError):
            Policy(planner="unknown")

    def test_events_carry_the_data_parallel_rank(self):
        self.start_wave("experience")
        self.engine.schedule()
        log = [json.loads(line) for line in (self.root / "engine.jsonl").read_text().splitlines()]
        self.assertTrue(log and all(e.get("rank") == 0 for e in log))
        fake = types.SimpleNamespace(
            vllm_config=types.SimpleNamespace(
                parallel_config=types.SimpleNamespace(
                    data_parallel_size=2, data_parallel_rank=1, data_parallel_index=1
                )
            )
        )
        self.assertEqual(self.engine._data_parallel_rank.__func__(fake), 1)
