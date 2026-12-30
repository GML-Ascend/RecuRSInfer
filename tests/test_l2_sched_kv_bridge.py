import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from recursinfer.experience import GRID, START, decision, empty, engine_policy, load_decision
from recursinfer.level1.kv.layout import blocks
from recursinfer.level2.kv.admission_guard import FullPromptAdmissionGuard
from recursinfer.level2.kv.controller import KVPrefixController
from recursinfer.level2.scheduling import kv_bridge as kv_bridge_mod
from recursinfer.level2.scheduling.admission import optimize
from recursinfer.level2.scheduling.feedback import Feedback, queue_order
from recursinfer.level2.scheduling.kv_bridge import KVBridge, KVBridgeConfig
from recursinfer.level2.scheduling.limits import ACLGRAPH_MIN_BUDGET, scheduling_limits
from recursinfer.level2.scheduling.prefix_tree import chunk_hashes
from recursinfer.level2.scheduling.strategies.aging import AgingStrategy
from recursinfer.level2.scheduling.strategies.ewsjf import EWSJFStrategy
from recursinfer.level2.scheduling.strategies.ppas import PPASStrategy
from recursinfer.level2.scheduling.strategies.velserve import VelServeStrategy
from recursinfer.replay import Policy, receipt, save

_CLEAN_ENV_KEYS = (
    "RSI_KV_BRIDGE",
    "RSI_KV_FULL_GUARD",
    "RSI_KV_AIMD",
    "RSI_KV_COW_GUARD",
    "RSI_KV_PLANNER_WM_CAP",
    "RSI_KV_GUARD_RESERVE",
    "RSI_ACLGRAPH_BUDGET_FLOOR",
    "RSI_PPAS_ENABLE",
    "RSI_PPAS_MIN_BUDGET",
    "RSI_VELSERVE_ENABLE",
    "RSI_VELSERVE_MIN_BUDGET",
    "RSI_EXPERT_MISS_RATE",
)


def _isolated_env(extra: dict[str, str]) -> dict[str, str]:
    base = {k: v for k, v in os.environ.items() if k not in _CLEAN_ENV_KEYS}
    base.update(extra)
    return base


class Queue(list):
    def pop_request(self):
        return self.pop(0)

    def add_request(self, item):
        self.append(item)


class MockScheduler:
    def __init__(self, free_blocks=47, num_blocks=48, max_tokens=8192, enable_apc=True):
        self.policy = "fcfs"
        self.max_num_running_reqs = 16
        self.max_num_scheduled_tokens = max_tokens
        self._free_blocks = free_blocks
        self.vllm_config = types.SimpleNamespace(
            cache_config=types.SimpleNamespace(enable_prefix_caching=enable_apc)
        )
        self.kv_cache_config = types.SimpleNamespace(num_blocks=num_blocks)
        self.kv_cache_manager = types.SimpleNamespace(
            usage=round(1.0 - free_blocks / num_blocks, 4),
            watermark_blocks=0,
            coordinator=types.SimpleNamespace(
                single_type_managers=[types.SimpleNamespace(block_size=1152)]
            ),
            block_pool=types.SimpleNamespace(get_num_free_blocks=lambda: self._free_blocks),
        )
        self.requests, self.running, self.waiting = {}, [], Queue()
        self.block_size = 1152

    def add_request(self, request):
        self.requests[getattr(request, "request_id", request)] = request
        self.waiting.append(request)

    def schedule(self):
        admit = max(0, self.max_num_running_reqs - len(self.running))
        while admit > 0 and self.waiting:
            self.running.append(self.waiting.pop_request())
            admit -= 1
        return types.SimpleNamespace(
            total_num_scheduled_tokens=128,
            num_scheduled_tokens={getattr(r, "request_id", i): 1 for i, r in enumerate(self.running)},
        )


def _base_model():
    return dict(
        slope=0.0,
        residuals=[[20, False]] * 8,
        anchors=1,
        decode_ms=25,
        decode90_ms=25,
        latency=dict(pure_ms=25, mix_ms=320),
    )


class SchedulingLimitsBridgeTests(unittest.TestCase):
    def test_legacy_call_without_kv_hint_unchanged(self):
        policy = dict(seqs=16, budget=4096, reserve=0.0)
        self.assertEqual(
            scheduling_limits(policy, 3, 56),
            dict(seqs=16, budget=4096, watermark=0, triggered=False),
        )

    def test_merges_elevated_and_critical_kv_hint_and_budget_floor(self):
        policy = dict(seqs=16, budget=8192, reserve=0.0)
        elevated_hint = dict(
            seqs=16, budget=2048, watermark=14, triggered=True,
            throttle_prefill=False, pressure="elevated", expert_miss_rate=0.09,
        )
        out = scheduling_limits(policy, running=4, capacity=56, kv_hint=elevated_hint, budget_floor=ACLGRAPH_MIN_BUDGET)
        self.assertEqual(out["seqs"], 16)
        self.assertEqual(out["budget"], 4096)
        self.assertEqual(out["watermark"], 14)
        self.assertTrue(out["triggered"])
        self.assertAlmostEqual(out["expert_miss_rate"], 0.09)

        critical_hint = dict(seqs=4, budget=8192, watermark=20, triggered=True, throttle_prefill=True, pressure="critical")
        out_crit = scheduling_limits(policy, running=4, capacity=56, kv_hint=critical_hint)
        self.assertEqual(out_crit["seqs"], 4)
        self.assertTrue(out_crit["throttle_prefill"])

        # Never raise above policy["budget"]
        out_lo = scheduling_limits(dict(seqs=16, budget=2048, reserve=0.0), 2, 56, kv_hint=elevated_hint, budget_floor=4096)
        self.assertEqual(out_lo["budget"], 2048)

    def test_planner_watermark_cap_and_les_damping_on_pr6(self):
        ctrl = KVPrefixController()
        if not hasattr(ctrl, "scheduling_limits_hint"):
            self.skipTest("PR #6 scheduling_limits_hint not yet merged into base branch")
        bridge = KVBridge(
            KVBridgeConfig(enabled=True, aclgraph_budget_floor=4096, les_elevated_damp=0.5, planner_watermark_cap_ratio=0.08),
            controller=ctrl,
        )
        policy = dict(seqs=16, budget=8192, reserve=0.0, planner="experience")
        action_el, hint_el = bridge.step_limits(policy, running=4, free_blocks=44, total_blocks=56, expert_miss_rate=0.10)
        self.assertEqual(hint_el["pressure"], "elevated")
        self.assertTrue(hint_el.get("les_damped"))
        self.assertEqual(action_el["seqs"], 10)
        # Planner watermark cap bounds watermark to round(56 * 0.08) = 4 blocks on tight pool
        self.assertLessEqual(action_el["watermark"], 4)

        action_cr, hint_cr = bridge.step_limits(policy, running=4, free_blocks=44, total_blocks=56, expert_miss_rate=0.22)
        self.assertEqual(hint_cr["pressure"], "critical")
        self.assertTrue(hint_cr["throttle_prefill"])
        self.assertEqual(action_cr["seqs"], 4)


class AdmissionAndFeedbackKVBridgeTests(unittest.TestCase):
    def test_effective_prefill_tokens_and_qwen4_shared_peak_blocks(self):
        base_snap = dict(
            live=[], pending=[[2500, 0, 64, 2500, 0, 0], [2500, 0, 64, 2500, 0, 1]],
            ages=[1, 1], slots=8, budget=3000, cap=48, guard=0, sizes=[1152], protected=False,
        )
        model = _base_model()
        self.assertEqual(optimize(base_snap, model, whole=True)["plan"]["admit"], 1)
        self.assertEqual(optimize(dict(base_snap, cached_tokens=[2000, 2000]), model, whole=True)["plan"]["admit"], 2)

        qwen4_sizes = [None, 1152, 12288, 12288, 12288, 12288]
        snap_q4 = dict(
            live=[[2400, 2400, 64, 2400, 1, 0]],
            pending=[[2400, 0, 64, 2400, 0, 1], [2400, 0, 64, 2400, 0, 2], [2400, 0, 64, 2400, 0, 3]],
            ages=[1, 1, 1], slots=8, budget=16384, cap=28, guard=0, sizes=qwen4_sizes, protected=False,
        )
        self.assertLess(optimize(snap_q4, model)["plan"]["admit"], 3)
        shared = optimize(dict(snap_q4, prefix_groups=[(2304, (0, 1, 2, 3))]), model)
        self.assertEqual(shared["plan"]["admit"], 3)
        self.assertEqual(shared["plan"]["peak"], 26)
        self.assertEqual(blocks(tuple(qwen4_sizes), 2400), 8)

    def test_lpm_heat_slack_tail_guard_and_kv_throttle(self):
        fb = Feedback(_base_model(), False)
        snap = dict(
            live=[],
            pending=[[1000, 0, 64, 1000, 0, 0], [1000, 0, 64, 1000, 0, 1], [200, 0, 64, 200, 0, 2]],
            cached_tokens=[768, 768, 0], prefix_heats=[0.1, 0.9, 0.0],
            ages=[1, 1, 1], slots=8, budget=8192, cap=48, guard=0, sizes=[1152], protected=False,
        )
        # Equal cached depth (768) -> higher Dual-EMA heat (req 1) ranks first!
        self.assertEqual(queue_order(snap, "lpm"), [1, 0, 2])
        # Urgent short req 2 overrides LPM under slack=1000ms
        out = fb.decide(snap, [2_900_000_000, 2_900_000_000, 500_000_000], 3_000_000_000, candidate=dict(START, rank="lpm", slack=1000))
        self.assertEqual(out["order"], [2, 1, 0])
        self.assertTrue(out["feedback"]["due"])

        # tail_guard prevents support==0 collapse
        snap_long = dict(
            live=[[600, 599, 7692, 100, 500, 0]], pending=[[512, 0, 128, 512, 0, 1]],
            ages=[1], slots=8, budget=8192, cap=6, guard=0, sizes=[1152], protected=False,
        )
        self.assertEqual(fb.decide(snap_long, [0, 0], 100, candidate=dict(START, reserve=8192))["plan"]["admit"], 0)
        self.assertEqual(fb.decide(snap_long, [0, 0], 100, candidate=dict(START, reserve=8192, tail_guard=256))["plan"]["admit"], 1)

        # kv_throttle halts new admissions when live present, deadlock-free when empty
        snap_live = dict(
            live=[[100, 99, 64, 100, 1, 0]], pending=[[512, 0, 64, 512, 0, 1]],
            ages=[1], slots=8, budget=8192, cap=48, guard=0, sizes=[1152], protected=False,
        )
        hint = dict(throttle_prefill=True, pressure="critical", watermark=10)
        throt = fb.decide(snap_live, [0, 0], 100, candidate=START, kv_hint=hint)
        self.assertEqual(throt["feedback"]["reason"], "kv_throttle")
        self.assertEqual(throt["plan"]["admit"], 0)
        self.assertTrue(throt["feedback"]["hold"])  # decode_only -> hold=True
        # Non-decode_only live prefill still halts admit=0 without setting hold=True (experience_trial invariant!)
        snap_prefill_live = dict(snap_live, live=[[512, 0, 64, 512, 0, 0]])
        throt_pf = fb.decide(snap_prefill_live, [0, 0], 100, candidate=START, kv_hint=hint)
        self.assertEqual(throt_pf["plan"]["admit"], 0)
        self.assertFalse(throt_pf["feedback"]["hold"])

    def test_ewsjf_and_aging_honor_cached_tokens(self):
        r_uncached = types.SimpleNamespace(request_id="a", num_tokens=2048, num_prompt_tokens=2048, num_computed_tokens=0, num_cached_tokens=0)
        r_cached = types.SimpleNamespace(request_id="b", num_tokens=2048, num_prompt_tokens=2048, num_computed_tokens=0, num_cached_tokens=1920)
        ew = EWSJFStrategy().order([r_uncached, r_cached], now_s=10.0, seen_s={"a": 9.0, "b": 9.0})
        ag = AgingStrategy().order([r_uncached, r_cached], now_s=10.0, seen_s={"a": 9.0, "b": 9.0})
        self.assertEqual([r.request_id for r in ew], ["b", "a"])
        self.assertEqual([r.request_id for r in ag], ["b", "a"])

    def test_hybrid_free_slots_does_not_subtract_ring_or_mamba_blocks(self):
        qwen4_sizes = [None, 1152, 12288, 12288, 12288, 12288]
        base = dict(
            live=[],
            pending=[[2400, 0, 64, 2400, 0, 0]],
            ages=[1],
            slots=16,
            budget=8192,
            cap=32,
            guard=0,
            sizes=qwen4_sizes,
            protected=False,
        )
        out = dict(order=[0], predictions=[{"p90": 64}])
        # Fresh 2400-tok prompt needs 1 Ring + 3 Attn + 4 Mamba = 8 blocks -> 32 // 8 = 4 slots.
        self.assertEqual(Feedback.free_slots(base, out), 4)
        # 1152 cached tokens save ONLY 1 Attention block (not Ring/Mamba): per = 8 - 1 = 7 -> 32 // 7 = 4.
        self.assertEqual(Feedback.free_slots(dict(base, cached_tokens=[1152]), out), 4)
        # 2304 cached tokens save ONLY 2 Attention blocks: per = 8 - 2 = 6 -> 32 // 6 = 5 (never 32!).
        self.assertEqual(Feedback.free_slots(dict(base, cached_tokens=[2304]), out), 5)

    def test_hashes_for_memoizes_per_request_and_evicts_lru(self):
        bridge = KVBridge(KVBridgeConfig(enabled=True, prefix_unit=128))
        bridge._hash_cache_cap = 2
        toks_a = list(range(1, 700))
        toks_b = list(range(2001, 2700))
        toks_c = list(range(4001, 4700))
        req_a = types.SimpleNamespace(
            request_id="req-a", num_tokens=len(toks_a), num_prompt_tokens=len(toks_a),
            num_computed_tokens=0, num_output_tokens=0, prompt_token_ids=toks_a,
        )
        req_b = types.SimpleNamespace(
            request_id="req-b", num_tokens=len(toks_b), num_prompt_tokens=len(toks_b),
            num_computed_tokens=0, num_output_tokens=0, prompt_token_ids=toks_b,
        )
        req_c = types.SimpleNamespace(
            request_id="req-c", num_tokens=len(toks_c), num_prompt_tokens=len(toks_c),
            num_computed_tokens=0, num_output_tokens=0, prompt_token_ids=toks_c,
        )
        snap = dict(live=[], pending=[[len(toks_a), 0, 64, len(toks_a), 0, 0]], sizes=[1152], cap=84, guard=0)
        with patch.object(kv_bridge_mod, "chunk_hashes", wraps=chunk_hashes) as spy:
            # First enrich hashes req_a once (reused for match_info + prefix_groups)
            bridge.enrich_snapshot(snap, [], [req_a])
            self.assertEqual(spy.call_count, 1)
            # Second enrich + record_admitted hit cache -> still only 1 hash computation!
            bridge.enrich_snapshot(snap, [], [req_a])
            bridge.record_admitted([req_a])
            self.assertEqual(spy.call_count, 1)
            # Touch req_b and req_c to exceed cap=2 -> evicts req_a (LRU)
            bridge._hashes_for(req_b)
            bridge._hashes_for(req_c)
            self.assertEqual(spy.call_count, 3)
            self.assertEqual(len(bridge._hash_cache), 2)
            # Calling req_a again misses after LRU eviction
            bridge._hashes_for(req_a)
            self.assertEqual(spy.call_count, 4)
            hc = bridge.audit_snapshot()["hash_cache"]
            self.assertEqual(hc["entries"], 2)
            self.assertGreaterEqual(hc["hits"], 2)
            self.assertEqual(hc["misses"], 4)

    def test_tight_pool_avoids_phantom_cow_guard_and_honors_explicit_hits(self):
        bridge = KVBridge(KVBridgeConfig(enabled=True, prefix_unit=128, subblock_min=512, block_size=1152))
        shared = list(range(1, 641))  # 640 tokens -> sub-block boundary (512 <= 640 < 1152)
        bridge.prefix_index.record(shared + [9999], now=10.0)
        req_inferred = types.SimpleNamespace(
            request_id="inf", num_tokens=900, num_prompt_tokens=900,
            num_computed_tokens=0, num_output_tokens=0, num_cached_tokens=0,
            prompt_token_ids=shared + list(range(2000, 2260)),
        )
        req_explicit = types.SimpleNamespace(
            request_id="exp", num_tokens=900, num_prompt_tokens=900,
            num_computed_tokens=0, num_output_tokens=0, num_cached_tokens=640,
            prompt_token_ids=shared + list(range(3000, 3260)),
        )
        # Tight pool (cap=84 <= 128) with only inferred hit -> NO phantom cow_guard
        tight_inf = bridge.enrich_snapshot(dict(sizes=[1152], cap=84), [], [req_inferred], now=11.0)
        self.assertEqual(tight_inf.get("cow_guard", 0), 0)
        self.assertEqual(bridge.telemetry.subblock_cow_guards, 0)
        # Tight pool with engine-explicit sub-block hit -> cow_guard activates
        tight_exp = bridge.enrich_snapshot(dict(sizes=[1152], cap=84), [], [req_explicit], now=11.0)
        self.assertEqual(tight_exp.get("cow_guard"), 1)
        # Wide pool (cap=256 > 128) with inferred hit -> cow_guard activates
        wide_inf = bridge.enrich_snapshot(dict(sizes=[1152], cap=256), [], [req_inferred], now=11.0)
        self.assertEqual(wide_inf.get("cow_guard"), 1)

    def test_live_full_guard_syncs_defers_and_pr6_single_group_guard_compat(self):
        qwen4_sizes = [None, 1152, 12288, 12288, 12288, 12288]
        bridge = KVBridge(KVBridgeConfig(enabled=True, full_guard=True, guard_min_free_reserve=4))
        base_snap = dict(
            live=[[1200, 1200, 64, 1200, 1, 0]],
            pending=[[2400, 0, 64, 2400, 0, 1]],
            ages=[1], slots=8, budget=8192, cap=84, guard=0, sizes=qwen4_sizes, protected=False,
        )
        live_req = types.SimpleNamespace(request_id="l0", num_tokens=1200, num_prompt_tokens=1200, num_computed_tokens=1200, num_output_tokens=1)
        wait_req = types.SimpleNamespace(request_id="w0", num_tokens=2400, num_prompt_tokens=2400, num_computed_tokens=0, num_output_tokens=0)
        enriched = bridge.enrich_snapshot(base_snap, [live_req], [wait_req], free_blocks=10)
        self.assertIs(enriched["full_guard"], bridge.full_guard)
        self.assertIsInstance(enriched["full_guard_cfg"], dict)
        # 2400-tok fresh prompt needs 8 blocks + 4 reserve = 12 > 10 free -> deferred on live guard!
        res = optimize(enriched, _base_model())
        self.assertEqual(res["plan"]["admit"], 0)
        audit = bridge.audit_snapshot()
        self.assertEqual(bridge.full_guard.deferred, 1)
        self.assertEqual(audit["telemetry"]["full_guard_defers"], 1)
        self.assertEqual(audit["full_guard"]["deferred"], 1)
        # Also verify PR #6 49e8ac3 FullPromptAdmissionGuard(block_size=1152) where .sizes is None
        pr6_guard = FullPromptAdmissionGuard(block_size=1152, min_free_reserve=4)
        bridge_pr6 = KVBridge(KVBridgeConfig(enabled=True), full_guard=pr6_guard)
        enriched_pr6 = bridge_pr6.enrich_snapshot(base_snap, [live_req], [wait_req], free_blocks=10)
        self.assertIs(enriched_pr6["full_guard"], pr6_guard)
        self.assertNotIn("full_guard_cfg", enriched_pr6)

    def test_engine_policy_allows_lpm_and_tail_guard_without_mutating_grid(self):
        self.assertEqual(GRID["rank"], ("fifo", "short", "long"))
        self.assertNotIn("tail_guard", GRID)
        for tg in (0, 256, 512):
            act = dict(START, rank="lpm", tail_guard=tg)
            pol = engine_policy(act)
            self.assertEqual(pol.planner, "experience")
            model = _base_model()
            model["digest"] = "test-digest"
            dec = decision(act, empty("test", model)["state"], model, False)
            loaded_act, _ = load_decision(dec, model, vars(pol))
            self.assertEqual(loaded_act["rank"], "lpm")
            self.assertEqual(loaded_act["tail_guard"], tg)
        with self.assertRaises(ValueError):
            engine_policy(dict(START, rank="unknown"))
        with self.assertRaises(ValueError):
            engine_policy(dict(START, tail_guard=128))
        with self.assertRaises(ValueError):
            engine_policy(dict(START, tail_guard=True))


class SchedulerKVBridgeIntegrationTests(unittest.TestCase):
    def _make_engine(self, tmp, extra_env, free_blocks=47, num_blocks=48, max_tokens=8192, enable_apc=True):
        model = json.loads((Path(__file__).parents[1] / "examples/decode.json").read_text())
        save(Path(tmp) / "decode.json", model)
        cand = decision(dict(START, rank="fifo", budget=8192), empty("test", model)["state"], model, True)
        save(Path(tmp) / "decision.json", cand)

        class ConfiguredMock(MockScheduler):
            def __init__(self):
                super().__init__(free_blocks=free_blocks, num_blocks=num_blocks, max_tokens=max_tokens, enable_apc=enable_apc)

        parent = types.ModuleType("vllm.v1.core.sched.scheduler")
        parent.Scheduler = ConfiguredMock
        env = _isolated_env(dict(RSI_RUN=tmp, RSI_EXEC="decode_graph", RSI_LEARN_TRACE="1", **extra_env))
        with patch.dict(os.environ, env, clear=True), patch.dict(sys.modules, {parent.__name__: parent}):
            from recursinfer.scheduler import ReplayScheduler

            return ReplayScheduler()

    def test_kv_bridge_disabled_by_default_env_isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = self._make_engine(tmp, {})
            self.assertIsNone(engine._kv_bridge)
            save(Path(tmp) / "active.json", dict(wave="w", policy=vars(Policy(budget=4096))))
            engine.add_request(
                types.SimpleNamespace(
                    request_id="r0", arrival_time=1.0, num_tokens=64,
                    num_prompt_tokens=64, num_computed_tokens=0, max_tokens=128, num_output_tokens=0,
                )
            )
            engine.schedule()
            steps = [json.loads(line) for line in (Path(tmp) / "engine.jsonl").read_text().splitlines() if json.loads(line)["event"] == "step"]
            self.assertNotIn("kv_hint", steps[-1])
            self.assertNotIn("kv_action", steps[-1])
            self.assertNotIn("kv_bridge", steps[-1])

    def test_apc_disabled_disables_prefix_inference_and_cow_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = self._make_engine(tmp, {"RSI_KV_BRIDGE": "1"}, enable_apc=False)
            self.assertFalse(engine._kv_bridge.config.prefix_caching_enabled)

    def test_receipt_contract_and_deterministic_json_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            engine = self._make_engine(
                tmp,
                {"RSI_KV_BRIDGE": "1", "RSI_KV_FULL_GUARD": "1", "RSI_PPAS_ENABLE": "1", "RSI_VELSERVE_ENABLE": "1"},
                free_blocks=4, num_blocks=48, max_tokens=8192,
            )
            self.assertEqual(engine._kv_bridge.config.aclgraph_budget_floor, 4096)
            save(Path(tmp) / "active.json", dict(wave="w1", policy=vars(Policy(seqs=16, budget=8192, planner="experience"))))
            shared_prefix = list(range(1, 257))
            live_req = types.SimpleNamespace(
                request_id="live0", arrival_time=0.5, num_tokens=257, num_prompt_tokens=256,
                num_computed_tokens=256, max_tokens=128, num_output_tokens=1, prompt_token_ids=shared_prefix + [999],
            )
            engine._kv_bridge.prefix_index.record(shared_prefix + [999])
            wait_req = types.SimpleNamespace(
                request_id="wait0", arrival_time=1.0, num_tokens=400, num_prompt_tokens=400,
                num_computed_tokens=0, max_tokens=128, num_output_tokens=0, prompt_token_ids=shared_prefix + list(range(1000, 1144)),
            )
            engine.add_request(live_req)
            engine.running.append(engine.waiting.pop_request())
            engine.add_request(wait_req)
            engine.schedule()

            self.assertEqual(engine.max_num_running_reqs, 1)
            self.assertGreaterEqual(engine.max_num_scheduled_tokens, 4096)

            all_events = [json.loads(line) for line in (Path(tmp) / "engine.jsonl").read_text().splitlines()]
            rec = receipt(all_events, "w1", Policy(seqs=16, budget=8192, planner="experience"))
            self.assertEqual(rec["preemptions"], 0)
            last = [e for e in all_events if e["event"] == "step"][-1]
            self.assertGreaterEqual(last["kv_bridge"]["telemetry"]["aclgraph_floor_clamps"], 1)
            # Verify cryptographic replay determinism from pure JSON snapshot!
            snap_json = last["lookahead"]["snapshot"]
            replayed = engine._feedback.decide(snap_json, engine._ingress_ns, last["decision_ns"], engine._candidate, last["action"]["watermark"])
            self.assertEqual(replayed["plan"], last["lookahead"]["plan"])
            self.assertEqual(replayed["order"], last["lookahead"]["order"])

    def test_kv_bridge_les_expert_miss_rate_throttles_on_pr6(self):
        if not hasattr(KVPrefixController(), "scheduling_limits_hint"):
            self.skipTest("PR #6 expert_miss_rate dual-constraint not yet merged into base branch")
        with tempfile.TemporaryDirectory() as tmp:
            engine = self._make_engine(tmp, {"RSI_KV_BRIDGE": "1"}, free_blocks=40, num_blocks=48, max_tokens=8192)
            save(Path(tmp) / "active.json", dict(wave="les", policy=vars(Policy(seqs=16, budget=8192, planner="experience"))))
            live_req = types.SimpleNamespace(
                request_id="live0", arrival_time=0.5, num_tokens=129, num_prompt_tokens=128,
                num_computed_tokens=128, max_tokens=128, num_output_tokens=1,
            )
            wait_req = types.SimpleNamespace(
                request_id="wait0", arrival_time=1.0, num_tokens=256, num_prompt_tokens=256,
                num_computed_tokens=0, max_tokens=128, num_output_tokens=0,
            )
            engine.kv_cache_manager.expert_miss_rate = 0.22
            engine.add_request(live_req)
            engine.running.append(engine.waiting.pop_request())
            engine.add_request(wait_req)
            engine.schedule()

            all_events = [json.loads(line) for line in (Path(tmp) / "engine.jsonl").read_text().splitlines()]
            receipt(all_events, "les", Policy(seqs=16, budget=8192, planner="experience"))
            last = [e for e in all_events if e["event"] == "step"][-1]
            self.assertEqual(last["kv_hint"]["pressure"], "critical")
            self.assertTrue(last["kv_hint"]["throttle_prefill"])
            self.assertEqual(last["lookahead"]["feedback"]["reason"], "kv_throttle")


class ACLGraphStrategyEnvTests(unittest.TestCase):
    def test_ppas_and_velserve_respect_aclgraph_floor_env(self):
        env = _isolated_env({"RSI_PPAS_ENABLE": "1", "RSI_VELSERVE_ENABLE": "1", "RSI_ACLGRAPH_BUDGET_FLOOR": "4096"})
        with patch.dict(os.environ, env, clear=True):
            ppas = PPASStrategy.from_env()
            vel = VelServeStrategy.from_env()
            running = [
                types.SimpleNamespace(num_output_tokens=10, num_prompt_tokens=128, num_tokens=138, num_computed_tokens=137),
                types.SimpleNamespace(num_output_tokens=10, num_prompt_tokens=128, num_tokens=138, num_computed_tokens=137),
            ]
            waiting = [
                types.SimpleNamespace(num_output_tokens=0, num_prompt_tokens=512, num_tokens=512, num_computed_tokens=0),
                types.SimpleNamespace(num_output_tokens=0, num_prompt_tokens=512, num_tokens=512, num_computed_tokens=0),
            ]
            b_p, pressure = ppas.select(8192, running, waiting)
            self.assertTrue(pressure)
            self.assertEqual(b_p, 4096)
            self.assertEqual(vel.budget(8192), 4096)


if __name__ == "__main__":
    unittest.main()
