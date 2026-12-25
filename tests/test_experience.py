import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from dataclasses import asdict
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from recursinfer.decode import load_policy
from recursinfer.experience import (
    START,
    context,
    decision,
    empty,
    engine_policy,
    load_decision,
    lock,
    outcome,
    propose,
    recover,
    sealed,
    update,
)
from recursinfer.experience_io import plan, trace
from recursinfer.experience_show import against_native, inspect_memory, main, reproduce
from recursinfer.experience_trial import campaign
from recursinfer.experience_verify import compare, reassess
from recursinfer.feedback import Feedback
from recursinfer.records import read
from recursinfer.replay import Policy, save


class JointTests(unittest.TestCase):
    def setUp(self):
        self.base = load_policy(Path(__file__).resolve().parents[1] / "examples", "decode_graph")
        self.initial = empty("graph", self.base)
        self.seed = 1000040
        self.batch = trace(self.seed)

    def execute(self, label, seed, msg):
        policy = Policy(planner="frozen")
        state = None
        if msg:
            policy = engine_policy(msg["action"])
            _, model = load_decision(msg, self.base, asdict(policy))
            model.release(120, 19, 128)
            state = model.snapshot()
        seconds = 2 if not msg else 1.6
        row = dict(
            label=label,
            seed=seed,
            policy=asdict(policy),
            seconds=seconds,
            output_hash="a",
            trace_hash=str(seed),
            preemptions=0,
            tok_s=100 / seconds,
            correct=16,
            total=16,
            achieved=16,
            goodput=16 / seconds,
            ttft=200,
            tpot=120,
            native=False,
            mean_ms=1400,
        )
        return row, state, {}

    def pair(self):
        p = propose(self.initial, self.batch, self.base, [])
        obj = decision(p["action"], self.initial["state"], self.base, True)
        r, state, _ = self.execute(f"train-{self.seed}", self.seed, obj)
        ref, _, _ = self.execute(f"ref-{self.seed}", self.seed, None)
        return p, r, ref, state

    def test_native_accuracy_and_incumbent_performance_are_independent(self):
        report = read(Path(__file__).resolve().parents[1] / "examples/benchmark.json")
        self.assertEqual(reassess(report), report)
        self.assertNotIn("correct", report["adoption_failed"])
        self.assertIn("faster", report["adoption_failed"])
        # Swapping the two strategies makes the faster one the challenger.
        for section in ("results", "batches"):
            data = report[section]
            data["train"], data["incumbent"] = data["incumbent"], data["train"]
        # Six wins out of twelve is still not a majority.
        self.assertEqual(reassess(report)["adoption_failed"], ["majority"])
        report["results"]["train"]["correct"] = 187
        self.assertIn("correct", reassess(report)["adoption_failed"])
        del report["split"]["incumbent"]
        for section in ("results", "batches"):
            del report[section]["incumbent"]
        report["results"]["train"]["correct"] = 189
        self.assertTrue(reassess(report)["passes"])

    def test_bundled_run_replays_from_one_training_snapshot(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        prior, report = read(examples / "experience.json"), read(examples / "benchmark.json")
        incumbent = read(examples / "locked.json")["train"]
        self.assertEqual(incumbent["digest"], report["split"]["incumbent"])
        self.assertEqual(prior["bank"]["state"], incumbent["state"])
        self.assertEqual(prior["bank"]["count"], 38)
        recover(prior, prior["bank"]["environment"], self.base)
        history = reproduce(report, prior)
        self.assertEqual(len(history["train"]), 46)
        self.assertEqual(len(history["cold"]), 8)
        self.assertEqual(len(prior["bank"]["records"]), 38)
        self.assertFalse(report["passes"])
        for lane in ("train", "incumbent"):
            stats = against_native(report, lane)
            self.assertEqual((stats["batches"], stats["same"], stats["wins"]), (12, 11, 10))
        self.assertEqual(round(100 * against_native(report, "train")["gain"], 2), 16.18)
        report["batches"]["incumbent"][0]["trace_hash"] = "altered"
        with self.assertRaisesRegex(ValueError, "Different requests"):
            against_native(report, "incumbent")
        report["results"]["train"]["tokens"] += 1
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            against_native(report, "train")

    def test_replay_is_causal_and_rejects_damaged_inputs(self):
        root = Path(__file__).resolve().parents[1] / "examples"
        prior, report = read(root / "experience.json"), read(root / "benchmark.json")
        del report["batches"], report["results"], report["comparisons"]
        reproduce(report, prior)
        with self.assertRaisesRegex(ValueError, "Matching prior"):
            reproduce(report)
        with self.assertRaisesRegex(ValueError, "Damaged prior"):
            reproduce(report, dict(prior, digest="changed"))
        report["trials"][0]["outcome"]["score"] += 2
        with self.assertRaises(ValueError):
            reproduce(report, prior)

    def test_four_rate_panels_and_frozen_incumbent(self):
        old = decision(START, self.initial["state"], self.base, False)
        spec = plan(3, 8, incumbent=old["digest"], test_batches=8)
        with self.assertRaises(ValueError):
            plan(3, 6)
        with self.assertRaises(ValueError):
            plan(3, 8, test_batches=34)
        checkpoint = {}
        tests = []

        def execute(label, seed, msg):
            if label.startswith("test-"):
                tests.append(label)
                self.assertTrue(msg is None or msg["train"] is False)
                if label.startswith("test-incumbent-"):
                    self.assertEqual(old, msg)
            return self.execute(label, seed, msg)

        def save_checkpoint(name, obj):
            checkpoint[name] = obj
            return obj

        campaign(spec, self.initial, self.base, execute, save_checkpoint, old)
        bank = recover(checkpoint["next"], "graph", self.base)
        self.assertEqual([r["seed"] for r in bank["records"]], spec["train"])
        self.assertEqual(len(tests), 32)
        self.assertEqual(len(set(tests)), 32)
        rows = bank["records"]
        a, b = rows[0]["action"], rows[4]["action"]
        self.assertNotEqual(a, b)
        self.assertEqual([r["action"] for r in rows], [a] * 4 + [b] * 4)
        self.assertTrue(a["coalesce"] and b["coalesce"])
        # One big win should not conceal slow or incorrect batches.
        for row, score in zip(rows, [1.8, 0.6, 0.8, 0.9, 1.0, 1.0, 1.0, 1.0]):
            row["outcome"]["score"] = score
        self.assertEqual(lock(bank, 8), b)
        rows[-1]["trial"]["correct"] = 15
        self.assertEqual(lock(bank, 8), a)
        rows[0]["trial"]["correct"] = 15
        self.assertIsNone(lock(bank, 8))
        with self.assertRaises(ValueError):
            campaign(spec, self.initial, self.base, execute, save_checkpoint, dict(old, train=True))

    def test_coalescing_guard_and_cost(self):
        model = Feedback(self.base, False)
        action = dict(START, coalesce=True)
        snap = dict(
            pending=[[90, 0, 128, 90, 0, 1], [80, 0, 128, 80, 0, 2]],
            ages=[1, 1],
            live=[[91, 90, 127, 90, 1, 0]],
            protected=False,
            cap=2,
            sizes=[1024],
            slots=16,
            budget=4096,
            guard=0,
        )
        out = model.decide(snap, [0], 0, action)
        self.assertEqual(out["feedback"]["reason"], "kv_group")
        self.assertEqual(out["plan"]["admit"], 0)
        for override in (dict(ages=[13, 1]), dict(protected=True)):
            result = model.decide(dict(snap, **override), [0], 0, action)
            self.assertEqual(result["plan"]["admit"], 1)
            self.assertEqual(result["order"][0], 0)
        model.ticks["mixed"].extend([1] * 5)
        self.assertEqual(model.decide(snap, [0], 0, action)["plan"]["admit"], 1)

    def test_prefill_does_not_split_when_next_prompt_fits(self):
        model = Feedback(self.base, False)
        snap = dict(
            pending=[[n, 0, 128, n, 0, i] for i, n in enumerate([2400, 1800, 500])],
            ages=[1] * 3,
            live=[],
            protected=False,
            cap=47,
            sizes=[1152],
            slots=16,
            budget=4096,
            guard=0,
        )
        action = dict(START, coalesce=True)
        out = model.decide(snap, [], 0, action)
        self.assertEqual(out["order"], [0, 2, 1])
        self.assertEqual(out["plan"]["admit"], 2)
        snap["budget"] = 2048
        self.assertEqual(model.decide(snap, [], 0, action)["plan"]["admit"], 1)

    def test_no_answers_or_future_labels(self):
        state = self.initial["state"]
        x = context(self.batch, state, self.base)
        for row in self.batch:
            row.update(answer="not observable", generated=4000)
        self.assertEqual(context(self.batch, state, self.base), x)

    def test_memory_inspection_is_read_only(self):
        p, r, ref, state = self.pair()
        state["ticks"].update(pure=[5.0, 9.0, 8.0], mixed=[])
        bank = update(self.initial, p, self.seed, r, ref, state)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "experience.json"
            save(path, sealed(bank))
            original = path.read_bytes()
            stream = StringIO()
            with redirect_stdout(stream):
                main(["--memory", str(path)])
            status = json.loads(stream.getvalue())
            self.assertEqual(status["bank.count"], 1)
            self.assertEqual(status["last_trial"]["action"], p["action"])
            self.assertEqual(status["bank.state.ticks.pure"]["median_ms"], 8.0)
            self.assertIsNone(status["bank.state.ticks.mixed"]["median_ms"])
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main(["--memory", str(path), "--output", str(path)])
            self.assertEqual(original, path.read_bytes())
            self.assertEqual(list(path.parent.iterdir()), [path])
            save(path, dict(sealed(bank), digest="changed"))
            with self.assertRaises(ValueError):
                inspect_memory(path)

    def test_inspection_distinguishes_last_trial_and_locked_action(self):
        p, r, ref, state = self.pair()
        bank = sealed(update(self.initial, p, self.seed, r, ref, state))
        with (
            TemporaryDirectory() as tmp,
            patch("recursinfer.graph.validate", return_value=()),
            patch("recursinfer.experience.environment", return_value="graph"),
        ):
            run = Path(tmp)
            root = run / "joint"
            root.mkdir()
            save(root / "runtime.json", {})
            save(root / "decode.json", self.base)
            save(root / "next.json", bank)
            save(root / "locked.json", {"train": None})
            save(
                run / "verified.json", dict(locked={"train": None}, learned=1, initial=0, passes=False)
            )
            save(run / "experience.json", bank)
            result = inspect_memory(run / "experience.json", run)
            self.assertIsNone(result["matched_run"]["locked_action"])
            self.assertEqual(result["last_trial"]["action"], START)
            save(root / "next.json", sealed(self.initial))
            with self.assertRaisesRegex(ValueError, "different snapshot"):
                inspect_memory(run / "experience.json", run)

    def test_joint_policy_validation(self):
        for action in (
            dict(START, watermark=0.9),
            dict(START, pack=True),
            dict(START, pack=10, seqs=8),
            dict(START, rank="unknown"),
        ):
            with self.assertRaises(ValueError):
                engine_policy(action)
        msg = decision(START, self.initial["state"], self.base, True)
        with self.assertRaises(ValueError):
            load_decision(msg, self.base, asdict(Policy(planner="experience", seqs=8)))
        msg["train"] = False
        with self.assertRaises(ValueError):
            load_decision(msg, self.base, asdict(engine_policy(START)))

    def test_observed_failures_change_next_action(self):
        p, r, ref, state = self.pair()
        good = update(self.initial, p, self.seed, r, ref, state)
        failed = update(self.initial, p, self.seed, dict(r, preemptions=1), ref, state)
        self.assertEqual(failed["records"][0]["outcome"]["score"], 0)
        with self.assertRaises(ValueError):
            lock(failed, 1)
        a = propose(good, self.batch, self.base, [START])
        b = propose(failed, self.batch, self.base, [START])
        self.assertEqual(a["action"], b["action"])  # Finish the assigned panel.
        self.assertNotEqual(a["predicted"], b["predicted"])

    def test_no_test_feedback_or_stale_append(self):
        p, r, ref, state = self.pair()
        for seed, trial in [(20000000, r), (self.seed, dict(r, label="test-train-20000000"))]:
            with self.assertRaises(ValueError):
                update(self.initial, p, seed, trial, ref, state)
        bank = update(self.initial, p, self.seed, r, ref, state)
        with self.assertRaises(ValueError):
            update(bank, p, self.seed, r, ref, state)
        with self.assertRaises(ValueError):
            outcome(dict(r, trace_hash="other"), ref)

    def test_load_and_reject_incompatible_or_corrupted_experience(self):
        p, r, ref, state = self.pair()
        obj = sealed(update(self.initial, p, self.seed, r, ref, state))
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "learned.json"
            save(dest, obj)
            self.assertEqual(recover(read(dest), "graph", self.base), obj["bank"])
        with self.assertRaises(ValueError):
            recover(obj, "another graph", self.base)
        obj["bank"]["records"][0]["outcome"]["score"] = 9
        for corrupt in [obj, sealed(obj["bank"])]:
            with self.assertRaises(ValueError):
                recover(corrupt, "graph", self.base)

    def test_resume_cold_and_frozen_holdout(self):
        saved = {}

        def checkpoint(name, value):
            saved[name] = deepcopy(value)
            return saved[name]

        spec = plan(1, 4)
        locked, reports = campaign(spec, self.initial, self.base, self.execute, checkpoint)
        self.assertEqual(saved["next"]["bank"]["count"], 4)
        self.assertEqual([r["proposal"]["samples"] for r in reports], [0, 0, 1, 1, 2, 2, 3, 3])
        self.assertFalse(any(msg["train"] for msg in locked.values()))
        resumed = recover(saved["next"], "graph", self.base)
        _, other = campaign(plan(2, 4), resumed, self.base, self.execute, checkpoint)
        self.assertEqual([r["proposal"]["samples"] for r in other], [4, 0, 1, 5, 6, 2, 3, 7])
        self.assertTrue(all(row["seed"] not in spec["test"] for row in resumed["records"]))

    def test_kv_and_timing_act_on_real_decision_path(self):
        model = Feedback.restore(self.base, self.initial["state"], True)
        snap = dict(
            pending=[[95, 0, 128, 95, 0, 1]],
            ages=[1],
            live=[[91, 90, 127, 90, 1, 0]],
            protected=False,
            cap=47,
            sizes=[64],
            slots=16,
            budget=4096,
            guard=0,
        )
        before = model.decide(snap, [0], 0, START)
        for _ in range(80):
            model.release(95, 3, 128)
        after = model.decide(snap, [0], 0, START)
        self.assertLess(after["predictions"][1]["p90"], before["predictions"][1]["p90"])
        self.assertEqual(model.decide(snap, [0], 0, START, 46)["plan"]["admit"], 0)
        self.assertFalse(model.decide(snap, [0], 0, dict(START, wait=0))["feedback"]["hold"])
        frozen = Feedback.restore(self.base, model.snapshot(), False)
        frozen.release(100, 30, 128)
        self.assertEqual(model.snapshot(), frozen.snapshot())

    def test_equal_errors_are_admissible(self):
        p, r, ref, state = self.pair()
        partial = dict(correct=15, achieved=15)
        bank = update(self.initial, p, self.seed, dict(r, **partial), dict(ref, **partial), state)
        y = bank["records"][-1]["outcome"]
        self.assertGreater(y["score"], 0)
        self.assertEqual((y["quality"], y["mismatch"]), (1, 0))
        rows = [dict(bank["records"][0], seed=self.seed + i) for i in range(4)]
        self.assertIsNotNone(lock(dict(bank, records=rows), 4))

    def test_lock_keeps_incumbent_drain_unless_challenger_leads_by_margin(self):
        from recursinfer.experience import BIG_DRAIN, BIG_FREE3, LOCK_MARGIN

        p, r, ref, state = self.pair()
        bank = update(self.initial, p, self.seed, r, ref, state)
        row = bank["records"][-1]

        def panel(action, scores, offset):
            return [
                dict(
                    row,
                    seed=self.seed + offset + i,
                    action=action,
                    outcome=dict(row["outcome"], score=score),
                )
                for i, score in enumerate(scores)
            ]

        # Round 4T replay: BIG_FREE3 1.2753 vs BIG_DRAIN 1.2635 is a 0.9% lead (< 3% margin)
        # -> the incumbent wins instead of flipping on a noise-level argmax.
        quiet = panel(BIG_DRAIN, [1.10, 1.30, 1.35, 1.32], 0) + panel(
            BIG_FREE3, [1.10, 1.30, 1.35, 1.37], 4
        )
        self.assertEqual(lock(dict(bank, records=quiet), 8), BIG_DRAIN)
        # A challenger ahead by more than the margin displaces the incumbent.
        loud = panel(BIG_DRAIN, [1.10, 1.30, 1.35, 1.32], 0) + panel(
            BIG_FREE3, [1.20, 1.38, 1.42, 1.37], 4
        )
        self.assertGreater(1.3398, LOCK_MARGIN * 1.2635)
        self.assertEqual(lock(dict(bank, records=loud), 8), BIG_FREE3)
        # A panel that never tried BIG_DRAIN keeps the plain argmax.
        free = panel(BIG_FREE3, [1.10, 1.30, 1.35, 1.37], 0) + panel(START, [1.0, 1.0, 1.0, 1.0], 4)
        self.assertEqual(lock(dict(bank, records=free), 8), BIG_FREE3)

    def test_only_accuracy_regression_or_fallback_blocks_quality(self):
        _, r, ref, _ = self.pair()
        self.assertTrue(compare([r], [ref], True)["passes"])
        self.assertTrue(compare([dict(r, output_hash="b")], [ref], True)["passes"])
        self.assertFalse(compare([dict(r, correct=15)], [ref], True)["passes"])
        self.assertTrue(compare([dict(r, correct=15)], [dict(ref, correct=15)], True)["passes"])
        self.assertFalse(compare([r], [ref], False)["passes"])


class PanelBudgetTests(unittest.TestCase):
    def test_chunk_budget_enters_the_panel_space_only_when_enabled(self):
        import os
        from unittest.mock import patch

        from recursinfer.experience import GRID, OUTPUTS, START, context, empty, engine_policy, suggest

        base = load_policy(Path(__file__).resolve().parents[1] / "examples", "decode_graph")
        x = context(trace(1000040), empty("graph", base)["state"], base)
        record = dict(context=x, action=START, outcome={k: 1.0 for k in OUTPUTS})
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RSI_PANEL_BUDGET", None)
            default = suggest([record], x, [START] * 4)["action"]
        self.assertEqual(default["budget"], 4096)
        with patch.dict(os.environ, {"RSI_PANEL_BUDGET": "1"}):
            widened = suggest([record], x, [START] * 4)["action"]
        self.assertIn(widened["budget"], GRID["budget"])
        self.assertIn(8192, GRID["budget"])
        engine_policy(widened)
        engine_policy(default)

    def test_eager_anchor_opens_pack_and_wait_corners(self):
        import os
        from unittest.mock import patch

        from recursinfer.experience import (
            EAGER,
            OUTPUTS,
            START,
            context,
            empty,
            engine_policy,
            panel,
            suggest,
        )

        base = load_policy(Path(__file__).resolve().parents[1] / "examples", "decode_graph")
        x = context(trace(1000040), empty("graph", base)["state"], base)
        record = dict(context=x, action=START, outcome={k: 1.0 for k in OUTPUTS})
        engine_policy(EAGER)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RSI_PANEL_EAGER", None)
            self.assertNotIn(EAGER, panel([START]))
            self.assertNotIn(1, [a["pack"] for a in panel([START])])
        with patch.dict(os.environ, {"RSI_PANEL_EAGER": "1"}):
            self.assertEqual(suggest([record], x, [START] * 4)["action"], EAGER)
            widened = panel([START] * 4 + [EAGER] * 4)
            self.assertNotIn(EAGER, widened)
            self.assertTrue(any(a["pack"] == 1 for a in widened))
            self.assertTrue(any(a["wait"] == 0 for a in widened))
            self.assertTrue(all(engine_policy(a) for a in widened))


class SlotCoalescingTests(unittest.TestCase):
    def setUp(self):
        self.base = load_policy(Path(__file__).resolve().parents[1] / "examples", "decode_graph")
        self.model = Feedback(self.base, False)

    def snap(self, n, **kw):
        row = lambda i: [1100, 1099, 1, 1100, 1, i]
        snap = dict(
            live=[row(i) for i in range(n)],
            pending=[
                [1100, 0, 128, 1100, 0, 9],
                [1100, 0, 128, 1100, 0, 10],
                [1100, 0, 128, 1100, 0, 11],
            ],
            ages=[1, 1, 1],
            slots=16,
            budget=4096,
            cap=47,
            guard=0,
            sizes=[None, 1152, 12288, 12288, 12288, 12288],
            protected=False,
        )
        snap.update(kw)
        return snap

    def test_slot_gate_holds_until_k_slots_are_free(self):
        from recursinfer.experience import SLOT3, START

        held = self.model.decide(self.snap(5), [0], 0, SLOT3)
        self.assertEqual(held["feedback"]["reason"], "slots")
        self.assertTrue(held["feedback"]["hold"])
        self.assertEqual(held["plan"]["admit"], 0)
        self.assertLess(held["feedback"]["free_slots"], 3)

        admitted = self.model.decide(self.snap(4), [0], 0, SLOT3)
        self.assertFalse(admitted["feedback"]["hold"])
        self.assertEqual(admitted["plan"]["admit"], 3)
        self.assertGreaterEqual(admitted["feedback"]["free_slots"], 3)

        # Legacy actions keep the age-window rule (no slot gate, no free_slots field).
        legacy = self.model.decide(self.snap(5), [0], 0, START)
        self.assertIsNone(legacy["feedback"]["free_slots"])
        self.assertNotEqual(legacy["feedback"]["reason"], "slots")

    def test_slot_gate_wait_is_the_age_ceiling_and_zero_removes_it(self):
        from recursinfer.experience import FREE3, SLOT3

        old = self.model.decide(self.snap(5, ages=[20, 20, 20]), [0], 0, SLOT3)
        self.assertTrue(old["feedback"]["hold"])
        aged = self.model.decide(self.snap(5, ages=[30, 1, 1]), [0], 0, SLOT3)
        self.assertFalse(aged["feedback"]["hold"])
        self.assertGreaterEqual(aged["plan"]["admit"], 1)
        # wait=0 closes the ceiling: even a long-waiting, "protected" head keeps coalescing.
        free = self.model.decide(self.snap(5, ages=[300, 1, 1], protected=True), [0], 0, FREE3)
        self.assertTrue(free["feedback"]["hold"])
        self.assertEqual(free["plan"]["admit"], 0)
        self.assertLess(free["feedback"]["free_slots"], 3)

    def test_drain_anchor_waits_for_every_decoder_to_finish(self):
        from recursinfer.experience import BIG_DRAIN, DRAIN

        # 3 decoders left: a=4 would be admitted by optimize but pack=10 keeps the gate open.
        three = self.model.decide(self.snap(3), [0], 0, DRAIN)
        self.assertTrue(three["feedback"]["hold"])
        self.assertEqual(three["plan"]["admit"], 0)
        # No live request left: the gate cannot fire and optimize refills the KV limit.
        idle = self.model.decide(self.snap(0), [0], 0, DRAIN)
        self.assertFalse(idle["feedback"]["hold"])
        self.assertGreaterEqual(idle["plan"]["admit"], 3)
        self.assertEqual(BIG_DRAIN["budget"], 8192)
        self.assertIsNone(idle["feedback"]["tail"])

    def test_budget12_anchor_fits_eight_bulk_prompts_in_one_drain_batch(self):
        import copy
        import os

        from recursinfer.experience import (
            BIG_DRAIN,
            BIG_FREE3,
            DRAIN12,
            DRAIN16,
            GRID,
            OUTPUTS,
            START,
            context,
            empty,
            engine_policy,
            suggest,
        )

        # A calibrated base that predicts ~40 tokens for a 1.1k prompt: peak growth stays inside
        # the 1152-token page (6 blocks per prompt), so 56 blocks hold 8 prompts (8 x 6 = 48 <=
        # cap 55) and only the step budget limits the drain batch.
        base = copy.deepcopy(self.base)
        base["slope"] = 0.04
        base["residuals"] = [[-5.0, 0], [-4.0, 0], [-3.0, 0]]
        model = Feedback(base, False)
        snap = self.snap(0)
        snap.update(
            pending=[[1100, 0, 128, 1100, 0, 9 + i] for i in range(8)],
            ages=[1] * 8,
            cap=55,
            budget=12288,
        )
        old = model.decide(dict(snap, budget=8192), [0], 0, BIG_DRAIN)
        new = model.decide(snap, [0], 0, DRAIN12)
        self.assertEqual(old["plan"]["admit"], 7)
        self.assertEqual(new["plan"]["admit"], 8)
        self.assertEqual(new["plan"]["peak"], 48)
        self.assertEqual(model.decide(snap, [0], 0, DRAIN16)["plan"]["admit"], 8)
        self.assertFalse(new["feedback"]["hold"])
        # 8192-budget anchors keep their budget; only the widenings use 12288 / 16384.
        self.assertEqual(
            (BIG_DRAIN["budget"], DRAIN12["budget"], DRAIN16["budget"]), (8192, 12288, 16384)
        )
        self.assertEqual((DRAIN12["slots"], DRAIN12["pack"], DRAIN12["wait"]), (8, 10, 0))
        self.assertEqual((DRAIN16["slots"], DRAIN16["lookahead"] if "lookahead" in DRAIN16 else 0), (8, 0))
        self.assertIn(12288, GRID["budget"])
        self.assertIn(16384, GRID["budget"])
        for action in (DRAIN12, DRAIN16):
            policy = engine_policy(action)
            self.assertEqual((policy.seqs, policy.budget), (16, action["budget"]))
        # Panel: DRAIN12 -> DRAIN16 -> BIG_DRAIN -> BIG_FREE3 (needs RSI_PANEL_FREE as well).
        x = context(trace(1000040), empty("graph", self.base)["state"], self.base)
        record = dict(context=x, action=START, outcome={k: 1.0 for k in OUTPUTS})
        with patch.dict(os.environ, {"RSI_PANEL_FREE": "1", "RSI_PANEL_BUD12": "1"}):
            self.assertEqual(suggest([record], x, [START] * 4)["action"], DRAIN12)
            more = [START] * 4 + [DRAIN12] * 4
            self.assertEqual(suggest([record], x, more)["action"], DRAIN16)
            more += [DRAIN16] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_DRAIN)
            more += [BIG_DRAIN] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_FREE3)
        with patch.dict(os.environ, {"RSI_PANEL_FREE": "1"}):
            self.assertEqual(suggest([record], x, [START] * 4)["action"], BIG_FREE3)

    def test_k_anchor_panel_interpolates_between_free4_and_drain(self):
        import os

        from recursinfer.experience import (
            BIG_DRAIN,
            BIG_FREE3,
            BIG_FREE6,
            BIG_FREE7,
            GRID,
            OUTPUTS,
            suggest,
        )

        x = context(trace(1000040), empty("graph", self.base)["state"], self.base)
        record = dict(context=x, action=START, outcome={k: 1.0 for k in OUTPUTS})
        with patch.dict(os.environ, {"RSI_PANEL_FREE": "1", "RSI_PANEL_K": "1"}):
            self.assertEqual(suggest([record], x, [START] * 4)["action"], BIG_FREE6)
            more = [START] * 4 + [BIG_FREE6] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_FREE7)
            more += [BIG_FREE7] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_DRAIN)
            more += [BIG_DRAIN] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_FREE3)
        for action in (BIG_FREE6, BIG_FREE7, BIG_DRAIN, BIG_FREE3):
            engine_policy(action)
        self.assertIn(6, GRID["slots"])
        self.assertIn(7, GRID["slots"])
        self.assertEqual((BIG_FREE6["slots"], BIG_FREE6["wait"], BIG_FREE6["budget"]), (6, 0, 8192))
        self.assertEqual((BIG_FREE7["slots"], BIG_FREE7["wait"], BIG_FREE7["budget"]), (7, 0, 8192))
        # One decoder left: free_slots=6 -> k=6 opens, k=7 and DRAIN still wait.
        one = self.model.decide(self.snap(1), [0], 0, BIG_FREE6)
        self.assertFalse(one["feedback"]["hold"])
        self.assertEqual(one["feedback"]["free_slots"], 6)
        self.assertTrue(self.model.decide(self.snap(1), [0], 0, BIG_FREE7)["feedback"]["hold"])
        # Two decoders left: free_slots=5 -> k=6 waits too.
        two = self.model.decide(self.snap(2), [0], 0, BIG_FREE6)
        self.assertTrue(two["feedback"]["hold"])
        self.assertEqual(two["feedback"]["free_slots"], 5)

    def test_predict_anchor_opens_drain_gate_on_short_predicted_tail(self):
        import os

        from recursinfer.experience import BIG_DRAIN, BIG_FREE3, OUTPUTS, PREDICT8, PREDICT24, suggest

        # DRAIN holds with 3 decoders; the snapshot's predicted tail (p50 remaining) is 1 token,
        # so PREDICT opens the same drain gate early (the tail overlaps the next prefill step).
        held = self.model.decide(self.snap(3), [0], 0, BIG_DRAIN)
        self.assertTrue(held["feedback"]["hold"])
        early = self.model.decide(self.snap(3), [0], 0, PREDICT8)
        self.assertFalse(early["feedback"]["hold"])
        self.assertEqual(early["feedback"]["reason"], "predict")
        self.assertEqual(early["feedback"]["tail"], 1)
        self.assertGreaterEqual(early["plan"]["admit"], 1)
        # Long predicted tail (median remaining 128 tokens): the gate stays closed.
        far = self.snap(3, live=[[1100, 1099, 128, 1100, 10, i] for i in range(3)])
        self.assertTrue(self.model.decide(far, [0], 0, PREDICT8)["feedback"]["hold"])
        self.assertTrue(self.model.decide(far, [0], 0, PREDICT24)["feedback"]["hold"])
        self.assertEqual(self.model.decide(far, [0], 0, PREDICT24)["feedback"]["tail"], 128)
        # Near the end (predicted remaining 20 tokens): PREDICT24 opens, PREDICT8 still waits.
        near = self.snap(3, live=[[1100, 1099, 20, 1100, 100, i] for i in range(3)])
        self.assertTrue(self.model.decide(near, [0], 0, PREDICT8)["feedback"]["hold"])
        opened = self.model.decide(near, [0], 0, PREDICT24)
        self.assertFalse(opened["feedback"]["hold"])
        self.assertEqual(opened["feedback"]["reason"], "predict")
        self.assertEqual(opened["feedback"]["tail"], 20)
        for action in (PREDICT8, PREDICT24, BIG_DRAIN):
            engine_policy(action)
        self.assertEqual((PREDICT8["slots"], PREDICT8["lookahead"], PREDICT8["budget"]), (8, 8, 8192))
        self.assertEqual((PREDICT24["slots"], PREDICT24["lookahead"]), (8, 24))
        # Actions without ``lookahead`` keep the plain drain gate (tail stays None).
        self.assertIsNone(held["feedback"]["tail"])
        # Panel: PREDICT8 -> PREDICT24 -> BIG_DRAIN -> BIG_FREE3.
        x = context(trace(1000040), empty("graph", self.base)["state"], self.base)
        record = dict(context=x, action=START, outcome={k: 1.0 for k in OUTPUTS})
        with patch.dict(os.environ, {"RSI_PANEL_FREE": "1", "RSI_PANEL_PREDICT": "1"}):
            self.assertEqual(suggest([record], x, [START] * 4)["action"], PREDICT8)
            more = [START] * 4 + [PREDICT8] * 4
            self.assertEqual(suggest([record], x, more)["action"], PREDICT24)
            more += [PREDICT24] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_DRAIN)
            more += [BIG_DRAIN] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_FREE3)

    def test_free_anchor_panels_and_budget_domain(self):
        import os
        from unittest.mock import patch

        from recursinfer.experience import (
            BIG_DRAIN,
            BIG_FREE2,
            BIG_FREE3,
            BIG_SLOT3,
            OUTPUTS,
            START,
            context,
            empty,
            engine_policy,
            suggest,
        )

        x = context(trace(1000040), empty("graph", self.base)["state"], self.base)
        record = dict(context=x, action=START, outcome={k: 1.0 for k in OUTPUTS})
        with patch.dict(os.environ, {"RSI_PANEL_FREE": "1"}):
            self.assertEqual(suggest([record], x, [START] * 4)["action"], BIG_FREE3)
            more = [START] * 4 + [BIG_FREE3] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_FREE2)
            more += [BIG_FREE2] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_DRAIN)
            more += [BIG_DRAIN] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_SLOT3)
        for action in (BIG_FREE3, BIG_FREE2, BIG_DRAIN, BIG_SLOT3):
            engine_policy(action)
        self.assertEqual(BIG_FREE3["slots"], 3)
        self.assertEqual(BIG_FREE2["slots"], 2)
        self.assertEqual(BIG_DRAIN["slots"], 8)
        self.assertEqual((BIG_DRAIN["pack"], BIG_DRAIN["wait"]), (10, 0))

    def test_sort_anchor_panels(self):
        import os
        from unittest.mock import patch

        from recursinfer.experience import (
            BIG_FREE3,
            OUTPUTS,
            SORT2,
            SORT3,
            SORT_EAGER,
            START,
            context,
            empty,
            engine_policy,
            suggest,
        )

        x = context(trace(1000040), empty("graph", self.base)["state"], self.base)
        record = dict(context=x, action=START, outcome={k: 1.0 for k in OUTPUTS})
        with patch.dict(os.environ, {"RSI_PANEL_FREE": "1", "RSI_PANEL_SORT": "1"}):
            self.assertEqual(suggest([record], x, [START] * 4)["action"], SORT3)
            more = [START] * 4 + [SORT3] * 4
            self.assertEqual(suggest([record], x, more)["action"], SORT2)
            more += [SORT2] * 4
            self.assertEqual(suggest([record], x, more)["action"], SORT_EAGER)
            more += [SORT_EAGER] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_FREE3)
        for action in (SORT3, SORT2, SORT_EAGER):
            engine_policy(action)
            self.assertEqual(action["rank"], "short")
        self.assertEqual((SORT3["slots"], SORT3["wait"], SORT3["budget"]), (3, 0, 8192))
        self.assertEqual((SORT2["slots"], SORT2["budget"]), (2, 8192))
        self.assertEqual((SORT_EAGER["pack"], SORT_EAGER["wait"], SORT_EAGER["budget"]), (1, 0, 8192))
        # Without the SORT gate the FREE panel order is unchanged.
        with patch.dict(os.environ, {"RSI_PANEL_FREE": "1"}):
            self.assertEqual(suggest([record], x, [START] * 4)["action"], BIG_FREE3)

    def test_free4_anchor_panel(self):
        import os
        from unittest.mock import patch

        from recursinfer.experience import (
            BIG_DRAIN,
            BIG_FREE2,
            BIG_FREE3,
            BIG_FREE4,
            OUTPUTS,
            START,
            context,
            empty,
            engine_policy,
            suggest,
        )

        x = context(trace(1000040), empty("graph", self.base)["state"], self.base)
        record = dict(context=x, action=START, outcome={k: 1.0 for k in OUTPUTS})
        with patch.dict(os.environ, {"RSI_PANEL_FREE": "1", "RSI_PANEL_FREE4": "1"}):
            self.assertEqual(suggest([record], x, [START] * 4)["action"], BIG_FREE4)
            more = [START] * 4 + [BIG_FREE4] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_FREE3)
            more += [BIG_FREE3] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_FREE2)
            more += [BIG_FREE2] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_DRAIN)
        for action in (BIG_FREE4, BIG_FREE3, BIG_FREE2, BIG_DRAIN):
            engine_policy(action)
        self.assertEqual((BIG_FREE4["slots"], BIG_FREE4["wait"], BIG_FREE4["budget"]), (4, 0, 8192))
        self.assertIn(4, __import__("recursinfer.experience", fromlist=["GRID"]).GRID["slots"])
        # Without the FREE4 gate the FREE panel order is unchanged (BIG_FREE3 first).
        with patch.dict(os.environ, {"RSI_PANEL_FREE": "1"}):
            self.assertEqual(suggest([record], x, [START] * 4)["action"], BIG_FREE3)

    def test_drain_anchor_confirmation_panel(self):
        import os
        from unittest.mock import patch

        from recursinfer.experience import BIG_DRAIN, OUTPUTS, START, context, empty, suggest

        x = context(trace(1000040), empty("graph", self.base)["state"], self.base)
        record = dict(context=x, action=START, outcome={k: 1.0 for k in OUTPUTS})
        with patch.dict(os.environ, {"RSI_PANEL_DRAIN": "1"}):
            # First block still spends START (empty history), then every panel is BIG_DRAIN only.
            self.assertEqual(suggest([], x, [])["action"], START)
            self.assertEqual(suggest([record], x, [START])["action"], START)
            tried = [START] * 4
            for _ in range(5):
                self.assertEqual(suggest([record], x, tried)["action"], BIG_DRAIN)
                tried = tried + [BIG_DRAIN] * 4
        # Without the flag the DRAIN pin is off (default panel never offers BIG_DRAIN).
        self.assertNotEqual(suggest([record], x, [START] * 4)["action"], BIG_DRAIN)

    def test_slack_rule_releases_due_short_request(self):
        from recursinfer.experience import BIG_FREE3, SLACK3

        pending = [
            [1100, 0, 128, 1100, 0, 9],
            [1100, 0, 128, 1100, 0, 10],
            [100, 0, 64, 100, 0, 11],
        ]
        seen = [0] * 12
        # t=0: the short prompt has 3000 ms of TTFT slack, nobody is due -> gate holds.
        calm = self.model.decide(self.snap(5, pending=pending), seen, 0, SLACK3)
        self.assertFalse(calm["feedback"]["due"])
        self.assertTrue(calm["feedback"]["hold"])
        self.assertEqual(calm["plan"]["admit"], 0)
        # Same state 2 s later: the short prompt's slack is 1000 ms <= 1500 -> due, hold off,
        # and the urgent prompt is ordered ahead of the two bulk prompts.
        late = self.model.decide(self.snap(5, pending=pending), seen, 2_000_000_000, SLACK3)
        self.assertTrue(late["feedback"]["due"])
        self.assertFalse(late["feedback"]["hold"])
        self.assertGreaterEqual(late["plan"]["admit"], 1)
        self.assertEqual(late["order"][0], 2)
        # The bulk prompts alone are never due at 2 s (9000 ms budget).
        bulk = self.model.decide(self.snap(5, pending=pending[:2]), seen, 2_000_000_000, SLACK3)
        self.assertFalse(bulk["feedback"]["due"])
        self.assertTrue(bulk["feedback"]["hold"])
        # Without the slack key the action behaves exactly like BIG_FREE3.
        plain = self.model.decide(self.snap(5, pending=pending), seen, 2_000_000_000, BIG_FREE3)
        self.assertFalse(plain["feedback"]["due"])
        self.assertTrue(plain["feedback"]["hold"])

    def test_slack_anchor_panel(self):
        import os
        from unittest.mock import patch

        from recursinfer.experience import (
            BIG_FREE2,
            BIG_FREE3,
            OUTPUTS,
            SLACK2,
            SLACK3,
            START,
            context,
            empty,
            engine_policy,
            suggest,
        )

        x = context(trace(1000040), empty("graph", self.base)["state"], self.base)
        record = dict(context=x, action=START, outcome={k: 1.0 for k in OUTPUTS})
        with patch.dict(os.environ, {"RSI_PANEL_FREE": "1", "RSI_PANEL_SLACK": "1"}):
            self.assertEqual(suggest([record], x, [START] * 4)["action"], SLACK3)
            more = [START] * 4 + [SLACK3] * 4
            self.assertEqual(suggest([record], x, more)["action"], SLACK2)
            more += [SLACK2] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_FREE3)
            more += [BIG_FREE3] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_FREE2)
        for action in (SLACK3, SLACK2, BIG_FREE3, BIG_FREE2):
            engine_policy(action)
        self.assertEqual((SLACK3["slots"], SLACK3["slack"], SLACK3["budget"]), (3, 1500, 8192))
        self.assertEqual((SLACK2["slots"], SLACK2["slack"]), (2, 1500))

    def test_k5_anchor_panel_and_block_reserve_gate(self):
        import os
        from unittest.mock import patch

        from recursinfer.experience import (
            BIG_DRAIN,
            BIG_FREE3,
            BIG_FREE4,
            BIG_FREE5,
            GRID,
            OUTPUTS,
            SAFE3,
            SAFE4,
            START,
            context,
            empty,
            engine_policy,
            suggest,
        )

        for action in (BIG_FREE5, SAFE3, SAFE4):
            engine_policy(action)
        self.assertIn(5, GRID["slots"])
        self.assertEqual(GRID["kv_reserve"], (0, 3, 6))
        self.assertEqual((BIG_FREE5["slots"], BIG_FREE5["wait"], BIG_FREE5["budget"]), (5, 0, 8192))
        self.assertEqual((SAFE3["slots"], SAFE3["kv_reserve"], SAFE3["budget"]), (3, 6, 8192))
        self.assertEqual((SAFE4["slots"], SAFE4["kv_reserve"]), (4, 6))
        with self.assertRaises(ValueError):
            engine_policy(dict(START, kv_reserve=1))
        # The mock snapshot frees 6 blocks per decoder. k=5 opens with 2 decoders (free_slots
        # 5) and holds with 3 (4). SAFE3 holds with 4 decoders (free_slots 2) where FREE3
        # opens (3); SAFE4 only opens with 2 decoders (4) and holds with 3 (3).
        open5 = self.model.decide(self.snap(2), [0], 0, BIG_FREE5)
        self.assertFalse(open5["feedback"]["hold"])
        self.assertEqual(open5["feedback"]["free_slots"], 5)
        hold5 = self.model.decide(self.snap(3), [0], 0, BIG_FREE5)
        self.assertTrue(hold5["feedback"]["hold"])
        self.assertEqual(hold5["feedback"]["free_slots"], 4)
        self.assertEqual(hold5["plan"]["admit"], 0)
        plain3 = self.model.decide(self.snap(4), [0], 0, BIG_FREE3)
        self.assertFalse(plain3["feedback"]["hold"])
        self.assertEqual(plain3["feedback"]["free_slots"], 3)
        safe3 = self.model.decide(self.snap(4), [0], 0, SAFE3)
        self.assertTrue(safe3["feedback"]["hold"])
        self.assertEqual(safe3["feedback"]["free_slots"], 2)
        self.assertFalse(self.model.decide(self.snap(3), [0], 0, SAFE3)["feedback"]["hold"])
        safe4 = self.model.decide(self.snap(3), [0], 0, SAFE4)
        self.assertTrue(safe4["feedback"]["hold"])
        self.assertEqual(safe4["feedback"]["free_slots"], 3)
        open4 = self.model.decide(self.snap(2), [0], 0, SAFE4)
        self.assertFalse(open4["feedback"]["hold"])
        self.assertEqual(open4["feedback"]["free_slots"], 4)
        # Actions without the key keep the unreserved free_slots (regression).
        self.assertEqual(self.model.decide(self.snap(2), [0], 0, BIG_FREE4)["feedback"]["free_slots"], 5)
        # Panels: K5 fills the k=5 gap; KV prices the 6-block reserve at k=4 / k=3.
        x = context(trace(1000040), empty("graph", self.base)["state"], self.base)
        record = dict(context=x, action=START, outcome={k: 1.0 for k in OUTPUTS})
        with patch.dict(os.environ, {"RSI_PANEL_FREE": "1", "RSI_PANEL_K5": "1"}):
            self.assertEqual(suggest([record], x, [START] * 4)["action"], BIG_FREE5)
            more = [START] * 4 + [BIG_FREE5] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_FREE4)
            more += [BIG_FREE4] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_DRAIN)
            more += [BIG_DRAIN] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_FREE3)
        with patch.dict(os.environ, {"RSI_PANEL_FREE": "1", "RSI_PANEL_KV": "1"}):
            self.assertEqual(suggest([record], x, [START] * 4)["action"], SAFE4)
            more = [START] * 4 + [SAFE4] * 4
            self.assertEqual(suggest([record], x, more)["action"], SAFE3)
            more += [SAFE3] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_DRAIN)
            more += [BIG_DRAIN] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_FREE3)
        # Without the new flags the FREE panel order is unchanged (BIG_FREE3 first).
        with patch.dict(os.environ, {"RSI_PANEL_FREE": "1"}):
            self.assertEqual(suggest([record], x, [START] * 4)["action"], BIG_FREE3)

    def test_wisp_lst_urgency_threshold_and_panels(self):
        import os
        from unittest.mock import patch

        from recursinfer.experience import (
            BIG_DRAIN,
            BIG_FREE2,
            BIG_FREE3,
            GRID,
            OUTPUTS,
            SLACK3,
            START,
            URG2,
            URG2T,
            URG3,
            URG3T,
            context,
            empty,
            engine_policy,
            suggest,
        )

        # Same mix as the 4F slack test: two bulk prompts (9000 ms SLO) + one short prompt
        # (tag 11, 100 < 300 tokens -> 3000 ms SLO) arriving at t=0.
        pending = [
            [1100, 0, 128, 1100, 0, 9],
            [1100, 0, 128, 1100, 0, 10],
            [100, 0, 64, 100, 0, 11],
        ]
        seen = [0] * 12
        for action in (URG3, URG2, URG3T, URG2T):
            engine_policy(action)
        self.assertEqual(GRID["slack_due"], (0, 275, 500))
        self.assertEqual((URG3["slots"], URG3["slack_due"], URG3["budget"]), (3, 500, 8192))
        self.assertEqual((URG2["slots"], URG2["slack_due"]), (2, 500))
        self.assertEqual((URG3T["slots"], URG3T["slack_due"]), (3, 275))
        self.assertEqual((URG2T["slots"], URG2T["slack_due"]), (2, 275))
        self.assertNotIn("slack", URG3)
        with self.assertRaises(ValueError):
            engine_policy(dict(START, slack_due=1500))
        # t=0: the short prompt has 3000 ms of TTFT budget -> nobody is due, the k=3 gate holds.
        calm = self.model.decide(self.snap(5, pending=pending), seen, 0, URG3)
        self.assertFalse(calm["feedback"]["due"])
        self.assertTrue(calm["feedback"]["hold"])
        self.assertEqual(calm["feedback"]["due_ms"], 500)
        # t=2.0 s (1000 ms budget left): 4F's 1500 ms SLACK3 already releases the prompt, the
        # WISP guards (500 / 275 ms) do not -> the slot gate still holds.
        early = self.model.decide(self.snap(5, pending=pending), seen, 2_000_000_000, SLACK3)
        self.assertTrue(early["feedback"]["due"])
        self.assertFalse(early["feedback"]["hold"])
        for action in (URG3, URG3T):
            held = self.model.decide(self.snap(5, pending=pending), seen, 2_000_000_000, action)
            self.assertFalse(held["feedback"]["due"])
            self.assertTrue(held["feedback"]["hold"])
            self.assertEqual(held["plan"]["admit"], 0)
        # t=2.6 s (400 ms left): the 500 ms guard fires -> hold off, EDF order puts the short
        # prompt first; the 275 ms guard still waits.
        fire = self.model.decide(self.snap(5, pending=pending), seen, 2_600_000_000, URG3)
        self.assertTrue(fire["feedback"]["due"])
        self.assertFalse(fire["feedback"]["hold"])
        self.assertEqual(fire["order"][0], 2)
        self.assertGreaterEqual(fire["plan"]["admit"], 1)
        tight = self.model.decide(self.snap(5, pending=pending), seen, 2_600_000_000, URG3T)
        self.assertFalse(tight["feedback"]["due"])
        self.assertTrue(tight["feedback"]["hold"])
        # t=2.75 s (250 ms left): the 275 ms guard fires too.
        last = self.model.decide(self.snap(5, pending=pending), seen, 2_750_000_000, URG3T)
        self.assertTrue(last["feedback"]["due"])
        self.assertFalse(last["feedback"]["hold"])
        self.assertEqual(last["order"][0], 2)
        # k=2 gate at 6 decoders (one free slot < 2): same threshold behaviour per guard.
        calm2 = self.model.decide(self.snap(6, pending=pending), seen, 0, URG2)
        self.assertFalse(calm2["feedback"]["due"])
        self.assertTrue(calm2["feedback"]["hold"])
        self.assertEqual(calm2["feedback"]["free_slots"], 1)
        fire2 = self.model.decide(self.snap(6, pending=pending), seen, 2_600_000_000, URG2)
        self.assertTrue(fire2["feedback"]["due"])
        self.assertFalse(fire2["feedback"]["hold"])
        calm2t = self.model.decide(self.snap(6, pending=pending), seen, 2_600_000_000, URG2T)
        self.assertFalse(calm2t["feedback"]["due"])
        self.assertTrue(calm2t["feedback"]["hold"])
        # Regression: without slack_due / slack the action is plain BIG_FREE3 / BIG_FREE2.
        plain = self.model.decide(self.snap(5, pending=pending), seen, 2_000_000_000, BIG_FREE3)
        self.assertFalse(plain["feedback"]["due"])
        self.assertEqual(plain["feedback"]["due_ms"], 0)
        plain2 = self.model.decide(self.snap(6), [0], 0, BIG_FREE2)
        self.assertEqual(plain2["feedback"]["reason"], "slots")
        self.assertTrue(plain2["feedback"]["hold"])
        # Panels: URG -> 500 ms guards; URGT -> 275 ms guards; both fall back to DRAIN/FREE3.
        x = context(trace(1000040), empty("graph", self.base)["state"], self.base)
        record = dict(context=x, action=START, outcome={k: 1.0 for k in OUTPUTS})
        with patch.dict(os.environ, {"RSI_PANEL_FREE": "1", "RSI_PANEL_URG": "1"}):
            self.assertEqual(suggest([record], x, [START] * 4)["action"], URG3)
            more = [START] * 4 + [URG3] * 4
            self.assertEqual(suggest([record], x, more)["action"], URG2)
            more += [URG2] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_DRAIN)
            more += [BIG_DRAIN] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_FREE3)
        with patch.dict(os.environ, {"RSI_PANEL_FREE": "1", "RSI_PANEL_URGT": "1"}):
            self.assertEqual(suggest([record], x, [START] * 4)["action"], URG3T)
            more = [START] * 4 + [URG3T] * 4
            self.assertEqual(suggest([record], x, more)["action"], URG2T)
            more += [URG2T] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_DRAIN)
            more += [BIG_DRAIN] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_FREE3)
        # Without the new flags the FREE panel order is unchanged (BIG_FREE3 first).
        with patch.dict(os.environ, {"RSI_PANEL_FREE": "1"}):
            self.assertEqual(suggest([record], x, [START] * 4)["action"], BIG_FREE3)

    def test_promote_band_order_and_panels(self):
        import os
        from unittest.mock import patch

        from recursinfer.experience import (
            BIG_DRAIN,
            BIG_FREE2,
            BIG_FREE3,
            GRID,
            OUTPUTS,
            PRO2,
            PRO2T,
            PRO3,
            PRO3T,
            START,
            URG2,
            context,
            empty,
            engine_policy,
            suggest,
        )

        # Three pending prompts: j0 bulk tag 9 (arrival 0 -> 9000 ms SLO), j1 short tag 10
        # (arrival 0.3 s -> deadline 3.3 s) and j2 short tag 11 (arrival 0 -> deadline 3.0 s).
        # At now = 2.9 s the short slacks are 400 ms (j1) and 100 ms (j2), the bulk prompt
        # still has 6100 ms.  Base FIFO order is [0, 1, 2].
        pending = [
            [1100, 0, 128, 1100, 0, 9],
            [100, 0, 64, 100, 0, 10],
            [100, 0, 64, 100, 0, 11],
        ]
        seen = [0] * 12
        seen[10] = 300_000_000
        now = 2_900_000_000
        for action in (PRO3, PRO2, PRO3T, PRO2T):
            engine_policy(action)
        self.assertEqual(GRID["promote"], (0, 1, 2))
        self.assertEqual((PRO3["slots"], PRO3["promote"], PRO3["budget"]), (3, 1, 8192))
        self.assertEqual((PRO2["slots"], PRO2["promote"]), (2, 1))
        self.assertEqual((PRO3T["slots"], PRO3T["promote"]), (3, 2))
        self.assertEqual((PRO2T["slots"], PRO2T["promote"]), (2, 2))
        self.assertNotIn("slack_due", PRO3)
        with self.assertRaises(ValueError):
            engine_policy(dict(START, promote=3))
        # Plain gate: FIFO order, nobody due, no promotion recorded.
        plain = self.model.decide(self.snap(2, pending=pending), seen, now, BIG_FREE3)
        self.assertFalse(plain["feedback"]["hold"])
        self.assertEqual(plain["feedback"]["promote"], 0)
        self.assertEqual(plain["order"], [0, 1, 2])
        # promote=1 (bands 500 / 1500 ms): 400 ms and 100 ms are both in the front band, so the
        # stable promotion keeps their FIFO order (j1 then j2) and pushes the bulk prompt back.
        two = self.model.decide(self.snap(2, pending=pending), seen, now, PRO3)
        self.assertFalse(two["feedback"]["due"])
        self.assertFalse(two["feedback"]["hold"])
        self.assertEqual(two["feedback"]["promote"], 1)
        self.assertEqual(two["order"], [1, 2, 0])
        # promote=2 (bands 275 / 500 / 1500 ms): 100 ms is band 0 and 400 ms band 1 -> j2 jumps
        # ahead of j1; the bulk prompt stays last.
        three = self.model.decide(self.snap(2, pending=pending), seen, now, PRO3T)
        self.assertFalse(three["feedback"]["hold"])
        self.assertEqual(three["feedback"]["promote"], 2)
        self.assertEqual(three["order"], [2, 1, 0])
        # The ladder never touches the hold rule: at 6 decoders (one free slot) the k=2 gate
        # keeps holding even though j1 is 400 ms from its deadline, while 4R's slack_due=500
        # (URG2) releases the same state because the prompt is due.
        calm2 = self.model.decide(self.snap(6, pending=pending), seen, now, PRO2)
        self.assertTrue(calm2["feedback"]["hold"])
        self.assertFalse(calm2["feedback"]["due"])
        self.assertEqual(calm2["plan"]["admit"], 0)
        fired = self.model.decide(self.snap(6, pending=pending), seen, now, URG2)
        self.assertTrue(fired["feedback"]["due"])
        self.assertFalse(fired["feedback"]["hold"])
        # Three-band k=2 anchor orders the same way once the gate is open.
        open2 = self.model.decide(self.snap(2, pending=pending), seen, now, PRO2T)
        self.assertFalse(open2["feedback"]["hold"])
        self.assertEqual(open2["order"], [2, 1, 0])
        # Panels: PRO -> two bands; PROT -> three bands; both fall back to DRAIN / FREE3; the
        # default FREE panel order is unchanged without the new flags.
        x = context(trace(1000040), empty("graph", self.base)["state"], self.base)
        record = dict(context=x, action=START, outcome={k: 1.0 for k in OUTPUTS})
        with patch.dict(os.environ, {"RSI_PANEL_FREE": "1", "RSI_PANEL_PRO": "1"}):
            self.assertEqual(suggest([record], x, [START] * 4)["action"], PRO3)
            more = [START] * 4 + [PRO3] * 4
            self.assertEqual(suggest([record], x, more)["action"], PRO2)
            more += [PRO2] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_DRAIN)
            more += [BIG_DRAIN] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_FREE3)
        with patch.dict(os.environ, {"RSI_PANEL_FREE": "1", "RSI_PANEL_PROT": "1"}):
            self.assertEqual(suggest([record], x, [START] * 4)["action"], PRO3T)
            more = [START] * 4 + [PRO3T] * 4
            self.assertEqual(suggest([record], x, more)["action"], PRO2T)
            more += [PRO2T] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_DRAIN)
            more += [BIG_DRAIN] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_FREE3)
        with patch.dict(os.environ, {"RSI_PANEL_FREE": "1"}):
            self.assertEqual(suggest([record], x, [START] * 4)["action"], BIG_FREE3)

    def test_slot_anchor_panels_and_budget_domain(self):
        import os
        from unittest.mock import patch

        from recursinfer.experience import (
            BIG,
            BIG_SLOT3,
            OUTPUTS,
            SLOT3,
            START,
            context,
            empty,
            engine_policy,
            suggest,
        )

        x = context(trace(1000040), empty("graph", self.base)["state"], self.base)
        record = dict(context=x, action=START, outcome={k: 1.0 for k in OUTPUTS})
        with patch.dict(os.environ, {"RSI_PANEL_SLOT": "1"}):
            self.assertEqual(suggest([record], x, [START] * 4)["action"], SLOT3)
            self.assertEqual(suggest([record], x, [START] * 4 + [SLOT3] * 4)["action"], BIG)
            more = [START] * 4 + [SLOT3] * 4 + [BIG] * 4
            self.assertEqual(suggest([record], x, more)["action"], BIG_SLOT3)
        for action in (SLOT3, BIG, BIG_SLOT3):
            engine_policy(action)
        self.assertEqual(BIG["budget"], 8192)
        self.assertEqual(BIG_SLOT3["slots"], 3)
        with self.assertRaises(ValueError):
            # k=5 joined the grid in round 4Q; 1 is still outside the action domain.
            engine_policy(dict(START, slots=1))
        with self.assertRaises(ValueError):
            engine_policy(dict(START, budget=32768))


class MergedStateTests(unittest.TestCase):
    def test_ranks_share_one_feedback_snapshot(self):
        from recursinfer.experience_trial import merged_state

        a = dict(rows=[[1.0, 0]], ticks={"pure": [1.0], "mixed": [2.0]})
        b = dict(rows=[[2.0, 1]], ticks={"pure": [3.0], "mixed": [4.0]})
        self.assertEqual(merged_state([a]), a)
        merged = merged_state([a, b])
        self.assertEqual(
            merged,
            dict(rows=[[1.0, 0], [2.0, 1]], ticks={"pure": [1.0, 3.0], "mixed": [2.0, 4.0]}),
        )
        base = load_policy(Path(__file__).resolve().parents[1] / "examples", "decode_graph")
        Feedback.restore(base, merged, True)
