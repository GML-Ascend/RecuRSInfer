from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from recursinfer.level2.kv.experience_bank import KVExperienceBank
from recursinfer.level2.kv.policy_space import KVPolicy


class KVExperienceBankTests(TestCase):
    def test_learning_recommendation_and_incumbent_adoption(self):
        bank = KVExperienceBank()
        ctx = [0.40, 0.72, 0.28, 0.0, 0.0, 0.0]
        base = {"tok_s": 102.45, "goodput": 3.172, "ttft_p95_ms": 1556.05, "correct": 190}

        pol_win = KVPolicy(enable_prefix_mode=True, enable_subblock_checkpoint=True, watermark_mode="dynamic")
        pol_bad = KVPolicy(enable_prefix_mode=True, enable_subblock_checkpoint=False, watermark_mode="off")
        pol_new = KVPolicy(enable_prefix_mode=True, enable_subblock_checkpoint=True, watermark_mode="full_guard")

        rec1 = bank.add_trial(
            ctx,
            pol_win,
            {"tok_s": 147.65, "goodput": 4.527, "ttft_p95_ms": 1500.0, "correct": 190, "preemptions": 0},
            base,
        )
        self.assertTrue(bank.adopt_if_better(rec1))

        # A preempting candidate scores 0.0 and must NOT replace the incumbent.
        rec2 = bank.add_trial(
            ctx,
            pol_bad,
            {"tok_s": 160.0, "goodput": 5.0, "ttft_p95_ms": 1400.0, "correct": 190, "preemptions": 1},
            base,
        )
        self.assertFalse(bank.adopt_if_better(rec2))
        self.assertEqual(bank.incumbent["policy"]["watermark_mode"], "dynamic")

        # Recommender should rank pol_win ahead of failed pol_bad.
        best, ranked = bank.recommend(ctx, [pol_bad, pol_win, pol_new])
        self.assertNotEqual(best["policy"], pol_bad)
        scores = {r["policy"]: r["ucb"] for r in ranked}
        self.assertGreater(scores[pol_win], scores[pol_bad])

        # Round-trip persistence
        with TemporaryDirectory() as td:
            p = Path(td) / "kv_exp.json"
            bank.save(p)
            loaded = KVExperienceBank.load(p)
            self.assertEqual(len(loaded.records), 2)
            self.assertEqual(loaded.incumbent["score"], bank.incumbent["score"])
