from unittest import TestCase

from recursinfer.level2.kv.controller import KVPrefixController
from recursinfer.level2.kv.telemetry import KVTelemetryTracker, LESMissReader, kv_context_features


class KVTelemetryTests(TestCase):
    def test_kv_context_features_are_bounded(self):
        vec = kv_context_features(
            utilization=0.92,
            prompt_tokens=10000,
            cached_tokens=4500,
            pressure="critical",
            preemptions=0,
            checkpoints_paused=5,
            checkpoint_decisions=20,
        )
        self.assertEqual(vec, [0.92, 0.45, 0.55, 1.0, 0.25, 0.0])
        for v in vec:
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, 1.0)
        with self.assertRaises(ValueError):
            kv_context_features(0.5, 100, 50, pressure="unknown")

    def test_tracker_integrates_with_controller_snapshot(self):
        ctrl = KVPrefixController(instant_min=768, low_min=512, base_low_hits=3)
        tracker = KVTelemetryTracker()
        ctrl.on_step(100, 1000)  # 90% critical
        ctrl.should_checkpoint(list(range(1024)), 768, request_id="r1", now=1.0)
        tracker.record_step(0.90, preemptions=0)
        tracker.record_request(2432, cached_tokens=2304)
        out = tracker.summarize(ctrl.snapshot())
        self.assertEqual(out["preemptions"], 0)
        self.assertEqual(out["pressure"], "critical")
        self.assertEqual(out["features"][3], 1.0)  # critical
        self.assertEqual(out["features"][4], 1.0)  # 1/1 paused
        self.assertEqual(out["features"][5], 0.0)  # 0 preemptions


    def test_les_miss_reader_feed_and_staleness(self):
        reader = LESMissReader(instance_id=None, stale_s=1.0)
        self.assertEqual(reader.read(now=10.0), 0.0)
        reader.feed(0.22, now=10.0)
        self.assertAlmostEqual(reader.read(now=10.5), 0.22)
        # After stale_s expires, miss rate decays back to 0.0
        self.assertEqual(reader.read(now=11.5), 0.0)
        reader.close()
