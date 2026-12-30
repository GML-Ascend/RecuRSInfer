"""Normalized L2-KV telemetry and RSI context feature builder for downstream learning."""

from ...records import check

_PRESSURE_SCORE = {"normal": 0.0, "elevated": 0.5, "critical": 1.0}


def kv_context_features(
    utilization,
    prompt_tokens,
    cached_tokens,
    pressure="normal",
    preemptions=0,
    checkpoints_paused=0,
    checkpoint_decisions=0,
):
    """Build a bounded [0, 1] 6-feature KV health vector for GP/RSI context encoding.

    Features:
      0. utilization: live KV pool utilization ratio in [0, 1]
      1. hit_ratio: prefix cache hit ratio (`cached_tokens / prompt_tokens`) in [0, 1]
      2. effective_prefill_ratio: uncached prefill fraction (`1 - hit_ratio`) in [0, 1]
      3. pressure_level: discrete pressure tier (`normal=0.0, elevated=0.5, critical=1.0`)
      4. pause_ratio: fraction of sub-block checkpoint requests paused under high pressure
      5. preemption_risk: `1.0` if any preemption occurred in the wave, else `0.0`
    """
    check(pressure in _PRESSURE_SCORE, "pressure tier")
    util = max(0.0, min(1.0, float(utilization)))
    hit_ratio = (
        max(0.0, min(1.0, float(cached_tokens) / float(prompt_tokens)))
        if prompt_tokens > 0
        else 0.0
    )
    eff_prefill = round(1.0 - hit_ratio, 6)
    pause_ratio = (
        max(0.0, min(1.0, float(checkpoints_paused) / float(checkpoint_decisions)))
        if checkpoint_decisions > 0
        else 0.0
    )
    return [
        round(util, 6),
        round(hit_ratio, 6),
        eff_prefill,
        _PRESSURE_SCORE[pressure],
        round(pause_ratio, 6),
        1.0 if preemptions > 0 else 0.0,
    ]


class KVTelemetryTracker:
    """Wave-level accumulator converting controller snapshots + request counts into RSI features."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.prompt_tokens = 0
        self.cached_tokens = 0
        self.peak_utilization = 0.0
        self.preemptions = 0
        self.requests = 0

    def record_request(self, prompt_tokens, cached_tokens=0):
        self.prompt_tokens += max(0, int(prompt_tokens))
        self.cached_tokens += max(0, int(cached_tokens))
        self.requests += 1

    def record_step(self, utilization, preemptions=0):
        u = max(0.0, min(1.0, float(utilization)))
        if u > self.peak_utilization:
            self.peak_utilization = u
        self.preemptions = max(self.preemptions, max(0, int(preemptions)))

    def summarize(self, controller_snapshot=None):
        snap = controller_snapshot or {}
        gate_stats = snap.get("gate_stats") or {}
        paused = int(snap.get("checkpoints_paused", 0))
        decisions = paused + sum(int(v) for v in gate_stats.values())
        pressure = snap.get("pressure", "normal")
        features = kv_context_features(
            utilization=self.peak_utilization,
            prompt_tokens=self.prompt_tokens,
            cached_tokens=self.cached_tokens,
            pressure=pressure,
            preemptions=self.preemptions,
            checkpoints_paused=paused,
            checkpoint_decisions=decisions,
        )
        return {
            "requests": self.requests,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "peak_utilization": round(self.peak_utilization, 4),
            "preemptions": self.preemptions,
            "pressure": pressure,
            "features": features,
        }


import socket
import time


class LESMissReader:
    """Non-blocking listener for live LES expert_miss_rate from vllm-ascend#4 (`pressure.py`).

    Listens on the Linux abstract Unix DGRAM endpoint `\0vllm-tiered-{instance_id}` where
    `MissReporter` publishes 1-byte quantized miss rates (`round(255 * rate)`). Falls back
    safely to `0.0` when unbound, stale (> `stale_s`), or running on non-Linux hosts.
    """

    def __init__(self, instance_id=None, stale_s=1.0):
        check(stale_s > 0, "stale_s")
        self.instance_id = instance_id
        self.stale_s = float(stale_s)
        self.sock = None
        self.rate = 0.0
        self.last_update = 0.0
        self.samples = 0
        if instance_id is not None and hasattr(socket, "AF_UNIX"):
            try:
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
                sock.setblocking(False)
                sock.bind(f"\0vllm-tiered-{instance_id}")
                self.sock = sock
            except OSError:
                self.sock = None

    def feed(self, rate, now=None):
        """Inject a miss rate sample directly (useful for offline replay and unit tests)."""
        ts = time.monotonic() if now is None else float(now)
        self.rate = max(0.0, min(1.0, float(rate)))
        self.last_update = ts
        self.samples += 1
        return self.rate

    def read(self, now=None):
        """Drain pending DGRAM updates and return the current live expert_miss_rate in [0, 1]."""
        ts = time.monotonic() if now is None else float(now)
        if self.sock is not None:
            for _ in range(16):
                try:
                    msg = self.sock.recv(1)
                except (BlockingIOError, OSError):
                    break
                if msg:
                    self.rate = msg[0] / 255.0
                    self.last_update = ts
                    self.samples += 1
        if self.samples == 0 or (ts - self.last_update) > self.stale_s:
            return 0.0
        return round(self.rate, 4)

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None
