"""Timing helpers that distinguish device events from host control time."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator


@dataclass(frozen=True)
class Timing:
    elapsed_us: float
    source: str
    synchronized: bool


class DeviceTimer:
    """Use torch.npu Events when available, otherwise expose host timing clearly."""

    def __init__(self) -> None:
        self._start = None
        self._end = None
        self._event = None
        try:
            import torch
            npu = getattr(torch, "npu", None)
            if npu is not None and hasattr(npu, "Event") and npu.is_available():
                self._event = (npu.Event(enable_timing=True), npu.Event(enable_timing=True))
        except Exception:
            self._event = None

    def start(self) -> None:
        if self._event:
            self._event[0].record()
        else:
            self._start = time.perf_counter_ns()

    def stop(self) -> Timing:
        if self._event:
            self._event[1].record()
            self._event[1].synchronize()
            return Timing(float(self._event[0].elapsed_time(self._event[1])) * 1000, "torch_npu_event", True)
        self._end = time.perf_counter_ns()
        return Timing((self._end - self._start) / 1000.0, "host_perf_counter", False)

    @contextmanager
    def measure(self) -> Iterator[dict[str, Timing]]:
        self.start()
        result: dict[str, Timing] = {}
        try:
            yield result
        finally:
            result["elapsed"] = self.stop()
