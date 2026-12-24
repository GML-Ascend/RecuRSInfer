"""Submit a step on caller-owned NPU streams. No runtime imports on the offline path."""

from ...records import check
from .schedule import Executor


class DeviceExecutor:
    """Use independent events per step and retain failed events until the engine drains."""

    def __init__(self, streams, *, runtime=None):
        if runtime is None:
            from torch_npu import npu as runtime
        self.runtime = runtime
        self.streams = dict(streams)
        check("main" in self.streams, "Missing main stream")
        check(len(set(self.streams.values())) == len(self.streams), "Duplicate stream")
        check(len({s.device for s in self.streams.values()}) == 1, "Different devices")
        self.executor = Executor(self.streams)
        self.pending = None

    def step(self, tasks, operations):
        """Return the event handles. Callers keep step tensors alive through the join."""
        check(self.pending is None, "Synchronize before resuming")
        tasks = tuple(tasks)
        check(all(callable(operations.get(t.name)) for t in tasks), "Missing operation")
        events = {}

        def submit(action):
            lane = self.streams[action.stream]
            if action.kind == "run":
                with self.runtime.stream(lane):
                    operations[action.name]()
            elif action.kind == "record":
                event = self.runtime.Event()
                events[action.name] = event
                event.record(lane)
            else:
                lane.wait_event(events[action.name])

        try:
            self.executor.step(tasks, submit)
        except BaseException:
            if self.executor.blocked:
                self.pending = events
            raise
        return events

    def recover(self):
        """Call at a safe boundary after resolving any collective failure across ranks."""
        self.executor.recover(self._drain)
        self.pending = None

    def _drain(self):
        for stream in self.streams.values():
            stream.synchronize()
