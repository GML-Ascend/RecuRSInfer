"""Compile dependencies into actions on existing streams, without owning device resources."""

from dataclasses import dataclass
from graphlib import TopologicalSorter

from ...records import check


@dataclass(frozen=True)
class Task:
    name: str
    depends: tuple = ()
    stream: str = "main"


@dataclass(frozen=True)
class Action:
    kind: str
    stream: str
    name: str


def plan(tasks, streams=("main",)):
    """Return a complete schedule before dispatching the first device action."""
    tasks = tuple(tasks)
    available = set(streams)
    check("main" in available, "Missing main stream")
    graph = {t.name: t.depends for t in tasks}
    check(
        len(graph) == len(tasks) and all(t.name and t.stream for t in tasks), "Invalid task names"
    )
    check(all(dep in graph for t in tasks for dep in t.depends), "Unknown dependency")
    order = tuple(TopologicalSorter(graph).static_order())
    parallel = all(t.stream in available for t in tasks)
    lanes = {t.name: t.stream if parallel else "main" for t in tasks}
    auxiliary = sorted(set(lanes.values()) - {"main"})
    transfers = {dep for name in order for dep in graph[name] if lanes[dep] != lanes[name]}
    actions = []
    if auxiliary:
        actions.append(Action("record", "main", "inputs"))
        actions.extend(Action("wait", s, "inputs") for s in auxiliary)
    for name in order:
        stream = lanes[name]
        for dep in graph[name]:
            if lanes[dep] != stream:
                actions.append(Action("wait", stream, "done:" + dep))
        actions.append(Action("run", stream, name))
        if name in transfers:
            actions.append(Action("record", stream, "done:" + name))
    for stream in auxiliary:
        actions.append(Action("record", stream, "join:" + stream))
        actions.append(Action("wait", "main", "join:" + stream))
    return tuple(actions)


class Executor:
    """One serialized controller per engine. Never retry a partially submitted step."""

    def __init__(self, streams):
        self.streams = tuple(streams)
        self.blocked = False

    def step(self, tasks, submit):
        check(not self.blocked, "Synchronize before resuming")
        actions = plan(tasks, self.streams)
        self.blocked = True
        for action in actions:
            submit(action)
        self.blocked = False
        return actions

    def recover(self, synchronize):
        """The engine drains outstanding work and handles the failed request separately."""
        check(self.blocked, "No failed step")
        synchronize()
        self.streams = ("main",)
        self.blocked = False
