"""Shape-bucketed native/early graph registry for decode replay.

The registry owns only graph handles and selection metadata.  It does not
capture graphs, mutate device buffers, or change stream dependencies.  The
model runner remains responsible for preparing the selected bucket's input
buffers before replay.
"""

from dataclasses import dataclass
from typing import Any, Iterable

from ...records import check


@dataclass(frozen=True)
class GraphKey:
    """The static shape identity used by a decode graph."""

    bucket: int
    query_len: int = 1


@dataclass(frozen=True)
class GraphHandle:
    """An opaque captured graph and the shape it accepts."""

    key: GraphKey
    variant: str
    graph: Any


@dataclass(frozen=True)
class GraphSelection:
    """A decision made at a decode-step boundary."""

    requested: int
    key: GraphKey | None
    variant: str
    graph: Any | None
    padding: int
    use_graph: bool
    reason: str


class GraphRegistry:
    """Manage pre-captured graph variants for fixed decode shape buckets.

    A request count is mapped to the smallest configured bucket that covers
    it.  The caller updates the corresponding static input buffers and then
    replays the returned handle.  Unsupported shapes return a native fallback
    with ``use_graph=False`` instead of capturing on the request path.
    """

    def __init__(
        self,
        buckets: Iterable[int],
        *,
        variants: Iterable[str] = ("native", "early"),
        native_variant: str = "native",
    ) -> None:
        values = tuple(sorted(set(buckets)))
        check(values and all(type(x) is int and x > 0 for x in values), "Invalid graph buckets")
        names = tuple(dict.fromkeys(variants))
        check(names and all(isinstance(x, str) and x for x in names), "Invalid graph variants")
        check(native_variant in names, "Native variant is not registered")
        self.buckets = values
        self.variants = names
        self.native_variant = native_variant
        self._graphs: dict[tuple[GraphKey, str], GraphHandle] = {}

    def capture_plan(self, *, query_len: int = 1) -> tuple[tuple[GraphKey, str], ...]:
        """Return the startup capture plan in deterministic order."""
        check(type(query_len) is int and query_len > 0, "Invalid query length")
        return tuple((GraphKey(bucket, query_len), variant) for bucket in self.buckets for variant in self.variants)

    def register(self, bucket: int, variant: str, graph: Any, *, query_len: int = 1) -> GraphHandle:
        """Register one already-captured graph handle."""
        key = GraphKey(bucket, query_len)
        check(bucket in self.buckets, "Unknown graph bucket")
        check(variant in self.variants, "Unknown graph variant")
        check(type(query_len) is int and query_len > 0, "Invalid query length")
        check(graph is not None, "Missing graph handle")
        handle = GraphHandle(key, variant, graph)
        self._graphs[(key, variant)] = handle
        return handle

    def ready(self, bucket: int, variant: str, *, query_len: int = 1) -> bool:
        return (GraphKey(bucket, query_len), variant) in self._graphs

    def ready_variants(self, bucket: int, *, query_len: int = 1) -> tuple[str, ...]:
        key = GraphKey(bucket, query_len)
        return tuple(v for v in self.variants if (key, v) in self._graphs)

    def select(
        self,
        requested: int,
        *,
        query_len: int = 1,
        preferred: str = "native",
        at_step_boundary: bool = True,
    ) -> GraphSelection:
        """Select a graph without creating or mutating one.

        ``preferred`` is used when that variant is ready.  Native is selected
        when early is unavailable.  A batch larger than the largest bucket or
        a missing native graph uses the native eager fallback.
        """
        check(type(requested) is int and requested > 0, "Invalid request count")
        check(type(query_len) is int and query_len > 0, "Invalid query length")
        check(preferred in self.variants, "Unknown preferred variant")
        check(at_step_boundary, "Graph selection must happen at a step boundary")
        bucket = next((x for x in self.buckets if x >= requested), None)
        if bucket is None:
            return GraphSelection(requested, None, self.native_variant, None, 0, False, "unsupported_batch")
        key = GraphKey(bucket, query_len)
        variant = preferred if self.ready(bucket, preferred, query_len=query_len) else self.native_variant
        if not self.ready(bucket, variant, query_len=query_len):
            return GraphSelection(requested, key, self.native_variant, None, bucket - requested, False, "native_unready")
        reason = "selected" if variant == preferred else "preferred_unready"
        return GraphSelection(
            requested,
            key,
            variant,
            self._graphs[(key, variant)].graph,
            bucket - requested,
            True,
            reason,
        )

    def snapshot(self) -> dict[str, object]:
        """Return serializable readiness metadata for logs and manifests."""
        ready = {
            f"{key.bucket}:{key.query_len}:{variant}": True
            for key, variant in self._graphs
        }
        return {
            "buckets": list(self.buckets),
            "variants": list(self.variants),
            "native_variant": self.native_variant,
            "ready": ready,
        }
