"""Causal, event-driven feedback for KV lifetime and decode batching."""

from collections import deque
from functools import lru_cache
from statistics import median

from ...level1.kv.layout import blocks, shared_prefix_savings
from ...replay import digest
from ..kv.capacity import peak_blocks
from ..kv.forecast import remaining
from .admission import _cached_for, _pending_uncached_tokens, _projected_peak, optimize
from .hybrid_guard import to_group_specs
from .prefix_tree import cluster_by_prefix_affinity

try:
    from ..kv.forecast import tail_guarded_remaining as _tail_guarded_remaining
except ImportError:

    def _tail_guarded_remaining(slope, residuals, prompt, done, limit, fallback_horizon=256):
        mid, upper, support = remaining(slope, residuals, prompt, done, limit)
        if support > 0:
            return mid, upper, support
        cap = max(1, limit - done)
        return min(cap, max(1, fallback_horizon // 2)), min(cap, max(1, fallback_horizon)), 0

WINDOW = 80
TIMINGS = 31
AGE = 22
# Slack rule: a request whose remaining TTFT budget (arrival + SLO TTFT - now) drops below
# the action's ``slack`` milliseconds becomes due.  Due requests jump the queue (earliest
# deadline first) and switch the slot gate off for that step, so the interactive short
# prompts of the burst are admitted just before their 3000 ms deadline instead of starving
# behind FIFO (round 4D: 5 of 8 shorts per wave missed the SLO).  Bulk prompts keep the
# lenient 9000 ms budget and stay behind the slot gate.
# ``slack_due`` is the tighter WISP-style latest-start-time threshold: when it is positive it
# replaces ``slack`` as that threshold, so a prompt is only marked critical at
# LST = deadline - guard (guard = one prefill step or half a decode wave) instead of 1.5 s
# early, which keeps the k-slot batching intact until the prompt would really miss its SLO.
# A zero / absent ``slack_due`` keeps the legacy ``slack`` behaviour.
# ``promote`` is the Nuska-style defer-and-promote ladder: a positive value keeps the base
# queue order inside a band but moves a prompt into an earlier band as its TTFT slack
# shrinks (``PROMOTE_TIERS``: 1 -> 500/1500 ms, 2 -> 275/500/1500 ms).  Unlike ``slack_due``
# it only changes the ordering and never switches the slot-gate hold off, so it can be judged
# independently of the urgency thresholds.
SHORT_PROMPT = 300
SLO_TTFT_MS = (3000, 9000)
PROMOTE_TIERS = {1: (500, 1500), 2: (275, 500, 1500)}


def queue_order(s, rank):
    ids = list(range(len(s["pending"])))
    if rank == "lpm":
        cached = s.get("cached_tokens")
        heats = s.get("prefix_heats")
        ids.sort(
            key=lambda j: (
                -_cached_for(cached, j),
                -(float(heats[j]) if heats and j < len(heats) else 0.0),
                _pending_uncached_tokens(s["pending"][j], _cached_for(cached, j)),
                -s["ages"][j],
            )
        )
        prefix_groups = s.get("prefix_groups")
        if prefix_groups:
            ids = cluster_by_prefix_affinity(ids, prefix_groups, live_count=len(s.get("live", ())))
    elif rank != "fifo":
        sign = 1 if rank == "short" else -1
        ids.sort(key=lambda j: (sign * s["pending"][j][3], -s["ages"][j]))
    return ids


class Feedback:
    """The only persistent state belongs to this arm on this engine."""

    def __init__(self, base, enabled):
        self.base = base
        self.enabled = enabled
        self.rows = deque(base["residuals"], maxlen=WINDOW)
        self.ticks = {"pure": deque(maxlen=TIMINGS), "mixed": deque(maxlen=TIMINGS)}
        self.samples = 0
        self.updates = 0
        self.last = None
        self.refresh()

    def refresh(self):
        self.key = digest(list(self.rows))
        self.estimate.cache_clear()
        self.estimate_guarded.cache_clear()

    def release(self, prompt, generated, limit):
        if self.enabled and generated > 0:
            self.rows.append(
                [round(generated - self.base["slope"] * prompt, 6), generated >= limit]
            )
            self.samples += 1
            self.refresh()

    def dispatched(self, now, costs):
        # Only recorded work can close an interval. A tick affects the next decision.
        self.start(now)
        if self.enabled and costs and min(costs) == 1:
            self.last = (now, "pure" if max(costs) == 1 else "mixed")
        else:
            self.last = None

    def start(self, now):
        if self.last is None:
            return
        prev, kind = self.last
        self.last = None
        ms = (now - prev) / 1e6
        if 0 < ms < 5000:
            self.ticks[kind].append(round(ms, 4))
            self.updates += 1

    def costs(self):
        def value(kind, default):
            history = self.ticks[kind]
            return median(history) if len(history) >= 5 else default

        lat = self.base["latency"]
        return value("pure", lat["pure_ms"]), value("mixed", lat["mix_ms"])

    @lru_cache(maxsize=2048)
    def estimate(self, prompt, done, limit):
        return remaining(self.base["slope"], self.rows, prompt, done, limit)

    @lru_cache(maxsize=2048)
    def estimate_guarded(self, prompt, done, limit, fallback_horizon=256):
        return _tail_guarded_remaining(
            self.base["slope"], self.rows, prompt, done, limit, fallback_horizon=fallback_horizon
        )

    def snapshot(self):
        """Persist observations, never an interval spanning two replay waves."""
        return dict(rows=list(self.rows), ticks={k: list(v) for k, v in self.ticks.items()})

    @classmethod
    def restore(cls, base, state, enabled):
        model = cls(base, enabled)
        model.rows = deque(state["rows"], maxlen=WINDOW)
        for kind, samples in model.ticks.items():
            samples.extend(state["ticks"][kind])
        if not model.rows or model.snapshot() != state:
            raise ValueError("Invalid feedback window")
        model.refresh()
        return model

    def decide(self, s, seen, now, candidate=None, watermark=0, kv_hint=None):
        pure, mixed = self.costs()
        pack, age, priority = 5, AGE, None
        due_ms = 0
        promote = 0
        tail_guard = 0
        if kv_hint is None:
            kv_hint = s.get("kv_hint")
        if candidate is not None:
            pack, age = candidate["pack"], candidate["wait"]
            s = dict(s, cap=max(0, s["cap"] - watermark))
            slack_due_ms = int(candidate.get("slack_due", 0))
            due_ms = slack_due_ms or int(candidate.get("slack", 0))
            promote = int(candidate.get("promote", 0))
            tail_guard = int(candidate.get("tail_guard", 0))
            cached_tokens = s.get("cached_tokens")

            def deadline(j):
                row = s["pending"][j]
                tag = row[5]
                start = seen[tag] if isinstance(tag, int) and 0 <= tag < len(seen) else now
                return start + SLO_TTFT_MS[0 if row[3] < SHORT_PROMPT else 1] * 1_000_000

            def effective_due_ms(j):
                if slack_due_ms > 0 and cached_tokens:
                    row = s["pending"][j]
                    raw_rem = max(1, row[0] - row[1])
                    uncached = max(1, _pending_uncached_tokens(row, _cached_for(cached_tokens, j)))
                    # Scale WISP latest-start-time guard proportionally to uncached prefill ratio
                    # (bounded below at 50% so TTFT safety margin stays intact).
                    ratio = max(0.5, min(1.0, uncached / raw_rem))
                    return slack_due_ms * ratio
                return due_ms

            def due(j):
                return due_ms > 0 and deadline(j) - now <= effective_due_ms(j) * 1_000_000

            def priority():
                order = queue_order(s, candidate["rank"])
                if promote > 0:
                    tiers = PROMOTE_TIERS[promote]

                    def band(j):
                        slack = (deadline(j) - now) / 1_000_000
                        return sum(1 for bound in tiers if slack > bound)

                    return sorted(order, key=band)
                if due_ms <= 0:
                    return order
                urgent = sorted((j for j in order if due(j)), key=deadline)
                return urgent + [j for j in order if j not in urgent]

        def duration(model, prompt, done, limit):
            if tail_guard > 0:
                mid, high, n = self.estimate_guarded(prompt, done, limit, tail_guard)
            else:
                mid, high, n = self.estimate(prompt, done, limit)
            if candidate is not None:
                high = min(high, candidate["reserve"])
            return dict(
                p50=mid,
                p90=high,
                support=n,
                service50_ms=round(pure * mid),
                service90_ms=round(model["decode90_ms"] * high),
            )

        coalesce = bool(candidate and candidate.get("coalesce"))
        slots = int(candidate.get("slots", 0)) if candidate is not None else 0
        lookahead = int(candidate.get("lookahead", 0)) if candidate is not None else 0
        reserve_kv = int(candidate.get("kv_reserve", 0)) if candidate is not None else 0
        q = len(s["pending"])
        due_now = bool(candidate is not None and due_ms > 0 and any(due(j) for j in range(q)))
        if due_now:
            # A request inside its TTFT deadline window outranks the protected queue head: lift
            # the protection for this step so the earliest-deadline urgent prompt can pass it.
            s = dict(s, protected=False)
        out = optimize(s, self.base, estimator=duration, priority=priority, whole=coalesce)
        plan = out["plan"]
        n = len(s["live"])
        a = plan["admit"] if plan else 0
        delay = None
        gain = None
        hold = False
        penalty = max(0, mixed - pure)
        decode_only = bool(n and all(r[0] - r[1] == 1 and r[4] > 0 for r in s["live"]))
        free_slots = None
        tail = None
        reason = "guard"
        # Reconsider on every tick, including when only a few KV slots can be freed.
        eligible = bool(a and a < pack and decode_only and not s["protected"])
        if slots >= 2:
            # Slot-gated coalescing: a prefill step costs ~200 ms whether it carries 0.1k or
            # 4k tokens, so admitting one request per freed slot wastes a stall.  Hold until
            # ``slots`` KV slots are free (free blocks measured against the same peak-growth
            # model ``optimize`` uses) and then admit the whole batch in one step.  The age
            # ceiling is the action's ``wait`` window in ticks: ``wait > 0`` bounds the hold
            # (0.5-1 s of ticks), ``wait == 0`` removes the ceiling entirely, because the
            # ``gain`` term already prices the decode slots left idle by waiting.  The legacy
            # ``protected`` gate only applies to the age-window rule below.
            aged = bool(age > 0 and max(s["ages"]) > age)
            eligible = bool(a and a < pack and decode_only and not aged)
            free_slots = self.free_slots(s, out, reserve_kv) if eligible else None
            if eligible:
                delay = pure
                eff_penalty = penalty
                cached_tokens = s.get("cached_tokens")
                if cached_tokens:
                    raw_sum = sum(
                        max(1, s["pending"][i][0] - s["pending"][i][1]) for i in out["order"][:a]
                    )
                    uncached_sum = sum(
                        max(1, _pending_uncached_tokens(s["pending"][i], _cached_for(cached_tokens, i)))
                        for i in out["order"][:a]
                    )
                    eff_penalty = penalty * min(1.0, uncached_sum / max(1, raw_sum))
                gain = round(n * eff_penalty - a * pure, 4)
                reason = "slots"
                hold = bool(free_slots < slots and gain > 0 and not due_now)
                if hold and lookahead > 0:
                    # PREDICT (PKAS-style look-ahead): ``p50`` is the predicted *remaining*
                    # output tokens of each live decoder.  Once the slowest decoder is within
                    # ``lookahead`` tokens of finishing, waiting for the drain only idles
                    # slots while a prefill step would be starting anyway: open the gate now
                    # so the tail's last decode steps overlap the next prefill.
                    tail = max(out["predictions"][j]["p50"] for j in range(n))
                    if tail <= lookahead:
                        hold = False
                        reason = "predict"
        elif eligible:
            stamps = sorted(seen[-9:])
            gap = quiet = 0.0
            if len(stamps) >= 2 and q == a:
                gap = median((b - b0) / 1e6 for b0, b in zip(stamps, stamps[1:]))
                quiet = (now - stamps[-1]) / 1e6
            if max(s["ages"]) > age:
                eligible = False
            else:
                # Compare blocked decode request-ms to the delay imposed on the candidate jobs.
                if coalesce:
                    # A lone open KV slot is often more expensive to fill now
                    # than to combine with the next releases. Recheck in one tick.
                    room = s["budget"] - n
                    cached_tokens = s.get("cached_tokens")
                    used = sum(
                        max(1, _pending_uncached_tokens(s["pending"][i], _cached_for(cached_tokens, i)))
                        for i in out["order"][:a]
                    )
                    delay = pure
                    gain = round(n * penalty - a * delay, 4)
                    if q > a:
                        reason = "kv_group"
                        hold = gain > 0 and used < 0.75 * room and n >= a
                    else:
                        recent = gap > 0 and 0 <= quiet <= 1.6 * gap
                        reason = "arrivals" if recent else "drained"
                        hold = bool(
                            recent
                            and gain > 0
                            and used < 0.75 * room
                            and max(s["ages"]) <= min(age, max(1, round(penalty / pure)))
                        )
                else:
                    delay = min(r["p50"] for r in out["predictions"][:n]) * pure
                    reason = "release"
                    if gap > 0 and 0 <= quiet <= 1.5 * gap and max(gap - quiet, pure) < delay:
                        delay = max(gap - quiet, pure)
                        reason = "arrival"
                    gain = round(n * penalty - a * delay, 4)
                    hold = gain > 0 and delay <= (age + 1 - max(s["ages"])) * pure
        kv_throttled = bool(kv_hint and kv_hint.get("throttle_prefill") and n > 0 and plan)
        if kv_throttled:
            reason = "kv_throttle"
            if decode_only:
                hold = True
            out["plan"] = dict(admit=0, peak=plan["peak"])
            out["order"] = list(range(q))
        elif hold:
            out["plan"] = dict(admit=0, peak=plan["peak"])
            out["order"] = list(range(q))
        feedback_meta = dict(
            samples=self.samples,
            updates=self.updates,
            key=self.key,
            pure_ms=pure,
            mix_ms=mixed,
            initial=a,
            eligible=eligible,
            reason=reason,
            delay_ms=delay,
            gain_ms=gain,
            hold=hold,
            free_slots=free_slots,
            tail=tail,
            due=due_now,
            due_ms=due_ms,
            promote=promote,
        )
        if kv_hint is not None:
            feedback_meta["kv_pressure"] = kv_hint.get("pressure", "normal")
            feedback_meta["kv_throttled"] = kv_throttled
        out["feedback"] = feedback_meta
        return out

    @staticmethod
    def free_slots(s, out, reserve=0):
        """How many further prompts the free KV blocks can hold, at the peak-growth model.

        ``reserve`` blocks (the action's ``kv_reserve``) are held back as extra headroom
        before the remaining blocks are divided into prompt slots. Accounts for shared
        prefix deduplication and cached prefix tokens when provided by L2-KV.
        """
        sizes = tuple(s["sizes"])
        n = len(s["live"])
        active = [(r[0], out["predictions"][j]["p90"]) for j, r in enumerate(s["live"])]
        prefix_groups = s.get("prefix_groups")
        cow_guard = int(s.get("cow_guard", 0))
        if prefix_groups is not None or cow_guard > 0:
            occupied = _projected_peak(active, sizes, list(range(n)), prefix_groups, cow_guard)
        else:
            occupied = peak_blocks(active, sizes)
        first_idx = out["order"][0]
        first_tokens = max(1, s["pending"][first_idx][0])
        cached_first = _cached_for(s.get("cached_tokens"), first_idx)
        if cached_first > 0:
            saved_blocks = shared_prefix_savings(
                to_group_specs(sizes), min(cached_first, max(0, first_tokens - 1)), 2
            )
            per = max(1, blocks(sizes, first_tokens) - saved_blocks)
        else:
            per = max(1, blocks(sizes, first_tokens))
        return max(0, s["cap"] - s["guard"] - reserve - occupied) // per
