"""Causal, event-driven feedback for KV lifetime and decode batching."""

from collections import deque
from functools import lru_cache
from statistics import median

from ...replay import digest
from ..kv.forecast import remaining
from .admission import optimize

WINDOW = 80
TIMINGS = 31
AGE = 22


def queue_order(s, rank):
    ids = list(range(len(s["pending"])))
    if rank != "fifo":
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

    def decide(self, s, seen, now, candidate=None, watermark=0):
        pure, mixed = self.costs()
        pack, age, priority = 5, AGE, None
        if candidate is not None:
            pack, age = candidate["pack"], candidate["wait"]
            s = dict(s, cap=max(0, s["cap"] - watermark))

            def priority():
                return queue_order(s, candidate["rank"])

        def duration(model, prompt, done, limit):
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
        out = optimize(s, self.base, estimator=duration, priority=priority, whole=coalesce)
        plan = out["plan"]
        n = len(s["live"])
        q = len(s["pending"])
        a = plan["admit"] if plan else 0
        delay = None
        gain = None
        hold = False
        # Reconsider on every tick, including when only a few KV slots can be freed.
        eligible = bool(
            a
            and a < pack
            and n
            and max(s["ages"]) <= age
            and not s["protected"]
            and all(r[0] - r[1] == 1 and r[4] > 0 for r in s["live"])
        )
        reason = "guard"
        if eligible:
            stamps = sorted(seen[-9:])
            gap = quiet = 0.0
            if len(stamps) >= 2 and q == a:
                gap = median((b - b0) / 1e6 for b0, b in zip(stamps, stamps[1:]))
                quiet = (now - stamps[-1]) / 1e6
            # Compare blocked decode request-ms to the delay imposed on the candidate jobs.
            penalty = max(0, mixed - pure)
            if coalesce:
                # A lone open KV slot is often more expensive to fill now
                # than to combine with the next releases. Recheck in one tick.
                room = s["budget"] - n
                used = sum(
                    max(1, s["pending"][i][0] - s["pending"][i][1]) for i in out["order"][:a]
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
            if hold:
                out["plan"] = dict(admit=0, peak=plan["peak"])
                out["order"] = list(range(q))
        out["feedback"] = dict(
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
        )
        return out
