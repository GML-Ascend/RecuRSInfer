"""One contextual optimizer for scheduling, engine limits and online KV prediction."""

import os
from dataclasses import asdict
from itertools import product
from math import isfinite, sqrt
from statistics import geometric_mean, mean

from .feedback import Feedback
from .records import check
from .replay import SLO, Policy, digest

# The full action domain is part of the persisted training-data fingerprint.
GRID = dict(
    pack=(1, 4, 7, 10),
    wait=(0, 6, 12, 22),
    reserve=(48, 96, 192),
    rank=("fifo", "short", "long"),
    seqs=(8, 16),
    # Round 4W: 12288 / 16384 join the budget domain so a drain batch of 8 bulk prompts
    # (~8.8k tokens) fits one prefill step; serve.sh must run with
    # MAX_NUM_BATCHED_TOKENS=16384 (scheduler checks seqs <= budget <= limit[1]).
    budget=(2048, 4096, 8192, 12288, 16384),
    watermark=(0.0, 0.04, 0.08),
    # ``slots`` >= 2 switches coalescing from the age-window rule to the slot-gated rule:
    # hold admission until ``slots`` KV slots are free so one fixed-cost prefill step can
    # admit a whole batch (see Feedback.decide).  It is an optional action key so action
    # dicts recorded before it existed stay valid.
    slots=(0, 2, 3, 4, 5, 6, 7, 8),
    # Extra KV headroom (blocks) held back by the slot gate: free_slots subtracts it from
    # cap - guard - peak growth before dividing by the blocks one prompt needs, so the gate
    # waits for ``slots`` whole prompt slots *plus* ``kv_reserve`` spare blocks.  Finer than
    # a whole extra slot: targets the occasional preemption of k=3/k=4 at 56 blocks.
    # Optional like ``slots``.
    kv_reserve=(0, 3, 6),
    # Deadline slack (ms) for the urgency rule in Feedback.decide: 0 disables it.  Optional
    # like ``slots`` so actions recorded before it existed stay valid.
    slack=(0, 1500),
    # Tight critical threshold (ms) for the same urgency rule (WISP latest-start-time): when
    # positive it replaces ``slack``, so a prompt becomes due only at deadline - guard instead
    # of 1.5 s early.  0 keeps the legacy ``slack`` threshold.  Optional like ``slack``.
    slack_due=(0, 275, 500),
    # Nuska-style defer-and-promote ladder (round 4S): 0 keeps the legacy ordering; 1 promotes
    # a prompt into an earlier band once its TTFT slack drops below 1500 / 500 ms, 2 adds a
    # 275 ms front band.  Only the order changes, never the slot-gate hold (see
    # Feedback.decide).  Optional like ``slots``.
    promote=(0, 1, 2),
    # Drain-tail look-ahead (remaining output tokens of the slowest live decoder at which the
    # drain gate may open early; 0 disables it).  Optional like ``slots``.
    lookahead=(0, 8, 24),
)
START = dict(
    pack=4, wait=12, reserve=192, rank="fifo", seqs=16, budget=4096, watermark=0.0, coalesce=True
)
# Hold-free anchor: ``pack=1`` makes the coalescing rule ineligible (a < pack is never true
# for a positive admit count) and ``wait=0`` closes the age window, so every step admits as
# soon as the KV forecast allows.  Separating it from START lets a bursty, SLO-mixed trace
# learn whether coalescing releases or eager refill is worth more.
EAGER = dict(START, pack=1, wait=0)
# Slot-gated coalescing anchor: wait until 3 KV slots are free and admit the batch in one
# prefill step.  ``wait`` is the age ceiling in ticks for the slot rule; 22 keeps round 3's
# behaviour (0.5-1 s of ticks), 0 removes the ceiling (``gain`` already prices the idle
# decode slots) so a burst waits for k free KV slots however long that takes.
SLOT3 = dict(START, slots=3, wait=22)
FREE2 = dict(START, slots=2, wait=0)
FREE3 = dict(START, slots=3, wait=0)
# Round 4E: k=4 trades one more held decode slot for fewer prefill steps (24/4 = 6 instead of
# 24/3 = 8 at the 7-slot KV concurrency of 48 blocks; at 56 blocks the 8th slot widens the
# decode batch during the hold).  Added to ``slots`` so the action domain accepts it.
FREE4 = dict(START, slots=4, wait=0)
# Drain anchor: the gate (8 slots) cannot open while any decoder is running, and pack=10
# keeps ``admit < pack`` true when only 1-3 decoders remain, so the queue waits for every
# decoder to finish and then refills the engine to the KV limit in one prefill step.
DRAIN = dict(START, slots=8, wait=0, pack=10)
# 8192-token step budget (serve.sh must run with MAX_NUM_BATCHED_TOKENS=8192): with ~1.1k
# token prompts a 4096 budget admits at most 3 per prefill step, 8192 admits 7 at once.
BIG = dict(START, budget=8192)
BIG_SLOT3 = dict(SLOT3, budget=8192)
BIG_FREE2 = dict(FREE2, budget=8192)
BIG_FREE3 = dict(FREE3, budget=8192)
BIG_FREE4 = dict(FREE4, budget=8192)
BIG_DRAIN = dict(DRAIN, budget=8192)
# Shortest-prompt-first (SRPT) anchors: ``rank="short"`` reorders the pending queue by
# prompt tokens, so the 8 interactive prompts (~100 tok) of the heterogeneous burst are
# admitted ahead of the 16 bulk prompts (~1.1k tok).  In round 4A the interactive prompts
# waited 3.1 s for TTFT vs 1.9 s for bulk (they arrive in the second burst, at t=gap) and
# mean TTFT is the gate that failed by 0.46%.  ``SORT3`` is the round 4A lock + short,
# ``SORT2`` slots=2 + short, ``SORT_EAGER`` keeps only the priority order (pack=1 turns
# the slot gate off) at the 8192 budget.
SORT3 = dict(BIG_FREE3, rank="short")
SORT2 = dict(BIG_FREE2, rank="short")
SORT_EAGER = dict(EAGER, budget=8192, rank="short")
# Deadline-aware anchors (round 4F): keep the k-slot gate and FIFO order, but let a request
# whose TTFT slack (arrival + SLO TTFT - now) falls below 1.5 s jump the queue and switch the
# hold off for that step.  Targets the starving interactive prompts of round 4D (5 of 8 per
# wave missed their 3000 ms deadline) without SORT3's early short-first congestion.
SLACK3 = dict(BIG_FREE3, slack=1500)
SLACK2 = dict(BIG_FREE2, slack=1500)
# Round 4L: interpolate the slot gate between FREE4 (k=4, occasional preemption at 56 blocks)
# and DRAIN (k=8, 0 preemption in 88 trials).  k=6 opens with <=2 decoders still decoding and
# k=7 with <=1, so the dose-response curve locates the smallest gate that never preempts.
FREE6 = dict(START, slots=6, wait=0)
FREE7 = dict(START, slots=7, wait=0)
BIG_FREE6 = dict(FREE6, budget=8192)
BIG_FREE7 = dict(FREE7, budget=8192)
# Round 4M: PREDICT (PKAS-style look-ahead).  DRAIN holds until every decoder finished, so the
# last decoder's tail idles slots while the next prefill step (275 ms) is not started yet.
# ``lookahead`` opens the same drain gate early once the slowest live decoder's predicted
# *remaining* tokens (p50 from Feedback.estimate) fit in ``lookahead`` tokens (8 ~ 210 ms of
# decode at 26 ms/token ~ one prefill step; 24 ~ 640 ms, a deliberately aggressive step).
PREDICT8 = dict(BIG_DRAIN, lookahead=8)
PREDICT24 = dict(BIG_DRAIN, lookahead=24)
# Round 4Q: fill the k=5 gap of the slot-gate dose-response (k=3/4/6/7/8 measured; k=6 was
# clean in 4M while both neighbours k=4 and k=7 preempted once) and price the block reserve
# that the k=3 / k=4 preemptions suggest.  ``SAFE3`` / ``SAFE4`` are the same gates holding
# back 6 extra KV blocks (~one prompt's worth) as headroom.
FREE5 = dict(START, slots=5, wait=0)
BIG_FREE5 = dict(FREE5, budget=8192)
SAFE3 = dict(BIG_FREE3, kv_reserve=6)
SAFE4 = dict(BIG_FREE4, kv_reserve=6)
# Round 4R: WISP-style latest-start-time urgency.  Round 4F's SLACK3 marks a prompt due as
# soon as its remaining TTFT budget drops below 1500 ms, which admits it up to 1.5 s early and
# breaks the k-slot batching (its panel score stayed at 1.03-1.05 vs BIG_FREE3 1.1702).  WISP
# marks a request critical only at its latest start time LST = deadline - guard, where the
# guard is one prefill step (275 ms) or half a decode wave (500 ms): only then does it jump
# the queue (EDF) and switch the hold off.  ``URG3`` / ``URG2`` keep the k=3 / k=2 gates with
# the 500 ms guard; ``URG3T`` / ``URG2T`` use the tighter 275 ms guard.
URG3 = dict(BIG_FREE3, slack_due=500)
URG2 = dict(BIG_FREE2, slack_due=500)
URG3T = dict(BIG_FREE3, slack_due=275)
URG2T = dict(BIG_FREE2, slack_due=275)
# Round 4S: Nuska-style defer-and-promote ordering.  Round 4R's ``slack_due`` is one hard step:
# below the threshold a prompt jumps the queue (EDF) and switches the hold off, above it stays
# strictly FIFO.  ``promote`` keeps the hold rule untouched and only grades the queue position:
# a prompt whose TTFT slack is inside a band is promoted ahead of every looser band while each
# band keeps the base FIFO order.  ``PRO3`` / ``PRO2`` (k=3 / k=2 slot gates, 500/1500 ms two
# bands) and ``PRO3T`` / ``PRO2T`` (275/500/1500 ms three bands) isolate the ordering effect
# from the gate-release effect of 4R.
PRO3 = dict(BIG_FREE3, promote=1)
PRO2 = dict(BIG_FREE2, promote=1)
PRO3T = dict(BIG_FREE3, promote=2)
PRO2T = dict(BIG_FREE2, promote=2)
# Round 4W: drain batches beyond the 8192-token step budget (hypothesis, to be measured on card).
# The bulk prompts are ~1.1k tokens each (round 4F wave accounting: 18365 tokens over 24
# requests), so a prefill step capped at 8192 tokens fits 7 of them (7 x 1100 = 7.7k; the 8th
# needs 8.8k) and the 8 KV slots never fill from one drain batch: the 24-request wave would
# take four batches (7 long, 5 long + 3 short, 1 short + 4 long + 3 short, 1 short) instead of
# three (8 long, 4 long + 4 short, 4 long + 4 short).  A prefill step costs ~220-250 ms at any
# chunk size (README 8.8 sweep: 512 -> 228 ms, 16384 -> 246 ms), so if 3 batches hold, a
# 12288 / 16384 budget removes one prefill step per wave.  Caveat: fitting round 4V DRAIN trial
# step counts (148-161 per wave) against the mixed trace output lengths is inconclusive -- the
# "8 per batch" (3 batch) model fits best (mean error -0.69 steps, abs 1.94) while the 7-per-batch
# model is off by ~-13 steps, so the 8192 budget may already admit 8 prompts per batch (shorter
# tokenisation than estimated).  ``RSI_PANEL_BUD12=1`` measures both anchors against ``BIG_DRAIN``
# in the same run; if their panel score is equal the hypothesis is dead and 8192 stays.
# serve.sh must run with MAX_NUM_BATCHED_TOKENS=16384: scheduler.py enforces
# ``seqs <= budget <= limit[1]`` and graph.invocation checks the engine limit against the same
# environment variable.
DRAIN12 = dict(BIG_DRAIN, budget=12288)
DRAIN16 = dict(BIG_DRAIN, budget=16384)
OUTPUTS = ("score", "throughput", "goodput", "latency", "preemption", "quality", "mismatch")
WINDOW = 128
# Round 4U: hysteresis around the validated incumbent anchor.  The panel geometric mean is
# noisy at the 2-3% level (run-level sd 2.66% for the same anchor over ten runs), so round
# 4T's 0.7% argmax lead flipped the lock between BIG_FREE3 (1.2781) and BIG_DRAIN (1.2695)
# and the train arm locked the weaker action.  A challenger now has to beat the panel score
# of the incumbent anchor ``BIG_DRAIN`` by at least this factor (~one run-level sd) to
# displace it; a panel that never tried BIG_DRAIN keeps the plain argmax.
LOCK_MARGIN = 1.03
INCUMBENT = BIG_DRAIN


EXTRA_RANKS = ("lpm",)
TAIL_GUARD_VALUES = (0, 256, 512)


def engine_policy(a):
    required = GRID.keys() - {
        "slots",
        "slack",
        "slack_due",
        "promote",
        "lookahead",
        "kv_reserve",
    }
    allowed_keys = GRID.keys() | {"coalesce", "tail_guard"}
    rank_domain = GRID["rank"] + EXTRA_RANKS
    check(
        required <= a.keys() <= allowed_keys
        and ("coalesce" not in a or a["coalesce"] is True)
        and (
            "tail_guard" not in a
            or (type(a["tail_guard"]) is int and a["tail_guard"] in TAIL_GUARD_VALUES)
        )
        and all(
            type(a[k]) is type(v[0]) and a[k] in (rank_domain if k == "rank" else v)
            for k, v in GRID.items()
            if k in a
        ),
        "Invalid joint action",
    )
    check(a["pack"] <= a["seqs"], "Infeasible batch")
    return Policy(a["seqs"], a["budget"], a["watermark"], planner="experience")


def decision(action, state, base, train):
    body = dict(action=action, state=state, calibration=base["digest"], train=train)
    return dict(body, digest=digest(body))


def load_decision(obj, base, policy):
    a = obj["action"]
    check(
        type(obj["train"]) is bool
        and obj == decision(a, obj["state"], base, obj["train"])
        and asdict(engine_policy(a)) == policy,
        "Joint decision mismatch",
    )
    return a, Feedback.restore(base, obj["state"], obj["train"])


def environment(signature, base):
    return digest(dict(schema=1, graph=signature, calibration=base["digest"], slo=SLO, grid=GRID))


def empty(env, base):
    return dict(environment=env, count=0, records=[], state=Feedback(base, True).snapshot())


def sealed(bank):
    return dict(bank=bank, digest=digest(bank))


def training_seed(seed):
    return (
        type(seed) is int and 1000000 <= seed < 11000000 and (seed % 100 < 32 or 40 <= seed % 100 < 72)
    )


def recover(obj, env, base):
    bank = obj["bank"]
    check(obj == sealed(bank) and bank["environment"] == env, "Experience or environment mismatch")
    check(
        type(bank["count"]) is int
        and bank["count"] >= 0
        and len(bank["records"]) == min(bank["count"], WINDOW),
        "Incomplete experience",
    )
    check(len({r["seed"] for r in bank["records"]}) == len(bank["records"]), "Repeated training data")
    Feedback.restore(base, bank["state"], False)
    if bank["count"] == 0:
        check(bank == empty(env, base), "Invalid initial bank")
    else:
        check(bank["records"][-1]["after"] == digest(bank["state"]), "Wrong feedback state")
    for i, row in enumerate(bank["records"]):
        engine_policy(row["action"])
        check(
            row["split"] == "train"
            and training_seed(row["seed"])
            and len(row["context"]) == 9
            and all(isfinite(x) for x in row["context"])
            and row["outcome"] == outcome(row["trial"], row["reference"]),
            "Non-training sample",
        )
        if i:
            check(row["before"] == bank["records"][i - 1]["after"], "Broken feedback chain")
    return bank


def context(requests, state, base):
    """Pre-run manifest only. Never inspect answers, generated tokens or measured outcomes."""
    predictor = Feedback.restore(base, state, False)
    sizes = [len(r["prompt"].encode()) for r in requests]
    cap = max(r["max_tokens"] for r in requests)
    p50, p90, _ = predictor.estimate(120, 0, cap)
    pure, mixed = predictor.costs()
    return [
        len(sizes) / 32,
        mean(sizes) / 2048,
        max(sizes) / 4096,
        cap / 192,
        (requests[-1]["at_ms"] - requests[0]["at_ms"]) / 2000,
        p50 / cap,
        p90 / cap,
        min(2.0, pure / 50),
        min(2.0, mixed / 400),
    ]


def features(a):
    return [
        a["pack"] / 8,
        a["wait"] / 20,
        a["reserve"] / 160,
        *(0.65 * (a["rank"] == v) for v in GRID["rank"]),
        a["seqs"] / 12,
        a["budget"] / 3072,
        a["watermark"] / 0.1,
        float(a.get("coalesce", False)),
    ]


def propose(bank, requests, base, tried):
    x = context(requests, bank["state"], base)
    query = suggest(bank["records"], x, tried)
    return dict(query, history=digest(bank))


def panel(tried):
    """Next four-rate panel candidates.

    Default: coalescing knobs around START.  ``RSI_PANEL_BUDGET=1`` adds the chunked-prefill
    token budget (2048 / 4096 / 8192 tokens per step).  ``RSI_PANEL_EAGER=1`` first spends one
    panel on the hold-free anchor ``EAGER`` and then opens the ``pack=1`` / ``wait=0`` corners
    (``GRID["pack"]``, ``GRID["wait"]``) to the posterior, so aging and coalescing become
    searchable instead of being pinned to START's (4, 12).  ``RSI_PANEL_SLOT=1`` first spends
    panels on the slot-gated coalescing anchor ``SLOT3`` (wait for 3 free KV slots), the
    ``BIG`` 8192-token budget anchor and their combination ``BIG_SLOT3``.  ``RSI_PANEL_FREE=1``
    spends panels on the ceiling-free slot anchors: ``BIG_FREE3`` (k=3, wait=0),
    ``BIG_FREE2`` (k=2, wait=0), ``BIG_DRAIN`` (wait for every decoder to finish) and the
    round 3 lock ``BIG_SLOT3`` as the regression anchor.  ``RSI_PANEL_SORT=1`` (together
    with FREE) spends the panels on the shortest-prompt-first anchors ``SORT3`` (FREE3 +
    rank short), ``SORT2``, the gate-free ``SORT_EAGER`` and ``BIG_FREE3`` to measure the
    priority-order effect against the round 4A lock on the same run.  ``RSI_PANEL_FREE4=1``
    (together with FREE) swaps the regression anchor for the k=4 gate: ``BIG_FREE4``,
    ``BIG_FREE3``, ``BIG_FREE2``, ``BIG_DRAIN``.  ``RSI_PANEL_SLACK=1`` (with FREE) spends
    the panels on the deadline-aware anchors ``SLACK3`` (FREE3 + slack 1500 ms), ``SLACK2``,
    ``BIG_FREE3`` and ``BIG_FREE2``.  ``RSI_PANEL_DRAIN=1`` pins the panel to ``BIG_DRAIN``
    alone (anchor-confirmation run: the four arrival rates still rotate, every panel is the
    same action, so the lock can only pick ``BIG_DRAIN``).  ``RSI_PANEL_K=1`` (with FREE)
    spends the panels on the k=6 / k=7 slot-gate interpolation anchors ``BIG_FREE6``,
    ``BIG_FREE7`` with ``BIG_DRAIN`` and ``BIG_FREE3`` as references.  ``RSI_PANEL_PREDICT=1``
    (with FREE) spends them on the drain-tail look-ahead anchors ``PREDICT8`` (gate opens
    when the slowest decoder is predicted to have <= 8 tokens left), ``PREDICT24``,
    ``BIG_DRAIN`` and ``BIG_FREE3``.  ``RSI_PANEL_K5=1`` (with FREE) fills the k=5 slot-gate
    gap with ``BIG_FREE5``, ``BIG_FREE4``, ``BIG_DRAIN`` and ``BIG_FREE3``.  ``RSI_PANEL_KV=1``
    (with FREE) spends the panels on the KV block-reserve anchors ``SAFE4`` / ``SAFE3``
    (``kv_reserve=6`` blocks of extra headroom at k=4 / k=3), ``BIG_DRAIN`` and ``BIG_FREE3``.  ``RSI_PANEL_URG=1``
    (with FREE) spends them on the WISP latest-start-time anchors ``URG3`` / ``URG2`` (k=3 / k=2
    slot gates + tight ``slack_due=500`` ms critical threshold), ``BIG_DRAIN`` and
    ``BIG_FREE3``; ``RSI_PANEL_URGT=1`` (with FREE) swaps the two URG anchors for the 275 ms
    guard variants ``URG3T`` / ``URG2T``.  ``RSI_PANEL_PRO=1`` (with FREE) spends the panels
    on the defer-and-promote ordering anchors ``PRO3`` / ``PRO2`` (two promotion bands at
    500 / 1500 ms slack, k=3 / k=2 slot gates), ``BIG_DRAIN`` and ``BIG_FREE3``;
    ``RSI_PANEL_PROT=1`` (with FREE) swaps in the three-band variants ``PRO3T`` / ``PRO2T``
    (275 / 500 / 1500 ms).  ``RSI_PANEL_BUD12=1`` (with FREE) spends the panels on the
    extended-budget drain anchors ``DRAIN12`` / ``DRAIN16`` (``BIG_DRAIN`` at a 12288 / 16384
    token step budget so 8 bulk prompts fit one prefill step; requires the engine to run with
    ``MAX_NUM_BATCHED_TOKENS=16384``), ``BIG_DRAIN`` and ``BIG_FREE3``.  Gated so bundled
    history replays.
    """
    if os.environ.get("RSI_PANEL_DRAIN") == "1":
        return [BIG_DRAIN]
    budgets = GRID["budget"] if os.environ.get("RSI_PANEL_BUDGET") == "1" else (START["budget"],)
    eager = os.environ.get("RSI_PANEL_EAGER") == "1"
    if eager and EAGER not in tried:
        return [EAGER]
    if os.environ.get("RSI_PANEL_SLOT") == "1":
        for anchor in (SLOT3, BIG, BIG_SLOT3):
            if anchor not in tried:
                return [anchor]
    if os.environ.get("RSI_PANEL_FREE") == "1" and os.environ.get("RSI_PANEL_SORT") == "1":
        for anchor in (SORT3, SORT2, SORT_EAGER, BIG_FREE3):
            if anchor not in tried:
                return [anchor]
    if os.environ.get("RSI_PANEL_FREE") == "1" and os.environ.get("RSI_PANEL_SLACK") == "1":
        for anchor in (SLACK3, SLACK2, BIG_FREE3, BIG_FREE2):
            if anchor not in tried:
                return [anchor]
    if os.environ.get("RSI_PANEL_FREE") == "1" and os.environ.get("RSI_PANEL_FREE4") == "1":
        for anchor in (BIG_FREE4, BIG_FREE3, BIG_FREE2, BIG_DRAIN):
            if anchor not in tried:
                return [anchor]
    if os.environ.get("RSI_PANEL_FREE") == "1" and os.environ.get("RSI_PANEL_K") == "1":
        for anchor in (BIG_FREE6, BIG_FREE7, BIG_DRAIN, BIG_FREE3):
            if anchor not in tried:
                return [anchor]
    if os.environ.get("RSI_PANEL_FREE") == "1" and os.environ.get("RSI_PANEL_PREDICT") == "1":
        for anchor in (PREDICT8, PREDICT24, BIG_DRAIN, BIG_FREE3):
            if anchor not in tried:
                return [anchor]
    if os.environ.get("RSI_PANEL_FREE") == "1" and os.environ.get("RSI_PANEL_K5") == "1":
        for anchor in (BIG_FREE5, BIG_FREE4, BIG_DRAIN, BIG_FREE3):
            if anchor not in tried:
                return [anchor]
    if os.environ.get("RSI_PANEL_FREE") == "1" and os.environ.get("RSI_PANEL_KV") == "1":
        for anchor in (SAFE4, SAFE3, BIG_DRAIN, BIG_FREE3):
            if anchor not in tried:
                return [anchor]
    if os.environ.get("RSI_PANEL_FREE") == "1" and os.environ.get("RSI_PANEL_URG") == "1":
        for anchor in (URG3, URG2, BIG_DRAIN, BIG_FREE3):
            if anchor not in tried:
                return [anchor]
    if os.environ.get("RSI_PANEL_FREE") == "1" and os.environ.get("RSI_PANEL_URGT") == "1":
        for anchor in (URG3T, URG2T, BIG_DRAIN, BIG_FREE3):
            if anchor not in tried:
                return [anchor]
    if os.environ.get("RSI_PANEL_FREE") == "1" and os.environ.get("RSI_PANEL_PRO") == "1":
        for anchor in (PRO3, PRO2, BIG_DRAIN, BIG_FREE3):
            if anchor not in tried:
                return [anchor]
    if os.environ.get("RSI_PANEL_FREE") == "1" and os.environ.get("RSI_PANEL_PROT") == "1":
        for anchor in (PRO3T, PRO2T, BIG_DRAIN, BIG_FREE3):
            if anchor not in tried:
                return [anchor]
    if os.environ.get("RSI_PANEL_FREE") == "1" and os.environ.get("RSI_PANEL_BUD12") == "1":
        for anchor in (DRAIN12, DRAIN16, BIG_DRAIN, BIG_FREE3):
            if anchor not in tried:
                return [anchor]
    if os.environ.get("RSI_PANEL_FREE") == "1":
        for anchor in (BIG_FREE3, BIG_FREE2, BIG_DRAIN, BIG_SLOT3):
            if anchor not in tried:
                return [anchor]
    packs = GRID["pack"] if eager else (4, 7, 10)
    waits = GRID["wait"] if eager else (12, 22)
    options = (
        dict(START, pack=b, wait=w, rank=r, budget=g)
        for b, w, r, g in product(packs, waits, GRID["rank"], budgets)
    )
    return [a for a in options if a not in tried]


def suggest(history, x, tried):
    """Re-fit from committed pairs; offline reconstruction needs no raw requests."""
    import numpy as np

    from .optimize import posterior

    prefix = dict(context=x, samples=len(history))
    if not history:
        return dict(prefix, action=START, predicted=None, uncertainty=None)
    if len(tried) % 4:
        choices = [tried[-1]]
    else:
        choices = panel(tried)
    check(choices, "Joint search exhausted")
    train = np.array([r["context"] + features(r["action"]) for r in history])
    y = np.array([[r["outcome"][k] for k in OUTPUTS] for r in history])
    query = np.array([x + features(a) for a in choices])
    # Center on a neutral prior so a single success/failure is already informative.
    prior = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    mu, sigma = posterior(train, y, query, prior=prior)
    risk = np.clip(mu[:, 4:], 0, 1).sum(axis=1)
    acquisition = mu[:, 0] + 0.25 * sigma - 0.35 * risk
    i = int(np.argmax(acquisition.round(8)))
    return dict(
        prefix,
        action=choices[i],
        predicted=dict(zip(OUTPUTS, np.round(mu[i], 7).tolist())),
        uncertainty=round(float(sigma[i]), 7),
    )


def flags(r, reference):
    fail = []
    if r["correct"] < reference["correct"]:
        fail.append("quality")
    if r["preemptions"] > 0:
        fail.append("preemption")
    if r["ttft"] > 1.25 * reference["ttft"]:
        fail.append("tail")
    if r["goodput"] < reference["goodput"]:
        fail.append("goodput")
    if r["tok_s"] < reference["tok_s"]:
        fail.append("throughput")
    return fail


def compact(r):
    return {
        k: r[k]
        for k in (
            "trace_hash",
            "output_hash",
            "seconds",
            "tok_s",
            "correct",
            "total",
            "achieved",
            "goodput",
            "ttft",
            "tpot",
            "preemptions",
        )
    }


def outcome(r, ref):
    check(r["trace_hash"] == ref["trace_hash"] and r["total"] == ref["total"], "Unpaired data")
    throughput = r["tok_s"] / ref["tok_s"]
    goodput = (1 + r["achieved"]) / (1 + ref["achieved"]) * ref["seconds"] / r["seconds"]
    latency = r["ttft"] / ref["ttft"]
    failures = flags(r, ref)
    score = 0.0
    if not {"quality", "preemption"}.intersection(failures):
        score = round(sqrt(throughput * goodput) * min(1.0, 1.05 * ref["ttft"] / r["ttft"]), 8)
    return dict(
        score=score,
        throughput=throughput,
        goodput=goodput,
        latency=latency,
        preemption=int(r["preemptions"] > 0),
        quality=int(r["correct"] < r["total"]),
        mismatch=int(r["output_hash"] != ref["output_hash"]),
        flags=failures,
    )


def update(bank, proposal, seed, result, reference, state):
    check(proposal["history"] == digest(bank), "Stale training decision")
    check(
        training_seed(seed) and all(r["seed"] != seed for r in bank["records"]), "Invalid training seed"
    )
    check(
        result["label"] in {f"{group}-{seed}" for group in ("train", "cold")}
        and reference["label"] == f"ref-{seed}"
        and result["seed"] == reference["seed"] == seed
        and result["policy"] == asdict(engine_policy(proposal["action"])),
        "Training split or policy",
    )
    trial, ref = compact(result), compact(reference)
    row = dict(
        split="train",
        seed=seed,
        context=proposal["context"],
        action=proposal["action"],
        trial=trial,
        reference=ref,
        outcome=outcome(trial, ref),
        before=digest(bank["state"]),
        after=digest(state),
    )
    return dict(bank, count=bank["count"] + 1, records=(bank["records"] + [row])[-WINDOW:], state=state)


def _panel_score(panel):
    return geometric_mean(r["outcome"]["score"] for r in panel)


def lock(bank, rounds):
    """Only select an observed, quality-preserving candidate from this campaign.

    The highest valid panel geometric mean wins, except that a challenger must clear the
    incumbent anchor ``BIG_DRAIN`` by ``LOCK_MARGIN`` when that anchor was on the panel
    (round 4U hysteresis; panels without it keep the plain argmax).
    """
    check(rounds > 0 and rounds % 4 == 0, "Expected four arrival rates per action")
    recent = bank["records"][-rounds:]
    safe = [
        r
        for r in recent
        if r["outcome"]["score"] > 0
        and r["trial"]["correct"] >= r["reference"]["correct"]
    ]
    panels = [recent[i : i + 4] for i in range(0, rounds, 4)]
    check(
        len(recent) == rounds
        and all(
            len(p) == 4
            and len({r["seed"] % 4 for r in p}) == 4
            and all(r["action"] == p[0]["action"] for r in p)
            for p in panels
        ),
        "Incomplete paired panel",
    )
    valid = [p for p in panels if all(r in safe for r in p)]
    if not valid:
        return None
    best = max(valid, key=_panel_score)
    incumbent = [p for p in valid if p[0]["action"] == INCUMBENT]
    if incumbent and best[0]["action"] != INCUMBENT:
        if _panel_score(best) < LOCK_MARGIN * _panel_score(incumbent[0]):
            best = incumbent[0]
    return best[0]["action"]
