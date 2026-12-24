"""The same causal campaign can be driven by a live service or verified wave records."""

from dataclasses import asdict

from .decode import load_policy
from .experience import (
    decision,
    empty,
    engine_policy,
    environment,
    load_decision,
    lock,
    propose,
    recover,
    sealed,
    update,
)
from .experience_io import measure, trace
from .feedback import TIMINGS, WINDOW, Feedback
from .graph import kv_blocks, validate
from .records import check, read
from .replay import Policy, read_events, save


def engine_layout(root):
    import json

    with (root / "engine.jsonl").open() as stream:
        init = json.loads(stream.readline())
    if "layout" not in init:
        # Older Qwen3.6 receipts used a fixed layout.
        return dict(guard=3, sizes=[1152, 12288, 12288, 12288])
    layout = init["layout"]
    check(init["event"] == "ready" and init["blocks"] == kv_blocks()
          and layout["sizes"] and all(x is None or (type(x) is int and x > 0) for x in layout["sizes"])
          and 0 <= layout["guard"] <= len(layout["sizes"])
          and 0 < layout["cap"] < init["blocks"], "Invalid engine KV layout")
    return layout


def replay_decisions(events, obj, base, row, layout):
    """Rebuild the online window, consuming each completion only when emitted.

    One scheduler (dp == 1) is one stream.  With data parallelism every DP rank owns
    its own ReplayScheduler and request tags, so events are aligned by the ``rank``
    they carry and each rank's stream is replayed separately.
    """
    tag = row["wave"]
    streams = {}
    for e in events:
        streams.setdefault(e.get("rank", 0), []).append(e)
    states, parts, released = [], [], []
    stats = dict(steps=0, plans=0, waits=0, samples=0, updates=0)
    for rank in sorted(streams):
        state, part, seen, rel = _replay_stream(streams[rank], obj, base, row, layout)
        states.append(state)
        parts.append((part, len(seen), len(rel)))
        released.extend(rel.values())
        for key in stats:
            stats[key] += part[key]
    check(
        all(
            (part["loads"] == 1 if obj else part["loads"] > 0)
            and part["steps"]
            and part["plans"]
            and seen == done
            for part, seen, done in parts
        )
        and sum(done for _, _, done in parts) == len(released) == row["total"],
        tag,
    )
    if len(states) == 1:
        return states[0], stats, sorted(released)
    return merged_state(states), stats, sorted(released)


def merged_state(states):
    """One canonical feedback snapshot after a wave served by several DP ranks."""
    rows, ticks = [], {"pure": [], "mixed": []}
    for state in states:
        rows.extend(state["rows"])
        for kind in ticks:
            ticks[kind].extend(state["ticks"][kind])
    return dict(rows=rows[-WINDOW:], ticks={k: v[-TIMINGS:] for k, v in ticks.items()})


def _replay_stream(events, obj, base, row, layout):
    """Replay the arrivals, steps and releases emitted by one scheduler."""
    tag = row["wave"]
    if obj is None:
        a, model = None, Feedback(base, False)
    else:
        a, model = load_decision(obj, base, row["policy"])
    seen, released = [], {}
    steps = waits = plans = loads = 0
    last = row["start_ns"]
    for e in events:
        check(e["wave"] == tag and last <= e["time_ns"], tag)
        last = e["time_ns"]
        kind = e["event"]
        if kind == "model":
            check(e["digest"] == base["digest"], tag)
            if obj is None:
                loads += 1
        elif kind == "decision":
            check(obj and e["digest"] == obj["digest"], "Wrong optimizer decision")
            loads += 1
        elif kind == "arrival":
            check(e["tag"] == len(seen) and row["start_ns"] <= e["ingress_ns"] <= last, tag)
            seen.append(e["ingress_ns"])
        elif kind == "release":
            ix = e["tag"]
            check(0 <= ix < len(seen) and ix not in released, tag)
            released[ix] = (e["prompt"], e["generated"])
            model.release(e["prompt"], e["generated"], e["limit"])
        elif kind == "step":
            steps += 1
            now, h = e["decision_ns"], e.get("lookahead")
            check(
                loads and seen and max(seen) <= now <= last and bool(h) == bool(e["before"]["Q"]), tag
            )
            if h:
                s = h["snapshot"]
                check(
                    s["budget"] == row["policy"]["budget"]
                    and s["slots"] == row["policy"]["seqs"]
                    and s["guard"] == layout["guard"]
                    and 0 <= s["cap"] <= kv_blocks() - 1
                    and s["sizes"] == layout["sizes"]
                    and len(s["live"]) == e["before"]["R"]
                    and len(s["pending"]) == min(20, e["before"]["Q"])
                    and all(0 <= r[5] < len(seen) for r in s["live"] + s["pending"]),
                    tag,
                )
                calc = model.decide(s, seen, now, a, e["action"]["watermark"])
                check(all(h[k] == v for k, v in calc.items()), "Cannot replay decision " + tag)
                plans += 1
                if calc["feedback"]["hold"]:
                    check(
                        not e["preemptions"]
                        and e["running"] == len(s["live"])
                        and e["tokens"] > 0
                        and max(e["per_request"]) == 1,
                        tag,
                    )
                    waits += 1
            model.dispatched(now, e["per_request"])
    state = model.snapshot()
    if obj and not obj["train"]:
        check(state == obj["state"], "Holdout changed the model")
    return (
        state,
        dict(steps=steps, plans=plans, waits=waits, samples=model.samples,
             updates=model.updates, loads=loads),
        seen,
        released,
    )


def campaign(manifest, initial, base, execute, checkpoint, incumbent=None):
    """Fresh and resumed controllers train separately against the same frozen reference."""
    env = initial["environment"]
    if "incumbent" in manifest:
        check(
            incumbent and incumbent["train"] is False and incumbent["digest"] == manifest["incumbent"],
            "Wrong comparison policy",
        )
        load_decision(incumbent, base, asdict(engine_policy(incumbent["action"])))
    else:
        check(incumbent is None, "Undeclared comparison policy")
    lanes = {"train": initial, "cold": empty(env, base)}
    reports = []
    tried = {key: [] for key in lanes}
    for i, seed in enumerate(manifest["train"]):
        ref, _, _ = execute(f"ref-{seed}", seed, None)
        order = ("train", "cold") if i % 2 == 0 else ("cold", "train")
        for lane in order:
            bank = lanes[lane]
            proposal = propose(bank, trace(seed), base, tried[lane])
            action = proposal["action"]
            tried[lane].append(action)
            msg = decision(action, bank["state"], base, True)
            label = f"{lane}-{seed}"
            row, state, stats = execute(label, seed, msg)
            lanes[lane] = update(bank, proposal, seed, row, ref, state)
            reports.append(
                dict(
                    label=label,
                    proposal=proposal,
                    stats=stats,
                    outcome=lanes[lane]["records"][-1]["outcome"],
                )
            )
    rounds = len(manifest["train"])
    locked = {}
    for lane, bank in lanes.items():
        action = lock(bank, rounds)
        locked[lane] = decision(action, bank["state"], base, False) if action else None
    checkpoint("training", reports)
    checkpoint("next", sealed(lanes["train"]))
    checkpoint("locked", locked)
    arms = dict(locked)
    if incumbent:
        arms["incumbent"] = incumbent
    order = ["frozen", "cold", "train"] + (["incumbent"] if incumbent else [])
    for i, seed in enumerate(manifest["test"]):
        offset = i % len(order)
        for lane in order[offset:] + order[:offset]:
            # An ineligible lane replays the frozen fallback; it cannot pass adoption.
            execute(f"test-{lane}-{seed}", seed, arms.get(lane))
    return locked, reports


def learn(client, manifest):
    root = client.root
    save(root / "decode.json", read(root.parent / "decode.json"))
    base = load_policy(root, "decode_graph")
    env = environment(validate(read(root / "runtime.json"), False), base)
    prior = root.parent / "prior.json"
    initial = recover(read(prior), env, base) if prior.exists() else empty(env, base)

    def checkpoint(name, value):
        path = root / (name + ".json")
        save(path, value)
        return read(path)

    def execute(label, seed, msg):
        pol = Policy(planner="frozen")
        if msg:
            pol = engine_policy(msg["action"])
            save(root / "decision.json", msg)
        offset = client.engine.stat().st_size
        row = measure(client, label, seed, pol)
        if msg is None:
            return row, None, None
        events = [e for e in read_events(client.engine, offset) if e["wave"] == row["wave"]]
        state, stats, _ = replay_decisions(events, msg, base, row, engine_layout(root))
        return row, state, stats

    checkpoint("initial", sealed(initial))
    prior_policy = read(root.parent / "incumbent.json") if "incumbent" in manifest else None
    campaign(manifest, initial, base, execute, checkpoint, prior_policy)
