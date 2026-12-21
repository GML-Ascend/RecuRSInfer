"""Run and audit the same untimed workload before each graph trial."""

from statistics import mean
from time import time_ns

from .observations import verify_observation
from .records import check, read
from .replay import Policy, receipt, save, variable


def warmup_trace(seed):
    trace = variable(seed, 256, [9, 15, 19, 23, 27, 35, 42, 47, 54, 61, 66])
    for request in trace:
        request["at_ms"] = request["id"] * 6
    return trace


def run_warmup(root, client, seed):
    key = "warm"
    policy = Policy()
    out = root / "observations" / (key + ".json")
    out.parent.mkdir(exist_ok=True)
    check(not out.exists(), "Refusing to replace " + key)
    trace = warmup_trace(seed)
    start = time_ns()
    res = client.run(policy, trace, key)
    raw = read(root / "waves" / (res["wave"] + ".json"))
    res.update(
        start_ns=start,
        group="probe",
        seed=seed,
        mean_ms=mean(r["end_ms"] - r["at_ms"] for r in raw["rows"]),
    )
    save(out, res)
    print(
        "ROW",
        key,
        round(res["seconds"], 3),
        round(res["mean_ms"]),
        round(res["ttft"]),
        round(res["tpot"]),
        res["achieved"],
        res["correct"],
        flush=True,
    )
    return res


def verify_warmup(root, events, seed):
    policy = Policy()
    native = events is None
    result, rows = verify_observation(
        root, "warm", warmup_trace(seed), policy, native, metadata=dict(seed=seed, group="probe")
    )
    wave = result["wave"]
    if not native:
        history = events[wave]
        check(history[0]["time_ns"] >= result["start_ns"], wave)
        computed = receipt(history, wave, policy)
        releases = [e for e in history if e["event"] == "release"]
        check(
            sorted((e["prompt"], e["generated"]) for e in releases)
            == sorted((r["prompt_tokens"], len(r["ids"])) for r in rows),
            wave,
        )
        check(not any(e["event"] == "model" or e.get("lookahead") for e in history), wave)
        check(all(result[k] == v for k, v in computed.items()), wave)
