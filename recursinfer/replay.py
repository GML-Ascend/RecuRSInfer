"""Repeatable Qwen copy tasks, a stream client and an engine receipt per wave."""

import hashlib
import json
import os
import random
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from math import ceil
from pathlib import Path
from urllib.request import Request, urlopen

from .level2.scheduling.limits import scheduling_limits

SLO = (6000, 700)
CLOCK = time.perf_counter


@dataclass(frozen=True, order=True)
class Policy:
    seqs: int = 16
    budget: int = 4096
    reserve: float = 0.0
    rule: str = ""  # Reserved empty field in the engine receipt format.
    planner: str = ""

    def __post_init__(self):
        if self.planner not in ("", "frozen", "experience") or self.rule != "":
            raise ValueError("Unsupported planner")
        if not (
            type(self.seqs) is int
            and type(self.budget) is int
            and 1 <= self.seqs <= 16
            and self.seqs <= self.budget <= 16384
            and 0 <= self.reserve < 1
            and isinstance(self.rule, str)
        ):
            raise ValueError("Invalid policy")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


QWEN4_SYSTEM = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"


def format_prompt(text):
    """Qwen4 thinking-off shell: effort system line plus the caller's blank-line think block.

    The tail ``<think>\\n\\n</think>\\n\\n`` that every task/workload prompt already carries is
    kept verbatim.  Pre-filling the tight ``<think></think>`` instead (what the reference
    encoder does) measured 17/24 digit copies on Qwen4-35B-A3B (the model then leaks
    analysis text), while this form measured 24/24 in the same server session.
    """
    if os.environ.get("RSI_QWEN4") != "1":
        return text
    return QWEN4_SYSTEM + text


def workload(seed, count, digits=8, gap_ms=4, long_repeats=150):
    """Digit copy yields a checkable answer without a downloaded dataset."""
    rng = random.Random(seed)
    trace = []
    for i in range(count):
        long_input = i % 3 == 1
        code = "".join(str(rng.randrange(10)) for _ in range(digits))
        repeat = (
            rng.randint(long_repeats * 9 // 10, long_repeats * 11 // 10 + 1)
            if long_input
            else rng.randint(0, 3)
        )
        noise = " The archive contains an unrelated entry." * repeat
        text = (
            "<|im_start|>user\n" + noise + "\nCopy this numeric code exactly, "
            "including leading zeros. Output only the digits, without spaces or punctuation.\n"
            + code
            + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        trace.append(dict(id=i, at_ms=gap_ms * i, prompt=format_prompt(text), answer=code, max_tokens=digits))
    return trace


def variable(seed, limit, lengths):
    rng = random.Random(seed)
    lengths = lengths[:]
    rng.shuffle(lengths)
    cohort = []
    vocab = "red blue green gold white gray black pink brown orange yellow silver purple dark".split()
    for i, n in enumerate(lengths):
        words = [rng.choice(vocab) for _ in range(n)]
        answer = " ".join(words)
        padding = " The header is unrelated." * rng.randrange(1, 13)
        prompt = (
            "<|im_start|>user\n" + padding + "\nCopy the text inside <data> exactly once. "
            "Output only the words separated by single spaces. Do not add tags or punctuation.\n<data>\n"
            + answer
            + "\n</data><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        cohort.append(dict(id=i, at_ms=8 * i, prompt=format_prompt(prompt), answer=answer, max_tokens=limit))
    return cohort


def stream(url, item, start):
    due = start + item["at_ms"] / 1000
    body = dict(
        model="replay",
        prompt=item["prompt"],
        temperature=0,
        max_tokens=item["max_tokens"],
        stream=True,
        return_token_ids=True,
        stream_options=dict(include_usage=True),
    )
    req = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    text, times, ids = "", [], []
    usage, end = None, False
    time.sleep(max(0, due - CLOCK()))
    sent = CLOCK()
    with urlopen(req, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                end = True
                break
            msg = json.loads(raw)
            if "error" in msg:
                raise RuntimeError(str(msg["error"])[:300])
            usage = msg.get("usage") or usage
            for part in msg["choices"]:
                text += part.get("text", "")
                chunk = part.get("token_ids") or []
                ids.extend(chunk)
                times.extend([(CLOCK() - due) * 1000] * len(chunk))
    finish = CLOCK()
    if not end or len(ids) < 2 or not usage or len(ids) != usage["completion_tokens"]:
        raise RuntimeError(f"Bad SSE stream: {len(ids)} token IDs, usage={usage}, done={end}")
    return dict(
        id=item["id"],
        at_ms=item["at_ms"],
        lag_ms=(sent - due) * 1000,
        ttft=times[0],
        tpot=(times[-1] - times[0]) / (len(times) - 1),
        end_ms=(finish - start) * 1000,
        prompt_tokens=usage["prompt_tokens"],
        ids=ids,
        times_ms=times,
        text=text,
        correct=text == item["answer"],
        slo=item.get("slo"),
    )


def percentile(values, q=0.95):
    return sorted(values)[ceil(len(values) * q) - 1]


def summary(rows, slo):
    elapsed = max(r["end_ms"] for r in rows) / 1000

    def met(r):
        limit = r.get("slo") or slo
        return r["ttft"] <= limit[0] and r["tpot"] <= limit[1]

    ok = sum(r["correct"] and met(r) for r in rows)
    return dict(
        goodput=ok / elapsed,
        achieved=ok,
        seconds=elapsed,
        tok_s=sum(len(r["ids"]) for r in rows) / elapsed,
        correct=sum(r["correct"] for r in rows),
        total=len(rows),
        ttft=percentile([r["ttft"] for r in rows]),
        tpot=percentile([r["tpot"] for r in rows]),
        output_hash=digest([r["ids"] for r in rows]),
    )


def read_events(path, offset):
    with path.open("rb") as f:
        f.seek(offset)
        return [json.loads(s) for s in f if s.strip()]


def receipt(events, wave, policy):
    applied = [e for e in events if e["event"] == "applied" and e["wave"] == wave]
    steps = [e for e in events if e["event"] == "step" and e["wave"] == wave]
    if not applied or not steps or any(Policy(**e["policy"]) != policy for e in applied):
        raise RuntimeError("Missing engine acknowledgement. Verify RSI_RUN and --scheduler-cls.")
    extra = {}
    if "capacity" in applied[0]:
        cap = applied[0]["capacity"]
        if any(
            e["capacity"] != cap or e["watermark_blocks"] != int(policy.reserve * cap) for e in applied
        ):
            raise RuntimeError("Invalid watermark acknowledgement")
        for event in steps:
            action = scheduling_limits(asdict(policy), event["before"]["R"], cap)
            proposal = event.get("lookahead") or {}
            if policy.planner and proposal.get("plan"):
                action["seqs"] = min(
                    action["seqs"], max(1, event["before"]["R"] + proposal["plan"]["admit"])
                )
            if (
                event["action"] != action
                or event["running"] > action["seqs"]
                or event["tokens"] > action["budget"]
                or not 0 <= event["kv"] <= 1
            ):
                raise RuntimeError("Scheduling limits not enforced")
        extra = dict(capacity=cap)
        if policy.planner:
            plans = [s["lookahead"] for s in steps if s.get("lookahead")]
            extra.update(
                plan_us=sum(p.get("elapsed_us", 0) for p in plans),
                projections=sum(bool(p.get("plan")) for p in plans),
                reorders=sum(
                    list(p.get("order", [])) != list(range(len(p.get("order", [])))) for p in plans
                ),
            )
    elif any(e["running"] > policy.seqs or e["tokens"] > policy.budget for e in steps):
        raise RuntimeError("Scheduler exceeded target limits")
    return dict(
        **extra,
        peak_kv=max(e["kv"] for e in steps),
        peak_running=max(e["running"] for e in steps),
        peak_waiting=max(e["waiting"] for e in steps),
        steps=len(steps),
        watermark_blocks=applied[-1]["watermark_blocks"],
        preemptions=sum(e["preemptions"] for e in steps),
    )


class Replay:
    def __init__(self, root, port, slo, native=False):
        self.root, self.slo, self.native = Path(root), slo, native
        self.url = f"http://127.0.0.1:{port}/v1/completions"
        self.engine = self.root / "engine.jsonl"
        self.identity = {}
        if not native and self.engine.exists():
            with self.engine.open() as stream:
                for line in stream:
                    if '"event": "ready"' in line:
                        e = json.loads(line)
                        self.identity = {k: e[k] for k in ("blocks", "block_size", "limit")}
        (self.root / "waves").mkdir(exist_ok=True, parents=True)

    def run(self, policy, trace, label):
        wave = uuid.uuid4().hex[:12]
        tag = dict(wave=wave, policy=asdict(policy))
        if not self.native:
            offset = self.engine.stat().st_size
            save(self.root / "active.json", tag)
        with ThreadPoolExecutor(max_workers=len(trace)) as pool:
            start = CLOCK() + 0.05
            jobs = [pool.submit(stream, self.url, row, start) for row in trace]
            rows = [job.result() for job in jobs]
        stats = summary(rows, self.slo)
        if not self.native:
            stats.update(receipt(read_events(self.engine, offset), wave, policy))
        result = dict(
            **tag, label=label, native=self.native, slo_ms=self.slo, trace_hash=digest(trace), **stats
        )
        save(self.root / "waves" / (wave + ".json"), dict(**result, trace=trace, rows=rows))
        print(
            f"{label:17s} {policy}  {stats['correct']}/{len(trace)} correct  "
            f"TTFT/TPOT={stats['ttft']:.1f}/{stats['tpot']:.1f} ms  "
            f"goodput={stats['goodput']:.2f} req/s",
            flush=True,
        )
        return result
