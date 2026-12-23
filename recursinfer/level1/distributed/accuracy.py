"""Deterministic accuracy tasks and gates for the automatic migration tool (L1-DIST)."""

import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

from ...replay import format_prompt

# Fixed, pre-registered gates.  They never adapt to observed scores.
EXACT_FLOOR = 0.99
TOKEN_FLOOR = 0.995
TOP1_FLOOR = 1.0
KL_CEILING = 0.02
LOGPROB_CEILING = 0.15


def _shell(body):
    """Wrap a user turn in the chat shell used by the replay workload."""
    text = (
        "<|im_start|>user\n"
        + body
        + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    return format_prompt(text)


def tasks(seed=20261223):
    """256 checkable tasks: 96 digit copies, 96 word copies, 64 small sums."""
    rng = random.Random(seed)
    out = []
    for i in range(96):
        code = "".join(str(rng.randrange(10)) for _ in range(8))
        body = (
            "Copy this numeric code exactly, including leading zeros. "
            "Output only the digits, without spaces or punctuation.\n" + code
        )
        out.append(dict(id=f"digits-{i}", kind="digits", prompt=_shell(body), answer=code, max_tokens=8))
    vocab = "red blue green gold white gray black pink brown orange yellow silver purple dark".split()
    for i in range(96):
        words = [rng.choice(vocab) for _ in range(rng.randint(4, 10))]
        answer = " ".join(words)
        body = (
            "Copy the text inside <data> exactly once. Output only the words separated by "
            "single spaces. Do not add tags or punctuation.\n<data>\n" + answer + "\n</data>"
        )
        out.append(
            dict(id=f"words-{i}", kind="words", prompt=_shell(body), answer=answer, max_tokens=len(words) + 8)
        )
    for i in range(64):
        a, b = rng.randint(10, 99), rng.randint(10, 99)
        body = f"Compute {a} + {b}. Output only the decimal result."
        out.append(dict(id=f"sums-{i}", kind="sums", prompt=_shell(body), answer=str(a + b), max_tokens=8))
    return out


def complete(url, prompt, max_tokens, timeout=180):
    """One greedy completion from an OpenAI-compatible endpoint, token IDs included."""
    body = dict(
        model="replay",
        prompt=prompt,
        temperature=0,
        max_tokens=max_tokens,
        stream=True,
        return_token_ids=True,
        stream_options=dict(include_usage=True),
    )
    req = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    text, ids = "", []
    with urlopen(req, timeout=timeout) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            msg = json.loads(raw)
            if "error" in msg:
                raise RuntimeError(str(msg["error"])[:300])
            for part in msg["choices"]:
                text += part.get("text", "")
                ids.extend(part.get("token_ids") or [])
    return text, ids


def evaluate(url, tasks, workers=8, timeout=180):
    """Run every task against the server and attach the raw answer to the task."""
    def one(task):
        text, ids = complete(url, task["prompt"], task["max_tokens"], timeout)
        return dict(task, text=text, ids=ids)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, tasks))


def token_agreement(a, b):
    """Position-wise agreement, penalised by any length difference."""
    if not a and not b:
        return 1.0
    same = sum(x == y for x, y in zip(a, b))
    return same / max(len(a), len(b))


def score(rows):
    """Aggregate exact-match and token agreement over evaluated rows."""
    def rate(items):
        return sum(r["text"].strip() == r["answer"] for r in items) / len(items) if items else None

    kinds = sorted({r["kind"] for r in rows})
    copy = [r for r in rows if r["kind"] in ("digits", "words")]
    agreements = [
        token_agreement(r["ids"], r["reference_ids"]) for r in rows if r.get("reference_ids") is not None
    ]
    return dict(
        total=len(rows),
        copy_exact=rate(copy),
        per_kind={k: rate([r for r in rows if r["kind"] == k]) for k in kinds},
        token_agreement=sum(agreements) / len(agreements) if agreements else None,
        reference_rows=len(agreements),
    )


def gates(metrics):
    """G2 gates: copy exact-match floor and (when a reference exists) token agreement."""
    result = dict(
        copy_exact=bool(metrics["copy_exact"] is not None and metrics["copy_exact"] >= EXACT_FLOOR),
    )
    if metrics["token_agreement"] is None:
        result["token_agreement"] = None
    else:
        result["token_agreement"] = bool(metrics["token_agreement"] >= TOKEN_FLOOR)
    return result


def kl_divergence(ref_top, cand_top):
    """KL(P_ref || P_cand) over the union of two top-k logprob maps (nats)."""
    import math

    keys = sorted(set(ref_top) | set(cand_top))

    def probs(top):
        raw = {k: math.exp(top.get(k, -30.0)) for k in keys}
        total = sum(raw.values())
        return {k: v / total for k, v in raw.items()}

    p, q = probs(ref_top), probs(cand_top)
    return sum(p[k] * math.log(p[k] / q[k]) for k in keys if p[k] > 0 and q[k] > 0)


def logit_gate(ref_top, cand_top):
    """G3: top-1 must match; KL and the top-1 logprob delta stay below the ceilings."""
    best = max(ref_top, key=ref_top.get)
    top1 = best == max(cand_top, key=cand_top.get)
    delta = abs(ref_top[best] - cand_top.get(best, -30.0))
    kl = kl_divergence(ref_top, cand_top)
    return dict(
        top1=top1,
        kl=kl,
        delta=delta,
        passes=bool(top1 and kl <= KL_CEILING and delta <= LOGPROB_CEILING),
    )