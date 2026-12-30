"""Deterministic accuracy tasks and gates for the automatic migration tool (L1-DIST)."""

import json
import math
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
# Cross-plan BF16 MoE logit parity ceiling (symmetric bounded Jensen-Shannon divergence).
JS_CROSS_PLAN_CEILING = 0.05
# Cross-plan parity (G4 / bench verdict).  Bitwise token equality is the preferred
# outcome; BF16 MoE expert/data-parallel layouts reduce in a different order and can
# flip a few discrete answers on hard prompts, so parity is also granted when the
# paired exact-match accuracy is not inferior: delta >= -ACC_MARGIN (2 pp) and no
# significant regression in the exact McNemar test (one-sided guard, alpha 0.05).
ACC_MARGIN = 0.02
ALPHA = 0.05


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


def stratified_subset(task_list, limit):
    """Select ``limit`` tasks proportionally across all task kinds in deterministic order."""
    if limit is None or limit >= len(task_list):
        return list(task_list)
    if limit <= 0:
        return []
    by_kind: dict[str, list[dict]] = {}
    for item in task_list:
        by_kind.setdefault(item["kind"], []).append(item)
    total = len(task_list)
    # Largest-remainder proportional allocation so sum(quotas) == limit.
    raw = {k: len(v) * limit / float(total) for k, v in by_kind.items()}
    quotas = {k: min(len(by_kind[k]), int(math.floor(q))) for k, q in raw.items()}
    rem = limit - sum(quotas.values())
    order = sorted(by_kind.keys(), key=lambda k: (-(raw[k] - quotas[k]), k))
    for k in order:
        if rem <= 0:
            break
        if quotas[k] < len(by_kind[k]):
            quotas[k] += 1
            rem -= 1
    out = []
    for k, items in by_kind.items():
        out.extend(items[: quotas[k]])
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
    keys = sorted(set(ref_top) | set(cand_top))

    def probs(top):
        raw = {k: math.exp(top.get(k, -30.0)) for k in keys}
        total = sum(raw.values())
        return {k: v / total for k, v in raw.items()}

    p, q = probs(ref_top), probs(cand_top)
    return sum(p[k] * math.log(p[k] / q[k]) for k in keys if p[k] > 0 and q[k] > 0)


def js_divergence(ref_top, cand_top):
    """Symmetric Jensen-Shannon divergence JSD(P || Q) in nats (bounded in [0, ln 2])."""
    keys = sorted(set(ref_top) | set(cand_top))
    if not keys:
        return 0.0

    def probs(top):
        raw = {k: math.exp(top.get(k, -30.0)) for k in keys}
        total = sum(raw.values())
        return {k: v / total for k, v in raw.items()}

    p, q = probs(ref_top), probs(cand_top)
    m = {k: 0.5 * (p[k] + q[k]) for k in keys}
    kl_pm = sum(p[k] * math.log(p[k] / m[k]) for k in keys if p[k] > 0 and m[k] > 0)
    kl_qm = sum(q[k] * math.log(q[k] / m[k]) for k in keys if q[k] > 0 and m[k] > 0)
    return 0.5 * (kl_pm + kl_qm)


def complete_logprobs(url, prompt, top_k=5, timeout=180):
    """Fetch first-token top-k logprobs from an OpenAI-compatible ``/v1/completions`` endpoint."""
    body = dict(
        model="replay",
        prompt=prompt,
        temperature=0,
        max_tokens=1,
        logprobs=top_k,
        stream=False,
    )
    req = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        msg = json.loads(response.read().decode())
    if "error" in msg:
        raise RuntimeError(str(msg["error"])[:300])
    choice = msg["choices"][0]
    lp = choice.get("logprobs") or {}
    top_list = lp.get("top_logprobs") or []
    return dict(top_list[0]) if top_list and isinstance(top_list[0], dict) else {}


def evaluate_logits(url, prompts, top_k=5, workers=4, timeout=180):
    """Collect first-token top-k logprob maps across a set of prompts (in-engine G3 probe)."""
    def one(item):
        top = complete_logprobs(url, item["prompt"], top_k=top_k, timeout=timeout)
        return dict(id=item["id"], top_logprobs=top)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, prompts))


def logit_gate(ref_top, cand_top):
    """G3: top-1 must match; KL and the top-1 logprob delta stay below the ceilings."""
    best = max(ref_top, key=ref_top.get)
    top1 = best == max(cand_top, key=cand_top.get)
    delta = abs(ref_top[best] - cand_top.get(best, -30.0))
    kl = kl_divergence(ref_top, cand_top)
    js = js_divergence(ref_top, cand_top)
    return dict(
        top1=top1,
        kl=kl,
        js=js,
        delta=delta,
        passes=bool(top1 and kl <= KL_CEILING and delta <= LOGPROB_CEILING),
    )


def logit_parity_gate(
    ref_rows,
    cand_rows,
    top1_floor=TOP1_FLOOR,
    kl_ceiling=KL_CEILING,
    delta_ceiling=LOGPROB_CEILING,
    mode="hf_reference",
    js_ceiling=JS_CROSS_PLAN_CEILING,
):
    """Aggregate G3 in-engine cross-plan or HF-reference logit alignment across prompts.

    ``mode="hf_reference"`` enforces README §3 strict thresholds (``top1_rate >= 1.0``,
    ``mean_kl <= 0.02``, ``max_delta <= 0.15``). ``mode="cross_plan"`` evaluates BF16
    cross-layout reduction-order parity (``top1_rate >= 1.0`` and ``mean_js <= 0.05``)
    while still reporting ``strict_hf_passed`` for full transparency.
    """
    if mode not in ("hf_reference", "cross_plan"):
        raise ValueError(f"Unknown G3 mode {mode}; choose from 'hf_reference', 'cross_plan'")
    ref_map = {r["id"]: r["top_logprobs"] for r in ref_rows if r.get("top_logprobs")}
    cand_map = {r["id"]: r["top_logprobs"] for r in cand_rows if r.get("top_logprobs")}
    shared = [k for k in ref_map if k in cand_map]
    if not shared:
        return dict(
            prompts=0,
            top1_rate=None,
            mean_kl=None,
            max_kl=None,
            mean_js=None,
            max_delta=None,
            mode=mode,
            strict_hf_passed=None,
            passed=None,
            reference="unavailable",
        )
    per_prompt = [logit_gate(ref_map[k], cand_map[k]) for k in shared]
    top1_rate = sum(1 for r in per_prompt if r["top1"]) / len(per_prompt)
    kls = [r["kl"] for r in per_prompt]
    jss = [r["js"] for r in per_prompt]
    deltas = [r["delta"] for r in per_prompt]
    mean_kl = sum(kls) / len(kls)
    mean_js = sum(jss) / len(jss)
    strict_ok = bool(
        top1_rate >= top1_floor
        and mean_kl <= kl_ceiling
        and max(deltas) <= delta_ceiling
    )
    cross_ok = bool(top1_rate >= top1_floor and mean_js <= js_ceiling)
    passed = strict_ok if mode == "hf_reference" else cross_ok
    return dict(
        prompts=len(shared),
        top1_rate=round(top1_rate, 6),
        mean_kl=round(mean_kl, 6),
        max_kl=round(max(kls), 6),
        mean_js=round(mean_js, 6),
        max_delta=round(max(deltas), 6),
        mode=mode,
        strict_hf_passed=strict_ok,
        passed=passed,
        reference="in_engine_logprobs",
    )


def _correct(row):
    """Exact-match correctness for accuracy.evaluate rows or replay stream rows."""
    if "correct" in row:
        return bool(row["correct"])
    return row["text"].strip() == row["answer"]


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value for discordant pair counts b (base only) and c (cand only)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / float(2**n)
    return min(1.0, 2.0 * tail)


def paired(base_rows, cand_rows, key="id"):
    """Cross-plan parity between two greedy runs on the same task set (G4 / bench verdict).

    ``identical`` means every request produced the same token IDs.  ``non_inferior``
    accepts a statistically equivalent plan: exact-match accuracy may not drop by more
    than ACC_MARGIN and the McNemar test must not show a significant regression.
    """
    base = {r[key]: r for r in base_rows}
    cand = {r[key]: r for r in cand_rows}
    shared = [k for k in base if k in cand]
    if not shared:
        return dict(
            requests=0, exact_requests=0, request_agreement=None, token_agreement=None,
            base_accuracy=None, cand_accuracy=None, delta_pp=None,
            discordant_base_only=0, discordant_cand_only=0, mcnemar_p=1.0,
            non_inferior=False, identical=False,
        )
    agree = [token_agreement(base[k]["ids"], cand[k]["ids"]) for k in shared]
    exact = sum(base[k]["ids"] == cand[k]["ids"] for k in shared)
    base_ok = sum(_correct(base[k]) for k in shared) / len(shared)
    cand_ok = sum(_correct(cand[k]) for k in shared) / len(shared)
    b = sum(_correct(base[k]) and not _correct(cand[k]) for k in shared)
    c = sum((not _correct(base[k])) and _correct(cand[k]) for k in shared)
    delta = cand_ok - base_ok
    p = mcnemar_exact(b, c)
    return dict(
        requests=len(shared),
        exact_requests=exact,
        request_agreement=exact / len(shared),
        token_agreement=sum(agree) / len(agree),
        base_accuracy=base_ok,
        cand_accuracy=cand_ok,
        delta_pp=delta * 100.0,
        discordant_base_only=b,
        discordant_cand_only=c,
        mcnemar_p=p,
        non_inferior=bool(delta >= -ACC_MARGIN and (b <= c or p >= ALPHA)),
        identical=exact == len(shared),
    )


def _normal_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def newcombe_wilson_paired_ci(n, base_ok_count, cand_ok_count, b, c, z=1.959963984540054):
    """95% paired difference CI (cand - base) via Newcombe-Wilson score interval with correlation."""
    if n <= 0:
        return (0.0, 0.0)
    p1 = cand_ok_count / n
    p2 = base_ok_count / n
    z2 = z * z

    def wilson(p):
        denom = 1.0 + z2 / n
        center = (p + z2 / (2.0 * n)) / denom
        half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n))
        return max(0.0, center - half), min(1.0, center + half)

    l1, u1 = wilson(p1)
    l2, u2 = wilson(p2)
    # Phi correlation for paired binary outcomes: a = both correct, d = both wrong.
    a = base_ok_count - b
    d = n - a - b - c
    denom_phi = math.sqrt(max(0.0, (a + b) * (c + d) * (a + c) * (b + d)))
    phi = ((a * d - b * c) / denom_phi) if denom_phi > 0 else 0.0
    phi = max(-1.0, min(1.0, phi))

    diff = p1 - p2
    rad_lo = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2.0 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    rad_hi = math.sqrt(max(0.0, (u1 - p1) ** 2 - 2.0 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return (round(max(-1.0, diff - rad_lo), 6), round(min(1.0, diff + rad_hi), 6))


def tost_non_inferiority(n, b, c, margin=ACC_MARGIN, alpha=ALPHA):
    """One-sided paired non-inferiority test H0: (p_cand - p_base) <= -margin vs H1: > -margin."""
    if n <= 0:
        return dict(delta=0.0, se=0.0, z=0.0, p_value=1.0, margin=margin, passed=False)
    delta = (c - b) / n
    # Paired variance of (Y_cand - Y_base) in {-1, 0, +1}: Var = ((b+c)/n - delta^2) / n.
    var = max(0.0, ((b + c) / n) - delta * delta) / n
    se = math.sqrt(var)
    if se == 0.0:
        passed = delta > -margin
        return dict(
            delta=round(delta, 6), se=0.0, z=float("inf") if passed else float("-inf"),
            p_value=0.0 if passed else 1.0, margin=margin, passed=passed,
        )
    z = (delta + margin) / se
    p_val = 1.0 - _normal_cdf(z)
    return dict(
        delta=round(delta, 6),
        se=round(se, 6),
        z=round(z, 4),
        p_value=round(p_val, 6),
        margin=margin,
        passed=bool(p_val < alpha and delta >= -margin),
    )


def stratified_paired(base_rows, cand_rows, key="id", margin=ACC_MARGIN, alpha=ALPHA):
    """Global + per-kind G4 parity with Newcombe-Wilson CI and TOST non-inferiority."""
    overall = paired(base_rows, cand_rows, key=key)
    n = overall["requests"]
    if n > 0:
        base_map = {r[key]: r for r in base_rows}
        cand_map = {r[key]: r for r in cand_rows}
        shared = [k for k in base_map if k in cand_map]
        b_ok = sum(_correct(base_map[k]) for k in shared)
        c_ok = sum(_correct(cand_map[k]) for k in shared)
        ci_lo, ci_hi = newcombe_wilson_paired_ci(
            n, b_ok, c_ok, overall["discordant_base_only"], overall["discordant_cand_only"]
        )
        tost = tost_non_inferiority(
            n, overall["discordant_base_only"], overall["discordant_cand_only"], margin=margin, alpha=alpha
        )
    else:
        ci_lo, ci_hi = 0.0, 0.0
        tost = tost_non_inferiority(0, 0, 0, margin=margin, alpha=alpha)

    kinds = sorted({r.get("kind") for r in base_rows if r.get("kind")})
    per_kind = {}
    for kind in kinds:
        b_sub = [r for r in base_rows if r.get("kind") == kind]
        c_sub = [r for r in cand_rows if r.get("kind") == kind]
        per_kind[kind] = paired(b_sub, c_sub, key=key)

    return dict(
        overall,
        delta_ci_pp=(round(ci_lo * 100.0, 3), round(ci_hi * 100.0, 3)),
        tost=tost,
        per_kind=per_kind,
    )