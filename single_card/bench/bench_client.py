#!/usr/bin/env python3
"""Streaming OpenAI-compatible benchmark client for vLLM-Ascend scheduling experiments.

Measures, per request: TTFT, TPOT, end-to-end latency, output tokens and arrival timing.
Also samples vLLM /metrics during the run (KV cache usage, running/waiting queues).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import aiohttp


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * p / 100.0
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def stats(values: list[float]) -> dict[str, Any]:
    vals = [v for v in values if v is not None and math.isfinite(v)]
    if not vals:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "p99": None, "max": None}
    return {
        "n": len(vals),
        "mean": round(statistics.fmean(vals), 4),
        "p50": round(percentile(vals, 50), 4),
        "p95": round(percentile(vals, 95), 4),
        "p99": round(percentile(vals, 99), 4),
        "max": round(max(vals), 4),
    }


def parse_metric(data: str, name: str) -> float | None:
    for line in data.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        if line.startswith(name):
            parts = line.rsplit(" ", 1)
            if len(parts) == 2:
                try:
                    return float(parts[1])
                except ValueError:
                    return None
    return None


async def metrics_sampler(session: aiohttp.ClientSession, base: str, stop: asyncio.Event,
                         samples: list[dict[str, Any]]) -> None:
    url = base.rstrip("/") + "/metrics"
    t0 = time.perf_counter()
    while not stop.is_set():
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=2)) as r:
                if r.status == 200:
                    text = await r.text()
                    samples.append({
                        "t": round(time.perf_counter() - t0, 4),
                        "kv_cache_usage": parse_metric(text, "vllm:kv_cache_usage_perc"),
                        "running": parse_metric(text, "vllm:num_requests_running"),
                        "waiting": parse_metric(text, "vllm:num_requests_waiting"),
                        "prompt_tokens_total": parse_metric(text, "vllm:prompt_tokens_total"),
                        "generation_tokens_total": parse_metric(text, "vllm:generation_tokens_total"),
                    })
        except Exception:
            pass
        try:
            await asyncio.wait_for(stop.wait(), timeout=0.25)
        except asyncio.TimeoutError:
            pass


async def one_request(session: aiohttp.ClientSession, base: str, model: str, req: dict[str, Any],
                      max_tokens_override: int | None) -> dict[str, Any]:
    max_tokens = int(max_tokens_override or req.get("max_tokens", 128))
    payload = {
        "model": model,
        "prompt": req["prompt"],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": True,
    }
    t_start = time.perf_counter()
    first_time: float | None = None
    last_time: float | None = None
    token_times: list[float] = []
    usage: dict[str, Any] | None = None
    text_chars = 0
    status = None
    error = None
    try:
        async with session.post(base.rstrip("/") + "/v1/completions", json=payload) as resp:
            status = resp.status
            if resp.status != 200:
                body = await resp.text()
                error = f"HTTP {resp.status}: {body[:300]}"
            else:
                async for raw in resp.content:
                    line = raw.decode("utf-8", "ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    now = time.perf_counter()
                    u = obj.get("usage")
                    if u:
                        usage = u
                    choices = obj.get("choices") or []
                    if choices:
                        txt = choices[0].get("text") or ""
                        if txt:
                            if first_time is None:
                                first_time = now
                            last_time = now
                            token_times.append(now)
                            text_chars += len(txt)
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
    t_end = time.perf_counter()

    prompt_tokens = (usage or {}).get("prompt_tokens", req.get("prompt_tokens"))
    completion_tokens = (usage or {}).get("completion_tokens", len(token_times))
    if usage is None:
        # Fallback: SSE chunks should be one token each with stream_interval=1.
        completion_tokens = len(token_times)
    ttft = (first_time - t_start) if first_time is not None else None
    e2e = t_end - t_start
    tpot = None
    if first_time is not None and last_time is not None and completion_tokens and completion_tokens > 1:
        tpot = (last_time - first_time) / (completion_tokens - 1)
    decode_span = (last_time - first_time) if (first_time is not None and last_time is not None) else None
    return {
        "id": req.get("id"),
        "label": req.get("label", req.get("length_class", "unknown")),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "status": status,
        "error": error,
        "t_start": t_start,
        "t_first": first_time,
        "t_end": t_end,
        "ttft_s": ttft,
        "tpot_s": tpot,
        "e2e_s": e2e,
        "decode_span_s": decode_span,
        "text_chars": text_chars,
    }


async def run(args: argparse.Namespace) -> dict[str, Any]:
    dataset = [json.loads(line) for line in Path(args.dataset).read_text().splitlines() if line.strip()]
    if args.limit:
        dataset = dataset[: args.limit]
    requests = dataset * args.repeat if args.repeat > 1 else dataset
    if args.repeat > 1:
        for i, r in enumerate(requests):
            r["id"] = f"{r.get('id', i)}_r{i // len(dataset)}"

    base = args.base_url.rstrip("/")
    connector = aiohttp.TCPConnector(limit=0, limit_per_host=0, force_close=False)
    timeout = aiohttp.ClientTimeout(total=args.request_timeout, sock_read=args.request_timeout)
    sem = asyncio.Semaphore(args.concurrency)
    arrival_mode = getattr(args, "arrival_mode", "closed")
    burst_size = int(getattr(args, "burst_size", 0) or 0)
    burst_interval = float(getattr(args, "burst_interval", 0.0) or 0.0)
    metrics: list[dict[str, Any]] = []
    stop_evt = asyncio.Event()

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        sampler = asyncio.create_task(metrics_sampler(session, base, stop_evt, metrics))

        async def bounded(req: dict[str, Any]) -> dict[str, Any]:
            async with sem:
                return await one_request(session, base, args.model, req, args.max_tokens)

        wall_start = time.perf_counter()
        if arrival_mode == "burst":
            # Personal burst-arrival extension: release requests in synchronized waves
            # without client-side concurrency smoothing, so bursts reach the server queue.
            bs = burst_size if burst_size > 0 else max(1, args.concurrency)
            tasks = []
            for gi in range(0, len(requests), bs):
                group = requests[gi:gi + bs]
                for req in group:
                    tasks.append(asyncio.create_task(one_request(session, base, args.model, req, args.max_tokens)))
                if gi + bs < len(requests) and burst_interval > 0:
                    await asyncio.sleep(burst_interval)
            results = await asyncio.gather(*tasks)
        else:
            results = await asyncio.gather(*[bounded(r) for r in requests])
        wall_end = time.perf_counter()
        stop_evt.set()
        await sampler

    ok = [r for r in results if r["error"] is None and r["completion_tokens"]]
    errors = [r for r in results if r["error"] is not None or not r["completion_tokens"]]
    duration = wall_end - wall_start
    total_prompt = sum((r["prompt_tokens"] or 0) for r in ok)
    total_completion = sum((r["completion_tokens"] or 0) for r in ok)

    def metric_for(label: str | None = None) -> dict[str, Any]:
        subset = [r for r in ok if label is None or r["label"] == label]
        return {
            "count": len(subset),
            "ttft_s": stats([r["ttft_s"] for r in subset]),
            "tpot_s": stats([r["tpot_s"] for r in subset]),
            "e2e_s": stats([r["e2e_s"] for r in subset]),
            "decode_span_s": stats([r["decode_span_s"] for r in subset]),
            "prompt_tokens": stats([float(r["prompt_tokens"] or 0) for r in subset]),
            "completion_tokens": stats([float(r["completion_tokens"] or 0) for r in subset]),
        }

    labels = sorted({r["label"] for r in ok})
    kv_vals = [m["kv_cache_usage"] for m in metrics if m.get("kv_cache_usage") is not None]
    run_vals = [m["running"] for m in metrics if m.get("running") is not None]
    wait_vals = [m["waiting"] for m in metrics if m.get("waiting") is not None]
    summary = {
        "tag": args.tag,
        "model": args.model,
        "dataset": str(args.dataset),
        "workload": args.workload,
        "concurrency": args.concurrency,
        "arrival_mode": arrival_mode,
        "burst_size": burst_size,
        "burst_interval_s": burst_interval,
        "num_requests": len(requests),
        "num_ok": len(ok),
        "num_errors": len(errors),
        "errors_sample": errors[:3],
        "duration_s": round(duration, 4),
        "output_throughput_tok_s": round(total_completion / duration, 3) if duration > 0 else None,
        "total_throughput_tok_s": round((total_prompt + total_completion) / duration, 3) if duration > 0 else None,
        "prompt_throughput_tok_s": round(total_prompt / duration, 3) if duration > 0 else None,
        "req_per_s": round(len(ok) / duration, 3) if duration > 0 else None,
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_completion,
        "all": metric_for(),
        "by_label": {label: metric_for(label) for label in labels},
        "metrics": {
            "samples": len(metrics),
            "kv_cache_usage_max": max(kv_vals) if kv_vals else None,
            "kv_cache_usage_mean": round(statistics.fmean(kv_vals), 4) if kv_vals else None,
            "running_max": max(run_vals) if run_vals else None,
            "waiting_max": max(wait_vals) if wait_vals else None,
            "waiting_mean": round(statistics.fmean(wait_vals), 3) if wait_vals else None,
        },
        "sampled_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "args": vars(args),
    }
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        req_out = out.with_suffix(".requests.jsonl")
        with req_out.open("w") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        metrics_out = out.with_suffix(".metrics.json")
        metrics_out.write_text(json.dumps(metrics))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen3-4b")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--workload", default="")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--arrival-mode", choices=["closed", "burst"], default="closed")
    parser.add_argument("--burst-size", type=int, default=0)
    parser.add_argument("--burst-interval", type=float, default=0.0)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=0)
    parser.add_argument("--request-timeout", type=float, default=600.0)
    parser.add_argument("--tag", default="run")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    if not args.workload:
        args.workload = Path(args.dataset).stem
    asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())