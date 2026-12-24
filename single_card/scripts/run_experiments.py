#!/usr/bin/env python3
"""Run a list of vLLM-Ascend server configs and benchmark workloads sequentially."""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path


def get_hbm_mb() -> tuple[int | None, int | None]:
    try:
        r = subprocess.run(["bash", "-lc", "source /usr/local/Ascend/cann-9.2.1/set_env.sh && npu-smi info"],
                           capture_output=True, text=True, timeout=10)
        pairs = re.findall(r"(\d+)\s*/\s*(\d+)\s*\|", r.stdout)
        pairs = [(int(a), int(b)) for a, b in pairs if int(b) > 1000]
        if pairs:
            return pairs[-1]
    except Exception:
        pass
    return None, None


class HbmMonitor(threading.Thread):
    def __init__(self, interval: float = 0.5):
        super().__init__(daemon=True)
        self.interval = interval
        self.stop_evt = threading.Event()
        self.samples: list[int] = []
        self.total_mb: int | None = None

    def run(self):
        while not self.stop_evt.is_set():
            used, total = get_hbm_mb()
            if used is not None:
                self.samples.append(used)
                self.total_mb = total
            self.stop_evt.wait(self.interval)

    def stop(self):
        self.stop_evt.set()
        self.join(timeout=5)
        return (max(self.samples) if self.samples else None), (self.samples[0] if self.samples else None), self.total_mb


def wait_health(port: int, proc: subprocess.Popen, timeout_s: float = 600.0) -> bool:
    url = f"http://127.0.0.1:{port}/health"
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def warmup(port: int, model: str) -> bool:
    payload = json.dumps({
        "model": model, "prompt": "hello", "max_tokens": 4,
        "temperature": 0.0, "stream": False,
    }).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=payload,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status == 200
    except Exception as e:
        print("warmup failed:", e, flush=True)
        return False


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model-path", default="/opt/atomgit/models/Qwen3-4B")
    ap.add_argument("--served-model-name", default="qwen3-4b")
    ap.add_argument("--data-dir", default="/opt/atomgit/week1/data")
    ap.add_argument("--bench", default="/opt/atomgit/week1/bench/bench_client.py")
    ap.add_argument("--overlay-dir", default="/opt/atomgit/week1/overlay")
    ap.add_argument("--only-tag", default="")
    args = ap.parse_args()

    plan = json.loads(Path(args.plan).read_text())
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    all_jsonl = results_dir / "all_results.jsonl"

    for cfg in plan["configs"]:
        tag = cfg["tag"]
        if args.only_tag and tag != args.only_tag:
            continue
        print(f"\n===== CONFIG {tag} =====", flush=True)
        log_path = results_dir / f"server_{tag}.log"
        env = os.environ.copy()
        env["PYTHONPATH"] = str(args.overlay_dir) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env.update(cfg.get("env", {}))
        server_args = [
            "/opt/venv/bin/vllm", "serve",
            "--model", args.model_path,
            "--served-model-name", args.served_model_name,
            "--host", "127.0.0.1",
            "--port", str(args.port),
            "--trust-remote-code",
            "--dtype", "bfloat16",
            "--max-model-len", "4608",
            "--gpu-memory-utilization", "0.90",
            "--max-num-seqs", "32",
            "--max-num-batched-tokens", "8192",
            "--no-enable-prefix-caching",
            "--enforce-eager",
            "--disable-log-requests",
        ] + cfg.get("server_args", [])
        cmd = ("source /usr/local/Ascend/cann-9.2.1/set_env.sh && "
               "source /usr/local/Ascend/nnal/atb/set_env.sh && exec ") + " ".join(
            "'" + a.replace("'", "'\\''") + "'" for a in server_args
        )
        print("CMD:", cmd, flush=True)
        print("ENV:", cfg.get("env", {}), flush=True)
        with open(log_path, "w") as lf:
            proc = subprocess.Popen(["bash", "-lc", cmd], stdout=lf, stderr=subprocess.STDOUT,
                                    env=env, start_new_session=True)
        ok = wait_health(args.port, proc, timeout_s=cfg.get("startup_timeout", 600))
        if not ok:
            print(f"server failed to start for {tag}, rc={proc.poll()}", flush=True)
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
            tail = log_path.read_text(errors="ignore")[-4000:]
            print(tail, flush=True)
            (results_dir / f"FAILED_{tag}.txt").write_text(tail)
            continue
        if not warmup(args.port, args.served_model_name):
            print("warmup failed, continuing anyway", flush=True)
        time.sleep(2.0)

        for wl in cfg["workloads"]:
            dataset = str(Path(args.data_dir) / wl["dataset"])
            workload = wl.get("workload", Path(wl["dataset"]).stem)
            out = results_dir / f"{tag}__{workload}__c{wl['concurrency']}.json"
            if out.exists() and wl.get("skip_existing", True):
                print("skip existing", out, flush=True)
                continue
            mon = HbmMonitor(interval=0.5)
            mon.start()
            bench_args = [
                "/opt/venv/bin/python", args.bench,
                "--base-url", f"http://127.0.0.1:{args.port}",
                "--model", args.served_model_name,
                "--dataset", dataset,
                "--workload", workload,
                "--concurrency", str(wl["concurrency"]),
                "--repeat", str(wl.get("repeat", 1)),
                "--limit", str(wl.get("limit", 0)),
                "--tag", tag,
                "--out", str(out),
            ] + [str(x) for x in wl.get("bench_args", [])]
            print("BENCH:", " ".join(bench_args), flush=True)
            br = subprocess.run(bench_args, capture_output=True, text=True, timeout=wl.get("timeout", 1200))
            peak, idle, total = mon.stop()
            if br.returncode != 0:
                print("bench failed rc", br.returncode, br.stderr[-1000:], flush=True)
                continue
            summary = json.loads(out.read_text())
            summary["npu_hbm_peak_mb"] = peak
            summary["npu_hbm_idle_mb"] = idle
            summary["npu_hbm_total_mb"] = total
            summary["server_config"] = {"tag": tag, "env": cfg.get("env", {}), "server_args": cfg.get("server_args", [])}
            out.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
            with all_jsonl.open("a") as f:
                flat = {k: summary.get(k) for k in [
                    "tag", "workload", "concurrency", "num_requests", "num_errors", "duration_s",
                    "output_throughput_tok_s", "total_throughput_tok_s", "req_per_s",
                    "npu_hbm_peak_mb", "npu_hbm_total_mb",
                ]}
                flat["all_ttft_mean"] = summary["all"]["ttft_s"]["mean"]
                flat["all_ttft_p95"] = summary["all"]["ttft_s"]["p95"]
                flat["all_tpot_mean"] = summary["all"]["tpot_s"]["mean"]
                flat["all_tpot_p95"] = summary["all"]["tpot_s"]["p95"]
                flat["all_e2e_p95"] = summary["all"]["e2e_s"]["p95"]
                for lab in ("short", "long"):
                    if lab in summary.get("by_label", {}):
                        flat[f"{lab}_ttft_mean"] = summary["by_label"][lab]["ttft_s"]["mean"]
                        flat[f"{lab}_ttft_p95"] = summary["by_label"][lab]["ttft_s"]["p95"]
                        flat[f"{lab}_tpot_mean"] = summary["by_label"][lab]["tpot_s"]["mean"]
                        flat[f"{lab}_tpot_p95"] = summary["by_label"][lab]["tpot_s"]["p95"]
                flat["kv_usage_max"] = summary["metrics"]["kv_cache_usage_max"]
                flat["waiting_max"] = summary["metrics"]["waiting_max"]
                f.write(json.dumps(flat, ensure_ascii=False) + "\n")
            print(f"[{tag} {workload} c{wl['concurrency']}] ok={summary['num_ok']}/{summary['num_requests']} "
                  f"out_tps={summary['output_throughput_tok_s']:.1f} "
                  f"ttft_p95={summary['all']['ttft_s']['p95']} "
                  f"tpot_p95={summary['all']['tpot_s']['p95']} hbm_peak={peak}MB", flush=True)
            time.sleep(2.0)

        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            pass
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        time.sleep(3.0)
        print(f"===== DONE {tag} =====", flush=True)
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()