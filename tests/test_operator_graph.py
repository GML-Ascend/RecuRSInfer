"""Mechanism and file contract for profiled discovery and unprofiled acceptance."""

import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from recursinfer.exchange import (
    profile_rows,
    publish,
    publish_once,
    receive,
    verify_candidate,
)
from recursinfer.operator_graph import MODE, decode_windows, signature
from recursinfer.operator_run import run
from recursinfer.records import read
from recursinfer.replay import digest, save


def runtime(profiling=False, port=18149):
    graph = dict(
        mode=0, cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[1, 2, 4, 8, 12, 16]
    )
    args = [
        "model",
        "--port",
        str(port),
        "--scheduler-cls",
        "recursinfer.scheduler.ReplayScheduler",
        "--compilation-config",
        json.dumps(graph),
        "--tensor-parallel-size",
        "2",
        "--max-model-len",
        "12288",
        "--max-num-seqs",
        "16",
        "--max-num-batched-tokens",
        "4096",
        "--num-gpu-blocks-override",
        "48",
        "--no-async-scheduling",
        "--no-enable-prefix-caching",
    ]
    if profiling:
        cfg = dict(
            profiler="torch", torch_profiler_record_shapes=True, torch_profiler_dir="/tmp/profile"
        )
        args += ["--profiler-config", json.dumps(cfg)]
    return dict(
        argv=args, model_config_sha256="test", versions={"vllm": "test"}, proof=["graph"], active=True
    )


class OperatorGraphTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.queue = self.root / "queue"
        trace = [{"id": 1}]
        wave = dict(
            wave="abc", trace_hash=digest(trace), output_hash="same", correct=1, total=1, peak_kv=0.1
        )
        publish_once(self.root / "waves/abc.json", dict(wave, trace=trace))
        save(self.root / "profile-run.json", dict(profile=wave, reference=wave, runtime=runtime(True)))
        events = [
            dict(wave="abc", event="step", time_ns=i * 10000, tokens=sum(cost), per_request=cost)
            for i, cost in enumerate(([5], [1, 6], [1, 1], [1]), 1)
        ]
        events.append(dict(wave="abc", event="release", time_ns=50000))
        (self.root / "engine.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        for rank in range(2):
            root = self.root / "profile" / str(rank)
            root.mkdir(parents=True)
            with (root / "kernel_details.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(
                    [
                        "Type",
                        "Start Time(us)",
                        "Duration(us)",
                        "Input Shapes",
                        "Input Data Types",
                        "Output Shapes",
                    ]
                )
                for name, start in (
                    ("prefill", 10),
                    ("mixed", 20),
                    ("MatMul", 30),
                    ("hcom_allReduce", 35),
                    ("MatMul", 40),
                    ("outside", 50),
                ):
                    w.writerow([name, start, 2, "1,4", "BF16", "1,4"])

    def task(self):
        publish(self.root, self.queue, 3, "model", "test", "test")
        paths = list((self.queue / "outbox").glob("*.json"))
        self.assertEqual(len(paths), 1)
        return read(paths[0])

    def test_archived_scheduler_name_preserves_graph_identity(self):
        archived = runtime()
        pos = archived["argv"].index("--scheduler-cls") + 1
        archived["argv"][pos] = "rsiloop.scheduler.ReplayScheduler"
        self.assertEqual(signature(archived, profiling=False), signature(runtime(), profiling=False))
        archived["argv"][pos] = "other.scheduler.ReplayScheduler"
        with self.assertRaisesRegex(ValueError, "Unknown scheduler"):
            signature(archived, profiling=False)

    def test_profiler_isolated_from_acceptance(self):
        ref = signature(runtime(True), profiling=True)
        self.assertEqual(ref, signature(runtime(False, 18150), profiling=False))
        for settings, profiling in [
            (runtime(True), False),
            (runtime(False), True),
            (dict(runtime(), active=False), False),
            (dict(runtime(), proof=[]), False),
            (dict(runtime(), argv=runtime()["argv"] + ["--enforce-eager"]), False),
        ]:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                signature(settings, profiling=profiling)
        self.assertNotEqual(
            ref, signature(dict(runtime(), model_config_sha256="other"), profiling=False)
        )

    def test_only_decode_task_with_two_ranks(self):
        task = self.task()
        self.assertEqual(task["constraints"]["execution"], MODE)
        self.assertEqual(task["operator"]["op"], "MatMul")
        self.assertEqual(task["operator"]["calls"], 4)
        rank = read(self.root / "operator-ranking.json")
        self.assertEqual(rank["covered_steps"], [2, 2])
        self.assertEqual(rank["total_us"], 12)
        self.assertEqual(task["constraints"]["graph_signature"], rank["graph_signature"])
        self.assertEqual(self.task(), task)

    def test_missing_rank_or_step(self):
        windows = decode_windows(self.root, "abc")
        with self.assertRaises(ValueError):
            profile_rows(self.root / "profile/1", windows)
        with self.assertRaises(ValueError):
            profile_rows(self.root / "profile", windows + [(60000, 70000)])

    def test_reject_mismatched_receipt_and_engine(self):
        from hashlib import sha256

        task = self.task()
        marker = self.root / "fixture"
        marker.write_bytes(b"test")
        incoming = dict(
            schema=1,
            task_id=task["task_id"],
            version="test",
            workspace_bytes=0,
            precision_pass=True,
            before_us=2,
            after_us=1,
            device="test",
            runtime="test",
            artifact_sha256=sha256(marker.read_bytes()).hexdigest(),
            **{k: task["operator"][k] for k in ("op", "input_types", "input_shapes")},
        )
        for mode, expected in (("eager", "rejected"), (MODE, "pending_replay")):
            name = mode + ".json"
            publish_once(self.queue / "inbox" / name, dict(incoming, execution=mode))
            entry = receive(self.queue, name)
            self.assertEqual(entry["status"], expected)
        roots = [self.root / name for name in ("control", "candidate")]
        for root in roots:
            root.mkdir()
        deployment = self.root / "trusted.json"
        settings = dict(
            roots=list(map(str, roots)),
            ports=[18149, 18150],
            artifact=str(marker),
            model="model",
            device="test",
            runtime="test",
            version="test",
            tp=2,
        )
        # Exercise the checks on Windows as well. Linux uses the actual advisory locks.
        modules = {"fcntl": MagicMock()} if sys.platform == "win32" else {}
        with (
            patch.dict(sys.modules, modules),
            patch("recursinfer.exchange.inspect_service") as inspect,
            patch("recursinfer.exchange.Replay") as replay,
        ):
            for mode, peer in (
                ("eager", runtime()),
                (MODE, runtime(True)),
                (MODE, dict(runtime(), model_config_sha256="other")),
            ):
                save(deployment, dict(settings, execution=mode))
                inspect.side_effect = [runtime(), peer]
                with self.assertRaises(ValueError):
                    verify_candidate(self.root, self.queue, entry["receipt_sha256"], deployment)
                replay.assert_not_called()

    def test_refuse_shared_devices(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            run("check", self.root, self.root, "0,1", 18001, self.root, self.queue, "1,2")

    @unittest.skipUnless(sys.platform == "linux", "Linux service launcher")
    def test_graph_launch_ignores_conflicting_environment(self):
        # Inspect the command without importing vLLM or accessing a device.
        stub = self.root / "vllm"
        stub.write_text('#!/bin/sh\nprintf "%s\\n" "$RSI_EXEC" "$@"\n')
        stub.chmod(0o700)
        launcher = Path(__file__).resolve().parents[1] / "serve.sh"
        for mode in (None, "eager"):
            env = dict(
                os.environ,
                MODEL="test",
                RSI_RUN=str(self.root),
                PROFILE="0",
                PATH=str(self.root) + os.pathsep + os.environ["PATH"],
            )
            env.pop("RSI_EXEC", None)
            if mode:
                env["RSI_EXEC"] = mode
            args = subprocess.check_output(["bash", str(launcher)], env=env, text=True).splitlines()
            self.assertEqual(args[0], MODE)
            self.assertEqual(
                args[args.index("--scheduler-cls") + 1], "recursinfer.scheduler.ReplayScheduler"
            )
            self.assertNotIn("--enforce-eager", args)
            self.assertNotIn("--profiler-config", args)
            cfg = json.loads(args[args.index("--compilation-config") + 1])
            self.assertEqual(cfg["cudagraph_mode"], "FULL_DECODE_ONLY")

    def test_published_summary_matches_guide(self):
        repo = Path(__file__).resolve().parents[1]
        summary = read(repo / "examples/operator-summary.json")
        guide = (repo / "docs/OPERATOR.md").read_text(encoding="utf8")
        self.assertEqual(summary["execution"], MODE)
        self.assertEqual(summary["covered_steps"], [summary["decode_steps"]] * 2)
        self.assertTrue(summary["dry_run"] and summary["distinct_services"])
        self.assertFalse(summary["passed"] or summary["profiler_during_acceptance"])
        self.assertEqual(summary["matched_requests_per_arm"], summary["pairs"] * 16)
        for op in summary["operators"]:
            shape = "、".join(v.replace(",", "×") for v in op["input_shapes"].split(";")[:2])
            self.assertIn(
                f"| {op['op']} | {shape} | {op['calls']} | {op['device_us'] / 1000:.3f} | "
                f"{op['median_us']:.2f} |",
                guide,
            )
