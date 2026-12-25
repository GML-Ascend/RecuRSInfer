"""Exercise a real loopback replay with an explicitly non-deployable test receipt."""

import argparse
from hashlib import sha256
from pathlib import Path

from .exchange import publish_once, receive, verify_candidate
from .operator_graph import MODE
from .records import read


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=Path("runs/profile"))
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--port", type=int, default=18149)
    cli.add_argument("--peer-root", type=Path)
    cli.add_argument("--peer-port", type=int)
    cli.add_argument("--queue", type=Path, default=Path("operator-queue"))
    cli.add_argument("--fixture", type=Path, default=Path("runs/queue-check"))
    cli.add_argument(
        "--source-only", action="store_true", help="Dry rehearsal on the original trace only"
    )
    cli.add_argument("--operator")
    cli.add_argument("--input-prefix")
    args = cli.parse_args()
    if (args.peer_root is None) != (args.peer_port is None):
        cli.error("Supply both peer root and port")
    directory = args.fixture
    exchange = directory / "sandbox"
    wave = read(args.source / "profile-run.json")["profile"]["wave"]
    tasks = [read(f) for f in (args.queue / "outbox").glob("*.json")]
    task = min(
        (
            t
            for t in tasks
            if t["profile_wave"] == wave
            and t["constraints"]["execution"] == MODE
            and (not args.operator or t["operator"]["op"] == args.operator)
            and (
                not args.input_prefix or t["operator"]["input_shapes"].startswith(args.input_prefix)
            )
        ),
        key=lambda t: t["priority"],
        default=None,
    )
    if not task:
        raise ValueError("No decode-graph task for this capture")
    publish_once(exchange / "outbox" / (task["task_id"] + ".json"), task)
    marker = directory / "not-a-kernel.txt"
    marker.write_bytes(b"PLUMBING TEST ONLY - NO IMPLEMENTATION")
    proof = dict(
        schema=1,
        task_id=task["task_id"],
        version="identity-test",
        artifact_sha256=sha256(marker.read_bytes()).hexdigest(),
        precision_pass=True,
        before_us=2.0,
        after_us=1.0,
        workspace_bytes=0,
        execution=MODE,
        **{k: task["operator"][k] for k in ("op", "input_shapes", "input_types")},
        **{k: task[k] for k in ("device", "runtime")},
    )
    publish_once(exchange / "inbox" / "unverified.json", dict(proof, precision_pass=False))
    if receive(exchange, "unverified.json")["status"] != "rejected":
        raise RuntimeError("Precision gate failure")
    publish_once(exchange / "inbox" / "transport.json", proof)
    response = receive(exchange, "transport.json")
    deployment = directory / "trusted-local.json"
    publish_once(
        deployment,
        {
            "model": task["model"],
            "device": task["device"],
            "runtime": task["runtime"],
            "version": proof["version"],
            "tp": 2,
            "execution": MODE,
            "artifact": str(marker),
            "ports": [args.port, args.peer_port or args.port],
            "roots": [str(args.root), str(args.peer_root or args.root)],
        },
    )
    try:
        result = verify_candidate(
            args.source,
            exchange,
            response["receipt_sha256"],
            deployment,
            dry=True,
            source_only=args.source_only,
        )
    except Exception as error:
        publish_once(
            exchange / "verdicts" / ("failure-" + response["receipt_sha256"] + ".json"),
            {
                "dry_run": True,
                "passed": False,
                "reason": str(error),
                "receipt_sha256": response["receipt_sha256"],
                "task_id": task["task_id"],
            },
        )
        raise
    if result["passed"] or len(result["pairs"]) != 5:
        raise RuntimeError("Dry run must never promote")
    print("IDENTITY_REPLAY_COMPLETE", len(result["pairs"]), result["passed"])


if __name__ == "__main__":
    main()
