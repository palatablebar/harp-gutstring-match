"""Command-line interface for demo, benchmark, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Sequence

from .http_api import create_http_server
from .pipeline import HarpMatchPipeline
from .string_parity_audit import (
    StringParityAuditor,
    build_sample_catalog,
    build_sample_query,
)
from .versioned_pipeline import VersionedHarpPipeline
from .decay_rule_registry import DECAY_RULE_V2


def run_demo_payload(db_path: str = ":memory:") -> dict[str, Any]:
    """Run an end-to-end concert-harp gut-string recommendation demonstration."""
    pipeline = HarpMatchPipeline(db_path=db_path)
    try:
        query = build_sample_query()
        batch_1 = build_sample_catalog(count=8, start_seq=1)
        batch_2 = build_sample_catalog(count=6, start_seq=51)
        rec_1 = pipeline.recommend_batch("demo-batch-01", batch_1, query, expected_epoch=0)
        rec_2 = pipeline.recommend_batch("demo-batch-02", batch_2, query, expected_epoch=1)
        state = pipeline.snapshot_state()
        return {
            "command": "demo",
            "batch_1_epoch": rec_1["epoch_id"],
            "batch_2_epoch": rec_2["epoch_id"],
            "active_count": state["ranking"]["active_count"],
            "total_score_micro": state["ranking"]["total_score_micro"],
            "top_k": state["ranking"]["top_k"],
            "weights": state["weights"],
        }
    finally:
        pipeline.close()


def run_bench_payload(items: int = 600, batches: int = 12) -> dict[str, Any]:
    """Run streaming micro-batch benchmark and return JSON metrics."""
    auditor = StringParityAuditor()
    metrics = auditor.run_benchmark(items=items, batches=batches)
    return {"command": "bench", **metrics.to_dict()}


def run_dual_bench_payload(items: int = 600, batches: int = 12) -> dict[str, Any]:
    """Benchmark v1 and v2 decay lanes side by side under identical full load."""
    auditor = StringParityAuditor()
    return {
        "command": "dual-bench",
        **auditor.run_dual_rule_benchmark(items=items, batches=batches),
    }


def run_cutover_payload(items: int = 600, batches: int = 12) -> dict[str, Any]:
    """Run all hard gates and emit the evidence-based v1->v2 cutover decision."""
    pipeline = VersionedHarpPipeline()
    try:
        decision = pipeline.evaluate_cutover(
            candidate_rule=DECAY_RULE_V2,
            bench_items=items,
            bench_batches=batches,
        )
        return {"command": "cutover-check", **decision}
    finally:
        pipeline.close()


def run_fault_replay_payload() -> dict[str, Any]:
    """Run six-mode parity, rollback, withdrawal, and quarantine verification."""
    auditor = StringParityAuditor()
    report = auditor.run_fault_replay()
    return {"command": "fault-replay", **report.to_dict()}


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser with demo, bench, fault-replay, and serve subcommands."""
    parser = argparse.ArgumentParser(
        prog="harp_gutstring_match",
        description="Concert-harp gut-string tension and octave ranking engine CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_cmd = sub.add_parser("demo", help="Run a sample concert-harp matching demo")
    demo_cmd.add_argument(
        "--db",
        default=os.environ.get("HARP_DB_PATH", ":memory:"),
        help="SQLite ledger database path (default: :memory:)",
    )

    bench_cmd = sub.add_parser("bench", help="Run tracemalloc streaming benchmark")
    bench_cmd.add_argument("--items", type=int, default=600, help="Total candidate items")
    bench_cmd.add_argument("--batches", type=int, default=12, help="Number of micro-batches")

    dual_cmd = sub.add_parser(
        "dual-bench",
        help="Benchmark legacy v1 and pilot v2 decay lanes under identical load",
    )
    dual_cmd.add_argument("--items", type=int, default=600, help="Total candidate items per lane")
    dual_cmd.add_argument("--batches", type=int, default=12, help="Number of micro-batches per lane")

    cutover_cmd = sub.add_parser(
        "cutover-check",
        help="Run parity, rollback reconciliation, and performance cutover gates",
    )
    cutover_cmd.add_argument("--items", type=int, default=600, help="Benchmark items per lane")
    cutover_cmd.add_argument("--batches", type=int, default=12, help="Benchmark batches per lane")

    sub.add_parser(
        "fault-replay",
        help="Run six-mode parity, idempotency, withdrawal, and rollback replay",
    )

    serve_cmd = sub.add_parser("serve", help="Start standard-library HTTP API server")
    serve_cmd.add_argument("--host", default="0.0.0.0", help="Bind host address")
    serve_cmd.add_argument("--port", type=int, default=8000, help="Bind port number")
    serve_cmd.add_argument(
        "--db",
        default=os.environ.get("HARP_DB_PATH", ":memory:"),
        help="SQLite WAL ledger file path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit status."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        payload = run_demo_payload(db_path=args.db)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.command == "bench":
        payload = run_bench_payload(items=args.items, batches=args.batches)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.command == "dual-bench":
        payload = run_dual_bench_payload(items=args.items, batches=args.batches)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.command == "cutover-check":
        payload = run_cutover_payload(items=args.items, batches=args.batches)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if payload.get("can_cut_over") else 2

    if args.command == "fault-replay":
        payload = run_fault_replay_payload()
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if payload.get("all_passed") else 1

    if args.command == "serve":
        pipeline = HarpMatchPipeline(db_path=args.db)
        versioned = VersionedHarpPipeline()
        server = create_http_server(
            args.host, args.port, pipeline, versioned_pipeline=versioned
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return 0
        finally:
            server.server_close()
            versioned.close()
            pipeline.close()
        return 0

    parser.print_help(sys.stderr)
    return 2
