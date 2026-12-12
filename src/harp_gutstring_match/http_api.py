"""Standard-library HTTP API server and directly testable in-process dispatcher."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import urlparse

from .harp_ckpt_ledger import (
    BatchNotFoundError,
    EpochConflictError,
    LedgerError,
    PayloadConflictError,
)
from .pipeline import HarpMatchPipeline
from .string_pool_slice import AcousticQuery, GutStringRecord
from .timbre_rank_step import StaleEpochError
from .versioned_pipeline import VersionedHarpPipeline
from .decay_rule_registry import (
    DECAY_RULE_V1,
    DECAY_RULE_V2,
    SUPPORTED_DECAY_RULES,
    UnknownDecayRuleError,
)

API_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service liveness and active epoch"},
    {"method": "GET", "path": "/routes", "description": "Registered HTTP endpoint catalog"},
    {
        "method": "POST",
        "path": "/api/v1/strings/recommend",
        "description": "Score and rank a gut-string candidate batch with WAL commit",
    },
    {
        "method": "GET",
        "path": "/api/v1/strings/state",
        "description": "Inspect active epoch, weights, Top-K snapshot, and quarantined lots",
    },
    {
        "method": "POST",
        "path": "/api/v1/strings/rollback",
        "description": "Roll back ledger to target epoch and fence downstream modules",
    },
    {
        "method": "POST",
        "path": "/api/v1/strings/parity",
        "description": "Run six-mode batch and permutation parity verification",
    },
    {
        "method": "POST",
        "path": "/api/v2/strings/recommend",
        "description": "Version-pinned recommendation routed to one decay-rule lane",
    },
    {
        "method": "GET",
        "path": "/api/v2/strings/lane",
        "description": "Inspect a versioned lane snapshot, weights, and reconciliation",
    },
    {
        "method": "POST",
        "path": "/api/v2/strings/rollback",
        "description": "Roll back one versioned lane without touching the other lane",
    },
    {
        "method": "POST",
        "path": "/api/v2/strings/parity",
        "description": "Six-mode parity audit pinned to one decay-rule version",
    },
    {
        "method": "POST",
        "path": "/api/v2/strings/cutover-check",
        "description": "Run all hard gates and return the evidence-based cutover decision",
    },
)


class HarpApiDispatcher:
    """Socket-free JSON request dispatcher backing the threaded HTTP server."""

    def __init__(
        self,
        pipeline: HarpMatchPipeline,
        versioned_pipeline: VersionedHarpPipeline | None = None,
    ) -> None:
        self._pipeline = pipeline
        self._versioned = versioned_pipeline

    @staticmethod
    def _parse_rule(raw_rule: Any) -> str:
        rule = str(raw_rule or DECAY_RULE_V1)
        if rule not in SUPPORTED_DECAY_RULES:
            raise UnknownDecayRuleError(
                f"Unknown decay_rule {rule!r}; supported: {list(SUPPORTED_DECAY_RULES)}"
            )
        return rule

    def _require_versioned(self) -> VersionedHarpPipeline:
        if self._versioned is None:
            raise LedgerError("Versioned dual-lane pipeline is not enabled")
        return self._versioned

    def dispatch(
        self,
        method: str,
        raw_path: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Route an HTTP method and path to the matching pipeline handler."""
        verb = method.upper()
        path = urlparse(raw_path).path
        body = payload or {}

        try:
            if verb == "GET" and path == "/healthz":
                state = self._pipeline.snapshot_state()
                return (
                    int(HTTPStatus.OK),
                    {
                        "status": "ok",
                        "service": "harp_gutstring_match",
                        "active_epoch": state["active_epoch"]["epoch_id"],
                        "journal_mode": state["journal_mode"],
                    },
                )

            if verb == "GET" and path == "/routes":
                return int(HTTPStatus.OK), {"routes": list(API_ROUTES)}

            if verb == "GET" and path == "/api/v1/strings/state":
                return int(HTTPStatus.OK), self._pipeline.snapshot_state()

            if verb == "POST" and path == "/api/v1/strings/recommend":
                batch_key = str(body.get("batch_key", "")).strip()
                if not batch_key:
                    return int(HTTPStatus.BAD_REQUEST), {"error": "batch_key is required"}
                if "query" not in body or "records" not in body:
                    return (
                        int(HTTPStatus.BAD_REQUEST),
                        {"error": "Both query and records fields are required"},
                    )
                query = AcousticQuery.from_dict(body["query"])
                records = [GutStringRecord.from_dict(item) for item in body["records"]]
                expected_epoch = body.get("expected_epoch")
                apply_step = bool(body.get("apply_weight_step", True))
                top_k = body.get("top_k")
                result = self._pipeline.recommend_batch(
                    batch_key=batch_key,
                    records=records,
                    query=query,
                    expected_epoch=int(expected_epoch) if expected_epoch is not None else None,
                    apply_weight_step=apply_step,
                    top_k=int(top_k) if top_k is not None else None,
                )
                return int(HTTPStatus.OK), result

            if verb == "POST" and path == "/api/v1/strings/rollback":
                if "target_epoch" not in body:
                    return int(HTTPStatus.BAD_REQUEST), {"error": "target_epoch is required"}
                result = self._pipeline.rollback_version(int(body["target_epoch"]))
                return int(HTTPStatus.OK), result

            if verb == "POST" and path == "/api/v1/strings/parity":
                records_raw = body.get("records")
                query_raw = body.get("query")
                records = (
                    [GutStringRecord.from_dict(item) for item in records_raw]
                    if records_raw is not None
                    else None
                )
                query = AcousticQuery.from_dict(query_raw) if query_raw is not None else None
                micro_size = int(body.get("micro_batch_size", 3))
                report = self._pipeline.run_parity_audit(
                    records=records,
                    query=query,
                    micro_batch_size=micro_size,
                )
                return int(HTTPStatus.OK), report

            if verb == "POST" and path == "/api/v2/strings/recommend":
                versioned = self._require_versioned()
                batch_key = str(body.get("batch_key", "")).strip()
                if not batch_key:
                    return int(HTTPStatus.BAD_REQUEST), {"error": "batch_key is required"}
                if "query" not in body or "records" not in body:
                    return (
                        int(HTTPStatus.BAD_REQUEST),
                        {"error": "Both query and records fields are required"},
                    )
                rule = self._parse_rule(body.get("decay_rule", DECAY_RULE_V1))
                query = AcousticQuery.from_dict(body["query"])
                records = [GutStringRecord.from_dict(item) for item in body["records"]]
                result = versioned.recommend_versioned_batch(
                    batch_key=batch_key,
                    records=records,
                    query=query,
                    decay_rule=rule,
                    expected_epoch=(
                        int(body["expected_epoch"])
                        if body.get("expected_epoch") is not None
                        else None
                    ),
                    apply_weight_step=bool(body.get("apply_weight_step", True)),
                    top_k=int(body["top_k"]) if body.get("top_k") is not None else None,
                )
                return int(HTTPStatus.OK), result

            if verb == "GET" and path == "/api/v2/strings/lane":
                versioned = self._require_versioned()
                rule = self._parse_rule(body.get("decay_rule", DECAY_RULE_V1))
                return int(HTTPStatus.OK), versioned.lane_snapshot(rule)

            if verb == "POST" and path == "/api/v2/strings/rollback":
                versioned = self._require_versioned()
                if "target_epoch" not in body:
                    return int(HTTPStatus.BAD_REQUEST), {"error": "target_epoch is required"}
                rule = self._parse_rule(body.get("decay_rule", DECAY_RULE_V1))
                result = versioned.rollback_lane(rule, int(body["target_epoch"]))
                return int(HTTPStatus.OK), result

            if verb == "POST" and path == "/api/v2/strings/parity":
                versioned = self._require_versioned()
                rule = self._parse_rule(body.get("decay_rule", DECAY_RULE_V2))
                records_raw = body.get("records")
                query_raw = body.get("query")
                records = (
                    [GutStringRecord.from_dict(item) for item in records_raw]
                    if records_raw is not None
                    else None
                )
                query = AcousticQuery.from_dict(query_raw) if query_raw is not None else None
                report = versioned.run_versioned_parity(
                    rule,
                    records=records,
                    query=query,
                    micro_batch_size=int(body.get("micro_batch_size", 3)),
                )
                return int(HTTPStatus.OK), report

            if verb == "POST" and path == "/api/v2/strings/cutover-check":
                versioned = self._require_versioned()
                rule = self._parse_rule(body.get("decay_rule", DECAY_RULE_V2))
                decision = versioned.evaluate_cutover(
                    candidate_rule=rule,
                    bench_items=int(body.get("bench_items", 600)),
                    bench_batches=int(body.get("bench_batches", 12)),
                )
                return int(HTTPStatus.OK), decision

            return int(HTTPStatus.NOT_FOUND), {"error": f"Unknown route {verb} {path}"}

        except (EpochConflictError, PayloadConflictError, StaleEpochError) as exc:
            return int(HTTPStatus.CONFLICT), {"error": str(exc)}
        except (BatchNotFoundError, LedgerError, KeyError, TypeError, ValueError) as exc:
            return int(HTTPStatus.BAD_REQUEST), {"error": str(exc)}


def create_http_server(
    host: str,
    port: int,
    pipeline: HarpMatchPipeline,
    versioned_pipeline: VersionedHarpPipeline | None = None,
) -> ThreadingHTTPServer:
    """Build a ThreadingHTTPServer backed by HarpApiDispatcher."""
    dispatcher = HarpApiDispatcher(pipeline, versioned_pipeline=versioned_pipeline)

    class _HarpRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, body: dict[str, Any]) -> None:
            encoded = json.dumps(body, sort_keys=True).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            status, body = dispatcher.dispatch("GET", self.path, None)
            self._send_json(status, body)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw.decode("utf-8")) if raw else {}
            except json.JSONDecodeError as exc:
                self._send_json(
                    int(HTTPStatus.BAD_REQUEST),
                    {"error": f"Invalid JSON payload: {exc}"},
                )
                return
            if not isinstance(parsed, dict):
                self._send_json(
                    int(HTTPStatus.BAD_REQUEST),
                    {"error": "JSON body must be an object"},
                )
                return
            status, body = dispatcher.dispatch("POST", self.path, parsed)
            self._send_json(status, body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), _HarpRequestHandler)
