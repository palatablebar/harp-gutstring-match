"""HTTP and CLI tests for the versioned dual-lane v2 endpoints and commands."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
from urllib.request import Request, urlopen

from harp_gutstring_match.cli import main as cli_main
from harp_gutstring_match.decay_rule_registry import (
    DECAY_RULE_V1,
    DECAY_RULE_V2,
)
from harp_gutstring_match.http_api import HarpApiDispatcher, create_http_server
from harp_gutstring_match.pipeline import HarpMatchPipeline
from harp_gutstring_match.string_parity_audit import (
    build_sample_catalog,
    build_sample_query,
)
from harp_gutstring_match.versioned_pipeline import VersionedHarpPipeline


def _versioned_body(batch_key: str, rule: str, start_seq: int = 1) -> dict:
    q = build_sample_query()
    recs = build_sample_catalog(count=6, start_seq=start_seq)
    return {
        "batch_key": batch_key,
        "decay_rule": rule,
        "query": {
            "query_id": q.query_id,
            "target_tension_kg": q.target_tension_kg,
            "target_decay_ms": q.target_decay_ms,
            "hall_humidity_pct": q.hall_humidity_pct,
            "preferred_varnish": q.preferred_varnish,
            "cutoff_ts": q.cutoff_ts,
        },
        "records": [r.to_dict() for r in recs],
        "apply_weight_step": True,
        "top_k": 4,
        "expected_epoch": 0,
    }


class TestVersionedHttpApi(unittest.TestCase):
    """Dispatcher-level coverage for version-pinned endpoints."""

    def setUp(self) -> None:
        self.pipeline = HarpMatchPipeline(db_path=":memory:")
        self.versioned = VersionedHarpPipeline()
        self.api = HarpApiDispatcher(
            self.pipeline, versioned_pipeline=self.versioned
        )

    def tearDown(self) -> None:
        self.versioned.close()
        self.pipeline.close()

    def test_routes_catalog_includes_v2_endpoints(self) -> None:
        code, routes = self.api.dispatch("GET", "/routes")
        self.assertEqual(code, 200)
        paths = {r["path"] for r in routes["routes"]}
        for expected in (
            "/api/v2/strings/recommend",
            "/api/v2/strings/lane",
            "/api/v2/strings/rollback",
            "/api/v2/strings/parity",
            "/api/v2/strings/cutover-check",
        ):
            self.assertIn(expected, paths)

    def test_versioned_recommend_isolates_lanes_and_blocks_mixing(self) -> None:
        body = _versioned_body("http-v-b1", DECAY_RULE_V1)
        code, v1 = self.api.dispatch("POST", "/api/v2/strings/recommend", body)
        self.assertEqual(code, 200)
        self.assertEqual(v1["decay_rule"], DECAY_RULE_V1)

        body_v2 = _versioned_body("http-v-b2", DECAY_RULE_V2)
        code, v2 = self.api.dispatch("POST", "/api/v2/strings/recommend", body_v2)
        self.assertEqual(code, 200)
        self.assertEqual(v2["decay_rule"], DECAY_RULE_V2)
        self.assertNotEqual(
            v1["ranking"]["total_score_micro"], v2["ranking"]["total_score_micro"]
        )

        # Rebinding the same batch key to another version is a 400.
        tampered = dict(body)
        tampered["decay_rule"] = DECAY_RULE_V2
        code, err = self.api.dispatch("POST", "/api/v2/strings/recommend", tampered)
        self.assertEqual(code, 400)
        self.assertIn("decay", err["error"])

    def test_unknown_rule_returns_400(self) -> None:
        body = _versioned_body("bad-rule", "decay_future_v9")
        code, err = self.api.dispatch("POST", "/api/v2/strings/recommend", body)
        self.assertEqual(code, 400)
        self.assertIn("decay_rule", err["error"])

    def test_lane_snapshot_versioned_rollback_and_parity(self) -> None:
        body = _versioned_body("lane-b1", DECAY_RULE_V2)
        code, _ = self.api.dispatch("POST", "/api/v2/strings/recommend", body)
        self.assertEqual(code, 200)

        code, snap = self.api.dispatch(
            "GET", "/api/v2/strings/lane", {"decay_rule": DECAY_RULE_V2}
        )
        self.assertEqual(code, 200)
        self.assertEqual(snap["decay_rule"], DECAY_RULE_V2)
        self.assertGreater(snap["ranking"]["active_count"], 0)
        self.assertTrue(snap["totals_reconcile"])

        code, parity = self.api.dispatch(
            "POST",
            "/api/v2/strings/parity",
            {"decay_rule": DECAY_RULE_V2, "micro_batch_size": 3},
        )
        self.assertEqual(code, 200)
        self.assertTrue(parity["all_modes_equal"])

        code, rollback = self.api.dispatch(
            "POST",
            "/api/v2/strings/rollback",
            {"decay_rule": DECAY_RULE_V2, "target_epoch": 0},
        )
        self.assertEqual(code, 200)
        self.assertTrue(rollback["totals_reconcile"])
        self.assertEqual(rollback["total_score_micro"], 0)

    def test_cutover_check_endpoint_returns_evidence(self) -> None:
        code, decision = self.api.dispatch(
            "POST",
            "/api/v2/strings/cutover-check",
            {"decay_rule": DECAY_RULE_V2, "bench_items": 120, "bench_batches": 4},
        )
        self.assertEqual(code, 200)
        self.assertIn("can_cut_over", decision)
        self.assertTrue(decision["checks"]["six_mode_parity_ok"])
        self.assertTrue(decision["checks"]["rollback_reconciliation_ok"])

    def test_v2_endpoints_without_versioned_pipeline_report_error(self) -> None:
        bare = HarpApiDispatcher(self.pipeline)
        code, err = bare.dispatch(
            "POST", "/api/v2/strings/cutover-check", {"bench_items": 60}
        )
        self.assertEqual(code, 400)
        self.assertIn("Versioned", err["error"])

    def test_live_http_server_serves_v2_routes(self) -> None:
        server = create_http_server(
            "127.0.0.1", 0, self.pipeline, versioned_pipeline=self.versioned
        )
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            payload = json.dumps(
                _versioned_body("live-v2-1", DECAY_RULE_V2)
            ).encode("utf-8")
            req = Request(
                f"http://127.0.0.1:{port}/api/v2/strings/recommend",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=3.0) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["decay_rule"], DECAY_RULE_V2)
                self.assertEqual(data["epoch_id"], 1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)


class TestVersionedCli(unittest.TestCase):
    """CLI coverage for dual-bench and cutover-check subcommands."""

    def test_dual_bench_emits_both_lanes_and_budget(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["dual-bench", "--items", "120", "--batches", "4"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["command"], "dual-bench")
        self.assertIn(DECAY_RULE_V1, parsed)
        self.assertIn(DECAY_RULE_V2, parsed)
        self.assertIn("comparison", parsed)
        self.assertIn("elapsed_ratio_v2_over_v1", parsed["comparison"])

    def test_cutover_check_command_returns_decision(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(
                ["cutover-check", "--items", "120", "--batches", "4"]
            )
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["command"], "cutover-check")
        self.assertIn(parsed["recommended_rule"], (DECAY_RULE_V1, DECAY_RULE_V2))
        self.assertIn("checks", parsed)
        # With no open v1 batches and the default 1.10 budget, gates are green.
        self.assertTrue(parsed["checks"]["six_mode_parity_ok"])
        self.assertTrue(parsed["checks"]["rollback_reconciliation_ok"])
        self.assertEqual(rc, 0 if parsed["can_cut_over"] else 2)


if __name__ == "__main__":
    unittest.main()
