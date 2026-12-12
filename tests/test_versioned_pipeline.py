"""Tests for dual-lane versioned processing, rollback reconciliation, and cutover gate."""

from __future__ import annotations

import unittest

from harp_gutstring_match import (
    DECAY_RULE_V1,
    DECAY_RULE_V2,
    VersionedHarpPipeline,
    build_sample_catalog,
    build_sample_query,
)
from harp_gutstring_match.decay_rule_registry import (
    UnknownDecayRuleError,
    VersionSwitchGate,
)
from harp_gutstring_match.string_pool_slice import (
    GutStringRecord,
    StringPoolSlicer,
)


class TestVersionedPipeline(unittest.TestCase):
    """End-to-end version routing, isolation, and exact reconciliation guarantees."""

    def setUp(self) -> None:
        self.pipeline = VersionedHarpPipeline()
        self.query = build_sample_query()
        self.batch_a = build_sample_catalog(8, start_seq=1)
        self.batch_b = build_sample_catalog(6, start_seq=51)

    def tearDown(self) -> None:
        self.pipeline.close()

    def test_identical_batch_scores_differ_between_versions(self) -> None:
        v1 = self.pipeline.recommend_versioned_batch(
            "lane-v1-a", self.batch_a, self.query, DECAY_RULE_V1, expected_epoch=0
        )
        v2 = self.pipeline.recommend_versioned_batch(
            "lane-v2-a", self.batch_a, self.query, DECAY_RULE_V2, expected_epoch=0
        )
        self.assertEqual(v1["decay_rule"], DECAY_RULE_V1)
        self.assertEqual(v2["decay_rule"], DECAY_RULE_V2)
        self.assertNotEqual(
            v1["ranking"]["total_score_micro"],
            v2["ranking"]["total_score_micro"],
        )

    def test_batch_cannot_silently_mix_two_versions(self) -> None:
        self.pipeline.recommend_versioned_batch(
            "mix-batch", self.batch_a, self.query, DECAY_RULE_V1, expected_epoch=0
        )
        with self.assertRaises(UnknownDecayRuleError):
            self.pipeline.recommend_versioned_batch(
                "mix-batch", self.batch_a, self.query, DECAY_RULE_V2, expected_epoch=0
            )

    def test_lanes_have_independent_epoch_sequences_and_state(self) -> None:
        self.pipeline.recommend_versioned_batch(
            "iso-1", self.batch_a, self.query, DECAY_RULE_V1, expected_epoch=0
        )
        self.pipeline.recommend_versioned_batch(
            "iso-2", self.batch_b, self.query, DECAY_RULE_V1, expected_epoch=1
        )
        v2_only = self.pipeline.recommend_versioned_batch(
            "iso-v2", self.batch_a, self.query, DECAY_RULE_V2, expected_epoch=0
        )
        self.assertEqual(v2_only["epoch_id"], 1)
        v1_snap = self.pipeline.lane_snapshot(DECAY_RULE_V1)
        v2_snap = self.pipeline.lane_snapshot(DECAY_RULE_V2)
        self.assertEqual(v1_snap["ranking"]["active_count"], len(self.batch_a) + len(self.batch_b))
        self.assertEqual(v2_snap["ranking"]["active_count"], len(self.batch_a))
        self.assertTrue(v1_snap["totals_reconcile"])
        self.assertTrue(v2_snap["totals_reconcile"])

    def test_six_mode_parity_holds_per_version_under_shuffle_and_oversize_humidity(self) -> None:
        # Add shuffled-order and out-of-humidity-bound records; parity must still hold.
        messy = list(reversed(build_sample_catalog(12, start_seq=201)))
        messy.append(
            GutStringRecord(
                req_seq=901,
                string_sku="GUT-O2-WET901",
                octave_band=2,
                gauge_mm=1.1,
                working_tension_kg=20.0,
                harmonic_decay_ms=1300.0,
                hall_humidity_pct=99.5,  # outside 10..98 intake bound -> rejected
                varnish_code="raw",
                lot_id="LOT-WET",
                recorded_ts=1_700_000_100.0,
            )
        )
        for rule in (DECAY_RULE_V1, DECAY_RULE_V2):
            report = self.pipeline.run_versioned_parity(
                rule, records=messy, query=self.query
            )
            self.assertTrue(
                report["all_modes_equal"],
                msg=f"{rule} parity failed: {report['mismatched_modes']}",
            )
            self.assertEqual(report["max_micro_delta"], 0)

    def test_rollback_restores_board_exactly_to_pre_cutover_snapshot(self) -> None:
        before = self.pipeline.lane_snapshot(DECAY_RULE_V2)
        self.assertEqual(before["ranking"]["active_count"], 0)
        self.pipeline.recommend_versioned_batch(
            "rb-1", self.batch_a, self.query, DECAY_RULE_V2, expected_epoch=0
        )
        self.pipeline.recommend_versioned_batch(
            "rb-2", self.batch_b, self.query, DECAY_RULE_V2, expected_epoch=1
        )
        mid = self.pipeline.lane_snapshot(DECAY_RULE_V2)
        self.assertGreater(mid["ranking"]["active_count"], 0)

        outcome = self.pipeline.rollback_lane(DECAY_RULE_V2, 0)
        self.assertEqual(outcome["restored_epoch_id"], 0)
        self.assertTrue(outcome["totals_reconcile"])
        after = self.pipeline.lane_snapshot(DECAY_RULE_V2)
        self.assertEqual(
            after["ranking"]["total_score_micro"],
            before["ranking"]["total_score_micro"],
        )
        self.assertEqual(after["ranking"]["active_count"], 0)
        self.assertEqual(after["ranking"]["top_k"], before["ranking"]["top_k"])
        # Routing entries for rolled-back batches are released for clean re-processing.
        self.assertEqual(self.pipeline.registry.open_batch_count(DECAY_RULE_V2), 0)

    def test_v1_lane_is_untouched_by_v2_rollback(self) -> None:
        self.pipeline.recommend_versioned_batch(
            "keep-v1", self.batch_a, self.query, DECAY_RULE_V1, expected_epoch=0
        )
        self.pipeline.recommend_versioned_batch(
            "drop-v2", self.batch_a, self.query, DECAY_RULE_V2, expected_epoch=0
        )
        self.pipeline.rollback_lane(DECAY_RULE_V2, 0)
        v1 = self.pipeline.lane_snapshot(DECAY_RULE_V1)
        self.assertEqual(v1["ranking"]["active_count"], len(self.batch_a))
        self.assertEqual(v1["active_epoch"]["epoch_id"], 1)

    def test_replay_reconciliation_matches_live_lane_exactly(self) -> None:
        self.pipeline.recommend_versioned_batch(
            "live-1", self.batch_a, self.query, DECAY_RULE_V2, expected_epoch=0
        )
        self.pipeline.recommend_versioned_batch(
            "live-2", self.batch_b, self.query, DECAY_RULE_V2, expected_epoch=1
        )
        report = self.pipeline.replay_lane_baseline(
            DECAY_RULE_V2,
            [("live-1", self.batch_a, self.query), ("live-2", self.batch_b, self.query)],
        )
        self.assertTrue(report.matched)
        self.assertEqual(report.divergent_skus, ())

    def test_idempotent_replay_returns_same_board_without_reaccumulation(self) -> None:
        first = self.pipeline.recommend_versioned_batch(
            "idem", self.batch_a, self.query, DECAY_RULE_V2, expected_epoch=0
        )
        second = self.pipeline.recommend_versioned_batch(
            "idem", self.batch_a, self.query, DECAY_RULE_V2, expected_epoch=0
        )
        self.assertFalse(first["replayed"])
        self.assertTrue(second["replayed"])
        self.assertEqual(
            first["ranking"]["total_score_micro"],
            second["ranking"]["total_score_micro"],
        )

    def test_cutover_gate_blocks_while_v1_batches_remain_open(self) -> None:
        self.pipeline.recommend_versioned_batch(
            "open-v1", self.batch_a, self.query, DECAY_RULE_V1, expected_epoch=0
        )
        decision = self.pipeline.evaluate_cutover(
            bench_items=120,
            bench_batches=4,
            gate=VersionSwitchGate(
                max_elapsed_ratio=2.0,
                max_peak_memory_ratio=2.0,
            ),
        )
        self.assertFalse(decision["can_cut_over"])
        self.assertEqual(decision["recommended_rule"], DECAY_RULE_V1)
        self.assertGreaterEqual(decision["checks"]["v1_open_batch_count"], 1)
        self.assertTrue(decision["checks"]["six_mode_parity_ok"])
        self.assertTrue(decision["checks"]["rollback_reconciliation_ok"])

    def test_cutover_gate_passes_when_all_evidence_is_green(self) -> None:
        # No open v1 batches and a generous (but still enforced) budget.
        decision = self.pipeline.evaluate_cutover(
            bench_items=120,
            bench_batches=4,
            gate=VersionSwitchGate(
                max_elapsed_ratio=1.5,
                max_peak_memory_ratio=1.5,
            ),
        )
        self.assertTrue(decision["checks"]["six_mode_parity_ok"])
        self.assertTrue(decision["checks"]["rollback_reconciliation_ok"])
        self.assertTrue(decision["checks"]["performance_within_budget"])
        self.assertTrue(decision["can_cut_over"])
        self.assertEqual(decision["recommended_rule"], DECAY_RULE_V2)

    def test_disabled_lane_rejects_requests(self) -> None:
        solo = VersionedHarpPipeline(enabled_rules=(DECAY_RULE_V1,))
        try:
            with self.assertRaises(UnknownDecayRuleError):
                solo.recommend_versioned_batch(
                    "x", self.batch_a, self.query, DECAY_RULE_V2
                )
        finally:
            solo.close()


class TestReducerReconciliationInvariant(unittest.TestCase):
    """Regression coverage for the rollback bucket-desync and orphaned-entry bug."""

    def test_octave_buckets_match_entry_sum_after_retract_and_reset(self) -> None:
        from decimal import Decimal

        from harp_gutstring_match.octave_shard_sum import OctaveShardReducer
        from harp_gutstring_match.tension_pitch_norm import NormalizedStringFeature

        reducer = OctaveShardReducer(top_k=5)
        weights = (Decimal("0.42"), Decimal("0.28"), Decimal("0.18"), Decimal("0.12"))

        def feat(seq: int, octave: int, compliance: str) -> NormalizedStringFeature:
            return NormalizedStringFeature(
                req_seq=seq,
                string_sku=f"S-{seq}",
                octave_band=octave,
                lot_id="L-R",
                tension_z=Decimal(0),
                decay_z=Decimal(0),
                tension_compliance=Decimal(compliance),
                decay_compliance=Decimal(0),
                humidity_compliance=Decimal(0),
                varnish_compliance=Decimal(0),
                relevance_label=Decimal("0.5"),
            )

        # Include a zero-score entry; its bucket removal previously desynced totals.
        entries = [feat(1, 2, "0.000000000000"), feat(2, 2, "0.5"), feat(3, 1, "0.75")]
        reducer.ingest_scored_batch("b1", 1, entries, weights)
        self.assertTrue(reducer.reconcile_totals())
        reducer.retract_batch("b1")
        self.assertTrue(reducer.reconcile_totals())
        self.assertEqual(reducer.total_score_micro, 0)

        reducer.ingest_scored_batch("b2", 1, entries, weights)
        reducer.reset_to_epoch(0)
        self.assertTrue(reducer.reconcile_totals())
        self.assertEqual(reducer.active_count, 0)
        self.assertEqual(reducer.entry_score_index(), {})


if __name__ == "__main__":
    unittest.main()
