"""Tests for the versioned decay-rule registry and v1/v2 routing isolation."""

from __future__ import annotations

from decimal import Decimal
import math
import unittest

from harp_gutstring_match.decay_rule_registry import (
    DECAY_RULE_V1,
    DECAY_RULE_V2,
    DEFAULT_DECAY_RULE,
    SUPPORTED_DECAY_RULES,
    DecayRuleRegistry,
    UnknownDecayRuleError,
    VersionedBatchHeader,
    VersionedDecayNormalizer,
    transform_decay_value,
)
from harp_gutstring_match.string_pool_slice import AcousticQuery, GutStringRecord


def _record(seq: int, decay: float) -> GutStringRecord:
    return GutStringRecord(
        req_seq=seq,
        string_sku=f"GUT-O3-{seq:04d}",
        octave_band=3,
        gauge_mm=1.2,
        working_tension_kg=22.0,
        harmonic_decay_ms=decay,
        hall_humidity_pct=48.0,
        varnish_code="raw",
        lot_id="LOT-V-A",
        recorded_ts=1000.0,
    )


def _query() -> AcousticQuery:
    return AcousticQuery(
        query_id="Q-V",
        target_tension_kg=22.0,
        target_decay_ms=1400.0,
        hall_humidity_pct=48.0,
        preferred_varnish="raw",
        cutoff_ts=2000.0,
    )


class TestDecayTransform(unittest.TestCase):
    """Verify the v1 identity projection and deterministic v2 log projection."""

    def test_v1_is_identity(self) -> None:
        value = Decimal("1420.25")
        self.assertEqual(transform_decay_value(value, DECAY_RULE_V1), value)

    def test_v2_is_natural_log(self) -> None:
        value = Decimal("1420.25")
        result = transform_decay_value(value, DECAY_RULE_V2)
        self.assertAlmostEqual(float(result), math.log(1420.25), places=12)

    def test_v2_rejects_non_positive_decay(self) -> None:
        with self.assertRaises(UnknownDecayRuleError):
            transform_decay_value(Decimal("0"), DECAY_RULE_V2)
        with self.assertRaises(UnknownDecayRuleError):
            transform_decay_value(Decimal("-3.5"), DECAY_RULE_V2)

    def test_unknown_rule_rejected(self) -> None:
        with self.assertRaises(UnknownDecayRuleError):
            transform_decay_value(Decimal("1"), "decay_future_v9")

    def test_supported_rules_and_default(self) -> None:
        self.assertEqual(SUPPORTED_DECAY_RULES, (DECAY_RULE_V1, DECAY_RULE_V2))
        self.assertEqual(DEFAULT_DECAY_RULE, DECAY_RULE_V1)


class TestVersionedNormalizer(unittest.TestCase):
    """Verify lane projections and v1 backward-compatible output."""

    def test_v1_projection_preserves_raw_decay(self) -> None:
        norm = VersionedDecayNormalizer(rule=DECAY_RULE_V1)
        rec = _record(1, 1420.25)
        projected = norm.project_records([rec])[0]
        self.assertEqual(projected.harmonic_decay_ms, 1420.25)
        self.assertEqual(norm.project_query(_query()).target_decay_ms, 1400.0)

    def test_v2_projection_applies_log_to_records_and_query(self) -> None:
        norm = VersionedDecayNormalizer(rule=DECAY_RULE_V2)
        rec = _record(1, 1420.25)
        projected = norm.project_records([rec])[0]
        self.assertAlmostEqual(projected.harmonic_decay_ms, math.log(1420.25), places=12)
        self.assertAlmostEqual(
            norm.project_query(_query()).target_decay_ms, math.log(1400.0), places=12
        )

    def test_v2_rejects_unknown_rule_at_construction(self) -> None:
        with self.assertRaises(UnknownDecayRuleError):
            VersionedDecayNormalizer(rule="nope")

    def test_v2_rejects_non_positive_measurement(self) -> None:
        norm = VersionedDecayNormalizer(rule=DECAY_RULE_V2)
        with self.assertRaises(UnknownDecayRuleError):
            norm.project_records([_record(2, 0.0)])

    def test_v1_and_v2_produce_different_but_deterministic_features(self) -> None:
        records = [_record(i, 1100.0 + i * 120.0) for i in range(1, 6)]
        query = _query()
        v1 = VersionedDecayNormalizer(rule=DECAY_RULE_V1)
        v2 = VersionedDecayNormalizer(rule=DECAY_RULE_V2)
        f_v1 = v1.normalize_batch(records, query)
        f_v2_a = v2.normalize_batch(records, query)
        f_v2_b = v2.normalize_batch(list(reversed(records)), query)
        self.assertNotEqual(
            [f.decay_compliance for f in f_v1],
            [f.decay_compliance for f in f_v2_a],
        )
        # Permutation invariance within one rule version.
        self.assertEqual(
            [f.decay_compliance for f in f_v2_a],
            [f.decay_compliance for f in f_v2_b],
        )


class TestDecayRuleRegistry(unittest.TestCase):
    """Verify batch-to-version pinning and cross-version rebind protection."""

    def setUp(self) -> None:
        self.registry = DecayRuleRegistry()

    def test_default_routing_when_unregistered(self) -> None:
        self.assertEqual(self.registry.route_for("any-batch"), DECAY_RULE_V1)

    def test_register_pins_version_and_is_idempotent_on_same_version(self) -> None:
        header = VersionedBatchHeader("b1", DECAY_RULE_V2, "hash", 4)
        self.registry.register(header)
        self.assertEqual(self.registry.route_for("b1"), DECAY_RULE_V2)
        self.registry.register(header)  # same version replay must be allowed
        self.assertEqual(self.registry.open_batch_count(DECAY_RULE_V2), 1)

    def test_cross_version_rebind_is_rejected(self) -> None:
        self.registry.register(VersionedBatchHeader("b1", DECAY_RULE_V1, "h", 2))
        with self.assertRaises(UnknownDecayRuleError):
            self.registry.register(VersionedBatchHeader("b1", DECAY_RULE_V2, "h", 2))

    def test_unknown_rule_registration_rejected(self) -> None:
        with self.assertRaises(UnknownDecayRuleError):
            self.registry.register(VersionedBatchHeader("b1", "vX", "h", 1))

    def test_release_and_open_counts(self) -> None:
        self.registry.register(VersionedBatchHeader("a", DECAY_RULE_V1, "h", 1))
        self.registry.register(VersionedBatchHeader("b", DECAY_RULE_V2, "h", 1))
        self.registry.register(VersionedBatchHeader("c", DECAY_RULE_V2, "h", 1))
        self.assertEqual(self.registry.open_batch_count(), 3)
        self.assertEqual(self.registry.open_batch_count(DECAY_RULE_V1), 1)
        self.assertEqual(self.registry.open_batch_count(DECAY_RULE_V2), 2)
        self.registry.release("b")
        self.assertEqual(self.registry.open_batch_count(DECAY_RULE_V2), 1)


if __name__ == "__main__":
    unittest.main()
