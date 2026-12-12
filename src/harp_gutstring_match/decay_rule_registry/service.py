"""Versioned decay-rule registry, routing table, and evidence-based cutover gate."""

from __future__ import annotations

from decimal import Decimal
import math
from typing import Mapping, Sequence

from harp_gutstring_match.string_pool_slice.contracts import (
    AcousticQuery,
    GutStringRecord,
)
from harp_gutstring_match.tension_pitch_norm import (
    NormConfig,
    NormalizedStringFeature,
    OctaveFeatureProfile,
    TensionPitchNormalizer,
)

from .contracts import (
    DECAY_RULE_V1,
    DECAY_RULE_V2,
    DEFAULT_DECAY_RULE,
    SUPPORTED_DECAY_RULES,
    LaneReconciliationReport,
    UnknownDecayRuleError,
    VersionedBatchHeader,
    VersionSwitchDecision,
    VersionSwitchGate,
)


def transform_decay_value(value: Decimal, decay_rule: str) -> Decimal:
    """Apply the deterministic decay transform bound to a registered rule version.

    v1 keeps the raw millisecond measurement untouched; v2 maps strictly positive
    decay measurements onto a natural-log scale that compresses long-tail sustain.
    """
    if decay_rule == DECAY_RULE_V1:
        return value
    if decay_rule == DECAY_RULE_V2:
        if value <= 0:
            raise UnknownDecayRuleError(
                f"decay_log_v2 requires strictly positive harmonic_decay_ms, got {value}"
            )
        return Decimal(_log_decay_float(float(value)))
    raise UnknownDecayRuleError(f"Unregistered decay rule {decay_rule!r}")


def _log_decay_float(raw_ms: float) -> float:
    """Deterministic natural-log projection for one raw decay measurement."""
    if not math.isfinite(raw_ms) or raw_ms <= 0.0:
        raise UnknownDecayRuleError(
            f"decay_log_v2 requires a finite strictly positive harmonic_decay_ms, got {raw_ms}"
        )
    return math.log(raw_ms)


class VersionedDecayNormalizer:
    """Per-rule normalizer facade guaranteeing one batch is processed by one rule only."""

    def __init__(
        self,
        rule: str = DEFAULT_DECAY_RULE,
        config: NormConfig | None = None,
    ) -> None:
        self._validate_rule(rule)
        self._rule = rule
        self._normalizer = TensionPitchNormalizer(config=config)

    @staticmethod
    def _validate_rule(rule: str) -> None:
        if rule not in SUPPORTED_DECAY_RULES:
            raise UnknownDecayRuleError(
                f"Unknown decay rule {rule!r}; supported: {SUPPORTED_DECAY_RULES}"
            )

    @property
    def rule(self) -> str:
        return self._rule

    @property
    def normalizer(self) -> TensionPitchNormalizer:
        return self._normalizer

    def _project_record(self, record: GutStringRecord) -> GutStringRecord:
        if self._rule == DECAY_RULE_V1:
            return record
        return GutStringRecord(
            req_seq=record.req_seq,
            string_sku=record.string_sku,
            octave_band=record.octave_band,
            gauge_mm=record.gauge_mm,
            working_tension_kg=record.working_tension_kg,
            harmonic_decay_ms=_log_decay_float(record.harmonic_decay_ms),
            hall_humidity_pct=record.hall_humidity_pct,
            varnish_code=record.varnish_code,
            lot_id=record.lot_id,
            recorded_ts=record.recorded_ts,
            relevance_label=record.relevance_label,
            active_flag=record.active_flag,
            is_padding=record.is_padding,
        )

    def project_records(
        self, records: Sequence[GutStringRecord]
    ) -> tuple[GutStringRecord, ...]:
        return tuple(self._project_record(rec) for rec in records)

    def project_query(self, query: AcousticQuery) -> AcousticQuery:
        if self._rule == DECAY_RULE_V1:
            return query
        return AcousticQuery(
            query_id=query.query_id,
            target_tension_kg=query.target_tension_kg,
            target_decay_ms=_log_decay_float(query.target_decay_ms),
            hall_humidity_pct=query.hall_humidity_pct,
            preferred_varnish=query.preferred_varnish,
            cutoff_ts=query.cutoff_ts,
            octave_filter=query.octave_filter,
            harp_model=query.harp_model,
        )

    def fit_all_octaves(
        self, records: Sequence[GutStringRecord]
    ) -> dict[int, OctaveFeatureProfile]:
        return self._normalizer.fit_all_octaves(self.project_records(records))

    def pin_epoch_profiles(
        self,
        epoch_id: int,
        profiles: Mapping[int, OctaveFeatureProfile],
    ) -> None:
        self._normalizer.pin_epoch_profiles(epoch_id, dict(profiles))

    def normalize_batch(
        self,
        records: Sequence[GutStringRecord],
        query: AcousticQuery,
        profiles: Mapping[int, OctaveFeatureProfile] | None = None,
    ) -> list[NormalizedStringFeature]:
        return self._normalizer.normalize_batch(
            self.project_records(records),
            self.project_query(query),
            profiles=dict(profiles) if profiles is not None else None,
        )

    def reset_to_epoch(self, target_epoch: int) -> None:
        self._normalizer.reset_to_epoch(target_epoch)

    @property
    def active_epoch(self) -> int:
        return self._normalizer.active_epoch


class DecayRuleRegistry:
    """Process-wide routing table mapping each batch key to exactly one rule version."""

    def __init__(self, default_rule: str = DEFAULT_DECAY_RULE) -> None:
        self._validate(default_rule)
        self._default_rule = default_rule
        self._routes: dict[str, VersionedBatchHeader] = {}

    @staticmethod
    def _validate(rule: str) -> None:
        if rule not in SUPPORTED_DECAY_RULES:
            raise UnknownDecayRuleError(
                f"Unknown decay rule {rule!r}; supported: {SUPPORTED_DECAY_RULES}"
            )

    @property
    def default_rule(self) -> str:
        return self._default_rule

    def route_for(self, batch_key: str) -> str:
        existing = self._routes.get(batch_key)
        return existing.decay_rule if existing is not None else self._default_rule

    def register(self, header: VersionedBatchHeader) -> VersionedBatchHeader:
        """Pin a batch to one rule; re-registration must match the original version."""
        self._validate(header.decay_rule)
        existing = self._routes.get(header.batch_key)
        if existing is not None and existing.decay_rule != header.decay_rule:
            raise UnknownDecayRuleError(
                f"Batch {header.batch_key!r} already bound to "
                f"{existing.decay_rule!r}; cannot rebind to {header.decay_rule!r}"
            )
        self._routes[header.batch_key] = header
        return header

    def release(self, batch_key: str) -> None:
        self._routes.pop(batch_key, None)

    def open_batch_count(self, rule: str | None = None) -> int:
        if rule is None:
            return len(self._routes)
        return sum(1 for hdr in self._routes.values() if hdr.decay_rule == rule)

    def headers_for(self, rule: str) -> tuple[VersionedBatchHeader, ...]:
        return tuple(
            hdr for hdr in self._routes.values() if hdr.decay_rule == rule
        )

    def all_headers(self) -> tuple[VersionedBatchHeader, ...]:
        return tuple(self._routes.values())


def reconcile_lane(
    decay_rule: str,
    snapshot_pairs: Sequence[tuple[str, int]],
    snapshot_total_micro: int,
    snapshot_active_count: int,
    replayed_pairs: Sequence[tuple[str, int]],
    replayed_total_micro: int,
    replayed_active_count: int,
) -> LaneReconciliationReport:
    """Compare a lane's live ranking against a replayed baseline down to exact micro-scores."""
    snap_map = dict(snapshot_pairs)
    replay_map = dict(replayed_pairs)
    divergent = tuple(
        sorted(
            sku
            for sku in set(snap_map) | set(replay_map)
            if snap_map.get(sku) != replay_map.get(sku)
        )
    )
    matched = (
        not divergent
        and snapshot_total_micro == replayed_total_micro
        and snapshot_active_count == replayed_active_count
        and tuple(snapshot_pairs) == tuple(replayed_pairs)
    )
    return LaneReconciliationReport(
        decay_rule=decay_rule,
        matched=matched,
        snapshot_total_micro=snapshot_total_micro,
        replayed_total_micro=replayed_total_micro,
        snapshot_active_count=snapshot_active_count,
        replayed_active_count=replayed_active_count,
        snapshot_top_k=tuple(snapshot_pairs),
        replayed_top_k=tuple(replayed_pairs),
        divergent_skus=divergent,
    )


class CutoverEvaluator:
    """Aggregate parity, rollback reconciliation, and benchmark evidence into a decision."""

    def __init__(self, gate: VersionSwitchGate | None = None) -> None:
        self._gate = gate or VersionSwitchGate.default()

    def decide(
        self,
        parity_ok: bool,
        rollback_ok: bool,
        baseline_elapsed: float,
        candidate_elapsed: float,
        baseline_peak_kib: float,
        candidate_peak_kib: float,
        open_v1_batches: int,
        observed: Mapping[str, object] | None = None,
        candidate_rule: str = DECAY_RULE_V2,
    ) -> VersionSwitchDecision:
        elapsed_ratio = (
            candidate_elapsed / baseline_elapsed if baseline_elapsed > 0 else math.inf
        )
        peak_ratio = (
            candidate_peak_kib / baseline_peak_kib if baseline_peak_kib > 0 else math.inf
        )
        perf_ok = (
            elapsed_ratio <= self._gate.max_elapsed_ratio
            and peak_ratio <= self._gate.max_peak_memory_ratio
        )
        no_open_v1 = (
            not self._gate.require_zero_open_v1_batches or open_v1_batches == 0
        )
        reasons: list[str] = []
        if not parity_ok:
            reasons.append("v2 六模式 parity 未通过，榜单存在模式间分歧")
        if not rollback_ok:
            reasons.append("v2 回滚对账与换版前快照不一致，禁止切换")
        if not perf_ok:
            reasons.append(
                f"双版并行超预算：用时比 {elapsed_ratio:.3f}，内存峰值比 {peak_ratio:.3f}"
            )
        if not no_open_v1:
            reasons.append(
                f"仍有 {open_v1_batches} 个 v1 在途批次未结清单，立即切换会迫使低音弦重配"
            )
        can_cut_over = parity_ok and rollback_ok and perf_ok and no_open_v1
        if can_cut_over:
            reasons.append(
                "全部硬门控通过：parity 一致、回滚可对账、性能不劣化、无 v1 在途批次"
            )
        return VersionSwitchDecision(
            recommended_rule=candidate_rule if can_cut_over else DECAY_RULE_V1,
            can_cut_over=can_cut_over,
            reasons=tuple(reasons),
            parity_ok=parity_ok,
            rollback_reconciliation_ok=rollback_ok,
            performance_within_budget=perf_ok,
            v1_open_batch_count=open_v1_batches,
            observed={
                "elapsed_ratio": round(elapsed_ratio, 6),
                "peak_memory_ratio": round(peak_ratio, 6),
                "baseline_elapsed_seconds": baseline_elapsed,
                "candidate_elapsed_seconds": candidate_elapsed,
                "baseline_peak_memory_kib": baseline_peak_kib,
                "candidate_peak_memory_kib": candidate_peak_kib,
                **dict(observed or {}),
            },
        )
