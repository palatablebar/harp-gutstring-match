"""Versioned dual-lane orchestration: legacy v1 and pilot v2 decay rules in parallel.

Each decay-rule version owns a fully isolated processing lane (slicer, versioned
normalizer, reducer, optimizer, risk gate, WAL ledger, epoch sequence). A shared
:class:`DecayRuleRegistry` pins every batch key to exactly one rule version so a
ranking board can never silently mix two rule implementations.
"""

from __future__ import annotations

from copy import deepcopy
from decimal import Decimal
import json
import threading
from typing import Any, Sequence

from .decay_rule_registry import (
    DECAY_RULE_V1,
    DECAY_RULE_V2,
    DEFAULT_DECAY_RULE,
    SUPPORTED_DECAY_RULES,
    CutoverEvaluator,
    DecayRuleRegistry,
    LaneReconciliationReport,
    UnknownDecayRuleError,
    VersionedBatchHeader,
    VersionSwitchGate,
    reconcile_lane,
)
from .decay_rule_registry.service import VersionedDecayNormalizer
from .harp_ckpt_ledger import HarpCheckpointLedger
from .octave_shard_sum import OctaveShardReducer
from .pipeline import load_default_config
from .snap_risk_gate import SnapRiskGate, SnapRiskPolicy
from .string_parity_audit import StringParityAuditor
from .string_pool_slice import (
    AcousticQuery,
    GutStringRecord,
    IntakePolicy,
    StringPoolSlicer,
)
from .tension_pitch_norm import NormConfig
from .timbre_rank_step import OptimizerPolicy, RankingWeights, TimbreRankOptimizer


class _RuleLane:
    """One fully isolated processing chain bound to a single decay-rule version."""

    def __init__(self, rule: str, config: dict[str, Any]) -> None:
        intake_cfg = config.get("intake", {})
        norm_cfg = config.get("normalization", {})
        rank_cfg = config.get("ranking", {})
        opt_cfg = config.get("optimizer", {})
        risk_cfg = config.get("snap_risk", {})
        ledger_cfg = config.get("ledger", {})

        self.rule = rule
        self.slicer = StringPoolSlicer(
            IntakePolicy(
                num_shards=int(intake_cfg.get("num_shards", 4)),
                min_gauge_mm=float(intake_cfg.get("min_gauge_mm", 0.45)),
                max_gauge_mm=float(intake_cfg.get("max_gauge_mm", 3.5)),
                min_humidity_pct=float(intake_cfg.get("min_humidity_pct", 10.0)),
                max_humidity_pct=float(intake_cfg.get("max_humidity_pct", 98.0)),
            )
        )
        self.normalizer = VersionedDecayNormalizer(
            rule=rule,
            config=NormConfig(
                decimal_precision=int(norm_cfg.get("decimal_precision", 34)),
                zero_variance_eps=Decimal(
                    str(norm_cfg.get("zero_variance_eps", "1e-9"))
                ),
                default_scale=Decimal(
                    str(norm_cfg.get("default_scale", "1.0"))
                ),
            ),
        )
        self.top_k = int(rank_cfg.get("top_k", 5))
        self.reducer = OctaveShardReducer(top_k=self.top_k)
        init_w_raw = rank_cfg.get("initial_weights")
        init_weights = (
            RankingWeights.from_dict(init_w_raw) if init_w_raw else RankingWeights()
        )
        self.optimizer = TimbreRankOptimizer(
            initial_weights=init_weights,
            policy=OptimizerPolicy(
                initial_lr=Decimal(
                    str(opt_cfg.get("initial_lr", "0.05"))
                ),
                decay_rate=Decimal(
                    str(opt_cfg.get("decay_rate", "0.9"))
                ),
                decay_every=int(opt_cfg.get("decay_every", 4)),
                max_grad_norm=Decimal(
                    str(opt_cfg.get("max_grad_norm", "0.50"))
                ),
            ),
        )
        self.risk_gate = SnapRiskGate(
            SnapRiskPolicy(
                high_humidity_threshold=float(
                    risk_cfg.get("high_humidity_threshold", 68.0)
                ),
                max_stress_index=float(risk_cfg.get("max_stress_index", 42.0)),
                quarantine_z_threshold=float(
                    risk_cfg.get("quarantine_z_threshold", 2.75)
                ),
                drift_alert_threshold=float(
                    risk_cfg.get("drift_alert_threshold", 0.35)
                ),
            )
        )
        self.ledger = HarpCheckpointLedger(
            db_path=str(ledger_cfg.get("sqlite_path", ":memory:")),
            initial_weights_json=json.dumps(init_weights.to_dict(), sort_keys=True),
            busy_timeout_ms=int(ledger_cfg.get("busy_timeout_ms", 5000)),
        )
        self.auditor = StringParityAuditor(top_k=self.top_k)

    def close(self) -> None:
        self.ledger.close()


class VersionedHarpPipeline:
    """Thread-safe dual-lane engine with version routing, reconciliation, and gate."""

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        enabled_rules: Sequence[str] | None = None,
        default_rule: str = DEFAULT_DECAY_RULE,
    ) -> None:
        cfg = config if config is not None else load_default_config()
        self._config = deepcopy(cfg)
        rules_cfg = self._config.get("decay_rules", {})
        rules = tuple(
            enabled_rules
            if enabled_rules is not None
            else tuple(rules_cfg.get("enabled_rules", SUPPORTED_DECAY_RULES))
        )
        for rule in rules:
            if rule not in SUPPORTED_DECAY_RULES:
                raise UnknownDecayRuleError(f"Unsupported decay rule {rule!r}")
        default_rule = str(rules_cfg.get("default_rule", default_rule))
        if default_rule not in rules:
            raise UnknownDecayRuleError(
                f"Default rule {default_rule!r} must be one of enabled lanes {rules}"
            )
        self._rules = rules
        self._default_rule = default_rule
        self._lock = threading.RLock()
        self._registry = DecayRuleRegistry(default_rule=default_rule)
        self._lanes: dict[str, _RuleLane] = {
            rule: _RuleLane(rule, self._config) for rule in rules
        }
        gate_cfg = self._config.get("decay_rules", {}).get("cutover_gate", {})
        self._default_gate = VersionSwitchGate(
            max_elapsed_ratio=float(gate_cfg.get("max_elapsed_ratio", 1.10)),
            max_peak_memory_ratio=float(gate_cfg.get("max_peak_memory_ratio", 1.10)),
            require_zero_open_v1_batches=bool(
                gate_cfg.get("require_zero_open_v1_batches", True)
            ),
        )
        self._evaluator = CutoverEvaluator(self._default_gate)

    @property
    def default_gate(self) -> VersionSwitchGate:
        return self._default_gate

    @property
    def rules(self) -> tuple[str, ...]:
        return self._rules

    @property
    def default_rule(self) -> str:
        return self._default_rule

    @property
    def registry(self) -> DecayRuleRegistry:
        return self._registry

    def lane(self, rule: str) -> _RuleLane:
        if rule not in self._lanes:
            raise UnknownDecayRuleError(
                f"Lane {rule!r} is not enabled; enabled: {self._rules}"
            )
        return self._lanes[rule]

    def recommend_versioned_batch(
        self,
        batch_key: str,
        records: Sequence[GutStringRecord],
        query: AcousticQuery,
        decay_rule: str | None = None,
        expected_epoch: int | None = None,
        apply_weight_step: bool = True,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        """Process one whole batch under exactly one pinned rule version."""
        with self._lock:
            rule = decay_rule or self._registry.route_for(batch_key)
            if rule not in self._lanes:
                raise UnknownDecayRuleError(
                    f"Lane {rule!r} is not enabled; enabled: {self._rules}"
                )
            lane = self._lanes[rule]

            sliced = lane.slicer.slice_pool(batch_key, records, query)
            # Pin routing before any state mutation so retries never cross versions.
            self._registry.register(
                VersionedBatchHeader(
                    batch_key=batch_key,
                    decay_rule=rule,
                    payload_hash=sliced.payload_hash,
                    item_count=len(sliced.valid_records),
                )
            )
            active_epoch = lane.ledger.get_active_epoch()
            target_expected = (
                active_epoch.epoch_id if expected_epoch is None else int(expected_epoch)
            )

            existing = lane.ledger.get_receipt(batch_key)
            if existing is not None and existing.status == "COMMITTED":
                if existing.payload_hash != sliced.payload_hash:
                    from .harp_ckpt_ledger import PayloadConflictError

                    raise PayloadConflictError(
                        f"Batch key {batch_key!r} conflicts with committed payload"
                    )
                snap = lane.reducer.snapshot(k=top_k or lane.top_k)
                return {
                    "batch_key": batch_key,
                    "decay_rule": rule,
                    "replayed": True,
                    "epoch_id": active_epoch.epoch_id,
                    "payload_hash": sliced.payload_hash,
                    "ranking": snap.to_dict(),
                    "weights": lane.optimizer.weights.to_dict(),
                    "quarantined_lots": list(lane.risk_gate.quarantined_lots),
                }

            if active_epoch.epoch_id != target_expected:
                from .harp_ckpt_ledger import EpochConflictError

                raise EpochConflictError(
                    f"Expected epoch {target_expected}, active epoch is {active_epoch.epoch_id}"
                )

            next_epoch = active_epoch.epoch_id + 1
            safe_records, risk_decision = lane.risk_gate.evaluate_batch(
                next_epoch, sliced.valid_records
            )
            features = lane.normalizer.normalize_batch(safe_records, query)
            _, batch_delta = lane.reducer.ingest_scored_batch(
                batch_key=batch_key,
                epoch_id=next_epoch,
                features=features,
                weights=lane.optimizer.weights.as_tuple(),
            )
            lane.optimizer.accumulate_micro_batch(active_epoch.epoch_id, features)
            step_payload: dict[str, Any] | None = None
            if apply_weight_step:
                step_res = lane.optimizer.step(
                    active_epoch.epoch_id, next_epoch_id=next_epoch
                )
                step_payload = step_res.to_dict()
            else:
                lane.optimizer.advance_epoch(next_epoch)

            commit_out = lane.ledger.commit_batch(
                batch_key=batch_key,
                expected_epoch=target_expected,
                payload_hash=sliced.payload_hash,
                item_count=len(features),
                micro_score_delta=batch_delta,
                new_weights_json=json.dumps(
                    lane.optimizer.weights.to_dict(), sort_keys=True
                ),
                new_step_index=lane.optimizer.step_index,
                new_total_micro_score=lane.reducer.total_score_micro,
                new_active_count=lane.reducer.active_count,
                version_tag=f"{rule}-epoch-{next_epoch}",
            )
            snap = lane.reducer.snapshot(k=top_k or lane.top_k)
            return {
                "batch_key": batch_key,
                "decay_rule": rule,
                "replayed": commit_out.replayed,
                "epoch_id": commit_out.epoch.epoch_id,
                "payload_hash": sliced.payload_hash,
                "intake": {
                    "valid_count": len(sliced.valid_records),
                    "masked_padding": sliced.masked_padding_count,
                    "masked_inactive": sliced.masked_inactive_count,
                    "future_cutoff": sliced.future_cutoff_count,
                    "rejected_non_finite": list(sliced.rejected_non_finite),
                    "rejected_invalid": list(sliced.rejected_invalid),
                },
                "risk_decision": risk_decision.to_dict(),
                "ranking": snap.to_dict(),
                "weights": lane.optimizer.weights.to_dict(),
                "weight_step": step_payload,
            }

    def lane_snapshot(self, rule: str, top_k: int | None = None) -> dict[str, Any]:
        with self._lock:
            lane = self.lane(rule)
            snap = lane.reducer.snapshot(k=top_k or lane.top_k)
            return {
                "decay_rule": rule,
                "active_epoch": lane.ledger.get_active_epoch().to_dict(),
                "ranking": snap.to_dict(),
                "weights": lane.optimizer.weights.to_dict(),
                "quarantined_lots": list(lane.risk_gate.quarantined_lots),
                "totals_reconcile": lane.reducer.reconcile_totals(),
            }

    def rollback_lane(self, rule: str, target_epoch: int) -> dict[str, Any]:
        """Roll back one version lane and fence every downstream module in that lane."""
        with self._lock:
            lane = self.lane(rule)
            outcome = lane.ledger.rollback_to_epoch(target_epoch)
            restored_weights = RankingWeights.from_dict(
                json.loads(outcome.restored_epoch.weights_json)
            )
            lane.normalizer.reset_to_epoch(target_epoch)
            removed_batches = lane.reducer.reset_to_epoch(target_epoch)
            purged_samples = lane.optimizer.rollback_to_epoch(
                target_epoch=target_epoch,
                restored_weights=restored_weights,
                restored_step_index=outcome.restored_epoch.step_index,
            )
            released_lots = lane.risk_gate.reset_to_epoch(target_epoch)
            rolled_set = set(outcome.rolled_back_batches)
            for header in self._registry.headers_for(rule):
                if header.batch_key in rolled_set:
                    self._registry.release(header.batch_key)
            return {
                "decay_rule": rule,
                "previous_epoch_id": outcome.previous_epoch_id,
                "restored_epoch_id": outcome.restored_epoch.epoch_id,
                "rolled_back_batches": list(outcome.rolled_back_batches),
                "removed_reducer_batches": removed_batches,
                "purged_staged_samples": purged_samples,
                "released_quarantined_lots": released_lots,
                "weights": lane.optimizer.weights.to_dict(),
                "total_score_micro": lane.reducer.total_score_micro,
                "totals_reconcile": lane.reducer.reconcile_totals(),
            }

    def run_versioned_parity(
        self,
        rule: str,
        records: Sequence[GutStringRecord] | None = None,
        query: AcousticQuery | None = None,
        micro_batch_size: int = 3,
    ) -> dict[str, Any]:
        """Six-mode parity audit with every mode forced through the same rule version."""
        with self._lock:
            from .string_parity_audit import (
                build_sample_catalog,
                build_sample_query,
            )

            catalog = list(records) if records is not None else build_sample_catalog(15)
            target_q = query or build_sample_query()
            lane = self.lane(rule)
            report = lane.auditor.run_six_mode_parity_with_rule(
                rule=rule,
                records=catalog,
                query=target_q,
                micro_batch_size=micro_batch_size,
            )
            return {"decay_rule": rule, **report.to_dict()}

    def replay_lane_baseline(
        self,
        rule: str,
        batches: Sequence[tuple[str, Sequence[GutStringRecord], AcousticQuery]],
    ) -> LaneReconciliationReport:
        """Replay committed batches on a pristine lane and reconcile exact micro-scores."""
        with self._lock:
            lane = self.lane(rule)
            snapshot_pairs = tuple(
                (item.string_sku, item.score_micro)
                for item in lane.reducer.rank_top_k()
            )
            snapshot_total = lane.reducer.total_score_micro
            snapshot_count = lane.reducer.active_count

            replay_lane = _RuleLane(rule, self._config)
            try:
                for batch_key, records, query in batches:
                    sliced = replay_lane.slicer.slice_pool(batch_key, records, query)
                    active = replay_lane.ledger.get_active_epoch()
                    next_epoch = active.epoch_id + 1
                    safe_records, _ = replay_lane.risk_gate.evaluate_batch(
                        next_epoch, sliced.valid_records
                    )
                    feats = replay_lane.normalizer.normalize_batch(safe_records, query)
                    _, batch_delta = replay_lane.reducer.ingest_scored_batch(
                        batch_key, next_epoch, feats,
                        replay_lane.optimizer.weights.as_tuple(),
                    )
                    replay_lane.optimizer.accumulate_micro_batch(
                        active.epoch_id, feats
                    )
                    replay_lane.optimizer.step(active.epoch_id, next_epoch_id=next_epoch)
                    replay_lane.ledger.commit_batch(
                        batch_key=batch_key,
                        expected_epoch=active.epoch_id,
                        payload_hash=sliced.payload_hash,
                        item_count=len(feats),
                        micro_score_delta=batch_delta,
                        new_weights_json=json.dumps(
                            replay_lane.optimizer.weights.to_dict(), sort_keys=True
                        ),
                        new_step_index=replay_lane.optimizer.step_index,
                        new_total_micro_score=replay_lane.reducer.total_score_micro,
                        new_active_count=replay_lane.reducer.active_count,
                        version_tag=f"{rule}-replay-{next_epoch}",
                    )
                replayed_pairs = tuple(
                    (item.string_sku, item.score_micro)
                    for item in replay_lane.reducer.rank_top_k()
                )
                return reconcile_lane(
                    decay_rule=rule,
                    snapshot_pairs=snapshot_pairs,
                    snapshot_total_micro=snapshot_total,
                    snapshot_active_count=snapshot_count,
                    replayed_pairs=replayed_pairs,
                    replayed_total_micro=replay_lane.reducer.total_score_micro,
                    replayed_active_count=replay_lane.reducer.active_count,
                )
            finally:
                replay_lane.close()

    def evaluate_cutover(
        self,
        candidate_rule: str = DECAY_RULE_V2,
        records: Sequence[GutStringRecord] | None = None,
        query: AcousticQuery | None = None,
        bench_items: int = 600,
        bench_batches: int = 12,
        gate: VersionSwitchGate | None = None,
    ) -> dict[str, Any]:
        """Run every hard gate and return an evidence-based cutover decision."""
        with self._lock:
            if candidate_rule not in self._lanes:
                raise UnknownDecayRuleError(
                    f"Candidate lane {candidate_rule!r} is not enabled"
                )
            from .string_parity_audit import (
                StringParityAuditor,
                build_sample_catalog,
                build_sample_query,
            )

            catalog = list(records) if records is not None else build_sample_catalog(15)
            target_q = query or build_sample_query()
            auditor = StringParityAuditor(top_k=self.lane(candidate_rule).top_k)

            parity_report = auditor.run_six_mode_parity_with_rule(
                rule=candidate_rule,
                records=catalog,
                query=target_q,
            )
            parity_ok = bool(parity_report.all_modes_equal)

            # Rollback reconciliation: drive the candidate lane forward, snapshot,
            # roll back to epoch 0, and require the board to return exactly to genesis.
            probe_lane = _RuleLane(candidate_rule, self._config)
            genesis_pairs: tuple[tuple[str, int], ...] = ()
            try:
                genesis_total = probe_lane.reducer.total_score_micro
                genesis_count = probe_lane.reducer.active_count
                probe_batches = [
                    (f"cutover-{candidate_rule}-b0", catalog[: len(catalog) // 2 or 1], target_q),
                    (f"cutover-{candidate_rule}-b1", catalog[len(catalog) // 2 or 1:], target_q),
                ]
                for batch_key, batch_records, q in probe_batches:
                    if not batch_records:
                        continue
                    sliced = probe_lane.slicer.slice_pool(batch_key, batch_records, q)
                    active = probe_lane.ledger.get_active_epoch()
                    next_epoch = active.epoch_id + 1
                    safe_records, _ = probe_lane.risk_gate.evaluate_batch(
                        next_epoch, sliced.valid_records
                    )
                    feats = probe_lane.normalizer.normalize_batch(safe_records, q)
                    _, batch_delta = probe_lane.reducer.ingest_scored_batch(
                        batch_key, next_epoch, feats,
                        probe_lane.optimizer.weights.as_tuple(),
                    )
                    probe_lane.optimizer.accumulate_micro_batch(active.epoch_id, feats)
                    probe_lane.optimizer.step(active.epoch_id, next_epoch_id=next_epoch)
                    probe_lane.ledger.commit_batch(
                        batch_key=batch_key,
                        expected_epoch=active.epoch_id,
                        payload_hash=sliced.payload_hash,
                        item_count=len(feats),
                        micro_score_delta=batch_delta,
                        new_weights_json=json.dumps(
                            probe_lane.optimizer.weights.to_dict(), sort_keys=True
                        ),
                        new_step_index=probe_lane.optimizer.step_index,
                        new_total_micro_score=probe_lane.reducer.total_score_micro,
                        new_active_count=probe_lane.reducer.active_count,
                    )
                probe_lane.normalizer.reset_to_epoch(0)
                probe_lane.reducer.reset_to_epoch(0)
                ledger_out = probe_lane.ledger.rollback_to_epoch(0)
                restored_w = RankingWeights.from_dict(
                    json.loads(ledger_out.restored_epoch.weights_json)
                )
                probe_lane.optimizer.rollback_to_epoch(
                    target_epoch=0,
                    restored_weights=restored_w,
                    restored_step_index=ledger_out.restored_epoch.step_index,
                )
                probe_lane.risk_gate.reset_to_epoch(0)
                rollback_report = reconcile_lane(
                    decay_rule=candidate_rule,
                    snapshot_pairs=genesis_pairs,
                    snapshot_total_micro=genesis_total,
                    snapshot_active_count=genesis_count,
                    replayed_pairs=tuple(
                        (item.string_sku, item.score_micro)
                        for item in probe_lane.reducer.rank_top_k()
                    ),
                    replayed_total_micro=probe_lane.reducer.total_score_micro,
                    replayed_active_count=probe_lane.reducer.active_count,
                )
                rollback_ok = (
                    rollback_report.matched
                    and probe_lane.reducer.reconcile_totals()
                    and probe_lane.ledger.get_active_epoch().epoch_id == 0
                )
            finally:
                probe_lane.close()

            bench = auditor.run_dual_rule_benchmark(items=bench_items, batches=bench_batches)
            v1m, v2m = bench[DECAY_RULE_V1], bench[candidate_rule]
            evaluator = CutoverEvaluator(gate or self._default_gate)
            decision = evaluator.decide(
                parity_ok=parity_ok,
                rollback_ok=rollback_ok,
                baseline_elapsed=float(v1m["elapsed_seconds"]),
                candidate_elapsed=float(v2m["elapsed_seconds"]),
                baseline_peak_kib=float(v1m["peak_memory_kib"]),
                candidate_peak_kib=float(v2m["peak_memory_kib"]),
                open_v1_batches=self._registry.open_batch_count(DECAY_RULE_V1),
                candidate_rule=candidate_rule,
                observed={
                    "parity_max_micro_delta": parity_report.max_micro_delta,
                    "parity_mismatched_modes": list(parity_report.mismatched_modes),
                    "rollback_report": rollback_report.to_dict(),
                    "benchmark": bench,
                },
            )
            return decision.to_dict()

    def close(self) -> None:
        with self._lock:
            for lane in self._lanes:
                self._lanes[lane].close()
