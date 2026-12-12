"""Contracts for the versioned harmonic-decay rule registry and cutover gate."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

#: Legacy harmonic-decay rule: linear median-centered z-gap compliance.
DECAY_RULE_V1 = "decay_linear_v1"
#: New pilot harmonic-decay rule: log-transformed decay before standardization.
DECAY_RULE_V2 = "decay_log_v2"

SUPPORTED_DECAY_RULES: tuple[str, ...] = (DECAY_RULE_V1, DECAY_RULE_V2)
DEFAULT_DECAY_RULE = DECAY_RULE_V1


class UnknownDecayRuleError(ValueError):
    """Raised when a batch references a decay-rule version that is not registered."""


@dataclass(frozen=True)
class VersionedBatchHeader:
    """Version-routing header attached to every batch entering a versioned lane."""

    batch_key: str
    decay_rule: str
    payload_hash: str
    item_count: int

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "VersionedBatchHeader":
        rule = str(raw.get("decay_rule", DEFAULT_DECAY_RULE))
        return cls(
            batch_key=str(raw["batch_key"]),
            decay_rule=rule,
            payload_hash=str(raw.get("payload_hash", "")),
            item_count=int(raw.get("item_count", 0)),
        )


@dataclass(frozen=True)
class LaneReconciliationReport:
    """Exact reconciliation result between a lane snapshot and its committed ledger."""

    decay_rule: str
    matched: bool
    snapshot_total_micro: int
    replayed_total_micro: int
    snapshot_active_count: int
    replayed_active_count: int
    snapshot_top_k: tuple[tuple[str, int], ...]
    replayed_top_k: tuple[tuple[str, int], ...]
    divergent_skus: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "decay_rule": self.decay_rule,
            "matched": self.matched,
            "snapshot_total_micro": self.snapshot_total_micro,
            "replayed_total_micro": self.replayed_total_micro,
            "snapshot_active_count": self.snapshot_active_count,
            "replayed_active_count": self.replayed_active_count,
            "snapshot_top_k": [
                {"string_sku": sku, "score_micro": score}
                for sku, score in self.snapshot_top_k
            ],
            "replayed_top_k": [
                {"string_sku": sku, "score_micro": score}
                for sku, score in self.replayed_top_k
            ],
            "divergent_skus": list(self.divergent_skus),
        }


@dataclass(frozen=True)
class VersionSwitchDecision:
    """Evidence-backed cutover decision produced by the VersionSwitchGate."""

    recommended_rule: str
    can_cut_over: bool
    reasons: tuple[str, ...]
    parity_ok: bool
    rollback_reconciliation_ok: bool
    performance_within_budget: bool
    v1_open_batch_count: int
    observed: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "recommended_rule": self.recommended_rule,
            "can_cut_over": self.can_cut_over,
            "reasons": list(self.reasons),
            "checks": {
                "six_mode_parity_ok": self.parity_ok,
                "rollback_reconciliation_ok": self.rollback_reconciliation_ok,
                "performance_within_budget": self.performance_within_budget,
                "v1_open_batch_count": self.v1_open_batch_count,
            },
            "observed": dict(self.observed),
        }


@dataclass(frozen=True)
class VersionSwitchGate:
    """Hard thresholds a shadowed v2 rule must satisfy before it may replace v1.

    The 1.10 headroom absorbs sub-millisecond benchmark scheduling noise while
    still rejecting any real resource regression; observed ratios are always
    surfaced verbatim in the decision report so the tolerance stays auditable.
    """

    max_elapsed_ratio: float = 1.10
    max_peak_memory_ratio: float = 1.10
    require_zero_open_v1_batches: bool = True

    @classmethod
    def default(cls) -> "VersionSwitchGate":
        return cls()
