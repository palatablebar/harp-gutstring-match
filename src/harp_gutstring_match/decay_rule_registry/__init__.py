"""Versioned harmonic-decay rule registry separating legacy (v1) and new (v2) scoring."""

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
from .service import (
    CutoverEvaluator,
    DecayRuleRegistry,
    VersionedDecayNormalizer,
    reconcile_lane,
    transform_decay_value,
)

__all__ = [
    "DECAY_RULE_V1",
    "DECAY_RULE_V2",
    "DEFAULT_DECAY_RULE",
    "SUPPORTED_DECAY_RULES",
    "CutoverEvaluator",
    "DecayRuleRegistry",
    "LaneReconciliationReport",
    "UnknownDecayRuleError",
    "VersionedBatchHeader",
    "VersionedDecayNormalizer",
    "VersionSwitchDecision",
    "VersionSwitchGate",
    "reconcile_lane",
    "transform_decay_value",
]
