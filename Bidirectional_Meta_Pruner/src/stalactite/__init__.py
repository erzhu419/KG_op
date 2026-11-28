"""Stalactite statistical localization, calibration, explicit cuts, and monotone relaxation."""

from .calibration import (
    CalibrationResult,
    audit_witness_set_score,
    calibrate_eb_small_m,
    calibrate_pac_binomial,
    calibrate_split_conformal,
    check_latent_covering_applicability,
    compute_joint_score,
    compute_raw_binary_score,
    compute_raw_continuous_score,
    compute_witness_set_score,
    evaluate_mixed_score,
    joint_thresholds,
)
from .explicit_cuts import (
    ContinuousPolytopeCutDomain,
    FullDomainCut,
    MixedBoxCutDomain,
    UnionOfBoxesCutDomain,
    apply_cut_sampling_strategy,
)
from .monotone_relaxation import (
    HardExclusionRecord,
    MonotoneRegionTracker,
    is_superset_domain,
)

__all__ = [
    "CalibrationResult",
    "ContinuousPolytopeCutDomain",
    "FullDomainCut",
    "HardExclusionRecord",
    "MixedBoxCutDomain",
    "MonotoneRegionTracker",
    "UnionOfBoxesCutDomain",
    "apply_cut_sampling_strategy",
    "audit_witness_set_score",
    "calibrate_eb_small_m",
    "calibrate_pac_binomial",
    "calibrate_split_conformal",
    "check_latent_covering_applicability",
    "compute_joint_score",
    "compute_raw_binary_score",
    "compute_raw_continuous_score",
    "compute_witness_set_score",
    "evaluate_mixed_score",
    "is_superset_domain",
    "joint_thresholds",
]
