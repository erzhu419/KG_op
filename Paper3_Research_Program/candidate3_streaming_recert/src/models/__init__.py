"""Detectors, anytime-valid betting certificates, and SAAS Matérn-5/2 GP for Candidate 3 (`SR-SWO`)."""

from src.models.betting_edetector import (
    DEFAULT_KS_ALPHA,
    NAIVE_Z_CRIT_95,
    SR_DEFAULT_ARL_THRESHOLD,
    SR_DEFAULT_C_CLAMP,
    SR_DEFAULT_GRID,
    HedgedBettingOneSidedTest,
    MixtureSRBettingEDetector,
    NaiveFixedSampleZDetector,
    SAASMatern52GP,
    TwoSampleCovariateDriftDetector,
    berger_iut_cert_c,
    hurwitz_alpha_spending_delta,
    sample_exact_psd,
    sample_gp_joint,
)

__all__ = [
    "DEFAULT_KS_ALPHA",
    "NAIVE_Z_CRIT_95",
    "SR_DEFAULT_ARL_THRESHOLD",
    "SR_DEFAULT_C_CLAMP",
    "SR_DEFAULT_GRID",
    "HedgedBettingOneSidedTest",
    "MixtureSRBettingEDetector",
    "NaiveFixedSampleZDetector",
    "SAASMatern52GP",
    "TwoSampleCovariateDriftDetector",
    "berger_iut_cert_c",
    "hurwitz_alpha_spending_delta",
    "sample_exact_psd",
    "sample_gp_joint",
]
