"""Paired multi-epoch control arms and deterministic state-machine replay (`SR-SWO`)."""

from src.optimizers.sr_swo_arms import (
    C3_ARMS,
    DEFAULT_ALPHA_CERT,
    DEFAULT_ARL_THRESHOLD,
    DEFAULT_N_CAND_EP,
    PERIODIC_CHECKPOINT_EPOCHS,
    compute_array_sha256,
    episode_budget_for_arm,
    replay_c3_arm,
    run_c3_arm,
    sample_mean_and_mean_var,
    score_campaign_on_ground_truth,
)

__all__ = [
    "C3_ARMS",
    "DEFAULT_ALPHA_CERT",
    "DEFAULT_ARL_THRESHOLD",
    "DEFAULT_N_CAND_EP",
    "PERIODIC_CHECKPOINT_EPOCHS",
    "compute_array_sha256",
    "episode_budget_for_arm",
    "replay_c3_arm",
    "run_c3_arm",
    "sample_mean_and_mean_var",
    "score_campaign_on_ground_truth",
]
