"""Archive subspaces, transfer tests and budget-matched importance samplers."""

from .subspace import (
    TailOperatorResult,
    collect_antithetic_archive,
    M1_sample_weighted_delta,
    M1b_capped_task_weighted_delta,
    M2_indep_block_symmetrized_sq_excess,
    select_rank_wishart_interlacing,
    select_rank_mp,
    leading_subspace,
    fit_archive_modes,
    fit_axis_aligned_subspace,
)
from .gates_and_estimators import (
    EstimatorOutput,
    default_h_min,
    draw_subspace_mixture,
    pilot_arm_weights,
    run_as_dis_estimator,
    rot_static_dis_nopilot,
    as_dis_sym0_nopilot,
    crossfit_prob_cv,
    weighted_ru_cvar,
    cvar_upper_bracket,
    select_policy,
    compute_projection_and_leakage_diagnostics,
)
from .baselines import (
    crude_mc,
    omc_structural_trigger_is,
    omc_kf49_pair_intersection,
    cold_full_ce_is,
    cold_projected_ce_is,
    deo_murthy_ssis,
    deo_murthy_ssis_published,
    quadratic_ssis_variant,
    archive_projected_ce_is,
    naive_warm_is,
    zerosim_proxy_best_is,
    axis_aligned_archive_dis,
    axis_aligned_archive_dis_matched_rank,
    axis_aligned_archive_dis_tuned_rank,
    unimodal_archive_dis,
    unimodal_archive_dis_single,
    unimodal_archive_dis_antipodal,
)
from .safety_certificates import (
    probability_bounds,
    certify_all_27_exact_nulls,
    run_stratified_null_verification,
)
