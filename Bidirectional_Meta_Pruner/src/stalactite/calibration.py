"""Conformal & PAC set-level calibration, witness upper bounds, and joint mixed scores.

Implements v1.2.1 Theorem 1' & Theorem 2' §3.1 contracts:
- Split-conformal marginal retention preserving +inf ('unknown' witness) tasks without
  ever dropping calibration tasks or substituting 0.
- Exact PAC / RCPS binomial tolerance interval via scipy.stats.binom.sf (n >= 59 at 5%/5%).
- Conservative primal witness upper bound S_bar_i in K_i(epsilon_opt) (P0-1: never score-MIP dual LB).
- Model-dependent Empirical Bayes small-M fallback explicitly tagged ValidityKind.MODEL_BASED.
- Joint mixed-variable score S = max{s_bin/a_b, s_cont/a_c} and exact (q_b, q_c) thresholds (P0-2).
- Fixed-discrete-mode Lipschitz covering applicability check (P0-7).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from src.core.interfaces import StructuredContext, ValidityKind


@dataclass(frozen=True)
class CalibrationResult:
    """Immutable audit record for task-level retention threshold calibration."""

    q_hat: float
    order_statistic_k: Optional[int]
    n_cal: int
    n_finite: int
    n_infinite: int
    delta_cut: float
    beta_cal: Optional[float]
    validity_kind: ValidityKind
    method: str
    is_full_domain_fallback: bool
    achieved_tail_bound: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def _validate_scores(scores: Sequence[float] | np.ndarray) -> np.ndarray:
    """Validate 1D calibration nonconformity scores, keeping +inf and rejecting NaN/-inf."""
    arr = np.asarray(scores, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"Calibration scores must be 1D, got shape {arr.shape}")
    if np.any(np.isnan(arr)):
        raise ValueError(
            "Calibration scores contain NaN; mark missing witnesses as +np.inf, never NaN."
        )
    if np.any(np.isneginf(arr)):
        raise ValueError("Calibration scores cannot contain -inf.")
    return arr


def _exact_conformal_rank(n: int, delta_cut: float) -> int:
    """Compute exact k = ceil((n + 1) * (1 - delta_cut)) avoiding IEEE-754 binary drift."""
    d_n = Decimal(n + 1)
    d_one_minus = Decimal("1") - Decimal(str(delta_cut))
    prod = d_n * d_one_minus
    k = int(prod.to_integral_value(rounding="ROUND_CEILING"))
    return max(1, k)


def calibrate_split_conformal(
    scores: Sequence[float] | np.ndarray,
    delta_cut: float = 0.05,
) -> CalibrationResult:
    """Calibrate marginal split-conformal threshold q_hat (Theorem 1').

    Preserves +np.inf entries ('unknown' witnesses) without dropping tasks.
    For delta_cut=0.05:
      - n=4  -> k=5 > 4  -> q_hat = +inf
      - n=10 -> k=11 > 10 -> q_hat = +inf
      - n=25 -> k=25     -> sorted_scores[24] (maximum)
      - n=60 -> k=58     -> sorted_scores[57]
    """
    if not (0.0 < delta_cut < 1.0):
        raise ValueError(f"delta_cut must be in (0, 1), got {delta_cut}")
    arr = _validate_scores(scores)
    n = int(arr.size)
    n_inf = int(np.sum(np.isposinf(arr)))
    n_fin = n - n_inf

    if n == 0:
        return CalibrationResult(
            q_hat=float(np.inf),
            order_statistic_k=None,
            n_cal=0,
            n_finite=0,
            n_infinite=0,
            delta_cut=float(delta_cut),
            beta_cal=None,
            validity_kind=ValidityKind.FINITE_SAMPLE,
            method="split_conformal_marginal",
            is_full_domain_fallback=True,
            achieved_tail_bound=None,
            metadata={"reason": "empty_calibration_set"},
        )

    k = _exact_conformal_rank(n, delta_cut)
    if k > n:
        return CalibrationResult(
            q_hat=float(np.inf),
            order_statistic_k=None,
            n_cal=n,
            n_finite=n_fin,
            n_infinite=n_inf,
            delta_cut=float(delta_cut),
            beta_cal=None,
            validity_kind=ValidityKind.FINITE_SAMPLE,
            method="split_conformal_marginal",
            is_full_domain_fallback=True,
            achieved_tail_bound=None,
            metadata={"required_rank_k": k, "reason": "k_exceeds_n_cal"},
        )

    sorted_scores = np.sort(arr)
    q_hat = float(sorted_scores[k - 1])
    return CalibrationResult(
        q_hat=q_hat,
        order_statistic_k=k,
        n_cal=n,
        n_finite=n_fin,
        n_infinite=n_inf,
        delta_cut=float(delta_cut),
        beta_cal=None,
        validity_kind=ValidityKind.FINITE_SAMPLE,
        method="split_conformal_marginal",
        is_full_domain_fallback=bool(np.isinf(q_hat)),
        achieved_tail_bound=None,
        metadata={"marginal_coverage_lower_bound": float(k) / float(n + 1)},
    )


def calibrate_pac_binomial(
    scores: Sequence[float] | np.ndarray,
    delta_cut: float = 0.05,
    beta_cal: float = 0.05,
) -> CalibrationResult:
    """Calibrate PAC / RCPS binomial tolerance interval threshold (Theorem 1' §2.2).

    Finds smallest k in {1, ..., n} satisfying P(Bin(n, 1 - delta_cut) >= k) <= beta_cal
    via exact scipy.stats.binom.sf(k - 1, n, 1 - delta_cut).
    At delta_cut = beta_cal = 0.05, finite k requires n >= 59.
    """
    if not (0.0 < delta_cut < 1.0):
        raise ValueError(f"delta_cut must be in (0, 1), got {delta_cut}")
    if not (0.0 < beta_cal < 1.0):
        raise ValueError(f"beta_cal must be in (0, 1), got {beta_cal}")
    arr = _validate_scores(scores)
    n = int(arr.size)
    n_inf = int(np.sum(np.isposinf(arr)))
    n_fin = n - n_inf

    if n == 0:
        return CalibrationResult(
            q_hat=float(np.inf),
            order_statistic_k=None,
            n_cal=0,
            n_finite=0,
            n_infinite=0,
            delta_cut=float(delta_cut),
            beta_cal=float(beta_cal),
            validity_kind=ValidityKind.FINITE_SAMPLE,
            method="pac_binomial_tolerance",
            is_full_domain_fallback=True,
            achieved_tail_bound=1.0,
            metadata={"reason": "empty_calibration_set"},
        )

    p_keep = float(Decimal("1") - Decimal(str(delta_cut)))
    chosen_k: Optional[int] = None
    chosen_tail: Optional[float] = None
    for k in range(1, n + 1):
        tail_prob = float(stats.binom.sf(k - 1, n, p_keep))
        if tail_prob <= beta_cal + 1e-15:
            chosen_k = k
            chosen_tail = tail_prob
            break

    if chosen_k is None:
        min_possible_tail = float(stats.binom.sf(n - 1, n, p_keep))
        return CalibrationResult(
            q_hat=float(np.inf),
            order_statistic_k=None,
            n_cal=n,
            n_finite=n_fin,
            n_infinite=n_inf,
            delta_cut=float(delta_cut),
            beta_cal=float(beta_cal),
            validity_kind=ValidityKind.FINITE_SAMPLE,
            method="pac_binomial_tolerance",
            is_full_domain_fallback=True,
            achieved_tail_bound=min_possible_tail,
            metadata={
                "reason": "insufficient_n_cal_for_pac_bound",
                "max_rank_tail_prob": min_possible_tail,
            },
        )

    sorted_scores = np.sort(arr)
    q_hat = float(sorted_scores[chosen_k - 1])
    return CalibrationResult(
        q_hat=q_hat,
        order_statistic_k=chosen_k,
        n_cal=n,
        n_finite=n_fin,
        n_infinite=n_inf,
        delta_cut=float(delta_cut),
        beta_cal=float(beta_cal),
        validity_kind=ValidityKind.FINITE_SAMPLE,
        method="pac_binomial_tolerance",
        is_full_domain_fallback=bool(np.isinf(q_hat)),
        achieved_tail_bound=chosen_tail,
        metadata={"p_keep": p_keep},
    )


def calibrate_eb_small_m(
    scores: Sequence[float] | np.ndarray,
    delta_cut: float = 0.05,
    prior_mean: float = 1.0,
    prior_var: float = 1.0,
    prior_weight: float = 4.0,
    min_scale: float = 1e-3,
) -> CalibrationResult:
    """Small-M Empirical Bayes parametric shrinkage fallback (explicitly MODEL_BASED).

    Used ONLY as a separately labeled side-column diagnostic when M_cal is too small
    for finite-sample conformal quantiles (e.g., M_cal in {4, 10}). Never carries
    ValidityKind.FINITE_SAMPLE.
    """
    if not (0.0 < delta_cut < 1.0):
        raise ValueError(f"delta_cut must be in (0, 1), got {delta_cut}")
    if prior_var <= 0.0 or prior_weight <= 0.0 or min_scale <= 0.0:
        raise ValueError("prior_var, prior_weight, and min_scale must be > 0")

    arr = _validate_scores(scores)
    n = int(arr.size)
    inf_mask = np.isposinf(arr)
    n_inf = int(np.sum(inf_mask))
    finite_vals = arr[~inf_mask]
    n_fin = int(finite_vals.size)

    # Account conservatively for missing/infinite witness fraction before parametric fit
    missing_rate = (float(n_inf) / float(n)) if n > 0 else 0.0
    effective_delta = delta_cut - missing_rate
    if effective_delta <= 0.0:
        return CalibrationResult(
            q_hat=float(np.inf),
            order_statistic_k=None,
            n_cal=n,
            n_finite=n_fin,
            n_infinite=n_inf,
            delta_cut=float(delta_cut),
            beta_cal=None,
            validity_kind=ValidityKind.MODEL_BASED,
            method="empirical_bayes_model_based",
            is_full_domain_fallback=True,
            achieved_tail_bound=None,
            metadata={
                "distribution_free": False,
                "reason": "missing_witness_rate_exceeds_delta_cut",
                "missing_rate": missing_rate,
            },
        )

    if n_fin == 0:
        post_mean = float(prior_mean)
        post_var = float(prior_var)
        eff_n = float(prior_weight)
    else:
        sample_mean = float(np.mean(finite_vals))
        ss_within = float(np.sum((finite_vals - sample_mean) ** 2))
        eff_n = float(prior_weight + n_fin)
        post_mean = (prior_weight * prior_mean + n_fin * sample_mean) / eff_n
        ss_between = (
            (prior_weight * n_fin) / eff_n * ((sample_mean - prior_mean) ** 2)
        )
        post_var = (prior_weight * prior_var + ss_within + ss_between) / eff_n

    pred_scale = max(math.sqrt(post_var * (1.0 + 1.0 / eff_n)), min_scale)
    t_crit = float(stats.t.ppf(1.0 - effective_delta, df=max(eff_n, 1.0)))
    q_hat = max(0.0, post_mean + t_crit * pred_scale)

    return CalibrationResult(
        q_hat=float(q_hat),
        order_statistic_k=None,
        n_cal=n,
        n_finite=n_fin,
        n_infinite=n_inf,
        delta_cut=float(delta_cut),
        beta_cal=None,
        validity_kind=ValidityKind.MODEL_BASED,
        method="empirical_bayes_model_based",
        is_full_domain_fallback=False,
        achieved_tail_bound=None,
        metadata={
            "distribution_free": False,
            "posterior_mean": post_mean,
            "predictive_scale": pred_scale,
            "effective_df": eff_n,
        },
    )


def audit_witness_set_score(
    score_fn: Callable[[Any, np.ndarray], float],
    context: Any,
    witness_x: Optional[np.ndarray],
    primal_val: Optional[float],
    dual_bound: Optional[float],
    epsilon_opt: float,
    *,
    feasibility_verified: bool = False,
    is_restricted_dual_bound: bool = False,
    score_mip_dual_bound: Optional[float] = None,
    tol: float = 0.0,
    strict_zero_slack: bool = True,
) -> Tuple[float, Dict[str, Any]]:
    """Verify membership in inner near-optimal set K_i(epsilon_opt) and return S_bar_i (P0-1).

    Requires explicit `feasibility_verified=True` (defaults to False so unverified points
    can never receive a finite calibration score). Never accepts a score-MIP dual lower
    bound or a restricted-domain dual bound. Defaults to zero positive slack (`tol=0.0`)
    above `dual_bound + epsilon_opt`; returns +np.inf ('unknown') otherwise.
    """
    if not math.isfinite(float(tol)) or tol < 0.0 or (strict_zero_slack and tol > 0):
        raise ValueError(f"tol must be >= 0, got {tol}")
    if score_mip_dual_bound is not None:
        raise ValueError(
            "P0-1 violation: score-MIP dual lower bounds are strictly forbidden for calibration."
        )
    if is_restricted_dual_bound:
        raise ValueError(
            "P0-1 violation: dual_bound must be a full-domain lower bound, never restricted-domain."
        )
    if not callable(score_fn):
        raise ValueError(
            "P0-1 violation: score_fn must be callable on a concrete primal witness_x."
        )
    if not math.isfinite(float(epsilon_opt)) or epsilon_opt < 0.0:
        raise ValueError(f"epsilon_opt must be >= 0, got {epsilon_opt}")

    if witness_x is None:
        return float(np.inf), {"status": "unknown", "reason": "missing_witness"}
    if not feasibility_verified:
        return float(np.inf), {"status": "unknown", "reason": "feasibility_not_verified"}

    x_arr = np.asarray(witness_x, dtype=float)
    if x_arr.ndim != 1 or x_arr.size == 0 or not np.all(np.isfinite(x_arr)):
        return float(np.inf), {"status": "unknown", "reason": "invalid_witness_vector"}

    if isinstance(context, StructuredContext) and x_arr.size != context.dim:
        raise ValueError(
            f"witness_x dimension {x_arr.size} does not match context.dim {context.dim}"
        )

    if (
        primal_val is None
        or dual_bound is None
        or math.isnan(float(primal_val))
        or math.isnan(float(dual_bound))
        or math.isinf(float(primal_val))
        or bool(np.isposinf(float(dual_bound)))
    ):
        return float(np.inf), {"status": "unknown", "reason": "missing_or_invalid_bounds"}

    p_val = float(primal_val)
    d_val = float(dual_bound)
    if p_val > d_val + float(epsilon_opt) + float(tol):
        return float(np.inf), {
            "status": "unknown",
            "reason": "witness_outside_inner_set_K_i",
            "primal_val": p_val,
            "dual_bound": d_val,
            "epsilon_opt": float(epsilon_opt),
            "excess": p_val - (d_val + float(epsilon_opt)),
        }

    s_bar = float(score_fn(context, x_arr))
    if math.isnan(s_bar) or bool(np.isneginf(s_bar)):
        raise ValueError(f"score_fn returned invalid score {s_bar}")
    return s_bar, {
        "status": "verified_witness_upper_bound",
        "primal_val": p_val,
        "dual_bound": d_val,
        "epsilon_opt": float(epsilon_opt),
        "effective_epsilon_opt": float(epsilon_opt + tol),
        "s_bar": s_bar,
    }


def compute_witness_set_score(
    score_fn: Callable[[Any, np.ndarray], float],
    context: Any,
    witness_x: Optional[np.ndarray],
    primal_val: Optional[float],
    dual_bound: Optional[float],
    epsilon_opt: float,
    *,
    feasibility_verified: bool = False,
    is_restricted_dual_bound: bool = False,
    score_mip_dual_bound: Optional[float] = None,
    tol: float = 0.0,
    strict_zero_slack: bool = True,
) -> float:
    """Compute conservative witness set score upper bound S_bar_i in K_i(epsilon_opt) (P0-1)."""
    s_bar, _ = audit_witness_set_score(
        score_fn=score_fn,
        context=context,
        witness_x=witness_x,
        primal_val=primal_val,
        dual_bound=dual_bound,
        epsilon_opt=epsilon_opt,
        feasibility_verified=feasibility_verified,
        is_restricted_dual_bound=is_restricted_dual_bound,
        score_mip_dual_bound=score_mip_dual_bound,
        tol=tol,
        strict_zero_slack=strict_zero_slack,
    )
    return s_bar


def compute_raw_binary_score(
    x_bin: np.ndarray, q_prob: np.ndarray
) -> float:
    """Compute raw binary score s_bin(C, x) = max_j |x_j - q_hat_j(C)|."""
    xb = np.asarray(x_bin, dtype=float)
    qp = np.asarray(q_prob, dtype=float)
    if xb.shape != qp.shape:
        raise ValueError(f"x_bin shape {xb.shape} != q_prob shape {qp.shape}")
    if xb.size == 0:
        return 0.0
    return float(np.max(np.abs(xb - qp)))


def compute_raw_continuous_score(
    x_cont: np.ndarray,
    mu_cont: np.ndarray,
    sigma_cont: np.ndarray,
    scale_floor: float = 1e-6,
) -> float:
    """Compute raw continuous score s_cont(C, x) = max_l |x_l - mu_l| / max(sigma_l, scale_floor)."""
    if scale_floor <= 0.0:
        raise ValueError(f"scale_floor must be > 0, got {scale_floor}")
    xc = np.asarray(x_cont, dtype=float)
    mu = np.asarray(mu_cont, dtype=float)
    sg = np.asarray(sigma_cont, dtype=float)
    if xc.shape != mu.shape or xc.shape != sg.shape:
        raise ValueError(
            f"Shape mismatch: x_cont={xc.shape}, mu_cont={mu.shape}, sigma_cont={sg.shape}"
        )
    if xc.size == 0:
        return 0.0
    denom = np.maximum(sg, float(scale_floor))
    return float(np.max(np.abs(xc - mu) / denom))


def compute_joint_score(
    s_bin: Optional[float],
    s_cont: Optional[float],
    a_b: float,
    a_c: float,
    has_bin: bool,
    has_cont: bool,
    scale_floor: float = 1e-6,
) -> float:
    """Compute single joint mixed-variable nonconformity score (P0-2).

    S(C, x) = max{s_bin / a_b, s_cont / a_c}, handling pure-binary or pure-continuous
    regimes without double-spending delta_cut.
    """
    if scale_floor <= 0.0:
        raise ValueError(f"scale_floor must be > 0, got {scale_floor}")
    if not has_bin and not has_cont:
        raise ValueError("At least one of has_bin or has_cont must be True")

    terms = []
    if has_bin:
        if a_b <= 0.0:
            raise ValueError(f"a_b must be > 0 when has_bin=True, got {a_b}")
        if s_bin is None or math.isnan(float(s_bin)) or float(s_bin) < -1e-12:
            raise ValueError(f"Invalid s_bin={s_bin}")
        eff_a_b = max(float(a_b), float(scale_floor))
        terms.append(max(0.0, float(s_bin)) / eff_a_b)

    if has_cont:
        if a_c <= 0.0:
            raise ValueError(f"a_c must be > 0 when has_cont=True, got {a_c}")
        if s_cont is None or math.isnan(float(s_cont)) or float(s_cont) < -1e-12:
            raise ValueError(f"Invalid s_cont={s_cont}")
        eff_a_c = max(float(a_c), float(scale_floor))
        terms.append(max(0.0, float(s_cont)) / eff_a_c)

    return float(max(terms))


def joint_thresholds(
    q_hat: float,
    a_b: float,
    a_c: float,
    scale_floor: float = 1e-6,
) -> Tuple[float, float]:
    """Map calibrated joint quantile q_hat to (q_b, q_c) = (a_b * q_hat, a_c * q_hat) (P0-2)."""
    if scale_floor <= 0.0:
        raise ValueError(f"scale_floor must be > 0, got {scale_floor}")
    if a_b <= 0.0 or a_c <= 0.0:
        raise ValueError(f"a_b and a_c must be > 0, got a_b={a_b}, a_c={a_c}")
    if math.isnan(float(q_hat)) or float(q_hat) < 0.0:
        raise ValueError(f"q_hat must be >= 0 or +inf, got {q_hat}")
    if math.isinf(float(q_hat)):
        return float(np.inf), float(np.inf)
    eff_a_b = max(float(a_b), float(scale_floor))
    eff_a_c = max(float(a_c), float(scale_floor))
    return eff_a_b * float(q_hat), eff_a_c * float(q_hat)


def evaluate_mixed_score(
    context: StructuredContext,
    x: np.ndarray,
    q_prob_bin: Optional[np.ndarray] = None,
    mu_cont: Optional[np.ndarray] = None,
    sigma_cont: Optional[np.ndarray] = None,
    a_b: float = 1.0,
    a_c: float = 1.0,
    scale_floor: float = 1e-6,
) -> float:
    """Evaluate joint mixed nonconformity score directly on (context, x)."""
    x_arr = np.asarray(x, dtype=float)
    if x_arr.shape != (context.dim,):
        raise ValueError(f"Expected x of shape ({context.dim},), got {x_arr.shape}")
    has_bin = context.d_bin > 0
    has_cont = context.d_cont > 0
    s_b: Optional[float] = None
    s_c: Optional[float] = None
    if has_bin:
        if q_prob_bin is None:
            raise ValueError("q_prob_bin required when context.d_bin > 0")
        qp = np.asarray(q_prob_bin, dtype=float)
        if qp.shape == (context.dim,) and context.d_bin != context.dim:
            qp = qp[context.bin_indices]
        s_b = compute_raw_binary_score(x_arr[context.bin_indices], qp)
    if has_cont:
        if mu_cont is None or sigma_cont is None:
            raise ValueError("mu_cont and sigma_cont required when context.d_cont > 0")
        mu = np.asarray(mu_cont, dtype=float)
        sg = np.asarray(sigma_cont, dtype=float)
        if mu.shape == (context.dim,) and context.d_cont != context.dim:
            mu = mu[context.cont_indices]
        if sg.shape == (context.dim,) and context.d_cont != context.dim:
            sg = sg[context.cont_indices]
        s_c = compute_raw_continuous_score(
            x_arr[context.cont_indices], mu, sg, scale_floor=scale_floor
        )
    return compute_joint_score(
        s_bin=s_b,
        s_cont=s_c,
        a_b=a_b,
        a_c=a_c,
        has_bin=has_bin,
        has_cont=has_cont,
        scale_floor=scale_floor,
    )


def check_latent_covering_applicability(
    latent_dim: int,
    ambient_dim: int,
    *,
    fixed_discrete_mode: bool,
    uses_discontinuous_rounding: bool = False,
    lipschitz_g: Optional[float] = None,
    lipschitz_j: Optional[float] = None,
    eps_manifold: float = 0.0,
    h_mesh: float = 0.0,
    repair_distance_bound: Optional[float] = None,
    repair_objective_bound: Optional[float] = None,
) -> Dict[str, Any]:
    """Audit applicability of Theorem 2' §3.1 latent covering bound (P0-7).

    Explicitly scopes Lipschitz covering guarantees to a fixed discrete configuration
    with smooth decoding, rejecting discontinuous discrete rounding or full-rank
    dimension-reduction claims, and separating distance-unit vs objective-unit repair bounds.
    """
    if latent_dim <= 0 or ambient_dim <= 0:
        raise ValueError("latent_dim and ambient_dim must be positive integers")

    if not fixed_discrete_mode or uses_discontinuous_rounding:
        return {
            "applicable": False,
            "dimension_reduction_active": False,
            "reason": (
                "discontinuous_discrete_rounding_violates_lipschitz"
                if uses_discontinuous_rounding
                else "unfixed_discrete_mode_requires_mode_enumeration"
            ),
            "suboptimality_upper_bound": None,
        }

    if lipschitz_g is None or lipschitz_j is None or lipschitz_g < 0.0 or lipschitz_j < 0.0:
        return {
            "applicable": False,
            "dimension_reduction_active": latent_dim < ambient_dim,
            "reason": "missing_or_negative_lipschitz_constants",
            "suboptimality_upper_bound": None,
        }

    base_term = float(lipschitz_j) * (float(eps_manifold) + float(lipschitz_g) * float(h_mesh))
    if repair_objective_bound is not None and repair_distance_bound is not None:
        raise ValueError(
            "Provide at most one of repair_distance_bound or repair_objective_bound to avoid unit conflation (P0-7)."
        )
    if repair_objective_bound is not None:
        bound = base_term + float(repair_objective_bound)
        repair_unit = "objective_delta"
    elif repair_distance_bound is not None:
        bound = base_term + float(lipschitz_j) * float(repair_distance_bound)
        repair_unit = "euclidean_distance_scaled_by_L_J"
    else:
        bound = base_term
        repair_unit = "none"

    dim_reduced = latent_dim < ambient_dim
    return {
        "applicable": True,
        "dimension_reduction_active": dim_reduced,
        "reason": (
            "valid_fixed_mode_low_rank_lipschitz"
            if dim_reduced
            else "full_or_expanded_rank_no_dimension_reduction"
        ),
        "latent_dim": int(latent_dim),
        "ambient_dim": int(ambient_dim),
        "repair_unit": repair_unit,
        "suboptimality_upper_bound": float(bound),
    }


def compute_combined_stat_quality_gap(r_cut: float, eps_R: float) -> float:
    """Compute combined statistical global quality gap r_total = (1 + r_cut) / (1 - eps_R) - 1.

    Implements GPT-6 Pro Round-3 §5.2: if calibrated retention gives v_R* <= (1 + r_cut) v*
    and the restricted solver achieves (U_R - L_R) / U_R <= eps_R < 1, then
    U_R <= ((1 + r_cut) / (1 - eps_R)) v*.
    """
    rc = float(r_cut)
    er = float(eps_R)
    if not math.isfinite(rc) or rc < 0.0:
        raise ValueError(f"r_cut must be finite and >= 0, got {r_cut}")
    if not math.isfinite(er) or not (0.0 <= er < 1.0):
        raise ValueError(f"eps_R must be in [0, 1), got {eps_R}")
    return float((1.0 + rc) / (1.0 - er) - 1.0)


def required_eps_r_for_stat_quality(r_target: float, r_cut: float) -> float:
    """Compute maximum restricted solver relative gap eps_R needed to meet r_target."""
    rt = float(r_target)
    rc = float(r_cut)
    if not math.isfinite(rt) or not math.isfinite(rc) or rc < 0.0 or rt < rc:
        raise ValueError(f"Require 0 <= r_cut <= r_target, got r_cut={r_cut}, r_target={r_target}")
    return float(1.0 - (1.0 + rc) / (1.0 + rt))


def decompose_mixed_score(
    context: StructuredContext,
    x: np.ndarray,
    q_prob_bin: Optional[np.ndarray] = None,
    mu_cont: Optional[np.ndarray] = None,
    sigma_cont: Optional[np.ndarray] = None,
    a_b: float = 1.0,
    a_c: float = 1.0,
    scale_floor: float = 1e-6,
) -> Dict[str, Any]:
    """Decompose joint mixed score S(C, x) into binary vs continuous blocks & controlling coord."""
    x_arr = np.asarray(x, dtype=float).ravel()
    if x_arr.shape != (context.dim,):
        raise ValueError(f"Expected x of shape ({context.dim},), got {x_arr.shape}")
    if scale_floor <= 0.0:
        raise ValueError(f"scale_floor must be > 0, got {scale_floor}")

    has_bin = context.d_bin > 0
    has_cont = context.d_cont > 0
    if not has_bin and not has_cont:
        raise ValueError("Context must have at least one binary or continuous coordinate")

    raw_s_bin = 0.0
    bin_score = -np.inf
    bin_argmax_local: Optional[int] = None
    bin_argmax_coord: Optional[int] = None
    if has_bin:
        if q_prob_bin is None:
            raise ValueError("q_prob_bin required when context.d_bin > 0")
        qp = np.asarray(q_prob_bin, dtype=float).ravel()
        if qp.size == context.dim and context.d_bin != context.dim:
            qp = qp[context.bin_indices]
        b_res = np.abs(x_arr[context.bin_indices] - qp)
        bin_argmax_local = int(np.argmax(b_res))
        bin_argmax_coord = int(context.bin_indices[bin_argmax_local])
        raw_s_bin = float(b_res[bin_argmax_local])
        bin_score = raw_s_bin / max(float(a_b), float(scale_floor))

    raw_s_cont = 0.0
    cont_score = -np.inf
    cont_argmax_local: Optional[int] = None
    cont_argmax_coord: Optional[int] = None
    if has_cont:
        if mu_cont is None or sigma_cont is None:
            raise ValueError("mu_cont and sigma_cont required when context.d_cont > 0")
        mu = np.asarray(mu_cont, dtype=float).ravel()
        sg = np.asarray(sigma_cont, dtype=float).ravel()
        if mu.size == context.dim and context.d_cont != context.dim:
            mu = mu[context.cont_indices]
        if sg.size == context.dim and context.d_cont != context.dim:
            sg = sg[context.cont_indices]
        denom = np.maximum(sg, float(scale_floor))
        c_res = np.abs(x_arr[context.cont_indices] - mu) / denom
        cont_argmax_local = int(np.argmax(c_res))
        cont_argmax_coord = int(context.cont_indices[cont_argmax_local])
        raw_s_cont = float(c_res[cont_argmax_local])
        cont_score = raw_s_cont / max(float(a_c), float(scale_floor))

    if has_cont and (not has_bin or cont_score > bin_score + 1e-15):
        controlling_block = "continuous"
        controlling_coordinate = f"e_{cont_argmax_local}"
        controlling_local = cont_argmax_local
        controlling_dim_idx = cont_argmax_coord
        joint_score = float(cont_score)
    else:
        controlling_block = "binary"
        controlling_coordinate = f"y_{bin_argmax_local}"
        controlling_local = bin_argmax_local
        controlling_dim_idx = bin_argmax_coord
        joint_score = float(bin_score)

    return {
        "raw_binary_score": float(raw_s_bin),
        "raw_continuous_score": float(raw_s_cont),
        "binary_score": float(bin_score) if has_bin else 0.0,
        "continuous_score": float(cont_score) if has_cont else 0.0,
        "joint_score": joint_score,
        "controlling_block": controlling_block,
        "controlling_coordinate": controlling_coordinate,
        "controlling_local_index": controlling_local,
        "controlling_dim_index": controlling_dim_idx,
        "binary_argmax_local": bin_argmax_local,
        "continuous_argmax_local": cont_argmax_local,
    }


def derive_public_facility_pairs(
    facility_coords: Optional[np.ndarray] = None,
    *,
    ship_cost: Optional[np.ndarray] = None,
    max_pair_dist: Optional[float] = None,
) -> List[Tuple[int, int]]:
    """Derive disjoint facility pairs P(C) strictly from PUBLIC coordinates/distances.

    Uses deterministic greedy nearest-neighbor matching on pairwise Euclidean distances
    between public facility coordinates (or shipping cost profiles if coordinates are not
    provided). NEVER relies on hidden generator index parity `(2p, 2p+1)`. Tie-breaks
    canonically by rounded public feature vectors so matching is permutation-equivariant.
    """
    if facility_coords is not None:
        feats = np.asarray(facility_coords, dtype=np.float64)
        if feats.ndim != 2 or feats.shape[0] < 2:
            return []
    elif ship_cost is not None:
        feats = np.asarray(ship_cost, dtype=np.float64)
        if feats.ndim != 2 or feats.shape[0] < 2:
            return []
    else:
        raise ValueError("Provide public facility_coords or ship_cost to derive facility pairs")

    if not np.all(np.isfinite(feats)):
        raise ValueError("Public facility geometry features must be finite")

    n_fac = int(feats.shape[0])
    diff = feats[:, None, :] - feats[None, :, :]
    dist_mat = np.linalg.norm(diff, axis=-1)

    rounded_keys = [tuple(np.round(feats[i], 12).tolist()) for i in range(n_fac)]
    candidates: List[Tuple[float, Tuple[float, ...], Tuple[float, ...], int, int]] = []
    for i in range(n_fac):
        for j in range(i + 1, n_fac):
            d_ij = float(dist_mat[i, j])
            if max_pair_dist is not None and d_ij > float(max_pair_dist):
                continue
            k_a, k_b = (
                (rounded_keys[i], rounded_keys[j])
                if rounded_keys[i] <= rounded_keys[j]
                else (rounded_keys[j], rounded_keys[i])
            )
            candidates.append((round(d_ij, 12), k_a, k_b, i, j))

    candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4]))

    matched = [False] * n_fac
    pairs: List[Tuple[int, int]] = []
    for _, _, _, i, j in candidates:
        if not matched[i] and not matched[j]:
            matched[i] = True
            matched[j] = True
            pairs.append((int(min(i, j)), int(max(i, j))))

    pairs.sort()
    return pairs


def compute_binary_aggregate_score_components(
    y_bin: np.ndarray,
    q_prob_bin: np.ndarray,
    *,
    pairs: Sequence[Tuple[int, int]] = (),
    include_total: bool = False,
) -> Dict[str, Any]:
    """Compute raw individual, pair-sum, and total-cardinality binary nonconformity residuals."""
    yb = np.asarray(y_bin, dtype=np.float64).ravel()
    qp = np.asarray(q_prob_bin, dtype=np.float64).ravel()
    if yb.shape != qp.shape or yb.size == 0:
        raise ValueError(f"Expected matching non-empty 1D arrays, got {yb.shape} vs {qp.shape}")

    ind_res = np.abs(yb - qp)
    ind_idx = int(np.argmax(ind_res))
    raw_s_ind = float(ind_res[ind_idx])

    raw_s_pair = 0.0
    ctrl_pair: Optional[Tuple[int, int]] = None
    pair_list = [(int(p[0]), int(p[1])) for p in pairs]
    for i, j in pair_list:
        if not (0 <= i < yb.size and 0 <= j < yb.size and i != j):
            raise ValueError(f"Invalid facility pair {(i, j)} for n_bin={yb.size}")
        mu_p = float(qp[i] + qp[j])
        res_p = abs(float(yb[i] + yb[j]) - mu_p)
        if res_p > raw_s_pair or ctrl_pair is None:
            raw_s_pair = res_p
            ctrl_pair = (i, j)

    mu_total = float(np.sum(qp))
    raw_s_total = abs(float(np.sum(yb)) - mu_total) if include_total else 0.0

    return {
        "raw_s_ind": raw_s_ind,
        "raw_s_pair": raw_s_pair,
        "raw_s_total": raw_s_total,
        "controlling_ind_index": ind_idx,
        "controlling_pair": ctrl_pair,
        "mu_total": mu_total,
    }


def compute_binary_aggregate_score(
    y_bin: np.ndarray,
    q_prob_bin: np.ndarray,
    *,
    pairs: Sequence[Tuple[int, int]] = (),
    include_total: bool = False,
    s_ind: float = 1.0,
    s_pair: float = 1.0,
    s_total: float = 1.0,
    scale_floor: float = 1e-6,
) -> float:
    """Evaluate single-witness jointly-calibrated binary/aggregate score S_Y or S_YA (GPT-6 Pro §4.3).

    S_YA(C, y) = max{ S_ind(C, y) / s_ind, S_pair(C, y) / s_pair, S_total(C, y) / s_total }
    computed on the SAME binary witness y before taking min over K_r(C) and calibrating a single q_hat.
    """
    if scale_floor <= 0.0:
        raise ValueError(f"scale_floor must be > 0, got {scale_floor}")
    if s_ind <= 0.0 or s_pair <= 0.0 or s_total <= 0.0:
        raise ValueError(
            f"Scales must be strictly positive, got s_ind={s_ind}, s_pair={s_pair}, s_total={s_total}"
        )

    comps = compute_binary_aggregate_score_components(
        y_bin, q_prob_bin, pairs=pairs, include_total=include_total
    )
    terms = [comps["raw_s_ind"] / max(float(s_ind), float(scale_floor))]
    if len(pairs) > 0:
        terms.append(comps["raw_s_pair"] / max(float(s_pair), float(scale_floor)))
    if include_total:
        terms.append(comps["raw_s_total"] / max(float(s_total), float(scale_floor)))
    return float(max(terms))
