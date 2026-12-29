"""Budget-matched rare-event estimators for Gaussian simulation tasks.

Every target evaluation is charged, including discarded pilots. Archive fits
and proxy directions use only the supplied offline information. All methods
use the same integration-stage probability and RU summaries.
"""

import numpy as np
from scipy.special import ndtr, ndtri

from .gates_and_estimators import (
    EstimatorOutput,
    _defensive_weights,
    _draw_pilot,
    draw_subspace_mixture,
    pilot_size,
    run_as_dis_estimator,
    summarize_stage2,
)
from .subspace import fit_archive_modes, fit_axis_aligned_subspace


def _finish(task, B, Z, W, *, abstained=False, clip_cv=True, **extra):
    return summarize_stage2(
        task.evaluate(Z), W, task.gamma, B, abstained=abstained,
        clip_cv=clip_cv, extra=extra,
    )


def _fallback(task, B, rng, n1, **extra):
    """Discard the charged pilot even if the proposal cannot be fitted."""
    Z = rng.standard_normal((B - n1, task.d))
    return _finish(task, B, Z, np.ones(len(Z)), abstained=True, **extra)


def crude_mc(task, B, rng) -> EstimatorOutput:
    """Spend the full budget on independent nominal draws."""
    Z = rng.standard_normal((B, task.d))
    return _finish(task, B, Z, np.ones(B))


def omc_structural_trigger_is(task, B, rng, *, defensive_alpha=0.0) -> EstimatorOutput:
    """Condition on an Owen–Maximov–Chertkov halfspace trigger.

    With zero defense the union must cover the event, and RU additionally
    needs all positive losses covered. Then E[W] is the union probability,
    so the W - 1 control is disabled. Use defensive_alpha=0.10 for full
    support when a cover is unavailable.
    """
    if not 0 <= defensive_alpha <= 1:
        raise ValueError("defensive_alpha must be in [0, 1]")
    halfspaces = task.omc_halfspaces()
    if halfspaces is None or defensive_alpha == 1:
        return crude_mc(task, B, rng)
    directions, thresholds = halfspaces
    directions = np.atleast_2d(np.asarray(directions, dtype=float))
    thresholds = np.atleast_1d(np.asarray(thresholds, dtype=float))
    if not thresholds.size:
        return crude_mc(task, B, rng)
    if directions.shape != (len(thresholds), task.d):
        directions = directions.T
    if thresholds.ndim != 1 or directions.shape != (len(thresholds), task.d):
        raise ValueError("Each trigger needs one direction and one threshold")
    norms = np.linalg.norm(directions, axis=1)
    if np.any(norms == 0):
        raise ValueError("Trigger directions must be nonzero")
    directions = directions / norms[:, None]
    thresholds = thresholds / norms
    probs = ndtr(-thresholds)
    S = probs.sum()
    if S == 0:
        return crude_mc(task, B, rng)

    Z = rng.standard_normal((B, task.d))
    tilted = rng.random(B) >= defensive_alpha
    labels = rng.choice(len(probs), tilted.sum(), p=probs / S)
    u = directions[labels]
    # Use the survival probability to avoid rounding Phi(b) to one.
    survival = probs[labels] * (1.0 - rng.random(len(labels)))
    projected = -ndtri(np.clip(survival, np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0)))
    Z[tilted] += (projected - (Z[tilted] * u).sum(axis=1))[:, None] * u
    counts = (Z @ directions.T > thresholds).sum(axis=1)
    W = S / (defensive_alpha * S + (1 - defensive_alpha) * counts)
    if defensive_alpha:
        W = np.minimum(W, 1.0 / defensive_alpha)
    return _finish(
        task, B, Z, W, clip_cv=True if defensive_alpha else None,
        trigger_mass=S, defensive_alpha=defensive_alpha,
    )


def _nominal_elite(task, n1, count, rng, *, require_hit=False):
    Z = rng.standard_normal((n1, task.d))
    losses = np.asarray(task.evaluate(Z), dtype=float)
    if np.ptp(losses) == 0 or (require_hit and not np.any(losses > task.gamma)):
        return None
    return Z[np.argsort(-losses, kind="stable")[:count]]


def _diagonal_ce(task, B, rng, n1, elite, U, alpha, *, clip_variance=False):
    """Fit the elite diagonal Gaussian and integrate on independent draws."""
    if elite is None or U.shape[1] == 0:
        return _fallback(task, B, rng, n1)
    Y = elite @ U
    mu = Y.mean(axis=0)
    if clip_variance:
        scale = np.sqrt(np.clip(Y.var(axis=0), 1.0, 1.5))
    else:
        scale = np.clip(Y.std(axis=0), 1.0, 1.5)
    Z, W = draw_subspace_mixture(U, mu[None], np.ones(1), B - n1, rng, scale, alpha)
    return _finish(task, B, Z, W, mu_ce=mu, scale=scale, k=U.shape[1])


def cold_full_ce_is(task, B, rng, *, alpha=0.10) -> EstimatorOutput:
    """Full-dimensional CE with a regularized diagonal covariance."""
    n1 = B // 4
    elite = _nominal_elite(task, n1, max(8, n1 // 4), rng)
    return _diagonal_ce(task, B, rng, n1, elite, np.eye(task.d), alpha, clip_variance=True)


def cold_projected_ce_is(task, B, rng, *, alpha=0.10) -> EstimatorOutput:
    """Fit CE on the leading uncentered second-moment directions of the pilot."""
    n1 = B // 3
    elite = _nominal_elite(task, n1, (n1 + 4) // 5, rng, require_hit=True)
    if elite is None:
        return _fallback(task, B, rng, n1)
    U = np.linalg.svd(elite, full_matrices=False)[2][:min(4, task.d)].T
    return _diagonal_ce(task, B, rng, n1, elite, U, alpha)


def zerosim_proxy_best_is(task, B, rng, k=4, *, alpha=0.10) -> EstimatorOutput:
    """Use a supplied simulation-free subspace and a charged nominal CE pilot."""
    U = task.zerosim_proxy_subspace(min(k, task.d))
    if U is None:
        return crude_mc(task, B, rng)
    n1 = B // 4
    elite = _nominal_elite(task, n1, max(8, n1 // 4), rng)
    return _diagonal_ce(task, B, rng, n1, elite, np.asarray(U), alpha)


def _ssis_draw(n, rng, coeff, alpha):
    """Mix the nominal law with T_j(x) = x + coeff_j x |x|."""
    Z = rng.standard_normal((n, len(coeff)))
    if alpha == 1:
        return Z, np.ones(n)
    tilted = rng.random(n) >= alpha
    Z[tilted] *= 1.0 + coeff * np.abs(Z[tilted])
    # Invert T on *every* row, including nominal rows. At x = T^{-1}(z),
    # T'_j(x_j) = 1 + 2 coeff_j |x_j| = sqrt(1 + 4 coeff_j |z_j|).
    derivative = np.sqrt(1.0 + 4.0 * coeff * np.abs(Z))
    X = 2.0 * Z / (1.0 + derivative)
    log_ratio = (0.5 * (Z - X) * (Z + X) - np.log(derivative)).sum(axis=1)
    return Z, _defensive_weights(log_ratio, alpha)


def deo_murthy_ssis(task, B, rng, *, alpha=0.10) -> EstimatorOutput:
    """Componentwise linear-plus-tail variant of self-structuring IS.

    The upper quintile supplies a loss scale and directional RMS scores.
    Allocate the relative threshold gap along the positive RMS excesses,
    with at most a doubling at the pilot RMS. If the pilot already reaches
    the threshold, use its observed RMS excess as the expansion strength.
    """
    if not 0 < alpha <= 1:
        raise ValueError("SSIS requires 0 < alpha <= 1")
    n1 = B // 4
    Z1 = rng.standard_normal((n1, task.d))
    losses = np.asarray(task.evaluate(Z1), dtype=float)
    if len(np.unique(losses[losses != 0])) < 2:
        return _fallback(task, B, rng, n1)
    top = np.argsort(-losses, kind="stable")[:(n1 + 4) // 5]
    theta = np.sqrt(np.mean(losses[top] ** 2))
    rms = np.sqrt(np.mean(Z1[top] ** 2, axis=0))
    score = np.maximum(rms - 1.0, 0.0)
    if not np.any(score):
        score = rms
    gap = task.gamma / max(theta, 1e-12) - 1.0
    strength = min(1.0, gap if gap > 0 else score.max())
    expansion = 1.0 + strength * score / max(np.linalg.norm(score), 1e-12)
    coeff = (expansion - 1.0) / np.maximum(1.0, rms)
    Z, W = _ssis_draw(B - n1, rng, coeff, alpha)
    return _finish(task, B, Z, W, theta=theta, expansion=expansion, coeff=coeff)


def _gated_gaussian(
    task, B, rng, U, mu, scale, *, pilot="broad", n0=None, h_min=3,
    alpha=0.10, radius_mult=1.20, pilot_width=0.35, clip_cv=True, extra=None,
):
    """Test a frozen single Gaussian using independent projected probes."""
    n0 = pilot_size(B, n0)
    if not 0 <= alpha <= 1 or h_min < 0:
        raise ValueError("Invalid mixture or pilot settings")
    Z1 = _draw_pilot(U, mu, n0, rng, pilot, scale, radius_mult, pilot_width)
    H = int(np.count_nonzero(np.asarray(task.evaluate(Z1)) > task.gamma)) if n0 else 0
    extra = dict(extra or {}, pilot=pilot, H=H)
    if U.shape[1] == 0 or H < h_min:
        return _fallback(task, B, rng, n0, **extra)
    Z, W = draw_subspace_mixture(U, mu[None], np.ones(1), B - n0, rng, scale, alpha)
    return _finish(task, B, Z, W, clip_cv=clip_cv, **extra)


def archive_projected_ce_is(
    task, B, rng, U_hat, Z_tail, *, archive_weights=None, **gate,
) -> EstimatorOutput:
    """Fit a single projected Gaussian by weighted MLE with covariance floor I.

    Probe the fitted Gaussian by default. A focused pilot can be requested
    for comparison. The pilot determines only whether to use the proposal.
    """
    Y = np.asarray(Z_tail) @ U_hat
    if len(Y) == 0 or Y.shape[1] == 0:
        U_hat = np.empty((task.d, 0))
        mu, covariance = np.empty(0), np.empty((0, 0))
    else:
        w = np.ones(len(Y)) if archive_weights is None else np.asarray(archive_weights)
        if w.shape != (len(Y),) or np.any(w < 0) or not np.isfinite(w.sum()) or w.sum() <= 0:
            raise ValueError("Archive weights must be nonnegative with finite positive mass")
        w = w / w.sum()
        mu = w @ Y
        centered = Y - mu
        covariance = (centered.T * w) @ centered
    eigvals, V = np.linalg.eigh(covariance)
    eigvals = np.maximum(eigvals, 1.0)
    # Diagonalize only for simulation. This leaves the fitted subspace fixed.
    return _gated_gaussian(
        task, B, rng, U_hat @ V, mu @ V, np.sqrt(eigvals),
        extra={"mu_ce": mu, "Sigma_ce": (V * eigvals) @ V.T}, **gate,
    )


def naive_warm_is(
    task, B, rng, U_hat, modes, weights, *, alpha=0.10, comp_scale=1.15,
) -> EstimatorOutput:
    """Transfer the original oriented source tilt directly, with optional defense."""
    Z, W = draw_subspace_mixture(U_hat, modes, weights, B, rng, comp_scale, alpha)
    return _finish(task, B, Z, W)


def _tune_axis_rank(Z_tail, k_max):
    """Choose 0..k_max by two-fold predictive Gaussian score versus nominal.

    Hold out exact copies and sign reversals together. Ranking, means and
    variances are fitted anew on each training split without target data.
    """
    n, d = Z_tail.shape
    k_max = min(k_max, d)
    if n < 2 or k_max == 0:
        return 0
    signs = np.sign(Z_tail[np.arange(n), np.abs(Z_tail).argmax(axis=1)])
    _, group = np.unique(signs[:, None] * Z_tail, axis=0, return_inverse=True)
    n_groups = group.max() + 1
    if n_groups < 2:
        return 0
    fold = np.random.default_rng(0).permutation(n_groups)[group.ravel()] % 2
    score = np.zeros(k_max)
    for i in (0, 1):
        train, test = Z_tail[fold == i], Z_tail[fold != i]
        axes = fit_axis_aligned_subspace(train, k_max)
        tr, te = train @ axes, test @ axes
        mu = tr.mean(axis=0)
        # One nominal pseudo-observation stabilizes tiny training folds.
        variance = (len(tr) * tr.var(axis=0) + 1) / (len(tr) + 1)
        score += (te**2 - (te - mu)**2 / variance - np.log(variance)).sum(axis=0)
    return int(np.argmax(np.r_[0.0, np.cumsum(score)]))


def axis_aligned_archive_dis(
    task, B, rng, Z_tail, k=None, *, tuned=False, k_ax=None, k_max=8,
    max_modes=6, **gate,
) -> EstimatorOutput:
    """Apply the AS-DIS fit and gate to the selected coordinate axes."""
    Z_tail = np.asarray(Z_tail)
    if tuned or k is None or k_ax is not None:
        k = _tune_axis_rank(Z_tail, k_max) if k_ax is None else k_ax
    U = fit_axis_aligned_subspace(Z_tail, k)
    modes, weights = fit_archive_modes(Z_tail, U, max_modes=max_modes)
    result = run_as_dis_estimator(task, B, rng, U, modes, weights, **gate)
    result.extra["k_ax"] = U.shape[1]
    return result


def axis_aligned_archive_dis_matched_rank(task, B, rng, Z_tail, k, **kwargs):
    """Use the rank selected for the rotated subspace."""
    return axis_aligned_archive_dis(task, B, rng, Z_tail, k, **kwargs)


def axis_aligned_archive_dis_tuned_rank(task, B, rng, Z_tail, **kwargs):
    """Tune the rank offline or use an explicitly supplied k_ax."""
    return axis_aligned_archive_dis(task, B, rng, Z_tail, tuned=True, **kwargs)


def unimodal_archive_dis(
    task, B, rng, U_hat, Z_tail, *, antipodal=True, comp_scale=1.15,
    pilot="focused", **gate,
) -> EstimatorOutput:
    """Use one fitted archive center with either one sign or a gated sign pair."""
    modes, weights = fit_archive_modes(Z_tail, U_hat, max_modes=1)
    if not len(modes):
        U_hat = np.empty((task.d, 0))
    if antipodal:
        return run_as_dis_estimator(
            task, B, rng, U_hat, modes, weights, pilot=pilot, comp_scale=comp_scale, **gate,
        )
    mu = modes[0] if len(modes) else np.empty(0)
    return _gated_gaussian(task, B, rng, U_hat, mu, comp_scale, pilot=pilot, **gate)


def unimodal_archive_dis_single(task, B, rng, U_hat, Z_tail, **kwargs):
    """Use just the source orientation of a single center."""
    return unimodal_archive_dis(task, B, rng, U_hat, Z_tail, antipodal=False, **kwargs)


def unimodal_archive_dis_antipodal(task, B, rng, U_hat, Z_tail, **kwargs):
    """Probe and reweight both orientations of a single center."""
    return unimodal_archive_dis(task, B, rng, U_hat, Z_tail, antipodal=True, **kwargs)
