"""Budget-matched rare-event estimators for Gaussian simulation tasks.

Every target evaluation is charged, including discarded pilots. Archive fits
and proxy directions use only the supplied offline information. All methods
use the same integration-stage probability and RU summaries.
"""

from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.special import gamma, ndtr, ndtri, roots_legendre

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


@lru_cache(maxsize=512)
def _pair_exceedance(ci, cj, rho):
    """Integrate phi(x) P(U_j > cj | U_i = x) for x > ci >= cj >= 0."""
    if rho == 1:
        return ndtr(-ci)
    if rho == -1:
        return 0.0
    sigma = np.sqrt(1 - rho**2)
    # Resolve the conditional CDF near the lower endpoint even for nearly
    # parallel books. Map the remaining infinite interval by t/(1-t).
    nodes, weights = roots_legendre(64)
    t = (1 + nodes) / 2
    width = 12 * sigma
    x = ci + np.r_[width * t, width + t / (1 - t)]
    w = np.r_[width * weights, weights / (1 - t)**2] / 2
    return w @ (np.exp(-0.5 * x**2) * ndtr((rho * x - cj) / sigma)) / np.sqrt(2 * np.pi)


def _condition_on_pair(Z, ai, aj, ci, cj, rho, prob, rng):
    """Replace only the two independent Gaussian coordinates in the book plane."""
    px = ndtr(-ci)
    if rho == 1:
        x = -ndtri(px * (1 - rng.random(len(Z))))
        return Z + (x - Z @ ai)[:, None] * ai
    sigma = np.sqrt(1 - rho**2)
    basis = np.stack((ai, (aj - rho * ai) / sigma))
    # In this basis U_i = X and U_j = rho X + sigma Y. Draw X > ci and
    # a uniform survival probability for Y. For rho <= 0 the second call
    # already requires Y > (cj - rho ci)/sigma, tightening the envelope.
    py = ndtr((rho * ci - cj) / sigma) if rho <= 0 else 1.0
    xy = np.empty((len(Z), 2))
    used = 0
    while used < len(Z):
        remaining = len(Z) - used
        batch = max(1, int(np.ceil(min(65536, remaining * px * py / prob))))
        u, v = 1 - rng.random((2, batch))
        x = -ndtri(px * u)
        v *= py
        keep = v < ndtr((rho * x - cj) / sigma)
        accepted = np.flatnonzero(keep)[:remaining]
        stop = used + len(accepted)
        xy[used:stop, 0] = x[accepted]
        xy[used:stop, 1] = -ndtri(v[accepted])
        used = stop
    return Z + (xy - Z @ basis.T) @ basis


def omc_kf49_pair_intersection(task, B, rng, *, alpha=0.10, clip_cv=True) -> EstimatorOutput:
    """Condition on two KF49 margin calls, a cover of every positive loss.

    Each pair receives mass proportional to its joint exceedance probability.
    A path with k calls belongs to k(k-1)/2 mixture components.
    """
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    if hasattr(task, "trigger_normals"):
        directions, thresholds = task.trigger_normals, task.trigger_thresholds
    else:
        # Phase 1 exposes the same signed, volatility-adjusted halfspaces.
        directions, thresholds = task.omc_halfspaces()
    V = np.asarray(directions, dtype=float)
    c = np.asarray(thresholds, dtype=float)
    if (V.shape != (4, task.d) or c.shape != (4,) or np.any(c < 0)
            or not np.isfinite(c).all()
            or not np.allclose(np.linalg.norm(V, axis=1), 1, rtol=0, atol=1e-12)):
        raise ValueError("Expected four signed unit book normals and nonnegative thresholds")
    pairs = [(i, j) if c[i] >= c[j] else (j, i) for i, j in combinations(range(4), 2)]
    corr = np.clip(V @ V.T, -1, 1)
    probs = np.array([_pair_exceedance(c[i], c[j], corr[i, j]) for i, j in pairs])
    S = probs.sum()
    if S == 0:
        return crude_mc(task, B, rng)
    Z = rng.standard_normal((B, task.d))
    tilted = np.flatnonzero(rng.random(B) >= alpha)
    labels = rng.choice(len(pairs), len(tilted), p=probs / S)
    for label, (i, j) in enumerate(pairs):
        rows = tilted[labels == label]
        if len(rows):
            Z[rows] = _condition_on_pair(
                Z[rows], V[i], V[j], c[i], c[j], corr[i, j], probs[label], rng,
            )
    calls = (Z @ V.T > c).sum(axis=1)
    overlaps = calls * (calls - 1) // 2
    W = S / (alpha * S + (1 - alpha) * overlaps)
    if alpha:
        W = np.minimum(W, 1 / alpha)
    return _finish(
        task, B, Z, W, clip_cv=clip_cv if alpha else None,
        pair_mass=float(S), pair_probs=probs, defensive_alpha=alpha,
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


def quadratic_ssis_variant(task, B, rng, *, alpha=0.10) -> EstimatorOutput:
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


# Preserve the original Phase 1 entry point and random stream.
deo_murthy_ssis = quadratic_ssis_variant


def _ssis_power_transform(X, coeff, eta=0.5):
    """Sign-preserving componentwise expansion with nonnegative coefficients."""
    return X * (1 + coeff * np.abs(X)**eta)


def _ssis_power_inverse(Z, coeff, eta=0.5):
    """Return the preimage and log absolute determinant of the inverse map."""
    target = np.abs(Z)
    x = target.copy()
    # On the positive half-line T is convex and T' >= 1. Starting at |z|
    # gives a monotone Newton iteration from above, including for c_j = 0.
    for _ in range(50):
        power = coeff * x**eta
        delta = (x * (1 + power) - target) / (1 + (1 + eta) * power)
        x -= delta
        if np.all(np.abs(delta) <= 4 * np.finfo(float).eps * (1 + x)):
            break
    else:
        raise ArithmeticError("SSIS power inverse did not converge")
    log_det = -np.log1p((1 + eta) * coeff * x**eta).sum(axis=-1)
    return np.copysign(x, Z), log_det


def _fit_ssis_power(Z0, L0, eta):
    """Match marginal second moments to the pilot's loss-weighted upper decile."""
    if len(L0) == 0 or np.ptp(L0) == 0:
        return None
    tail = (L0 > 0) & (L0 >= np.quantile(L0, 0.90))
    if not tail.any():
        return None
    rms = np.sqrt(np.average(Z0[tail]**2, weights=L0[tail], axis=0))
    stretch = np.maximum(rms - 1, 0)
    if not stretch.any():
        return None
    # Limit total RMS expansion to one nominal standard deviation so a
    # single pilot extreme cannot stretch every coordinate independently.
    stretch /= max(1.0, np.linalg.norm(stretch))
    excess = stretch * (2 + stretch)
    # E[T_j(X)^2] = 1 + 2 c_j E|X|^(2+eta) + c_j^2 E|X|^(2+2 eta).
    powers = np.array([2 + eta, 2 + 2 * eta])
    a, b = 2**(powers / 2) * gamma((1 + powers) / 2) / np.sqrt(np.pi)
    return excess / (a + np.sqrt(a * a + b * excess))


def deo_murthy_ssis_published(task, B, rng, *, n0=None, alpha=0.10, clip_cv=True) -> EstimatorOutput:
    """Pilot-calibrated power-map variant of Deo and Murthy's self-structuring IS.

    The protocol uses x_j (1 + c_j |x_j|^eta) with fitted coefficients in
    place of the common extrapolation parameter of Algorithm 1 in
    arXiv:2102.07060 and arXiv:2106.10236. A disjoint nominal pilot fixes
    the map before any integration row is drawn.
    """
    n0 = pilot_size(B, n0)
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    eta = 0.5
    Z0 = rng.standard_normal((n0, task.d))
    L0 = np.asarray(task.evaluate(Z0), dtype=float) if n0 else np.empty(0)
    coeff = _fit_ssis_power(Z0, L0, eta)
    if coeff is None:
        return _fallback(task, B, rng, n0, clip_cv=clip_cv)

    Z = rng.standard_normal((B - n0, task.d))
    tilted = rng.random(len(Z)) >= alpha
    Z[tilted] = _ssis_power_transform(Z[tilted], coeff, eta)
    # Every row, including a nominal one, has the same marginal density
    # alpha phi(z) + (1-alpha) phi(T^{-1}z) |det D T^{-1}(z)|.
    X, log_det = _ssis_power_inverse(Z, coeff, eta)
    log_ratio = 0.5 * ((Z - X) * (Z + X)).sum(axis=1) + log_det
    W = _defensive_weights(log_ratio, alpha)
    return _finish(task, B, Z, W, clip_cv=clip_cv, coeff=coeff, eta=eta, alpha=alpha)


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
