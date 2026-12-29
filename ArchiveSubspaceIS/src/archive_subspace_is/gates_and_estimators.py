"""Independent transfer probes and defensive importance sampling for Gaussian inputs.

An archive stores J oriented centers and their pair masses. Expanded proposals
list all positive arms first, followed by all negative arms in the same order.
Only fresh integration draws contribute to probability and risk estimates.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import erf, expit, logsumexp


V22_PILOT_RADIUS_MULT = 1.45
V22_PILOT_RADIUS_CAP = 4.0


@dataclass(frozen=True)
class EstimatorOutput:
    p_raw: float
    p_cv: float
    cvar_99: float
    cvar_upper: float
    ess: float
    abstained: bool
    n_calls_used: int
    extra: dict


def _basis(U):
    U = np.asarray(U, dtype=float)
    if U.ndim != 2 or not np.allclose(U.T @ U, np.eye(U.shape[1]), atol=1e-9, rtol=1e-9):
        raise ValueError("U must have orthonormal columns")
    return U


def _centers(modes, weights, k):
    modes = np.asarray(modes, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if (weights.ndim != 1 or modes.shape != (weights.size, k)
            or not np.isfinite(modes).all() or np.any(weights < 0)
            or not np.isclose(weights.sum(), 1.0, rtol=1e-9, atol=1e-12)):
        raise ValueError("Expected finite M by k centers with nonnegative unit-sum weights")
    return modes, weights / weights.sum()


def _scale(comp_scale, k):
    scale = np.broadcast_to(np.asarray(comp_scale, dtype=float), (k,))
    if np.any(scale < 1) or not np.isfinite(scale).all():
        raise ValueError("Integration standard deviations must be finite and at least one")
    return scale


def _log_tilt_ratio(Y, modes, weights, scale):
    """Log dR/dP of the entire tilted mixture, omitting zero-mass arms."""
    use = weights > 0
    centers = modes[use] / scale
    scaled = Y / scale
    # Expand distances to avoid a samples by modes by rank temporary.
    offsets = np.log(weights[use]) - 0.5 * np.sum(centers**2, axis=1)
    common = 0.5 * np.sum(Y**2 - scaled**2, axis=1) - np.log(scale).sum()
    return common + logsumexp(scaled @ centers.T + offsets, axis=1)


def _defensive_weights(log_ratio, alpha):
    if alpha == 1:
        return np.ones_like(log_ratio)
    if alpha == 0:
        log_q = log_ratio
    else:
        log_q = np.logaddexp(np.log(alpha), np.log1p(-alpha) + log_ratio)
    bounds = np.finfo(float)
    W = np.exp(np.clip(-log_q, np.log(bounds.smallest_subnormal), np.log(bounds.max)))
    return np.minimum(W, 1 / alpha) if alpha else W


def draw_subspace_mixture(U, modes, weights, n, rng, comp_scale=1.15, alpha=0.10):
    """Return draws and full-mixture P/Q weights, including for nominal rows.

    A vector of standard deviations permits diagonal CE proposals. Setting
    alpha to zero enables the unprotected warm-transfer diagnostic.
    """
    U = _basis(U)
    d, k = U.shape
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    if not k or alpha == 1:
        return rng.standard_normal((n, d)), np.ones(n)
    modes, weights = _centers(modes, weights, k)
    scale = _scale(comp_scale, k)
    Z = rng.standard_normal((n, d))
    tilted = rng.random(n) >= alpha
    labels = rng.choice(len(weights), size=tilted.sum(), p=weights)
    Y = Z @ U
    base = Y[tilted]
    Y[tilted] = modes[labels] + scale * base
    Z[tilted] += (Y[tilted] - base) @ U.T
    return Z, _defensive_weights(_log_tilt_ratio(Y, modes, weights, scale), alpha)


def pilot_size(B, n0=None):
    """Charge the protocol pilot inside B and reserve both integration folds."""
    if n0 is None:
        n0 = 16 if B <= 128 else 24
    if not 0 <= n0 <= B - 2:
        raise ValueError("The pilot must leave at least two independent integration draws")
    return n0


def default_h_min(B: int) -> int:
    """Return the Phase 2 activation threshold for the total budget."""
    return 3 if B <= 128 else 4


def _probe_arms(weights, n0, rng):
    """Balance signs within pairs. Give incomplete rounds to larger pairs."""
    J = len(weights)
    order = np.argsort(-weights, kind="stable")
    arms = np.column_stack((order, order + J)).ravel()
    assigned = np.resize(arms, n0)
    if n0 % 2:
        assigned[-1] += J * rng.integers(2)
    return assigned


def _checked_radii(radii, count):
    radii = np.asarray(radii, dtype=float)
    if radii.shape != (count,) or not np.isfinite(radii).all() or np.any(radii < 0):
        raise ValueError("Expected one finite nonnegative pilot radius per center")
    return radii


def _focused_centers(centers, radius_mult, pilot_radii=None):
    """Apply the focused pilot geometry without changing integration centers."""
    if pilot_radii is None:
        scaled = radius_mult * centers
        scaled /= np.maximum(1.0, np.linalg.norm(scaled, axis=-1, keepdims=True)
                             / V22_PILOT_RADIUS_CAP)
        return scaled
    rows = np.atleast_2d(np.asarray(centers, dtype=float))
    radii = _checked_radii(pilot_radii, len(rows))
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    unit = np.divide(rows, norms, out=np.zeros_like(rows), where=norms > 0)
    return (unit * np.minimum(radii[:, None], V22_PILOT_RADIUS_CAP)).reshape(np.shape(centers))


def _draw_pilot(U, centers, n0, rng, pilot, comp_scale, radius_mult, pilot_width,
                *, pilot_radii: np.ndarray | None = None):
    """Draw one independent probe per center, broadcasting a single CE center."""
    if pilot not in ("broad", "focused") or pilot_width <= 0 or radius_mult <= 0:
        raise ValueError("Invalid pilot geometry")
    Z = rng.standard_normal((n0, U.shape[0]))
    if not U.shape[1]:
        return Z
    width = _scale(comp_scale, U.shape[1])
    if pilot == "focused":
        centers = _focused_centers(centers, radius_mult, pilot_radii)
        width = pilot_width
    # Each row keeps its own independent nominal orthogonal complement.
    return Z + (centers + (width - 1.0) * (Z @ U)) @ U.T


_G_C_RULES = ("G_C_global_local_model_averaging", "G_C_sqrt", "G_C_adapt")


def pilot_arm_weights(hp, hm, np_, nm, weights, sign_rule):
    """Return proposal weights in (+1,...,+J,-1,...,-J) order.

    The binomial evidence uses actual exposures, including failed probes.
    Unprobed pairs split their mass equally between signs. Only G_C_sqrt
    changes the total mass of an unprobed pair.
    """
    hp, hm, np_, nm, b = (np.asarray(x, dtype=float) for x in (hp, hm, np_, nm, weights))
    if (b.ndim != 1 or any(x.shape != b.shape for x in (hp, hm, np_, nm))
            or np.any(b < 0) or not np.isclose(b.sum(), 1)
            or np.any(hp < 0) or np.any(hm < 0) or np.any(hp > np_) or np.any(hm > nm)):
        raise ValueError("Invalid pair weights or pilot counts")
    probed = (np_ + nm) > 0
    if sign_rule == "G_A_hierarchical":
        H = hp.sum() + hm.sum()
        if not H:
            return np.r_[b, b] / 2

        def group(h):
            hits = h.sum()
            mass = b[probed].sum() * hits / H
            return np.where(probed, mass * (h + 0.5) / (hits + 0.5 * probed.sum()), b / 2)

        return np.r_[group(hp), group(hm)]

    def ll(h, n, p):
        return h * np.log(p) + (n - h) * np.log1p(-p)

    ll_p = ll(hp, np_, 0.60) + ll(hm, nm, 0.05)
    ll_m = ll(hp, np_, 0.05) + ll(hm, nm, 0.60)
    logodds = ll_p - ll_m
    if sign_rule == "G_B_pairwise":
        evidence = np.where(np_ == nm, hp - hm, logodds)
        u = 0.5 + 0.45 * np.sign(evidence)
    elif sign_rule in _G_C_RULES:
        total = logodds.sum()
        lp_global = np.logaddexp(0, total) - np.log(2)
        lp_local = (np.logaddexp(0, logodds) - np.log(2)).sum()
        w_global = expit(lp_global - lp_local)
        u = 0.01 + 0.98 * (w_global * expit(total) + (1 - w_global) * expit(logodds))
        if sign_rule == "G_C_sqrt":
            roots = np.sqrt(b)
            b = roots / max(roots.sum(), 1e-12)
        elif sign_rule == "G_C_adapt" and probed.any():
            rates = (hp + hm + 0.5) / (np_ + nm + 1.0)
            a = np.where(probed, b[probed].sum() * rates / max(rates[probed].sum(), 1e-12), b)
            b = 0.5 * b + 0.5 * a
    else:
        raise ValueError(f"Unknown sign rule {sign_rule!r}")
    u = np.where(probed, u, 0.5)
    return np.r_[b * u, b * (1 - u)]


def _effective_alpha(H, alpha, alpha_rule, abstained):
    if alpha_rule not in ("fixed", "adaptive_h"):
        raise ValueError(f"Unknown alpha rule {alpha_rule!r}")
    if abstained:
        return 1.0
    if alpha_rule == "adaptive_h":
        return 0.25 if H <= 5 else 0.10
    return alpha


def _pilot_proposal(arms, hit, b, sign_rule, h_min, alpha, alpha_rule):
    """Freeze the same proposal for observed and conditional null pilot histories."""
    J = len(b)
    counts = np.bincount(arms, minlength=2 * J)
    hits = np.bincount(arms[hit] if J else arms, minlength=2 * J)
    np_, nm = counts[:J], counts[J:]
    hp, hm = hits[:J], hits[J:]
    H = int(hits.sum())
    abstained = not J or H < h_min
    pi = np.empty(0) if abstained else pilot_arm_weights(hp, hm, np_, nm, b, sign_rule)
    alpha_eff = _effective_alpha(H, alpha, alpha_rule, abstained)
    return abstained, dict(np_=np_, nm=nm, hp=hp, hm=hm, H=H,
                           proposal_weights=pi, alpha_eff=alpha_eff)


def run_as_dis_estimator(
    task, B, rng, U_hat, modes, weights, *, pilot="focused",
    sign_rule="G_C_global_local_model_averaging", n0=None, h_min=3, alpha=0.10,
    alpha_rule="fixed", comp_scale=1.15, radius_mult=1.20, pilot_width=0.35, clip_cv=True,
    pilot_radii: np.ndarray | None = None,
):
    """Probe both signs, freeze the proposal, and integrate on fresh rows.

    Modes are J base centers in projected coordinates. The two no-pilot
    sign rules use the entire budget for integration. Rank zero spends the
    scheduled pilot on nominal draws and abstains unconditionally. Pass
    h_min=None for the Phase 2 schedule. With adaptive_h the defensive
    mass depends only on the number of pilot hits (zero without a pilot).
    Optional focused radii replace the multiplier for both signs of each
    base center, subject to the same cap. A zero center stays at zero.
    """
    U = _basis(U_hat)
    d, k = U.shape
    if d != task.d:
        raise ValueError("Subspace and task dimensions do not agree")
    if h_min is None:
        h_min = default_h_min(B)
    if not 0 <= alpha <= 1 or h_min < 0:
        raise ValueError("Invalid mixture or pilot settings")
    if alpha_rule not in ("fixed", "adaptive_h"):
        raise ValueError(f"Unknown alpha rule {alpha_rule!r}")
    static = sign_rule in ("rot_static_dis_nopilot", "as_dis_sym0_nopilot")
    if not static and sign_rule not in ("G_A_hierarchical", "G_B_pairwise", *_G_C_RULES):
        raise ValueError(f"Unknown sign rule {sign_rule!r}")
    n0 = pilot_size(B, 0 if static else n0)
    if k:
        modes, b = _centers(modes, weights, k)
    else:
        modes, b = np.empty((0, 0)), np.empty(0)
    centers = np.vstack((modes, -modes))
    if static:
        abstained = not k
        if sign_rule == "rot_static_dis_nopilot":
            centers, pi = modes, b
        else:
            pi = np.r_[b, b] / 2
        info = dict(proposal_weights=pi, alpha_eff=_effective_alpha(0, alpha, alpha_rule, abstained))
    else:
        arms = _probe_arms(b, n0, rng) if k else np.empty(0, dtype=int)
        radii = None
        if pilot == "focused" and pilot_radii is not None:
            base_radii = _checked_radii(pilot_radii, len(b))
            radii = base_radii[arms % len(b)] if k else base_radii
        Z0 = _draw_pilot(U, centers[arms], n0, rng, pilot, comp_scale, radius_mult, pilot_width,
                         pilot_radii=radii)
        hit = np.asarray(task.evaluate(Z0)) > task.gamma if n0 else np.empty(0, bool)
        abstained, info = _pilot_proposal(arms, hit, b, sign_rule, h_min, alpha, alpha_rule)
        info["pilot_hits"] = hit

    info.update(pilot=None if static else pilot, sign_rule=sign_rule, alpha_rule=alpha_rule)
    Z, W = draw_subspace_mixture(
        U, centers, info["proposal_weights"], B - n0, rng, comp_scale, info["alpha_eff"]
    )
    return summarize_stage2(task.evaluate(Z), W, task.gamma, B, abstained=abstained,
                            extra=info, clip_cv=clip_cv)


def rot_static_dis_nopilot(task, B, rng, U_hat, modes, weights, **kwargs):
    """Transfer the original orientation without spending a pilot."""
    return run_as_dis_estimator(task, B, rng, U_hat, modes, weights,
                                sign_rule="rot_static_dis_nopilot", **kwargs)


def as_dis_sym0_nopilot(task, B, rng, U_hat, modes, weights, **kwargs):
    """Use equal sign probabilities for each archive pair without probing."""
    return run_as_dis_estimator(task, B, rng, U_hat, modes, weights,
                                sign_rule="as_dis_sym0_nopilot", **kwargs)


def _observations(values, W, minimum=1):
    values, W = np.asarray(values, dtype=float), np.asarray(W, dtype=float)
    if (values.ndim != 1 or values.shape != W.shape or W.size < minimum
            or not np.isfinite(values).all() or not np.isfinite(W).all() or np.any(W < 0)):
        raise ValueError("Expected matching finite observations and nonnegative weights")
    return values, W


def crossfit_prob_cv(hit, W, *, clip=True, ridge=1e-6):
    """Estimate probability from event indicators and full-support P/Q weights.

    Every observation receives the coefficient trained on the opposite
    fold. This also uses all rows when the fold sizes differ by one.
    """
    hit, W = _observations(hit, W, 2)
    c = W - 1
    y = W * hit
    split = len(y) // 2

    def slope(x, response):
        xc = x - x.mean()
        beta = (xc @ (response - response.mean())) / (xc @ xc + ridge)
        return np.clip(beta, 0.0, 0.01) if clip else beta

    beta1 = slope(c[:split], y[:split])
    beta2 = slope(c[split:], y[split:])
    correction = beta1 * c[split:].sum() + beta2 * c[:split].sum()
    return float(y.mean() - correction / len(y))


def _ru_eta(L, W, tail_prob, *, return_allocation=False):
    """Find the RU crossing and optionally its allocation to positive losses."""
    if not 0 < tail_prob <= 1:
        raise ValueError("tail_prob must be in (0, 1]")
    order = np.argsort(-L)
    m = len(L) * tail_prob
    cumulative = np.cumsum(W[order])
    idx = np.searchsorted(cumulative, m)
    eta = max(0.0, L[order[idx]]) if idx < len(L) else 0.0
    if not return_allocation:
        return eta
    # Only the crossing row can be partially allocated. A deficit assigned
    # to zero loss contributes no observed tail mass.
    top = order[:idx + 1]
    allocation = W[top]
    if idx < len(L):
        previous = cumulative[idx - 1] if idx else 0.0
        allocation[-1] = min(allocation[-1], max(0.0, m - previous))
    return eta, allocation[L[top] > 0] / m


def _ru_objective(L, W, eta, tail_prob):
    return float(eta + (W @ np.maximum(L - eta, 0)) / (len(L) * tail_prob))


def weighted_ru_cvar(losses, W, tail_prob=0.01, *, return_eta=False):
    """Minimize eta + mean(W * (loss - eta)_+) / tail_prob over eta >= 0.

    Return the minimum, or (minimum, eta) if requested. Dividing by the
    sample size keeps the objective unbiased at each fixed threshold.
    """
    L, W = _observations(losses, W)
    eta = _ru_eta(L, W, tail_prob)
    value = _ru_objective(L, W, eta, tail_prob)
    return (value, float(eta)) if return_eta else value


def cvar_upper_bracket(losses, W, tail_prob=0.01):
    """Evaluate both trained thresholds out of fold for an upper bound in expectation."""
    L, W = _observations(losses, W, 2)
    m = len(L) // 2
    eta1 = _ru_eta(L[:m], W[:m], tail_prob)
    eta2 = _ru_eta(L[m:], W[m:], tail_prob)
    first = _ru_objective(L[:m], W[:m], eta2, tail_prob)
    second = _ru_objective(L[m:], W[m:], eta1, tail_prob)
    return (m * first + (len(L) - m) * second) / len(L)


def check_replay_ru_inequality(cvar_fitted, cvar_upper, rtol=1e-10):
    """Check the pooled RU minimum against the held-out objective on one replay."""
    if not np.isfinite([cvar_fitted, cvar_upper, rtol]).all() or rtol < 0:
        return False
    slack = rtol * max(1.0, abs(cvar_fitted), abs(cvar_upper))
    return bool(cvar_fitted <= cvar_upper + slack)


def eight_block_ru_reference(losses, n_blocks=8):
    """Compute independent block RU brackets and the naive full-bank reference.

    Block variances are sample variances across disjoint blocks. Divide by
    n_blocks once to get variances of the corresponding reference means.
    The full-bank sensitivity SE uses the hinge at the fitted minimizer.
    """
    losses = np.asarray(losses, dtype=float)
    if (losses.ndim != 1 or not isinstance(n_blocks, (int, np.integer))
            or n_blocks < 2 or len(losses) < 2 * n_blocks or len(losses) % n_blocks):
        raise ValueError("Expected at least two equal blocks of at least two observations")
    blocks = losses.reshape(n_blocks, -1)
    weights = np.ones(blocks.shape[1])
    lower = np.array([weighted_ru_cvar(block, weights) for block in blocks])
    upper = np.array([cvar_upper_bracket(block, weights) for block in blocks])
    full_cvar, eta = weighted_ru_cvar(losses, np.ones(len(losses)), return_eta=True)
    full_se = np.maximum(losses - eta, 0).std(ddof=1) / (0.01 * np.sqrt(len(losses)))
    return dict(block_lower_mean=float(lower.mean()), block_lower_var=float(lower.var(ddof=1)),
                block_upper_mean=float(upper.mean()), block_upper_var=float(upper.var(ddof=1)),
                full_cvar=full_cvar, full_se=float(full_se), n_blocks=int(n_blocks))


def gaussian_tv_overlap_bound(V_target, U_hat, centers_old, centers_new, pilot_width=0.35):
    """Bound the activation probability change for a fixed sequence of probes.

    Each row specifies one signed probe center in archive coordinates.
    Whiten projected mean shifts with a Cholesky factor of their common
    covariance. Their joint norm D gives TV = 2 Phi(D / 2) - 1.
    """
    V, U = _basis(V_target), _basis(U_hat)
    old, new = np.asarray(centers_old, dtype=float), np.asarray(centers_new, dtype=float)
    if (V.shape[0] != U.shape[0] or old.ndim != 2 or old.shape != new.shape
            or old.shape[1] != U.shape[1] or not np.isfinite(old).all()
            or not np.isfinite(new).all() or not np.isfinite(pilot_width) or pilot_width <= 0):
        raise ValueError("Expected compatible bases, paired probe rows and a positive width")
    R = V.T @ U
    S = np.eye(V.shape[1]) - (1 - pilot_width**2) * (R @ R.T)
    whitened = np.linalg.solve(np.linalg.cholesky(S), R @ (new - old).T)
    return float(erf(np.linalg.norm(whitened) / np.sqrt(8.0)))


def _effective_sample_size(weights):
    wmax = weights.max(initial=0.0)
    if not wmax:
        return 0.0
    scaled = weights / wmax
    return float(scaled.sum() ** 2 / (scaled @ scaled))


def summarize_stage2(losses, W, gamma, n_calls_used, *, abstained=False,
                     extra=None, clip_cv=True):
    """Shared integration statistics. Set clip_cv=None to disable the CV
    when P lacks absolute continuity with respect to the proposal.
    The unnormalized weighted zero mass covers only the proposal support.
    """
    L, W = _observations(losses, W, 2)
    if n_calls_used < len(L):
        raise ValueError("Reported budget is smaller than the integration sample")
    hit = L > gamma
    raw = float(np.mean(W * hit))
    cv = raw if clip_cv is None else crossfit_prob_cv(hit, W, clip=clip_cv)
    eta, allocation = _ru_eta(L, W, 0.01, return_allocation=True)
    lower = _ru_objective(L, W, eta, 0.01)
    upper = cvar_upper_bracket(L, W)
    ess = _effective_sample_size(W)
    positive_weights = W[L > 0]
    tail_fill_frac = float(positive_weights.sum() / (len(L) * 0.01))
    details = dict(extra or {})
    zero = L == 0
    proposal_zero = float(np.mean(zero))
    details.update(n0=n_calls_used - len(L), n2=len(L), frac_zero=proposal_zero,
                   proposal_frac_zero=proposal_zero, target_frac_zero_is=float(np.mean(W * zero)),
                   mean_weight=float(W.mean()), max_weight=float(W.max()), eta_99=float(eta),
                   tail_fill_frac=tail_fill_frac,
                   tail_underfilled=bool(eta <= 1e-12 and tail_fill_frac < 1.0),
                   pos_loss_max_weight=float(positive_weights.max(initial=0.0)),
                   eff_tail_obs=_effective_sample_size(allocation))
    return EstimatorOutput(raw, cv, lower, upper, ess, bool(abstained), n_calls_used, details)


def select_policy(L_pol, W, true_cvar, rng, tol=0.0, *, n0=0):
    """Rank K policies on common integration rows and break exact ties uniformly.

    n0 counts discarded pilot calls per policy for the budget ledger.
    """
    L_pol = np.asarray(L_pol, dtype=float)
    truth = np.asarray(true_cvar, dtype=float)
    if (L_pol.ndim != 2 or not L_pol.shape[1] or truth.shape != (L_pol.shape[1],)
            or not np.isfinite(truth).all() or tol < 0 or n0 < 0):
        raise ValueError("Check the policy dimensions, pilot count and tolerance")
    estimates = np.array([weighted_ru_cvar(L, W) for L in L_pol.T])
    selected = int(rng.choice(np.flatnonzero(estimates == estimates.min())))
    regret = float(truth[selected] - truth.min())
    B = n0 + len(L_pol)
    return dict(selected=selected, estimated_cvar=estimates, regret=regret,
                pcs_exact=regret == 0, pcs_tol=regret <= tol,
                calls_per_policy=B, total_calls=B * len(truth))


def compute_projection_and_leakage_diagnostics(
    Z_truth, hit_truth, U_hat, modes, weights, scale=1.15, alpha=0.10, U_true=None,
    eps=(0.001, 0.01, 0.05, 0.1, 0.25),
):
    """Estimate leakage under P conditional on the event, using a separate bank.

    R denotes the tilted component, Q = alpha P + (1-alpha) R. The requested
    p E_P[W | E] is the raw second moment M2. D/delta bounds p/M2. For the
    centered variance reduction factor the subtraction of p**2 matters.
    Conditional quantities are undefined (NaN) in a bank with no hits.
    """
    U = _basis(U_hat)
    Z = np.asarray(Z_truth, dtype=float)
    hit = np.asarray(hit_truth, dtype=bool)
    eps = np.atleast_1d(np.asarray(eps, dtype=float))
    if (Z.ndim != 2 or Z.shape[1] != U.shape[0] or hit.shape != (len(Z),)
            or not len(Z) or not 0 <= alpha <= 1 or eps.ndim != 1 or np.any(eps <= 0)):
        raise ValueError("Invalid truth bank, defensive mass or leakage thresholds")
    k = U.shape[1]
    if k:
        modes, weights = _centers(modes, weights, k)
        log_r = _log_tilt_ratio(Z[hit] @ U, modes, weights, _scale(scale, k))
    else:
        log_r = np.zeros(hit.sum())
    p = float(hit.mean())
    D = alpha + (1 - alpha) * eps
    if p:
        delta = (log_r[:, None] <= np.log(eps)).mean(axis=0)
        conditional = float(_defensive_weights(log_r, alpha).mean())
    else:
        delta = np.full_like(eps, np.nan)
        conditional = np.nan
    ceiling = np.divide(D, delta, out=np.full_like(D, np.inf), where=delta != 0)
    denom = delta / D - p
    vrf_ceiling = np.divide(1 - p, denom, out=np.full_like(D, np.inf), where=denom > 0)
    if not p:
        vrf_ceiling.fill(np.nan)
    rho = angles = None
    if U_true is not None:
        rho = np.linalg.svd(_basis(U_true).T @ U, compute_uv=False)
        angles = np.arccos(np.clip(rho, 0, 1))
    second_moment = p * conditional if p else 0.0
    variance_ratio = (second_moment - p**2) / (p * (1 - p)) if 0 < p < 1 else np.nan
    return dict(p=p, eps=eps, delta=delta, D=D, ceiling=ceiling, vrf_ceiling=vrf_ceiling,
                conditional_mean_weight=conditional, second_moment=second_moment,
                variance_ratio=variance_ratio, rho=rho, principal_angles=angles)
