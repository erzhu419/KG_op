"""Study 2 integration, charged pilots and independent-complement controls.

All slopes are trained on disjoint rows from those they correct. Conditional on
the archive, pilot and training half, the evaluation mean of W - 1 is centered.
No normalization of W or projection of the probability estimate is needed.
"""

from operator import index

import numpy as np
from scipy.stats import beta, binom

from . import baselines, gates_and_estimators as gates


def _slopes(X, V, alpha):
    """Population-divisor empirical covariance and variance, with a common ridge."""
    centered = V - V.mean()
    var = np.mean(centered ** 2)
    if alpha == 1 or var <= 1e-15:
        return 0., 0.
    beta_hat = np.mean(centered * (X - X.mean())) / (var + 1e-12)
    return (float(np.clip(beta_hat, 0, min(1., X.mean()))),
            float(np.clip(beta_hat, 0, .01)))


def _summary(losses, W, alpha, n0, abstained, *, allow_odd=False):
    L, W = gates._observations(losses, W, 2)
    n = len(W)
    if (np.any(L < 0) or not 0 < alpha <= 1 or index(n0) < 0
            or (n % 2 and not allow_odd)):
        raise ValueError("Expected nonnegative losses, two equal folds and a positive defense")
    if (W <= 0).any() or (W > 1 / alpha).any() or (alpha == 1 and (W != 1).any()):
        raise ValueError("Integration weights violate the declared full-support defense")
    m = n // 2
    X, V = W * (L > 0), W - 1
    b1, old1 = _slopes(X[:m], V[:m], alpha)
    b2, old2 = _slopes(X[m:], V[m:], alpha)
    raw = float(X.mean())

    def estimate(first, second):
        if first == second == 0.:
            return raw
        # Only the frozen cold-projected comparator can have an odd n.
        left = X[:m].mean() - second * V[:m].mean()
        right = X[m:].mean() - first * V[m:].mean()
        if n == 2*m:
            return float((left + right) / 2)
        return float((m * left + (n - m) * right) / n)

    value, eta = gates.weighted_ru_cvar(L, W, return_eta=True)
    upper = gates.cvar_upper_bracket(L, W)
    zero, mass = float(np.mean(W * (L == 0))), float(W.mean())
    return dict(
        p_raw=raw, p_cv_adaptive=estimate(b1, b2), p_cv_old001=estimate(old1, old2),
        p_cv_v22=gates.crossfit_prob_cv(L > 0, W) if alpha < 1 else raw,
        fold_slopes=(b1, b2), zero_slope_count=int(b1 == 0) + int(b2 == 0),
        cvar_99=value, cvar_upper=upper, eta_99=eta,
        ru_violations=int(not gates.check_replay_ru_inequality(value, upper)),
        mean_weight=mass, target_frac_zero_is=zero,
        weight_identity_error=abs(raw + zero - mass),
        ess=float(gates._effective_sample_size(W)), max_weight=float(W.max()),
        n_calls_used=int(n0 + n), n0=int(n0), n2=n,
        abstained=bool(abstained), alpha_eff=float(alpha),
    )


def adaptive_cv(losses, W, *, alpha=.10, n0=0, abstained=False):
    """Summarize fresh integration rows only. The old-cap ablation fixes the ridge.

    The additional p_cv_v22 field preserves the original sum-of-squares ridge.
    n0 counts discarded rows and enters only the call ledger.
    """
    return _summary(losses, W, alpha, n0, abstained)


def _simulator_losses(evaluate, Z, policies, phase):
    """Preserve the failing policy and row, whose indices are local to this phase."""
    try:
        values = np.asarray(evaluate(Z), dtype=float)
        if values.shape != ((len(Z), 6) if policies else (len(Z),)):
            raise ValueError(f"Invalid {phase} simulator shape")
        invalid = ~np.isfinite(values) | (values < 0)
        if invalid.any():
            error = ValueError(f"Invalid {phase} losses")
            error.scenario, error.policy = map(int, np.argwhere(invalid.reshape(len(Z), -1))[0])
            raise error
        return values
    except Exception as error:
        error.phase = phase
        raise


class _Pilot:
    """Expose just policy zero to selection, charging every physical evaluation."""

    gamma = 0.

    def __init__(self, task, policies):
        self.d = task.d
        if policies:
            self._evaluate = getattr(task, "evaluate_pilot_policies", task.evaluate_policies)
        else:
            self._evaluate = getattr(task, "evaluate_pilot", task.evaluate)
        self.policies = policies
        self.hits = np.empty(0, bool)

    def evaluate(self, Z):
        values = _simulator_losses(self._evaluate, Z, self.policies, "pilot")
        loss = values[:, 0] if self.policies else values
        self.hits = loss > 0
        return loss


def _nominal(d, n, rng, abstained=True):
    return rng.standard_normal((n, d)), np.ones(n), dict(abstained=abstained, alpha_eff=1.)


def _signed_draw(U, centers, b, arms, hits, B, rng, alpha):
    """Shared by ordinary deployment and conditional H=k pilot histories."""
    abstained, info = gates._pilot_proposal(
        arms, hits, b, "G_C_sqrt", gates.default_h_min(B), alpha, "fixed")
    pi = info["proposal_weights"]
    Z, W = gates.draw_subspace_mixture(U, centers, pi, B - len(hits), rng, 1.15, info["alpha_eff"])
    return Z, W, dict(abstained=abstained, alpha_eff=info["alpha_eff"],
                      proposal_weights=pi.tolist())


def _focused_draw(pilot, B, rng, basis, alpha, *, radius=gates.V22_PILOT_RADIUS_MULT):
    U, modes, b = basis
    if alpha == 1 or not U.shape[1] or not len(modes):
        return _nominal(pilot.d, B, rng)
    U = gates._basis(U)
    modes, b = gates._centers(modes, b, U.shape[1])
    centers = np.vstack((modes, -modes))
    n0 = gates.pilot_size(B)
    arms = gates._probe_arms(b, n0, rng)
    Z0 = gates._draw_pilot(U, centers[arms], n0, rng, "focused", 1.15, radius, .35)
    pilot.evaluate(Z0)
    return _signed_draw(U, centers, b, arms, pilot.hits, B, rng, alpha)


def _gaussian_draw(U, center, scale, n, rng, alpha):
    Z, W = gates.draw_subspace_mixture(U, center[None], np.ones(1), n, rng, scale, alpha)
    return Z, W, dict(abstained=False, alpha_eff=alpha)


def _archive_ce(pilot, B, rng, U, tail, alpha):
    """Frozen archive_projected_ce_is MLE and focused gate, exposing its rows."""
    if not len(tail) or not U.shape[1]:
        return _nominal(pilot.d, B, rng)
    Y = tail @ U
    weights = np.ones(len(Y)) / len(Y)
    mu = weights @ Y
    centered = Y - mu
    eig, V = np.linalg.eigh((centered.T * weights) @ centered)
    U, mu, scale = U @ V, mu @ V, np.sqrt(np.maximum(eig, 1.))
    n0 = gates.pilot_size(B)
    pilot.evaluate(gates._draw_pilot(U, mu, n0, rng, "focused", scale, 1.20, .35))
    if pilot.hits.sum() < gates.default_h_min(B):
        return _nominal(pilot.d, B - n0, rng)
    return _gaussian_draw(U, mu, scale, B - n0, rng, alpha)


def _cold_ce(task, pilot, B, rng, arm, alpha):
    predicted = arm == "zerosim_proxy_best_is"
    projected = arm == "cold_projected_ce_is"
    if predicted:
        U = task.zerosim_proxy_subspace(min(4, task.d))
        if U is None or not U.shape[1]:
            return _nominal(task.d, B, rng)
    n0 = B // 3 if projected else B // 4
    count = (n0 + 4) // 5 if projected else max(8, n0 // 4)
    elite = baselines._nominal_elite(pilot, n0, count, rng, require_hit=projected)
    if elite is None:
        return _nominal(task.d, B - n0, rng)
    if projected:
        U = np.linalg.svd(elite, full_matrices=False)[2][:min(4, task.d)].T
    elif not predicted:
        U = np.eye(task.d)
    Y = elite @ U
    scale = (np.sqrt(np.clip(Y.var(axis=0), 1., 1.5)) if arm == "cold_full_ce_is"
             else np.clip(Y.std(axis=0), 1., 1.5))
    return _gaussian_draw(U, Y.mean(axis=0), scale, B - n0, rng, alpha)


def _ssis(pilot, B, rng, alpha):
    n0 = gates.pilot_size(B)
    r = baselines._calibrate_ssis(pilot, n0, rng)
    if r == 1:
        return _nominal(pilot.d, B - n0, rng)
    Z = rng.standard_normal((B - n0, pilot.d))
    tilted = rng.random(len(Z)) >= alpha
    Z[tilted] = baselines._ssis_transform(Z[tilted], r)
    X = baselines._ssis_inverse(Z, r)
    log_ratio = .5 * ((Z - X) * (Z + X)).sum(axis=1) - baselines._ssis_log_jacobian(X, r)
    W = gates._defensive_weights(log_ratio, alpha)
    return Z, W, dict(abstained=False, alpha_eff=alpha, r_beta=r)


def _draw(task, pilot, B, rng, fit, arm, alpha):
    from .loao_v3 import antithetic_mc, fixed_50_50_ra_mixture

    if arm in ("mc_full", "crude_mc") or alpha == 1:
        return _nominal(task.d, B, rng, abstained=arm != "crude_mc")
    if arm == "antithetic_mc":
        return (*antithetic_mc(task.d, B, rng), dict(abstained=False, alpha_eff=1.))
    if arm == "fixed_50_50_ra_mixture":
        R, A = fit["R"], fit["A"]
        if all(not u.shape[1] or not len(m) for u, m, _ in (R, A)):
            return _nominal(task.d, B, rng)
        Z, W = fixed_50_50_ra_mixture(R, A, B, rng, alpha=alpha)
        return Z, W, dict(abstained=False, alpha_eff=alpha)
    if arm in ("archive_projected_ce_is", "coord_projected_ce_is"):
        basis = fit["A" if arm == "coord_projected_ce_is" else "R"]
        return _archive_ce(pilot, B, rng, basis[0], fit["tail"], alpha)
    if arm in ("cold_full_ce_is", "cold_projected_ce_is", "zerosim_proxy_best_is"):
        return _cold_ce(task, pilot, B, rng, arm, alpha)
    if arm == "deo_murthy_ssis_published":
        return _ssis(pilot, B, rng, alpha)
    if arm in ("as_dis_sym0_nopilot", "rot_static_dis_nopilot"):
        U, centers, b = fit["R"]
        if not U.shape[1] or not len(centers):
            return _nominal(task.d, B, rng)
        if arm == "as_dis_sym0_nopilot":
            centers, b = np.vstack((centers, -centers)), np.r_[b, b] / 2
        Z, W = gates.draw_subspace_mixture(U, centers, b, B, rng, 1.15, alpha)
        return Z, W, dict(abstained=False, alpha_eff=alpha)
    if arm in ("v3_auto", "v3_decoupled_p", "v3_decoupled_cvar", "v3_joint"):
        key = fit["decision"]["selected"]
    else:
        key = {"v22_focused_G_C_sqrt_R": "R", "axis_aligned_tuned_rank_A": "A",
               "axis_aligned_matched_rank": "matched", "R": "R", "A": "A"}.get(arm)
        if key is None:
            raise ValueError(f"Unknown study 2 route {arm}")
    return _focused_draw(pilot, B, rng, fit[key], alpha)


def run_estimator(task, B, rng, fit, arm="v3_auto", *, alpha=None, policies=False):
    """One service request costing B shocks. The two decoupled requests cost 2B.

    Policy costs exclude deterministic premiums. All six policies share the
    same shocks and weights, including the pilot used to choose the proposal.
    A task may supply evaluate_pilot for a separate auxiliary-noise stream.
    """
    if index(B) < 2 or B % 2:
        raise ValueError("An even integration budget is required")
    if arm in ("grid_0.1", "grid_0.25", "grid_0.5", "grid_0.75"):
        point = float(arm.split("_")[1])
        if alpha is not None and alpha != point:
            raise ValueError("Grid label and defense disagree")
        arm, alpha = "v3_auto", point
    if alpha is None and arm in ("v3_joint", "v3_decoupled_p"):
        route = "joint" if arm == "v3_joint" else "decoupled_p"
        alpha = fit["decision"]["routes"][str(B)][route]
    if arm in ("mc_full", "crude_mc") or alpha == "mc_full":
        alpha = 1.
    alpha = float(.10 if alpha is None else alpha)
    if not 0 < alpha <= 1:
        raise ValueError("Defense must lie in (0, 1]")

    pilot = _Pilot(task, policies)
    Z, W, info = _draw(task, pilot, B, rng, fit, arm, alpha)
    n0 = len(pilot.hits)
    if n0 + len(Z) != B or len(W) != len(Z):
        raise RuntimeError("Inconsistent pilot and integration budget")
    evaluate = task.evaluate_policies if policies else task.evaluate
    L = _simulator_losses(evaluate, Z, policies, "integration")
    if not policies:
        L = L[:, None]
    rows = []
    for policy, loss in enumerate(L.T):
        try:
            rows.append(_summary(loss, W, info["alpha_eff"], n0, info["abstained"],
                                 allow_odd=arm == "cold_projected_ce_is"))
        except Exception as error:
            error.phase, error.policy = "integration_summary", policy
            raise
    out = rows[0]
    out.update(info, H=int(pilot.hits.sum()), alpha_requested=alpha,
               total_calls=B * len(rows), calls_per_policy=B,
               offline_bypass=bool(not n0 and info["alpha_eff"] == 1 and info["abstained"]))
    if policies:
        out["policy_cvar"] = [r["cvar_99"] for r in rows]
        out["policy_cvar_upper"] = [r["cvar_upper"] for r in rows]
        out["ru_violations"] = sum(r["ru_violations"] for r in rows)
        out["weight_identity_error"] = max(r["weight_identity_error"] for r in rows)
    return out


def adaptive_cv_exact_null_certificate(p, B, n0, h_min, alpha):
    """Finite-sample bounds conditional on the frozen offline choice.

    On the independent-complement null, E[b²] <= p² + p(1+v-p)/ell.
    Cauchy-Schwarz bounds ell Cov(b,Vbar)² by v Var(b). The remaining
    cross term -2 E[b] p v is nonpositive. This yields F below.

    On the registered schedule, p <= .02 and alpha >= .10 imply v <= 9,
    ell >= 56, F < 13.825, and a <= max C(n0,h) .02**h = .00448.
    Hence R_cv <= (128/112)(1 + .00448 * 12.825) < 1.209 < 1.25.
    Use n0=0 for an offline bypass. A paid pilot retains its overhead.
    """
    B, n0, h = index(B), index(n0), index(h_min)
    n = B - n0
    if n < 2 or n % 2 or n0 < 0 or h < 0 or not 0 < p < 1 or not 0 < alpha <= 1:
        raise ValueError("Invalid null probability, schedule or defense")
    ell, v = n // 2, 1 / alpha - 1
    F = 1 + v / (1 - p) * (1 + 2*p + 2*(1 + v - p) / ell)
    a = float(binom.sf(h - 1, n0, p))
    return dict(ell=ell, v_max=float(v), activation_probability=a, F=float(F),
                R_cv_upper=float(B / n * (1 + a * (F - 1))),
                R_raw_upper=float(B / n * (1 + a * v / (1 - p))))


def _radial_law(p, sizes):
    """Population CVaR, active MSE bound and nominal fitted-RU risks at 99%.

    Given a hit, the chi-square excess gives L = 100 + Exp(mean=20).
    The active bound is C² + E[(L² - 2CL)+]/.01. Memorylessness gives
    its positive part by conditioning on L exceeding max(100, 2C).
    """
    tail = .01
    C = 120 * min(1, p / tail) + 20 * np.log(max(1, p / tail))
    cutoff = max(100., 2 * C)
    excess = cutoff * (cutoff - 2 * C) + 40 * (cutoff - C) + 800
    active = C*C + (p / tail) * np.exp((100 - cutoff) / 20) * excess
    risks = {}
    for n in sizes:
        # Given k hits, each independent exponential spacing of mean 20/j
        # contributes to min(j, n*tail) of the top n*tail observations.
        k = np.arange(n + 1)
        m = n * tail
        spacing = (20 / m) * np.minimum(k[1:], m) / k[1:]
        bias = 100 * np.minimum(1, k / m) + np.r_[0, np.cumsum(spacing)] - C
        variance = np.r_[0, np.cumsum(spacing**2)]
        risks[n] = float(binom.pmf(k, n, p) @ (variance + bias**2))
    return float(C), float(active), risks


class _RadialControl:
    """The exact IEEE synthetic law on two independent complement coordinates."""

    def __init__(self, fit, p):
        union = np.column_stack([gates._basis(fit[key][0]) for key in ("R", "A")])
        self.d = len(union)
        self.p = p
        self.calls = 0
        self.force = 0
        # The last two left vectors are orthogonal even for dependent frames.
        U = np.linalg.svd(union, full_matrices=True)[0]
        self.V = U[:, -2:]
        self.orthogonality = float(np.linalg.norm(union.T @ self.V))
        if (self.d < 3 or self.orthogonality >= 1e-12
                or np.linalg.norm(self.V.T @ self.V - np.eye(2)) >= 1e-12):
            raise ValueError("The fitted union lacks a verified two-dimensional complement")
        self.fixture = (U[:, :1], np.array([[2.]]), np.ones(1))

    def evaluate(self, Z):
        self.calls += len(Z)
        excess = np.sum((Z @ self.V)**2, axis=1) + 2 * np.log(self.p)
        return np.where(excess > 0, 100 + 10 * excess, 0.)

    def evaluate_pilot(self, Z):
        self.radial_pilot = Z @ self.V
        if self.force:
            # For this diagnostic alone, prescribe exactly h hits by replacing
            # the two independent radial coordinates. Never count these in CP.
            residuals = np.zeros((len(Z), 2))
            residuals[:self.force, 0] = np.sqrt(-2 * np.log(self.p)) + 1
            Z = Z + (residuals - Z @ self.V) @ self.V.T
        return self.evaluate(Z)


def _common_noise(task, basis, B, alpha, seed):
    """Change only the pilot radius. Test hits, sign weights and final draws."""
    def draw(radius):
        pilot = _Pilot(task, False)
        Z, W, info = _focused_draw(pilot, B, np.random.default_rng(seed), basis, alpha,
                                    radius=radius)
        return pilot.hits, Z, W, info, task.radial_pilot if len(pilot.hits) else np.empty((0, 2))

    hits, Z, W, info, radial = draw(gates.V22_PILOT_RADIUS_MULT)
    other_hits, other_Z, other_W, other_info, other_radial = draw(1.20)
    invariant = (np.allclose(radial, other_radial, atol=1e-12, rtol=0)
                 and np.array_equal(hits, other_hits) and info == other_info
                 and np.array_equal(Z, other_Z) and np.array_equal(W, other_W))
    row = adaptive_cv(task.evaluate(Z), W, alpha=info["alpha_eff"], n0=len(hits),
                      abstained=info["abstained"])
    return row, invariant, int(hits.sum())


def verify_stratified_exact_null_v3(fit, p, B, rng, *, alpha=.10, replays_per_k=250,
                                    uncond_replays=200, k_values=None, progress=None):
    """Check the selected arm on a freshly constructed synthetic radial control.

    Only this law uses the frozen radial fitted-RU risks. No grid or supply
    simulator outcome, empirical shift or angle endpoint is certified here.
    Conditional H=k has uniform k-subsets of the actual probe positions.
    The unsampled active probability mass includes gaps and the upper tail.
    """
    B, replays, trials = index(B), index(replays_per_k), index(uncond_replays)
    alpha = 1. if alpha == "mc_full" else float(alpha)
    if (B not in (128, 256, 512) or p not in (.005, .01, .02)
            or min(replays, trials) < 1 or not 0 < alpha <= 1):
        raise ValueError("Invalid verification cell")
    task = _RadialControl(fit, p)
    basis = fit[fit["decision"]["selected"]]
    U, modes, b = basis
    empty = not U.shape[1] or not len(modes)
    bypass = empty or alpha == 1.
    h = gates.default_h_min(B)
    n0 = 0 if bypass else gates.pilot_size(B)
    n = B - n0
    cert = adaptive_cv_exact_null_certificate(p, B, n0, h, 1. if bypass else alpha)
    a = cert["activation_probability"]
    truth, active_cvar, nominal_cvar = _radial_law(p, (B, n))
    if nominal_cvar[B] <= 0 or not active_cvar >= nominal_cvar[n] > 0:
        raise ArithmeticError("Invalid nominal fitted-CVaR risk")
    analytical = dict(p_raw=cert["R_raw_upper"], p_cv_adaptive=cert["R_cv_upper"],
                      cvar_99=float(((1 - a)*nominal_cvar[n] + a*active_cvar) / nominal_cvar[B]))
    targets = dict(p_raw=p, p_cv_adaptive=p, cvar_99=truth)
    nominal = p * (1 - p)
    baseline = dict(p_raw=nominal/B, p_cv_adaptive=nominal/B, cvar_99=nominal_cvar[B])
    fallback = dict(p_raw=nominal/n, p_cv_adaptive=nominal/n, cvar_99=nominal_cvar[n])
    active = dict(p_raw=(1 + cert["v_max"]/(1 - p))*nominal/n,
                  p_cv_adaptive=cert["F"]*nominal/n, cvar_99=active_cvar)
    diagnostics = dict(ru_violations=0, weight_identity_error=0.)

    def errors(row):
        diagnostics["ru_violations"] += row["ru_violations"]
        diagnostics["weight_identity_error"] = max(
            row["weight_identity_error"], diagnostics["weight_identity_error"])
        return [(row[key] - truth)**2 for key, truth in targets.items()]

    def mse(squared_errors):
        return dict(zip(targets, np.mean(squared_errors, axis=0).tolist()))

    def seed():
        return int(rng.integers(0, 2**63 - 1))

    failures = abstentions = 0
    unconditional = []
    if progress is None:
        progress = {}
    for replay in range(trials):
        progress.update(phase="unconditional", replay=replay)
        row, invariant, _ = _common_noise(task, basis, B, alpha, seed())
        failures += int(not invariant)
        abstentions += int(row["abstained"])
        unconditional.append(errors(row))
    lcl = float(beta.ppf(.05, abstentions, trials - abstentions + 1)) if abstentions else 0.

    # Exercise both branches even when the offline choice always uses MC.
    progress.update(phase="offline", replay=0)
    offline = run_estimator(task, B, rng, fit, alpha=1.)
    errors(offline)
    offline_ok = (offline["n0"] == 0 and offline["n2"] == B and offline["alpha_eff"] == 1.
                  and offline["zero_slope_count"] == 2 and offline["mean_weight"] == 1.)
    progress.update(phase="forced", replay=0)
    task.force = h
    forced, invariant, hits = _common_noise(
        task, task.fixture if empty else basis, B, .10 if bypass else alpha, seed())
    task.force = 0
    errors(forced)
    forced_ok = invariant and hits == h and not forced["abstained"] and forced["alpha_eff"] < 1
    invariance = failures == 0 and forced_ok and offline_ok

    counts = range(h, 7) if k_values is None else k_values
    counts = [] if bypass else sorted({index(k) for k in counts if k >= h})
    if counts and counts[-1] > n0:
        raise ValueError("A hit stratum cannot exceed the pilot size")
    strata = []
    if counts:
        modes, b = gates._centers(modes, b, U.shape[1])
        centers = np.vstack((modes, -modes))
        for k in counts:
            squared_errors = []
            for replay in range(replays):
                progress.update(phase=f"stratum_{k}", replay=replay)
                arms = gates._probe_arms(b, n0, rng)
                hit = np.zeros(n0, bool)
                hit[rng.choice(n0, k, replace=False)] = True
                Z, W, info = _signed_draw(U, centers, b, arms, hit, B, rng, alpha)
                if info["abstained"] or info["alpha_eff"] != alpha:
                    raise RuntimeError("Unexpected abstention in an active pilot stratum")
                squared_errors.append(errors(adaptive_cv(task.evaluate(Z), W, alpha=alpha, n0=n0)))
            strata.append(dict(k=k, mass=float(binom.pmf(k, n0, p)), mse=mse(squared_errors)))

    last = max(counts, default=h - 1)
    tail = float(binom.sf(last, n0, p))
    gaps = sorted(set(range(h, last + 1)) - set(counts))
    skipped = float(binom.pmf(gaps, n0, p).sum()) if gaps else 0.
    remainder = tail + skipped
    if abs(sum(r["mass"] for r in strata) + remainder - a) >= 1e-12:
        raise ArithmeticError("Lost active stratum probability mass")
    risk = {key: float((1 - a)*fallback[key] + remainder*active[key]
                       + sum(r["mass"]*r["mse"][key] for r in strata)) for key in targets}
    ratios = {key: risk[key] / baseline[key] for key in targets}
    passed = (lcl >= .95 and invariance and max(analytical.values()) < 1.25
              and max(ratios.values()) <= 1.25 and diagnostics["ru_violations"] == 0
              and diagnostics["weight_identity_error"] < 1e-12)
    return dict(
        p=p, B=B, alpha=alpha, n0=n0, n2=n, h_min=h, orthogonality=task.orthogonality,
        law="radial_chi2_df2", cvar_truth=truth, certificate=cert, analytical_upper=analytical,
        uncond_replays=trials, abstentions=abstentions, cp_lcl95=lcl,
        unconditional_mse=mse(unconditional), replays_per_k=replays,
        invariance=invariance, mismatches=failures, forced_activation=forced_ok,
        forced_fixture=empty, offline_bypass=offline_ok, deployed_bypass=bypass,
        nominal_mse=baseline, fallback=dict(mass=1-a, mse=fallback), strata=strata,
        remainder=dict(mass=remainder, tail_mass=tail, skipped_mass=skipped, mse_upper=active),
        mse=risk, ratios=ratios, simulator_calls=task.calls,
        stratified_calls=replays * n * len(strata), passed=bool(passed), **diagnostics)
