"""Theorem 5 for the three fitted-complement development controls only.

Let C be population RU CVaR and t=.01. The sample RU minimum is an average
of top losses with masses at most W/(nt), with any deficit assigned to zero.
Convexity bounds its squared error in every active pilot state by a random
variable of mean A = C² + E[(L² - 2CL)+]/t. On abstention its MSE is exactly
the nominal M_(B-n0). The pilot hit count is binomial by independence.

The numerical enclosures below include independent integration checks and a
chi-square tail bound. They assume ordinary double precision for elementary
functions, binomial probabilities and convolutions. They do not certify
empirical shifts, general simulators or changes to the three loss laws.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from math import comb
from operator import index

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.special import gammaincc, ndtr, roots_hermitenorm, roots_legendre
from scipy.stats import binom

from .benchmarks import kf49_nonlinear as kf
from .benchmarks import supply_recourse as supply
from .gates_and_estimators import (
    _basis, _centers, _pilot_proposal, _probe_arms, default_h_min,
    draw_subspace_mixture, pilot_size, summarize_stage2,
)

_T = 0.01
_LIMIT = 1.25
_BUDGETS = (128, 256, 512)
_SIZES = tuple(sorted({n for B in _BUDGETS for n in (B, B - pilot_size(B))}))
_PROBABILITIES = (0.005, 0.01, 0.02)
_METRICS = ("p_raw", "p_cv", "cvar_99")


@dataclass(frozen=True)
class _Law:
    C: float
    A: float
    M: dict[int, float]
    error: float
    tail: float
    p_error: float
    checks: dict


def _ru_moments(n, x, w, survival, excess):
    """First two nominal fitted RU moments from survival S and stop loss T(x).

    F = integral g(N_x) dx with g(i)=min(1,i/m), m=nt. For y >= x,
    E[g(N_x)g(N_y)] = f(y)-b(x)S(y) by binomial thinning, where f=E[g]
    and b=E[N_x(1-g)]/(m S). Starting the binomial recurrence at P(N_x=0)
    avoids building a samples-by-grid array.
    """
    m = n * _T
    s = survival
    log_zero = n * np.log1p(-s)
    pmf = np.exp(log_zero)
    f = -np.expm1(log_zero)
    b = np.zeros_like(s)
    for i in range(1, int(m) + 1):
        scaled = pmf * ((n + 1 - i) / (1 - s))
        pmf = scaled * s / i
        f -= (1 - i / m) * pmf
        b += (1 - i / m) * scaled / m
    return float(w @ f), float(2 * (w @ (x * f - b * excess)))


def _risks(sizes, grid, C):
    risks = {}
    for n in sizes:
        mean, second = _ru_moments(n, *grid)
        risks[n] = float(C*C - 2*C*mean + second)
    return risks


def _discrete_grid(loss, pmf):
    """Midpoints integrate the affine integrands between loss atoms exactly."""
    widths = np.diff(loss)
    survival = np.cumsum(pmf[:0:-1])[::-1]
    excess = np.cumsum((widths * survival)[::-1])[::-1]
    C = np.sum(widths * np.minimum(1, survival / _T))
    return float(C), (loss[1:] - widths/2, widths, survival, excess - widths*survival/2)


def _ieee_law(p, sizes):
    C = 120 * min(1, p/_T) + 20 * np.log(max(1, p/_T))
    A = C*C + (p/_T) * np.exp((100 - 2*C)/20) * (40*C + 800)
    M = {}
    for n in sizes:
        k = np.arange(n + 1)
        m = n * _T
        # Conditional on k hits, the descending exponential spacings are
        # independent with means 20/j and RU coefficients min(j,m)/m.
        a = (20/m) * np.minimum(k[1:], m) / k[1:]
        bias = 100 * np.minimum(1, k/m) + np.r_[0, np.cumsum(a)] - C
        var = np.r_[0, np.cumsum(a*a)]
        M[n] = float(binom.pmf(k, n, p) @ (var + bias*bias))
    return _Law(float(C), float(A), M, 0., 0., 0., {})


def _closure_pmf(level, x, weights):
    """Integrate at the actual benchmark threshold, keeping calibration fixed."""
    routes = supply._ROUTES
    coast = routes[5, 0] @ routes[6, 0]
    region = routes[5, 0] @ routes[5, 1]
    mean = np.sqrt(coast) * x[:, None] + np.sqrt(region - coast) * x
    q = ndtr((mean - level) / np.sqrt(1 - region))
    failure = (q*q * (2 - q*q)) @ weights
    return binom.pmf(np.arange(6)[:, None], 5, failure) @ weights


def _supply_law(p, sizes):
    level, coarse = supply._closure_law(p)  # 64-point normal quadrature
    x, w = roots_hermitenorm(128)
    pmf = _closure_pmf(level, x, w / np.sqrt(2*np.pi))
    delta = float(np.abs(pmf - coarse).sum())

    # Independent check on [-9,9]². In either variable's unit complex disk
    # |Im(normal score)| < .7, hence |Phi| < 1.4 by vertical integration.
    # The failure polynomial has modulus < 8, the outer binomial integrands
    # < 10*9^5. On unit panels a degree-63 Taylor remainder is <= 2^-63
    # times this bound. Positive quadrature doubles that error at most.
    # Even summing six atoms, the two axes (inner sensitivity <= 5) and
    # omitted normal tails costs < 1e-8 in L1.
    nodes, weights = roots_legendre(32)
    x = (np.arange(-8.5, 9)[:, None] + nodes/2).ravel()
    w = np.tile(weights/2, 18) * np.exp(-x*x/2) / np.sqrt(2*np.pi)
    check = _closure_pmf(level, x, w)
    check_delta = float(np.abs(pmf - check).sum())
    eps = delta + check_delta + 1e-8
    loss = 8. * np.arange(6)
    C, grid = _discrete_grid(loss, pmf)
    A = C*C + pmf @ np.maximum(0, loss * (loss - 2*C)) / _T
    # TV <= eps, product TV <= n*eps. Both RU estimates lie in [0,40].
    # Moving C changes the square by <= 80*dC and the active excess
    # by <= 80*dC times the probability of positive loss divided by t.
    dC = 40 * eps / _T
    dM = 40**2 * max(sizes) * eps + 80*dC
    dA = 40**2 * eps/_T + 80*dC * (1 + (p + eps)/_T)
    checks = dict(orders=[64, 128], pmf_refinement_delta=delta, pmf_check_delta=check_delta,
                  pmf_tolerance=eps, cvar_error=dC, nominal_error=dM, active_error=dA)
    return _Law(C, float(A), _risks(sizes, grid, C), max(dM, dA), 0., eps, checks)


def _kf_coarse_tail(vol, cutoff):
    """Independent lower-order version of the benchmark's 24-point inner rule."""
    strike, margin = kf._STRIKE, kf._MARGIN
    gap = margin - strike
    z, w = roots_legendre(16)

    def moment(t):
        pdf = np.exp(-0.5*(t/vol)**2) / np.sqrt(2*np.pi)
        return (vol**2 + strike**2)*ndtr(-t/vol) + vol*(t - 2*strike)*pdf

    p = ndtr(-margin/vol)
    risk = 6*p**2 - 8*p**3 + 3*p**4
    total = 4 * (moment(strike)*(3*p**2 - 2*p**3) + moment(margin)*3*p*(1 - p)**2)
    # Subtract paths inside the ball of squared excess <= cutoff. Integrate
    # the mild books first, reserving gap² for each outstanding call.
    for calls in range(2, 5):
        for mild in range(5 - calls):
            ways = comb(4, calls) * comb(4 - calls, mild)
            mass = np.array([ways * ndtr(strike/vol)**(4 - mild - calls)])
            budget = np.array([cutoff])
            for j in range(calls + mild - 1, 0, -1):
                if j >= calls:
                    lo, hi = 0., gap
                else:
                    lo, hi = gap, np.sqrt(budget[:, None] - j*gap**2)
                half = (hi - lo)/2
                x = lo + half * (1 + z)
                density = np.exp(-0.5*((x + strike)/vol)**2) / (np.sqrt(2*np.pi)*vol)
                mass = (mass[:, None] * half * w * density).ravel()
                budget = (budget[:, None] - x*x).ravel()
            cap = strike + np.sqrt(budget)
            clear = p - ndtr(-cap/vol)
            risk -= mass @ clear
            total -= mass @ ((cutoff - budget)*clear + moment(margin) - moment(cap))
    return risk, total - cutoff*risk


def _kf_integrals(vol, C, sizes, inner, order, cutoff):
    """Composite outer rule split at the loss gap and the active kink 2C."""
    z, weights = roots_legendre(order)
    edges = [1., 2*C, 10., 20., 37., cutoff]
    p, excess = inner(vol, kf._BUFFER)
    rows = [(0.5, 1., p, excess + 0.5*p)]
    for left, right in zip(edges, edges[1:]):
        half = (right - left)/2
        for x, w in zip(left + half*(1 + z), half*weights):
            rows.append((x, w, *inner(vol, x + kf._BUFFER - 1)))
    x, w, S, excess = np.asarray(rows).T
    # Subtracting the contribution inside the cutoff loses relative accuracy
    # in the far tail. Only tiny negative residuals can be rounding errors.
    if min(S.min(), excess.min()) < -1e-10 or not np.isfinite(rows).all():
        raise ArithmeticError("Invalid KF49 inner survival or excess")
    S, excess = np.maximum(S, 0), np.maximum(excess, 0)
    A = C*C + (2/_T) * (w @ (S*(x - C)*(x > 2*C)))
    M = _risks(sizes, (x, w, S, excess), C)
    return np.array([A, *M.values()])


def _kf_enclosure(vol, sizes, cutoff, tail, resolution=4096):
    """Bracket the quadrature independently by rounding each squared excess.

    Split at the margin, which is exactly on the grid. For each realization
    with two or more calls, its rounded sum s brackets the true sum in
    [s, s+4/resolution]. Both liquidation and severity are monotone in s.
    Convolution is linear (zero-padded), with the omitted mass capped.
    """
    end = int(np.ceil((cutoff + kf._BUFFER - 1) * resolution))
    edge = np.arange(end + 1) / resolution
    survival = ndtr(-(kf._STRIKE + np.sqrt(edge))/vol)
    mass = -np.diff(survival)
    split = round((kf._MARGIN - kf._STRIKE)**2 * resolution)
    if split / resolution != (kf._MARGIN - kf._STRIKE)**2:
        raise ValueError("The rounding grid must split exactly at the call threshold")
    mild = mass[:split].copy()
    mild[0] += 1 - survival[0]
    mass[:split] = 0
    length = next_fast_len(4 * end)
    a, b = rfft(mass, length), rfft(mild, length)
    pmf = irfft(a*a * (6*b*b + 4*a*b + a*a), length)[:end].copy()
    del a, b
    cover = binom.sf(1, 4, survival[split])
    if np.minimum(pmf, 0).sum() < -1e-12 or pmf.sum() > cover + 1e-12:
        raise ArithmeticError("KF49 convolution failed the mass check")
    pmf = np.maximum(pmf, 0)
    pmf = np.r_[pmf, max(0., cover - pmf.sum())]

    def rounded(offset):
        s = edge + offset / resolution
        loss = np.where(s > kf._BUFFER, np.minimum(cutoff, 1 + s - kf._BUFFER), 0.)
        C, grid = _discrete_grid(loss, pmf)
        moments = np.array([_ru_moments(n, *grid) for n in sizes])
        return loss, C, moments.T, float(pmf[loss > 0].sum())

    lo, c_lo, (m_lo, s_lo), p_lo = rounded(0)
    hi, c_hi, (m_hi, s_hi), p_hi = rounded(4)
    # Capping changes C by at most E[L² 1{L>K}]/(t K). The fitted RU
    # first and second moments are monotone, but the centered error isn't.
    c_hi += tail / (2*cutoff)
    c_min = np.clip(m_hi, c_lo, c_hi)
    lower = s_lo + c_min*(c_min - 2*m_hi)
    upper = s_hi + c_hi*(c_hi - 2*m_lo)
    a_lo = c_lo**2 + pmf @ np.maximum(0, lo*(lo - 2*c_hi)) / _T
    a_hi = c_hi**2 + pmf @ np.maximum(0, hi*(hi - 2*c_lo)) / _T
    return np.r_[a_lo, lower], np.r_[a_hi, upper], (p_lo, p_hi), (c_lo, c_hi)


def _kf_law(p, sizes):
    vol, C = kf._null_volatility(p), kf._null_cvar(p)
    # Change one integration at a time to avoid cancellation of refinements.
    coarse = _kf_integrals(vol, C, sizes, _kf_coarse_tail, 32, 60.)
    middle = _kf_integrals(vol, C, sizes, kf._independent_tail, 32, 60.)
    fine = _kf_integrals(vol, C, sizes, kf._independent_tail, 64, 72.)
    inner = float(np.max(np.abs(coarse - middle)))
    outer = float(np.max(np.abs(middle - fine)))
    # L <= vol² Y for Y ~ chi-square(4). Both omitted RU integrals are
    # bounded by 2 E[L² 1{L>K}]/t. For uncapping, the RU increment is
    # a top-m average of (L-K)+, comonotone with L, so its product with
    # the fitted RU is <= the top-m average of L(L-K)+.
    tail = float((2/_T) * 24 * vol**4 * gammaincc(4, 72/(2*vol**2)))
    lo, hi, p_range, c_range = _kf_enclosure(vol, sizes, 72., tail)
    envelope = float(max(np.max(hi - fine), np.max(fine - lo)))
    error = max(envelope, 10 * (inner + outer)) + 1e-8
    p_error = max(abs(p - q) for q in p_range) + 1e-12
    checks = dict(inner_orders=[16, 24], outer_orders=[32, 64], cutoffs=[60., 72.],
                  inner_refinement_delta=inner, outer_refinement_delta=outer,
                  grid_error=envelope, p_range=list(p_range), cvar_range=list(c_range))
    M = dict(zip(sizes, fine[1:].tolist()))
    return _Law(float(C), float(fine[0]), M, error, tail, p_error, checks)


@lru_cache(maxsize=24)
def _law(domain, p, sizes):
    laws = {"ieee118": _ieee_law, "kf49": _kf_law, "supply80": _supply_law}
    if domain not in laws or p not in _PROBABILITIES:
        raise ValueError("Only the nine prespecified exact-null laws are supported")
    return laws[domain](p, sizes)


def _active_factors(p, alpha):
    """Upper variance factors relative to nominal MC with the same final size."""
    v = 1/alpha - 1
    d = max(p, abs(_T - p))
    return 1 + v/(1 - p), 1 + v*(1 + 2*d*d/(p*(1 - p)))


def probability_bounds(p, B, n0, h, alpha=0.10):
    """Return activation probability, raw and clipped cross-fit MSE ratios.

    At the exact null the oracle slope is p. With v=Var(W) <= 1/alpha-1
    clipping bounds slope error by d=max(p,|.01-p|). Each held-out sum of
    W-1 is independent of its slope. Cauchy-Schwarz bounds the combined
    fitting variance by 2 v d²/n, orthogonal to the oracle residual.
    """
    n0 = index(pilot_size(B, n0))
    h = index(h)
    if not 0 < p < 1 or not 0 < alpha <= 1 or h < 0:
        raise ValueError("Expected 0 < p < 1, 0 < alpha <= 1 and a nonnegative threshold")
    n = B - n0
    beta = float(binom.sf(h - 1, n0, p))
    raw, cv = _active_factors(p, alpha)
    return beta, float(B/n * (1 + beta*(raw - 1))), float(B/n * (1 + beta*(cv - 1)))


def _certificate_cell(domain, p, B, n0, h, alpha, law):
    beta, raw, cv = probability_bounds(p, B, n0, h, alpha)
    # Enclose calibration error too. Activation and the raw factor increase
    # with p. The clipped factor has its minimum at .005, so check both ends.
    beta_hi, raw_hi, _ = probability_bounds(p + law.p_error, B, n0, h, alpha)
    cv_factor = max(_active_factors(q, alpha)[1] for q in (p - law.p_error, p + law.p_error))
    cv_hi = B/(B - n0) * (1 + beta_hi*(cv_factor - 1))
    M_B, M_n = law.M[B], law.M[B - n0]
    err, tail = law.error, law.tail
    if not (M_B > err + tail and law.A >= M_n > 0):
        raise ArithmeticError("Invalid nominal MSE or insufficient numerical precision")
    numerator = (1 - beta_hi)*(M_n + err) + beta_hi*(law.A + err) + tail
    denominator = M_B - err - tail
    ru_hi = numerator / denominator
    errors = dict(deepcopy(law.checks), quadrature_error=err, outer_tail_bound=tail,
                  probability_error=law.p_error)
    return dict(domain=domain, p=p, B=B, n0=n0, h_min=h, C=law.C, M_B=M_B, M_n=M_n, A=law.A,
                activation_probability=beta, activation_upper=beta_hi,
                p_raw_model_bound=raw, p_cv_model_bound=cv,
                p_raw_upper=raw_hi, p_cv_upper=cv_hi, cvar_99_upper=ru_hi,
                numerator_upper=numerator, denominator_lower=denominator, errors=errors,
                passed=max(raw_hi, cv_hi, ru_hi) <= _LIMIT)


def certify_all_27_exact_nulls(h_schedule=None, *, alpha=0.10):
    """Certify the 3 domains x 3 probabilities x 3 budgets without simulations.

    Supply a budget-to-threshold mapping or three thresholds in budget
    order (128, 256, 512), for example (3, 3, 3) for Phase 1. The default
    uses the Phase 2 schedule. For an adaptive defense use its minimum
    active mass as alpha.
    """
    if h_schedule is None:
        h_schedule = map(default_h_min, _BUDGETS)
    elif isinstance(h_schedule, Mapping):
        by_budget = {int(B): h for B, h in h_schedule.items()}
        h_schedule = [by_budget[B] for B in _BUDGETS]
    alpha = float(alpha)
    schedule = [index(h) for h in h_schedule]
    if len(schedule) != 3 or min(schedule) < 0 or not 0 < alpha <= 1:
        raise ValueError("Expected three nonnegative thresholds and 0 < alpha <= 1")
    cells = []
    for domain in ("ieee118", "kf49", "supply80"):
        for p in _PROBABILITIES:
            law = _law(domain, p, _SIZES)
            for B, h in zip(_BUDGETS, schedule):
                cells.append(_certificate_cell(domain, p, B, pilot_size(B), h, alpha, law))
    keys = ("p_raw_upper", "p_cv_upper", "cvar_99_upper", "activation_probability", "activation_upper")
    maxima = {key: max(cell[key] for cell in cells) for key in keys}
    passed = sum(cell["passed"] for cell in cells)
    return dict(cells=cells, h_schedule=schedule, alpha=alpha, threshold=_LIMIT, maxima=maxima,
                n_passed=passed, n_failed=len(cells) - passed, all_27_below_1_25=passed == 27)


def _replay_stratum(task, B, n0, rng, U, centers, b, k, replays, targets, *,
                    h_min, sign_rule, alpha, alpha_rule, comp_scale):
    """Given H=k, each k-subset of the actual probe positions is equiprobable."""
    squared_errors = np.empty((replays, len(_METRICS)))
    underfilled = np.empty(replays, dtype=bool)
    max_positive = np.empty(replays)
    for i in range(replays):
        arms = _probe_arms(b, n0, rng)
        hit = np.zeros(n0, dtype=bool)
        hit[rng.choice(n0, k, replace=False)] = True
        _, info = _pilot_proposal(arms, hit, b, sign_rule, h_min, alpha, alpha_rule)
        Z, W = draw_subspace_mixture(
            U, centers, info["proposal_weights"], B - n0, rng, comp_scale, info["alpha_eff"]
        )
        result = summarize_stage2(task.evaluate(Z), W, task.gamma, B)
        squared_errors[i] = np.square([getattr(result, name) - targets[name] for name in _METRICS])
        underfilled[i] = result.extra["tail_underfilled"]
        max_positive[i] = result.extra["pos_loss_max_weight"]
    return dict(k=k, mass=float(binom.pmf(k, n0, targets["p_raw"])), alpha_eff=info["alpha_eff"],
                mse=dict(zip(_METRICS, squared_errors.mean(axis=0).tolist())),
                tail_underfilled_rate=float(underfilled.mean()),
                pos_loss_max_weight=float(max_positive.max()),
                mean_pos_loss_max_weight=float(max_positive.mean()))


def run_stratified_null_verification(
    task, B, rng, U_hat, modes, weights, *, h_min=None, n0=None, alpha=0.10,
    alpha_rule="fixed", sign_rule="G_C_global_local_model_averaging", comp_scale=1.15,
    k_values=None, replays_per_k=250,
):
    """Replay active pilot strata on an independent-complement benchmark.

    Only final draws call the simulator. Fallback uses exact nominal risks.
    Unsampled active counts receive the analytical active-state bound,
    including any gaps before the final simulated count. The combined ratios
    still have Monte Carlo noise in the replayed strata. The separate
    analytical bounds do not depend on these outcomes.
    """
    if not getattr(task, "is_exact_null", False):
        raise ValueError("Stratification requires a calibrated exact-null task")
    B, replays = index(B), index(replays_per_k)
    n0 = index(pilot_size(B, n0))
    alpha = float(alpha)
    n = B - n0
    h = default_h_min(B) if h_min is None else index(h_min)
    if h < 0 or replays < 1 or not 0 < alpha <= 1 or alpha_rule not in ("fixed", "adaptive_h"):
        raise ValueError("Invalid threshold, replay count or defensive mixture")
    U = _basis(U_hat)
    if len(U) != task.d:
        raise ValueError("Subspace and task dimensions do not agree")
    normals = task.omc_halfspaces()[0]
    orthogonality = float(np.linalg.norm(normals @ U, ord="fro"))
    if not orthogonality <= 1e-10:
        raise ValueError("Exact-null directions must be orthogonal to the fitted basis")
    truth = task.analytical_truth()
    p = float(truth["p_true"])
    sizes = _SIZES if {n, B}.issubset(_SIZES) else tuple(sorted({n, B}))
    law = _law(task.domain, p, sizes)
    targets = dict(p_raw=p, p_cv=p, cvar_99=float(truth["cvar_99_true"]))
    if not np.isclose(targets["cvar_99"], law.C, atol=1e-10, rtol=0):
        raise ValueError("Task truth disagrees with its calibrated null law")

    # Rank zero always abstains, regardless of the observed pilot count.
    gate = h if U.shape[1] else n0 + 1
    if k_values is None:
        k_values = range(gate, min(n0, max(gate, 6)) + 1)
    counts = sorted({index(k) for k in k_values if k >= gate})
    if counts and counts[-1] > n0:
        raise ValueError("An active hit count cannot exceed the pilot size")
    strata = []
    if counts:
        modes, b = _centers(modes, weights, U.shape[1])
        centers = np.vstack((modes, -modes))
        strata = [
            _replay_stratum(task, B, n0, rng, U, centers, b, k, replays, targets,
                            h_min=h, sign_rule=sign_rule, alpha=alpha, alpha_rule=alpha_rule,
                            comp_scale=comp_scale)
            for k in counts
        ]

    # A fixed lower bound on the defense covers every unobserved history.
    defense = alpha if alpha_rule == "fixed" else 0.10
    cell = _certificate_cell(task.domain, p, B, n0, gate, defense, law)
    analytical = {name: cell[name + "_upper"] for name in _METRICS}
    nominal = p*(1 - p)
    baseline = dict(p_raw=nominal/B, p_cv=nominal/B, cvar_99=law.M[B])
    fallback = dict(p_raw=nominal/n, p_cv=nominal/n, cvar_99=law.M[n])
    fallback_mass = float(binom.cdf(gate - 1, n0, p))
    last = max(counts, default=gate - 1)
    tail_mass = float(binom.sf(last, n0, p))
    gaps = sorted(set(range(gate, last + 1)).difference(counts))
    missing_mass = float(binom.pmf(gaps, n0, p).sum())
    raw, cv = _active_factors(p, defense)
    active = dict(p_raw=raw*nominal/n, p_cv=cv*nominal/n, cvar_99=law.A + law.error + law.tail)
    mse = {
        name: fallback_mass*fallback[name]
        + sum(row["mass"] * row["mse"][name] for row in strata)
        + (tail_mass + missing_mass)*active[name]
        for name in _METRICS
    }
    ratios = {name: mse[name] / baseline[name] for name in _METRICS}
    return dict(
        domain=task.domain, p=p, B=B, n0=n0, n2=n, h_min=h, sign_rule=sign_rule,
        alpha=alpha, alpha_rule=alpha_rule, orthogonality_frob=orthogonality,
        replays_per_k=replays, simulator_calls=n*replays*len(strata),
        strata=strata, nominal_mse=baseline,
        fallback=dict(mass=fallback_mass, mse=fallback),
        remainder=dict(mass=tail_mass + missing_mass, tail_mass=tail_mass,
                       skipped_mass=missing_mass, mse_upper=active),
        mse=mse, ratios=ratios, analytical_upper=analytical,
        within_analytical_bounds=all(ratios[key] <= analytical[key] + 1e-12 for key in _METRICS),
        all_below_1_25=max(ratios.values()) <= _LIMIT,
    )
