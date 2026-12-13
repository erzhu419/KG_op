"""Numerical checks for docs/theory_proofs_v1.md, independent of the producer.

Depths are per site, budgets are per task and gamma is excess kurtosis
of the *sample variance*. The output kurtosis kappa includes the Gaussian 3.
"""
from __future__ import annotations

from collections.abc import Iterable
from decimal import Decimal, localcontext
from math import (
    ceil, exp, expm1, floor, inf, isfinite, log, log10, log1p, remainder, sinh, sqrt, tanh,
)
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq
from scipy.special import (
    expit, gammainccinv, gammaincinv, roots_hermitenorm, roots_legendre, wrightomega,
)

_Vector = NDArray[np.float64]


def _count(name: str, value: object, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _log_cosh(x: float) -> float:
    """Stable for small and large nonnegative arguments."""
    if x < 20:
        return log1p(2 * sinh(x / 2) ** 2)
    return x - log(2) + log1p(exp(-2 * x))


def _rate(b: float) -> float:
    if not isfinite(b) or b < 0:
        raise ValueError("Expected a finite amplitude b >= 0")
    return _log_cosh(b) / 2


def _information(x: float) -> float:
    return -log1p(0.5 * expm1(-x))


def fixed_signal_exponent(r: float, b: float) -> float:
    """Theorem 1C MAP error exponent per call at real depth r >= 2."""
    if not isfinite(r) or r < 2:
        raise ValueError("Expected finite depth r >= 2")
    return _information(_rate(b) * (r - 1)) / r


def _prefer_deeper(lo: int, hi: int, b: float, k: float) -> bool:
    """Recompute near ties from the input amplitude, before rounding log cosh."""
    if lo == hi:
        return False
    if k:
        x = k * (lo - 1)
        # For x >= 2, (x+k)/(1+exp(x)) <= 2x/(1+exp(x)) < information(x).
        # The exponent is already decreasing, even for b too large to exponentiate.
        if x >= 2:
            return False
        difference = _information(k * (hi - 1)) / hi - _information(x) / lo
        if abs(difference) >= 1e-11:
            return difference > 0
    with localcontext() as ctx:
        # Allow for both O(b²) offsets from unity in log(cosh) and g_b.
        ctx.prec = max(120, int(4 * abs(log10(b))) + 100)
        half = Decimal.from_float(float(b)) / 2
        cosh_m1 = (half.exp() - (-half).exp())**2 / 2
        rate = (1 + cosh_m1).ln() / 2

        def exponent(r: int) -> Decimal:
            exp_m1 = (-rate * (r - 1)).exp() - 1
            return -(1 + exp_m1 / 2).ln() / r

        return exponent(hi) > exponent(lo)


def fixed_signal_optimum(b: float, grid: Iterable[int] | None = None) -> dict[str, float]:
    """Return continuous and integer maximizing depths and their exponents.

    With no grid, compare the adjacent integers by strict unimodality.
    Supply allowable depths (e.g. divisors of B) to restrict the integer
    problem. Equal computed values favor the smaller integer. Integer
    comparisons retain precision even if the returned binary64 exponents
    underflow to zero or the continuous depth overflows to infinity.
    """
    k = _rate(b)
    if b == 0:
        raise ValueError("Positive b is required")

    def derivative_sign(x: float) -> float:
        # x = k(r-1). Separate the two O(x) terms for weak signals.
        if x < 1:
            y = x / 2
            return k * expit(-x) - (y * tanh(y) - _log_cosh(y))
        return (x + k) * expit(-x) - _information(x)

    weak_signal = b < 1e-10
    if weak_signal:
        # Expanding the root gives x = 2 sqrt(k) - k + O(k**1.5),
        # hence r = 4/b + O(b), even if k underflows in binary64.
        continuous = 4. / float(b)
    elif derivative_sign(k) <= 0:
        continuous = 2.0
    else:
        # Solve in units sqrt(k) so the root stays well scaled as b -> 0.
        scale = sqrt(k)
        upper = max(4.0, 2 * scale)
        while derivative_sign(upper * scale) > 0:
            upper *= 2
        root = brentq(lambda y: derivative_sign(y * scale), scale, upper, xtol=1e-14)
        continuous = 1 + root / scale

    if grid is not None:
        depths = sorted({_count("grid depth", r, 2) for r in grid})
        if not depths:
            raise ValueError("Empty depth grid")
    elif weak_signal:
        # Keep both integer candidates when binary64 spacing exceeds one.
        num, den = float(b).as_integer_ratio()
        lower = 4 * den // num
        depths = [lower, lower + 1]
    else:
        depths = [floor(continuous), ceil(continuous)]
    integer = depths[0]
    for candidate in depths[1:]:
        if not _prefer_deeper(integer, candidate, b, k):
            break  # The remaining grid points are farther down the decreasing branch.
        integer = candidate
    return dict(continuous=continuous, integer=integer,
                continuous_exponent=fixed_signal_exponent(continuous, b) if k else 0.,
                integer_exponent=fixed_signal_exponent(integer, b) if k else 0.)


def fixed_signal_map_bounds(n: int, r: int, b: float, M: int, D: int) -> dict[str, float]:
    """Bounds for both MAP errors, averaged over designs and the uniform prior.

    The lower bound uses all unordered pairs. Log values preserve the
    untruncated bounds even if probabilities underflow or the union bound
    exceeds one.
    """
    n, r = _count("n", n), _count("r", r, 2)
    M, D = _count("M", M), _count("D", D, 2)
    T = n * (r - 1) / 2
    info = _information(_rate(b) * (r - 1))
    log_lower = log1p(-1 / D) - n * M * info - sqrt(2 * n * M * expm1(info))
    log_upper = log(D - 1) + M * (log(2) + 1 / 8 + log1p(2 * b * sqrt(T)) - n * info)
    return dict(A0=exp(-info), lower=exp(log_lower), upper=exp(min(0., log_upper)),
                log_lower=log_lower, log_upper=log_upper)


def _variance(r: int, kappa: float) -> float:
    if not isfinite(kappa) or kappa <= 1:
        raise ValueError("Expected finite output kurtosis kappa > 1")
    return (kappa - 1 + 2 / (r - 1)) / r


def moment_score_snr(n: int, r: int, b: float, kappa: float, gamma: float) -> dict[str, float]:
    """Squared alternative mean divided by null variance for one task.

    'normalized' divides out B² sinh⁴(b) / (2 (kappa-1)²) analytically,
    with its continuous extension at b = 0. A zero score at n = 1 has
    undefined SNR.
    """
    n, r = _count("n", n, 2), _count("r", r, 2)
    V = _variance(r, kappa)
    if not isfinite(gamma) or gamma < -2 or not isfinite(b) or b < 0:
        raise ValueError("Expected finite gamma >= -2 and b >= 0")
    q = 1 / n
    A = 1 - 2 * q + 2 * q**2
    D = 1 - 2 * q + 3 * q**2 + gamma * q**2 * (2 - 3 * q)
    ratio = A**2 / D
    snr = n * (n - 1) / 2 * (sinh(b)**2 / V)**2 * ratio
    normalized = (1 - q) * ratio * ((kappa - 1) / (r * V))**2
    return dict(A_n=A, D_n=D, V=V, snr=snr, normalized=normalized)


def moment_score_optimum(B: int, kappa: float) -> float:
    """Leading large-budget depth, before grid or feasibility constraints."""
    B = _count("B", B)
    if not isfinite(kappa) or kappa <= 1:
        raise ValueError("Expected finite output kurtosis kappa > 1")
    return sqrt(4 * B / (3 * (kappa - 1)))


def _gamma_rule(a: float) -> tuple[_Vector, _Vector]:
    """Integrate R ~ Gamma(a, a) on a log scale, including a = 1/2."""
    x, weights = roots_legendre(160)
    lo = log(gammaincinv(a, 1e-16))
    hi = log(gammainccinv(a + 1, 1e-16))
    log_r = lo + (hi - lo) * (x + 1) / 2 - log(a)
    # Density times the Jacobian, divided by its maximum.
    return np.exp(log_r), weights * np.exp(a * (log_r - np.expm1(log_r)))


def _sample_variances(r: int, kappa: float) -> _Vector:
    """Seeded Monte Carlo under the uniform or Laplace reference law."""
    rng = np.random.default_rng(20261213)
    # Limit memory for unusually deep designs by accumulating batches.
    samples = np.empty(16384)
    batch = max(1, 1_000_000 // r)
    for start in range(0, samples.size, batch):
        block = samples[start:start + batch]
        shape = (block.size, r)
        if kappa == 1.8:
            draws = rng.uniform(-sqrt(3), sqrt(3), shape)
        else:
            draws = rng.laplace(0, 1 / sqrt(2), shape)
        block[:] = draws.var(axis=1, ddof=1)
    return samples


def _solve_bias(a: float, t: float, R: _Vector, weights: _Vector) -> tuple[float, float]:
    if (R.ndim != 1 or not R.size or not np.all(np.isfinite(R) & (R > 0))
            or weights.shape != R.shape or not np.all(np.isfinite(weights) & (weights >= 0))
            or not np.any(weights > 0)):
        raise ValueError("Expected positive R and nonnegative weights with positive mass")
    if t == 0:
        return 0., 0.
    weights = weights / weights.max()
    weights = weights / weights.sum()
    R = R / np.sum(weights * R)
    z, wz = roots_hermitenorm(64 if R.size < 1024 else 16)
    mass = np.outer(wz / wz.sum(), weights)
    offset = t * a + sqrt(t) * z[:, None]
    log_arg = log(t) + log(a) + offset + np.log(R)
    # Integrate the leading lognormal term exactly when it is well scaled.
    # The remaining expectation is O(t), even before summing over Z.
    baseline = mass * R * np.exp(offset) if a * t < .1 else None

    # Solve for u = c/t so absolute root tolerances remain meaningful as
    # t tends to zero. Scale the small-t score by t for the same reason.
    def score(u: float) -> float:
        c = t * u
        tw = wrightomega(log_arg - c)
        if baseline is not None and abs(c) < 1:
            residual = np.sum(baseline * (np.expm1(-tw) / t))
            return a * (expm1((a + .5 - u) * t) / t + exp(-c) * float(residual))
        return float(np.sum(mass * (tw / t - a))) / t

    left, right = -1., 1.
    while score(left) < 0:
        left *= 2
    while score(right) > 0:
        right *= 2
    raw = t * brentq(score, left, right, xtol=1e-25)
    tw = wrightomega(log_arg - raw)
    curvature = mass * tw / (1 + tw)
    update = t / 2 * (np.sum(curvature / (1 + tw)) / curvature.sum())
    return raw, float(raw + update)


def nongaussian_prop1_bias(
    r: int, t: float, kappa: float, *, R: ArrayLike | None = None,
    weights: ArrayLike | None = None,
) -> dict[str, float | str | None]:
    """First-order shifts and a Wright-Omega population score calculation.

    The two first-order values include t and assume the specified output
    kurtosis. For numerical shifts pass positive sample-variance nodes R
    (or empirical draws), rescaled internally to weighted unit mean. Their
    higher moments matter. Without nodes the illustrative output laws for
    kappa = 3, 1.8, 6 are Gaussian (quadrature), uniform and Laplace (seeded
    Monte Carlo), respectively. Other kurtoses give only first-order values.
    The law field identifies which calculation was performed. The numerical
    corrected shift subtracts O(t) terms and loses relative precision when
    the remainder approaches machine epsilon times t.
    """
    r = _count("r", r, 2)
    if not isfinite(t) or t < 0:
        raise ValueError("Expected finite t >= 0")
    a = (r - 1) / 2
    V = _variance(r, kappa)
    if R is None and weights is not None:
        raise ValueError("Weights require variance nodes R")
    if R is not None:
        law = "supplied"
    elif kappa == 3:
        law = "gaussian"
        R, weights = _gamma_rule(a)
    elif kappa in (1.8, 6):
        law = "uniform" if kappa == 1.8 else "laplace"
        R = _sample_variances(r, kappa)
    else:
        law = "unspecified"
    raw = corrected = None
    if R is not None:
        nodes = np.asarray(R, dtype=float)
        probs = np.ones_like(nodes) if weights is None else np.asarray(weights, dtype=float)
        raw, corrected = _solve_bias(a, t, nodes, probs)
    return dict(raw_first_order=(0.5 - a * V) * t,
                corrected_first_order=-a * (kappa - 3) * t / r,
                raw=raw, corrected=corrected, law=law)


def _upper_tail_atoms(values: _Vector, probabilities: _Vector, alpha: float) -> tuple[_Vector, _Vector]:
    """Losses and normalized weights in the worst 1-alpha mass, splitting the boundary atom."""
    order = np.argsort(values)[::-1]
    cumulative = np.minimum(np.cumsum(probabilities[order]), 1 - alpha)
    mass = np.diff(cumulative, prepend=0.)
    keep = mass > 0
    return values[order[keep]], mass[keep] / (1 - alpha)


def tail_reversal_counterexample() -> dict[str, dict[str, float]]:
    """Population moments and upper-tail CVaR of the two discrete losses."""
    def summary(lo: float, hi: float, prob_hi: float) -> dict[str, float]:
        x = np.array([lo, hi])
        prob = np.array([1 - prob_hi, prob_hi])
        mean = float(x @ prob)
        losses, weights = _upper_tail_atoms(x, prob, .95)
        return dict(mean=mean, sd=sqrt((x - mean)**2 @ prob),
                    cvar_95=float(losses @ weights))

    return {"A": summary(99., 101., .5),
            "B": summary(99.9 - 1 / sqrt(19), 99.9 + sqrt(19), .05)}


def location_cancellation_check(
    mu: ArrayLike, g: ArrayLike, residuals: ArrayLike, shift_c: float, alpha: float = .95,
) -> float:
    """Maximum absolute score change after recalibration with a common shift.

    residuals are already standardized out of fold. mu and g are the final
    menu means and log variances, broadcastable to the same shape.
    """
    mu, g = np.broadcast_arrays(np.asarray(mu, float), np.asarray(g, float))
    z = np.asarray(residuals, float).ravel()
    if (not 0 <= alpha < 1 or not isfinite(shift_c) or not mu.size or not z.size
            or not all(np.isfinite(x).all() for x in (mu, g, z))):
        raise ValueError("Expected finite nonempty data, finite shift and 0 <= alpha < 1")
    # A positive rescaling preserves the tail membership. Exclude zero-weight
    # atoms first so a huge negative outlier cannot underflow the entire tail.
    z, weights = _upper_tail_atoms(z, np.full(z.size, 1 / z.size), alpha)
    scale = float(np.max(np.abs(z)))
    if scale == 0:
        return 0.
    z = z / scale

    def scores(c: float) -> _Vector:
        # In log space write c/2 = k log(2) + h. Positive homogeneity
        # cancels 2**(-k) against 2**k exactly. Recompute the empirical
        # tail after applying the bounded residual scale, even for |c| >> 1.
        h = remainder(c / 2, log(2))
        q = float(weights @ (z * exp(-h)))
        if q == 0:
            return mu
        # Restore the residual scale by homogeneity. Either factor of
        # q_hat * exp(g/2) may be out of range before multiplication.
        log_magnitude = (log(scale) + g / 2) + (log(abs(q)) + h)
        return mu + np.copysign(np.exp(log_magnitude), q)

    return float(np.max(np.abs(scores(shift_c) - scores(0.))))


def archive_breakeven_budget(M: int, B_s: int, B_t: int, H: int | float) -> dict[str, int]:
    """Direct calls per deployment, allowing H = infinity for a sunk archive."""
    M = _count("M", M)
    B_s, B_t = _count("B_s", B_s, 0), _count("B_t", B_t, 0)
    share = 0 if H == inf else M * B_s // _count("H", H)
    return dict(advance=B_t + share, delayed=B_t)
