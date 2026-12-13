"""Known-baseline Walsh experiment and balanced sign reversal references."""
from functools import lru_cache
from math import exp, expm1, isfinite, lgamma, log, log1p, sinh, sqrt, tanh
from typing import Sequence

import numpy as np
from scipy.integrate import quad
from scipy.special import betainc, expit

from .archive import Float, Task, pair_scores
from .likelihood import contrast_data


@lru_cache(maxsize=64)
def _gamma_information(r: int, b: float) -> float:
    """Integrate t = E_m[D²] with D = tanh(a(S² sinh(b) - b)).

    Conditional on g = ±b, transform to u = sqrt(a exp(-g) S²).
    Squaring u gives a unit-rate Gamma variate. This substitution removes
    the endpoint singularity at two replications.
    """
    a = (r - 1) / 2
    log_norm = lgamma(a)
    plus, minus = expm1(2 * b) / 2, -expm1(-2 * b) / 2

    def integrand(u: float) -> float:
        x = u * u
        density = exp((r - 2) * log(u) - x - log_norm)
        return density * (tanh(plus * x - a * b)**2 + tanh(minus * x - a * b)**2)

    return quad(integrand, 0, np.inf, epsabs=1e-14, epsrel=1e-13)[0]


def theorem1(n: int, r: int, b: float, tau: float, M: int = 24,
             d: int = 60) -> dict[str, float]:
    """Equal-depth archive information and minimax bounds for all d choose 2 pairs.

    weak_information omits the leading b² (signed) or b⁴ (fair signs).
    Only fair signs have the reported weak-signal interior optimum at budget n*r.
    """
    if n < 1 or r < 2 or M < 1 or d < 3 or not -1 <= tau <= 1 or not isfinite(b) or b < 0:
        raise ValueError("Invalid Theorem 1 experiment")
    P = d * (d - 1) // 2
    a = (r - 1) / 2
    rho = exp(-0.5 * a * log1p(sinh(b)**2))
    t = _gamma_information(r, b)
    J = M * min(n * t, tau**2 * n * t + n * (n - 1) * t**2)
    weak = tau**2 * n * a if tau else n * (n - 1) * a**2
    result = {
        "t": t, "rho": rho, "J": J,
        "error_lower": max(0.0, 1 - (J + log(2)) / log(P)),
        "error_upper": min(1.0, (P - 1) * exp(-J / 128)),
        "weak_information": M * weak,
    }
    if tau == 0:
        result["r_star_weak_random_sign"] = (sqrt(1 + 8 * n * r) - 1) / 2
    return result


def affinity_error_bounds(n: int, t: float, rho: float, tau: float, M: int = 24,
                          d: int = 60) -> dict[str, float]:
    """Supplemental bounds on uniform-prior MAP error, separate from Theorem 1.

    Distinct Walsh pair columns agree half the time. Revealing task signs gives
    affinity A=((1+rho)/2)^(nM), a lower bound after marginalizing signs.
    Averaging binary testing bounds over all pairs gives error >= A²/4.
    For pairwise affinity at most U, integrate sum p_i <= sqrt(max p_i) sum
    sqrt(p_i) and apply Cauchy-Schwarz. MAP success is >= 1/(1+(P-1)U).
    Ties do not affect the uniform-prior average.
    """
    if (n < 1 or M < 1 or d < 3 or not -1 <= tau <= 1
            or not 0 <= t <= 1 or not 0 <= rho <= 1):
        raise ValueError("Invalid affinity experiment")
    P = d * (d - 1) // 2
    A = ((1 + rho) / 2)**(n * M)
    U = A
    if abs(tau) < 1:
        # For one task and supports u,v let F=sum_{i<j} D_i D_j (u_i u_j - v_i v_j).
        # Under p (support u), E[F]=C t²=-E_q[F]. Counting identical, overlapping
        # and disjoint index pairs gives E_p[F²]=E_q[F²]=C t² V. For m=(p+q)/2
        # and delta=(p-q)/(p+q), affinity² <= 1-E_m[delta²] <= 1-C t²/V
        # by Jensen and Cauchy-Schwarz using E_m[F delta]=C t².
        C = n * (n - 1) / 2
        V = 2 + 2 * (n - 2) * t + (n - 2) * (n - 3) * t**2 / 2
        U = (1 - C * t**2 / V)**(M / 2)
    odds = (P - 1) * U
    return {"lower": A**2 / 4, "upper": odds / (1 + odds)}


def walsh_statistics(archive: Sequence[Task], b: float) -> tuple[Float, Float]:
    """Average Theorem 1 signed and U statistics under its known zero baseline."""
    d = np.asarray(archive[0][0]).shape[1]
    pairs = np.triu_indices(d, 1)
    signed = np.zeros(len(pairs[0]))
    support = np.zeros_like(signed)
    for X, y, r in archive:
        X = np.asarray(X, float)
        s, a = contrast_data(y, r)
        D = np.tanh(a * (s * sinh(b) - b))
        signed += ((X.T * D) @ X)[pairs] / len(X)
        support += pair_scores(X, D)
    return signed / len(archive), support / len(archive)


def decode_pair(archive: Sequence[Task], b: float, tau: float) -> tuple[int, int]:
    """Exact uniform-prior MAP pair in Theorem 1's known-zero-baseline model.

    Each source has a single latent sign. Sum site log likelihoods before
    marginalizing that sign. Ties resolve to the lexicographically first pair.
    """
    if not archive or not -1 <= tau <= 1 or not isfinite(b) or b < 0:
        raise ValueError("Expected sources, nonnegative amplitude and |tau| <= 1")
    d = np.asarray(archive[0][0]).shape[1]
    if d < 2:
        raise ValueError("Need at least two coordinates")
    pairs = np.triu_indices(d, 1)
    total = np.zeros(len(pairs[0]))
    for X, S2, r in archive:
        x = np.asarray(X, float)
        s, a = contrast_data(S2, r)
        if x.shape != (s.size, d) or s.ndim != 1 or not np.all(np.abs(x) == 1):
            raise ValueError("Expected sign-cube rows matching the sample variances")
        if not tau and len(x) == 1:
            continue  # All pairs have identical likelihood under a fair sign.
        # Ignore the support-independent part a*S²*cosh(b) in the loss.
        score = ((x.T * (a * (s * sinh(b) - b))) @ x)[pairs]
        if abs(tau) == 1:
            total += tau * score
        else:
            total += np.logaddexp(log1p(tau) + score, log1p(-tau) - score) - log(2)
    best = int(np.argmax(total))
    return int(pairs[0][best]), int(pairs[1][best])


def theorem2(N: int, r: int, b: float, raw: bool = False) -> dict[str, float]:
    """Joint root-risk lower bound and equal-odds balanced sign error."""
    if N < 2 or N % 2 or r < 2 or not isfinite(b) or b < 0:
        raise ValueError("Expected even positive N, r >= 2 and nonnegative amplitude")
    k = N * (r if raw else r - 1) / 2
    # F_{k,k}(x) = I_{x/(1+x)}(k/2,k/2).
    return {
        "lower": 2 * b * exp(-0.5 * k * log1p(sinh(b)**2)),
        "error": float(betainc(k / 2, k / 2, expit(-2 * b))),
    }
