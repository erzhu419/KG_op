"""Analytic reference checks without simulated archive or target sweeps."""
from itertools import combinations, product
from math import comb, cosh, exp, gamma, log, sqrt

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import f

from metaprior_var.theory import decode_pair, theorem1, theorem2, walsh_statistics


def test_known_baseline_walsh_statistics():
    X = np.array(list(product([-1., 1.], repeat=3)))
    y = np.arange(1., 9.) / 4
    b, a = .4, 1.5
    signed, energy = walsh_statistics([(X, y, 4)], b)
    plus, minus = [np.exp(-a * (g + y * np.exp(-g))) for g in (b, -b)]
    for idx, (j, k) in enumerate(combinations(range(3), 2)):
        W = X[:, j] * X[:, k] * (plus - minus) / (plus + minus)
        assert abs(W.mean() - signed[idx]) < 1e-14
        assert abs(np.mean([x * z for x, z in combinations(W, 2)]) - energy[idx]) < 1e-14


@pytest.mark.parametrize("r", [2, 4, 32])
def test_information_by_direct_gamma_densities(r):
    n, b, tau = 4, 0.25, 0.0
    a = (r - 1) / 2
    ref = theorem1(n, r, b, tau)

    def integrand(s):
        rates = [a * exp(-b), a * exp(b)]
        p, q = [rate**a * s**(a - 1) * exp(-rate * s) / gamma(a) for rate in rates]
        return 0.5 * (p - q)**2 / (p + q) if p + q else 0.0

    t = quad(integrand, 0, np.inf, epsabs=1e-13, epsrel=1e-13)[0]
    assert abs(t - ref["t"]) < 1e-12
    rho = cosh(b)**(-a)
    assert abs(rho - ref["rho"]) < 1e-14
    assert 1 - rho <= t <= 2 * (1 - rho)
    J = 24 * min(n * t, n * (n - 1) * t**2)
    assert abs(ref["J"] - J) < 1e-11
    assert abs(ref["error_lower"] - max(0, 1 - (J + log(2)) / log(comb(60, 2)))) < 1e-12
    assert ref["error_upper"] == min(1, 1769 * exp(-J / 128))
    assert abs(theorem1(n, r, b, 1)["J"] - 24 * n * t) < 1e-11


def test_weak_signal_information_and_allocation():
    assert theorem1(16, 2, 0.1, 0, d=150)["error_lower"] > 0.91
    assert theorem1(1, 32, 0.45, 0)["J"] == 0
    assert theorem1(1, 32, 0.45, 1)["J"] > 0
    B = 64

    def weak(r):
        return B * (B - r) * (r - 1)**2 / (4 * r**2)

    ref = theorem1(8, 8, 0.25, 0)
    assert ref["weak_information"] == 24 * weak(8)
    assert theorem1(8, 8, 0.25, 1)["weak_information"] == 24 * B * 7 / 16
    r_star = ref["r_star"]
    assert r_star == (sqrt(1 + 8 * B) - 1) / 2
    assert weak(r_star - 0.01) < weak(r_star) > weak(r_star + 0.01)
    assert weak(1) == weak(B) == 0


@pytest.mark.parametrize("tau", [-1.0, 0.0, 0.35, 1.0])
def test_map_against_enumerated_task_signs(tau):
    b = 0.4
    x = np.array(list(product([-1, 1], repeat=4)), dtype=float)
    # Give each polarity a unique maximum even for the degenerate sign laws.
    y = np.exp(b * x[:, 1] * x[:, 3] - 0.12 * x[:, 0] * x[:, 2])
    archive = [(x, y, 4), (x, 1 / y, 2)]

    def marginal(pair):
        phi = x[:, pair[0]] * x[:, pair[1]]
        likelihood = 0.0
        for signs in product([-1, 1], repeat=len(archive)):
            weight = 1.0
            for sign, (_, s, r) in zip(signs, archive):
                h = b * sign * phi
                weight *= (1 + tau * sign) / 2
                weight *= exp(-(r - 1) / 2 * np.sum(h + s * np.exp(-h)))
            likelihood += weight
        return likelihood

    expected = max(combinations(range(4), 2), key=marginal)
    assert decode_pair(archive, b, tau) == expected
    assert decode_pair([(x[5:6], y[5:6], 4)], b, 0) == (0, 1)


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("N,r,b", [(16, 2, 0.05), (28, 4, 0.40)])
def test_sign_bound_and_balanced_f_error(N, r, b, raw):
    k = N * (r if raw else r - 1) / 2
    ref = theorem2(N, r, b, raw)
    assert abs(ref["lower"] - 2 * b * cosh(b)**(-k)) < 1e-14
    assert abs(ref["error"] - f.cdf(exp(-2 * b), k, k)) < 1e-14
