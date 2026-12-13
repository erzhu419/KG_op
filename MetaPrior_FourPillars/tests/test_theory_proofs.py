"""Deterministic checks for the archive design and decision results."""
from fractions import Fraction
from itertools import combinations, product
from math import comb, cosh, exp, expm1, gamma, isqrt, log, prod, sinh, sqrt

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import betainc, logsumexp, roots_laguerre, wrightomega
from scipy.stats import f, norm

from metaprior_mmlib.theory_ext import (
    archive_breakeven_budget,
    exact_rational_lemma4_table,
    exact_rational_sample_variance_moments,
    fixed_signal_exponent,
    fixed_signal_map_bounds,
    fixed_signal_optimum,
    location_cancellation_check,
    moment_score_optimum,
    moment_score_snr,
    nongaussian_prop1_bias,
    tail_reversal_counterexample,
    theorem3_acquisition_bounds,
    two_world_minimax_regret,
)
from metaprior_var.theory import proposition1_bias, scale_invariant_info


def _invariant_factor(h, q, u):
    numerator = 1 - 2*q + 2*q**2 + u*(2 + 2*q - 6*q**2) + u**2
    return (1-h)**2 * (1-q) * numerator / ((1+u)*(1+2*u)*(1+3*u))


@pytest.mark.parametrize("n,r", [(2, 2), (3, 4), (5, 2), (17, 11), (64, 16)])
def test_weak_identity_from_dirichlet_moments(n, r):
    # Square the mixed second derivative directly in the Dirichlet moment basis.
    a, B = Fraction(r-1, 2), n*r
    T = n*a

    def rising(x, k):
        return prod(x+j for j in range(k))

    terms = {(0, 0): a*a, (1, 0): -a*T, (0, 1): -a*T, (1, 1): T*(T+1)}
    moment = sum(
        x*y*rising(a, i+k)*rising(a, j+l)/rising(T, i+j+k+l)
        for (i, j), x in terms.items() for (k, l), y in terms.items()
    )
    factor = _invariant_factor(Fraction(1, r), Fraction(1, n), 1/T)
    assert 4*n*(n-1)*moment / B**2 == factor
    assert scale_invariant_info(n, r, 0)["E_c12_sq"] == pytest.approx(float(moment))


def test_weak_hellinger_deficits_by_direct_sign_mixture_quadrature():
    # At n=2 the two classes (+,+) and (+,-) differ with probability 1/2.
    # At r=3 the null laws are independent exponentials or one uniform fraction.
    x, w = roots_laguerre(32)

    def coefficients(b):
        def known(v):
            return sum(np.exp(-s*b*(1+v) - x[:, None]*expm1(-s*b)
                              - x[None, :]*expm1(-s*b*v)) for s in (-1, 1))/2

        def invariant(p):
            lr = sum((p*exp(s*b)+(1-p)*exp(-s*b))**(-2) for s in (-1, 1))/2
            return 2*((sqrt(lr)-1)/b**2)**2

        # Multiply the half squared root difference by 1/2 and then by 8/b⁴.
        full = 2*((np.sqrt(known(1))-np.sqrt(known(-1)))/b**2)**2
        return np.array([w @ full @ w, quad(invariant, 0, 1)[0]])

    estimate = (4*coefficients(.0025)-coefficients(.005))/3
    info = scale_invariant_info(2, 3, 0)
    assert estimate == pytest.approx([info["F_known"], info["F_inv"]], abs=5e-8)


@pytest.mark.parametrize("changed", [0, 1, 2, 4])
def test_balanced_column_aliasing_by_fourth_moments(changed):
    n, a = 8, 1.5
    T = n*a
    v = np.repeat([1, -1], n//2)
    w = np.roll(v, changed)
    contrast = np.outer(v, v) - np.outer(w, w)
    fourth = 0.
    for i, j, k, l in product(range(n), repeat=4):
        counts = np.bincount([i, j, k, l])
        numerator = prod(a+m for count in counts for m in range(count))
        fourth += contrast[i, j] * contrast[k, l] * numerator
    rho = v @ w / n
    # The unnormalized Gamma observations and the proportions give
    # different coefficients, even for a fixed pair of balanced columns.
    known = fourth/4
    invariant = (T*(T+1)/2)**2 * fourth / prod(T+m for m in range(4))
    assert known == pytest.approx(T**2*(1-rho**2))
    assert invariant == pytest.approx(
        T**3*(T+1)*(1-rho**2) / ((T+2)*(T+3))
    )
    if abs(rho) < 1:
        assert invariant < known


def test_uniform_weak_expansion_and_localized_optima():
    c = np.linspace(.25, 2.25, 8001)
    for root_B in (40, 400, 4000):
        h, q = 1/(c*root_B), c/root_B
        u = 2/(root_B**2 * (1-h))
        inv = _invariant_factor(h, q, u)
        known = (1-h)**2 * (1-q)
        assert np.all(inv <= known)
        for factor, slope in ((inv, 3), (known, 1)):
            residual = factor - 1 + (2/c + slope*c)/root_B
            assert np.max(abs(residual))*root_B**2 < 21
            assert abs(c[factor.argmax()] - sqrt(2/slope)) < 1/root_B + .00025


@pytest.mark.parametrize("b,optimum", [(.25, 16.1667), (.4, 10.2566), (8., 2.)])
def test_fixed_signal_unimodality_and_integer_grid(b, optimum):
    result = fixed_signal_optimum(b)
    r = result["continuous"]
    assert r == pytest.approx(optimum, abs=5e-5)
    c = log(cosh(b))/2
    derivative_numerator = r*c/(1+exp(c*(r-1))) - r*fixed_signal_exponent(r, b)
    if r == 2:
        assert derivative_numerator < 0
    else:
        assert abs(derivative_numerator) < 1e-11
    for grid, solution in [(range(2, 64), result),
                           ([2, 4, 8, 32], fixed_signal_optimum(b, grid=[2, 4, 8, 32]))]:
        assert solution["integer"] == max(grid, key=lambda k: fixed_signal_exponent(k, b))


def test_weak_and_strong_signal_numerical_boundaries():
    # Naive cosh(b) rounds to one in the first case and overflows in the second.
    assert fixed_signal_exponent(2, 1e-9) == pytest.approx(1e-18/16, rel=1e-12, abs=0)
    assert fixed_signal_exponent(2, 1000.) == pytest.approx(log(2)/2)
    assert fixed_signal_optimum(1000.)["integer"] == 2
    for D in (2, 3, 10):
        # At zero signal the all-pairs factor attains the uniform guessing error.
        assert fixed_signal_map_bounds(4, 8, 0., 2, D)["lower"] == pytest.approx(1-1/D)


def test_integer_optimum_when_adjacent_exponents_round_together():
    # Compute the objective independently at high precision. The gap is
    # smaller than one binary64 ulp even though the optimum is unique.
    from decimal import Decimal, localcontext

    with localcontext() as ctx:
        ctx.prec = 60
        b = Decimal("0.000001")
        k = ((b.exp() + (-b).exp())/2).ln()/2

        def objective(r):
            return (2/(1+(-k*(r-1)).exp())).ln()/r

        depths = range(3_999_998, 4_000_003)
        optimum = max(depths, key=objective)
        assert fixed_signal_optimum(float(b))["integer"] == optimum
        assert fixed_signal_optimum(float(b), depths)["integer"] == optimum


@pytest.mark.parametrize("b", [6e-50, 1e-200])
def test_fixed_signal_grid_when_cosh_rounds_to_unity(b):
    assert fixed_signal_optimum(b, [2, 3])["integer"] == 3
    # At these amplitudes the O(b) correction to 4/b is negligible, but
    # rounding the continuous depth to binary64 would discard integer bits.
    assert fixed_signal_optimum(b)["integer"] == round(4 / Fraction(b))


def test_fixed_signal_integer_winner_on_both_sides_of_binary64_tie():
    b = 1.4462429780959922  # g(4)-g(3) is about -7.11e-19.
    assert fixed_signal_optimum(b)["integer"] == 3
    assert fixed_signal_optimum(np.nextafter(b, 0.))["integer"] == 4
    assert fixed_signal_optimum(b, [2, 3, 4, 5])["integer"] == 3
    assert fixed_signal_optimum(np.nextafter(b, 0.), [2, 3, 4, 5])["integer"] == 4


@pytest.mark.parametrize("r,b", [(2, .1), (4, .4), (11, 1.2)])
def test_unitary_affinity_and_tilted_log_ratio_second_moment(r, b):
    a = (r-1)/2
    A0 = (1+cosh(b)**(-a))/2

    def root_density(s, g):
        rate = a*exp(-g)
        return sqrt(rate**a/gamma(a)) * s**((a-1)/2) * exp(-rate*s/2)

    def h(s):
        return (root_density(s, b) + root_density(s, -b))/2

    # The change s = x² also covers the singular density for r = 2.
    for z in (-2*b, -.1, 0., .1, 2*b):
        rho = quad(lambda x: 2*x*h(x*x)*exp(-z/2)*h(exp(-z)*x*x), 0, np.inf,
                   epsabs=1e-12, epsrel=1e-12)[0]
        assert rho <= A0 + 1e-12
        if z == 0:
            assert rho == pytest.approx(A0, abs=1e-12)

    # Equal columns have zero log ratio. Two opposite pairs have mass 1/4 each.
    def integrand(x):
        s = x*x
        llr = 2*a*(s*sinh(b)-b)
        return 2*x*root_density(s, b)*root_density(s, -b)*llr**2

    second = quad(integrand, 0, np.inf, epsabs=1e-12)[0]/(2*A0)
    assert 0 < second <= 8*(1/A0-1)


@pytest.mark.parametrize("T,b", [(.5, .25), (8, .4), (500, 1.)])
def test_conditional_total_integral_at_extremes_and_interior(T, b):
    limit = 2*b + 1/sqrt(T)
    for delta in (-2*b, -.7*b, 0, 2*b):
        mass = quad(lambda z: cosh((z-delta)/2)**(-T), -limit, limit,
                    points=[delta], epsabs=1e-12)[0]
        assert mass >= 2*exp(-1/8)/sqrt(T)


@pytest.mark.parametrize("n,r,b,M,D", [(1, 2, .3, 1, 3), (16, 9, .9, 2, 2),
                                       (120, 7, .4, 5, 10), (100000, 5, .25, 1, 4)])
def test_fixed_signal_bounds_include_all_constants(n, r, b, M, D):
    bounds = fixed_signal_map_bounds(n, r, b, M, D)
    a = (r-1)/2
    A0 = (1+cosh(b)**(-a))/2
    lower = n*M*log(A0) - sqrt(2*n*M*(1/A0-1)) + log((D-1)/D)
    upper = log(D-1) + M*(log(2) + 1/8 + log(1+2*b*sqrt(n*a)) + n*log(A0))
    assert bounds["A0"] == pytest.approx(A0)
    assert bounds["log_lower"] == pytest.approx(lower)
    assert bounds["log_upper"] == pytest.approx(upper)
    assert bounds["lower"] == pytest.approx(exp(lower))
    assert bounds["upper"] == pytest.approx(min(1., exp(upper)))
    assert 0 <= bounds["lower"] <= bounds["upper"] <= 1
    assert -upper <= fixed_signal_exponent(r, b)*M*n*r <= -lower


def test_seeded_exact_map_with_known_and_removed_scale():
    # Draw all three Walsh pairs jointly, retaining the common task polarity.
    rng = np.random.default_rng(461)
    size, n, r, b = 16000, 10, 10, .9
    a = (r-1)/2
    x = rng.choice([-1, 1], (size, 3, n))
    v = x*np.roll(x, 1, axis=1)
    labels = rng.integers(3, size=size)
    signs = rng.choice([-1, 1], (size, 1))
    y = rng.gamma(a, 1/a, (size, n))*np.exp(signs*b*v[np.arange(size), labels])
    bounds = fixed_signal_map_bounds(n, r, b, 1, 3)
    assert bounds["upper"] < 1-1/3
    for invariant in (False, True):
        components = []
        for sign in (-1, 1):
            levels = sign*b*v
            total = (y[:, None, :]*np.exp(-levels)).sum(axis=2)
            # Support-independent terms cancel in both posterior normalizations.
            loss = n*np.log(total) if invariant else total
            components.append(-a*(levels.sum(axis=2)+loss))
        scores = np.logaddexp(*components)
        errors = scores.argmax(axis=1) != labels
        conditional = 1-np.exp(scores.max(axis=1)-logsumexp(scores, axis=1))
        se = sqrt(np.mean(conditional*(1-conditional))/size)
        assert abs(errors.mean()-conditional.mean()) < 5*se
        assert bounds["lower"] < errors.mean() < bounds["upper"]


def test_conditional_design_fixed_sign_rates_on_nested_walsh_rows():
    # Evaluate the full product exactly from sign counts, with no sampled responses.
    b = .4
    rng = np.random.default_rng(10391)
    x = 2*rng.integers(2, size=(2**18, 4), dtype=np.int8)-1
    v, w = x[:, 0]*x[:, 1], x[:, 2]*x[:, 3]
    offsets = b*np.array([-1, 0, 1])

    def rates(weights, r):
        def rate(z):
            return (r-1)/(2*r) * (weights @ np.log(np.cosh(z/2+offsets)))

        # Minimize the negative log product over the scale shift in Appendix A.
        z_star = brentq(lambda z: weights @ np.tanh(z/2+offsets), -2*b-1, 2*b+1)
        return np.array([rate(0), rate(z_star)])

    previous = 0
    for r in (2, 4, 8, 16, 32):
        limit = (r-1)/(4*r)*log(cosh(b))
        assert limit > previous
        previous = limit
        assert rates(np.array([.25, .5, .25]), r) == pytest.approx([limit]*2, abs=1e-15)
        for eps, eps_prime in product((-1, 1), repeat=2):
            orientation = (eps_prime*w-eps*v)//2
            for n in (256, 4096, 2**18):
                counts = np.bincount(1+orientation[:n], minlength=3)
                known, optimized = rates(counts/n, r)
                assert known == pytest.approx(
                    (r-1)/(2*r) * (counts[0]+counts[2])/n * log(cosh(b)), abs=1e-15
                )
                assert optimized <= known + 1e-15
                # Both rates converge as the two mismatch frequencies approach 1/4.
                assert max(abs(known-limit), abs(optimized-limit)) < 3*limit/sqrt(n)


@pytest.mark.parametrize("n", [4, 5])
@pytest.mark.parametrize("kappa,V", [(3., .5), (6., 1.1)])
def test_exact_centered_score_over_every_sign_and_noise_vector(n, kappa, V):
    # Two-point positive noise with the required variance, skew and nonzero excess.
    r, b, scale, p = 5, .4, 1.7, 1/8
    excess = 1/(p*(1-p))-6
    bits = np.array(list(product([0, 1], repeat=n)))
    signs = 2*bits-1
    R = 1 + sqrt(V/(p*(1-p)))*(bits-p)
    masses = np.prod(np.where(bits, p, 1-p), axis=1)

    def moments(signal):
        y = scale*np.exp(signal*signs[:, None, :])*R[None, :, :]
        py = y - y.mean(axis=2, keepdims=True)
        z = signs[:, None, :]*py
        score = sum(z[:, :, i]*z[:, :, j] for i, j in combinations(range(n), 2))
        return (score @ masses).mean(), ((score**2) @ masses).mean()

    null, variance = moments(0)
    mean, _ = moments(b)
    out = moment_score_snr(n, r, b, kappa, excess)
    assert abs(null) < 1e-14
    assert out["V"] == pytest.approx(V)
    assert out["A_n"] == pytest.approx(mean/(scale**2*comb(n, 2)*sinh(b)**2))
    assert out["D_n"] == pytest.approx(variance/(scale**4*comb(n, 2)*V**2))
    assert out["snr"] == pytest.approx(mean**2/variance)


@pytest.mark.parametrize("kappa,base", [(3., 6), (1.8, 15), (6., 15)])
def test_moment_allocation_on_admissible_depths(kappa, base):
    # These budget subsequences include the limiting depth as a divisor.
    b = .35
    for m in (10, 100, 1000):
        B = base*m*m
        depths = {r for j in range(1, isqrt(B)+1) if B % j == 0
                  for r in (j, B//j) if 2 <= r <= B//2}
        # A common bounded gamma sequence isolates the dependence on kappa.
        results = {r: moment_score_snr(B//r, r, b, kappa, 12/(r-1)) for r in depths}
        best = max(results, key=lambda r: results[r]["snr"])
        assert moment_score_optimum(B, kappa) == pytest.approx(sqrt(4*B/(3*(kappa-1))))
        assert best == pytest.approx(moment_score_optimum(B, kappa))
        leading = B**2*sinh(b)**4/(2*(kappa-1)**2)
        normalized = results[best]["snr"]/leading
        assert results[best]["normalized"] == pytest.approx(normalized)
        assert abs(normalized - 1 + 3*best/B + 4/((kappa-1)*best))*B < 30


@pytest.mark.parametrize("r", [2, 3, 5])
def test_variance_convolution_matches_exact_asymmetric_enumeration(r):
    # Centered, variance one, with nonzero odd moments. Repeated observations
    # can give R = 0, which is allowed in Lemma 4.
    law = {-2: Fraction(1, 6), 0: Fraction(1, 2), 1: Fraction(1, 3)}
    raw = [sum(p*x**k for x, p in law.items()) for k in range(9)]
    second = fourth = Fraction(0)
    for sample in product(law, repeat=r):
        mass = prod(law[x] for x in sample)
        mean = Fraction(sum(sample), r)
        ratio = sum((x-mean)**2 for x in sample)/(r-1)
        second += mass*(ratio-1)**2
        fourth += mass*(ratio-1)**4
    V, excess = exact_rational_sample_variance_moments(raw, r)
    assert isinstance(V, Fraction) and isinstance(excess, Fraction)
    assert (V, excess) == (second, fourth/second**2-3)


def test_lemma4_exact_rational_grid_and_winners():
    table = exact_rational_lemma4_table()
    budgets, depths = (64, 128, 256), (2, 4, 8, 16, 32)
    laplace_excess = [Fraction(2379, 49), Fraction(12755, 578), Fraction(412941, 38332),
                      Fraction(253147, 47432), Fraction(32491749, 12225904)]
    for name, raw, winners in [
        ("Gaussian", (1, 0, 1, 0, 3, 0, 15, 0, 105), (8, 8, 16)),
        ("Laplace", (1, 0, 1, 0, 6, 0, 90, 0, 2520), (4, 8, 8)),
    ]:
        kappa = raw[4]
        assert set(table[name]) == set(budgets)
        for B, winner in zip(budgets, winners):
            row = table[name][B]
            scores = row["scores"]
            assert set(scores) == set(row["scores_float"]) == set(depths)
            assert row["winner"] == max(scores, key=scores.get) == winner
            for r, laplace_gamma in zip(depths, laplace_excess):
                V, excess = exact_rational_sample_variance_moments(list(map(Fraction, raw)), r)
                assert V == (kappa-1+Fraction(2, r-1))/r
                assert excess == (Fraction(12, r-1) if kappa == 3 else laplace_gamma)
                # Reconstruct (11) at unit scale after removing sinh² b from
                # the mean, then normalize the squared ratio as in (14).
                n = B//r
                mean = comb(n, 2)*Fraction((n-1)**2+1, n**2)
                D_n = Fraction((n-1)**2+2, n**2) + excess*Fraction(2*n-3, n**3)
                variance = comb(n, 2)*V**2*D_n
                assert isinstance(scores[r], Fraction)
                assert scores[r] == mean**2/variance * 2*(kappa-1)**2/B**2
                assert row["scores_float"][r] == float(scores[r])
                snr = moment_score_snr(n, r, .4, kappa, float(excess))
                assert snr["normalized"] == pytest.approx(float(scores[r]), rel=2e-15)

    laplace = table["Laplace"][128]["scores"]
    assert laplace[4] == Fraction(1613742975, 2379481984)
    assert laplace[8] == Fraction(1642412625, 2419153808)
    assert [round(float(laplace[r]), 6) for r in (4, 8)] == [.678191, .678920]


def test_lemma4_grid_requires_integer_depths_and_two_sites():
    table = exact_rational_lemma4_table((30,), (30, 7, 5, 3))
    assert set(table["Gaussian"][30]["scores"]) == {3, 5}
    for budgets, depths in [((), (2,)), ((16,), ()), ((17,), (2, 17)), ((10,), (1, 2))]:
        with pytest.raises(ValueError):
            exact_rational_lemma4_table(budgets, depths)
    raw = list(map(Fraction, [1, 0, 1, 0, 3, 0, 15, 0, 105]))
    for k, value in [(0, 0), (1, 1), (2, 2), (4, 1)]:
        with pytest.raises(ValueError):
            exact_rational_sample_variance_moments(raw[:k]+[Fraction(value)]+raw[k+1:], 3)
    for moments, r in [(raw[:-1], 3), (raw, 1), (raw, 2.5)]:
        with pytest.raises(ValueError):
            exact_rational_sample_variance_moments(moments, r)


def test_lemma4_large_budget_keeps_exact_finite_score():
    B = 10**155
    n = B // 2
    row = exact_rational_lemma4_table(budgets=(B,), depths=(2,))["Gaussian"][B]
    # Clear denominators in (14) at r=2 and gamma_R=12. The correction
    # to 1/4 is nonzero in rational arithmetic even at this budget.
    expected = Fraction((n-1)*((n-1)**2+1)**2, 4*n**2*(n**3-2*n**2+27*n-36))
    assert row["scores"][2] == expected < Fraction(1, 4)
    assert row["scores_float"][2] == float(expected) == .25
    assert moment_score_snr(n, 2, 0., 3., 12.)["snr"] == 0


@pytest.mark.parametrize("moments", [
    (1, 0, 1, 0, 3, 0, 0, 0, 0),
    (1, 0, 1, 0, 3, 0, 15, 0, 74),  # m4*m8 < m6²
    (1, 0, 1, 0, 3, 0, 15, 0, 81 - Fraction(1, 10**60)),  # negative 3x3 minor
    (1, 0, 1, 2, 3, 0, 15, 0, 105),  # impossible skewness
    (1, 0, 1, 0, 3, 0, 9, 0, 28),  # W³ = 3W a.s. forces m8 = 27
])
def test_variance_moments_reject_infeasible_sequences(moments):
    with pytest.raises(ValueError):
        exact_rational_sample_variance_moments(moments, 3)


@pytest.mark.parametrize("r", [2, 4, 7])
def test_joint_mode_strict_bias_and_both_cubic_coefficients(r):
    a = (r-1)/2
    for t in (.01, .25, 1.):
        fit = nongaussian_prop1_bias(r, t, 3.)
        reference = proposition1_bias(a, t)
        assert fit["raw"] < 0
        assert fit["raw"] == pytest.approx(reference["exact_uncorrected"], abs=1e-10)
        assert fit["corrected"] == pytest.approx(reference["exact_corrected"], abs=1e-10)

    def cubic(t):
        fit = nongaussian_prop1_bias(r, t, 3.)
        raw = fit["raw"] + t/2 - (a+1)*t**2/2
        return np.array([raw, fit["corrected"]])/t**3

    # Remove the linear truncation term after dividing by t³.
    extrapolated = 2*cubic(.001) - cubic(.002)
    assert extrapolated == pytest.approx([-(a+1)*(3*a+11)/6, (a+1)/6], rel=.003)


@pytest.mark.parametrize("r,t", [(2, .9), (4, .2), (8, .01)])
def test_gamma_joint_mode_uniform_integrability_bounds(r, t):
    rng = np.random.default_rng(723)
    a = (r-1)/2
    Q = rng.gamma(a, 1/a, 64)*np.exp(sqrt(t)*rng.normal(size=64))
    ell = int(1/a)+1
    for m in (ell, 16, 64):
        log_q = np.log(Q[:m])

        def w(c):
            return wrightomega(log(t*a)+log_q-c+t*a)/t

        flat = brentq(lambda c: w(c).mean()-a, -100, 100)
        assert log_q.mean()-1e-12 <= flat <= t*a+log(Q[:m].mean())+1e-12
        for cp in (-3., 3.):
            penalty = .8
            fitted = brentq(lambda c: w(c).sum()-m*a-penalty*(c-cp), -100, 100)
            assert min(cp, flat) <= fitted <= max(cp, flat)
            wi = w(fitted)
            J = penalty + np.sum(wi/(1+t*wi))
            assert 1/J <= t+1/wi.sum()
            assert wi.sum() >= min(m*a, w(cp).sum())
            assert 1/w(cp).sum() <= np.prod(w(cp)[:ell]**(-1/ell))/ell + 1e-12
            first = t/(2*J) * np.sum(wi/(1+t*wi)**2)
            second = np.sum(wi/(1+t*wi)**3)/(2*J**2)
            assert 0 <= first <= t/2
            assert 0 <= second <= 1/(2*J)


@pytest.mark.parametrize("kappa", [1.8, 3., 6.])
def test_non_gaussian_bias_for_a_specified_positive_law(kappa):
    r, t = 4, 1e-5
    V = (kappa-1 + 2/(r-1))/r
    R = [1-sqrt(V/3), 1+sqrt(3*V)]
    fit = nongaussian_prop1_bias(r, t, kappa, R=R, weights=[3, 1])
    raw, corrected = .5-(r-1)*V/2, -(r-1)*(kappa-3)/(2*r)
    assert fit["raw_first_order"] == pytest.approx(raw*t)
    assert fit["corrected_first_order"] == pytest.approx(corrected*t)
    assert fit["raw"]/t == pytest.approx(raw, abs=1e-4)
    assert fit["corrected"]/t == pytest.approx(corrected, abs=1e-4)


@pytest.mark.parametrize("kappa", [1.8, 6.])
def test_uniform_and_laplace_sample_variance_bias(kappa):
    t = .001
    fit = nongaussian_prop1_bias(4, t, kappa)
    assert fit["corrected"]/t == pytest.approx(-3*(kappa-3)/8, abs=.08)


def test_higher_order_bias_depends_on_more_than_kurtosis():
    # Both laws have mean 1 and variance .75, appropriate for r=5, kappa=4.25.
    symmetric = nongaussian_prop1_bias(5, .2, 4.25, R=[1-sqrt(.75), 1+sqrt(.75)])
    skewed = nongaussian_prop1_bias(5, .2, 4.25, R=[.5, 2.5], weights=[3, 1])
    assert symmetric["raw_first_order"] == skewed["raw_first_order"]
    assert abs(symmetric["raw"] - skewed["raw"]) > .001


def test_population_root_is_accurate_below_absolute_root_tolerance():
    raw = nongaussian_prop1_bias(3, 1e-40, 3)["raw"]
    assert raw == pytest.approx(-5e-41, rel=1e-12, abs=0.)


def test_tail_reversal_and_empirical_location_cancellation():
    risks = tail_reversal_counterexample()
    assert risks["A"]["mean"] == pytest.approx(100.)
    assert risks["B"]["mean"] == pytest.approx(99.9)
    assert risks["A"]["sd"] == pytest.approx(1.)
    assert risks["B"]["sd"] == pytest.approx(1.)
    assert risks["A"]["cvar_95"] == pytest.approx(101.)
    assert risks["B"]["cvar_95"] == pytest.approx(99.9 + sqrt(19), abs=1e-12)
    rng = np.random.default_rng(872)
    residuals = rng.normal(size=53)  # Fractional mass at the empirical tail boundary.
    for shift in (-3.5, .7, 6.):
        err = location_cancellation_check([97., 98., 99.], [-2., 0., 3.], residuals, shift)
        assert 0 <= err < 1e-12


def test_two_world_minimax_regret_equalizes_the_two_tail_losses():
    risks = tail_reversal_counterexample()
    regret_B = risks["B"]["cvar_95"] - risks["A"]["cvar_95"]
    regret_A = risks["A"]["cvar_95"] - 100.9
    result = two_world_minimax_regret()
    assert result["regret_if_B"] == pytest.approx(regret_B, abs=1e-12)
    assert result["regret_if_A"] == pytest.approx(regret_A, abs=1e-12)
    p = result["p_star"]
    value = result["minimax_regret"]
    assert p == pytest.approx(.02977166, abs=5e-9)
    assert value >= .09702283
    assert value == pytest.approx(p*regret_B, abs=1e-12)
    assert value == pytest.approx((1-p)*regret_A, abs=1e-12)
    for other in (0., p/2, (1+p)/2, 1.):
        assert max(other*regret_B, (1-other)*regret_A) > value


@pytest.mark.parametrize("shift", [-1e4, 1e4])
def test_log_scale_recalibration_with_extreme_shifts(shift):
    with np.errstate(over="raise", invalid="raise"):
        for residuals in ([1., 2., 4.], [-4., -2., -1.], [0., 0.]):
            change = location_cancellation_check([2., 1.], [-2., 3.], residuals, shift, .5)
            assert change < 1e-12


@pytest.mark.parametrize("residuals", [[1e-308], [-1e308, 1e-308]])
def test_log_scale_recalibration_with_subnormal_residual(residuals):
    unshifted = exp(log(1e-308) + 1419.5 / 2)
    with np.errstate(over="raise", under="raise", invalid="raise"):
        change = location_cancellation_check(0., 1419.5, residuals, 1e4)
    assert np.isfinite(change)
    assert change / unshifted < 1e-12


@pytest.mark.parametrize("contrasts_only", [True, False])
def test_adaptive_reversal_affinity_and_prediction_bound(contrasts_only):
    # Theorem 2 with two batches and known zero mean. In the contrast
    # experiment the energy is (r-1)*S², excluding the sample mean.
    r, b = 3, .45
    q = r - int(contrasts_only)

    def density(x, site, world):
        scale = 2*exp(world*site*b)
        return x**(q/2-1)*exp(-x/scale)/(gamma(q/2)*scale**(q/2))

    # The first site has sign +1. The second sign is randomized using
    # the first energy, so its marginal law changes between worlds.
    def kernel(x, site):
        return .5 + .3*site*(x-q)/(x+q)

    affinity = 0.
    mistakes = {1: 0., -1: 0.}
    for site in (1, -1):
        first = quad(lambda x: kernel(x, site)*sqrt(
            density(x, 1, 1)*density(x, 1, -1)), 0, np.inf)[0]
        second = quad(lambda y: sqrt(
            density(y, site, 1)*density(y, site, -1)), 0, np.inf)[0]
        affinity += first*second
        action_probs = {}
        for world in (1, -1):
            action_probs[world] = quad(
                lambda x: kernel(x, site)*density(x, 1, world), 0, np.inf)[0]
            # Predict the world by site * sign(second energy - q).
            interval = (0, q) if world == site else (q, np.inf)
            mistakes[world] += action_probs[world]*quad(
                lambda y: density(y, site, world), *interval)[0]
        assert abs(action_probs[1]-action_probs[-1]) > .05
    assert affinity == pytest.approx(cosh(b)**(-2*q/2), rel=1e-9)
    risks = [2*b*sqrt(p) for p in mistakes.values()]
    assert sum(risks) >= 2*b*affinity


@pytest.mark.parametrize("k,b", [(1, .2), (3, 1.), (15, .4), (95, .4)])
def test_equal_prior_sign_bound_vs_balanced_comparison(k, b):
    # Two variance contrasts with k = r-1 degrees of freedom each. The
    # normalized first chi-square share has the Beta(k/2, k/2) law.
    affinity = cosh(b)**(-k)
    lower = (1-sqrt(1-affinity**2))/2
    error = f.cdf(exp(-2*b), k, k)
    assert error == pytest.approx(betainc(k/2, k/2, 1/(1+exp(2*b))), rel=1e-12)
    assert 0 < lower < error < .5


def test_full_dictionary_frozen_rank_one_residual():
    b = .4
    active = [0, 2, 3]
    q = len(active)
    theta = np.zeros((2**q, 5))
    theta[:, active] = b*np.array(list(product((-1, 1), repeat=q)))
    for v in (np.array([1, 0, 2, -1, 0]), np.array([0, 1, 0, 0, 1]),
              np.array([1, 2, 3, 4, 5])):
        fitted = np.outer((theta @ v)/(v @ v), v)
        residual = np.sum((theta-fitted)**2, axis=1).mean()
        expected = b**2*(q-v[active] @ v[active]/(v @ v))
        assert residual == pytest.approx(expected, abs=1e-15)
        assert expected >= (q-1)*b**2


def test_direct_budget_floor_and_delayed_menu():
    for horizon, extra in [(1, 3072), (5, 614), (3072, 1), (3073, 0), (np.inf, 0)]:
        calls = archive_breakeven_budget(24, 128, 56, horizon)
        assert calls["advance"] == 56+extra
        assert calls["delayed"] == 56
    assert archive_breakeven_budget(1, 2**55-1, 7, 2)["advance"] == 2**54+6


def test_critical_horizons_with_exact_ties():
    # Direct regret 1/(C+1), transfer regret 1/14, online budget 10.
    # Direct needs 3 extra calls to tie, 4 to win strictly.
    for H in range(1, 20):
        budgets = archive_breakeven_budget(4, 9, 10, H)
        direct = Fraction(1, budgets["advance"]+1)
        transfer = Fraction(1, 14)
        assert (direct < transfer) == (H < 1 + 36//4)
        assert (direct <= transfer) == (H < 1 + 36//3)
        assert Fraction(1, budgets["delayed"]+1) > transfer


def test_leftover_calls_require_ex_ante_assignment():
    # A random permutation presents one easy and one hard menu. Only
    # the hard menu has positive regret, eliminated by one extra call.
    H, offline, online = 2, 3, 4
    C = archive_breakeven_budget(1, offline, online, H)["advance"]
    j = offline % H

    def regret(hard, calls):
        return int(hard and calls < online+2)

    def direct(calls):
        return sum(regret(hard, calls) for hard in (False, True))/2

    ex_ante = sum(regret(hard, C+(i == 0)) for order in [(True, False), (False, True)]
                  for i, hard in enumerate(order))/(2*H)
    adaptive = sum(regret(hard, C+hard) for hard in (True, False))/H
    assert ex_ante == ((H-j)*direct(C)+j*direct(C+1))/H == .25
    assert adaptive == 0.


@pytest.mark.parametrize("gain,price,first_strict", [
    (Fraction(1, 20), Fraction(1, 120), 7),  # exact tie at H=6
    (Fraction(1, 20), Fraction(1, 100), 8),
    (Fraction(1, 20), 0, 1),
    (0, 0, np.inf),
    (0, Fraction(1, 100), np.inf),
    (Fraction(-1, 20), 0, np.inf),
])
def test_priced_delayed_menu_horizon_endpoints(gain, price, first_strict):
    M, B_s, B_t = 4, 9, 10
    transfer = Fraction(1, B_t+1) - gain
    for H in range(1, 12):
        delayed = archive_breakeven_budget(M, B_s, B_t, H)["delayed"]
        direct_loss = H*Fraction(1, delayed+1)
        archive_loss = H*transfer + price*M*B_s
        assert (archive_loss < direct_loss) == (H >= first_strict)
        assert (archive_loss == direct_loss) == (H*gain == price*M*B_s)


def test_theorem3_archive_and_single_deployment():
    result = theorem3_acquisition_bounds(H=1)
    assert (result["A_off"], result["n"], result["a"], result["T"]) == (12288, 32, 3.5, 112)
    A0 = (1+cosh(.4)**(-3.5))/2
    KT = 2*exp(1/8)*(1+.8*sqrt(112))
    assert result["A0"] == pytest.approx(A0)
    assert result["KT"] == pytest.approx(KT)
    assert result["per_task"] == pytest.approx(KT*A0**32, rel=1e-13)
    assert result["per_task"] == pytest.approx(.366903166, abs=1e-9)
    assert result["Pe_ub"] == pytest.approx(127*(KT*A0**32)**48, rel=1e-12, abs=0)
    assert 0 < result["Pe_ub"] < 1.60e-19
    gap = norm.pdf(norm.ppf(.95))/.05 * (exp(.2)-exp(-.2))
    assert result["cvar_gap_delta"] == pytest.approx(gap, rel=1e-14)
    e = f.cdf(exp(-.8), 15, 15)
    assert result["e"] == pytest.approx(e, rel=1e-13)
    assert result["e"] == pytest.approx(.066248523, abs=5e-10)
    assert result["R_A_lb"] == result["e"]
    assert result["R_A_lb"] <= result["R_A_ub"] <= .066249
    assert result["genie_lb"] == pytest.approx((1-sqrt(1-cosh(.4)**(-32)))/2, abs=1e-15)
    assert result["genie_lb"] > .021078
    assert result["C_H"] == 12320
    assert result["direct_h1_ub"] == pytest.approx(64*f.cdf(exp(-.8), 95, 95), rel=1e-12)
    assert result["direct_h1_ub"] == pytest.approx(.00396050, abs=5e-9)
    assert result["direct_h1_ub"] < result["genie_lb"]


def test_theorem3_menu_and_unrestricted_crossing_brackets():
    end = theorem3_acquisition_bounds()
    assert end["C_H"] == 80
    assert end["menu_lb"] == .18359375
    assert end["cube_fano_lb"] == pytest.approx(.09881256, abs=5e-9)
    assert min(end["menu_lb"], end["cube_fano_lb"]) > end["R_A_ub"]
    menu = theorem3_acquisition_bounds(H=156)
    assert menu["C_H"] == 110
    assert menu["menu_lb"] == .06640625 > menu["R_A_ub"]
    cube = theorem3_acquisition_bounds(H=220)
    assert cube["C_H"] == 87
    assert cube["cube_fano_lb"] == pytest.approx(.06995866, abs=5e-9)
    assert cube["cube_fano_lb"] > cube["R_A_ub"]
    early = theorem3_acquisition_bounds(H=26)
    assert early["C_H"] == 504
    u = cosh(.4)**(-.5)
    assert early["cube_map_ub"] == pytest.approx(u**504+254*((1+u)/2)**504, rel=1e-12)
    assert early["cube_map_ub"] <= .015160 < early["genie_lb"]


def test_theorem3_inheritance_pricing_and_cheaper_archive():
    result = theorem3_acquisition_bounds()
    assert result["a0"] == pytest.approx(.4932226332, abs=5e-11)
    assert theorem3_acquisition_bounds(rho=0)["R_A_ub"] == pytest.approx(result["a0"])
    for bound, frontier, rho in [("rho_sufficient_menu", "menu_lb", .726),
                                 ("rho_sufficient_cube", "cube_fano_lb", .924)]:
        assert result[bound] == pytest.approx((result["a0"]-result[frontier])/result["s_lb"])
        assert 0 < result[bound] < rho
        assert theorem3_acquisition_bounds(rho=rho)["R_A_ub"] < result[frontier]
    assert result["delayed_menu_lb_Bt"] == .37109375
    assert result["delayed_4use_net_lb"] == pytest.approx(4*(.37109375-result["R_A_ub"])-1)
    assert result["delayed_4use_net_lb"] >= .21938
    cheap = theorem3_acquisition_bounds(M=12, H=64)
    assert cheap["A_off"] == 3072 and cheap["C_H"] == 80
    cost = (.5-cheap["e"])*126/127
    assert cheap["R_A_ub"] == pytest.approx(cheap["e"]+cost*127*cheap["per_task"]**12)
    assert cheap["R_A_ub"] <= .066574 < .067005 < cheap["cube_fano_lb"]
    mixed = theorem3_acquisition_bounds(M=12, rho=.75)
    assert mixed["s_lb"] == pytest.approx(cost*(127/128-mixed["Pe_ub"]))
    assert mixed["s_ub"] == pytest.approx(cost*127/128)
    assert mixed["R_A_lb"] == pytest.approx(mixed["a0"]-.75*mixed["s_ub"])
    assert mixed["R_A_ub"] == pytest.approx(mixed["a0"]-.75*mixed["s_lb"])
    assert mixed["R_A_lb"] < mixed["R_A_ub"]


@pytest.mark.parametrize("rho", [0., .5, 1.])
def test_theorem3_two_groups_erase_archive_information(rho):
    # Conditional on either hidden group, the signed log-variance vectors
    # have exactly the same two equiprobable orientations.
    for group in (0, 1):
        orientations = {tuple(s*(1-2*(group == h)) for h in (0, 1)) for s in (-1, 1)}
        assert orientations == {(-1, 1), (1, -1)}
    for H in (1, 256, np.inf):
        result = theorem3_acquisition_bounds(L=2, rho=rho, H=H)
        assert result["R_A_lb"] == result["R_A_ub"] == result["a0"] == result["e"]
        assert result["s_lb"] == result["s_ub"] == 0
        assert result["rho_sufficient_menu"] == result["rho_sufficient_cube"] == np.inf


def test_theorem3_two_groups_cube_probe_coupling():
    # Four disjoint pairs, two per group. Compare the optimal group and
    # the vector of log variances (in units of b) over the entire cube.
    cube = tuple(product((-1, 1), repeat=8))
    menu = ((1, -1, 1, -1, 1, 1, 1, 1), (1, 1, 1, 1, 1, -1, 1, -1))

    def chi(x, j):
        return x[2*j]*x[2*j+1]

    for source in range(4):
        # Condition on the source support, even allowing the archive to
        # reveal it. At rho=1/2 the inheritance coin and redraw are fair.
        target = []
        for inherit, redraw, sign in product((False, True), range(4), (-1, 1)):
            j = source if inherit else redraw
            best = j//2 if sign == 1 else 1-j//2
            target.append((best, tuple(sign*chi(x, j) for x in cube)))

        for real in range(4):
            simulated = []
            for j, sign in product(range(4), (-1, 1)):
                levels = [sign*chi(row, real) for row in menu]
                probes = tuple(levels[int(chi(x, j) != chi(menu[0], j))] for x in cube)
                # The synthetic support matches the source in five of eight cases.
                simulated.extend([(levels.index(-1), probes)] * (5 if j == source else 1))
            assert sorted(simulated) == sorted(target)


def test_theorem3_grouped_menu_and_single_draw_variance():
    result = theorem3_acquisition_bounds(K=16, D=8, L=4, B_t=2, H=np.inf)
    assert result["C_H"] == 2
    assert result["menu_lb"] == .125
    assert result["e"] == pytest.approx(f.cdf(exp(-.8), 1, 1))
    assert result["cube_fano_lb"] == pytest.approx(.5*(1-(.08+log(2))/log(4)))
    u = cosh(.4)**(-.5)
    assert result["cube_map_ub"] == pytest.approx(u**2+14*((1+u)/2)**2)


def test_theorem3_one_degree_tail():
    bounds = theorem3_acquisition_bounds(b=355., B_t=2, L=2)
    expected = pytest.approx(4.259308012845735e-155, rel=2e-15, abs=0)
    assert bounds["e"] == bounds["R_A_ub"] == expected
    assert bounds["genie_lb"] == pytest.approx(4.476286225675145e-309, rel=1e-13, abs=0)
    assert 0 < bounds["genie_lb"] <= bounds["R_A_ub"]
    tiny = theorem3_acquisition_bounds(b=735., B_t=2, L=2)
    assert tiny["e"] == pytest.approx(3.9575e-320, rel=1e-14, abs=0)
    # Two calls per group also give one residual degree of freedom.
    assert theorem3_acquisition_bounds(b=355., B_t=4, L=2)["e"] == expected
    direct = theorem3_acquisition_bounds(b=355., B_t=2, L=2, M=1, B_s=2, r_s=2)
    assert direct["direct_h1_ub"] == expected


def test_theorem3_three_degree_subnormal_tail():
    # Integrating the F(3,3) density near zero gives 16 exp(-3b)/(3 pi)
    # with a relative correction of order exp(-2b).
    bounds = theorem3_acquisition_bounds(b=240., B_t=8)
    assert bounds["e"] == pytest.approx(3.45002216225e-313, rel=1e-12, abs=0)


@pytest.mark.parametrize("b,B_t", [(1e-9, 10**18), (1e-150, 10**300)])
def test_theorem3_large_target_budget(b, B_t):
    # Both comparisons are within binary64 precision of the normal limit
    # Phi(-1/sqrt(2)) for the log ratio of chi-square energies.
    bounds = theorem3_acquisition_bounds(b=b, B_t=B_t)
    assert bounds["e"] == bounds["R_A_lb"] == pytest.approx(.2397500610934767, rel=2e-15, abs=0)
    assert bounds["s_ub"] == pytest.approx(.2561835336111089, rel=2e-15, abs=0)


def test_theorem3_weak_signal_preserves_risk_ordering():
    # When exp(-2b) rounds to 1, a beta CDF evaluated at 1/2 can
    # exceed 1/2 by a few ulps and give a negative cost for a miss.
    for b in (1e-20, 1e-12, .01):
        bounds = theorem3_acquisition_bounds(b=b)
        assert bounds["s_ub"] > 0
        assert bounds["e"] <= bounds["R_A_lb"] <= bounds["R_A_ub"] <= .5
        assert bounds["e"] == pytest.approx(f.cdf(exp(-2*b), 15, 15), abs=2e-15)


@pytest.mark.parametrize("b", [1e-20, 1e-200])
def test_theorem3_weak_signal_slopes_survive_rounding(b):
    # The density of the half log F ratio at zero is 1/B(1/2, k/2).
    bounds = theorem3_acquisition_bounds(b=b)
    assert bounds["e"] == .5
    assert bounds["s_ub"] == pytest.approx(1.4958338707378134*b, rel=2e-15, abs=0)
    assert bounds["s_lb"] == pytest.approx(-.011778219454628452*b, rel=2e-15, abs=0)
    one = theorem3_acquisition_bounds(b=b, B_t=4, L=4)
    assert one["s_ub"] == pytest.approx(b/(2*np.pi), rel=2e-15, abs=0)


def test_theorem3_genie_near_unit_affinity():
    # For two calls the exact total variation bound reduces to tanh(b).
    bounds = theorem3_acquisition_bounds(b=1e-16, B_t=2, L=2)
    assert bounds["genie_lb"] == .49999999999999994
    assert bounds["genie_lb"] <= bounds["R_A_ub"]
    # A large budget makes the correction visible even for subnormal b².
    scaled = theorem3_acquisition_bounds(b=4e-162, B_t=10**308)
    assert scaled["genie_lb"] == pytest.approx(.49999998585786437, abs=1e-16)


def test_theorem3_smallest_positive_amplitude():
    bounds = theorem3_acquisition_bounds(b=5e-324)
    assert bounds["cvar_gap_delta"] == pytest.approx(1e-323, rel=1e-15, abs=0)
    with pytest.raises(ValueError):
        theorem3_acquisition_bounds(b=Fraction(1, 10**400))


def test_theorem3_archive_factor_when_A0_rounds_to_one():
    bounds = theorem3_acquisition_bounds(b=1e-8, B_s=2*10**18, r_s=2, M=1, H=10**18)
    assert bounds["A0"] == 1.
    # Independent high-precision evaluation of K_T ((1+sech(b)^.5)/2)^n.
    assert bounds["per_task"] == pytest.approx(.000127885973512101, rel=1e-14, abs=0)
    assert bounds["Pe_ub"] == pytest.approx(.016241518636036829, rel=1e-14, abs=0)
    assert bounds["per_task"] == pytest.approx(bounds["Pe_ub"]/127, rel=1e-14, abs=0)


def test_theorem3_cube_map_subnormal_and_log_bound():
    # High-precision powers in (33), before and after binary64 underflow.
    bounds = theorem3_acquisition_bounds(M=151, H=1)
    assert bounds["C_H"] == 38688
    assert bounds["cube_map_ub"] == pytest.approx(1.4189885279910688e-322, rel=1e-14, abs=0)
    assert bounds["log_cube_map_ub"] == pytest.approx(-741.0824556305103, abs=1e-12)
    smaller = theorem3_acquisition_bounds(M=152, H=1)
    assert smaller["cube_map_ub"] == 0
    assert smaller["log_cube_map_ub"] == pytest.approx(-746.0228678051838, abs=1e-12)


@pytest.mark.parametrize("H", [complex(np.inf, 0), np.array(np.inf), True, 2., -np.inf])
def test_horizon_requires_positive_integer_or_real_infinity(H):
    with pytest.raises(ValueError):
        archive_breakeven_budget(1, 2, 2, H)
    with pytest.raises(ValueError):
        theorem3_acquisition_bounds(H=H)


@pytest.mark.parametrize("kwargs", [
    {"L": 1}, {"L": 3}, {"K": 127}, {"D": 127}, {"K": 10, "D": 2, "L": 2},
    {"M": 0}, {"B_s": 255}, {"r_s": 1}, {"B_t": 0}, {"B_t": 3}, {"H": 0},
    {"rho": -.1}, {"rho": 1.1}, {"rho": np.nan}, {"b": 0}, {"b": np.inf},
])
def test_theorem3_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        theorem3_acquisition_bounds(**kwargs)


def test_supplied_bias_law_and_boundaries():
    assert nongaussian_prop1_bias(5, 0., 3.)["corrected"] == 0.
    assert nongaussian_prop1_bias(5, .1, 4.)["raw"] is None
    for nodes, weights in [([0, 2], [1, 1]), ([1, 2], [0, 0]), ([1, 2], [1])]:
        with pytest.raises(ValueError):
            nongaussian_prop1_bias(4, .01, 3., R=nodes, weights=weights)


@pytest.mark.parametrize("function,args", [
    (fixed_signal_exponent, (1, .2)),
    (fixed_signal_optimum, (0,)),
    (fixed_signal_optimum, (.3, [])),
    (fixed_signal_map_bounds, (4, 2, .2, 1, 1)),
    (moment_score_optimum, (128, 1)),
    (nongaussian_prop1_bias, (2, -.1, 3)),
    (archive_breakeven_budget, (1, 20, 10, 0)),
])
def test_invalid_design_parameters(function, args):
    with pytest.raises(ValueError):
        function(*args)
