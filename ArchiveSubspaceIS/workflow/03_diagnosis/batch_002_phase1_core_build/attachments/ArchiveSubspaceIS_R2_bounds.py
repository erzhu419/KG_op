"""Round 2 deterministic RU safety bounds for the 27 prespecified exact nulls.

Run against KG_op commit 343f1f58b407a5af2ae3838728d718c8a821e12e
from ArchiveSubspaceIS, with NumPy and SciPy installed:

    PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python /path/to/ArchiveSubspaceIS_R2_bounds.py

No input data, loader calls, simulation runs or random seeds. All three null
laws concern the fitted complement in the development benchmarks. The script
uses two of their private analytical routines. Never use it to certify an
arbitrary empirical shift, another null family, or a changed loss definition.

Assumptions
-----------
Fresh final observations; unnormalized empirical Rockafellar-Uryasev (RU)
minimum over eta >= 0 for nonnegative losses. Plain nominal sampling on a
fallback. Conditional on activation, correct marginal weights with nominal
support. Independent exact-null pilot hits of probability p. The probability
bound for the clipped two-fold control also uses IID final draws conditional on
the pilot, equal folds, and losses independent of projected coordinates.

Derivation
----------
C is population upper tail mean, t=0.01, alpha the nominal mixture fraction.
The empirical RU optimizer allocates mass a_i to the largest losses, with
0 <= a_i <= W_i/(n*t), sum a_i <= 1, and any deficit assigned to zero.
By convexity, (C_hat-C)^2 <= C^2 + sum W_i (L_i^2-2*C*L_i)_+/(n*t).
Hence any active state's conditional MSE is at most
A = C^2 + E[(L^2-2*C*L)_+]/t, independently of alpha. For beta=P(H>=h),
the gated ratio is at most [(1-beta) M_(B-n0) + beta A] / M_B,
where M_n is the MSE of fitted nominal RU with n samples.

To evaluate M_n define S(x)=P(L>x), T(x)=E[(L-x)_+], m=n*t, N_x the
nominal exceedance count, g(i)=min(i/m,1), f(x)=E[g(N_x)], and
b(x)=E[(1-g(N_x))N_x]/(m*S(x)) where S>0. Then C_hat=integral g(N_x) dx.
For y>=x, conditional on N_x=i with g(i)<1, N_y has binomial law with i
trials, chance S(y)/S(x), and g(N_y)=N_y/m. Thus
E[g(N_x)g(N_y)] = f(y)-b(x)S(y). Integrating twice gives
M_n=C^2+2 integral[(x-C)f(x)-b(x)T(x)] dx. At S=0 the product b*T is zero.
The binomial size-bias identity gives the stable formula for b below.

Precision
---------
IEEE uses exact finite sums up to floating point rounding. Supply uses the
repository's numerical quadrature for closure probabilities, then finite sums.
KF uses the repository's numerical null calibration and inner integration,
then piecewise Gauss-Legendre quadrature. A chi-square envelope accounts for
the omitted outer KF tail. Differences between quadrature settings are checks,
not validated error bounds on inner and outer quadrature or calibration. The
reported values are numerical model bounds, not replay confidence intervals
or formal interval-arithmetic certificates. Keep the original scorecard.
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaincc
from scipy.stats import binom
from archive_subspace_is.benchmarks import kf49_nonlinear as kf
from archive_subspace_is.benchmarks import supply_recourse as supply

T = 0.01
BUDGETS = ((128, 16), (256, 24), (512, 24))
SIZES = sorted({s for B, n0 in BUDGETS for s in (B, B-n0)})
ALPHA = 0.10


def nominal_ru_mse(n, x, w, survival, excess, C):
    """Apply the one-dimensional nominal-risk identity in the docstring."""
    m = n * T
    lo = np.arange(1, int(m)+1)[:, None]
    f = binom.sf(int(m), n, survival) + np.sum(
        (lo/m) * binom.pmf(lo, n, survival), axis=0)
    b = n/m * np.sum((1-lo/m) * binom.pmf(lo-1, n-1, survival), axis=0)
    return C*C + 2*np.dot(w, (x-C)*f - b*excess)


def ieee_law(p):
    """Given k hits, positive losses are 100 plus IID exponentials of mean 20."""
    C = 120*min(1, p/T) + 20*np.log(max(1, p/T))
    assert 2*C >= 100
    A = C*C + (p/T)*np.exp((100-2*C)/20)*(40*C+800)
    risk = {}
    for n in SIZES:
        k = np.arange(n+1)
        m = n*T
        # A descending spacing j is exponential with mean 20/j and enters
        # the weighted top m with coefficient min(j,m)/m. Spacings independent.
        a = 20/m * np.minimum(k[1:], m)/k[1:]
        bias = 100*np.minimum(1, k/m) + np.r_[0, np.cumsum(a)] - C
        var = np.r_[0, np.cumsum(a*a)]
        risk[n] = binom.pmf(k, n, p) @ (var + bias*bias)
    return C, A, risk, 0.0


def supply_law(p):
    """Six discrete atoms. The midpoint rule is exact between adjacent atoms."""
    _, pmf = supply._closure_law(p)
    assert abs(pmf.sum()-1) < 1e-12 and abs(1-pmf[0]-p) < 1e-12
    loss = 8.*np.arange(6)
    C = np.min(loss + np.maximum(loss-loss[:, None], 0) @ pmf/T)
    A = C*C + pmf @ np.maximum(0, loss*(loss-2*C))/T
    x = loss[1:]-4.
    w = np.full_like(x, 8.)
    S = (loss > x[:, None]) @ pmf
    excess = np.maximum(loss-x[:, None], 0) @ pmf
    return C, A, {n: nominal_ru_mse(n, x, w, S, excess, C) for n in SIZES}, 0.0


def kf_law(p, order=32, cutoff=60.):
    """Deterministic quadrature for the four independent, flat-background books."""
    v = kf._null_volatility(p)
    C = kf._null_cvar(p)
    assert kf._BUFFER >= 1 and kf._STRIKE > 0 and 1 < 2*C < 10
    nodes, weights = np.polynomial.legendre.leggauss(order)
    edges = [1., 2*C, 10., 20., 37., cutoff]
    # The atom-free interval (0,1) has constant survival and affine excess.
    grid = [(0.5, 1., p, 0.5*p + kf._independent_tail(v, kf._BUFFER)[1])]
    for left, right in zip(edges[:-1], edges[1:]):
        for node, weight in zip(nodes, weights):
            x = (left+right+(right-left)*node)/2
            S, excess = kf._independent_tail(v, x+kf._BUFFER-1)
            grid.append((x, (right-left)*weight/2, S, excess))
    x, w, S, excess = np.array(grid).T
    # The repository computes survival by subtraction. Treat tiny negative
    # remainders in the far tail as zero and flag material negative values.
    assert min(S.min(), excess.min()) > -1e-10
    S, excess = np.maximum(0, S), np.maximum(0, excess)
    A = C*C + (2/T)*np.dot(w, S*(x-C)*(x>2*C))
    risk = {n: nominal_ru_mse(n, x, w, S, excess, C) for n in SIZES}
    # f <= S/t and b <= 1/t. For cutoff > C, the absolute omitted integrals
    # for both M_n and A are <= (2/t) E[L^2 1{L>cutoff}]. Since L <= v^2 Y,
    # Y~chi2(4), the chi-square truncated second moment supplies this bound.
    tail = (2/T) * 24 * v**4 * gammaincc(4, cutoff/(2*v*v))
    return C, A, risk, tail


def ru_upper(law, p, B, n0, h):
    _, A, M, tail = law
    b = binom.sf(h-1, n0, p)
    assert M[B] > tail and A >= M[B-n0] > 0
    return ((1-b)*M[B-n0]+b*A+tail)/(M[B]-tail)


def probability_bounds(p, B, n0, h):
    """At the exact null. v=Var(W)<=1/alpha-1. The oracle slope is p.
    Clipping to [0,.01] bounds slope error by d. For two independent equal
    folds the extra control-fitting variance is at most 2*v*d^2/n by
    Cauchy-Schwarz, since the oracle residual is orthogonal to W-1.
    """
    beta = binom.sf(h-1, n0, p)
    d = max(p, abs(.01-p))
    z = beta*(1/ALPHA-1)
    tax = B/(B-n0)
    raw = tax*(1+z/(1-p))
    cv = tax*(1+z*(1+2*d*d/(p*(1-p))))
    return beta, raw, cv


def main():
    print("h schedule = (3,4,4) at B = (128,256,512). RU3 is the old h=3 bound.")
    print("domain p B C M_B M_n A fallback_ratio RU3 RU_new p_raw_new p_cv_new Pr_active_new")
    numeric = []
    kf_delta = []
    tails = []
    for domain, fn in (("ieee118", ieee_law), ("kf49", kf_law), ("supply80", supply_law)):
        for p in (.005, .01, .02):
            law = fn(p)
            C, A, M, tail = law
            if domain == "kf49":
                other = kf_law(p, order=24, cutoff=52.)
                kf_delta.append(max(abs(a-b) for a, b in zip(
                    (C, A, *M.values()), (other[0], other[1], *other[2].values()))))
                tails.append(tail)
            for B, n0 in BUDGETS:
                h = 3 if n0 == 16 else 4
                old, new = (ru_upper(law, p, B, n0, k) for k in (3, h))
                beta, raw, cv = probability_bounds(p, B, n0, h)
                numeric.append((old, new, raw, cv, beta))
                print(domain, f"{p:.3f}", B, *(f"{a:.8f}" for a in
                      (C, M[B], M[B-n0], A, M[B-n0]/M[B], old, new, raw, cv, beta)))
    values = np.asarray(numeric)
    assert values.shape == (27, 5) and np.isfinite(values).all()
    print("Maxima RU3, RU_new, p_raw_new, p_cv_new, Pr_active_new:", values.max(axis=0))
    print("KF max outer-tail allowance at cutoff 60:", max(tails))
    print("KF max |delta| of C, A, nominal MSE across outer settings:", max(kf_delta))
    print("Numerically below RU ratio 1.25 for old and new schedules:",
          np.sum(values[:, :2] < 1.25, axis=0))
    print("These are conditional model bounds, not empirical gate passes. See docstring.")


if __name__ == "__main__":
    main()
