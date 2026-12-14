#!/usr/bin/env python3
"""Deterministic 85-digit interval-arithmetic verifier for Proposition 4 and EC.2 notes.

Run with Python 3 and mpmath (normal mode, with assertions enabled):
    python3 verify_prop4_certificates.py

Uses zero external data, simulation, or random draws. All inequalities are checked
via outward interval arithmetic (mpmath.iv, 85 decimal digits) with explicit
Taylor remainders for erf.
"""
from math import comb, factorial
from mpmath import iv

if not __debug__:
    raise RuntimeError("Run Python without -O so that assertions remain active.")

iv.dps = 85
I = iv.mpf
ZERO, ONE = I(0), I(1)
b = I(2) / 5
sinh_b = (iv.exp(b) - iv.exp(-b)) / 2
sech_b = 2 / (iv.exp(b) + iv.exp(-b))


def emit(label: str, x) -> None:
    print(f"{label}: {x}")


def erf_bound(x):
    """Integrate the degree-100 Taylor polynomial for exp(-t^2) with exact remainder."""
    assert x >= 0 and x * x < 19
    term = acc = x
    for k in range(1, 101):
        term *= (-x * x) / k
        acc += term / (2 * k + 1)
    rem = abs(term * x * x) / (101 * 203)
    return 2 / iv.sqrt(iv.pi) * (acc + I([-1, 1]) * rem)


def phi(x):
    return iv.exp(-x * x / 2) / iv.sqrt(2 * iv.pi)


def kl_jensen(s: int, weight):
    """17-interval conditional Jensen upper bound on D_KL(P_s || Q)."""
    acc = ZERO
    for k in range(17):
        a, c = I(k) / 4, I(k + 1) / 4
        right = erf_bound(c / iv.sqrt(2)) if k < 16 else ONE
        mass = right - erf_bound(a / iv.sqrt(2))
        assert mass > 0
        mean = 1 + 2 * (a * phi(a) - (c * phi(c) if k < 16 else ZERO)) / mass
        exponent = s * b - (iv.exp(2 * s * b) - 1) * mean / 2
        acc -= mass * iv.ln(weight + (1 - weight) * iv.exp(exponent))
    return acc


def kl(p, q):
    return p * iv.ln(p / q) + (1 - p) * iv.ln((1 - p) / (1 - q))


def entropy_fano(C: int, cap: str, risk: str) -> None:
    p = 2 * I(risk)
    lhs = -p * iv.ln(p) - (1 - p) * iv.ln(1 - p) + p * iv.ln(127)
    rhs = iv.ln(128) - C * I(cap)
    assert 0 < p and p < I(127) / 128 and lhs < rhs
    emit(f"Fano slack (C={C}, cap={cap}, risk>{risk})", rhs - lhs)


def check_core_prop4() -> None:
    for s, weight in [(1, I(45) / 100), (-1, I(55) / 100)]:
        v = kl_jensen(s, weight)
        assert v < I(".037")
        emit(f"Conditional Jensen KL upper (s={s:+d})", v)

    entropy_fano(80, ".04", ".11488360")
    entropy_fano(80, ".037", ".135")
    entropy_fano(95, ".04", ".06767035")

    for C, risk in [(224, ".33089997"), (32, ".46183408"), (1149, ".06973877")]:
        q = 1 - 2 * I(risk)
        assert q > ONE / 128
        assert kl(ONE / 128, q) > C * (iv.exp(2 * b) - 1 - 2 * b) / 256

    assert kl(ONE / 128, I(".34")) > 224 * (iv.exp(2 * b) - 1 - 2 * b) / 256
    assert kl(ONE / 128, I(".06")) > 32 * (iv.exp(-2 * b) - 1 + 2 * b) / 256
    assert 2 * (I(".53") - I(".10894593")) < 1
    assert 3 * (I(".46183408") - I(".10894594")) > 1

    # 1-based Paley-224 design (128 columns over F_223)
    cols = [1 + sum((pow(t - j, 111, 223) == 1) << (t + 1) for t in range(223)) for j in range(128)]
    for i, col in enumerate(cols):
        assert bin(col).count("1") == 112
        for prev in cols[:i]:
            assert bin(col & prev).count("1") == 56
    print("PASS: Menu KL, reverse-sign payback, Fano, and all 8,128 Paley-224 pair counts.")


def paley_bounds():
    """Exact Gamma-difference survival identity: single-bin and 4-bin Paley upper bounds."""
    a, g = iv.exp(-b) / 2, iv.exp(b) / 2

    def S(k: int, x: int, reflected: bool = False):
        alpha, gamma = (g, a) if reflected else (a, g)
        m = k // 2
        weights = [comb(m + h - 1, h) * (alpha / (alpha + gamma)) ** h for h in range(m)]
        poly = sum((alpha * x) ** j / factorial(j) * sum(weights[: m - j]) for j in range(m))
        return iv.exp(-alpha * x) * (gamma / (alpha + gamma)) ** m * poly

    miss = 1 - S(112, 52)
    cut = (0, 2, 4, 6)
    R = [S(56, t, True) for t in cut] + [ZERO]
    f = R[0]

    single_bin = (miss + 127 * f * S(56, 52) + f) / 2
    assert single_bin < I(".059595") and single_bin > I(".059594")
    emit("Paley single-bin upper bound", single_bin)

    four_bin_rival = sum((R[j] - R[j + 1]) * S(56, 52 + t) for j, t in enumerate(cut))
    four_bin = (miss + 127 * four_bin_rival + f) / 2
    assert four_bin < I(".054589")
    emit("Paley four-bin upper bound", four_bin)
    return four_bin


def inherited_sign_lower(G: int = 64):
    """64-grid lower-chord concavity recursion for 32-probe Bayes sign risk V_32(1/2)."""
    logit = [None] + [iv.ln(I(j) / (G - j)) for j in range(1, G)] + [None]

    def cdf(i: int, j: int, s: int):
        t = (logit[j] - logit[i] + b) / sinh_b
        if t < 0:
            return ZERO
        assert t > 0
        return erf_bound(iv.sqrt(t * iv.exp(-s * b) / 2))

    mat = [[ZERO] * (G + 1) for _ in range(G + 1)]
    for i in range(1, G):
        plus, minus = [[ZERO] + [cdf(i, j, s) for j in range(1, G)] + [ONE] for s in (1, -1)]
        for j in range(G):
            A, B = plus[j + 1] - plus[j], minus[j + 1] - minus[j]
            prob = (i * A + (G - i) * B) / G
            mat[i][j] += (j + 1) * prob - i * A
            mat[i][j + 1] += i * A - j * prob
        assert 1 in sum(mat[i])

    w = [I(min(j, G - j)) / G for j in range(G + 1)]
    for _ in range(32):
        vals = [sum(a * v for a, v in zip(row, w)) for row in mat]
        w = [(a + c - abs(a - c)) / 2 for a, c in zip(vals, reversed(vals))]
    assert w[G // 2] > I(".04385090")
    emit("Inherited-support 32-probe sign lower bound", w[G // 2])
    return w[G // 2]


def f_cdf_even(k: int, log_x):
    """Exact F_{k,k}(exp(log_x)) for even k via finite binomial sum."""
    m = k // 2
    p = ONE / (1 + iv.exp(-log_x))
    return sum(comb(2 * m - 1, h) * p ** h * (1 - p) ** (2 * m - 1 - h) for h in range(m, 2 * m))


def check_ec2_notes() -> None:
    # 1. Pooled direct counterexample at H=256, rho=1, C=80
    p = I(".233")
    assert 2 * f_cdf_even(24, I("-.5")) < p
    assert f_cdf_even(24, I("-.3")) - f_cdf_even(24, I("-1.3")) < p
    votes = 7 * sum(comb(36, j) * p ** j * (1 - p) ** (36 - j) for j in range(18, 37))
    pooled = votes + f_cdf_even(32, -2 * b)
    floor = (1 - iv.sqrt(1 - sech_b ** 32)) / 2
    assert pooled < I(".016369") and floor > I(".021078")
    emit("EC.2 pooled direct upper bound", pooled)

    # 2. Single-row archive vs 8-group 28-probe menu contrast
    eight_grp = (1 - I(8) / 128) / 2 + I(8) / 256 * 8 * f_cdf_even(28, -2 * b)
    assert eight_grp < I(".473545")
    emit("EC.2 8-group 28-probe menu upper bound", eight_grp)


if __name__ == "__main__":
    check_core_prop4()
    direct_ub = paley_bounds()
    copy_lb = inherited_sign_lower()
    redraw_lb = (1 - (2 - sech_b) ** 16 / iv.sqrt(128)) / 2
    assert redraw_lb > I(".35944306")
    emit("Independent-redraw lower bound", redraw_lb)
    archive_lb = (9 * copy_lb + redraw_lb) / 10
    emit("Optimal archive-assisted lower bound r*_{A,cube}", archive_lb)
    emit("Guaranteed optimal-class margin (r*_{A,cube} - d*_cube)", archive_lb - direct_ub)
    assert archive_lb > I(".07541011") and (archive_lb - direct_ub) > I(".02082")
    check_ec2_notes()
    print("ALL 85-DIGIT INTERVAL CERTIFICATES PASSED.")
