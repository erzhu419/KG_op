"""Deterministic, post-study mathematical checks for the B3 editorial review.

Run with Python 3 and mpmath (normal mode, with assertions enabled).
No external data, simulation, repository, or random draws. All decimal bounds
are tested by outward intervals. The paper's results and the proposed
extension have separate labels. See the accompanying report for the proofs.
"""
from math import comb, factorial
from mpmath import iv

if not __debug__:
    raise RuntimeError("Run Python without -O so that checks are active.")
iv.dps = 85
I = iv.mpf
ZERO, ONE = I(0), I(1)
b = I(2) / 5
sinh_b = (iv.exp(b) - iv.exp(-b)) / 2
sech_b = 2 / (iv.exp(b) + iv.exp(-b))


def emit(label, x):
    print(label, x)


def erf_bound(x):
    """Integrate the Taylor polynomial for exp(-t^2) with signed remainder."""
    assert x >= 0 and x*x < 19
    term = acc = x
    for k in range(1, 101):
        term *= (-x*x) / k
        acc += term / (2*k + 1)
    rem = abs(term*x*x) / (101*203)
    return 2 / iv.sqrt(iv.pi) * (acc + I([-1, 1])*rem)


def phi(x):
    return iv.exp(-x*x/2) / iv.sqrt(2*iv.pi)


def kl_jensen(s, weight):
    acc = ZERO
    for k in range(17):
        a, c = I(k)/4, I(k+1)/4
        right = erf_bound(c/iv.sqrt(2)) if k < 16 else ONE
        mass = right - erf_bound(a/iv.sqrt(2))
        assert mass > 0
        mean = 1 + 2*(a*phi(a) - (c*phi(c) if k < 16 else ZERO))/mass
        exponent = s*b - (iv.exp(2*s*b)-1)*mean/2
        acc -= mass*iv.ln(weight+(1-weight)*iv.exp(exponent))
    return acc


def kl(p, q):
    return p*iv.ln(p/q)+(1-p)*iv.ln((1-p)/(1-q))


def entropy_fano(C, cap, risk):
    p = 2*I(risk)
    lhs = -p*iv.ln(p)-(1-p)*iv.ln(1-p)+p*iv.ln(127)
    rhs = iv.ln(128)-C*I(cap)
    assert 0 < p and p < I(127)/128 and lhs < rhs
    emit("Fano slack for C=%d, cap=%s, risk=%s" % (C, cap, risk), rhs-lhs)


def check_paper():
    for s, weight in [(1, I(45)/100), (-1, I(55)/100)]:
        v = kl_jensen(s, weight)
        assert v < I(".037")
        emit("Jensen KL upper, sign %d" % s, v)
    entropy_fano(80, ".04", ".11488360")
    entropy_fano(80, ".037", ".135")
    entropy_fano(95, ".04", ".06767035")
    for C, risk in [(224, ".33089997"), (32, ".46183408"), (1149, ".06973877")]:
        q = 1-2*I(risk)
        assert q > ONE/128
        assert kl(ONE/128, q) > C*(iv.exp(2*b)-1-2*b)/256
    assert kl(ONE/128, I(".06")) > 32*(iv.exp(-2*b)-1+2*b)/256
    assert 2*(I(".53")-I(".10894593")) < 1
    assert 3*(I(".46183408")-I(".10894594")) > 1
    # Literal 1-based Paley design, as bit columns with 1 representing +.
    cols = [1+sum((pow(t-j, 111, 223) == 1) << (t+1) for t in range(223))
            for j in range(128)]
    for i, col in enumerate(cols):
        assert bin(col).count("1") == 112
        for prev in cols[:i]:
            assert bin(col & prev).count("1") == 56
    print("Paper: menu, reverse payback, Paley pair counts passed")


def paley_bounds():
    """Use EC.2 survival identity, then split the negative tail into four bins."""
    a, g = iv.exp(-b)/2, iv.exp(b)/2

    def S(k, x, reflected=False):
        alpha, gamma = (g, a) if reflected else (a, g)
        m = k//2
        weights = [comb(m+h-1, h)*(alpha/(alpha+gamma))**h for h in range(m)]
        poly = sum((alpha*x)**j / factorial(j)*sum(weights[:m-j]) for j in range(m))
        return iv.exp(-alpha*x)*(gamma/(alpha+gamma))**m*poly

    miss = 1-S(112, 52)
    cut = (0, 2, 4, 6)
    R = [S(56, t, True) for t in cut]+[ZERO]
    f = R[0]
    old = (miss+127*f*S(56, 52)+f)/2
    assert old < I(".059595") and old > I(".059594")
    emit("Paper: Paley bound", old)
    refined = sum((R[j]-R[j+1])*S(56, 52+t) for j, t in enumerate(cut))
    new = (miss+127*refined+f)/2
    assert new < I(".054589")
    emit("Extension: four-bin Paley bound", new)
    return new


def inherited_lower(G=64):
    """Lower chords of the Bayes sign risk at equispaced prior probabilities."""
    logit = [None]+[iv.ln(I(j)/(G-j)) for j in range(1, G)]+[None]

    def cdf(i, j, s):
        t = (logit[j]-logit[i]+b)/sinh_b
        if t < 0:
            return ZERO
        assert t > 0
        return erf_bound(iv.sqrt(t*iv.exp(-s*b)/2))

    mat = [[ZERO]*(G+1) for _ in range(G+1)]
    for i in range(1, G):
        plus, minus = [[ZERO]+[cdf(i, j, s) for j in range(1, G)]+[ONE]
                       for s in (1, -1)]
        for j in range(G):
            A, B = plus[j+1]-plus[j], minus[j+1]-minus[j]
            prob = (i*A+(G-i)*B)/G
            mat[i][j] += (j+1)*prob-i*A
            mat[i][j+1] += i*A-j*prob
        assert 1 in sum(mat[i])
    w = [I(min(j, G-j))/G for j in range(G+1)]
    for step in range(1, 33):
        vals = [sum(a*v for a, v in zip(row, w)) for row in mat]
        w = [(a+c-abs(a-c))/2 for a, c in zip(vals, reversed(vals))]
        if step in (8, 16, 24, 32):
            emit("Extension: sign lower after %d" % step, w[G//2])
    assert w[G//2] > I(".04385090")
    return w[G//2]


def f_cdf_even(k, log_x):
    """Equal even degrees of freedom, integer beta tail."""
    m = k//2
    p = ONE/(1+iv.exp(-log_x))
    return sum(comb(2*m-1, h)*p**h*(1-p)**(2*m-1-h) for h in range(m, 2*m))


def pooling_and_depth():
    # Hypothetical pooling, outside the paper's admissible class.
    p = I(".233")
    assert 2*f_cdf_even(24, I("-.5")) < p
    assert f_cdf_even(24, I("-.3"))-f_cdf_even(24, I("-1.3")) < p
    votes = 7*sum(comb(36, j)*p**j*(1-p)**(36-j) for j in range(18, 37))
    pooled = votes + f_cdf_even(32, -2*b)
    floor = (1-iv.sqrt(1-sech_b**32))/2
    emit("Pooling: direct upper", pooled)
    emit("Pooling: 32-call sign floor", floor)
    assert pooled < I(".01637") and floor > I(".021078")
    eight = (1-I(8)/128)/2 + I(8)/256*8*f_cdf_even(28, -2*b)
    emit("Depth illustration: eight groups, 28 probes each", eight)
    assert eight < I(".473545")


if __name__ == "__main__":
    check_paper()
    direct = paley_bounds()
    sign = inherited_lower()
    redraw = (1-(2-sech_b)**16/iv.sqrt(128))/2
    assert redraw > I(".35944306")
    assisted = (9*sign+redraw)/10
    emit("Extension: independent redraw lower", redraw)
    emit("Extension: fixed-purchase assisted lower", assisted)
    emit("Extension: margin over optimal cube direct", assisted-direct)
    assert assisted > I(".07541011") and assisted-direct > I(".02082")
    pooling_and_depth()
    print("All deterministic checks passed.")
