"""Deterministic checks for Paper 4, Round 2, Proposition 4.

Run with Python 3.10+ and mpmath 1.3.0 (python Paper4_R2_Bounds.py).
No file inputs, simulation, optimizer, random seeds or network use.
The final sections check optional reviewer extensions, outside R2.
The bounds use interval arithmetic with rational inputs plus exact
integer arithmetic. The two quadratures are illustrative only. Printed decimal approximations are for readability.
This is a reproducibility aid, not a formally verified arithmetic library.
"""
from functools import lru_cache
from math import comb, factorial
from mpmath import iv, mp

iv.dps = 52
mp.dps = 58
I = iv.mpf
log, exp, sqrt = iv.log, iv.exp, iv.sqrt
b, q = I(2)/5, I(1)/128
c, sh = (exp(b)+exp(-b))/2, (exp(b)-exp(-b))/2
one = I(1)

def check(ok, name, x=None):
    if not ok:
        raise ArithmeticError(name)
    number = "" if x is None else "   " + mp.nstr(mp.mpf(x.mid), 16)
    print("PASS   " + name + number)

def kl(s):
    return q*log(q/s) + (1-q)*log((1-q)/(1-s))

def upper_root(level):
    # Bracket the increasing branch with exact dyadic rationals.
    lo, hi = q, one
    for _ in range(98):
        z = (lo+hi)/2
        if kl(z) < level:
            lo = z
        elif kl(z) > level:
            hi = z
        else:
            raise ArithmeticError("KL bracketing")
    return I([lo.a, hi.b])

def fano(C, capacity):
    target = log(I(128))-C*capacity
    lo, hi = I(0), 1-q
    for _ in range(98):
        p = (lo+hi)/2
        value = -p*log(p)-(1-p)*log(1-p)+p*log(I(127))
        if value < target:
            lo = p
        elif value > target:
            hi = p
        else:
            raise ArithmeticError("Fano bracketing")
    return I([lo.a, hi.b])/2

@lru_cache(None)
def phi(z4):
    if z4 is None:
        return I(0)
    z = I(z4)/4
    return exp(-z*z/2)/sqrt(2*iv.pi)

@lru_cache(None)
def half_normal_cdf(z4):
    # P(|Z| <= z) for 0 <= z <= 3, or z = infinity.
    # Termwise integration of exp(-x^2/2). Bound after 80 terms by the
    # first omitted integral since the tail alternates with decreasing terms.
    if z4 is None:
        return one
    z = I(z4)/4
    term, total = z, I(0)
    for j in range(80):
        total += term/(2*j+1)
        term *= -z*z/(2*(j+1))
    return sqrt(2/iv.pi)*(total+I([-1,1])*abs(term)/161)

def jensen(s):
    w = I(9 if s==1 else 11)/20
    edges = list(range(13))+[None]
    bound = I(0)
    for lo,hi in zip(edges,edges[1:]):
        p = half_normal_cdf(hi)-half_normal_cdf(lo)
        t = 1+2*(I(lo)/4*phi(lo)-I(hi or 0)/4*phi(hi))/p
        bound -= p*log(w+(1-w)*exp(s*b-(exp(2*s*b)-1)*t/2))
    return bound

def f_equal(k):
    # F_{k,k}(exp(-2b)), using the beta substitution of EC.2.
    # For even k the binomial-tail identity is simpler.
    if k%2 == 0:
        p = 1/(1+exp(2*b))
        return sum(comb(k-1,i)*p**i*(1-p)**(k-1-i) for i in range(k//2,k))
    sinz, cosz = sh/c, 1/c
    J = iv.pi/2-iv.atan2(sinz,cosz)
    J0 = iv.pi/2
    for m in range(2,k,2):
        J = ((m-1)*J-sinz*cosz**(m-1))/m
        J0 *= I(m-1)/m
    return J/(2*J0)

def check_paley_matrix():
    # Store each column as a 224-bit integer. The top row is always +1.
    cols = [1+sum(1<<(t+1) for t in range(223) if pow(t-j,111,223)==1)
            for j in range(128)]
    check(all(x.bit_count()==112 for x in cols) and
          all((x & y).bit_count()==56 for i,x in enumerate(cols) for y in cols[:i]),
          "Paley balance and all 8,128 pair counts")

@lru_cache(None)
def survival(k,twice_t,s=1):
    # EC.2 S_k(t). s=-1 gives the survival of the negative difference.
    m, t = k//2, I(twice_t)/2
    a,g = exp(-s*b)/2, exp(s*b)/2
    # Sum first over h, then l=j-h. Precompute all exponential partial sums.
    partial = [one]
    term = one
    for i in range(1,m):
        term *= a*t/i
        partial.append(partial[-1]+term)
    return exp(-a*t)*(g/(a+g))**m*sum(
        comb(m+h-1,h)*(a/(a+g))**h*partial[m-1-h] for h in range(m))

def cube_bound(bins):
    # bins=0 is exactly the R2 calculation. Positive bins cover the
    # negative contrast in half-unit intervals with one final tail bin.
    def R(i):
        return survival(56,i,-1)
    rival = sum((R(i)-R(i+1))*survival(56,104+i) for i in range(bins))
    rival += R(bins)*survival(56,104+bins)
    return (1-survival(112,104)+127*rival+f_equal(56))/2

def run():
    check_paley_matrix()
    k = (exp(2*b)-1-2*b)/2
    km = (exp(-2*b)-1+2*b)/2
    menu = {C:(1-upper_root(k*C/128))/2 for C in (32,224,1149)}
    for C,lb in [(32,'.46183408'),(224,'.33089997'),(1149,'.06973877')]:
        check(menu[C]>I(lb), f"Menu lower bound for {C} calls",menu[C])
    check(kl(I('.34'))>k*224/128,"Non-inverted menu check",kl(I('.34')))
    rev = upper_root(km*32/128)
    check(rev<I('.06'),"Negative-sign conditional error upper bound",rev)
    check((1+rev)/2<I('.53'),"Unconditional upper bound, every menu rule",(1+rev)/2)
    for s,cap in [(1,'.036799'),(-1,'.036331')]:
        w = mp.mpf(9 if s==1 else 11)/20
        sb = mp.mpf(2*s)/5
        def integrand(z):
            ratio = mp.exp(sb-(mp.exp(2*sb)-1)*z*z/2)
            return -mp.log(w+(1-w)*ratio)*mp.sqrt(2/mp.pi)*mp.exp(-z*z/2)
        estimate = mp.quad(integrand,[0,1,3,6,mp.inf])
        print(f"Numerical KL estimate, s={s}   {mp.nstr(estimate,16)}")
        u = jensen(s)
        check(u<I(cap),f"Conditional Jensen upper bound, s={s}",u)
    a = fano(80,I('.04'))
    check(I('.11488360')<a and a<I('.114884'),"Basic C=80 Fano calculation",a)
    for C,cap,lb in [(80,'.037','.135072'),(95,'.04','.06767035'),(103,'.037','.06685016')]:
        u = fano(C,I(cap))
        check(u>I(lb), f"Fano lower bound, C={C}, rate cap {cap}",u)
    e = f_equal(15)
    z = 2*exp(one/8)*(1+2*b*sqrt(I(112)))*((1+c**(-3)/sqrt(c))/2)**32
    f = (one/2-e)*126/127
    r0 = e+f*127/128/10
    r = {M:r0+f*9/10*127*z**M for M in (12,48)}
    check(r0>I('.10894593') and r[48]<I('.10894594'),"Fixed archive, M=48, upper end",r[48])
    check(r[12]<I('.109239'),"Fixed archive, M=12, upper end",r[12])
    check(3*(menu[32]-r[48])>1 and 2*((1+rev)/2-r0)<1,"Strict payback exactly three uses")
    check(89*(menu[32]-e-f*((one/10)*127*z**48+9*I(127)/1280))>1,"89 uses suffice at rho=.1")
    check(f_equal(21)<e-I('.02'),"Two groups, 22+22 sample variance",f_equal(21))
    check(f_equal(16)<e,"Two groups, 16+16 raw squares",f_equal(16))
    def upper_chi32(x):
        return exp(-x/2)*sum((x/2)**i/factorial(i) for i in range(16))
    tau = 32*b/sh
    solo = (1-upper_chi32(tau*exp(-b))+upper_chi32(tau*exp(b)))/2
    check(solo<f_equal(16),"Two groups, 32 calls to group one",solo)
    check(abs(survival(56,0,-1)-f_equal(56))<I('1e-44'),"Independent F and Gamma evaluations agree")
    u = cube_bound(0)
    check(u<I('.059595') and u+I('.0493')<r0 and menu[224]-r[48]>I('.2219'),
          "R2 Paley upper bound and both separation margins",u)
    check(e>u and e+f*127*z**48<min(menu[1149],fano(95,I('.04')))
          and 64*f_equal(95)<e,"Full-inheritance first-win brackets")
    print("Optional reviewer extension at rho=.9")
    m = I(0)
    v = sh/c
    for _ in range(32):
        m = sqrt((m+b-v)**2+2*v*v)
    copy = c**(-16)*exp(-m/2)/2
    redraw = fano(32,I('.04'))
    all_archive = (9*copy+redraw)/10
    direct = cube_bound(32)
    check(copy>I('.02532968'),"Oracle sign lower bound on a copy",copy)
    check(redraw>I('.29915654'),"Fano lower bound on a redraw",redraw)
    check(all_archive>I('.05271237'),"Lower bound for ALL archive-assisted rules",all_archive)
    check(direct<I('.05238851') and direct<all_archive,"Refined Paley upper bound",direct)


def integer_bellman():
    """Lower bound the Hellinger-tilted sign experiment on a rounded grid.
    Arithmetic for the 32 updates is exact integer arithmetic. States and
    increments outside the grid are assigned value zero, never clamped.
    """
    scale, K, N = 160, 1600, 10**8
    v = sh/c

    def cdf(i):
        # Probability that v*Z^2-b <= (i+1/2)/scale.
        z = (I(2*i+1)/(2*scale)+b)/(2*v)
        if z < 0:
            return I(0)
        check_z = 0 < z and z < 14
        if not check_z:
            raise ArithmeticError("Unexpected CDF argument")
        # erf(sqrt(z)) via positive lower-incomplete-gamma series.
        # Retain terms 0..99. From term 100 onward ratios < 14/101.
        term, series = one, one
        for j in range(1,100):
            term *= (2*z)/(2*j+1)
            series += term
        next_term = term*2*z/201
        return 2*sqrt(z/iv.pi)*exp(-z)*(series+I([0,2])*next_term)

    def scaled_floor(y):
        x = N*y
        f = int(mp.floor(mp.mpf(x.a)))
        if f != int(mp.floor(mp.mpf(x.b))):
            raise ArithmeticError("Increase precision for floor")
        return f

    weights = []
    prev = cdf(-K-1)
    for i in range(-K,K+1):
        now = cdf(i)
        weights.append(scaled_floor(now-prev))
        prev = now
    check(sum(weights)==99999174 and min(weights)>=0, "Truncated integer mass = 99999174")
    states = [scaled_floor(exp(-I(abs(j))/(2*scale))) for j in range(-K,K+1)]
    # For the two signs the continuations are convolutions with weights
    # and reversed weights. The value function stays even. One convolution
    # and its reflection therefore give both. Integer packing in base 2^64
    # is exact since no coefficient exceeds N^2 < 2^64.
    def pack(arr):
        return int.from_bytes(b''.join(x.to_bytes(8,'little') for x in arr),'little')
    w = pack(weights)
    for _ in range(32):
        prod = (pack(states)*w).to_bytes(8*(4*K+1),'little')
        conv = [int.from_bytes(prod[8*i:8*i+8],'little') for i in range(K,3*K+1)]
        states = [min(a,d)//N for a,d in zip(conv,reversed(conv))]
    check(states[K]==31305900, "Rounded-copy value at zero = 31305900")
    return c**(-16)*exp(-I(8)/scale)*states[K]/(2*N)

def stronger_extension():
    # No use of the 0.037 mixture capacity estimate is required here.
    copy = integer_bellman()
    u = 3-2/sqrt(c)
    redraw = (1-u**16/sqrt(I(128)))/2
    all_archive = (9*copy+redraw)/10
    direct = cube_bound(32)
    check(copy>I('.0427764'),"Rounded sign lower bound on a copy",copy)
    check(redraw>I('.3563546'),"Second moment lower bound on a redraw",redraw)
    check(all_archive>I('.07413'),"Stronger all-archive lower bound",all_archive)
    check(all_archive-direct>I('.02174'),"Stronger all-archive gap",all_archive-direct)

if __name__ == '__main__':
    run()
    stronger_extension()
