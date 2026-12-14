"""Deterministic checks for Paper 4, Round 3, Proposition 4.

Run with Python 3.10+ and mpmath 1.3.0 (python Paper4_R3_Check.py).
No file inputs, simulation, optimizer, random seeds or network use.
Independent reconstruction from the R3 text. No author script is used.
The bounds use interval arithmetic with rational inputs plus exact
integer arithmetic. Printed decimal approximations are for readability.
This is a reproducibility aid, not a formally verified arithmetic library.
"""
from functools import lru_cache
from math import comb, factorial
from fractions import Fraction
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
    # P(|Z| <= z) for 0 <= z <= 4, or z = infinity.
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
    edges = list(range(17))+[None]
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


def cube_bound():
    # Integrate a step upper envelope with cuts 0,2,4,6 and infinity.
    cuts = (0,2,4,6)
    tails = [survival(56,2*x,-1) for x in cuts] + [I(0)]
    rival = sum((tails[k]-tails[k+1])*survival(56,104+2*x) for k,x in enumerate(cuts))
    return (1-survival(112,104)+127*rival+f_equal(56))/2


def erf_root(z):
    """Enclose erf(sqrt(z)) via a series with positive terms.

    For z <= 17 the term ratio beyond term 115 is less than one half.
    Twice the first omitted term therefore bounds the whole remainder.
    """
    if not (0 < z and z < 17):
        raise ArithmeticError("erf argument outside the certified range")
    t, v = one, one
    for k in range(1,116):
        t *= 2*z/(2*k+1)
        v += t
    return 2*sqrt(z/iv.pi)*exp(-z)*(v+I([0,2])*t*2*z/233)

@lru_cache(None)
def bin_cdfs(odds_ratio):
    # The ratio is an exact rational number. Resolve every sign by intervals.
    x = log(I(odds_ratio.numerator)/odds_ratio.denominator)+b
    if x < 0:
        return I(0),I(0)
    if not x > 0:
        raise ArithmeticError("Increase precision at a posterior cut")
    return tuple(erf_root(x*exp(-s*b)/(2*sh)) for s in [1,-1])


def copy_bound():
    # Represent each action's continuation as an interval matrix times w.
    # The opposite probe is obtained by reflection about prior 1/2.
    G = 64
    coeff = [None]*(G+1)
    for i in range(1,G):
        row = [I(0)]*(G+1)
        lo, hi = I(0),I(0)
        for j in range(G):
            x,y = (one,one) if j==G-1 else bin_cdfs(Fraction((j+1)*(G-i), i*(G-1-j)))
            ap, am = x-lo,y-hi
            P = (i*ap+(G-i)*am)/G
            row[j] += (j+1)*P-i*ap
            row[j+1] += i*ap-j*P
            lo,hi = x,y
        if not (sum(row).a <= 1 <= sum(row).b and all(v.a >= 0 for v in row)):
            raise ArithmeticError("Invalid posterior weights")
        coeff[i]=[(j,v) for j,v in enumerate(row) if v.b>0]
    w=[I(min(i,G-i))/G for i in range(G+1)]
    for n in range(32):
        u=[I(0)]+[sum(v*w[j] for j,v in row) for row in coeff[1:G]]+[I(0)]
        w=[I([min(x.a,y.a),min(x.b,y.b)]) for x,y in zip(u,reversed(u))]
    return w[G//2]


def f24(tenths):
    # F_{24,24}(exp(-tenths/10)).
    p=one/(1+exp(I(tenths)/10))
    return sum(comb(23,i)*p**i*(1-p)**(23-i) for i in range(12,24))


def supplementary():
    # In the single-row example the conditional errors are bounded by 7F and F.
    F = f_equal(28)
    oracle = I(120)/256 + I(8)/128*(7*F+F)/2
    check(oracle<I('.473545'),"Single-row comparison, 8-group direct witness",oracle)
    check(2*f24(5)<I('.233'),"Pooled voter, true bit zero",2*f24(5))
    check(f24(3)-f24(13)<I('.233'),"Pooled voter, true bit one",f24(3)-f24(13))
    p=I(233)/1000
    majority = 7*sum(comb(36,j)*p**j*(1-p)**(36-j) for j in range(18,37))
    check(majority<I('.003039'),"Pooled support error bound",majority)
    pooled=I('.003039')+f_equal(32)
    floor=(1-sqrt(1-c**(-32)))/2
    check(pooled<I('.016369') and I('.021078')<floor,"Pooled-direct upper bound",pooled)
    check(floor>pooled,"32-call sign floor",floor)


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

    for sign,cap in [(1,'.036796'),(-1,'.036311')]:
        u = jensen(sign)
        check(u<I(cap),f"17-interval Jensen upper bound, sign {sign}",u)
    p=I(27)/100
    slack=log(I(128))-I('2.96')+p*log(p)+(1-p)*log(1-p)-p*log(I(127))
    check(slack>I('.00084091'),"Fano slack at 0.27",slack)
    a = fano(80,I('.04'))
    check(I('.11488360')<a and a<I('.114884'),"Basic C=80 Fano calculation",a)
    for C,cap,lb in [(80,'.037','.135072'),(95,'.04','.06767035')]:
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

    tol=(I('.330899')-e)/(9*f/10)-I(127)/(128*9)
    check(tol>I('.57307') and tol<I('.57308'),"Eq. 15 tolerance at menu benchmark 0.330899",tol)
    check(e+f*127*z**48<min(menu[1149],fano(95,I('.04')))
          and 64*f_equal(95)<e,"Full-inheritance upper endpoints and menu loss at H=1")
    single=(1-survival(112,104)+(127*survival(56,104)+1)*f_equal(56))/2
    check(single<I('.059595'),"Single-bin upper bound",single)
    direct=cube_bound()
    check(direct<I('.054589') and direct<e,"Four-bin cube upper bound and fixed-policy loss at H=64",direct)
    check(menu[224]-r[48]>I('.2219'),"Menu lower bound less archive upper bound",menu[224]-r[48])
    check(r0-direct>I('.0543'),"Fixed archive lower bound less cube upper bound",r0-direct)
    redraw = (1-(2-1/c)**16/sqrt(I(128)))/2
    check(redraw>I('.35944306'),"Redraw lower bound",redraw)
    copy=copy_bound()
    check(copy>I('.04385090'),"64-grid chord lower bound on copy",copy)
    archive=(9*copy+redraw)/10
    check(archive>I('.07541011'),"Lower bound for every 48-task buyer with 32 probes",archive)
    check(archive-direct>I('.020821'),"Certified difference between bounds",archive-direct)
    supplementary()

if __name__ == '__main__':
    run()
