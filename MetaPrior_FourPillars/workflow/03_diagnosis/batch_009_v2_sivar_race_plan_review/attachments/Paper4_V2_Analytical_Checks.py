"""Deterministic mathematical checks for the Paper 4 v2 pre-build review.

Run with Python 3 and mpmath 1.3.0. No data, simulation, or network calls.
The witness is checked twice, using point arithmetic and interval enclosures.
"""
from itertools import combinations, product
import mpmath as mp

mp.mp.dps = 60
Q = mp.mpf
tau = Q('0.05')
Phi = mp.ncdf

def bin_cdf(k, n, p):
    return mp.fsum(mp.binomial(n,j)*p**j*(1-p)**(n-j) for j in range(k+1))

def f_inv_norm(B, r):
    h, q = 1/Q(r), Q(r)/B
    u = 2/(B*(1-h))
    return ((1-h)**2*(1-q)*(1-2*q+2*q**2+u*(2+2*q-6*q**2)+u*u)
            / ((1+u)*(1+2*u)*(1+3*u)))

def offline_upper(D,M,B,r,b):
    assert B % r == 0
    n = B//r
    a = Q(r-1)/2
    T = n*a
    A0 = (1+mp.cosh(b)**(-a))/2
    KT = 2*mp.exp(Q(1)/8)*(1+2*b*mp.sqrt(T))
    return min(Q(1),(D-1)*(KT*A0**n)**M)

def ru_error(n,c,b):
    t = n*tau
    k = int(mp.ceil(t))
    v = ((k-1) + (t-k+1)**2)/t**2
    a = (c-mp.exp(-b))/mp.sqrt((1-c*c)*v)
    assert a > 0
    x = [Q(-2)+Q(j)/4 for j in range(25)]
    # CDF of kth largest of n iid standard Gaussians.
    F = [bin_cdf(k-1,n,Phi(-s)) for s in x]+[Q(1)]
    bound = F[0]+mp.fsum(Phi(-a*s)*(F[i+1]-F[i]) for i,s in enumerate(x))
    return v,a,bound

def rank_bound(p,h):
    p = sorted(p, reverse=True)
    if len(p) < h:
        return Q(0)
    return min([Q(1)]+[mp.fsum(p[j:])/(h-j) for j in range(h)])

def check_rank():
    # The equivalent fractional covering form follows by removing
    # the largest upper bounds. Verify against all discarded subsets.
    for n in range(1,5):
        for p in product([Q(0),Q('.1'),Q('.7'),Q(1)],repeat=n):
            for h in range(1,n+1):
                u = rank_bound(p,h)
                brute = min([Q(1)]+[mp.fsum(p[i] for i in range(n) if i not in A)/(h-j)
                    for j in range(h) for A in combinations(range(n),j)])
                assert mp.almosteq(u,brute)
                # Enough marginal capacity to attain u on a mass-u event.
                assert mp.fsum(min(x,u) for x in p)+mp.eps*12 >= h*u
    assert mp.almosteq(rank_bound([Q(1),Q('.02'),Q('.02')],2),Q('.04'))

def enclosed_witness():
    """Independent interval checks of the finite inequalities used in section 2.5.

    All inputs are integers or rational intervals. Normal CDFs use the
    integrated Taylor expansion of exp(-x^2/2), with Lagrange remainder.
    The F CDF uses the binomial expansion of the incomplete beta integral.
    """
    from math import comb, factorial
    I=mp.iv
    I.dps=52
    J=I.mpf
    signed=J([-1,1])
    b,c=J(2)/5,J(4)/5
    def normal(x):
        # term_j = (-1)^j x^(2j+1) / (2^j j! (2j+1))
        term=x
        s=J(0)
        for j in range(100):
            s+=term
            term=term*(-x*x)*(2*j+1)/(2*(j+1)*(2*j+3))
        return J(1)/2+(s+signed*abs(term))/I.sqrt(2*I.pi)
    def beta_cdf(x):
        # a=31/2. B(a,a) = pi*((30)!/(4^15 15!))^2/(30)!
        a=J(31)/2
        beta=I.pi*factorial(30)/(4**30*factorial(15)**2)
        assert x>0 and x<J(1)/2
        s,coeff=J(0),J(1)
        for j in range(100):
            s+=coeff/(a+j)
            coeff*=x*(j+1-a)/(j+1)
        # From j=100, absolute ratios are bounded by x < 1.
        rem=abs(coeff)/(a+100)/(1-x)
        return x**15*I.sqrt(x)*(s+signed*rem)/beta
    def bound(n):
        k=(n+19)//20
        t=J(n)/20
        sq=((k-1)+(t-k+1)**2)/(t**2)
        a=(c-I.exp(-b))/I.sqrt((1-c*c)*sq)
        assert a>0
        xs=[J(j)/4-2 for j in range(25)]
        F=[]
        for x in xs:
            p=normal(x)
            F.append(sum(comb(n,i)*(1-p)**i*p**(n-i) for i in range(k)))
        F.append(J(1))
        return F[0]+sum(normal(-a*x)*(F[j+1]-F[j]) for j,x in enumerate(xs))
    ch=(I.exp(b)+I.exp(-b))/2
    A=(1+1/(ch**3*I.sqrt(ch)))/2
    pe=2047*(2*I.exp(J(1)/8)*(1+2*b*I.sqrt(J(112)))*A**32)**24
    miss=J(9)/10*pe+J(2047)/20480
    g=I.exp(b)-I.exp(-b)
    r=I.sqrt(g*g+4*(1-c*c))
    e1=beta_cdf((r-g)/(2*r))
    ea,eb=bound(32),bound(64)
    assert pe<J('7.251e-8') and miss<J('.1')
    assert e1<J('.00031') and ea<J('.326877') and eb<J('.281691')
    u=e1+(ea+(1-ea)*eb)/2
    transfer=miss+(1-miss)*u
    direct=(1-J(353)/2048)/2
    assert transfer<J('.332661') and direct>J('.4138183')
    for name,x in [('Pe',pe),('sign',e1),('e32',ea),('e64',eb),
                   ('transfer bound',transfer),('direct lower',direct)]:
        print('Enclosure',name,x)
    print('Interval witness passed')


def run():
    check_rank()
    print('Rank checks passed')
    for B,n,r,m,na,nb in [(64,4,4,2,0,24),(128,8,4,2,0,48),(256,16,4,3,32,64)]:
        assert B==n*r+(m-1)*na+2*nb
        assert n*r*4==B
        print('B, screen, elimination, duel',B,n*r,(m-1)*na,2*nb)
    print('n, nominal tail mass in observations, P(no upper-tail draw), worst bias / range')
    for n in (6,12,20,24,32,48,64,96):
        j=int(mp.floor(n*tau))
        worst=(1-tau)*mp.binomial(n-1,j)*tau**j*(1-tau)**(n-1-j)
        direct=1-mp.fsum(min(1,Q(i)/(n*tau))*mp.binomial(n,i)*tau**i*(1-tau)**(n-i) for i in range(n+1))
        assert abs(worst-direct) < Q("1e-54")
        print(n,mp.nstr(n*tau,4),mp.nstr((1-tau)**n,9),mp.nstr(worst,9))
    grid = [2,4,8,16,32]
    for r in grid:
        print('depth, normalized weak coefficient, fixed-signal bound D=128',
              r,mp.nstr(f_inv_norm(256,r),10),mp.nstr(offline_upper(128,24,256,r,Q('.4')),10))
    assert max(grid,key=lambda r:f_inv_norm(256,r))==16
    assert min(grid,key=lambda r:offline_upper(128,24,256,r,Q('.4')))==8
    D = K = 2048
    b,c,rho = Q('.4'),Q('.8'),Q('.9')
    pe=offline_upper(D,24,256,8,b)
    miss=rho*pe+(1-rho)*(1-1/Q(D))
    gap=mp.exp(b)-mp.exp(-b)
    root=mp.sqrt(gap**2+4*(1-c**2))
    ratio=(root-gap)/(root+gap)
    e1=mp.betainc(Q(31)/2,Q(31)/2,0,ratio/(1+ratio),regularized=True)
    ea=ru_error(32,c,b)[-1]
    eb=ru_error(64,c,b)[-1]
    assert pe<Q('7.251e-8') and miss<Q('.1')
    assert e1<Q('.00031') and ea<Q('.327') and eb<Q('.282')
    u=e1+(ea+(1-ea)*eb)/2
    transfer=miss+(1-miss)*u
    rounded=Q('.1')+Q('.9')*(Q('.00031')+(Q('.327')+Q('.673')*Q('.282'))/2)
    direct=(1-Q(256+24*256//64+1)/K)/2
    assert transfer < rounded < Q('.333') < direct
    print('Constructive menu witness')
    for key,val in [('Pe upper',pe),('miss upper',miss),('sign error',e1),
                    ('e32 upper',ea),('e64 upper',eb),('transfer upper',transfer),
                    ('rounded upper',rounded),('direct lower',direct)]:
        print(key,mp.nstr(val,18))
    print('Direct calls at B=256:',[256+6144//h for h in (1,4,16,64,256)]+[256])
    print('Strict one-sided .025 zero-event upper at 80 draws',mp.nstr(1-Q('.025')**(1/Q(80)),10))
    enclosed_witness()
    print('PASS')

if __name__=='__main__':
    run()
