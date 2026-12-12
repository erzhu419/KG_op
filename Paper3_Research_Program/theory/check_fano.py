"""Two local cubic squares on the seven points of a Fano plane.
Test fixed polynomials by Boolean expansion. No optimization."""
from collections import Counter
from itertools import combinations
from functools import reduce
from operator import xor
from fractions import Fraction as F

if not __debug__:
    raise RuntimeError("Checks require assertions")

points = range(1,8)
triples = list(combinations(points,3))
def kind(s):
    k = len(s)
    assert 3 <= k <= 6
    if k==3:
        return "b" if reduce(xor,s) else "L"
    if k==4:
        return "A" if reduce(xor,s) else "Q"
    return "t" if k==5 else "X"

orbit=Counter(kind(s) for k in range(3,7) for s in combinations(points,k))
def expand(coefs):
    out = Counter()
    for s,c in coefs.items():
        for a,h in coefs.items():
            out[kind(set(s)|set(a))]+=c*h
    print('raw coefficients', dict(out))
    print('normalized', {k:F(out[k],orbit[k]) for k in orbit})
    return out

def sign(i):
    return 1 if i<4 else -1

A = {(4,a,b):sign(a) for a in (1,5) for b in (2,6,3,7)}
A.update({(4,a,b):-3*sign(a)*sign(b) for a in (2,6) for b in (3,7)})
v = lambda i: int(i==1)-int(i==2)
B = {s: sum(map(v,s))+2*v(reduce(xor,s)) for s in triples if reduce(xor,s)}
print('orbit sizes',dict(orbit))
a,b=expand(A),expand(B)

V = {(i,1,k):(-1)**i * (1 if k in (4,5) else -1) for i in (6,7) for k in (2,3,4,5)}
for i in (6,7):
    V[(i,2,3)] = (-1)**i
    V[(i,4,5)] = -(-1)**i
U = {s:4*(1 in s)+9*(reduce(xor,s)==1)-3 for s in triples if reduce(xor,s)}
u,w=expand(U),expand(V)

assert orbit == dict(L=7,b=28,A=28,Q=7,t=21,X=7)
assert a == dict(b=44,A=-112,Q=56,t=12)
assert b == dict(b=32,A=-88,Q=68,t=-24,X=12)
assert u == dict(b=264,A=-744,Q=492,t=-120,X=108)
assert w == dict(b=12,A=-24,Q=-12,t=36,X=-12)

def local_square(c,lam,q,t,x):
    totals = dict(b=10-lam,A=2*lam,Q=q,t=t,X=x)
    return 7*sum(F(c[k],orbit[k])*value for k,value in totals.items())

# Basis for all affine expressions in line, circuit, Fano-5, Fano-6 and
# rank-4 sextuple masses. Each of the last three is allowed to be signed.
for entry in range(-1,5):
    l,q,t,x,j=(F(i==entry) for i in range(5))
    e=local_square(u,l,q,t,x)
    h=local_square(w,l,q,t,x)
    assert e==660-438*l+492*q-40*t+108*x
    assert h==30-15*l-12*q+12*t-12*x
    # Rows ST and FT below are sums of squares under linear tests.
    def global_squares(c,d,r):
        st=(10-l+12*q+8*j) + c*c*l + d*d*(10-3*l) - 8*c*x + 2*d*(4*t-12*x)
        ft=3*(10-l)+4*t+6*(q-t)-12*(q+x+j)-2*r*(6*l-4*t)+2*r*r*(10-3*l)
        return st+F(2,3)*ft
    g=global_squares(2,F(3,2),F(3,4))
    assert g==60-14*l+8*q+F(44,3)*t-60*x
    assert g+F(2,3)*e+h==530-321*l+324*q
    # Final certificate in Section 11.4
    S=25*(10-l+12*q+8*j)+81*l+49*(10-3*l)-360*x+70*(4*t-12*x)
    T=3*(10-l)+4*t+6*(q-t)-12*(q+x+j)-2*(6*l-4*t)+2*(10-3*l)
    assert 3*S+50*T==75*global_squares(F(9,5),F(7,5),1)
    assert 3*S+50*T+45*e+55*h==36070-21858*l+22080*q
    # Independent check of a different combination using A and B.
    ga=global_squares(2,F(5,3),0)
    ac=local_square(a,l,q,t,x)
    bc=local_square(b,l,q,t,x)
    assert ac==110-67*l+56*q+4*t and bc==80-52*l+68*q-8*t+12*x
    assert 9*ga+69*ac+48*bc==11950-7185*l+7200*q
assert F(20,9)-F(2150,969)==F(10,2907)


assert F(146470,66018)==F(73235,33009)<F(2150,969)<F(20,9)
print('Uniform K=6 upper bound',F(73235,33009),'strict improvement',F(20,9)-F(73235,33009))
