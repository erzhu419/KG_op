"""Exact low-order identities only. No optimization."""
from math import prod, comb
from fractions import Fraction as Q
from itertools import product


def fall(n, r):
    return prod(n-i for i in range(r))


def terms(k):
    m = k.bit_length()-1
    p = 1 << m
    j = m+1
    h = (k & -k).bit_length()
    e = int(k == 2*p-1)
    f = lambda q: prod(k-2**i for i in range(q))
    ca = sum(comb(j, l)*(l-1) for l in range(2, j+e))
    cm = sum(comb(j, l)*(l-1) for l in range(2, j+1))
    assert ca == (j-2)*(p-1)+e*(j-1)
    assert cm == (j-2)*p+1
    assert f(j)*4 >= k**(j-1)*(k-p) and 3*f(h) >= k**h
    opt = 2*(k-p)*(2*p-k)  # 6 times integer loss
    out = []
    for l, q, c in [(2*p-1+e-k, j, ca*fall(k-3,j-2)),
                    (2*p-k, j, cm*fall(k-3,j-2)),
                    (2**(h-1), h, h*fall(k-2,h-1))]:
        a = 0
        for t in range(2, q):
            a = (k-2**t)*a + comb(t,2)*prod(k-2**i+1 for i in range(2,t))
        if q == h and h >= 2:
            c -= 2*prod(k-2**i+1 for i in range(2,h))
        base = Q(l*f(q), h*fall(k-2,h-1) if q == h else c)
        sharp = Q(l*f(q), c-l*a)
        assert 0 < base <= sharp <= opt
        out.append((base,sharp))
    assert not e or out[0] == out[1]
    return out


if __name__ == '__main__':
    for x, y, a, b in product(range(2), repeat=4):
        # x is full tuple and y is shortened tuple. Boolean products need x <= y.
        if x > y:
            continue
        w, p, q = x*(1-b), x*(1-a), y*a*(1-b)
        assert p*q == 0 and w*(p+q) == w and (w-p-q)**2 == p+q-w
    for k in (5,6,7,9,10,12,15,20,24,28,31,48,80,96,127,192,320,768):
        out = terms(k)
        if k in (6,7,12,24):
            print(k, *[str(a)+' -> '+str(b) for a,b in out])
    assert terms(6)[2][1] == Q(20,3)
    assert [a for a,b in terms(12)] == [Q(220,21), Q(1760,153), Q(352,27)]
    print('OK')
