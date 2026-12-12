"""Arithmetic brackets for the ideal fractional LCKP' value in a given order.

The input is Prepared.bounds_exact (NOT binary64 gates). The numerical x
and row multipliers can be arbitrary finite binary64 suggestions. The returned bounds
are on the LP value, only the upper endpoint bounds the binary optimum above.
"""
from fractions import Fraction
from math import isfinite, lcm

import numpy as np

BASE = 1 << 36


def _scaled(value, denominator):
    if type(value) not in (int, Fraction) or denominator % value.denominator:
        raise ValueError('expected exact bounds with compatible denominators')
    return value.numerator*(denominator//value.denominator)


def bracket(C, W, B, ordered, x, dual):
    if not all(map(isfinite, [*x, *dual])):
        raise ValueError('invalid primal or dual suggestion')
    low, high = _interval(C, W, B, ordered, x, dual, BASE)
    if (high-low)*1_000_000 > max(1, high):
        # Large magnitudes can amplify the first grid's quantization error.
        finer = max(float(t).as_integer_ratio()[1] for t in [*x, *dual])
        if finer > BASE:
            lo, hi = _interval(C, W, B, ordered, x, dual, finer)
            low, high = max(lo, low), min(hi, high)
            if high < low:
                raise ArithmeticError('inconsistent certificates')
    return low, high


def _interval(C, W, B, ordered, x, dual, Q):
    def clip(v, high=Q):
        if Q == BASE:
            return round(min(high/Q, max(0.0, float(v)))*Q)
        num, den = float(v).as_integer_ratio()
        return min(high, max(0, num*(Q//den)))

    n = len(W)
    i, j = np.triu_indices(n-1, 1)
    m = len(i)
    if len(x) != n or len(dual) != n+m:
        raise ValueError('invalid primal or dual suggestion')
    w = list(map(int, W))
    b = int(B)
    X = [clip(v) for v in x]
    excess = sum(a*z for a, z in zip(w, X))-b*Q
    # Correct any infeasibility from solver tolerance or quantization.
    for h in sorted(range(n), key=w.__getitem__, reverse=True):
        if excess <= 0:
            break
        delta = min(X[h], (excess+w[h]-1)//w[h])
        X[h] -= delta
        excess -= delta*w[h]
    if excess > 0:
        raise ValueError('negative capacity')
    alpha = max(0, round(Fraction.from_float(float(dual[0]))*Q))
    gamma = [clip(z) for z in dual[1+m:]]+[0]
    beta = [clip(z, gamma[h]) for h, z in zip(i, dual[1:1+m])]
    # Exact integer dot products. Bound both dimensions before using int64.
    dtype = np.int64 if max(1, max(n, m)*int(ordered.D.max()))*Q < 2**63 else object
    rows = ordered.D[i, j].astype(dtype, copy=False)
    triples_at_x = (rows @ np.asarray(X, dtype=dtype)).tolist() if m else []
    triples_at_beta = (np.asarray(beta, dtype=dtype) @ rows).tolist() if m else [0]*n
    L = lcm(*w)**2
    c = list(map(int, C))
    lower = sum(a*z for a,z in zip(c,X))*L
    residual = [(a*Q-alpha*t+d)*L for a,t,d in zip(c,w,triples_at_beta)]
    cursor = 0
    for h in range(n-1):
        outer = _scaled(ordered.V[h], L)
        residual[h] += outer*(Q-gamma[h])
        tail = 0
        for k in range(h+1, n):
            pair = int(ordered.P[h,k])*L
            tail += pair*X[k]
            residual[k] += pair*gamma[h]
            if k < n-1:
                inner = _scaled(ordered.U[h,k], L)
                tail += min(inner*X[k], L*triples_at_x[cursor])
                residual[k] += inner*(gamma[h]-beta[cursor])
                cursor += 1
        lower += min(outer*X[h], tail)
    upper = alpha*b*L + sum(max(0, v) for v in residual)
    if upper < lower or cursor != m:
        raise ArithmeticError('bad certificate')
    return Fraction(lower, L*Q), Fraction(upper, L*Q)
