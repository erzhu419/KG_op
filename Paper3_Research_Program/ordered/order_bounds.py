"""Order construction (Figure 1) and strong continuous bounds (18)-(19).

Use canonical P[i,j], D[i,j,k] at strictly increasing indices only. All data
are nonnegative integers and W must be positive. The order is a zero-based
list of original indices, so C[order] and W[order] are the new item vectors.
Only this preparatory step is implemented. Each start also requires its own
reduced LCKP' LP before the order for the final MIP can be chosen.

Prepared(P,D,W) validates and creates symmetric lookup tables once. Its
order_for(start) and bounds(B, order) are useful for all-start evaluation.
Charge preparation, all calls and all LPs to the timed arm. Never reuse
bounds by merely permuting them. No case or LP is read by this module.
"""
from fractions import Fraction
from math import inf, isfinite, lcm, nextafter
from operator import index
from typing import NamedTuple

import numpy as np


class Ordered(NamedTuple):
    """U[i,j], V[i], P[i,j], D[i,j,k] in permutation positions, zero padded."""
    U: np.ndarray
    V: np.ndarray
    P: np.ndarray
    D: np.ndarray


_I64 = (1 << 63) - 1


def _integer(x):
    if isinstance(x, np.ndarray) and x.ndim == 0:
        x = x.item()
    if isinstance(x, (bool, np.bool_)):
        raise ValueError('expected an integer, not a boolean')
    try:
        return index(x)
    except TypeError as exc:
        raise ValueError('expected an integer') from exc


def _array(data):
    # Preserve arbitrary Python integers even when inference would choose float.
    a = data if isinstance(data, np.ndarray) else np.asarray(data, dtype=object)
    if a.dtype.kind == 'O':
        a = np.array([_integer(x) for x in a.flat], dtype=object).reshape(a.shape)
    if a.dtype.kind not in 'iuO' or a.size == 0 or a.min() < 0:
        raise ValueError('expected nonempty nonnegative integer array')
    return a


def _up(num, den):
    """Least binary64 >= num/den, or fail if no finite bound exists."""
    q = num / den
    a, b = q.as_integer_ratio()
    if a * den < b * num:
        q = nextafter(q, inf)
    if not isfinite(q):
        raise OverflowError('bound exceeds binary64 range, use bounds_exact')
    return q


def _fill(values, start, weights, budget, scale):
    """Exact fractional knapsack on indices >= start. Return numerator, denominator."""
    if budget <= 0:
        return 0, 1
    # Two different densities for integral values differ by >= 1 / max(W)^2.
    tail = (j for j in range(start, len(weights)) if values[j])
    ranked = sorted(tail, key=lambda j: values[j] * scale // weights[j], reverse=True)
    total = 0
    for j in ranked:
        if budget < weights[j]:
            return total * weights[j] + budget * values[j], weights[j]
        budget -= weights[j]
        total += values[j]
        if not budget:
            break
    return total, 1


def _inner64(d, i, j, w, b, scale):
    """One row per anchor pair. All intermediates certified to fit signed int64."""
    a = d[i, j].astype(np.int64, copy=False)
    cap = np.maximum(b - w[i] - w[j], 0)
    # Entries outside the tail are zero. They can only follow positive values.
    rank = np.argsort(-((a * scale) // w), axis=1)
    sorted_w = w[rank]
    cumulative = np.cumsum(sorted_w, axis=1)
    full = cumulative < cap[:, None]
    # cap <= sum(W), so each row has a first item reaching or crossing cap.
    r = np.arange(i.size)
    k = full.sum(axis=1)
    sorted_a = np.take_along_axis(a, rank, axis=1)
    prior = sorted_a.sum(axis=1, where=full)
    den = sorted_w[r, k]
    take = cap - (cumulative[r, k] - den)
    num = prior * den + take * sorted_a[r, k]
    return zip(num.tolist(), den.tolist())


class Prepared:
    """Own validated symmetric lookup tables for one immutable instance."""

    def __init__(self, P, D, W):
        w, p, d = map(_array, (W, P, D))
        n = w.size
        if w.shape != (n,) or p.shape != (n, n) or d.shape != (n, n, n):
            raise ValueError('inconsistent W, P or D shape')
        if w.min() <= 0:
            raise ValueError('weights must be strictly positive')
        if np.tril(p).any() or np.tril(d).any() or np.tril(d.transpose(2, 0, 1)).any():
            raise ValueError('coefficients outside strictly increasing coordinates')
        self._n = n
        self._w = list(map(int, w))
        self._scale = max(self._w) ** 2
        self._total = sum(self._w)
        self._lcm = lcm(*self._w)
        # Disjoint support in each addition. Never multiply a coefficient by 2 or 6.
        self._p = p + p.T
        t = d + d.swapaxes(0, 1)
        self._d = t + t.transpose(0, 2, 1) + t.transpose(2, 0, 1)
        pm, dm = int(p.max()), int(d.max())
        # Each active pair holds P plus at most n prefix terms, summed over <=n items.
        acc_dtype = np.int64 if n * (pm + n * dm) <= _I64 else object
        self._pair = self._p.astype(acc_dtype, copy=False)
        self._triple = self._d.astype(acc_dtype, copy=False)
        self._fast = max(self._total, self._scale, self._scale * dm,
                         n * dm * max(self._w)) <= _I64
        self._ij = i, j = np.triu_indices(n, 1)
        row, k = np.nonzero(j[:, None] < np.arange(n))
        self._ijk = i[row], j[row], k

    def order_for(self, start):
        r = _integer(start)
        if not 0 <= r < self._n:
            raise ValueError('invalid starting index')
        remaining = np.ones(self._n, dtype=bool)
        a = self._pair.copy()
        w = self._w
        order = [r]
        while len(order) < self._n:
            remaining[r] = False
            a += self._triple[r]
            # For a remaining j, G[j] = sum over remaining p of
            # P[j,p] + sum over prefix q of D[q,j,p]. Repeated indices are zero.
            g = a[:, remaining].sum(axis=1).tolist()
            ids = np.flatnonzero(remaining).tolist()
            r = ids[0]
            for j in ids[1:]:
                if g[j] * w[r] < g[r] * w[j]:
                    r = j  # exact ties keep the smallest original index
            order.append(r)
        return order

    def bounds(self, B, order):
        """Return U,V rounded up independently from exact rationals, and exact P,D.

        The outer knapsack uses exact U before rounding. Caller must also handle
        any LP-side conversion of integer data or sums such as P+U and C+V.
        """
        return self._compute(B, order, _up, np.float64)

    def bounds_exact(self, B, order):
        """As bounds, with Fraction-valued U,V for audits or very large integers."""
        return self._compute(B, order, Fraction, object)

    def _compute(self, B, order, convert, dtype):
        n = self._n
        b = min(_integer(B), self._total)
        seq = [_integer(x) for x in order]
        if b < 0 or sorted(seq) != list(range(n)):
            raise ValueError('invalid capacity or permutation')
        idx = np.asarray(seq, dtype=np.intp)
        w = [self._w[j] for j in seq]
        p, d = np.zeros_like(self._p), np.zeros_like(self._d)
        i, j = self._ij
        p[i, j] = self._p[idx[i], idx[j]]
        x, y, z = self._ijk
        d[x, y, z] = self._d[idx[x], idx[y], idx[z]]
        if self._fast:
            inner = _inner64(d, i, j, np.array(w, dtype=np.int64), b, self._scale)
        else:
            inner = (_fill(d[r, s].tolist(), s+1, w, b-w[r]-w[s], self._scale)
                     for r in range(n) for s in range(r+1, n))
        # Empty anchor sets get zero by convention. An infeasible pair does NOT
        # remove P[i,j] from the fractional outer knapsack. No item is dropped.
        U = np.zeros((n, n), dtype=dtype)
        V = np.zeros(n, dtype=dtype)
        L = self._lcm
        for r in range(n):
            values = p[r].tolist()
            for s in range(r+1, n):
                num, den = next(inner)
                U[r, s] = convert(num, den)
                # A fractional fill has only one partial item, hence den | L.
                values[s] = values[s] * L + num * (L // den)
            vn, vd = _fill(values, r+1, w, b-w[r], self._scale)
            V[r] = convert(vn, vd * L)
        return Ordered(U, V, p, d)


def order_for(P, D, W, start):
    """Construct one order. Start and returned original indices are zero-based."""
    return Prepared(P, D, W).order_for(start)


def bounds(P, D, W, B, order):
    return Prepared(P, D, W).bounds(B, order)


def bounds_exact(P, D, W, B, order):
    return Prepared(P, D, W).bounds_exact(B, order)
