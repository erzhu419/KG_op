"""Section 4 warm start for a nonnegative cubic knapsack (F–W).

C, P, D, W, B are in ORIGINAL item order. The caller authenticates the
canonical arrays and controls timing and threading. Each pair/triple has one
coefficient, only at the strictly increasing indices. Weights are positive,
capacity and profits nonnegative, all integral. No solver or archive access.

Deterministic conventions for ties (the source does not specify them):
drop the lowest original index at equal loss density. At equal positive gain
use lexicographically smallest (incoming,) or (incoming, outgoing), so an
addition precedes a swap with the same incoming item.
"""
from itertools import combinations
from math import comb
from operator import index

import numpy as np


def _int(x):
    if isinstance(x, np.ndarray) and x.ndim == 0:
        x = x.item()
    if isinstance(x, (bool, np.bool_)):
        raise ValueError('expected an integer')
    try:
        return index(x)
    except TypeError as exc:
        raise ValueError('expected an integer') from exc


def _array(data):
    a = data if isinstance(data, np.ndarray) else np.asarray(data, dtype=object)
    if a.dtype.kind == 'O':
        # Object arithmetic must use Python integers, never fixed-width scalars.
        a = np.array([_int(x) for x in a.flat], dtype=object).reshape(a.shape)
    if a.dtype.kind not in 'iuO' or (a.size and a.min() < 0):
        raise ValueError('expected nonnegative integer coefficients and weights')
    return a


def _inputs(C, P, D, W, B):
    c, p, d, w = map(_array, (C, P, D, W))
    b = _int(B)
    n = w.size
    if c.shape != (n,) or w.shape != (n,) or p.shape != (n, n) or d.shape != (n, n, n):
        raise ValueError('expected shapes n, n*n, n*n*n, n')
    if b < 0 or (n and w.min() <= 0):
        raise ValueError('capacity must be nonnegative and weights strictly positive')
    for i in range(n):
        if p[i, :i+1].any() or d[i, :i+1, :].any() or d[:, i, :i+1].any():
            raise ValueError('P and D must use strictly increasing indices only')
    return c, p, d, list(map(int, w)), b


def _score(c, p, d, w, b, bits):
    bits = tuple(_int(x) for x in bits)
    if len(bits) != len(w) or any(x not in (0, 1) for x in bits):
        raise ValueError('expected one zero or one per item')
    selected = [i for i, x in enumerate(bits) if x]
    if sum(w[i] for i in selected) > b:
        raise ValueError('infeasible selection')
    return (sum(int(c[i]) for i in selected)
            + sum(int(p[ij]) for ij in combinations(selected, 2))
            + sum(int(d[ijk]) for ijk in combinations(selected, 3)))


def exact_score(C, P, D, W, B, bits):
    """Recompute from canonical terms with Python integers, rejecting overweight."""
    return _score(*_inputs(C, P, D, W, B), bits)


def warm(C, P, D, W, B):
    """Return (tuple of 0/1 in original order, Python int score)."""
    c, p, d, w, b = _inputs(C, P, D, W, B)
    n = len(w)
    if sum(w) <= b:
        bits = (1,) * n
        return bits, _score(c, p, d, w, b, bits)

    # Nonnegative data: every partial reduction, marginal and interaction is
    # bounded by the sum over all distinct monomials. Use object arithmetic
    # if the conservative bound cannot certify signed int64. Comparisons and
    # weight sums are always in Python integers.
    bound = sum(comb(n, degree) * int(a.max()) for degree, a in enumerate((c, p, d), 1))
    dtype = np.int64 if bound <= (1 << 63) - 1 else object
    cc, pp, dd = (a.astype(dtype, copy=False) for a in (c, p, d))

    # Initially all items are selected. For any i, marginal[i] sums the
    # terms containing i whose other items are selected. cross[i,j] sums
    # the terms containing i and j whose possible third item is selected.
    marginal = cc.copy()
    marginal += pp.sum(axis=0)
    marginal += pp.sum(axis=1)
    for axes in ((0, 1), (0, 2), (1, 2)):
        marginal += dd.sum(axis=axes)
    upper = pp.copy()
    for axis in range(3):
        upper += dd.sum(axis=axis)
    cross = upper + upper.T
    selected = [1] * n
    weight = sum(w)

    def change(j, sign):
        nonlocal weight
        # For each other pair, exactly one of these slices can contribute.
        interactions = dd[j, :, :] + dd[:, j, :] + dd[:, :, j]
        if sign == 1:
            marginal[:] += cross[:, j]
            cross[:] += interactions
            cross[:] += interactions.T
        else:
            marginal[:] -= cross[:, j]
            cross[:] -= interactions
            cross[:] -= interactions.T
        selected[j] += sign
        weight += sign * w[j]

    while weight > b:
        loss = marginal.tolist()
        drop = None
        for j, active in enumerate(selected):
            if active and (drop is None or loss[j] * w[drop] < loss[drop] * w[j]):
                drop = j
        change(drop, -1)

    while True:
        delta = marginal.tolist()
        active = [j for j in range(n) if selected[j]]
        gain, move = 0, None
        for i in range(n):
            if selected[i]:
                continue
            excess = weight + w[i] - b
            if excess <= 0:
                if delta[i] > gain:
                    gain, move = delta[i], (i,)
                # For the same entrant an exchange can never improve on adding.
                continue
            for j in active:
                if excess > w[j]:
                    continue
                improvement = delta[i] - delta[j] - int(cross[i, j])
                if improvement > gain:
                    gain, move = improvement, (i, j)
        if move is None:
            break
        if len(move) == 2:
            change(move[1], -1)
        change(move[0], 1)

    bits = tuple(selected)
    return bits, _score(c, p, d, w, b, bits)
