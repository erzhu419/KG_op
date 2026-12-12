"""Tiny signed cubic prefix bounds with two exact quotas and a capacity cap.

All variants use the same state graph and the given variable order. Nothing here
loads an instance or chooses an order. Reference code only, with dense tables.
"""
from fractions import Fraction
from itertools import combinations


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _homogeneous(raw, q, ids):
    """Store q(q-1) times each pair coefficient, or twice the objective for q<2."""
    f = raw[()]
    if q == 0:
        return {(): 2*f}
    if q == 1:
        return {(j,): 2*(f+raw[j,]) for j in ids}
    return {(j, k): 2*f + q*(raw[j,]+raw[k,]) + q*(q-1)*raw[j, k]
            for j, k in combinations(ids, 2)}


def _root_only(raw, q, ids):
    """One equality-preserving rewrite. All subsequent operations are raw."""
    result = {key: 0 for key in raw}
    denominator = q*(q-1) if q >= 2 else 2
    for key, value in _homogeneous(raw, q, ids).items():
        result[key] = Fraction(value, denominator)
    return result


def _skip(table, i):
    return {key: value for key, value in table.items() if not key or key[0] != i}


def _raw_take(raw, i, tail, p):
    result = {(): raw[()]+raw[i,]}
    for j in tail:
        result[j,] = raw[j,]+raw[i, j]
    for j, k in combinations(tail, 2):
        result[j, k] = raw[j, k]+p.get((i, j, k), 0)
    return result


def _pair_take(m, i, tail, p, q, scale):
    # scale=None means exact rational arithmetic. Other scales round upward
    # after the convex combination, including for negative numerators.
    if q == 1:
        return {(): m[i,]}
    if q == 2:
        return {(j,): m[i, j] for j in tail}
    result = {}
    for j, k in combinations(tail, 2):
        numerator = (q-2)*m[j, k] + m[i, j] + m[i, k]
        value = (Fraction(numerator, q) if scale is None else -((-numerator)//q))
        result[j, k] = value + (scale or 1)*(q-1)*(q-2)*p.get((i, j, k), 0)
    return result


def _join(left, right):
    return tuple({key: max(a[key], b[key]) for key in a} for a, b in zip(left, right))


def bounds(costs, groups, quotas, capacity, coefficients, *, merge=True):
    """Bound max sum p[I] prod(y[i] for i in I) over binary y in index order.

    Each group g=0,1 must select exactly quotas[g] items. Nonnegative integer
    costs may sum to any value <= capacity (int or Fraction). Polynomial keys
    are strictly increasing zero-based tuples of length 0..3, including () for
    the constant, and coefficients are signed integers. Missing terms are zero.
    Infeasible problems raise ValueError. Set merge=False for the unmerged tree.

    raw, root_once and pair_exact are unrounded upper bounds. pair_integer
    and pair_scaled include the final integer floor. Their pre-floor values
    are available as *_before_floor. Widths include the root and final layer.
    """
    costs, groups, quotas = inputs(costs, groups, quotas, capacity, coefficients, merge)
    n, p = len(costs), coefficients

    def feasible(i, left, spent):
        # The two groups partition the suffix. Cheapest completion is exact.
        for g, count in enumerate(left):
            available = sorted(costs[j] for j in range(i, n) if groups[j] == g)
            if count < 0 or count > len(available):
                return False
            spent += sum(available[:count])
        return spent <= capacity

    _check(feasible(0, quotas, 0), 'infeasible')
    ids, q0 = range(n), sum(quotas)
    raw = {key: p.get(key, 0) for d in range(3) for key in combinations(ids, d)}
    m = _homogeneous(raw, q0, ids)
    # This multiplier clears all denominators of the once-rewritten root.
    scale = max(1, q0*(q0-1))
    root = (raw, _root_only(raw, q0, ids), m, m, {k: scale*v for k, v in m.items()})
    states = {(quotas, 0, 0): root}
    widths = [1]
    merges = 0
    for i in ids:
        tail = range(i+1, n)
        layer = {}
        for (left, spent, history), tables in states.items():
            for take in (0, 1):
                rem = list(left)
                rem[groups[i]] -= take
                weight = spent+costs[i]*take
                if not feasible(i+1, rem, weight):
                    continue
                node = (tuple(rem), weight, 0 if merge else 2*history+take)
                if take:
                    q = sum(left)
                    nxt = (_raw_take(tables[0], i, tail, p),
                           _raw_take(tables[1], i, tail, p),
                           _pair_take(tables[2], i, tail, p, q, None),
                           _pair_take(tables[3], i, tail, p, q, 1),
                           _pair_take(tables[4], i, tail, p, q, scale))
                else:
                    nxt = tuple(_skip(t, i) for t in tables)
                if node in layer:
                    merges += 1
                    nxt = _join(layer[node], nxt)
                layer[node] = nxt
        states = layer
        widths.append(len(states))

    def maximum(index):
        return max(tables[index][()] for tables in states.values())

    unit, scaled = maximum(3), maximum(4)
    return dict(raw=maximum(0), root_once=maximum(1), pair_exact=Fraction(maximum(2), 2),
                pair_integer=unit//2, pair_scaled=scaled//(2*scale),
                pair_integer_before_floor=Fraction(unit, 2),
                pair_scaled_before_floor=Fraction(scaled, 2*scale),
                scale=scale, merges=merges, widths=tuple(widths))


def inputs(costs, groups, quotas, capacity, coefficients, merge=True):
    """Shared domain checks for the exact and rounded tiny examples."""
    costs, groups, quotas = tuple(costs), tuple(groups), tuple(quotas)
    n = len(costs)
    _check(len(groups) == n and len(quotas) == 2 and type(merge) is bool, 'shape or merge flag')
    _check(all(type(x) is int and x >= 0 for x in costs+quotas), 'cost or quota')
    _check(all(type(g) is int and g in (0, 1) for g in groups), 'group')
    _check(type(capacity) in (int, Fraction) and capacity >= 0, 'capacity')
    _check(isinstance(coefficients, dict), 'polynomial')
    p = coefficients
    for key, value in p.items():
        _check(type(value) is int and type(key) is tuple and len(key) <= 3
               and all(type(i) is int and 0 <= i < n for i in key)
               and all(i < j for i, j in zip(key, key[1:])), 'polynomial term')

    return costs, groups, quotas
