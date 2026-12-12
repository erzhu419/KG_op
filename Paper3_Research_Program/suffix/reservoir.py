"""Exact backward values on the fixed-order quota-and-cost diagram. Tiny fixtures only."""
from functools import lru_cache
from itertools import combinations
from fractions import Fraction as F
from math import comb

from pair_bound import inputs


def kernel(sample, earlier, q, size):
    """Integer weights over predecessor samples after including earlier."""
    if q < size:
        return [((earlier,)+sample, 1)]
    return ([(sample, q+1-size)] +
            [((earlier,)+sample[:j]+sample[j+1:], 1) for j in range(size)])


def value(costs, groups, quotas, budget, p, size):
    """r=2 or more. q is the number selected among as yet unprocessed indices."""
    costs, groups, quotas = inputs(costs, groups, quotas, budget, p)
    if type(size) is not int or size < 2:
        raise ValueError('sample size must be at least two')
    n = len(costs)
    root = (tuple(quotas), 0)
    layers = [{root: []}]
    for i in range(n):
        layer = {}
        for node in layers[-1]:
            need, spent = node
            for take in (False, True):
                rem = list(need)
                rem[groups[i]] -= int(take)
                used = spent+costs[i]*take
                if min(rem) < 0 or used > budget:
                    continue
                layer.setdefault((tuple(rem), used), []).append((node, take))
        layers.append(layer)

    @lru_cache(None)
    def go(pos, node, sample):
        q, m = sum(node[0]), len(sample)
        if m != min(q, size):
            raise ValueError('wrong sample size')
        if pos == 0:
            return F(p.get((), 0))
        i = pos-1
        values = []
        for parent, take in layers[pos][node]:
            if not take:
                values.append(go(i, parent, sample))
                continue
            reward = F(p.get((i,), 0))
            if m:
                reward += F(q, m)*sum(p.get((i, j), 0) for j in sample)
            if m >= 2:
                reward += F(comb(q, 2), comb(m, 2))*sum(
                    p.get((i,)+jk, 0) for jk in combinations(sample, 2))
            law = kernel(sample, i, q, size)
            weighted = sum(w*go(i, parent, a) for a, w in law)
            values.append(reward+weighted/sum(w for _, w in law))
        return max(values)

    return max(go(n, end, ()) for end in layers[-1] if not any(end[0]))
