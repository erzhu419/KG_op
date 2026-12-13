"""Shared deterministic multi-swap warm start for canonical cubic knapsacks."""
from fractions import Fraction
from functools import cache
from itertools import chain
from math import lcm

import numpy as np

from ckp_phase1.h1_swap_cert import _Problem
from ordered.warm import exact_score, warm

MAX_STEPS_PER_START = 12
MAX_STEPS_PER_RESTART = 8


def _delta_22(g, h, d, i1, i2, j1, j2):
    """Swap two out for two in. h and d are the symmetric derivatives."""
    return (g[j1] + g[j2] - g[i1] - g[i2] + h[i1, i2] + h[j1, j2]
            - h[i1, j1] - h[i1, j2] - h[i2, j1] - h[i2, j2]
            + d[i1, i2, j1] + d[i1, i2, j2] - d[i1, j1, j2] - d[i2, j1, j2])


def _starts(problem, base):
    w = problem.w

    def pack(order, *, skip=False):
        bits = [0] * len(w)
        left = problem.capacity
        for i in order:
            if w[i] <= left:
                bits[i] = 1
                left -= w[i]
            elif not skip:
                break
        return tuple(bits)

    def by_density(profit):
        return sorted(range(len(w)), key=lambda i: Fraction(-int(profit[i]), w[i]))

    # The two permutations of the other coordinates give the same triple.
    cubic = problem.d.sum(axis=(1, 2)) // 2
    total = problem.c + problem.p.sum(axis=1) + cubic
    return dict.fromkeys((base, pack(problem.order), pack(by_density(total), skip=True),
                          pack(by_density(cubic))))


def _candidates(items, g, w, sign):
    """Interleave marginal and density ranks, using marginal alone for 2-for-2."""
    ids = items.tolist()
    marginal = sorted(ids, key=lambda i: sign * int(g[i]))
    # Scale to a common denominator to compare densities with Python integers.
    den = lcm(*w)
    density = sorted(ids, key=lambda i: sign * int(g[i]) * (den // int(w[i])))
    ranked = dict.fromkeys(chain.from_iterable(zip(marginal, density)))
    # All candidate lists go back into index order for gain ties.
    return (np.array(sorted(list(ranked)[:12]), dtype=np.intp),
            np.array(sorted(marginal[:10]), dtype=np.intp))


@cache
def _pair_indices(size):
    return np.triu_indices(size, k=1)


def _pairs(items):
    i, j = _pair_indices(len(items))
    return items[i], items[j]


def _best_move(problem, bits, w, slack, g, h):
    """Rows index additions, columns removals. Ties follow ordered.warm."""
    outside = np.flatnonzero(bits == 0)
    inside = np.flatnonzero(bits)
    d = problem.d
    gain, move = 0, None

    def consider(add, drop, delta):
        nonlocal gain, move
        if not delta.size:
            return
        cost = sum(w[j] for j in add) - sum(w[i] for i in drop)
        delta[cost > slack] = 0
        row, col = divmod(int(delta.argmax()), delta.shape[1])
        value = int(delta[row, col])
        if value <= 0 or value < gain:
            return
        candidate = (tuple(int(j[row, 0]) for j in add),
                     tuple(int(i[0, col]) for i in drop))
        if value > gain or candidate < move:
            gain, move = value, candidate

    j, i = outside[:, None], inside[None, :]
    consider((j,), (), g[j])
    consider((j,), (i,), g[j] - g[i] - h[i, j])

    lows, low10 = _candidates(inside, g, problem.w, 1)
    highs, high10 = _candidates(outside, g, problem.w, -1)
    i1, i2 = (idx[None, :] for idx in _pairs(lows))
    j1, j2 = (idx[:, None] for idx in _pairs(highs))
    j, i = highs[:, None], lows[None, :]
    consider((j,), (i1, i2), g[j] - g[i1] - g[i2] + h[i1, i2]
             - h[i1, j] - h[i2, j] + d[i1, i2, j])
    consider((j1, j2), (i,), g[j1] + g[j2] - g[i] + h[j1, j2]
             - h[i, j1] - h[i, j2] - d[i, j1, j2])

    i1, i2 = (idx[None, :] for idx in _pairs(low10))
    j1, j2 = (idx[:, None] for idx in _pairs(high10))
    consider((j1, j2), (i1, i2), _delta_22(g, h, d, i1, i2, j1, j2))
    return gain, move


def _perturbations(bits, g, weights):
    """Rank the selected items of a single incumbent, breaking ties by index."""
    selected = [i for i, bit in enumerate(bits) if bit]
    return (sorted(selected, key=lambda i: Fraction(int(g[i]), weights[i]))[:2],
            sorted(selected, key=lambda i: int(g[i]))[:3],
            sorted(selected, key=lambda i: -weights[i])[:2],
            sorted(selected, key=lambda i: -int(g[i]))[:1])


def _ascent(problem, w, start, steps, drop=()):
    """Optionally perturb and refill, then take strictly improving moves."""
    weights = problem.w
    bits = np.array(start, dtype=np.int8)
    if drop:
        # Hold out the drops during refill to force a perturbation. They are
        # eligible again for every move of steepest ascent.
        outside = np.flatnonzero(bits == 0).tolist()
        bits[drop] = 0
    selected = np.flatnonzero(bits).tolist()
    slack = problem.capacity - sum(weights[i] for i in selected)
    value, g, h = problem.expand(selected)

    def change(i, sign):
        nonlocal slack
        bits[i] += sign
        slack -= sign * weights[i]
        g[:] += sign * h[i]
        h[:] += sign * problem.d[i]

    if drop:
        den = lcm(*weights)
        scales = [den // weight for weight in weights]
        while True:
            # Re-rank after each addition using exact integer density ratios.
            j = max((i for i in outside if not bits[i] and weights[i] <= slack),
                    key=lambda i: int(g[i]) * scales[i], default=None)
            if j is None:
                break
            value += int(g[j])
            change(j, 1)

    for _ in range(steps):
        gain, move = _best_move(problem, bits, w, slack, g, h)
        if move is None:
            break
        add, remove = move
        for indices, sign in ((remove, -1), (add, 1)):
            for i in indices:
                change(i, sign)
        value += gain
    return value, bits.tolist(), g


def warm_s2b(C, P, D, W, B, *, budget_sec=0.45) -> tuple[list[int], int]:
    """Improve the frozen warm start and check the result against canonical terms.

    budget_sec is the nominal CPU budget retained for API compatibility.
    Fixed candidate and step limits keep the incumbent identical across workers.
    """
    base, base_score = warm(C, P, D, W, B)
    if all(base):
        return list(base), base_score
    weights, capacity = list(map(int, W)), int(B)
    arrays = [a if isinstance(a, np.ndarray) else np.asarray(a, dtype=object)
              for a in (C, P, D)]
    largest = max(int(a.max()) for a in arrays)
    n = len(weights)
    int64_safe = (n < 40 or (largest * max(1, n * n * n) < 2**58
                             and sum(weights) < 2**62))
    if not int64_safe:
        # Skip expensive object-tensor search. ordered.warm already validated
        # feasibility and rescored the unchanged selection with Python integers.
        return list(base), base_score
    problem = _Problem(*arrays, weights, capacity, largest, float('inf'))
    w = np.array(weights, dtype=np.int64 if sum(weights) < 2**63 else object)
    steps = 4 if problem.d.dtype == object else MAX_STEPS_PER_START
    # At equal score prefer inclusion at the first differing item.
    best_score, best_bits, g = max(
        (_ascent(problem, w, start, steps) for start in _starts(problem, base)),
        key=lambda result: result[:2])
    anchor = best_bits
    for drop in _perturbations(anchor, g, weights):
        value, candidate, _ = _ascent(problem, w, anchor, MAX_STEPS_PER_RESTART, drop)
        if (value, candidate) > (best_score, best_bits):
            best_bits, best_score = candidate, value

    if (best_score < base_score or sum(w for w, b in zip(weights, best_bits) if b) > capacity
            or exact_score(C, P, D, W, B, best_bits) != best_score):
        raise ArithmeticError('inconsistent Stage-2b warm incumbent')
    return best_bits, best_score
