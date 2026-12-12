"""Bound-only RCPSP/max diagnostic. The cluster executor calls one() once per case."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import NegativeCycleError, floyd_warshall

ARCHIVE = 'dfca470d6fcb6190beee944a1fc2dee0822755cc587399c270201ae9afe82159'
# Suite, original ID, Table 4 search-free lower bound, published feasible objective.
PANEL = [(200, 3, 531, 906), (200, 4, 583, 838), (200, 5, 533, 767),
         (200, 6, 558, 765), (200, 8, 559, 911), (500, 3, 1260, 1808),
         (500, 4, 1259, 2774), (1000, 6, 2315, 3508)]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def parse(dzn, cons, size):
    entries = [s.strip().split('=', 1) for s in dzn.decode().split(';') if s.strip()]
    require(len(entries) == 7, 'DZN schema')
    raw = {k.strip(): v.strip() for k, v in entries}
    n = size + 2
    require(int(raw['n_tasks']) == n and int(raw['n_res']) == 5, 'dimensions')

    def array(k, shape):
        v = raw[k]
        require(re.fullmatch(r'\[[\s\d|,\-]+\]', v), 'invalid integer array')
        return np.array([int(x) for x in re.findall(r'-?\d+', v)], dtype=np.int64).reshape(shape)

    dur = array('dur', (n,))
    cap = array('rcap', (5,))
    dem = array('rr', (5, n)).T
    lags = array('dcons', (int(raw['n_dc']), 3))
    require(np.all((lags[:, (0, 2)] >= 1) & (lags[:, (0, 2)] <= n)), '1-based lags')
    require(np.all(dur >= 0) and np.all((dem >= 0) & (dem <= cap)), 'durations/demands')
    lines = cons.decode().strip().splitlines()
    rhs = int(lines[0])
    require(1 <= rhs <= 3, 'row rhs')
    weights = np.zeros(n, dtype=np.int64)
    for line in lines[1:]:
        w, i = map(int, line.split())
        require(0 <= i < n and 0 < w <= rhs and weights[i] == 0, '0-based row')
        weights[i] = w
    require(weights.any(), 'empty row')
    return dur, cap, dem, lags, weights, rhs


def verify_row(dem, cap, weights, rhs):
    """Fail on the first resource-feasible overweight subset of any size."""
    ids = sorted(np.flatnonzero(weights), key=lambda i: -weights[i])
    cap = tuple(map(int, cap))
    costs = [tuple(map(int, dem[i])) for i in ids]
    visited = 0

    def visit(first, rem, value):
        nonlocal visited
        for j in range(first, len(ids)):
            cost = costs[j]
            visited += 1
            if any(x > r for x, r in zip(cost, rem)):
                continue
            total = value + weights[ids[j]]
            require(total <= rhs, 'invalid occupancy inequality')
            visit(j + 1, tuple(r - x for r, x in zip(rem, cost)), total)

    visit(0, cap, 0)
    return visited


def close_lags(n, lags):
    # Negate longest path lengths. Sparse storage must retain explicit zero edges.
    arcs = {}
    for i, lag, j in lags:
        edge = (i - 1, j - 1)
        arcs[edge] = min(-lag, arcs.get(edge, -lag))
    graph = csr_matrix((list(arcs.values()), tuple(zip(*arcs))), shape=(n, n))
    try:
        dist = -floyd_warshall(graph, directed=True)
    except NegativeCycleError as error:
        raise ValueError("inconsistent network") from error
    require(np.all(dist.diagonal() == 0), 'inconsistent network')
    return np.where(np.isfinite(dist), dist, -10**12).astype(np.int64)


def matrices(dur, cap, dem, lower):
    resource = np.zeros((len(dur), len(dur)), dtype=bool)
    for col, c in zip(dem.T, cap):
        resource |= col[:, None] + col > c
    h = np.minimum(dur[:, None], dur)
    h = np.minimum(h, dur[:, None] - lower)
    h = np.minimum(h, dur - lower.T)
    h = np.maximum(0, h)
    h[resource] = 0
    return resource, h


def extend(clique, order, dur, resource, lower):
    """Insert the longest contiguous subinterval clear of every retained piece."""
    chosen = list(clique)
    left = [0] * len(chosen)
    right = [int(dur[i]) for i in chosen]
    used = set(chosen)
    for i in order:
        if i in used:
            continue
        clear = np.ones(int(dur[i]), dtype=bool)
        for j, a, b in zip(chosen, left, right):
            if not resource[i, j]:
                # For offset t, [s_i+t,s_i+t+1) precedes j if t+1<=Lij+a.
                lo = max(0, int(lower[i, j]) + a)
                hi = min(len(clear), b - int(lower[j, i]))
                if lo < hi:
                    clear[lo:hi] = False
                    if not clear.any():
                        break
        if clear.any():
            ends = np.flatnonzero(np.diff(np.r_[False, clear, False])).reshape(-1, 2)
            a, b = max(ends.tolist(), key=lambda ab: ab[1] - ab[0])
            chosen.append(i)
            left.append(a)
            right.append(b)
            used.add(i)
    return list(zip(chosen, left, right))


def certify(slices, dur, resource, lower):
    require(len({i for i, _, _ in slices}) == len(slices), 'duplicate task')
    for pos, (i, a, b) in enumerate(slices):
        require(0 <= i < len(dur) and 0 <= a < b <= dur[i], 'slice')
        for j, c, e in slices[:pos]:
            require(resource[i, j] or b <= lower[i, j] + c or
                    e <= lower[j, i] + a, 'unproved overlap')
    return sum(b - a for _, a, b in slices)


def window(group, heads, tails, dur):
    # Restrict this clique to all tasks with head >= r and tail >= q.
    ids = np.array(sorted(group, key=lambda i: -tails[i]), dtype=int)
    value = 0
    for r in np.unique(heads[ids]):
        subset = ids[heads[ids] >= r]
        value = max(value, int(r + (tails[subset] + dur[subset].cumsum()).max()))
    return value


def screen(dur, cap, dem, lags, weights):
    lower = close_lags(len(dur), lags)
    resource, h = matrices(dur, cap, dem, lower)
    ids = [int(i) for i in np.flatnonzero(dur)]
    scores = [weights, dur, resource @ dur, (h == 0) @ dur]
    orders = [sorted(ids, key=lambda i: (-score[i], -dur[i], i)) for score in scores]
    heads = lower.max(axis=0)
    tails = (lower + dur).max(axis=1) - dur
    results = {}
    windows = []
    best = []
    best_val = 0
    for name, ok in [('resource', resource), ('lag_clique', h == 0)]:
        values = []
        for order in orders:
            group = []
            for i in order:
                if ok[i, group].all():
                    group.append(i)
            values.append(int(dur[group].sum()))
            windows.append(window(group, heads, tails, dur))
            slices = extend(group, order, dur, resource, lower)
            val = certify(slices, dur, resource, lower)
            if val > best_val:
                best, best_val = slices, val
        results[name] = values
    results.update(windows=windows, critical_path=int((lower + dur).max()), slices=best_val, proof=best)
    return results


def one(index, archive):
    size, ident, published, ub = PANEL[index]
    require(digest(Path(archive).read_bytes()) == ARCHIVE, 'wrong checker release')
    prefix = f'cumulative-lifting-checker-master/instances/testset_ubo{size}_converted/psp{ident}'
    with ZipFile(archive) as z:
        names = {nm.casefold(): nm for nm in z.namelist()}
        dzn, cons = [z.read(names[prefix + suffix]) for suffix in ('.dzn', '.cons')]
    dur, cap, dem, lags, weights, rhs = parse(dzn, cons, size)
    checks = verify_row(dem, cap, weights, rhs)
    value = int((dur @ weights + rhs - 1) // rhs)
    require(value == published, 'Table 4 mismatch')
    stats = screen(dur, cap, dem, lags, weights)
    require(max(stats['critical_path'], stats['slices'], max(stats['windows']), value) <= ub, 'published UB exceeded')
    return dict(index=index, case=f'UBO{size}-{ident}', dzn=digest(dzn), cons=digest(cons),
                checked=checks, rhs=rhs, published=value, ub=ub, **stats)
