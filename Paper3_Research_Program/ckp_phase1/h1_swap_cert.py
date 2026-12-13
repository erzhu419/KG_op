"""H1 proof search for canonical nonnegative cubic knapsack instances.

Partition by cardinality, then independently by distance from two anchors.
Only integer bounds are committed. Eigenvectors and Cholesky factors are
proposals, with an integer residual check on the whole zero-sum subspace.
"""
from functools import cached_property, lru_cache
from heapq import heappop, heappush
from itertools import accumulate, combinations
from math import ceil, comb, isqrt
from time import process_time

import numpy as np

if __package__ and '.' in __package__:
    from ..ordered.warm import exact_score
elif __package__:
    from ordered.warm import exact_score
else:  # Also support a flat harness importing just this directory.
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ordered'))
    try:
        from warm import exact_score
    finally:
        sys.path.pop(0)


_I64 = (1 << 63) - 1
_ENUM_LIMIT = 1000
_ENUM_TOTAL = 20000


class _Cutoff(Exception):
    """Leave the in-progress parent's proof in force."""


def _check(stop):
    if process_time() >= stop:
        raise _Cutoff


def _helmert(n):
    """Column j (one-based) has j ones followed by -j, then zeros."""
    u = np.triu(np.ones((n, n), dtype=np.int64), 1)[:, 1:]
    j = np.arange(1, n)
    u[j, j-1] = -j
    return u


def _shift(h, theta):
    """Sufficient integer diagonal increment, or None on proposal failure.

    Scale each orthogonal integer Helmert column by a positive integer.
    Its 1-norm is at most 2s. Thus |M_ij| <= 4s² max|diag(theta)-H|,
    including partial sums of the two products. Bound ZZ' independently
    before multiplying. Accumulate residual norms with Python integers.
    """
    n = len(h)
    width = max(map(abs, theta)) + max(abs(int(h.min())), abs(int(h.max())))
    s = isqrt(_I64 // (16*n*max(width, 1)))
    if s < n:
        return None
    j = np.arange(1, n)
    u = _helmert(n) * (s // j)
    gram = j * (j+1) * (s // j)**2
    a = np.diag(np.array(theta, dtype=np.int64)) - h.astype(np.int64, copy=False)
    m = u.T @ a @ u
    try:
        z = np.rint(np.linalg.cholesky(m.astype(float)))
    except np.linalg.LinAlgError:
        return None
    if not np.max(np.abs(z)) <= isqrt(_I64 // (4*n)):
        return None
    z = z.astype(np.int64)
    error = np.abs(m - z @ z.T).sum(axis=1, dtype=object)
    # M + shift * U' U = ZZ' + a symmetric diagonally dominant
    # matrix with nonnegative diagonal. U spans 1-perp exactly.
    return max((e+g-1)//g for e, g in zip(error.tolist(), gram.tolist()))


def _certifies(h, theta):
    """Check a proposed diagonal independently, allowing one unit for error."""
    theta = list(map(int, theta))
    if len(theta) != len(h):
        return False
    if all(t >= sum(abs(int(x)) for x in row) for t, row in zip(theta, h)):
        return True
    shift = _shift(h, [t-1 for t in theta])
    return shift is not None and shift <= 1


def _uniform(h):
    """One certified upper eigenvalue on the zero-sum subspace."""
    if h.dtype != object:
        u = _helmert(len(h)).astype(float)
        u /= np.linalg.norm(u, axis=0)
        try:
            eig = np.linalg.eigvalsh(u.T @ h @ u)[-1]
            if np.isfinite(eig):
                theta = ceil(eig)+1
                shift = _shift(h, [theta]*len(h))
                if shift is not None:
                    return theta+shift
        except np.linalg.LinAlgError:
            pass
    return max(sum(abs(int(x)) for x in row) for row in h)


def _diagonals(h, inside):
    """Uniform and item-specific upper diagonals, in original profit units."""
    n = len(h)
    if n >= 2 and max(abs(int(h.min())), abs(int(h.max()))) < 1 << 48:
        u = _helmert(n).astype(float)
        u /= np.linalg.norm(u, axis=0)
        a = h.astype(float)
        weights = np.full(n, 0.5/max(1, n-len(inside)))
        weights[list(inside)] = 0.5/max(1, len(inside))
        # Minimize w.t + lambda_max(U' (H-diag(t)) U) by a few
        # subgradient steps. Each side contributes exactly r items.
        t = np.zeros(n)
        proposals = []
        try:
            for step in range(5):
                eig, vec = np.linalg.eigh(u.T @ (a - np.diag(t)) @ u)
                if step == 0:
                    scale = (eig[-1]-eig[0])/2
                proposals.append((float(weights @ t + eig[-1]), t+eig[-1]))
                t += (scale/(step+1)**0.5) * ((u @ vec[:, -1])**2 - weights)
        except np.linalg.LinAlgError:
            proposals = []
        if proposals:
            result = []
            for _, proposal in (proposals[0], min(proposals[1:], key=lambda x: x[0])):
                if not np.isfinite(proposal).all():
                    continue
                theta = [ceil(x)+1 for x in proposal]
                shift = _shift(h, theta)
                if shift is not None:
                    result.append([x+max(1, shift) for x in theta])
            if result:
                return result
    # Also covers arbitrarily large Python integers.
    return [[sum(abs(int(x)) for x in row) for row in h]]


def _dual(groups, r, capacity):
    """Exact minimum Lagrangian upper bound, floored for integer profits.

    Each group consists of (profit, signed weight) pairs and supplies r
    items. A selection defines a line profit - lambda * excess. Intersect
    active lines of opposite slope until no selection beats the crossing.
    """
    def line(num, den):
        chosen = [item for group in groups for item in
                  sorted(group, key=lambda p: num*p[1]-den*p[0])[:r]]
        return sum(p for p, w in chosen), sum(w for p, w in chosen)-capacity

    left, over = line(0, 1)
    if over <= 0:
        return left
    # The minimum-weight selection has nonpositive excess by feasibility.
    right, under = line(1, 0)
    while True:
        num, den = left-right, over-under
        value, excess = line(num, den)
        if value*den - num*excess == left*den - num*over:
            return (value*den - num*excess)//den
        if excess == 0:
            return value
        if excess > 0:
            left, over = value, excess
        else:
            right, under = value, excess


def _linear(groups, r, slack, extra):
    """Maximize the folded scores. Each group is in ascending cost order."""
    if extra > 48:
        return _dual(groups, r, slack)
    # A t-item state charges only the excess over the cheapest t items.
    # Taking item i as item t+1 costs w[i]-w[t] >= 0, even for drops.
    prev = {0: 0}
    for group in groups:
        dp = [prev] + [{} for _ in range(r)]
        for i, (value, cost) in enumerate(group):
            for t in range(min(r-1, i), -1, -1):
                delta = cost-group[t][1]
                if delta > extra:
                    break
                dest = dp[t+1]
                for used, profit in dp[t].items():
                    key = used+delta
                    if key <= extra and (key not in dest or dest[key] < profit+value):
                        dest[key] = profit+value
        prev = dp[r]
    return max(prev.values())


def _baseline(c, p, triple_top, w, capacity, k):
    """Pair-conditioned TopSum. Each selected triple is charged six times."""
    if k == 0:
        return 0, []
    pair = 3*p + triple_top
    v = 6*c + np.partition(pair, len(w)-k, axis=1)[:, len(w)-k+1:].sum(axis=1)
    values = list(map(int, v))
    return _dual([list(zip(values, w))], k, capacity)//6, values


def _count(costs, r, extra):
    """Count feasible swaps exactly up to the enumeration cutoff."""
    cap = _ENUM_LIMIT+1

    @lru_cache(None)
    def count(side, start, t, budget):
        if t == r:
            return 1 if side else count(1, 0, 0, budget)
        row = costs[side]
        total = 0
        for j in range(start, len(row)-(r-t)+1):
            if sum(row[j:j+r-t])-sum(row[t:r]) > budget:
                break
            left = budget - (row[j]-row[t])
            total += count(side, j+1, t+1, left)
            if total >= cap:
                return cap
        return total

    result = count(0, 0, 0, extra)
    count.cache_clear()
    return result


def _subsets(items, costs, r, extra, start=0, chosen=()):
    """Generate only subsets whose cheapest completion is affordable."""
    t = len(chosen)
    if t == r:
        yield chosen, extra
        return
    # Completing with the next r-t consecutive items minimizes cost.
    for j in range(start, len(items)-(r-t)+1):
        if sum(costs[j:j+r-t])-sum(costs[t:r]) > extra:
            break
        yield from _subsets(items, costs, r, extra-costs[j]+costs[t],
                            j+1, chosen+(items[j],))


class _Problem:
    def __init__(self, c, p, d, w, capacity, largest, stop):
        self.stop = stop
        self.w, self.capacity = w, capacity
        self.n = n = len(w)
        self.order = sorted(range(n), key=w.__getitem__)
        # At most n^3 terms in any tensor sum. The factor 64 covers
        # multiplicities, reduced coefficients and the signed residual
        # (|alpha_i| <= 3*largest). DP and weights use Python integers.
        dtype = np.int64 if 64*(n+1)**3*largest <= _I64 else object

        def convert(a):
            if a.dtype == object:
                return np.array(list(map(int, a.flat)), dtype=dtype).reshape(a.shape)
            return a.astype(dtype, copy=False)

        self.c, p, d = map(convert, (c, p, d))
        self.p = p + p.T
        t = d + d.swapaxes(0, 1)
        self.d = t + t.transpose(0, 2, 1) + t.transpose(2, 0, 1)

    @cached_property
    def slice_caps(self):
        """Both signs of each cubic slice, shared across anchors and k."""
        caps = []
        for h in self.d:
            _check(self.stop)
            caps.append((_uniform(h), _uniform(-h)))
        return caps

    def expand(self, selected):
        """F(a), gradient and off-diagonal Hessian at the binary anchor."""
        ids = list(selected)
        pairs = self.p[ids].sum(axis=0)
        cross = self.d[ids].sum(axis=0)
        triples = cross[ids].sum(axis=0)//2
        value = (int(self.c[ids].sum()) + int(pairs[ids].sum())//2
                 + int(triples[ids].sum())//3)
        return value, self.c+pairs+triples, self.p+cross

    @cached_property
    def residuals(self):
        """Fit D_ijk ~ alpha_i+alpha_j+alpha_k, rounding to nearest integer.

        The normal matrix has form a I + b 11', a=(n-2)(n-3)/2, b=n-2.
        Summing the fitted triple values gives sum(alpha)=sum(D)/C(n-1,2).
        Any rounding preserves the identity since the same alpha is used
        in both the residual and the linear term.
        """
        n = self.n  # Only needed when r >= 2, so n >= 4.
        x, y = np.triu_indices(n, 1)
        pair, k = np.nonzero(y[:, None] < np.arange(n))
        ijk = i, j, k = x[pair], y[pair], k
        values = self.d[ijk]
        total = int(values.sum())
        sizes = self.d.sum(axis=(1, 2))//2
        m = comb(n-1, 2)
        den = comb(n-2, 2)*m
        alpha = [(m*int(v)-(n-2)*total+den//2)//den for v in sizes]
        variants = [([0]*n, values)]
        if any(alpha):
            a = np.array(alpha, dtype=self.d.dtype)
            variants.append((alpha, values-a[i]-a[j]-a[k]))
        return ijk, variants


def _top_triples(problem, inside):
    """Signed prefix sums indexed by number of removals in the triple."""
    (i, j, k), variants = problem.residuals
    member = np.zeros(problem.n, dtype=np.int8)
    member[inside] = 1
    kind = member[i]+member[j]+member[k]
    tables = []
    for alpha, residual in variants:
        rows = []
        for t in range(4):
            signed = residual[kind == t]
            if t % 2:
                signed = -signed
            rows.append(np.sort(signed)[::-1].cumsum())
        tables.append((alpha, rows))
    return tables


class _Anchor:
    def __init__(self, problem, selected):
        self.problem = problem
        self.selected = set(selected)
        self.inside = [i for i in reversed(problem.order) if i in self.selected]
        self.outside = [i for i in problem.order if i not in self.selected]
        self.costs = ([-problem.w[i] for i in self.inside],
                      [problem.w[i] for i in self.outside])
        self.slack = problem.capacity + sum(self.costs[0])
        self.value, g, self.h = problem.expand(self.inside)
        self.g = list(map(int, g))

    def exchange(self):
        """Exact r=1 maximum, even when every feasible swap loses profit."""
        best = None
        w = self.problem.w
        for i in self.inside:
            for j in self.outside:
                if w[j]-w[i] <= self.slack:
                    value = self.value+self.g[j]-self.g[i]-int(self.h[i, j])
                    if best is None or value > best[0]:
                        best = value, i, j
        if best is not None:
            value, i, j = best
            return value, self.selected-{i} | {j}

    def enumerate(self, r, extra):
        """Exact signed expansion on the support of d."""
        d = self.problem.d
        best = -1
        for drop, budget in _subsets(self.inside, self.costs[0], r, extra):
            for add, _ in _subsets(self.outside, self.costs[1], r, budget):
                _check(self.problem.stop)
                if r <= 4:
                    signs = [(i, -1) for i in drop] + [(i, 1) for i in add]
                    value = self.value + sum(s*self.g[i] for i, s in signs)
                    value += sum(s*t*int(self.h[i, j])
                                 for (i, s), (j, t) in combinations(signs, 2))
                    value += sum(s*t*u*int(d[i, j, k])
                                 for (i, s), (j, t), (k, u) in combinations(signs, 3))
                else:
                    value = self.problem.expand(self.selected.difference(drop).union(add))[0]
                if value > best:
                    best = value
                    items = self.selected.difference(drop).union(add)
        return best, items

    @cached_property
    def tables(self):
        return _top_triples(self.problem, self.inside)

    @cached_property
    def diagonals(self):
        return _diagonals(self.h, self.inside)

    def bound(self, r, extra):
        """Bound a feasible r>=2 cell, keeping both halves in doubled units."""
        pure, mixed = comb(r, 3), r*comb(r, 2)
        bounds = []
        for alpha, rows in self.tables:
            cubic = sum(int(row[m-1]) for row, m in
                        zip(rows, (pure, mixed, mixed, pure)) if m)
            # The coefficient of alpha_i in the subtracted cubic is
            # d_i * ((-d_i)^2 - (2r-d_i^2))/2 = (1-r)*d_i.
            g = [2*(v+(1-r)*a) for v, a in zip(self.g, alpha)]
            for theta in self.diagonals:
                groups = ([(theta[i]-g[i], w) for i, w in zip(self.inside, self.costs[0])],
                          [(theta[i]+g[i], w) for i, w in zip(self.outside, self.costs[1])])
                linear = _linear(groups, r, self.slack, extra)
                bounds.append(self.value + linear//2 + cubic)
        return min(bounds)

    def slice_bound(self, r, extra):
        """Second certificate for cells with loose signed triple sums.

        Let b be the change from the cheapest r drops and r additions.
        Six times the nonlinear part of the expansion is exactly

          d' (3H + D[b]) d + sum_i (d_i-b_i) d' D_i d.

        For each differing item the last term costs at most 2r times
        the certified spectral cap of the corresponding signed slice.
        Charge omissions from b as a constant minus a selection credit.
        """
        drops, adds = self.inside, self.outside
        d = self.problem.d
        caps = self.problem.slice_caps
        h = 3*self.h + d[adds[:r]].sum(axis=0) - d[drops[:r]].sum(axis=0)
        # An item dearer than the r-th cheapest by more than extra
        # cannot occur. The corresponding coordinate of d is zero.
        support = []
        constant = 0
        groups = []
        for side, (items, costs) in enumerate(zip((drops, adds), self.costs)):
            group = []
            for t, (i, weight) in enumerate(zip(items, costs)):
                if weight-costs[r-1] > extra:
                    break
                support.append(i)
                if t < r:
                    penalty = -2*r*caps[i][side]
                    constant -= penalty
                else:
                    penalty = 2*r*caps[i][1-side]
                group.append(((6 if side else -6)*self.g[i]+penalty, weight))
            groups.append(group)
        theta = _uniform(h[np.ix_(support, support)])
        score = _linear(groups, r, self.slack, extra)
        return self.value + (score + constant + 2*r*theta)//6


class _Search:
    def __init__(self, data, warm_bits, warm_score, stop):
        self.data, self.stop = data, stop
        self.warm = {i for i, bit in enumerate(warm_bits) if bit}
        self.best, self.items = int(warm_score), self.warm
        c, p, d, w, b = data
        self.w = list(map(int, w))
        self.b = int(b)
        self.k_max = sum(weight <= self.b for weight in accumulate(sorted(self.w)))
        self.maxima = [int(a.max()) if a.size else 0 for a in (c, p, d)]
        # Already a complete certificate if no search time remains.
        self.bounds = [sum(comb(k, t)*m for t, m in enumerate(self.maxima, 1))
                       for k in range(self.k_max+1)]
        self.heap = []
        self.stats = dict(cells_total=0, cells_pruned=0, cells_enumerated=0,
                          subsets_enumerated=0, branch_nodes=0)
        self.times = dict(baseline=0., swaps=0., branch=0.)

    def offer(self, value, items):
        if value > self.best:
            self.best, self.items = value, items

    def baseline(self):
        _check(self.stop)
        self.problem = p = _Problem(*self.data[:3], self.w, self.b, max(self.maxima), self.stop)
        _check(self.stop)
        # One sort for all k. Repeated-index zeros can only tie real zeros.
        prefix = np.sort(p.d, axis=2)[:, :, ::-1].cumsum(axis=2)
        self.pivots = {}
        for k in range(self.k_max, 0, -1):
            _check(self.stop)
            top = prefix[:, :, k-3] if k >= 3 else 0
            upper, impact = _baseline(p.c, p.p, top, self.w, self.b, k)
            self.bounds[k] = min(self.bounds[k], upper)
            self.pivots[k] = max(p.order, key=impact.__getitem__)

    def centers(self, k):
        light = _Anchor(self.problem, self.problem.order[:k])
        self.offer(light.value, light.selected)
        if len(self.warm) == k:
            if self.warm == light.selected:
                return [light]
            return [light, _Anchor(self.problem, self.warm)]
        end = min(self.stop, process_time()+0.017)
        current = light
        while process_time() < end:
            move = current.exchange()
            if move is None or move[0] <= current.value:
                break
            self.offer(*move)
            current = _Anchor(self.problem, move[1])
        return [light] if current is light else [light, current]

    def partition(self, anchor):
        upper = 0
        stats = self.stats
        drops, adds = anchor.costs
        for r in range(min(len(drops), len(adds))+1):
            _check(self.stop)
            extra = anchor.slack-sum(drops[:r])-sum(adds[:r])
            if extra < 0:
                continue
            stats['cells_total'] += 1
            if r == 0:
                value, items = anchor.value, anchor.selected
            elif r == 1:
                value, items = anchor.exchange()
            else:
                count = _count(anchor.costs, r, extra)
                if count <= _ENUM_LIMIT and stats['subsets_enumerated']+count <= _ENUM_TOTAL:
                    value, items = anchor.enumerate(r, extra)
                    stats['subsets_enumerated'] += count
                else:
                    value, items = anchor.bound(r, extra), None
                    if value > max(upper, self.best):
                        value = min(value, anchor.slice_bound(r, extra))
            if items is not None:
                stats['cells_enumerated'] += 1
                self.offer(value, items)
            if value <= self.best:
                stats['cells_pruned'] += 1
            upper = max(upper, value)
        return upper

    def swaps(self):
        for k in sorted(range(self.k_max+1), key=self.bounds.__getitem__, reverse=True):
            if self.bounds[k] <= self.best:
                break
            _check(self.stop)
            for anchor in self.centers(k):
                if self.bounds[k] <= self.best:
                    break
                # Never combine cells across different partitions. Only a
                # completed partition can lower the previous slice bound.
                self.bounds[k] = min(self.bounds[k], self.partition(anchor))
            if self.bounds[k] > self.best:
                heappush(self.heap, (-self.bounds[k], k, (), tuple(self.problem.order),
                                     self.pivots[k]))

    def child(self, parent, k, fixed, free):
        """Substitute fixed ones, delete zeros, and bound the smaller CKP."""
        _check(self.stop)
        w = self.w
        q = k-len(fixed)
        if q < 0 or q > len(free):
            return
        cap = self.b-sum(w[i] for i in fixed)
        slack = cap-sum(w[i] for i in free[:q])
        if slack < 0:
            return
        # Free indices stay in weight order. An omitted cheap item must
        # be replaceable, and an included costly item must fit in one swap.
        if 0 < q < len(free):
            forced = tuple(i for i in free[:q] if w[free[q]]-w[i] > slack)
            possible = tuple(i for i in free[q:] if w[i]-w[free[q-1]] <= slack)
            fixed += forced
            cap -= sum(w[i] for i in forced)
            free = free[len(forced):q]+possible
            q -= len(forced)
        p = self.problem
        chosen = fixed+free[:q]
        self.offer(p.expand(chosen)[0], chosen)
        if q == 0 or q == len(free) or parent <= self.best:
            return
        offset, g, h = p.expand(fixed)
        c = g[list(free)]
        pairs = h[np.ix_(free, free)]
        top = 0
        if q >= 3:
            d = p.d[np.ix_(free, free, free)]
            d.partition(len(free)-q+2, axis=2)
            top = d[:, :, -(q-2):].sum(axis=2)
        value, impact = _baseline(c, pairs, top, [w[i] for i in free], cap, q)
        upper = min(parent, offset+value)
        if upper > self.best:
            pivot = free[max(range(len(free)), key=impact.__getitem__)]
            return -upper, k, fixed, free, pivot

    def branch(self):
        try:
            while self.heap and -self.heap[0][0] > self.best:
                # Retain the parent until BOTH children have certificates.
                neg, k, fixed, free, pivot = self.heap[0]
                rest = tuple(i for i in free if i != pivot)
                yes = self.child(-neg, k, fixed+(pivot,), rest)
                no = self.child(-neg, k, fixed, rest)
                heappop(self.heap)
                self.stats['branch_nodes'] += 1
                for child in (yes, no):
                    if child and -child[0] > self.best:
                        heappush(self.heap, child)
        finally:
            # Closed leaves are bounded by the incumbent. Preserve any
            # stronger per-k certificate from before item fixing.
            remaining = [self.best]*len(self.bounds)
            for neg, k, *_ in self.heap:
                remaining[k] = max(remaining[k], -neg)
            self.bounds = list(map(min, self.bounds, remaining))

    def run(self):
        if max(self.bounds) > self.best:
            for stage in (self.baseline, self.swaps, self.branch):
                start = process_time()
                try:
                    stage()
                except _Cutoff:
                    break
                finally:
                    self.times[stage.__name__] = process_time()-start
        bits = [int(i in self.items) for i in range(len(self.w))]
        score = exact_score(*self.data, bits)
        if score != self.best:
            raise ArithmeticError('inconsistent H1 incumbent')
        upper = max(score, max(self.bounds))
        closed = upper == score
        active = sorted((k for k, u in enumerate(self.bounds) if u > score),
                        key=self.bounds.__getitem__, reverse=True)
        self.stats.update(k_max=self.k_max, pruned_k=len(self.bounds)-len(active),
                          top_surviving_k=active[:5], per_k_bounds=self.bounds,
                          stage_times=self.times)
        numerical = float(upper) if upper <= 2**53 else None
        return dict(arm='H1', certified_upper=upper, numerical_upper=numerical,
                    best_score=score, best_bits=bits, certified_closed=closed,
                    numerical_closed=closed and numerical is not None,
                    status='certified' if closed else 'timelimit',
                    telemetry=self.stats)


def solve_arm(C, P, D, W, B, *, deadline, warm_bits, warm_score, finish_reserve=1.5) -> dict:
    """Use the caller's absolute CPU deadline and its checked warm start."""
    start = process_time()
    # Leave space for the last indivisible matrix operation and rescoring.
    search = _Search((C, P, D, W, B), warm_bits, warm_score, deadline-finish_reserve-0.015)
    # The worker guard sets BLAS thread limits before NumPy is imported.
    result = search.run()
    search.times['total'] = process_time()-start
    return result
