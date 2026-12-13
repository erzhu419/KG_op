"""Fixed-cardinality quadratic masters with priced cubic upper envelopes.

The LP supplies trial multipliers. Both the rows and the final Lagrangian
certificate are checked in integer arithmetic. No triple is an LP column.
"""
import heapq
from math import comb, inf, isfinite, nextafter
from pathlib import Path
import sys
from time import process_time

import highspy as hs
import numpy as np
from scipy import sparse

if __package__ and '.' in __package__:
    from ..ordered.warm import exact_score
else:  # The isolated harness imports the arm by its bare module name.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        from ordered.warm import exact_score
    finally:
        sys.path.pop(0)


_S = 1 << 16
_Y = 1 << 36
_STEPS = 32


def _fractional(v, w, budget, r):
    """Rowwise fractional knapsack with exactly r items, sorted by weight.

    Return floor(optimum) and dual prices a/b, mu/b. In each feasible
    row bracket the minimum of L*budget + top_r(v - L*w) by two supports
    of opposite slope. At their intersection either both are optimal, or
    the new support strictly improves one side. All comparisons are exact.
    Infeasible rows have no use as anchors and get zero.
    """
    lo_w = w[:, :r].sum(axis=1)
    lo_v = v[:, :r].sum(axis=1)
    hi_v, hi_w = np.zeros_like(budget), np.zeros_like(budget)
    first = True
    a = np.zeros_like(budget)
    b = np.ones_like(budget)
    mu = np.zeros_like(budget)
    total = np.zeros_like(budget)
    rows = np.flatnonzero(lo_w <= budget)
    stride = int(w.max()) * w.shape[1] + 1
    while rows.size:
        # Pack (adjusted profit, -weight) into one integer. The low part
        # breaks ties towards lighter items. Even the SUM of r weights is
        # < stride, so both totals can be recovered without an index gather.
        ranked = (b[rows]*stride)[:, None]*v[rows] - (a[rows]*stride+1)[:, None]*w[rows]
        ranked.partition(-r, axis=1)
        packed = ranked[:, -r:].sum(axis=1)
        weight = (-packed) % stride
        score = (packed + weight) // stride
        profit = (score + a[rows]*weight) // b[rows]
        mu[rows] = -((-ranked[:, -r]) // stride)
        total[rows] = (score + a[rows] * budget[rows]) // b[rows]
        if first:
            first = False
            done = weight <= budget[rows]
        else:
            done = ((weight == budget[rows]) |
                    (score == b[rows] * lo_v[rows] - a[rows] * lo_w[rows]))
        heavy = weight > budget[rows]
        hi_v[rows[heavy]], hi_w[rows[heavy]] = profit[heavy], weight[heavy]
        lo_v[rows[~heavy]], lo_w[rows[~heavy]] = profit[~heavy], weight[~heavy]
        rows = rows[~done]
        a[rows] = hi_v[rows] - lo_v[rows]
        b[rows] = hi_w[rows] - lo_w[rows]
    return total, a, b, mu


class _Problem:
    """Shared pair indices and the three incidences of each unordered triple."""

    def __init__(self, C, P, D, W, B):
        self.n = n = len(W)
        self.c, self.w = C.astype(np.int64, copy=False), W.astype(np.int64, copy=False)
        self.B = B
        self.i, self.j = i, j = np.triu_indices(n, 1)
        self.m = m = len(i)
        self.p = P[i, j].astype(np.int64)
        self.residual = B - self.w[i] - self.w[j]
        ids = np.zeros((n, n), dtype=np.intp)
        ids[i, j] = ids[j, i] = np.arange(m)
        ij, l = np.nonzero(j[:, None] < np.arange(n))
        self.pairs = np.array([ij, ids[i[ij], l], ids[j[ij], l]])
        self.other = np.array([l, j[ij], i[ij]])
        self.weight = self.w[self.other]
        self.d = D[i[ij], j[ij], l].astype(np.int64)
        self.dmax = int(self.d.max())

        # Exclude both endpoints. Prefix weights give exact completion tests.
        order = np.argsort(self.w, kind='stable')
        row, col = np.nonzero((order != i[:, None]) & (order != j[:, None]))
        self.rw = self.w[order[col]].reshape(m, n - 2)
        self.max_k = 2 + (self.rw.cumsum(axis=1) <= self.residual[:, None]).sum(axis=1)
        self.by_pair = np.zeros((m, n), dtype=np.int64)
        self.by_pair[self.pairs, self.other] = self.d
        self.rv = self.by_pair[row, order[col]].reshape(m, n - 2)

    def baseline(self, bounds, incumbent, stop):
        """Nested integer knapsack bounds for all k, keeping earlier fallbacks.

        Optimize the fractional cardinality knapsack at each of three
        levels. Floor only bounds on integer sums. For a selected pair
        the inner sum is D over selected completions. Across all anchors
        each pair occurs twice and each triple six times.
        """
        n, w = self.n, self.w
        # Share all zero-price solutions. Only overweight prefixes need
        # a search for the optimal capacity price.
        ranked = np.argsort(-self.rv, axis=1, kind='stable')
        prefix = np.take_along_axis(self.rv, ranked, 1).cumsum(axis=1)
        load = np.take_along_axis(self.rw, ranked, 1).cumsum(axis=1)
        order = np.argsort(w)
        anchors, col = np.nonzero(order != np.arange(n)[:, None])
        other = order[col].reshape(n, n-1)
        partner_w = w[other]
        values = np.zeros((n, n), dtype=np.int64)
        for k in range(3, len(bounds)):
            if process_time() >= stop:
                return
            feasible = self.max_k >= k
            inner = prefix[:, k-3]
            # Screen smaller k with the same nesting at zero capacity
            # price. The diagonal zeros cannot displace a positive item.
            if k < len(bounds)-1:
                profits = np.where(feasible, 3*self.p + inner, 0)
                values[self.i, self.j] = values[self.j, self.i] = profits
                top = 6*self.c + np.partition(values, 1-k)[:, 1-k:].sum(axis=1)
                bounds[k] = min(bounds[k], int(np.partition(top, -k)[-k:].sum()) // 6)
                if bounds[k] <= incumbent:
                    continue
            rows = np.flatnonzero(feasible & (load[:, k-3] > self.residual))
            if rows.size:
                inner[rows] = _fractional(self.rv[rows], self.rw[rows],
                                          self.residual[rows], k-2)[0]
            profits = np.where(feasible, 3*self.p + inner, 0)
            values[self.i, self.j] = values[self.j, self.i] = profits
            v = values[anchors, order[col]].reshape(n, n-1)
            anchored = _fractional(v, partner_w, self.B-w, k-1)[0]
            top = (6*self.c + anchored)[order]
            total = _fractional(top[None, :], w[order][None, :], np.array([self.B]), k)[0]
            bounds[k] = min(bounds[k], int(total[0]) // 6)

    def initial_prices(self, k):
        total, a, b, mu = _fractional(self.rv, self.rw, self.residual, k-2)
        return np.array([a / (3*b), mu / (3*b)]), total

    def cut(self, k, prices, z=None):
        """Return integer coefficients in units 1/S, including upward tie splits.

        Each scaled D, mu and lambda*w is at most L in magnitude. Thus
        |q| <= 7L, and |a_p| <= 2nL + n*(7L+1) < 2**53 even before
        cancellation. Every int64 operation is safe and a_p/S is exact
        binary64. Clipping prices only changes which valid cut we use.
        """
        limit = (1 << 53) // (16*self.n)
        prices = np.asarray(prices)
        if (self.dmax*_S > limit or prices.shape != (2, self.m)
                or prices.dtype.kind not in 'biuf' or not np.isfinite(prices).all()):
            raise ValueError('unsafe price or coefficient')
        if z is not None:
            z = np.asarray(z)
            if z.shape != (self.m,) or z.dtype.kind not in 'biuf' or not np.isfinite(z).all():
                raise ValueError('invalid pair point')
        cap = np.array([limit // int(self.w.max()), limit])[:, None]
        lam, mu = np.rint(np.clip(prices, -cap/_S, cap/_S)*_S).astype(np.int64)
        lam = np.maximum(lam, 0)
        q = self.d*_S - (lam[self.pairs]*self.weight + mu[self.pairs]).sum(axis=0)
        positive = np.maximum(q, 0)
        if z is None:
            share = (positive + 2) // 3
        else:
            at = z[self.pairs]
            ties = at == at.min(axis=0)
            count = ties.sum(axis=0)
            share = ties * ((positive + count - 1) // count)
        coeff = lam*self.residual + mu*(k-2)
        for pair, part in zip(self.pairs, np.broadcast_to(share, self.pairs.shape)):
            np.add.at(coeff, pair, part)
        return coeff

    def price(self, k, z, initial, stop):
        """Projected Adam on Phi at the LP point, with weights rescaled to [0,1]."""
        scale = int(self.w.max())
        point = initial.copy()
        point[0] *= scale
        base = np.array([self.residual*z/scale, (k-2)*z])
        minimum = z[self.pairs].min(axis=0)
        live = minimum > 0
        p = self.pairs[:, live].copy()
        w = self.weight[:, live] / scale
        d, minimum = self.d[live], minimum[live]
        mean = np.zeros_like(point)
        square = np.zeros_like(point)
        best, value = point.copy(), np.inf
        steps = 0
        for t in range(1, _STEPS+1):
            if process_time() >= stop:
                break
            q = d - (point[0, p]*w + point[1, p]).sum(axis=0)
            current = (base*point).sum() + (minimum*np.maximum(q, 0)).sum()
            if current < value:
                best, value = point.copy(), current
            mass = minimum * (q > 0)
            grad = base.copy()
            for pair, weight in zip(p, w):
                grad[0] -= np.bincount(pair, mass*weight, minlength=self.m)
                grad[1] -= np.bincount(pair, mass, minlength=self.m)
            mean = 0.9*mean + 0.1*grad
            square = 0.999*square + 0.001*grad**2
            rate = self.dmax * .04 * (1 - .9*t/_STEPS)
            point -= rate * (mean/(1-.9**t)) / (np.sqrt(square/(1-.999**t)) + 1e-10)
            np.maximum(point[0], 0, out=point[0])
            steps = t
        best[0] /= scale
        return best, steps

    def rounded(self, k, x, incumbent):
        """Round, repair weight by swaps, then take the best improving exchange."""
        chosen = np.zeros(self.n, dtype=bool)
        chosen[np.argsort(-x, kind='stable')[:k]] = True
        while self.w[chosen].sum() > self.B:
            out = np.argmax(np.where(chosen, self.w, 0))
            incoming = np.argmin(np.where(chosen, self.B+1, self.w))
            chosen[out], chosen[incoming] = False, True
        if k < self.n:
            cross = np.zeros((self.n, self.n), dtype=np.int64)
            cross[self.i, self.j] = cross[self.j, self.i] = self.p + self.by_pair @ chosen
            # Twice each marginal. The cubic incident sum counts each triple twice.
            marginal = 2*self.c + cross @ chosen
            np.add.at(marginal, self.i, self.p*chosen[self.j])
            np.add.at(marginal, self.j, self.p*chosen[self.i])
            gain = marginal[:, None] - marginal - 2*cross
            slack = self.B - self.w[chosen].sum()
            valid = (~chosen[:, None] & chosen & (self.w[:, None]-self.w <= slack))
            gain[~valid] = 0
            if gain.max() > 0:
                incoming, out = np.unravel_index(gain.argmax(), gain.shape)
                chosen[out], chosen[incoming] = False, True
        # Avoid repeated validation of the whole tensor for losing moves.
        # Each selected triple appears in exactly three selected pair rows.
        live = chosen[self.i] & chosen[self.j]
        score = self.c[chosen].sum() + self.p[live].sum()
        score += self.by_pair[live][:, chosen].sum() // 3
        return chosen.astype(int).tolist() if score > incumbent else None


def _base_rows(data, k):
    """Integer CSR with the n+1 equality rows first, all remaining rows <=."""
    n, m, w, B = data.n, data.m, data.w, data.B
    i, j = data.i, data.j
    anchor = np.r_[i, j]
    z = np.tile(np.arange(m), 2)
    one = np.ones(2*m, dtype=np.int64)
    incident = sparse.csr_matrix((one, (anchor, z)), (n, m))
    weighted = sparse.csr_matrix((w[np.r_[j, i]], (anchor, z)), (n, m))
    complement = np.tile(w, (n, 1))
    np.fill_diagonal(complement, B)
    link = np.arange(2*m)
    rows = sparse.bmat([
        [sparse.csr_matrix(np.ones((1, n), dtype=np.int64)), None],
        [sparse.eye(n, dtype=np.int64)*(1-k), incident],
        [sparse.csr_matrix(w[None, :]), None],
        [sparse.diags(w-B, dtype=np.int64), weighted],
        [sparse.csr_matrix(complement), -weighted],
        [sparse.csr_matrix((-one, (link, anchor)), (2*m, n)),
         sparse.csr_matrix((one, (link, z)), (2*m, m))],
    ], format='csr')
    rows.resize(rows.shape[0], n+m+1)
    rhs = np.r_[k, np.zeros(n, int), B, np.zeros(n, int), np.full(n, B), np.zeros(2*m, int)]
    return rows, rhs


def _separate(data, x, z):
    """Separate lower McCormick links and both families of BQP triangles."""
    n, m = data.n, data.m
    triples = z[data.pairs]
    total = triples.sum(axis=0)
    items = x[data.other]
    violation = np.r_[x[data.i] + x[data.j] - z - 1,
                      items.sum(axis=0) - total - 1,
                      (total - 2*triples - items).ravel()]
    hits = np.flatnonzero(violation > 1e-4)
    if len(hits) > 200:
        hits = hits[np.argpartition(violation[hits], -200)[-200:]]
    indices, values, starts, rhs = [], [], [0], []
    for h in hits:
        if h < m:
            indices.extend([data.i[h], data.j[h], n+h])
            values.extend([1, 1, -1])
            rhs.append(1)
        else:
            kind, e = divmod(h-m, len(data.d))
            indices.extend(n + data.pairs[:, e])
            if kind == 0:
                indices.extend(data.other[:, e])
                values.extend([-1, -1, -1, 1, 1, 1])
                rhs.append(1)
            else:
                indices.append(data.other[kind-1, e])
                signs = [1, 1, 1, -1]
                signs[kind-1] = -1
                values.extend(signs)
                rhs.append(0)
        starts.append(len(indices))
    return (sparse.csr_matrix((values, indices, starts), (len(hits), n+m+1), dtype=np.int64),
            np.asarray(rhs, dtype=np.int64))


class _Incomplete(Exception):
    """Retain every existing slice bound after a solver interruption."""


class _TimeLimit(_Incomplete):
    """Only the CPU deadline or an explicit HiGHS time limit ended the solve."""


def _check(status):
    if status != hs.HighsStatus.kOk:
        raise _Incomplete(str(status))


class _Master:
    def __init__(self, data, k):
        self.data, self.k = data, k
        self.cost = np.r_[data.c, data.p, 1]
        self.box = np.r_[np.ones(data.n, bool), data.max_k >= k]
        self.blocks, self.cut_rows = [], []
        self.size = 0
        self.simplex_retries = 0
        h = self.solver = hs.Highs()
        for name, option in [('output_flag', False), ('threads', 1),
                             ('parallel', 'off'), ('random_seed', 0)]:
            _check(h.setOptionValue(name, option))
        if data.n >= 40:
            _check(h.setOptionValue('run_crossover', 'off'))
        _check(h.changeObjectiveSense(hs.ObjSense.kMaximize))
        _check(h.addCols(len(self.cost), self.cost, np.zeros(len(self.cost)),
                         np.r_[self.box, hs.kHighsInf], 0, [], [], []))
        self._add(*_base_rows(data, k), equalities=data.n+1)
        self.prices, total = data.initial_prices(k)
        self.add_cut(data.cut(k, self.prices))
        self.add_cut(data.cut(k, np.zeros_like(self.prices)))
        # Independently bounding each selected pair's completion counts
        # each selected triple three times. This also limits spillover from
        # the uniform split of positive residuals onto unrelated pairs.
        self.add_cut((total*_S + 2) // 3)

    def _add(self, A, b, scale=1, equalities=0):
        if not len(b):
            return
        A.eliminate_zeros()
        lower = np.full(len(b), -hs.kHighsInf)
        lower[:equalities] = b[:equalities]
        _check(self.solver.addRows(len(b), lower, b, A.nnz, A.indptr, A.indices, A.data/scale))
        self.blocks.append((A, b, scale))
        self.size += len(b)

    def add_cut(self, coeff):
        row = np.r_[np.zeros(self.data.n, dtype=np.int64), -coeff, _S]
        self._add(sparse.csr_matrix(row[None, :]), np.array([0]), _S)
        self.cut_rows.append(self.size-1)

    def dual_upper(self, dual):
        """Floor the exact Lagrangian bound for any finite trial row prices.

        Snap to units 1/Y. Inequalities have nonnegative prices, equalities
        are free. Repair T's unbounded column before forming reduced costs.
        The sparse products below use Python ints in units 1/(S*Y).
        """
        dual = np.asarray(dual, dtype=float)
        if dual.shape != (self.size,) or not np.isfinite(dual).all() or not self.cut_rows:
            raise ValueError('invalid master dual')
        # Large binary64 values are already integral. Scale them after
        # conversion to Python int so even a very poor trial cannot overflow.
        y = [int(v)*_Y if v.is_integer() else round(v*_Y) for v in dual.tolist()]
        eq = self.data.n+1
        y[eq:] = [max(0, v) for v in y[eq:]]
        gap = _Y - sum(y[r] for r in self.cut_rows)
        if gap > 0:
            y[max(self.cut_rows, key=y.__getitem__)] += gap
        y = np.asarray(y, dtype=object)
        reduced = self.cost.astype(object) * (_S*_Y)
        value, start = 0, 0
        for A, b, scale in self.blocks:
            part = y[start:start+len(b)]
            start += len(b)
            value += (b * part).sum() * _S
            multipliers = np.repeat(part * (_S//scale), np.diff(A.indptr))
            np.subtract.at(reduced, A.indices, multipliers * A.data)
        if reduced[-1] > 0:
            raise ValueError('unbounded T residual')
        value += sum(v for v in reduced[:-1][self.box] if v > 0)
        return int(value // (_S*_Y))

    def solve(self, stop):
        h = self.solver
        # A simplex fallback applies only to the current LP.
        primary = 'ipm' if self.data.n >= 40 else 'choose'
        for method in (primary, 'simplex'):
            left = stop - process_time()
            if left <= 0:
                raise _TimeLimit('deadline')
            _check(h.setOptionValue('solver', method))
            # HiGHS accumulates wall time across runs of this same model.
            _check(h.setOptionValue('time_limit', h.getRunTime() + left))
            if method == 'simplex':
                self.simplex_retries += 1
            status = h.run()
            model = h.getModelStatus()
            if model == hs.HighsModelStatus.kTimeLimit:
                raise _TimeLimit('LP time limit')
            if status == hs.HighsStatus.kOk and model == hs.HighsModelStatus.kOptimal:
                break
            left = stop - process_time()
            if left <= 0:
                raise _TimeLimit('deadline')
            recoverable = status == hs.HighsStatus.kWarning or model == hs.HighsModelStatus.kUnknown
            if method == 'simplex' or not recoverable or left <= .25:
                raise _Incomplete(f'{status} {model}')
        sol = h.getSolution()
        objective = h.getObjectiveValue()
        u, dual = np.asarray(sol.col_value), np.asarray(sol.row_dual)
        if (not sol.value_valid or not sol.dual_valid or not isfinite(objective)
                or u.shape != self.cost.shape or dual.shape != (self.size,)
                or not np.isfinite(u).all() or not np.isfinite(dual).all()):
            raise _Incomplete('invalid LP solution')
        n = self.data.n
        return objective, dual, np.clip(u[:n], 0, 1), np.clip(u[n:-1], 0, 1)


def _largest(a):
    return max(map(int, a.flat)) if a.dtype.kind == 'O' else int(a.max())


def _small(C, P, W, B, k_max):
    """Exact optima and a best support for k <= 2, including wide integers."""
    if not k_max:
        return [0], ()
    safe = 2*_largest(W) < (1 << 63) and 2*_largest(C) + _largest(P) < (1 << 63)
    if not safe:
        one, i = max((int(C[i]), i) for i in range(len(C)) if int(W[i]) <= B)
        if k_max == 1:
            return [0, one], (i,)
        two, a, b = max((int(C[a])+int(C[b])+int(P[a, b]), a, b)
                        for b in range(len(C)) for a in range(b) if int(W[a])+int(W[b]) <= B)
    else:
        w, c = W.astype(np.int64, copy=False), C.astype(np.int64, copy=False)
        i = int(np.argmax(np.where(w <= B, c, -1)))
        one = int(c[i])
        if k_max == 1:
            return [0, one], (i,)
        left, right = np.triu_indices(len(c), 1)
        gain = c[left]+c[right]+P[left, right].astype(np.int64)
        p = np.argmax(np.where(w[left]+w[right] <= B, gain, -1))
        two, a, b = int(gain[p]), int(left[p]), int(right[p])
    return [0, one, two], (a, b) if two > one else (i,)


def _safe_size(n, c, p, d, w):
    # Largest outer item value. Each support uses <= n items. Bound
    # both products in the packed sum, with stride <= n*w+1.
    v = max(1, 6*c + n*(3*p + n*d))
    return (4*n*n*v*w*(n*w+1) < 1 << 63
            and d*_S <= (1 << 53) // (16*n)
            and max(c, p, n*w) < 1 << 53)


def _upper_float(upper: int) -> float | None:
    """Round a verified integer bound upward, including beyond 2**53."""
    try:
        value = float(upper)
    except OverflowError:
        return None
    if value < upper:  # Python compares float and int exactly.
        value = nextafter(value, inf)
    return value if isfinite(value) else None


def solve_arm(C, P, D, W, B, *, deadline, warm_bits, warm_score, finish_reserve=1.5) -> dict:
    """Solve under an absolute process CPU deadline, retaining every k's bound."""
    start = process_time()
    stop = deadline - finish_reserve
    n = len(W)
    weights = sorted(map(int, W))
    B = min(int(B), sum(weights))
    k_max, used = 0, 0
    for w in weights:
        if used+w > B:
            break
        used += w
        k_max += 1
    best, bits = int(warm_score), list(map(int, warm_bits))
    bounds, support = _small(C, P, W, B, k_max)
    if max(bounds) > best:
        bits = [int(i in support) for i in range(n)]
        best = max(bounds)
    times = dict(build=0., lp=0., certify=0., rounding=0., pricing=0.)
    data = None
    interruption = None
    incomplete = False
    if k_max >= 3:
        c, p, d = map(_largest, (C, P, D))
        # A valid fallback exists even before the first preprocessing step.
        bounds.extend(k*c + comb(k, 2)*p + comb(k, 3)*d for k in range(3, k_max+1))
        if k_max == n:
            bits = [1]*n
            best = exact_score(C, P, D, W, B, bits)
            bounds = [min(u, best) for u in bounds]
        elif not _safe_size(n, c, p, d, weights[-1]):
            interruption = 'integer range exceeds safe master arithmetic'
            incomplete = True
        elif process_time() < stop:
            data = _Problem(C, P, D, W, B)
            data.baseline(bounds, best, stop)
    times['baseline'] = process_time()-start
    initial = bounds.copy()
    active = [k for k, u in enumerate(bounds) if u > best]
    queue = [(-bounds[k], 0, k) for k in active]
    heapq.heapify(queue)
    masters, first, objectives = {}, {}, {}
    rounds = steps = lp_solves = bqp = 0
    while data is not None and queue and -queue[0][0] > best and process_time() < stop:
        _, visits, k = heapq.heappop(queue)
        try:
            if k not in masters:
                tick = process_time()
                masters[k] = _Master(data, k)
                times['build'] += process_time()-tick
            master = masters[k]
            tick = process_time()
            try:
                objective, dual, x, z = master.solve(stop)
            finally:
                times['lp'] += process_time()-tick
            lp_solves += 1
            tick = process_time()
            certified = master.dual_upper(dual)
            times['certify'] += process_time()-tick
            first.setdefault(k, certified)
            bounds[k] = min(bounds[k], certified)
            objectives[k] = min(objectives.get(k, objective), objective)
            tick = process_time()
            candidate = data.rounded(k, x, best)
            if candidate is not None:
                score = exact_score(C, P, D, W, B, candidate)
                if score > best:
                    bits, best = candidate, score
            times['rounding'] += process_time()-tick
            if bounds[k] <= best or process_time() >= stop:
                continue
            tick = process_time()
            master.prices, count = data.price(k, z, master.prices, stop)
            steps += count
            if count == _STEPS:
                master.add_cut(data.cut(k, master.prices, z))
                A, b = _separate(data, x, z)
                master._add(A, b)
                bqp += len(b)
                rounds += 1
            times['pricing'] += process_time()-tick
            heapq.heappush(queue, (-bounds[k], visits+1, k))
        except _Incomplete as exc:
            interruption = str(exc)
            incomplete = not isinstance(exc, _TimeLimit)
            break

    upper = max(best, max(bounds))
    closed = upper == best
    floating = _upper_float(upper)
    status = 'incomplete' if incomplete else 'certified' if closed else 'timelimit'
    cut0 = max(min(u, first.get(k, u)) for k, u in enumerate(initial))
    times['total'] = process_time()-start
    telemetry = dict(k_max=k_max, active_ks=active, lp_solves=lp_solves,
                     simplex_retries=sum(m.simplex_retries for m in masters.values()),
                     per_k_min_lp_objective={str(k): v for k, v in objectives.items()},
                     pricing_iters=rounds, pricing_steps=steps, bqp_cuts=bqp,
                     cuts_per_k={str(k): len(m.cut_rows) for k, m in masters.items()},
                     per_k_initial_upper={str(k): u for k, u in enumerate(initial)},
                     per_k_certified_upper={str(k): u for k, u in enumerate(bounds)},
                     per_k_cut0_upper={str(k): u for k, u in first.items()},
                     cut0_global_upper=max(best, cut0), stage_times=times)
    if interruption:
        telemetry['interruption'] = interruption
    return dict(arm='H2', certified_upper=upper, numerical_upper=floating, best_score=best,
                best_bits=bits, certified_closed=closed,
                numerical_closed=floating is not None and floating < best+1,
                status=status, telemetry=telemetry)
