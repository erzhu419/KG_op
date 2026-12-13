"""R44 controls. All deadlines are absolute process CPU times.

The ordered relaxations supply arithmetic upper bounds independently of SCIP.
Only exact rescoring of original-coordinate binary vectors supplies lower bounds.
"""
from bisect import bisect_right
from fractions import Fraction
from functools import lru_cache
from itertools import accumulate
from math import comb, floor, fsum, inf, isfinite, lcm, nextafter
from pathlib import Path
import sys
from time import process_time

import highspy as hs
import numpy as np
from pyscipopt import Model, quicksum
from scipy.sparse import csr_matrix, vstack

# The frozen ordered modules import one another as top-level modules.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ordered'))
try:
    from bracket import bracket
    from order_bounds import Prepared
    from ordered_control import Incomplete, _binary, _check_score, _left, _lift, _linear, _ok
    from reduced import assemble
    from warm import exact_score
finally:
    sys.path.pop(0)


def _upper_float(q: Fraction) -> float | None:
    """Round an exact upper bound toward +infinity, or omit it on overflow."""
    try:
        f = float(q)
    except OverflowError:
        return None
    if not isfinite(f):
        return None
    if Fraction.from_float(f) < q:
        f = nextafter(f, inf)
    return f if isfinite(f) else None


def _result(arm, bits, score, upper, numerical, status, telemetry):
    score = int(score)
    if upper is not None and upper < score:
        raise ArithmeticError('certificate contradicts a feasible solution')
    if numerical is not None and (not isfinite(numerical) or numerical < score):
        raise ArithmeticError('inconsistent numerical bound')
    closed = upper == score
    return dict(arm=arm, certified_upper=upper, numerical_upper=numerical,
                best_score=score, best_bits=list(map(int, bits)), certified_closed=closed,
                numerical_closed=(status == 'optimal' or
                                  (numerical is not None and Fraction(numerical) - score < 1 - 1e-6)),
                status='certified' if closed else status, telemetry=telemetry)


def _arithmetic_array(a, dtype):
    # An object array can itself contain fixed-width NumPy scalars.
    if dtype is object and a.dtype == object:
        return np.fromiter(map(int, a.flat), dtype=object, count=a.size).reshape(a.shape)
    return a.astype(dtype, copy=False)


def _starts(D, W, limit):
    """Total incident cubic profit per unit weight, ties by original index."""
    n = len(W)
    dtype = np.int64 if n*n*int(D.max()) < 2**63 else object
    d = _arithmetic_array(D, dtype)
    totals = sum(d.sum(axis=axes) for axes in ((0, 1), (0, 2), (1, 2)))
    density = max(range(n), key=lambda i: Fraction(int(totals[i]), int(W[i])))
    first = [0, int(np.argmax(W)), int(np.argmin(W)), density]
    return list(dict.fromkeys([*first, *range(n)]))[:limit]


def _joint_system(blocks):
    """One capacity row, then each order's gates and t <= profit row."""
    n = len(blocks[0][0])
    width = len(blocks[0][1][2]) - n
    cols = n + width * len(blocks) + 1
    parts = []
    for r, (order, (A, b, c)) in enumerate(blocks):
        start = n + r * width
        mapping = np.r_[order, np.arange(start, start + width)]
        # Keep only the first capacity row, remapped like all other x entries.
        gates = A if r == 0 else A[1:]
        parts.append(csr_matrix((gates.data, mapping[gates.indices], gates.indptr),
                                shape=(gates.shape[0], cols)))
        nz = np.flatnonzero(c)
        parts.append(csr_matrix((np.r_[-c[nz], 1.0], np.r_[mapping[nz], cols - 1],
                                 [0, len(nz) + 1]), shape=(1, cols)))
    matrix = vstack(parts, format='csr')
    matrix.sort_indices()
    rhs = np.zeros(matrix.shape[0])
    rhs[0] = blocks[0][1][1][0]
    profit = np.zeros(cols)
    profit[-1] = 1.0
    return matrix, rhs, profit


def _joint_linear(system, n, deadline):
    """Leave the unit slack columns unscaled for the large shared-x LP."""
    A, b, c = system
    model = hs.Highs()
    for option, value in [('output_flag', False), ('threads', 1), ('parallel', 'off'),
                          ('random_seed', 0), ('simplex_scale_strategy', 0)]:
        _ok(model.setOptionValue(option, value))
    upper = np.full(len(c), hs.kHighsInf)
    upper[:n] = 1
    _ok(model.addCols(len(c), c, np.zeros(len(c)), upper, 0, [], [], []))
    _ok(model.addRows(len(b), np.full(len(b), -hs.kHighsInf), b, A.nnz,
                      A.indptr, A.indices, A.data))
    model.setMaximize()
    _ok(model.setOptionValue('time_limit', _left(deadline, 'joint LP build')))
    _ok(model.run())
    solution = model.getSolution()
    value = model.getObjectiveValue()
    if (model.getModelStatus() != hs.HighsModelStatus.kOptimal or not isfinite(value)
            or not solution.value_valid or not solution.dual_valid):
        raise Incomplete('incomplete joint LP')
    return value, solution.col_value[:n], solution.row_dual


def _joint_dual(system, n, count, dual):
    """Certify the assembled dyadic LP using integer-scaled row multipliers.

    assemble rounds gates upward and aligns gate and profit coefficients.
    Its binary projections therefore still contain every feasible CKP score.
    For each block the v and s reduced costs are beta_ij - gamma_i
    and gamma_i - alpha_r. Project these multipliers onto the feasible
    intervals, then divide *all* multipliers by the total epigraph weight.
    """
    A, b, _ = system
    if len(dual) != len(b) or not all(map(isfinite, dual)):
        raise Incomplete('invalid joint multipliers')
    ratios = [max(0., float(y)).as_integer_ratio() for y in dual]
    scale = max(d for _, d in ratios)
    y = [a * (scale // d) for a, d in ratios]
    anchors = np.triu_indices(n - 1, 1)[0].tolist()
    block = len(anchors) + n
    total = sum(y[block::block])
    if not total:
        y[block::block] = [scale] * count
        total = scale * count
    for r in range(count):
        first = 1 + block * r
        gamma = first + len(anchors)
        alpha = y[block * (r + 1)]
        for i in range(n - 1):
            y[gamma + i] = min(y[gamma + i], alpha)
        for j, i in enumerate(anchors):
            y[first + j] = min(y[first + j], y[gamma + i])

    # All binary64 denominators are powers of two. Accumulate c - A' y
    # exactly, including the unbounded columns, before maximizing on the box.
    coeffs = A.data.tolist()
    unit = max(a.as_integer_ratio()[1] for a in coeffs)
    residual = [0] * A.shape[1]
    residual[-1] = total * unit
    columns = A.indices.tolist()
    for r, mult in enumerate(y):
        if mult:
            for pos in range(A.indptr[r], A.indptr[r + 1]):
                a, d = coeffs[pos].as_integer_ratio()
                residual[columns[pos]] -= mult * a * (unit // d)
    if residual[-1] != 0 or any(v > 0 for v in residual[n:-1]):
        raise ArithmeticError('infeasible joint dual')
    value = int(b[0]) * y[0] * unit + sum(max(0, v) for v in residual[:n])
    return Fraction(value, total * unit)


def _joint_lift(blocks, bits, score):
    """Lift a feasible binary x into each of the aligned dyadic models."""
    n = len(bits)
    lifted = list(bits)
    for order, local in blocks:
        A = local[0]
        z = _lift(local, [bits[i] for i in order])
        # Positive v is a gate minus integers, exactly representable by
        # assemble's 2**52 limit. Sum each outer row without cancellation
        # error. For selected i, its v terms cancel the active U gates,
        # leaving V_i minus integer profits. For unselected i, s_i is 0.
        z[-(n-1):] = 0
        for r in range(A.shape[0] - (n-1), A.shape[0]):
            row = slice(A.indptr[r], A.indptr[r+1])
            z[n+r-1] = max(0., fsum(A.data[row] * z[A.indices[row]]))
        lifted.extend(z[n:])
    lifted.append(score)
    return lifted


def _joint_binary(system, blocks, bits, score, stop):
    """Same SCIP settings as ordered._binary, with a lift for every order."""
    A, b, c = system
    n = len(bits)
    model = Model()
    model.hideOutput()
    model.setIntParam('timing/clocktype', 1)
    model.setIntParam('parallel/maxnthreads', 1)
    model.setIntParam('lp/threads', 1)
    variables = [model.addVar(vtype='B' if j < n else 'C', lb=0, obj=float(a))
                 for j, a in enumerate(c)]
    model.setMaximize()
    for r, rhs in enumerate(b):
        if r % 128 == 0:
            _left(stop, 'joint MIP build')
        model.addCons(quicksum(float(A.data[k]) * variables[A.indices[k]]
                               for k in range(A.indptr[r], A.indptr[r+1])) <= float(rhs))
    lifted = _joint_lift(blocks, bits, score)
    candidate = model.createSol()
    for var, value in zip(variables, lifted, strict=True):
        model.setSolVal(candidate, var, float(value))
    if not model.checkSol(candidate, printreason=False, completely=True, original=True):
        raise Incomplete('rejected joint lift')
    if not model.addSol(candidate):
        raise Incomplete('joint warm solution was not stored')
    model.setRealParam('limits/time', _left(stop, 'joint MIP build'))
    model.optimize()
    status = str(model.getStatus())
    sol = model.getBestSol()
    if status not in ('optimal', 'timelimit') or sol is None:
        raise Incomplete(f'incomplete joint MIP {status}')
    values = [model.getSolVal(sol, v) for v in variables[:n]]
    if any(not isfinite(v) or min(abs(v), abs(1-v)) > 1e-6 for v in values):
        raise Incomplete('invalid joint incumbent')
    dual = float(model.getDualbound())
    if model.isInfinity(dual) and status == 'timelimit':
        dual = None
    return [round(v) for v in values], status, float(model.getSolObjVal(sol)), dual


def _ordered(arm, C, P, D, W, B, deadline, warm_bits, warm_score, reserve):
    n, B = len(W), int(B)
    info = dict(starts=[], n_lp=0)
    if n < 2:
        bits = [int(int(w) <= B) for w in W]
        score = exact_score(C, P, D, W, B, bits)
        return _result(arm, bits, score, score, None, 'certified', info)
    stop = deadline - reserve
    high = None
    blocks = []
    try:
        _left(stop, 'preparation')
        obj = Prepared(P, D, W)
        starts = [0] if arm == 'B1' else _starts(D, W, 4 if arm == 'B2' else 3)
        for first in starts:
            lp_stop = stop - (1.0 if arm == 'B2' else 0)
            _left(lp_stop, 'ordering')
            order = obj.order_for(first)
            ordered = obj.bounds_exact(B, order)
            c, w = C[order], W[order]
            try:
                local = assemble(c, w, B, ordered)
            except ValueError as exc:
                # R43 explicitly excludes coefficients >= 2**52. In that
                # case even a zero multiplier gives an exact box bound.
                if '2**52' not in str(exc) and str(exc) != 'out of range exact bound':
                    raise
                if high is None:
                    rows = n + comb(n-1, 2)
                    _, bound = bracket(c, w, B, ordered, [0.]*n, [0.]*rows)
                    info['lp_stop'] = str(exc)
                    return _result(arm, warm_bits, warm_score, floor(bound), None,
                                   'incomplete', info)
                raise Incomplete(str(exc)) from exc
            if arm == 'B3':
                blocks.append((order, local))
                continue
            value, x, dual = _linear(local, n, lp_stop)
            low, bound = bracket(c, w, B, ordered, x, dual)
            info['starts'].append(first)
            info['n_lp'] += 1
            info.setdefault('order_upper', []).append(floor(bound))
            if high is None or bound < high:
                high, selected, system = bound, order, local
                info.update(selected=first, lp_value=value, lp_low=str(low))
        if arm == 'B3':
            system = _joint_system(blocks)
            value, _, dual = _joint_linear(system, n, stop)
            high = _joint_dual(system, n, len(blocks), dual)
            info.update(starts=starts, n_lp=1, lp_value=value)
    except Incomplete as exc:
        info['lp_stop'] = str(exc)
    if high is None:
        return _result(arm, warm_bits, warm_score, None, None, 'incomplete', info)
    upper = floor(high)
    if upper < warm_score:
        raise ArithmeticError('LP contradicts warm solution')
    info['lp_high'] = str(high)
    numerical = _upper_float(high)
    try:
        _left(stop, 'MIP entry')
        if arm == 'B3':
            bits, status, val, dual = _joint_binary(system, blocks, warm_bits, warm_score, stop)
        else:
            start = [warm_bits[j] for j in selected]
            sol, status, val, dual = _binary(system, start, deadline, lambda event: None, reserve)
            bits = [0] * n
            for i, j in enumerate(selected):
                bits[j] = sol[i]
        score = exact_score(C, P, D, W, B, bits)
        _check_score(score, warm_score, upper, val, dual)
        if status == 'optimal' and (dual is None or abs(Fraction(dual) - score) >= Fraction(1, 4)):
            raise Incomplete('inconsistent optimal dual')
        info.update(scip_status=status, scip_dual=dual)
        if dual is not None:
            numerical = dual if numerical is None else min(numerical, dual)
            # _check_score tolerates a small SCIP undershoot. Keep the raw
            # dual in telemetry and respect the exact incumbent in the report.
            if numerical < score:
                numerical = _upper_float(Fraction(score))
    except Incomplete as exc:
        info['mip_stop'] = str(exc)
        bits, score = warm_bits, warm_score
        status = 'timelimit' if process_time() >= stop else 'incomplete'
    return _result(arm, bits, score, upper, numerical, status, info)


def solve_b1(C, P, D, W, B, *, deadline, warm_bits, warm_score, finish_reserve=1.5) -> dict:
    return _ordered('B1', C, P, D, W, B, deadline, warm_bits, warm_score, finish_reserve)


def solve_b2(C, P, D, W, B, *, deadline, warm_bits, warm_score, finish_reserve=1.5) -> dict:
    return _ordered('B2', C, P, D, W, B, deadline, warm_bits, warm_score, finish_reserve)


def solve_b3(C, P, D, W, B, *, deadline, warm_bits, warm_score, finish_reserve=1.5) -> dict:
    return _ordered('B3', C, P, D, W, B, deadline, warm_bits, warm_score, finish_reserve)


# Fixed-cardinality bounds. For any m-set S write its dual line as
# q(S) + lambda * (cap - w(S)). The upper envelope is exactly the
# fractional two-constraint knapsack dual. Density ratios alone can miss
# the minimum, since the m-th item can change at a pairwise crossing.
def _knapsack(q, w, cap, m):
    """Minimize over *all* nonnegative prices, including 0 and q/w.

    Intersect a descending and a nondecreasing supporting line. If the
    maximizing m-set there has the same value, the intersection attains
    the minimum. Otherwise replace the support having the same slope
    sign, narrowing the price interval. There are finitely many sets.
    Return None if even the lightest m-set is infeasible.
    """
    if m < 0 or m > len(w) or cap < 0:
        return None
    if m == 0:
        return Fraction(0)
    cap, w = int(cap), list(map(int, w))
    scale = lcm(*(v.denominator for v in q if isinstance(v, Fraction)))
    q = [int(v * scale) if isinstance(v, Fraction) else int(v) * scale for v in q]
    ids = range(len(w))

    def support(key):
        chosen = sorted(ids, key=key, reverse=True)[:m]
        return sum(map(q.__getitem__, chosen)), sum(map(w.__getitem__, chosen))

    high_q, high_w = support(q.__getitem__)
    if high_w <= cap:
        return Fraction(high_q, scale)
    low_q, low_w = support(lambda i: -w[i])
    if low_w > cap:
        return None
    while True:
        num, den = high_q - low_q, high_w - low_w
        value, weight = support(lambda i: den * q[i] - num * w[i])
        if den * (value - low_q) == num * (weight - low_w):
            return Fraction(den * value + num * (cap - weight), den * scale)
        if weight > cap:
            high_q, high_w = value, weight
        else:
            low_q, low_w = value, weight


def _prefix(a):
    """Row-wise prefix sums including the empty prefix."""
    zeros = np.zeros(a.shape[:-1] + (1,), dtype=a.dtype)
    return np.concatenate((zeros, a.cumsum(axis=-1)), axis=-1)


class _Pairs:
    """One vectorized fractional knapsack per distinct pair, excluding both anchors."""

    def __init__(self, p, d, w, budget):
        n = len(w)
        i, j = self.ij = np.triu_indices(n, 1)
        self.p = 3 * p[i, j]
        self.cap = budget - w[i] - w[j]
        items = np.arange(n)
        available = (items != i[:, None]) & (items != j[:, None])
        self.q = d[i, j][available].reshape(len(i), n-2)
        self.w = np.broadcast_to(w, available.shape)[available].reshape(len(i), n-2)
        # Input is in increasing weight order, including under profit ties.
        rank = np.argsort(-self.q, axis=1, kind='stable')
        self.light_q, self.light_w = _prefix(self.q), _prefix(self.w)
        self.rich_q = _prefix(np.take_along_axis(self.q, rank, axis=1))
        self.rich_w = _prefix(np.take_along_axis(self.w, rank, axis=1))

    def nested(self, m):
        """Numerators and denominators of 6 R_ij, batched _knapsack."""
        ok = self.light_w[:, m] <= self.cap
        num = np.where(ok, self.rich_q[:, m], 0)
        den = np.ones_like(num)
        rows = np.flatnonzero(ok & (self.rich_w[:, m] > self.cap))
        hq, hw = self.rich_q[rows, m], self.rich_w[rows, m]
        lq, lw = self.light_q[rows, m], self.light_w[rows, m]
        while len(rows):
            a, b = hq - lq, hw - lw
            q, w = self.q[rows], self.w[rows]
            adjusted = q * b[:, None] - w * a[:, None]
            keep = np.argpartition(adjusted, -m, axis=1)[:, -m:]
            value = np.take_along_axis(q, keep, axis=1).sum(axis=1)
            weight = np.take_along_axis(w, keep, axis=1).sum(axis=1)
            done = b * (value - lq) == a * (weight - lw)
            cap = self.cap[rows]
            num[rows[done]] = (b * value + a * (cap - weight))[done]
            den[rows[done]] = b[done]
            heavy = weight > cap
            hq, hw = np.where(heavy, value, hq), np.where(heavy, weight, hw)
            lq, lw = np.where(heavy, lq, value), np.where(heavy, lw, weight)
            rows, hq, hw, lq, lw = (v[~done] for v in (rows, hq, hw, lq, lw))
        return np.where(ok, self.p * den + num, 0), den


def _conditioned(pairs, c, w, budget, k):
    """Return pair-conditioned and uniform nested bounds, scaled by six internally."""
    n = len(w)
    i, j = pairs.ij
    q = np.zeros((n, n), dtype=c.dtype)
    q[i, j] = q[j, i] = pairs.p + pairs.rich_q[:, k-2]
    values = 6*c + np.sort(q, axis=1)[:, -(k-1):].sum(axis=1)
    top = _knapsack(values, w, budget, k)

    numer, denom = pairs.nested(k-2)
    q[i, j] = q[j, i] = numer
    d = np.ones_like(q)
    d[i, j] = d[j, i] = denom
    v = []
    weights = w.tolist()
    for a, (row, divs) in enumerate(zip(q.tolist(), d.tolist())):
        # The local scale preserves the exact inner optima, even when
        # different conditional LPs have different fractional denominators.
        scale = lcm(*divs)
        profits = [x * (scale // y) for x, y in zip(row, divs)]
        other = _knapsack(profits[:a] + profits[a+1:], weights[:a] + weights[a+1:],
                          budget - weights[a], k-1)
        v.append(6 * int(c[a]) + other / scale if other is not None else 0)
    nested = _knapsack(v, w, budget, k)
    return top // 6, nested // 6


_CELL_LIMIT = 2_000
_RUN_LIMIT = 20_000
_COUNT_CAP = 100_000


def _cells(w, prefix, budget, k, stop):
    """Count feasible selections with k-r inside the prefix and r outside.

    Cache states by the unprocessed suffix, counts still needed and residual
    capacity. Saturation and all-fit shortcuts avoid a capacity-sized array.
    """
    n = len(w)

    @lru_cache(maxsize=None)
    def count(i, inside, outside, cap):
        if not inside:
            i = max(i, k)
        j = max(i, k)
        if (inside and i + inside > k) or j + outside > n:
            return 0
        if prefix[i+inside] - prefix[i] + prefix[j+outside] - prefix[j] > cap:
            return 0
        if prefix[k] - prefix[k-inside] + prefix[n] - prefix[n-outside] <= cap:
            return min(_COUNT_CAP, comb(k-i, inside) * comb(n-j, outside)
                       if inside else comb(n-j, outside))
        left, right = (inside-1, outside) if inside else (0, outside-1)
        used = count(i+1, left, right, cap - w[i])
        if used >= _COUNT_CAP:
            return _COUNT_CAP
        return min(_COUNT_CAP, used + count(i+1, inside, outside, cap))

    def selections(i, inside, outside, cap, chosen):
        if not inside and not outside:
            yield chosen
            return
        if not inside:
            i = max(i, k)
        left, right = (inside-1, outside) if inside else (0, outside-1)
        for a in range(i, k if inside else n):
            if not count(a+1, left, right, cap-w[a]):
                break  # weights are sorted and the available suffix only shrinks
            yield from selections(a+1, left, right, cap-w[a], chosen + (a,))

    try:
        for r in range(min(k, n-k) + 1):
            _left(stop, 'cell count')
            if prefix[k+r] - prefix[k] - (prefix[k] - prefix[k-r]) > budget - prefix[k]:
                break
            size = count(0, k-r, r, budget)
            yield r, size, selections(0, k-r, r, budget, ())
    finally:
        count.cache_clear()


def _cell_max(c, p, d, k, size, selections, stop):
    """Batch exact scoring of selections in increasing weight positions."""
    if k == 0:
        return 0, ()
    items = np.array(list(selections), dtype=np.intp)
    if len(items) != size:
        raise ArithmeticError('cell enumeration/count disagreement')
    best, chosen = -1, None
    block = max(1, 250_000 // max(1, comb(k, 3)))
    i, j = np.triu_indices(k, 1)
    a, z = np.nonzero(j[:, None] < np.arange(k))
    for first in range(0, size, block):
        _left(stop, 'cell enumeration')
        s = items[first:first+block]
        values = c[s].sum(axis=1) + p[s[:, i], s[:, j]].sum(axis=1)
        values += d[s[:, i[a]], s[:, j[a]], s[:, z]].sum(axis=1)
        winner = int(values.argmax())
        if int(values[winner]) > best:
            best, chosen = int(values[winner]), s[winner].tolist()
    return best, chosen


def solve_b4(C, P, D, W, B, *, deadline, warm_bits, warm_score, finish_reserve=1.5) -> dict:
    """Partition by cardinality and swaps. Retain a bound for every unfinished k."""
    n, stop = len(W), deadline - finish_reserve
    order = sorted(range(n), key=lambda a: int(W[a]))
    weights = [int(W[i]) for i in order]
    prefix = list(accumulate(weights, initial=0))
    budget = min(int(B), prefix[-1])
    kmax = bisect_right(prefix, budget) - 1
    info = dict(k_max=kmax, enumerated=0, fully_enumerated=0, cells=0,
                count_cap=_COUNT_CAP, cell_counts=[], cell_maxima=[])
    if not kmax:
        info.update(cells=1, enumerated=1, fully_enumerated=1, k_upper=[0],
                    cell_counts=[[1]], cell_maxima=[[0, 0, 1, 0]])
        return _result('B4', [0]*n, 0, 0, None, 'certified', info)

    # With M=max profit and T=sum weights, scores and sixfold aggregates
    # are <= 6 n^3 M. Pair-line products are <= n M T, and adding 3 P
    # times the denominator costs <= 3 M T. Fall back to Python integers.
    largest = max(1, *(int(a.max()) for a in (C, P, D)))
    dtype = np.int64 if 6 * n * largest * max(n*n, prefix[-1]) < 2**63 else object
    c, p, d, w = (_arithmetic_array(a, dtype) for a in (C, P, D, W))
    sums = [_prefix(np.sort(a.ravel())[::-1]) for a in (c, p, d)]
    upper = [sum(int(v[comb(k, j)]) for j, v in enumerate(sums, 1))
             for k in range(kmax+1)]
    info['k_upper'] = upper
    c, w = c[order], w[order]
    p = (p + p.T)[np.ix_(order, order)]
    d = d + d.swapaxes(0, 1)
    d = (d + d.transpose(0, 2, 1) + d.transpose(2, 0, 1))[np.ix_(order, order, order)]
    bits, score = warm_bits, int(warm_score)
    pairs = None
    try:
        for k in range(kmax+1):
            complete, peak = True, 0
            info['cell_counts'].append([])
            for r, size, selections in _cells(weights, prefix, budget, k, stop):
                info['cells'] += 1
                info['cell_counts'][k].append(size)
                if size > _CELL_LIMIT or info['enumerated'] + size > _RUN_LIMIT:
                    complete = False
                    continue
                value, chosen = _cell_max(c, p, d, k, size, selections, stop)
                info['enumerated'] += size
                info['cell_maxima'].append([k, r, size, value])
                peak = max(peak, value)
                if value > score:
                    bits, score = [0]*n, value
                    for i in chosen:
                        bits[order[i]] = 1
            if complete:
                upper[k] = peak
                info['fully_enumerated'] += 1
            elif k >= 2:
                _left(stop, 'conditional bounds')
                if pairs is None:
                    pairs = _Pairs(p, d, w, budget)
                upper[k] = min(upper[k], *_conditioned(pairs, c, w, budget, k))
            else:
                upper[k] = floor(_knapsack(c, w, budget, k))
            if upper[k] < peak:
                raise ArithmeticError('bound contradicts enumerated cell')
    except Incomplete as exc:
        info['stop'] = str(exc)
    if exact_score(C, P, D, W, B, bits) != score:
        raise ArithmeticError('cell score mismatch')
    status = 'timelimit' if 'stop' in info else 'incomplete'
    return _result('B4', bits, score, max(score, max(upper)), None, status, info)
