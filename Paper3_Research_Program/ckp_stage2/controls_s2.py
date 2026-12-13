"""R45 controls with absolute process CPU deadlines and exact CKP bounds."""
from bisect import bisect_right
from fractions import Fraction
from functools import lru_cache
from importlib import import_module
from itertools import accumulate, combinations
from math import comb, isfinite
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import process_time

import highspy as hs
import numpy as np
from scipy.sparse import csr_matrix, vstack

from ckp_phase1 import controls as phase1
from products.covers import PreparedCovers


def _frozen(arm, module, entry='solve_arm'):
    """Adapt the R44 API without changing its bound or closure semantics."""
    def solve(C, P, D, W, B, *, deadline, warm_bits, warm_score,
              finish_reserve=2.5, proof_path=None, stats_path=None) -> dict:
        original = getattr(import_module('ckp_phase1.' + module), entry)
        out = original(C, P, D, W, B, deadline=deadline, warm_bits=warm_bits,
                       warm_score=warm_score, finish_reserve=finish_reserve)
        out.update(arm=arm, proof_file=None)
        return out

    solve.__name__ = 'solve_' + arm.lower()
    return solve


solve_c1 = _frozen('C1', 'controls', 'solve_b1')
solve_c2 = _frozen('C2', 'controls', 'solve_b2')
solve_c3 = _frozen('C3', 'controls', 'solve_b3')
solve_c4 = _frozen('C4', 'controls', 'solve_b4')
solve_c6 = _frozen('C6', 'h2_dual_proj')
solve_c10 = _frozen('C10', 'h1_swap_cert')


def solve_c9(C, P, D, W, B, *, deadline, warm_bits, warm_score,
             finish_reserve=2.5, proof_path=None, stats_path=None) -> dict:
    """SCIP native AND + flower. Its dual only contributes a numerical veto."""
    # The frozen native module imports covers, stats and warm by short name.
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / 'products'), str(root / 'ordered')]
    try:
        from products import native
    finally:
        del sys.path[:2]

    reserve = max(3.0, finish_reserve)

    def evaluate(path):
        return native.evaluate(C, P, D, W, B, mode='native', deadline=deadline,
                               statistics=path, finish_reserve=reserve)

    try:
        if stats_path is None:
            # flower_report creates the statistics file exclusively.
            with TemporaryDirectory(dir=Path.cwd()) as tmp:
                result = evaluate(Path(tmp) / 'scip_stats.txt')
        else:
            result = evaluate(stats_path)
        if (not isinstance(result, dict) or result.get('status') not in ('optimal', 'timelimit')
                or not isinstance(result.get('flower'), dict)
                or not {'score', 'bits', 'reported_dual'} <= result.keys()):
            raise native.Incomplete('invalid native result')
    except native.Incomplete as exc:
        return dict(arm='C9', certified_upper=None, numerical_upper=None,
                    best_score=int(warm_score), best_bits=list(map(int, warm_bits)),
                    certified_closed=False, numerical_closed=False, status='incomplete',
                    proof_file=None, telemetry=dict(native_error=str(exc)))

    status, dual = result['status'], result['reported_dual']
    score, bits = result['score'], result['bits']
    if score < warm_score:
        score, bits = int(warm_score), warm_bits
    closed = status == 'optimal' or (dual is not None and Fraction(dual) - score < 1 - 1e-6)
    return dict(arm='C9', certified_upper=None, numerical_upper=dual,
                best_score=score, best_bits=list(map(int, bits)),
                certified_closed=False, numerical_closed=closed, status=status,
                proof_file=None, telemetry={k: v for k, v in result.items() if k != 'bits'})


# Conditional LP control (C8).
def _dyadic(values):
    """Return Python integer numerators and their common power-of-two scale."""
    if isinstance(values, np.ndarray):
        if values.dtype.kind in 'iu':
            return values.tolist(), 1
        values = values.tolist()
    ratios = [(int(v), 1) if isinstance(v, (int, np.integer)) else v.as_integer_ratio()
              for v in values]
    unit = max((d for _, d in ratios), default=1)
    if any(unit % d for _, d in ratios) or unit & (unit - 1):
        raise ValueError('expected dyadic data')
    return [a * (unit // d) for a, d in ratios], unit


def _certify_box_lp_dual(A_csr, b_vec, c_vec, row_dual, *, cost_scale=1, divisor=1):
    """Bound max c'v, Av <= b, 0 <= v <= 1 using any finite row multipliers.

    Only the numerical solver sees c / cost_scale. Rescale its multipliers
    exactly and charge every positive reduced cost at the variable's upper
    bound. The LP1 integer objective is three times the desired bound.
    """
    rows, cols = A_csr.shape
    if len(row_dual) != rows or len(b_vec) != rows or len(c_vec) != cols:
        raise ValueError('inconsistent LP dimensions')
    if not all(map(isfinite, row_dual)):
        raise phase1.Incomplete('invalid box LP multipliers')
    cost_scale = int(cost_scale)
    y, dy = _dyadic(max(0., float(v)) for v in row_dual)
    a, da = _dyadic(A_csr.data)
    b, db = _dyadic(b_vec)
    c, dc = _dyadic(c_vec)
    unit = max(da, db, dc)
    rc = [v * (unit * dy // dc) for v in c]
    rhs = 0
    start, col = A_csr.indptr.tolist(), A_csr.indices.tolist()
    for r, val in enumerate(y):
        if val:
            mult = val * cost_scale
            rhs += mult * b[r]
            mult *= unit // da
            for pos in range(start[r], start[r+1]):
                rc[col[pos]] -= mult * a[pos]
    upper = Fraction(rhs * (unit // db) + sum(v for v in rc if v > 0),
                     unit * dy * divisor)
    return upper.numerator // upper.denominator, phase1._upper_float(upper)


def _pair_lp(C, P, D, rules, pairs, stop):
    """Shared x,z model and the incidence of feasible positive cubic terms."""
    w, n = rules.w, len(rules.w)
    z = np.empty((n, n), dtype=np.int32)
    data, cols, start, rhs = [], [], [0], []

    def row(indices, values, bound, anchor=None):
        cols.extend(indices)
        data.extend(values)
        if anchor is not None and bound:
            cols.append(anchor)
            data.append(-bound)
        start.append(len(data))
        rhs.append(bound if anchor is None else 0)

    for v, (i, j) in enumerate(pairs, n):
        z[i, j] = z[j, i] = v
        row((v, i), (1, -1), 0)
        row((v, j), (1, -1), 0)
        if w[i] + w[j] > rules.b:
            row([v], [1], 0)
    for i in [None, *range(n)]:
        phase1._left(stop, 'conditional LP rows')
        cap, count, covers = rules.rows(() if i is None else (i,))
        if cap < 0:
            row([i], [1], 0)
            continue
        children = {j: j if i is None else z[i, j] for j in range(n) if j != i}
        row(children.values(), (w[j] for j in children), cap, i)
        row(children.values(), [1]*len(children), count, i)
        for cover in covers:
            row((children[j] for j in cover), [1]*len(cover), len(cover)-1, i)

    c = list(map(int, C)) + [int(P[i][j]) for i, j in pairs]
    A = csr_matrix((data, cols, start), shape=(len(rhs), len(c)), dtype=np.int64)
    # Canonical D stores each triple just once at its increasing indices.
    D = D if isinstance(D, np.ndarray) else np.asarray(D, dtype=object)
    i, j, k = np.nonzero(D)
    weights = np.asarray(w, dtype=np.int64 if sum(w) < 2**63 else object)
    keep = weights[i] + weights[j] + weights[k] <= rules.b
    i, j, k = i[keep], j[keep], k[keep]
    parents = np.array([z[i, j], z[i, k], z[j, k]])
    other = np.array([k, j, i])
    return (A, np.array(rhs, dtype=np.int64), c), (parents, other, list(map(int, D[i, j, k])))


def _lp1(base, triples, rules, pairs, stop):
    """Build 3P + R with exact fractional knapsack pricing for each pair."""
    A, b, c = base
    n, w = len(rules.w), rules.w
    parents, other, profit = triples
    terms = [[] for _ in c]
    for parent, third in zip(parents, other):
        for v, t, q in zip(parent.tolist(), third.tolist(), profit):
            terms[v].append((q, w[t]))
    scaled = [3 * v for v in c]
    # Distinct densities differ by at least 1/max(w)^2. Integer keys
    # therefore preserve their exact ordering even for huge profits.
    scale = max(w, default=1)**2
    for v, (i, j) in enumerate(pairs, n):
        if v % 64 == 0:
            phase1._left(stop, 'pair knapsacks')
        cap = rules.b - w[i] - w[j]
        terms[v].sort(key=lambda t: scale * t[0] // t[1], reverse=True)
        for q, weight in terms[v]:
            if weight > cap:
                # Round up to dominate the continuous RLT-2 pair slice.
                scaled[v] += (q * cap + weight - 1) // weight
                break
            scaled[v] += q
            cap -= weight
    return A, b, scaled


def _rlt2(base, triples, rules, pairs, stop):
    """Add y <= z for all three parents and two cuts per active parent."""
    A, b, c = base
    parents, other, profit = triples
    if not profit:
        return base
    phase1._left(stop, 'RLT-2 incidence')
    parent = parents.ravel()
    active, group = np.unique(parent, return_inverse=True)
    limits = []
    n = len(rules.w)
    for v in active.tolist():
        if len(limits) % 64 == 0:
            phase1._left(stop, 'RLT-2 pair cuts')
        limits.append(rules.rows(pairs[v-n])[:2])
    cap, count = np.array(limits, dtype=np.int64).T
    m, t, h = len(parent), len(profit), len(active)
    y = np.tile(np.arange(len(c), len(c)+t), 3)
    weight = np.asarray(rules.w, dtype=np.int64)[other.ravel()]
    # Block rows in order: monotonicity, conditional weight, conditional count.
    rows = np.r_[np.repeat(np.arange(m), 2),
                 m + group, m + np.arange(h), m+h + group, m+h + np.arange(h)]
    cols = np.r_[np.column_stack((y, parent)).ravel(), y, active, y, active]
    vals = np.r_[np.tile([1, -1], m), weight, -cap, np.ones(m, dtype=np.int64), -count]
    width = len(c) + t
    cuts = csr_matrix((vals, (rows, cols)), shape=(m + 2*h, width))
    phase1._left(stop, 'RLT-2 assembly')
    expanded = csr_matrix((A.data, A.indices, A.indptr), shape=(len(b), width))
    return (vstack((expanded, cuts), format='csr'), np.r_[b, np.zeros(m+2*h, dtype=np.int64)],
            c + profit)


def _solve_box(system, divisor, stop, *, lp1_cutoff=None):
    A, b, c = system
    if not c:
        return 0, 0., 'optimal'
    # Avoid HiGHS' infinite-cost threshold. Certification retains the
    # original Python integer objective even outside binary64's exact range.
    scale = 1 << max(0, max(c, default=0).bit_length() - 32)
    costs = np.array([v / scale for v in c])
    solver = hs.Highs()
    for key, value in [('output_flag', False), ('threads', 1), ('parallel', 'off'),
                       ('random_seed', 0)]:
        phase1._ok(solver.setOptionValue(key, value))
    phase1._ok(solver.addCols(len(c), costs, np.zeros(len(c)), np.ones(len(c)), 0, [], [], []))
    phase1._ok(solver.addRows(len(b), np.full(len(b), -hs.kHighsInf), b, A.nnz,
                              A.indptr, A.indices, A.data))
    solver.setMaximize()
    limit = phase1._left(stop - 1.6, 'box LP solve')
    if lp1_cutoff is not None:
        limit = min(limit, phase1._left(lp1_cutoff, 'LP1 solve'))
    phase1._ok(solver.setOptionValue('time_limit', limit))
    flag = solver.run()
    status = solver.getModelStatus()
    if status == hs.HighsModelStatus.kTimeLimit:
        if lp1_cutoff is None:
            raise phase1.Incomplete('CPU limit during HiGHS')
        # Even unfinished LP1 multipliers certify a box bound. If presolve
        # consumed the entire slice, the zero vector is still valid.
        solution = solver.getSolution()
        y = solution.row_dual if solution.dual_valid else [0.] * len(b)
        result = 'timelimit'
    else:
        phase1._ok(flag)
        if status != hs.HighsModelStatus.kOptimal:
            raise phase1.Incomplete(f'box LP status {status}')
        solution = solver.getSolution()
        if not solution.dual_valid:
            raise phase1.Incomplete('missing box LP dual')
        y, result = solution.row_dual, 'optimal'
    bound, dual = _certify_box_lp_dual(A, b, c, y, cost_scale=scale, divisor=divisor)
    return bound, dual, result


def solve_c8(C, P, D, W, B, *, deadline, warm_bits, warm_score,
             finish_reserve=2.5, proof_path=None, stats_path=None) -> dict:
    """Certify LP1 first so a time-limited RLT-2 never loses its bound."""
    stop = deadline - finish_reserve
    info = dict(cert_8a=None, cert_8b=None, rlt2_dual_upper=None,
                lp1_status='not_started', rlt2_status='not_started')
    upper = numerical = None
    status = 'incomplete'
    for stage, tag, divisor in [('lp1', 'cert_8a', 3), ('rlt2', 'cert_8b', 1)]:
        start = process_time()
        try:
            phase1._left(stop, stage + ' entry')
            if stage == 'lp1':
                rules = PreparedCovers(W, B)
                pairs = list(combinations(range(len(W)), 2))
                base, triples = _pair_lp(C, P, D, rules, pairs, stop)
                system = _lp1(base, triples, rules, pairs, stop)
            else:
                system = _rlt2(base, triples, rules, pairs, stop)
            info[stage + '_build_cpu'] = process_time() - start
            info[stage + '_shape'] = list(system[0].shape)
            # Target five seconds including LP1 construction and certification.
            cutoff = start + 4.5 if stage == 'lp1' else None
            bound, dual, lp_status = _solve_box(system, divisor, stop, lp1_cutoff=cutoff)
            if bound < warm_score:
                raise ArithmeticError('box LP certificate contradicts warm solution')
            if stage == 'rlt2':
                # On each pair with z>0, y/z is feasible in its fractional
                # knapsack. Thus LP1 also bounds RLT-2 by projection. Retain
                # both certificates in case binary64 multipliers lose precision.
                info['rlt2_dual_upper'] = bound
                upper = min(upper, bound)
            else:
                upper = bound
            info[tag], info[stage + '_status'] = upper, lp_status
            if dual is not None and (numerical is None or dual < numerical):
                numerical = dual
        except phase1.Incomplete as exc:
            info['stop'] = str(exc)
            status = 'timelimit' if 'CPU limit' in str(exc) else 'incomplete'
            info[stage + '_status'] = status
            break
        finally:
            info[stage + '_cpu'] = process_time() - start
    info['lp_complete'] = info['lp1_status'] == 'optimal' and info['rlt2_status'] == 'optimal'
    out = phase1._result('C8', warm_bits, warm_score, upper, numerical, status, info)
    if status == 'timelimit':
        out['status'] = status
    out['proof_file'] = None
    return out


def _c5_wide_counts(weights, budget, k_max, stop):
    """Count with bounded memory when distinct subset weights can explode."""
    prefix = list(accumulate(weights, initial=0))
    n = len(weights)

    @lru_cache(maxsize=131072)
    def count(i, a, j, b, cap):
        # Pick a items from [0,i) and b items from [k,j). Cache eviction
        # permits recomputation and never truncates a count.
        phase1._left(stop, 'count recursion')
        if a > i or b > j-k or prefix[a] + prefix[k+b] - prefix[k] > cap:
            return 0
        if prefix[i] - prefix[i-a] + prefix[j] - prefix[j-b] <= cap:
            return comb(i, a) * comb(j-k, b)
        if b:
            return (count(i, a, j-1, b, cap)
                    + count(i, a, j-1, b-1, cap - weights[j-1]))
        return (count(i-1, a, j, b, cap)
                + count(i-1, a-1, j, b, cap - weights[i-1]))

    try:
        for k in range(k_max, -1, -1):
            count.cache_clear()
            yield k, [count(k, k-r, n, r, budget) for r in range(min(k, n-k)+1)]
    finally:
        count.cache_clear()


def _c5_counts(weights, budget, k_max, stop):
    """Yield exact counts by swap radius, moving the prefix boundary down.

    Each side stores counts by (number selected, total weight). Moving item i
    out of the prefix inverts its knapsack update in ascending size order.
    """
    if k_max * budget > 1_000_000:
        yield from _c5_wide_counts(weights, budget, k_max, stop)
        return
    inside = [{0: 1}] + [{} for _ in range(k_max)]
    outside = [{0: 1}] + [{} for _ in range(k_max)]

    def update(table, weight, sizes, sign):
        for size in sizes:
            phase1._left(stop, 'count DP')
            row = table[size]
            for cost, count in table[size - 1].items():
                total = cost + weight
                if total <= budget:
                    row[total] = row.get(total, 0) + sign * count
                    if not row[total]:
                        del row[total]

    n = len(weights)
    for i, weight in enumerate(weights):
        table = inside if i < k_max else outside
        update(table, weight, range(min(k_max, i + 1), 0, -1), 1)
    for k in range(k_max, -1, -1):
        counts = []
        for r in range(min(k, n - k) + 1):
            phase1._left(stop, 'cell counts')
            right = outside[r]
            costs = sorted(right)
            totals = list(accumulate(map(right.__getitem__, costs), initial=0))
            counts.append(sum(count * totals[bisect_right(costs, budget - cost)]
                              for cost, count in inside[k-r].items()))
        yield k, counts
        if k:
            update(inside, weights[k-1], range(1, k+1), -1)
            update(outside, weights[k-1], range(min(k_max, n-k+1), 0, -1), 1)


def _c5_layer(k, counts, weights, budget, expand, cubic, width, info, stop, improve):
    """Finish a layer or raise Incomplete, retaining every incumbent improvement."""
    n = len(weights)
    mask = (1 << width) - 1
    peak = -1
    flips = []

    def visit(side, start, need, slack, value, gradient):
        nonlocal peak
        if not need:
            if side == 0:
                visit(1, 0, sizes[1], slack, value, gradient)
                return
            info['subsets_enumerated'] += 1
            if value > peak:
                peak = value
                improve(value, anchor, flips)
            if info['subsets_enumerated'] % 1024 == 0:
                phase1._left(stop, 'enumeration')
            return

        items, sign, prefix = groups[side]
        available = slack - (prefix2[sizes[1]] if side == 0 else 0)
        for pos in range(start, len(items) - need + 1):
            # Both groups are sorted by signed cost. A failed cheapest
            # completion excludes all later siblings.
            if prefix[pos + need] - prefix[pos] > available:
                break
            i = items[pos]
            change = sign * ((gradient >> (width * i)) & mask)
            updated = gradient
            if len(flips) + 1 < steps:
                # H(current)[i,:] = H(anchor)[i,:] + sum_j d_j D[i,j,:].
                # Each addition updates the entire packed vector exactly.
                row = hessian[i]
                for j, delta in flips:
                    row += delta * cubic[i][j]
                updated += sign * row
            flips.append((i, sign))
            visit(side, pos + 1, need - 1, slack - sign * weights[i],
                  value + change, updated)
            flips.pop()

    for r, count in enumerate(counts):
        if not count:
            continue
        phase1._left(stop, 'cell entry')
        # For a small complement drop n-k items from all ones. Otherwise
        # prefer the shorter path of 2r toggles from the lightest k items.
        complement = k > n-k and (n-k <= 7 or n-k <= 2*r)
        anchor = n if complement else k
        if complement and k not in info['complement_k_list']:
            info['complement_k_list'].append(k)
        sizes = (r, n-k-r if complement else r)
        steps = sum(sizes)
        groups = []
        for items, sign in ((range(k-1, -1, -1), -1),
                            (range(n-1, k-1, -1), -1) if complement else (range(k, n), 1)):
            prefix = list(accumulate((sign * weights[i] for i in items), initial=0))
            groups.append((items, sign, prefix))
        prefix2 = groups[1][2]
        base, gradient, hessian = expand(anchor)
        before = info['subsets_enumerated']
        visit(0, 0, r, budget - sum(weights[:anchor]), base, gradient)
        if info['subsets_enumerated'] - before != count:
            raise ArithmeticError('C5 cell enumeration/count disagreement')
    return peak


def solve_c5(C, P, D, W, B, *, deadline, warm_bits, warm_score,
             finish_reserve=2.5, proof_path=None, stats_path=None) -> dict:
    """B4+ with exact counts, bound-priority scheduling and incremental DFS."""
    stop = deadline - finish_reserve - 0.1
    n = len(W)
    order = sorted(range(n), key=lambda i: int(W[i]))
    weights = [int(W[i]) for i in order]
    prefix = list(accumulate(weights, initial=0))
    budget = min(int(B), prefix[-1])
    k_max = bisect_right(prefix, budget) - 1
    maxima = [int(a.max()) if n else 0 for a in (C, P, D)]
    upper = [sum(comb(k, t)*m for t, m in enumerate(maxima, 1)) for k in range(k_max+1)]
    counts = [None] * (k_max + 1)
    info = dict(k_max=k_max, k_upper=upper, cell_counts=counts,
                layers_fully_enumerated=0, subsets_enumerated=0,
                enumerated_k_list=[], complement_k_list=[])
    bits, score = warm_bits, int(warm_score)

    def improve(value, anchor, flips):
        nonlocal bits, score
        if value > score:
            score, bits = value, [0] * n
            for i in order[:anchor]:
                bits[i] = 1
            for i, sign in flips:
                bits[order[i]] += sign

    try:
        phase1._left(stop, 'C5 preparation')
        # Same int64 safety envelope as B4, including the products in _Pairs.
        scale = 6 * n * max(1, *maxima) * max(n*n, prefix[-1])
        dtype = np.int64 if scale < 2**63 else object
        c, p, d, w = (phase1._arithmetic_array(a, dtype) for a in (C, P, D, W))
        sums = [phase1._prefix(np.sort(a.ravel())[::-1]) for a in (c, p, d)]
        c, w = c[order], w[order]
        p = (p + p.T)[np.ix_(order, order)]
        d = d + d.swapaxes(0, 1)
        d = (d + d.transpose(0, 2, 1) + d.transpose(2, 0, 1))[np.ix_(order, order, order)]
        pairs = phase1._Pairs(p, d, w, budget) if k_max >= 2 else None
        for k in range(k_max, -1, -1):
            phase1._left(stop, 'C5 conditional bounds')
            top = sum(int(v[comb(k, j)]) for j, v in enumerate(sums, 1))
            if k >= 2:
                upper[k] = min(top, *phase1._conditioned(pairs, c, w, budget, k))
            else:
                upper[k] = min(top, int(phase1._knapsack(c, w, budget, k)))
        for k, row in _c5_counts(weights, budget, k_max, stop):
            counts[k] = row

        # Pack each gradient as a polynomial evaluated at 2**width. Every
        # marginal at every binary state is between 0 and the all-ones
        # marginal, so extraction by shift/mask is exact without carry.
        width = max(1, (maxima[0] + n*maxima[1] + comb(n, 2)*maxima[2]).bit_length())

        def pack(row):
            return sum(int(x) << (i * width) for i, x in enumerate(row))

        expansions = {}

        def expand(anchor):
            if anchor not in expansions:
                pairs = p[:anchor].sum(axis=0)
                cross = d[:anchor].sum(axis=0)
                triples = cross[:anchor].sum(axis=0) // 2
                value = (int(c[:anchor].sum()) + int(pairs[:anchor].sum()) // 2
                         + int(triples[:anchor].sum()) // 3)
                expansions[anchor] = (value, pack(c + pairs + triples),
                                      list(map(pack, p + cross)))
            return expansions[anchor]

        # Priorities of unfinished layers are immutable. Only a completed
        # layer can replace its bound, and it leaves the queue immediately.
        cubic = []
        for k in sorted(range(k_max+1), key=lambda i: (upper[i], i), reverse=True):
            if upper[k] <= score:
                break
            if not cubic:
                for matrix in d:
                    phase1._left(stop, 'C5 packing')
                    cubic.append(list(map(pack, matrix)))
            peak = _c5_layer(k, counts[k], weights, budget, expand, cubic, width,
                             info, stop, improve)
            if not 0 <= peak <= upper[k]:
                raise ArithmeticError('C5 inconsistent layer maximum')
            upper[k] = peak
            info['layers_fully_enumerated'] += 1
            info['enumerated_k_list'].append(k)
    except phase1.Incomplete as exc:
        info['stop'] = str(exc)
    if phase1.exact_score(C, P, D, W, B, bits) != score:
        raise ArithmeticError('C5 incremental score mismatch')
    out = phase1._result('C5', bits, score, max(upper), None, 'timelimit', info)
    out['proof_file'] = None
    return out
