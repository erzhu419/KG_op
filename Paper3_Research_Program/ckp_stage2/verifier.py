"""Independent replay of ckp_stage2_proof_v1 certificates.

Inputs store a single coefficient per increasing monomial. Only the expansion
and bound routines use symmetric tensors. All inequalities are checked with
integers or rationals, including the residual of each proposed PSD factor.
"""
import argparse
from fractions import Fraction
from functools import cached_property
import gzip
import hashlib
from itertools import accumulate, combinations
import json
from math import comb, isqrt, lcm
from pathlib import Path
import sys

import numpy as np


_SCHEMA = 'ckp_stage2_proof_v1'
_I64 = (1 << 63) - 1


class ProofVerificationError(ValueError):
    """A malformed input or an unproved claim."""


def _check(condition, message):
    if not condition:
        raise ProofVerificationError(message)


def _integer(x, name):
    _check(type(x) is int, f'{name} must be an integer')
    return x


def _vector(xs, n, name):
    _check(type(xs) is list and len(xs) == n and all(type(x) is int for x in xs),
           f'{name} must contain {n} integers')
    return xs


def _indices(xs, domain, name, size=None):
    _check(type(xs) is list, f'{name} must be a list')
    _vector(xs, len(xs) if size is None else size, name)
    items = frozenset(xs)
    _check(len(items) == len(xs) and items.issubset(domain), f'invalid {name}')
    return items


def _sha(value):
    _check(type(value) is str and len(value) == 64 and
           all(c in '0123456789abcdefABCDEF' for c in value), 'invalid npz_sha256')
    return value.lower()


def _integer_array(data):
    # Avoid both inferred floating point for mixed-width integers and NumPy
    # scalars doing fixed-width arithmetic inside an object array.
    a = data if type(data) is np.ndarray else np.asarray(data, dtype=object)
    if a.dtype.kind == 'O':
        _check(all(type(v) is int or isinstance(v, np.integer) for v in a.flat),
               'expected integer array')
        return np.array(list(map(int, a.flat)), dtype=object).reshape(a.shape)
    _check(a.dtype.kind in 'iu', 'expected integer array')
    return a


def _inputs(C, P, D, W, B):
    c, p, d, w, b = map(_integer_array, (C, P, D, W, B))
    n = w.size
    for a, degree in zip((c, p, d, w, b), (1, 2, 3, 1, 0)):
        _check(a.shape == (n,)*degree and (not a.size or a.min() >= 0),
               'noncanonical array shape or negative coefficient')
    _check(not n or w.min() > 0, 'weights must be positive')
    for i in range(n):
        _check(not (p[i, :i+1].any() or d[i, :i+1].any() or d[:, i, :i+1].any()),
               'P and D require strictly increasing indices')
    return c, p, d, list(map(int, w)), int(b.item())


def _score(c, p, d, w, b, bits):
    _check(len(bits) == len(w) and all(type(x) is int and x in (0, 1) for x in bits),
           'invalid incumbent_bits')
    selected = [i for i, x in enumerate(bits) if x]
    _check(sum(w[i] for i in selected) <= b, 'overweight incumbent')
    return sum(int(a[key]) for degree, a in enumerate((c, p, d), 1)
               for key in combinations(selected, degree))


def exact_score_independent(C, P, D, W, B, bits) -> int:
    """Score the original increasing monomials with Python integers."""
    return _score(*_inputs(C, P, D, W, B), bits)


def _magnitude(a):
    return max(abs(int(a.min())), abs(int(a.max()))) if a.size else 0


def _dominant(a):
    # int64 paths below exclude INT64_MIN. Row sums can still exceed int64.
    norms = np.abs(a).sum(axis=1, dtype=object)
    return all(int(diag) >= int(norm)-abs(int(diag))
               for diag, norm in zip(a.diagonal(), norms))


def _verify_block_psd(M, theta, block_sizes) -> bool:
    """Prove diag(theta) - M PSD on the direct sum of zero-sum spaces.

    The integer Helmert basis spans the required space even with different
    positive column scales. Cholesky only proposes an integer matrix Z.
    Acceptance proves the *unshifted* compression is ZZ' plus a symmetric
    diagonally dominant matrix with nonnegative diagonal.
    """
    if not isinstance(block_sizes, (list, tuple)) or not all(
            type(g) is int and g >= 2 for g in block_sizes):
        return False
    m = sum(block_sizes)
    if type(theta) is int:
        theta = [theta]*m
    if type(theta) is not list or len(theta) != m or any(type(x) is not int for x in theta):
        return False
    try:
        M = _integer_array(M)
    except (TypeError, ValueError, OverflowError):
        return False
    if M.shape != (m, m) or not np.array_equal(M, M.T):
        return False
    if not m:
        return True
    width = max(map(abs, theta)) + _magnitude(M)
    dtype = np.int64 if width <= _I64 else object
    a = np.diag(np.array(theta, dtype=dtype)) - M.astype(dtype, copy=False)
    if _dominant(a):
        return True

    # Each column has 1-norm <= 2s, bounding even the partial products
    # in U' A U by 4s² width. Increase s for large inputs using Python ints.
    s = max(isqrt(_I64 // (8*width)), 8*m*(isqrt(width)+1))
    bound = 4*s*s*width
    dtype = np.int64 if bound + s*s <= _I64 else object
    u = np.zeros((m, m-len(block_sizes)), dtype=dtype)
    gram = []
    start = 0
    for g in block_sizes:
        for j in range(1, g):
            scale = s // j
            u[start:start+j, len(gram)] = scale
            u[start+j, len(gram)] = -j*scale
            gram.append(j*(j+1)*scale**2)
        start += g
    b = u.T @ a.astype(dtype, copy=False) @ u
    for divisor in (2, 4, 20, None):
        proposal = b.copy()
        if divisor:
            for j, norm in enumerate(gram):
                proposal[j, j] -= round(Fraction(norm, divisor))
        try:
            z = np.rint(np.linalg.cholesky(proposal.astype(float)))
        except (np.linalg.LinAlgError, FloatingPointError, OverflowError):
            continue
        if z.shape != b.shape or not np.isfinite(z).all():
            continue
        # Cauchy-Schwarz bounds every partial dot product by the largest
        # squared row norm. Check each square before the exact row sums.
        if bound + int(np.abs(z).max())**2 <= _I64:
            z = z.astype(np.int64)
            if max((z*z).sum(axis=1, dtype=object)) + bound > _I64:
                z = z.astype(object)
        else:
            z = np.array([list(map(int, row)) for row in z], dtype=object)
        if _dominant(b - z @ z.T):
            return True
    return False


def _dual(groups, capacity):
    """Minimum Lagrangian bound, floored in integer profit units.

    A line is (profit, cost - capacity). Intersect two active lines with
    opposite slopes and query the top selections at their intersection.
    """
    def active(num, den):
        value, excess = 0, -capacity
        for q, items in groups:
            for v, w in sorted(items, key=lambda x: num*x[1]-den*x[0])[:q]:
                value += v
                excess += w
        return value, excess

    high, over = active(0, 1)
    if over <= 0:
        return high
    low, under = active(1, 0)
    _check(under <= 0, 'infeasible linear domain')
    while True:
        num, den = high-low, over-under
        value, excess = active(num, den)
        if value*den - num*excess == high*den - num*over:
            return (value*den - num*excess) // den
        if excess == 0:
            return value
        if excess > 0:
            high, over = value, excess
        else:
            low, under = value, excess


def _linear(cell, scores, node):
    """Bound a signed two-quota linear objective in its original units."""
    if 'dual_lambda' in node:
        p, q = _vector(node['dual_lambda'], 2, 'dual_lambda')
        _check(p >= 0 and q > 0, 'invalid dual_lambda')
        price = Fraction(p, q)
        adjusted = [v-price*w for v, w in zip(scores, cell.costs)]
        return price*cell.slack + cell.top(adjusted)

    scale = lcm(*(v.denominator for v in scores))
    items = [(int(v*scale), w) for v, w in zip(scores, cell.costs)]
    m = len(cell.minus)
    groups = [(cell.qm, items[:m]), (cell.qp, items[m:])]
    if cell.extra > 48:
        return Fraction(_dual(groups, cell.slack), scale)

    # dp[t] charges the excess over the t cheapest items. Adding the next
    # item costs w[i]-w[t] >= 0 even for the negative weights of drops.
    prev = {0: 0}
    for quota, group in groups:
        dp = [prev] + [{} for _ in range(quota)]
        for i, (value, cost) in enumerate(group):
            for t in range(min(i, quota-1), -1, -1):
                delta = cost-group[t][1]
                if delta > cell.extra:
                    break
                dest = dp[t+1]
                for used, profit in dp[t].items():
                    key = used+delta
                    if key <= cell.extra and (key not in dest or dest[key] < profit+value):
                        dest[key] = profit+value
        prev = dp[quota]
    return Fraction(max(prev.values()), scale)


def _baseline(c, p, d, w, capacity, k, prefix=None):
    """Pair-conditioned TopSum on symmetric, nonnegative coefficients."""
    if not k:
        return 0
    pair = 3*p
    if k >= 3:
        # Repeated-index zeros can only displace other zeros.
        if prefix is None:
            pair += np.partition(d, 2-k, axis=2)[:, :, 2-k:].sum(axis=2)
        else:
            pair += prefix[:, :, k-3]
    values = 6*c
    if k >= 2:
        values += np.partition(pair, 1-k, axis=1)[:, 1-k:].sum(axis=1)
    return _dual([(k, list(zip(map(int, values), w)))], capacity) // 6


class _Problem:
    def __init__(self, c, p, d, w, b):
        self.w, self.b = w, b
        self.n = n = len(w)
        self.items = frozenset(range(n))
        self.order = tuple(sorted(range(n), key=w.__getitem__))
        self.k_max = sum(weight <= b for weight in accumulate(w[i] for i in self.order))
        self.maxima = [_magnitude(a) for a in (c, p, d)]
        # Any expansion sums at most (n+1)^3 original terms. Allow for
        # symmetry, factors of 6, signed moves and pair-conditioned sums.
        # Proof-supplied numbers (theta, alpha, etc.) are guarded separately.
        dtype = np.int64 if 64*(n+1)**3*max(self.maxima) <= _I64 else object
        self.c, p, d = (a.astype(dtype, copy=False) for a in (c, p, d))
        self.p = p + p.T
        t = d + d.swapaxes(0, 1)
        self.d = t + t.transpose(0, 2, 1) + t.transpose(2, 0, 1)

    @cached_property
    def prefix(self):
        return np.sort(self.d, axis=2)[:, :, ::-1].cumsum(axis=2)

    def expand(self, selected):
        """Exact value, gradient and off-diagonal Hessian at a binary vector."""
        ids = sorted(selected)
        pairs = self.p[ids].sum(axis=0)
        cross = self.d[ids].sum(axis=0)
        triples = cross[ids].sum(axis=0) // 2
        value = (int(self.c[ids].sum()) + int(pairs[ids].sum()) // 2
                 + int(triples[ids].sum()) // 3)
        return value, self.c+pairs+triples, self.p+cross


class _Cell:
    """State derived solely from an anchor and verified tree transitions."""
    def __init__(self, problem, anchor, r, fm=frozenset(), zm=frozenset(),
                 fp=frozenset(), zp=frozenset()):
        self.problem, self.anchor, self.r = problem, anchor, r
        self.fm, self.zm, self.fp, self.zp = fm, zm, fp, zp
        w = problem.w
        self.base = (anchor - fm) | fp
        self.minus = tuple(sorted(anchor - fm - zm, key=lambda i: (-w[i], i)))
        self.plus = tuple(sorted(problem.items - anchor - fp - zp, key=lambda i: (w[i], i)))
        self.qm, self.qp = r-len(fm), r-len(fp)
        self.groups = ((self.minus, self.qm, -1), (self.plus, self.qp, 1))
        self.free = self.minus + self.plus
        self.signs = [-1]*len(self.minus) + [1]*len(self.plus)
        self.costs = [s*w[i] for i, s in zip(self.free, self.signs)]
        self.slack = problem.b - sum(w[i] for i in self.base)
        self.extra = -1
        if all(0 <= q <= len(items) for items, q, _ in self.groups):
            self.extra = self.slack - sum(s*w[i] for items, q, s in self.groups
                                          for i in items[:q])

    def top(self, values):
        m = len(self.minus)
        return (sum(sorted(values[:m], reverse=True)[:self.qm])
                + sum(sorted(values[m:], reverse=True)[:self.qp]))

    def extend(self, fm=(), zm=(), fp=(), zp=()):
        return _Cell(self.problem, self.anchor, self.r, self.fm.union(fm), self.zm.union(zm),
                     self.fp.union(fp), self.zp.union(zp))

    def reduce(self, node):
        changes = []
        for side, (items, q, sign) in zip(('minus', 'plus'), self.groups):
            f, z = 'add_f_'+side, 'add_z_'+side
            forced = _indices(node[f], items[:q], f)
            forbidden = _indices(node[z], items, z)
            _check(forced.isdisjoint(forbidden), 'overlapping reduction')
            w = self.problem.w
            for i in forced:
                _check(q == len(items) or sign*(w[items[q]]-w[i]) > self.extra,
                       f'unproved {f}')
            for i in forbidden:
                _check(q == 0 or sign*(w[i]-w[items[q-1]]) > self.extra,
                       f'unproved {z}')
            changes.extend((forced, forbidden))
        return self.extend(*changes)

    def baseline(self):
        fixed, free = self.zm | self.fp, sorted(self.free)
        q = len(self.minus) - self.qm + self.qp
        problem = self.problem
        cap = problem.b - sum(problem.w[i] for i in fixed)
        value, g, h = problem.expand(fixed)
        return value + _baseline(g[free], h[np.ix_(free, free)],
                                 problem.d[np.ix_(free, free, free)],
                                 [problem.w[i] for i in free], cap, q)


def _enumerate(problem, base, groups, budget):
    """Count and maximize over feasible completions by incremental expansion.

    Complement large quotas. Within each group costs are increasing and a
    prefix difference bounds the cheapest completion of every DFS edge.
    Including signed item i updates (F,g,H) by sign * (g_i,H_i,D_i).
    """
    w = problem.w
    work = []
    for items, q, sign in groups:
        if not 0 <= q <= len(items):
            return 0, None
        if 2*q > len(items):
            base = base.union(items) if sign == 1 else base.difference(items)
            items, q, sign = items[::-1], len(items)-q, -sign
        if q:
            prefix = list(accumulate((sign*w[i] for i in items), initial=0))
            work.append((items, q, sign, prefix))
    extra = problem.b - sum(w[i] for i in base) - sum(prefix[q] for _, q, _, prefix in work)
    if extra < 0:
        return 0, None
    _check(budget > 0, 'max_enum_total exceeded')
    value, grad, hess = problem.expand(base)
    if not work:
        return 1, value
    count, best = 0, None

    def visit(side, start, t, remaining, val, g, h):
        nonlocal count, best
        items, q, sign, prefix = work[side]
        need = q-t
        last = side == len(work)-1
        limit = remaining + prefix[q] - prefix[t]
        if last and need == 1:
            # Every affordable last item completes a distinct subset.
            for j in range(start, len(items)):
                if sign*w[items[j]] > limit:
                    break
                count += 1
                _check(count <= budget, 'max_enum_total exceeded')
                score = val + sign*int(g[items[j]])
                if best is None or score > best:
                    best = score
            return
        for j in range(start, len(items)-need+1):
            if prefix[j+need]-prefix[j] > limit:
                break
            i = items[j]
            left = remaining - sign*(w[i]-w[items[t]])
            child = (side, j+1, t+1) if need > 1 else (side+1, 0, 0)
            # The last level needs only the gradient.
            next_h = None if last and need == 2 else h + sign*problem.d[i]
            visit(*child, left, val + sign*int(g[i]), g + sign*h[i], next_h)

    visit(0, 0, 0, extra, value, grad, hess)
    return count, best


class _Center:
    """Signed mean c on each group. Only nonconstant groups contribute z=d-c."""
    def __init__(self, cell):
        self.cell = cell
        self.scale = lcm(len(cell.minus) or 1, len(cell.plus) or 1)
        self.t = []  # scale * c, in free-coordinate order
        self.active = []
        blocks = []
        self.variance = Fraction(0)
        for items, q, sign in cell.groups:
            m = len(items)
            if 0 < q < m:
                self.active.extend(range(len(self.t), len(self.t)+m))
                blocks.append(m)
                self.variance += Fraction(q*(m-q), m)
            if m:
                self.t.extend([sign*q*(self.scale//m)]*m)
        self.blocks = tuple(blocks)
        self.support = tuple(cell.free[i] for i in self.active)

    def product(self, matrix):
        # Evaluate M c with one common denominator. Keep the inner products
        # integral even when scaling by the group sizes would overflow.
        dtype = object
        if matrix.dtype != object and len(self.t)*self.scale*_magnitude(matrix) <= _I64:
            dtype = np.int64
        mt = list(map(int, matrix @ np.array(self.t, dtype=dtype)))
        constant = -Fraction(sum(t*x for t, x in zip(self.t, mt)), self.scale**2)
        linear = [2*s*x for s, x in zip(self.cell.signs, mt)]
        return constant, linear

    def quadratic(self, matrix, theta, verifier):
        """Bound d'Md by -c'Mc + 2d'Mc + sum theta_i (d_i-c_i)^2."""
        if self.blocks:
            verifier.spectral(matrix[np.ix_(self.active, self.active)],
                              [theta[i] for i in self.active], self.blocks)
        constant, linear = self.product(matrix)
        scores = [Fraction(v, self.scale) for v in linear]
        for i in self.active:
            mu = Fraction(abs(self.t[i]), self.scale)
            constant += theta[i]*mu**2
            scores[i] += theta[i]*(1-2*mu)
        return constant, scores

    def slice_cap(self, matrix, lam):
        constant, linear = self.product(matrix)
        return constant + Fraction(self.cell.top(linear), self.scale) + lam*self.variance


def _shifted(verifier, cell, node, full):
    """Replay a shifted cubic expansion in units of six times the score."""
    problem = cell.problem
    free = cell.free
    drops = _indices(node['b_drops'], cell.minus, 'b_drops', cell.qm)
    adds = _indices(node['b_adds'], cell.plus, 'b_adds', cell.qp)
    theta = node['theta']
    if type(theta) is int:
        theta = [theta]*len(free)
    _vector(theta, len(free), 'theta')
    mode = node['slice_mode']
    if mode == 'dual_group':
        _check(not full, 'dual_group slices require re-expansion')
    else:
        _check(mode in ('global', 'active_zero_sum'), 'unknown slice_mode')
        _check(full or cell.qm == cell.qp, 'free displacement is not zero-sum')

    value, g, h = problem.expand(cell.anchor if full else cell.base)
    fm, fp = (cell.fm, cell.fp) if full else (frozenset(), frozenset())
    fixed = tuple(sorted(fm)) + tuple(sorted(fp))
    active = fixed + free
    if mode == 'global':
        _check(verifier.caps is not None, 'missing global_slice_caps')
    else:
        lams = _vector(node['slice_lams'], len(free), 'slice_lams')
        if mode == 'active_zero_sum':
            _check(len(active) >= 2, 'active_zero_sum support too small')

    # D[b] uses the complete signed displacement of the reference point.
    d = problem.d
    matrix = 3*h + d[list(fp | adds)].sum(axis=0) - d[list(fm | drops)].sum(axis=0)
    center = _Center(cell)
    constant, scores = center.quadratic(matrix[np.ix_(free, free)], theta, verifier)
    # Fixed coordinates contribute 6 g_F' d_F + d_F' M_FF d_F
    # and a cross term 2 d_U' M_UF d_F, with no centering loss.
    fixed_d = [(i, -1 if i in fm else 1) for i in fixed]

    def fixed_column(i):
        return sum(s*int(matrix[i, j]) for j, s in fixed_d)

    constant += sum(s*(6*int(g[i]) + fixed_column(i)) for i, s in fixed_d)
    radius = cell.r if full else cell.qm
    for idx, (i, sign) in enumerate(zip(free, cell.signs)):
        scores[idx] += sign*(6*int(g[i]) + 2*fixed_column(i))
        # The gradient uses sign(d_i). The slice uses sign(d_i-b_i),
        # which is reversed on the reference set.
        chosen = i in drops or i in adds
        direction = -sign if chosen else sign
        if mode == 'dual_group':
            lam = lams[idx]
            if center.blocks:
                verifier.slice_psd(i, direction, center.support, center.blocks, lam)
            cap = center.slice_cap(direction*d[i][np.ix_(free, free)], lam)
        else:
            if mode == 'global':
                support = tuple(range(problem.n))
                lam = verifier.caps[i][0 if direction == 1 else 1]
            else:
                support = active
                lam = lams[idx]
            verifier.slice_psd(i, direction, support, (len(support),), lam)
            cap = 2*radius*lam
        # |d_i-b_i| equals 1-y_i on the reference set, y_i elsewhere.
        # This also holds for negative caps.
        if chosen:
            constant += cap
            scores[idx] -= cap
        else:
            scores[idx] += cap
    return value + (constant + _linear(cell, scores, node)) // 6


def _cubic(cell, alpha):
    """Signed residual TopSum for exactly t drops in each triple."""
    m = len(cell.free)
    if cell.qm + cell.qp < 3:
        return 0
    x, y = np.triu_indices(m, 1)
    pair, k = np.nonzero(y[:, None] < np.arange(m))
    i, j = x[pair], y[pair]
    cut = len(cell.minus)
    kind = (i < cut).astype(int) + (j < cut) + (k < cut)
    free = np.array(cell.free)
    i, j, k = free[i], free[j], free[k]
    residual = cell.problem.d[i, j, k]
    if any(alpha):
        width = cell.problem.maxima[2] + 3*max(map(abs, alpha))
        dtype = np.int64 if width*len(k) <= _I64 else object
        a = np.array(alpha, dtype=dtype)
        residual = residual - a[i] - a[j] - a[k]
    total = 0
    for t in range(4):
        count = comb(cell.qm, t)*comb(cell.qp, 3-t)
        if count:
            values = residual[kind == t]
            if t % 2:
                values = -values
            total += int(np.partition(values, -count)[-count:].sum())
    return total


def _residual(cell, node, verifier=None):
    """Subtracting alpha_i + alpha_j + alpha_k from D_ijk adds (1-r) alpha'd
    to the linear term for a balanced displacement of squared norm 2r.
    """
    problem = cell.problem
    alpha = _vector(node.get('alpha', [0]*problem.n), problem.n, 'alpha')
    _check(not (cell.fm or cell.fp) or not any(alpha), 'alpha requires no forced moves')
    value, g, h = problem.expand(cell.base)
    free = cell.free
    constant = 0
    if verifier is None:
        scores = _row_topsum(cell, h, triples=False)
    else:
        _check(not cell.fm and not cell.fp and cell.r >= 2, 'invalid residual_alpha domain')
        if node['space'] == 'global_zero_sum':
            theta = _vector(node['theta'], problem.n, 'theta')
            verifier.spectral(h, theta, (problem.n,))
            scores = [theta[i] for i in free]
        else:
            _check(node['space'] == 'dual_group', 'unknown residual_alpha space')
            theta = _vector(node['theta'], len(free), 'theta')
            constant, scores = _Center(cell).quadratic(h[np.ix_(free, free)], theta, verifier)
    for idx, (i, sign) in enumerate(zip(free, cell.signs)):
        scores[idx] += 2*sign*(int(g[i]) + (1-cell.r)*alpha[i])
    return value + (constant + _linear(cell, scores, node)) // 2 + _cubic(cell, alpha)


def _row_topsum(cell, h, triples):
    """Signed row TopSum, optionally conditioning third items on both endpoints."""
    scores = []
    for x, qx, sx in cell.groups:
        if not qx:
            scores.extend([0]*len(x))
            continue
        rows = np.zeros(len(x), dtype=h.dtype)
        for y, qy, sy in cell.groups:
            need = qy - (sx == sy)
            if not need:
                continue
            pairs = (3 if triples else 1)*sx*sy*h[np.ix_(x, y)]
            if triples:
                # Each unordered triple is charged to six ordered pairs.
                # Exclude both endpoints even from a strictly negative row.
                for z, qz, sz in cell.groups:
                    count = qz - (sx == sz) - (sy == sz)
                    if not count:
                        continue
                    values = sx*sy*sz*cell.problem.d[np.ix_(x, y, z)]
                    sentinel = -cell.problem.maxima[2]-1
                    idx = np.arange(len(z))
                    if sx == sz:
                        values[idx, :, idx] = sentinel
                    if sy == sz:
                        values[:, idx, idx] = sentinel
                    values.partition(-count, axis=2)
                    pairs += values[:, :, -count:].sum(axis=2)
            if sx == sy:
                np.fill_diagonal(pairs, int(pairs.min())-1)
            pairs.partition(-need, axis=1)
            rows += pairs[:, -need:].sum(axis=1)
        scores.extend(map(int, rows))
    return scores


def _nonspec(cell, node):
    mode = node['mode']
    _check(mode in ('quad_residual', 'pair_triple', 'min_both'), 'unknown nonspec mode')
    bounds = []
    if mode != 'pair_triple':
        bounds.append(_residual(cell, node))
    if mode != 'quad_residual':
        value, g, h = cell.problem.expand(cell.base)
        rows = _row_topsum(cell, h, triples=True)
        scores = [6*sign*int(g[i]) + row for i, sign, row in zip(cell.free, cell.signs, rows)]
        bounds.append(value + _linear(cell, scores, node) // 6)
    return min(bounds)


def _upper(obj):
    ub = obj['ub']
    return None if ub is None else _integer(ub, 'ub')


def _covers(ub, required):
    # None is negative infinity, never an unchecked/missing bound.
    return required is None or (ub is not None and ub >= required)


def _maximum(bounds):
    return max((v for v in bounds if v is not None), default=None)


class _Verifier:
    """One proof, with its own enumeration budget and slice certificates."""
    def __init__(self, problem, proof, budget):
        self.problem = problem
        self.arm = proof['arm']
        self.budget = budget
        self.nodes = self.count = self.spectral_checks = 0
        self.slices = set()
        self.caps = proof.get('global_slice_caps')
        if 'global_slice_caps' in proof:
            _check(type(self.caps) is list and len(self.caps) == problem.n,
                   'invalid global_slice_caps')
            for pair in self.caps:
                _vector(pair, 2, 'global_slice_caps entry')

    def spectral(self, matrix, theta, blocks):
        _check(_verify_block_psd(matrix, theta, blocks), 'unproved spectral diagonal')
        self.spectral_checks += 1

    def slice_psd(self, item, sign, support, blocks, lam):
        key = (item, sign, support, blocks, lam)
        if key not in self.slices:
            matrix = self.problem.d[item][np.ix_(support, support)]
            _check(_verify_block_psd(sign*matrix, lam, blocks), f'unproved slice cap for {item}')
            self.slices.add(key)

    def enumerate(self, node, base, groups):
        count, best = _enumerate(self.problem, base, groups, self.budget-self.count)
        self.count += count
        if 'expected_count' in node:
            _check(_integer(node['expected_count'], 'expected_count') == count,
                   'wrong expected_count')
        return best

    def node(self, node, k, cell=None):
        _check(type(node) is dict and type(node.get('rule')) is str, 'invalid proof node')
        self.nodes += 1
        rule, ub = node['rule'], _upper(node)
        if rule == 'min_of':
            children = node['children']
            _check(type(children) is list and children, 'min_of requires children')
            bounds = [self.node(child, k, cell) for child in children]
            required = None if None in bounds else min(bounds)
        elif cell is None:
            required = self.root(node, rule, k)
        else:
            required = self.swap(node, rule, k, cell)
        _check(_covers(ub, required), f'{rule} ub {ub} below verified bound {required}')
        return ub

    def root(self, node, rule, k):
        problem = self.problem
        if rule == 'trivial_k':
            return sum(comb(k, degree)*v for degree, v in enumerate(problem.maxima, 1))
        if rule == 'baseline_k':
            return _baseline(problem.c, problem.p, problem.d, problem.w, problem.b, k,
                             problem.prefix if k >= 3 else None)
        if rule == 'enumerate_k':
            return self.enumerate(node, frozenset(), [(problem.order, k, 1)])
        if rule == 'swap_partition':
            anchor = _indices(node['anchor'], problem.items, 'anchor', k)
            cells = node['r_cells']
            _check(type(cells) is list and len(cells) == min(k, problem.n-k)+1,
                   'incomplete swap partition')
            return _maximum(self.node(child, k, _Cell(problem, anchor, r))
                            for r, child in enumerate(cells))
        raise ProofVerificationError(f'unknown cardinality rule {rule!r}')

    def swap(self, node, rule, k, cell):
        if rule == 'infeasible':
            _check(cell.extra < 0 and node['ub'] is None, 'invalid infeasible claim')
            return None
        if rule == 'enumerate':
            return self.enumerate(node, cell.base, cell.groups)
        if rule == 'branch':
            _check(self.arm != 'C13', 'C13 forbids branching')
            side, pivot = node['side'], _integer(node['pivot'], 'pivot')
            if side == 'minus':
                _check(pivot in cell.minus, 'invalid minus pivot')
                yes, no = cell.extend(fm=[pivot]), cell.extend(zm=[pivot])
            else:
                _check(side == 'plus' and pivot in cell.plus, 'invalid side or plus pivot')
                yes, no = cell.extend(fp=[pivot]), cell.extend(zp=[pivot])
            return _maximum([self.node(node['yes'], k, yes), self.node(node['no'], k, no)])
        _check(cell.extra >= 0, f'infeasible domain for {rule}')
        if rule == 'reduce':
            return self.node(node['child'], k, cell.reduce(node))
        if rule == 'baseline_node':
            return cell.baseline()
        if rule == 'nonspec_topsum':
            return _nonspec(cell, node)
        if rule == 'dual_group_spectral':
            _check(self.arm != 'C7', 'C7 forbids spectral bounds')
            _check(self.arm != 'C12' or node.get('slice_mode') not in
                   ('dual_group', 'active_zero_sum'), 'C12 forbids local slices')
            variant = node['variant']
            if variant == 'residual_alpha':
                return _residual(cell, node, self)
            if variant in ('full_a_shifted_slice', 'reexpanded_shifted_slice'):
                return _shifted(self, cell, node, variant == 'full_a_shifted_slice')
            raise ProofVerificationError(f'unknown spectral variant {variant!r}')
        raise ProofVerificationError(f'unknown swap rule {rule!r}')

    def verify(self, proof, score, upper):
        p = self.problem
        _check(_integer(proof['k_max'], 'k_max') == p.k_max, 'incorrect k_max')
        entries = proof['k_proofs']
        _check(type(entries) is list and len(entries) == p.k_max+1, 'incomplete k_proofs')
        for k, entry in enumerate(entries):
            _check(type(entry) is dict and _integer(entry['k'], 'k') == k, 'invalid k order')
            ub = _upper(entry)
            _check(_covers(upper, ub) and (k or _covers(ub, 0)), f'invalid k={k} upper bound')
            try:
                bound = self.node(entry['node'], k)
            except ProofVerificationError as exc:
                raise ProofVerificationError(f'k={k}: {exc}') from exc
            _check(_covers(ub, bound), f'k={k} upper bound below root')
        return dict(valid=True, schema=_SCHEMA, arm=self.arm, case_key=proof['case_key'],
                    npz_sha256=proof['npz_sha256'],
                    n=p.n, k_max=p.k_max, incumbent_score=score, certified_upper=upper,
                    certified_closed=(upper == score), nodes_checked=self.nodes,
                    spectral_checks=self.spectral_checks, slice_checks=len(self.slices),
                    subsets_enumerated=self.count)


def verify_proof_arrays(C, P, D, W, B, proof, *, max_enum_total=2_000_000) -> dict:
    """Replay a proof on canonical arrays. Raw hash binding is in verify_proof."""
    try:
        _check(type(proof) is dict and type(proof['schema']) is str and
               proof['schema'] == _SCHEMA, 'invalid schema')
        _check(type(proof['arm']) is str and type(proof['case_key']) is str,
               'invalid arm or case_key')
        _sha(proof['npz_sha256'])
        _check(_integer(max_enum_total, 'max_enum_total') >= 0, 'negative enumeration limit')
        data = _inputs(C, P, D, W, B)
        n = len(data[3])
        _check(_integer(proof['n'], 'n') == n, 'incorrect n')
        bits = _vector(proof['incumbent_bits'], n, 'incumbent_bits')
        score = _score(*data, bits)
        _check(_integer(proof['incumbent_score'], 'incumbent_score') == score,
               'incorrect incumbent_score')
        upper = _integer(proof['certified_upper'], 'certified_upper')
        _check(upper >= score, 'certified_upper below incumbent')
        return _Verifier(_Problem(*data), proof, max_enum_total).verify(proof, score, upper)
    except ProofVerificationError:
        raise
    except (KeyError, TypeError, ValueError, IndexError, ArithmeticError, RecursionError) as exc:
        raise ProofVerificationError(f'invalid proof or arrays: {exc}') from exc


def _json_object(pairs):
    obj = dict(pairs)
    _check(len(obj) == len(pairs), 'duplicate JSON member')
    return obj


def _invalid_number(token):
    raise ProofVerificationError(f'invalid JSON number {token}')


def _load_npz(blob, key):
    # Load precisely the byte snapshot that was hashed, never reopen a path.
    with np.load(gzip.io.BytesIO(blob), allow_pickle=False) as arrays:
        _check(sorted(arrays.files) == ['B', 'C', 'D', 'P', 'W'], 'invalid NPZ roster')
        data = tuple(arrays[name] for name in 'CPDWB')
    _check(all(a.dtype.str == '<i8' for a in data), 'invalid NPZ dtype')
    _, p, d, w, b = data
    _check(w.size and 10 <= w.min() <= w.max() <= 50 and b.item() >= w.max(),
           'invalid canonical weights or capacity')
    if key:
        density, n, _ = map(int, key.split('_'))
        _check(w.shape == (n,), 'case_key size mismatch')
        for a, degree in ((p, 2), (d, 3)):
            _check(np.count_nonzero(a)*100 == comb(n, degree)*density,
                   'invalid canonical support')
    return data


def verify_proof(npz_source, expected_npz_sha, proof_or_path, *, max_enum_total=2_000_000,
                 expected_proof_sha256=None) -> dict:
    """Authenticate a canonical NPZ snapshot and verify a dict, JSON or gzip proof."""
    try:
        if isinstance(npz_source, (bytes, bytearray, memoryview)):
            blob = bytes(npz_source)
        elif hasattr(npz_source, 'read'):
            blob = bytes(npz_source.read())
        else:
            blob = Path(npz_source).read_bytes()
        sha = hashlib.sha256(blob).hexdigest()
        if expected_npz_sha is not None:
            _check(sha == _sha(expected_npz_sha), 'wrong NPZ hash')
        if type(proof_or_path) is dict:
            _check(expected_proof_sha256 is None, 'proof hash requires a file')
            proof = proof_or_path
        else:
            path = Path(proof_or_path)
            raw = path.read_bytes()
            if expected_proof_sha256 is not None:
                _check(hashlib.sha256(raw).hexdigest() == expected_proof_sha256, 'wrong proof hash')
            if path.suffix == '.gz':
                raw = gzip.decompress(raw)
            proof = json.loads(raw.decode('utf-8'), object_pairs_hook=_json_object,
                               parse_constant=_invalid_number)
        _check(type(proof) is dict and _sha(proof['npz_sha256']) == sha,
               'proof npz_sha256 mismatch')
        data = _load_npz(blob, proof['case_key'])
    except ProofVerificationError:
        raise
    except Exception as exc:
        # Normalize I/O, JSON, compression and archive decoding errors.
        raise ProofVerificationError(f'invalid input: {exc}') from exc
    return verify_proof_arrays(*data, proof, max_enum_total=max_enum_total)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('npz_path', metavar='NPZ_PATH')
    parser.add_argument('expected_sha', metavar='EXPECTED_SHA')
    parser.add_argument('proof_json', metavar='PROOF_JSON')
    args = parser.parse_args(argv)
    try:
        result = verify_proof(args.npz_path, args.expected_sha, args.proof_json)
    except ProofVerificationError as exc:
        print(f'verification failed: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
