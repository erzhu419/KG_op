"""Anytime arithmetic swap-cell certificates for canonical cubic knapsack.

A heap entry points to an already proved leaf. A replacement is published
only after the entire new proof is available. C11, C12 and C7 split the
same kind of leaf. C13 replaces whole cells by exact enumerations.
"""
from dataclasses import dataclass
from functools import cached_property, lru_cache
import gzip
from heapq import heappop, heappush
from itertools import accumulate, count
import json
from math import ceil, comb, gcd, isqrt, lcm
from pathlib import Path
from time import process_time

import numpy as np

if __package__ and '.' in __package__:
    from ..ckp_phase1 import h1_swap_cert as v1
    from ..ordered.warm import exact_score
else:
    from ckp_phase1 import h1_swap_cert as v1
    from ordered.warm import exact_score


_ENUM_LIMIT = 1000
_ENUM_TOTAL = 20_000
_ROUTE_B_ENUM_TOTAL = 1_500_000
_I64 = (1 << 63) - 1
_Cutoff = v1._Cutoff
_check = v1._check


# ---- Exact spectral certificates ------------------------------------------------

@lru_cache(128)
def _basis(blocks):
    """Orthonormal proposal basis and the local Helmert column numbers."""
    n = sum(blocks)
    u = np.zeros((n, n-len(blocks)))
    i = j = 0
    for m in blocks:
        u[i:i+m, j:j+m-1] = v1._helmert(m)
        i += m
        j += m-1
    col = np.concatenate([np.arange(1, m) for m in blocks])
    return u / np.sqrt(col*(col+1)), col


def _project(a, blocks):
    """Right multiply by unscaled block Helmert using exact prefix sums."""
    parts = []
    pos = 0
    for m in blocks:
        block = a[:, pos:pos+m]
        parts.append(block.cumsum(axis=1)[:, :-1] - block[:, 1:]*np.arange(1, m))
        pos += m
    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)


def _residual_ok(h, theta, blocks):
    """Prove U'(diag(theta)-H)U = ZZ' + R with strict row margin >= 1.

    Each scaled column has 1-norm <= 2s. All partial products, including
    the unscaled prefix sums, fit signed int64 by the bound 4s²*width.
    Bound ZZ' separately and fall back to Python ints for wide row sums.
    """
    n = len(h)
    width = max(map(abs, theta)) + max(abs(int(h.min())), abs(int(h.max())))
    # Match replay's column scales. Switch to a purely integer diagonal
    # construction if the compression would need wide object products.
    s = max(isqrt(_I64 // (8*max(1, width))), 8*n*(isqrt(width)+1))
    if 4*s*s*max(1, width) > _I64//2:
        return False
    _, col = _basis(blocks)
    scale = s // col
    gram = col*(col+1)*scale**2
    a = np.diag(np.asarray(theta, dtype=np.int64)) - h.astype(np.int64, copy=False)
    b = _project(_project(a, blocks).T, blocks)
    b *= scale
    b *= scale[:, None]
    proposal = b.copy()
    proposal.flat[::len(b)+1] -= gram//2
    try:
        z = np.rint(np.linalg.cholesky(proposal.astype(float)))
    except np.linalg.LinAlgError:
        return False
    if z.shape != b.shape or not np.max(np.abs(z)) <= isqrt(_I64//2):
        return False
    z = z.astype(np.int64)
    # Cauchy-Schwarz also bounds every partial dot product.
    # Shift each square before summing so even n maximal terms fit. Each
    # discarded fraction adds less than one unit to the shifted row sum.
    squares = z*z
    shift = n.bit_length()
    if (squares >> shift).sum(axis=1).max() > ((_I64//2) >> shift) - n:
        if max(map(sum, squares.tolist())) > _I64//2:
            return False
    residual = b - z @ z.T
    mag = np.abs(residual)
    if mag.max() <= _I64//n:
        return bool(np.all(2*residual.diagonal() > mag.sum(axis=1)))
    return all(2*d >= sum(row)+1 for d, row in
               zip(residual.diagonal().tolist(), mag.tolist()))


def _dominant(h, blocks):
    """Fallback for large integers or failed proposals. Use Z=0.

    Choose a diagonal dominating both H and its integer projection.
    U'U is diagonal, so every projected residual row has margin >= 1.
    """
    a = np.array(list(map(int, h.flat)), dtype=object).reshape(h.shape)
    b = _project(_project(a, blocks).T, blocks)
    _, col = _basis(blocks)
    bound = max(sum(map(abs, row)) for row in a) + 1
    for row, j in zip(b, col.tolist()):
        bound = max(bound, 1 + sum(map(abs, row)) // (j*(j+1)))
    return bound


def _uniform(matrix, block_sizes):
    blocks = tuple(block_sizes)
    h = np.asarray(matrix)
    if h.dtype != object:
        u, _ = _basis(blocks)
        try:
            eig = np.linalg.eigvalsh(u.T @ h @ u)[-1]
            if np.isfinite(eig):
                lam = ceil(eig)+1
                if _residual_ok(h, [lam]*len(h), blocks):
                    return lam
        except np.linalg.LinAlgError:
            pass
    return _dominant(h, blocks)


def _diagonals(h, blocks, weights):
    """Uniform and item-specific proposals. Only certified ones survive."""
    lam = _uniform(h, blocks)
    yield lam
    if h.dtype == object or len(h) < 4:
        return
    u, _ = _basis(blocks)
    t = np.zeros(len(h))
    w = np.asarray(weights, dtype=float)
    w /= w.sum()
    best = lam
    proposal = None
    try:
        for step in range(4):
            projected = u.T @ (h - np.diag(t)) @ u
            eig = np.linalg.eigvalsh(projected)
            if step == 0:
                scale = (eig[-1]-eig[0])/2
            objective = w @ t + eig[-1]
            if objective < best:
                best, proposal = objective, t + eig[-1]
            if step < 3:
                # One step of shifted inverse iteration needs only the top
                # vector. Computing the full eigensystem can exhaust a short
                # CPU budget in a single call on threaded BLAS builds.
                projected.flat[::len(eig)+1] -= eig[-1] + max(1., scale)*1e-9
                vec = np.linalg.solve(projected, np.ones(len(eig)))
                t += (scale/(step+1)**0.5) * ((u @ (vec/np.linalg.norm(vec)))**2 - w)
    except np.linalg.LinAlgError:
        return
    if proposal is not None and np.isfinite(proposal).all():
        theta = [ceil(x)+1 for x in proposal]
        if max(theta) > lam and _residual_ok(h, theta, blocks):
            yield theta


def _centered(matrix, sizes, quotas, theta):
    """Return (constant, selection scores, denominator) bounding d'Md.

    After reduction every nonempty group is nondegenerate. Write d=c+z
    with c_i=sign_g*q_g/m_g. Then d'Md = -c'Mc+2(Mc)'d+z'Mz, where z
    sums to zero *separately* on each side, even for unequal quotas.
    The final term is bounded by sum theta_i*(y_i-q_g/m_g)^2, y_i binary.
    """
    m, p = sizes
    qm, qp = quotas
    scale = lcm(m or 1, p or 1)
    den = scale*scale
    cm = -qm*scale//(m or 1)
    cp = qp*scale//(p or 1)
    diag = [theta]*(m+p) if isinstance(theta, int) else theta
    # Only unscaled group sums use the problem's bounded integer dtype.
    left = matrix[:, :m].sum(axis=1).tolist()
    right = matrix[:, m:].sum(axis=1).tolist()
    const, values = 0, []
    for i, (a, b, t) in enumerate(zip(left, right, diag)):
        c, sign = (cm, -1) if i < m else (cp, 1)
        mc = cm*int(a) + cp*int(b)
        const += c*(int(t)*c - mc)
        values.append(scale*(2*sign*mc + int(t)*(scale-2*abs(c))))
    return const, values, den


# ---- Feasible swap coordinates and linear optimization --------------------------

class _Anchor(v1._Anchor):
    def __init__(self, problem, selected):
        super().__init__(problem, selected)
        # The replay order breaks *both* weight ties by increasing index.
        self.inside.sort(key=lambda i: (-problem.w[i], i))
        self.costs = ([-problem.w[i] for i in self.inside], self.costs[1])

    @cached_property
    def diagonals(self):
        n, k = self.problem.n, len(self.inside)
        weights = [n-k if i in self.selected else k for i in range(n)]
        return [([t]*n if isinstance(t, int) else t)
                for t in _diagonals(self.h, (n,), weights)]


@dataclass
class _State:
    anchor: _Anchor
    r: int
    fm: tuple = ()
    zm: tuple = ()
    fp: tuple = ()
    zp: tuple = ()

    def __post_init__(self):
        a = self.anchor
        w = a.problem.w
        minus = set(self.fm + self.zm)
        plus = set(self.fp + self.zp)
        self.um = tuple(i for i in a.inside if i not in minus)
        self.up = tuple(i for i in a.outside if i not in plus)
        self.u = self.um + self.up
        self.sizes = len(self.um), len(self.up)
        self.quotas = self.r-len(self.fm), self.r-len(self.fp)
        self.costs = (tuple(-w[i] for i in self.um), tuple(w[i] for i in self.up))
        self.slack = a.slack + sum(w[i] for i in self.fm) - sum(w[i] for i in self.fp)
        self.extra = self.slack - sum(sum(row[:q]) for row, q in zip(self.costs, self.quotas))

    @property
    def feasible(self):
        return self.extra >= 0 and all(0 <= q <= m for m, q in zip(self.sizes, self.quotas))

    @property
    def base(self):
        return self.anchor.selected.difference(self.fm).union(self.fp)

    def expand(self):
        if self.fm or self.fp:
            val, g, h = self.anchor.problem.expand(self.base)
            return val, g.tolist(), h
        a = self.anchor
        return a.value, a.g, a.h

    def fix(self, fm=(), zm=(), fp=(), zp=()):
        return _State(self.anchor, self.r, self.fm+fm, self.zm+zm, self.fp+fp, self.zp+zp)


def _reduce(state):
    """Remove impossible moves and commit mandatory moves to a fixed point."""
    proofs = []
    while state.feasible:
        changes = []
        for items, costs, q in zip((state.um, state.up), state.costs, state.quotas):
            forced = tuple(i for i, w in zip(items[:q], costs[:q])
                           if q == len(items) or costs[q]-w > state.extra)
            excluded = tuple(i for i, w in zip(items[q:], costs[q:])
                             if not q or w-costs[q-1] > state.extra)
            changes.extend((forced, excluded))
        if not any(changes):
            break
        fm, zm, fp, zp = changes
        proofs.append(dict(rule='reduce', add_f_minus=list(fm), add_z_minus=list(zm),
                           add_f_plus=list(fp), add_z_plus=list(zp)))
        state = state.fix(*changes)
    return state, proofs


def _dual(groups, quotas, capacity, scale):
    """Intersect supporting lines until their crossing minimizes the dual."""
    def line(num, den):
        chosen = [item for group, q in zip(groups, quotas)
                  for item in sorted(group, key=lambda x: num*x[1]-den*x[0])[:q]]
        return sum(v for v, _ in chosen), sum(w for _, w in chosen)-capacity

    left, over = line(0, 1)
    if over <= 0:
        return left, [0, 1]
    right, under = line(1, 0)
    while True:
        num, den = left-right, over-under
        value, excess = line(num, den)
        bound = value*den-num*excess
        if not excess or bound == left*den-num*over:
            # Store the multiplier in the original units seen by replay.
            g = gcd(num, den*scale)
            return bound//den, [num//g, den*scale//g]
        if excess > 0:
            left, over = value, excess
        else:
            right, under = value, excess


def _linear(state, values, proof, scale=1):
    """Exact grouped DP near the capacity boundary, otherwise rational dual."""
    m = len(state.um)
    groups = [list(zip(row, costs)) for row, costs in
              zip((values[:m], values[m:]), state.costs)]
    if state.extra > 48:
        ub, proof['dual_lambda'] = _dual(groups, state.quotas, state.slack, scale)
        return ub
    prev = {0: 0}
    for row, q in zip(groups, state.quotas):
        dp = [prev] + [{} for _ in range(q)]
        for i, (v, cost) in enumerate(row):
            for t in range(min(i, q-1), -1, -1):
                delta = cost-row[t][1]
                if delta > state.extra:
                    break
                dest = dp[t+1]
                for used, profit in dp[t].items():
                    key = used+delta
                    if key <= state.extra and (key not in dest or profit+v > dest[key]):
                        dest[key] = profit+v
        prev = dp[q]
    return max(prev.values())


# ---- Exact enumeration ----------------------------------------------------------

def _coordinates(state):
    """Use the smaller of a choice and its complement on each side.

    Complementing flips the signed costs and reverses their order. The
    excess over the cheapest completion is unchanged.
    """
    base = state.base
    groups = []
    for sign, items, costs, q in zip((-1, 1), (state.um, state.up), state.costs, state.quotas):
        if 2*q > len(items):
            base.symmetric_difference_update(items)
            sign, items, costs, q = -sign, items[::-1], tuple(-c for c in costs[::-1]), len(items)-q
        if q:
            groups.append((sign, items, costs, q, tuple(accumulate(costs, initial=0))))
    return base, groups


def _count(state, limit, stop):
    """Exact number of feasible choices, saturated at limit+1."""
    _, groups = _coordinates(state)

    @lru_cache(32768)
    def visit(side, start, t, extra):
        _check(stop)
        if side == len(groups):
            return 1
        _, items, costs, q, prefix = groups[side]
        need = q-t
        if side+1 == len(groups) and prefix[-1]-prefix[-1-need] <= extra+prefix[q]-prefix[t]:
            return min(limit+1, comb(len(items)-start, need))
        total = 0
        for j in range(start, len(items)-need+1):
            if prefix[j+need]-prefix[j] > extra+prefix[q]-prefix[t]:
                break
            budget = extra-costs[j]+costs[t]
            total += (visit(side, j+1, t+1, budget) if need > 1
                      else visit(side+1, 0, 0, budget))
            if total > limit:
                return limit+1
        return total

    try:
        return visit(0, 0, 0, state.extra)
    finally:
        visit.cache_clear()


def _enumerate(state, offer, stop):
    """DFS with incremental exact Taylor rows, O(depth) per last choice.

    At extension i, cache s_i H_prefix[i,:]. Adding the cached rows to g
    gives the exact gradient at the current prefix. Every triple is thus
    charged once, at the last of its three moves.
    """
    base, groups = _coordinates(state)
    problem = state.anchor.problem
    if base == state.anchor.selected:
        a = state.anchor
        value, g, h = a.value, a.g, a.h
    else:
        value, grad, h = problem.expand(base)
        g = grad.tolist()
    if not groups:
        offer(value, base)
        return dict(rule='enumerate', ub=value, expected_count=1)
    best, total = None, 0
    prefix_moves, rows = [], []

    def visit(side, start, t, extra, val):
        nonlocal best, total
        sign, items, costs, q, prefix = groups[side]
        need = q-t
        last = need == 1 and side+1 == len(groups)
        for j in range(start, len(items)-need+1):
            if prefix[j+need]-prefix[j] > extra+prefix[q]-prefix[t]:
                break
            if total % 256 == 0:
                _check(stop)
            i = items[j]
            marginal = g[i]
            for row in rows:
                marginal += row[i]
            new = val + sign*marginal
            if last:
                total += 1
                if best is None or new > best:
                    best = new
                    chosen = base.symmetric_difference(u for u, _ in prefix_moves)
                    chosen.symmetric_difference_update((i,))
                    offer(new, chosen)
                continue
            row = sign*h[i]
            for u, s in prefix_moves:
                if s == sign:
                    row += problem.d[u, i]
                else:
                    row -= problem.d[u, i]
            rows.append(row.tolist())
            prefix_moves.append((i, sign))
            budget = extra-costs[j]+costs[t]
            if need > 1:
                visit(side, j+1, t+1, budget, new)
            else:
                visit(side+1, 0, 0, budget, new)
            prefix_moves.pop()
            rows.pop()

    visit(0, 0, 0, state.extra, value)
    return dict(rule='enumerate', ub=best, expected_count=total)


# ---- Non-spectral bounds --------------------------------------------------------

def _top_rows(values, k):
    """Sum the k largest entries along the last axis, including negative ones."""
    if not k:
        return np.zeros(values.shape[:-1], dtype=values.dtype)
    return np.partition(values, -k, axis=-1)[..., -k:].sum(axis=-1)


def _signed_rows(state, h, d):
    """Quadratic and pair-conditioned TopSums in signed move coordinates."""
    m, p = state.sizes
    n = m+p
    signs = np.array([-1]*m + [1]*p, dtype=h.dtype)
    quad = h * signs[:, None] * signs
    tensor = d * signs[:, None, None] * signs[None, :, None] * signs
    # Exclude both endpoints even when every admissible third item is negative.
    low = -int(d.max())-1
    idx = np.arange(n)
    tensor[idx, :, idx] = low
    tensor[:, idx, idx] = low
    groups = (slice(0, m), slice(m, n))
    pair = 3*quad
    for i, a in enumerate(groups):
        for j, b in enumerate(groups):
            if i == j and state.quotas[i] < 2:
                continue
            for k, c in enumerate(groups):
                need = state.quotas[k] - (i == k) - (j == k)
                if need > 0:
                    pair[a, b] += _top_rows(tensor[a, b, c], need)

    def scores(matrix):
        np.fill_diagonal(matrix, int(matrix.min())-1)
        sums = np.zeros(n, dtype=matrix.dtype)
        for i, a in enumerate(groups):
            if not state.quotas[i]:
                continue
            for j, b in enumerate(groups):
                sums[a] += _top_rows(matrix[a, b], state.quotas[j]-(i == j))
        return sums.tolist()

    return scores(quad), scores(pair)


@lru_cache(16)
def _triple_indices(n):
    i, j = np.triu_indices(n, 1)
    pair, k = np.nonzero(j[:, None] < np.arange(n))
    return i[pair], j[pair], k


def _cubic(state, alpha=None):
    """Signed TopSum over distinct triples on the current free support."""
    qm, qp = state.quotas
    if qm+qp < 3:
        return 0
    m = len(state.um)
    i, j, k = _triple_indices(len(state.u))
    kind = (i < m).astype(int) + (j < m) + (k < m)
    u = np.asarray(state.u)
    vals = state.anchor.problem.d[u[i], u[j], u[k]]
    if alpha and any(alpha):
        a = np.asarray([alpha[item] for item in state.u], dtype=vals.dtype)
        vals = vals-a[i]-a[j]-a[k]
    total = 0
    for t in range(4):
        need = comb(qm, t)*comb(qp, 3-t)
        if need:
            row = vals[kind == t]
            total += int(_top_rows(-row if t % 2 else row, need))
    return total


def _nonspec(state, val, g, h):
    u = state.u
    d = state.anchor.problem.d[np.ix_(u, u, u)]
    quad, pair = _signed_rows(state, h[np.ix_(u, u)], d)
    signed_g = [-g[i] for i in state.um] + [g[i] for i in state.up]
    proofs = []
    for mode, coeffs, scale in (('quad_residual', quad, 2), ('pair_triple', pair, 6)):
        node = dict(rule='nonspec_topsum', mode=mode)
        values = [scale*x+int(y) for x, y in zip(signed_g, coeffs)]
        node['ub'] = val + _linear(state, values, node)//scale
        if scale == 2:
            node['ub'] += _cubic(state)
        proofs.append(node)
    # A non-spectral measure of how much the cubic perturbs each row.
    impact = [abs(int(y)-3*int(x)) for x, y in zip(quad, pair)]
    return min(proofs, key=lambda p: p['ub']), impact


def _baseline_node(state):
    p = state.anchor.problem
    fixed, free = state.zm + state.fp, state.u
    cap = p.capacity - sum(p.w[i] for i in fixed)
    q = len(state.um)-state.quotas[0]+state.quotas[1]
    offset, g, h = p.expand(fixed)
    top = _top_rows(p.d[np.ix_(free, free, free)], q-2) if q >= 3 else 0
    bound, _ = v1._baseline(g[list(free)], h[np.ix_(free, free)], top,
                            [p.w[i] for i in free], cap, q)
    return dict(rule='baseline_node', ub=offset+bound)


# ---- Spectral swap bounds -------------------------------------------------------

def _residual_alpha(state, incumbent):
    """H1's signed residual prefixes and a second diagonal on free groups."""
    a, r = state.anchor, state.r
    pure, mixed = comb(r, 3), r*comb(r, 2)
    u = state.u
    if len(u) == a.problem.n:
        residuals = [(alpha, sum(int(row[m-1]) for row, m in
                      zip(rows, (pure, mixed, mixed, pure)) if m)) for alpha, rows in a.tables]
    else:
        # Excluded coordinates are exactly zero. Removing their triples
        # matters when the heaviest items carry very large coefficients.
        residuals = [(alpha, _cubic(state, alpha)) for alpha, _ in a.problem.residuals[1]]

    def evaluate(space, theta, offset, quadratic, scale):
        for alpha, cubic in residuals:
            node = dict(rule='dual_group_spectral', variant='residual_alpha', space=space, theta=theta)
            if any(alpha):
                node['alpha'] = alpha
            values = [v + 2*scale*(-1 if j < len(state.um) else 1)*(a.g[i]+(1-r)*alpha[i])
                      for j, (i, v) in enumerate(zip(u, quadratic))]
            lin = _linear(state, values, node, scale)
            node['ub'] = a.value + cubic + (offset+lin)//(2*scale)
            yield node

    choices = []
    for theta in a.diagonals:
        choices.extend(evaluate('global_zero_sum', theta, 0, [theta[i] for i in u], 1))
    if min(c['ub'] for c in choices) > incumbent:
        h = a.h[np.ix_(u, u)]
        weights = [(m-r)/(m*m) for m in state.sizes for _ in range(m)]
        for theta in _diagonals(h, state.sizes, weights):
            if isinstance(theta, int):
                theta = [theta]*len(u)
            choices.extend(evaluate('dual_group', theta,
                                    *_centered(h, state.sizes, state.quotas, theta)))
    return min(choices, key=lambda node: node['ub'])


def _shifted_matrix(state, full):
    """Fold D[b] into 3H and account for all fixed moves exactly."""
    a = state.anchor
    qm, qp = state.quotas
    drops, adds = state.um[:qm], state.up[:qp]
    fm, fp = (state.fm, state.fp) if full else ((), ())
    if full:
        val, g, h = a.value, a.g, a.h
    else:
        val, g, h = state.expand()
    d = a.problem.d
    matrix = 3*h + d[list(fp+adds)].sum(axis=0) - d[list(fm+drops)].sum(axis=0)
    fixed = [(i, -1) for i in fm] + [(i, 1) for i in fp]
    const = sum(6*s*g[i] + sum(s*t*int(matrix[i, j]) for j, t in fixed)
                for i, s in fixed)
    signs = [-1]*len(state.um) + [1]*len(state.up)
    linear = [s*(6*g[i] + 2*sum(t*int(matrix[i, j]) for j, t in fixed))
              for s, i in zip(signs, state.u)]
    return val, matrix[np.ix_(state.u, state.u)], const, linear


def _caps_bound(state, val, matrix, const, linear, theta, caps, fields):
    """Fold differing reference bits into the linear relaxation.

    Caps have the same squared common denominator as the centered form.
    An omitted reference move contributes cap*(1-y), a new move cap*y.
    """
    node = dict(rule='dual_group_spectral', theta=theta, **fields)
    offset, values, scale = _centered(matrix, state.sizes, state.quotas, theta)
    offset += scale*const
    reference = set(fields['b_drops'] + fields['b_adds'])
    for i, (u, cap, v) in enumerate(zip(state.u, caps, linear)):
        if u in reference:
            offset += cap
            cap = -cap
        values[i] += v*scale + cap
    # Flooring the scaled dual before adding an integer numerator does
    # not change the final floor after division by 6*scale.
    node['ub'] = val + (offset + _linear(state, values, node, scale))//(6*scale)
    return node


def _slice_caps(state, mode, signs, global_caps, local_lam, full):
    qm, qp = state.quotas
    blocks = tuple(m for m in state.sizes if m)
    den = lcm(*blocks)**2
    if mode == 'global':
        r = state.r if full else qm
        return [2*r*den*global_caps[u][int(s < 0)] for u, s in zip(state.u, signs)], None

    if mode == 'active_zero_sum':
        blocks = (len(state.u),)
    caps, lams = [], []
    m = len(state.um)
    for u, sign in zip(state.u, signs):
        lam = local_lam(u, sign, state.u, blocks)
        lams.append(lam)
        if mode == 'active_zero_sum':
            caps.append(2*qm*den*lam)
        else:
            matrix = sign*state.anchor.problem.d[u][np.ix_(state.u, state.u)]
            const, values, _ = _centered(matrix, state.sizes, state.quotas, lam)
            caps.append(const + sum(sorted(values[:m], reverse=True)[:qm])
                        + sum(sorted(values[m:], reverse=True)[:qp]))
    return caps, lams


def _pivot(state, penalties):
    """Prefer large cubic penalties and moves that consume the slack.

    Forcing a dear item in (or a cheap one out) costs the difference to
    the first replacement across its quota boundary. Measure the resulting
    reduction on the strongest few candidates to break close ties.
    """
    peak = max(1, max(map(abs, penalties)))
    candidates = []
    for side, (items, costs, q) in enumerate(zip((state.um, state.up), state.costs, state.quotas)):
        for j, i in enumerate(items):
            loss = costs[q]-costs[j] if j < q else costs[j]-costs[q-1]
            penalty = penalties[j + (len(state.um) if side else 0)]
            rank = abs(penalty)*(state.extra+1) + peak*loss
            candidates.append((rank, side, i))
    best = None
    for rank, side, i in sorted(candidates, reverse=True)[:3]:
        yes, no = _children(state, side, i)
        eliminated = sum(len(state.u) - len(_reduce(child)[0].u) for child in (yes, no))
        score = rank*len(state.u) + peak*(state.extra+1)*eliminated
        best = max(best, (score, side, i)) if best is not None else (score, side, i)
    return best[1:]


def _children(state, side, pivot):
    if side:
        return state.fix(fp=(pivot,)), state.fix(zp=(pivot,))
    return state.fix(fm=(pivot,)), state.fix(zm=(pivot,))


@dataclass
class _Open:
    state: _State
    depth: int
    leaf: dict
    parents: tuple
    pivot: tuple | None
    local_done: bool


def _refresh(node):
    """Propagate the bound of a complete replacement towards its k root."""
    rule = node['rule']
    if rule == 'reduce':
        node['ub'] = node['child']['ub']
    elif rule == 'min_of':
        node['ub'] = min(c['ub'] for c in node['children'])
    else:
        children = (node['yes'], node['no']) if rule == 'branch' else node['r_cells']
        node['ub'] = max((c['ub'] for c in children if c['ub'] is not None), default=None)


def _compact(node):
    """Keep only the winning proof for each domain before serialization."""
    rule = node['rule']
    if rule == 'min_of':
        return _compact(min(node['children'], key=lambda c: c['ub']))
    if rule == 'swap_partition':
        node['r_cells'] = [_compact(c) for c in node['r_cells']]
    elif rule == 'branch':
        node['yes'], node['no'] = _compact(node['yes']), _compact(node['no'])
    elif rule == 'reduce':
        node['child'] = _compact(node['child'])
    return node


class _Search:
    def __init__(self, arm, data, warm_bits, warm_score, stop):
        self.arm, self.data, self.stop = arm, data, stop
        self.local = arm in ('C11', 'C13')
        self.warm = {i for i, bit in enumerate(warm_bits) if bit}
        self.best, self.items = int(warm_score), self.warm
        self.w = list(map(int, data[3]))
        self.b = int(data[4])
        self.k_max = sum(x <= self.b for x in accumulate(sorted(self.w)))
        self.maxima = [int(a.max()) if a.size else 0 for a in data[:3]]
        self.roots = [dict(rule='trivial_k', ub=sum(comb(k, t)*v
                      for t, v in enumerate(self.maxima, 1))) for k in range(self.k_max+1)]
        self.heap, self.serial = [], count()
        self.global_caps = None
        self.cache = {}
        self.stats = dict(cells_total=0, cells_pruned=0, cells_enumerated=0,
                          subsets_enumerated=0, mandatory_subsets=0, route_b_subsets=0,
                          branch_nodes=0,
                          use_local_slice=self.local, variants={}, slice_modes={},
                          local_slice_checks=0, local_slice_hits=0)
        self.times = dict(baseline=0., swaps=0., branch_cells=0., route_b=0.)

    def record(self, name, key='variants'):
        counts = self.stats[key]
        counts[name] = counts.get(name, 0)+1

    def offer(self, value, items):
        if value > self.best:
            self.best, self.items = value, items

    def baseline(self):
        _check(self.stop)
        p = self.problem = v1._Problem(*self.data[:3], self.w, self.b, max(self.maxima), self.stop)
        _check(self.stop)
        prefix = np.sort(p.d, axis=2)[:, :, ::-1].cumsum(axis=2)
        for k in range(self.k_max, 0, -1):
            _check(self.stop)
            top = prefix[:, :, k-3] if k >= 3 else 0
            bound, _ = v1._baseline(p.c, p.p, top, self.w, self.b, k)
            if bound < self.roots[k]['ub']:
                self.roots[k] = dict(rule='baseline_k', ub=bound)

    def anchors(self, k):
        light = _Anchor(self.problem, self.problem.order[:k])
        self.offer(light.value, light.selected)
        current = light
        if len(self.warm) == k:
            if self.warm != light.selected:
                current = _Anchor(self.problem, self.warm)
        else:
            end = min(self.stop, process_time()+.017)
            while process_time() < end:
                move = current.exchange()
                if move is None or move[0] <= current.value:
                    break
                self.offer(*move)
                current = _Anchor(self.problem, move[1])
        return [light] if current is light else [light, current]

    def local_lam(self, u, sign, support, blocks):
        _check(self.stop)
        key = (u, sign, support, blocks)
        if key in self.cache:
            self.stats['local_slice_hits'] += 1
            return self.cache[key]
        if len(self.cache) >= 65536:
            self.cache.clear()
        h = self.problem.d[u][np.ix_(support, support)]
        lam = _uniform(sign*h, blocks)
        self.cache[key] = lam
        self.stats['local_slice_checks'] += 1
        return lam

    def spectral(self, state, depth, *, local=False):
        """Compute fast bounds on creation or just the local slices on demand."""
        a, u = state.anchor, state.u
        best = None
        impact = [0]*len(u)
        forced = bool(state.fm or state.fp)
        if not local and not forced:
            best = _residual_alpha(state, self.best)
            self.record('residual_alpha')
            if best['ub'] <= self.best:
                return best, impact

        qm, qp = state.quotas
        drops, adds = list(state.um[:qm]), list(state.up[:qp])
        signs = ([1 if i in drops else -1 for i in state.um] +
                 [-1 if i in adds else 1 for i in state.up])
        blocks = tuple(m for m in state.sizes if m)
        weights = [q*(m-q)/(m*m) for m, q in zip(state.sizes, state.quotas) for _ in range(m)]

        # Global slices apply to the original balanced move (or to a
        # balanced re-expansion). Never apply them to unbalanced free d.
        options = []
        if not local:
            if forced:
                options.append((True, 'global'))
            if qm == qp:
                options.append((False, 'global'))
        elif self.local:
            if qm == qp and len(u) < a.problem.n:
                options.append((False, 'active_zero_sum'))
            if len(u) <= 55 or depth <= 4:
                options.append((False, 'dual_group'))
        forms = {}
        for full, mode in options:
            _check(self.stop)
            if mode == 'global' and self.global_caps is None:
                caps = []
                for h in self.problem.d:
                    _check(self.stop)
                    caps.append([_uniform(h, (len(h),)), _uniform(-h, (len(h),))])
                self.global_caps = caps
            if full not in forms:
                form = _shifted_matrix(state, full)
                forms[full] = form, list(_diagonals(form[1], blocks, weights))
            form, diagonals = forms[full]
            caps, lams = _slice_caps(state, mode, signs, self.global_caps, self.local_lam, full)
            variant = 'full_a_shifted_slice' if full else 'reexpanded_shifted_slice'
            fields = dict(variant=variant, b_drops=drops, b_adds=adds, slice_mode=mode)
            if lams is not None:
                fields['slice_lams'] = lams
            self.record(variant)
            self.record(mode, 'slice_modes')
            if not local:
                impact = caps
            for theta in diagonals:
                node = _caps_bound(state, *form, theta, caps, fields)
                if best is None or node['ub'] < best['ub']:
                    best, impact = node, caps
                    if best['ub'] <= self.best:
                        return best, impact
        return best, impact

    def enumerate(self, state, route_b=False):
        node = _enumerate(state, self.offer, self.stop)
        self.stats['cells_enumerated'] += 1
        self.stats['subsets_enumerated'] += node['expected_count']
        if route_b:
            self.stats['route_b_subsets'] += node['expected_count']
        elif state.r <= 1 or not state.u:
            self.stats['mandatory_subsets'] += node['expected_count']
        return node

    def bound(self, state, depth):
        # The cheapest completion is feasible by construction. It often
        # improves the incumbent before either child needs a local PSD test.
        qm, qp = state.quotas
        chosen = state.base.difference(state.um[:qm]).union(state.up[:qp])
        self.offer(self.problem.expand(chosen)[0], chosen)
        baseline = _baseline_node(state) if depth else None
        if baseline and baseline['ub'] <= self.best:
            return baseline, None
        _check(self.stop)
        if self.arm == 'C7':
            node, impact = _nonspec(state, *state.expand())
            self.record('quad_residual')
            self.record('pair_triple')
        else:
            node, impact = self.spectral(state, depth)
        if baseline and baseline['ub'] < node['ub']:
            node = baseline
        return node, impact

    def cell(self, state, depth):
        """Return the entire proof and a handle to its replaceable leaf."""
        _check(self.stop)
        self.stats['cells_total'] += 1
        reductions = []
        if state.r >= 2:
            state, reductions = _reduce(state)
        task = None
        if not state.feasible:
            node = dict(rule='infeasible', ub=None)
        else:
            r2_used = self.stats['subsets_enumerated'] - self.stats['mandatory_subsets']
            limit = min(_ENUM_LIMIT, _ENUM_TOTAL - r2_used)
            if (state.r <= 1 or not state.u or
                    (limit > 0 and _count(state, limit, self.stop) <= limit)):
                node = self.enumerate(state)
            else:
                node, impact = self.bound(state, depth)
                if node['ub'] > self.best:
                    pivot = _pivot(state, impact) if self.arm != 'C13' else None
                    task = _Open(state, depth, node, tuple(reversed(reductions)), pivot,
                                 local_done=not self.local)
        if task is None:
            self.stats['cells_pruned'] += 1
        for reduction in reversed(reductions):
            reduction.update(child=node, ub=node['ub'])
            node = reduction
        return node, task

    def partition(self, anchor):
        cells, tasks = [], []
        for r in range(min(len(anchor.inside), len(anchor.outside))+1):
            node, task = self.cell(_State(anchor, r), 0)
            cells.append(node)
            if task:
                tasks.append(task)
        partition = dict(rule='swap_partition', anchor=sorted(anchor.selected), r_cells=cells)
        _refresh(partition)
        return partition, tasks

    def push(self, task, parents, ceiling):
        if task:
            bound = min(task.leaf['ub'], ceiling)
            if bound > self.best:
                task.parents += parents
                heappush(self.heap, (-bound, next(self.serial), task))

    def swaps(self):
        for k in sorted(range(self.k_max+1), key=lambda i: -self.roots[i]['ub']):
            if self.roots[k]['ub'] <= self.best:
                break
            _check(self.stop)
            fallback = self.roots[k]
            winner = None
            for anchor in self.anchors(k):
                if self.roots[k]['ub'] <= self.best:
                    break
                candidate, tasks = self.partition(anchor)
                if winner is None or candidate['ub'] < winner['ub']:
                    winner, open_cells = candidate, tasks
                    # Keep the baseline in force until a complete partition
                    # (possibly after further branching) improves upon it.
                    self.roots[k] = (winner if winner['ub'] <= fallback['ub'] else
                                     dict(rule='min_of', ub=fallback['ub'], children=[fallback, winner]))
            if winner is not None:
                root = self.roots[k]
                parents = (winner,) if root is winner else (winner, root)
                for task in open_cells:
                    self.push(task, parents, root['ub'])

    @staticmethod
    def replace(task, node):
        # There are no cutoff points in this commit. A weaker split may
        # still improve later. Its previous proof applies to this domain
        # only, so retain it as a sibling under min_of.
        old = task.leaf
        if node['ub'] > old['ub']:
            replacement = dict(rule='min_of', ub=old['ub'], children=[old.copy(), node])
            parents = (node, old) + task.parents
        else:
            replacement = node
            parents = (old,) + task.parents
        stale = [key for key in old if key not in replacement]
        old.update(replacement)
        for key in stale:
            del old[key]
        for parent in task.parents:
            _refresh(parent)
        return parents

    def refine(self, task, ceiling):
        """Give a frontier leaf one local pass, then reconsider heap order."""
        if not self.local or task.local_done:
            return False
        node, impact = self.spectral(task.state, task.depth, local=True)
        if node is not None and node['ub'] < task.leaf['ub']:
            self.replace(task, node)
            if node['ub'] <= self.best:
                self.stats['cells_pruned'] += 1
            elif task.pivot is not None:
                task.pivot = _pivot(task.state, impact)
        task.local_done = True
        # Preserve any tighter ancestor bound and the existing parent chain.
        self.push(task, (), ceiling)
        return True

    def branch_cells(self):
        while self.heap and -self.heap[0][0] > self.best:
            neg, _, task = heappop(self.heap)
            if self.refine(task, -neg):
                continue
            side, pivot = task.pivot
            yes, no = _children(task.state, side, pivot)
            y, left = self.cell(yes, task.depth+1)
            n, right = self.cell(no, task.depth+1)
            branch = dict(rule='branch', side='plus' if side else 'minus',
                          pivot=pivot, yes=y, no=n)
            _refresh(branch)
            parents = self.replace(task, branch)
            self.stats['branch_nodes'] += 1
            self.push(left, parents, -neg)
            self.push(right, parents, -neg)

    def route_b(self):
        """Attack the highest surviving bounds, retaining every skipped leaf."""
        while self.heap and -self.heap[0][0] > self.best:
            _check(self.stop)
            remaining = _ROUTE_B_ENUM_TOTAL-self.stats['subsets_enumerated']
            if remaining <= 0:
                break
            priority = self.heap[0][0]
            layer = []
            while self.heap and self.heap[0][0] == priority:
                _, serial, task = heappop(self.heap)
                if self.refine(task, -priority):
                    continue
                size = _count(task.state, remaining, self.stop)
                if size <= remaining:
                    layer.append((size, serial, task))
            for size, _, task in sorted(layer):
                if -priority <= self.best or size > remaining:
                    break
                node = self.enumerate(task.state, route_b=True)
                remaining -= size
                self.replace(task, node)

    def run(self, proof_path, case_key, npz_sha256):
        last = self.route_b if self.arm == 'C13' else self.branch_cells
        for stage in (self.baseline, self.swaps, last):
            if max(root['ub'] for root in self.roots) <= self.best:
                break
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
        bounds = [root['ub'] for root in self.roots]
        upper = max(bounds)
        if upper < score:
            raise ArithmeticError('certificate below incumbent')
        closed = upper == score
        proof_file = None
        if proof_path is not None:
            path = Path(proof_path)
            proof_file = path.name
            proof = dict(schema='ckp_stage2_proof_v1', arm=self.arm, case_key=case_key,
                         npz_sha256=npz_sha256, n=len(bits), k_max=self.k_max,
                         incumbent_bits=bits, incumbent_score=score, certified_upper=upper,
                         k_proofs=[dict(k=k, ub=root['ub'], node=_compact(root))
                                   for k, root in enumerate(self.roots)])
            if self.global_caps is not None:
                proof['global_slice_caps'] = self.global_caps
            raw = json.dumps(proof, separators=(',', ':'), allow_nan=False).encode('utf-8')
            path.write_bytes(gzip.compress(raw, compresslevel=1, mtime=0) if path.suffix == '.gz' else raw)

        active = sorted((k for k, ub in enumerate(bounds) if ub > score),
                        key=bounds.__getitem__, reverse=True)
        self.stats.update(k_max=self.k_max, pruned_k=len(bounds)-len(active),
                          top_surviving_k=active[:5], per_k_bounds=bounds, stage_times=self.times)
        numerical = float(upper) if upper <= 2**53 else None
        return dict(arm=self.arm, certified_upper=upper, numerical_upper=numerical,
                    best_score=score, best_bits=bits, certified_closed=closed,
                    numerical_closed=closed and numerical is not None,
                    status='certified' if closed else 'timelimit',
                    proof_file=proof_file, telemetry=self.stats)


def _solve(arm, C, P, D, W, B, deadline, warm_bits, warm_score, finish_reserve,
           proof_path, case_key, npz_sha256):
    start = process_time()
    data = tuple(a if isinstance(a, np.ndarray) else np.asarray(a, dtype=object)
                 for a in (C, P, D, W)) + (B,)
    search = _Search(arm, data, warm_bits, warm_score, deadline-finish_reserve-.5)
    result = search.run(proof_path, case_key, npz_sha256)
    search.times['total'] = process_time()-start
    return result


def solve_c11(C, P, D, W, B, *, deadline, warm_bits, warm_score, finish_reserve=2.5,
              proof_path=None, stats_path=None, case_key='', npz_sha256='') -> dict:
    """H1 v2 with local cubic recertification and swap-cell branching."""
    return _solve('C11', C, P, D, W, B, deadline, warm_bits, warm_score, finish_reserve,
                  proof_path, case_key, npz_sha256)


def solve_c12(C, P, D, W, B, *, deadline, warm_bits, warm_score, finish_reserve=2.5,
              proof_path=None, stats_path=None, case_key='', npz_sha256='') -> dict:
    """H1 v2 with global cubic slices only."""
    return _solve('C12', C, P, D, W, B, deadline, warm_bits, warm_score, finish_reserve,
                  proof_path, case_key, npz_sha256)


def solve_c13(C, P, D, W, B, *, deadline, warm_bits, warm_score, finish_reserve=2.5,
              proof_path=None, stats_path=None, case_key='', npz_sha256='') -> dict:
    """Route B, replacing open root cells by bounded exact enumeration."""
    return _solve('C13', C, P, D, W, B, deadline, warm_bits, warm_score, finish_reserve,
                  proof_path, case_key, npz_sha256)


def solve_c7(C, P, D, W, B, *, deadline, warm_bits, warm_score, finish_reserve=2.5,
             proof_path=None, stats_path=None, case_key='', npz_sha256='') -> dict:
    """Non-spectral signed-row control with the same swap search."""
    return _solve('C7', C, P, D, W, B, deadline, warm_bits, warm_score, finish_reserve,
                  proof_path, case_key, npz_sha256)
