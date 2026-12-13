"""Adaptive, anytime swap-distance proofs for nonnegative cubic knapsack.

The heap only refers to already proved domains. A frontier task retains the
bounds actually tried on that domain, independently of tighter ceilings
inherited from its ancestors. All routing uses those observations and the
remaining swap coordinates.
"""
from bisect import bisect_left, bisect_right
from collections import Counter, deque
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import gzip
from hashlib import sha256
from heapq import heappop
from io import BytesIO
from itertools import accumulate, combinations
import json
from math import comb, lcm
from pathlib import Path
from time import process_time

import numpy as np

if __package__ and '.' in __package__:
    from ..ckp_stage2 import h1_v2 as h1
else:
    from ckp_stage2 import h1_v2 as h1


_ENUM_LIMIT = 1_000
_ENUM_TOTAL = 20_000
_ROUTE_B_ENUM_TOTAL = 1_500_000
_Cutoff = h1._Cutoff
_check = h1._check


def _update(expansion, d, drops, adds):
    """Taylor update from a shared, immutable parent expansion."""
    if not drops and not adds:
        return expansion
    value, g, h = expansion
    g, h = g.copy(), h.copy()
    for i in drops:
        value -= int(g[i])
        g -= h[i]
        h -= d[i]
    for i in adds:
        value += int(g[i])
        g += h[i]
        h += d[i]
    return value, g, h


def _expansions(state, parent=None):
    """The suffixes include both the branch decision and all reductions."""
    a = state.anchor
    p = a.problem
    if parent is None:
        base = a.value, np.asarray(a.g, dtype=a.h.dtype), a.h
        fixed = 0, p.c, p.p
        fm, zm, fp = state.fm, state.zm, state.fp
    else:
        base, fixed = parent.base_expansion, parent.fixed_expansion
        fm = state.fm[len(parent.state.fm):]
        zm = state.zm[len(parent.state.zm):]
        fp = state.fp[len(parent.state.fp):]
    # A forbidden removal is fixed in the final set. A forbidden addition
    # changes neither center. A forced addition belongs to both centers.
    return _update(base, p.d, fm, fp), _update(fixed, p.d, (), zm + fp)


class _ExpandedState:
    """Supply the cached center to the frozen shifted spectral routines."""
    __slots__ = (
        'state', 'base_expansion', 'anchor', 'r', 'fm', 'zm', 'fp', 'zp',
        'um', 'up', 'u', 'sizes', 'quotas', 'costs', 'slack', 'extra',
    )

    def __init__(self, state, base):
        self.state = state
        self.base_expansion = base
        self.anchor = state.anchor
        self.r = state.r
        self.fm = state.fm
        self.zm = state.zm
        self.fp = state.fp
        self.zp = state.zp
        self.um = state.um
        self.up = state.up
        self.u = state.u
        self.sizes = state.sizes
        self.quotas = state.quotas
        self.costs = state.costs
        self.slack = state.slack
        self.extra = state.extra

    @property
    def feasible(self):
        return self.state.feasible

    @property
    def base(self):
        return self.state.base

    def fix(self, fm=(), zm=(), fp=(), zp=()):
        return self.state.fix(fm, zm, fp, zp)

    def expand(self):
        value, g, h = self.base_expansion
        return value, g.tolist(), h.astype(g.dtype, copy=False)


def _slice(state, tensor=None):
    if tensor is None:
        tensor = state.anchor.problem.d
    u = np.asarray(state.u, dtype=np.intp)
    return tensor.take(u, axis=0).take(u, axis=1).take(u, axis=2)


@lru_cache(128)
def _pairs(n):
    return np.triu_indices(n, 1)


@lru_cache(32)
def _move_indices(qm, qp):
    signs = np.array([-1]*qm + [1]*qp, dtype=np.int64)
    i, j = _pairs(qm + qp)
    a, b, c = h1._triple_indices(qm + qp)
    return i, j, signs[i]*signs[j], a, b, c, signs[a]*signs[b]*signs[c]


def _baseline_node_fast(state, d_u, fixed_expansion):
    p = state.anchor.problem
    cap = p.capacity - sum(p.w[i] for i in state.zm + state.fp)
    q = len(state.um) - state.quotas[0] + state.quotas[1]
    offset, g, h = fixed_expansion
    u = np.asarray(state.u, dtype=np.intp)
    top = 0
    if q >= 3:
        i, j = _pairs(len(u))
        rows = d_u[i, j]
        rows.partition(2-q)
        top = np.zeros((len(u), len(u)), dtype=g.dtype)
        top[i, j] = top[j, i] = rows[:, 2-q:].sum(axis=1)
    bound, _ = h1.v1._baseline(g[u], h[u[:, None], u].astype(g.dtype, copy=False), top,
                               [p.w[i] for i in state.u], cap, q)
    return dict(rule='baseline_node', ub=offset + bound)


def _signed_rows_fast(state, h, d_u, terms):
    """Price each unordered pair once, with no signed tensor temporary."""
    m, p = state.sizes
    groups = (slice(0, m), slice(m, m+p))
    u = np.asarray(state.u, dtype=np.intp)
    quad = h[u[:, None], u].astype(state.anchor.problem.c.dtype, copy=False)
    quad[:m, m:] *= -1
    quad[m:, :m] *= -1
    pair = 3 * quad
    for i, j in ((0, 0), (0, 1), (1, 1)):
        if state.quotas[i] < 1 + (i == j) or not state.quotas[j]:
            continue
        if i == j:
            x, y = _pairs(state.sizes[i])
            if i:
                x, y = x + m, y + m
        else:
            x, y = groups
        block = pair[x, y]
        for k, c in enumerate(groups):
            q = state.quotas[k]
            need = q - (i == k) - (j == k)
            if need <= 0:
                continue
            key = (i, j, k, q)
            if key in terms:
                block += terms[key]
                continue
            rows = d_u[x, y, c]
            # D is nonnegative with zero repeated indices. Positive blocks
            # can ignore zero endpoints. For a negative block take the q
            # smallest unsigned entries, including one zero per endpoint.
            if (i + j + k) % 2:
                term = h1._top_rows(rows, need)
            else:
                term = -np.partition(rows, q-1)[..., :q].sum(axis=-1)
            terms[key] = term
            block += term
        pair[x, y] = block
        pair[y, x] = block.T

    def scores(matrix):
        np.fill_diagonal(matrix, int(matrix.min()) - 1)
        sums = np.zeros(m+p, dtype=matrix.dtype)
        for i, a in enumerate(groups):
            if state.quotas[i]:
                for j, b in enumerate(groups):
                    sums[a] += h1._top_rows(matrix[a, b], state.quotas[j] - (i == j))
        return sums.tolist()

    return scores(quad), scores(pair)


def _linear(state, scores, node, scale=1):
    """Collapse tied costs to prefix sums when each side has at most two prices."""
    if state.extra > 48:
        return h1._linear(state, scores, node, scale)
    options = []
    start = 0
    for costs, q in zip(state.costs, state.quotas):
        end = start + len(costs)
        if not q or costs[0] == costs[-1]:
            options.append([(0, sum(sorted(scores[start:end], reverse=True)[:q]))])
        else:
            split = bisect_right(costs, costs[0])
            if costs[split] != costs[-1]:
                return h1._linear(state, scores, node, scale)
            low = sorted(scores[start:start+split], reverse=True)
            high = sorted(scores[start+split:end], reverse=True)
            a = list(accumulate(low, initial=0))
            b = list(accumulate(high, initial=0))
            # The cheapest completion already needs 'first' expensive items.
            first = max(0, q - split)
            diff = costs[-1] - costs[0]
            last = min(q, len(high), first + state.extra // diff)
            options.append([((j-first)*diff, a[q-j] + b[j]) for j in range(first, last+1)])
        start = end
    return max(x + y for a, x in options[0] for b, y in options[1] if a+b <= state.extra)


def _pair_triple_fast(state, val, g, h, d_u, *, check_quad=False, quad_wins=None, terms=None):
    quad, pair = _signed_rows_fast(state, h, d_u, {} if terms is None else terms)
    signed = [-int(g[i]) for i in state.um] + [int(g[i]) for i in state.up]

    def bound(mode, coefficients, scale):
        node = dict(rule='nonspec_topsum', mode=mode)
        scores = [scale*x + y for x, y in zip(signed, coefficients)]
        node['ub'] = val + _linear(state, scores, node) // scale
        return node

    node = bound('pair_triple', pair, 6)
    if check_quad:
        residual = bound('quad_residual', quad, 2)
        residual['ub'] += h1._cubic(state)
        if quad_wins is not None:
            quad_wins.append(residual['ub'] < node['ub'])
        if residual['ub'] <= node['ub']:
            node = residual
    impact = [abs(y - 3*x) for x, y in zip(quad, pair)]
    return node, impact


def _pivot(state, impact):
    """Match h1._pivot without building six speculative child states."""
    peak = max(1, max(map(abs, impact)))
    ranked = []
    for side, (items, costs, q) in enumerate(zip((state.um, state.up), state.costs, state.quotas)):
        offset = len(state.um) if side else 0
        for j, i in enumerate(items):
            loss = costs[q] - costs[j] if j < q else costs[j] - costs[q-1]
            rank = abs(impact[offset+j]) * (state.extra+1) + peak*loss
            ranked.append((rank, side, i, j, loss))

    def fixed(costs, q, extra):
        # Reduction removes a cheap prefix and an expensive suffix. Unless
        # all items are fixed, both prices at the quota boundary survive,
        # so a second pass cannot remove any more items.
        if not q or q == len(costs):
            return len(costs)
        forced = bisect_left(costs, costs[q] - extra, 0, q)
        excluded = len(costs) - bisect_right(costs, costs[q-1] + extra, q)
        return forced + excluded

    candidates = []
    for rank, side, pivot, j, loss in sorted(ranked, reverse=True)[:3]:
        costs, q = state.costs[side], state.quotas[side]
        row = costs[:j] + costs[j+1:]
        eliminated = 2  # the pivot itself in each child
        for yes in (True, False):
            extra = state.extra - (loss if yes != (j < q) else 0)
            if extra >= 0:
                eliminated += fixed(row, q-yes, extra)
                eliminated += fixed(state.costs[1-side], state.quotas[1-side], extra)
        score = rank * len(state.u) + peak * (state.extra+1) * eliminated
        candidates.append((score, side, pivot))
    return max(candidates)[1:]


def _cond_slice_caps(state, signs, local_lam):
    """Price each signed cubic slice only where its reference bit flips.

    The deleted row and column of D_u vanish identically. A group made
    constant by conditioning still contributes to the center, but has no
    zero-sum remainder and needs no spectral certificate.
    """
    qm, qp = state.quotas
    reference = set(state.um[:qm] + state.up[:qp])
    d = state.anchor.problem.d
    caps, lams = [], []
    # Symmetry gives the two group row sums for every slice at once.
    # Deleting its own index changes neither sum since D[u,u,:] is zero.
    ids = np.asarray(state.u, dtype=np.intp)
    def group_sums(group):
        total = np.zeros(d.shape[1:], dtype=d.dtype)
        for i in group:
            total += d[i]
        return total[ids[:, None], ids]

    left, right = group_sums(state.um), group_sums(state.up)
    for idx, u in enumerate(state.u):
        minus, plus = state.um, state.up
        drop, add = qm, qp
        if idx < len(minus):
            minus = minus[:idx] + minus[idx+1:]
            drop -= int(u not in reference)
        else:
            j = idx - len(minus)
            plus = plus[:j] + plus[j+1:]
            add -= int(u not in reference)
        if not (0 <= drop <= len(minus) and 0 <= add <= len(plus)):
            caps.append(Fraction(0))
            lams.append(0)
            continue

        active = [group for group, q in ((minus, drop), (plus, add))
                  if 0 < q < len(group)]
        sign = signs[idx]
        lam = 0
        if active:
            support = tuple(i for group in active for i in group)
            lam = local_lam(u, sign, support, tuple(map(len, active)))
        # In h1._centered a uniform lambda contributes the fixed variance
        # q*(1-q/size) per group. Only the signed M*c terms need sorting.
        m, p = len(minus), len(plus)
        scale = lcm(m or 1, p or 1)
        cm, cp = -drop*scale//(m or 1), add*scale//(p or 1)
        # Each row sum times its center numerator has at most n^3 times
        # the largest coefficient. All subsequent sums use Python ints.
        mc = (sign*cm*left[idx] + sign*cp*right[idx]).tolist()
        del mc[idx]
        a, b = mc[:m], mc[m:]
        top = sum(sorted(b, reverse=True)[:add]) - sum(sorted(a)[:drop])
        variance = drop*(scale+cm) + add*(scale-cp)
        cap = scale*(2*top + lam*variance) - cm*sum(a) - cp*sum(b)
        caps.append(Fraction(cap, scale**2))
        lams.append(lam)
    return caps, lams


def _conditional(state, local_lam):
    """Return the best conditional shifted bound and integer pivot penalties."""
    qm, qp = state.quotas
    drops, adds = state.um[:qm], state.up[:qp]
    reference = set(drops + adds)
    signs = ([1 if i in reference else -1 for i in state.um] +
             [-1 if i in reference else 1 for i in state.up])
    caps, lams = _cond_slice_caps(state, signs, local_lam)
    fields = dict(rule='dual_group_spectral', variant='reexpanded_shifted_slice',
                  b_drops=list(drops), b_adds=list(adds),
                  slice_mode='cond_dual_group', slice_lams=lams)
    # Conditioning can change the group denominators.
    scale = lcm(lcm(*(m or 1 for m in state.sizes))**2, *(c.denominator for c in caps))
    penalties = [c.numerator * (scale // c.denominator) for c in caps]
    return _shifted_bound(state, False, fields, penalties, scale), penalties


def _shifted_bound(state, full, fields, penalties, scale, incumbent=None):
    """Fold the reference penalties once for every certified diagonal."""
    value, matrix, const, linear = h1._shifted_matrix(state, full)
    blocks = tuple(m for m in state.sizes if m)
    weights = [q*(m-q)/(m*m) for m, q in zip(state.sizes, state.quotas) for _ in range(m)]
    reference = set(fields['b_drops'] + fields['b_adds'])
    const *= scale
    for j, (u, cap) in enumerate(zip(state.u, penalties)):
        if u in reference:
            const += cap
            cap = -cap
        linear[j] = linear[j] * scale + cap
    best = None
    for theta in h1._diagonals(matrix, blocks, weights):
        offset, scores, den = h1._centered(matrix, state.sizes, state.quotas, theta)
        factor = scale // den
        offset = offset * factor + const
        scores = [x*factor + y for x, y in zip(scores, linear)]
        node = dict(fields, theta=theta)
        # Replay prices the linear scores before the final division by six.
        # _linear removes exactly 'scale' from the emitted dual multiplier.
        opt = _linear(state, scores, node, scale)
        node['ub'] = value + (offset + opt) // (6 * scale)
        if best is None or node['ub'] < best['ub']:
            best = node
            if incumbent is not None and best['ub'] <= incumbent:
                break
    return best


@dataclass
class _Task:
    state: h1._State
    depth: int
    leaf: dict
    parents: tuple
    pivot: tuple
    prefer_spectral: bool
    u_comb: int | None
    u_spec: int | None
    parent_ub: int | None
    comb_done: bool = False
    cond_done: bool = False
    enum_skipped: bool = False
    base_expansion: tuple | None = None
    fixed_expansion: tuple | None = None

    def needs_conditional(self, best, stats):
        if self.cond_done:
            return False
        if self.prefer_spectral:
            return True
        calls = stats['calls_by_cert']['cond_slice']
        if calls >= 2 and not stats['same_node_summary']['cond_wins']:
            return False
        cond_cpu = stats['cpu_by_cert']['cond_slice']
        total = stats['cpu_by_cert']['comb'] + cond_cpu
        if not self.depth:
            return len(self.state.u) <= 55 and (calls < 2 or cond_cpu <= .20 * total)
        stalled = self.leaf['ub'] >= self.parent_ub - max(1, (self.parent_ub - best) // 20)
        return (stalled and len(self.state.u) <= 45 and self.depth % 4 == 0
                and cond_cpu <= .15 * total)


def _proof_nodes(node):
    """Walk only the surviving proof after removing min_of alternatives."""
    yield node
    if node['rule'] == 'swap_partition':
        for child in node['r_cells']:
            yield from _proof_nodes(child)
    elif node['rule'] == 'branch':
        yield from _proof_nodes(node['yes'])
        yield from _proof_nodes(node['no'])
    elif node['rule'] == 'reduce':
        yield from _proof_nodes(node['child'])


class _Search(h1._Search):
    """Reuse the frozen anchors, global bounds, partition and proof commits."""

    def __init__(self, data, warm_bits, warm_score, stop):
        super().__init__('S', data, warm_bits, warm_score, stop)
        families = ('comb', 'spec_global', 'cond_slice', 'baseline', 'enum')
        self.stats.update(
            use_local_slice=True,
            calls_by_cert=dict.fromkeys(families, 0),
            cpu_by_cert=dict.fromkeys(families, 0.),
            pruned_by_cert=dict.fromkeys(families + ('infeasible',), 0),
            same_node_summary=dict(count=0, comb_wins=0, spec_wins=0,
                                   cond_wins=0, ties=0, samples=[]))
        self.times = dict(baseline=0., swaps=0., branch_and_certify=0., route_b=0.)
        self.quad_wins = deque(maxlen=32)
        self.baseline_wins = deque(maxlen=8)
        self.baseline_probes = 0
        self.support = None
        self.terms = {}
        # A Hessian entry contains one pair and at most n cubic terms.
        # Keep compact frontier copies, widening before pricing rows.
        width = self.maxima[1] + len(self.w) * self.maxima[2]
        self.h_dtype = next((t for t in (np.int16, np.int32)
                             if width <= np.iinfo(t).max), None)

    def _cache(self, expansion):
        value, g, h = expansion
        if self.h_dtype is None or h.dtype == object or h.dtype == self.h_dtype:
            return expansion
        return value, g, h.astype(self.h_dtype)

    def _call(self, family, fn, *args, **kwargs):
        _check(self.stop)
        self.stats['calls_by_cert'][family] += 1
        start = process_time()
        try:
            return fn(*args, **kwargs)
        finally:
            self.stats['cpu_by_cert'][family] += process_time() - start

    def _pruned(self, family):
        self.stats['cells_pruned'] += 1
        self.stats['pruned_by_cert'][family] += 1

    def _compare(self, state, comb, spec, cond=None):
        """Compare observed bounds only. None means a family was not run."""
        summary = self.stats['same_node_summary']
        observed = dict(comb=comb, spec=spec, cond=cond)
        low = min(v for v in observed.values() if v is not None)
        wins = [name for name, value in observed.items() if value == low]
        summary['count'] += 1
        summary[wins[0] + '_wins' if len(wins) == 1 else 'ties'] += 1
        # Reserve half the sample for later frontier comparisons.
        samples = summary['samples']
        if len(samples) < (16 if cond is None else 32):
            qm, qp = state.quotas
            samples.append(dict(U_comb=comb, U_spec=spec, U_cond=cond,
                                u_len=len(state.u), qm=qm, qp=qp, extra=state.extra))

    def baseline(self):
        _check(self.stop)
        p = self.problem = h1.v1._Problem(*self.data[:3], self.w, self.b,
                                         max(self.maxima), self.stop)
        # Only the gather/partition input can be narrow. NumPy promotes
        # signed int32 sums to int64, and wide objects stay Python integers.
        self.tensor = p.d
        if p.d.dtype == np.int64 and self.maxima[2] <= np.iinfo(np.int32).max:
            self.tensor = p.d.astype(np.int32)
        _check(self.stop)
        prefix = np.sort(p.d, axis=2)[:, :, ::-1].cumsum(axis=2)
        for k in range(self.k_max, 0, -1):
            top = prefix[:, :, k-3] if k >= 3 else 0
            ub, _ = self._call('baseline', h1.v1._baseline, p.c, p.p, top, self.w, self.b, k)
            if ub < self.roots[k]['ub']:
                if ub <= self.best < self.roots[k]['ub']:
                    self.stats['pruned_by_cert']['baseline'] += 1
                self.roots[k] = dict(rule='baseline_k', ub=ub)

    def _gather(self, state):
        # Siblings usually have identical free groups. Keep just the most
        # recent tensor and its quota-dependent third-item sums. The two
        # Taylor centers and all Hessian-dependent terms remain per node.
        support = state.um, state.up
        if support != self.support:
            self.d_u = _slice(state, self.tensor)
            self.support = support
            self.terms.clear()
        return self.d_u

    def _comb_bound(self, state, depth, base, d_u):
        probe = (depth <= 2 or any(self.quad_wins)
                 or (self.stats['calls_by_cert']['comb'] + 1) % 16 == 0)
        result = self._call('comb', _pair_triple_fast, state, *base, d_u,
                            check_quad=probe, quad_wins=self.quad_wins,
                            terms=self.terms if self.support == (state.um, state.up) else None)
        if probe:
            self.record('quad_residual')
        self.record('pair_triple')
        return result

    def _global(self, state, depth):
        # Preserve the frozen residual-alpha pass and initial global PSD
        # checks. Forced children need only the shifted forms, which can
        # use the same grouped pricing shortcut as conditional refinement.
        if self.global_caps is None or not (state.fm or state.fp):
            return self.spectral(state, depth)
        qm, qp = state.quotas
        drops, adds = state.um[:qm], state.up[:qp]
        reference = set(drops + adds)
        signs = ([1 if i in reference else -1 for i in state.um] +
                 [-1 if i in reference else 1 for i in state.up])
        scale = lcm(*(m or 1 for m in state.sizes))**2
        best = None
        # The re-expanded global certificate requires balanced free quotas.
        for full in ((True, False) if qm == qp else (True,)):
            _check(self.stop)
            caps, _ = h1._slice_caps(state, 'global', signs, self.global_caps, self.local_lam, full)
            variant = 'full_a_shifted_slice' if full else 'reexpanded_shifted_slice'
            fields = dict(rule='dual_group_spectral', variant=variant, slice_mode='global',
                          b_drops=list(drops), b_adds=list(adds))
            self.record(variant)
            self.record('global', 'slice_modes')
            node = _shifted_bound(state, full, fields, caps, scale, self.best)
            if best is None or node['ub'] < best['ub']:
                best = node
                if best['ub'] <= self.best:
                    break
        return best, caps

    def _greedy(self, state, g):
        """Try the best linear moves, repairing one side if overweight."""
        qm, qp = state.quotas
        w = self.w
        drops = sorted(state.um, key=g.__getitem__)[:qm]
        adds = sorted(state.up, key=g.__getitem__, reverse=True)[:qp]
        excess = sum(w[j] for j in adds) - sum(w[i] for i in drops) - state.slack
        if excess > 0:
            # The cheapest unused move offers the largest possible saving.
            # Among moves it can replace, sacrifice the least marginal gain.
            repairs = []
            for moves, free, sign in ((drops, state.um, -1), (adds, state.up, 1)):
                if not moves or len(moves) == len(free):
                    continue
                used = set(moves)
                new = next(i for i in free if i not in used)
                for old in reversed(moves):
                    if sign * (w[old] - w[new]) >= excess:
                        repairs.append((sign * (g[old] - g[new]), old, new, moves))
                        break
            if not repairs:
                return None
            _, old, new, moves = min(repairs)
            moves[moves.index(old)] = new
        return drops, adds

    def _complete(self, state, base, fixed, depth):
        """Use whichever cached center needs fewer Taylor terms."""
        qm, qp = state.quotas
        d = self.problem.d
        kept = len(state.um) - qm
        if kept < qm:
            val, g, h = fixed
            negative, positive = 0, kept + qp
        else:
            val, g, h = base
            negative, positive = qm, qp
        indices = _move_indices(negative, positive)

        def offer(drops, adds):
            first = set(state.um).difference(drops) if kept < qm else drops
            ids = np.asarray([*first, *adds], dtype=np.intp)
            i, j, pair_signs, a, b, c, triple_signs = indices
            score = (val - int(g[ids[:negative]].sum()) + int(g[ids[negative:]].sum())
                     + int(h[ids[i], ids[j]] @ pair_signs)
                     + int(d[ids[a], ids[b], ids[c]] @ triple_signs))
            if score > self.best:
                self.offer(score, state.base.difference(drops).union(adds))

        offer(state.um[:qm], state.up[:qp])
        if depth:
            greedy = self._greedy(state, base[1].tolist())
            if greedy is not None:
                offer(*greedy)

    def _bound(self, state, depth, parent):
        base, fixed = _expansions(state, parent)
        self._complete(state, base, fixed, depth)
        spectral = not depth or parent.prefer_spectral
        spec = comb = baseline = None
        d_u = self._gather(state) if depth else None
        if spectral:
            if depth:
                baseline = self._call('baseline', _baseline_node_fast, state, d_u, fixed)
                if baseline['ub'] <= self.best:
                    self._pruned('baseline')
                    return baseline, None
            spec, impact = self._call('spec_global', self._global,
                                      _ExpandedState(state, base), depth)
            if spec['ub'] <= self.best:
                self._pruned('spec_global')
                return spec, None

        # Sweep all radii before pricing the most urgent roots. A spectral
        # subtree periodically compares both families on the very same cell.
        if depth and (not spectral or depth % 4 == 0):
            comb, comb_impact = self._comb_bound(state, depth, base, d_u)
            if spectral:
                self._compare(state, comb['ub'], spec['ub'])
                spectral = spec['ub'] < comb['ub']
            if comb['ub'] <= self.best:
                self._pruned('comb')
                return comb, None
            if not spectral:
                impact = comb_impact
            if baseline is None:
                self.baseline_probes += 1
                if (depth <= 3 or state.extra <= 48 or len(state.u) <= 36
                        or any(self.baseline_wins) or self.baseline_probes % 8 == 0):
                    baseline = self._call('baseline', _baseline_node_fast, state, d_u, fixed)
                    self.baseline_wins.append(baseline['ub'] < comb['ub'])
                    if baseline['ub'] <= self.best:
                        self._pruned('baseline')
                        return baseline, None

        node = spec if spectral else comb
        if baseline and baseline['ub'] < node['ub']:
            node = baseline
        task = _Task(state, depth, node, (), _pivot(state, impact), spectral,
                     comb and comb['ub'], spec and spec['ub'], parent and parent.leaf['ub'],
                     comb_done=depth > 0, base_expansion=self._cache(base),
                     fixed_expansion=self._cache(fixed))
        return node, task

    def cell(self, state, depth, parent=None):
        """Build a complete cell off-tree, returning a handle to its leaf."""
        _check(self.stop)
        self.stats['cells_total'] += 1
        reductions = []
        if state.r >= 2:
            state, reductions = h1._reduce(state)
        task = None
        if not state.feasible:
            node = dict(rule='infeasible', ub=None)
            self._pruned('infeasible')
        else:
            used = (self.stats['subsets_enumerated'] - self.stats['mandatory_subsets']
                    - self.stats['route_b_subsets'])
            limit = min(_ENUM_LIMIT, _ENUM_TOTAL - used)
            remaining = _ROUTE_B_ENUM_TOTAL - self.stats['route_b_subsets']
            sub_limit = 0
            if (depth and _ENUM_LIMIT and state.r >= 2 and 0 < len(state.u) <= 36
                    and state.extra <= 48 and remaining > 0):
                sub_limit = min(4_000, remaining)
                size = h1._count(state, sub_limit, self.stop)
            if sub_limit and size <= sub_limit:
                node = self._call('enum', self._route_b_enum, state, size)
                self._pruned('enum')
            elif (state.r <= 1 or not state.u or
                    (limit > sub_limit and h1._count(state, limit, self.stop) <= limit)):
                node = self._call('enum', self.enumerate, state)
                self._pruned('enum')
            else:
                node, task = self._bound(state, depth, parent)
        if task is not None:
            task.parents = tuple(reversed(reductions))
        for reduction in reversed(reductions):
            reduction.update(child=node, ub=node['ub'])
            node = reduction
        return node, task

    def partition(self, anchor):
        """Stop a competing anchor as soon as it cannot improve the first."""
        previous = self.roots[len(anchor.inside)]
        if previous['rule'] == 'min_of':
            # swaps() retains the baseline alongside the winning partition.
            previous = previous['children'][1]
        if previous['rule'] != 'swap_partition':
            return super().partition(anchor)

        # The partition bound is a maximum. After mandatory enumeration,
        # try the previous bottlenecks first, preserving radius order on disk.
        old = previous['r_cells']
        cells, tasks = [None] * len(old), [None] * len(old)
        radii = sorted(range(2, len(old)), key=lambda r: old[r]['ub'] or 0, reverse=True)
        for r in [*range(min(2, len(old))), *radii]:
            node, task = self.cell(h1._State(anchor, r), 0)
            if node['ub'] is not None and node['ub'] >= previous['ub']:
                # swaps() only replaces a complete partition on strict improvement.
                return previous, []
            cells[r], tasks[r] = node, task
        candidate = dict(rule='swap_partition', anchor=sorted(anchor.selected), r_cells=cells)
        h1._refresh(candidate)
        return candidate, [task for task in tasks if task is not None]

    def _join_groups(self, base, groups, extra, size):
        """Batch a large two-group cell without repeating each side's work.

        A mixed triple has two endpoints in exactly one group. Fold that
        pair into a row indexed by its third item in the opposite group.
        """
        p = self.problem
        value, g, h = p.expand(base)
        sides = []
        for side, (sign, items, costs, q, _) in enumerate(groups):
            other = groups[1-side][0]
            choices = []
            for ids, left in h1.v1._subsets(items, costs, q, extra):
                if len(choices) % 1024 == 0:
                    _check(self.stop)
                    # Limit storage for asymmetric cells. DFS needs no table.
                    if len(choices) * p.n >= 4_000_000:
                        return None
                choices.append((left, ids))
            choices.sort(key=lambda row: row[0])
            remaining, ids = zip(*choices)
            batch = np.asarray(ids, dtype=np.intp)
            scores = sign * g[batch].sum(axis=1)
            mixed = np.zeros((len(batch), p.n), dtype=h.dtype)
            if not side:
                for i in batch.T:
                    _check(self.stop)
                    mixed += sign * h[i]
            for i, j in combinations(batch.T, 2):
                _check(self.stop)
                scores += h[i, j]
                mixed += p.d[i, j]
            mixed *= other
            for step, (i, j, k) in enumerate(combinations(batch.T, 3)):
                if step % 32 == 0:
                    _check(self.stop)
                scores += sign * p.d[i, j, k]
            sides.append((np.asarray(remaining), batch, scores, mixed))

        # Each side was charged relative to its cheapest completion. Only
        # combine rows whose two excess costs fit the single shared budget.
        (rx, x, sx, mx), (ry, y, sy, my) = sides
        counts = len(y) - np.searchsorted(ry, extra - rx)
        ends = counts.cumsum()
        if ends[-1] != size:
            raise ArithmeticError('inconsistent swap enumeration count')
        best = None
        for start in range(0, size, 16_384):
            _check(self.stop)
            idx = np.arange(start, min(start + 16_384, size))
            a = np.searchsorted(ends, idx, side='right')
            b = len(y) - ends[a] + idx
            scores = sx[a] + sy[b]
            for i in x.T:
                scores += my[b, i[a]]
            for j in y.T:
                scores += mx[a, j[b]]
            pos = int(scores.argmax())
            score = value + int(scores[pos])
            if best is None or score > best:
                best = score
                moves = x[a[pos]].tolist() + y[b[pos]].tolist()
                self.offer(best, base.symmetric_difference(moves))
        return best

    def _route_b_enum(self, state, size):
        """Score feasible batches in signed coordinates, including complements."""
        base, groups = h1._coordinates(state)
        if (len(groups) == 2 and size > 4_000 and state.extra <= 48
                and self.problem.d.dtype != object):
            best = self._join_groups(base, groups, state.extra, size)
            if best is None:
                return self.enumerate(state, True)
        elif len(groups) == 1 and size == comb(len(groups[0][1]), groups[0][3]):
            choices = combinations(groups[0][1], groups[0][3])
            best = self._score_batches(base, groups, choices, size)
        elif size <= 4_000:
            def feasible(side, extra):
                _, items, costs, q, _ = groups[side]
                for chosen, left in h1.v1._subsets(items, costs, q, extra):
                    if side + 1 == len(groups):
                        yield chosen
                    else:
                        for rest in feasible(side+1, left):
                            yield chosen + rest
            best = self._score_batches(base, groups, feasible(0, state.extra), size)
        else:
            return self.enumerate(state, True)
        self.stats['cells_enumerated'] += 1
        self.stats['subsets_enumerated'] += size
        self.stats['route_b_subsets'] += size
        return dict(rule='enumerate', ub=best, expected_count=size)

    def _score_batches(self, base, groups, choices, size):
        # _Problem's range check covers the full signed Taylor sum.
        signs = [sign for sign, _, _, q, _ in groups for _ in range(q)]
        q = len(signs)
        value, g, h = self.problem.expand(base)
        best = None
        batch_size = 16_384
        for start in range(0, size, batch_size):
            _check(self.stop)
            count = min(batch_size, size - start)
            batch = np.fromiter(choices, dtype=(np.intp, q), count=count)
            scores = g[batch] @ signs
            moves = list(zip(batch.T, signs))
            for step, ((i, s), (j, t)) in enumerate(combinations(moves, 2)):
                if step % 32 == 0:
                    _check(self.stop)
                scores += (s*t) * h[i, j]
            for step, ((i, s), (j, t), (k, u)) in enumerate(combinations(moves, 3)):
                if step % 32 == 0:
                    _check(self.stop)
                scores += (s*t*u) * self.problem.d[i, j, k]
            pos = int(scores.argmax())
            score = value + int(scores[pos])
            if best is None or score > best:
                best = score
                self.offer(best, base.symmetric_difference(batch[pos].tolist()))
        return best

    def route_b(self, task):
        """Try one whole frontier cell. Every refusal falls through to search."""
        remaining = _ROUTE_B_ENUM_TOTAL - self.stats['route_b_subsets']
        # A zero small-cell limit disables all optional enumeration in
        # branching tests. Otherwise the two budgets are independent.
        if task.depth or task.enum_skipped or not _ENUM_LIMIT or remaining <= 0:
            return False
        start = process_time()
        try:
            open_k_count = sum(root['ub'] > self.best for root in self.roots)
            limit = remaining if open_k_count == 1 else min(remaining, 300_000)
            size = h1._count(task.state, limit, self.stop)
            if size > limit or (open_k_count > 1 and size > 50_000):
                task.enum_skipped = True
                return False
            node = self._call('enum', self._route_b_enum, task.state, size)
            self.replace(task, node)
            self._pruned('enum')
            return True
        finally:
            self.times['route_b'] += process_time() - start

    def refine(self, task, ceiling):
        if not task.needs_conditional(self.best, self.stats):
            return False
        center = _ExpandedState(task.state, task.base_expansion)
        node, impact = self._call('cond_slice', _conditional, center, self.local_lam)
        self.record(node['variant'])
        self.record(node['slice_mode'], 'slice_modes')
        self._compare(task.state, task.u_comb, task.u_spec, node['ub'])
        task.cond_done = True
        if node['ub'] >= task.leaf['ub']:
            return False
        self.replace(task, node)
        task.prefer_spectral = True
        if node['ub'] <= self.best:
            self._pruned('cond_slice')
        else:
            task.pivot = _pivot(task.state, impact)
            self.push(task, (), ceiling)
        return True

    def branch_and_certify(self):
        while self.heap and -self.heap[0][0] > self.best:
            _check(self.stop)
            neg, _, task = heappop(self.heap)
            if self.route_b(task):
                continue
            if not task.comb_done:
                comb, impact = self._comb_bound(task.state, 0, task.base_expansion,
                                                self._gather(task.state))
                self._compare(task.state, comb['ub'], task.u_spec)
                task.u_comb = comb['ub']
                task.comb_done = True
                task.prefer_spectral = task.u_spec < task.u_comb
                if task.u_comb < task.leaf['ub']:
                    self.replace(task, comb)
                    if task.u_comb <= self.best:
                        self._pruned('comb')
                    else:
                        task.pivot = _pivot(task.state, impact)
                        self.push(task, (), -neg)
                    continue
            if self.refine(task, -neg):
                continue
            side, pivot = task.pivot
            yes, no = h1._children(task.state, side, pivot)
            y, left = self.cell(yes, task.depth+1, task)
            n, right = self.cell(no, task.depth+1, task)
            branch = dict(rule='branch', side='plus' if side else 'minus',
                          pivot=pivot, yes=y, no=n)
            h1._refresh(branch)
            # No check can interrupt the non-empty update or its propagation.
            # replace retains the old leaf under min_of for a weaker split.
            parents = self.replace(task, branch)
            self.stats['branch_nodes'] += 1
            self.push(left, parents, -neg)
            self.push(right, parents, -neg)

    def run(self, proof_path, case_key, npz_sha256):
        for stage in (self.baseline, self.swaps, self.branch_and_certify):
            if all(r['ub'] <= self.best for r in self.roots):
                break
            start = process_time()
            try:
                stage()
            except _Cutoff:
                break
            finally:
                self.times[stage.__name__] = process_time() - start
        self.times['branch_and_certify'] -= self.times['route_b']

        bits = [int(i in self.items) for i in range(len(self.w))]
        score = h1.exact_score(*self.data, bits)
        roots = [h1._compact(root) for root in self.roots]
        bounds = [root['ub'] for root in roots]
        upper = max(bounds)
        if score != self.best or upper < score:
            raise ArithmeticError('inconsistent SwapCert incumbent or certificate')
        closed = score == upper
        rules = Counter()
        needs_global = False
        for root in roots:
            for node in _proof_nodes(root):
                rules[node['rule']] += 1
                needs_global |= node.get('slice_mode') == 'global'
        proof_file = None
        if proof_path is not None:
            path = Path(proof_path)
            proof_file = path.name
            if not npz_sha256:
                # Standalone array callers may have no original NPZ. Bind the
                # canonical field order to a reproducible in-memory snapshot.
                snapshot = BytesIO()
                data = self.data
                # Canonical inputs are nonnegative. Keep arbitrary-precision
                # inputs intact for array replay if they exceed the NPZ range.
                if max(self.maxima + self.w + [self.b]) <= np.iinfo(np.int64).max:
                    data = tuple(np.asarray(a, dtype=np.int64) for a in data[:4]) + (np.int64(self.b),)
                np.savez(snapshot, **dict(zip('CPDWB', data)))
                npz_sha256 = sha256(snapshot.getbuffer()).hexdigest()
            proof = dict(schema='ckp_stage2_proof_v2', arm='S', case_key=case_key,
                         npz_sha256=npz_sha256, n=len(bits), k_max=self.k_max,
                         incumbent_bits=bits, incumbent_score=score, certified_upper=upper,
                         k_proofs=[dict(k=k, ub=root['ub'], node=root)
                                   for k, root in enumerate(roots)])
            if needs_global:
                proof['global_slice_caps'] = self.global_caps
            raw = json.dumps(proof, separators=(',', ':'), allow_nan=False).encode()
            path.write_bytes(gzip.compress(raw, compresslevel=1, mtime=0)
                             if path.suffix == '.gz' else raw)

        active = sorted((k for k, ub in enumerate(bounds) if ub > score),
                        key=bounds.__getitem__, reverse=True)
        self.stats.update(k_max=self.k_max, pruned_k=len(bounds)-len(active),
                          top_surviving_k=active[:5], per_k_bounds=bounds,
                          final_rule_counts=dict(rules), stage_times=self.times,
                          cond_slice_checks=self.stats['local_slice_checks'],
                          cond_slice_hits=self.stats['local_slice_hits'],
                          termination_reason='certified' if closed else 'cpu_cutoff')
        numerical = float(upper) if upper <= 2**53 else None
        return dict(arm='S', certified_upper=upper, numerical_upper=numerical,
                    best_score=score, best_bits=bits, certified_closed=closed,
                    numerical_closed=closed and numerical is not None,
                    status='certified' if closed else 'timelimit',
                    proof_file=proof_file, telemetry=self.stats)


def solve_s(C, P, D, W, B, *, deadline, warm_bits, warm_score,
            finish_reserve=2.5, proof_path=None, stats_path=None,
            case_key='', npz_sha256='') -> dict:
    """Solve a canonical CKP up to an absolute process CPU deadline.

    Supply the source file's SHA-256 for file replay. In its absence the
    proof binds an in-memory np.savez snapshot in C, P, D, W, B order
    using int64 whenever the canonical inputs fit.
    """
    start = process_time()
    data = tuple(a if isinstance(a, np.ndarray) else np.asarray(a, dtype=object)
                 for a in (C, P, D, W)) + (B,)
    search = _Search(data, warm_bits, warm_score, deadline - finish_reserve - .6)
    result = search.run(proof_path, case_key, npz_sha256)
    search.times['total'] = process_time() - start
    return result
