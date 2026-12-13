"""Adaptive, anytime swap-distance proofs for nonnegative cubic knapsack.

The heap only refers to already proved domains. A frontier task retains the
bounds actually tried on that domain, independently of tighter ceilings
inherited from its ancestors. All routing uses those observations and the
remaining swap coordinates.
"""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import gzip
from hashlib import sha256
from heapq import heappop
from io import BytesIO
import json
from math import lcm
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
        free = minus + plus
        matrix = sign * d[u][np.ix_(free, free)]
        m = len(minus)
        const, values, den = h1._centered(matrix, (m, len(plus)), (drop, add), lam)
        top = (sum(sorted(values[:m], reverse=True)[:drop])
               + sum(sorted(values[m:], reverse=True)[:add]))
        caps.append(Fraction(const + top, den))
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
    value, matrix, const, linear = h1._shifted_matrix(state, False)
    blocks = tuple(m for m in state.sizes if m)
    weights = [q*(m-q)/(m*m) for m, q in zip(state.sizes, state.quotas) for _ in range(m)]
    fields = dict(rule='dual_group_spectral', variant='reexpanded_shifted_slice',
                  b_drops=list(drops), b_adds=list(adds),
                  slice_mode='cond_dual_group', slice_lams=lams)
    best = None
    for theta in h1._diagonals(matrix, blocks, weights):
        offset, scores, den = h1._centered(matrix, state.sizes, state.quotas, theta)
        # Deleting one item changes the group denominator. Bring every
        # term to the same units before optimizing the two-quota objective.
        scale = lcm(den, *(c.denominator for c in caps))
        penalties = [c.numerator * (scale // c.denominator) for c in caps]
        offset = offset * (scale // den) + const * scale
        for j, (u, cap) in enumerate(zip(state.u, penalties)):
            if u in reference:
                offset += cap
                cap = -cap
            scores[j] = scores[j] * (scale // den) + linear[j] * scale + cap
        node = dict(fields, theta=theta)
        # Replay prices the linear scores before the final division by six.
        # _linear removes exactly 'scale' from the emitted dual multiplier.
        opt = h1._linear(state, scores, node, scale)
        node['ub'] = value + (offset + opt) // (6 * scale)
        if best is None or node['ub'] < best['ub']:
            best = node
    return best, penalties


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
    cond_done: bool = False
    enum_skipped: bool = False

    def needs_conditional(self, best):
        if self.cond_done:
            return False
        if not self.depth or self.prefer_spectral:
            return True
        stalled = self.leaf['ub'] >= self.parent_ub - max(1, (self.parent_ub - best) // 20)
        return stalled and len(self.state.u) <= 45 and self.depth % 3 == 0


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

    def _call(self, family, fn, *args):
        _check(self.stop)
        self.stats['calls_by_cert'][family] += 1
        start = process_time()
        try:
            return fn(*args)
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
        _check(self.stop)
        prefix = np.sort(p.d, axis=2)[:, :, ::-1].cumsum(axis=2)
        for k in range(self.k_max, 0, -1):
            top = prefix[:, :, k-3] if k >= 3 else 0
            ub, _ = self._call('baseline', h1.v1._baseline, p.c, p.p, top, self.w, self.b, k)
            if ub < self.roots[k]['ub']:
                if ub <= self.best < self.roots[k]['ub']:
                    self.stats['pruned_by_cert']['baseline'] += 1
                self.roots[k] = dict(rule='baseline_k', ub=ub)

    @staticmethod
    def _combinatorial(state):
        return h1._nonspec(state, *state.expand())

    def _bound(self, state, depth, parent):
        qm, qp = state.quotas
        chosen = state.base.difference(state.um[:qm]).union(state.up[:qp])
        self.offer(self.problem.expand(chosen)[0], chosen)
        baseline = None
        if depth:
            baseline = self._call('baseline', h1._baseline_node, state)
            if baseline['ub'] <= self.best:
                self._pruned('baseline')
                return baseline, None

        # On an unforced domain the frozen global pass tries residual_alpha
        # first and returns immediately on closure. Forced moves require the
        # full-anchor shift or a balanced re-expansion.
        spectral = not depth or parent.prefer_spectral
        spec = comb = None
        if spectral:
            spec, impact = self._call('spec_global', self.spectral, state, depth)
            if spec['ub'] <= self.best:
                self._pruned('spec_global')
                return spec, None
        if not spectral or depth % 4 == 0:
            comb, comb_impact = self._call('comb', self._combinatorial, state)
            self.record('quad_residual')
            self.record('pair_triple')
            if spectral:
                self._compare(state, comb['ub'], spec['ub'])
                spectral = spec['ub'] < comb['ub']
            if not spectral:
                impact = comb_impact
            if comb['ub'] <= self.best:
                self._pruned('comb')
                return comb, None

        node = spec if spectral else comb
        if baseline and baseline['ub'] < node['ub']:
            node = baseline
        task = _Task(state, depth, node, (), h1._pivot(state, impact), spectral,
                     comb and comb['ub'], spec and spec['ub'], parent and parent.leaf['ub'])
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
            if (state.r <= 1 or not state.u or
                    (limit > 0 and h1._count(state, limit, self.stop) <= limit)):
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
            node = self._call('enum', self.enumerate, task.state, True)
            self.replace(task, node)
            self._pruned('enum')
            return True
        finally:
            self.times['route_b'] += process_time() - start

    def refine(self, task, ceiling):
        if not task.needs_conditional(self.best):
            return False
        node, impact = self._call('cond_slice', _conditional, task.state, self.local_lam)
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
            task.pivot = h1._pivot(task.state, impact)
            self.push(task, (), ceiling)
        return True

    def branch_and_certify(self):
        while self.heap and -self.heap[0][0] > self.best:
            _check(self.stop)
            neg, _, task = heappop(self.heap)
            if self.route_b(task) or self.refine(task, -neg):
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
                np.savez(snapshot, **dict(zip('CPDWB', self.data)))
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
    proof binds an in-memory np.savez snapshot in C, P, D, W, B order.
    """
    start = process_time()
    data = tuple(a if isinstance(a, np.ndarray) else np.asarray(a, dtype=object)
                 for a in (C, P, D, W)) + (B,)
    search = _Search(data, warm_bits, warm_score, deadline - finish_reserve - .6)
    result = search.run(proof_path, case_key, npz_sha256)
    search.times['total'] = process_time() - start
    return result
