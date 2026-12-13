"""Synthetic CKPs and exhaustive, solver-independent checks of swap proofs."""
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import process_time
import unittest
from unittest.mock import patch

import numpy as np

from ordered.warm import exact_score, warm
from . import h1_v2 as h1, verifier


ARMS = {'C11': h1.solve_c11, 'C12': h1.solve_c12,
        'C13': h1.solve_c13, 'C7': h1.solve_c7}


def instance(rng, n, density, pct, skew=False):
    def profits(size):
        return rng.integers(1, 100, size) * (rng.random(size) < density)

    c = rng.integers(1, 100, n)
    p = np.zeros((n, n), dtype=np.int64)
    d = np.zeros((n, n, n), dtype=np.int64)
    i, j = np.triu_indices(n, 1)
    p[i, j] = profits(len(i))
    row, k = np.nonzero(j[:, None] < np.arange(n))
    d[i[row], j[row], k] = profits(len(k))
    w = rng.integers(1, 50, n)
    if skew:
        w[:2] = 1, 200
    return c, p, d, w, int(w.sum()) * pct // 100


def branch_case():
    c, p, d, _, _ = instance(np.random.default_rng(4420), 10, .75, 50)
    return c, p, d, np.ones(10, dtype=int), 5


def frontier_case():
    """Dense canonical n=80 case with a nonempty frontier at k_max."""
    rng = np.random.default_rng(4571)
    n = 80
    c = rng.integers(1, 101, n)
    p = np.zeros((n, n), dtype=np.int64)
    d = np.zeros((n, n, n), dtype=np.int64)
    i, j = np.triu_indices(n, 1)
    p[i, j] = rng.integers(1, 101, len(i))
    row, k = np.nonzero(j[:, None] < np.arange(n))
    d[i[row], j[row], k] = rng.integers(1, 101, len(k))
    w = rng.integers(10, 51, n)
    return c, p, d, w, int(w.sum()) // 2


def brute(c, p, d, w, b):
    """Map each cardinality to all its feasible sets and direct monomial scores."""
    layers = {}
    for k in range(len(w)+1):
        for items in combinations(range(len(w)), k):
            if sum(int(w[i]) for i in items) <= b:
                score = sum(int(a[key]) for t, a in enumerate((c, p, d), 1)
                            for key in combinations(items, t))
                layers.setdefault(k, {})[frozenset(items)] = score
    return layers


class Centering(unittest.TestCase):
    def test_unequal_quota_j_minus_identity(self):
        # d'Md = (1'd)^2 - ||d||^2 = 4. Even theta=0 is strictly
        # admissible on the centered subspace but fails on uncentered d.
        m = np.ones((10, 10), dtype=np.int64) - np.eye(10, dtype=np.int64)
        sizes, quotas = (5, 5), (4, 1)
        certified = h1._uniform(m, sizes)
        self.assertGreaterEqual(certified, 0)
        for theta in (-1, 0, certified):
            const, linear, den = h1._centered(m, sizes, quotas, theta)
            for minus, plus in product(combinations(range(5), 4), combinations(range(5, 10), 1)):
                selected = minus + plus
                d = [-int(i in minus) + int(i in plus) for i in range(10)]
                exact = sum(d[i]*int(m[i, j])*d[j] for i in range(10) for j in range(10))
                self.assertEqual(exact, 4)
                # The centered remainder has squared norm 4/5 + 4/5.
                bound = Fraction(const + sum(linear[i] for i in selected), den)
                self.assertEqual(bound, exact + Fraction(8, 5)*(theta+1))

    def test_bad_spectral_proposals_do_not_certify(self):
        m = np.array([[0, -99], [-99, 0]], dtype=np.int64)
        with patch.object(np.linalg, 'eigvalsh', return_value=np.array([-1000.])), \
                patch.object(np.linalg, 'cholesky', return_value=np.zeros((1, 1))):
            self.assertGreaterEqual(h1._uniform(m, (2,)), 100)

    def test_wide_spectral_row_sums_do_not_wrap(self):
        m = np.zeros((10, 10), dtype=np.int64)
        # Individual squares fit int64, but each row norm exceeds it.
        with patch.object(np.linalg, 'cholesky', return_value=np.full((9, 9), 2**31 - 1.)):
            self.assertFalse(h1._residual_ok(m, [1]*10, (10,)))
        # A zero factor leaves a large, strictly positive diagonal residual.
        with patch.object(np.linalg, 'cholesky', return_value=np.zeros((9, 9))):
            self.assertTrue(h1._residual_ok(m, [1]*10, (10,)))

    def test_local_caps_sharpen_reduced_root_and_unequal_child(self):
        # The last item has huge interactions but is too heavy to enter.
        c, p, d, _, _ = instance(np.random.default_rng(4420), 11, .75, 50)
        d[:, :, -1] *= 1000
        data = c, p, d, np.array([1]*10+[20]), 5
        layers = brute(*data)
        bounds = {}
        for arm in ('C11', 'C12'):
            search = h1._Search(arm, data, [0]*11, 0, float('inf'))
            search.baseline()
            anchor = h1._Anchor(search.problem, range(5))
            root, _ = h1._reduce(h1._State(anchor, 3))
            self.assertEqual(root.zp, (10,))
            for depth, cell in enumerate((root, root.fix(fm=(0,)))):
                node, _ = search.spectral(cell, depth, local=arm == 'C11')
                optimum = max(v for s, v in layers[5].items()
                              if len(anchor.selected-s) == root.r and (not depth or 0 not in s))
                self.assertGreaterEqual(node['ub'], optimum)
                if arm == 'C11':
                    self.assertIn(node['slice_mode'], ('active_zero_sum', 'dual_group'))
                    bounds[depth] = node['ub']
                else:
                    self.assertGreater(node['ub'], bounds[depth])
                    self.assertEqual(search.stats['local_slice_checks'], 0)
            if arm == 'C11':
                self.assertIn('active_zero_sum', search.stats['slice_modes'])
                # Even at depth zero a sufficient first slice stops the pass.
                search.best = 10**9
                search.stats['slice_modes'].clear()
                search.spectral(root, 0, local=True)
                self.assertEqual(search.stats['slice_modes'], {'active_zero_sum': 1})
            else:
                self.assertEqual(node['variant'], 'full_a_shifted_slice')

    def test_block_psd_by_exact_elimination(self):
        # Independently check strict positivity in a basis of differences
        # from the last coordinate of each group.
        rng = np.random.default_rng(4520)
        for sizes, scale in product(((9,), (4, 5), (2, 7)), (1, 2**65)):
            m = rng.integers(-1000, 1000, (9, 9))
            m = (m + m.T).astype(object)*scale if scale > 1 else m + m.T
            lam = h1._uniform(m, sizes)
            basis = []
            start = 0
            for size in sizes:
                end = start + size - 1
                basis.extend((i, end) for i in range(start, end))
                start = end + 1

            def residual(i, j):
                return (lam if i == j else 0) - int(m[i, j])

            gram = [[residual(i, j) - residual(i, b) - residual(a, j) + residual(a, b)
                     for j, b in basis] for i, a in basis]
            while gram:
                pivot = gram[0][0]
                self.assertGreater(pivot, 0)
                gram = [[Fraction(v) - Fraction(row[0], pivot)*t
                         for v, t in zip(row[1:], gram[0][1:])] for row in gram[1:]]


class SignedRows(unittest.TestCase):
    def test_pair_and_triple_multiplicities_after_forcing(self):
        # Compute each conditioned maximum directly over all feasible
        # completions. In particular, no repeated-index zero can displace
        # a required negative third-item term.
        data = branch_case()
        search = h1._Search('C7', data, [0]*10, 0, float('inf'))
        search.baseline()
        anchor = h1._Anchor(search.problem, range(5))
        optima = brute(*data)[5]
        for fixed in (dict(fm=(0,)), dict(fp=(5,))):
            state = h1._State(anchor, 3, **fixed)
            val, g, h = state.expand()
            d, u = search.problem.d, state.u
            signs = {i: -1 if i in state.um else 1 for i in u}
            sets = [frozenset(a+b) for a, b in product(
                combinations(state.um, state.quotas[0]), combinations(state.up, state.quotas[1]))]
            quad, pair = h1._signed_rows(state, h[np.ix_(u, u)], d[np.ix_(u, u, u)])
            for index, i in enumerate(u):
                containing = [s for s in sets if i in s]
                quadratic, combined = {}, {}
                for j in u:
                    both = [s for s in containing if j in s and j != i]
                    if both:
                        quadratic[j] = signs[i]*signs[j]*int(h[i, j])
                        combined[j] = 3*quadratic[j] + max(
                            sum(signs[i]*signs[j]*signs[k]*int(d[i, j, k])
                                for k in s-{i, j}) for s in both)
                for expected, actual in ((quadratic, quad), (combined, pair)):
                    self.assertEqual(actual[index], max(sum(expected[j] for j in s-{i})
                                                        for s in containing))
            for s in sets:
                six = sum(6*signs[i]*g[i] for i in s)
                for i in s:
                    for j in s-{i}:
                        six += signs[i]*signs[j]*(3*int(h[i, j]) + sum(
                            signs[k]*int(d[i, j, k]) for k in s-{i, j}))
                self.assertEqual(six, 6*(optima[s ^ state.base]-val))


class Arms(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / 'proof.json'

    def check_node(self, arm, node, rows, anchor=None, free=None):
        """Replay tree transitions against all feasible sets, down to each leaf."""
        rule, ub = node['rule'], node['ub']
        if rule == 'infeasible':
            self.assertFalse(rows)
            self.assertIsNone(ub)
            return
        self.assertIs(type(ub), int)
        if rows:
            self.assertGreaterEqual(ub, max(rows.values()))
        if rule == 'swap_partition':
            anchor = frozenset(node['anchor'])
            self.assertEqual(len(anchor), len(node['anchor']))
            self.assertEqual(len(anchor), len(next(iter(rows))))
            self.assertLessEqual(anchor, free)
            cells = node['r_cells']
            self.assertEqual(len(cells), 1 + min(len(anchor), len(free-anchor)))
            for r, cell in enumerate(cells):
                subset = {s: v for s, v in rows.items() if len(anchor-s) == r}
                self.check_node(arm, cell, subset, anchor, free)
            self.assertGreaterEqual(ub, max(c['ub'] for c in cells if c['ub'] is not None))
        elif rule == 'reduce':
            for side, group in (('minus', anchor), ('plus', free-anchor)):
                for flag in ('f', 'z'):
                    fixed = set(node[f'add_{flag}_{side}'])
                    self.assertLessEqual(fixed, group & free)
                    for s in rows:
                        self.assertLessEqual(fixed, (s ^ anchor) if flag == 'f' else free-(s ^ anchor))
                    free = free - fixed
            self.check_node(arm, node['child'], rows, anchor, free)
            self.assertGreaterEqual(ub, node['child']['ub'])
        elif rule == 'branch':
            self.assertNotEqual(arm, 'C13')
            pivot = node['pivot']
            self.assertIn(pivot, free)
            self.assertEqual(node['side'], 'minus' if pivot in anchor else 'plus')
            for key in ('yes', 'no'):
                child = node[key]
                subset = {s: v for s, v in rows.items() if (pivot in s ^ anchor) == (key == 'yes')}
                self.check_node(arm, child, subset, anchor, free-{pivot})
                if child['ub'] is not None:
                    self.assertGreaterEqual(ub, child['ub'])
        elif rule == 'min_of':
            self.assertTrue(node['children'])
            for child in node['children']:
                self.check_node(arm, child, rows, anchor, free)
            self.assertGreaterEqual(ub, min(child['ub'] for child in node['children']))
        elif rule == 'enumerate':
            self.assertEqual(node.get('expected_count', len(rows)), len(rows))
            self.assertEqual(ub, max(rows.values()))
        elif rule == 'dual_group_spectral':
            self.assertNotEqual(arm, 'C7')
            if node['variant'] != 'residual_alpha':
                if arm == 'C12':
                    self.assertEqual(node['slice_mode'], 'global')
                if node['slice_mode'] != 'global':
                    self.assertEqual(len(node['slice_lams']), len(free))
        elif rule == 'nonspec_topsum':
            self.assertEqual(arm, 'C7')
        else:
            self.assertIn(rule, ('trivial_k', 'baseline_k', 'baseline_node'))

    def solve_checked(self, arm, data, layers, start=None, seconds=6):
        n = len(data[0])
        bits, score = start or ([0]*n, 0)
        result = ARMS[arm](*data, warm_bits=bits, warm_score=score,
                           deadline=process_time()+seconds, proof_path=str(self.path))
        json.dumps(result, allow_nan=False)
        self.assertEqual(result['arm'], arm)
        self.assertEqual(result['proof_file'], self.path.name)
        best, upper = result['best_score'], result['certified_upper']
        self.assertIs(type(best), int)
        self.assertIs(type(upper), int)
        self.assertEqual(exact_score(*data, result['best_bits']), best)
        optimum = max(max(row.values()) for row in layers.values())
        self.assertLessEqual(score, best)
        self.assertLessEqual(best, optimum)
        self.assertLessEqual(optimum, upper)
        self.assertIs(result['certified_closed'], best == upper)
        if result['numerical_upper'] is not None:
            self.assertGreaterEqual(result['numerical_upper'], upper)
        proof = json.loads(self.path.read_text(encoding='utf-8'))
        self.assertEqual(proof['schema'], 'ckp_stage2_proof_v1')
        self.assertEqual(proof['arm'], arm)
        self.assertEqual((proof['case_key'], proof['npz_sha256']), ('', ''))
        self.assertEqual((proof['n'], proof['k_max']), (n, max(layers)))
        self.assertEqual(proof['incumbent_bits'], result['best_bits'])
        self.assertEqual(proof['incumbent_score'], best)
        self.assertEqual(proof['certified_upper'], upper)
        self.assertEqual([row['k'] for row in proof['k_proofs']], list(layers))
        for row in proof['k_proofs']:
            self.assertLessEqual(row['ub'], upper)
            self.assertLessEqual(row['node']['ub'], row['ub'])
            self.check_node(arm, row['node'], layers[row['k']], free=set(range(n)))
        return result

    def test_exhaustive_small_instances(self):
        rng = np.random.default_rng(4502)
        for n, density, pct in product(range(5, 11), (0, .25, .5, .75, 1), (10, 40, 60, 95)):
            data = instance(rng, n, density, pct, skew=pct in (10, 60))
            if pct == 40:
                factor = 2**55+1 if n % 2 else 2**83+1
                data = tuple(a.astype(object)*factor for a in data[:3])+data[3:]
            layers = brute(*data)
            start = warm(*data) if pct in (40, 95) else None
            for arm in ARMS:
                with self.subTest(n=n, density=density, pct=pct, arm=arm):
                    result = self.solve_checked(arm, data, layers, start)
                    self.assertTrue(result['certified_closed'])

    @patch.object(h1, '_ENUM_LIMIT', 0)
    def test_forced_branching_and_ablation(self):
        data = branch_case()
        layers = brute(*data)
        for arm in ARMS:
            with self.subTest(arm=arm):
                result = self.solve_checked(arm, data, layers)
                stats = result['telemetry']
                self.assertTrue(result['certified_closed'])
                if arm == 'C13':
                    self.assertEqual(stats['branch_nodes'], 0)
                    self.assertGreater(stats['route_b_subsets'], 0)
                    continue
                self.assertGreater(stats['branch_nodes'], 0)
                variants = stats['variants']
                modes = {m for m, count in stats['slice_modes'].items() if count}
                if arm == 'C7':
                    self.assertFalse(modes)
                    for key in ('quad_residual', 'pair_triple'):
                        self.assertGreater(variants[key], 0)
                else:
                    self.assertIs(stats['use_local_slice'], arm == 'C11')
                    for key in ('reexpanded_shifted_slice', 'full_a_shifted_slice'):
                        self.assertGreater(variants[key], 0)
                    if arm == 'C11':
                        self.assertIn('dual_group', modes)
                    else:
                        self.assertEqual(modes, {'global'})

    @patch.object(h1, '_ENUM_LIMIT', 0)
    def test_c7_never_requests_spectral_caps(self):
        data = branch_case()
        with patch.object(h1, '_uniform', side_effect=AssertionError('spectral call in C7')):
            self.solve_checked('C7', data, brute(*data))

    @patch.object(h1, '_ENUM_TOTAL', 100)
    def test_mandatory_subsets_leave_full_small_cell_budget(self):
        data = branch_case()
        for arm in ARMS:
            with self.subTest(arm=arm):
                search = h1._Search(arm, data, [0]*10, 0, float('inf'))
                search.baseline()
                anchor = h1._Anchor(search.problem, range(5))
                # r=0,1 cost 1+25. Each of r=2,3 has exactly 100 subsets.
                nodes = [search.cell(h1._State(anchor, r), 0)[0] for r in range(4)]
                self.assertEqual([node['expected_count'] for node in nodes[:3]], [1, 25, 100])
                self.assertNotEqual(nodes[3]['rule'], 'enumerate')
                self.assertEqual(search.stats['mandatory_subsets'], 26)
                self.assertEqual(search.stats['subsets_enumerated'], 126)

    @patch.object(h1, '_ENUM_LIMIT', 0)
    def test_locals_only_on_frontier_before_branch_or_route_b(self):
        data = branch_case()
        for arm in ('C11', 'C13', 'C12'):
            with self.subTest(arm=arm):
                search = h1._Search(arm, data, [0]*10, 0, float('inf'))
                search.baseline()
                with patch.object(search, 'local_lam', side_effect=AssertionError('eager slice')):
                    search.swaps()
                self.assertTrue(search.heap)
                self.assertEqual(set(search.stats['slice_modes']), {'global'})
                for _, _, task in search.heap:
                    self.assertIs(task.local_done, arm == 'C12')

                refine = search.refine
                tightened = []

                def observe(task, ceiling):
                    self.assertGreater(ceiling, search.best)
                    if search.heap:
                        self.assertGreaterEqual(ceiling, -search.heap[0][0])
                    before, done = task.leaf['ub'], task.local_done
                    with patch.object(h1, '_pivot', wraps=h1._pivot) as pivot:
                        refined = refine(task, ceiling)
                    self.assertIs(refined, not done)
                    self.assertTrue(task.local_done)
                    if refined:
                        if task.leaf['ub'] < before:
                            tightened.append(task.depth)
                            if arm == 'C11' and task.leaf['ub'] > search.best:
                                pivot.assert_called_once()
                                self.assertEqual(task.pivot, h1._pivot(*pivot.call_args.args))
                        expected = min(ceiling, task.leaf['ub'])
                        priorities = [-neg for neg, _, t in search.heap if t is task]
                        self.assertEqual(priorities, [expected] if expected > search.best else [])
                    return refined

                with patch.object(search, 'refine', observe):
                    if arm == 'C13':
                        search.route_b()
                        self.assertGreater(search.stats['route_b_subsets'], 0)
                        self.assertEqual(search.stats['branch_nodes'], 0)
                    else:
                        search.branch_cells()
                        self.assertGreater(search.stats['branch_nodes'], 0)
                if arm == 'C12':
                    self.assertEqual(search.stats['local_slice_checks'], 0)
                else:
                    self.assertIn(0, tightened)
                    self.assertGreater(search.stats['local_slice_checks'], 0)
                    if arm == 'C11':
                        self.assertTrue(any(depth > 0 for depth in tightened))

    def test_replace_preserves_live_leaf_and_removes_old_fields(self):
        class LiveLeaf(dict):
            def clear(self):
                raise AssertionError('published leaf cannot be empty')

        old = LiveLeaf(rule='dual_group_spectral', ub=42, slice_mode='global', theta=7)
        parent = dict(rule='reduce', child=old, ub=42)
        task = h1._Open(None, 0, old, (parent,), None, False)
        replacement = dict(rule='enumerate', ub=32, expected_count=10)
        h1._Search.replace(task, replacement)
        self.assertIs(task.leaf, parent['child'])
        self.assertEqual(old, replacement)
        self.assertEqual(parent['ub'], 32)

    @patch.object(h1, '_ENUM_LIMIT', 0)
    def test_interrupted_sibling_keeps_complete_parent(self):
        data = branch_case()
        original = h1._Search.cell
        visits = []

        def interrupted(search, state, depth):
            if depth:
                visits.append(depth)
                if len(visits) == 2:
                    raise h1._Cutoff
            return original(search, state, depth)

        with patch.object(h1._Search, 'cell', interrupted):
            result = self.solve_checked('C11', data, brute(*data))
        self.assertEqual(visits, [1, 1])
        self.assertEqual(result['telemetry']['branch_nodes'], 0)
        self.assertEqual(result['status'], 'timelimit')

    @patch.object(h1, '_ENUM_LIMIT', 0)
    def test_weighted_cells_and_large_integer_duals(self):
        data = branch_case()
        for scale in (1, 2**70+1):
            w = np.array([2, 2, 2, 3, 3, 3, 3, 4, 4, 9], dtype=object)*scale
            case = tuple(a.astype(object)*scale for a in data[:3]) + (w, 14*scale)
            layers = brute(*case)
            for arm in ARMS:
                with self.subTest(arm=arm, scale=scale):
                    result = self.solve_checked(arm, case, layers)
                    self.assertTrue(result['certified_closed'])

    @patch.object(h1, '_ROUTE_B_ENUM_TOTAL', 0)
    @patch.object(h1, '_ENUM_LIMIT', 0)
    def test_route_b_budget_keeps_root_certificate(self):
        data = branch_case()
        result = self.solve_checked('C13', data, brute(*data))
        self.assertEqual(result['telemetry']['route_b_subsets'], 0)
        self.assertEqual(result['telemetry']['branch_nodes'], 0)

    def test_expired_budget_complete_cardinality_cover(self):
        data = branch_case()
        layers = brute(*data)
        for arm in ARMS:
            self.solve_checked(arm, data, layers, seconds=0)

    def test_solver_process_audit(self):
        launches = []
        active = True

        def audit(event, args):
            if active and event in ('subprocess.Popen', 'os.system', 'os.posix_spawn',
                                    'os.spawn', 'os.exec', 'os.fork', 'os.forkpty'):
                launches.append(event)

        data = branch_case()
        sys.addaudithook(audit)
        try:
            with patch.object(h1, '_ENUM_LIMIT', 0):
                for solve in ARMS.values():
                    result = solve(*data, deadline=process_time()+6,
                                   warm_bits=[0]*10, warm_score=0)
                    self.assertIsNone(result['proof_file'])
        finally:
            active = False
        self.assertEqual(launches, [])

    def test_synthetic_gzip_deadline(self):
        data = instance(np.random.default_rng(4570), 80, .75, 40)
        bits, score = warm(*data)
        path = self.path.with_suffix('.json.gz')
        deadline = process_time()+3
        result = h1.solve_c11(*data, deadline=deadline, finish_reserve=.75,
                              warm_bits=bits, warm_score=score, proof_path=path,
                              case_key='synthetic', npz_sha256='a'*64)
        self.assertLess(process_time(), deadline)
        self.assertEqual(result['proof_file'], path.name)
        self.assertLess(path.stat().st_size, 1_000_000)
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            proof = json.load(stream)
        self.assertEqual(proof['schema'], 'ckp_stage2_proof_v1')
        self.assertEqual((proof['case_key'], proof['npz_sha256']), ('synthetic', 'a'*64))
        self.assertEqual(proof['n'], 80)
        self.assertEqual(proof['certified_upper'], result['certified_upper'])
        self.assertEqual(exact_score(*data, proof['incumbent_bits']), result['best_score'])
        k_max = int((np.cumsum(np.sort(data[3])) <= data[4]).sum())
        self.assertEqual([row['k'] for row in proof['k_proofs']], list(range(k_max+1)))

    def test_n80_ten_second_frontier_and_independent_replay(self):
        data = frontier_case()
        bits, score = warm(*data)
        source = self.path.with_name('canonical.npz')
        np.savez(source, **dict(zip('CPDWB', data)))
        sha = sha256(source.read_bytes()).hexdigest()
        path = self.path.with_suffix('.json.gz')
        upper = {}
        original = h1._Search.swaps

        def swaps(search):
            original(search)
            self.assertEqual(search.stats['local_slice_checks'], 0)
            self.assertEqual([k for k, r in enumerate(search.roots) if r['ub'] > search.best],
                             [search.k_max])

        for arm in ('C12', 'C11', 'C13'):
            with self.subTest(arm=arm), patch.object(h1._Search, 'swaps', swaps):
                deadline = process_time()+10
                result = ARMS[arm](*data, deadline=deadline, warm_bits=bits, warm_score=score,
                                   proof_path=path, case_key='100_80_1', npz_sha256=sha)
                self.assertLess(process_time(), deadline)
                replay = verifier.verify_proof(source, sha, path)
                self.assertTrue(replay['valid'])
                self.assertEqual((replay['arm'], replay['case_key']), (arm, '100_80_1'))
                upper[arm] = replay['certified_upper']
                self.assertEqual(upper[arm], result['certified_upper'])
                t = result['telemetry']
                self.assertIs(t['local_slice_checks'] > 0, arm != 'C12')
                if arm == 'C13':
                    self.assertEqual(t['branch_nodes'], 0)
                    self.assertGreater(t['stage_times']['route_b'], 0)
                else:
                    self.assertGreater(t['branch_nodes'], 0)
                    self.assertGreater(t['stage_times']['branch_cells'], 0)
        self.assertLessEqual(upper['C11'], upper['C12'])


if __name__ == '__main__':
    unittest.main()
