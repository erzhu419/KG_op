"""Exhaustive objectives and independent v2 replays for SwapCert-CKP."""
from fractions import Fraction
import gzip
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
from itertools import combinations, product
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import process_time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ckp_stage2 import h1_v2 as h1
from ckp_stage2.test_h1_v2 import branch_case, brute, instance
from ordered.warm import exact_score, warm
from . import swapcert as s

try:
    from .verifier_v2 import verify_proof_arrays_v2, verify_proof_v2, ProofVerificationError
except ModuleNotFoundError as exc:
    # Before the worktrees merge, exercise the real verifier read-only.
    source = (Path(__file__).resolve().parents[3] / 'wt-s2b-verifier' /
              'Paper3_Research_Program' / 'ckp_stage2b' / 'verifier_v2.py')
    if exc.name != __package__ + '.verifier_v2' or not source.is_file():
        raise
    spec = spec_from_file_location('verifier_v2', source)
    verifier = module_from_spec(spec)
    spec.loader.exec_module(verifier)
    verify_proof_arrays_v2 = verifier.verify_proof_arrays_v2
    verify_proof_v2 = verifier.verify_proof_v2
    ProofVerificationError = verifier.ProofVerificationError


def asymmetric_case():
    w = np.array([10]*7 + [50, 50])
    d = np.zeros((9, 9, 9), dtype=int)
    for i, j, k in combinations(range(9), 3):
        d[i, j, k] = (3*i + 5*j + 7*k + 1) % 23
    return 10*w, np.zeros((9, 9), dtype=int), d, w, 100


def frontier_case(density):
    # Give the largest layer a large linear term and two weight classes.
    # The root must remove the expensive items before pricing local slices.
    rng = np.random.default_rng(119)
    n = 80
    c = 1_000_000 + rng.integers(1, 100, n)
    p = np.zeros((n, n), dtype=np.int64)
    d = np.zeros((n, n, n), dtype=np.int64)
    i, j = np.triu_indices(n, 1)
    row, k = np.nonzero(j[:, None] < np.arange(n))
    for array, indices in ((p, (i, j)), (d, (i[row], j[row], k))):
        size = len(indices[0])
        chosen = rng.choice(size, size * density // 100, replace=False)
        array[tuple(index[chosen] for index in indices)] = rng.integers(1, 100, len(chosen))
    return c, p, d, np.array([10]*45 + [50]*35), 260


class SwapCert(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / 'proof.json.gz'

    def check_replay(self, result, replay):
        self.assertTrue(replay['valid'])
        self.assertEqual(replay['schema'], 'ckp_stage2_proof_v2')
        self.assertEqual((replay['arm'], result['arm']), ('S', 'S'))
        self.assertEqual(result['proof_file'], self.path.name)
        self.assertEqual(replay['incumbent_bits'], result['best_bits'])
        self.assertEqual(replay['incumbent_score'], result['best_score'])
        self.assertEqual(replay['certified_upper'], result['certified_upper'])
        self.assertIs(replay['certified_closed'], result['certified_closed'])
        json.dumps(result, allow_nan=False)
        t = result['telemetry']
        self.assertEqual(t['per_k_bounds'], replay['per_k_bounds'])
        self.assertEqual(len(t['per_k_bounds']), t['k_max'] + 1)
        self.assertEqual(t['final_rule_counts'], replay['rule_counts'])
        self.assertNotIn('min_of', t['final_rule_counts'])
        self.assertEqual(t['termination_reason'],
                         'certified' if result['certified_closed'] else 'cpu_cutoff')
        for name in ('pruned_k', 'top_surviving_k', 'branch_nodes', 'cells_total',
                     'cells_pruned', 'cells_enumerated', 'subsets_enumerated',
                     'mandatory_subsets', 'route_b_subsets', 'cond_slice_checks',
                     'cond_slice_hits', 'stage_times'):
            self.assertIn(name, t)
        for family in ('comb', 'spec_global', 'cond_slice', 'baseline', 'enum'):
            for field in ('calls_by_cert', 'cpu_by_cert', 'pruned_by_cert'):
                self.assertGreaterEqual(t[field][family], 0)
        self.assertIn('infeasible', t['pruned_by_cert'])
        summary = t['same_node_summary']
        self.assertEqual(summary['count'], sum(summary[name] for name in
                         ('comb_wins', 'spec_wins', 'cond_wins', 'ties')))
        self.assertLessEqual(len(summary['samples']), 32)
        for sample in summary['samples']:
            self.assertEqual(set(sample), {'U_comb', 'U_spec', 'U_cond', 'u_len',
                                           'qm', 'qp', 'extra'})

    def solve_small(self, data, *, start=None, seconds=5, closed=True):
        layers = brute(*data)
        bits, score = start or ([0]*len(data[0]), 0)
        result = s.solve_s(*data, deadline=process_time()+seconds, warm_bits=bits,
                           warm_score=score, proof_path=self.path)
        proof = json.loads(gzip.decompress(self.path.read_bytes()))
        self.check_replay(result, verify_proof_arrays_v2(*data, proof))
        optimum = max(max(values.values()) for values in layers.values())
        self.assertLessEqual(score, result['best_score'])
        self.assertLessEqual(result['best_score'], optimum)
        self.assertLessEqual(optimum, result['certified_upper'])
        self.assertIs(result['certified_closed'], closed)
        for k, ub in enumerate(result['telemetry']['per_k_bounds']):
            self.assertGreaterEqual(ub, max(layers[k].values()))
        return result['telemetry']

    def test_120_small_ckps(self):
        rng = np.random.default_rng(612)
        for n, density, pct in product(range(5, 11), (0, .25, .5, .75, 1), (10, 40, 60, 95)):
            with self.subTest(n=n, density=density, pct=pct):
                data = instance(rng, n, density, pct, skew=pct in (10, 60))
                if pct == 40:
                    factor = 2**83 + 1
                    data = tuple(a.astype(object)*factor for a in data[:3]) + data[3:]
                self.solve_small(data, start=warm(*data) if pct in (40, 95) else None)

    def test_conditional_asymmetric_price_and_multiplier(self):
        data = asymmetric_case()
        search = s._Search(data, [0]*9, 0, float('inf'))
        search.baseline()
        anchor = h1._Anchor(search.problem, range(5))
        state = h1._State(anchor, 2, fm=(0,))
        self.assertEqual((state.sizes, state.quotas, state.extra), ((4, 4), (1, 2), 50))
        ordinary = h1._Search('C11', data, [0]*9, 0, float('inf'))
        ordinary.baseline()
        previous, _ = ordinary.spectral(state, 1, local=True)
        self.assertEqual(previous['slice_mode'], 'dual_group')
        node, _ = s._conditional(state, search.local_lam)
        self.assertEqual(node['slice_mode'], 'cond_dual_group')
        self.assertLess(node['ub'], previous['ub'])
        # The signed caps have denominators 18, 36 and 4, while the
        # unconditioned matrix uses 16. The linear dual is active at 50.
        self.assertEqual(Fraction(*node['dual_lambda']), Fraction(28987, 480))
        choices = [v for items, v in brute(*data)[5].items()
                   if 0 not in items and len(anchor.selected - items) == 2]
        self.assertEqual((len(choices), max(choices)), (20, 1047))
        self.assertGreaterEqual(node['ub'], max(choices))
        again, _ = s._conditional(state, search.local_lam)
        self.assertEqual(again, node)
        self.assertEqual(search.stats['local_slice_hits'], len(state.u))

        # Put the conditional node in its actual branch context for replay.
        root, _ = search.partition(anchor)
        other, _ = search.cell(h1._State(anchor, 2, zm=(0,)), 1)
        branch = dict(rule='branch', side='minus', pivot=0, yes=node, no=other)
        h1._refresh(branch)
        root['r_cells'][2] = branch
        h1._refresh(root)
        search.roots[5] = root
        search.stop = 0
        result = search.run(self.path, '', '')
        proof = json.loads(gzip.decompress(self.path.read_bytes()))
        replay = verify_proof_arrays_v2(*data, proof)
        self.check_replay(result, replay)
        self.assertEqual(replay['cond_slice_checks'], len(state.u))
        price = proof['k_proofs'][5]['node']['r_cells'][2]['yes']['dual_lambda']
        price[1] *= 6
        with self.assertRaises(ProofVerificationError):
            verify_proof_arrays_v2(*data, proof)

    def test_impossible_flip_and_constant_groups(self):
        search = s._Search(asymmetric_case(), [0]*9, 0, float('inf'))
        search.baseline()
        anchor = h1._Anchor(search.problem, range(5))
        # All moves on both sides are predetermined. Flipping is impossible.
        state = h1._State(anchor, 2, fm=(0, 1), zp=(7, 8))
        caps, lams = s._cond_slice_caps(state, [-1]*len(state.u), self.fail)
        self.assertEqual(caps, [Fraction(0)]*len(state.u))
        self.assertEqual(lams, [0]*len(state.u))
        # Here each flip leaves a constant group on both sides, but the
        # signed deterministic contribution to the cap can be nonzero.
        state = h1._State(anchor, 2, fm=(0,), zm=(3, 4), zp=(7, 8))
        caps, lams = s._cond_slice_caps(state, [1, -1, -1, -1], self.fail)
        self.assertEqual(lams, [0]*4)
        self.assertEqual(caps[2:], [0, 0])
        self.assertTrue(any(caps[:2]))

    @patch.object(s, '_ENUM_LIMIT', 0)
    def test_branching_and_wide_arithmetic(self):
        data = branch_case()
        t = self.solve_small(data)
        self.assertGreater(t['branch_nodes'], 0)
        self.assertGreater(t['final_rule_counts']['branch'], 0)
        self.assertGreater(t['calls_by_cert']['cond_slice'], 0)
        self.assertTrue(any(row['U_cond'] is not None for row in t['same_node_summary']['samples']))
        factor = 2**74 + 1
        wide = tuple(a.astype(object)*factor for a in data[:3])
        w = np.array([2, 2, 2, 3, 3, 3, 3, 4, 4, 9], dtype=object)*factor
        self.solve_small(wide + (w, 14*factor))

    @patch.object(s, '_ENUM_TOTAL', 100)
    def test_mandatory_does_not_exhaust_small_cell_budget(self):
        search = s._Search(branch_case(), [0]*10, 0, float('inf'))
        search.baseline()
        anchor = h1._Anchor(search.problem, range(5))
        nodes = [search.cell(h1._State(anchor, r), 0)[0] for r in range(4)]
        self.assertEqual([n['expected_count'] for n in nodes[:3]], [1, 25, 100])
        self.assertNotEqual(nodes[3]['rule'], 'enumerate')
        self.assertEqual(search.stats['mandatory_subsets'], 26)
        self.assertEqual(search.stats['subsets_enumerated'], 126)

    def test_competing_partition_compares_with_first_anchor_and_preserves_radius_order(self):
        search = s._Search(branch_case(), [0]*10, 0, float('inf'))
        search.baseline()
        anchor = h1._Anchor(search.problem, range(5))
        previous = dict(rule='swap_partition', ub=90,
                        r_cells=[dict(ub=u) for u in (10, 20, 70, 80, 90, None)])
        search.roots[5] = dict(rule='min_of', ub=60, children=[dict(ub=60), previous])
        visits = []

        def cell(state, depth):
            visits.append(state.r)
            return dict(ub=bounds[state.r]), state.r

        with patch.object(search, 'cell', cell):
            bounds = [10, 20, 50, 70, 90, None]
            node, tasks = search.partition(anchor)
            self.assertIs(node, previous)
            self.assertEqual(tasks, [])
            self.assertEqual(visits, [0, 1, 4])
            # A strict improvement can still be above the baseline ceiling.
            bounds[4] = 65
            node, tasks = search.partition(anchor)
            self.assertEqual(node['ub'], 70)
            self.assertEqual([c['ub'] for c in node['r_cells']], bounds)
            self.assertEqual(tasks, list(range(6)))

    def test_forced_combinatorial_updates_match_full_expansion(self):
        data = branch_case()
        for scale in (1, 2**74):
            inputs = tuple(x.astype(object) * scale for x in data[:3]) + data[3:]
            search = s._Search(inputs, [0]*10, 0, float('inf'))
            search.baseline()
            anchor = h1._Anchor(search.problem, range(5))
            for fm, fp in [((0,), ()), ((), (6,)), ((2, 3), (7, 8)), ((1,), (5,))]:
                state = h1._State(anchor, 3, fm=fm, fp=fp)
                base, _ = s._expansions(state)
                self.assertEqual(search._comb_bound(state, 1, base, s._slice(state)),
                                 h1._nonspec(state, *state.expand()))
            self.assertEqual(anchor.value, search.problem.expand(anchor.selected)[0])

    def test_fast_bounds_and_incremental_expansions_after_reduction(self):
        rng = np.random.default_rng(279)

        def check_expansion(actual, expected):
            self.assertEqual(actual[0], expected[0])
            np.testing.assert_array_equal(actual[1], expected[1])
            np.testing.assert_array_equal(actual[2], expected[2])

        def check_state(state, parent=None):
            problem = state.anchor.problem
            base, fixed = s._expansions(state, parent)
            reference = state.expand()
            check_expansion(base, reference)
            check_expansion(fixed, problem.expand(state.zm + state.fp))
            if state.u:
                d_u = s._slice(state)
                with patch.object(h1, '_cubic', return_value=1 << 200):
                    pair = h1._nonspec(state, *reference)
                self.assertEqual(s._pair_triple_fast(state, *base, d_u), pair)
                self.assertEqual(s._pivot(state, pair[1]), h1._pivot(state, pair[1]))
                self.assertEqual(s._pair_triple_fast(state, *base, d_u, check_quad=True),
                                 h1._nonspec(state, *reference))
                self.assertEqual(s._baseline_node_fast(state, d_u, fixed), h1._baseline_node(state))
                np.testing.assert_array_equal(d_u, problem.d[np.ix_(state.u, state.u, state.u)])
            return SimpleNamespace(state=state, base_expansion=base, fixed_expansion=fixed)

        for scale in (1, 2**79 + 1):
            checked, reductions = 0, set()
            for trial in range(24):
                n = int(rng.integers(10, 18))
                k = n // 2
                r = int(rng.integers(1, k))
                c, p, d, w, _ = instance(rng, n, rng.random(), 50)
                if scale > 1:
                    c, p, d = (a.astype(object) * scale for a in (c, p, d))
                # Anchor on the lightest k and vary the slack over the cheapest r-swap.
                weights = sorted(map(int, w))
                budget = sum(weights[:k-r]) + sum(weights[k:k+r]) + (5, 20, 75, 95)[trial % 4]
                problem = h1.v1._Problem(c, p, d, w.tolist(), budget, 100*scale, float('inf'))
                anchor = h1._Anchor(problem, problem.order[:k])
                root, _ = h1._reduce(h1._State(anchor, r))
                parent = check_state(root)
                checked += bool(root.u)
                for free, sides in ((root.um, ('fm', 'zm')), (root.up, ('fp', 'zp'))):
                    if not free:
                        continue
                    pivot = int(rng.choice(free))
                    for side in sides:
                        with self.subTest(scale=scale, trial=trial, side=side):
                            child, steps = h1._reduce(root.fix(**{side: (pivot,)}))
                            reductions.update(key for step in steps for key, value in step.items()
                                              if key.startswith('add_') and value)
                            check_state(child, parent)
                            checked += bool(child.u)
                            check_expansion(parent.base_expansion, problem.expand(root.base))
                            check_expansion(parent.fixed_expansion, problem.expand(root.zm + root.fp))
            self.assertGreaterEqual(checked, 50)
            self.assertEqual(reductions, {'add_f_minus', 'add_z_minus', 'add_f_plus', 'add_z_plus'})

    def test_compact_frontier_and_tied_weight_prices(self):
        rng = np.random.default_rng(237)
        profits = instance(rng, 20, 1., 50)[:3]
        for scale in (1, 100_000, 10**8, 10**13):
            data = tuple(a*scale for a in profits) + (np.arange(20) % 2 + 10, 106)
            search = s._Search(data, [0]*20, 0, float('inf'))
            search.baseline()
            state = h1._State(h1._Anchor(search.problem, range(10)), 4)
            base, fixed = s._expansions(state)
            for side in (0, 1, 1, 0):
                parent = SimpleNamespace(state=state, base_expansion=search._cache(base),
                                         fixed_expansion=search._cache(fixed))
                state = h1._children(state, side, (state.up if side else state.um)[0])[0]
                state, _ = h1._reduce(state)
                base, fixed = s._expansions(state, parent)
                d_u = s._slice(state, search.tensor)
                self.assertEqual(s._pair_triple_fast(state, *base, d_u, check_quad=True),
                                 h1._nonspec(state, *state.expand()))
                self.assertEqual(s._baseline_node_fast(state, d_u, fixed), h1._baseline_node(state))
                frozen = search.spectral(state, 1)
                self.assertEqual(search._global(s._ExpandedState(state, base), 1), frozen)

    def test_conditional_group_sums_match_individual_centers(self):
        rng = np.random.default_rng(913)
        for scale in (1, 2**73):
            data = instance(rng, 15, .7, 50)
            profits = tuple(a.astype(object)*scale for a in data[:3])
            problem = h1.v1._Problem(*profits, [1]*15, 7, 100*scale, float('inf'))
            anchor = h1._Anchor(problem, range(7))
            for r in range(2, 7):
                state = h1._State(anchor, r, fm=(0,), zp=(14,))
                signs = rng.choice([-1, 1], len(state.u)).tolist()
                caps, lams = s._cond_slice_caps(state, signs, lambda *_: 3*scale)
                qm, qp = state.quotas
                ref = set(state.um[:qm] + state.up[:qp])
                for idx, u in enumerate(state.u):
                    minus = tuple(i for i in state.um if i != u)
                    plus = tuple(i for i in state.up if i != u)
                    a = qm - int(u in state.um and u not in ref)
                    b = qp - int(u in state.up and u not in ref)
                    free = minus + plus
                    matrix = signs[idx] * problem.d[u][np.ix_(free, free)]
                    m = len(minus)
                    const, values, den = h1._centered(matrix, (m, len(plus)), (a, b), lams[idx])
                    top = (sum(sorted(values[:m], reverse=True)[:a]) +
                           sum(sorted(values[m:], reverse=True)[:b]))
                    self.assertEqual(caps[idx], Fraction(const + top, den))

    def test_batched_route_b_matches_dfs_for_both_signs_and_complements(self):
        rng = np.random.default_rng(407)
        for n, k in [(24, 6), (24, 18), (30, 18)]:
            data = instance(rng, n, 1., 50)[:3] + (np.ones(n, dtype=int), k)
            search = s._Search(data, [0]*n, 0, float('inf'))
            search.baseline()
            anchor = h1._Anchor(search.problem, range(k))
            state, _ = h1._reduce(h1._State(anchor, min(k, n-k)))
            expected = h1._enumerate(state, lambda *_: None, search.stop)
            size = expected['expected_count']
            self.assertGreater(size, 16_384)
            with patch.object(search, 'enumerate', side_effect=AssertionError('unexpected DFS')):
                self.assertEqual(search._route_b_enum(state, size), expected)
            self.assertEqual(search.stats['route_b_subsets'], size)
            self.assertEqual(search.stats['subsets_enumerated'], size)
            bits = [int(i in search.items) for i in range(n)]
            self.assertEqual(exact_score(*data, bits), expected['ub'])

    def test_batched_two_group_joins_and_subcell_budget(self):
        rng = np.random.default_rng(779)
        for n, k, r, scale in ((20, 10, 4, 1), (19, 8, 5, 1), (20, 10, 6, 1),
                               (16, 8, 3, 1), (16, 8, 5, 2**75)):
            profits = instance(rng, n, .75, 50)[:3]
            if scale > 1:
                profits = tuple(a.astype(object)*scale for a in profits)
            weights = np.arange(n) % 3 + 10
            data = profits + (weights, 11*k)
            search = s._Search(data, [0]*n, 0, float('inf'))
            search.baseline()
            state = h1._State(h1._Anchor(search.problem, range(k)), r)
            expected = h1._enumerate(state, lambda *_: None, search.stop)
            size = expected['expected_count']
            with patch.object(search, 'enumerate', side_effect=AssertionError('unexpected DFS')):
                if n > 16:
                    self.assertGreater(size, 4_000)
                    actual = search._route_b_enum(state, size)
                else:
                    self.assertLessEqual(size, 4_000)
                    with patch.object(s, '_ENUM_TOTAL', 0), \
                            patch.object(s, '_ROUTE_B_ENUM_TOTAL', size - 1), \
                            patch.object(search, '_bound', return_value=({}, None)) as bound:
                        search.cell(state, 1)
                        bound.assert_called_once()
                        self.assertEqual(search.stats['route_b_subsets'], 0)
                    with patch.object(s, '_ROUTE_B_ENUM_TOTAL', size):
                        actual, task = search.cell(state, 1)
                    self.assertIsNone(task)
            self.assertEqual(actual, expected)
            self.assertEqual(search.stats['route_b_subsets'], size)
            bits = [int(i in search.items) for i in range(n)]
            self.assertEqual(exact_score(*data, bits), expected['ub'])

    def test_greedy_completion_repairs_overweight_once(self):
        data = (np.array([1, 20, 3, 4, 8, 50]), np.zeros((6, 6), int), np.zeros((6,)*3, int),
                np.array([10, 16, 20, 14, 18, 24]), 50)
        search = s._Search(data, [0]*6, 0, float('inf'))
        search.baseline()
        state = h1._State(h1._Anchor(search.problem, range(3)), 1)
        base, fixed = s._expansions(state)
        self.assertEqual(search._greedy(state, base[1].tolist()), ([2], [5]))
        search._complete(state, base, fixed, 1)
        self.assertEqual(search.items, {0, 1, 5})
        self.assertEqual(search.best, exact_score(*data, [1, 1, 0, 0, 0, 1]))

    def test_one_slice_lazy_pruning_and_periodic_probes(self):
        data = instance(np.random.default_rng(687), 40, .8, 50)[:3] + (np.ones(40, int), 100)
        search = s._Search(data, [0]*40, 0, float('inf'))
        search.baseline()
        state = h1._State(h1._Anchor(search.problem, range(20)), 5)
        base, fixed = s._expansions(state)
        parent = SimpleNamespace(state=state, prefer_spectral=False, leaf=dict(ub=10**8),
                                 base_expansion=base, fixed_expansion=fixed)
        with patch.object(s, '_slice', wraps=s._slice) as slices, \
                patch.object(s, '_pair_triple_fast', wraps=s._pair_triple_fast) as pair, \
                patch.object(s, '_baseline_node_fast', return_value=dict(ub=10**8)) as baseline, \
                patch.object(h1, '_cubic', return_value=10**8) as cubic:
            for _ in range(16):
                search._bound(state, 5, parent)
            self.assertEqual((slices.call_count, pair.call_count), (1, 16))
            self.assertEqual((baseline.call_count, cubic.call_count), (2, 1))
            self.assertIs(pair.call_args.args[-1], baseline.call_args.args[1])
            search.best = 10**9
            _, task = search._bound(state, 1, parent)
            self.assertIsNone(task)
            self.assertEqual(baseline.call_count, 2)
            self.assertEqual(search.stats['pruned_by_cert']['comb'], 1)

    def test_siblings_reuse_only_quota_compatible_triple_sums(self):
        data = branch_case()
        search = s._Search(data, [0]*10, 0, float('inf'))
        search.baseline()
        root = h1._State(h1._Anchor(search.problem, range(5)), 3)
        for side, pivot in ((0, 2), (1, 7)):
            with patch.object(s, '_slice', wraps=s._slice) as gather:
                for child in h1._children(root, side, pivot):
                    base, _ = s._expansions(child)
                    actual = search._comb_bound(child, 1, base, search._gather(child))
                    self.assertEqual(actual, h1._nonspec(child, *child.expand()))
                self.assertEqual(gather.call_count, 1)

    @patch.object(s, '_ENUM_LIMIT', 1)
    def test_bounded_route_b_falls_through_to_branch(self):
        with patch.object(s, '_ROUTE_B_ENUM_TOTAL', 100):
            t = self.solve_small(branch_case())
        self.assertEqual(t['route_b_subsets'], 100)
        self.assertGreater(t['branch_nodes'], 0)
        t = self.solve_small(branch_case())
        self.assertGreater(t['route_b_subsets'], 100)
        self.assertEqual(t['branch_nodes'], 0)
        self.assertEqual(t['calls_by_cert']['comb'], 0)
        self.assertEqual(t['calls_by_cert']['cond_slice'], 0)

    @patch.object(s, '_ENUM_LIMIT', 0)
    def test_sweep_defers_combinatorial_work_and_children_follow_parent(self):
        search = s._Search(branch_case(), [0]*10, 0, float('inf'))
        search.baseline()
        search.swaps()
        calls = search.stats['calls_by_cert']
        self.assertGreater(calls['spec_global'], 0)
        self.assertEqual((calls['comb'], calls['cond_slice']), (0, 0))
        self.assertTrue(search.heap)
        for _, _, task in search.heap:
            self.assertEqual((task.depth, task.u_comb, task.u_spec), (0, None, task.leaf['ub']))
            self.assertTrue(task.prefer_spectral)
            self.assertFalse(task.comb_done or task.cond_done)

        anchor = h1._Anchor(search.problem, range(5))
        for r, depth, spectral in ((2, 1, False), (2, 4, False), (2, 1, True),
                                   (2, 3, True), (2, 4, True), (3, 4, True)):
            with self.subTest(r=r, depth=depth, spectral=spectral):
                before = calls.copy()
                state = h1._State(anchor, r)
                base, fixed = s._expansions(state)
                parent = SimpleNamespace(prefer_spectral=spectral, leaf=dict(ub=3000),
                                         state=state, base_expansion=base, fixed_expansion=fixed)
                _, child = search._bound(state, depth, parent)
                self.assertTrue(child.comb_done)
                self.assertEqual(calls['spec_global'] - before['spec_global'], int(spectral))
                self.assertEqual(calls['comb'] - before['comb'], int(not spectral or depth == 4))
                self.assertEqual(child.prefer_spectral, spectral and (depth != 4 or r == 2))
        self.assertEqual(search.stats['same_node_summary']['count'], 2)

    @patch.object(s, '_ENUM_LIMIT', 0)
    def test_lazy_comb_prunes_or_requeues_at_inherited_ceiling_and_ties_win(self):
        search = s._Search(branch_case(), [0]*10, 0, float('inf'))
        search.baseline()
        search.best = 1500
        anchor = h1._Anchor(search.problem, range(5))
        tasks = []
        for r, ceiling in ((2, 3000), (3, 2500), (4, 2500)):
            state = h1._State(anchor, r)
            task = s._Task(state, 0, dict(ub=3000), (), (), True, None, 3000, None)
            task.base_expansion, task.fixed_expansion = s._expansions(state)
            search.push(task, (), ceiling)
            tasks.append(task)
        # First root closes. The second improves but still exceeds its
        # inherited ceiling, so the third must get its turn before refinement.
        def combinatorial(state, *args, **kwargs):
            return dict(ub={2: 1500, 3: 2800, 4: 3000}[state.r]), [1]*len(state.u)

        with patch.object(s, '_pair_triple_fast', combinatorial), \
                patch.object(search, 'refine', side_effect=s._Cutoff) as refine:
            with self.assertRaises(s._Cutoff):
                search.branch_and_certify()
        closed, improved, tied = tasks
        self.assertEqual(closed.leaf['ub'], search.best)
        self.assertEqual(search.stats['pruned_by_cert']['comb'], 1)
        self.assertEqual(improved.leaf['ub'], 2800)
        self.assertEqual(improved.pivot, h1._pivot(improved.state, [1]*10))
        self.assertEqual(search.heap[0][0], -2500)
        self.assertIs(search.heap[0][2], improved)
        refine.assert_called_once_with(tied, 2500)
        self.assertTrue(all(t.comb_done and not t.prefer_spectral for t in tasks))
        self.assertEqual([t.u_comb for t in tasks], [1500, 2800, 3000])
        self.assertEqual(search.stats['variants'], dict(quad_residual=3, pair_triple=3))
        self.assertEqual(search.stats['same_node_summary']['ties'], 1)

    def test_multi_layer_route_b_skips_only_once(self):
        profits = instance(np.random.default_rng(119), 20, .25, 50)[:3]
        data = profits + (np.ones(20, dtype=int), 10)
        search = s._Search(data, [0]*20, 0, float('inf'))
        search.baseline()
        state = h1._State(h1._Anchor(search.problem, range(10)), 5)
        node, task = search.cell(state, 0)
        self.assertGreater(sum(r['ub'] > search.best for r in search.roots), 1)
        self.assertEqual(h1._count(state, 300_000, search.stop), 63_504)
        with patch.object(h1, '_count', wraps=h1._count) as count:
            self.assertFalse(search.route_b(task))
            self.assertTrue(task.enum_skipped)
            self.assertFalse(search.route_b(task))
            count.assert_called_once_with(state, 300_000, search.stop)
        self.assertIs(node, task.leaf)
        self.assertTrue(task.needs_conditional(search.best, search.stats))

    def test_conditional_root_and_branch_limits(self):
        search = s._Search(branch_case(), [0]*10, 0, float('inf'))
        stats = search.stats
        state = SimpleNamespace(u=range(55))
        task = s._Task(state, 0, dict(ub=195), (), (), False, 195, 210, 200, comb_done=True)
        stats['calls_by_cert']['cond_slice'] = 1
        stats['cpu_by_cert'].update(comb=70, cond_slice=30)
        self.assertTrue(task.needs_conditional(100, stats))
        state.u = range(56)
        self.assertFalse(task.needs_conditional(100, stats))
        state.u = range(55)
        stats['calls_by_cert']['cond_slice'] = 2
        stats['cpu_by_cert'].update(comb=80, cond_slice=20)
        self.assertFalse(task.needs_conditional(100, stats))
        stats['same_node_summary']['cond_wins'] = 1
        self.assertTrue(task.needs_conditional(100, stats))
        stats['cpu_by_cert']['cond_slice'] = 21
        self.assertFalse(task.needs_conditional(100, stats))

        state.u = range(45)
        task.depth = 4
        stats['cpu_by_cert'].update(comb=85, cond_slice=15)
        self.assertTrue(task.needs_conditional(100, stats))
        self.assertFalse(task.needs_conditional(120, stats))
        task.depth = 3
        self.assertFalse(task.needs_conditional(100, stats))
        task.depth = 8
        state.u = range(46)
        self.assertFalse(task.needs_conditional(100, stats))
        state.u = range(45)
        stats['same_node_summary']['cond_wins'] = 0
        self.assertFalse(task.needs_conditional(100, stats))
        stats['calls_by_cert']['cond_slice'] = 1
        self.assertTrue(task.needs_conditional(100, stats))
        stats['cpu_by_cert']['cond_slice'] = 16
        self.assertFalse(task.needs_conditional(100, stats))
        state.u = range(80)
        stats['calls_by_cert']['cond_slice'] = 2
        task.prefer_spectral = True
        self.assertTrue(task.needs_conditional(120, stats))
        task.cond_done = True
        self.assertFalse(task.needs_conditional(100, stats))

    @patch.object(s, '_ENUM_LIMIT', 0)
    def test_cutoff_between_children_keeps_live_parent(self):
        original = s._Search.cell
        visits = []

        def interrupt(search, state, depth, parent=None):
            if depth:
                visits.append(depth)
                if len(visits) == 2:
                    raise s._Cutoff
            return original(search, state, depth, parent)

        with patch.object(s._Search, 'cell', interrupt):
            t = self.solve_small(branch_case(), closed=False)
        self.assertEqual(visits, [1, 1])
        self.assertEqual(t['branch_nodes'], 0)
        self.assertNotIn('branch', t['final_rule_counts'])
        t = self.solve_small(branch_case(), seconds=0, closed=False)
        self.assertEqual(t['final_rule_counts'], {'trivial_k': 6})

    def test_replace_never_clears_live_dict(self):
        class LiveLeaf(dict):
            def clear(self):
                raise AssertionError('live proof was empty')

        old = LiveLeaf(rule='nonspec_topsum', ub=42, mode='pair_triple')
        parent = dict(rule='reduce', ub=42, child=old)
        task = s._Task(None, 0, old, (parent,), (), False, 42, None, None)
        new = dict(rule='enumerate', ub=32, expected_count=1)
        s._Search.replace(task, new)
        self.assertIs(task.leaf, parent['child'])
        self.assertEqual(old, new)
        self.assertEqual(parent['ub'], 32)

    @patch.object(s, '_ENUM_LIMIT', 0)
    def test_zero_subprocesses(self):
        launches = []
        active = True

        def audit(event, args):
            if active and event in ('subprocess.Popen', 'os.system', 'os.posix_spawn',
                                    'os.spawn', 'os.exec', 'os.fork', 'os.forkpty'):
                launches.append(event)

        sys.addaudithook(audit)
        try:
            self.solve_small(branch_case())
        finally:
            active = False
        self.assertEqual(launches, [])

    def test_standalone_snapshot_uses_canonical_int64_for_file_replay(self):
        c, p, d, w, b = asymmetric_case()
        source = self.path.with_name('case.npz')
        np.savez(source, C=c, P=p, D=d, W=w, B=np.int64(b))
        digest = sha256(source.read_bytes()).hexdigest()
        for dtype in (np.int32, object, list):
            with self.subTest(dtype=dtype):
                data = [a.tolist() if dtype is list else a.astype(dtype) for a in (c, p, d, w)]
                result = s.solve_s(*data, np.int32(b) if dtype is np.int32 else b,
                                   deadline=process_time()+5, warm_bits=[0]*9, warm_score=0,
                                   proof_path=self.path)
                self.check_replay(result, verify_proof_v2(source, digest, self.path))

    def test_n80_deadline_size_and_authenticated_replay(self):
        for density in (25, 100):
            with self.subTest(density=density):
                data = frontier_case(density)
                bits = [1]*26 + [0]*54
                score = exact_score(*data, bits)
                snapshot = BytesIO()
                # Use a different field order from the standalone fallback
                # to prove the original source digest takes precedence.
                np.savez(snapshot, **dict(zip('BWDPC', reversed(data))))
                blob = snapshot.getvalue()
                digest = sha256(blob).hexdigest()
                deadline = process_time() + 5
                result = s.solve_s(*data, deadline=deadline, warm_bits=bits,
                                   warm_score=score, proof_path=self.path, npz_sha256=digest)
                self.assertLess(process_time(), deadline)
                self.assertLess(self.path.stat().st_size, 1_000_000)
                replay = verify_proof_v2(blob, digest, self.path)
                self.check_replay(result, replay)
                t = result['telemetry']
                for family in ('comb', 'spec_global', 'cond_slice'):
                    self.assertGreater(t['calls_by_cert'][family], 0)
                    self.assertGreater(t['cpu_by_cert'][family], 0)
                self.assertGreater(t['cond_slice_checks'], 0)
                self.assertGreater(replay['rule_counts'].get('nonspec_topsum', 0), 0)
                self.assertGreater(replay['slice_mode_counts'].get('cond_dual_group', 0), 0)


if __name__ == '__main__':
    unittest.main()
