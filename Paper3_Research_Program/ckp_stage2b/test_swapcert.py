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

    @patch.object(s, '_ENUM_LIMIT', 1)
    def test_bounded_route_b_falls_through_to_branch(self):
        with patch.object(s, '_ROUTE_B_ENUM_TOTAL', 100):
            t = self.solve_small(branch_case())
        self.assertEqual(t['route_b_subsets'], 100)
        self.assertGreater(t['branch_nodes'], 0)
        t = self.solve_small(branch_case())
        self.assertGreater(t['route_b_subsets'], 100)
        self.assertEqual(t['branch_nodes'], 0)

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
        self.assertTrue(task.needs_conditional(search.best))

    def test_stall_requires_small_support_and_third_level(self):
        search = s._Search(branch_case(), [0]*10, 0, float('inf'))
        search.baseline()
        state = h1._State(h1._Anchor(search.problem, range(5)), 2)
        task = s._Task(state, 3, dict(ub=195), (), (), False, 195, None, 200)
        self.assertTrue(task.needs_conditional(100))
        self.assertFalse(task.needs_conditional(120))
        task.depth = 2
        self.assertFalse(task.needs_conditional(100))
        task.depth = 3
        large = s._Search(frontier_case(25), [0]*80, 0, float('inf'))
        large.baseline()
        task.state = h1._State(h1._Anchor(large.problem, range(26)), 2)
        self.assertFalse(task.needs_conditional(100))
        task.prefer_spectral = True
        self.assertTrue(task.needs_conditional(100))
        task.cond_done = True
        self.assertFalse(task.needs_conditional(100))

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
