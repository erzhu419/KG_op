"""Independent proof fixtures built from increasing-index CKP monomials."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import gzip
import hashlib
from io import BytesIO, StringIO
from itertools import accumulate, combinations
import json
from math import comb
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from ckp_stage2 import verifier as v


def instance(weights=(10,) * 6, capacity=30, *, c=2, p=3, d=6):
    n = len(weights)
    C = np.full(n, c, dtype=np.int64)
    P = np.triu(np.full((n, n), p, dtype=np.int64), 1)
    D = np.zeros((n, n, n), dtype=np.int64)
    for triple in combinations(range(n), 3):
        D[triple] = d
    return C, P, D, np.array(weights, dtype=np.int64), capacity


def score(data, items):
    return sum(int(a[key]) for t, a in enumerate(data[:3], 1)
               for key in combinations(sorted(items), t))


def archive(data, **overrides):
    stream = BytesIO()
    arrays = dict(zip('CPDWB', data))
    arrays.update(overrides)
    np.savez(stream, **arrays)
    blob = stream.getvalue()
    return blob, hashlib.sha256(blob).hexdigest()


def proof(data, roots=None, incumbent=()):
    *profits, w, capacity = data
    k_max = sum(total <= capacity for total in accumulate(sorted(map(int, w))))
    entries = []
    for k in range(k_max + 1):
        ub = sum(comb(k, t) * int(a.max()) for t, a in enumerate(profits, 1))
        node = (roots or {}).get(k, dict(rule='trivial_k', ub=ub))
        entries.append(dict(k=k, ub=node['ub'], node=node))
    return dict(schema='ckp_stage2_proof_v1', arm='C11', case_key='',
                npz_sha256='0' * 64, n=len(w), k_max=k_max,
                incumbent_bits=[int(i in incumbent) for i in range(len(w))],
                incumbent_score=score(data, incumbent),
                certified_upper=max(row['ub'] for row in entries), k_proofs=entries)


def enum(ub, count):
    return dict(rule='enumerate', ub=ub, expected_count=count)


def partition(anchor, *cells):
    return dict(rule='swap_partition', anchor=anchor, r_cells=list(cells),
                ub=max(cell['ub'] for cell in cells if cell['ub'] is not None))


def branch(side, pivot, yes, no):
    return dict(rule='branch', side=side, pivot=pivot, yes=yes, no=no,
                ub=max(c['ub'] for c in (yes, no) if c['ub'] is not None))


def cell_proof(node, *, asymmetric=False):
    """Embed a distance-two leaf in a full proof on the uniform six-item case."""
    if asymmetric:
        node = branch('minus', 0, node, enum(21, 3))
    root = partition([0, 1, 2], enum(21, 1), enum(21, 9), node, enum(21, 1))
    result = proof(instance(), {3: root}, (0, 1, 2))
    result['global_slice_caps'] = [[24, 24] for _ in range(6)]
    return result


def shifted(mode, *, asymmetric=False, full=False):
    # M has off-diagonals of form t_i + t_j. Its quadratic form on
    # group-centered directions equals sum(-2*t_i*z_i**2). Add one unit
    # to that diagonal to allow for the rounded Cholesky proposal.
    if asymmetric and not full:
        theta = [-26, -14, -38, -38, -50]
    else:
        theta = [-38, -38, -26, -50, -50, -62][int(asymmetric):]
    # Exhausting the 9 (or 6) choices gives maxima in sixths of 484/3
    # (or 1495/6 at the re-expanded center), for dual-group slices.
    # With cap 2*r*24 the maxima are 1156/3 and 2311/6 at the anchor.
    ub = (48 if asymmetric else 47) if mode == 'dual_group' else 85
    node = dict(rule='dual_group_spectral', ub=ub, slice_mode=mode, theta=theta,
                variant='full_a_shifted_slice' if full else 'reexpanded_shifted_slice',
                b_drops=[1] if asymmetric else [0, 1], b_adds=[3, 4])
    if mode != 'global':
        node['slice_lams'] = [24] * len(theta)
    return node


class ProofTests(unittest.TestCase):
    def rejected(self, data, cert, **options):
        with self.assertRaises(v.ProofVerificationError):
            v.verify_proof_arrays(*data, cert, **options)

    def tight(self, data, cert, node):
        """Check the proposed leaf bound independently of a looser ancestor."""
        result = v.verify_proof_arrays(*data, cert)
        self.assertTrue(result['valid'])
        node['ub'] -= 1
        self.rejected(data, cert)
        node['ub'] += 1
        return result

    def test_plain_gzip_cli_and_raw_hash_binding(self):
        data = instance()
        cert = proof(data, incumbent=(0, 1, 2))
        blob, sha = archive(data)
        cert.update(npz_sha256=sha, case_key='100_6_1')
        self.assertEqual(v.verify_proof_arrays(*data, cert)['case_key'], '100_6_1')
        payload = json.dumps(cert).encode('utf-8')
        paths = {Path('case.npz'): blob, Path('proof.json'): payload,
                 Path('proof.json.gz'): gzip.compress(payload)}
        # Keep both the synthetic canonical archive and the proof in memory.
        with patch.object(Path, 'read_bytes', lambda path: paths[path]):
            for name in ('proof.json', 'proof.json.gz'):
                raw_hash = hashlib.sha256(paths[Path(name)]).hexdigest()
                result = v.verify_proof('case.npz', sha, Path(name), expected_proof_sha256=raw_hash)
                with self.assertRaisesRegex(v.ProofVerificationError, 'wrong proof hash'):
                    v.verify_proof('case.npz', sha, Path(name), expected_proof_sha256='0'*64)
                self.assertEqual(result, dict(
                    valid=True, schema=cert['schema'], arm='C11', case_key='100_6_1',
                    npz_sha256=sha,
                    n=6, k_max=3, incumbent_score=21, certified_upper=21,
                    certified_closed=True, nodes_checked=4, spectral_checks=0,
                    slice_checks=0, subsets_enumerated=0))
                with redirect_stdout(StringIO()) as output:
                    self.assertEqual(v.main(['case.npz', sha, name]), 0)
                self.assertEqual(json.loads(output.getvalue()), result)
        wrong = '1' * 64
        for raw, expected, claimed in ((blob, sha, wrong), (blob, wrong, sha),
                                       (blob + b'x', sha, sha), (blob, None, wrong)):
            with self.subTest(expected=expected, claimed=claimed):
                with self.assertRaises(v.ProofVerificationError):
                    v.verify_proof(raw, expected, dict(cert, npz_sha256=claimed))

    def test_canonical_archive_and_standalone_metadata(self):
        data = instance()
        cert = proof(data)
        blob, sha = archive(data)
        cert['npz_sha256'] = sha
        self.assertTrue(v.verify_proof(BytesIO(blob), sha, cert)['valid'])
        for key in ('50_6_1', '100_5_1'):
            with self.assertRaises(v.ProofVerificationError):
                v.verify_proof(blob, sha, dict(cert, case_key=key))
        for weight in (9, 51):
            invalid = instance([weight]*6, 3*weight)
            raw, digest = archive(invalid)
            with self.assertRaises(v.ProofVerificationError):
                v.verify_proof(raw, digest, dict(proof(invalid), npz_sha256=digest))
        with patch.object(Path, 'read_bytes', return_value=blob), redirect_stderr(StringIO()):
            self.assertEqual(v.main(['case.npz', '0'*64, 'proof.json']), 1)

    def test_malformed_archives_and_proofs(self):
        data = instance()
        cert = proof(data)
        c, p, d, w, _ = data
        for changes in (dict(extra=w), dict(C=c.astype(float)), dict(C=c[:-1]),
                        dict(P=p.T), dict(D=d.swapaxes(1, 2)), dict(B=np.array([30]))):
            with self.subTest(field=list(changes)):
                blob, sha = archive(data, **changes)
                with self.assertRaises(v.ProofVerificationError):
                    v.verify_proof(blob, sha, dict(cert, npz_sha256=sha))
        blob, sha = archive(data)
        cert.update(npz_sha256=sha)
        payload = json.dumps(cert).encode('utf-8')
        for name, raw in [('x.json.gz', gzip.compress(payload)[:-3]),
                          ('x.json', b'{"n":6,' + payload[1:]),
                          ('x.json', b'{"extra":NaN,' + payload[1:])]:
            with patch.object(Path, 'read_bytes', return_value=raw):
                with self.assertRaises(v.ProofVerificationError):
                    v.verify_proof(blob, sha, name)

    def test_enumeration_against_direct_monomials_and_global_limit(self):
        rng = np.random.default_rng(451)
        for capacity in (0, 42, 93, 500):
            data = instance([18, 11, 25, 13, 10, 26, 12], capacity)
            for a in data[:3]:
                a[a != 0] = rng.integers(1, 100, np.count_nonzero(a))
            roots, total = {}, 0
            for k in range(8):
                values = [score(data, ids) for ids in combinations(range(7), k)
                          if sum(int(data[3][i]) for i in ids) <= capacity]
                if values:
                    roots[k] = dict(rule='enumerate_k', ub=max(values),
                                    expected_count=len(values))
                    total += len(values)
            cert = proof(data, roots)
            result = v.verify_proof_arrays(*data, cert, max_enum_total=total)
            self.assertEqual(result['subsets_enumerated'], total)
            self.rejected(data, cert, max_enum_total=total-1)
            roots[0]['expected_count'] = 0
            self.rejected(data, cert)

    def test_swap_enumeration_with_unequal_weights_and_complements(self):
        data = instance([18, 11, 25, 13, 10, 26, 12, 17], 63)
        rng = np.random.default_rng(452)
        for a in data[:3]:
            a[a != 0] = rng.integers(1, 100, np.count_nonzero(a))
        anchor = [3, 0, 5, 2]
        cells = [[] for _ in range(5)]
        for ids in combinations(range(8), 4):
            if sum(int(data[3][i]) for i in ids) <= 63:
                cells[len(set(anchor).difference(ids))].append(score(data, ids))
        root = partition(anchor, *(enum(max(row, default=None), len(row)) for row in cells))
        cert = proof(data, {0: dict(rule='enumerate_k', ub=0), 4: root})
        result = self.tight(data, cert, root['r_cells'][2])
        total = sum(map(len, cells)) + 1
        self.assertEqual(result['subsets_enumerated'], total)
        self.rejected(data, cert, max_enum_total=total-1)

    def test_large_integer_score_and_baseline(self):
        large = 2**62 + 17
        data = instance(c=large, p=large, d=large)
        self.assertEqual(v.exact_score_independent(*data, [1, 1, 1, 0, 0, 0]), 7*large)
        for rule in ('enumerate_k', 'baseline_k', 'trivial_k'):
            node = dict(rule=rule, ub=7*large)
            self.tight(data, proof(data, {3: node}, (0, 1, 2)), node)

    def test_object_coefficients_with_large_alpha_and_diagonal(self):
        factor = 2**98 + 1
        base = instance()
        data = tuple(a.astype(object)*factor for a in base[:3]) + base[3:]
        optimum = 21*factor
        # On the zero-sum space H induces exactly diag(-9,-9,-9,-21,-21,-21)
        # times factor. One extra unit on each moved item costs 4/2 = 2.
        spec = dict(rule='dual_group_spectral', variant='residual_alpha',
                    space='global_zero_sum', alpha=[-10*factor]*3 + [10*factor]*3,
                    theta=[1-9*factor]*3 + [1-21*factor]*3, ub=optimum+2)
        rows = dict(rule='nonspec_topsum', mode='pair_triple', ub=optimum)
        for leaf in (spec, rows):
            root = partition([0, 1, 2], enum(optimum, 1), enum(optimum, 9), leaf,
                             enum(optimum, 1))
            self.tight(data, proof(data, {3: root}, (0, 1, 2)), leaf)

    def test_pair_conditioned_baseline_and_root_min_of(self):
        data = instance([10, 10, 10, 10, 30], 35, c=0, p=0, d=0)
        data[0][:] = [1, 2, 3, 4, 23]
        data[2][0, 1, 2], data[2][2, 3, 4] = 12, 6
        # Conditioned rows in original units are [5,6,7,6,25].
        # Fractional heavy-item gain gives floor(19 + 19/4).
        base = dict(rule='baseline_k', ub=23)
        other = dict(rule='enumerate_k', ub=18, expected_count=4)
        node = dict(rule='min_of', ub=18, children=[other, base])
        cert = proof(data, {3: node})
        self.tight(data, cert, base)  # Even the looser sibling must verify.
        self.tight(data, cert, node)
        node['children'] = []
        self.rejected(data, cert)

    def test_baseline_node_with_fixed_ones(self):
        data = instance()
        data[0][0] = 100
        leaf = dict(rule='baseline_node', ub=21)
        nested = branch('plus', 3, leaf, enum(21, 2))
        cell = branch('minus', 0, nested, enum(119, 3))
        root = partition([0, 1, 2], enum(119, 1), enum(119, 9), cell, enum(21, 1))
        self.tight(data, proof(data, {3: root}), leaf)

    def test_reductions_and_infeasible_cells(self):
        data = instance([50, 10, 10, 50], 50)
        impossible = dict(rule='infeasible', ub=None)
        leaf = enum(7, 1)
        reduced = dict(rule='reduce', ub=7, add_f_minus=[0], add_z_minus=[1],
                       add_f_plus=[2], add_z_plus=[3], child=leaf)
        root = partition([0, 1], impossible, reduced, impossible)
        cert = proof(data, {2: root}, (1, 2))
        result = self.tight(data, cert, leaf)
        self.assertEqual(result['subsets_enumerated'], 1)
        for field, value in [('add_f_minus', [1]), ('add_z_plus', [3, 3]),
                             ('add_f_plus', [0]), ('child', enum(7, 2))]:
            root['r_cells'][1] = dict(reduced, **{field: value})
            self.rejected(data, cert)
        # At equality with the available slack the more expensive completion
        # is still feasible, so forcing even the cheapest drop is unsound.
        data = instance([50, 10, 10, 50], 60)
        reduced.update(add_z_minus=[], add_f_plus=[], add_z_plus=[],
                       child=dict(rule='enumerate', ub=7))
        root = partition([0, 1], enum(7, 1), reduced, enum(7, 1))
        self.rejected(data, proof(data, {2: root}))

    def test_weight_dp_explicit_fraction_and_exact_dual(self):
        for scale, price, ub in [(1, None, 0), (1, 21, 52), (5, None, 50)]:
            data = instance([10*scale]*3 + [30*scale], 30*scale, c=0, p=0, d=0)
            data[0][3] = 100
            quad = dict(rule='nonspec_topsum', mode='quad_residual', ub=ub)
            spec = dict(rule='dual_group_spectral', variant='reexpanded_shifted_slice',
                        b_drops=[0], b_adds=[2], theta=0, slice_mode='dual_group',
                        slice_lams=[0]*4, ub=ub)
            for leaf, factor in ((quad, 1), (spec, 3)):
                if price is not None:
                    leaf['dual_lambda'] = [factor*price, 2]
                root = partition([0, 1], enum(0, 1), leaf, dict(rule='infeasible', ub=None))
                self.tight(data, proof(data, {2: root}), leaf)

    def test_residual_alpha_and_signed_row_modes(self):
        # The two mixed types of triples cancel a nonzero linear alpha shift.
        alpha = [-(2**80)]*3 + [2**80]*3
        for space, ub in [('global_zero_sum', 23), ('dual_group', 21)]:
            node = dict(rule='dual_group_spectral', variant='residual_alpha',
                        space=space, theta=[-8]*3 + [-20]*3, alpha=alpha, ub=ub)
            self.tight(instance(), cell_proof(node), node)
        for mode in ('quad_residual', 'pair_triple', 'min_both'):
            node = dict(rule='nonspec_topsum', mode=mode, ub=21)
            if mode == 'quad_residual':
                node['alpha'] = alpha
            self.tight(instance(), cell_proof(node), node)
        node = dict(rule='nonspec_topsum', mode='quad_residual', alpha=alpha, ub=1000)
        self.rejected(instance(), cell_proof(node, asymmetric=True))

    def test_shifted_slices_and_fixed_drop(self):
        for asymmetric in (False, True):
            for full in (False, True):
                for mode in ('dual_group', 'active_zero_sum', 'global'):
                    with self.subTest(asymmetric=asymmetric, full=full, mode=mode):
                        node = shifted(mode, asymmetric=asymmetric, full=full)
                        cert = cell_proof(node, asymmetric=asymmetric)
                        if ((full and mode == 'dual_group') or
                                (asymmetric and not full and mode != 'dual_group')):
                            self.rejected(instance(), cert)
                        else:
                            self.tight(instance(), cert, node)

    def test_arm_policy_applies_to_every_min_of_child(self):
        residual = dict(rule='dual_group_spectral', variant='residual_alpha',
                        space='dual_group', theta=[-8]*3 + [-20]*3, ub=21)
        split = branch('minus', 0, enum(21, 6), enum(21, 3))
        for leaf, forbidden in [(residual, ('C7',)), (shifted('global'), ('C7',)),
                                (shifted('active_zero_sum'), ('C7', 'C12')),
                                (shifted('dual_group'), ('C7', 'C12')),
                                (split, ('C13',))]:
            # The first child suffices to close the cell. The second must
            # still comply with the claimed arm's policy.
            cert = cell_proof(dict(rule='min_of', ub=21, children=[enum(21, 9), leaf]))
            for arm in ('C7', 'C11', 'C12', 'C13'):
                with self.subTest(arm=arm, leaf=leaf):
                    cert['arm'] = arm
                    if arm in forbidden:
                        with self.assertRaisesRegex(v.ProofVerificationError, arm):
                            v.verify_proof_arrays(*instance(), cert)
                    else:
                        self.assertTrue(v.verify_proof_arrays(*instance(), cert)['valid'])

    def test_fixed_addition_with_two_drops_and_one_add_left(self):
        # With item 3 forced, free coordinates are [0,1,2,4,5].
        # The dual-group caps lose 116 sixths and centering loses 7/6
        # sixths. The bound is 21 + floor((116 + 7/6)/6).
        for mode, theta, ub in [('dual_group', [-50, -50, -38, -62, -74], 40),
                                ('global', [-38, -38, -26, -50, -62], 85)]:
            leaf = shifted(mode, asymmetric=True, full=mode == 'global')
            leaf.update(b_drops=[0, 1], b_adds=[4], theta=theta, ub=ub)
            node = branch('plus', 3, leaf, enum(21, 3))
            self.tight(instance(), cell_proof(node), leaf)

    def test_shifted_fractional_price_with_negative_slack(self):
        # Force an addition. The remaining move costs exactly -10, matching
        # the signed slack, so the dual penalty must cancel for any price.
        for price in (None, [11, 3], [2**95 + 3, 7]):
            leaf = shifted('dual_group', asymmetric=True)
            leaf.update(b_drops=[0, 1], b_adds=[4], theta=[-50, -50, -38, -62, -74], ub=40)
            if price is not None:
                leaf['dual_lambda'] = price
            node = branch('plus', 3, leaf, enum(21, 3))
            self.tight(instance(), cell_proof(node), leaf)

    def test_asymmetric_direction_cannot_use_zero_sum_caps(self):
        # For M=J-I the zero-sum eigenvalue is -1, yet this legal direction
        # gives -2 > -3. Scaling by 6 retains a gap even with one unit of
        # headroom on the projected factorization.
        M = np.ones((3, 3), dtype=np.int64) - np.eye(3, dtype=np.int64)
        d = np.array([-1, 1, 1])
        self.assertEqual(d @ M @ d, -2)
        self.assertTrue(v._verify_block_psd(6*M, -5, [3]))
        self.assertGreater(d @ (6*M) @ d, -5 * (d @ d))
        data = instance([10]*5, 20, c=0, p=2, d=0)
        # Dropping item 0 fixes q_minus=1, q_plus=2. On the free support
        # M_UU=6(J-I) and the drop group has no centered coordinates.
        node = dict(rule='dual_group_spectral', variant='reexpanded_shifted_slice',
                    b_drops=[1], b_adds=[2, 3], theta=-5, slice_mode='dual_group',
                    slice_lams=[0]*4, ub=2)
        split = branch('minus', 0, node, dict(rule='infeasible', ub=None))
        root = partition([0, 1], enum(2, 1), enum(2, 6), split)
        cert = proof(data, {2: root})
        cert['global_slice_caps'] = [[0, 0]]*5
        self.tight(data, cert, node)
        for mode in ('global', 'active_zero_sum'):
            node['slice_mode'] = mode
            self.rejected(data, cert)

    def test_negative_slice_caps_must_be_kept(self):
        # The two signs give caps -4/3 and 100/3. Clamping either
        # negative credit to zero would raise the integer bound to 32.
        node = shifted('dual_group')
        node.update(slice_lams=[3, 3, 9, 9, 9, 3], ub=31)
        self.tight(instance(), cell_proof(node), node)

    def test_lazy_global_caps_and_local_cache_keys(self):
        for mode in ('global', 'dual_group'):
            first = shifted(mode)
            second = deepcopy(first)
            node = dict(rule='min_of', ub=first['ub'], children=[first, second])
            cert = cell_proof(node)
            if mode == 'global':
                cert['global_slice_caps'][0][1] = -100  # Unused sign.
            result = v.verify_proof_arrays(*instance(), cert)
            self.assertEqual(result['slice_checks'], 6)
            if mode == 'global':
                cert['global_slice_caps'][0][0] = -100
            else:
                second['slice_lams'][0] = -100
            self.rejected(instance(), cert)

    def test_psd_proposals_are_untrusted(self):
        M = np.full((5, 5), -50, dtype=np.int64)
        M[:2, :2] = M[2:, 2:] = 6
        np.fill_diagonal(M, 0)
        self.assertTrue(v._verify_block_psd(M, -5, [2, 3]))
        self.assertFalse(v._verify_block_psd(M, -5, [5]))
        huge = 2**100
        self.assertTrue(v._verify_block_psd(M.astype(object)*huge, 200*huge, [5]))
        # The large rank-one term vanishes only after projection. Integer
        # object arithmetic must preserve the remaining six-unit diagonal.
        large = np.full((5, 5), huge, dtype=object)
        np.fill_diagonal(large, huge-6)
        self.assertTrue(v._verify_block_psd(large, -5, [2, 3]))
        self.assertFalse(v._verify_block_psd(large, -7, [2, 3]))
        for value in (np.nan, 1e100, 0):
            with patch.object(np.linalg, 'cholesky', return_value=np.full((4, 4), value)):
                self.assertFalse(v._verify_block_psd(M, -5, [5]))

    def test_theta_lowered_one_unit(self):
        data = instance(c=0, p=0, d=0)
        leaf = shifted('dual_group')
        leaf.update(theta=[0]*6, slice_lams=[0]*6, ub=0)
        root = partition([0, 1, 2], enum(0, 1), enum(0, 9), leaf, enum(0, 1))
        cert = proof(data, {3: root})
        self.assertTrue(v.verify_proof_arrays(*data, cert)['certified_closed'])
        leaf['theta'][0] -= 1
        self.rejected(data, cert)

    def test_tamper_header_and_cardinality_coverage(self):
        data = instance()
        cert = proof(data, incumbent=(0, 1, 2))
        entries = cert['k_proofs']
        for field, value in [
                ('schema', 'v2'), ('n', 7), ('npz_sha256', 'z'*64), ('npz_sha256', ''),
                ('incumbent_bits', [1]*6), ('incumbent_bits', [True, 1, 1, 0, 0, 0]),
                ('incumbent_score', 20), ('certified_upper', 20), ('k_max', 2),
                ('k_proofs', entries[::-1]), ('k_proofs', entries[:-1]),
                ('k_proofs', [dict(entries[0], ub=None)] + entries[1:])]:
            with self.subTest(field=field, value=value):
                self.rejected(data, dict(cert, **{field: value}))
        # The shortened list is internally consistent, but k=3 still fits.
        self.rejected(data, dict(cert, k_max=2, k_proofs=entries[:-1]))
        self.rejected(data, dict(proof(data), certified_upper=20))

    def test_tamper_tree(self):
        data = instance()
        valid = cell_proof(shifted('dual_group', asymmetric=True), asymmetric=True)
        for target, key, value in [
                ('root', 'anchor', [0, 0, 2]), ('root', 'r_cells', None),
                ('branch', 'no', None), ('branch', 'yes', None),
                ('branch', 'side', 'inside'), ('branch', 'pivot', 3),
                ('leaf', 'rule', 'unknown'), ('leaf', 'rule', 'trivial_k'),
                ('leaf', 'b_drops', [0]), ('leaf', 'b_adds', [4, 4]),
                ('leaf', 'theta', [1]), ('leaf', 'dual_lambda', [-1, 1]),
                ('leaf', 'dual_lambda', [0, 0]), ('leaf', 'slice_mode', 'bogus')]:
            with self.subTest(target=target, key=key, value=value):
                cert = deepcopy(valid)
                root = cert['k_proofs'][3]['node']
                split = root['r_cells'][2]
                obj = dict(root=root, branch=split, leaf=split['yes'])[target]
                if key == 'r_cells':
                    obj[key].pop()
                elif value is None:
                    del obj[key]
                else:
                    obj[key] = value
                self.rejected(data, cert)


if __name__ == '__main__':
    unittest.main()
