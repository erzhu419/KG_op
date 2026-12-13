"""Independent proof fixtures and exhaustive checks for Stage-2b replay."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from fractions import Fraction
import gzip
import hashlib
from io import BytesIO, StringIO
from itertools import accumulate, combinations
import json
from math import comb
from pathlib import Path
from random import Random
import unittest
from unittest.mock import patch

import numpy as np

from ckp_stage2 import verifier as frozen
from ckp_stage2b import verifier_v2 as v


V1 = 'ckp_stage2_proof_v1'
V2 = 'ckp_stage2_proof_v2'
ARMS = ('C7', 'C11', 'C12', 'C13', 'S')


def instance(n=6, k=3):
    c = np.full(n, 2, dtype=np.int64)
    p = np.triu(np.full((n, n), 3, dtype=np.int64), 1)
    d = np.zeros((n, n, n), dtype=np.int64)
    for triple in combinations(range(n), 3):
        d[triple] = 6
    return c, p, d, np.full(n, 10, dtype=np.int64), 10*k


def score(data, items):
    return sum(int(a[key]) for degree, a in enumerate(data[:3], 1)
               for key in combinations(sorted(items), degree))


def trivial(data, k):
    return sum(comb(k, degree) * int(a.max()) for degree, a in enumerate(data[:3], 1))


def proof(data, roots, incumbent=()):
    n = len(data[3])
    k_max = sum(w <= data[4] for w in accumulate(sorted(map(int, data[3]))))
    entries = []
    for k in range(k_max + 1):
        node = roots.get(k, dict(rule='trivial_k', ub=trivial(data, k)))
        entries.append(dict(k=k, ub=node['ub'], node=node))
    return dict(schema=V2, arm='S', case_key='', npz_sha256='0'*64, n=n, k_max=k_max,
                incumbent_bits=[int(i in incumbent) for i in range(n)],
                incumbent_score=score(data, incumbent), k_proofs=entries,
                certified_upper=max(entry['ub'] for entry in entries))


def partition(anchor, cells):
    return dict(rule='swap_partition', anchor=sorted(anchor), r_cells=cells,
                ub=max(c['ub'] for c in cells if c['ub'] is not None))


def shifted(mode='cond_dual_group'):
    node = dict(rule='dual_group_spectral', variant='reexpanded_shifted_slice',
                slice_mode=mode, b_drops=[0, 1], b_adds=[3, 4], theta=200,
                ub=90 if mode == 'cond_dual_group' else 150)
    if mode != 'global':
        node['slice_lams'] = [24]*6
    return node


def alternatives(*leaves):
    """An exact first child closes r=2. All remaining children must still replay."""
    cells = [dict(rule='enumerate', ub=21, expected_count=count) for count in (1, 9, 9, 1)]
    cells[2] = dict(rule='min_of', ub=21, children=[cells[2], *leaves])
    cert = proof(instance(), {3: partition(range(3), cells)}, range(3))
    cert['global_slice_caps'] = [[24, 24] for _ in range(6)]
    return cert


class ReplayTests(unittest.TestCase):
    def test_c7_relabeling(self):
        cert = alternatives(dict(rule='nonspec_topsum', mode='min_both', ub=21))
        cert.update(arm='C7', schema=V1)
        for arm in ('C7', 'S'):
            result = v.verify_proof_arrays_v2(*instance(), dict(cert, arm=arm))
            self.assertEqual(result['rule_counts']['nonspec_topsum'], 1)
        for arm in ('C11', 'C12', 'C13', 'RANDOM'):
            with self.subTest(arm=arm), self.assertRaisesRegex(v.ProofVerificationError, arm):
                v.verify_proof_arrays_v2(*instance(), dict(cert, arm=arm))

    def test_every_arm_and_mechanism_in_nested_children(self):
        split = dict(rule='branch', side='minus', pivot=0, ub=21,
                     yes=dict(rule='enumerate', ub=21, expected_count=6),
                     no=dict(rule='enumerate', ub=21, expected_count=3))
        residual = dict(rule='dual_group_spectral', variant='residual_alpha',
                        space='dual_group', theta=[-8]*3 + [-20]*3, ub=21)
        for leaf, allowed in [
                (dict(rule='nonspec_topsum', mode='pair_triple', ub=21), ('C7', 'S')),
                (split, ('C7', 'C11', 'C12', 'S')),
                (residual, ('C11', 'C12', 'C13', 'S')),
                (shifted('global'), ('C11', 'C12', 'C13', 'S')),
                (shifted('active_zero_sum'), ('C11', 'C13', 'S')),
                (shifted('dual_group'), ('C11', 'C13', 'S')),
                (shifted(), ('S',))]:
            for arm in ARMS:
                with self.subTest(arm=arm, leaf=leaf):
                    cert = alternatives(leaf)
                    cert.update(arm=arm, schema=V2 if arm == 'S' else V1)
                    if arm in allowed:
                        self.assertTrue(v.verify_proof_arrays_v2(*instance(), cert)['valid'])
                    else:
                        with self.assertRaisesRegex(v.ProofVerificationError, arm):
                            v.verify_proof_arrays_v2(*instance(), cert)

    def test_schema_and_slice_context(self):
        cert = alternatives()
        for change in [dict(schema='v3'), dict(arm='C11'), dict(arm='UNKNOWN', schema=V1),
                       dict(arm=None), dict(arm=['S'])]:
            with self.subTest(change=change), self.assertRaises(v.ProofVerificationError):
                v.verify_proof_arrays_v2(*instance(), dict(cert, **change))
        bad = [dict(alternatives(shifted()), schema=V1),
               alternatives(dict(shifted(), variant='full_a_shifted_slice')),
               alternatives(dict(shifted(), variant='residual_alpha', space='dual_group',
                                 theta=[-8]*3 + [-20]*3)),
               alternatives(dict(rule='enumerate', ub=21, slice_mode='cond_dual_group')),
               alternatives(dict(shifted(), slice_mode='unknown')),
               alternatives(dict(shifted(), slice_lams=[True]*6)),
               alternatives(dict(shifted(), b_drops=[0, 0])),
               alternatives(dict(shifted(), theta=[1])),
               alternatives(dict(rule='unknown', ub=21))]
        for i, invalid in enumerate(bad):
            with self.subTest(case=i), self.assertRaises(v.ProofVerificationError):
                v.verify_proof_arrays_v2(*instance(), invalid)

    def test_verified_bindings_counts_cache_and_enum_budget(self):
        leaf = shifted()
        cert = alternatives(dict(rule='nonspec_topsum', mode='quad_residual', ub=21),
                            leaf, deepcopy(leaf), shifted('dual_group'))
        cert['k_proofs'][1]['ub'] = 4  # Looser than the verified root.
        result = v.verify_proof_arrays_v2(*instance(), cert, max_enum_total=20)
        self.assertEqual(result, dict(
            valid=True, schema=V2, arm='S', case_key='', npz_sha256='0'*64,
            n=6, k_max=3, incumbent_bits=[1, 1, 1, 0, 0, 0], incumbent_score=21,
            certified_upper=21, certified_closed=True, per_k_bounds=[0, 4, 7, 21],
            nodes_checked=13, spectral_checks=3, slice_checks=12, cond_slice_checks=6,
            subsets_enumerated=20, rule_counts=dict(trivial_k=3, swap_partition=1,
                enumerate=4, min_of=1, nonspec_topsum=1, dual_group_spectral=3),
            slice_mode_counts=dict(cond_dual_group=2, dual_group=1)))
        with self.assertRaisesRegex(v.ProofVerificationError, 'max_enum_total'):
            v.verify_proof_arrays_v2(*instance(), cert, max_enum_total=19)
        for bits in ([1]*6, [True, 1, 1, 0, 0, 0], [1, 2, 0, 0, 0, 0], [0]*6):
            cert['incumbent_bits'][:] = bits
            with self.assertRaises(v.ProofVerificationError):
                v.verify_proof_arrays_v2(*instance(), cert)
        self.assertEqual(result['incumbent_bits'], [1, 1, 1, 0, 0, 0])
        cert['incumbent_bits'][:] = [1, 1, 1, 0, 0, 0]
        for ub in (None, True, 1, 22):
            cert['k_proofs'][1]['ub'] = ub
            with self.assertRaises(v.ProofVerificationError):
                v.verify_proof_arrays_v2(*instance(), cert)
        self.assertEqual(result['per_k_bounds'], [0, 4, 7, 21])

    def test_cli_and_authenticated_json_gzip(self):
        stream = BytesIO()
        np.savez(stream, **dict(zip('CPDWB', instance())))
        blob = stream.getvalue()
        sha = hashlib.sha256(blob).hexdigest()
        cert = dict(alternatives(shifted()), case_key='100_6_1', npz_sha256=sha)
        raw = json.dumps(cert).encode()
        files = {Path('case.npz'): blob, Path('proof.json'): raw,
                 Path('proof.json.gz'): gzip.compress(raw)}
        self.assertIs(v.verify_proof, v.verify_proof_v2)
        expected = v.verify_proof_v2(BytesIO(blob), sha, cert)
        self.assertEqual(expected['cond_slice_checks'], 6)
        with patch.object(Path, 'read_bytes', lambda path: files[path]):
            for name in ('proof.json', 'proof.json.gz'):
                digest = hashlib.sha256(files[Path(name)]).hexdigest()
                self.assertEqual(v.verify_proof(blob, sha, name, expected_proof_sha256=digest),
                                 expected)
                with self.assertRaisesRegex(v.ProofVerificationError, 'wrong proof hash'):
                    v.verify_proof(blob, sha, name, expected_proof_sha256='0'*64)
                with redirect_stdout(StringIO()) as out:
                    self.assertEqual(v.main(['case.npz', sha, name]), 0)
                self.assertEqual(json.loads(out.getvalue()), expected)
            with redirect_stderr(StringIO()) as err:
                self.assertEqual(v.main(['case.npz', '0'*64, 'proof.json.gz']), 1)
            self.assertIn('wrong NPZ hash', err.getvalue())
            files[Path('proof.json')] = b'{"arm":"C7",' + raw[1:]
            files[Path('proof.json.gz')] = gzip.compress(raw)[:-4]
            for name in ('proof.json', 'proof.json.gz'):
                with self.assertRaises(v.ProofVerificationError):
                    v.verify_proof(blob, sha, name)
        with self.assertRaisesRegex(v.ProofVerificationError, 'npz_sha256 mismatch'):
            v.verify_proof(blob, sha, dict(cert, npz_sha256='0'*64))

    def test_reduced_psd_and_one_unit_tampering(self):
        # For u=1 only the two adds remain active. The signed off-diagonal
        # is -6, so the exact eigenvalue on their zero-sum space is 6.
        data = instance(4, 2)
        data[2][0, 1, 2] = 100  # Large cross term disappears on the reduced support.
        leaf = dict(shifted(), b_drops=[0], b_adds=[2], theta=1000,
                    slice_lams=[106, 6, 100, 106], ub=218)
        other = deepcopy(leaf)
        cells = [dict(rule='enumerate', ub=7), dict(rule='min_of', ub=218, children=[leaf, other]),
                 dict(rule='enumerate', ub=7)]
        cert = proof(data, {2: partition([0, 1], cells)})
        result = v.verify_proof_arrays_v2(*data, cert)
        self.assertEqual(result['cond_slice_checks'], 4)
        other['ub'] -= 1
        with self.assertRaisesRegex(v.ProofVerificationError, 'below verified bound 218'):
            v.verify_proof_arrays_v2(*data, cert)
        other['ub'] += 1
        other['slice_mode'] = 'dual_group'
        with self.assertRaisesRegex(v.ProofVerificationError, 'unproved slice cap for 1'):
            v.verify_proof_arrays_v2(*data, cert)
        other['slice_mode'] = 'cond_dual_group'
        other['slice_lams'][1] -= 1
        with self.assertRaisesRegex(v.ProofVerificationError, 'unproved slice cap for 1'):
            v.verify_proof_arrays_v2(*data, cert)

    def test_negative_and_impossible_caps_without_psd(self):
        data = instance(3, 2)
        # Flipping reference drop 0 forces drop 1 and add 2, giving -12.
        # The singleton add can never flip. No reduced variance remains.
        leaf = dict(shifted(), b_drops=[0], b_adds=[2], theta=0, slice_lams=[-2**90]*3, ub=8)
        cert = proof(data, {2: partition([0, 1], [dict(rule='enumerate', ub=7), leaf])})
        result = v.verify_proof_arrays_v2(*data, cert)
        self.assertEqual(result['cond_slice_checks'], 0)
        self.assertEqual(result['certified_upper'], 8)
        leaf['ub'] -= 1
        with self.assertRaises(v.ProofVerificationError):
            v.verify_proof_arrays_v2(*data, cert)


def random_cell(rng, trial):
    """Keep at least one variable group, allowing the other to degenerate."""
    n = rng.randint(4, 9)
    k = rng.randint(2, n-2)
    r = rng.randint(1, min(k, n-k)-1)
    order = rng.sample(range(n), n)
    anchor = frozenset(order[:k])
    changes = []
    for side, group in enumerate((order[:k], order[k:])):
        keep = int(side == trial % 2 or trial % 3 == 0)
        forced = rng.randint(0, r-keep)
        forbidden = rng.randint(0, len(group)-r-keep)
        changes.extend([frozenset(group[:forced]), frozenset(group[r:r+forbidden])])
    factor = 2**87 + 3 if trial % 13 == 0 else 1
    profits = []
    for degree in (1, 2, 3):
        a = np.zeros((n,)*degree, dtype=object if factor > 1 else np.int64)
        for key in combinations(range(n), degree):
            if trial % 4 or rng.randrange(3) == 0:
                a[key] = factor * rng.randint(0, 30)
        profits.append(a)
    weights = [rng.randint(10, 30) for _ in order]
    # The first r moves on each side respect all fixed bits.
    witness = order[r:k] + order[k:k+r]
    capacity = sum(weights[i] for i in witness) + rng.randrange(10)
    if trial % 5 == 0:
        capacity += 60
    data = (*profits, weights, capacity)
    problem = frozen._Problem(*frozen._inputs(*data))
    return data, frozen._Cell(problem, anchor, r, *changes)


def embed(data, cell, leaf):
    """Supply full coverage of every sibling of a randomly selected cell."""
    k = len(cell.anchor)
    other = dict(rule='enumerate', ub=trivial(data, k))
    node = leaf
    for side, forced, forbidden in [('minus', cell.fm, cell.zm), ('plus', cell.fp, cell.zp)]:
        for pivot in sorted(forced | forbidden):
            yes, no = (node, other) if pivot in forced else (other, node)
            node = dict(rule='branch', side=side, pivot=pivot, yes=yes, no=no,
                        ub=max(yes['ub'], no['ub']))
    cells = [other] * (min(k, len(data[3])-k) + 1)
    cells[cell.r] = node
    return proof(data, {k: partition(cell.anchor, cells)})


def quadratic_oracle(moves, pairs, diagonal):
    """Return y'My and its centering gap z'(diag(theta)-M)z for every move.

    The signed pair coefficients include both orders. Compute the mean by
    counting occurrences over the entire quota domain, ignoring weights.
    """
    count = len(moves)
    totals = {i: sum(i in move for move in moves) for i in diagonal}
    for move in moves:
        z = {i: count*(i in move) - total for i, total in totals.items()}
        actual = sum(a for (i, j), a in pairs.items() if i in move and j in move)
        loss = (sum(diagonal[i]*zi*zi for i, zi in z.items())
                - sum(a*z[i]*z[j] for (i, j), a in pairs.items()))
        yield move, actual, Fraction(loss, count**2)


class ConditionalPricingTests(unittest.TestCase):
    def test_randomized_brute_force(self):
        rng = Random(4602)
        seen = set()
        improvements = 0
        for trial in range(256):
            data, cell = random_cell(rng, trial)
            with self.subTest(trial=trial, groups=cell.groups):
                improvements += self.check_cell(data, cell, rng, seen, trial)
        self.assertGreater(improvements, 0)
        self.assertEqual(seen, {'asymmetric', 'singleton', 'empty_quota', 'full_quota',
                                'negative', 'large', 'impossible', 'overweight'})

    def check_cell(self, data, cell, rng, seen, trial):
        _, p, d, weights, capacity = data
        moves = [frozenset(left + right) for left in combinations(cell.minus, cell.qm)
                 for right in combinations(cell.plus, cell.qp)]
        reference = rng.choice(moves)
        signs = dict(zip(cell.free, cell.signs))
        if cell.qm != cell.qp:
            seen.add('asymmetric')
        if any(len(items) == 1 for items, _, _ in cell.groups):
            seen.add('singleton')

        def triple(i, j, u):
            return int(d[tuple(sorted((i, j, u)))])

        # Reconstruct 3H(base) + D[b] directly from increasing monomials.
        pairs = {}
        for i, j in combinations(cell.free, 2):
            h = int(p[min(i, j), max(i, j)]) + sum(triple(i, j, u) for u in cell.base)
            shift = sum(signs[u]*triple(i, j, u) for u in reference)
            pairs[i, j] = 2*signs[i]*signs[j]*(3*h + shift)
        theta = {u: sum(abs(a)//2 for ij, a in pairs.items() if u in ij) + rng.randrange(8)
                 for u in cell.free}
        margins = {move: loss for move, _, loss in quadratic_oracle(moves, pairs, theta)}
        verifier = v._Verifier(cell.problem, dict(schema=V2, arm='S'), 0)
        lams = []
        checks = 0
        for u, sign in signs.items():
            chosen = u in reference
            direction = -sign if chosen else sign
            charged = [move for move in moves if (u in move) != chosen]
            remaining = [i for i in cell.free if i != u]
            signed = {(i, j): 2*direction*signs[i]*signs[j]*triple(i, j, u)
                      for i, j in combinations(remaining, 2)}
            # A common absolute row sum certifies both supports.
            lam = max(sum(abs(a)//2 for ij, a in signed.items() if i in ij)
                      for i in remaining)
            lams.append(lam)
            cap = verifier._conditional_cap(cell, u, sign, chosen, lam)
            if not charged:
                self.assertEqual(cap, 0)
                seen.add('impossible')
                continue
            for items, _, _ in cell.groups:
                group = set(items) - {u}
                q = len(charged[0] & group)
                if group and u in items and q in (0, len(group)):
                    seen.add('empty_quota' if q == 0 else 'full_quota')
            checks += int(len(charged) > 1)
            values = list(quadratic_oracle(charged, signed, dict.fromkeys(remaining, lam)))
            self.assertGreaterEqual(cap, max(actual for _, actual, _ in values))
            self.assertEqual(cap, max(actual + loss for _, actual, loss in values))
            if cap < 0:
                seen.add('negative')
            if abs(cap) > 2**80:
                seen.add('large')
            for move, actual, _ in values:
                margins[move] += cap - actual

        # Substitute the independently calculated gaps into each exact score.
        # A supplied Lagrange price applies to all choices in sixths of a unit.
        price = Fraction(11, 3) if trial % 5 == 0 else None
        scores, bounds = [], []
        for move in moves:
            items = cell.base ^ move
            slack = capacity - sum(weights[i] for i in items)
            actual = score(data, items)
            if slack >= 0:
                scores.append(actual)
            else:
                seen.add('overweight')
            if price is not None or slack >= 0:
                bounds.append(6*actual + margins[move] + (price or 0)*slack)
        ub = max(bounds) // 6
        self.assertGreaterEqual(ub, max(scores))
        leaf = dict(shifted(), b_drops=sorted(reference.intersection(cell.minus)),
                    b_adds=sorted(reference.intersection(cell.plus)), slice_lams=lams,
                    theta=list(theta.values()), ub=ub)
        if price is not None:
            leaf['dual_lambda'] = [price.numerator, price.denominator]
        cert = embed(data, cell, leaf)
        result = v.verify_proof_arrays_v2(*data, cert)
        self.assertEqual(result['cond_slice_checks'], checks)
        # Compare complete bounds on this sample. The next test shows why
        # this observed ordering cannot be required of all valid proofs.
        old = frozen._shifted(verifier, cell, dict(leaf, slice_mode='dual_group'), False)
        self.assertLessEqual(ub, old)
        leaf['ub'] -= 1
        with self.assertRaisesRegex(v.ProofVerificationError, 'dual_group_spectral ub'):
            v.verify_proof_arrays_v2(*data, cert)
        return int(ub < old)

    def test_recentering_can_raise_the_bound_at_equal_lambda(self):
        # Conditioning the domain alone is monotone. Recomputing the center
        # also changes the linear majorant. Here slice 0 rises from 28/25
        # to 9/8 per unit of D[0,1,2], enough to change the integer bound.
        data = instance(6, 5)
        for a in data[:3]:
            a.fill(0)
        data[2][0, 1, 2] = 1200
        for mode, ub in [('dual_group', 2256), ('cond_dual_group', 2257)]:
            leaf = dict(shifted(mode), b_drops=[0], b_adds=[], theta=7200,
                        slice_lams=[1200, 1200, 1200, 0, 0], ub=ub)
            reduced = dict(rule='reduce', add_f_plus=[5], add_z_plus=[],
                           add_f_minus=[], add_z_minus=[], child=leaf, ub=ub)
            roots = {4: dict(rule='enumerate_k', ub=1200),
                     5: partition(range(5), [dict(rule='enumerate', ub=1200), reduced])}
            cert = proof(data, roots)
            self.assertEqual(v.verify_proof_arrays_v2(*data, cert)['certified_upper'], ub)
            leaf['ub'] -= 1
            with self.assertRaisesRegex(v.ProofVerificationError, 'dual_group_spectral ub'):
                v.verify_proof_arrays_v2(*data, cert)


if __name__ == '__main__':
    unittest.main()
