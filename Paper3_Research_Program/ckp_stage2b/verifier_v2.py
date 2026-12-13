"""Replay Stage-2 and Stage-2b CKP certificates independently of the solver."""
import argparse
from collections import Counter
from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

if __package__ and '.' in __package__:
    from ..ckp_stage2 import verifier as v1
else:
    if __name__ == '__main__' and not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ckp_stage2 import verifier as v1


ProofVerificationError = v1.ProofVerificationError
_check = v1._check
_V1 = 'ckp_stage2_proof_v1'
_V2 = 'ckp_stage2_proof_v2'

_COMMON = frozenset({'enumerate', 'enumerate_k', 'reduce', 'infeasible', 'baseline_k',
                     'baseline_node', 'trivial_k', 'swap_partition', 'min_of'})
_RULES = {
    'C7': _COMMON | {'branch', 'nonspec_topsum'},
    'C11': _COMMON | {'branch', 'dual_group_spectral'},
    'C12': _COMMON | {'branch', 'dual_group_spectral'},
    'C13': _COMMON | {'dual_group_spectral'},
    'S': _COMMON | {'branch', 'nonspec_topsum', 'dual_group_spectral'},
}
_STANDARD_MODES = ('global', 'active_zero_sum', 'dual_group')
_MODES = {
    'C7': (),
    'C11': _STANDARD_MODES,
    'C12': ('global',),
    'C13': _STANDARD_MODES,
    'S': _STANDARD_MODES + ('cond_dual_group',),
}


class _Verifier(v1._Verifier):
    """Keep the frozen tree and arithmetic checks, including every recursive edge."""

    def __init__(self, problem, proof, budget):
        super().__init__(problem, proof, budget)
        self.schema = proof['schema']
        self.rule_counts = Counter()
        self.slice_mode_counts = Counter()
        self.cond_slice_checks = 0

    def node(self, node, k, cell=None):
        # All children (including every alternative in min_of) enter here.
        _check(type(node) is dict and type(node.get('rule')) is str, 'invalid proof node')
        rule = node['rule']
        _check(rule in _RULES[self.arm], f'{self.arm} forbids rule {rule!r}')
        self.rule_counts[rule] += 1
        if 'slice_mode' in node:
            mode = node['slice_mode']
            _check(type(mode) is str and mode in _MODES[self.arm],
                   f'{self.arm} forbids slice_mode {mode!r}')
            _check(rule == 'dual_group_spectral' and node.get('variant') in
                   ('full_a_shifted_slice', 'reexpanded_shifted_slice'),
                   'slice_mode requires a shifted spectral node')
            if mode == 'cond_dual_group':
                _check(self.schema == _V2 and node['variant'] == 'reexpanded_shifted_slice',
                       'cond_dual_group requires v2 reexpanded_shifted_slice')
            self.slice_mode_counts[mode] += 1
        return super().node(node, k, cell)

    def swap(self, node, rule, k, cell):
        if node.get('slice_mode') == 'cond_dual_group':
            _check(cell.extra >= 0, 'infeasible domain for conditional slices')
            return self._conditional_shifted(cell, node)
        return super().swap(node, rule, k, cell)

    def _conditional_cap(self, cell, u, sign, chosen, lam):
        """Price the slice only on moves where y_u differs from its reference bit."""
        # extend removes u, decrementing its quota only when we force the move.
        # Its row and column in D_u vanish by the increasing-index input check.
        if sign == -1:
            reduced = cell.extend(zm=[u]) if chosen else cell.extend(fm=[u])
        else:
            reduced = cell.extend(zp=[u]) if chosen else cell.extend(fp=[u])
        if any(not 0 <= q <= len(items) for items, q, _ in reduced.groups):
            return Fraction(0)

        direction = -sign if chosen else sign
        center = v1._Center(reduced)
        if center.blocks:
            # Share the (u, direction, support, blocks, lam) cache across modes.
            before = len(self.slices)
            self.slice_psd(u, direction, center.support, center.blocks, lam)
            self.cond_slice_checks += len(self.slices) - before
        # Deterministic groups still enter -c'Mc and 2d'Mc. Only the variance
        # and PSD test use the non-degenerate groups. Keep negative caps.
        matrix = self.problem.d[u][np.ix_(reduced.free, reduced.free)]
        return center.slice_cap(direction * matrix, lam)

    def _conditional_shifted(self, cell, node):
        """Re-expand at the fixed base and price the cubic remainder in sixths."""
        free = cell.free
        drops = v1._indices(node['b_drops'], cell.minus, 'b_drops', cell.qm)
        adds = v1._indices(node['b_adds'], cell.plus, 'b_adds', cell.qp)
        lams = v1._vector(node['slice_lams'], len(free), 'slice_lams')
        theta = node['theta']
        if type(theta) is int:
            theta = [theta] * len(free)
        v1._vector(theta, len(free), 'theta')

        value, gradient, hessian = self.problem.expand(cell.base)
        d = self.problem.d
        matrix = 3*hessian + d[list(adds)].sum(axis=0) - d[list(drops)].sum(axis=0)
        constant, scores = v1._Center(cell).quadratic(matrix[np.ix_(free, free)], theta, self)
        for idx, (u, sign) in enumerate(zip(free, cell.signs)):
            scores[idx] += 6 * sign * int(gradient[u])
            chosen = u in drops or u in adds
            cap = self._conditional_cap(cell, u, sign, chosen, lams[idx])
            if chosen:
                constant += cap
                scores[idx] -= cap
            else:
                scores[idx] += cap
        return value + (constant + v1._linear(cell, scores, node)) // 6

    def verify(self, proof, score, upper):
        result = super().verify(proof, score, upper)
        result.update(schema=self.schema, incumbent_bits=list(proof['incumbent_bits']),
                      per_k_bounds=[entry['ub'] for entry in proof['k_proofs']],
                      cond_slice_checks=self.cond_slice_checks,
                      rule_counts=dict(self.rule_counts),
                      slice_mode_counts=dict(self.slice_mode_counts))
        return result


def verify_proof_arrays_v2(C, P, D, W, B, proof, *, max_enum_total=2_000_000) -> dict:
    """Replay against canonical arrays. File authentication is in verify_proof_v2."""
    try:
        _check(type(proof) is dict and type(proof['schema']) is str and
               proof['schema'] in (_V1, _V2), 'invalid schema')
        arm = proof['arm']
        _check(type(arm) is str and arm in _RULES, f'unknown proof arm {arm!r}')
        _check(proof['schema'] == _V1 or arm == 'S', f'{arm} requires {_V1}')
        _check(type(proof['case_key']) is str, 'invalid case_key')
        v1._sha(proof['npz_sha256'])
        _check(v1._integer(max_enum_total, 'max_enum_total') >= 0, 'negative enumeration limit')
        data = v1._inputs(C, P, D, W, B)
        n = len(data[3])
        _check(v1._integer(proof['n'], 'n') == n, 'incorrect n')
        bits = v1._vector(proof['incumbent_bits'], n, 'incumbent_bits')
        score = v1._score(*data, bits)
        _check(v1._integer(proof['incumbent_score'], 'incumbent_score') == score,
               'incorrect incumbent_score')
        upper = v1._integer(proof['certified_upper'], 'certified_upper')
        _check(upper >= score, 'certified_upper below incumbent')
        return _Verifier(v1._Problem(*data), proof, max_enum_total).verify(proof, score, upper)
    except ProofVerificationError:
        raise
    except (KeyError, TypeError, ValueError, IndexError, ArithmeticError, RecursionError) as exc:
        raise ProofVerificationError(f'invalid proof or arrays: {exc}') from exc


def verify_proof_v2(npz_source, expected_npz_sha, proof_or_path, *, max_enum_total=2_000_000,
                    expected_proof_sha256=None) -> dict:
    """Verify the exact NPZ and optional proof byte snapshots pinned by the caller."""
    try:
        if isinstance(npz_source, (bytes, bytearray, memoryview)):
            blob = bytes(npz_source)
        elif hasattr(npz_source, 'read'):
            blob = bytes(npz_source.read())
        else:
            blob = Path(npz_source).read_bytes()
        sha = hashlib.sha256(blob).hexdigest()
        if expected_npz_sha is not None:
            _check(sha == v1._sha(expected_npz_sha), 'wrong NPZ hash')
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
            proof = json.loads(raw.decode('utf-8'), object_pairs_hook=v1._json_object,
                               parse_constant=v1._invalid_number)
        _check(type(proof) is dict and v1._sha(proof['npz_sha256']) == sha,
               'proof npz_sha256 mismatch')
        data = v1._load_npz(blob, proof['case_key'])
    except ProofVerificationError:
        raise
    except Exception as exc:
        raise ProofVerificationError(f'invalid input: {exc}') from exc
    return verify_proof_arrays_v2(*data, proof, max_enum_total=max_enum_total)


verify_proof = verify_proof_v2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('npz_path', metavar='NPZ_PATH')
    parser.add_argument('expected_sha', metavar='EXPECTED_SHA')
    parser.add_argument('proof_json', metavar='PROOF_JSON')
    args = parser.parse_args(argv)
    try:
        result = verify_proof_v2(args.npz_path, args.expected_sha, args.proof_json)
    except ProofVerificationError as exc:
        print(f'verification failed: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
