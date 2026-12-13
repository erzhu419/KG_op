"""Independent arithmetic checks and synthetic instances only."""
from fractions import Fraction
from itertools import combinations, product
import json
from math import comb, isfinite, isqrt
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import process_time
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ordered'))
try:
    from warm import exact_score, warm
    if __package__:
        from . import h1_swap_cert as h1
    else:
        import h1_swap_cert as h1
finally:
    sys.path.pop(0)


def random_case(rng, n, density, capacity_pct):
    def profits(size):
        return rng.integers(1, 101, size) * (rng.random(size) < density)

    c = rng.integers(1, 101, n)
    p = np.zeros((n, n), dtype=np.int64)
    d = np.zeros((n, n, n), dtype=np.int64)
    i, j = np.triu_indices(n, 1)
    p[i, j] = profits(len(i))
    pair, k = np.nonzero(j[:, None] < np.arange(n))
    d[i[pair], j[pair], k] = profits(len(k))
    w = rng.integers(10, 51, n)
    return c, p, d, w, int(w.sum()) * capacity_pct // 100


def symmetric_case(n, k, heavy):
    c = np.ones(n, dtype=np.int64)
    p = np.triu(np.full((n, n), 1 if heavy else 2), 1)
    d = np.zeros((n, n, n), dtype=np.int64)
    for i, j in combinations(range(n), 2):
        d[i, j, j+1:] = 1 if heavy else 6
        if heavy and j < n-1:
            d[i, j, -1] = 100
    w = np.full(n, 10)
    if heavy:
        w[-1] = 20
    return c, p, d, w, 10*k


def direct(c, p, d, items):
    return sum(int(a[key]) for order, a in enumerate((c, p, d), 1)
               for key in combinations(items, order))


def brute(c, p, d, w, b):
    """Score every feasible mask directly from its increasing monomials."""
    optimum = 0
    for mask in range(1 << len(w)):
        items = [i for i in range(len(w)) if mask >> i & 1]
        if sum(int(w[i]) for i in items) <= b:
            optimum = max(optimum, direct(c, p, d, items))
    return optimum


def direction(rng, n, r):
    return rng.permutation([1]*r + [-1]*r + [0]*(n-2*r)).tolist()


def _audit_solve():
    data = random_case(np.random.default_rng(4420), 17, 0.75, 65)
    launches = []

    def audit(event, args):
        if event in ('subprocess.Popen', 'os.system', 'os.posix_spawn'):
            launches.append(event)

    sys.addaudithook(audit)
    h1.solve_arm(*data, deadline=process_time()+4, warm_bits=[0]*17, warm_score=0)
    return launches


class Arithmetic(unittest.TestCase):
    def test_shift_each_symbol_and_random_substitution(self):
        rng = np.random.default_rng(4491)
        for trial in range(60):
            n, r = 13, trial % 6
            d = direction(rng, n, r)
            alpha = rng.integers(-1000, 1001, n).tolist()
            coeff = [0]*n
            total = 0
            for i, j, k in combinations(range(n), 3):
                sign = d[i]*d[j]*d[k]
                for index in (i, j, k):
                    coeff[index] += sign
                total += sign*(alpha[i]+alpha[j]+alpha[k])
            # Each alpha_i is an independent formal variable. Its coefficient
            # is d_i * ((-d_i)^2 - (2r - d_i^2)) / 2 = (1-r) * d_i.
            self.assertEqual(coeff, [(1-r)*x for x in d])
            self.assertEqual(total, (1-r)*sum(a*x for a, x in zip(alpha, d)))

    def test_projected_diagonals_and_tampering(self):
        rng = np.random.default_rng(4492)
        for n in range(6, 16):
            upper = np.triu(rng.integers(0, 1000, (n, n)), 1)
            h = upper + upper.T
            proposals = list(h1._diagonals(h, list(range(n//2))))
            self.assertTrue(proposals)
            directions = [direction(rng, n, int(rng.integers(1, n//2+1)))
                          for _ in range(10)]
            for proposal in proposals:
                self.assertTrue(h1._certifies(h, proposal))
                theta = list(map(int, proposal))
                for d in directions:
                    self.assertEqual(sum(d), 0)
                    lhs = sum(int(h[i, j])*d[i]*d[j] for i, j in combinations(range(n), 2))
                    self.assertLessEqual(2*lhs, sum(t*abs(x) for t, x in zip(theta, d)))
                # e_0 - e_1 witnesses an exact violation by one unit.
                theta[0] = -2*int(h[0, 1]) - theta[1] - 1
                self.assertFalse(h1._certifies(h, theta))

    def test_diagonal_length_must_match(self):
        h = np.array([[0, 2], [2, 0]])
        self.assertTrue(h1._certifies(h, [2, 2]))
        for theta in ([], [2], [2, 2, 2]):
            with self.subTest(theta=theta):
                self.assertFalse(h1._certifies(h, theta))

    def test_untrusted_factor_and_eigenvalue(self):
        # Each dot product fits int64. The sum of a row of the residual
        # exceeds int64 for this deliberately bogus Cholesky factor.
        n = 12
        h = np.zeros((n, n), dtype=np.int64)
        z = np.full((n-1, n-1), isqrt(h1._I64//(4*n)), dtype=float)
        with patch.object(np.linalg, 'cholesky', return_value=z):
            self.assertFalse(h1._certifies(h, [-1]*n))
            self.assertGreater(h1._shift(h, [-1]*n), 1)
        h[0, 1] = h[1, 0] = 100
        with patch.object(np.linalg, 'eigvalsh', return_value=[-1000.]):
            self.assertGreaterEqual(h1._uniform(h), 50)  # d=(1,1,-1,-1,0,...)

    def test_linear_dp_and_exact_dual(self):
        rng = np.random.default_rng(4495)
        for trial in range(40):
            r = 1+trial % 3
            groups = []
            for sign in (-1, 1):
                w = sorted((sign*rng.integers(1, 101, 5)).tolist())
                groups.append(list(zip(rng.integers(-50, 51, 5).tolist(), w)))
            extra = trial*3
            slack = sum(w for group in groups for _, w in group[:r])+extra
            options = [a+b for a, b in product(*(combinations(g, r) for g in groups))]
            integer = max(sum(v for v, _ in row) for row in options
                          if sum(w for _, w in row) <= slack)
            # Independently check all nonnegative item-order breakpoints.
            knots = {Fraction(0)}
            for group in groups:
                for (x, u), (y, v) in combinations(group, 2):
                    if u < v and x < y:
                        knots.add(Fraction(y-x, v-u))
            dual = min(lam*slack + sum(sum(sorted((v-lam*w for v, w in g),
                                                  reverse=True)[:r]) for g in groups)
                       for lam in knots)
            self.assertEqual(h1._dual(groups, r, slack), dual//1)
            bound = h1._linear(groups, r, slack, extra)
            self.assertGreaterEqual(bound, integer)
            self.assertEqual(bound, integer if extra <= 48 else dual//1)

    def test_each_cell_against_independent_scores(self):
        rng = np.random.default_rng(4496)
        for n in range(5, 11):
            k = n//2
            for surplus in (0, 12, 80, 500):
                c, p, d, w, _ = random_case(rng, n, 0.75, 60)
                center = set(rng.permutation(n)[:k].tolist())
                b = sum(int(w[i]) for i in center)+surplus
                case = (c, p, d, w, b)
                search = h1._Search(case, [0]*n, 0, float('inf'))
                search.baseline()
                anchor = h1._Anchor(search.problem, center)
                cells = [[] for _ in range(k+1)]
                for items in combinations(range(n), k):
                    if sum(int(w[i]) for i in items) <= b:
                        cells[len(center.difference(items))].append(direct(c, p, d, items))
                for r, values in enumerate(cells):
                    extra = anchor.slack-sum(sum(row[:r]) for row in anchor.costs)
                    self.assertEqual(extra >= 0, bool(values))
                    if not values:
                        continue
                    optimum = max(values)
                    self.assertGreaterEqual(search.bounds[k], optimum)
                    self.assertEqual(h1._count(anchor.costs, r, extra), len(values))
                    self.assertEqual(anchor.enumerate(r, extra)[0], optimum)
                    if r == 1:
                        self.assertEqual(anchor.exchange()[0], optimum)
                    if r >= 2:
                        self.assertGreaterEqual(anchor.bound(r, extra), optimum)
                        self.assertGreaterEqual(anchor.slice_bound(r, extra), optimum)


class Arm(unittest.TestCase):
    def check_result(self, data, result, start_score, optimum=None):
        json.dumps(result, allow_nan=False)
        self.assertEqual(result['arm'], 'H1')
        upper, score, bits = (result[k] for k in ('certified_upper', 'best_score', 'best_bits'))
        self.assertIs(type(upper), int)
        self.assertIs(type(score), int)
        self.assertIs(type(bits), list)
        self.assertEqual(len(bits), len(data[0]))
        self.assertTrue(all(type(x) is int and x in (0, 1) for x in bits))
        self.assertEqual(exact_score(*data, bits), score)
        self.assertGreaterEqual(score, start_score)
        self.assertGreaterEqual(upper, score)
        numerical = result['numerical_upper']
        if numerical is not None:
            self.assertTrue(isfinite(numerical))
            self.assertGreaterEqual(numerical, score - 0.25)
        closed = upper == score
        self.assertIs(result['certified_closed'], closed)
        self.assertIs(result['numerical_closed'], closed and numerical is not None)
        self.assertEqual(result['status'], 'certified' if closed else 'timelimit')
        fields = {'k_max', 'pruned_k', 'cells_total', 'cells_pruned', 'cells_enumerated',
                  'branch_nodes', 'top_surviving_k', 'per_k_bounds', 'stage_times'}
        self.assertLessEqual(fields, result['telemetry'].keys())
        if optimum is not None:
            self.assertGreaterEqual(upper, optimum)
            self.assertLessEqual(score, optimum)
            self.assertTrue(closed)

    def test_solve_spawns_no_subprocesses(self):
        # Audit hooks are permanent. A fresh interpreter also avoids cached BLAS lookups.
        env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   MKL_NUM_THREADS='1', PYTHONOPTIMIZE=str(sys.flags.optimize))
        probe = 'from test_h1_swap_cert import _audit_solve; print(_audit_solve())'
        output = subprocess.check_output([sys.executable, '-B', '-c', probe],
                                         cwd=Path(__file__).resolve().parent, env=env, text=True)
        self.assertEqual(output.strip(), '[]')

    def test_exhaustive_small(self):
        rng = np.random.default_rng(4493)
        cases = [random_case(rng, n, density, cap)
                 for n in range(5, 11)
                 for density in (0.25, 0.5, 0.75, 1.0)
                 for cap in (int(rng.integers(15, 46)), int(rng.integers(55, 96)))]
        cases += [symmetric_case(10, 5, heavy) for heavy in (False, True)]
        cases += [random_case(rng, 9, 1.0, cap) for cap in (0, 100)]
        for case, data in enumerate(cases):
            with self.subTest(case=case, n=len(data[0]), capacity=data[-1]):
                bits, score = warm(*data) if case % 2 else ([0]*len(data[0]), 0)
                optimum = brute(*data)
                result = h1.solve_arm(*data, deadline=process_time()+4,
                                      warm_bits=bits, warm_score=score)
                self.check_result(data, result, score, optimum)

    def test_section_8_1_heavy_item(self):
        data = symmetric_case(80, 44, True)
        bits = [1]*44 + [0]*36
        self.assertEqual(exact_score(*data, bits), 14234)
        optimum = 43 + comb(43, 2) + comb(42, 3) + 100*comb(42, 2)
        self.assertEqual(optimum, 98526)
        result = h1.solve_arm(*data, deadline=process_time()+4, warm_bits=bits, warm_score=14234)
        self.check_result(data, result, 14234, optimum)
        self.assertEqual(result['telemetry']['k_max'], 44)
        self.assertEqual(sum(result['best_bits']), 43)
        self.assertEqual(result['best_bits'][-1], 1)

    def test_section_6_2_symmetric(self):
        data = symmetric_case(80, 44, False)
        optimum = 44 + 2*comb(44, 2) + 6*comb(44, 3)
        self.assertEqual(optimum, 81400)
        result = h1.solve_arm(*data, deadline=process_time()+4, warm_bits=[0]*80, warm_score=0)
        self.check_result(data, result, 0, optimum)
        self.assertEqual(result['telemetry']['k_max'], 44)

    def test_item_fixing_and_interrupted_sibling(self):
        c, p, d, _, _ = random_case(np.random.default_rng(4420), 10, 0.75, 65)
        data = (c, p, d, np.ones(10, dtype=int), 5)
        optimum = brute(*data)
        original = h1._Search.child
        parents = []

        def interrupted(search, upper, *args):
            if parents:
                raise h1._Cutoff
            parents.append(upper)
            return original(search, upper, *args)

        def solve():
            return h1.solve_arm(*data, deadline=process_time()+4,
                                warm_bits=[0]*10, warm_score=0)

        # Disable small-cell enumeration to exercise the proof tree.
        with patch.object(h1, '_ENUM_LIMIT', 0):
            with patch.object(h1._Search, 'child', interrupted):
                partial = solve()
            complete = solve()
        self.check_result(data, partial, 0)
        self.assertEqual(parents, [partial['certified_upper']])
        self.assertGreaterEqual(partial['certified_upper'], optimum)
        self.assertEqual(partial['status'], 'timelimit')
        self.assertGreater(complete['telemetry']['branch_nodes'], 0)
        self.check_result(data, complete, 0, optimum)

    def test_large_integers_and_expired_budget(self):
        for seed, dtype, factor in ((0, np.uint64, 2**55), (1, object, 2**95)):
            case = random_case(np.random.default_rng(seed), 9, 0.75, 55)
            data = tuple((a.astype(object)*factor).astype(dtype) for a in case[:4])
            data += (case[-1]*factor,)
            for a in data[:4]:
                a.flags.writeable = False
            optimum = brute(*data)
            expired = h1.solve_arm(*data, deadline=process_time(), warm_bits=[0]*9, warm_score=0)
            self.check_result(data, expired, 0)
            self.assertGreaterEqual(expired['certified_upper'], optimum)
            with patch.object(h1, '_ENUM_LIMIT', 0):
                result = h1.solve_arm(*data, deadline=process_time()+4,
                                      warm_bits=[0]*9, warm_score=0)
            self.check_result(data, result, 0, optimum)
            self.assertIsNone(result['numerical_upper'])
            self.assertFalse(result['numerical_closed'])

    def test_synthetic_budget(self):
        data = random_case(np.random.default_rng(4494), 80, 0.75, 40)
        bits, score = warm(*data)
        start = process_time()
        result = h1.solve_arm(*data, deadline=start+4.0, warm_bits=bits, warm_score=score)
        elapsed = process_time()-start
        self.assertLess(elapsed, 4.0)
        self.check_result(data, result, score)
        lower, upper = result['best_score'], result['certified_upper']
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(f'Synthetic n=80 CPU {elapsed:.3f}s, process peak {peak} KiB, '
              f'best {lower}, upper {upper}, gap {(upper-lower)/lower:.4%}')


if __name__ == '__main__':
    unittest.main()
