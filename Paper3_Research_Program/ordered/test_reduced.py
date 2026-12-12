"""Deterministic wiring only. No LP, solver or external instances."""
from fractions import Fraction as Q
from itertools import combinations, product
import unittest

import numpy as np
from scipy.sparse import isspmatrix_csr

from order_bounds import Prepared
from reduced import assemble


def fixture(n, pairs, triples):
    p, d = np.zeros((n, n), np.int64), np.zeros((n,)*3, np.int64)
    for key, value in pairs.items():
        p[key] = value
    for key, value in triples.items():
        d[key] = value
    return p, d


def exact_matrix(A):
    return [[Q(float(v)) for v in row] for row in A.toarray()]


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


class TestReduced(unittest.TestCase):
    def check(self, c, w, budget, p, d, order):
        n = len(c)
        C, W = np.array(c)[order], np.array(w)[order]
        prepared = Prepared(p, d, w)
        exact = prepared.bounds_exact(budget, order)
        floats = prepared.bounds(budget, order)
        A, rhs, obj = assemble(C, W, np.asarray(budget), exact)
        alt, alt_rhs, alt_obj = assemble(C.tolist(), W.tolist(), budget, floats)
        self.assertTrue(isspmatrix_csr(A) and A.has_canonical_format)
        self.assertTrue(np.all(A.data != 0))
        self.assertEqual((A.dtype, rhs.dtype, obj.dtype), (np.float64,)*3)
        np.testing.assert_array_equal(A.toarray(), alt.toarray())
        np.testing.assert_array_equal(rhs, alt_rhs)
        np.testing.assert_array_equal(obj, alt_obj)
        pairs = list(combinations(range(n-1), 2))
        m = len(pairs)
        self.assertEqual(A.shape, (n+m, 2*n+m-1))
        self.assertEqual(rhs.tolist(), [budget]+[0]*(n+m-1))
        self.assertEqual(obj[n:].tolist(), [0]*m+[-1]*(n-1))

        rows = exact_matrix(A)
        profit = [Q(float(v)) for v in obj]
        self.assertEqual(rows[0], W.tolist()+[0]*(m+n-1))
        gates = {}
        for r, (i, j) in enumerate(pairs):
            row = rows[1+r]
            gates[i, j] = row[j]
            self.assertGreaterEqual(row[j], exact.U[i, j])
            self.assertGreaterEqual(row[j], Q(float(floats.U[i, j])))
            expect = [0]*len(obj)
            expect[j], expect[n+r] = row[j], -1
            for k in range(j+1, n):
                expect[k] = -int(d[tuple(sorted((order[i], order[j], order[k])))])
            self.assertEqual(row, expect)
        for i in range(n-1):
            row = rows[1+m+i]
            self.assertGreaterEqual(row[i], exact.V[i])
            self.assertGreaterEqual(row[i], Q(float(floats.V[i])))
            self.assertEqual(profit[i], int(C[i])+row[i])
            expect = [0]*len(obj)
            expect[i], expect[n+m+i] = row[i], -1
            for j in range(i+1, n):
                expect[j] = -int(p[tuple(sorted((order[i], order[j])))])-gates.get((i, j), 0)
            for r, (a, b) in enumerate(pairs):
                expect[n+r] = int(a == i)
            self.assertEqual(row, expect)
        self.assertEqual(profit[n-1], int(C[n-1]))

        # For each x, minimize nonnegative v then s in row order. These
        # choices maximize the objective since every outer v coefficient is +1.
        for bits in product((0, 1), repeat=n):
            chosen = [i for i in range(n) if bits[i]]
            z = [bits[i] for i in order]+[0]*(m+n-1)
            feasible = sum(w[i] for i in chosen) <= budget
            self.assertEqual(dot(rows[0], z) <= budget, feasible)
            if not feasible:
                continue
            for r, row in enumerate(rows[1:]):
                z[n+r] = max(0, dot(row, z))
                self.assertLessEqual(dot(row, z), 0)
            direct = (sum(c[i] for i in chosen)
                      + sum(int(p[key]) for key in combinations(chosen, 2))
                      + sum(int(d[key]) for key in combinations(chosen, 3)))
            self.assertEqual(dot(profit, z), direct)
        return A, rhs, obj

    def test_two_items_and_zeros(self):
        self.check([4, 7], [2, 5], 5, *fixture(2, {(0, 1): 11}, {}), [1, 0])
        A, _, _ = self.check([0]*4, [1]*4, 0, *fixture(4, {}, {}), [0, 1, 2, 3])
        self.assertEqual(A.nnz, 4 + 2*3 + 3)

    def test_nontrivial_orders(self):
        p, d = fixture(5, {(0, 3): 7, (1, 2): 4, (1, 4): 13, (2, 4): 5},
                       {(0, 1, 3): 6, (0, 2, 4): 3, (1, 2, 4): 11, (1, 3, 4): 4})
        for order in ([4, 0, 2, 3, 1], [1, 4, 3, 2, 0]):
            self.check([2, 3, 7, 5, 9], [2, 1, 4, 5, 3], 10, p, d, order)

    def test_empty_anchor(self):
        p, d = fixture(3, {(0, 1): 48, (0, 2): 100, (1, 2): 37}, {(0, 1, 2): 61})
        A, _, _ = self.check([1]*3, [23, 50, 41], 63, p, d, [0, 1, 2])
        self.assertEqual(A[1, 1], 0)
        self.assertEqual(A[1, 2], -61)
        self.assertEqual(A[2, 1], -48)
        self.assertGreaterEqual(Q(float(A[2, 0])), Q(4000, 41))

    def test_rounding_both_gates_and_layout_isolation(self):
        p, d = fixture(3, {(0, 1): 4}, {(0, 1, 2): 1})
        arg = ([64, 0, 0], [1, 1, 3], 3, p, d, [0, 1, 2])
        ordered = Prepared(p, d, arg[1]).bounds(3, arg[-1])
        u, v = float(ordered.U[0, 1]), float(ordered.V[0])
        self.assertLess(Q(4+u), 4+Q(u))
        self.assertLess(Q(64+v), 64+Q(v))
        A, _, _ = self.check(*arg)
        self.assertGreater(A[1, 1], u)
        self.assertGreater(A[2, 0], v)
        A.data.fill(0)
        A.eliminate_zeros()
        self.check(*arg)

    def test_reject_large_or_invalid(self):
        p, d = fixture(3, {(0, 1): 1}, {(0, 1, 2): 1})
        w, c = [1]*3, [0]*3
        o = Prepared(p, d, w).bounds(3, [0, 1, 2])
        for field, value in [('U', np.full((3, 3), np.nan)), ('V', np.array([2., 0., 1.])),
                             ('D', d.transpose(2, 1, 0)), ('P', p+p.T)]:
            with self.assertRaises(ValueError):
                assemble(c, w, 3, o._replace(**{field: value}))
        for cost, weights, b in [([2**52-1, 0, 0], w, 3), (c, w, 2**52),
                                 (c, [True, 1, 1], 3), (c, [0, 1, 1], 3), (c, w, 0.5)]:
            with self.assertRaises(ValueError):
                assemble(cost, weights, b, o)
        for high in (2**52-1, 2**52):
            p[0, 1] = high
            with self.assertRaises(ValueError):
                assemble(c, w, 3, o._replace(P=p))


if __name__ == '__main__':
    unittest.main()
