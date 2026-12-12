"""Small deterministic wiring checks only. No solver, archive, or timings."""
from fractions import Fraction as F
from itertools import combinations
from math import inf, nextafter
import unittest

import numpy as np

from order_bounds import Prepared, bounds, bounds_exact, order_for


def term(a, *ids):
    return int(a[tuple(sorted(ids))])


def reference_order(p, d, w, start):
    # Figure 1 recurrence uses the prefix *before* the newly selected item.
    left = set(range(len(w)))
    g = [sum(term(p, j, k) for k in left-{j}) for j in range(len(w))]
    pre = []
    r = start
    while left:
        left.remove(r)
        for j in left:
            g[j] -= term(p, j, r)
            g[j] += sum(term(d, j, r, k) for k in left-{j})
            g[j] -= sum(term(d, j, r, k) for k in pre)
        pre.append(r)
        if left:
            r = min(left, key=lambda j: (F(g[j], w[j]), j))
    return pre


def reference_fill(w, cap, profits):
    # Exact density comparisons without using the scaled integer sort.
    result = F(0)
    for j in sorted(profits, key=lambda j: F(profits[j]) / w[j], reverse=True):
        if cap <= 0:
            break
        result += profits[j] * F(min(cap, w[j]), w[j])
        cap -= w[j]
    return result


class OrderTest(unittest.TestCase):
    def check_up(self, actual, exact):
        self.assertGreaterEqual(F(float(actual)), exact)
        self.assertLess(F(nextafter(float(actual), -inf)), exact)

    def check_bounds(self, p, d, w, b, o):
        exact = bounds_exact(p, d, w, b, o)
        result = bounds(p, d, w, np.asarray(b), o)
        U, V, pp, dd = result
        self.assertEqual(pp.dtype, p.dtype)
        self.assertEqual(dd.dtype, d.dtype)
        np.testing.assert_array_equal(pp, np.triu(pp, 1))
        self.assertFalse(np.tril(dd).any())
        self.assertFalse(np.tril(dd.transpose(2, 0, 1)).any())
        self.assertFalse(np.tril(U).any())
        self.assertEqual(sum(map(int, pp.flat)), sum(map(int, p.flat)))
        self.assertEqual(sum(map(int, dd.flat)), sum(map(int, d.flat)))
        for i, j, k in combinations(range(len(o)), 3):
            self.assertEqual(dd[i, j, k], term(d, o[i], o[j], o[k]))
        for i, r in enumerate(o):
            values = {}
            for j in range(i+1, len(o)):
                s = o[j]
                self.assertEqual(pp[i, j], term(p, r, s))
                u = reference_fill(w, b-w[r]-w[s],
                                   {k: term(d, r, s, k) for k in o[j+1:]})
                self.assertEqual(exact.U[i, j], u)
                self.check_up(U[i, j], u)
                values[s] = term(p, r, s) + u
            v = reference_fill(w, b-w[r], values)
            self.assertEqual(exact.V[i], v)
            self.check_up(V[i], v)

    def test_ckp2_strong_bounds_rounding(self):
        p = np.array([[0, 10, 65], [0, 0, 19], [0, 0, 0]])
        d = np.zeros((3,)*3, dtype=np.int64)
        d[0, 1, 2] = 63
        w = [39, 40, 10]
        natural = [0, 1, 2]
        q = bounds_exact(p, d, w, 81, natural)
        self.assertEqual(q.U[0, 1], F(63, 5))
        self.assertEqual(q.V.tolist(), [F(2077, 25), 19, 0])
        self.check_bounds(p, d, w, 81, natural)
        self.check_bounds(p, d, w, 81, [2, 0, 1])

    def test_empty_pair_keeps_fractional_pair_profit(self):
        p = np.array([[0, 48, 100], [0, 0, 37], [0, 0, 0]])
        d = np.zeros((3,)*3, dtype=int)
        d[0, 1, 2] = 61
        w = [23, 50, 41]
        q = bounds_exact(p, d, w, 63, [0, 1, 2])
        self.assertFalse(q.U.any())
        self.assertEqual(q.V.tolist(), [F(4000, 41), F(481, 41), 0])
        self.check_bounds(p, d, w, 63, [0, 1, 2])
        self.check_bounds(p, d, w, 0, [0, 1, 2])
        self.check_bounds(p, d, w, 10**50, [0, 1, 2])
        self.check_bounds(np.zeros((1, 1), int), np.zeros((1,)*3, int), [2], 1, [0])

    def test_integer_residual_counterexample_and_ties(self):
        p = np.zeros((4, 4), int)
        d = np.zeros((4,)*3, int)
        d[0, 1, 2:] = 1
        w = [2]*4
        prepared = Prepared(p, d, np.array(w, dtype=np.int64))
        for start, order in enumerate(([0, 2, 1, 3], [1, 2, 0, 3],
                                       [2, 3, 0, 1], [3, 2, 0, 1])):
            self.assertEqual(prepared.order_for(start), order)
            self.check_bounds(p, d, w, 7, order)
        u = prepared.bounds_exact(7, [0, 1, 2, 3]).U[0, 1]
        self.assertEqual(u, F(3, 2))
        mass = F(3, 4)
        y = 2 * mass**3
        self.assertEqual(y, F(27, 32))
        self.assertGreater(y, 1 * mass)
        self.assertLessEqual(y, u * mass)

    def test_all_starts_and_exact_reindexing(self):
        p = np.zeros((5, 5), np.int16)
        d = np.zeros((5,)*3, np.int16)
        p[0, 1], p[0, 2], p[1, 3], p[2, 4] = 2, 1, 4, 5
        d[0, 2, 4], d[0, 1, 3], d[1, 2, 3], d[0, 3, 4] = 11, 4, 6, 1
        w = [2, 5, 4, 3, 1]
        for start in range(5):
            order = order_for(p, d, w, np.int64(start))
            self.assertEqual(order, reference_order(p, d, w, start))
            self.check_bounds(p, d, w, 7, order)
        self.check_bounds(p, d, w, 8, [4, 1, 3, 2, 0])

    def test_packing_cross_products_and_wide_integer_fallback(self):
        p = np.zeros((4, 4), np.int64)
        d = np.zeros((4,)*3, np.int64)
        high = 2**63 - 1
        p[1, 2] = p[2, 3] = high
        p[1, 3] = high - 1
        d[0, 1, 2] = d[0, 2, 3] = d[0, 1, 3] = high
        for w in ([2, 3, 5, 7], [1, high-1, high, high-2]):
            o = order_for(p, d, w, 0)
            self.assertEqual(o, reference_order(p, d, w, 0))
            self.check_bounds(p, d, w, sum(w)-3, o)
        # Two ratios indistinguishable in binary64, exact tie breaking would be wrong.
        p.fill(0)
        d.fill(0)
        p[1, 2] = 1
        self.assertEqual(order_for(p, d, [1, high-1, high, 1], 0), [0, 3, 2, 1])
        d = d.astype(object)
        d[0, 1, 2] = 10**400
        self.assertEqual(bounds_exact(p, d, [1]*4, 4, range(4)).U[0, 1], 10**400)
        with self.assertRaises(OverflowError):
            bounds(p, d, [1]*4, 4, range(4))

    def test_prepared_reuse_and_int64_boundary(self):
        limit = (2**63-1)//16  # max(W)^2 = n max(W) = 16
        w = [2,1,4,3]
        p = np.zeros((4,4), np.int64)
        p[0,3] = 8
        d = np.zeros((4,4,4), np.int64)
        for h in (limit,limit+1):
            d[0,1,2],d[0,1,3] = h,5
            prepared = Prepared(p,d,w)
            self.assertEqual(prepared._fast,h==limit)
            for b,first in ((6,0),(8,1),(5,2),(6,0)):
                order = prepared.order_for(first)
                self.assertEqual(order, reference_order(p,d,w,first))
                self.check_bounds(p,d,w,b,order)
                fast = prepared.bounds_exact(b, order)
                slow = Prepared(p,d,w)
                slow._fast = False
                for a, z in zip(fast, slow.bounds_exact(b, order)):
                    np.testing.assert_array_equal(a,z)

    def test_reject_duplicate_representations_and_invalid_inputs(self):
        p = np.zeros((3, 3), int)
        d = np.zeros((3,)*3, int)
        w = [1]*3
        for ix in ((1, 0), (1, 1), (0, 2, 1), (1, 0, 2), (0, 0, 2), (0, 2, 2)):
            a = p if len(ix) == 2 else d
            a[ix] = 1
            with self.assertRaises(ValueError):
                Prepared(p, d, w)
            a[ix] = 0
        for bad in ([0, 1, 1], [1, -1, 1], [1, 1, 1.0], [1, True, 1]):
            with self.assertRaises(ValueError):
                Prepared(p, d, bad)
        prepared = Prepared(p, d, w)
        for o in ([0, 0, 1], [0, 1], [True, 0, 2], [0, 1, 3]):
            with self.assertRaises(ValueError):
                prepared.bounds(1, o)
        with self.assertRaises(ValueError):
            prepared.order_for(-1)
        with self.assertRaises(ValueError):
            prepared.bounds(-1, range(3))
        with self.assertRaises(ValueError):
            prepared.bounds(1.5, range(3))


if __name__ == '__main__':
    unittest.main()
