"""Deterministic wiring checks, with no real scheduling instances."""
import unittest
from itertools import combinations

import numpy as np

from certificate import (certify, close_lags, matrices, parse, screen, verify_row, window)


class Wiring(unittest.TestCase):
    def test_short_violation(self):
        # Row RHS 3, resource capacity 2. The pair fits the resource but violates the row.
        a, b = np.ones((4, 1), dtype=int), np.array([2])
        with self.assertRaisesRegex(ValueError, 'invalid occupancy'):
            verify_row(a, b, np.array([2, 2, 1, 1]), 3)
        self.assertGreater(verify_row(a, b, np.array([2, 1, 1, 1]), 3), 0)

    def test_zero_lag_and_strongest_duplicate(self):
        L = close_lags(4, np.array([[1, 0, 2], [2, -1, 3], [2, 2, 3], [3, -1, 4]]))
        self.assertEqual(L[0, 3], 1)
        self.assertLess(L[3, 0], -1000)
        with self.assertRaises(ValueError):
            close_lags(2, np.array([[1, 1, 2], [2, 0, 1]]))

    def test_pairs(self):
        d = np.array([3, 4, 1])
        dem = np.array([[1], [1], [2]])
        cap = np.array([2])
        L = close_lags(3, np.array([[1, 2, 2]]))
        r, h = matrices(d, cap, dem, L)
        self.assertEqual(h[0, 1], 1)
        self.assertEqual(h[2, 1], 0)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            certify([(0, 0, 3), (1, 0, 4)], d, r, L)
        self.assertEqual(certify([(0, 0, 2), (1, 0, 4)], d, r, L), 6)

    def test_strict_witness(self):
        pairs = [(i, j) for i, j in combinations(range(6), 2) if i // 2 != j // 2]
        a = np.array([[int(i in e) for e in pairs] for i in range(6)])
        s = screen(np.full(6, 2), np.ones(12, dtype=int), a,
                   np.array([[i, 1, i + 1] for i in (1, 3, 5)]), np.ones(6, dtype=int))
        self.assertEqual((max(s['resource']), max(s['lag_clique']), s['critical_path'],
                          s['slices']), (6, 6, 3, 9))

    def test_window(self):
        d = np.array([4, 4, 4])
        self.assertEqual(window([1, 2], np.array([0, 3, 3]), np.zeros(3, int), d), 11)
        self.assertEqual(window([0, 1, 2], np.array([0, 4, 4]), np.array([1, 3, 5]), d), 15)

    def test_parser(self):
        data = (b'n_res=5;rcap=[1,1,1,1,1];n_tasks=3;dur=[0,1,0];rr=[|'
                + b'0,1,0|' * 5 + b']; dcons=[|1,0,2|2,1,3|];n_dc=2;')
        d, cap, a, L, w, rhs = parse(data, b'1\n1 1\n', 1)
        self.assertEqual((d @ w, rhs, L.shape), (1, 1, (2, 3)))
        with self.assertRaises(ValueError):
            parse(data, b'1\n1 1\n1 1\n', 1)


if __name__ == '__main__':
    unittest.main()
