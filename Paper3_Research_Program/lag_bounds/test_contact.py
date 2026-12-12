"""Small deterministic contact fixtures. Solver backend is replaced by a stub."""

import unittest
from unittest.mock import patch
import numpy as np
from scipy.optimize import OptimizeResult
import contact_lp as lp
from contact import (
    matching,
    repair,
    verify_prices,
    pair_range,
    pairs_for,
    trial_packing,
    families,
    PANEL,
    CLOSED,
    tables,
    lengths,
    Q,
)
from certificate import certify


class Checks(unittest.TestCase):
    def verify(self, C, D, edges, p, scale, expected):
        dc, dd = lengths(C), lengths(D)
        n = len(dc) + len(dd)
        r = np.ones((n, n), bool)
        L = np.full((n, n), -100000, dtype=int)
        for (i, j), (lo, hi) in edges.items():
            r[i, j] = r[j, i] = False
            L[i, j] = lo
            L[j, i] = -hi
        pairs = pairs_for(C, D, r, L)
        mat, cover = matching(dc, dd, pairs)
        self.assertEqual(sum(cover), sum(dc))
        self.assertEqual(len(set(mat)), sum(dc))
        num, q = repair(dc, dd, pairs, p, scale)
        self.assertEqual(num, expected)
        self.assertEqual(verify_prices(C, D, r, L, p, q, scale), expected // scale)
        self.assertLess(expected // scale, sum(cover))
        with self.assertRaises(ValueError):
            verify_prices(C, D, r, L, [0] * len(p), [0] * len(pairs), scale)
        with self.assertRaises(ValueError):
            repair(dc, dd, pairs, [-1] + p[1:], scale)
        with self.assertRaises(ValueError):
            verify_prices(C, D, r, L, p, q[:-1], scale)

    def test_strict_lag(self):
        self.verify(
            [(0, 0, 3), (1, 0, 1)],
            [(2, 0, 1), (3, 0, 1), (4, 0, 2)],
            {(0, 2): (-10, 0), (0, 3): (2, 10), (0, 4): (-10, 10), (1, 4): (-10, 10)},
            [2, 0, 2, 1, 0, 0, 1, 1],
            2,
            7,
        )

    def test_strict_plain(self):
        C = [(i, 0, 3 if not i else 2) for i in range(4)]
        D = [(i, 0, 3) for i in range(4, 7)]
        self.verify(
            C,
            D,
            {(i, j): (-12, 12) for j in range(4, 7) for i in (0, j - 3)},
            [1, 0, 1] + 6 * [0] + [0, 1, 0] * 3,
            1,
            8,
        )

    def test_offset_shift(self):
        r = np.zeros((2, 2), bool)
        L = np.array([[0, 3], [-4, 0]])
        C = [(0, 5, 8)]
        D = [(1, 1, 3)]
        self.assertEqual(pair_range(C[0], D[0], r, L), (-1, 0))
        self.assertEqual(verify_prices(C, D, r, L, [0] * 5, [2], 1), 2)
        with self.assertRaises(ValueError):
            verify_prices(C, D, r, L, [0] * 5, [1], 1)
        with self.assertRaises(ValueError):
            pairs_for(C, C, r, L)

    def test_unmatched(self):
        m, c = matching([2, 1], [2], [(0, 0, 0, 1), (1, 0, 0, 0)])
        self.assertEqual((m.count(-1), sum(c)), (1, 2))
        self.assertEqual(matching([1], [], []), ([-1], [0]))
        m, c = matching([1], [2], [])
        self.assertEqual(sum(c), 0)

    def test_second_family(self):
        d = np.array([2, 1, 3, 1])
        h = np.array([[0, 1, 1, 0], [1, 0, 0, 0], [1, 0, 0, 1], [0, 0, 1, 0]])
        L = np.full((4, 4), -1000)
        r = h == 0
        D = families([(0, 0, 2)], d, r, h, L)
        self.assertEqual(D, [(3, 0, 1), (1, 0, 1)])
        self.assertEqual(certify(D, d, r, L), 2)

    def test_lp_wiring(self):
        def stub(c, A_ub, b_ub, method, options):
            self.assertEqual(options["threads"], 1)
            self.assertEqual(method, "highs-ds")
            self.assertEqual(c.tolist(), [-1, -2, -1])
            self.assertTrue(np.all(b_ub == 1))
            self.assertEqual(
                A_ub.toarray().T.tolist(), [[1, 0, 0, 1, 1], [1, 1, 1, 1, 1], [0, 1, 1, 0, 1]]
            )
            return OptimizeResult(
                status=0,
                success=True,
                x=np.array([0, 1, 0]),
                ineqlin=dict(marginals=np.array([-1, -1, 0, 0, 0])),
            )

        args = ([2], [2], [(0, 0, -1, 1)])
        with patch.object(lp, "linprog", stub):
            p, info = lp.optimize(*args, 1e6)
        self.assertEqual(p, [Q, Q, 0, 0])
        self.assertTrue(info["complete"])
        self.assertEqual(trial_packing(*args, info["_packing"]), (2 * Q, Q))
        self.assertEqual(trial_packing(*args, [(0, 0, 1, Q), (0, 0, -1, Q)]), (2 * Q, 2 * Q))
        with self.assertRaises(ValueError):
            trial_packing(*args, [(0, 0, 2, Q)])
        self.assertTrue(lp.optimize(*args, -1)[1]["timed_out"])
        self.assertEqual(lp.optimize([2], [], [], 1e6)[1]["status"], "empty")
        with self.assertRaises(ValueError):
            lp.optimize([2], [2], [(0, 0, 1, 3)], 1e6)

    def test_roster(self):
        rows = [
            f"cumulative-lifting-checker-master/instances/testset_ubo{s}_converted/psp{i}.cons"
            for s, i, *_ in (*CLOSED, *PANEL)
        ]
        tables(rows)
        with self.assertRaises(ValueError):
            tables(rows[1:])


if __name__ == "__main__":
    unittest.main()
