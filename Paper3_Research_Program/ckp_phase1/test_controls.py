"""Independent exhaustive and LP checks on synthetic canonical instances."""
from fractions import Fraction
from itertools import combinations
import json
from math import comb, floor, inf, nextafter
import os
import sys
from time import process_time
import unittest
from unittest.mock import patch

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np

if __package__:
    from . import controls as ctl
else:
    import controls as ctl
from warm import exact_score, warm


ARMS = (ctl.solve_b1, ctl.solve_b2, ctl.solve_b3, ctl.solve_b4)


def random_case(rng, n, density, percent):
    def terms(degree):
        result = np.zeros((n,) * degree, dtype=np.int64)
        support = np.array(list(combinations(range(n), degree)))
        size = round(len(support) * density / 100)
        cells = rng.choice(len(support), size=size, replace=False)
        result[tuple(support[cells].T)] = rng.integers(1, 101, size)
        return result

    w = rng.integers(10, 51, n)
    cap = max(int(w.max()), int(w.sum()) * percent // 100)
    return rng.integers(1, 101, n), terms(2), terms(3), w, cap


def astra(n, k, heavy):
    """R43 Astra §6.2 symmetric case and §8.1 one heavy item (last)."""
    w = np.full(n, 10)
    p = np.triu(np.full((n, n), 1 if heavy else 2), 1)
    d = np.zeros((n, n, n), dtype=np.int64)
    if n >= 3:
        d[tuple(np.array(list(combinations(range(n), 3))).T)] = 1 if heavy else 6
    if heavy:
        w[-1] = 20
        d[:, :, -1] *= 100
    return np.ones(n, dtype=int), p, d, w, 10*k


def exhaustive(data):
    """Maximum for each feasible cardinality, independent of warm.exact_score."""
    c, p, d, w, b = data
    maxima = []
    for k in range(len(w)+1):
        best = -1
        for s in combinations(range(len(w)), k):
            if sum(int(w[i]) for i in s) <= b:
                best = max(best, sum(int(c[i]) for i in s)
                           + sum(int(p[ij]) for ij in combinations(s, 2))
                           + sum(int(d[ijk]) for ijk in combinations(s, 3)))
        if best < 0:
            break
        maxima.append(best)
    return maxima


def solve(fn, data, start=None):
    bits, lb = start if start is not None else warm(*data)
    return fn(*data, deadline=process_time()+20, warm_bits=bits, warm_score=lb)


class Controls(unittest.TestCase):
    def check_report(self, fn, data, start, result, optimum):
        json.dumps(result, allow_nan=False)
        self.assertEqual(result['arm'], fn.__name__[-2:].upper())
        self.assertIsInstance(result['telemetry'], dict)
        self.assertIn(result['status'], ('optimal', 'timelimit', 'certified', 'incomplete'))
        upper, numerical = result['certified_upper'], result['numerical_upper']
        bits, score = result['best_bits'], result['best_score']
        self.assertIs(type(upper), int)
        self.assertIs(type(score), int)
        self.assertIsInstance(bits, list)
        self.assertTrue(all(type(i) is int for i in bits))
        self.assertEqual(exact_score(*data, bits), score)
        self.assertGreaterEqual(score, start[1])
        self.assertLessEqual(score, optimum)
        self.assertGreaterEqual(upper, optimum)
        if numerical is not None:
            self.assertIs(type(numerical), float)
            self.assertGreaterEqual(numerical, score-0.25)
        self.assertIs(result['certified_closed'], upper == score)
        self.assertIs(result['numerical_closed'], result['status'] == 'optimal' or
                      (numerical is not None and numerical < score+1-1e-6))

    def test_all_arms_against_exhaustive_optima(self):
        rng = np.random.default_rng(4401)
        # Rotate capacities across densities, including both extremes at each n.
        capacities = [20, 35, 50, 70, 90]
        cases = [random_case(rng, n, (25, 50, 75, 100)[(i+n) % 4], cap)
                 for n in range(5, 11) for i, cap in enumerate(capacities)]
        cases.extend([astra(8, 5, False), astra(8, 5, True)])
        self.assertEqual(exhaustive(cases[-2])[-1], 85)
        self.assertEqual(exhaustive(cases[-1])[-2:], [311, 25])
        for idx, data in enumerate(cases):
            maxima = exhaustive(data)
            start = warm(*data)
            for fn in ARMS:
                with self.subTest(case=idx, arm=fn.__name__):
                    result = solve(fn, data, start)
                    self.check_report(fn, data, start, result, max(maxima))
                    self.assertEqual(result['best_score'], max(maxima))
                    if fn is ctl.solve_b4:
                        self.assertTrue(result['certified_closed'])
                        self.assertEqual(result['telemetry']['k_upper'], maxima)
                        # Small cases normally enumerate every cell. Disable
                        # enumeration to exercise all three analytic bounds.
                        with patch.object(ctl, '_CELL_LIMIT', 0):
                            bounds = solve(fn, data, start)['telemetry']['k_upper']
                        self.assertEqual(len(bounds), len(maxima))
                        for upper, optimum in zip(bounds, maxima):
                            self.assertGreaterEqual(upper, optimum)
                    else:
                        self.assertTrue(result['numerical_closed'])

    def test_all_arms_certify_tiny_instances_from_empty_start(self):
        for n, k in [(2, 2), (5, 0), (5, 5)]:
            data = astra(n, k, False)
            start = ([0] * n, 0)
            for fn in ARMS:
                with self.subTest(n=n, k=k, arm=fn.__name__):
                    result = solve(fn, data, start)
                    self.check_report(fn, data, start, result, max(exhaustive(data)))
                    self.assertTrue(result['certified_closed'])

    def test_distinct_deterministic_starts(self):
        d = np.zeros((6,)*3, dtype=int)
        d[1, 3, 4] = 10
        w = np.array([4, 8, 1, 6, 2, 3])
        self.assertEqual(list(ctl._starts(d, w, 4)), [0, 1, 2, 4])
        self.assertEqual(list(ctl._starts(d, w, 3)), [0, 1, 2])
        self.assertEqual(list(ctl._starts(d*0, w*0+1, 4)), [0, 1, 2, 3])

    def test_b2_ranks_unfloored_bounds_and_permutes_start(self):
        # LP values are 14/5 and 2. Both floor to 2.
        data = (np.ones(2, int), np.array([[0, 2], [0, 0]]), np.zeros((2,)*3, int),
                np.array([3, 5]), 6)
        with patch.object(ctl, '_binary', return_value=([0, 1], 'timelimit', 1., 1.5)) as mip:
            result = solve(ctl.solve_b2, data, ([1, 0], 1))
        self.assertEqual(mip.call_args.args[1], [0, 1])
        self.assertEqual(result['telemetry']['selected'], 1)
        self.assertEqual(result['best_bits'], [1, 0])
        self.assertEqual((result['certified_upper'], result['numerical_upper']), (2, 1.5))
        self.assertTrue(result['numerical_closed'])
        self.assertFalse(result['certified_closed'])

    @staticmethod
    def joint_case():
        # Single-order optima 723/71, 81/8, 17/2. Joint optimum 63/8 at
        # x=(3/4,0,3/4). Equating x *positions* would change this value.
        d = np.zeros((3,)*3, int)
        d[0, 1, 2] = 5
        p = np.array([[0, 2, 9], [0, 0, 4], [0, 0, 0]])
        return np.array([4, 0, 2]), p, d, np.array([2, 1, 2]), 3

    def test_joint_strictly_stronger_than_best_order(self):
        data = self.joint_case()
        for fn, upper in zip(ARMS, [10, 8, 7, 6]):
            result = solve(fn, data, ([0, 0, 0], 0))
            self.assertEqual((result['certified_upper'], result['best_score']), (upper, 6))
            self.assertEqual(result['certified_closed'], fn is ctl.solve_b4)
            if fn is ctl.solve_b2:
                self.assertEqual(result['telemetry']['selected'], 2)
            if fn is ctl.solve_b3:
                self.assertAlmostEqual(result['telemetry']['lp_value'], 63/8)

    def test_joint_lift_rows_and_dual_repairs(self):
        c, p, d, w, b = self.joint_case()
        prepared = ctl.Prepared(p, d, w)
        blocks = []
        for first in range(3):
            perm = prepared.order_for(first)
            o = prepared.bounds_exact(b, perm)
            blocks.append((perm, ctl.assemble(c[perm], w[perm], b, o)))
        system = ctl._joint_system(blocks)
        A, rhs, obj = system
        self.assertEqual(A.shape, (13, 13))
        x = np.array([0, 1, 1])
        z = np.concatenate([x, *(ctl._lift(s, x[r])[3:] for r, s in blocks), [6]])
        self.assertEqual(obj @ z, 6)
        self.assertTrue(np.all(A @ z <= rhs))
        self.assertTrue(np.all((A @ z)[4::4] == 0))
        val, _, dual = ctl._joint_linear(system, 3, process_time()+3)
        self.assertAlmostEqual(val, 63/8)
        # Break sign, normalization and v/s dual inequalities. Even arbitrary
        # multipliers must bound the continuous optimum after repair.
        for suggestion in (dual, [0.]*13, [-1., 5., 3., 1., -0.1]*2 + [2., 3., 0.2],
                           [v + 1e-8*(i % 3 - 1) for i, v in enumerate(dual)]):
            upper = ctl._joint_dual(system, 3, 3, suggestion)
            self.assertIsInstance(upper, Fraction)
            self.assertGreaterEqual(upper, Fraction(63, 8))

    def test_joint_fractional_gates_lift_exactly(self):
        data = random_case(np.random.default_rng(442), 9, 100, 65)
        c, p, d, w, b = data
        prepared = ctl.Prepared(p, d, w)
        blocks = []
        for start in ctl._starts(d, w, 3):
            order = prepared.order_for(start)
            gates = prepared.bounds_exact(b, order)
            blocks.append((order, ctl.assemble(c[order], w[order], b, gates)))
        A, rhs, _ = ctl._joint_system(blocks)
        self.assertTrue(any(not a.is_integer() for a in A.data))
        for sample in (warm(*data), ([0]*9, 0)):
            z = list(map(Fraction, ctl._joint_lift(blocks, *sample)))
            self.assertEqual(z[-1], sample[1])
            for row in range(A.shape[0]):
                lhs = sum(Fraction(A.data[i]) * z[A.indices[i]]
                          for i in range(A.indptr[row], A.indptr[row+1]))
                self.assertLessEqual(lhs, rhs[row])
                if row and row % len(blocks[0][1][1]) == 0:
                    self.assertEqual(lhs, 0)

    def test_extreme_multipliers_keep_exact_bound(self):
        data = np.ones(2, int), np.zeros((2, 2), int), np.zeros((2,)*3, int), np.full(2, 10), 20
        for fn in ARMS[:3]:
            if fn is ctl.solve_b3:
                # Dividing by a tiny epigraph weight magnifies a unit capacity price.
                lp, mip = '_joint_linear', '_joint_binary'
                prices = [1., 0., sys.float_info.min, 0., 0.]
                high = 20 / Fraction(sys.float_info.min)
            else:
                lp, mip = '_linear', '_binary'
                prices = [sys.float_info.max, 0.]
                high = 20 * int(sys.float_info.max)
            for dual, expected in [(None, None), (12., 12.), (1.875, 2.)]:
                with self.subTest(arm=fn.__name__, dual=dual), \
                     patch.object(ctl, lp, return_value=(0., [0., 0.], prices)), \
                     patch.object(ctl, mip, return_value=([1, 1], 'timelimit', 2., dual)):
                    out = solve(fn, data)
                    self.assertEqual(out['certified_upper'], high)
                    self.assertEqual(out['telemetry']['scip_dual'], dual)
                    self.assertEqual(out['numerical_upper'], expected)
                    json.dumps(out, allow_nan=False)
        # The nearest float is finite here, but its successor is infinity.
        self.assertIsNone(ctl._upper_float(Fraction(nextafter(inf, 0.)) + 1))

    def test_exact_profit_rounds_up_above_binary64_integer_range(self):
        # Split across ten items so each LP coefficient is below 1e15.
        total, n = 2**53 + 1, 10
        c = np.full(n, total // n)
        c[-1] += total % n
        data = c, np.zeros((n, n), int), np.zeros((n,)*3, int), np.full(n, 10), 10*n
        for fn in ARMS[:3]:
            with self.subTest(arm=fn.__name__):
                out = solve(fn, data)
                self.assertEqual(out['best_score'], total)
                self.assertEqual(out['certified_upper'], total)
                self.assertEqual(out['numerical_upper'], nextafter(float(total), inf))
                self.assertGreaterEqual(out['numerical_upper'], out['best_score'])

    def test_mip_interruptions_return_lp_and_input_incumbent(self):
        data = self.joint_case()
        for solve_fn, name, bound in [(ctl.solve_b1, '_binary', 10),
                                      (ctl.solve_b3, '_joint_binary', 7)]:
            with patch.object(ctl, name, side_effect=ctl.Incomplete('MIP interrupted')):
                out = solve(solve_fn, data, ([0, 0, 0], 0))
            self.assertEqual((out['best_bits'], out['best_score']), ([0, 0, 0], 0))
            self.assertEqual(out['certified_upper'], bound)
            self.assertEqual(out['telemetry']['mip_stop'], 'MIP interrupted')

    def test_interrupted_later_order_and_mip_preserve_first_lp(self):
        data = self.joint_case()
        start = warm(*data)
        linear = ctl._linear

        def first_only(*args):
            if lp.call_count > 1:
                raise ctl.Incomplete('next LP interrupted')
            return linear(*args)

        with patch.object(ctl, '_linear', side_effect=first_only) as lp, \
             patch.object(ctl, '_binary', side_effect=ctl.Incomplete('no MIP time')):
            result = solve(ctl.solve_b2, data, start)
        self.assertEqual(result['telemetry']['starts'], [0])
        self.assertEqual(result['certified_upper'], 10)
        self.assertAlmostEqual(result['numerical_upper'], 723/71)
        self.assertEqual(result['best_bits'], list(start[0]))

    def test_crossing_price_for_cardinality_constrained_lp(self):
        # The best price is (13-8)/(4-1), strictly between 0 and both q/w.
        for scale in [1, 2**60]:
            value = ctl._knapsack([8*scale, 13*scale], [1, 4], 2, 1)
            self.assertEqual(value, Fraction(29*scale, 3))

    def test_b4_partial_enumeration(self):
        # At k=8, r=3 alone has 2312 feasible subsets. The bound has to
        # cover omitted subsets even when other cells are completely solved.
        c, p, d, _, _ = random_case(np.random.default_rng(4404), 16, 75, 50)
        w = np.tile([10, 11, 12, 13, 14, 15, 16, 13], 2)
        data = c, p, d, w, 102
        maxima = exhaustive(data)
        start = warm(*data)
        result = solve(ctl.solve_b4, data, start)
        self.check_report(ctl.solve_b4, data, start, result, max(maxima))
        info = result['telemetry']
        self.assertTrue(0 < info['enumerated'] <= 20_000)
        self.assertEqual(info['k_max'], len(maxima)-1)
        self.assertLess(info['fully_enumerated'], len(maxima))
        self.assertEqual(len(info['k_upper']), len(maxima))
        for k, best in enumerate(maxima):
            self.assertGreaterEqual(info['k_upper'][k], best)
        self.assertEqual(info['k_upper'][8], cardinality_bound(data, 8))

    def test_b4_exact_cell_counts_and_saturation(self):
        w = sorted([10, 11, 12, 13, 14, 15, 16, 13] * 2)
        prefix = [sum(w[:i]) for i in range(len(w)+1)]
        counts = {r: size for r, size, _ in ctl._cells(w, prefix, 102, 8, process_time()+2)}
        self.assertEqual(counts, {0: 1, 1: 64, 2: 775, 3: 2312, 4: 1318, 5: 76})
        cells = ctl._cells([1]*80, list(range(81)), 44, 44, process_time()+2)
        for r, size, _ in cells:
            self.assertEqual(size, min(ctl._COUNT_CAP, comb(44, r)*comb(36, r)))

    def test_b4_aggregate_overflow(self):
        c, p, d, w, b = astra(7, 5, False)
        data = c * 2**58, p * 2**58, d * 2**58, w, b
        self.assertEqual(solve(ctl.solve_b4, data)['certified_upper'], 85 * 2**58)
        for fn in ARMS[:3]:
            # R43's coefficient limit prevents these numerical LPs.
            result = solve(fn, data)
            self.assertIsNone(result['numerical_upper'])
            self.assertGreaterEqual(result['certified_upper'], 85 * 2**58)

    def test_b4_deadline_keeps_unprocessed_cardinalities(self):
        data = astra(8, 5, True)
        out = ctl.solve_b4(*data, deadline=process_time(), warm_bits=[0]*8, warm_score=0)
        self.assertEqual(out['status'], 'timelimit')
        info = out['telemetry']
        self.assertEqual(info['enumerated'], 0)
        self.assertEqual(len(info['k_upper']), 6)
        self.assertTrue(all(u >= f for u, f in zip(info['k_upper'], exhaustive(data))))
        self.assertEqual(out['certified_upper'], max(info['k_upper']))

    def test_original_astra_examples(self):
        for heavy, optimum in [(False, 81_400), (True, 98_526)]:
            data = astra(80, 44, heavy)
            # By monotonicity within each class only 44 lights or the heavy
            # item plus 42 lights can win. The latter has cardinality 43.
            witness = [1]*42 + [0]*37 + [1] if heavy else [1]*44 + [0]*36
            self.assertEqual(exact_score(*data, witness), optimum)
            start = warm(*data)
            for fn in ARMS:
                with self.subTest(heavy=heavy, arm=fn.__name__):
                    result = lp_or_count(fn, data, start)
                    self.check_report(fn, data, start, result, optimum)
                    if fn is ctl.solve_b4:
                        self.assertEqual(result['telemetry']['k_max'], 44)
                        if heavy:
                            self.assertEqual(result['telemetry']['k_upper'][44], 14_234)
                            self.assertGreaterEqual(result['telemetry']['k_upper'][43], optimum)
                        else:
                            self.assertTrue(result['certified_closed'])

    def test_n80_cpu_smoke(self):
        data = random_case(np.random.default_rng(4480), 80, 25, 30)
        start = warm(*data)
        seconds = {}
        for fn in (ctl.solve_b4, ctl.solve_b1, ctl.solve_b3):
            begin = process_time()
            result = lp_or_count(fn, data, start)
            seconds[result['arm']] = elapsed = process_time()-begin
            self.assertLess(elapsed, 5)
            self.assertGreaterEqual(result['certified_upper'], start[1])
            if fn is not ctl.solve_b4:
                self.assertGreaterEqual(result['telemetry']['lp_value'], start[1]-1e-6)
        print('Synthetic n=80 CPU seconds (B1, B3 LP only)', seconds)


def lp_or_count(fn, data, start):
    # Charge actual setup, LP and certification. SCIP spends the remaining
    # budget by design, so stop exactly at its entry for these LP tests.
    if fn is ctl.solve_b4:
        return solve(fn, data, start)
    name = '_joint_binary' if fn is ctl.solve_b3 else '_binary'
    with patch.object(ctl, name, side_effect=ctl.Incomplete('LP only')) as mip:
        result = solve(fn, data, start)
        mip.assert_called_once()
        return result


def cardinality_bound(data, k):
    """Independent scalar B4 oracle. Enumerate all exact line intersections."""
    c, p, d, w, b = data
    w = list(map(int, w))
    items = range(len(w))

    def top(values, count):
        return sum(sorted(values, reverse=True)[:count])

    def H(q, cap, count):
        prices = {Fraction(0)}
        for i, j in combinations(q, 2):
            if w[i] != w[j]:
                price = Fraction(q[i]-q[j], w[i]-w[j])
                if price > 0:
                    prices.add(price)
        return min(t*cap + top((q[i]-t*w[i] for i in q), count) for t in prices)

    pure = sum(top(map(int, a.flat), comb(k, degree))
               for degree, a in enumerate((c, p, d), 1))
    pair = {i: {} for i in items}
    nested = {i: {} for i in items}
    for i, j in combinations(items, 2):
        q = {l: int(d[tuple(sorted((i, j, l)))]) for l in items if l not in (i, j)}
        base = 3*int(p[i, j])
        pair[i][j] = pair[j][i] = base + top(q.values(), k-2)
        nested[i][j] = nested[j][i] = base + H(q, b-w[i]-w[j], k-2)
    pair_v = {i: 6*int(c[i]) + top(pair[i].values(), k-1) for i in items}
    nested_v = {i: 6*int(c[i]) + H(nested[i], b-w[i], k-1) for i in items}
    return min(pure, floor(H(pair_v, b, k)/6), floor(H(nested_v, b, k)/6))


if __name__ == '__main__':
    unittest.main()
