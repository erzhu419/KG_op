"""Synthetic arithmetic, separation, exhaustive and CPU-budget checks for H2."""
from fractions import Fraction
from itertools import combinations, product
import json
from math import floor
from pathlib import Path
import sys
from time import process_time
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import h2_dual_proj as h2
else:
    import h2_dual_proj as h2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from ordered.warm import exact_score, warm
finally:
    sys.path.pop(0)


def random_case(seed, n, density=1., capacity=.4):
    rng = np.random.default_rng(seed)
    w = rng.integers(1, 51, n)
    c = rng.integers(0, 100, n)
    p = np.triu(rng.integers(0, 200, (n, n)), 1)
    d = np.zeros((n, n, n), dtype=np.int64)
    i, j = np.triu_indices(n, 1)
    row, l = np.nonzero(j[:, None] < np.arange(n))
    d[i[row], j[row], l] = rng.integers(0, 600, len(l)) * (rng.random(len(l)) < density)
    if density < 1:
        p *= rng.random(p.shape) < density
        c *= rng.random(c.shape) < density
    return c, p, d, w, int(w.sum()*capacity)


def reference(n, heavy):
    """R43 diagnosis §6.2 and §8.1, also scaled down for brute force."""
    c = np.ones(n, dtype=np.int64)
    w = 10*c
    p = np.triu(np.full((n, n), 1 if heavy else 2), 1)
    d = np.zeros((n, n, n), dtype=np.int64)
    i, j, l = np.ogrid[:n, :n, :n]
    d[(i < j) & (j < l)] = 1 if heavy else 6
    if heavy:
        w[-1] = 20
        d[(i < j) & (j < l) & (l == n-1)] = 100
    return c, p, d, w, 440 if n == 80 else 40


def dense_case():
    """The first 20 items attain the combinatorial upper bound of 135000."""
    n = 80
    i, j, l = np.ogrid[:n, :n, :n]
    d = 100 * ((i < j) & (j < l)).astype(np.int64)
    discount = np.random.default_rng(0).random((n, n)) < .2
    discount[:20, :20] = False
    p = np.triu(100 - discount.astype(np.int64), 1)
    return np.full(n, 100), p, d, np.full(n, 50), 1000


def recovery_case():
    """Exactly 75% support in each order, with an IPM warning at k=62."""
    rng = np.random.default_rng(60203)
    n = 80
    w = rng.integers(10, 51, n)
    c = rng.integers(1, 101, n)

    def terms(degree):
        support = np.array(list(combinations(range(n), degree)))
        values = np.zeros(len(support), dtype=np.int64)
        count = len(values)*3//4
        values[:count] = rng.integers(1, 101, count)
        result = np.zeros((n,)*degree, dtype=np.int64)
        result[tuple(support.T)] = rng.permutation(values)
        return result

    return c, terms(2), terms(3), w, 1700


def exhaustive(case):
    """Independent per-cardinality oracle using canonical coefficients once."""
    c, p, d, w, b = case
    opt = {}
    for k in range(len(w)+1):
        for s in combinations(range(len(w)), k):
            if sum(int(w[i]) for i in s) <= b:
                value = sum(int(a[key]) for r, a in enumerate((c, p, d), 1)
                            for key in combinations(s, r))
                opt[k] = max(opt.get(k, 0), value)
    return opt


def direct_cut(case, k, prices, z):
    """Python integer reference for the scaled row, including ties."""
    _, _, d, w, b = case
    w = list(map(int, w))
    pairs = list(combinations(range(len(w)), 2))
    scale = h2._S
    lam = {p: max(0, round(float(x)*scale)) for p, x in zip(pairs, prices[0])}
    mu = {p: round(float(x)*scale) for p, x in zip(pairs, prices[1])}
    point = dict.fromkeys(pairs, 0) if z is None else dict(zip(pairs, z))
    a = {p: lam[p]*(b-w[p[0]]-w[p[1]]) + mu[p]*(k-2) for p in pairs}
    for e in combinations(range(len(w)), 3):
        incident = list(combinations(e, 2))
        q = scale*int(d[e])
        for p in incident:
            other, = set(e).difference(p)
            q -= lam[p]*w[other] + mu[p]
        smallest = min(point[p] for p in incident)
        ties = [p for p in incident if point[p] == smallest]
        for p in ties:
            a[p] += (max(q, 0) + len(ties)-1) // len(ties)
    return list(a.values())


class ArithmeticTests(unittest.TestCase):
    def test_exact_prices_at_fractional_breakpoints(self):
        rng = np.random.default_rng(73)
        w = np.sort(rng.integers(1, 10, (12, 7)), axis=1)
        values = rng.integers(0, 25, w.shape)
        for r in range(1, 8):
            budget = w[:, :r].sum(axis=1) + rng.integers(0, 7, len(w))
            total, a, b, mu = h2._fractional(values, w, budget, r)
            for row in range(len(w)):
                v, weights = values[row].tolist(), w[row].tolist()
                candidates = {Fraction(0)}
                for i, j in combinations(range(7), 2):
                    if weights[i] < weights[j] and v[i] < v[j]:
                        candidates.add(Fraction(v[j]-v[i], weights[j]-weights[i]))
                cap = int(budget[row])
                opt = min(price*cap + sum(sorted(x-price*y for x, y in zip(v, weights))[-r:])
                          for price in candidates)
                lam = Fraction(int(a[row]), int(b[row]))
                count = Fraction(int(mu[row]), int(b[row]))
                dual = lam*cap + r*count + sum(max(0, x-lam*y-count) for x, y in zip(v, weights))
                self.assertEqual(dual, opt)
                self.assertEqual(total[row], floor(opt))

    def test_exact_cut_on_every_feasible_subset(self):
        rng = np.random.default_rng(423)
        for n, ratio in product(range(6, 9), (.48, 1.)):
            case = random_case(n, n, .75, ratio)
            _, _, d, w, b = case
            data = h2._Problem(*case)
            pairs = list(combinations(range(n), 2))
            for k in range(3, n+1):
                initial, _ = data.initial_prices(k)
                tie_point = rng.integers(0, 3, len(pairs))/2
                priced, steps = data.price(k, tie_point, initial, process_time()+1)
                self.assertEqual(steps, h2._STEPS)
                arbitrary = rng.normal(0, 15, initial.shape)
                for prices, z in [(initial, None), (0*initial, None), (arbitrary, tie_point),
                                  (priced, tie_point), (arbitrary, rng.random(len(pairs)))]:
                    coeff = data.cut(k, prices, z)
                    self.assertEqual(coeff.tolist(), direct_cut(case, k, prices, z))
                    self.assertTrue(np.array_equal(coeff, (coeff/h2._S)*h2._S))
                    row = dict(zip(pairs, coeff.tolist()))
                    for s in combinations(range(n), k):
                        if sum(int(w[i]) for i in s) <= b:
                            left = sum(row[p] for p in combinations(s, 2))
                            cubic = sum(int(d[e]) for e in combinations(s, 3))
                            self.assertGreaterEqual(left, h2._S*cubic)

    def test_price_clipping_and_tied_residuals(self):
        case = random_case(35, 7, capacity=1.)
        data = h2._Problem(*case)
        limit = (1 << 53) // (16*data.n)
        prices = np.full((2, data.m), np.finfo(float).max)
        prices[:, ::2] *= -1
        clipped = np.sign(prices) * np.array([limit//int(data.w.max()), limit])[:, None] / h2._S
        z = np.zeros(data.m)
        self.assertEqual(data.cut(4, prices, z).tolist(), direct_cut(case, 4, clipped, z))

    def test_cut_rejects_malformed_prices_and_pair_points(self):
        data = h2._Problem(*dense_case())
        prices, z = np.zeros((2, data.m)), np.zeros(data.m)
        for bad in (prices[0], prices[:, :1], prices.T, np.full_like(prices, np.nan),
                    np.full_like(prices, np.inf)):
            with self.assertRaises(ValueError):
                data.cut(3, bad, z)
        for bad in (z[:-1], z[:, None], np.full_like(z, -np.inf)):
            with self.assertRaises(ValueError):
                data.cut(3, prices, bad)
        # An unordered comparison here used to lose the whole {0,1,2} residual.
        z[[0, 1, 79]] = [np.nan, 1., 1.]
        with self.assertRaises(ValueError):
            data.cut(3, prices, z)

    def test_master_lifts_and_completion_masks(self):
        case = random_case(7, 8, .75, .5)
        data = h2._Problem(*case)
        rng = np.random.default_rng(103)
        for k in range(3, max(exhaustive(case))+1):
            master = h2._Master(data, k)
            self.assertEqual(master.solver.getNumCol(), 8+28+1)
            A, b = h2._separate(data, rng.random(8), rng.random(28))
            self.assertGreater(len(b), 0)
            master._add(A, b)
            observed = np.zeros(28, bool)
            for s in combinations(range(8), k):
                if sum(case[3][i] for i in s) > case[4]:
                    continue
                x = np.array([int(i in s) for i in range(8)])
                z = x[data.i]*x[data.j]
                observed |= z.astype(bool)
                t = sum(case[2][e] for e in combinations(s, 3))
                lift = np.r_[x, z, t]
                for block, (matrix, rhs, scale) in enumerate(master.blocks):
                    lhs = matrix @ lift
                    self.assertTrue((lhs <= rhs*scale).all())
                    if block == 0:
                        np.testing.assert_array_equal(lhs[:9], rhs[:9])
            np.testing.assert_array_equal(master.box[8:], observed)

    def test_dual_rejection_and_exact_T_repair(self):
        data = h2._Problem(*random_case(81, 7, .75, .5))
        master = h2._Master(data, 4)
        for bad in [np.zeros(master.size+1), np.zeros((master.size, 1)),
                    *[np.full(master.size, t) for t in (np.nan, np.inf, -np.inf)]]:
            with self.assertRaises(ValueError):
                master.dual_upper(bad)
        # Recompute with Fractions from the actual HiGHS rows, independently
        # of the integer sparse blocks used by the certificate.
        rng = np.random.default_rng(555)
        trial = rng.integers(-10, 11, master.size)/8
        trial[master.cut_rows] = [.25, -1., .125]
        y = list(map(Fraction, trial.tolist()))
        for r in range(data.n+1, len(y)):
            y[r] = max(y[r], 0)
        y[master.cut_rows[0]] += 1 - sum(y[r] for r in master.cut_rows)
        reduced = list(map(Fraction, master.cost.tolist()))
        rhs = 0
        for r, price in enumerate(y):
            rhs += Fraction(master.solver.getRow(r)[2])*price
            _, cols, entries = master.solver.getRowEntries(r)
            for j, val in zip(cols, entries):
                reduced[j] -= Fraction(float(val))*price
        self.assertEqual(reduced[-1], 0)
        expected = rhs + sum(max(0, v) for v, free in zip(reduced, master.box) if free)
        self.assertEqual(master.dual_upper(trial), floor(expected))
        huge = np.full(master.size, np.finfo(float).max)
        self.assertGreater(master.dual_upper(huge), 1 << 1024)

    def test_arbitrary_and_solver_duals_bound_each_slice(self):
        rng = np.random.default_rng(845)
        for n in range(6, 9):
            case = random_case(10+n, n, .75, .65)
            data = h2._Problem(*case)
            for k, opt in exhaustive(case).items():
                if k < 3:
                    continue
                master = h2._Master(data, k)
                for _ in range(2):
                    _, y, x, z = master.solve(process_time()+2.)
                    for trial in (y, np.zeros(master.size), rng.normal(size=master.size),
                                  rng.normal(size=master.size)*1e40):
                        self.assertGreaterEqual(master.dual_upper(trial), opt)
                    prices, _ = data.price(k, z, master.prices, process_time()+1)
                    master.add_cut(data.cut(k, prices, z))
                    master._add(*h2._separate(data, x, z))

    def test_pricing_alone_strictly_tightens_cut_zero(self):
        for seed in (0, 1, 2):
            case = random_case(seed, 9, 1., .45)
            opt = exhaustive(case)
            k = max(opt)
            data = h2._Problem(*case)
            master = h2._Master(data, k)
            before, y, _, z = master.solve(process_time()+1)
            upper = master.dual_upper(y)
            prices, _ = data.price(k, z, master.prices, process_time()+1)
            master.add_cut(data.cut(k, prices, z))
            after, y, _, _ = master.solve(process_time()+1)
            self.assertLess(after, before)
            self.assertLess(master.dual_upper(y), upper)
            self.assertGreaterEqual(master.dual_upper(y), opt[k])

    def test_rounding_repairs_overweight_and_screens_losing_moves(self):
        case = random_case(7, 9, .75, .45)
        data = h2._Problem(*case)
        k = max(exhaustive(case))
        self.assertGreater(sum(sorted(data.w)[-k:]), data.B)
        x = data.w / data.w.max()
        bits = data.rounded(k, x, -1)
        self.assertEqual(sum(bits), k)
        score = exact_score(*case, bits)
        self.assertIsNone(data.rounded(k, x, score))
        self.assertEqual(data.rounded(k, x, score-1), bits)


class ArmTests(unittest.TestCase):
    def check_arm(self, case, start, seconds=.08, incomplete=False):
        bits, value = start
        opt = exhaustive(case)
        result = h2.solve_arm(*case, deadline=process_time()+seconds, finish_reserve=0.,
                              warm_bits=bits, warm_score=value)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertEqual(result['arm'], 'H2')
        self.assertIs(type(result['certified_upper']), int)
        self.assertIs(type(result['best_score']), int)
        self.assertTrue(all(type(v) is int for v in result['best_bits']))
        self.assertEqual(exact_score(*case, result['best_bits']), result['best_score'])
        upper, best = result['certified_upper'], result['best_score']
        self.assertGreaterEqual(best, value)
        self.assertLessEqual(best, max(opt.values()))
        self.assertGreaterEqual(upper, max(opt.values()))
        self.assertIs(result['certified_closed'], upper == best)
        expected = 'certified' if upper == best else 'timelimit'
        self.assertEqual(result['status'], 'incomplete' if incomplete else expected)
        numerical = result['numerical_upper']
        self.assertIs(result['numerical_closed'], numerical is not None and numerical < best+1)
        if numerical is not None:
            self.assertIs(type(numerical), float)
            self.assertGreaterEqual(Fraction(numerical), upper)
        info = result['telemetry']
        self.assertEqual(info['k_max'], max(opt))
        per_k = info['per_k_certified_upper']
        self.assertEqual(set(per_k), set(map(str, opt)))
        self.assertEqual(upper, max(best, max(per_k.values())))
        for k, true in opt.items():
            self.assertGreaterEqual(per_k[str(k)], true)
            self.assertLessEqual(per_k[str(k)], info['per_k_initial_upper'][str(k)])
            if k <= 2:
                self.assertEqual(per_k[str(k)], true)
        return result

    def test_50_exhaustive_cases(self):
        grid = product(range(5, 11), (.25, .5, .75, 1.), (.25, .7))
        cases = [random_case(500+s, n, density, ratio)
                 for s, (n, density, ratio) in enumerate(grid)]
        cases.extend([reference(8, False), reference(8, True)])
        self.assertEqual(len(cases), 50)
        priced = 0
        for index, case in enumerate(cases):
            with self.subTest(index=index):
                before = [a.copy() for a in case[:4]]
                start = warm(*case) if index % 3 else ([0]*len(case[0]), 0)
                result = self.check_arm(case, start)
                info = result['telemetry']
                if info['pricing_iters'] and result['certified_upper'] < info['cut0_global_upper']:
                    priced += 1
                for orig, a in zip(before, case):
                    np.testing.assert_array_equal(orig, a)
        self.assertGreater(priced, 0)

    def test_full_reference_instances(self):
        for heavy, optimum, count in [(False, 81400, 44), (True, 98526, 43)]:
            case = reference(80, heavy)
            bits, value = warm(*case)
            result = h2.solve_arm(*case, deadline=process_time()+3., warm_bits=bits, warm_score=value)
            self.assertEqual(result['certified_upper'], optimum)
            self.assertEqual(result['best_score'], optimum)
            self.assertEqual(sum(result['best_bits']), count)
            info = result['telemetry']
            self.assertEqual(info['k_max'], 44)
            self.assertEqual(info['per_k_certified_upper']['44'], 14234 if heavy else optimum)
            self.assertTrue(result['certified_closed'])

    def test_raw_lp_objective_below_135000_is_telemetry_only(self):
        case = dense_case()
        bits, score = warm(*case)
        self.assertEqual(score, 134999)
        self.assertEqual(exact_score(*case, [1]*20 + [0]*60), 135000)
        result = h2.solve_arm(*case, deadline=process_time()+5., warm_bits=bits, warm_score=score)
        self.assertEqual(result['certified_upper'], 135000)
        self.assertGreaterEqual(result['numerical_upper'], 135000.)
        self.assertLess(result['telemetry']['per_k_min_lp_objective']['20'], 135000.)
        self.assertIs(result['numerical_closed'], result['best_score'] == 135000)

    def test_integer_upper_rounds_up_or_is_unavailable(self):
        for profit, bound in [(2**53+1, float(2**53+2)), (int(sys.float_info.max)+1, None),
                              (1 << 1024, None)]:
            case = (np.array([profit], dtype=object), np.zeros((1, 1), int),
                    np.zeros((1, 1, 1), int), np.ones(1, int), 1)
            result = self.check_arm(case, ([0], 0))
            self.assertEqual(result['certified_upper'], profit)
            self.assertEqual(result['numerical_upper'], bound)
            self.assertFalse(result['numerical_closed'])

    def test_simplex_recovers_seed_60203(self):
        case = recovery_case()
        bits, score = warm(*case)
        result = h2.solve_arm(*case, deadline=process_time()+6., warm_bits=bits, warm_score=score)
        info = result['telemetry']
        self.assertGreaterEqual(info['simplex_retries'], 1)
        self.assertIn('62', info['per_k_cut0_upper'])
        self.assertIn('63', info['per_k_cut0_upper'])
        self.assertLessEqual(result['certified_upper'], 1935630)
        self.assertGreaterEqual(result['certified_upper'], result['best_score'])
        self.assertEqual(result['status'], 'timelimit')

    def test_failed_retry_and_time_limit_keep_analytic_bounds(self):
        case = random_case(21, 10, .75, .55)
        run, model = h2.hs.HighsStatus, h2.hs.HighsModelStatus
        for code, state, seconds, retries, incomplete in [
                (run.kWarning, model.kUnknown, 1., 1, True),
                (run.kOk, model.kUnknown, 1., 1, True),
                (run.kWarning, model.kOptimal, 1., 1, True),
                (run.kWarning, model.kUnknown, .2, 0, True),
                (run.kWarning, model.kTimeLimit, 1., 0, False)]:
            with self.subTest(code=code, state=state, seconds=seconds), \
                    patch.object(h2.hs.Highs, 'run', return_value=code) as solve, \
                    patch.object(h2.hs.Highs, 'getModelStatus', return_value=state):
                result = self.check_arm(case, ([0]*10, 0), seconds, incomplete=incomplete)
                info = result['telemetry']
                self.assertEqual(solve.call_count, 1+retries)
                self.assertEqual(info['simplex_retries'], retries)
                self.assertEqual(info['per_k_initial_upper'], info['per_k_certified_upper'])

    def test_failed_retry_retains_an_earlier_dual_certificate(self):
        case = random_case(21, 10, .75, .55)
        methods = []
        run = h2.hs.Highs.run

        def interrupt_after_first(solver):
            methods.append(solver.getOptionValue('solver')[1])
            return run(solver) if len(methods) == 1 else h2.hs.HighsStatus.kWarning

        with patch.object(h2.hs.Highs, 'run', interrupt_after_first):
            result = self.check_arm(case, ([0]*10, 0), 1., incomplete=True)
        self.assertEqual(methods, ['choose', 'choose', 'simplex'])
        info = result['telemetry']
        self.assertEqual(info['lp_solves'], 1)
        self.assertEqual(info['per_k_certified_upper']['7'], info['per_k_cut0_upper']['7'])
        self.assertLess(info['per_k_certified_upper']['7'], info['per_k_initial_upper']['7'])

    def test_tiny_and_wide_integer_inputs(self):
        for n in (1, 2, 5):
            for capacity in (0., 1.):
                case = random_case(741, n, capacity=capacity)
                result = self.check_arm(case, ([0]*n, 0))
                self.assertTrue(result['certified_closed'])
        c, p, d, w, _ = reference(8, True)
        for scale, dtype in [(1 << 57, np.uint64), (10**80, object)]:
            scaled = [np.asarray(a.astype(object)*scale, dtype=dtype) for a in (c, p, d, w)]
            for budget in (20, 40, 90):
                case = (*scaled, budget*scale)
                result = self.check_arm(case, ([0]*8, 0), incomplete=budget == 40)
                self.assertEqual(result['telemetry']['lp_solves'], 0)
                if budget == 40:
                    self.assertIn('integer range', result['telemetry']['interruption'])

    def test_budget_exhaustion_keeps_every_slice(self):
        case = random_case(21, 10, .75, .55)
        empty = ([0]*10, 0)
        result = self.check_arm(case, empty, seconds=-1)
        self.assertEqual(result['telemetry']['lp_solves'], 0)
        with patch.object(h2._Master, 'solve', side_effect=h2._Incomplete('test interruption')):
            result = self.check_arm(case, empty, incomplete=True)
        info = result['telemetry']
        self.assertEqual(info['interruption'], 'test interruption')
        self.assertEqual(info['per_k_initial_upper'], info['per_k_certified_upper'])
        self.assertGreater(len(info['active_ks']), 1)
        highest = max(info['per_k_initial_upper'].values())
        first, = info['cuts_per_k']
        self.assertEqual(info['per_k_initial_upper'][first], highest)

    def test_synthetic_80_budget(self):
        case = random_case(12, 80)
        bits, value = warm(*case)
        start = process_time()
        result = h2.solve_arm(*case, deadline=start+6., warm_bits=bits, warm_score=value)
        elapsed = process_time()-start
        info = result['telemetry']
        self.assertLess(elapsed, 6.)
        self.assertLess(info['stage_times']['baseline'], .5)
        self.assertGreaterEqual(info['pricing_iters'], 2)
        self.assertGreaterEqual(info['lp_solves'], 2)
        self.assertLess(result['certified_upper'], info['cut0_global_upper'])
        self.assertGreaterEqual(result['certified_upper'], result['best_score'])
        self.assertGreaterEqual(result['best_score'], value)
        self.assertEqual(exact_score(*case, result['best_bits']), result['best_score'])
        json.dumps(result, allow_nan=False)
        print('Synthetic n=80, CPU %.3fs, baseline %.3fs, %d LPs, %d pricing rounds, '
              'Cut-0 %d, certified %d, best %d, gap %.3f%%' %
              (elapsed, info['stage_times']['baseline'], info['lp_solves'], info['pricing_iters'],
               info['cut0_global_upper'], result['certified_upper'], result['best_score'],
               100*(result['certified_upper']/result['best_score']-1)))


if __name__ == '__main__':
    unittest.main()
