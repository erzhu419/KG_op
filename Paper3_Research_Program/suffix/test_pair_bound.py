"""Handwritten tiny wiring fixtures. Independent enumeration checks feasibility."""
from fractions import Fraction
from itertools import product
from math import floor
import unittest

from pair_bound import bounds


def enumerate_tiny(costs, groups, quotas, capacity, p):
    scores = []
    for bits in product((0, 1), repeat=len(costs)):
        if sum(c*b for c, b in zip(costs, bits)) > capacity:
            continue
        if any(sum(bits[i] for i, group in enumerate(groups) if group == g) != quotas[g]
               for g in (0, 1)):
            continue
        scores.append(sum(v for key, v in p.items() if all(bits[i] for i in key)))
    return max(scores), len(scores)


class TinyBounds(unittest.TestCase):
    def compare(self, *args):
        best, leaves = enumerate_tiny(*args)
        tree = bounds(*args, merge=False)
        self.assertEqual((tree['merges'], tree['widths'][-1]), (0, leaves))
        for name in ('raw', 'root_once', 'pair_exact', 'pair_integer', 'pair_scaled',
                     'pair_integer_before_floor', 'pair_scaled_before_floor'):
            self.assertEqual(tree[name], best, name)
        result = bounds(*args)
        exact = result['pair_exact']
        scaled, unit = result['pair_scaled_before_floor'], result['pair_integer_before_floor']
        self.assertLessEqual(best, floor(exact))
        self.assertLessEqual(exact, scaled)
        k = sum(args[2])
        for fixed, scale in ((unit,1), (scaled,result['scale'])):
            self.assertLessEqual(fixed-exact, Fraction(max(0,k-2),2*scale))
        self.assertLessEqual(scaled, unit)
        self.assertLessEqual(unit, result['raw'])
        self.assertLessEqual(scaled, result['root_once'])
        self.assertEqual(result['pair_integer'], floor(unit))
        self.assertEqual(result['pair_scaled'], floor(scaled))
        return result

    def test_three_strict_bounds_and_unsaturated_cost(self):
        # Only prefixes (1,1,0), (1,0,1) are feasible. Both cost 2 and pay 6.
        # Rewriting once at the root leaves a 4-unit prefix reward plus two
        # 3-unit suffix increments after the merge. Rewriting on each arc
        # recognizes equivalent rewards at the common remaining count 2.
        args = ((0, 2, 2, 0, 0, 0), (0, 0, 0, 1, 1, 1), (2, 2), 3,
                {(1,): 3, (0, 1): 3, (2, 3): 3, (2, 4): 3, (2, 5): 3})
        b = self.compare(*args)
        self.assertEqual((b['raw'], b['root_once'], b['pair_exact'], b['pair_integer']), (12, 10, 6, 6))
        self.assertGreater(b['merges'], 0)
        self.assertEqual(self.compare(*args[:3], Fraction(7, 2), args[4]), b)

    def test_round_up_and_negative_floor(self):
        # At q=3 exactly one pair has M=6, the others M=2. A take
        # uses (6+2+2)/3. Ceiling before the terminal floor costs one unit.
        costs, groups = [1]*6, [0, 0, 1, 1, 1, 1]
        for c in (0, -4):
            b = self.compare(costs, groups, (1, 3), 4, {(): c, (0,): 1, (1, 2, 3): 1})
            self.assertEqual(b['pair_exact'], c+Fraction(5, 3))
            self.assertEqual(b['pair_integer'], c+2)
            self.assertEqual(b['pair_scaled_before_floor'], b['pair_exact'])
            self.assertEqual(b['pair_scaled'], c+1)

    def test_signed_mixed_groups_and_costs(self):
        self.compare([2, 0, 3, 2, 1, 0, 3, 1, 0], [0, 1, 0, 1, 0, 0, 1, 1, 0],
                     (3, 2), Fraction(13, 2),
                     {(): -7, (0,): -5, (1,): 3, (6,): -2, (2, 4): 4, (3, 6): -8,
                      (0, 1, 2): -11, (3, 7, 8): -9, (2, 4, 8): 7, (0, 4, 6): 6})

    def test_remaining_quota_zero_one_two(self):
        self.compare([], [], (0, 0), 0, {(): -3})
        for quota in ((0, 0), (1, 0), (0, 1), (1, 1), (0, 2)):
            self.compare((0, 1, 1), (0, 1, 1), quota, 2,
                         {(): -3, (0,): -1, (1,): -8, (2,): -9, (1, 2): -2, (0, 1, 2): 100})

    def test_reject_infeasible_or_ambiguous_input(self):
        for quota, cap in [((1, 1), Fraction(3, 2)), ((0, 2), 3), ((-1, 0), 1)]:
            with self.assertRaises(ValueError):
                bounds([1, 1], [0, 1], quota, cap, {})
        for p in ({(0, 0): 1}, {(1, 0): 1}, {(2,): 4}, {(): True}, {(1,): 1.5}):
            with self.assertRaises(ValueError):
                bounds([0, 1], [0, 1], (1, 0), 1, p)


if __name__ == '__main__':
    unittest.main()
