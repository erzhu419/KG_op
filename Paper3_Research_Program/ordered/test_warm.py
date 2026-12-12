"""Tiny deterministic arithmetic checks. No solver, data files, or timing."""
from fractions import Fraction
from itertools import combinations
import unittest

import numpy as np

from warm import warm, exact_score


def instance(c, w, b, pairs=None, triples=None):
    n = len(c)
    p = np.zeros((n, n), dtype=np.int64)
    d = np.zeros((n, n, n), dtype=np.int64)
    for ij, value in (pairs or {}).items():
        p[ij] = value
    for ijk, value in (triples or {}).items():
        d[ijk] = value
    return np.asarray(c), p, d, np.asarray(w), np.asarray(b)


def direct(c, p, d, w, b):
    """Independent implementation using objective differences at every move."""
    items = set(range(len(w)))
    selected = items.copy()

    def weight(s):
        return sum(int(w[i]) for i in s)

    def profit(s):
        return sum(int(a[key]) for degree, a in enumerate((c, p, d), 1)
                   for key in combinations(sorted(s), degree))

    while weight(selected) > int(b):
        old = profit(selected)
        drop = min(selected, key=lambda j: (Fraction(old-profit(selected-{j}), int(w[j])), j))
        selected.remove(drop)
    while True:
        moves = []
        for i in items-selected:
            for key in [(i,)] + [(i, j) for j in selected]:
                after = (selected | {i}) - set(key[1:])
                if weight(after) <= int(b) and profit(after) > profit(selected):
                    moves.append((-profit(after), key, after))
        if not moves:
            return tuple(int(i in selected) for i in range(len(w))), profit(selected)
        selected = min(moves)[2]


class WarmTests(unittest.TestCase):
    def check(self, data, expected=None):
        copies = [np.copy(a) for a in data]
        result = warm(*data)
        bits, score = result
        self.assertIs(type(bits), tuple)
        self.assertTrue(all(type(x) is int and x in (0, 1) for x in bits))
        self.assertIs(type(score), int)
        self.assertEqual(result, direct(*data))
        if expected is not None:
            self.assertEqual(result, expected)
        self.assertEqual(exact_score(*data, bits), score)
        for a, old in zip(data, copies):
            np.testing.assert_array_equal(a, old)

    def test_count_once_and_zero_capacity(self):
        data = instance([1, 2, 3], [1, 2, 3], 6, {(0, 1): 4, (0, 2): 5}, {(0, 1, 2): 10})
        self.check(data, ((1, 1, 1), 25))
        self.assertEqual(exact_score(*data, (1, 0, 1)), 9)
        self.check((*data[:4], np.array(0)), ((0, 0, 0), 0))
        self.check(instance([8], [4], 3), ((0,), 0))

    def test_ties_and_strict_improvement(self):
        self.check(instance([10, 30], [1, 3], 3), ((0, 1), 30))
        self.check(instance([3, 3, 3], [1, 1, 1], 2), ((0, 1, 1), 6))
        self.check(instance([10, 8, 8], [2, 1, 1], 3), ((1, 0, 1), 18))
        # Delete item of weight 1, then item of weight 3. The add and
        # exchange tie, so reversing the incoming indices changes the winner.
        self.check(instance([2, 12, 10], [1, 3, 2], 3), ((1, 0, 1), 12))
        self.check(instance([12, 2, 10], [3, 1, 2], 3), ((1, 0, 0), 12))
        # A favorable feasible addition loses to a larger exchange.
        self.check(instance([1, 12, 10], [1, 3, 2], 3), ((0, 1, 0), 12))

    def test_swap_cross_terms(self):
        # After dropping 0 the current value is 108. Exchanging it for
        # 1 gains 610-8-(100+500)=2, and for 2 gains 610-100-500=10.
        self.check(instance([10, 8, 100], [2, 1, 1], 3,
                            {(0, 1): 100}, {(0, 1, 2): 500}), ((1, 1, 0), 118))
        # A large triple disappears on either replacement. Ignoring its
        # subtraction would create a spurious positive gain.
        self.check(instance([5, 7, 6], [1, 1, 1], 2,
                            {(0, 1): 100}, {(0, 1, 2): 1000}), ((1, 1, 0), 112))

    def test_changing_support(self):
        self.check(instance([9, 1, 10, 2, 5, 3], [6, 1, 4, 3, 2, 1], 9,
                            {(0, 2): 1, (0, 5): 8, (1, 4): 7, (1, 5): 5},
                            {(0, 1, 5): 90, (1, 3, 4): 51, (1, 2, 3): 18,
                             (2, 3, 4): 21, (0, 3, 4): 22}))

    def test_integer_widths(self):
        h = 2**63 - 1
        data = instance([h]*3, [h]*3, h*2, {(0, 1): h, (0, 2): h, (1, 2): h},
                        {(0, 1, 2): h})
        self.check(data, ((0, 1, 1), 3*h))
        self.check((*data[:4], 3*h), ((1, 1, 1), 7*h))
        # Marginals fit int64, but multiplying by the weights does not.
        self.check(instance([4, 9, 10], [h-2, h-1, h], 2*h-2), ((1, 0, 1), 14))
        # Object arrays may contain fixed-width scalars on input.
        c = np.array([np.int64(h), 10**80, np.uint64(h)], dtype=object)
        self.check((c, *data[1:]), ((0, 1, 1), 10**80 + 2*h))

    def test_reject_invalid_data_and_bits(self):
        data = instance([1, 2, 3], [1, 1, 1], 2)
        for bits in ((1, 1, 1), (0, 0, 2), (-1, 0, 1), (1, 1), (1.0, 1, 0)):
            with self.assertRaises(ValueError):
                exact_score(*data, bits)
        for pos, key, value in [(0, 0, -1), (1, (0, 2), -1), (2, (0, 1, 2), -1),
                                (1, (1, 0), 1), (2, (0, 2, 1), 1), (2, (1, 1, 2), 1),
                                (3, 0, 0), (4, (), -1)]:
            bad = [a.copy() for a in data]
            bad[pos][key] = value
            with self.assertRaises(ValueError):
                warm(*bad)
            with self.assertRaises(ValueError):
                exact_score(*bad, (0, 0, 0))


if __name__ == '__main__':
    unittest.main()
