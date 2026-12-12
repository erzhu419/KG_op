"""Compare prefix prices against explicit erasures and concrete completions."""
from fractions import Fraction
from itertools import combinations, combinations_with_replacement, product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"replication_package"))
from verify_erasure import certificate


def brute(paths, k, d, maximum, keep):
    # Neither endpoint order statistics nor the quota recurrence are used.
    def attainable(prefixes):
        values = set()
        for size in range(d+1):
            for erased in combinations(range(len(paths)), size):
                choices = []
                for i, (_, lo, hi) in enumerate(prefixes):
                    if i in erased:
                        lo, hi = 0, paths[i][0][2] if keep else maximum
                    choices.append(range(lo, hi+1))
                for outcome in product(*choices):
                    values.add(sorted(outcome)[k-1])
        return values

    full = attainable([p[-1] for p in paths])
    cost = min((sum(x[0] for x in prefixes) for prefixes in product(*paths)
                if len(attainable(prefixes)) == 1), default=None)
    return min(full), max(full), cost


class ErasureTests(unittest.TestCase):
    def test_small_instances(self):
        examples = [
            [(0, 0, 0)],
            [(0, 0, 1), (2, 1, 1)],
            [(0, 0, 2), (1, 0, 1), (3, 1, 1)],
            [(0, 0, 2), (4, 0, 0)],
            [(0, 0, 2), (1, 1, 2)],
            [(0, 0, 2), (3, 2, 2)],
        ]
        for n in range(1, 4):
            for paths in combinations_with_replacement(examples, n):
                for k, d, keep in product(range(1, n+1), range(n+1), (False, True)):
                    got = certificate(paths, k, d, 2, keep_initial=keep)
                    self.assertEqual((got["lo"], got["hi"], got["cost"]),
                                     brute(paths, k, d, 2, keep), (paths, k, d, keep))

    def test_joint_and_separate_quotas(self):
        paths = [[(0, 0, 2), (1, 0, 1), (7, 1, 1)]]*3 + [[(0, 0, 1), (2, 1, 1)]]*2
        # Four upper and four lower supports are required at rank three.
        # Both cheap lower supports, two dual-purpose records, free fifth.
        self.assertEqual(certificate(paths, 3, 1, 2),
                         dict(lo=1, hi=1, cost=18, upper_needed=2, lower_needed=4))

    def test_protected_initial_support(self):
        paths = [[(0, 0, 1), (1, 1, 1)]]*3 + [[(0, 0, 2), (5, 1, 1)]]*2
        self.assertEqual(certificate(paths, 3, 1, 2)["cost"], 8)
        self.assertEqual(certificate(paths, 3, 1, 2, keep_initial=True)["cost"], 8)
        no_extra = [[(0, 0, 1), (1, 1, 1)]]*3 + [[(0, 0, 2), (1, 2, 2)]]*2
        self.assertIsNone(certificate(no_extra, 3, 1, 2)["cost"])
        self.assertEqual(certificate(no_extra, 3, 1, 2, keep_initial=True)["cost"], 4)

    def test_median_without_triple_tie(self):
        rows = [[(0, 0, x), (1, x, x)] for x in (1, 1, 2)]
        for backup, upper in [(True, 1), (False, 2)]:
            r = certificate(rows, 2, 1, 2, keep_initial=backup)
            self.assertEqual((r["lo"], r["hi"]), (1, upper))

    def test_edge_prices_and_grid(self):
        self.assertEqual(certificate([[(0, 0, 0)]], 1, 1, 0)["cost"], 0)
        paths = [[(0, 0, 1), (Fraction(1, 3), 1, 1)]]*3
        self.assertEqual(certificate(paths, 3, 1, 1)["cost"], Fraction(2, 3))
        self.assertEqual(certificate(paths, 3, 0, 1)["cost"], Fraction(1, 3))

    def test_invalid(self):
        for path in ([], [(1, 0, 1)], [(0, 1, 1)], [(0, 0, 1), (2, 0, 2)],
                     [(0, 0, 2), (1, 1, 2), (2, 0, 1)], [(0, 0, 2), (2, 1, 2), (1, 1, 1)],
                     [(0, 0, 2), (float("nan"), 1, 1)], [(0, 0, 1.0)]):
            with self.assertRaises(ValueError):
                certificate([path], 1, 0, 2)
        for k, d, m in ((0, 0, 1), (2, 0, 1), (1, 2, 1), (1, -1, 1), (True, 0, 1), (1, 0, -1)):
            with self.assertRaises(ValueError):
                certificate([[(0, 0, 0)]], k, d, m)


if __name__ == "__main__":
    unittest.main()
