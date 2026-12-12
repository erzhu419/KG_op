"""Small exact bisection examples. No fitting, solving or new observations."""
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"replication_package"))
from verify_interleave import compare, _merge
from verify_calibration import resolve_rank
from verify_rank_ratio import priced_rank


def path(x, y, fee=1):
    lo, hi = 0, x
    rows = [(0, lo, hi)]
    while lo < hi:
        m = (lo+hi-1)//2
        if y > m:
            lo = m+1
        else:
            hi = m
        rows.append((len(rows)*fee, lo, hi))
    return rows


class Interleave(unittest.TestCase):
    def test_equal_prior_bounds(self):
        r = compare([path(0, 0), path(2, 2)], 1)
        self.assertEqual([r[key] for key in ("q", "merged", "whole", "partial", "cold_merged")],
                         [0]*5)

    def test_maximum_plateau(self):
        # One smaller upper endpoint, all records finish at their initial maxima.
        rows = [path(15, 15) for _ in range(59)] + [path(13, 13)]
        r = compare(rows, 58)
        self.assertEqual((r["warmup"], r["whole"], r["partial"], r["cold_merged"], r["merged"]),
                         (12, 12, 180, 20, 12))
        self.assertEqual(r["depths"], [4]*3+[0]*57)
        self.assertEqual((r["shared_fee"], r["union_fee"]), (3, 21))

    def test_cached_prefix_once(self):
        seen = []
        rows = [path(7, 7)]*6

        def reveal(i, t):
            self.assertEqual(t, 1+seen.count(i))
            seen.append(i)
            return rows[i][t][1:]

        q, depths = _merge([7]*6, 5, lambda i, t: t, reveal)
        self.assertEqual((q, len(seen)), (7, sum(depths)))
        self.assertEqual(seen[:4], [0, 0, 1, 0])

    def test_two_record_lower_bound(self):
        for first in (0, 1):
            # Scale prices (1, 1-epsilon) by 1024 to keep all charges exact.
            rows = [path(1, int(i != first), 1024-i) for i in (0, 1)]
            fees = compare(rows, 2, unit=False)["fees"]
            self.assertEqual(fees[("whole", "partial")[first]], 2047)
            self.assertEqual(min(fees["whole"], fees["partial"]), 1023+first)

    def test_known_unequal_prices(self):
        rows = [path(3, 0, 100), path(2, 1), path(1, 1)]
        with self.assertRaisesRegex(ValueError, "Nonunit"):
            compare(rows, 2)
        r = compare(rows, 2, unit=False)
        self.assertEqual((r["warmup"], r["q"]), (0, 1))
        self.assertLessEqual(r["fees"]["merged"], r["union_fee"])
        self.assertLessEqual(r["union_fee"],
                             2*min(r["fees"]["whole"], r["fees"]["partial"])-r["shared_fee"])

    def test_unequal_price_overlap(self):
        rows = [path(3, 3, 2), path(3, 3, 3), path(3, 3, 4)]
        r = compare(rows, 2, unit=False)
        # Whole pays 4+6, partial pays 2+3+2+4+3. At 10 only the
        # first three partial requests fit and are shared with whole.
        self.assertEqual((r["fees"]["whole"], r["fees"]["partial"]), (10, 14))
        self.assertEqual((r["shared_fee"], r["union_fee"]), (7, 10))

    def test_malformed_unused_suffix(self):
        rows = [path(0, 0), [(0, 0, 3), (1, 0, 0)]]
        with self.assertRaisesRegex(ValueError, "Invalid bisection"):
            compare(rows, 1)

    def test_tiny_vectors(self):
        pairs = [(x, y) for x in range(3) for y in range(x+1)]
        for cases in product(pairs, repeat=3):
            u, v = map(list, zip(*cases))
            rows = [path(x, y) for x, y in cases]
            for k in (1, 2, 3):
                r = compare(rows, k)
                q, used = resolve_rank(u, k, v.__getitem__)
                other, depths = priced_rank(u, k, lambda i, t: t, lambda i, t: rows[i][t][1:])
                self.assertEqual((r["q"], r["whole"]), (q, sum(len(rows[i])-1 for i in used)))
                self.assertEqual((r["q"], r["partial"]), (other, sum(depths)))
                self.assertLessEqual(r["merged"], r["cold_merged"])
                self.assertLessEqual(r["cold_merged"], r["union_fee"])
                self.assertLessEqual(r["union_fee"], 2*min(r["whole"], r["partial"])-r["shared_fee"])


if __name__ == "__main__":
    unittest.main()
