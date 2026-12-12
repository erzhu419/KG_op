"""Deterministic finite checks of the conditional full-domain counting identity."""
from fractions import Fraction
from itertools import product
import unittest


def count(top, length, depth, failures, partial):
    # Fixed monotone records represented by their first admissible grid index.
    lo, hi = [0]*length, [top]*length
    calls = [0]*length
    while lo.count(top) < failures:
        eligible = [i for i in range(length) if hi[i] == top and lo[i] < top]
        i = min(eligible, key=lambda j: (calls[j], j)) if partial else min(eligible)
        while lo[i] < hi[i]:
            mid = (lo[i]+hi[i]-1)//2
            if mid >= depth[i]:
                hi[i] = mid
            else:
                lo[i] = mid+1
            calls[i] += 1
            if partial:
                break
    return sum(calls)


class Fallback(unittest.TestCase):
    def test_sharp_ratio_and_identity(self):
        for d in (2, 3, 4):
            top = 2**d-1
            # One cutoff for each first hit depth and one full failure.
            cutoffs = [2**d-2**(d-depth+1) for depth in range(1, d+1)] + [top]
            for m in range(1, 5):
                for r in range(1, m+1):
                    ratios = []
                    for hits in product(range(1, d+2), repeat=m):
                        failures = [i+1 for i, t in enumerate(hits) if t > d]
                        if len(failures) < r:
                            continue
                        j = failures[r-1]
                        answers = [cutoffs[t-1] for t in hits]
                        w, p = (count(top, m, answers, r, a) for a in (False, True))
                        self.assertEqual(w, d*j)
                        self.assertEqual(p-w, sum(min(t, d-1) for t in hits[j:])
                                         - sum(d-t for t in hits[:j] if t < d))
                        ratios.append(Fraction(p, w))
                    self.assertEqual(min(ratios), Fraction(m+(d-1)*r, d*m))
                    self.assertEqual(max(ratios), Fraction((d-1)*m+r, d*r))
