"""Small exhaustive controls for single-record interval refinement."""
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "replication_package"))
from verify_calibration import minimum_reveals, resolve_rank, verify


class TestRank(unittest.TestCase):
    def test_all_ternary_records(self):
        pairs = [(w, z) for w in range(3) for z in range(w+1)]
        for records in product(pairs, repeat=3):
            w, z = zip(*records)
            for k in (1, 2, 3):
                exact, seen = resolve_rank(w, k, z.__getitem__)
                self.assertEqual(exact, sorted(z)[k-1])
                costs = []
                for mask in product((0, 1), repeat=3):
                    lo = sorted(v if reveal else 0 for v, reveal in zip(z, mask))
                    hi = sorted(v if reveal else u for u, v, reveal in zip(w, z, mask))
                    if lo[k-1] == hi[k-1]:
                        costs.append(sum(mask))
                self.assertEqual(min(costs), minimum_reveals(w,z,k))
                self.assertGreaterEqual(len(seen), min(costs))

    def test_bad_revelation(self):
        with self.assertRaises(ValueError):
            resolve_rank([3, 4], 1, lambda i: 5)

    def test_frozen_folds(self):
        d = verify()
        self.assertEqual(len(d), 6)
        self.assertEqual([r["records_used"] for r in d.values()], [11,3,10,4,4,7])
        self.assertEqual([r["minimum_reveals"] for r in d.values()], [8,3,8,4,3,4])


if __name__ == "__main__":
    unittest.main()
