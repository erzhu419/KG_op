"""Small exhaustive controls for single-record interval refinement."""
from itertools import product
from pathlib import Path
import math
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "replication_package"))
from verify_calibration import minimum_reveals, resolve_rank, verify
from verify_probe_timing import score_envelope


class TestScoreEnvelope(unittest.TestCase):
    def test_unresolved_branch_is_not_an_exclusion(self):
        rows = [("sample", 100, (3, 2, [(1, 10, "unresolved", None, None),
                                        (2, 1, "found", 100, 99)]))]*60
        self.assertEqual(score_envelope(rows), dict(rank58=[.4, 1.], closed=0))

    def test_drop_inverted_probe(self):
        rows = [("sample", 100, (3, 2, [(1, 1, "proven_excluded", 104, 103),
                                        (2, 1, "found", 100, math.nextafter(100, 101))]))]*60
        self.assertEqual(score_envelope(rows), dict(rank58=[1., 1.], closed=60))
        self.assertEqual(score_envelope(rows, True), dict(rank58=[1., 1.3], closed=0))

    def test_conflicting_validations(self):
        rows = [("sample", 100, (3, 1, [(2, 1, "proven_excluded", 104, 103),
                                        (1, 1, "found", 100, 99)]))]*60
        with self.assertRaisesRegex(ValueError, "Contradictory"):
            score_envelope(rows)

    def test_extra_witness_padding_is_not_the_mask(self):
        score = .4-2e-9
        self.assertGreater(.4-1e-9, score)
        self.assertLessEqual(.4-1e-9, score+2e-9)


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

    def test_padded_witness_bounds(self):
        folds = [row["padding"] for row in verify().values()]
        self.assertEqual([row["unpadded_grid"] for row in folds], [5.8, 6.8, 5., 2.9, 3.3, 3.3])
        self.assertEqual(sum(row["finite"] for row in folds), 352)
        self.assertEqual(sum(row["two_or_more_steps"] for row in folds), 128)
        self.assertEqual([sum(row["strict_after_free_correction_bounds"][i] for row in folds)
                          for i in (0, 1)], [129, 165])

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
