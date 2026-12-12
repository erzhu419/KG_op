"""Tiny deterministic checks by subset enumeration and exact rational witnesses."""
from fractions import Fraction
from itertools import combinations
import unittest

from covers import PreparedCovers


def subsets(ids):
    return [s for size in range(len(ids)+1) for s in combinations(ids, size)]


class TinyCovers(unittest.TestCase):
    def test_ties_and_local_nonredundancy(self):
        # At residual 8 the second row z0+z2<=1 cuts (4/5,0,1,0).
        # The first row independently cuts (3/5,1,0,0).
        w = (5, 5, 4, 2)
        r, k, (c, d) = PreparedCovers(w, 8).rows(())
        self.assertEqual((r, k, c, d), (8, 2, (0, 1), (0, 2)))
        for z, cut, kept in [((Fraction(4, 5), 0, 1, 0), d, c),
                             ((Fraction(3, 5), 1, 0, 0), c, d)]:
            self.assertLessEqual(sum(z), k)
            self.assertEqual(sum(v*x for v, x in zip(w, z)), r)
            self.assertLessEqual(sum(z[i] for i in kept), 1)
            self.assertGreater(sum(z[i] for i in cut), 1)
        # Same witness on a positive pair-anchor face at mass 1.
        self.assertEqual(PreparedCovers(w+(1, 2), 11).rows((5, 4)), (r, k, (c, d)))

    def test_count_and_capacity_implication(self):
        # Only C1 has size <= k, other incomparable covers need >=3 items.
        self.assertEqual(PreparedCovers((7, 6, 3, 2), 10).rows(()), (10, 2, ((0, 1),)))
        # Even C1 is implied by the count. It is still returned as specified.
        self.assertEqual(PreparedCovers((2, 2, 2), 3).rows(()), (3, 1, ((0, 1),)))
        # A second equal-weight pair would be implied by capacity alone.
        self.assertEqual(PreparedCovers((5, 5, 5, 2, 1), 5).rows(()),
                         (5, 2, ((0, 1), (0, 3))))
        # The new cover can require more items than C1.
        self.assertEqual(PreparedCovers((6, 6, 2, 2, 1, 1), 10).rows(()),
                         (10, 4, ((0, 1), (0, 2, 3, 4))))

    def test_boundary_and_strict_indices(self):
        p = PreparedCovers((9, 1, 8, 3), 6)
        self.assertEqual(p.rows((0, 1)), (-4, -1, ()))
        self.assertEqual(p.rows((1,)), (5, 1, ((0,), (2,))))
        self.assertEqual(PreparedCovers((3, 2), 3).rows((0,)), (0, 0, ((1,),)))
        self.assertEqual(PreparedCovers((3, 2), 5).rows((1, 0)), (0, 0, ()))
        self.assertEqual(PreparedCovers((3, 2), 6).rows(()), (6, 2, ()))
        big = 10**50
        self.assertEqual(PreparedCovers((big, big+1), big).rows(()), (big, 1, ((1,),)))
        for bad in ((1, 1), (1, -1), (0, 4), (1, 2, 3), (True,), (1.0,)):
            with self.assertRaises(ValueError):
                p.rows(bad)
        for weights, budget in [((0,), 1), ((-1,), 2), ((1.0,), 2), ((True,), 2),
                                ((2,), -1), ((2,), 0.5), ((2,), False)]:
            with self.assertRaises(ValueError):
                PreparedCovers(weights, budget)

    def test_two_do_not_separate_all_covers(self):
        w = (5,4,3,2,1)
        r,k,pair = PreparedCovers(w,6).rows(())
        self.assertEqual(pair, ((0,1),(0,2)))
        z = (Fraction(4,5),0,0,1,0)
        self.assertEqual(sum(a*v for a,v in zip(w,z)),r)
        self.assertLessEqual(sum(z),k)
        self.assertTrue(all(z[i]+z[j]<=1 for i,j in pair))
        self.assertGreater(w[0]+w[3],r)
        self.assertGreater(z[0]+z[3],1)

    def test_all_tiny_anchor_faces(self):
        for w, b in [((7, 2, 3, 3, 1), 8), ((5, 5, 5, 2, 1), 5),
                     ((3, 2, 1, 3), 0), ((1, 3, 2, 4), 10),
                     ((6, 6, 2, 2, 1, 1), 10)]:
            p = PreparedCovers(w, b)
            ids = tuple(range(len(w)))
            def weight(s):
                return sum(w[i] for i in s)
            feasible = [set(s) for s in subsets(ids) if weight(s) <= b]
            for anchors in (a for a in subsets(ids) if len(a) <= 2):
                r, k, covers = p.rows(anchors)
                self.assertEqual(p.rows(anchors[::-1]), (r, k, covers))
                self.assertEqual(r, b-weight(anchors))
                self.assertIs(type(r), int)
                self.assertIs(type(k), int)
                free = [i for i in ids if i not in anchors]
                completions = [s for s in subsets(free) if weight(s) <= r]
                self.assertEqual(k, max(map(len, completions), default=-1))
                if r < 0:
                    self.assertEqual(covers, ())
                    self.assertFalse(any(set(anchors) <= s for s in feasible))
                    continue
                # Verify the actual lifted inequalities also at anchor mass zero.
                for s in feasible:
                    mass = int(set(anchors) <= s)
                    self.assertLessEqual(sum(mass*(i in s) for i in free), k*mass)
                    for c in covers:
                        self.assertLessEqual(sum(mass*(i in s) for i in c), (len(c)-1)*mass)
                heavy = [s for s in subsets(free) if weight(s) > r]
                self.assertEqual(bool(heavy), bool(covers))
                if not heavy:
                    continue
                first = covers[0]
                self.assertEqual(len(first), min(map(len, heavy)))
                self.assertEqual(weight(first), max(weight(s) for s in heavy if len(s) == len(first)))
                for c in covers:
                    self.assertEqual(tuple(sorted(set(c))), c)
                    self.assertTrue(all(type(i) is int for i in c))
                    self.assertIn(c, heavy)
                    self.assertTrue(all(weight(c)-w[i] <= r for i in c))
                # Independently list potential violations: the cheapest |s|-1
                # units of mass in s must cost strictly less than r.
                extra = [s for s in heavy if len(s) <= k and not set(first) <= set(s)
                         and weight(s)-max(w[i] for i in s) < r]
                self.assertEqual(len(covers), 1+bool(extra))
                if extra:
                    second = covers[1]
                    self.assertIn(second, extra)
                    h = max(second, key=w.__getitem__)
                    z = [int(i in second) for i in ids]
                    z[h] = Fraction(r-weight(second)+w[h], w[h])
                    self.assertTrue(0 < z[h] < 1)
                    self.assertEqual(sum(x*v for x, v in zip(z, w)), r)
                    self.assertLessEqual(sum(z), k)
                    self.assertLessEqual(sum(z[i] for i in first), len(first)-1)
                    self.assertGreater(sum(z[i] for i in second), len(second)-1)


if __name__ == '__main__':
    unittest.main()
