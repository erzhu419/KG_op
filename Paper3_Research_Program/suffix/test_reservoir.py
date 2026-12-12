"""Deterministic arithmetic regressions for the bound, never a scientific sweep."""
from fractions import Fraction as F
from itertools import combinations, product
from math import comb
import unittest

from pair_bound import bounds
from reservoir import kernel, value


class TestSuffix(unittest.TestCase):
    def test_lift(self):
        p = {(): -13, (0,): 7, (1, 2): -11, (0, 3, 7): 13,
             (1, 4, 6): -8, (2, 4, 5): 16, (1, 7): 2}
        args = ([1, 2, 1, 0, 1, 2, 1, 1], [0, 1]*4, (2, 3), 6, p)
        optimum = bounds(*args, merge=False)['raw']
        h2, h3, h4 = [value(*args, size) for size in (2, 3, 4)]
        self.assertEqual(h2, bounds(*args)['pair_exact'])
        self.assertTrue(h2 >= h3 >= h4 == optimum)

    def test_sharp_without_forced_suffix(self):
        k = 5
        n = comb(k,2)
        # k suffix items of unit cost. At most one earlier selector costs 2.
        p = {(i,n+j,n+h):1 for i,(j,h) in enumerate(combinations(range(k),2))}
        args = ([2]*n+[1]*k,[0]*(n+k),(k,0),k+1,p)
        self.assertEqual([value(*args, size) for size in (2,3,4,5)], [6,2,1,1])
        self.assertEqual(bounds(*args)['pair_exact'], 6)

    def test_signed_sharp_and_shift(self):
        # Exactly one selector and all four suffix items. R2=6, R3=2.
        k = 5
        n = comb(k-1, 2)
        p = {(i,n+j,n+h): 7 for i,(j,h) in enumerate(combinations(range(k-1),2))}
        p.update({(i,): -6 for i in range(n)})
        args = ([2]*n+[1]*(k-1), [0]*(n+k-1), (k,0), k+1)
        self.assertEqual([value(*args,p,t) for t in (2,3,4)],[36,8,1])
        shifted = p.copy()
        for order,adjustment in ((1,6),(2,-2),(3,4)):
            for key in combinations(range(n+k-1), order):
                shifted[key] = shifted.get(key,0) + adjustment
        self.assertEqual(value(*args,shifted,2), 36+6*k-2*comb(k,2)+4*comb(k,3))

    def test_empty_and_invalid(self):
        self.assertEqual(value([],[],(0,0),0,{():-2},2),-2)
        for costs,p in (([0,-1],{}),([0,1],{(1,0):5})):
            with self.assertRaises(ValueError):
                value(costs,[0,0],(1,0),1,p,2)

    def test_all_heavy_counts(self):
        p = {(0,i,i+1):6 for i in range(1,11,2)}
        # At h=4 the first nonzero endpoint merge already has q<=2.
        levels = [value([1]*11,[0]*11,(h,0),6,p,2) for h in range(7)]
        self.assertEqual(levels, [0,0,0,6,6,12,14])

    def test_crossing_thresholds(self):
        def law(sample, q, size):
            rows = kernel(sample, 0, q, size)
            den = sum(w for _,w in rows)
            return {key:F(w,den) for key,w in rows}
        def small(sample):
            if len(sample) <= 2:
                return {sample:F(1)}
            return {s:F(1,3) for s in combinations(sample,2)}
        for q in (0,1,2,3,8):
            s = tuple(range(1,min(q,3)+1))
            a,b = {},{}
            for u,p in small(s).items():
                for t,z in law(u,q,2).items():
                    a[t] = a.get(t,0)+p*z
            for u,p in law(s,q,3).items():
                for t,z in small(u).items():
                    b[t] = b.get(t,0)+p*z
            self.assertEqual(a,b)

    def test_balanced_only_and_asymmetric_cuts(self):
        # Labels 0..4 are duplicated pair variables, 5 is a constant carrier.
        def moment(*groups):
            # Sum of products after identifying equal endpoints.
            return sum((1, F(1,2), F(3,16), F(1,32))[len(set(t)-{5})]
                       for t in product(*groups))

        def check(a,b,c):
            ab,bc,ca = moment(a,b),moment(b,c),moment(c,a)
            p,r = ab+bc+ca,moment(a,b,c)
            size = min(6, len(a)+len(b)+len(c))
            i,j,k = sorted((size//3,(size+1)//3,(size+2)//3))
            pp,rr = i*j+j*k+i*k,i*j*k
            self.assertLessEqual(p,pp)
            self.assertLessEqual(r,rr)
            self.assertLessEqual(pp*r,rr*p)
            return ab,bc,ca,r

        # Representative groupings, including empty and unsaturated unions.
        for groups in (([],[0],[0]),([0],[1],[5]),([0,1],[0],[1,5]),
                       ([0,0,2],[1],[1,3]),([0,0,1],[2,2],[1,3,4])):
            check(*groups)
        a=b=list(range(5))
        ab,bc,ca,r = check(a,b,[5])
        self.assertEqual(5*r-6*(bc+ca),F(5,4))
        self.assertEqual(ab+ca-moment(a)-6,F(1,4))
        for i in range(7):
            for j in range(7-i):
                for k in range(7-i-j):
                    self.assertLessEqual(5*i*j*k,6*k*(i+j))
                    self.assertLessEqual(i*(j+k),i+6)

    def test_weighted_carrier(self):
        # Fixed six deletions and six additions, in that order. The seven
        # deletable items do not appear in the objective. Costs are all 1.
        p = {(7,i,i+1):6 for i in range(8,18,2)}
        args = ([1]*18,[0]*7+[1]*11,(6,6),12,p)
        result = bounds(*args)
        self.assertGreaterEqual(result['raw'],18)
        self.assertEqual(result['raw'],result['root_once'])
        self.assertEqual((result['pair_exact'],result['pair_integer']), (14,14))
        self.assertEqual(value(*args,2),14)
        # Elementary cover of each endpoint once. 2y <= z_left + z_right.
        self.assertEqual(6*(5//2),12)
        self.assertEqual(5*6*F(1,2),15)


if __name__ == '__main__':
    unittest.main()
