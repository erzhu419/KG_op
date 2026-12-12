"""R30 exact wiring tests. Run here with python3 -B test_stronger.py.

The main mixed instance uses exactly nine selected points and nonuniform,
nonlinear positive support. The padded equal-weight example tests the
weaker signed linear conditions only. No padded scan or solver is used.
"""
from fractions import Fraction as Q
from itertools import combinations, product
from math import comb
import unittest

from line_screen import integer_bound, labels, screen
from test_lines import gadget


V = range(1, 32)
X = Q(9, 31)
Z = X * Q(8, 30)
Y = Z * Q(6, 28)
EDGES = list(combinations(range(4), 2))
E = len(EDGES)
N, TRIPLES = gadget(EDGES)


def xor_lines(n):
    return [(a, b, c) for a, b, c in combinations(range(n), 3)
            if (a+1) ^ (b+1) ^ (c+1) == 0]


def cut(bits):
    return [t for e, (u, v) in enumerate(EDGES)
            for t in TRIPLES[3*e:3*e+2+int(bits[u] != bits[v])]]


def anchor_mass(i, S, selected):
    # Orbit counts, not enumeration of the distributions. An i-pair is
    # identified by its smaller endpoint. S contains 0, 1 or 2 other points.
    h = len({min(u, u ^ i) for u in S})
    if selected:
        return X * Q(comb(15-h, 4-h), comb(15, 4))
    if h != len(S):
        return Q(0)
    return (1-X) * Q(comb(15-h, 9-h), comb(15, 9) * 2**h)


class Stronger(unittest.TestCase):
    def test_block(self):
        lines = xor_lines(31)
        self.assertEqual(len(lines), 155)
        self.assertIsNotNone(labels(31, lines))
        # Every pair has one true line, hence max completion weight Z.
        self.assertEqual(len({p for t in lines for p in combinations(t, 2)}), comb(31, 2))
        self.assertEqual(155 * Z, 12)
        self.assertTrue(0 < Y < Z)
        self.assertEqual(Z + 28*Y, 7*Z)
        self.assertEqual(155*Z + (comb(31, 3)-155)*Y, comb(9, 3))
        for i in V:
            other = [u for u in V if u != i]
            self.assertEqual(len({min(u, u ^ i) for u in other}), 15)
            for k in range(3):
                # A uniform nine-set represents the unconditional pair hull.
                marginal = Q(comb(31-k, 9-k), comb(31, 9))
                self.assertEqual(marginal, (1, X, Z)[k])
                for S in combinations(other, k):
                    yes = X if k == 0 else Z
                    if k == 2 and S[0] ^ S[1] != i:
                        yes = Y
                    self.assertEqual(anchor_mass(i, S, True), yes)
                    self.assertEqual(anchor_mass(i, S, False), marginal - yes)

    def test_strict_mix(self):
        # The R16 graph law is a real uniform draw from 18 three-sets.
        # Distinct graph triples give 1/(3E) per positive coordinate.
        self.assertEqual(len(set(TRIPLES)), 3*E)
        optimum = max(len(cut(bits)) for bits in product((0, 1), repeat=4))
        self.assertEqual(optimum, 2*E + 4)
        self.assertIsNotNone(labels(N, cut((0, 0, 1, 1))))
        for target in range(1, E+1):
            r = Q(4*E + 2*target - 1, 6*E)
            lam = (8-r)/(12-r)
            self.assertTrue(0 < lam < 1)
            self.assertEqual(12*lam + (1-lam)*r, 8)
            # The graph and 31-point coordinates use disjoint summands.
            self.assertLess(9*lam + 3*(1-lam), 9)
            score = 12*lam + (1-lam)*Q(optimum, 3*E)
            self.assertEqual(score - 8, (1-lam)*Q(2*(4-target)+1, 6*E))
            self.assertEqual(score > 8, target <= 4)
            if target in (4, 5):
                self.assertEqual(score - 8, Q(4, 401) if target == 4 else -Q(4, 399))
            # Positive anchors admit only their own component. For a negative
            # anchor add the entire other component's unconditional pair law.
            # Cross-component products are identically zero in both laws.
            for weight, x in [(lam, X)] + [
                (1-lam, Q(sum(i in t for t in TRIPLES), 3*E)) for i in range(N)
            ]:
                self.assertEqual(weight*(1-x) + (1-weight), 1-weight*x)

    def test_exact_nine_padding(self):
        # The three displayed bounds conditional on the graph triple.
        for e in (1,2,6,11,101):
            u = 1000*e
            errors = (3*Q(6,u), 3*Q(u,2)*Q(30,u*(u-1)),
                      Q(u*(u-1),6)*Q(120,u*(u-1)*(u-2)))
            self.assertEqual(errors, (Q(18,u), Q(45,u-1), Q(20,u-2)))
            self.assertLessEqual(sum(errors),Q(83,u-2))
            self.assertLess(Q(83,u-2),Q(1,6*e))
            self.assertEqual(sum(comb(3,j)*comb(6,3-j) for j in range(4)),comb(9,3))
            for target in (1,e):
                r=Q(4*e+2*target-1,6*e)
                lam=(8-r)/(12-r)
                self.assertEqual(9*lam+(1-lam)*(3+6),9)
                self.assertGreater(12*lam+(1-lam)*Q(2*e+target,3*e),8)
                self.assertLess(12*lam+(1-lam)*(Q(2*e+target-1,3*e)+sum(errors)),8)

    def test_equal_weight_greedy_miss(self):
        self.assertEqual(integer_bound(9), 8)
        lines = xor_lines(15)
        self.assertEqual(len(lines), 35)
        padding = [tuple(N+i for i in t) for t in lines]
        support = TRIPLES + padding
        self.assertEqual(len({p for t in support for p in combinations(t, 2)}), 3*len(support))
        alternative = cut((0, 0, 1, 1))
        self.assertIsNotNone(labels(N+15, alternative + padding))
        # Rescale the common weight to keep 8 as the comparison threshold.
        # Rescaled inputs exercise the scan only, not hull feasibility.
        for copies in (0, 1):
            triples = TRIPLES if copies == 0 else support
            w_small = Q(16, 31 + 70*copies)
            result = screen(N + 15*copies, 9, dict.fromkeys(triples, w_small))
            self.assertEqual(result["status"], "UNKNOWN")
            self.assertEqual(result["lhs"], (15 + 35*copies)*w_small)
            self.assertEqual(result["upper"], (18 + 35*copies)*w_small)
            self.assertGreater((len(alternative) + 35*copies)*w_small, 8)
            chosen = set(result["triples"])
            complete = [EDGES[e] for e in range(E) if set(TRIPLES[3*e:3*e+3]) <= chosen]
            self.assertEqual(len(complete), 3)
            self.assertEqual(len(set.intersection(*map(set, complete))), 1)
        # Blocks have disjoint row spaces. Only their counts are needed.
        p = 100*E
        w = Q(16, 31+70*p)
        self.assertEqual(w, Q(16, 42031))
        self.assertEqual((15+35*p)*w, 8-w/2)
        self.assertEqual((len(alternative)+35*p)*w, 8+w/2)
        self.assertGreater((18+35*p)*w, 8)
        # R16 signed two-bit linear bounds from degree classes. Every pair
        # has z=0 or w. The residual two-positive singleton sum equals z.
        degrees = [sum(i in t for t in TRIPLES) for i in range(N)]
        self.assertEqual({sum(i in t for t in lines) for i in range(15)}, {7})
        def singleton(d):
            return w*max(2, Q(d+3, 4))
        s = sum(map(singleton, degrees)) + p*15*singleton(7)
        self.assertLess(s, Q(87, 10))
        for d in set(degrees + [7]):
            x = singleton(d)
            self.assertTrue(2*w <= x < Q(1, 100))
            self.assertLessEqual(2*d*w, 8*x)
            for z in (0, w):
                self.assertLessEqual(2*d*w - 2*z, 8*(x-z))
        self.assertLess(s, 9*(1-Q(2, 100)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
