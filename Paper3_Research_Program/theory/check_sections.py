"""Small exact arithmetic checks for the conditional dimension theorem."""

import unittest
from fractions import Fraction as F
from itertools import combinations, product
from math import comb, prod


def rank(points):
    basis = {}
    for x in points:
        while x:
            pivot = x.bit_length()
            if pivot not in basis:
                basis[pivot] = x
                break
            x ^= basis[pivot]
    return len(basis)


def moment(K, N, points):
    return prod((F(K - 2**i, N - 2**i) for i in range(rank(points))), start=F(1))


def signed(K, N, bits, extra=()):
    """Mass of the event times the indicated monomial, by inclusion-exclusion."""
    pos = tuple(x for x, b in bits if b) + extra
    neg = tuple(x for x, b in bits if not b)
    return sum((-1)**i * moment(K, N, pos + subset)
               for i in range(len(neg) + 1) for subset in combinations(neg, i))


def conditional(K, N, bits, extra):
    return signed(K, N, bits, extra) / signed(K, N, bits)


def intersection_weight(K, N, w, j):
    return (prod(F(K - 2**i, N - 2**i) for i in range(j))
            * prod(F(N - K * 2**i, N - 2**(i+j)) for i in range(w-j)))


class AnchorDimension(unittest.TestCase):
    def test_one_anchor_and_negative_fourth_entry(self):
        K, N = 6, 16
        c = N // 2 - 1
        for b in (0, 1):
            bits = ((1, b),)
            outside = K - 1 - b
            pairs = b * (K // 2 - 1)
            expected = {(2,): F(outside, 2*c), (2, 3): F(pairs, c),
                        (2, 4): F(comb(outside, 2) - pairs, 4*comb(c, 2))}
            for extra, value in expected.items():
                self.assertEqual(conditional(K, N, bits, extra), value)
        f2, f3, f4 = (moment(K, N, (1, 2, 4, 8)[:i]) for i in (2, 3, 4))
        self.assertLess(f4, 0)
        self.assertEqual(f2 - 3*f3 + 2*f4, intersection_weight(K, N, 4, 2))
        self.assertGreater(f3 - f4, 0)

    def test_two_anchor_orbits(self):
        for K, N in ((20, 64), (12, 64)):
            c = N // 4 - 1
            q = F(K - 1, N - K - 1)
            p = (1-q, q)
            lower = tuple(max(e, K - N//4) for e in (0, 1))
            upper = tuple(K//2 - 1 + e for e in (0, 1))
            lo, hi = (sum(p[e]*d[e] for e in (0, 1)) for d in (lower, upper))
            mix = (q*K/2 - lo)/(hi - lo)
            self.assertTrue(0 < mix < 1)
            for a, b in product((0, 1), repeat=2):
                bits = ((1, a), (2, b))
                # Each case gives mass, x_3, outside count, and outside
                # pair counts at differences 1, 2, 3, respectively.
                if a == b == 1:
                    cases = [(F(1), 1, K-4, ((K-4)//2,)*3)]
                elif a + b == 1:
                    cases = [(F(1), 0, K-2, (a*(K//2-1), b*(K//2-1), 0))]
                else:
                    cases = []
                    for e in (0, 1):
                        for weight, d in ((1-mix, lower[e]), (mix, upper[e])):
                            r, doubles = K-1-e, d-e
                            self.assertTrue(0 <= 2*doubles <= r)
                            self.assertLessEqual(r-doubles, c)
                            cases.append((weight*p[e], e, r, (0, 0, doubles)))
                expected = {}
                for weight, e, r, counts in cases:
                    values = {(3,): e, (4,): F(r, 4*c), (3, 4): F(e*r, 4*c),
                              (4, 8): F(comb(r, 2)-sum(counts), 16*comb(c, 2))}
                    for i, count in enumerate(counts, 1):
                        values[4, 4+i] = F(count, 2*c)
                    for pair, value in values.items():
                        expected[pair] = expected.get(pair, 0) + weight*value
                for pair, value in expected.items():
                    with self.subTest(K=K, anchors=bits, pair=pair):
                        self.assertEqual(conditional(K, N, bits, pair), value)

    def test_dense_rejection(self):
        K, N = 12, 32
        q = conditional(K, N, ((1, 0), (2, 0)), (3,))
        slack = q*K/2 - (K-N//4)
        self.assertEqual(4*(N-K-1)*slack, (N-2*K)*(N-3*K-1))
        self.assertLess(slack, 0)

    def test_linear_sections(self):
        # h=4, W={0,1,2,3}. All five possible intersections are included.
        # Only three quotient basis images occur in these fixed identities.
        K, N = 80, 1024
        subspaces = ((0,), (0, 1), (0, 2), (0, 3), (0, 1, 2, 3))
        checks = (
            (((1, 0), (2, 0), (4, 1), (8, 1)), (12, 16)),
            (((1, 0), (2, 0), (4, 1), (8, 1)), (13, 16)),
            (((1, 0), (2, 0), (4, 1), (7, 1)), (3, 8)),
            (((1, 0), (2, 0), (4, 1), (7, 0)), (8, 12)),
            (((1, 1), (2, 0), (4, 0), (5, 0)), (8, 9)),
            (((1, 1), (2, 1), (4, 0), (7, 1)), ()),
        )
        for bits, extra in checks:
            total = F(0)
            for U in subspaces:
                lifts = sorted({min(i ^ u for u in U) for i in range(4)})
                mass = intersection_weight(K, N, 2, rank(U)) / len(lifts)**3
                for section in product(lifts, repeat=3):
                    reduced = {}
                    for v, b in bits + tuple((v, 1) for v in extra):
                        z = v >> 2
                        offset = v & 3
                        for i in range(3):
                            if z & (1 << i):
                                offset ^= section[i]
                        if offset not in U:
                            if b:
                                break
                        elif (z == 0 and not b) or reduced.get(z, b) != b:
                            break
                        elif z:
                            reduced[z] = b
                    else:
                        total += mass * signed(K//len(U), N//4, tuple(reduced.items()))
            self.assertEqual(total, signed(K, N, bits, extra))


if __name__ == "__main__":
    unittest.main()
