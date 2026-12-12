"""Exact wiring checks for the dense-range proof. No optimization."""
from collections import Counter
from itertools import combinations
from math import comb


def kind(points):
    triples = list(combinations(points, 3))
    has_line = any(i ^ j ^ k == 0 for i, j, k in triples)
    if len(points) == 3:
        return "a" if has_line else "b"
    i, j, k, l = points
    return "A" if has_line else "B" if i ^ j ^ k ^ l == 0 else "C"


def test_dense():
    for n in (8, 16, 32):
        p = n // 2
        points = range(1, n)
        for q in {1, 2, 3, p - 1}:
            k = n - q
            lines = (n - 1) * (n - 2) // 6
            bound = lines - (p - 1) * (k - 1) + comb(k - 1, 2)
            assert 6 * bound == p*p + 3*(k - p)**2 - 3*k + 2
            if q == 1:
                continue
            a, b, A, B, C = 4 - n, 1, 3 - q, 4*(q + 5 - n), 4
            delta = dict(a=a, b=b, A=A, B=B, C=C)
            for s, value in [({1, 2}, 0), ({1, 2, 3}, a), ({1, 2, 4}, b)]:
                extension = sum(delta[kind(s | {v})] for v in points if v not in s)
                assert extension == (q - len(s))*value
            assert a < 0 and 2*a - 4*b - 4*A - B + 6*C == 2*n - 4

        # Fix e={1,2}. Work one line coefficient at a time, before
        # setting incident sums and the total coefficient sum to zero.
        e = {1, 2}
        for i, j in combinations(points, 2):
            if (i ^ j) < j:
                continue  # each line once
            line = {i, j, i ^ j}
            u = int(e <= line)
            r, s, t = (int(v in line) for v in (1, 2, 3))
            counts = Counter(kind(e | set(f)) for f in combinations(line, 2)
                             if set(f) != e)
            assert [counts[key] for key in "abABC"] == [
                2*u, 2*r + 2*s - 4*u, r + s + 2*t - 4*u, t - u,
                3 - 3*(r + s + t) + 6*u]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    test_dense()
    print("Dense complement identity, extension rows and pair counts verified.")
