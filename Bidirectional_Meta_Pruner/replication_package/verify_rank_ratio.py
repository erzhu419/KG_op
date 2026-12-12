"""Exact query-count competition in the value-only, common-zero interval model."""
from fractions import Fraction
from itertools import combinations_with_replacement, product
from verify_calibration import require, resolve_rank, minimum_reveals, DATA
import json


def sharp_ratio(u, k, q):
    h = len(u)-k+1
    require(1 <= k <= len(u) and 0 <= q <= sorted(u)[k-1], "Infeasible rank")
    p, s = sum(x > q for x in u), u.count(q)
    if q == 0:
        # Null means the answer is known for free. The ratio 0/0 is undefined.
        return Fraction(p, p-h+1) if p >= h else None
    a = max(0, p-h+1)
    candidates = []
    if p >= h:
        candidates.append(Fraction(p, max(h, a)))
    if s:
        candidates.append(Fraction(p+s, max(h, a+1)))
    return max(candidates)


def check_small(nmax=4):
    """Compute worst ratios separately for each initial vector and realized value."""
    tests = 0
    for n in range(1, nmax+1):
        for u in combinations_with_replacement(range(4), n):
            for k in range(1, n+1):
                worst = {}
                for v in product(*(range(x+1) for x in u)):
                    q, selected = resolve_rank(u,k,v.__getitem__)
                    optimal = minimum_reveals(u,v,k)
                    require(q == sorted(v)[k-1] and len(selected) >= optimal, "Incorrect resolution")
                    if optimal:
                        worst[q] = max(worst.get(q,0), Fraction(len(selected),optimal))
                    else:
                        require(not selected, "Unnecessary queries on a free rank")
                        worst[q] = None
                    tests += 1
                expected = {r:sharp_ratio(u,k,r) for r in range(sorted(u)[k-1]+1)}
                require(worst == expected, "Sharp bound mismatch")
    return tests


def verify():
    rows = json.loads((DATA/"calibration_indices.json").read_bytes())
    vals = []
    for start in range(0,360,60):
        chunk = rows[start:start+60]
        u = [r[4] for r in chunk]
        v = [r[5] for r in chunk]
        q, used = resolve_rank(u,58,v.__getitem__)
        ratio = Fraction(len(used),minimum_reveals(u,v,58))
        sharp = sharp_ratio(u,58,q)
        worst = max(sharp_ratio(u,58,r) for r in range(sorted(u)[57]+1))
        require(ratio <= sharp <= worst <= 20, "Inconsistent certificate bound")
        vals.append(dict(realized=str(ratio), fixed_q_worst=str(sharp), worst=str(worst)))
    return dict(cases=check_small(), folds=vals)


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
