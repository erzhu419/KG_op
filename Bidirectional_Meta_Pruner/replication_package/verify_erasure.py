"""Hindsight prices for a rank certificate after bounded evidence loss."""

from math import isfinite
from numbers import Rational, Real


def _check(paths, k, d, maximum, keep_initial):
    n = len(paths)
    if (any(type(x) is not int for x in (k, d, maximum)) or
            not 1 <= k <= n or not 0 <= d <= n or maximum < 0 or
            type(keep_initial) is not bool):
        raise ValueError("Invalid rank, loss count, grid or loss rule")
    for path in paths:
        if not path:
            raise ValueError("Missing initial interval")
        last_fee, left, right = 0, 0, maximum
        for t, (fee, lo, hi) in enumerate(path):
            if (isinstance(fee, bool) or not isinstance(fee, Real) or
                    (not isinstance(fee, Rational) and not isfinite(fee)) or
                    fee < last_fee or (t == 0 and (fee != 0 or lo != 0))):
                raise ValueError("Invalid cumulative charge or initial interval")
            if type(lo) is not int or type(hi) is not int or not left <= lo <= hi <= right:
                raise ValueError("Non-nested or invalid grid interval")
            last_fee, left, right = fee, lo, hi


def _minimum(paths, q, a, b):
    """Buy at most one prefix per record. One purchase may serve both quotas."""
    costs = {(0, 0): 0}
    for path in paths:
        initial = path[0][2]
        choices = {}
        for fee, lo, hi in path:
            # Charges are cumulative and nondecreasing. Keep the first
            # prefix of each type, including the free empty prefix.
            choices.setdefault((hi <= q < initial, lo >= q), fee)
        nxt = {}
        for (i, j), base in costs.items():
            for (up, down), fee in choices.items():
                key = min(a, i+up), min(b, j+down)
                charge = base+fee
                if key not in nxt or charge < nxt[key]:
                    nxt[key] = charge
        costs = nxt
    return costs[a, b]


def certificate(paths, k, d, maximum, *, keep_initial=False):
    """Return the sharp range and cheapest prefixes pinning the kth smallest.

    Each path starts at (0, 0, initial_upper), followed by triples of
    (cumulative_price, lower, upper). Endpoints are inclusive grid indices.
    At most d records lose all evidence and revert to [0, maximum], or to
    their initial interval if keep_initial=True. Neither n nor k changes.

    Intervals admit independent completions. The two extrema may require
    different erasures. A non-singleton range gives cost=None: the supplied
    paths do not suffice, but further observations might. An available cost
    is conditional on the given replies and prices, with no online guarantee.
    """
    _check(paths, k, d, maximum, keep_initial)
    n = len(paths)
    initial = sorted(path[0][2] for path in paths)
    # Erase the largest lower endpoints or the smallest upper endpoints.
    lo = sorted(p[-1][1] for p in paths)[k-d-1] if k > d else 0
    hi = sorted(p[-1][2] for p in paths)[k+d-1] if k+d <= n else maximum
    if keep_initial:
        # A threshold already supported by k initial upper endpoints is
        # guaranteed. Otherwise d additional supports can be taken away.
        hi = min(hi, initial[k-1])
    if lo != hi:
        return dict(lo=lo, hi=hi, cost=None, upper_needed=None, lower_needed=None)

    q = lo
    free = sum(x <= q for x in initial)
    a = 0 if q == maximum or (keep_initial and free >= k) else max(0, k+d-free)
    b = n-k+1+d if q > 0 else 0
    return dict(lo=lo, hi=hi, cost=_minimum(paths, q, a, b),
                upper_needed=a, lower_needed=b)
