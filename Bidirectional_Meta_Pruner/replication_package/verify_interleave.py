"""Replay two independent bisection orders with common replies and posted prices."""
from fractions import Fraction


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _rank(lo, hi, k):
    q = sorted(hi)[k-1]
    return q if sorted(lo)[k-1] == q else None


class _Route:
    """Only this route's own previous replies enter its next request."""

    def __init__(self, u, k, whole, price):
        self.k, self.whole, self.price = k, whole, price
        self.order = sorted(range(len(u)), key=lambda i: (-u[i], i))
        self.lo, self.hi, self.depth = [0]*len(u), list(u), [0]*len(u)
        self.clock = 0

    def next_request(self, unfinished=None):
        if unfinished is not None:
            i = unfinished
        elif _rank(self.lo, self.hi, self.k) is not None:
            return None
        elif self.whole:
            i = next(j for j in self.order if self.lo[j] < self.hi[j])
        else:
            upper = sorted(self.hi)[self.k-1]
            choices = (j for j in self.order if self.lo[j] < upper <= self.hi[j])
            i = min(choices, key=lambda j: (self.price(j, self.depth[j]+1), -self.hi[j], j))
        t = self.depth[i]+1
        finish = self.clock + (self.price(i, t)-self.price(i, t-1))
        return finish, i, t

    def consume(self, request, reply):
        self.clock, i, t = request
        self.lo[i], self.hi[i] = reply
        self.depth[i] = t


def _warmup(u, k):
    # A smaller rank needs at least s-h+1 upper-endpoint changes.
    # The maximum rank needs h completely raised lower endpoints.
    x = max(u)
    s, h = u.count(x), len(u)-k+1
    if not x or s < h:
        return 0
    lo, depth = 0, 0
    while lo < x:
        lo = (lo+x-1)//2+1
        depth += 1
    return min(s-h+1, h*depth)


def _merge(u, k, price, reveal, modes=(True, False), lead=0):
    """price(i,t) is a cumulative posted price. Only reveal(i,t) returns evidence."""
    routes = [_Route(u, k, whole, price) for whole in modes]
    cache = [[(0, x)] for x in u]
    lo, hi = [0]*len(u), list(u)
    finish = None
    while True:
        q = _rank(lo, hi, k)
        if q is not None and finish is None:
            return q, [len(c)-1 for c in cache]
        requests = [route.next_request(finish) for route in routes]
        _require(all(req is not None for req in requests), "Lost a completed certificate")
        j = 0 if routes[0].clock < lead else min(
            range(len(routes)), key=lambda a: (requests[a][0], a))
        req = requests[j]
        _, i, t = req
        if t == len(cache[i]):
            lo[i], hi[i] = reveal(i, t)
            cache[i].append((lo[i], hi[i]))
        # A cached reply advances the virtual clock, never the physical charge.
        routes[j].consume(req, cache[i][t])
        # Only the stand-alone whole-record control must finish the last record.
        finish = i if modes == (True,) and lo[i] < hi[i] else None


def compare(paths, k, *, unit=True):
    """Replay a common fixed tape. Set unit=False for ex ante heterogeneous fees.

    The pricing mode is declared before replay, never inferred from realized depth.
    """
    _require(type(k) is int and 1 <= k <= len(paths), "Invalid rank")
    u, costs = [], []
    for path in paths:
        _require(path and len(path[0]) == 3 and path[0][0] == path[0][1] == 0, "Bad origin")
        u.append(path[0][2])
        _require(type(u[-1]) is int and u[-1] >= 0, "Invalid initial upper endpoint")
        costs.append([Fraction(row[0]) for row in path])
        _require(all(b > a for a, b in zip(costs[-1], costs[-1][1:])), "Nonpositive charge")

    def price(i, t):
        _require(0 <= t < len(costs[i]), "Missing price")
        return costs[i][t]

    def reveal(i, t):
        return paths[i][t][1:]

    _require(not unit or all(c == t for row in costs for t, c in enumerate(row)), "Nonunit price")
    lead = _warmup(u, k) if unit else 0
    q, depths = _merge(u, k, price, reveal, lead=lead)
    # The following checks and stand-alone runs cannot affect the merged requests.
    for x, path in zip(u, paths):
        lo, hi = 0, x
        for _, left, right in path[1:]:
            mid = (lo+hi-1)//2
            _require(type(left) is int and type(right) is int and lo < hi and
                     (left, right) in ((lo, mid), (mid+1, hi)), "Invalid bisection step")
            lo, hi = left, right
        _require(lo == hi, "Incomplete bisection")
    _require(q == sorted(path[-1][1] for path in paths)[k-1], "Wrong rank")
    cq, cold = _merge(u, k, price, reveal) if lead else (q, depths)
    _require(cq == q, "Cold comparison changed rank")
    _require(all(t <= c for t, c in zip(depths, cold)), "Warm-up reached an extra probe")
    result = dict(q=q, depths=depths, merged=sum(depths), cold_merged=sum(cold), warmup=lead)
    fees = [sum(price(i, t) for i, t in enumerate(depths))]
    traces = []
    for whole, key in ((True, "whole"), (False, "partial")):
        trace = []

        def logged(i, t):
            trace.append((i, t))
            return reveal(i, t)

        cutoff, used = _merge(u, k, price, logged, (whole,))
        traces.append(trace)
        _require(cutoff == q, "Standalone disagreement")
        result[key] = sum(used)
        fees.append(sum(price(i, t) for i, t in enumerate(used)))
    # Independently reconstruct the two stand-alone prefixes within the earlier
    # finishing price. Their common steps are paid only once in the union.
    limit = min(fees[1:])
    _require(lead <= limit, "Infeasible lower bound")
    prefixes = []
    for trace in traces:
        subtotal, prefix = 0, [0]*len(u)
        for i, t in trace:
            subtotal += price(i, t)-price(i, t-1)
            if subtotal > limit:
                break
            prefix[i] = t
        prefixes.append(prefix)
    intersection = [min(a, b) for a, b in zip(*prefixes)]
    union = [max(a, b) for a, b in zip(*prefixes)]
    shared = sum(price(i, t) for i, t in enumerate(intersection))
    total = sum(price(i, t) for i, t in enumerate(union))
    _require(all(t <= b for t, b in zip(cold, union)), "Probe outside logical prefixes")
    _require(fees[0] <= sum(price(i, t) for i, t in enumerate(cold)) <= total <= 2*limit-shared,
             "Posted-price bound exceeded")
    result.update(shared_fee=float(shared), union_fee=float(total))
    result["fees"] = {s: float(f) for s, f in zip(("merged", "whole", "partial"), fees)}
    return result
