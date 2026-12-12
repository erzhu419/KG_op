"""Value-only rank recovery with whole-record or probe-prefix certificates."""
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations_with_replacement, product
from verify_calibration import require, resolve_rank, minimum_reveals, DATA, DIGEST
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


def certificate_cost(u, v, k, paths):
    """Hindsight DP. Each option is a (cumulative charge, lower, upper) triple."""
    q = sorted(v)[k-1]
    a = max(0, k-sum(x <= q for x in u))
    b = len(u)-k+1 if q else 0
    costs = {(0, 0): 0}
    for x, y, options in zip(u, v, paths):
        nxt = {}
        for fee, lo, hi in options:
            require(0 <= lo <= y <= hi <= x and fee >= 0, "Invalid prefix")
            for (i, j), base in costs.items():
                key = (min(a, i + (x > q >= hi)), min(b, j + (lo >= q)))
                nxt[key] = min(nxt.get(key, float("inf")), base+fee)
        costs = nxt
    return costs[a, b]


def whole_paths(u, v, fees):
    return [[(0, 0, x), (w, y, y)] if x else [(0, 0, 0)]
            for x, y, w in zip(u, v, fees)]


def probe_path(x, y, probes):
    lo, hi = 0, x
    path = [(0, lo, hi)]
    for mid, outcome in probes:
        require(lo < hi and mid == (lo+hi-1)//2, "Wrong midpoint")
        if outcome == "found":
            hi = mid
        else:
            require(outcome in ("proven_excluded", "unresolved"), "Unknown answer")
            lo = mid+1  # Bound on the recorded bisection result only.
        path.append((len(path), lo, hi))
    require(lo == hi == y, "Incomplete recorded path")
    return path


def priced_rank(u, k, charge, reveal):
    """Only the chosen record's next response is visible. Prices are known."""
    lo, hi, depth = [0]*len(u), list(u), [0]*len(u)
    while True:
        upper = sorted(hi)[k-1]
        if sorted(lo)[k-1] == upper:
            return upper, depth
        active = (i for i in range(len(u)) if lo[i] < upper <= hi[i])
        i = min(active, key=lambda i: (charge(i, depth[i]+1), -hi[i], i))
        depth[i] += 1
        l, r = reveal(i, depth[i])
        require(lo[i] <= l <= r <= hi[i] and r-l < hi[i]-lo[i], "No progress")
        lo[i], hi[i] = l, r


def price_bound(fees, d):
    w = sorted(fees)
    return max(Fraction(sum(w[:j]), sum(w[:d-1])+w[j-1]) for j in range(d, len(w)+1))


def binary_minimax(fees, k, q):
    """Independent decision-tree check, maximizing only over inputs of rank q."""
    d = len(fees)-k+1 if q else k

    @lru_cache(None)
    def solve(state):
        missing = [i for i, reply in enumerate(state) if reply < 0]
        if state.count(q) + len(missing) < d:
            return 0
        if state.count(q) == d:
            paid = sum(w for w, y in zip(fees, state) if y >= 0)
            # Cheapest consistent certificate occurs if every unseen reply is q.
            eligible = sorted(w for w, y in zip(fees, state) if y in (-1, q))
            return Fraction(paid, sum(eligible[:d]))
        return min(max(solve(state[:i]+(bit,)+state[i+1:]) for bit in (0, 1)) for i in missing)

    return solve((-1,)*len(fees))


def check_prices():
    """Tiny binary trees with ties, unequal charges, positive and zero answers."""
    tests = 0
    for fees in ((1,), (1, 100), (2, 1, 2), (7, 1, 4, 1)):
        m = len(fees)
        u = [1]*m
        for k in range(1, m+1):
            worst = [0, 0]
            for v in product(range(2), repeat=m):
                q, depths = priced_rank(u, k, lambda i, r: fees[i], lambda i, r: (v[i], v[i]))
                spent = sum(c*r for c, r in zip(fees, depths))
                opt = certificate_cost(u, v, k, whole_paths(u, v, fees))
                d = m-k+1 if q else k
                require(q == sorted(v)[k-1] and opt == sum(sorted(
                    c for c, y in zip(fees, v) if y == q)[:d]), "Wrong binary certificate")
                worst[q] = max(worst[q], Fraction(spent, opt))
                tests += 1
            require(worst == [price_bound(fees, k), price_bound(fees, m-k+1)], "Price ratio")
            require(worst == [binary_minimax(fees, k, q) for q in (0, 1)], "Decision tree")
    u, v = [2]+[1]*59, [0]+[1]*59
    fees = [100]+[1]*59
    q, depth = priced_rank(u, 58, lambda i, r: fees[i], lambda i, r: (v[i], v[i]))
    require(q == 1 and sum(depth) == 3 and not depth[0], "Expensive first record")
    return tests


def check_prefixes():
    """Compare the two-quota DP directly to all prefixes on tiny nonbinary inputs."""
    u = (3, 2, 1, 0)
    tariffs = ((0, 4, 5), (0, 1, 8), (0, 2), (0,))
    tests = 0
    for v in product(*(range(x+1) for x in u)):
        paths = []
        for x, y, prices in zip(u, v, tariffs):
            lo, hi = 0, x
            path = [(0, lo, hi)]
            while lo < hi:
                mid = (lo+hi-1)//2
                if y <= mid:
                    hi = mid
                else:
                    lo = mid+1
                path.append((prices[len(path)], lo, hi))
            paths.append(path)
        for k in range(1, len(u)+1):
            ans, depth = priced_rank(u, k, lambda i, t: tariffs[i][t],
                                     lambda i, t: paths[i][t][1:])
            opt = min(sum(p[0] for p in options) for options in product(*paths)
                      if sorted(p[1] for p in options)[k-1] == sorted(p[2] for p in options)[k-1])
            require(ans == sorted(v)[k-1] and opt == certificate_cost(u, v, k, paths),
                    "Unequal-price prefix DP")
            spent = sum(fees[r] for fees, r in zip(tariffs, depth))
            if opt:
                d = len(u)-k+1 if ans else k-u.count(0)
                first = sorted(fees[1] for fees in tariffs if len(fees) > 1)
                bound = max(Fraction(sum(max(p for p in fees if p <= x) for fees in tariffs),
                                     sum(first[:d-1])+x)
                            for row in tariffs for x in row if x >= first[d-1])
                require(opt <= spent <= bound*opt, "Unequal-price prefix bound")
            else:
                require(not spent, "Known answer")
            tests += 1
    return tests


def audit_prices(chunk, k, timing):
    u, v, seconds = ([r[j] for r in chunk] for j in (4, 5, 6))
    q = sorted(v)[k-1]
    paths = [probe_path(r[4], r[5], r[7]) for r in chunk]
    opt = certificate_cost(u, v, k, paths)
    ans, depths = priced_rank(u, k, lambda i, t: t, lambda i, t: paths[i][t][1:])
    limits = [x.bit_length() for x in u]
    d = len(u)-k+1 if q else sum(x > 0 for x in u)-len(u)+k
    bound = max(Fraction(sum(min(r, t) for r in limits), d-1+t)
                for t in range(1, max(limits)+1))
    require(ans == q and opt <= sum(depths) <= bound*opt, "Prefix comparison")
    # Whole records charged the maximum possible depth, fixed before revelation.
    ans, used = priced_rank(u, k, lambda i, t: limits[i], lambda i, t: (v[i], v[i]))
    require(set(resolve_rank(u, k, v.__getitem__)[1]) == {i for i, t in enumerate(used) if t},
            "Whole-record replay indices changed")
    price = sum(w*t for w, t in zip(limits, used))
    minimum = certificate_cost(u, v, k, whole_paths(u, v, limits))
    require(ans == q and minimum <= price <= price_bound([w for w in limits if w], d)*minimum,
            "Depth charge comparison")
    # Charge previously selected prefixes only after the selection is frozen.
    timed = []
    for row, path in zip(chunk, paths):
        x, y, probes = timing[row[3]]
        require([x, y] == row[4:6] and [[p[0], p[2]] for p in probes] == row[7],
                "Probe identity or status changed")
        menu = [path[0]]
        elapsed = 0
        for probe, (_, lo, hi) in zip(probes, path[1:]):
            elapsed += probe[1]
            require(0 < probe[1] and elapsed <= row[6], "Probe time outside record")
            menu.append((elapsed, lo, hi))
        timed.append(menu)
    all_s = sum(menu[-1][0] for menu in timed)
    whole_s = sum(menu[-1][0]*t for menu, t in zip(timed, used))
    prefix_s = sum(menu[t][0] for menu, t in zip(timed, depths))
    opt_s = certificate_cost(u, v, k, timed)
    require(opt_s <= min(prefix_s, whole_s)+1e-9 and max(prefix_s, whole_s) <= all_s,
            "Probe-only time comparison")
    return dict(min_recorded_s=certificate_cost(u, v, k, whole_paths(u, v, seconds)),
                depth_opt=minimum, depth_spent=price, depth_records=sum(used),
                depth_probes=sum(len(row[7])*t for row, t in zip(chunk, used)),
                depth_recorded_s=sum(w*t for w, t in zip(seconds, used)),
                prefix_opt=opt, prefix_probes=sum(depths), prefix_bound=str(bound),
                all_probe_s=all_s, whole_probe_s=whole_s, prefix_probe_s=prefix_s,
                prefix_min_probe_s=opt_s)


def audit_topology():
    """Replay the held-out topology with the same ordinals and unit probe prices."""
    from verify_diagnostics import PACKET_SHA, pinned, digest
    packet = json.loads(pinned("diagnostics.json", PACKET_SHA))
    rows, cut = packet["cal"], packet["cutoff"]
    k = cut["k"]
    require(len(rows) == cut["n_cal"] == 60 and k == 58
            and cut["cal_sha256"] == digest(rows, True)
            and [r["i"] for r in rows] == list(range(len(rows))), "Topology calibration roster")
    u = [r["idx_wit"] for r in rows]
    v = [r["best_idx"] for r in rows]
    paths = [probe_path(x, y, [(p["grid_idx"], p["probe_status"]) for p in row["probes"]])
             for x, y, row in zip(u, v, rows)]
    q, used = resolve_rank(u, k, v.__getitem__)
    trace = []

    def reveal(i, depth):
        trace.append((i, depth))
        return paths[i][depth][1:]

    ans, depths = priced_rank(u, k, lambda i, t: t, reveal)
    opt = certificate_cost(u, v, k, paths)
    active = [i for i, x in enumerate(u) if x >= q]
    require(ans == q == cut["idx_wit"] == cut["best_idx"] == 15 and u == v
            and [(i, x) for i, x in enumerate(u) if x != q] == [(50, 13)],
            "Topology fallback changed")
    expected = [(i, t) for t in (1, 2, 3) for i in active] + [(i, 4) for i in used]
    require(used == [0, 1, 2] and trace == expected and opt == 12, "Topology tie order")
    whole = [p for i in used for p in rows[i]["probes"]]
    prefix = [rows[i]["probes"][t-1] for i, t in trace]
    all_probes = [p for row in rows for p in row["probes"]]
    require(len(whole) == opt and len(prefix) == sum(depths) == 180 and len(all_probes) == 240,
            "Topology probe count")
    return dict(cutoff=q, finite_ordinals=[i for i, x in enumerate(u) if x < q],
                whole_ordinals=used, prefix_depths=depths, prefix_min=opt,
                whole_probes=len(whole), prefix_probes=len(prefix), all_probes=len(all_probes),
                whole_probe_s=sum(p["wall_sec"] for p in whole),
                prefix_probe_s=sum(p["wall_sec"] for p in prefix),
                all_probe_s=sum(p["wall_sec"] for p in all_probes))


def verify():
    raw = (DATA/"calibration_indices.json").read_bytes()
    probes = (DATA/"probe_timing.json").read_bytes()
    require(sha256(raw).hexdigest() == DIGEST and
            sha256(probes).hexdigest() == "1cd26292e5c180c542e33226d4a63dbcafd5433decaba859dfb2d7f11d5d47f6",
            "Calibration projections changed")
    rows = json.loads(raw)
    timing = {r[0]: r[2] for r in json.loads(probes)}
    require(len(timing) == len(rows) == 360 and set(timing) == {r[3] for r in rows},
            "Timing digest roster")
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
        vals.append(dict(realized=str(ratio), fixed_q_worst=str(sharp), worst=str(worst),
                         costs=audit_prices(chunk, 58, timing)))
    return dict(cases=check_small(), price_cases=check_prices(), prefix_cases=check_prefixes(),
                folds=vals, topology=audit_topology())


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
