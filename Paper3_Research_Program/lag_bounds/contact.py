"""Bound-only held-out contact diagnostic. See CONTACT.md. No local case execution."""

import socket
import time
from fractions import Fraction
from itertools import accumulate
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from certificate import (
    ARCHIVE,
    PANEL as CLOSED,
    certify,
    close_lags,
    digest,
    matrices,
    parse,
    require,
    screen,
    verify_row,
)

# UBO size, ID, Table 4 lower bound, published feasible objective, Table 3 lower bound
PANEL = (
    (500, 6, 1345, 2035, 1350),
    (500, 8, 1328, 2212, 1208),
    (500, 38, 1448, 2575, 1398),
    (1000, 2, 2515, 5479, 2518),
    (1000, 9, 2418, 4231, 2414),
    (1000, 10, 2482, 3702, 2441),
    (1000, 35, 2568, 4737, 2563),
    (1000, 68, 2536, 4688, 2550),
)
Q = 1_000_000


def tables(names):
    actual = {k for k in names if k.endswith(".cons")}
    keys = [k[:2] for k in (*CLOSED, *PANEL)]
    expected = {
        f"cumulative-lifting-checker-master/instances/testset_ubo{s}_converted/psp{i}.cons"
        for s, i in keys
    }
    require(
        len(keys) == len(expected) == 16 and actual == expected,
        "not the disjoint Table 4 complement",
    )


def pair_range(left, right, resource, lower):
    i, a, b = left
    j, c, d = right
    if resource[i, j]:
        return None
    lo = max(c - d + 1, int(lower[i, j]) + c - a)
    hi = min(b - a - 1, -int(lower[j, i]) + c - a)
    return (lo, hi) if lo <= hi else None


def lengths(group):
    return [int(b - a) for _, a, b in group]


def families(C, dur, resource, h, lower):
    # The first family is frozen. The second considers only entire, distinct tasks.
    used = {i for i, _, _ in C}
    dc = lengths(C)
    candidates = []
    for j in range(len(dur)):
        if j in used or not dur[j]:
            continue
        d = int(dur[j])
        mass = 0
        for i, row in enumerate(C):
            limits = pair_range(row, (j, 0, d), resource, lower)
            if limits is not None:
                lo, hi = limits
                mass += min(dc[i], d, dc[i] - lo, d + hi)
        candidates.append((Fraction(mass, d), -d, j))
    selected = []
    for _, _, j in sorted(candidates):
        if not h[j, selected].any():
            selected.append(j)
    return [(j, 0, int(dur[j])) for j in selected]


def pairs_for(C, D, resource, lower):
    require(not ({i for i, _, _ in C} & {j for j, _, _ in D}), "shared activity")
    return [
        (i, j, *z)
        for i, c in enumerate(C)
        for j, d in enumerate(D)
        if (z := pair_range(c, d, resource, lower)) is not None
    ]


@lru_cache(maxsize=1024)
def tile(d, e, lo, hi):
    delta = np.arange(d)[:, None] - np.arange(e)
    return (lo <= delta) & (delta <= hi)


def matching(dc, dd, pairs):
    """Return primal matching and a minimum unit cover by alternating reachability."""
    n, m = sum(dc), sum(dd)
    require(n * m <= 50_000_000, "matching memory limit")
    graph = np.zeros((n, m), dtype=bool)
    x = list(accumulate(dc, initial=0))
    y = list(accumulate(dd, initial=0))
    for i, j, lo, hi in pairs:
        graph[x[i] : x[i + 1], y[j] : y[j + 1]] = tile(dc[i], dd[j], lo, hi)
    mat = (
        maximum_bipartite_matching(csr_matrix(graph), perm_type="column")
        if m
        else np.full(n, -1, dtype=np.int32)
    )
    l = np.flatnonzero(mat >= 0)
    r = mat[l]
    require(len(mat) == n and len(np.unique(r)) == len(r) and graph[l, r].all(), "invalid matching")
    reachable = mat < 0
    marked = np.zeros(m, dtype=bool)
    frontier = np.flatnonzero(reachable)
    mate = np.full(m, -1, dtype=np.int32)
    mate[r] = l
    while len(frontier):
        new = graph[frontier].any(axis=0) & ~marked
        marked |= new
        frontier = mate[new]
        require((frontier >= 0).all(), "augmenting path")
        reachable[frontier] = True
    require(not graph[reachable][:, ~marked].any(), "uncovered edge")
    cover = np.r_[~reachable, marked].astype(int).tolist()
    require(sum(cover) == len(r), "matching/cover mismatch")
    return mat.tolist(), cover


def repair(dc, dd, pairs, prices, scale=Q):
    """Return integer dual numerator and pair prices in pair order. All arithmetic exact."""
    require(
        type(scale) is int
        and scale > 0
        and len(prices) == sum(dc) + sum(dd)
        and all(type(p) is int and p >= 0 for p in prices),
        "invalid prices",
    )
    x = list(accumulate(dc, initial=0))
    y = list(accumulate(dd, initial=sum(dc)))
    pref = list(accumulate(prices, initial=0))
    q = []
    for i, j, lo, hi in pairs:
        v = 0
        for t in range(lo, hi + 1):
            a = max(0, t)
            b = min(dc[i], dd[j] + t)
            z = pref[x[i] + b] - pref[x[i] + a] + pref[y[j] + b - t] - pref[y[j] + a - t]
            v = max(v, (b - a) * scale - z)
        q.append(v)
    return sum(prices) + sum(q), q


def verify_prices(C, D, resource, lower, p, q, scale=Q):
    """Independent reconstruction from original block start offsets, no LP indices."""
    require(
        len(p) == sum(lengths(C) + lengths(D)) and all(type(v) is int and v >= 0 for v in p + q),
        "bad certificate",
    )
    groups = {}
    off = 0
    for i, a, b in C + D:
        groups[i] = list(accumulate(p[off : off + b - a], initial=0))
        off += b - a
    pos = 0
    for i, a, b in C:
        for j, c, d in D:
            if resource[i, j]:
                continue
            # Here z is the difference of original starts, not block starts.
            first = max(int(lower[i, j]), a - d + 1)
            last = min(-int(lower[j, i]), b - c - 1)
            if first > last:
                continue
            require(pos < len(q), "missing pair")
            left, right = groups[i], groups[j]
            for z in range(first, last + 1):
                s = max(a, c + z)
                f = min(b, d + z)
                total = left[f - a] - left[s - a] + right[f - c - z] - right[s - c - z] + q[pos]
                require(f > s and total >= scale * (f - s), "underpriced run")
            pos += 1
    require(pos == len(q), "extra pairs")
    return (sum(p) + sum(q)) // scale


def trial_packing(dc, dd, pairs, entries, scale=Q):
    """Recalculate every used resource. Rescale the rounded solution if necessary."""
    bounds = {(i, j): (lo, hi) for i, j, lo, hi in pairs}
    offsets = list(accumulate(dc + dd, initial=0))
    load = [0] * offsets[-1]
    used = {}
    weight = 0
    for i, j, t, v in entries:
        lo, hi = bounds[i, j]
        require(type(v) is int and 0 < v <= scale and lo <= t <= hi, "invalid packing")
        used[i, j] = used.get((i, j), 0) + v
        for a in range(max(t, 0), min(dc[i], dd[j] + t)):
            load[offsets[i] + a] += v
            load[offsets[len(dc) + j] + a - t] += v
            weight += v
    den = max(scale, max(load, default=0), max(used.values(), default=0))
    return weight, den


def one(index, archive):
    require(socket.gethostname().split(".")[0] in {f"node00{k}" for k in range(1, 7)}, "wrong node")
    require(type(index) is int and 0 <= index < len(PANEL), "unknown key")
    require(digest(Path(archive).read_bytes()) == ARCHIVE, "archive mismatch")
    size, ident, published, ub, other = PANEL[index]
    prefix = f"cumulative-lifting-checker-master/instances/testset_ubo{size}_converted/psp{ident}"
    with ZipFile(archive) as z:
        names = {v.casefold(): v for v in z.namelist()}
        require(len(names) == len(z.namelist()), "name collision")
        tables(names)
        dzn, cons = (z.read(names[prefix + s]) for s in (".dzn", ".cons"))
    dur, cap, dem, lags, weights, rhs = parse(dzn, cons, size)
    checked = verify_row(dem, cap, weights, rhs)
    require(int((dur @ weights + rhs - 1) // rhs) == published, "published bound mismatch")
    original = screen(dur, cap, dem, lags, weights)
    C = original.pop("proof")
    # Reconstruct using the identical lag convention for the independent certificate.
    lower = close_lags(len(dur), lags)
    resource, h = matrices(dur, cap, dem, lower)
    D = families(C, dur, resource, h, lower)
    require(certify(C, dur, resource, lower) == original["slices"], "wrong first length")
    certify(D, dur, resource, lower)
    dc, dd = lengths(C), lengths(D)
    pairs = pairs_for(C, D, resource, lower)
    mat, cover = matching(dc, dd, pairs)
    total = sum(dc) + sum(dd)
    nu = sum(cover)
    unit = total - nu
    base = max(
        published,
        other,
        unit,
        original["critical_path"],
        original["slices"],
        *original["resource"],
        *original["lag_clique"],
        *original["windows"],
    )
    from contact_lp import optimize

    # One fresh subprocess per case, reserve time for checking all columns.
    p, info = optimize(dc, dd, pairs, 20.0)
    packing = info.pop("_packing", [])
    mass, den = trial_packing(dc, dd, pairs, packing)
    numerator, q = repair(dc, dd, pairs, p)
    raw_p, raw_q = p, q
    candidate = total - numerator // Q
    # The unit cover is always feasible. Record the raw value even on regression.
    method = "prices"
    if numerator >= nu * Q:
        require(
            verify_prices(C, D, resource, lower, raw_p, raw_q) == numerator // Q,
            "raw dual reconstruction mismatch",
        )
        p = [a * Q for a in cover]
        q = [0] * len(pairs)
        method = "matching"
    upper = verify_prices(C, D, resource, lower, p, q)
    require(upper == min(nu, numerator // Q), "dual reconstruction mismatch")
    require(mass * Q <= min(nu * Q, numerator) * den, "dual below primal")
    contact = total - upper
    result = max(base, contact)
    require(contact >= unit and result <= ub, "contradictory bound")
    return dict(
        verified=True,
        index=index,
        case=f"UBO{size}-{ident}",
        size=size,
        dzn=digest(dzn),
        cons=digest(cons),
        checked=checked,
        published=published,
        other=other,
        ub=ub,
        n_left=len(C),
        n_right=len(D),
        left=sum(dc),
        right=sum(dd),
        pairs=len(pairs),
        lp=info,
        matching=nu,
        unit=unit,
        base=base,
        raw_bound=candidate,
        raw_delta=candidate - base,
        raw_price=numerator,
        primal=mass,
        den=den,
        lp_ceiling=total - mass // den,
        scale=Q,
        method=method,
        contact=contact,
        contact_delta=contact - base,
        result=result,
        increment=result - base,
        elapsed_cpu=time.process_time(),
        **original,
        proof=dict(
            raw_p=raw_p,
            raw_q=raw_q,
            packing=packing,
            C=C,
            D=D,
            matching=mat,
            cover=cover,
            p=p,
            q=q,
            scale=Q,
        ),
    )
