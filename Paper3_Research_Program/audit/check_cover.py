"""Read-only R28 proof accounting. Usage: check_cover.py OUTPUT RECEIPTS START END WORKERS

Whole-block flow freely pairs units of adjacent blocks, with no lag cap per pair.
Only pairs witnessed by an R28 matched edge are used for extra flow. Edge legality
and coverage of the original graph rely on R28, not a reconstruction of the inputs.
"""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import accumulate
import json
from pathlib import Path
import socket
import sys
import time

RECEIPTS = "bd6472853d9a475cb6b4e2e4e22cb152373a8c26f985a4746297b2109a1f709b"


def check(ok, name):
    if not ok:
        raise ValueError(name)


def side(lengths, cover):
    check(sum(lengths) == len(cover), "cover length")
    owner = [i for i, d in enumerate(lengths) for _ in range(d)]
    counts = [0] * len(lengths)
    for i, bit in zip(owner, cover):
        counts[i] += bit
    full = sum(c == d for c, d in zip(counts, lengths))
    none = counts.count(0)
    extra = sum(d-c for c, d in zip(counts, lengths) if c)
    return owner, dict(full=full, partial=len(lengths)-full-none, uncovered=none, excess=extra)


def compare(left, right, mat, cover, nu):
    n, m = sum(left), sum(right)
    check(len(mat) == n and len(cover) == n+m, "matching shape")
    check(all(type(b) is int and b in (0, 1) for b in cover) and sum(cover) == nu, "cover")
    a, C = side(left, cover[:n])
    b, D = side(right, cover[n:])
    used, edges = set(), set()
    x, y = left.copy(), right.copy()
    for v, w in enumerate(mat):
        check(type(w) is int and -1 <= w < m, "unit index")
        if w == -1:
            continue
        check(w not in used and cover[v]+cover[n+w] == 1, "matching or cover")
        used.add(w)
        i, j = a[v], b[w]
        edges.add((i, j))
        x[i] -= 1
        y[j] -= 1
    check(len(used) == nu, "matching size")
    potential = [min(x[i], y[j]) for i, j in edges if x[i] and y[j]]
    gain = 0
    for i, j in sorted(edges):
        add = min(x[i], y[j])
        x[i] -= add
        y[j] -= add
        gain += add
    extra = C["excess"] + D["excess"]
    check(0 <= gain <= min(extra, n-nu, m-nu), "whole-block interval")
    return dict(C=C, D=D, matching=nu, rounded_excess=extra, matched_pairs=len(edges),
                potential_pairs=len(potential), overlapping_potential=sum(potential),
                direct_gain=gain, whole_lower=nu+gain, whole_upper=min(n, m, nu+extra),
                equality_by_cover=not extra)


def packing(left, right, entries, scale):
    # Use only the archived lengths and offsets. Recheck conservation, not lag feasibility.
    offsets = list(accumulate(left + right, initial=0))
    diff = [0] * (offsets[-1]+1)
    pairs = {}
    value = 0
    for i, j, t, v in entries:
        check(all(type(z) is int for z in (i, j, t, v)), "packing types")
        check(0 <= i < len(left) and 0 <= j < len(right) and 0 < v <= scale, "packing")
        first = max(0, t)
        width = min(left[i], right[j]+t) - first
        check(width > 0, "empty contact")
        for start in (offsets[i]+first, offsets[len(left)+j]+first-t):
            diff[start] += v
            diff[start+width] -= v
        pairs[i, j] = pairs.get((i, j), 0) + v
        value += width*v
    return value, max(scale, max(accumulate(diff)), max(pairs.values(), default=0))


def audit(args):
    root, idx, line = args
    start = time.process_time()
    r = json.loads(line)
    check(r["index"] == idx and r["ok"] and r["verified"] and r["rc"] == 0, "receipt")
    blob = (root / f"case{idx}" / "proof.json").read_bytes()
    check(sha256(blob).hexdigest() == r["proof_sha256"], "proof digest")
    p = json.loads(blob)
    C, D = p["C"], p["D"]
    check((len(C), len(D)) == (r["n_left"], r["n_right"]), "block counts")
    for i, a, b in C+D:
        check(all(type(z) is int for z in (i, a, b)) and 0 <= i < r["size"]+2 and 0 <= a < b, "block")
    check(len({i for i, _, _ in C+D}) == len(C+D) and all(a == 0 for _, a, _ in D), "tasks")
    left, right = ([b-a for _, a, b in blocks] for blocks in (C, D))
    n, m, nu, q = sum(left), sum(right), r["matching"], r["scale"]
    check(n == r["left"] == r["slices"] and m == r["right"] and q == p["scale"] == 10**6, "units")
    report = compare(left, right, p["matching"], p["cover"], nu)
    for key in ("p", "q", "raw_p", "raw_q"):
        check(len(p[key]) == (n+m if key.endswith("p") else r["pairs"]), "dual shape")
        check(all(type(v) is int and v >= 0 for v in p[key]), "prices")
    check(p["p"] == [v*q for v in p["cover"]] and not any(p["q"]), "chosen dual")
    check(sum(p["raw_p"])+sum(p["raw_q"]) == r["raw_price"] == q*nu, "raw dual")
    check(n+m-nu == r["unit"] == r["contact"] == r["raw_bound"], "unit bound")
    mass, den = packing(left, right, p["packing"], q)
    check((mass, den) == (r["primal"], r["den"]) and mass <= nu*den, "primal")
    check(n+m-mass//den == r["lp_ceiling"], "ceiling")
    return dict(index=idx, case=r["case"], proof_sha256=r["proof_sha256"], verified=True,
                receipt_sha256=sha256(line).hexdigest(), cpu_s=time.process_time()-start, **report)


if __name__ == "__main__":
    check(socket.gethostname().split(".")[0] in {f"node00{i}" for i in range(1, 7)}, "node")
    output, path = map(Path, sys.argv[1:3])
    start, end, workers = map(int, sys.argv[3:])
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == RECEIPTS, "receipt digest")
    rows = raw.splitlines(keepends=True)
    check(0 <= start < end <= len(rows) == 8 and 1 <= workers <= end-start, "shard")
    jobs = [(output, i, rows[i]) for i in range(start, end)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for item in pool.map(audit, jobs):
            print(json.dumps(item, separators=(",", ":"), allow_nan=False), flush=True)
    print("DONE check_cover", start, end, "verified", len(jobs), flush=True)
