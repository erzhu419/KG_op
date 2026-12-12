"""Whole-record sensitivity of EB calibration. No solver calls or score refits."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import math

DATA = Path(__file__).resolve().parent / "data"
GRID = (0.4, 0.7, 1.0, 1.3, 1.6, 1.9, 2.2, 2.5, 2.9, 3.3, 3.8, 4.4, 5.0, 5.8, 6.8, math.inf)
DIGEST = "75b084f3280f22e31095db4d783ae9531718b865e898868f5531ee22bba57b57"


def require(test, reason):
    if not test:
        raise ValueError(reason)


def resolve_rank(witness, k, refine):
    """Reveal whole records by descending initial index, never by unseen probe outcomes."""
    require(1 <= k <= len(witness) and min(witness) >= 0, "Invalid input")
    lower, upper = [0] * len(witness), list(witness)
    order = sorted(range(len(witness)), key=lambda i: (-witness[i], i))
    used = []
    for i in order:
        if sorted(lower)[k-1] == sorted(upper)[k-1]:
            break
        value = refine(i)
        require(0 <= value <= witness[i], "A refinement must respect the initial bound")
        lower[i] = upper[i] = value
        used.append(i)
    return sorted(upper)[k-1], used


def minimum_reveals(w, z, k):
    """Size of a shortest certificate with hindsight, not a feasible policy."""
    q = sorted(z)[k-1]
    h = len(w)-k+1
    upper = max(0, sum(v > q for v in w) - h + 1)
    lower = h if q > 0 else 0
    joint = sum(v > q == r for v, r in zip(w, z))
    return upper + lower - min(upper, lower, joint)


def audit(rows, diag, family, archive, manifest):
    require(len(rows) == 60, "Wrong fold size")
    w, z, walls, counts, status = [], [], [], [], Counter()
    for j, (f, a, i, digest, init, final, wall, probes) in enumerate(rows):
        path = f"study2_confirm_v2p1_{family}/stage2c/cal_{120*archive+60+j:04}.pkl"
        require((f, a, i, digest) == (family, archive, j, manifest[path]), "Wrong calibration identity")
        require(0 <= final <= init < len(GRID) and 0 <= wall < math.inf, "Invalid calibration row")
        lo, hi, best = 0, init-1, init
        for m, outcome in probes:
            require(lo <= hi and m == (lo+hi)//2, "Incorrect bisection path")
            status[outcome] += 1
            if outcome == "found":
                hi, best = m-1, m
            else:
                require(outcome in ("proven_excluded", "unresolved"), "Unknown status")
                lo = m+1
        require(lo > hi and best == final, "Wrong endpoint")
        w.append(init)
        z.append(final)
        walls.append(wall)
        counts.append(len(probes))
    k = 58
    baseline = sorted(w)[k-1]
    q, used = resolve_rank(w, k, z.__getitem__)
    frozen = diag["optset_probe_audit"]["eb"]
    check = next(i for i, g in enumerate(GRID) if g-1e-9 > diag["gamma_witness_eb"])
    require(check == baseline and sorted(z)[k-1] == q and GRID[q] == diag["gamma_optset_eb"],
            "Threshold mismatch")
    require(status == Counter(frozen["probe_status_counts"]) and sum(counts) == frozen["n_probes_total"]
            and math.isclose(sum(walls), frozen["total_wall_sec"], abs_tol=1e-8, rel_tol=0)
            and sum(x>y for x,y in zip(w,z)) == frozen["n_probe_improved_over_witness"],
            "Probe audit mismatch")
    return dict(witness_grid=GRID[baseline], optset_grid=GRID[q],
                strict_improvements=sum(x>y for x,y in zip(w,z)),
                crosses_cutoff=sum(x>q>=y for x,y in zip(w,z)),
                minimum_reveals=minimum_reveals(w,z,k), records_used=len(used),
                probes_used=sum(counts[i] for i in used), probes_total=sum(counts),
                recorded_s_used=sum(walls[i] for i in used), recorded_s_total=sum(walls))


def verify():
    b = (DATA/"calibration_indices.json").read_bytes()
    require(sha256(b).hexdigest() == DIGEST, "Projection changed")
    raw = (DATA/"study2_execution_SHA256SUMS.txt").read_bytes()
    require(sha256(raw).hexdigest() == "51042150103b46ade40d85f88f7fe2c41d825ef191ef1607aeaf263f8b7f4bb8",
            "Execution manifest changed")
    manifest = dict(s.split()[::-1] for s in raw.decode().splitlines())
    rows = json.loads(b)
    require(len(rows) == 360, "Incomplete calibration packet")
    report = {}
    for j, family in enumerate(("mmcn_p1", "mcnf_b")):
        for a in range(3):
            start = j*180 + 60*a
            key = f"{family}_archive_{a}"
            diag = json.loads((DATA/"stage2_diag"/(key+"_diag.json")).read_bytes())
            report[key] = audit(rows[start:start+60], diag, family, a, manifest)
    return report


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, allow_nan=False))
