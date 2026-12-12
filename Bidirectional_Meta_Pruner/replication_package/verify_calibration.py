"""Whole-record sensitivity of EB calibration. No solver calls or score refits."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import math

DATA = Path(__file__).resolve().parent / "data"
GRID = (0.4, 0.7, 1.0, 1.3, 1.6, 1.9, 2.2, 2.5, 2.9, 3.3, 3.8, 4.4, 5.0, 5.8, 6.8, math.inf)
DIGEST = "75b084f3280f22e31095db4d783ae9531718b865e898868f5531ee22bba57b57"
PADDING_DIGEST = "91f384923da0fef38ae683c194d07ec60bce539829abea5b8cd254d11dabcbbe"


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


def audit_padding(rows, summary, diag, manifest):
    """Bound free corrections from order statistics without estimating missing scores."""
    family, a = rows[0][:2]
    path = f"study2_confirm_v2p1_{family}/stage2/archive_{a}_loc.pkl"
    k, n = summary["order_statistic_k"], summary["n_cal"]
    require((summary["family"],summary["archive"],summary["sha256"],k,n) ==
            (family,a,manifest[path],58,len(rows)), "Wrong witness order statistic")
    w = summary["q_hat"]
    u, z = [r[4] for r in rows], [r[5] for r in rows]
    full = len(GRID)-1
    # A non-full initial mask requires a verified witness. Here these account
    # for every finite score, so the full entries must all be unverified.
    require(summary["n_infinite"] == u.count(full) and summary["n_finite"] == n-u.count(full)
            and all(y == full for x,y in zip(u,z) if x == full), "Witness counts changed")
    require(w == diag["gamma_witness_eb"] and 0 < w < math.inf, "Wrong continuous cutoff")
    # Retention requires max wrong log odds < g - eps. The stored score adds
    # 2 eps, with 0 for no errors. Use 3 eps as a conservative envelope for
    # that difference including binary64 rounding. Rank commutes with rounding
    # onto the grid, so it suffices to check the endpoints at rank k.
    eps = 1e-9
    def grid_index(score):
        return next(i for i,g in enumerate(GRID) if g-eps > score)
    b = sorted(u)[k-1]
    require(min(y-x for x,y in zip(GRID,GRID[1:])) > 3*eps and
            grid_index(w) == grid_index(max(0.,w-3*eps)) == b, "Padding can change rank")
    # At most one step per finite row can be free. At the boundary, at
    # least n-k+1 rows must stay at or above b even after depadding.
    spare = sum(x >= b for x in u)-(n-k+1)
    singles = sum(x == b and y == b-1 for x,y in zip(u,z))
    extra = max(0, singles-spare)
    large = sum(x-y >= 2 for x,y in zip(u,z))
    improved = sum(x > y for x,y in zip(u,z))
    return dict(finite=summary["n_finite"], continuous=w, unpadded_grid=GRID[b],
                two_or_more_steps=large, extra_by_rank=extra,
                strict_after_free_correction_bounds=[large+extra, improved])


def verify():
    b = (DATA/"calibration_indices.json").read_bytes()
    require(sha256(b).hexdigest() == DIGEST, "Projection changed")
    raw = (DATA/"study2_execution_SHA256SUMS.txt").read_bytes()
    require(sha256(raw).hexdigest() == "51042150103b46ade40d85f88f7fe2c41d825ef191ef1607aeaf263f8b7f4bb8",
            "Execution manifest changed")
    manifest = dict(s.split()[::-1] for s in raw.decode().splitlines())
    rows = json.loads(b)
    require(len(rows) == 360, "Incomplete calibration packet")
    raw = (DATA/"witness_padding.json").read_bytes()
    require(sha256(raw).hexdigest() == PADDING_DIGEST, "Witness summary changed")
    summaries = json.loads(raw)
    require(len(summaries) == 6, "Missing witness summaries")
    report = {}
    for j, family in enumerate(("mmcn_p1", "mcnf_b")):
        for a in range(3):
            start = j*180 + 60*a
            key = f"{family}_archive_{a}"
            diag = json.loads((DATA/"stage2_diag"/(key+"_diag.json")).read_bytes())
            report[key] = audit(rows[start:start+60], diag, family, a, manifest)
            report[key]["padding"] = audit_padding(rows[start:start+60], summaries[3*j+a], diag, manifest)
    return report


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, allow_nan=False))
