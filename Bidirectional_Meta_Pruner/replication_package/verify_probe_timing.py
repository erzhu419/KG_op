"""Conservative deadline sensitivity for the archived offline protocols."""
from collections import Counter
from hashlib import sha256
import json
import math
from verify_calibration import GRID, DATA, require


def check_bounds(ref, status, upper, lower):
    """Classify again after outward ordering, independent of the solver flag."""
    require(all(x is None or math.isfinite(x) for x in (upper, lower)), "Nonfinite bound")
    u = math.inf if upper is None else upper
    l = -math.inf if lower is None else lower
    if l > u:
        require(l-u <= math.ulp(u), "Probe bounds crossed by more than one ULP")
    limit = 1.01 * ref
    computed = ("found" if max(u, l) <= limit else
                "proven_excluded" if min(u, l) > limit + 1e-5 else "unresolved")
    require(computed == status, "Outward probe classification changed")
    return l > u


def score_envelope(records, omit_inversions=False):
    """First feasible mask under the conservative reference cutoff, not the best true-gap mask."""
    bounds = []
    for _, ref, (initial, final, probes), *_ in records:
        lo, hi = 0, initial
        for m, elapsed, status, u, lower in probes:
            inverted = check_bounds(ref, status, u, lower)
            if omit_inversions and inverted:
                # Use independent feasible solutions and exclusions at the actual queried masks.
                continue
            if status == "proven_excluded":
                lo = max(lo, m+1)
            elif status == "found":
                hi = min(hi, m)
        require(0 <= lo <= hi <= initial < len(GRID), "Contradictory mask evidence")
        require(omit_inversions or hi == final, "Upper envelope changed")
        bounds.append((lo, hi))
    low, high = (sorted(vals)[57] for vals in zip(*bounds))
    return dict(rank58=[GRID[low], GRID[high]], closed=sum(x == y for x, y in bounds))


def verify():
    raw = (DATA/"probe_timing.json").read_bytes()
    require(sha256(raw).hexdigest()=="1cd26292e5c180c542e33226d4a63dbcafd5433decaba859dfb2d7f11d5d47f6",
            "Probe timing projection changed")
    rows = json.loads(raw)
    ids = json.loads((DATA/"calibration_indices.json").read_bytes())
    require(len(rows) == len(ids) == 360, "Missing rows")
    totals, delayed, changed, checked = Counter(), Counter(), [], 0
    inversions, late_lp_exclusions = Counter(), 0
    for i in range(0, 360, 60):
        family, a = ids[i][:2]
        diag = json.loads((DATA/"stage2_diag"/f"{family}_archive_{a}_diag.json").read_bytes())
        for col, name in enumerate(("eb","equiv","lp"), 2):
            counts, sealed, strict = Counter(), [], []
            domain = (0.20,0.15,0.10,0.05,0.02,0.01,1e-4,-1.0) if name=="lp" else GRID
            for j in range(i, i+60):
                row = rows[j]
                require(row[0] == ids[j][3] and 0 < row[1] < math.inf, "Invalid source")
                initial, final, probes = row[col]
                require(0 <= final <= initial < len(domain), "Grid range")
                if name == "eb":
                    require([initial, final] == ids[j][4:6] and
                            [[p[0],p[2]] for p in probes] == ids[j][-1], "EB projection mismatch")
                lo, hi, best, safe, intact = 0, initial-1, initial, initial, True
                for m, elapsed, status, u, lower in probes:
                    require(0 <= elapsed < math.inf and lo <= hi and m == (lo+hi)//2, "Probe path")
                    require(status in ("found","unresolved","proven_excluded") and
                            (status=="found") == (u is not None and 0 < u <= 1.01*row[1]), "Qualification")
                    if check_bounds(row[1], status, u, lower):
                        inversions[status] += 1
                    totals[status] += 1
                    counts[status] += 1
                    if elapsed > 10:
                        delayed[status] += 1
                        if status == "proven_excluded" and name == "lp":
                            late_lp_exclusions += 1
                    if status == "found":
                        best, hi = m, m-1
                        # If a late hit affected branching, drop its entire suffix.
                        intact = intact and elapsed <= 10
                        if intact:
                            safe = m
                    else:
                        lo = m+1
                require(lo > hi and best == final, "Unfinished or inconsistent bisection")
                if safe != final:
                    changed.append([family, a, j-i, name, final, safe])
                sealed.append(best)
                strict.append(safe)
            require(counts == Counter(diag["optset_probe_audit"][name]["probe_status_counts"]), "Status mismatch")
            key = "theta_optset_lp" if name=="lp" else "gamma_optset_"+name
            require(sorted(sealed)[57] == sorted(strict)[57] and
                    domain[sorted(sealed)[57]] == diag[key], "Rank changed")
            checked += 1
    require(inversions == {"found": 1, "proven_excluded": 40} and late_lp_exclusions == 4,
            "Numerical or deadline sensitivity changed")
    envelopes = {}
    for i, expected in enumerate(((2.9, 3.3), (4.4, 5.8), (3.8, 3.8), (1.6, 2.5), (1.9, 3.3), (1.9, 2.9))):
        subset = rows[60*i:60*(i+1)]
        full = score_envelope(subset)
        clean = score_envelope(subset, omit_inversions=True)
        require(full["rank58"] == clean["rank58"] == list(expected), "Direct score envelope changed")
        envelopes["_".join(map(str, ids[60*i][:2]))] = dict(all=full, without_inversions=clean)
    require(sum(f["all"]["closed"] for f in envelopes.values()) == 314 and
            sum(f["without_inversions"]["closed"] for f in envelopes.values()) == 299, "Closure mismatch")
    return dict(score_envelope=envelopes, inversions=dict(inversions), late_lp_exclusions=late_lp_exclusions,
                probes=sum(totals.values()), totals=dict(totals), overdue=dict(delayed),
                changed_rows=changed, unchanged_ranks=checked)


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
