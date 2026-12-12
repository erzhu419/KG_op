"""One prospective MMCN_P1 archive. Only paired() and partial() invoke solvers.

The two bisection policies have separate fresh clocks and no shared replies.
A discarded probe raises the lower endpoint of the *algorithm's* interval.
It supplies no mathematical exclusion. Finalize replays using stdlib only.
"""
from hashlib import sha256
import json
import math
from time import perf_counter

if __package__:
    from .postseal_external import GRID, FULL, MODEL_SHA, _witness_index
else:
    from postseal_external import GRID, FULL, MODEL_SHA, _witness_index

N, RANK, ARCS = 60, 58, 110
ORDER_SEED = 44200000
PROBE, HEADROOM, DIRECT = 10., .05, 40.
DIRECT_FIRST = frozenset(sorted(range(N), key=lambda i: sha256(
    f"{ORDER_SEED}:{i}".encode()).digest())[:N//2])


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


def _order(i):
    return ["direct", "full"] if i in DIRECT_FIRST else ["full", "direct"]


def _valid_index(idx):
    return type(idx) is int and 0 <= idx <= FULL


def _number(x):
    return type(x) in (float, int) and math.isfinite(x)


def _seconds(x):
    return _number(x) and x >= 0


def _disagreement(p, y):
    _check(isinstance(y, str) and len(y) == ARCS and set(y) <= {"0", "1"}, "Binary vector")
    clipped = (min(.999, max(.001, x)) for x in p)
    return max((abs(math.log(a/(1-a))) for a, bit in zip(clipped, y)
                if (a >= .5) != (bit == "1")), default=None)


def _validate_row(i, row):
    _check(type(i) is int and 0 <= i < N and row["i"] == i and row["seed"] == 44000000+i
           and row["stage"] == "ref" and row["ok"] is True and row["model_sha256"] == MODEL_SHA,
           "Reference identity")
    l, u = row["l_ref"], row["u_ref"]
    y, p, g = row["y_ref"], row["p"], row["witness_gamma"]
    _check(type(row["ref_valid"]) is bool and _seconds(row["ref_wall_sec"]), "Reference flags")
    if row["ref_valid"]:
        _check(_number(l) and _number(u) and 1e-9 < l <= u and len(p) == ARCS and
               all(_number(a) and 0 < a < 1 for a in p), "Prediction or reference")
    verified = row["ref_valid"] and y is not None and u <= 1.01*l
    _check(row["verified_1pct"] is verified and (g is not None) == verified, "Witness eligibility")
    if verified:
        score = _disagreement(p, y)
        expected = 0. if score is None else score + 2e-9
        _check(_number(g) and abs(g-expected) < 1e-11, "Witness padding")
    _check(_valid_index(row["idx_wit"]) and row["idx_wit"] == _witness_index(g), "Witness index")


def _probe(inst, row, mid, loc):
    start = perf_counter()
    lb, ub, n_fix = loc.export_optset_gamma_cuts(row["p"], GRID[mid])
    rem = max(0., PROBE - HEADROOM - (perf_counter()-start))
    r = loc.check_restricted_feasible_rcut_detailed(inst, lb, ub, row["l_ref"],
                                                  r_cut=.01, cal_solve_cap=rem)
    elapsed = max(r["wall_sec"], perf_counter()-start)
    return dict(i=row["i"], grid_idx=mid, n_fix=n_fix, wall_sec=elapsed, cap_sec=rem,
                solver_wall_sec=r["wall_sec"], overdue=elapsed > PROBE,
                raw_status=r["probe_status"], feasible=r["feasible"],
                probe_status="unresolved" if elapsed > PROBE else r["probe_status"],
                u_best=r["u_best"], l_best=r["l_best"])


def _advance(row, left, right, p):
    mid = (left+right-1)//2
    _check(0 <= left < right <= FULL and p["i"] == row["i"] and p["grid_idx"] == mid
           and type(p["n_fix"]) is int and 0 <= p["n_fix"] <= ARCS, "Probe identity")
    dt = p["wall_sec"]
    _check(_seconds(dt) and _seconds(p["solver_wall_sec"]) and p["solver_wall_sec"] <= dt
           and _seconds(p["cap_sec"]) and p["cap_sec"] <= PROBE-HEADROOM
           and p["overdue"] is (dt > PROBE), "Probe clock")
    raw = p["raw_status"]
    _check(raw in ("found", "proven_excluded", "unresolved") and p["feasible"] is (raw == "found")
           and p["probe_status"] == ("unresolved" if dt > PROBE else raw), "Probe outcome")
    if p["probe_status"] == "found":
        _check(_number(p["u_best"]) and 0 < p["u_best"] <= 1.01*row["l_ref"], "Witness cost")
        return left, mid
    return mid+1, right


def _search(rows, request, adaptive):
    """Consume only the next requested probe, live or by exact receipt replay."""
    hi = [r["idx_wit"] for r in rows]
    lo = [0 if r["ref_valid"] else FULL for r in rows]
    depth = [0]*len(rows)
    trace = []
    k = RANK-1 if adaptive else 0
    while sorted(lo)[k] != sorted(hi)[k]:
        upper = sorted(hi)[k]
        eligible = (i for i in range(len(rows)) if lo[i] < upper <= hi[i])
        j = min(eligible, key=lambda i: (depth[i]+1, -hi[i], i))
        _check(depth[j] < 4, "Exceeded four probes")
        p = request(rows[j], (lo[j]+hi[j]-1)//2)
        lo[j], hi[j] = _advance(rows[j], lo[j], hi[j], p)
        trace.append(p)
        depth[j] += 1
    return dict(idx=sorted(hi)[k], depth=depth, lo=lo, hi=hi, trace=trace)


def _prepare():
    if __package__:
        from . import prospective_data as data, prospective_direct as direct
    else:
        import prospective_data as data
        import prospective_direct as direct
    from src.stalactite import mcnf_localization as loc
    _check(loc.OPTSET_GAMMA_GRID == GRID[:-1] + (math.inf,) and loc.EPS_FP == 1e-9
           and loc.PROB_CLAMP == .001, "Grid changed")
    return data.instance, direct.solve, loc


def _bisect(rows, adaptive, instance, loc):
    start = perf_counter()
    instances = {}

    def request(row, mid):
        i = row["i"]
        if i not in instances:
            instances[i] = instance(i)
        return _probe(instances[i], row, mid, loc)

    result = _search(rows, request, adaptive)
    result["wall_sec"] = perf_counter()-start
    return result


def paired(i, row):
    _validate_row(i, row)
    instance, solve, loc = _prepare()
    out = dict(i=i, seed=row["seed"], order_seed=ORDER_SEED, order=_order(i),
               reference_sha256=_digest(row))
    for arm in out["order"]:
        if arm == "full":
            r = _bisect([row], False, instance, loc)
            out[arm] = dict(idx=r["idx"], wall_sec=r["wall_sec"], probes=r["trace"])
        else:
            start = perf_counter()
            solved = solve(instance(i), row["p"], row["l_ref"], limit=DIRECT) if row["ref_valid"] else None
            idx = min(row["idx_wit"], solved["idx"]) if solved else FULL
            out[arm] = dict(idx=idx, solve=solved, wall_sec=perf_counter()-start)
    return out


def partial(rows):
    _check(len(rows) == N, "Incomplete cohort")
    for i, row in enumerate(rows):
        _validate_row(i, row)
    instance, _, loc = _prepare()
    result = _bisect(rows, True, instance, loc)
    result["reference_sha256"] = _digest(rows)
    return result


def _replay(rows, record, adaptive):
    probes = record["trace" if adaptive else "probes"]
    it = iter(probes)
    def request(row, mid):
        p = next(it, None)
        _check(p is not None, "Missing probe")
        return p

    result = _search(rows, request, adaptive)
    _check(result["trace"] == probes and _valid_index(record["idx"]) and result["idx"] == record["idx"]
           and _seconds(record["wall_sec"]) and
           record["wall_sec"]+1e-8 >= sum(p["wall_sec"] for p in probes), "Bisection trace or time")
    if adaptive:
        _check(record["reference_sha256"] == _digest(rows) and
               all(result[k] == record[k] for k in ("depth", "lo", "hi")), "Partial state")


def _check_direct(row, arm):
    s = arm["solve"]
    _check(_valid_index(arm["idx"]) and _seconds(arm["wall_sec"]), "Direct metadata")
    if not row["ref_valid"]:
        _check(s is None and arm["idx"] == FULL, "Invalid reference must fall back")
        return
    _check(s is not None and _valid_index(s["idx"]) and s["limit_sec"] == DIRECT and
           _seconds(s["wall_sec"]) and arm["wall_sec"]+1e-8 >= s["wall_sec"]
           and s["overdue"] is (s["wall_sec"] > DIRECT) and s["accepted"] is (s["status"] == "found"),
           "Direct solver clock or status")
    if s["accepted"]:
        score = _disagreement(row["p"], s["y"]) or 0.
        _check(not s["overdue"] and _number(s["score"]) and abs(s["score"]-score) < 1e-11
               and _number(s["cost"]) and 0 < s["cost"] <= 1.01*row["l_ref"]
               and s["idx"] == _witness_index(s["score"]), "Direct witness")
    else:
        _check(s["idx"] == FULL, "Unverified direct solution")
    _check(arm["idx"] == min(row["idx_wit"], s["idx"]), "Lost common witness")


def finalize(rows, pairs, partial_result):
    """Validate exact cohort, status, clocks, acquisition order and common fallback."""
    _check(len(rows) == len(pairs) == N, "Incomplete calibration")
    for i, (r, pair) in enumerate(zip(rows, pairs)):
        _validate_row(i, r)
        _check(pair["i"] == i and pair["seed"] == r["seed"] and pair["order_seed"] == ORDER_SEED
               and pair["order"] == _order(i) and pair["reference_sha256"] == _digest(r),
               "Paired identity")
        _check_direct(r, pair["direct"])
        _replay([r], pair["full"], False)
    _replay(rows, partial_result, True)
    indices = {a: sorted(x[a]["idx"] for x in pairs)[RANK-1] for a in ("direct", "full")}
    indices["partial"] = partial_result["idx"]
    costs = {a: sum(x[a]["wall_sec"] for x in pairs) for a in ("direct", "full")}
    costs["partial"] = partial_result["wall_sec"]
    return dict(indices=indices, k=RANK, n_cal=N, policy_wall_sec=costs,
                n_full_probes=sum(len(x["full"]["probes"]) for x in pairs),
                n_partial_probes=len(partial_result["trace"]), reference_sha256=_digest(rows),
                paired_sha256=_digest(pairs), partial_sha256=_digest(partial_result))
