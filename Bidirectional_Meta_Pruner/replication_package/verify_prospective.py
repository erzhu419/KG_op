"""Verify the one-archive diagnostic from compact records, without a solver.

Reconstruct the search paths, cutoffs, proof grades, charges and decisions.
The records retain first receipts and reported primal residuals. They do not
contain complete event histories, target predictions, or the original flows.
In each contrast, a positive difference favors the named bisection policy.
"""
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
import math
from pathlib import Path
import random
from statistics import mean

MODEL = "081e6ffea8e71cf4f92e1b13478e619bf26280d6d82a327cb8a24f152a2df574"
DATA = Path(__file__).resolve().parent / "data" / "prospective.json"
PACKET_SHA = "8686f346efcc57ed93fab0122e5086f6dd724283cb2bc1a4b3944e0a3cc6cc4b"
GRID = (.4, .7, 1., 1.3, 1.6, 1.9, 2.2, 2.5, 2.9, 3.3, 3.8, 4.4, 5., 5.8, 6.8, None)
ARMS = ("direct", "full", "partial")
LABELS = ("GOOD", "BAD", "AMBIGUOUS", "UNCERTIFIED")
LIMITS = {"ref": (60, 170), "paired": (60, 98), "partial": (1, 2470), "target": (48, 265)}
PRIOR_HOURS = 50.94642698235081
RESTORED = "Time limit reached (R5-1 restored)"
DIRECT_FIRST = set(sorted(range(60), key=lambda i: sha256(f"44200000:{i}".encode()).digest())[:30])
ORDERS = list(permutations(ARMS))*8
random.Random(44300000).shuffle(ORDERS)


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def digest(obj):
    raw = json.dumps(obj, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()
    return sha256(raw).hexdigest()


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def seconds(x):
    check(number(x) and x >= 0, "Invalid time")
    return x


def bits(y, alphabet="01"):
    return type(y) is str and len(y) == 110 and set(y) <= set(alphabet)


def index(score):
    if score is not None:
        check(number(score) and score >= 0, "Invalid witness score")
        for j, gamma in enumerate(GRID[:-1]):
            if gamma - 1e-9 > score:
                return j
    return 15


def weights(row):
    for p in row["p"]:
        q = max(.001, min(.999, p))
        yield abs(math.log(q/(1-q)))


def disagreement(row, y):
    check(bits(y), "Malformed candidate")
    return max((w for w, p, b in zip(weights(row), row["p"], y)
                if (p >= .5) != (b == "1")), default=None)


def check_reference(row, stage, i):
    cal = stage == "ref"
    seed = (44000000 if cal else 44100000) + i
    check(row["ok"] is True and row["model_sha256"] == MODEL and row["stage"] == stage
          and type(row["i"]) is int and row["i"] == i and row["seed"] == seed, "Identity")
    wall = seconds(row["ref_wall_sec"])
    check(wall <= 150 + 1e-9 or row["ref_status"] in (RESTORED, "reference_feature_timeout"),
          "Uncensored reference")
    lo, hi, y = row["raw_l_ref"], row["raw_u_ref"], row["y_ref"]
    check(all(v is None or number(v) for v in (lo, hi))
          and (y is None or (bits(y) and hi is not None and hi > 0)), "Reference bounds")
    if lo is not None and hi is not None and hi < lo <= hi + math.ulp(hi):
        lo, hi = hi, lo
    valid = lo is not None and hi is not None and 1e-9 < lo <= hi
    witness = valid and y is not None and hi <= 1.01*lo
    check((row["l_ref"], row["u_ref"]) == (lo, hi) and row["ref_valid"] is valid
          and row["verified_1pct"] is witness, "Reference bracket")
    if not cal:
        check(seconds(row["audit_sec"]) >= wall, "Target grading time")
        return
    check(seconds(row["wall_sec"]) >= seconds(row["shared_sec"]) >= wall + seconds(row["prediction_sec"]),
          "Shared clock")
    p, g = row["p"], row["witness_gamma"]
    check((p is None and not valid) or
          (isinstance(p, list) and len(p) == 110 and all(number(v) and 0 < v < 1 for v in p)),
          "Invalid prediction")
    if witness:
        s = disagreement(row, y)
        expected = 0. if s is None else s+2e-9
        check(number(g) and abs(g-expected) < 1e-11, "Initial padding")
    else:
        check(g is None, "Unverified initial witness")
    check(type(row["idx_wit"]) is int and row["idx_wit"] == index(g), "Initial index")


def direct(row, arm):
    duration, s = seconds(arm["wall_sec"]), arm["solve"]
    check(type(arm["idx"]) is int, "Direct index")
    if not row["ref_valid"]:
        check(s is None and arm["idx"] == 15, "Missing reference handling")
        return
    raw = s["raw"]
    dt = seconds(s["wall_sec"])
    setup = seconds(raw["setup_sec"])
    check(duration >= dt >= setup and s["limit_sec"] == 40 and raw["cutoff"] == 1.01*row["l_ref"],
          "Direct budget or objective")
    status = raw["outcome"]
    if status == "no_time":
        check(39.8-setup <= 1e-4, "Premature timeout")
    else:
        check(setup <= seconds(raw["return_sec"]) <= dt and
              0 < seconds(raw["solver_limit_sec"]) <= 39.8-setup+1e-12, "Direct solve clock")
    late = dt > 40
    ok = status == "found" and not late
    check(status in {"found", "no_incumbent", "solver_error", "invalid_solution",
                     "invalid_witness", "unexpected_status", "no_time"}
          and s["status"] == ("overdue" if late else status) and s["overdue"] is late
          and s["accepted"] is ok, "Direct outcome")
    # Include raw but rejected cost-only candidates for a separate sensitivity.
    cost_only = status == "invalid_witness" and s["anomalies"] == ["cost_cutoff"]
    if status == "found" or cost_only:
        score = disagreement(row, raw["y"]) or 0.
        check(raw["model_status"] in ("kOptimal", "kTimeLimit") and raw["primal_status"] == 2
              and raw["run_status"] != "kError" and (cost_only or not s["anomalies"])
              and 0 <= raw["max_violation"] <= 1e-6 and raw["min_flow"] >= -1e-6
              and number(raw["cost"]) and raw["cost"] > 0 and (raw["cost"] > raw["cutoff"]) is cost_only
              and abs(score-raw["score"]) < 1e-11
              and raw["t"] >= raw["score"]-1e-6 and raw["idx"] == index(raw["score"]),
              "Direct candidate")
    for key in ("score", "cost", "y", "idx"):
        fallback = 15 if key == "idx" else None
        check(s[key] == (raw[key] if ok else fallback), "Direct result or fallback")
    check(arm["idx"] == min(s["idx"], row["idx_wit"]), "Direct witness lost")


def replay(rows, arm, partial=False):
    """Track algorithmic endpoints. Unresolved queries cannot certify exclusion."""
    probes = arm["trace" if partial else "probes"]
    lower = [0 if r["ref_valid"] else 15 for r in rows]
    upper = [r["idx_wit"] for r in rows]
    depth = [0]*len(rows)
    k = 57 if partial else 0
    for p in probes:
        threshold = sorted(upper)[k]
        check(sorted(lower)[k] < threshold, "Query after stopping")
        eligible = (j for j in range(len(rows)) if lower[j] < threshold <= upper[j])
        j = min(eligible, key=lambda t: (depth[t], -upper[t], t))
        mid = (lower[j]+upper[j]-1)//2
        row = rows[j]
        n = sum(w >= GRID[mid]-1e-9 for w in weights(row))
        check(depth[j] < 4 and p["i"] == row["i"] and p["grid_idx"] == mid
              and p["n_fix"] == n, "Probe selection or mask")
        dt = seconds(p["wall_sec"])
        raw = p["raw_status"]
        check(seconds(p["solver_wall_sec"]) <= dt and seconds(p["cap_sec"]) <= 9.95
              and p["overdue"] is (dt > 10) and raw in ("found", "proven_excluded", "unresolved")
              and p["feasible"] is (raw == "found")
              and p["probe_status"] == ("unresolved" if dt > 10 else raw), "Probe clock or status")
        if raw == "found":
            check(number(p["u_best"]) and 0 < p["u_best"] <= 1.01*row["l_ref"], "Probe cutoff")
        if p["probe_status"] == "found":
            upper[j] = mid
        else:
            lower[j] = mid+1
        depth[j] += 1
    check(type(arm["idx"]) is int and sorted(lower)[k] == sorted(upper)[k] == arm["idx"]
          and seconds(arm["wall_sec"])+1e-8 >= math.fsum(p["wall_sec"] for p in probes),
          "Unresolved rank or charge")
    if partial:
        check(arm["i"] == 0 and arm["reference_sha256"] == digest(rows) and
              (arm["lo"], arm["hi"], arm["depth"]) == (lower, upper, depth), "Partial search state")


def probe_counts(probes):
    return dict(probes=len(probes), records=len({p["i"] for p in probes}),
                status=dict(Counter(p["probe_status"] for p in probes)),
                raw_status=dict(Counter(p["raw_status"] for p in probes)),
                overdue=sum(p["overdue"] for p in probes),
                discarded_found=sum(p["overdue"] and p["feasible"] for p in probes))


def sensitivity(pairs):
    """Keep the registered strict rule. Only recompute indices, never timings or losses."""
    original = [p["direct"]["idx"] for p in pairs]
    full = [p["full"]["idx"] for p in pairs]
    groups = {"all": list(range(60)), "no_anomaly": [], "accepted": [],
              "cost_only": [], "solver_time_limit": [], "solver_optimal": []}
    excess = []
    for i, pair in enumerate(pairs):
        s = pair["direct"]["solve"]
        if s is None:
            continue
        raw = s["raw"]
        if not s["anomalies"]:
            groups["no_anomaly"].append(i)
        if s["accepted"]:
            groups["accepted"].append(i)
        if raw.get("model_status") == "kTimeLimit":
            groups["solver_time_limit"].append(i)
        if raw.get("model_status") == "kOptimal":
            groups["solver_optimal"].append(i)
        if s["status"] == "invalid_witness" and s["anomalies"] == ["cost_cutoff"]:
            groups["cost_only"].append(i)
            diff = raw["cost"] - raw["cutoff"]
            excess.append((diff, diff/math.ulp(raw["cutoff"]), i, raw["idx"]))

    def comparisons(values):
        return {name: dict(lower=sum(values[i] < full[i] for i in group),
                           equal=sum(values[i] == full[i] for i in group),
                           higher=sum(values[i] > full[i] for i in group))
                for name, group in groups.items()}

    def span(values):
        return [min(values), max(values)] if values else None

    changes = []
    relaxed = original.copy()
    rank = sorted(original)[57]
    for eps in sorted({d for d, _, _, _ in excess if d <= 1e-9}):
        for d, _, i, idx in excess:
            if d == eps:
                relaxed[i] = min(relaxed[i], idx)
        new = sorted(relaxed)[57]
        if new != rank:
            changes.append(dict(absolute_tolerance=eps, idx=new, gamma=GRID[new]))
            rank = new
    return dict(strict_vs_full=comparisons(original), relaxed_vs_full=comparisons(relaxed),
                cost_excess=span([d for d, _, _, _ in excess]),
                excess_in_cutoff_ulps=span([u for _, u, _, _ in excess]),
                absolute_tolerance=1e-9, included=sum(d <= 1e-9 for d, _, _, _ in excess),
                improved=sum(a < b for a, b in zip(relaxed, original)), transitions=changes,
                relaxed_idx=rank, relaxed_gamma=GRID[rank])


def calibration(packet):
    rows, pairs, partial, seal = (packet[k] for k in ("ref", "paired", "partial", "cutoff"))
    check(len(rows) == len(pairs) == 60 and len(partial) == 1, "Calibration roster")
    part = partial[0]
    for key, obj in (("reference", rows), ("paired", pairs), ("partial", part)):
        check(seal[key+"_sha256"] == digest(obj), "Broken calibration seal")
    for i, (row, pair) in enumerate(zip(rows, pairs)):
        check_reference(row, "ref", i)
        order = ["direct", "full"] if i in DIRECT_FIRST else ["full", "direct"]
        check(pair["i"] == i and pair["seed"] == row["seed"] and pair["order_seed"] == 44200000
              and pair["order"] == order and pair["reference_sha256"] == digest(row), "Pair assignment")
        direct(row, pair["direct"])
        replay([row], pair["full"])
    replay(rows, part, True)
    indices = {k: sorted(pair[k]["idx"] for pair in pairs)[57] for k in ARMS[:2]}
    indices["partial"] = part["idx"]
    costs = {k: math.fsum(pair[k]["wall_sec"] for pair in pairs) for k in ARMS[:2]}
    costs["partial"] = part["wall_sec"]
    full = probe_counts([p for pair in pairs for p in pair["full"]["probes"]])
    adaptive = probe_counts(part["trace"])
    check(seal["indices"] == indices and seal["n_cal"] == 60 and seal["k"] == 58 and
          seal["n_full_probes"] == full["probes"] and seal["n_partial_probes"] == adaptive["probes"]
          and set(seal["policy_wall_sec"]) == set(ARMS) and
          all(abs(costs[k]-seal["policy_wall_sec"][k]) < 1e-9 for k in ARMS), "Rank or costs")
    solves = [p["direct"]["solve"] for p in pairs if p["direct"]["solve"] is not None]
    summary = dict(calls=len(solves), accepted=sum(s["accepted"] for s in solves),
                   overdue=sum(s["overdue"] for s in solves), status=dict(Counter(s["status"] for s in solves)),
                   raw_status=dict(Counter(s["raw"]["outcome"] for s in solves)),
                   solver_status=dict(Counter(s["raw"].get("model_status", "none") for s in solves)),
                   anomalies=dict(Counter(a for s in solves for a in s["anomalies"])))
    summary["accepted_at_solver_time_limit"] = sum(
        s["accepted"] and s["raw"]["model_status"] == "kTimeLimit" for s in solves)
    for key, info in (("direct", summary), ("full", full)):
        info["improved"] = sum(p[key]["idx"] < r["idx_wit"] for r, p in zip(rows, pairs))
    return dict(indices=indices, policy_s=costs, shared_s=math.fsum(r["shared_sec"] for r in rows),
                valid=sum(r["ref_valid"] for r in rows), witnesses=sum(r["verified_1pct"] for r in rows),
                initial_idx=sorted(r["idx_wit"] for r in rows)[57],
                direct=summary, full=full, partial=adaptive, posthoc=sensitivity(pairs))


def proof(row, a, idx):
    mask, n, receipt = a["mask"], a["n_fixed_binaries"], a["primary_receipt"]
    wall, elapsed, overhead = (seconds(a[k]) for k in ("wall_sec", "elapsed_sec", "overhead_sec"))
    check(type(a["idx"]) is int and a["idx"] == idx and a["gamma"] == GRID[idx]
          and overhead <= wall <= elapsed, "Service arm or clock")
    if mask is None:
        check(idx < 15 and n is receipt is None and a["status"] == "feature_timeout", "Missing mask")
    else:
        check(bits(mask, ".01") and type(n) is int and n == 110-mask.count(".")
              and (idx != 15 or n == 0) and (wall <= 30+1e-9 or a["status"] == RESTORED), "Mask or censoring")
    y = row["y_ref"]
    kept = None if y is None or mask is None else all(m == "." or m == b for m, b in zip(mask, y))
    check(a["witness_retained"] is kept, "Reference retention")
    grade, score = "UNCERTIFIED", 30.
    if receipt is not None:
        t, u, l = (receipt[k] for k in ("decision_time_sec", "incumbent_u", "bound_l"))
        check(overhead <= seconds(t) <= min(wall, 30) and number(l) and number(u) and 0 < l <= u
              and receipt["pred_gap"] is None, "Proof timing or bounds")
        scope = receipt["bound_scope"], receipt["cert_type"]
        if n:
            ok = scope == ("restricted_domain", "restricted_conformal") and u-l <= u/102.
        else:
            ok = scope == ("full_domain", "deterministic_global") and u-l <= .02*l
        check(ok, "Wrong proof or insufficient gap")
        grade = "AMBIGUOUS"
        if row["ref_valid"]:
            if u <= 1.02*row["l_ref"]:
                grade, score = "GOOD", t
            elif u > 1.02*row["u_ref"]:
                grade = "BAD"
    check((grade, score) == (a["primary_quality_label"], a["score_s"]), "Wrong grade or score")


def service(rows, cal):
    check(len(rows) == 48, "Target roster")
    for i, row in enumerate(rows):
        check_reference(row, "target", i)
        check(row["indices"] == cal["indices"] and tuple(row["order"]) == ORDERS[i]
              and set(row["arms"]) == set(ARMS), "Target assignments")
        for key in ARMS:
            proof(row, row["arms"][key], cal["indices"][key])
        check(seconds(row["wall_sec"]) >= row["audit_sec"]+math.fsum(
            a["elapsed_sec"] for a in row["arms"].values()), "Missing block charge")
    result = {}
    for key in ARMS:
        runs = [r["arms"][key] for r in rows]
        counts = Counter(a["primary_quality_label"] for a in runs)
        kinds = Counter(a["primary_receipt"]["cert_type"] for a in runs if a["primary_receipt"])
        fixed = [a["n_fixed_binaries"] for a in runs if a["mask"] is not None]
        idx = cal["indices"][key]
        charge = cal["policy_s"][key]
        score = mean(a["score_s"] for a in runs)
        result[key] = dict(idx=idx, gamma=GRID[idx], score_s=score, policy_s=charge,
                           loss_s=score+(cal["shared_s"]+charge)/48,
                           wall_s=mean(a["wall_sec"] for a in runs),
                           elapsed_s=mean(a["elapsed_sec"] for a in runs),
                           mean_fixed=mean(fixed) if fixed else None, masks=len(fixed),
                           retained=sum(a["witness_retained"] is True for a in runs),
                           checked=sum(a["witness_retained"] is not None for a in runs),
                           quality={k: counts[k] for k in LABELS}, issued=dict(kinds),
                           status=dict(Counter(a["status"] for a in runs)))
    return result


def paired(differences):
    return dict(mean_s=mean(differences), wins=sum(d > 0 for d in differences),
                ties=differences.count(0), losses=sum(d < 0 for d in differences),
                paired_s=differences)


def agreement(pairs):
    labels = [(a["primary_quality_label"], b["primary_quality_label"]) for a, b in pairs]
    both = {k: labels.count((k, k)) for k in LABELS}
    return dict(common_masks=sum(a["mask"] is not None and a["mask"] == b["mask"] for a, b in pairs),
                same_grade=sum(both.values()), same_by_grade=both,
                both_bad_or_ambiguous=sum(x in ("BAD", "AMBIGUOUS") and y in ("BAD", "AMBIGUOUS")
                                          for x, y in labels))


def contrast(rows, arms, other):
    pairs = [(r["arms"]["direct"], r["arms"][other]) for r in rows]
    scores = [a["score_s"]-b["score_s"] for a, b in pairs]
    extra = (arms["direct"]["policy_s"]-arms[other]["policy_s"])/48
    loss = paired([d+extra for d in scores])
    check(abs(arms["direct"]["loss_s"]-arms[other]["loss_s"]-loss["mean_s"]) < 1e-10,
          "Inconsistent mean loss")
    # Hold both acquisition charges and the comparator service fixed.
    floor = extra-arms[other]["score_s"]
    check(abs(loss["mean_s"]-floor-arms["direct"]["score_s"]) < 1e-10, "Zero-service bound")
    return dict(score=paired(scores), loss=loss, additional_charge_s=extra,
                zero_direct_service_floor_s=floor, **agreement(pairs))


def accounting(packet):
    used = dict.fromkeys(LIMITS, 0.)
    roster = {stage: [] for stage in LIMITS}
    reserved = 0
    for shard in packet["shards"]:
        stage = shard["stage"]
        check(stage in LIMITS, "Unexpected stage")
        size, limit = LIMITS[stage]
        i, j, w = (shard[k] for k in ("start", "end", "workers"))
        check(all(type(v) is int for v in (i, j, w)) and 0 <= i < j <= size
              and w > 0 and (j-i) % w == 0 and shard["success"] is True and
              shard["codes"] == [0]*(j-i), "Unexpected shard")
        roster[stage].extend(range(i, j))
        cap = (j-i)//w * limit
        wall = seconds(shard["wall"])
        check(0 < wall <= cap == shard["cap"] and abs(w*wall/3600-shard["hours"]) < 1e-12,
              "Shard clock or billing")
        items = packet[stage][i:j]
        clocks = [(r["direct"]["wall_sec"]+r["full"]["wall_sec"] if stage == "paired"
                   else r["wall_sec"]) for r in items]
        check(max(clocks) <= wall and math.fsum(clocks) <= w*wall, "Worker time undercharge")
        reserved += w*cap
        used[stage] += w*wall/3600
    check(all(sorted(roster[k]) == list(range(LIMITS[k][0])) for k in LIMITS), "Shard coverage")
    hours = math.fsum(used.values())
    check(reserved == 31270 <= 31320 and hours <= reserved/3600 and PRIOR_HOURS+hours <= 60,
          "Worker budget exceeded")
    return dict(shards=len(packet["shards"]), reserved_s=reserved, hours=hours,
                hours_by_stage=used, cumulative_hours=PRIOR_HOURS+hours)


def evaluate(packet):
    """Recompute all quantities independently of solver and model software."""
    json.dumps(packet, allow_nan=False)
    cal = calibration(packet)
    rows = packet["target"]
    arms = service(rows, cal)
    both = [(row["arms"]["full"], row["arms"]["partial"]) for row in rows]
    return dict(calibration=cal, arms=arms, accounting=accounting(packet),
                full_vs_partial=agreement(both),
                direct_minus={k: contrast(rows, arms, k) for k in ("full", "partial")})


def verify_file(path=DATA):
    raw = Path(path).read_bytes()
    check(sha256(raw).hexdigest() == PACKET_SHA, "Unexpected prospective packet")
    return evaluate(json.loads(raw))


if __name__ == "__main__":
    print(json.dumps(verify_file(), sort_keys=True, indent=2, allow_nan=False))
