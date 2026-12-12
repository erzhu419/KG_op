"""Independent replay of eight paired blocks from compact, anonymized JSON.

This checks the recorded rows, residual summaries, initial witnesses, probe
choices and outcomes, cutoff bindings, service receipts, scores and charges.
It cannot re-solve, check the original flows or dual bounds, infer an earlier
unlogged receipt, recover target predictions, or attest to execution chronology.
Procedural misses include timeouts. They do not prove mathematical exclusion.
"""
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import permutations
import json
import math
from pathlib import Path
import random
from statistics import mean, median, stdev


DATA = Path(__file__).resolve().parent / "data" / "blocks.json.gz"
PACKET_SHA = "14c5f162b321e898023fae13173c156fdad87e19417f425fb7c72930870fc903"
MODEL = "081e6ffea8e71cf4f92e1b13478e619bf26280d6d82a327cb8a24f152a2df574"
GRID = (.4, .7, 1., 1.3, 1.6, 1.9, 2.2, 2.5, 2.9, 3.3, 3.8, 4.4, 5., 5.8, 6.8, None)
ARMS = ("whole", "partial", "grid")
CONTROLS = ("whole", "grid")
LIMITS = {"ref": (480, 170), "cal": (8, 4940), "target": (384, 265)}
PRIOR_HOURS = 55.49325053838339
RESTORED = "Time limit reached (R5-1 restored)"
EXHAUSTED = "budget_exhausted_before_solve"
FIRST = sorted(range(8), key=lambda b: sha256(f"45200000:{b}".encode()).digest())[:4]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(obj):
    body = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(body.encode()).hexdigest()


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def seconds(x):
    check(number(x) and x >= 0, "Invalid duration")
    return x


def bits(x, alphabet="01"):
    return type(x) is str and len(x) == 110 and set(x) <= set(alphabet)


def fits(mask, y):
    return all(a == "." or a == b for a, b in zip(mask, y))


def predicted(p):
    for x in p:
        q = max(.001, min(.999, x))
        yield abs(math.log(q/(1-q))), "1" if q >= .5 else "0"


def primal(a, late, mask=None, cutoff=math.inf, timeout=False):
    """Recheck the compact fields only. The audit cost uses clipped flows."""
    why = a["reason"]
    check(a["valid"] is (why == "ok"), "Primal flag")
    check(all(a[k] is None or number(a[k]) for k in ("solver_u", "cost", "max_violation")),
          "Non-numeric audit value")
    if timeout:
        check(why == "reference_feature_timeout" and
              all(a[k] is None for k in ("cost", "solver_u", "max_violation", "y")),
              "Feature timeout audit")
        return False
    check((why == "overdue") is late, "Wrong evidence deadline")
    raw, fixed, resid = (a[k] for k in ("raw_violation", "repaired_violation", "max_violation"))
    gap, low, y, cost = (a[k] for k in ("integrality_error", "min_flow", "y", "cost"))
    check(gap is None or (number(gap) and gap >= 0), "Integrality error")
    if y is None:
        check(low is None and cost is raw is fixed is resid is None, "Missing vector")
        if gap is not None:
            check(late or why == "nonbinary", "Unexpected integrality test")
        else:
            check(late or why in ("no_incumbent", "invalid_solution", "invalid_vector"),
                  "Unverified solution")
        return False
    check(bits(y) and number(low) and number(gap) and gap <= 1e-6, "Primal columns")
    if cost is None:
        check(raw is fixed is resid is None and (late or why == "nonfinite_primal"),
              "Missing residuals")
        return False
    check(number(raw) and number(fixed) and raw >= max(0., -low) and fixed >= 0 and
          max(raw, fixed) == resid, "Raw or repaired feasibility residual")
    if late:
        return False
    reason = "ok"
    if resid > 1e-6:
        reason = "infeasible_primal"
    elif mask is not None and not fits(mask, y):
        reason = "mask"
    elif not 0 < cost <= cutoff:
        reason = "cost_cutoff"
    check(why == reason, "Wrong primal acceptance or rejection")
    return why == "ok"


def reference(row, b, i, stage):
    seed = (45000000 if stage == "ref" else 45100000) + 1000*b + i
    check(row["stage"] == stage and row["ok"] is True and row["model_sha256"] == MODEL
          and all(type(row[k]) is int and row[k] == v
                  for k, v in (("block", b), ("i", i), ("seed", seed))), "Row identity")
    wall = seconds(row["ref_wall_sec"])
    status, a = row["ref_status"], row["primal"]
    timeout = status == "reference_feature_timeout"
    check(type(status) is str and status, "Missing reference status")
    accepted = primal(a, wall > 150, timeout=timeout)
    lo, hi = row["raw_l_ref"], row["raw_u_ref"]
    check(all(row[k] is None or number(row[k]) for k in
              ("raw_l_ref", "raw_u_ref", "l_ref", "u_ref")), "Non-numeric reference")
    check(hi == (a["cost"] if accepted else None) and
          row["y_ref"] == (a["y"] if accepted else None), "Ineligible reference used")
    if timeout or status == EXHAUSTED:
        check(lo is hi is None, "Bounds without a reference solve")
    if hi is not None and lo is not None and hi < lo <= hi + math.ulp(hi):
        lo, hi = hi, lo
    valid = lo is not None and hi is not None and 1e-9 < lo <= hi
    witness = valid and hi <= 1.01*lo
    check((lo, hi) == (row["l_ref"], row["u_ref"]) and
          row["ref_valid"] is valid and row["verified_1pct"] is witness, "Reference bracket")
    if stage == "target":
        check(seconds(row["audit_sec"]) >= wall, "Missing audit time")
        return
    check(seconds(row["wall_sec"]) >= seconds(row["shared_sec"]) >=
          wall + seconds(row["prediction_sec"]), "Shared costs")
    p, gamma = row["p"], row["witness_gamma"]
    check((timeout and p is None) or (not timeout and type(p) is list and len(p) == 110
          and all(number(x) and 0 < x < 1 for x in p)), "Invalid reference prediction")
    idx = 15
    if witness:
        d = max((w for (w, bit), y in zip(predicted(p), row["y_ref"]) if bit != y), default=None)
        expected = 0. if d is None else d+2e-9
        check(number(gamma) and gamma >= 0 and abs(gamma-expected) < 1e-11, "Witness padding")
        idx = next((j for j, g in enumerate(GRID[:-1]) if g-1e-9 > gamma), 15)
    else:
        check(gamma is None, "Unverified initial score")
    check(type(row["idx_wit"]) is int and row["idx_wit"] == idx, "Initial cutoff")


def probe(row, p, mid):
    mask = "".join(bit if w >= GRID[mid]-1e-9 else "." for w, bit in predicted(row["p"]))
    check(type(p["n_fix"]) is int and p["n_fix"] == 110-mask.count("."), "Probe mask")
    elapsed = seconds(p["wall_sec"])
    late = elapsed > 10.
    check(seconds(p["cap_sec"]) <= 9.95 and seconds(p["solver_wall_sec"]) <= elapsed
          and seconds(p["step_sec"])+1e-8 >= elapsed and p["overdue"] is late, "Probe clock")
    solver = p["solver_probe_status"]
    check(solver in ("found", "unresolved", "proven_excluded") and
          (p["l_best"] is None or (not late and number(p["l_best"]))), "Solver response")
    # A final vector may pass during the return margin, independently of solver status.
    hit = primal(p["audit"], late, mask, 1.01*row["l_ref"])
    outcome = "found" if hit else "unresolved"
    if not hit and not late and solver == "proven_excluded":
        outcome = solver
    check(p["probe_status"] == p["raw_status"] == outcome and p["feasible"] is hit
          and (p["u_best"] == p["audit"]["cost"] and number(p["u_best"])
               if hit else p["u_best"] is None), "Probe result")
    return hit


def replay(rows, key, arm):
    lo = [0 if r["ref_valid"] else 15 for r in rows]
    hi = [r["idx_wit"] for r in rows]
    depths, trace = [0]*60, arm["trace"]
    check(type(trace) is list and len(trace) <= 240, "Probe count")
    initial_order = sorted(range(60), key=lambda j: (-hi[j], j))
    current = None
    for p in trace:
        check(key != "grid", "Grid purchased a probe")
        if current is None:
            q = sorted(hi)[57]
            check(sorted(lo)[57] < q, "Extra probe after rank resolved")
            if key == "whole":
                current = next(j for j in initial_order if lo[j] < hi[j])
            else:
                choices = (j for j in range(60) if lo[j] < q <= hi[j])
                current = min(choices, key=lambda j: (depths[j], -hi[j], j))
        j = current
        mid = (lo[j]+hi[j]-1)//2
        check(depths[j] < 4 and p["arm"] == key and type(p["i"]) is int and p["i"] == j
              and type(p["grid_idx"]) is int and p["grid_idx"] == mid, "Policy query")
        if probe(rows[j], p, mid):
            hi[j] = mid
        else:
            lo[j] = mid+1
        depths[j] += 1
        if key == "partial" or lo[j] == hi[j]:
            current = None
    idx = sorted(hi)[57]
    check(current is None and (key == "grid" or sorted(lo)[57] == idx), "Premature stop")
    setup = seconds(arm["setup_sec"])
    check(key != "grid" or setup == 0, "Unexpected Grid fee")
    fee = math.fsum([setup] + [p["step_sec"] for p in trace])
    expected = dict(trace=trace, depth=depths, lo=lo, hi=hi, idx=idx, setup_sec=setup, wall_sec=fee)
    check(digest(expected) == digest(arm), "End state or acquisition fee")
    return idx, fee, len(trace)


def calibration(b, rows, record):
    """Replay arms separately, then match their turns to the alternating schedule."""
    ref_pin = digest(rows)
    idx, fees, counts = {}, {}, {}
    for key in ARMS:
        idx[key], fees[key], counts[key] = replay(rows, key, record["arms"][key])
    check(math.fsum(fees.values()) <= 4940, "Paired acquisition cap")
    start = ARMS[:2] if b in FIRST else ARMS[1::-1]
    order = []
    for k in range(max(counts.values())):
        for key in start if k % 2 == 0 else start[::-1]:
            if k < counts[key]:
                turn = record["arms"][key]["trace"][k]["turn"]
                check(type(turn) is int and turn == len(order), "Interleaving")
                order.append(key)
    expected = dict(block=b, reference_sha256=ref_pin, indices=idx, arms=record["arms"],
                    order_seed=45200000, first=start[0], order=order)
    check(set(record["arms"]) == set(ARMS) and digest(expected) == digest(record),
          "Calibration identity, order or cutoffs")
    return dict(block=b, reference_sha256=ref_pin, calibration_sha256=digest(record),
                indices=idx, k=58, n_cal=60, policy_wall_sec=fees, probe_counts=counts)


def service(row, arm, idx):
    mask, n, claim = arm["mask"], arm["n_fixed_binaries"], arm["primary_receipt"]
    wall, elapsed, overhead = (seconds(arm[k]) for k in ("wall_sec", "elapsed_sec", "overhead_sec"))
    status = arm["status"]
    check(type(status) is str and status and type(arm["idx"]) is int and arm["idx"] == idx
          and arm["gamma"] == GRID[idx] and arm.get("reused_from") is None
          and max(wall, overhead) <= elapsed, "Service clock or assignment")
    # A worker can be descheduled between mask export and solver entry.
    # Only the trace clock is then capped. The measured elapsed time is still due.
    if status == EXHAUSTED:
        check(claim is None and wall <= 30 and (overhead <= wall or wall == 30)
              and arm["l_final"] is arm["u_final"] is None, "Pre-solve exhaustion")
    else:
        check(overhead <= wall, "Overhead exceeds trace")
    # The absolute-clock deadline includes rounding at the actual clock
    # origin. It applies to the solver trace only, never to the first receipt.
    normal = arm["normal_wall_limit_sec"]
    if mask is None:
        check(idx < 15 and n is claim is normal is None and status == "feature_timeout"
              and wall == elapsed == overhead and arm["l_final"] is arm["u_final"] is None,
              "Missing mask")
    else:
        check(bits(mask, ".01") and type(n) is int and n == 110-mask.count(".")
              and (idx < 15 or n == 0) and status != "feature_timeout"
              and abs(seconds(normal)-30.) <= 1e-6
              and (wall <= normal or status in (RESTORED, EXHAUSTED)), "Mask or late trace")
    y = row["y_ref"]
    kept = None if mask is None or y is None else fits(mask, y)
    check(arm["witness_retained"] is kept, "Target witness retention")
    label, score = "UNCERTIFIED", 30.
    if claim is not None:
        t, u, l = (claim[k] for k in ("decision_time_sec", "incumbent_u", "bound_l"))
        check(overhead <= seconds(t) <= min(wall, 30.) and number(l) and number(u)
              and 0 < l <= u and claim["pred_gap"] is None, "First receipt clock or bounds")
        scope = (claim["bound_scope"], claim["cert_type"])
        if n:
            check(scope == ("restricted_domain", "restricted_conformal") and
                  u-l <= u/102., "Restricted proof")
        else:
            check(scope == ("full_domain", "deterministic_global") and
                  u-l <= .02*l, "Global proof")
        label = "AMBIGUOUS"
        if row["ref_valid"] and u <= 1.02*row["l_ref"]:
            label, score = "GOOD", t
        elif row["ref_valid"] and u > 1.02*row["u_ref"]:
            label = "BAD"
    check(arm["primary_quality_label"] == label and seconds(arm["score_s"]) == score,
          "First receipt score")
    return elapsed


def targets(b, records, cut):
    orders = list(permutations(ARMS))*8
    random.Random(45300000+b).shuffle(orders)
    pin, idx = digest(cut), cut["indices"]
    for i, row in enumerate(records):
        reference(row, b, i, "target")
        arms = row["arms"]
        check(row["cutoff_sha256"] == pin and digest(row["indices"]) == digest(idx)
              and row["order"] == list(orders[i]) and set(arms) == set(ARMS), "Target assignment")
        spent = math.fsum(service(row, arms[k], idx[k]) for k in ARMS)
        check(seconds(row["wall_sec"]) >= row["audit_sec"] + spent, "Target undercharge")
        for x, z in permutations(ARMS, 2):
            left, right = arms[x]["mask"], arms[z]["mask"]
            if idx[x] <= idx[z] and left is not None and right is not None:
                check(fits(right, left), "Inconsistent target masks")


def accounting(packet):
    rosters = {k: [] for k in LIMITS}
    charges = {k: [] for k in LIMITS}
    reserved = 0
    for shard in packet["shards"]:
        stage = shard["stage"]
        check(stage in LIMITS, "Unknown stage")
        size, limit = LIMITS[stage]
        i, j, w = (shard[k] for k in ("start", "end", "workers"))
        check(all(type(v) is int for v in (i, j, w)) and 0 <= i < j <= size and
              w > 0 and (j-i) % w == 0, "Worker allocation")
        codes = shard["codes"]
        check(shard["success"] is True and type(codes) is list and len(codes) == j-i
              and all(type(v) is int and v == 0 for v in codes), "Failed or incomplete shard")
        cap = (j-i)//w * limit
        wall = seconds(shard["wall"])
        check(0 < wall <= cap == shard["cap"], "Shard reservation")
        key = {"ref": "refs", "cal": "cal", "target": "targets"}[stage]
        work = packet[key][i:j]
        clocks = [(math.fsum(r["arms"][k]["wall_sec"] for k in ARMS)
                   if stage == "cal" else r["wall_sec"]) for r in work]
        check(max(clocks) <= wall and math.fsum(clocks) <= w*wall, "Underbilled worker time")
        rosters[stage].extend(range(i, j))
        reserved += w*cap
        charges[stage].append(w*wall/3600)
    check(all(sorted(rosters[k]) == list(range(n)) for k, (n, _) in LIMITS.items()),
          "Duplicate or missing shard")
    by_stage = {k: math.fsum(v) for k, v in charges.items()}
    hours = math.fsum(by_stage.values())
    check(reserved == 222880 and hours <= reserved/3600 and
          PRIOR_HOURS+reserved/3600 <= 117.41, "Worker budget")
    return dict(shards=len(packet["shards"]), reserved_s=reserved, hours_by_stage=by_stage,
                hours=hours, cumulative_hours=PRIOR_HOURS+hours)


def contrast(deltas):
    check(len(deltas) == 8, "Incomplete contrast")
    values = list(map(Fraction, deltas))
    avg = sum(values)/8
    wins, ties = sum(x > 0 for x in values), values.count(0)
    radius = 2.3646242515927844*stdev(values)/math.sqrt(8)
    return dict(values_s=list(map(float, values)), mean_s=float(avg),
                median_s=float(median(values)), nominal_t95_s=[float(avg)-radius, float(avg)+radius],
                wins=wins, ties=ties, losses=8-wins-ties,
                upper_tail=sum(math.comb(8, k) for k in range(wins, 9))/256,
                passes=wins >= 7 and avg > 0)


def block_result(b, refs, cal, records, deltas):
    shared = math.fsum(row["shared_sec"] for row in refs)
    out = dict(block=b, shared_s=shared, shared_per_target_s=shared/48,
               exceeds_outside_ceiling=shared/48 > 30,
               ref_valid=sum(row["ref_valid"] for row in refs),
               ref_1pct=sum(row["verified_1pct"] for row in refs),
               target_1pct=sum(row["verified_1pct"] for row in records),
               reference_checks=dict(Counter(row["primal"]["reason"] for row in refs)),
               audit_checks=dict(Counter(row["primal"]["reason"] for row in records)),
               arms={}, contrasts={})
    totals = {}
    for k in ARMS:
        arm = cal["arms"][k]
        trace, fee = arm["trace"], arm["wall_sec"]
        runs = [r["arms"][k] for r in records]
        scores = [a["score_s"] for a in runs]
        totals[k] = Fraction(fee) + sum(map(Fraction, scores))
        out["arms"][k] = dict(
            idx=arm["idx"], calls=len(trace), touched=sum(x > 0 for x in arm["depth"]),
            acq_s=fee, probe_s=math.fsum(p["wall_sec"] for p in trace),
            probe_status=dict(Counter(p["probe_status"] for p in trace)),
            primal_checks=dict(Counter(p["audit"]["reason"] for p in trace)),
            service_s=mean(scores), loss_s=mean(scores)+(shared+fee)/48,
            mean_wall_s=mean(a["wall_sec"] for a in runs),
            observed_fixed_total=sum(a["n_fixed_binaries"] or 0 for a in runs),
            masks=sum(a["mask"] is not None for a in runs),
            retained=sum(a["witness_retained"] is True for a in runs),
            checked=sum(a["witness_retained"] is not None for a in runs),
            quality=dict(Counter(a["primary_quality_label"] for a in runs)))
    # The shared charge cancels. Take signs on sums of exact binary values
    # before rounding or division into per-target seconds.
    for k in CONTROLS:
        other, partial = out["arms"][k], out["arms"]["partial"]
        difference = (totals[k]-totals["partial"])/48
        deltas[k].append(difference)
        masks = [(r["arms"][k]["mask"], r["arms"]["partial"]["mask"]) for r in records]
        out["contrasts"][k] = dict(
            acquisition_s=(other["acq_s"]-partial["acq_s"])/48,
            service_s=other["service_s"]-partial["service_s"],
            saving_s=float(difference), common_masks=sum(x is not None and x == y for x, y in masks))
    return out


def _verify(data):
    check(set(data) == {"refs", "cal", "targets", "seals", "shards"} and
          type(data["shards"]) is list and all(type(data[k]) is list and len(data[k]) == n
          for k, n in (("refs", 480), ("cal", 8), ("targets", 384))), "Expected complete packet")
    refs, cal, tests = data["refs"], data["cal"], data["targets"]
    for j, row in enumerate(refs):
        reference(row, j//60, j % 60, "ref")
    cuts = [calibration(b, refs[60*b:60*b+60], c) for b, c in enumerate(cal)]
    check(digest(data["seals"]) == digest(dict(stage="cal", blocks=cuts)), "Calibration seals")
    deltas = {k: [] for k in CONTROLS}
    results = []
    for b, cut in enumerate(cuts):
        rows = tests[48*b:48*b+48]
        targets(b, rows, cut)
        results.append(block_result(b, refs[60*b:60*b+60], cal[b], rows, deltas))
    summaries = {k: contrast(series) for k, series in deltas.items()}
    return dict(blocks=results, contrasts=summaries, accounting=accounting(data),
                joint_repeatable_saving=all(s["passes"] for s in summaries.values()))


def verify(data):
    """Validate a decoded packet. Authentication is separate in verify_file."""
    try:
        json.dumps(data, allow_nan=False)
        return _verify(data)
    except (KeyError, IndexError, TypeError, AttributeError, OverflowError, StopIteration) as exc:
        raise ValueError("Malformed block packet") from exc


def unique_keys(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), "Duplicate JSON key")
    return obj


def no_hit_counts(refs, cal):
    """Separate post hoc path accounting on observed probes, holding the primary test fixed."""
    rows = []
    for b, record in enumerate(cal):
        initial = refs[60*b:60*b+60]
        v = sum(not x["ref_valid"] for x in initial)
        m = sum(x["ref_valid"] and x["idx_wit"] == 15 for x in initial)
        r = 3-v
        w, p = (record["arms"][key] for key in ("whole", "partial"))
        if not (1 <= r <= m) or any(item["probe_status"] == "found"
                                    for stream in (w, p) for item in stream["trace"]):
            continue
        check(w["idx"] == p["idx"] == 15 and len(w["trace"]) == 4*r
              and len(p["trace"]) == 3*m+r, "No-hit path count")
        rows.append(dict(block=b, v=v, m=m, r=r, whole_calls=4*r, partial_calls=3*m+r))
    return rows


def bad_claims(data):
    """Show loss magnitude and bound separation without changing the 30-second score."""
    result = []
    for row in data["targets"]:
        a = row["arms"]
        if not any(x["primary_quality_label"] == "BAD" for x in a.values()):
            continue
        item = dict(block=row["block"], i=row["i"], lower=row["l_ref"], upper=row["u_ref"],
                    verified_1pct=row["verified_1pct"], arms={})
        grid = a["grid"]
        g = grid["primary_receipt"]
        for k in ARMS:
            x, mask = a[k], a[k]["mask"]
            p = x["primary_receipt"]
            conflicts = [j for j, (m, y) in enumerate(zip(mask, row["y_ref"]))
                         if m not in (".", y)] if mask is not None and row["y_ref"] else None
            fields = dict(fixed=x["n_fixed_binaries"], conflict_indices=conflicts,
                          grade=x["primary_quality_label"], score=x["score_s"])
            if p is not None:
                u, l = p["incumbent_u"], p["bound_l"]
                fields.update(upper=u, lower=l, scope=p["bound_scope"],
                              exceeds_2pct_even_at_lower=l > 1.02*row["u_ref"],
                              excess_pct_over_ref_upper=100*(u/row["u_ref"]-1))
                if g is not None:
                    fields.update(extra_fixed=x["n_fixed_binaries"]-grid["n_fixed_binaries"],
                                  lower_over_grid_upper=l/g["incumbent_u"])
            item["arms"][k] = fields
        result.append(item)
    return result


def price_envelope(lines):
    """Strict wins on every open price interval and its endpoints."""
    knots = sorted({Fraction(0)} | {-a/b for pairs in lines.values()
                                   for a, b in pairs if b and -a/b > 0})
    prices = knots + [(a+b)/2 for a, b in zip(knots, knots[1:])] + [knots[-1]+1]

    def wins(price):
        masks = {k: {j for j, (a, b) in enumerate(pairs) if a+b*price > 0}
                 for k, pairs in lines.items()}
        masks["simultaneous"] = set.intersection(*masks.values())
        return {k: len(value) for k, value in masks.items()}

    counts = [wins(p) for p in prices]
    return dict(max_strict_wins={k: max(row[k] for row in counts) for k in counts[0]},
                at_one_percent=wins(Fraction(1, 100)), at_zero=wins(0), at_full=wins(1))


def price_sensitivity(data):
    """Post hoc common multiplier on the observed incremental fee only."""
    lines = {k: [] for k in CONTROLS}
    for b, cal in enumerate(data["cal"]):
        rows = data["targets"][48*b:48*(b+1)]
        service = {k: sum(Fraction(row["arms"][k]["score_s"]) for row in rows) for k in ARMS}
        fees = {k: Fraction(cal["arms"][k]["wall_sec"]) for k in ARMS}
        for k in CONTROLS:
            lines[k].append(((service[k]-service["partial"])/48, (fees[k]-fees["partial"])/48))
    return dict(price_envelope(lines), per_job_lines_s={
        k: [dict(service=float(a), incremental=float(b)) for a, b in pairs]
        for k, pairs in lines.items()})


def inversion_sensitivity(data, contrasts):
    """Post hoc index calculation, with no new probe or service outcomes.

    For otherwise rejected finite inversions only, use the two endpoints in
    increasing order. Apply the old 1% test and padding to the stored vector.
    This permissive diagnostic does not validate those numerical bounds.
    """
    changes = []
    indices = [row["idx_wit"] for row in data["refs"]]
    for j, row in enumerate(data["refs"]):
        hi, lo = row["raw_l_ref"], row["raw_u_ref"]
        if row["ref_valid"] or hi is None or lo is None or not (0 < lo < hi):
            continue
        idx = 15
        if hi <= 1.01*lo:
            d = max((w for (w, bit), y in zip(predicted(row["p"]), row["y_ref"])
                     if bit != y), default=None)
            pad = 0. if d is None else d+2e-9
            idx = next((i for i, g in enumerate(GRID[:-1]) if g-1e-9 > pad), 15)
        indices[j] = idx
        changes.append(dict(block=row["block"], i=row["i"], hypothetical_index=idx))
    affected = sorted({r["block"] for r in changes})
    win_ceiling = {k: sum(b in affected or x > 0
                          for b, x in enumerate(contrasts[k]["values_s"])) for k in CONTROLS}
    return dict(rows=changes, blocks=affected,
                hypothetical_initial_grid=[sorted(indices[i:i+60])[57] for i in range(0, 480, 60)],
                strict_win_ceiling_holding_other_blocks_fixed=win_ceiling)


def diagnostics(data):
    """Descriptive checks on the same records, outside the two primary tests."""
    out = {}
    for key in ("refs", "targets"):
        rows = data[key]
        inverted = [(r["raw_l_ref"]-r["raw_u_ref"])/math.ulp(r["raw_u_ref"])
                    for r in rows if r["raw_u_ref"] and r["raw_l_ref"] is not None
                    and r["raw_l_ref"] > r["raw_u_ref"]]
        out[key] = dict(valid=sum(r["ref_valid"] for r in rows),
                        witness=sum(r["verified_1pct"] for r in rows),
                        status=dict(Counter(r["ref_status"] for r in rows)),
                        inversion_in_upper_ulps=inverted)
    out["posthoc_no_hit_counts"] = no_hit_counts(data["refs"], data["cal"])
    out["posthoc_bad_claims"] = bad_claims(data)
    out["posthoc_common_price"] = price_sensitivity(data)
    for k in ARMS:
        out[k+"_grades_after_reference_loss"] = dict(Counter(
            r["arms"][k]["primary_quality_label"] for r in data["targets"]
            if r["verified_1pct"] and r["arms"][k]["witness_retained"] is False))
    out["initial_fallbacks"] = sum(r["idx_wit"] == 15 for r in data["refs"])
    out["comparisons"] = {}
    for k in CONTROLS:
        pairs = [(r["arms"][k], r["arms"]["partial"]) for r in data["targets"]]
        bad_pairs = Counter((a["primary_quality_label"] == "BAD",
                             b["primary_quality_label"] == "BAD") for a, b in pairs)
        out["comparisons"][k] = dict(
            bad_both=bad_pairs[True, True], bad_control_only=bad_pairs[True, False],
            bad_partial_only=bad_pairs[False, True], neither_bad=bad_pairs[False, False],
            equal_indices=sum(a["idx"] == b["idx"] for a, b in pairs),
            equal_observed_masks=sum(a["mask"] is not None and a["mask"] == b["mask"]
                                     for a, b in pairs))
    return out


def verify_file(path=DATA, *, include_diagnostics=False):
    raw = Path(path).read_bytes()
    check(sha256(raw).hexdigest() == PACKET_SHA, "Unexpected compressed block packet")
    packet = json.loads(gzip.decompress(raw), object_pairs_hook=unique_keys)
    output = verify(packet)
    if include_diagnostics:
        audit = output["diagnostics"] = diagnostics(packet)
        audit["posthoc_index_sensitivity"] = inversion_sensitivity(packet, output["contrasts"])
        audit["mean_reference_wall_s"] = mean(x["ref_wall_sec"] for x in packet["refs"])
        audit["mean_shared_per_record_s"] = mean(x["shared_sec"] for x in packet["refs"])
    return output


if __name__ == "__main__":
    print(json.dumps(verify_file(include_diagnostics=True), indent=2, sort_keys=True, allow_nan=False))
