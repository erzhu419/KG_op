"""Eight disjoint MMCN_P1 blocks, one frozen EB archive, three fresh service clocks.

The dispatcher authenticates the upstream seals. Validators require only the
standard library and the same local protocol modules used to generate records.
"""
from itertools import permutations
import json
import math
import random
import time

if __package__:
    from . import prospective_cal as cal, prospective_data as data
else:
    import prospective_cal as cal, prospective_data as data

protocol = data.protocol
GRID, FULL, MODEL_SHA = data.GRID, data.FULL, data.MODEL_SHA
BLOCKS = 8
N = {"ref": 60, "target": 48}
SEED = {"ref": 45000000, "target": 45100000}
ARMS = ("whole", "partial", "grid")
_check = protocol._require


def _block(b):
    _check(type(b) is int and 0 <= b < BLOCKS, "Block outside roster")


def seed(stage, b, i):
    _block(b)
    _check(stage in N and type(i) is int and 0 <= i < N[stage], "Item outside block")
    return SEED[stage] + 1000*b + i


def orders(b):
    _block(b)
    draws = list(permutations(ARMS))*8
    random.Random(45300000+b).shuffle(draws)
    return tuple(draws)


def instance(b, i):
    """Only for a scheduled calibration query, never for target access."""
    return data._generate(seed("ref", b, i))


def _indices(b, cutoff):
    _check(isinstance(cutoff, dict) and type(cutoff.get("block")) is int
           and cutoff["block"] == b, "Foreign calibration seal")
    idx = cutoff["indices"]
    _check(isinstance(idx, dict) and set(idx) == set(ARMS)
           and all(cal._valid_index(v) for v in idx.values())
           and max(idx["whole"], idx["partial"]) <= idx["grid"], "Invalid cutoffs")
    return dict(idx)


def _reference(row, loc, solve):
    def audited(inst, **kwargs):
        trace, row["primal"] = solve(inst, **kwargs)
        return trace

    result = data._reference(row, loc, audited)
    if "primal" not in row:
        _check(row["ref_status"] == "reference_feature_timeout", "Missing primal check")
        row["primal"] = dict(valid=False, cost=None, max_violation=None, y=None,
                             reason="reference_feature_timeout", solver_u=None)
    return result


def _validated_solver():
    if __package__:
        from .block_primal import validated_reference
    else:
        from block_primal import validated_reference
    return validated_reference


def _kept(mask, y):
    if mask is None or y is None:
        return None
    return all(a == "." or a == b for a, b in zip(mask, y))


def _service(inst, loc, ens, solve, idx):
    # Reproduce the frozen solver's status clock in the same order of operations.
    # Save only its duration, not a host timestamp. A receipt must still be <= 30 s.
    limit = None

    def timed(*args, **kw):
        nonlocal limit
        start = float(kw["arm_start_monotonic"])
        limit = ((start + float(kw["time_limit"])) + 1e-9) - start
        return solve(*args, **kw)

    arm = data._arm(inst, loc, ens, timed, idx)
    arm["normal_wall_limit_sec"] = limit
    return arm


def _run(stage, b, i, base, cutoff=None):
    tick = time.perf_counter()
    row = dict(stage=stage, block=b, i=i, ok=False, model_sha256=MODEL_SHA)
    try:
        row["seed"] = seed(stage, b, i)
        if stage == "target":
            row.update(indices=_indices(b, cutoff), order=list(orders(b)[i]),
                       cutoff_sha256=cal._digest(cutoff))
        loc, ens, service = data._dependencies(base)
        solve = _validated_solver()
        start = time.perf_counter()
        inst, feats, y = _reference(row, loc, solve)
        if stage == "ref":
            prediction = time.perf_counter()
            p = data._predict(ens, feats) if feats is not None else None
            gamma = (protocol._finite(loc.witness_min_valid_gamma(p, y, True))
                     if row["verified_1pct"] else None)
            _check(not row["verified_1pct"] or gamma is not None, "Missing witness")
            row.update(p=None if p is None else [float(v) for v in p],
                       witness_gamma=gamma, idx_wit=protocol._witness_index(gamma),
                       prediction_sec=time.perf_counter()-prediction)
            row["shared_sec"] = time.perf_counter()-start
        else:
            row["audit_sec"] = time.perf_counter()-start
            arms = row["arms"] = {}
            for key in row["order"]:
                arms[key] = _service(inst, loc, ens, service, row["indices"][key])
            # All three policies must have returned before any grading.
            for arm in arms.values():
                label, score = protocol._score(row, arm["primary_receipt"])
                arm.update(primary_quality_label=label, score_s=score,
                           witness_retained=_kept(arm["mask"], row["y_ref"]))
        json.dumps(row, allow_nan=False)
        row["ok"] = True
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["wall_sec"] = time.perf_counter()-tick
    return row


def reference(b, i, base):
    return _run("ref", b, i, base)


def target(b, i, base, cutoff):
    return _run("target", b, i, base, cutoff)


def _seconds(x):
    _check(cal._seconds(x), "Invalid time")
    return x


def _bits(y, allowed="01"):
    return type(y) is str and len(y) == data.N_ARCS and set(y) <= set(allowed)


def _check_row(stage, b, i, row):
    expected = seed(stage, b, i)
    _check(row["stage"] == stage and row["ok"] is True and row["model_sha256"] == MODEL_SHA
           and type(row["i"]) is int and row["i"] == i and type(row["block"]) is int
           and row["block"] == b and type(row["seed"]) is int and row["seed"] == expected,
           "Foreign data row")
    audit, y, lo, hi = row["primal"], row["y_ref"], row["raw_l_ref"], row["raw_u_ref"]
    _check(type(audit["valid"]) is bool and isinstance(audit["reason"], str)
           and all(x is None or cal._number(x) for x in
                   (lo, hi, audit["cost"], audit["solver_u"], audit["max_violation"])),
           "Invalid primal audit")
    wall = _seconds(row["ref_wall_sec"])
    if audit["valid"]:
        flow, integrality = audit.get("min_flow"), audit.get("integrality_error")
        _check(cal._number(flow) and flow >= -1e-6
               and cal._number(integrality) and 0 <= integrality <= 1e-6,
               "Primal tolerance")
        raw, repaired = audit.get("raw_violation"), audit.get("repaired_violation")
        _check(cal._number(raw) and cal._number(repaired) and min(raw, repaired) >= 0
               and audit["max_violation"] == max(raw, repaired), "Primal residuals")
        _check(wall <= data.REF and _bits(y) and audit["y"] == y and hi is not None
               and hi == audit["cost"] > 0 and audit["reason"] == "ok"
               and audit["max_violation"] is not None and 0 <= audit["max_violation"] <= 1e-6,
               "Invalid accepted primal")
    else:
        _check(y is None and hi is None and audit["reason"] not in ("", "ok"),
               "Rejected primal used")
    if row["ref_status"] == "reference_feature_timeout":
        _check(lo is hi is None and audit["reason"] == "reference_feature_timeout",
               "Unverified timeout")
    low, high, valid = protocol._bracket(lo, hi)
    _check((row["l_ref"], row["u_ref"]) == (low, high) and row["ref_valid"] is valid
           and row["verified_1pct"] is bool(valid and high <= 1.01*low), "Reference bracket")
    return wall


def validate_ref(b, i, row):
    wall = _check_row("ref", b, i, row)
    _check(_seconds(row["wall_sec"]) >= _seconds(row["shared_sec"]) >=
           wall + _seconds(row["prediction_sec"]), "Reference charge")
    p, gamma = row["p"], row["witness_gamma"]
    if row["ref_status"] == "reference_feature_timeout":
        _check(p is None, "Unexpected prediction")
    else:
        _check(type(p) is list and len(p) == data.N_ARCS
               and all(cal._number(x) and 0 < x < 1 for x in p), "Invalid prediction")
    if row["verified_1pct"]:
        disagreement = cal._disagreement(p, row["y_ref"])
        padded = 0. if disagreement is None else disagreement + 2e-9
        _check(cal._number(gamma) and abs(gamma-padded) < 1e-11, "Witness padding")
    else:
        _check(gamma is None, "Unverified initial witness")
    _check(cal._valid_index(row["idx_wit"]) and row["idx_wit"] == protocol._witness_index(gamma),
           "Witness index")


def _check_arm(row, arm, idx):
    mask, n, receipt = arm["mask"], arm["n_fixed_binaries"], arm["primary_receipt"]
    wall, elapsed, overhead = (_seconds(arm[k]) for k in ("wall_sec", "elapsed_sec", "overhead_sec"))
    # The frozen solver caps a pre-solve exhaustion trace at the deadline.
    # A descheduled worker can cross it between feature export and solver entry.
    # Preserve its actual overhead and elapsed charge as well as the capped trace.
    exhausted = arm["status"] == "budget_exhausted_before_solve"
    if exhausted:
        _check(receipt is None and wall <= data.ONLINE, "Invalid pre-solve exhaustion")
    _check(cal._valid_index(arm["idx"]) and arm["idx"] == idx and arm["gamma"] == GRID[idx]
           and max(wall, overhead) <= elapsed and arm.get("reused_from") is None
           and (overhead <= wall or (exhausted and wall == data.ONLINE)), "Service clock")
    # Pre-solve exhaustion uses min(30, elapsed), independent of the
    # ordinary rounded status limit (which may itself be just below 30).
    limit = arm["normal_wall_limit_sec"]
    if mask is None:
        _check(limit is None and idx < FULL and n is receipt is None and arm["status"] == "feature_timeout",
               "Missing service mask")
    else:
        _check(_bits(mask, ".01") and type(n) is int and n == data.N_ARCS-mask.count(".")
               and (idx != FULL or n == 0) and arm["status"] != "feature_timeout"
               and cal._seconds(limit) and abs(limit-data.ONLINE) <= 1e-6
               and (exhausted or wall <= limit or arm["status"] == "Time limit reached (R5-1 restored)"),
               "Invalid mask or deadline")
    _check(arm["witness_retained"] is _kept(mask, row["y_ref"]), "Reference retention")
    if receipt is not None:
        u, l = receipt["incumbent_u"], receipt["bound_l"]
        _check(overhead <= _seconds(receipt["decision_time_sec"]) <= min(wall, data.ONLINE)
               and cal._number(u) and cal._number(l) and 0 < l <= u and receipt["pred_gap"] is None,
               "Invalid first proof")
        scope = (receipt["bound_scope"], receipt["cert_type"])
        if n:
            ok = scope == ("restricted_domain", "restricted_conformal") and u-l <= u/102.
        else:
            ok = scope == ("full_domain", "deterministic_global") and u-l <= .02*l
        _check(ok, "Proof scope or gap")
    _check((arm["primary_quality_label"], _seconds(arm["score_s"])) == protocol._score(row, receipt),
           "First receipt grade")
    return elapsed


def validate_target(b, i, row, cutoff):
    wall = _check_row("target", b, i, row)
    idx = _indices(b, cutoff)
    _check(row["cutoff_sha256"] == cal._digest(cutoff) and row["indices"] == idx
           and all(cal._valid_index(v) for v in row["indices"].values())
           and row["order"] == list(orders(b)[i]) and set(row["arms"]) == set(ARMS),
           "Target assignment")
    elapsed = math.fsum(_check_arm(row, row["arms"][key], idx[key]) for key in ARMS)
    for a, b_arm in permutations(ARMS, 2):
        # The same target and deterministic predictor yield nested finite masks.
        left, right = row["arms"][a]["mask"], row["arms"][b_arm]["mask"]
        if left is not None and right is not None and idx[a] <= idx[b_arm]:
            _check(_kept(right, left), "Inconsistent masks for common target")
    audit = _seconds(row["audit_sec"])
    _check(audit >= wall and _seconds(row["wall_sec"]) >= audit + elapsed, "Target charge")
