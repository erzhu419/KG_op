"""Post-seal transfer pilot on Sioux Falls links with synthetic FC-MCNF economics.

Only run() needs the scientific environment. A scheduler worker handles one
item. The caller seals finalize() before scheduling any target. A null gamma
means unrestricted fallback, and a dot denotes an unfixed arc in a mask.
"""
from __future__ import annotations

from hashlib import sha256
from itertools import permutations
import json
import math
import os
from pathlib import Path
import time

MODEL = "study2_confirm_v2p1_mmcn_p1/stage2/archive_0_loc.pkl"
MODEL_SHA = "081e6ffea8e71cf4f92e1b13478e619bf26280d6d82a327cb8a24f152a2df574"
TOPOLOGY = Path(__file__).with_name("sioux_topology.json")
TOPOLOGY_SHA = "6f60b25e602384d5af8f16b330e09e1eeff88550a309b873c874a266d054237b"
PINS = dict(model_sha256=MODEL_SHA, topology_sha256=TOPOLOGY_SHA)
GRID = (0.4, 0.7, 1., 1.3, 1.6, 1.9, 2.2, 2.5, 2.9, 3.3, 3.8, 4.4, 5., 5.8, 6.8, None)
FULL = len(GRID) - 1
V, E, K = 24, 76, 26
SEED = {"cal": 43000000, "target": 43100000}
N = {"cal": 60, "target": 24}
RANK = math.ceil((N["cal"] + 1) * .95)
REF, PROBE, ONLINE = 150., 10., 30.
ORDERS = tuple(permutations(("cold", "opt", "wit")))


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _pinned(path, expected):
    raw = path.read_bytes()
    _require(sha256(raw).hexdigest() == expected, f"Unexpected digest for {path.name}")
    return raw


def _check_indices(opt, wit):
    _require(type(opt) is int and type(wit) is int and 0 <= opt <= wit <= FULL,
             "Invalid grid indices")


def _check_cutoff(cut):
    opt, wit = cut["best_idx"], cut["idx_wit"]
    _check_indices(opt, wit)
    _require(all(cut[k] == v for k, v in PINS.items()) and
             (cut["n_cal"], cut["k"], cut["gamma_opt"], cut["gamma_wit"]) ==
             (N["cal"], RANK, GRID[opt], GRID[wit]) and
             len(cut["cal_sha256"]) == 64 and
             all(c in "0123456789abcdef" for c in cut["cal_sha256"]), "Invalid cutoff")


def finalize(rows: list) -> dict:
    """Strict, standard-library rank replay. Hash the exact ordered calibration records."""
    _require(len(rows) == N["cal"], "Incomplete calibration cohort")
    for i, row in enumerate(rows):
        _require(row["ok"] is True and row["stage"] == "cal" and type(row["i"]) is int
                 and row["i"] == i and row["seed"] == SEED["cal"] + i
                 and all(row[k] == v for k, v in PINS.items()), f"Invalid calibration row {i}")
        _check_indices(row["best_idx"], row["idx_wit"])
        lower, upper, valid = _bracket(row["raw_l_ref"], row["raw_u_ref"])
        y = row["y_ref"]
        _require((row["l_ref"], row["u_ref"]) == (lower, upper) and row["ref_valid"] is valid
                 and (y is None or (isinstance(y, str) and len(y) == E and set(y) <= {"0", "1"})),
                 f"Inconsistent reference at {i}")
        verified = valid and y is not None and upper <= 1.01 * lower
        _require(_witness_index(row["witness_gamma"]) == row["idx_wit"]
                 and row["verified_1pct"] is verified and verified == (row["witness_gamma"] is not None),
                 f"Inconsistent witness at {i}")
        if not row["ref_valid"]:
            _require(not row["probes"] and row["best_idx"] == FULL, "Unusable reference")
            continue
        lo, hi, best = 0, row["idx_wit"] - 1, row["idx_wit"]
        for p in row["probes"]:
            mid = (lo + hi) // 2
            status = p["probe_status"]
            _require(lo <= hi and p["grid_idx"] == mid and
                     status in ("found", "proven_excluded", "unresolved") and
                     p["wall_sec"] >= 0 and p["overdue"] is (p["wall_sec"] > PROBE)
                     and (status == "unresolved" or not p["overdue"]),
                     f"Invalid probe at {i}")
            if status == "found":
                _require(0 < p["u_best"] <= 1.01 * row["l_ref"], "Unverified probe")
                best, hi = mid, mid - 1
            else:
                lo = mid + 1
        _require(lo > hi and best == row["best_idx"], f"Incomplete probe search at {i}")
    opt, wit = (sorted(r[key] for r in rows)[RANK-1] for key in ("best_idx", "idx_wit"))
    raw = json.dumps(rows, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    return dict(n_cal=len(rows), k=RANK, best_idx=opt, idx_wit=wit,
                gamma_opt=GRID[opt], gamma_wit=GRID[wit], cal_sha256=sha256(raw).hexdigest(), **PINS)


def _links():
    links = json.loads(_pinned(TOPOLOGY, TOPOLOGY_SHA))
    arcs = [(u, v) for u, v, _ in links]
    _require(len(arcs) == E and arcs == sorted(set(arcs)) and
             all(type(u) is int and type(v) is int and 0 <= u < V and 0 <= v < V
                 and u != v and 0 < d < math.inf for u, v, d in links), "Invalid links")
    for edges in (arcs, [(v, u) for u, v in arcs]):
        seen = {0}
        for _ in range(V - 1):
            seen |= {v for u, v in edges if u in seen}
        _require(len(seen) == V, "Disconnected network")
    return links


def _instance(links, seed):
    # Same ID economics as generate_mcnf_instance. No synthetic graph draws
    # precede the recurring OD pairs. Only endpoints and lengths are observed.
    import numpy as np
    from src.benchmarks.optionc_loose_lp_families import MCNFInstance

    topo = np.random.default_rng(779476)
    rng = np.random.default_rng(seed)
    pairs = []
    while len(pairs) < K:
        o, d = int(topo.integers(V)), int(topo.integers(V))
        if o != d and (o, d) not in pairs:
            pairs.append((o, d))
    origins, destinations = np.asarray(pairs, dtype=np.int32).T
    arc_u, arc_v = np.asarray([(u, v) for u, v, _ in links], dtype=np.int32).T
    lengths = np.asarray([d for _, _, d in links], dtype=np.float64)
    dem = np.round(topo.uniform(12., 35., K) * rng.lognormal(0., .28, K), 2)
    mean_cap = dem.sum() * 2.4 / (E * .35)
    cap = np.round(topo.uniform(.65, 1.45, E) * mean_cap * rng.uniform(.92, 1.08, E), 2)
    var = np.round((.8 + .55 * lengths) * rng.uniform(.88, 1.12, E), 3)
    fixed = np.round(12. * var * (cap / 2.2) * rng.uniform(.85, 1.15, E), 2)
    penalty = float(var.max() * 12. + fixed.max() / max(dem.min(), 1.) * 2.5)
    return MCNFInstance(f"sioux_s{seed}", seed, V, E, K, arc_u, arc_v, fixed, var, cap,
                        origins, destinations, dem, penalty)


def _load_model(base):
    import pickle
    import torch
    torch.set_num_threads(1)
    bundle = pickle.loads(_pinned(base / MODEL, MODEL_SHA))
    ens = bundle["ens_equiv"]
    _require(bundle["family"] == "mmcn_p1" and bundle["archive_id"] == 0
             and not ens.include_backbone_prior and len(ens.models) == 3
             and all(m.backbone_prior_feats is None and not m.arc_model.training
                     and m.arc_mu.shape == (35,) for m in ens.models), "Unexpected predictor")
    return ens


def _predict(ens, features):
    import numpy as np
    p = ens.predict_p_arc(features)
    _require(p.shape == (E,) and np.all((0 < p) & (p < 1)), "Invalid predictions")
    return p


def _finite(x):
    return float(x) if x is not None and math.isfinite(x) else None


def _bracket(lo, hi):
    # Widen a one-ULP inversion for scoring. Larger inversions or missing
    # bounds fail closed. The raw bounds remain available for replay.
    if lo is not None and hi is not None and hi < lo <= hi + math.ulp(hi):
        lo, hi = hi, lo
    return lo, hi, lo is not None and hi is not None and 1e-9 < lo <= hi


def _reference(row, tr):
    row.update(raw_l_ref=_finite(tr.l_final), raw_u_ref=_finite(tr.u_final),
               ref_status=tr.status, ref_wall_sec=tr.wall_sec)
    lo, hi, valid = _bracket(row["raw_l_ref"], row["raw_u_ref"])
    # HiGHS can return a placeholder column vector without a feasible incumbent.
    y = tr.y_final if hi is not None and hi > 0 else None
    if y is not None:
        _require(len(y) == E and all(x in (0, 1) for x in y), "Invalid reference vector")
    row.update(l_ref=lo, u_ref=hi, ref_valid=valid,
               verified_1pct=bool(valid and y is not None and hi <= 1.01 * lo),
               y_ref=None if y is None else "".join(str(int(x)) for x in y))


def _witness_index(gamma):
    # Same strictly padded export rule as compute_optset_cal_detailed_for_gamma.
    if gamma is None:
        return FULL
    _require(0 <= gamma < math.inf, "Invalid witness threshold")
    return next((i for i, g in enumerate(GRID[:-1]) if g - 1e-9 > gamma), FULL)


def _search(row, probe):
    """At most four probes. A late solver final bound cannot certify a cut."""
    lo, hi = 0, row["idx_wit"] - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        start = time.monotonic()
        result = probe(mid)
        elapsed = max(float(result["wall_sec"]), time.monotonic() - start)
        status = result["probe_status"]
        if elapsed > PROBE:
            status = "unresolved"
        u, l = _finite(result["u_best"]), _finite(result["l_best"])
        row["probes"].append(dict(grid_idx=mid, n_fix=result["n_fix"], probe_status=status,
                                  u_best=u, l_best=l, wall_sec=elapsed, overdue=elapsed > PROBE))
        if status == "found":
            _require(result["feasible"] and u is not None and 0 < u <= 1.01 * row["l_ref"],
                     "Invalid in-budget probe witness")
            row["best_idx"], hi = mid, mid - 1
        else:
            lo = mid + 1


def _calibrate(row, inst, ens, feats, y, loc):
    row.update(idx_wit=FULL, best_idx=FULL, probes=[], witness_gamma=None)
    if not row["ref_valid"]:
        return
    p = _predict(ens, feats)
    gamma = _finite(loc.witness_min_valid_gamma(p, y, row["verified_1pct"]))
    idx = _witness_index(gamma)
    row.update(witness_gamma=gamma, idx_wit=idx, best_idx=idx)

    def probe(mid):
        lb, ub, n = loc.export_optset_gamma_cuts(p, GRID[mid])
        result = loc.check_restricted_feasible_rcut_detailed(
            inst, lb, ub, row["l_ref"], r_cut=.01, cal_solve_cap=PROBE)
        return dict(result, n_fix=n)

    _search(row, probe)


def _first(tr, restricted):
    """First on-time atomic proof. Never substitute a later final objective."""
    events = [(t, u, -math.inf) for t, u in tr.incumbent_events if 0 <= t <= ONLINE]
    events += [(t, math.inf, l) for t, l, _ in tr.bound_events if 0 <= t <= ONLINE]
    u, l = math.inf, -math.inf
    events.sort()
    for i, (t, ub, lb) in enumerate(events):
        u, l = min(u, ub), max(l, lb)
        if i + 1 < len(events) and events[i + 1][0] == t:
            continue
        if not (math.isfinite(u) and 0 < l <= u + math.ulp(u)):
            continue
        bound = min(l, u)
        if (u - bound) <= (u / 102. if restricted else .02 * bound):
            return dict(decision_time_sec=float(t), incumbent_u=float(u), bound_l=float(bound),
                        bound_scope="restricted_domain" if restricted else "full_domain",
                        cert_type="restricted_conformal" if restricted else "deterministic_global",
                        pred_gap=None)
    return None


def _score(row, receipt):
    if receipt is None:
        return "UNCERTIFIED", ONLINE
    if row["ref_valid"]:
        u = receipt["incumbent_u"]
        if u <= 1.02 * row["l_ref"]:
            return "GOOD", receipt["decision_time_sec"]
        if u > 1.02 * row["u_ref"]:
            return "BAD", ONLINE
    return "AMBIGUOUS", ONLINE


def _masks(inst, ens, cut, deadline, loc):
    feats = loc.extract_mcnf_predecision_features(inst, deadline_monotonic=deadline)
    p = _predict(ens, feats)
    masks = {}
    for key in ("opt", "wit"):
        gamma = cut[f"gamma_{key}"]
        if gamma is not None:
            lb, ub, n = loc.export_optset_gamma_cuts(p, gamma)
            mask = "".join("." if a != b else str(int(a)) for a, b in zip(lb, ub))
            _require(E - mask.count(".") == n, "Mask count mismatch")
            masks[key] = (mask, (lb, ub))
    if time.monotonic() > deadline:
        raise TimeoutError("Prediction or mask export exceeded the online deadline")
    return masks


def _target(row, inst, ens, loc, solve):
    """One independent online clock per distinct execution.

    Infinite thresholds are direct cold aliases. A finite empty mask incurs
    actual LP and inference cost. Identical finite masks share one measured
    run. Distinct masks recompute the entire feature pipeline independently.
    """
    cut = row["cutoff"]
    order = list(ORDERS[row["i"] % len(ORDERS)])
    arms = row["arms"] = {}
    row["arm_order"] = order
    expected = {}
    for key in order:
        if key in arms:
            continue
        cold = key == "cold" or cut["gamma_" + key] is None
        name = "cold" if cold else key
        start = time.monotonic()
        if cold:
            mask, bounds = "." * E, None
            aliases = [a for a in ("opt", "wit") if cut["gamma_" + a] is None]
        else:
            try:
                masks = _masks(inst, ens, cut, start + ONLINE, loc)
            except TimeoutError as exc:
                dt = time.monotonic() - start
                arms[key] = dict(primary_receipt=None, primary_quality_label="UNCERTIFIED",
                                 y_primary=ONLINE, n_fixed_binaries=None, mask=None,
                                 overhead_sec=dt, wall_sec=dt, status="feature_timeout",
                                 error=str(exc), reused_from=None, witness_retained=None,
                                 l_final=None, u_final=None)
                continue
            current = {k: m[0] for k, m in masks.items()}
            _require(not expected or expected == current, "Non-reproducible prediction mask")
            expected = current
            mask, bounds = masks[key]
            aliases = [a for a, m in current.items() if a != key and a not in arms and m == mask]
        n = E - mask.count(".")
        overhead = time.monotonic() - start
        tr = solve(inst, time_limit=ONLINE, arm_start_monotonic=start, dt=.25,
                   mip_rel_gap=(1. / 102 if n else .02 / 1.02) - 1e-6, bin_lb_ub=bounds)
        first = _first(tr, n > 0)
        quality, score = _score(row, first)
        retained = (None if row["y_ref"] is None else
                    all(a == "." or a == b for a, b in zip(mask, row["y_ref"])))
        arms[name] = dict(primary_receipt=first, primary_quality_label=quality, y_primary=score,
                          n_fixed_binaries=n, mask=mask, overhead_sec=overhead, wall_sec=tr.wall_sec,
                          status=tr.status, reused_from=None, witness_retained=retained,
                          l_final=_finite(tr.l_final), u_final=_finite(tr.u_final))
        for alias in aliases:
            arms[alias] = dict(arms[name], reused_from=name)


def run(stage: str, i: int, base: Path, cutoff: dict | None = None) -> dict:
    """Single CPU worker. The dispatcher's paid wall clock includes startup and cleanup."""
    start = time.monotonic()
    row = dict(stage=stage, i=i, ok=False, **PINS)
    try:
        _require(stage in N and type(i) is int and 0 <= i < N[stage], "Out-of-roster item")
        _require(base.is_absolute(), "Expected absolute source directory")
        row["seed"] = SEED[stage] + i
        if stage == "target":
            _check_cutoff(cutoff)
            row["cutoff"] = dict(cutoff)
        else:
            _require(cutoff is None, "Calibration cannot consume a cutoff")
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[var] = "1"
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        from src.baselines.conformal_early_stopping import record_mcnf_solver_trace as solve
        from src.stalactite import mcnf_localization as loc
        _require(loc.OPTSET_GAMMA_GRID == GRID[:-1] + (math.inf,) and loc.EPS_FP == 1e-9,
                 "Unexpected localization grid")
        links = _links()
        ens = _load_model(base)
        t0 = time.monotonic()
        inst = _instance(links, row["seed"])
        try:
            feats = loc.extract_mcnf_predecision_features(inst, deadline_monotonic=t0 + REF)
        except TimeoutError as exc:
            row.update(ref_valid=False, verified_1pct=False, l_ref=None, u_ref=None, y_ref=None,
                       raw_l_ref=None, raw_u_ref=None, ref_status="reference_feature_timeout",
                       ref_error=str(exc), ref_wall_sec=time.monotonic() - t0)
            feats, y = None, None
        else:
            tr = solve(inst, time_limit=REF, mip_rel_gap=1e-4, dt=.25, arm_start_monotonic=t0)
            _reference(row, tr)
            y = tr.y_final if row["y_ref"] is not None else None
        if stage == "cal":
            _calibrate(row, inst, ens, feats, y, loc)
        else:
            _target(row, inst, ens, loc, solve)
        json.dumps(row, allow_nan=False)
        row["ok"] = True
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["wall_sec"] = time.monotonic() - start
    return row
