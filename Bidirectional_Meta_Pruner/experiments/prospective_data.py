"""Scheduled fresh MMCN_P1 records for one archived predictor.

The dispatcher authenticates the release and seals calibration before allowing
any target call. No exposure of the audit reference to the online policies.
"""
from __future__ import annotations

from itertools import permutations
import json
import math
from pathlib import Path
import random
import time

if __package__:
    from . import postseal_external as protocol
else:
    import postseal_external as protocol

GRID, FULL = protocol.GRID, protocol.FULL
REF, ONLINE = protocol.REF, protocol.ONLINE
MODEL_SHA = protocol.MODEL_SHA
N_ARCS = 110
N = {"ref": 60, "target": 48}
SEED = {"ref": 44000000, "target": 44100000}
ARMS = ("direct", "full", "partial")
_orders = list(permutations(ARMS)) * 8
random.Random(44300000).shuffle(_orders)
ORDERS = tuple(_orders)


def _seed(stage, i):
    protocol._require(stage in N and type(i) is int and 0 <= i < N[stage], "Off roster")
    return SEED[stage] + i


def _generate(seed):
    from src.benchmarks.optionc_loose_lp_families import generate_mmcn_instance
    return generate_mmcn_instance(
        seed=seed, instance_id=f"mmcn_p1_prospective_{seed}", ood_mode=None,
        n_hubs=5, n_spokes=13, n_direct_express=38, n_comm=38,
        fixed_ratio=9.5, cap_tightness=2.25)


def instance(i):
    """Reconstitute only a calibration instance for a scheduled query."""
    return _generate(_seed("ref", i))


def _dependencies(base):
    import pickle
    import torch
    from src.baselines.conformal_early_stopping import record_mcnf_solver_trace
    from src.stalactite import mcnf_localization as loc

    protocol._require(loc.OPTSET_GAMMA_GRID == GRID[:-1] + (math.inf,) and
                      loc.EPS_FP == 1e-9 and Path(base).is_absolute(), "Setup mismatch")
    torch.set_num_threads(1)
    model = pickle.loads(protocol._pinned(Path(base) / protocol.MODEL, MODEL_SHA))
    ens = model["ens_eb"]
    protocol._require(model["family"] == "mmcn_p1" and model["archive_id"] == 0
                      and ens.include_backbone_prior and len(ens.models) == 3
                      and all(m.backbone_prior_feats.shape == (N_ARCS, 3)
                              and not m.arc_model.training for m in ens.models), "Invalid predictor")
    return loc, ens, record_mcnf_solver_trace


def _predict(ens, feats):
    p = ens.predict_p_arc(feats)
    protocol._require(p.shape == (N_ARCS,) and ((p > 0) & (p < 1)).all(),
                      "Invalid arc prediction")
    return p


def _bounds(row, tr):
    lo, hi = protocol._finite(tr.l_final), protocol._finite(tr.u_final)
    row.update(raw_l_ref=lo, raw_u_ref=hi, ref_status=tr.status, ref_wall_sec=tr.wall_sec)
    lo, hi, valid = protocol._bracket(lo, hi)
    y = tr.y_final if hi is not None and hi > 0 else None
    if y is not None:
        protocol._require(len(y) == N_ARCS and all(v in (0, 1) for v in y), "Invalid witness")
    row.update(l_ref=lo, u_ref=hi, ref_valid=valid,
               verified_1pct=bool(valid and y is not None and hi <= 1.01 * lo),
               y_ref=None if y is None else "".join(str(int(v)) for v in y))
    return y


def _reference(row, loc, solve):
    # The frozen LP and trace code require the monotonic clock origin.
    start = time.monotonic()
    inst = _generate(row["seed"])
    try:
        feats = loc.extract_mcnf_predecision_features(inst, deadline_monotonic=start + REF)
    except TimeoutError as exc:
        row.update(raw_l_ref=None, raw_u_ref=None, l_ref=None, u_ref=None, y_ref=None,
                   ref_status="reference_feature_timeout", ref_error=str(exc),
                   ref_wall_sec=time.monotonic()-start, ref_valid=False, verified_1pct=False)
        return inst, None, None
    trace = solve(inst, time_limit=REF, mip_rel_gap=1e-4, dt=.25, arm_start_monotonic=start)
    return inst, feats, _bounds(row, trace)


def _arm(inst, loc, ens, solve, idx):
    """Independent finite-mask LP/inference/search or fresh unrestricted fallback."""
    gamma = GRID[idx]
    tick = time.perf_counter()
    start = time.monotonic()
    mask, bounds, n = "." * N_ARCS, None, 0
    if gamma is not None:
        try:
            feats = loc.extract_mcnf_predecision_features(inst, deadline_monotonic=start + ONLINE)
            lb, ub, n = loc.export_optset_gamma_cuts(_predict(ens, feats), gamma)
            bounds = lb, ub
            mask = "".join("." if l != u else str(int(l)) for l, u in zip(lb, ub))
            protocol._require(len(mask) == N_ARCS and N_ARCS-mask.count(".") == n,
                              "Invalid deployment mask")
            if time.monotonic() > start + ONLINE:
                raise TimeoutError("Prediction or mask export exceeded the service clock")
        except TimeoutError as exc:
            elapsed = time.perf_counter() - tick
            return dict(idx=idx, gamma=gamma, primary_receipt=None, mask=None, n_fixed_binaries=None,
                        status="feature_timeout", error=str(exc), overhead_sec=elapsed,
                        wall_sec=elapsed, elapsed_sec=elapsed, l_final=None, u_final=None)
    overhead = time.monotonic() - start
    tr = solve(inst, time_limit=ONLINE, arm_start_monotonic=start, dt=.25, bin_lb_ub=bounds,
               mip_rel_gap=(1. / 102 if n else .02 / 1.02) - 1e-6)
    elapsed = time.perf_counter() - tick
    return dict(idx=idx, gamma=gamma, primary_receipt=protocol._first(tr, n > 0),
                n_fixed_binaries=int(n), mask=mask, status=tr.status, overhead_sec=overhead,
                wall_sec=tr.wall_sec, elapsed_sec=elapsed,
                l_final=protocol._finite(tr.l_final), u_final=protocol._finite(tr.u_final))


def _indices(cutoff):
    indices = cutoff["indices"]
    protocol._require(set(indices) == set(ARMS) and
                      all(type(v) is int and 0 <= v <= FULL for v in indices.values()),
                      "Missing policy or invalid cutoff")
    return dict(indices)


def _run(stage, i, base, cutoff=None):
    tick = time.perf_counter()
    row = dict(stage=stage, i=i, ok=False, model_sha256=MODEL_SHA)
    try:
        row["seed"] = _seed(stage, i)
        if stage == "target":
            row.update(indices=_indices(cutoff), order=list(ORDERS[i]))
        loc, ens, solve = _dependencies(base)
        t0 = time.perf_counter()
        inst, features, y = _reference(row, loc, solve)
        if stage == "ref":
            start = time.perf_counter()
            p = _predict(ens, features) if features is not None else None
            gamma = (protocol._finite(loc.witness_min_valid_gamma(p, y, True))
                     if row["verified_1pct"] else None)
            protocol._require(not row["verified_1pct"] or gamma is not None, "Missing witness")
            row.update(p=None if p is None else [float(v) for v in p],
                       witness_gamma=gamma, idx_wit=protocol._witness_index(gamma),
                       prediction_sec=time.perf_counter()-start)
            row["shared_sec"] = time.perf_counter()-t0
        else:
            row["audit_sec"] = time.perf_counter()-t0
            arms = row["arms"] = {}
            for key in row["order"]:
                arms[key] = _arm(inst, loc, ens, solve, row["indices"][key])
            # Audit only after the three independent executions have returned.
            for arm in arms.values():
                label, score = protocol._score(row, arm["primary_receipt"])
                mask, ref = arm["mask"], row["y_ref"]
                retained = (None if ref is None or mask is None else
                            all(a == "." or a == b for a, b in zip(mask, ref)))
                arm.update(primary_quality_label=label, score_s=score, witness_retained=retained)
        json.dumps(row, allow_nan=False)
        row["ok"] = True
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["wall_sec"] = time.perf_counter()-tick
    return row


def reference(i, base):
    return _run("ref", i, base)


def target(i, base, cutoff):
    return _run("target", i, base, cutoff)
