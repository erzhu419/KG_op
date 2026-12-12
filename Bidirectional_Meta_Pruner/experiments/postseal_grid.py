"""Post-seal Witness-EB on the frozen OptSet gamma grid.

One ID block per scheduled call. Read-only with respect to the original study.
The historical EB arms use the same predictor, domain exporter, timing contract
and solver. Recover identical masks from that predictor and retain their first
receipts. Only distinct masks require a new solver trace.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pickle
import time

ROOT = Path(__file__).resolve().parents[1]
CODE_SHA = "01e525493fc3da53640341a31b215cd93076b7efcfd98c2281d8db116b13129b"
MANIFEST_SHA = "089fdfd675217f1a7109d6ff363179aa24c923bdc0bc978b1c768bbd6e5759b6"
RECEIPTS_SHA = "b4511358c8510dce282bd8b683097d9c874d97f30da01485bab80bdf4355ec3f"
WITNESS = "Witness-Coord-EB"
OPTSET = "OptSet-Coord-EB"
BUDGET = 30.0
# (continuous Witness, fitted OptSet, gridded Witness), in archive order.
THRESHOLDS = {
    ("mmcn_p1", 0): (5.321099999201752, 3.3, 5.8),
    ("mmcn_p1", 1): (6.198432395717127, 5.8, 6.8),
    ("mcnf_b", 0): (2.6323944188354353, 2.5, 2.9),
    ("mcnf_b", 1): (3.0918839869351853, 3.3, 3.3),
}


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _read(path, digest):
    raw = path.read_bytes()
    _check(hashlib.sha256(raw).hexdigest() == digest, f"SHA-256 mismatch for {path.name}")
    return raw


def _index(i):
    _check(type(i) is int and 0 <= i < 192, "Expected integer grid index 0..191")
    fi, j = divmod(i, 96)
    a, t = divmod(j, 48)
    return ("mmcn_p1", "mcnf_b")[fi], a, 72 * a + t, 360 + t


def _packet(i):
    family, a, block, target = _index(i)
    manifest = _read(ROOT / "experiments/study2_confirmation_v2p1_SHA256SUMS.txt", MANIFEST_SHA)
    hashes = {path: sha for sha, path in (line.split() for line in manifest.decode().splitlines())}
    data = json.loads(_read(ROOT / "replication_package/data/first_receipts.json", RECEIPTS_SHA))
    b = data["blocks"][144 * (i // 96) + block]
    prefix = f"study2_confirm_v2p1_{family}"
    names = (f"{prefix}/stage1/item_{target:04d}.pkl", f"{prefix}/stage2/archive_{a}_bundle.pkl")
    _check((b["network"], b["archive"], b["block"], b["target"], b["split"], b["sha256"]) ==
           (family, a, block, target, "test_id", hashes[f"{prefix}/stage3/block_{block:04d}.json"]),
           "First receipt identity mismatch")
    return b, data["receipt_fields"], [(name, hashes[name]) for name in names]


def _thresholds(frozen, eps, bundle):
    gw = float(bundle["spec_witness_eb"].threshold_value)
    go = float(bundle["spec_optset_eb"].threshold_value)
    # The monotone forward map commutes with the split-conformal order
    # statistic. Match compute_optset_cal_detailed_for_gamma's strict boundary.
    grid = next(g for g in frozen.OPTSET_GAMMA_GRID if g - eps > gw)
    _check((gw, go, grid) == THRESHOLDS[bundle["family"], bundle["archive_id"]],
           "Calibration threshold mismatch")
    return gw, go, grid


def _retained(np, y, lb, ub):
    return bool(y is not None and np.all(np.round(y) >= lb - 1e-6)
                and np.all(np.round(y) <= ub + 1e-6))


def _choose_source(frozen, p, cuts, thresholds, arms, y):
    """Verify reconstructed historical masks and select without inspecting scores."""
    np = frozen.np
    lb, ub, count = cuts
    gw, go, grid = thresholds
    matches = set()
    for arm, gamma in ((WITNESS, gw), (OPTSET, go)):
        lower, upper, fixed = frozen.export_optset_gamma_cuts(p, gamma)
        _check(fixed == arms[arm][5] and _retained(np, y, lower, upper) == arms[arm][6],
               f"{arm} historical count or retention mismatch")
        _check(np.all(lower >= lb) and np.all(upper <= ub), f"{arm} masks are not nested")
        identical = np.array_equal(lower, lb) and np.array_equal(upper, ub)
        _check(identical == (fixed == count), f"{arm} mask/count disagreement")
        if identical:
            matches.add(arm)
    if grid == go:
        _check(OPTSET in matches, "Equal thresholds yielded different masks")
        return OPTSET
    if WITNESS in matches:
        return WITNESS
    return OPTSET if OPTSET in matches else None


def _serve(frozen, inst, bundle, thresholds, y, block, fields):
    """Charge feature extraction, prediction, mask checking and solving to one clock."""
    np = frozen.np
    u, l = block["u_ref"], block["l_ref"]
    start = time.monotonic()
    try:
        feats = frozen.extract_mcnf_predecision_features(inst, deadline_monotonic=start + BUDGET)
    except TimeoutError:
        elapsed = time.monotonic() - start
        return dict(source_reused=None, mask_sha256=None, n_fixed_binaries=0, witness_retained=False,
                    primary_receipt=None, primary_quality_label="UNCERTIFIED", y_primary=BUDGET,
                    overhead_sec=elapsed, wall_sec=elapsed)

    p = bundle["ens_eb"].predict_p_arc(feats)
    _check(np.all(np.isfinite(p)), "Nonfinite EB prediction")
    cuts = frozen.export_optset_gamma_cuts(p, thresholds[2])
    lb, ub, count = cuts
    source = _choose_source(frozen, p, cuts, thresholds, block["arms"], y)
    overhead = time.monotonic() - start
    if source:
        wall, _, receipt, label, score, _, _ = block["arms"][source]
        receipt = dict(zip(fields, receipt)) if receipt is not None else None
        overhead = None  # Historical first-receipt projection does not retain overhead.
    else:
        full = count == 0
        trace = frozen.record_mcnf_solver_trace(
            inst, time_limit=BUDGET,
            mip_rel_gap=frozen.HIGHS_DET_2PCT_GAP if full else frozen.EPS_R_TARGET - 1e-6,
            bin_lb_ub=(lb, ub), dt=0.25, arm_start_monotonic=start,
        )
        metrics = frozen.evaluate_arm_trace_atomic(
            trace.incumbent_events, trace.bound_events, u, l, frozen.R_TARGET,
            frozen.R_TARGET if full else frozen.EPS_R_TARGET,
            is_restricted_cert=not full, cert_type_restricted="restricted_conformal",
            budget_sec=BUDGET,
        )
        wall, receipt = trace.wall_sec, metrics["primary_receipt"]
        label, score = metrics["primary_quality_label"], metrics["y_primary"]
    _check(receipt is None or 0 <= receipt["decision_time_sec"] <= BUDGET + 1e-9,
           "Receipt outside service clock")
    _check(score == (receipt["decision_time_sec"] if label == "GOOD" else BUDGET),
           "First-receipt score mismatch")
    mask = np.asarray([lb, ub], dtype=np.uint8).tobytes()
    return dict(source_reused=source, mask_sha256=hashlib.sha256(mask).hexdigest(),
                n_fixed_binaries=int(count), witness_retained=_retained(np, y, lb, ub),
                primary_receipt=receipt, primary_quality_label=label, y_primary=score,
                overhead_sec=overhead, wall_sec=wall)


def run(i: int, base: Path) -> dict:
    """Run one scheduled block using the absolute path of the resident cluster root."""
    family, a, idx, target = _index(i)
    _check(base.is_absolute(), "Expected absolute cluster root")
    from experiments import run_optionc_study2_confirmation as frozen
    from src.stalactite.mcnf_localization import EPS_FP

    _check(frozen._get_code_sha256() == CODE_SHA and frozen.PREREG_STAGE3_TIME_LIMIT == BUDGET,
           "Frozen code or service budget mismatch")
    b, fields, inputs = _packet(i)
    block = frozen.build_confirmation_manifest(family)["eval_blocks"][idx]
    item = block["target_item"]
    _check((block["block_index"], block["archive_id"], item["role"], item["split"],
            item["item_index"], item["seed"]) == (idx, a, "target", "test_id", target, b["seed"]),
           "Canonical block identity mismatch")
    # Authenticate exact bytes before unpickling. No access to resident stage 3.
    ref, bundle = [pickle.loads(_read(base / name, sha)) for name, sha in inputs]
    frozen._assert_reference_identity(ref, family, item)
    _check(ref["item"] == item and ref["l_ref"] == b["l_ref"] and ref["u_ref"] == b["u_ref"],
           "Reference mismatch")
    _check(bundle["family"] == family and bundle["archive_id"] == a, "Archive mismatch")
    thresholds = _thresholds(frozen, EPS_FP, bundle)
    inst = frozen.make_inst(family, item)
    result = _serve(frozen, inst, bundle, thresholds, ref["cold_trace"].y_final, b, fields)
    result.update(i=i, family=family, archive_id=a, block_index=idx, item_index=target,
                  seed=item["seed"], gamma_witness=thresholds[0], gamma_optset=thresholds[1],
                  gamma_grid=thresholds[2], l_ref=b["l_ref"], u_ref=b["u_ref"],
                  source_block_sha256=b["sha256"], reference_sha256=inputs[0][1],
                  archive_sha256=inputs[1][1])
    json.dumps(result, allow_nan=False)
    return result
