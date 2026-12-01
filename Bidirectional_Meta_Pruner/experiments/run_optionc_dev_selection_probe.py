#!/usr/bin/env python3
"""Dev-Only Bounded Selection Probe (GPT-6 Pro P1-3) on Existing Dev Archives.

Strictly reuses EXISTING Stage-1 dev pickles (ZERO confirmation seeds touched):
  - mmcn_p1: /home/zhengliang01/scheduleurm_work/BMP_paper2_cluster/optionc_mmcn_dev_v1 (seeds 30900000..30900499)
  - mcnf_b:  /home/zhengliang01/scheduleurm_work/BMP_paper2_cluster/optionc_dev_micro_v1 (seeds 30700000..30700499)

Evaluates all 14 arms under the 100% REPAIRED P0-1/P0-2/P0-3/P1-1/P1-2 pipeline:
  - Full-domain deterministic: Cold-Start, Nearest-Context
  - Zero-archive LP heuristics (5): LP-Thresh-1e-4, LP-Thresh-0.01, LP-Thresh-0.05, LP-Thresh-0.10, LP-ReducedCost
  - Repaired P0-1/P0-2/P0-3 CS Early Stopping (4): CS-Cold, CS-WarmNN, CS-WarmLPRound, CS-WarmLocPred
  - Matched Localization (3): Coord-Loc-Equiv, Coord-Loc-EB, Coord+LR-Loc-EB

Selects:
  1. Strongest single-instance zero-archive LP heuristic (by ID Y_primary, breaking ties by BAD+AMBIG rate).
  2. Strongest warm-start policy for CS-EarlyStop-Warm (by ID Y_primary).
  3. Verifies exact matched separation Coord-Loc-Equiv vs Coord-Loc-EB vs Coord+LR-Loc-EB.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import pickle
import socket
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.benchmarks.optionc_loose_lp_families import (
    MCNFInstance,
    generate_mcnf_instance,
    generate_mmcn_instance,
    mcnf_context_vector,
)
from src.stalactite.calibration import required_eps_r_for_stat_quality
from src.stalactite.mcnf_localization import (
    calibrate_mcnf_localization,
    cuts_contain_binary,
    export_mcnf_cuts,
    extract_mcnf_predecision_features,
    train_mcnf_localization_model,
)
from src.baselines.conformal_early_stopping import (
    calibrate_clarke_stellato_from_monitored_runs,
    fit_clarke_stellato_predictor,
    lb_rel_gap_to_highs_gap,
    record_mcnf_solver_trace,
    run_clarke_stellato_online,
)
from src.baselines.study2_audit import (
    clopper_pearson_ci,
    compute_lp_reduced_cost_bounds,
    compute_lp_threshold_bounds,
    evaluate_arm_trace_atomic,
    warm_start_loc_pred,
    warm_start_lp_round,
    warm_start_nn3,
)

R_CUT = 0.01
R_TARGET = 0.02
DELTA_CUT = 0.05
EPS_R_TARGET = required_eps_r_for_stat_quality(R_TARGET, R_CUT)
HIGHS_DET_2PCT_GAP = lb_rel_gap_to_highs_gap(R_TARGET, margin=1e-6)

ALL_PROBE_ARMS: Tuple[str, ...] = (
    "Cold-Start",
    "Nearest-Context",
    "LP-Thresh-1e-4",
    "LP-Thresh-0.01",
    "LP-Thresh-0.05",
    "LP-Thresh-0.10",
    "LP-ReducedCost",
    "CS-Cold",
    "CS-WarmNN",
    "CS-WarmLPRound",
    "CS-WarmLocPred",
    "Coord-Loc-Equiv",
    "Coord-Loc-EB",
    "Coord+LR-Loc-EB",
)


def make_dev_inst(family: str, item: Dict[str, Any]) -> MCNFInstance:
    if family == "mmcn_p1":
        return generate_mmcn_instance(
            seed=int(item["seed"]),
            n_hubs=5,
            n_spokes=13,
            n_direct_express=38,
            n_comm=38,
            fixed_ratio=9.5,
            cap_tightness=2.25,
            instance_id=str(item["instance_id"]),
            ood_mode=item.get("ood_mode"),
        )
    return generate_mcnf_instance(
        seed=int(item["seed"]),
        n_nodes=15,
        n_arcs=60,
        n_comm=26,
        fixed_ratio=12.0,
        cap_tightness=2.4,
        instance_id=str(item["instance_id"]),
        ood_mode=item.get("ood_mode"),
    )


def _run_trn_warm_one(args: Tuple[str, Dict[str, Any], str, Dict[str, Any], float]) -> Tuple[int, str, Any]:
    family, item, mode, helper, cap_sec = args
    inst = make_dev_inst(family, item)
    arm_t0 = time.monotonic()
    deadline = arm_t0 + float(cap_sec)
    if mode == "nn3":
        ws_col, ws_u, ws_wall = warm_start_nn3(
            inst,
            helper["trn_ctx_z"],
            helper["trn_ctx_mu"],
            helper["trn_ctx_sd"],
            helper["trn_ys"],
            k_nn=3,
            exclude_idx=int(item["local_idx"]),
            deadline_monotonic=deadline,
        )
    elif mode == "lpround":
        feats = extract_mcnf_predecision_features(inst, deadline_monotonic=deadline)
        ws_col, ws_u, ws_wall = warm_start_lp_round(inst, feats.y_lp, deadline_monotonic=deadline)
        ws_wall += feats.total_wall_sec
    elif mode == "locpred":
        feats = extract_mcnf_predecision_features(inst, deadline_monotonic=deadline)
        pred = helper["loc_bb"].predict(feats)
        ws_col, ws_u, ws_wall = warm_start_loc_pred(inst, pred.p_arc, deadline_monotonic=deadline)
        ws_wall += feats.total_wall_sec
    else:
        raise ValueError(mode)

    tr = record_mcnf_solver_trace(
        inst,
        time_limit=float(cap_sec),
        mip_rel_gap=1e-4,
        warm_start_col_value=ws_col,
        warm_start_overhead_sec=ws_wall,
        dt=0.25,
        arm_start_monotonic=arm_t0,
        initial_incumbent_u=ws_u,
    )
    return int(item["local_idx"]), mode, tr


def _run_cal_monitored_one(args: Tuple[str, Dict[str, Any], float, str, Dict[str, Any], float]) -> Tuple[int, str, Dict[str, Any]]:
    family, item, l_ref, mode, bundle, cal_cap = args
    inst = make_dev_inst(family, item)
    arm_t0 = time.monotonic()
    deadline = arm_t0 + float(cal_cap)
    feats = extract_mcnf_predecision_features(inst, deadline_monotonic=deadline)
    ws_col: Optional[np.ndarray] = None
    ws_u: Optional[float] = None
    ws_wall = 0.0
    if mode == "cold":
        cs_base = bundle["cs_cold_base"]
    elif mode == "nn3":
        ws_col, ws_u, ws_wall = warm_start_nn3(
            inst,
            bundle["trn_ctx_z"],
            bundle["trn_ctx_mu"],
            bundle["trn_ctx_sd"],
            bundle["trn_ys"],
            k_nn=3,
            deadline_monotonic=deadline,
        )
        cs_base = bundle["cs_nn3_base"]
    elif mode == "lpround":
        ws_col, ws_u, ws_wall = warm_start_lp_round(inst, feats.y_lp, deadline_monotonic=deadline)
        cs_base = bundle["cs_lpround_base"]
    elif mode == "locpred":
        pred = bundle["loc_bb"].predict(feats)
        ws_col, ws_u, ws_wall = warm_start_loc_pred(inst, pred.p_arc, deadline_monotonic=deadline)
        cs_base = bundle["cs_locpred_base"]
    else:
        raise ValueError(mode)

    res = run_clarke_stellato_online(
        inst,
        cs_model=cs_base,
        z_lp=feats.z_lp,
        context_summary=feats.global_features,
        budget_sec=float(cal_cap),
        warm_start_col_value=ws_col,
        warm_start_overhead_sec=ws_wall,
        arm_start_monotonic=arm_t0,
        initial_incumbent_u=ws_u,
        enable_statistical_stop=False,
        cal_stop_l_ref=float(l_ref),
    )
    return int(item["local_idx"]), mode, res


def _eval_target_one(args: Tuple[str, Dict[str, Any], Dict[str, Any], Dict[str, Any], float]) -> Dict[str, Any]:
    family, ref_rec, bundle, item, budget_sec = args
    t_blk0 = time.monotonic()
    inst = make_dev_inst(family, item)
    u_ref = float(ref_rec["u_ref"])
    l_ref = float(ref_rec["l_ref"])
    y_ref = ref_rec["cold_trace"].y_final

    rng = np.random.default_rng(int(item["seed"]) * 17 + 4242)
    arm_order = rng.permutation(list(ALL_PROBE_ARMS)).tolist()
    arms_out: Dict[str, Any] = {}

    for arm in arm_order:
        arm_t0 = time.monotonic()
        deadline = arm_t0 + float(budget_sec)

        if arm == "Cold-Start":
            tr = record_mcnf_solver_trace(
                inst, time_limit=budget_sec, mip_rel_gap=HIGHS_DET_2PCT_GAP, dt=0.25, arm_start_monotonic=arm_t0
            )
            m = evaluate_arm_trace_atomic(
                tr.incumbent_events, tr.bound_events, u_ref, l_ref, R_TARGET, R_TARGET, False, budget_sec=budget_sec
            )
            m["overhead_sec"] = 0.0
            m["wall_sec"] = tr.wall_sec
            arms_out[arm] = m

        elif arm == "Nearest-Context":
            ws_col, ws_u, ws_wall = warm_start_nn3(
                inst, bundle["trn_ctx_z"], bundle["trn_ctx_mu"], bundle["trn_ctx_sd"], bundle["trn_ys"],
                k_nn=3, deadline_monotonic=deadline,
            )
            tr = record_mcnf_solver_trace(
                inst, time_limit=budget_sec, mip_rel_gap=HIGHS_DET_2PCT_GAP,
                warm_start_col_value=ws_col, warm_start_overhead_sec=ws_wall,
                dt=0.25, arm_start_monotonic=arm_t0, initial_incumbent_u=ws_u,
            )
            m = evaluate_arm_trace_atomic(
                tr.incumbent_events, tr.bound_events, u_ref, l_ref, R_TARGET, R_TARGET, False, budget_sec=budget_sec
            )
            m["overhead_sec"] = ws_wall
            m["wall_sec"] = tr.wall_sec
            arms_out[arm] = m

        elif arm.startswith("LP-Thresh-"):
            theta = float(arm.replace("LP-Thresh-", ""))
            bnds, ov, n_fix = compute_lp_threshold_bounds(inst, theta=theta, deadline_monotonic=deadline)
            if bnds is None:
                m = evaluate_arm_trace_atomic([], [], u_ref, l_ref, R_TARGET, EPS_R_TARGET, True, "uncalibrated_lp_claim", budget_sec=budget_sec)
                m["overhead_sec"] = ov
                m["wall_sec"] = time.monotonic() - arm_t0
                m["n_fixed_binaries"] = 0
                m["witness_retained"] = False
            else:
                tr = record_mcnf_solver_trace(
                    inst, time_limit=budget_sec, mip_rel_gap=EPS_R_TARGET - 1e-6,
                    bin_lb_ub=bnds, dt=0.25, arm_start_monotonic=arm_t0,
                )
                m = evaluate_arm_trace_atomic(
                    tr.incumbent_events, tr.bound_events, u_ref, l_ref, R_TARGET, EPS_R_TARGET,
                    True, "uncalibrated_lp_claim", budget_sec=budget_sec,
                )
                m["overhead_sec"] = ov
                m["wall_sec"] = tr.wall_sec
                m["n_fixed_binaries"] = int(n_fix)
                m["witness_retained"] = bool(y_ref is not None and np.all(np.round(y_ref) <= bnds[1] + 1e-6))
            arms_out[arm] = m

        elif arm == "LP-ReducedCost":
            bnds, ws_col, ws_u, ov, n_fix = compute_lp_reduced_cost_bounds(inst, deadline_monotonic=deadline)
            if bnds is None:
                m = evaluate_arm_trace_atomic([], [], u_ref, l_ref, R_TARGET, R_TARGET, False, budget_sec=budget_sec)
                m["overhead_sec"] = ov
                m["wall_sec"] = time.monotonic() - arm_t0
                m["n_fixed_binaries"] = 0
                m["witness_retained"] = True
            else:
                # Exact deterministic reduced-cost fixing preserves global optimum -> valid deterministic global cert!
                tr = record_mcnf_solver_trace(
                    inst, time_limit=budget_sec, mip_rel_gap=HIGHS_DET_2PCT_GAP,
                    bin_lb_ub=bnds, warm_start_col_value=ws_col, warm_start_overhead_sec=ov,
                    dt=0.25, arm_start_monotonic=arm_t0, initial_incumbent_u=ws_u,
                )
                m = evaluate_arm_trace_atomic(
                    tr.incumbent_events, tr.bound_events, u_ref, l_ref, R_TARGET, R_TARGET, False, budget_sec=budget_sec
                )
                m["overhead_sec"] = ov
                m["wall_sec"] = tr.wall_sec
                m["n_fixed_binaries"] = int(n_fix)
                m["witness_retained"] = bool(
                    y_ref is not None and np.all(np.round(y_ref) >= bnds[0] - 1e-6) and np.all(np.round(y_ref) <= bnds[1] + 1e-6)
                )
            arms_out[arm] = m

        elif arm in ("CS-Cold", "CS-WarmNN", "CS-WarmLPRound", "CS-WarmLocPred"):
            try:
                feats = extract_mcnf_predecision_features(inst, deadline_monotonic=deadline)
            except TimeoutError:
                m = evaluate_arm_trace_atomic([], [], u_ref, l_ref, R_TARGET, R_TARGET, False, budget_sec=budget_sec)
                m["overhead_sec"] = time.monotonic() - arm_t0
                m["wall_sec"] = m["overhead_sec"]
                m["stop_reason"] = "budget_exhausted_before_solve"
                arms_out[arm] = m
                continue
            ws_col, ws_u, ws_wall = None, None, 0.0
            if arm == "CS-Cold":
                cs_m = bundle["cs_cold"]
            elif arm == "CS-WarmNN":
                ws_col, ws_u, ws_wall = warm_start_nn3(
                    inst, bundle["trn_ctx_z"], bundle["trn_ctx_mu"], bundle["trn_ctx_sd"], bundle["trn_ys"],
                    k_nn=3, deadline_monotonic=deadline,
                )
                cs_m = bundle["cs_nn3"]
            elif arm == "CS-WarmLPRound":
                ws_col, ws_u, ws_wall = warm_start_lp_round(inst, feats.y_lp, deadline_monotonic=deadline)
                cs_m = bundle["cs_lpround"]
            else:
                pred = bundle["loc_bb"].predict(feats)
                ws_col, ws_u, ws_wall = warm_start_loc_pred(inst, pred.p_arc, deadline_monotonic=deadline)
                cs_m = bundle["cs_locpred"]

            res_cs = run_clarke_stellato_online(
                inst,
                cs_model=cs_m,
                z_lp=feats.z_lp,
                context_summary=feats.global_features,
                budget_sec=budget_sec,
                warm_start_col_value=ws_col,
                warm_start_overhead_sec=ws_wall,
                arm_start_monotonic=arm_t0,
                initial_incumbent_u=ws_u,
                enable_statistical_stop=True,
            )
            m = evaluate_arm_trace_atomic(
                res_cs["incumbent_events"],
                res_cs["bound_events"],
                u_ref,
                l_ref,
                R_TARGET,
                R_TARGET,
                False,
                primary_receipt_override=res_cs["primary_receipt"],
                all_receipts_override=res_cs["receipts"],
                budget_sec=budget_sec,
            )
            m["stop_reason"] = res_cs["stop_reason"]
            m["overhead_sec"] = feats.total_wall_sec + ws_wall + res_cs["lstm_overhead_sec"]
            m["wall_sec"] = res_cs["total_wall_sec"]
            arms_out[arm] = m

        elif arm in ("Coord-Loc-Equiv", "Coord-Loc-EB", "Coord+LR-Loc-EB"):
            try:
                feats = extract_mcnf_predecision_features(inst, deadline_monotonic=deadline)
            except TimeoutError:
                m = evaluate_arm_trace_atomic([], [], u_ref, l_ref, R_TARGET, EPS_R_TARGET, True, budget_sec=budget_sec)
                m["overhead_sec"] = time.monotonic() - arm_t0
                m["wall_sec"] = m["overhead_sec"]
                arms_out[arm] = m
                continue
            if arm == "Coord-Loc-Equiv":
                model, spec = bundle["loc_equiv"], bundle["spec_equiv"]
            elif arm == "Coord-Loc-EB":
                model, spec = bundle["loc_bb"], bundle["spec_coord_eb"]
            else:
                model, spec = bundle["loc_bb"], bundle["spec_coord_lr_eb"]
            pred = model.predict(feats)
            cuts = export_mcnf_cuts(pred, feats, spec)
            ov = time.monotonic() - arm_t0
            tr = record_mcnf_solver_trace(
                inst, time_limit=budget_sec, mip_rel_gap=EPS_R_TARGET - 1e-6,
                bin_lb_ub=(cuts.bin_lb, cuts.bin_ub),
                extra_aggregate_rows=cuts.extra_aggregate_rows,
                extra_weighted_rows=cuts.extra_weighted_rows,
                dt=0.25, arm_start_monotonic=arm_t0,
            )
            m = evaluate_arm_trace_atomic(
                tr.incumbent_events, tr.bound_events, u_ref, l_ref, R_TARGET, EPS_R_TARGET,
                True, "restricted_conformal", budget_sec=budget_sec,
            )
            m["overhead_sec"] = ov
            m["wall_sec"] = tr.wall_sec
            m["n_fixed_binaries"] = int(cuts.n_fixed_binaries)
            m["chernoff_log2_card"] = float(cuts.chernoff_log2_card_bound)
            m["witness_retained"] = bool(y_ref is not None and cuts_contain_binary(cuts, y_ref))
            arms_out[arm] = m

    return {
        "item": item,
        "u_ref": u_ref,
        "l_ref": l_ref,
        "arms": arms_out,
        "wall_sec": float(time.monotonic() - t_blk0),
    }


def run_probe(family: str, existing_dev_dir: Path, out_json: Path, workers: int, budget_sec: float = 30.0) -> None:
    t_all0 = time.monotonic()
    s1_dir = existing_dev_dir / "stage1"
    s1_files = sorted(s1_dir.glob("item_*.pkl"))
    recs = [pickle.load(p.open("rb")) for p in s1_files]
    trn_recs = [r for r in recs if r["item"]["split"] == "trn"]
    cal_recs = [r for r in recs if r["item"]["split"] == "cal"]
    tgt_recs = [r for r in recs if r["item"]["split"].startswith("test_")]
    trn_recs.sort(key=lambda r: int(r["item"]["local_idx"]))
    cal_recs.sort(key=lambda r: int(r["item"]["local_idx"]))

    # 1. Fit localization models strictly on trn
    trn_feats = [r["feats"] for r in trn_recs]
    trn_ys = [r["cold_trace"].y_final for r in trn_recs]
    cal_feats = [r["feats"] for r in cal_recs]
    cal_ys = [r["cold_trace"].y_final for r in cal_recs]
    cal_w_ok = [bool(r["verified_1pct"]) for r in cal_recs]

    loc_equiv = train_mcnf_localization_model(trn_feats, trn_ys, seed=101, include_backbone_prior=False)
    loc_bb = train_mcnf_localization_model(trn_feats, trn_ys, seed=202, include_backbone_prior=True)
    spec_equiv = calibrate_mcnf_localization(loc_equiv, cal_feats, cal_ys, cal_w_ok, variant="coord_only", delta_cut=DELTA_CUT, r_cut=R_CUT)
    spec_coord_eb = calibrate_mcnf_localization(loc_bb, cal_feats, cal_ys, cal_w_ok, variant="coord_only", delta_cut=DELTA_CUT, r_cut=R_CUT)
    spec_coord_lr_eb = calibrate_mcnf_localization(loc_bb, cal_feats, cal_ys, cal_w_ok, variant="coord_lr", delta_cut=DELTA_CUT, r_cut=R_CUT)
    print(f"[PROBE:{family}] Loc fit done: equiv_acc={loc_equiv.oof_diagnostics['oof_arc_accuracy']:.4f}, eb_acc={loc_bb.oof_diagnostics['oof_arc_accuracy']:.4f}", flush=True)

    # Retrieval context index strictly from trn
    trn_ctx_raw = np.vstack([mcnf_context_vector(make_dev_inst(family, r["item"])) for r in trn_recs])
    trn_ctx_mu = np.mean(trn_ctx_raw, axis=0)
    trn_ctx_sd = np.maximum(np.std(trn_ctx_raw, axis=0), 1e-6)
    trn_ctx_z = (trn_ctx_raw - trn_ctx_mu) / trn_ctx_sd

    helper = {
        "trn_ctx_z": trn_ctx_z,
        "trn_ctx_mu": trn_ctx_mu,
        "trn_ctx_sd": trn_ctx_sd,
        "trn_ys": trn_ys,
        "loc_bb": loc_bb,
    }

    # 2. Collect trn warm traces for all 3 warm policies in parallel (90s cap)
    t_w0 = time.monotonic()
    warm_jobs = []
    for mode in ("nn3", "lpround", "locpred"):
        for r in trn_recs:
            warm_jobs.append((family, r["item"], mode, helper, 90.0))
    trn_warm: Dict[str, List[Any]] = {m: [None] * len(trn_recs) for m in ("nn3", "lpround", "locpred")}
    with ProcessPoolExecutor(max_workers=min(int(workers), len(warm_jobs))) as ex:
        for lidx, mode, tr in ex.map(_run_trn_warm_one, warm_jobs):
            trn_warm[mode][lidx] = tr
    warm_wall = time.monotonic() - t_w0
    print(f"[PROBE:{family}] trn_warm done in {warm_wall:.1f}s", flush=True)

    # 3. Fit frozen uncalibrated LSTM predictors strictly on trn (4 models)
    t_f0 = time.monotonic()
    trn_z_lp = [float(r["feats"].z_lp) for r in trn_recs]
    trn_u_ref = [float(r["u_ref"]) for r in trn_recs]
    trn_gctx = [r["feats"].global_features for r in trn_recs]
    cs_cold_base = fit_clarke_stellato_predictor(
        [r["cold_trace"] for r in trn_recs], trn_z_lp, trn_u_ref, trn_gctx, epsilon=R_TARGET, alpha=DELTA_CUT, seed=11
    )
    cs_nn3_base = fit_clarke_stellato_predictor(
        trn_warm["nn3"], trn_z_lp, trn_u_ref, trn_gctx, epsilon=R_TARGET, alpha=DELTA_CUT, seed=22
    )
    cs_lpround_base = fit_clarke_stellato_predictor(
        trn_warm["lpround"], trn_z_lp, trn_u_ref, trn_gctx, epsilon=R_TARGET, alpha=DELTA_CUT, seed=33
    )
    cs_locpred_base = fit_clarke_stellato_predictor(
        trn_warm["locpred"], trn_z_lp, trn_u_ref, trn_gctx, epsilon=R_TARGET, alpha=DELTA_CUT, seed=44
    )
    fit_wall = time.monotonic() - t_f0

    bundle: Dict[str, Any] = {
        "loc_equiv": loc_equiv,
        "loc_bb": loc_bb,
        "spec_equiv": spec_equiv,
        "spec_coord_eb": spec_coord_eb,
        "spec_coord_lr_eb": spec_coord_lr_eb,
        "trn_ctx_z": trn_ctx_z,
        "trn_ctx_mu": trn_ctx_mu,
        "trn_ctx_sd": trn_ctx_sd,
        "trn_ys": trn_ys,
        "cs_cold_base": cs_cold_base,
        "cs_nn3_base": cs_nn3_base,
        "cs_lpround_base": cs_lpround_base,
        "cs_locpred_base": cs_locpred_base,
    }

    # 4. P0-2 SHARED MONITORED CALIBRATION on 60 cal instances (120s cap, stops at conservative 2% discovery)
    t_c0 = time.monotonic()
    cal_jobs = []
    for mode in ("cold", "nn3", "lpround", "locpred"):
        for r in cal_recs:
            cal_jobs.append((family, r["item"], float(r["l_ref"]), mode, bundle, 120.0))
    cal_runs: Dict[str, List[Any]] = {m: [None] * len(cal_recs) for m in ("cold", "nn3", "lpround", "locpred")}
    with ProcessPoolExecutor(max_workers=min(int(workers), len(cal_jobs))) as ex:
        for lidx, mode, res in ex.map(_run_cal_monitored_one, cal_jobs):
            cal_runs[mode][lidx] = res
    cal_wall = time.monotonic() - t_c0
    print(f"[PROBE:{family}] cal_monitored done in {cal_wall:.1f}s", flush=True)

    cal_l_ref = [float(r["l_ref"]) for r in cal_recs]
    bundle["cs_cold"] = calibrate_clarke_stellato_from_monitored_runs(cs_cold_base, cal_runs["cold"], cal_l_ref, alpha=DELTA_CUT)
    bundle["cs_nn3"] = calibrate_clarke_stellato_from_monitored_runs(cs_nn3_base, cal_runs["nn3"], cal_l_ref, alpha=DELTA_CUT)
    bundle["cs_lpround"] = calibrate_clarke_stellato_from_monitored_runs(cs_lpround_base, cal_runs["lpround"], cal_l_ref, alpha=DELTA_CUT)
    bundle["cs_locpred"] = calibrate_clarke_stellato_from_monitored_runs(cs_locpred_base, cal_runs["locpred"], cal_l_ref, alpha=DELTA_CUT)

    # 5. Head-to-head randomized online evaluation on all 48 dev targets
    t_e0 = time.monotonic()
    eval_jobs = [(family, r, bundle, r["item"], budget_sec) for r in tgt_recs]
    eval_res: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=min(int(workers), len(eval_jobs))) as ex:
        for res in ex.map(_eval_target_one, eval_jobs):
            eval_res.append(res)
    eval_wall = time.monotonic() - t_e0

    # Aggregate compact summary with exact GOOD / BAD / AMBIGUOUS & Y_primary / Y_opt / Y_raw
    by_split: Dict[str, Any] = {}
    splits = sorted(set(e["item"]["split"] for e in eval_res))
    for sp in splits:
        sub = [e for e in eval_res if e["item"]["split"] == sp]
        n = len(sub)
        arm_sum: Dict[str, Any] = {}
        for arm in ALL_PROBE_ARMS:
            yp = [e["arms"][arm]["y_primary"] for e in sub]
            yo = [e["arms"][arm]["y_opt"] for e in sub]
            yr = [e["arms"][arm]["y_raw"] for e in sub]
            td_l = [min(e["arms"][arm]["t_disc_lref"], budget_sec) for e in sub]
            td_u = [min(e["arms"][arm]["t_disc_uref"], budget_sec) for e in sub]
            b30 = [e["arms"][arm]["snapshots"]["B30"] for e in sub]
            b10 = [e["arms"][arm]["snapshots"]["B10"] for e in sub]
            n_good = int(sum(1 for x in b30 if x["delivered_good"]))
            n_bad = int(sum(1 for x in b30 if x["false_cert_bad"]))
            n_ambig = int(sum(1 for x in b30 if x["false_cert_ambig"]))
            n_cert = int(sum(1 for x in b30 if x["certified"]))
            cp_bad = clopper_pearson_ci(n_bad, n)
            cp_ba = clopper_pearson_ci(n_bad + n_ambig, n)
            row = {
                "n": n,
                "y_primary_mean_s": float(np.mean(yp)),
                "y_opt_mean_s": float(np.mean(yo)),
                "y_raw_mean_s": float(np.mean(yr)),
                "t_disc_lref_mean_s": float(np.mean(td_l)),
                "t_disc_uref_mean_s": float(np.mean(td_u)),
                "n_cert_30": n_cert,
                "n_good_30": n_good,
                "n_bad_30": n_bad,
                "n_ambig_30": n_ambig,
                "cp95_bad": [float(cp_bad[0]), float(cp_bad[1])],
                "cp95_bad_or_ambig": [float(cp_ba[0]), float(cp_ba[1])],
                "d10_good_rate": float(np.mean([x["delivered_good"] for x in b10])),
                "d30_good_rate": float(n_good / n),
                "gap10_over_lref_mean_pct": float(100.0 * np.mean([min(x["gap_over_lref"], 5.0) for x in b10])),
                "overhead_mean_s": float(np.mean([e["arms"][arm]["overhead_sec"] for e in sub])),
            }
            if "n_fixed_binaries" in sub[0]["arms"][arm]:
                row["fixed_bin_mean"] = float(np.mean([e["arms"][arm]["n_fixed_binaries"] for e in sub]))
            if "witness_retained" in sub[0]["arms"][arm]:
                row["witness_retained_rate"] = float(np.mean([e["arms"][arm]["witness_retained"] for e in sub]))
            arm_sum[arm] = row
        by_split[sp] = {"n": n, "arms": arm_sum}

    total_wall = time.monotonic() - t_all0
    summary = {
        "family": family,
        "existing_dev_dir": str(existing_dev_dir),
        "node": socket.gethostname(),
        "workers": int(workers),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "stage_wall_sec": {
            "trn_warm": float(warm_wall),
            "lstm_fit": float(fit_wall),
            "cal_monitored": float(cal_wall),
            "target_eval": float(eval_wall),
            "total": float(total_wall),
        },
        "cal_monitored_item_wall_mean_s": {
            m: float(np.mean([r["total_wall_sec"] for r in cal_runs[m]])) for m in ("cold", "nn3", "lpround", "locpred")
        },
        "cs_kappas": {
            "CS-Cold": float(bundle["cs_cold"].kappa),
            "CS-WarmNN": float(bundle["cs_nn3"].kappa),
            "CS-WarmLPRound": float(bundle["cs_lpround"].kappa),
            "CS-WarmLocPred": float(bundle["cs_locpred"].kappa),
        },
        "cs_cal_n_zero_scores": {
            "CS-Cold": int(sum(1 for z in bundle["cs_cold"].cal_z_values if z <= 0.0)),
            "CS-WarmNN": int(sum(1 for z in bundle["cs_nn3"].cal_z_values if z <= 0.0)),
            "CS-WarmLPRound": int(sum(1 for z in bundle["cs_lpround"].cal_z_values if z <= 0.0)),
            "CS-WarmLocPred": int(sum(1 for z in bundle["cs_locpred"].cal_z_values if z <= 0.0)),
        },
        "loc_diagnostics": {
            "equiv_oof_acc": float(loc_equiv.oof_diagnostics["oof_arc_accuracy"]),
            "eb_oof_acc": float(loc_bb.oof_diagnostics["oof_arc_accuracy"]),
            "q_equiv": float(spec_equiv.q_hat),
            "q_coord_eb": float(spec_coord_eb.q_hat),
            "q_coord_lr_eb": float(spec_coord_lr_eb.q_hat),
        },
        "by_split": by_split,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_json} (total_wall={total_wall:.1f}s)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--family", choices=["mmcn_p1", "mcnf_b"], required=True)
    p.add_argument("--existing-dev-dir", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--budget-sec", type=float, default=30.0)
    args = p.parse_args()
    run_probe(args.family, args.existing_dev_dir, args.out_json, args.workers, args.budget_sec)


if __name__ == "__main__":
    main()
