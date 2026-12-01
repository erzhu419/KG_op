#!/usr/bin/env python3
"""Option C Study 2 — Dev Sanity Micro-Test on MCNF_B_15n_60e_26k_fr12_ct2p4 (<= 3.5 core-hours).

Clean 4-stage pipeline on disjoint dev seeds (30700000..30700499, never reused in confirmation):
  - 60 training tasks (ID)
  - 60 calibration tasks (ID, exact same n_cal=60 -> k=58 at delta=0.05 as confirmation)
  - 24 fresh ID test targets
  - 12 fresh OOD demand_shift targets
  - 12 fresh OOD cost_shift targets

Stages:
  1. stage1-ref   : 168 offline single-threaded reference solves (150s limit) + predecision features
  2. stage1b-warm : 120 archive NN-warm-started traces (90s limit) for faithful CS-EarlyStop (Warm-NN)
  3. stage2-fit   : Fit equivariant MCNF localization model + calibrate 5 geometries + train/calibrate
                    CS-EarlyStop (Cold) and CS-EarlyStop (Warm-NN) on node002
  4. stage3-eval  : Randomized single-threaded head-to-head online evaluation of all 11 arms on 48 targets
  5. aggregate    : Zero-recompute compact summary JSON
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
    build_mcnf_highs,
    generate_mcnf_instance,
    mcnf_context_vector,
    solve_lp_value,
)
from src.stalactite.calibration import required_eps_r_for_stat_quality
from src.stalactite.mcnf_localization import (
    MCNFCalibratedSpec,
    MCNFLocalizationModel,
    MCNFPredecisionFeatures,
    calibrate_mcnf_localization,
    cuts_contain_binary,
    export_mcnf_cuts,
    extract_mcnf_predecision_features,
    train_mcnf_localization_model,
)
from src.baselines.conformal_early_stopping import (
    ClarkeStellatoModel,
    SolverTrace,
    record_mcnf_solver_trace,
    run_clarke_stellato_online,
    train_and_calibrate_clarke_stellato,
)

# Locked Regime-III FC-MCNF operating point from Gate-0B
MCNF_CFG = {
    "grid_id": "MCNF_B_15n_60e_26k_fr12_ct2p4",
    "n_nodes": 15,
    "n_arcs": 60,
    "n_comm": 26,
    "fixed_ratio": 12.0,
    "cap_tightness": 2.4,
}

R_CUT = 0.01
R_TARGET = 0.02
DELTA_CUT = 0.05
EPS_R_TARGET = required_eps_r_for_stat_quality(R_TARGET, R_CUT)  # 1/102 = 0.00980392...
BUDGET_GRID = (5.0, 10.0, 15.0, 20.0, 30.0)


def build_dev_manifest() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    idx = 0
    specs = [
        ("trn", None, 60, 30700000),
        ("cal", None, 60, 30700100),
        ("test_id", None, 24, 30700200),
        ("test_ood_dem", "demand_shift", 12, 30700300),
        ("test_ood_cost", "cost_shift", 12, 30700400),
    ]
    for split, ood_mode, count, seed_base in specs:
        for k in range(count):
            items.append(
                {
                    "item_index": idx,
                    "split": split,
                    "ood_mode": ood_mode,
                    "local_idx": k,
                    "seed": int(seed_base) + k,
                    "instance_id": f"dev_{split}_{k:03d}",
                }
            )
            idx += 1
    return items


def make_inst(item: Dict[str, Any]) -> MCNFInstance:
    return generate_mcnf_instance(
        seed=item["seed"],
        n_nodes=MCNF_CFG["n_nodes"],
        n_arcs=MCNF_CFG["n_arcs"],
        n_comm=MCNF_CFG["n_comm"],
        fixed_ratio=MCNF_CFG["fixed_ratio"],
        cap_tightness=MCNF_CFG["cap_tightness"],
        instance_id=item["instance_id"],
        ood_mode=item["ood_mode"],
    )


def _compute_nn3_warm_start(
    inst: MCNFInstance,
    ctx_vec: np.ndarray,
    archive_ctx_z: np.ndarray,
    archive_ctx_mu: np.ndarray,
    archive_ctx_sd: np.ndarray,
    archive_ys: List[np.ndarray],
    exclude_idx: Optional[int] = None,
    k_nn: int = 3,
) -> Tuple[Optional[np.ndarray], float, float]:
    """Metered 3-NN retrieval + fixed-y LP completion returning (best_col_value, best_obj, wall_sec)."""
    t0 = time.monotonic()
    z_q = (ctx_vec - archive_ctx_mu) / archive_ctx_sd
    dists = np.linalg.norm(archive_ctx_z - z_q[None, :], axis=1)
    if exclude_idx is not None and 0 <= exclude_idx < dists.size:
        dists[exclude_idx] = float("inf")
    peers = np.argsort(dists)[:k_nn]
    best_u = float("inf")
    best_col: Optional[np.ndarray] = None
    for pj in peers.tolist():
        y_peer = archive_ys[pj]
        h_fix, _ = build_mcnf_highs(inst, lp_relaxation=True, fixed_y=y_peer)
        u_v, col_v = solve_lp_value(h_fix)
        if math.isfinite(u_v) and u_v < best_u:
            best_u = float(u_v)
            best_col = col_v
    return best_col, best_u, float(time.monotonic() - t0)


# =============================================================================
# Stage 1: Offline Reference Solves & Predecision Features
# =============================================================================

def _stage1_one(item: Dict[str, Any], time_limit: float) -> Dict[str, Any]:
    t0 = time.monotonic()
    inst = make_inst(item)
    feats = extract_mcnf_predecision_features(inst)
    ctx = mcnf_context_vector(inst)
    tr = record_mcnf_solver_trace(inst, time_limit=time_limit, mip_rel_gap=1e-4, dt=0.25)
    u_ref = float(tr.u_final)
    l_ref = float(tr.l_final)
    verified_1pct = bool(
        tr.y_final is not None
        and math.isfinite(u_ref)
        and math.isfinite(l_ref)
        and l_ref > 1e-9
        and (u_ref - l_ref) / l_ref <= R_CUT + 1e-9
    )
    return {
        "item": item,
        "feats": feats,
        "ctx_vec": ctx,
        "cold_trace": tr,
        "u_ref": u_ref,
        "l_ref": l_ref,
        "verified_1pct": verified_1pct,
        "pure_lp_gap": (u_ref - feats.z_lp) / u_ref if (math.isfinite(u_ref) and u_ref > 0) else float("inf"),
        "root_cut_gap": (u_ref - tr.root_bound) / u_ref if (math.isfinite(u_ref) and u_ref > 0 and math.isfinite(tr.root_bound)) else float("inf"),
        "item_wall_sec": float(time.monotonic() - t0),
    }


def run_stage1_ref(work_dir: Path, start_idx: int, end_idx: int, workers: int, shard_id: str, time_limit: float) -> None:
    manifest = build_dev_manifest()
    items = [it for it in manifest if start_idx <= it["item_index"] < end_idx]
    (work_dir / "stage1").mkdir(parents=True, exist_ok=True)
    (work_dir / "receipts").mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    eff_w = max(1, min(int(workers), len(items)))
    sum_w = 0.0
    with ProcessPoolExecutor(max_workers=eff_w) as ex:
        futs = {ex.submit(_stage1_one, it, time_limit): it for it in items}
        for fut in as_completed(futs):
            it = futs[fut]
            res = fut.result()
            sum_w += res["item_wall_sec"]
            with (work_dir / "stage1" / f"item_{it['item_index']:03d}.pkl").open("wb") as f:
                pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
            print(
                f"[S1:{shard_id}] {it['instance_id']} lp={res['pure_lp_gap']*100:.2f}% "
                f"root={res['root_cut_gap']*100:.2f}% ver1%={res['verified_1pct']} wall={res['item_wall_sec']:.1f}s",
                flush=True,
            )
    wall = time.monotonic() - t0
    rec = {
        "stage": "stage1_ref",
        "shard_id": shard_id,
        "node": socket.gethostname(),
        "n_items": len(items),
        "eff_workers": eff_w,
        "wall_sec": wall,
        "sum_item_wall_sec": sum_w,
        "core_hours_eff_workers_wall": eff_w * wall / 3600.0,
        "core_hours_item_wall_sum": sum_w / 3600.0,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    (work_dir / "receipts" / f"s1_{shard_id}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")


# =============================================================================
# Stage 1B: Archive Warm-Started Traces for Faithful CS-EarlyStop (Warm-NN)
# =============================================================================

def _stage1b_one(
    item: Dict[str, Any],
    ctx_vec: np.ndarray,
    trn_ctx_z: np.ndarray,
    trn_ctx_mu: np.ndarray,
    trn_ctx_sd: np.ndarray,
    trn_ys: List[np.ndarray],
    time_limit: float,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    inst = make_inst(item)
    excl = item["local_idx"] if item["split"] == "trn" else None
    ws_col, ws_u, ws_wall = _compute_nn3_warm_start(
        inst, ctx_vec, trn_ctx_z, trn_ctx_mu, trn_ctx_sd, trn_ys, exclude_idx=excl, k_nn=3
    )
    tr = record_mcnf_solver_trace(
        inst,
        time_limit=time_limit,
        mip_rel_gap=1e-4,
        warm_start_col_value=ws_col,
        warm_start_overhead_sec=ws_wall,
        dt=0.25,
    )
    return {
        "item_index": item["item_index"],
        "split": item["split"],
        "warm_trace": tr,
        "ws_u": ws_u,
        "ws_wall": ws_wall,
        "item_wall_sec": float(time.monotonic() - t0),
    }


def run_stage1b_warm(work_dir: Path, start_idx: int, end_idx: int, workers: int, shard_id: str, time_limit: float) -> None:
    manifest = build_dev_manifest()
    arch_items = [it for it in manifest if it["split"] in ("trn", "cal")]
    trn_items = [it for it in manifest if it["split"] == "trn"]

    # Load training archive context + witnesses strictly from trn split
    trn_ctxs = []
    trn_ys = []
    for it in trn_items:
        with (work_dir / "stage1" / f"item_{it['item_index']:03d}.pkl").open("rb") as f:
            d = pickle.load(f)
        trn_ctxs.append(d["ctx_vec"])
        trn_ys.append(np.asarray(d["cold_trace"].y_final, dtype=np.float64))
    trn_ctx_mat = np.vstack(trn_ctxs)
    trn_mu = np.mean(trn_ctx_mat, axis=0)
    trn_sd = np.maximum(np.std(trn_ctx_mat, axis=0), 1e-6)
    trn_z = (trn_ctx_mat - trn_mu) / trn_sd

    sub_items = [it for it in arch_items if start_idx <= it["item_index"] < end_idx]
    (work_dir / "stage1b").mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    eff_w = max(1, min(int(workers), len(sub_items)))
    sum_w = 0.0
    ctx_map = {}
    for it in sub_items:
        with (work_dir / "stage1" / f"item_{it['item_index']:03d}.pkl").open("rb") as f:
            ctx_map[it["item_index"]] = pickle.load(f)["ctx_vec"]

    with ProcessPoolExecutor(max_workers=eff_w) as ex:
        futs = {
            ex.submit(_stage1b_one, it, ctx_map[it["item_index"]], trn_z, trn_mu, trn_sd, trn_ys, time_limit): it
            for it in sub_items
        }
        for fut in as_completed(futs):
            it = futs[fut]
            res = fut.result()
            sum_w += res["item_wall_sec"]
            with (work_dir / "stage1b" / f"warm_{it['item_index']:03d}.pkl").open("wb") as f:
                pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"[S1B:{shard_id}] {it['instance_id']} ws_u={res['ws_u']:.1f} wall={res['item_wall_sec']:.1f}s", flush=True)

    wall = time.monotonic() - t0
    rec = {
        "stage": "stage1b_warm",
        "shard_id": shard_id,
        "node": socket.gethostname(),
        "n_items": len(sub_items),
        "eff_workers": eff_w,
        "wall_sec": wall,
        "sum_item_wall_sec": sum_w,
        "core_hours_eff_workers_wall": eff_w * wall / 3600.0,
        "core_hours_item_wall_sum": sum_w / 3600.0,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    (work_dir / "receipts" / f"s1b_{shard_id}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")


# =============================================================================
# Stage 2: Fit & Calibrate All Models (Runs in ~25s on Single Compute Node)
# =============================================================================

def run_stage2_fit(work_dir: Path) -> None:
    t0 = time.monotonic()
    manifest = build_dev_manifest()
    trn_data, cal_data = [], []
    trn_warm, cal_warm = [], []
    for it in manifest:
        if it["split"] == "trn":
            with (work_dir / "stage1" / f"item_{it['item_index']:03d}.pkl").open("rb") as f:
                trn_data.append(pickle.load(f))
            with (work_dir / "stage1b" / f"warm_{it['item_index']:03d}.pkl").open("rb") as f:
                trn_warm.append(pickle.load(f))
        elif it["split"] == "cal":
            with (work_dir / "stage1" / f"item_{it['item_index']:03d}.pkl").open("rb") as f:
                cal_data.append(pickle.load(f))
            with (work_dir / "stage1b" / f"warm_{it['item_index']:03d}.pkl").open("rb") as f:
                cal_warm.append(pickle.load(f))

    trn_feats = [d["feats"] for d in trn_data]
    trn_ys = [np.asarray(d["cold_trace"].y_final, dtype=np.float64) for d in trn_data]
    cal_feats = [d["feats"] for d in cal_data]
    cal_ys = [d["cold_trace"].y_final for d in cal_data]
    cal_ver = [bool(d["verified_1pct"]) for d in cal_data]

    # 1. Train equivariant MCNF localization model (5-fold task-level OOF)
    loc_model = train_mcnf_localization_model(trn_feats, trn_ys, seed=202612, n_oof_folds=5, hidden=64, epochs=160)

    # 2. Calibrate all 5 localization variants strictly on cal fold (delta_cut=0.05, k=58)
    variants = ("coord_only", "lr_only", "lr_tot", "agg_only", "agg_lr")
    specs: Dict[str, MCNFCalibratedSpec] = {}
    variant_cal_diag: Dict[str, Dict[str, Any]] = {}
    for var in variants:
        sp = calibrate_mcnf_localization(
            loc_model,
            cal_feats=cal_feats,
            cal_witness_ys=cal_ys,
            cal_witness_verified=cal_ver,
            variant=var,
            delta_cut=DELTA_CUT,
            beta_cal=0.05,
            r_cut=R_CUT,
        )
        specs[var] = sp
        # Measure cal-fold fixing, Chernoff log2 cardinality, and post-cut LP lift
        n_fixed_l, chernoff_l, lp_lift_l = [], [], []
        for d_c in cal_data:
            inst_c = make_inst(d_c["item"])
            pred_c = loc_model.predict(d_c["feats"])
            cuts_c = export_mcnf_cuts(pred_c, d_c["feats"], sp)
            n_fixed_l.append(cuts_c.n_fixed_binaries)
            chernoff_l.append(cuts_c.chernoff_log2_card_bound)
            h_lp_cut, _ = build_mcnf_highs(
                inst_c,
                lp_relaxation=True,
                bin_lb_ub=(cuts_c.bin_lb, cuts_c.bin_ub),
                extra_aggregate_rows=cuts_c.extra_aggregate_rows,
                extra_weighted_rows=cuts_c.extra_weighted_rows,
            )
            z_cut, _ = solve_lp_value(h_lp_cut)
            if math.isfinite(z_cut) and math.isfinite(d_c["u_ref"]) and d_c["u_ref"] > 0:
                lp_lift_l.append(100.0 * (z_cut - d_c["feats"].z_lp) / d_c["u_ref"])
        variant_cal_diag[var] = {
            "q_hat": float(sp.q_hat),
            "q_hat_pac": float(sp.pac_result.q_hat),
            "k_order": sp.calibration_result.order_statistic_k,
            "n_cal_verified": int(sum(cal_ver)),
            "cal_mean_fixed_bin": float(np.mean(n_fixed_l)),
            "cal_mean_chernoff_log2_card": float(np.mean(chernoff_l)),
            "cal_mean_lp_lift_pct_of_opt": float(np.mean(lp_lift_l)) if lp_lift_l else 0.0,
        }

    # 3. Train & calibrate faithful Clarke & Stellato (ICML 2026) — Cold & Warm-NN
    cs_cold = train_and_calibrate_clarke_stellato(
        trn_traces=[d["cold_trace"] for d in trn_data],
        trn_z_lp=[d["feats"].z_lp for d in trn_data],
        trn_u_ref=[d["u_ref"] for d in trn_data],
        trn_ctx=[d["feats"].global_features for d in trn_data],
        cal_traces=[d["cold_trace"] for d in cal_data],
        cal_z_lp=[d["feats"].z_lp for d in cal_data],
        cal_l_ref=[d["l_ref"] for d in cal_data],
        cal_ctx=[d["feats"].global_features for d in cal_data],
        epsilon=R_TARGET,
        alpha=DELTA_CUT,
        beta_cal=0.05,
        dt=0.25,
        hidden_size=128,
        epochs=90,
        seed=20261201,
    )

    cs_warm = train_and_calibrate_clarke_stellato(
        trn_traces=[w["warm_trace"] for w in trn_warm],
        trn_z_lp=[d["feats"].z_lp for d in trn_data],
        trn_u_ref=[d["u_ref"] for d in trn_data],
        trn_ctx=[d["feats"].global_features for d in trn_data],
        cal_traces=[w["warm_trace"] for w in cal_warm],
        cal_z_lp=[d["feats"].z_lp for d in cal_data],
        cal_l_ref=[d["l_ref"] for d in cal_data],
        cal_ctx=[d["feats"].global_features for d in cal_data],
        epsilon=R_TARGET,
        alpha=DELTA_CUT,
        beta_cal=0.05,
        dt=0.25,
        hidden_size=128,
        epochs=90,
        seed=20261202,
    )

    # Save archive retrieval index (strictly trn split)
    trn_ctx_mat = np.vstack([d["ctx_vec"] for d in trn_data])
    trn_mu = np.mean(trn_ctx_mat, axis=0)
    trn_sd = np.maximum(np.std(trn_ctx_mat, axis=0), 1e-6)
    trn_z = (trn_ctx_mat - trn_mu) / trn_sd

    bundle = {
        "loc_model": loc_model,
        "specs": specs,
        "cs_cold": cs_cold,
        "cs_warm": cs_warm,
        "trn_ctx_z": trn_z,
        "trn_ctx_mu": trn_mu,
        "trn_ctx_sd": trn_sd,
        "trn_ys": trn_ys,
    }
    (work_dir / "stage2").mkdir(parents=True, exist_ok=True)
    with (work_dir / "stage2" / "fitted_bundle.pkl").open("wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)

    diag = {
        "fit_wall_sec": float(time.monotonic() - t0),
        "n_trn": len(trn_data),
        "n_cal": len(cal_data),
        "n_cal_verified_1pct": int(sum(cal_ver)),
        "oof_diagnostics": loc_model.oof_diagnostics,
        "oof_scales": loc_model.oof_scales,
        "variant_cal_diagnostics": variant_cal_diag,
        "cs_cold": {
            "kappa": cs_cold.kappa,
            "kappa_pac": cs_cold.kappa_pac,
            "n_rank": cs_cold.n_rank,
            "z_median": float(np.median(cs_cold.cal_z_values)),
            "z_min": float(np.min(cs_cold.cal_z_values)),
            "train_loss": cs_cold.train_loss_final,
            "train_wall_sec": cs_cold.train_wall_sec,
        },
        "cs_warm": {
            "kappa": cs_warm.kappa,
            "kappa_pac": cs_warm.kappa_pac,
            "n_rank": cs_warm.n_rank,
            "z_median": float(np.median(cs_warm.cal_z_values)),
            "z_min": float(np.min(cs_warm.cal_z_values)),
            "train_loss": cs_warm.train_loss_final,
            "train_wall_sec": cs_warm.train_wall_sec,
        },
    }
    (work_dir / "stage2" / "stage2_diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    print(json.dumps(diag, indent=2), flush=True)


# =============================================================================
# Stage 3: Randomized Single-Threaded Head-to-Head Evaluation on 48 Targets
# =============================================================================

def _snapshot_metrics_from_events(
    inc_events: List[Tuple[float, float]],
    bd_events: List[Tuple[float, float, int]],
    u_ref: float,
    l_ref: float,
    cert_gap_tol: float,
    is_restricted_cert: bool,
    stop_override_time: Optional[float] = None,
    stop_override_certified: Optional[bool] = None,
    stop_override_u: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute exact atomic deadline snapshots at BUDGET_GRID with zero post-deadline leaks."""
    def _at(b: float) -> Tuple[float, float]:
        u_b = float("inf")
        for ts, uv in inc_events:
            if ts <= b + 1e-9:
                u_b = min(u_b, uv)
        l_b = float("-inf")
        for ts, lv, _ in bd_events:
            if ts <= b + 1e-9:
                l_b = max(l_b, lv)
        return u_b, l_b

    # Earliest discovery time vs conservative L_ref (guaranteed <= z*) and vs U_ref
    t_disc_lref = float("inf")
    t_disc_uref = float("inf")
    for ts, uv in sorted(inc_events, key=lambda x: x[0]):
        if math.isfinite(l_ref) and l_ref > 1e-9 and (uv - l_ref) / l_ref <= R_TARGET + 1e-9:
            t_disc_lref = min(t_disc_lref, float(ts))
        if math.isfinite(u_ref) and u_ref > 1e-9 and (uv - u_ref) / u_ref <= R_TARGET + 1e-9:
            t_disc_uref = min(t_disc_uref, float(ts))

    # Earliest certification time
    if stop_override_time is not None:
        t_cert = float(stop_override_time) if stop_override_certified else float("inf")
    else:
        t_cert = float("inf")
        all_t = sorted(set([t for t, _ in inc_events] + [t for t, _, _ in bd_events]))
        for ts in all_t:
            uc, lc = _at(ts)
            if math.isfinite(uc) and uc > 1e-9 and math.isfinite(lc) and lc > 0.0:
                if is_restricted_cert:
                    # Theorem 3: (U_R - L_R) / U_R <= EPS_R_TARGET
                    if (uc - lc) / uc <= cert_gap_tol + 1e-9:
                        t_cert = float(ts)
                        break
                else:
                    # Deterministic full-domain 2%: (U - L) / L <= R_TARGET
                    if (uc - lc) / lc <= cert_gap_tol + 1e-9:
                        t_cert = float(ts)
                        break

    snaps: Dict[str, Any] = {}
    for b in BUDGET_GRID:
        if stop_override_time is not None and stop_override_time <= b + 1e-9 and stop_override_u is not None:
            ub = float(stop_override_u)
            _, lb = _at(min(b, stop_override_time))
        else:
            ub, lb = _at(b)
        certified_by_b = bool(t_cert <= b + 1e-9)
        gap_vs_uref = (ub - u_ref) / u_ref if (math.isfinite(ub) and math.isfinite(u_ref) and u_ref > 1e-9) else float("inf")
        gap_vs_lref = (ub - l_ref) / l_ref if (math.isfinite(ub) and math.isfinite(l_ref) and l_ref > 1e-9) else float("inf")
        true_2pct_vs_uref = bool(gap_vs_uref <= R_TARGET + 1e-9)
        true_2pct_vs_lref = bool(gap_vs_lref <= R_TARGET + 1e-9)
        snaps[f"B{int(b)}"] = {
            "u": float(ub),
            "l": float(lb),
            "gap_vs_uref": float(gap_vs_uref),
            "gap_vs_lref": float(gap_vs_lref),
            "certified": certified_by_b,
            "delivered_cert_and_2pct_uref": bool(certified_by_b and true_2pct_vs_uref),
            "delivered_cert_and_2pct_lref": bool(certified_by_b and true_2pct_vs_lref),
            "false_cert_vs_uref": bool(certified_by_b and (not true_2pct_vs_uref)),
            "false_cert_vs_lref": bool(certified_by_b and (not true_2pct_vs_lref)),
            "primal_2pct_uref": true_2pct_vs_uref,
            "primal_2pct_lref": true_2pct_vs_lref,
        }
    return {
        "t_disc_lref": float(t_disc_lref),
        "t_disc_uref": float(t_disc_uref),
        "t_cert": float(t_cert),
        "snapshots": snaps,
    }


def _eval_target_all_arms(
    work_dir: Path,
    item: Dict[str, Any],
    bundle: Dict[str, Any],
    budget_sec: float = 30.0,
) -> Dict[str, Any]:
    t0 = time.monotonic()
    with (work_dir / "stage1" / f"item_{item['item_index']:03d}.pkl").open("rb") as f:
        ref = pickle.load(f)

    inst = make_inst(item)
    u_ref = float(ref["u_ref"])
    l_ref = float(ref["l_ref"])
    y_ref = ref["cold_trace"].y_final

    loc_model: MCNFLocalizationModel = bundle["loc_model"]
    specs: Dict[str, MCNFCalibratedSpec] = bundle["specs"]
    cs_cold: ClarkeStellatoModel = bundle["cs_cold"]
    cs_warm: ClarkeStellatoModel = bundle["cs_warm"]

    # Randomized arm order per target instance
    arms = [
        "Cold-Start",
        "Nearest-Context",
        "CS-EarlyStop-Cold",
        "CS-EarlyStop-WarmNN",
        "Coord-Loc",
        "LR-Loc",
        "LR+Tot-Loc",
        "Agg-Loc",
        "Agg-LR-Loc",
        "LR-Loc+WarmNN",
        "Agg-LR-Loc+B0",
    ]
    rng = np.random.default_rng(int(item["seed"]) + 99991)
    arm_order = rng.permutation(arms).tolist()

    # Pre-measure online feature extraction once per localized/CS call cleanly (still strictly metered!)
    # To avoid any cache cheating, extract fresh features + warm-start inside each arm's metered timer!
    arm_results: Dict[str, Any] = {}

    for arm in arm_order:
        if arm == "Cold-Start":
            tr = record_mcnf_solver_trace(inst, time_limit=budget_sec, mip_rel_gap=R_TARGET, dt=0.25)
            m = _snapshot_metrics_from_events(tr.incumbent_events, tr.bound_events, u_ref, l_ref, R_TARGET, False)
            m["overhead_sec"] = 0.0
            m["wall_sec"] = tr.wall_sec
            arm_results[arm] = m

        elif arm == "Nearest-Context":
            ctx = mcnf_context_vector(inst)
            ws_col, ws_u, ws_wall = _compute_nn3_warm_start(
                inst, ctx, bundle["trn_ctx_z"], bundle["trn_ctx_mu"], bundle["trn_ctx_sd"], bundle["trn_ys"], k_nn=3
            )
            tr = record_mcnf_solver_trace(
                inst, time_limit=budget_sec, mip_rel_gap=R_TARGET, warm_start_col_value=ws_col, warm_start_overhead_sec=ws_wall, dt=0.25
            )
            m = _snapshot_metrics_from_events(tr.incumbent_events, tr.bound_events, u_ref, l_ref, R_TARGET, False)
            m["overhead_sec"] = ws_wall
            m["ws_gap_vs_lref"] = (ws_u - l_ref) / l_ref if (math.isfinite(ws_u) and l_ref > 1e-9) else float("inf")
            m["wall_sec"] = tr.wall_sec
            arm_results[arm] = m

        elif arm == "CS-EarlyStop-Cold":
            feats = extract_mcnf_predecision_features(inst)
            res_cs = run_clarke_stellato_online(
                inst,
                cs_model=cs_cold,
                z_lp=feats.z_lp,
                context_summary=feats.global_features,
                budget_sec=budget_sec,
                warm_start_col_value=None,
                warm_start_overhead_sec=feats.total_wall_sec,
            )
            m = _snapshot_metrics_from_events(
                res_cs["incumbent_events"],
                res_cs["bound_events"],
                u_ref,
                l_ref,
                R_TARGET,
                False,
                stop_override_time=res_cs["stop_time_sec"],
                stop_override_certified=res_cs["certified_stopped"],
                stop_override_u=res_cs["u_final"],
            )
            m["stop_reason"] = res_cs["stop_reason"]
            m["overhead_sec"] = feats.total_wall_sec + res_cs["lstm_overhead_sec"]
            m["wall_sec"] = res_cs["total_wall_sec"]
            arm_results[arm] = m

        elif arm == "CS-EarlyStop-WarmNN":
            feats = extract_mcnf_predecision_features(inst)
            ctx = mcnf_context_vector(inst)
            ws_col, ws_u, ws_wall = _compute_nn3_warm_start(
                inst, ctx, bundle["trn_ctx_z"], bundle["trn_ctx_mu"], bundle["trn_ctx_sd"], bundle["trn_ys"], k_nn=3
            )
            res_cs = run_clarke_stellato_online(
                inst,
                cs_model=cs_warm,
                z_lp=feats.z_lp,
                context_summary=feats.global_features,
                budget_sec=budget_sec,
                warm_start_col_value=ws_col,
                warm_start_overhead_sec=feats.total_wall_sec + ws_wall,
            )
            m = _snapshot_metrics_from_events(
                res_cs["incumbent_events"],
                res_cs["bound_events"],
                u_ref,
                l_ref,
                R_TARGET,
                False,
                stop_override_time=res_cs["stop_time_sec"],
                stop_override_certified=res_cs["certified_stopped"],
                stop_override_u=res_cs["u_final"],
            )
            m["stop_reason"] = res_cs["stop_reason"]
            m["overhead_sec"] = feats.total_wall_sec + ws_wall + res_cs["lstm_overhead_sec"]
            m["wall_sec"] = res_cs["total_wall_sec"]
            arm_results[arm] = m

        elif arm in ("Coord-Loc", "LR-Loc", "LR+Tot-Loc", "Agg-Loc", "Agg-LR-Loc", "LR-Loc+WarmNN"):
            var_map = {
                "Coord-Loc": "coord_only",
                "LR-Loc": "lr_only",
                "LR+Tot-Loc": "lr_tot",
                "Agg-Loc": "agg_only",
                "Agg-LR-Loc": "agg_lr",
                "LR-Loc+WarmNN": "lr_only",
            }
            var = var_map[arm]
            feats = extract_mcnf_predecision_features(inst)
            pred = loc_model.predict(feats)
            cuts = export_mcnf_cuts(pred, feats, specs[var])
            overhead = feats.total_wall_sec + pred.predict_wall_sec

            ws_col = None
            if arm == "LR-Loc+WarmNN":
                ctx = mcnf_context_vector(inst)
                ws_cand, _, ws_wall = _compute_nn3_warm_start(
                    inst, ctx, bundle["trn_ctx_z"], bundle["trn_ctx_mu"], bundle["trn_ctx_sd"], bundle["trn_ys"], k_nn=3
                )
                overhead += ws_wall
                if ws_cand is not None and cuts_contain_binary(cuts, ws_cand[: inst.n_arcs]):
                    ws_col = ws_cand

            # Also compute exact post-cut LP value (diagnostic only, NOT charged to online budget)
            h_lp_c, _ = build_mcnf_highs(
                inst,
                lp_relaxation=True,
                bin_lb_ub=(cuts.bin_lb, cuts.bin_ub),
                extra_aggregate_rows=cuts.extra_aggregate_rows,
                extra_weighted_rows=cuts.extra_weighted_rows,
            )
            z_lp_cut, _ = solve_lp_value(h_lp_c)

            tr = record_mcnf_solver_trace(
                inst,
                time_limit=budget_sec,
                mip_rel_gap=EPS_R_TARGET - 1e-6,
                warm_start_col_value=ws_col,
                bin_lb_ub=(cuts.bin_lb, cuts.bin_ub),
                extra_aggregate_rows=cuts.extra_aggregate_rows,
                extra_weighted_rows=cuts.extra_weighted_rows,
                dt=0.25,
                extra_overhead_sec=overhead,
            )
            m = _snapshot_metrics_from_events(tr.incumbent_events, tr.bound_events, u_ref, l_ref, EPS_R_TARGET, True)
            m["overhead_sec"] = overhead
            m["wall_sec"] = tr.wall_sec
            m["n_fixed_binaries"] = cuts.n_fixed_binaries
            m["chernoff_log2_card"] = cuts.chernoff_log2_card_bound
            m["witness_retained"] = bool(y_ref is not None and cuts_contain_binary(cuts, y_ref))
            m["lp_lift_pct_of_opt"] = 100.0 * (z_lp_cut - feats.z_lp) / u_ref if (math.isfinite(z_lp_cut) and u_ref > 0) else 0.0
            m["root_cut_gap_pct"] = 100.0 * (u_ref - tr.root_bound) / u_ref if (math.isfinite(tr.root_bound) and u_ref > 0) else float("inf")
            arm_results[arm] = m

        elif arm == "Agg-LR-Loc+B0":
            # Protected baseline branch (Theorem 3): B0=5.0s full-domain cold start + remaining localized
            # Automatic deterministic OOD trigger: if restricted L_R exceeds full-domain U_full(B0),
            # the localized cut provably excluded a better solution!
            b0 = min(5.0, 0.25 * budget_sec)
            tr_b0 = record_mcnf_solver_trace(inst, time_limit=b0, mip_rel_gap=R_TARGET, dt=0.25)
            u_b0, l_b0 = tr_b0.u_final, tr_b0.l_final
            det_done_b0 = bool(math.isfinite(u_b0) and math.isfinite(l_b0) and l_b0 > 1e-9 and (u_b0 - l_b0) / l_b0 <= R_TARGET + 1e-9)

            inc_all = list(tr_b0.incumbent_events)
            bd_all = []
            ood_triggered = False
            if det_done_b0:
                bd_all = list(tr_b0.bound_events)
                m = _snapshot_metrics_from_events(inc_all, bd_all, u_ref, l_ref, R_TARGET, False)
                m["overhead_sec"] = 0.0
                m["wall_sec"] = tr_b0.wall_sec
                m["ood_triggered"] = False
            else:
                feats = extract_mcnf_predecision_features(inst)
                pred = loc_model.predict(feats)
                cuts = export_mcnf_cuts(pred, feats, specs["agg_lr"])
                t_used = tr_b0.wall_sec + feats.total_wall_sec + pred.predict_wall_sec
                tr_loc = record_mcnf_solver_trace(
                    inst,
                    time_limit=budget_sec,
                    mip_rel_gap=EPS_R_TARGET - 1e-6,
                    bin_lb_ub=(cuts.bin_lb, cuts.bin_ub),
                    extra_aggregate_rows=cuts.extra_aggregate_rows,
                    extra_weighted_rows=cuts.extra_weighted_rows,
                    dt=0.25,
                    extra_overhead_sec=t_used,
                )
                # Merge valid primal incumbents (min of B0 and localized)
                for ts, uv in tr_loc.incumbent_events:
                    inc_all.append((ts, uv))
                # Deterministic OOD check: if restricted L_R > U_b0, reject restricted certification!
                if math.isfinite(u_b0) and math.isfinite(tr_loc.l_final) and tr_loc.l_final > u_b0 + 1e-6:
                    ood_triggered = True
                    # Do not trust restricted dual bound; keep only full-domain B0 dual bound
                    m = _snapshot_metrics_from_events(inc_all, tr_b0.bound_events, u_ref, l_ref, R_TARGET, False)
                else:
                    m = _snapshot_metrics_from_events(inc_all, tr_loc.bound_events, u_ref, l_ref, EPS_R_TARGET, True)
                m["overhead_sec"] = feats.total_wall_sec + pred.predict_wall_sec
                m["wall_sec"] = tr_loc.wall_sec
                m["ood_triggered"] = ood_triggered
            arm_results[arm] = m

    return {
        "item": item,
        "u_ref": u_ref,
        "l_ref": l_ref,
        "pure_lp_gap_pct": 100.0 * ref["pure_lp_gap"],
        "root_cut_gap_pct": 100.0 * ref["root_cut_gap"],
        "arm_order": arm_order,
        "arms": arm_results,
        "target_wall_sec": float(time.monotonic() - t0),
    }


def run_stage3_eval(work_dir: Path, start_idx: int, end_idx: int, workers: int, shard_id: str, budget_sec: float) -> None:
    manifest = build_dev_manifest()
    targets = [it for it in manifest if it["split"].startswith("test_")]
    sub = targets[start_idx:end_idx]
    with (work_dir / "stage2" / "fitted_bundle.pkl").open("rb") as f:
        bundle = pickle.load(f)

    (work_dir / "stage3").mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    eff_w = max(1, min(int(workers), len(sub)))
    sum_w = 0.0
    with ProcessPoolExecutor(max_workers=eff_w) as ex:
        futs = {ex.submit(_eval_target_all_arms, work_dir, it, bundle, budget_sec): it for it in sub}
        for fut in as_completed(futs):
            it = futs[fut]
            res = fut.result()
            sum_w += res["target_wall_sec"]
            (work_dir / "stage3" / f"eval_{it['item_index']:03d}.json").write_text(json.dumps(res), encoding="utf-8")
            print(
                f"[S3:{shard_id}] {it['instance_id']} "
                f"Cold={res['arms']['Cold-Start']['t_cert']:.1f}s "
                f"CS-W={res['arms']['CS-EarlyStop-WarmNN']['t_cert']:.1f}s "
                f"LR={res['arms']['LR-Loc']['t_cert']:.1f}s "
                f"AggLR={res['arms']['Agg-LR-Loc']['t_cert']:.1f}s",
                flush=True,
            )
    wall = time.monotonic() - t0
    rec = {
        "stage": "stage3_eval",
        "shard_id": shard_id,
        "node": socket.gethostname(),
        "n_items": len(sub),
        "eff_workers": eff_w,
        "wall_sec": wall,
        "sum_item_wall_sec": sum_w,
        "core_hours_eff_workers_wall": eff_w * wall / 3600.0,
        "core_hours_item_wall_sum": sum_w / 3600.0,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    (work_dir / "receipts" / f"s3_{shard_id}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")


# =============================================================================
# Stage 4: Zero-Recompute Compact Aggregation
# =============================================================================

def aggregate(work_dir: Path, out_json: Path) -> None:
    s2 = json.loads((work_dir / "stage2" / "stage2_diagnostics.json").read_text(encoding="utf-8"))
    evals = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((work_dir / "stage3").glob("eval_*.json"))]
    receipts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((work_dir / "receipts").glob("*.json"))]

    arms = [
        "Cold-Start",
        "Nearest-Context",
        "CS-EarlyStop-Cold",
        "CS-EarlyStop-WarmNN",
        "Coord-Loc",
        "LR-Loc",
        "LR+Tot-Loc",
        "Agg-Loc",
        "Agg-LR-Loc",
        "LR-Loc+WarmNN",
        "Agg-LR-Loc+B0",
    ]
    by_split: Dict[str, Any] = {}
    for split_name in ("test_id", "test_ood_dem", "test_ood_cost"):
        sub = [e for e in evals if e["item"]["split"] == split_name]
        if not sub:
            continue
        arm_table: Dict[str, Any] = {}
        for arm in arms:
            recs = [e["arms"][arm] for e in sub]
            t_disc_u = [min(r["t_disc_uref"], 30.0) for r in recs]
            t_disc_l = [min(r["t_disc_lref"], 30.0) for r in recs]
            t_cert = [min(r["t_cert"], 30.0) for r in recs]
            row: Dict[str, Any] = {
                "n": len(recs),
                "t_disc_uref_mean_s": float(np.mean(t_disc_u)),
                "t_disc_uref_med_s": float(np.median(t_disc_u)),
                "t_disc_lref_mean_s": float(np.mean(t_disc_l)),
                "t_cert_mean_s": float(np.mean(t_cert)),
                "t_cert_med_s": float(np.median(t_cert)),
                "overhead_mean_s": float(np.mean([r["overhead_sec"] for r in recs])),
            }
            if "witness_retained" in recs[0]:
                row["witness_retained_rate"] = float(np.mean([1.0 if r["witness_retained"] else 0.0 for r in recs]))
                row["fixed_bin_mean"] = float(np.mean([r["n_fixed_binaries"] for r in recs]))
                row["chernoff_log2_card_mean"] = float(np.mean([r["chernoff_log2_card"] for r in recs]))
                row["lp_lift_pct_mean"] = float(np.mean([r["lp_lift_pct_of_opt"] for r in recs]))
            if "ood_triggered" in recs[0]:
                row["ood_triggered_rate"] = float(np.mean([1.0 if r["ood_triggered"] else 0.0 for r in recs]))
            for b in BUDGET_GRID:
                bk = f"B{int(b)}"
                sn = [r["snapshots"][bk] for r in recs]
                fin_gaps = [s["gap_vs_uref"] * 100.0 for s in sn if math.isfinite(s["gap_vs_uref"])]
                row[bk] = {
                    "cert_rate": float(np.mean([1.0 if s["certified"] else 0.0 for s in sn])),
                    "deliv_2pct_uref": float(np.mean([1.0 if s["delivered_cert_and_2pct_uref"] else 0.0 for s in sn])),
                    "deliv_2pct_lref": float(np.mean([1.0 if s["delivered_cert_and_2pct_lref"] else 0.0 for s in sn])),
                    "false_cert_uref": float(np.mean([1.0 if s["false_cert_vs_uref"] else 0.0 for s in sn])),
                    "false_cert_lref": float(np.mean([1.0 if s["false_cert_vs_lref"] else 0.0 for s in sn])),
                    "primal_2pct_uref": float(np.mean([1.0 if s["primal_2pct_uref"] else 0.0 for s in sn])),
                    "gap_vs_uref_mean_pct": float(np.mean(fin_gaps)) if fin_gaps else float("inf"),
                    "gap_vs_uref_med_pct": float(np.median(fin_gaps)) if fin_gaps else float("inf"),
                }
            arm_table[arm] = row
        by_split[split_name] = {
            "n_targets": len(sub),
            "pure_lp_gap_mean_pct": float(np.mean([e["pure_lp_gap_pct"] for e in sub])),
            "root_cut_gap_mean_pct": float(np.mean([e["root_cut_gap_pct"] for e in sub])),
            "arms": arm_table,
        }

    summary = {
        "schema_version": "optionc_study2_dev_micro_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "mcnf_config": MCNF_CFG,
        "n_evals_loaded": len(evals),
        "total_core_hours_eff_workers_wall": sum(r["core_hours_eff_workers_wall"] for r in receipts),
        "total_core_hours_item_wall_sum": sum(r["core_hours_item_wall_sum"] for r in receipts),
        "stage2_diagnostics": s2,
        "by_split": by_split,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote compact summary to {out_json} (n_evals={len(evals)}, ch_wall={summary['total_core_hours_eff_workers_wall']:.3f})")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("stage1-ref", "stage1b-warm", "stage3-eval"):
        p = sub.add_parser(name)
        p.add_argument("--work-dir", type=Path, required=True)
        p.add_argument("--start-idx", type=int, required=True)
        p.add_argument("--end-idx", type=int, required=True)
        p.add_argument("--workers", type=int, default=16)
        p.add_argument("--shard-id", type=str, required=True)
        p.add_argument("--time-limit", type=float, default=150.0 if name == "stage1-ref" else (90.0 if name == "stage1b-warm" else 30.0))
    p2 = sub.add_parser("stage2-fit")
    p2.add_argument("--work-dir", type=Path, required=True)
    p4 = sub.add_parser("aggregate")
    p4.add_argument("--work-dir", type=Path, required=True)
    p4.add_argument("--out-json", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "stage1-ref":
        run_stage1_ref(args.work_dir, args.start_idx, args.end_idx, args.workers, args.shard_id, args.time_limit)
    elif args.cmd == "stage1b-warm":
        run_stage1b_warm(args.work_dir, args.start_idx, args.end_idx, args.workers, args.shard_id, args.time_limit)
    elif args.cmd == "stage2-fit":
        run_stage2_fit(args.work_dir)
    elif args.cmd == "stage3-eval":
        run_stage3_eval(args.work_dir, args.start_idx, args.end_idx, args.workers, args.shard_id, args.time_limit)
    elif args.cmd == "aggregate":
        aggregate(args.work_dir, args.out_json)


if __name__ == "__main__":
    main()
