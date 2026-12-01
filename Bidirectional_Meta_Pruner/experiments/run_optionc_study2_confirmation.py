#!/usr/bin/env python3
"""Option C Study 2 — Preregistered Confirmation Runner v2 (GPT-6 Pro & Codex Hardened).

Closes EVERY pre-launch requirement (P0-1..P0-3, P1-1..P1-6):
  - Explicit disjoint seed lists (3 independent outer archives x 120 sources + 72 targets = 432
    unique seeds per family; zero overlap with dev band 30000000..39999999).
  - Exact 10 controlled arms in randomized order under a single unified monotonic deadline
    `arm_t0 + 30.0s` (single-threaded HiGHS 1.16.0, post-deadline teardown strictly quarantined).
  - P0-1: Tie-safe strict CS threshold crossing (`kappa > 0 and g_hat < kappa`; `kappa=0` disables).
  - P0-2: Unified monitored CS calibration (`run_clarke_stellato_online(..., enable_statistical_stop=False)`)
    matching deployment clocks, preprocessing, causal prior-state replay, and live LSTM monitoring.
  - P0-3: Immutable CertificateReceipt objects; zero backdating; zero `u_final` substitution;
    permanent tracking of any earlier false certificate.
  - P1-1: Shared residual deadline passed to all LP/MIP calls; exact HiGHS gap conversion `0.02/1.02 - 1e-6`.
  - P1-2: Reference-uncertainty GOOD/BAD/AMBIGUOUS labels; unambiguous primary endpoint Y_primary
    (= tau if tau <= 30 and GOOD else 30), alongside Y_opt and Y_raw, and [N_BAD, N_BAD + N_AMBIG].
  - P1-3: Matched controls including OptSet-LPThresh (risk-calibrated zero-archive LP), LP-Thresh-1e-4
    (uncalibrated), CS-WarmLocPred (same EB predictor warm start), Witness-Coord-EB (same EB ensemble,
    single-witness), OptSet-Coord-Equiv (zero arc IDs), OptSet-Coord-EB, and OptSet-Coord-EB+B0.
  - P1-4: Exact percentage-margin paired t-tests (df=47) + 10,000-resample target-level bootstrap,
    ONE study-wide 4-hypothesis Holm family (H_III_1, H_III_2, H_III_3, H_cross, FWER = 0.05),
    per-archive (n=48) & target-cluster Clopper-Pearson safety reporting, and Theorem 4 capped floor.
  - P1-5: Worst-case nominal-cap balanced-cohort reservation gate bound strictly to 60.0 paid
    allocated core-hours (3-archive full cohort if C_off <= 24.0h; 2-archive balanced Tier-B if
    24.0 < C_off <= 36.0h; hard abort if C_off > 36.0h).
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.benchmarks.optionc_loose_lp_families import (
    MCNFInstance,
    build_mcnf_highs,
    generate_mcnf_instance,
    generate_mmcn_instance,
    mcnf_context_vector,
    solve_lp_value,
)
from src.stalactite.calibration import required_eps_r_for_stat_quality
from src.stalactite.mcnf_localization import (
    OPTSET_GAMMA_GRID,
    OPTSET_LP_THETA_GRID,
    calibrate_optset_from_indices,
    calibrate_witness_gamma_ensemble,
    compute_optset_cal_index_for_gamma,
    compute_optset_cal_index_for_lp_theta,
    export_optset_gamma_cuts,
    export_optset_lp_cuts,
    extract_mcnf_predecision_features,
    train_mcnf_ensemble,
)
from src.baselines.conformal_early_stopping import (
    calibrate_clarke_stellato_from_monitored_runs,
    fit_clarke_stellato_predictor,
    lb_rel_gap_to_highs_gap,
    record_mcnf_solver_trace,
    run_clarke_stellato_online,
)
from src.baselines.study2_audit import (
    BUDGET_GRID,
    clopper_pearson_ci,
    compute_lp_threshold_bounds,
    evaluate_arm_trace_atomic,
    holm_step_down,
    paired_target_margin_test,
    warm_start_loc_pred,
    warm_start_nn3,
)

R_CUT = 0.01
R_TARGET = 0.02
DELTA_CUT = 0.05
EPS_R_TARGET = required_eps_r_for_stat_quality(R_TARGET, R_CUT)  # 1/102
HIGHS_DET_2PCT_GAP = lb_rel_gap_to_highs_gap(R_TARGET, margin=1e-6)
HARD_CAP_PAID_CORE_HOURS = 60.0

N_ARCHIVES = 3
N_TRN = 60
N_CAL = 60
N_ID = 48
N_OOD_A = 12
N_OOD_B = 12

FAMILY_SPECS: Dict[str, Dict[str, Any]] = {
    "mcnf_b": {
        "family_id": "MCNF_B_15n_60e_26k_fr12_ct2p4",
        "profile": "Profile_II_LooseLP_HighBinaryUncertainty",
        "src_seed_base": 41000000,
        "tgt_seed_base": 41100000,
        "ood_a": "demand_shift",
        "ood_b": "cost_shift",
        "params": {"n_nodes": 15, "n_arcs": 60, "n_comm": 26, "fixed_ratio": 12.0, "cap_tightness": 2.4},
    },
    "mmcn_p1": {
        "family_id": "MMCN_P1_5h_13s_38dir_fr9p5",
        "profile": "Profile_III_LooseLP_ConsolidationBackbone",
        "src_seed_base": 42000000,
        "tgt_seed_base": 42100000,
        "ood_a": "corridor_surge",
        "ood_b": "cost_shift",
        "params": {"n_hubs": 5, "n_spokes": 13, "n_direct_express": 38, "n_comm": 38, "fixed_ratio": 9.5, "cap_tightness": 2.25},
    },
}

ALL_ARMS: Tuple[str, ...] = (
    "Cold-Start",
    "Nearest-Context",
    "LP-Thresh-1e-4",
    "OptSet-LPThresh",
    "CS-Cold",
    "CS-WarmLocPred",
    "Witness-Coord-EB",
    "OptSet-Coord-Equiv",
    "OptSet-Coord-EB",
    "OptSet-Coord-EB+B0",
)


def build_confirmation_manifest(family: str, n_archives: int = N_ARCHIVES) -> Dict[str, Any]:
    if family not in FAMILY_SPECS:
        raise ValueError(f"Unknown family={family!r}; expected {list(FAMILY_SPECS)}")
    cfg = FAMILY_SPECS[family]
    src_base = int(cfg["src_seed_base"])
    tgt_base = int(cfg["tgt_seed_base"])

    ref_items: List[Dict[str, Any]] = []
    trn_items: List[Dict[str, Any]] = []
    cal_items: List[Dict[str, Any]] = []
    idx = 0
    seen_seeds = set()
    explicit_seeds: Dict[str, List[int]] = {}

    for a in range(int(n_archives)):
        trn_sd_list = []
        for k in range(N_TRN):
            sd = src_base + a * 1000 + k
            assert sd not in seen_seeds
            seen_seeds.add(sd)
            trn_sd_list.append(sd)
            rec = {
                "item_index": idx,
                "role": "archive",
                "archive_id": a,
                "split": "trn",
                "ood_mode": None,
                "local_idx": k,
                "seed": sd,
                "instance_id": f"{family}_a{a}_trn_{k:03d}",
            }
            ref_items.append(rec)
            trn_items.append(rec)
            idx += 1
        explicit_seeds[f"archive_{a}_trn"] = trn_sd_list

        cal_sd_list = []
        for k in range(N_CAL):
            sd = src_base + a * 1000 + 200 + k
            assert sd not in seen_seeds
            seen_seeds.add(sd)
            cal_sd_list.append(sd)
            rec = {
                "item_index": idx,
                "role": "archive",
                "archive_id": a,
                "split": "cal",
                "ood_mode": None,
                "local_idx": k,
                "seed": sd,
                "instance_id": f"{family}_a{a}_cal_{k:03d}",
            }
            ref_items.append(rec)
            cal_items.append(rec)
            idx += 1
        explicit_seeds[f"archive_{a}_cal"] = cal_sd_list

    target_items: List[Dict[str, Any]] = []
    for split, ood_mode, cnt, off in (
        ("test_id", None, N_ID, 0),
        (f"test_ood_{cfg['ood_a']}", cfg["ood_a"], N_OOD_A, 100),
        (f"test_ood_{cfg['ood_b']}", cfg["ood_b"], N_OOD_B, 200),
    ):
        t_sd_list = []
        for k in range(cnt):
            sd = tgt_base + off + k
            assert sd not in seen_seeds
            seen_seeds.add(sd)
            t_sd_list.append(sd)
            rec = {
                "item_index": idx,
                "role": "target",
                "archive_id": None,
                "split": split,
                "ood_mode": ood_mode,
                "local_idx": k,
                "seed": sd,
                "instance_id": f"{family}_{split}_{k:03d}",
            }
            ref_items.append(rec)
            target_items.append(rec)
            idx += 1
        explicit_seeds[split] = t_sd_list

    # Strict disjointness assertion vs all dev/probe bands (30000000..39999999)
    for sd in seen_seeds:
        assert not (30000000 <= sd < 40000000), f"Seed {sd} overlaps dev band!"

    eval_blocks: List[Dict[str, Any]] = []
    b_idx = 0
    for a in range(int(n_archives)):
        for t_rec in target_items:
            eval_blocks.append(
                {
                    "block_index": b_idx,
                    "archive_id": a,
                    "target_item": t_rec,
                }
            )
            b_idx += 1

    return {
        "family": family,
        "spec": cfg,
        "n_archives": int(n_archives),
        "n_arms": len(ALL_ARMS),
        "arms": list(ALL_ARMS),
        "n_ref_items": len(ref_items),
        "n_trn_items": len(trn_items),
        "n_cal_items": len(cal_items),
        "n_target_items": len(target_items),
        "n_eval_blocks": len(eval_blocks),
        "n_unique_seeds": len(seen_seeds),
        "explicit_seeds": explicit_seeds,
        "ref_items": ref_items,
        "trn_items": trn_items,
        "cal_items": cal_items,
        "target_items": target_items,
        "eval_blocks": eval_blocks,
    }


def make_inst(family: str, item: Dict[str, Any]) -> MCNFInstance:
    cfg = FAMILY_SPECS[family]["params"]
    if family == "mcnf_b":
        return generate_mcnf_instance(
            seed=int(item["seed"]),
            n_nodes=cfg["n_nodes"],
            n_arcs=cfg["n_arcs"],
            n_comm=cfg["n_comm"],
            fixed_ratio=cfg["fixed_ratio"],
            cap_tightness=cfg["cap_tightness"],
            instance_id=str(item["instance_id"]),
            ood_mode=item["ood_mode"],
        )
    return generate_mmcn_instance(
        seed=int(item["seed"]),
        n_hubs=cfg["n_hubs"],
        n_spokes=cfg["n_spokes"],
        n_direct_express=cfg["n_direct_express"],
        n_comm=cfg["n_comm"],
        fixed_ratio=cfg["fixed_ratio"],
        cap_tightness=cfg["cap_tightness"],
        instance_id=str(item["instance_id"]),
        ood_mode=item["ood_mode"],
    )


def _write_receipt(work_dir: Path, fname: str, rec: Dict[str, Any]) -> None:
    (work_dir / "receipts").mkdir(parents=True, exist_ok=True)
    (work_dir / "receipts" / fname).write_text(json.dumps(rec, indent=2), encoding="utf-8")


# =============================================================================
# Stage 1: Offline Cold Reference Solves & Predecision Features (432 / family)
# =============================================================================

def _stage1_one(family: str, item: Dict[str, Any], time_limit: float) -> Dict[str, Any]:
    t0 = time.monotonic()
    inst = make_inst(family, item)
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


def run_stage1_ref(family: str, work_dir: Path, start_idx: int, end_idx: int, workers: int, shard_id: str, time_limit: float) -> None:
    mf = build_confirmation_manifest(family)
    items = mf["ref_items"][start_idx:end_idx]
    (work_dir / "stage1").mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    eff_w = max(1, min(int(workers), len(items)))
    sum_w = 0.0
    with ProcessPoolExecutor(max_workers=eff_w) as ex:
        futs = {ex.submit(_stage1_one, family, it, time_limit): it for it in items}
        for fut in as_completed(futs):
            it = futs[fut]
            res = fut.result()
            sum_w += res["item_wall_sec"]
            with (work_dir / "stage1" / f"item_{it['item_index']:04d}.pkl").open("wb") as f:
                pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
    wall = time.monotonic() - t0
    _write_receipt(
        work_dir,
        f"s1_{shard_id}.json",
        {
            "stage": "stage1_ref",
            "family": family,
            "shard_id": shard_id,
            "node": socket.gethostname(),
            "n_items": len(items),
            "eff_workers": eff_w,
            "wall_sec": wall,
            "sum_item_wall_sec": sum_w,
            "core_hours_eff_workers_wall": eff_w * wall / 3600.0,
            "core_hours_item_wall_sum": sum_w / 3600.0,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        },
    )


# =============================================================================
# Stage 2A: Train Frozen 3-Seed Equivariant & EB Ensembles Strictly on trn
# =============================================================================

def _train_loc_archive(family: str, work_dir: Path, archive_id: int) -> Dict[str, Any]:
    t0 = time.monotonic()
    mf = build_confirmation_manifest(family)
    trn_items = [it for it in mf["trn_items"] if it["archive_id"] == archive_id]
    cal_items = [it for it in mf["cal_items"] if it["archive_id"] == archive_id]
    trn_recs = [pickle.load((work_dir / "stage1" / f"item_{it['item_index']:04d}.pkl").open("rb")) for it in trn_items]
    cal_recs = [pickle.load((work_dir / "stage1" / f"item_{it['item_index']:04d}.pkl").open("rb")) for it in cal_items]

    trn_feats = [r["feats"] for r in trn_recs]
    trn_ys = [r["cold_trace"].y_final for r in trn_recs]
    cal_feats = [r["feats"] for r in cal_recs]
    cal_ys = [r["cold_trace"].y_final for r in cal_recs]
    cal_ver = [bool(r["verified_1pct"]) for r in cal_recs]

    seed_base = 1000 * (archive_id + 1) + (100 if family == "mcnf_b" else 500)
    ens_equiv = train_mcnf_ensemble(trn_feats, trn_ys, seeds=(seed_base + 1, seed_base + 38, seed_base + 75), include_backbone_prior=False)
    ens_eb = train_mcnf_ensemble(trn_feats, trn_ys, seeds=(seed_base + 11, seed_base + 48, seed_base + 85), include_backbone_prior=True)
    spec_witness_eb = calibrate_witness_gamma_ensemble(ens_eb, cal_feats, cal_ys, cal_ver, delta_cut=DELTA_CUT, r_cut=R_CUT)

    # Strictly training-only 3-NN retrieval index
    trn_ctx_raw = np.vstack([r["ctx_vec"] for r in trn_recs])
    trn_ctx_mu = np.mean(trn_ctx_raw, axis=0)
    trn_ctx_sd = np.maximum(np.std(trn_ctx_raw, axis=0), 1e-6)
    trn_ctx_z = (trn_ctx_raw - trn_ctx_mu) / trn_ctx_sd

    pre_bundle = {
        "family": family,
        "archive_id": archive_id,
        "ens_equiv": ens_equiv,
        "ens_eb": ens_eb,
        "spec_witness_eb": spec_witness_eb,
        "trn_ctx_z": trn_ctx_z,
        "trn_ctx_mu": trn_ctx_mu,
        "trn_ctx_sd": trn_ctx_sd,
        "trn_ys": trn_ys,
    }
    (work_dir / "stage2").mkdir(parents=True, exist_ok=True)
    with (work_dir / "stage2" / f"archive_{archive_id}_loc.pkl").open("wb") as f:
        pickle.dump(pre_bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    wall = time.monotonic() - t0
    return {
        "archive_id": archive_id,
        "wall_sec": wall,
        "equiv_oof_acc": ens_equiv.oof_arc_accuracy_mean,
        "eb_oof_acc": ens_eb.oof_arc_accuracy_mean,
        "gamma_witness_eb": spec_witness_eb.threshold_value,
        "n_cal_verified_1pct": int(sum(cal_ver)),
    }


def run_stage2a_train_loc(family: str, work_dir: Path, workers: int = 3) -> None:
    t0 = time.monotonic()
    eff_w = min(N_ARCHIVES, int(workers))
    with ProcessPoolExecutor(max_workers=eff_w) as ex:
        diags = list(ex.map(_train_loc_archive, [family] * N_ARCHIVES, [work_dir] * N_ARCHIVES, list(range(N_ARCHIVES))))
    wall = time.monotonic() - t0
    _write_receipt(
        work_dir,
        f"s2a_{family}.json",
        {
            "stage": "stage2a_train_loc",
            "family": family,
            "shard_id": f"s2a_{family}",
            "node": socket.gethostname(),
            "n_items": N_ARCHIVES,
            "eff_workers": eff_w,
            "wall_sec": wall,
            "sum_item_wall_sec": sum(d["wall_sec"] for d in diags),
            "core_hours_eff_workers_wall": eff_w * wall / 3600.0,
            "core_hours_item_wall_sum": sum(d["wall_sec"] for d in diags) / 3600.0,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    print(json.dumps(diags, indent=2), flush=True)


# =============================================================================
# Stage 1B: Training-ONLY WarmLocPred Traces (180 / family, 90s cap)
# =============================================================================

def _stage1b_one(family: str, work_dir: Path, item: Dict[str, Any], time_limit: float) -> Dict[str, Any]:
    t0 = time.monotonic()
    a_id = int(item["archive_id"])
    pre_b = pickle.load((work_dir / "stage2" / f"archive_{a_id}_loc.pkl").open("rb"))
    inst = make_inst(family, item)
    arm_t0 = time.monotonic()
    deadline = arm_t0 + float(time_limit)
    feats = extract_mcnf_predecision_features(inst, deadline_monotonic=deadline)
    p_arc = pre_b["ens_eb"].predict_p_arc(feats)
    ws_col, ws_u, ws_wall = warm_start_loc_pred(inst, p_arc, deadline_monotonic=deadline)
    tr = record_mcnf_solver_trace(
        inst,
        time_limit=time_limit,
        mip_rel_gap=1e-4,
        warm_start_col_value=ws_col,
        warm_start_overhead_sec=feats.total_wall_sec + ws_wall,
        dt=0.25,
        arm_start_monotonic=arm_t0,
        initial_incumbent_u=ws_u,
    )
    return {
        "item": item,
        "warm_trace": tr,
        "ws_u": ws_u,
        "item_wall_sec": float(time.monotonic() - t0),
    }


def run_stage1b_trn_warm(family: str, work_dir: Path, start_idx: int, end_idx: int, workers: int, shard_id: str, time_limit: float) -> None:
    mf = build_confirmation_manifest(family)
    items = mf["trn_items"][start_idx:end_idx]
    (work_dir / "stage1b").mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    eff_w = max(1, min(int(workers), len(items)))
    sum_w = 0.0
    with ProcessPoolExecutor(max_workers=eff_w) as ex:
        futs = {ex.submit(_stage1b_one, family, work_dir, it, time_limit): it for it in items}
        for fut in as_completed(futs):
            it = futs[fut]
            res = fut.result()
            sum_w += res["item_wall_sec"]
            with (work_dir / "stage1b" / f"trn_{it['item_index']:04d}.pkl").open("wb") as f:
                pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
    wall = time.monotonic() - t0
    _write_receipt(
        work_dir,
        f"s1b_{shard_id}.json",
        {
            "stage": "stage1b_trn_warm",
            "family": family,
            "shard_id": shard_id,
            "node": socket.gethostname(),
            "n_items": len(items),
            "eff_workers": eff_w,
            "wall_sec": wall,
            "sum_item_wall_sec": sum_w,
            "core_hours_eff_workers_wall": eff_w * wall / 3600.0,
            "core_hours_item_wall_sum": sum_w / 3600.0,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        },
    )


# =============================================================================
# Stage 2B: Fit Uncalibrated Frozen CS LSTMs Strictly on trn
# =============================================================================

def _fit_cs_lstm_archive(family: str, work_dir: Path, archive_id: int) -> Dict[str, Any]:
    t0 = time.monotonic()
    mf = build_confirmation_manifest(family)
    trn_items = [it for it in mf["trn_items"] if it["archive_id"] == archive_id]
    trn_recs = [pickle.load((work_dir / "stage1" / f"item_{it['item_index']:04d}.pkl").open("rb")) for it in trn_items]
    trn_warm_recs = [pickle.load((work_dir / "stage1b" / f"trn_{it['item_index']:04d}.pkl").open("rb")) for it in trn_items]

    trn_z_lp = [float(r["feats"].z_lp) for r in trn_recs]
    trn_u_ref = [float(r["u_ref"]) for r in trn_recs]
    trn_gctx = [r["feats"].global_features for r in trn_recs]
    sd = 2000 * (archive_id + 1) + (17 if family == "mcnf_b" else 93)

    cs_cold_base = fit_clarke_stellato_predictor(
        [r["cold_trace"] for r in trn_recs], trn_z_lp, trn_u_ref, trn_gctx, epsilon=R_TARGET, alpha=DELTA_CUT, seed=sd
    )
    cs_warm_base = fit_clarke_stellato_predictor(
        [r["warm_trace"] for r in trn_warm_recs], trn_z_lp, trn_u_ref, trn_gctx, epsilon=R_TARGET, alpha=DELTA_CUT, seed=sd + 1
    )
    with (work_dir / "stage2" / f"archive_{archive_id}_cs_base.pkl").open("wb") as f:
        pickle.dump({"cs_cold_base": cs_cold_base, "cs_warm_base": cs_warm_base}, f, protocol=pickle.HIGHEST_PROTOCOL)
    wall = time.monotonic() - t0
    return {"archive_id": archive_id, "wall_sec": wall, "cold_loss": cs_cold_base.train_loss_final, "warm_loss": cs_warm_base.train_loss_final}


def run_stage2b_fit_lstm(family: str, work_dir: Path, workers: int = 3) -> None:
    t0 = time.monotonic()
    eff_w = min(N_ARCHIVES, int(workers))
    with ProcessPoolExecutor(max_workers=eff_w) as ex:
        diags = list(ex.map(_fit_cs_lstm_archive, [family] * N_ARCHIVES, [work_dir] * N_ARCHIVES, list(range(N_ARCHIVES))))
    wall = time.monotonic() - t0
    _write_receipt(
        work_dir,
        f"s2b_{family}.json",
        {
            "stage": "stage2b_fit_lstm",
            "family": family,
            "shard_id": f"s2b_{family}",
            "node": socket.gethostname(),
            "n_items": N_ARCHIVES,
            "eff_workers": eff_w,
            "wall_sec": wall,
            "sum_item_wall_sec": sum(d["wall_sec"] for d in diags),
            "core_hours_eff_workers_wall": eff_w * wall / 3600.0,
            "core_hours_item_wall_sum": sum(d["wall_sec"] for d in diags) / 3600.0,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    print(json.dumps(diags, indent=2), flush=True)


# =============================================================================
# Stage 2C: Parallel P0-2 Monitored CS Calibration + OptSet Calibration (180 cal / family)
# =============================================================================

def _cal_one_item(family: str, work_dir: Path, item: Dict[str, Any], cs_cal_cap: float = 120.0, optset_cap: float = 10.0) -> Dict[str, Any]:
    t0 = time.monotonic()
    a_id = int(item["archive_id"])
    ref = pickle.load((work_dir / "stage1" / f"item_{item['item_index']:04d}.pkl").open("rb"))
    pre_b = pickle.load((work_dir / "stage2" / f"archive_{a_id}_loc.pkl").open("rb"))
    cs_b = pickle.load((work_dir / "stage2" / f"archive_{a_id}_cs_base.pkl").open("rb"))
    inst = make_inst(family, item)
    l_ref = float(ref["l_ref"])
    y_ref = ref["cold_trace"].y_final
    ver_1pct = bool(ref["verified_1pct"])

    # 1. P0-2 Live Monitored CS-Cold Calibration (EXACT same clock & monitoring as deployment!)
    arm_t0 = time.monotonic()
    feats_c = extract_mcnf_predecision_features(inst, deadline_monotonic=arm_t0 + cs_cal_cap)
    cs_cold_run = run_clarke_stellato_online(
        inst,
        cs_model=cs_b["cs_cold_base"],
        z_lp=feats_c.z_lp,
        context_summary=feats_c.global_features,
        budget_sec=cs_cal_cap,
        arm_start_monotonic=arm_t0,
        enable_statistical_stop=False,
        cal_stop_l_ref=l_ref,
    )

    # 2. P0-2 Live Monitored CS-WarmLocPred Calibration (EXACT same clock & predictor warm start!)
    arm_t0_w = time.monotonic()
    dl_w = arm_t0_w + cs_cal_cap
    feats_w = extract_mcnf_predecision_features(inst, deadline_monotonic=dl_w)
    p_eb_w = pre_b["ens_eb"].predict_p_arc(feats_w)
    ws_col, ws_u, ws_wall = warm_start_loc_pred(inst, p_eb_w, deadline_monotonic=dl_w)
    cs_warm_run = run_clarke_stellato_online(
        inst,
        cs_model=cs_b["cs_warm_base"],
        z_lp=feats_w.z_lp,
        context_summary=feats_w.global_features,
        budget_sec=cs_cal_cap,
        warm_start_col_value=ws_col,
        warm_start_overhead_sec=ws_wall,
        arm_start_monotonic=arm_t0_w,
        initial_incumbent_u=ws_u,
        enable_statistical_stop=False,
        cal_stop_l_ref=l_ref,
    )

    # 3. Theorem 2(b) OptSet-Loc Conservative Calibration (min(OptSet, Witness) for Equiv & EB; OptSet for LPThresh)
    p_eq = pre_b["ens_equiv"].predict_p_arc(ref["feats"])
    p_eb = pre_b["ens_eb"].predict_p_arc(ref["feats"])
    idx_equiv = compute_optset_cal_index_for_gamma(
        inst, p_eq, l_ref=l_ref, y_ref=y_ref, verified_1pct=ver_1pct, r_cut=R_CUT, cal_solve_cap=optset_cap
    )
    idx_eb = compute_optset_cal_index_for_gamma(
        inst, p_eb, l_ref=l_ref, y_ref=y_ref, verified_1pct=ver_1pct, r_cut=R_CUT, cal_solve_cap=optset_cap
    )
    idx_lp = compute_optset_cal_index_for_lp_theta(
        inst, ref["feats"].y_lp, l_ref=l_ref, r_cut=R_CUT, cal_solve_cap=optset_cap
    )

    return {
        "item": item,
        "l_ref": l_ref,
        "cs_cold_trace": cs_cold_run["monitored_eval_trace"],
        "cs_cold_wall": cs_cold_run["total_wall_sec"],
        "cs_warm_trace": cs_warm_run["monitored_eval_trace"],
        "cs_warm_wall": cs_warm_run["total_wall_sec"],
        "idx_equiv": int(idx_equiv),
        "idx_eb": int(idx_eb),
        "idx_lp": int(idx_lp),
        "item_wall_sec": float(time.monotonic() - t0),
    }


def run_stage2c_cal_all(family: str, work_dir: Path, start_idx: int, end_idx: int, workers: int, shard_id: str) -> None:
    mf = build_confirmation_manifest(family)
    items = mf["cal_items"][start_idx:end_idx]
    (work_dir / "stage2c").mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    eff_w = max(1, min(int(workers), len(items)))
    sum_w = 0.0
    with ProcessPoolExecutor(max_workers=eff_w) as ex:
        futs = {ex.submit(_cal_one_item, family, work_dir, it): it for it in items}
        for fut in as_completed(futs):
            it = futs[fut]
            res = fut.result()
            sum_w += res["item_wall_sec"]
            with (work_dir / "stage2c" / f"cal_{it['item_index']:04d}.pkl").open("wb") as f:
                pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
    wall = time.monotonic() - t0
    _write_receipt(
        work_dir,
        f"s2c_{shard_id}.json",
        {
            "stage": "stage2c_cal_all",
            "family": family,
            "shard_id": shard_id,
            "node": socket.gethostname(),
            "n_items": len(items),
            "eff_workers": eff_w,
            "wall_sec": wall,
            "sum_item_wall_sec": sum_w,
            "core_hours_eff_workers_wall": eff_w * wall / 3600.0,
            "core_hours_item_wall_sum": sum_w / 3600.0,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        },
    )


def run_stage2d_finalize(family: str, work_dir: Path) -> None:
    mf = build_confirmation_manifest(family)
    diags = []
    for a in range(N_ARCHIVES):
        pre_b = pickle.load((work_dir / "stage2" / f"archive_{a}_loc.pkl").open("rb"))
        cs_b = pickle.load((work_dir / "stage2" / f"archive_{a}_cs_base.pkl").open("rb"))
        cal_items = [it for it in mf["cal_items"] if it["archive_id"] == a]
        cal_recs = [pickle.load((work_dir / "stage2c" / f"cal_{it['item_index']:04d}.pkl").open("rb")) for it in cal_items]
        cal_l_ref = [float(r["l_ref"]) for r in cal_recs]

        cs_cold = calibrate_clarke_stellato_from_monitored_runs(
            cs_b["cs_cold_base"], [{"monitored_eval_trace": r["cs_cold_trace"]} for r in cal_recs], cal_l_ref, alpha=DELTA_CUT
        )
        cs_warm = calibrate_clarke_stellato_from_monitored_runs(
            cs_b["cs_warm_base"], [{"monitored_eval_trace": r["cs_warm_trace"]} for r in cal_recs], cal_l_ref, alpha=DELTA_CUT
        )
        spec_optset_equiv = calibrate_optset_from_indices([r["idx_equiv"] for r in cal_recs], OPTSET_GAMMA_GRID, "optset_gamma", delta_cut=DELTA_CUT, r_cut=R_CUT)
        spec_optset_eb = calibrate_optset_from_indices([r["idx_eb"] for r in cal_recs], OPTSET_GAMMA_GRID, "optset_gamma", delta_cut=DELTA_CUT, r_cut=R_CUT)
        spec_optset_lp = calibrate_optset_from_indices([r["idx_lp"] for r in cal_recs], OPTSET_LP_THETA_GRID, "optset_lp_theta", delta_cut=DELTA_CUT, r_cut=R_CUT)

        bundle = {
            **pre_b,
            "cs_cold": cs_cold,
            "cs_warm": cs_warm,
            "spec_optset_equiv": spec_optset_equiv,
            "spec_optset_eb": spec_optset_eb,
            "spec_optset_lp": spec_optset_lp,
        }
        with (work_dir / "stage2" / f"archive_{a}_bundle.pkl").open("wb") as f:
            pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)

        diag = {
            "archive_id": a,
            "equiv_oof_acc": float(pre_b["ens_equiv"].oof_arc_accuracy_mean),
            "eb_oof_acc": float(pre_b["ens_eb"].oof_arc_accuracy_mean),
            "gamma_witness_eb": float(pre_b["spec_witness_eb"].threshold_value),
            "gamma_optset_equiv": float(spec_optset_equiv.threshold_value),
            "gamma_optset_eb": float(spec_optset_eb.threshold_value),
            "theta_optset_lp": float(spec_optset_lp.threshold_value),
            "n_cal_lp_full_fallback": int(spec_optset_lp.n_cal_full_domain_fallback),
            "cs_cold_kappa": float(cs_cold.kappa),
            "cs_cold_n_zero": int(sum(1 for z in cs_cold.cal_z_values if z <= 0.0)),
            "cs_warm_kappa": float(cs_warm.kappa),
            "cs_warm_n_zero": int(sum(1 for z in cs_warm.cal_z_values if z <= 0.0)),
        }
        (work_dir / "stage2" / f"archive_{a}_diag.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
        diags.append(diag)
    print(json.dumps(diags, indent=2), flush=True)


# =============================================================================
# P1-5 Paid Budget Reservation Gate (Worst-Case Nominal Cap <= 60.0 Core-Hours)
# =============================================================================

def check_budget_gate(work_dir_mmcn: Path, work_dir_mcnf: Path, out_json: Optional[Path] = None) -> Dict[str, Any]:
    """Audit paid offline core-hours across BOTH families and bind a balanced Stage-3 cohort."""
    receipts: List[Dict[str, Any]] = []
    for wd in (work_dir_mmcn, work_dir_mcnf):
        if (wd / "receipts").exists():
            for p in sorted((wd / "receipts").glob("*.json")):
                receipts.append(json.loads(p.read_text(encoding="utf-8")))
    c_paid_off = float(sum(r.get("core_hours_eff_workers_wall", 0.0) for r in receipts))
    c_item_off = float(sum(r.get("core_hours_item_wall_sum", 0.0) for r in receipts))
    rem = HARD_CAP_PAID_CORE_HOURS - c_paid_off

    # Worst-case nominal cap for 10 arms x 72 targets x 2 families = 12.0 h per archive
    nom_3arch = 3 * 72 * len(ALL_ARMS) * 2 * 30.0 / 3600.0  # 36.0 h
    nom_2arch = 2 * 72 * len(ALL_ARMS) * 2 * 30.0 / 3600.0  # 24.0 h
    if rem >= nom_3arch:
        decision = "AUTHORIZED_FULL_3_ARCHIVES"
        authorized_archives = 3
        reserved_nominal = nom_3arch
    elif rem >= nom_2arch:
        decision = "AUTHORIZED_BALANCED_TIER_B_2_ARCHIVES"
        authorized_archives = 2
        reserved_nominal = nom_2arch
    else:
        decision = "ABORT_INSUFFICIENT_BUDGET_FOR_BALANCED_COHORT"
        authorized_archives = 0
        reserved_nominal = 0.0

    report = {
        "hard_cap_paid_core_hours": HARD_CAP_PAID_CORE_HOURS,
        "offline_paid_allocated_core_hours": c_paid_off,
        "offline_item_wall_core_hours": c_item_off,
        "remaining_paid_core_hours": rem,
        "nominal_stage3_cap_3arch_h": nom_3arch,
        "nominal_stage3_cap_2arch_h": nom_2arch,
        "decision": decision,
        "authorized_archives_per_family": authorized_archives,
        "reserved_nominal_stage3_h": reserved_nominal,
        "n_offline_receipts": len(receipts),
    }
    if out_json is not None:
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


# =============================================================================
# Stage 3: Strict R5-1 Atomic 10-Arm Evaluation Across Reserved Blocks
# =============================================================================

def _eval_block(family: str, work_dir: Path, block: Dict[str, Any], bundles: Dict[int, Dict[str, Any]], budget_sec: float = 30.0) -> Dict[str, Any]:
    t_blk0 = time.monotonic()
    a_id = int(block["archive_id"])
    t_item = block["target_item"]
    bundle = bundles[a_id]
    ref = pickle.load((work_dir / "stage1" / f"item_{t_item['item_index']:04d}.pkl").open("rb"))
    inst = make_inst(family, t_item)
    u_ref, l_ref = float(ref["u_ref"]), float(ref["l_ref"])
    y_ref = ref["cold_trace"].y_final

    rng = np.random.default_rng(int(t_item["seed"]) * 13 + a_id * 1009 + 777)
    arm_order = rng.permutation(list(ALL_ARMS)).tolist()
    arm_results: Dict[str, Any] = {}

    for arm in arm_order:
        arm_t0 = time.monotonic()
        deadline = arm_t0 + float(budget_sec)

        if arm == "Cold-Start":
            tr = record_mcnf_solver_trace(inst, time_limit=budget_sec, mip_rel_gap=HIGHS_DET_2PCT_GAP, dt=0.25, arm_start_monotonic=arm_t0)
            m = evaluate_arm_trace_atomic(tr.incumbent_events, tr.bound_events, u_ref, l_ref, R_TARGET, R_TARGET, False, budget_sec=budget_sec)
            m["overhead_sec"] = 0.0
            m["wall_sec"] = tr.wall_sec
            arm_results[arm] = m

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
            m = evaluate_arm_trace_atomic(tr.incumbent_events, tr.bound_events, u_ref, l_ref, R_TARGET, R_TARGET, False, budget_sec=budget_sec)
            m["overhead_sec"] = ws_wall
            m["wall_sec"] = tr.wall_sec
            arm_results[arm] = m

        elif arm == "LP-Thresh-1e-4":
            bnds, ov, n_fix = compute_lp_threshold_bounds(inst, theta=1e-4, deadline_monotonic=deadline)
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
            arm_results[arm] = m

        elif arm == "OptSet-LPThresh":
            th = float(bundle["spec_optset_lp"].threshold_value)
            if th < 0.0:
                # Calibrated abstention -> full-domain deterministic 2%
                tr = record_mcnf_solver_trace(inst, time_limit=budget_sec, mip_rel_gap=HIGHS_DET_2PCT_GAP, dt=0.25, arm_start_monotonic=arm_t0)
                m = evaluate_arm_trace_atomic(tr.incumbent_events, tr.bound_events, u_ref, l_ref, R_TARGET, R_TARGET, False, budget_sec=budget_sec)
                m["overhead_sec"] = 0.0
                m["wall_sec"] = tr.wall_sec
                m["n_fixed_binaries"] = 0
                m["witness_retained"] = True
            else:
                bnds, ov, n_fix = compute_lp_threshold_bounds(inst, theta=th, deadline_monotonic=deadline)
                if bnds is None:
                    m = evaluate_arm_trace_atomic([], [], u_ref, l_ref, R_TARGET, EPS_R_TARGET, True, "restricted_conformal", budget_sec=budget_sec)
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
                        True, "restricted_conformal", budget_sec=budget_sec,
                    )
                    m["overhead_sec"] = ov
                    m["wall_sec"] = tr.wall_sec
                    m["n_fixed_binaries"] = int(n_fix)
                    m["witness_retained"] = bool(y_ref is not None and np.all(np.round(y_ref) <= bnds[1] + 1e-6))
            arm_results[arm] = m

        elif arm in ("CS-Cold", "CS-WarmLocPred"):
            try:
                feats = extract_mcnf_predecision_features(inst, deadline_monotonic=deadline)
            except TimeoutError:
                m = evaluate_arm_trace_atomic([], [], u_ref, l_ref, R_TARGET, R_TARGET, False, budget_sec=budget_sec)
                m["overhead_sec"] = time.monotonic() - arm_t0
                m["wall_sec"] = m["overhead_sec"]
                m["stop_reason"] = "budget_exhausted_before_solve"
                arm_results[arm] = m
                continue
            ws_col, ws_u, ws_wall = None, None, 0.0
            if arm == "CS-Cold":
                cs_m = bundle["cs_cold"]
            else:
                p_eb = bundle["ens_eb"].predict_p_arc(feats)
                ws_col, ws_u, ws_wall = warm_start_loc_pred(inst, p_eb, deadline_monotonic=deadline)
                cs_m = bundle["cs_warm"]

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
                res_cs["incumbent_events"], res_cs["bound_events"], u_ref, l_ref, R_TARGET, R_TARGET, False,
                primary_receipt_override=res_cs["primary_receipt"],
                all_receipts_override=res_cs["receipts"],
                budget_sec=budget_sec,
            )
            m["stop_reason"] = res_cs["stop_reason"]
            m["overhead_sec"] = feats.total_wall_sec + ws_wall + res_cs["lstm_overhead_sec"]
            m["wall_sec"] = res_cs["total_wall_sec"]
            arm_results[arm] = m

        elif arm in ("Witness-Coord-EB", "OptSet-Coord-Equiv", "OptSet-Coord-EB"):
            if arm == "Witness-Coord-EB":
                ens, gamma = bundle["ens_eb"], float(bundle["spec_witness_eb"].threshold_value)
            elif arm == "OptSet-Coord-Equiv":
                ens, gamma = bundle["ens_equiv"], float(bundle["spec_optset_equiv"].threshold_value)
            else:
                ens, gamma = bundle["ens_eb"], float(bundle["spec_optset_eb"].threshold_value)

            if not math.isfinite(gamma):
                # Calibrated full-domain abstention -> zero-overhead deterministic global 2%
                tr = record_mcnf_solver_trace(inst, time_limit=budget_sec, mip_rel_gap=HIGHS_DET_2PCT_GAP, dt=0.25, arm_start_monotonic=arm_t0)
                m = evaluate_arm_trace_atomic(tr.incumbent_events, tr.bound_events, u_ref, l_ref, R_TARGET, R_TARGET, False, budget_sec=budget_sec)
                m["overhead_sec"] = 0.0
                m["wall_sec"] = tr.wall_sec
                m["n_fixed_binaries"] = 0
                m["witness_retained"] = True
                m["lp_lift_pct_of_opt"] = 0.0
                arm_results[arm] = m
                continue

            try:
                feats = extract_mcnf_predecision_features(inst, deadline_monotonic=deadline)
            except TimeoutError:
                m = evaluate_arm_trace_atomic([], [], u_ref, l_ref, R_TARGET, EPS_R_TARGET, True, "restricted_conformal", budget_sec=budget_sec)
                m["overhead_sec"] = time.monotonic() - arm_t0
                m["wall_sec"] = m["overhead_sec"]
                m["n_fixed_binaries"] = 0
                m["witness_retained"] = False
                m["lp_lift_pct_of_opt"] = 0.0
                arm_results[arm] = m
                continue

            p_arc = ens.predict_p_arc(feats)
            lb, ub, n_fix = export_optset_gamma_cuts(p_arc, gamma)
            ov = time.monotonic() - arm_t0
            is_full = n_fix == 0
            tr = record_mcnf_solver_trace(
                inst,
                time_limit=budget_sec,
                mip_rel_gap=HIGHS_DET_2PCT_GAP if is_full else (EPS_R_TARGET - 1e-6),
                bin_lb_ub=(lb, ub),
                dt=0.25,
                arm_start_monotonic=arm_t0,
            )
            m = evaluate_arm_trace_atomic(
                tr.incumbent_events, tr.bound_events, u_ref, l_ref, R_TARGET,
                R_TARGET if is_full else EPS_R_TARGET,
                is_restricted_cert=(not is_full),
                cert_type_restricted="restricted_conformal",
                budget_sec=budget_sec,
            )
            m["overhead_sec"] = ov
            m["wall_sec"] = tr.wall_sec
            m["n_fixed_binaries"] = int(n_fix)
            m["witness_retained"] = bool(y_ref is not None and np.all(np.round(y_ref) >= lb - 1e-6) and np.all(np.round(y_ref) <= ub + 1e-6))

            # Strictly post-arm offline LP diagnostic (outside arm timer)
            h_lp_c, _ = build_mcnf_highs(inst, lp_relaxation=True, bin_lb_ub=(lb, ub))
            z_lp_cut, _ = solve_lp_value(h_lp_c, time_limit=10.0)
            m["lp_lift_pct_of_opt"] = 100.0 * (z_lp_cut - feats.z_lp) / u_ref if (math.isfinite(z_lp_cut) and u_ref > 0) else 0.0
            arm_results[arm] = m

        elif arm == "OptSet-Coord-EB+B0":
            b0_lim = 5.0
            tr_b0 = record_mcnf_solver_trace(inst, time_limit=b0_lim, mip_rel_gap=HIGHS_DET_2PCT_GAP, dt=0.25, arm_start_monotonic=arm_t0)
            u_b0, l_b0 = tr_b0.u_final, tr_b0.l_final
            det_done = bool(math.isfinite(u_b0) and math.isfinite(l_b0) and l_b0 > 1e-9 and (u_b0 - l_b0) / l_b0 <= R_TARGET + 1e-9)
            gamma = float(bundle["spec_optset_eb"].threshold_value)
            if det_done:
                m = evaluate_arm_trace_atomic(tr_b0.incumbent_events, tr_b0.bound_events, u_ref, l_ref, R_TARGET, R_TARGET, False, budget_sec=budget_sec)
                m["overhead_sec"] = 0.0
                m["wall_sec"] = tr_b0.wall_sec
                m["ood_triggered"] = False
            elif not math.isfinite(gamma):
                # Full-domain continuation inside arm_t0 + 30.0s
                tr_cont = record_mcnf_solver_trace(inst, time_limit=budget_sec, mip_rel_gap=HIGHS_DET_2PCT_GAP, dt=0.25, arm_start_monotonic=arm_t0, initial_incumbent_u=u_b0)
                inc_m = list(tr_b0.incumbent_events) + list(tr_cont.incumbent_events)
                bd_m = list(tr_b0.bound_events) + list(tr_cont.bound_events)
                m = evaluate_arm_trace_atomic(inc_m, bd_m, u_ref, l_ref, R_TARGET, R_TARGET, False, budget_sec=budget_sec)
                m["overhead_sec"] = 0.0
                m["wall_sec"] = tr_cont.wall_sec
                m["ood_triggered"] = False
            else:
                t_pre = time.monotonic()
                try:
                    feats = extract_mcnf_predecision_features(inst, deadline_monotonic=deadline)
                    p_arc = bundle["ens_eb"].predict_p_arc(feats)
                    lb, ub, n_fix = export_optset_gamma_cuts(p_arc, gamma)
                    ov_loc = time.monotonic() - t_pre
                    tr_loc = record_mcnf_solver_trace(
                        inst, time_limit=budget_sec, mip_rel_gap=EPS_R_TARGET - 1e-6,
                        bin_lb_ub=(lb, ub), dt=0.25, arm_start_monotonic=arm_t0,
                    )
                    # Causal forward-only OOD trigger: earliest in-budget t with L_R(t) > U_full(B0) + 1e-6
                    ood_trig_t: Optional[float] = None
                    if math.isfinite(u_b0):
                        for ts, lv, _ in sorted(tr_loc.bound_events, key=lambda x: x[0]):
                            if ts <= budget_sec + 1e-9 and lv > u_b0 + 1e-6:
                                ood_trig_t = float(ts)
                                break
                    inc_m = list(tr_b0.incumbent_events) + list(tr_loc.incumbent_events)
                    m = evaluate_arm_trace_atomic(
                        inc_m, tr_loc.bound_events, u_ref, l_ref, R_TARGET, EPS_R_TARGET, True, "restricted_conformal",
                        causal_ood_trigger_t=ood_trig_t, fallback_full_bd_events=tr_b0.bound_events, budget_sec=budget_sec,
                    )
                    m["overhead_sec"] = ov_loc
                    m["wall_sec"] = tr_loc.wall_sec
                    m["ood_triggered"] = ood_trig_t is not None
                except TimeoutError:
                    m = evaluate_arm_trace_atomic(tr_b0.incumbent_events, tr_b0.bound_events, u_ref, l_ref, R_TARGET, R_TARGET, False, budget_sec=budget_sec)
                    m["overhead_sec"] = time.monotonic() - t_pre
                    m["wall_sec"] = time.monotonic() - arm_t0
                    m["ood_triggered"] = False
            arm_results[arm] = m

    return {
        "block_index": block["block_index"],
        "archive_id": a_id,
        "item": t_item,
        "u_ref": u_ref,
        "l_ref": l_ref,
        "pure_lp_gap_pct": 100.0 * ref["pure_lp_gap"],
        "root_cut_gap_pct": 100.0 * ref["root_cut_gap"],
        "arm_order": arm_order,
        "arms": arm_results,
        "block_wall_sec": float(time.monotonic() - t_blk0),
    }


def run_stage3_eval(family: str, work_dir: Path, start_idx: int, end_idx: int, workers: int, shard_id: str, budget_sec: float, n_archives: int = N_ARCHIVES) -> None:
    mf = build_confirmation_manifest(family, n_archives=n_archives)
    blocks = mf["eval_blocks"][start_idx:end_idx]
    bundles = {a: pickle.load((work_dir / "stage2" / f"archive_{a}_bundle.pkl").open("rb")) for a in range(int(n_archives))}
    (work_dir / "stage3").mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    eff_w = max(1, min(int(workers), len(blocks)))
    sum_w = 0.0
    with ProcessPoolExecutor(max_workers=eff_w) as ex:
        futs = {ex.submit(_eval_block, family, work_dir, blk, bundles, budget_sec): blk for blk in blocks}
        for fut in as_completed(futs):
            blk = futs[fut]
            res = fut.result()
            sum_w += res["block_wall_sec"]
            (work_dir / "stage3" / f"block_{blk['block_index']:04d}.json").write_text(json.dumps(res), encoding="utf-8")
    wall = time.monotonic() - t0
    _write_receipt(
        work_dir,
        f"s3_{shard_id}.json",
        {
            "stage": "stage3_eval",
            "family": family,
            "shard_id": shard_id,
            "node": socket.gethostname(),
            "n_items": len(blocks),
            "eff_workers": eff_w,
            "wall_sec": wall,
            "sum_item_wall_sec": sum_w,
            "core_hours_eff_workers_wall": eff_w * wall / 3600.0,
            "core_hours_item_wall_sum": sum_w / 3600.0,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        },
    )


# =============================================================================
# Stage 4: Zero-Recompute Aggregation + Global 4-Hypothesis Holm (FWER = 0.05)
# =============================================================================

def _target_averaged_vectors(evals_split: List[Dict[str, Any]], arm: str, metric: str) -> Tuple[List[int], np.ndarray]:
    """Average metric per target over realized outer archives (returns sorted target IDs and vector)."""
    by_t: Dict[int, List[float]] = {}
    for e in evals_split:
        tid = int(e["item"]["item_index"])
        v = float(e["arms"][arm][metric])
        if metric in ("t_disc_lref", "t_disc_uref"):
            v = min(v, 30.0)
        by_t.setdefault(tid, []).append(v)
    tids = sorted(by_t.keys())
    return tids, np.array([float(np.mean(by_t[t])) for t in tids], dtype=np.float64)


def _theorem4_capped_floor_integral(t_disc_vals: Sequence[float], alpha: float = 0.05, B: float = 30.0) -> float:
    """Empirical Theorem 4 risk-adjusted capped discovery floor: int_0^B [P(T_disc > t) - alpha]_+ dt."""
    arr = np.clip(np.asarray(t_disc_vals, dtype=np.float64), 0.0, float(B))
    grid = np.linspace(0.0, float(B), 3001)
    surv = np.mean(arr[:, None] > grid[None, :], axis=0)
    integrand = np.maximum(0.0, surv - float(alpha))
    return float(np.trapz(integrand, grid))


def aggregate_family(family: str, work_dir: Path, out_json: Path, n_archives: int = N_ARCHIVES) -> Dict[str, Any]:
    s2_diags = [json.loads((work_dir / "stage2" / f"archive_{a}_diag.json").read_text(encoding="utf-8")) for a in range(int(n_archives))]
    evals = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((work_dir / "stage3").glob("block_*.json"))]
    evals = [e for e in evals if int(e["archive_id"]) < int(n_archives)]
    receipts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((work_dir / "receipts").glob("*.json"))]

    cfg = FAMILY_SPECS[family]
    splits = ("test_id", f"test_ood_{cfg['ood_a']}", f"test_ood_{cfg['ood_b']}")
    by_split: Dict[str, Any] = {}
    for sp in splits:
        sub = [e for e in evals if e["item"]["split"] == sp]
        if not sub:
            continue
        arm_table: Dict[str, Any] = {}
        for arm in ALL_ARMS:
            recs = [e["arms"][arm] for e in sub]
            # Per-archive Clopper-Pearson safety (NEVER pool reused targets as independent!)
            per_arch_safety = []
            for a in range(int(n_archives)):
                sub_a = [e["arms"][arm]["snapshots"]["B30"] for e in sub if int(e["archive_id"]) == a]
                na = len(sub_a)
                nb = int(sum(1 for s in sub_a if s["false_cert_bad"]))
                nam = int(sum(1 for s in sub_a if s["false_cert_ambig"]))
                cp_b = clopper_pearson_ci(nb, na)
                cp_ba = clopper_pearson_ci(nb + nam, na)
                per_arch_safety.append(
                    {
                        "archive_id": a,
                        "n": na,
                        "n_good": int(sum(1 for s in sub_a if s["delivered_good"])),
                        "n_bad": nb,
                        "n_ambig": nam,
                        "cp95_bad": [cp_b[0], cp_b[1]],
                        "cp95_bad_or_ambig": [cp_ba[0], cp_ba[1]],
                    }
                )
            # Target-cluster pooled safety (fraction of bad runs per target, averaged across targets)
            by_t_bad: Dict[int, List[float]] = {}
            by_t_ba: Dict[int, List[float]] = {}
            for e in sub:
                tid = int(e["item"]["item_index"])
                s30 = e["arms"][arm]["snapshots"]["B30"]
                by_t_bad.setdefault(tid, []).append(1.0 if s30["false_cert_bad"] else 0.0)
                by_t_ba.setdefault(tid, []).append(1.0 if s30["false_cert_bad_or_ambig"] else 0.0)
            t_bad_means = np.array([float(np.mean(v)) for v in by_t_bad.values()], dtype=np.float64)
            t_ba_means = np.array([float(np.mean(v)) for v in by_t_ba.values()], dtype=np.float64)

            _, td_u_vec = _target_averaged_vectors(sub, arm, "t_disc_uref")
            _, td_l_vec = _target_averaged_vectors(sub, arm, "t_disc_lref")
            _, yp_vec = _target_averaged_vectors(sub, arm, "y_primary")
            _, yo_vec = _target_averaged_vectors(sub, arm, "y_opt")
            _, yr_vec = _target_averaged_vectors(sub, arm, "y_raw")

            row: Dict[str, Any] = {
                "n_blocks": len(recs),
                "n_targets": int(yp_vec.size),
                "y_primary_mean_s": float(np.mean(yp_vec)),
                "y_primary_se_target": float(np.std(yp_vec, ddof=1) / math.sqrt(yp_vec.size)) if yp_vec.size > 1 else 0.0,
                "y_opt_mean_s": float(np.mean(yo_vec)),
                "y_raw_mean_s": float(np.mean(yr_vec)),
                "t_disc_lref_mean_s": float(np.mean(td_l_vec)),
                "t_disc_uref_mean_s": float(np.mean(td_u_vec)),
                "thm4_capped_floor_uref_s": _theorem4_capped_floor_integral([min(r["t_disc_uref"], 30.0) for r in recs], alpha=0.05, B=30.0),
                "overhead_mean_s": float(np.mean([r["overhead_sec"] for r in recs])),
                "target_cluster_bad_rate": float(np.mean(t_bad_means)),
                "target_cluster_bad_or_ambig_rate": float(np.mean(t_ba_means)),
                "per_archive_safety_B30": per_arch_safety,
            }
            if "n_fixed_binaries" in recs[0]:
                row["fixed_bin_mean"] = float(np.mean([r["n_fixed_binaries"] for r in recs]))
            if "witness_retained" in recs[0]:
                row["witness_retained_rate"] = float(np.mean([1.0 if r["witness_retained"] else 0.0 for r in recs]))
            if "lp_lift_pct_of_opt" in recs[0]:
                row["lp_lift_pct_mean"] = float(np.mean([r["lp_lift_pct_of_opt"] for r in recs]))
            if "ood_triggered" in recs[0]:
                row["ood_triggered_rate"] = float(np.mean([1.0 if r["ood_triggered"] else 0.0 for r in recs]))
            for b in BUDGET_GRID:
                bk = f"B{int(b)}"
                sn = [r["snapshots"][bk] for r in recs]
                fin_gl = [s["gap_over_lref"] * 100.0 for s in sn if math.isfinite(s["gap_over_lref"])]
                row[bk] = {
                    "cert_rate": float(np.mean([1.0 if s["certified"] else 0.0 for s in sn])),
                    "delivered_good_rate": float(np.mean([1.0 if s["delivered_good"] else 0.0 for s in sn])),
                    "delivered_not_bad_rate": float(np.mean([1.0 if s["delivered_not_bad"] else 0.0 for s in sn])),
                    "n_bad": int(sum(1 for s in sn if s["false_cert_bad"])),
                    "n_ambig": int(sum(1 for s in sn if s["false_cert_ambig"])),
                    "gap_over_lref_mean_pct": float(np.mean(fin_gl)) if fin_gl else float("inf"),
                }
            arm_table[arm] = row
        by_split[sp] = {
            "n_blocks": len(sub),
            "pure_lp_gap_mean_pct": float(np.mean([e["pure_lp_gap_pct"] for e in sub])),
            "root_cut_gap_mean_pct": float(np.mean([e["root_cut_gap_pct"] for e in sub])),
            "arms": arm_table,
        }

    # Save target-level ID vectors for exact global 4-hypothesis Holm synthesis
    evals_id = [e for e in evals if e["item"]["split"] == "test_id"]
    target_id_vectors: Dict[str, Dict[str, List[float]]] = {}
    if evals_id:
        for arm in ALL_ARMS:
            target_id_vectors[arm] = {
                "y_primary": _target_averaged_vectors(evals_id, arm, "y_primary")[1].tolist(),
                "y_opt": _target_averaged_vectors(evals_id, arm, "y_opt")[1].tolist(),
                "y_raw": _target_averaged_vectors(evals_id, arm, "y_raw")[1].tolist(),
                "t_disc_lref": _target_averaged_vectors(evals_id, arm, "t_disc_lref")[1].tolist(),
                "t_disc_uref": _target_averaged_vectors(evals_id, arm, "t_disc_uref")[1].tolist(),
            }

    summary = {
        "schema_version": "optionc_study2_confirmation_v2",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "family": family,
        "spec": cfg,
        "n_archives_used": int(n_archives),
        "n_blocks_loaded": len(evals),
        "total_core_hours_paid_allocated": float(sum(r["core_hours_eff_workers_wall"] for r in receipts)),
        "total_core_hours_item_wall_sum": float(sum(r["core_hours_item_wall_sum"] for r in receipts)),
        "stage2_archive_diagnostics": s2_diags,
        "by_split": by_split,
        "target_id_vectors": target_id_vectors,
        "receipts": receipts,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_json} (blocks={len(evals)}, paid_ch={summary['total_core_hours_paid_allocated']:.3f}h)", flush=True)
    return summary


def run_global_holm(mmcn_json: Path, mcnf_json: Path, out_json: Path) -> Dict[str, Any]:
    """Compute ONE study-wide 4-hypothesis Holm adjustment (H_III_1, H_III_2, H_III_3, H_cross; FWER=0.05)."""
    d3 = json.loads(mmcn_json.read_text(encoding="utf-8"))
    d2 = json.loads(mcnf_json.read_text(encoding="utf-8"))
    v3 = d3["target_id_vectors"]
    v2 = d2["target_id_vectors"]

    # H_III_1: OptSet-Coord-EB >= 25% reduction in Y_primary vs Cold-Start, Nearest-Context, OptSet-LPThresh
    h1_cold = paired_target_margin_test(v3["OptSet-Coord-EB"]["y_primary"], v3["Cold-Start"]["y_primary"], rel_margin=0.25)
    h1_nn = paired_target_margin_test(v3["OptSet-Coord-EB"]["y_primary"], v3["Nearest-Context"]["y_primary"], rel_margin=0.25)
    h1_lp = paired_target_margin_test(v3["OptSet-Coord-EB"]["y_primary"], v3["OptSet-LPThresh"]["y_primary"], rel_margin=0.25)
    p_h1_t = max(h1_cold["p_one_sided_t"], h1_nn["p_one_sided_t"], h1_lp["p_one_sided_t"])
    p_h1_b = max(h1_cold["p_one_sided_boot"], h1_nn["p_one_sided_boot"], h1_lp["p_one_sided_boot"])

    # H_III_2: OptSet-Coord-EB >= 25% reduction in Y_primary vs CS-Cold & CS-WarmLocPred
    #          AND strict reference-robust discovery T_disc_loc^{L_ref} < T_disc_full^{U_ref} vs BOTH
    h2_csc = paired_target_margin_test(v3["OptSet-Coord-EB"]["y_primary"], v3["CS-Cold"]["y_primary"], rel_margin=0.25)
    h2_csw = paired_target_margin_test(v3["OptSet-Coord-EB"]["y_primary"], v3["CS-WarmLocPred"]["y_primary"], rel_margin=0.25)
    h2_dc = paired_target_margin_test(v3["OptSet-Coord-EB"]["t_disc_lref"], v3["CS-Cold"]["t_disc_uref"], rel_margin=0.0)
    h2_dw = paired_target_margin_test(v3["OptSet-Coord-EB"]["t_disc_lref"], v3["CS-WarmLocPred"]["t_disc_uref"], rel_margin=0.0)
    p_h2_t = max(h2_csc["p_one_sided_t"], h2_csw["p_one_sided_t"], h2_dc["p_one_sided_t"], h2_dw["p_one_sided_t"])
    p_h2_b = max(h2_csc["p_one_sided_boot"], h2_csw["p_one_sided_boot"], h2_dc["p_one_sided_boot"], h2_dw["p_one_sided_boot"])

    # H_III_3: OptSet-Coord-Equiv (zero arc IDs) >= 25% reduction in Y_primary vs Cold, NN, OptSet-LPThresh, CS-WarmLocPred
    h3_cold = paired_target_margin_test(v3["OptSet-Coord-Equiv"]["y_primary"], v3["Cold-Start"]["y_primary"], rel_margin=0.25)
    h3_nn = paired_target_margin_test(v3["OptSet-Coord-Equiv"]["y_primary"], v3["Nearest-Context"]["y_primary"], rel_margin=0.25)
    h3_lp = paired_target_margin_test(v3["OptSet-Coord-Equiv"]["y_primary"], v3["OptSet-LPThresh"]["y_primary"], rel_margin=0.25)
    h3_csw = paired_target_margin_test(v3["OptSet-Coord-Equiv"]["y_primary"], v3["CS-WarmLocPred"]["y_primary"], rel_margin=0.25)
    p_h3_t = max(h3_cold["p_one_sided_t"], h3_nn["p_one_sided_t"], h3_lp["p_one_sided_t"], h3_csw["p_one_sided_t"])
    p_h3_b = max(h3_cold["p_one_sided_boot"], h3_nn["p_one_sided_boot"], h3_lp["p_one_sided_boot"], h3_csw["p_one_sided_boot"])

    # H_cross: Profile III vs Profile II structural crossover (Welch two-sample one-sided t-test + bootstrap)
    def _welch_interaction(s3: np.ndarray, s2: np.ndarray, seed: int = 2026) -> Dict[str, Any]:
        res = stats.ttest_ind(s3, s2, equal_var=False, alternative="greater")
        rng = np.random.default_rng(seed)
        b3 = np.mean(s3[rng.integers(0, s3.size, size=(10000, s3.size))], axis=1)
        b2 = np.mean(s2[rng.integers(0, s2.size, size=(10000, s2.size))], axis=1)
        diff_b = b3 - b2
        return {
            "mean_saving_profile_III": float(np.mean(s3)),
            "mean_saving_profile_II": float(np.mean(s2)),
            "interaction_diff_s": float(np.mean(s3) - np.mean(s2)),
            "t_stat": float(res.statistic),
            "df": float(res.df),
            "p_one_sided_t": float(res.pvalue),
            "p_one_sided_boot": float((1 + np.sum(diff_b <= 0.0)) / 10001.0),
        }

    s3_csw = np.asarray(v3["CS-WarmLocPred"]["y_primary"]) - np.asarray(v3["OptSet-Coord-EB"]["y_primary"])
    s2_csw = np.asarray(v2["CS-WarmLocPred"]["y_primary"]) - np.asarray(v2["OptSet-Coord-EB"]["y_primary"])
    s3_nn = np.asarray(v3["Nearest-Context"]["y_primary"]) - np.asarray(v3["OptSet-Coord-EB"]["y_primary"])
    s2_nn = np.asarray(v2["Nearest-Context"]["y_primary"]) - np.asarray(v2["OptSet-Coord-EB"]["y_primary"])
    hc_csw = _welch_interaction(s3_csw, s2_csw, seed=20261)
    hc_nn = _welch_interaction(s3_nn, s2_nn, seed=20262)
    p_hc_t = max(hc_csw["p_one_sided_t"], hc_nn["p_one_sided_t"])
    p_hc_b = max(hc_csw["p_one_sided_boot"], hc_nn["p_one_sided_boot"])

    # Prespecified key secondary contrasts (descriptive / mechanistic isolation)
    sec_optset_vs_wit = paired_target_margin_test(v3["OptSet-Coord-EB"]["y_primary"], v3["Witness-Coord-EB"]["y_primary"], rel_margin=0.0)
    sec_optset_vs_lpuncal = paired_target_margin_test(v3["OptSet-Coord-EB"]["y_primary"], v3["LP-Thresh-1e-4"]["y_primary"], rel_margin=0.0)
    sec_mcnf_csw_vs_optset = paired_target_margin_test(v2["CS-WarmLocPred"]["y_primary"], v2["OptSet-Coord-EB"]["y_primary"], rel_margin=0.0)
    sec_mcnf_nn_vs_optset = paired_target_margin_test(v2["Nearest-Context"]["y_primary"], v2["OptSet-Coord-EB"]["y_primary"], rel_margin=0.0)

    out = {
        "schema_version": "optionc_study2_global_holm_v2",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "total_paid_core_hours_combined": float(d3["total_core_hours_paid_allocated"] + d2["total_core_hours_paid_allocated"]),
        "total_item_wall_core_hours_combined": float(d3["total_core_hours_item_wall_sum"] + d2["total_core_hours_item_wall_sum"]),
        "hard_cap_satisfied": bool(d3["total_core_hours_paid_allocated"] + d2["total_core_hours_paid_allocated"] <= HARD_CAP_PAID_CORE_HOURS),
        "global_holm_fwer_0.05_t": holm_step_down(
            {"H_III_1": p_h1_t, "H_III_2": p_h2_t, "H_III_3": p_h3_t, "H_cross": p_hc_t}, alpha=0.05
        ),
        "global_holm_fwer_0.05_boot": holm_step_down(
            {"H_III_1": p_h1_b, "H_III_2": p_h2_b, "H_III_3": p_h3_b, "H_cross": p_hc_b}, alpha=0.05
        ),
        "components": {
            "H_III_1": {"vs_Cold": h1_cold, "vs_NN": h1_nn, "vs_OptSetLP": h1_lp},
            "H_III_2": {"vs_CS_Cold": h2_csc, "vs_CS_Warm": h2_csw, "disc_vs_CS_Cold": h2_dc, "disc_vs_CS_Warm": h2_dw},
            "H_III_3": {"Equiv_vs_Cold": h3_cold, "Equiv_vs_NN": h3_nn, "Equiv_vs_OptSetLP": h3_lp, "Equiv_vs_CS_Warm": h3_csw},
            "H_cross": {"saving_vs_CS_Warm": hc_csw, "saving_vs_NN": hc_nn},
        },
        "secondary_mechanistic_contrasts": {
            "MMCN_OptSetEB_vs_WitnessEB": sec_optset_vs_wit,
            "MMCN_OptSetEB_vs_UncalLP1e4": sec_optset_vs_lpuncal,
            "MCNF_CSWarm_vs_OptSetEB": sec_mcnf_csw_vs_optset,
            "MCNF_NN_vs_OptSetEB": sec_mcnf_nn_vs_optset,
        },
    }
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["global_holm_fwer_0.05_t"], indent=2), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=list(FAMILY_SPECS), default="mmcn_p1")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pm = sub.add_parser("verify-manifest")
    pm.add_argument("--out-json", type=Path, default=None)

    for name, def_tl in (("stage1-ref", 150.0), ("stage1b-warm", 90.0), ("stage2c-cal", 120.0), ("stage3-eval", 30.0)):
        p = sub.add_parser(name)
        p.add_argument("--work-dir", type=Path, required=True)
        p.add_argument("--start-idx", type=int, required=True)
        p.add_argument("--end-idx", type=int, required=True)
        p.add_argument("--workers", type=int, default=16)
        p.add_argument("--shard-id", type=str, required=True)
        p.add_argument("--time-limit", type=float, default=def_tl)
        if name == "stage3-eval":
            p.add_argument("--n-archives", type=int, default=N_ARCHIVES)

    for name in ("stage2a-train-loc", "stage2b-fit-lstm"):
        p = sub.add_parser(name)
        p.add_argument("--work-dir", type=Path, required=True)
        p.add_argument("--workers", type=int, default=3)

    p2d = sub.add_parser("stage2d-finalize")
    p2d.add_argument("--work-dir", type=Path, required=True)

    pg = sub.add_parser("check-budget-gate")
    pg.add_argument("--work-dir-mmcn", type=Path, required=True)
    pg.add_argument("--work-dir-mcnf", type=Path, required=True)
    pg.add_argument("--out-json", type=Path, default=None)

    pa = sub.add_parser("aggregate")
    pa.add_argument("--work-dir", type=Path, required=True)
    pa.add_argument("--out-json", type=Path, required=True)
    pa.add_argument("--n-archives", type=int, default=N_ARCHIVES)

    ph = sub.add_parser("global-holm")
    ph.add_argument("--mmcn-json", type=Path, required=True)
    ph.add_argument("--mcnf-json", type=Path, required=True)
    ph.add_argument("--out-json", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "verify-manifest":
        mf = build_confirmation_manifest(args.family)
        compact = {k: mf[k] for k in ("family", "n_archives", "n_arms", "arms", "n_ref_items", "n_trn_items", "n_cal_items", "n_target_items", "n_eval_blocks", "n_unique_seeds", "explicit_seeds")}
        if args.out_json:
            args.out_json.write_text(json.dumps(compact, indent=2), encoding="utf-8")
        print(json.dumps({k: v for k, v in compact.items() if k != "explicit_seeds"}, indent=2))
    elif args.cmd == "stage1-ref":
        run_stage1_ref(args.family, args.work_dir, args.start_idx, args.end_idx, args.workers, args.shard_id, args.time_limit)
    elif args.cmd == "stage2a-train-loc":
        run_stage2a_train_loc(args.family, args.work_dir, args.workers)
    elif args.cmd == "stage1b-warm":
        run_stage1b_trn_warm(args.family, args.work_dir, args.start_idx, args.end_idx, args.workers, args.shard_id, args.time_limit)
    elif args.cmd == "stage2b-fit-lstm":
        run_stage2b_fit_lstm(args.family, args.work_dir, args.workers)
    elif args.cmd == "stage2c-cal":
        run_stage2c_cal_all(args.family, args.work_dir, args.start_idx, args.end_idx, args.workers, args.shard_id)
    elif args.cmd == "stage2d-finalize":
        run_stage2d_finalize(args.family, args.work_dir)
    elif args.cmd == "check-budget-gate":
        check_budget_gate(args.work_dir_mmcn, args.work_dir_mcnf, args.out_json)
    elif args.cmd == "aggregate":
        aggregate_family(args.family, args.work_dir, args.out_json, n_archives=args.n_archives)
    elif args.cmd == "global-holm":
        run_global_holm(args.mmcn_json, args.mcnf_json, args.out_json)


if __name__ == "__main__":
    main()
