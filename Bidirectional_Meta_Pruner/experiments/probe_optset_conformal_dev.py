#!/usr/bin/env python3
"""Dev-Only Diagnostic: Optimality-Set Conformal Localization (OptSet-Loc) vs. Single-Witness & LP-Thresh.

Tests exact finite-sample distribution-free Optimality-Set Conformal Calibration:
  Given ANY frozen nested family R_gamma(C) (monotone increasing in gamma, R_inf = {0,1}^d_b):
    bar_gamma_i = min { gamma in Grid : U(R_gamma(C_i)) <= (1 + r_cut) * L_{ref,i} }  (or inf if none).
  Because U(R_gamma) <= (1 + r_cut) L_{ref,i} => K_i(r_cut) cap R_gamma(C_i) != empty deterministically,
  bar_gamma_i >= gamma*(C_i) holds WITHOUT assuming unique optima, and split-conformal quantile
  hat_gamma = bar_gamma_{(k)} guarantees P(K_new(r_cut) cap R_{hat_gamma}(C_new) != empty | H_trn) >= 1 - delta.

Compares on EXISTING dev archives (zero confirmation seeds touched):
  - OptSet-Coord-Equiv   (3-seed equivariant MLP ensemble, nested log-odds w_e >= gamma)
  - OptSet-Coord-EB      (3-seed EB MLP ensemble, nested log-odds w_e >= gamma)
  - OptSet-LR-Equiv      (single-row Theorem 2(b) cut S_LR <= tau calibrated via OptSet!)
  - OptSet-Coord+LR-Equiv(joint OptSet: calibrated Coord + calibrated LR cut via nested scale!)
  - OptSet-LPThresh      (exact same OptSet calibration on zero-archive y_lp <= theta)
  - LP-Thresh-1e-4       (uncalibrated heuristic control)
  - Coord-Loc-Equiv-Ens  (single-witness conformal with 3-seed ensemble, for clean ablation!)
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
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import pickle
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.benchmarks.optionc_loose_lp_families import (
    MCNFInstance,
    build_mcnf_highs,
    generate_mcnf_instance,
    generate_mmcn_instance,
    solve_lp_value,
)
from src.stalactite.calibration import calibrate_split_conformal, required_eps_r_for_stat_quality
from src.stalactite.mcnf_localization import (
    EPS_FP,
    PROB_CLAMP,
    chernoff_lr_log2_cardinality_bound,
    extract_mcnf_predecision_features,
    train_mcnf_localization_model,
)
from src.baselines.conformal_early_stopping import record_mcnf_solver_trace
from src.baselines.study2_audit import clopper_pearson_ci, compute_lp_threshold_bounds, evaluate_arm_trace_atomic

R_CUT = 0.01
R_TARGET = 0.02
DELTA_CUT = 0.05
EPS_R_TARGET = required_eps_r_for_stat_quality(R_TARGET, R_CUT)

# Strictly nested grids ordered MOST aggressive -> LEAST aggressive (last element = full domain!)
GAMMA_GRID: Tuple[float, ...] = (
    0.4, 0.7, 1.0, 1.3, 1.6, 1.9, 2.2, 2.5, 2.9, 3.3, 3.8, 4.4, 5.0, 5.8, 6.8, float("inf")
)
LR_SCALE_GRID: Tuple[float, ...] = (
    0.05, 0.10, 0.18, 0.28, 0.40, 0.55, 0.72, 0.92, 1.15, 1.45, 1.85, 2.40, 3.20, 4.50, 7.00, float("inf")
)
LP_THETA_GRID: Tuple[float, ...] = (
    0.20, 0.15, 0.10, 0.05, 0.02, 0.01, 1e-4, -1.0
)


def make_dev_inst(family: str, item: Dict[str, Any]) -> MCNFInstance:
    if family == "mmcn_p1":
        return generate_mmcn_instance(
            seed=int(item["seed"]),
            n_hubs=5, n_spokes=13, n_direct_express=38, n_comm=38,
            fixed_ratio=9.5, cap_tightness=2.25,
            instance_id=str(item["instance_id"]), ood_mode=item.get("ood_mode"),
        )
    return generate_mcnf_instance(
        seed=int(item["seed"]),
        n_nodes=15, n_arcs=60, n_comm=26,
        fixed_ratio=12.0, cap_tightness=2.4,
        instance_id=str(item["instance_id"]), ood_mode=item.get("ood_mode"),
    )


def _ens_predict_p(models: Sequence[Any], feats: Any) -> np.ndarray:
    ps = [np.clip(m.predict(feats).p_arc, PROB_CLAMP, 1.0 - PROB_CLAMP) for m in models]
    # Average logits for calibrated probability pooling
    logits = np.mean([np.log(p / (1.0 - p)) for p in ps], axis=0)
    p = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
    return np.clip(p, PROB_CLAMP, 1.0 - PROB_CLAMP)


def _cuts_from_gamma(p_arc: np.ndarray, gamma: float) -> Tuple[np.ndarray, np.ndarray, List[Any], int]:
    E = p_arc.size
    lb = np.zeros(E, dtype=np.float64)
    ub = np.ones(E, dtype=np.float64)
    if not math.isfinite(gamma):
        return lb, ub, [], 0
    w = np.abs(np.log(p_arc / (1.0 - p_arc)))
    y_hat = (p_arc >= 0.5).astype(np.float64)
    fix_mask = w >= float(gamma) - EPS_FP
    lb = np.where(fix_mask, y_hat, 0.0)
    ub = np.where(fix_mask, y_hat, 1.0)
    return lb, ub, [], int(np.sum(fix_mask))


def _cuts_from_lr_scale(p_arc: np.ndarray, lr_scale: float, s_lr: float) -> Tuple[np.ndarray, np.ndarray, List[Any], int]:
    E = p_arc.size
    lb = np.zeros(E, dtype=np.float64)
    ub = np.ones(E, dtype=np.float64)
    if not math.isfinite(lr_scale):
        return lb, ub, [], 0
    tau_eff = float(lr_scale) * float(s_lr) + EPS_FP
    w = np.abs(np.log(p_arc / (1.0 - p_arc)))
    y_hat = (p_arc >= 0.5).astype(np.float64)
    coeffs = np.log((1.0 - p_arc) / p_arc)
    rhs = float(tau_eff - float(np.sum(w[y_hat >= 0.5])))
    wt_rows = [(np.arange(E, dtype=np.int32), coeffs, float("-inf"), rhs)]
    fix_mask = w > tau_eff
    lb = np.where(fix_mask, y_hat, 0.0)
    ub = np.where(fix_mask, y_hat, 1.0)
    return lb, ub, wt_rows, int(np.sum(fix_mask))


def _cuts_from_lp_theta(y_lp: np.ndarray, theta: float) -> Tuple[np.ndarray, np.ndarray, List[Any], int]:
    E = y_lp.size
    lb = np.zeros(E, dtype=np.float64)
    if theta < 0.0:
        return lb, np.ones(E, dtype=np.float64), [], 0
    ub = np.where(y_lp <= float(theta), 0.0, 1.0)
    return lb, ub, [], int(np.sum(ub == 0.0))


def _check_restricted_feasible_rcut(
    inst: MCNFInstance,
    lb: np.ndarray,
    ub: np.ndarray,
    wt_rows: List[Any],
    l_ref: float,
    r_cut: float = R_CUT,
    cal_solve_cap: float = 12.0,
) -> bool:
    """Strictly conservative feasibility check: U(R) <= (1 + r_cut) * L_ref within cal_solve_cap."""
    if not (math.isfinite(l_ref) and l_ref > 1e-9):
        return False
    thresh = (1.0 + float(r_cut)) * float(l_ref) + 1e-6
    h, _ = build_mcnf_highs(inst, lp_relaxation=False, bin_lb_ub=(lb, ub), extra_weighted_rows=wt_rows)
    h.setOptionValue("time_limit", float(cal_solve_cap))
    h.setOptionValue("mip_rel_gap", 1e-4)
    # Stop as soon as ANY feasible incumbent achieves objective <= thresh!
    import highspy

    hit = [False]

    def _cb(cb_type, message, data_out, data_in, user_data):
        try:
            u = float(data_out.mip_primal_bound)
            l = float(data_out.mip_dual_bound)
        except Exception:
            return
        if math.isfinite(u) and u <= thresh:
            hit[0] = True
            data_in.user_interrupt = 1
        elif math.isfinite(l) and l > thresh + 1e-5:
            # Restricted dual bound already proves no solution in R can beat thresh -> abort early!
            data_in.user_interrupt = 1

    h.setCallback(_cb, None)
    h.startCallback(highspy.cb.HighsCallbackType.kCallbackMipImprovingSolution)
    h.startCallback(highspy.cb.HighsCallbackType.kCallbackMipInterrupt)
    h.run()
    if hit[0]:
        return True
    info = h.getInfo()
    if getattr(info, "primal_solution_status", 0) == 2:
        u_fin = float(info.objective_function_value)
        if math.isfinite(u_fin) and u_fin <= thresh:
            return True
    return False


def _calibrate_one_cal_item(args: Tuple[str, Dict[str, Any], float, np.ndarray, np.ndarray, np.ndarray, float]) -> Dict[str, Any]:
    """Binary-search minimum valid index in each nested grid for one cal instance."""
    family, item, l_ref, y_lp, p_eq, p_eb, s_lr_eq = args
    inst = make_dev_inst(family, item)

    def _bsearch(n_grid: int, eval_fn) -> int:
        # Index 0 = most aggressive, n_grid-1 = full domain (always valid if l_ref valid; checked!)
        lo, hi = 0, n_grid - 1
        best = n_grid - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if mid == n_grid - 1:
                # Full domain check (or guaranteed fallback index)
                best = min(best, mid)
                hi = mid - 1
                continue
            if eval_fn(mid):
                best = mid
                hi = mid - 1
            else:
                lo = mid + 1
        return best

    idx_eq = _bsearch(
        len(GAMMA_GRID),
        lambda m: _check_restricted_feasible_rcut(inst, *_cuts_from_gamma(p_eq, GAMMA_GRID[m])[:3], l_ref),
    )
    idx_eb = _bsearch(
        len(GAMMA_GRID),
        lambda m: _check_restricted_feasible_rcut(inst, *_cuts_from_gamma(p_eb, GAMMA_GRID[m])[:3], l_ref),
    )
    idx_lr = _bsearch(
        len(LR_SCALE_GRID),
        lambda m: _check_restricted_feasible_rcut(inst, *_cuts_from_lr_scale(p_eq, LR_SCALE_GRID[m], s_lr_eq)[:3], l_ref),
    )
    idx_lp = _bsearch(
        len(LP_THETA_GRID),
        lambda m: _check_restricted_feasible_rcut(inst, *_cuts_from_lp_theta(y_lp, LP_THETA_GRID[m])[:3], l_ref),
    )
    return {
        "local_idx": int(item["local_idx"]),
        "idx_eq": int(idx_eq),
        "idx_eb": int(idx_eb),
        "idx_lr": int(idx_lr),
        "idx_lp": int(idx_lp),
    }


def _eval_one_target(args: Tuple[str, Dict[str, Any], Dict[str, Any], float]) -> Dict[str, Any]:
    family, ref_rec, bundle, budget_sec = args
    item = ref_rec["item"]
    inst = make_dev_inst(family, item)
    u_ref = float(ref_rec["u_ref"])
    l_ref = float(ref_rec["l_ref"])
    y_ref = ref_rec["cold_trace"].y_final

    arms = (
        "LP-Thresh-1e-4",
        "OptSet-LPThresh",
        "OptSet-Coord-Equiv",
        "OptSet-Coord-EB",
        "OptSet-LR-Equiv",
        "Witness-Coord-Equiv-Ens",
    )
    rng = np.random.default_rng(int(item["seed"]) * 29 + 909)
    order = rng.permutation(list(arms)).tolist()
    out: Dict[str, Any] = {}

    for arm in order:
        arm_t0 = time.monotonic()
        deadline = arm_t0 + float(budget_sec)

        if arm == "LP-Thresh-1e-4":
            bnds, ov, n_fix = compute_lp_threshold_bounds(inst, theta=1e-4, deadline_monotonic=deadline)
            wt_rows = []
            ctype = "uncalibrated_lp_claim"
        elif arm == "OptSet-LPThresh":
            th = float(bundle["theta_lp"])
            if th < 0.0:
                bnds = (np.zeros(inst.n_arcs), np.ones(inst.n_arcs))
                ov, n_fix = 0.0, 0
            else:
                bnds, ov, n_fix = compute_lp_threshold_bounds(inst, theta=th, deadline_monotonic=deadline)
            wt_rows = []
            ctype = "restricted_conformal"
        elif arm in ("OptSet-Coord-Equiv", "OptSet-Coord-EB", "OptSet-LR-Equiv", "Witness-Coord-Equiv-Ens"):
            feats = extract_mcnf_predecision_features(inst, deadline_monotonic=deadline)
            if arm == "OptSet-Coord-EB":
                p = _ens_predict_p(bundle["models_eb"], feats)
                lb, ub, wt_rows, n_fix = _cuts_from_gamma(p, bundle["gamma_eb"])
            elif arm == "OptSet-Coord-Equiv":
                p = _ens_predict_p(bundle["models_eq"], feats)
                lb, ub, wt_rows, n_fix = _cuts_from_gamma(p, bundle["gamma_eq"])
            elif arm == "OptSet-LR-Equiv":
                p = _ens_predict_p(bundle["models_eq"], feats)
                lb, ub, wt_rows, n_fix = _cuts_from_lr_scale(p, bundle["lr_scale_eq"], bundle["s_lr_eq"])
            else:
                p = _ens_predict_p(bundle["models_eq"], feats)
                lb, ub, wt_rows, n_fix = _cuts_from_gamma(p, bundle["gamma_witness_eq"])
            bnds = (lb, ub)
            ov = time.monotonic() - arm_t0
            ctype = "restricted_conformal"

        is_full = bool(bnds is not None and n_fix == 0 and len(wt_rows) == 0)
        tol = R_TARGET if is_full else EPS_R_TARGET
        tr = record_mcnf_solver_trace(
            inst,
            time_limit=budget_sec,
            mip_rel_gap=(R_TARGET / (1.0 + R_TARGET) - 1e-6) if is_full else (EPS_R_TARGET - 1e-6),
            bin_lb_ub=bnds,
            extra_weighted_rows=wt_rows if wt_rows else None,
            dt=0.25,
            arm_start_monotonic=arm_t0,
        )
        m = evaluate_arm_trace_atomic(
            tr.incumbent_events, tr.bound_events, u_ref, l_ref, R_TARGET, tol,
            is_restricted_cert=(not is_full), cert_type_restricted=ctype, budget_sec=budget_sec,
        )
        m["overhead_sec"] = float(ov)
        m["n_fixed_binaries"] = int(n_fix)
        out[arm] = m

    return {"item": item, "arms": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["mmcn_p1", "mcnf_b"], required=True)
    ap.add_argument("--existing-dev-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=60)
    args = ap.parse_args()

    t0 = time.monotonic()
    recs = [pickle.load(p.open("rb")) for p in sorted((args.existing_dev_dir / "stage1").glob("item_*.pkl"))]
    trn_recs = sorted([r for r in recs if r["item"]["split"] == "trn"], key=lambda r: int(r["item"]["local_idx"]))
    cal_recs = sorted([r for r in recs if r["item"]["split"] == "cal"], key=lambda r: int(r["item"]["local_idx"]))
    tgt_recs = [r for r in recs if r["item"]["split"].startswith("test_")]

    trn_feats = [r["feats"] for r in trn_recs]
    trn_ys = [r["cold_trace"].y_final for r in trn_recs]

    # 3-seed ensembles for tail stability
    models_eq = [train_mcnf_localization_model(trn_feats, trn_ys, seed=101 + 37 * k, include_backbone_prior=False) for k in range(3)]
    models_eb = [train_mcnf_localization_model(trn_feats, trn_ys, seed=202 + 37 * k, include_backbone_prior=True) for k in range(3)]
    s_lr_eq = float(np.mean([m.oof_scales["s_lr"] for m in models_eq]))

    # Calibrate single-witness equivalent gamma on 3-seed ensemble (for direct Score-A vs Score-B comparison!)
    witness_gammas: List[float] = []
    for r in cal_recs:
        if not r["verified_1pct"] or r["cold_trace"].y_final is None:
            witness_gammas.append(float("inf"))
            continue
        p = _ens_predict_p(models_eq, r["feats"])
        y = np.round(r["cold_trace"].y_final)
        y_hat = (p >= 0.5).astype(np.float64)
        w = np.abs(np.log(p / (1.0 - p)))
        wrong = w[y != y_hat]
        # To retain y_ref, we CANNOT fix any wrong coordinate -> need gamma > max(wrong)
        witness_gammas.append(float(np.max(wrong)) + 1e-6 if wrong.size > 0 else 0.0)
    gamma_witness_eq = float(calibrate_split_conformal(witness_gammas, delta_cut=DELTA_CUT).q_hat)

    # Parallel OptSet-Conformal calibration on 60 cal instances
    t_c0 = time.monotonic()
    cal_jobs = [
        (
            args.family,
            r["item"],
            float(r["l_ref"]),
            r["feats"].y_lp,
            _ens_predict_p(models_eq, r["feats"]),
            _ens_predict_p(models_eb, r["feats"]),
            s_lr_eq,
        )
        for r in cal_recs
    ]
    with ProcessPoolExecutor(max_workers=min(int(args.workers), len(cal_jobs))) as ex:
        cal_res = list(ex.map(_calibrate_one_cal_item, cal_jobs))
    cal_wall = time.monotonic() - t_c0

    # Split-conformal rank k=58 out of 60 on grid indices (larger index = less aggressive / larger region!)
    k_eq = int(calibrate_split_conformal([float(c["idx_eq"]) for c in cal_res], delta_cut=DELTA_CUT).q_hat)
    k_eb = int(calibrate_split_conformal([float(c["idx_eb"]) for c in cal_res], delta_cut=DELTA_CUT).q_hat)
    k_lr = int(calibrate_split_conformal([float(c["idx_lr"]) for c in cal_res], delta_cut=DELTA_CUT).q_hat)
    k_lp = int(calibrate_split_conformal([float(c["idx_lp"]) for c in cal_res], delta_cut=DELTA_CUT).q_hat)

    bundle = {
        "models_eq": models_eq,
        "models_eb": models_eb,
        "s_lr_eq": s_lr_eq,
        "gamma_eq": float(GAMMA_GRID[k_eq]),
        "gamma_eb": float(GAMMA_GRID[k_eb]),
        "lr_scale_eq": float(LR_SCALE_GRID[k_lr]),
        "theta_lp": float(LP_THETA_GRID[k_lp]),
        "gamma_witness_eq": float(gamma_witness_eq),
    }
    print(f"[OPTSET:{args.family}] cal_wall={cal_wall:.1f}s calibrated: gamma_eq={bundle['gamma_eq']} gamma_eb={bundle['gamma_eb']} lr_scale={bundle['lr_scale_eq']} theta_lp={bundle['theta_lp']} gamma_witness={gamma_witness_eq:.3f}", flush=True)

    # Evaluate on all 48 dev targets
    t_e0 = time.monotonic()
    eval_jobs = [(args.family, r, bundle, 30.0) for r in tgt_recs]
    with ProcessPoolExecutor(max_workers=min(int(args.workers), len(eval_jobs))) as ex:
        evals = list(ex.map(_eval_one_target, eval_jobs))
    eval_wall = time.monotonic() - t_e0

    by_split: Dict[str, Any] = {}
    for sp in sorted(set(e["item"]["split"] for e in evals)):
        sub = [e for e in evals if e["item"]["split"] == sp]
        n = len(sub)
        arm_s = {}
        for arm in sub[0]["arms"].keys():
            b30 = [e["arms"][arm]["snapshots"]["B30"] for e in sub]
            b10 = [e["arms"][arm]["snapshots"]["B10"] for e in sub]
            arm_s[arm] = {
                "n": n,
                "y_primary_mean_s": float(np.mean([e["arms"][arm]["y_primary"] for e in sub])),
                "y_raw_mean_s": float(np.mean([e["arms"][arm]["y_raw"] for e in sub])),
                "t_disc_lref_mean_s": float(np.mean([min(e["arms"][arm]["t_disc_lref"], 30.0) for e in sub])),
                "n_good_30": int(sum(1 for x in b30 if x["delivered_good"])),
                "n_ambig_30": int(sum(1 for x in b30 if x["false_cert_ambig"])),
                "n_bad_30": int(sum(1 for x in b30 if x["false_cert_bad"])),
                "d10_good_rate": float(np.mean([x["delivered_good"] for x in b10])),
                "gap10_over_lref_mean_pct": float(100.0 * np.mean([min(x["gap_over_lref"], 5.0) for x in b10])),
                "fixed_bin_mean": float(np.mean([e["arms"][arm]["n_fixed_binaries"] for e in sub])),
            }
        by_split[sp] = {"n": n, "arms": arm_s}

    out = {
        "family": args.family,
        "cal_wall_sec": float(cal_wall),
        "eval_wall_sec": float(eval_wall),
        "total_wall_sec": float(time.monotonic() - t0),
        "calibrated": {
            "gamma_eq": bundle["gamma_eq"],
            "gamma_eb": bundle["gamma_eb"],
            "lr_scale_eq": bundle["lr_scale_eq"],
            "theta_lp": bundle["theta_lp"],
            "gamma_witness_eq": bundle["gamma_witness_eq"],
            "cal_idx_counts": {
                "eq_inf": int(sum(1 for c in cal_res if c["idx_eq"] == len(GAMMA_GRID) - 1)),
                "eb_inf": int(sum(1 for c in cal_res if c["idx_eb"] == len(GAMMA_GRID) - 1)),
                "lr_inf": int(sum(1 for c in cal_res if c["idx_lr"] == len(LR_SCALE_GRID) - 1)),
                "lp_full": int(sum(1 for c in cal_res if c["idx_lp"] == len(LP_THETA_GRID) - 1)),
            },
        },
        "by_split": by_split,
    }
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {args.out_json} in {out['total_wall_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
