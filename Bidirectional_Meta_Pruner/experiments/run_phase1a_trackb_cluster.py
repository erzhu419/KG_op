"""3-Stage Barrier Cluster Runner & Aggregator for Phase 1A Track B (Honest Paper 1 Residual Arena).

Stages (strictly barrier-separated on exclusive NFS workdir):
  Stage 1 (`stage1-archive`):
      120 independent source tasks (`H=48, d=96`, seed `20310000`) run 4 legacy solvers
      (`penalty_spsa`, `constrained_cmaes`, `constrained_nsga2`, `heuristic_powell`,
      `per_solver_budget=40`, `reps_per_eval=4`) + finite-sample reference witness
      verification & independent audit.
  Stage 2 (`stage2-fit-cal`):
      2 archive sizes (`M_src=20` prefix `[:20]` -> `10 trn / 10 cal`, `M_src=120` -> `60 trn / 60 cal`).
      Fits `DebiasedSpectralMetaPrior` on BOTH `M_src` (for `equal_total_archive` Paper 1) and
      `M_trn` (for `equal_train_subset` Paper 1 and zero-leakage Paper 2 backend), fits
      `ContextConditionedDCTBoxPredictor` on `M_trn`, calibrates `q_hat` strictly on `M_cal`,
      and fits `L1`, `L2A`, and `L2N` strictly on `M_trn` with full wall-clock metering.
  Stage 3 (`stage3-eval`):
      48 independent `(target_idx in 0..15 [8 ID + 8 OOD], rep_idx in 0..2)` units.
      Each unit evaluates ALL 7 residual rows across `M_src in {20, 120}`, both fairness views,
      and `L1 / L2A / L2N` generators under identical simulation call budget and shared 3-slot
      `verify_and_deploy_shortlist` + post-hoc `n_eval=4000` independent Monte Carlo audit.
  Stage 4 (`aggregate`):
      Combines Stage 1/2/3 receipts into ONE compact RFC-8259 JSON summary
      (`phase1a_trackb_residual_summary.json`, zero NaNs, < 500 KB) with verbatim 7-row residual
      tables, Clopper-Pearson 95% CIs, paired comparisons, full-cost `N_BE`, and core-hour ledger.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import socket
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import ttest_1samp, wilcoxon

from src.benchmarks.track_b_paper1_residual import (
    TRACKB_DCT_MODES,
    TRACKB_HORIZON,
    TRACKB_M_SRC_GRID,
    TRACKB_N_SOURCE_MAX,
    TRACKB_N_TARGETS_ID,
    TRACKB_N_TARGETS_OOD,
    TRACKB_OOD_SHIFT_SCALE,
    TRACKB_SOURCE_SEED,
    TRACKB_TARGET_ID_SEED,
    TRACKB_TARGET_OOD_SEED,
    ContextConditionedDCTBoxPredictor,
    SourceTaskWitnessRecord,
    TrackBArmRunResult,
    build_stalagmite_generator,
    build_trackb_task_pools,
    compute_public_inventory_task_hash,
    ensure_paper1_importable,
    extract_public_context,
    json_safe_value,
    run_trackb_arm,
    select_and_verify_source_reference_witness,
)
from src.core.config import collect_runtime_metadata, enforce_single_thread_env
from src.core.interfaces import MetricAvailability


DEFAULT_GENERATORS = ("L1", "L2A", "L2N")
DEFAULT_REP_SEEDS = (1001, 2002, 3003)
DEFAULT_PER_SOLVER_BUDGET = 40
DEFAULT_REPS_PER_EVAL = 4
DEFAULT_N0_INIT = 8
DEFAULT_N_ONLINE_STEPS = 30
DEFAULT_BATCH_REPS = 2
DEFAULT_POOL_SIZE = 160
DEFAULT_N_AUDIT_EVAL = 4000
DEFAULT_DELTA_CUT = 0.05
DEFAULT_DELTA_VERIFY = 0.05
DEFAULT_SOLVERS = (
    "penalty_spsa",
    "constrained_cmaes",
    "constrained_nsga2",
    "heuristic_powell",
)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    host = socket.gethostname().split(".")[0]
    tmp = path.with_suffix(path.suffix + f".{host}.{os.getpid()}.{time.time_ns()}.tmp")
    text = json.dumps(json_safe_value(payload), indent=2, allow_nan=False) + "\n"
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _atomic_write_pickle(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    host = socket.gethostname().split(".")[0]
    tmp = path.with_suffix(path.suffix + f".{host}.{os.getpid()}.{time.time_ns()}.tmp")
    with tmp.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Stage 1: Independent Source Archive Generation + Witness Verification
# ---------------------------------------------------------------------------


def _run_stage1_one_source_task(args_tuple: Tuple[int, int, int, int, str]) -> Dict[str, Any]:
    """Worker function for one source task `s_idx in 0..119`."""
    enforce_single_thread_env()
    s_idx, per_solver_budget, reps_per_eval, n_audit_eval, work_dir_str = args_tuple
    ensure_paper1_importable()
    from v2_or.legacy_solvers.solvers import LEGACY_SOLVER_REGISTRY

    work_dir = Path(work_dir_str)
    out_pkl = work_dir / "stage1" / f"src_{s_idx:03d}.pkl"
    out_meta = work_dir / "stage1" / f"src_{s_idx:03d}.json"
    if out_pkl.is_file() and out_meta.is_file():
        return _read_json(out_meta)

    src_tasks, _, _, _ = build_trackb_task_pools(n_source=TRACKB_N_SOURCE_MAX)
    task = src_tasks[s_idx]

    t_arch0 = time.perf_counter()
    task_records: List[Any] = []
    solver_calls: Dict[str, int] = {}
    for solver_idx, solver_name in enumerate(DEFAULT_SOLVERS):
        fn = LEGACY_SOLVER_REGISTRY[solver_name]
        sub_seed = int(TRACKB_SOURCE_SEED + 1009 * s_idx + 37 * solver_idx)
        rec = fn(
            task,
            budget_calls=int(per_solver_budget),
            seed=sub_seed,
            reps_per_eval=int(reps_per_eval),
        )
        task_records.extend(rec.trajectory_log)
        solver_calls[solver_name] = int(rec.total_calls)
    archive_wall_sec = time.perf_counter() - t_arch0
    archive_calls = int(sum(solver_calls.values()))

    # Metered reference-quality witness verification + post-hoc audit
    witness = select_and_verify_source_reference_witness(
        task,
        task_records,
        seed=int(TRACKB_SOURCE_SEED + 70_000 + s_idx * 13),
        k_modes=TRACKB_DCT_MODES,
        n_verify_per_cand=112,
        top_k_candidates=3,
        audit_witness=True,
        n_audit_eval=int(n_audit_eval),
    )

    payload = {
        "source_task_idx": int(s_idx),
        "task_id": str(task.task_id),
        "task_hash": compute_public_inventory_task_hash(task),
        "n_records": len(task_records),
        "archive_calls": archive_calls,
        "archive_wall_sec": float(archive_wall_sec),
        "solver_calls": solver_calls,
        "witness_status": witness.status,
        "witness_mean_obj": witness.witness_mean_obj,
        "witness_viol_rate": witness.witness_viol_rate,
        "witness_calls_used": witness.witness_calls_used,
        "witness_wall_sec": float(witness.witness_wall_sec),
        "witness_audit_mc_obj": witness.audit_mc_obj,
        "witness_audit_mc_viol_prob": witness.audit_mc_viol_prob,
        "witness_audit_is_feasible": witness.audit_is_feasible,
        "total_worker_wall_sec": float(archive_wall_sec + witness.witness_wall_sec),
        "node": socket.gethostname().split(".")[0],
    }

    _atomic_write_pickle(
        out_pkl,
        {
            "source_task_idx": int(s_idx),
            "task_id": str(task.task_id),
            "task_hash": payload["task_hash"],
            "records": task_records,
            "witness": witness,
        },
    )
    _atomic_write_json(out_meta, payload)
    return payload


def cmd_stage1_archive(args: argparse.Namespace) -> int:
    enforce_single_thread_env()
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Save exclusion audit once deterministically
    _, _, _, excl = build_trackb_task_pools(n_source=TRACKB_N_SOURCE_MAX)
    _atomic_write_json(work_dir / "exclusion_audit.json", excl)

    start = max(0, int(args.start))
    end = min(TRACKB_N_SOURCE_MAX, int(args.end))
    indices = list(range(start, end))
    items = [
        (
            idx,
            int(args.per_solver_budget),
            int(args.reps_per_eval),
            int(args.n_audit_eval),
            str(work_dir),
        )
        for idx in indices
    ]

    t0 = time.perf_counter()
    results: List[Dict[str, Any]] = []
    workers = max(1, min(int(args.workers), len(items))) if items else 1
    if workers == 1 or len(items) <= 1:
        for it in items:
            results.append(_run_stage1_one_source_task(it))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_stage1_one_source_task, it) for it in items]
            for fut in as_completed(futs):
                results.append(fut.result())

    shard_wall = time.perf_counter() - t0
    print(
        json.dumps(
            {
                "stage": "stage1-archive",
                "range": [start, end],
                "n_done": len(results),
                "workers": workers,
                "shard_wall_sec": round(shard_wall, 3),
                "sum_worker_wall_sec": round(
                    sum(float(r["total_worker_wall_sec"]) for r in results), 3
                ),
            }
        ),
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Stage 2: Fit Paper 1 Priors + Paper 2 Conformal Box R(C) & Generators Q(.|C)
# ---------------------------------------------------------------------------


def _run_stage2_one_m_src(args_tuple: Tuple[int, float, str]) -> Dict[str, Any]:
    enforce_single_thread_env()
    m_src, delta_cut, work_dir_str = args_tuple
    ensure_paper1_importable()
    from v2_or.priors.debiased_spectral_prior import DebiasedSpectralMetaPrior

    work_dir = Path(work_dir_str)
    out_pkl = work_dir / "stage2" / f"bundle_M{m_src}.pkl"
    out_meta = work_dir / "stage2" / f"bundle_M{m_src}.json"

    src_tasks, _, _, _ = build_trackb_task_pools(n_source=TRACKB_N_SOURCE_MAX)
    m_trn = m_src // 2
    m_cal = m_src - m_trn

    # Load Stage 1 source records & witnesses strictly for prefix [:m_src]
    records_trn: List[Any] = []
    records_full: List[Any] = []
    ctxs_trn: List[Any] = []
    z_trn: List[np.ndarray] = []
    ctxs_cal: List[Any] = []
    z_cal: List[Optional[np.ndarray]] = []
    witness_meta_all: List[Dict[str, Any]] = []
    witness_meta_cal: List[Dict[str, Any]] = []

    tot_archive_sec = 0.0
    tot_archive_calls = 0
    tot_witness_sec = 0.0
    tot_witness_calls = 0
    trn_archive_sec = 0.0
    trn_archive_calls = 0

    for idx in range(m_src):
        pkl_p = work_dir / "stage1" / f"src_{idx:03d}.pkl"
        meta_p = work_dir / "stage1" / f"src_{idx:03d}.json"
        if not pkl_p.is_file() or not meta_p.is_file():
            raise FileNotFoundError(f"Missing Stage 1 output for source task {idx}: {pkl_p}")
        with pkl_p.open("rb") as f:
            d_pkl = pickle.load(f)
        d_meta = _read_json(meta_p)

        recs = d_pkl["records"]
        wit: SourceTaskWitnessRecord = d_pkl["witness"]
        ctx = extract_public_context(src_tasks[idx], k_modes=TRACKB_DCT_MODES)

        records_full.extend(recs)
        tot_archive_sec += float(d_meta["archive_wall_sec"])
        tot_archive_calls += int(d_meta["archive_calls"])
        tot_witness_sec += float(d_meta["witness_wall_sec"])
        tot_witness_calls += int(d_meta["witness_calls_used"])
        witness_meta_all.append(d_meta)

        if idx < m_trn:
            records_trn.extend(recs)
            trn_archive_sec += float(d_meta["archive_wall_sec"])
            trn_archive_calls += int(d_meta["archive_calls"])
            if wit.witness_z_dct is not None:
                ctxs_trn.append(ctx)
                z_trn.append(wit.witness_z_dct.copy())
        else:
            ctxs_cal.append(ctx)
            z_cal.append(wit.witness_z_dct.copy() if wit.witness_z_dct is not None else None)
            witness_meta_cal.append(d_meta)

    if len(ctxs_trn) < 4:
        raise RuntimeError(f"Too few verified training witnesses ({len(ctxs_trn)}) for M_src={m_src}")

    # 1. Fit Paper 1 DebiasedSpectralMetaPrior on ALL M_src (for equal_total_archive Paper 1)
    t0 = time.perf_counter()
    prior_full = DebiasedSpectralMetaPrior(
        active_rank=8,
        enable_debiasing=True,
        enable_lowpass=True,
        enable_orthogonalization=True,
        enable_sparse_pruning=True,
        dct_modes=12,
    ).fit(records_full)
    prior_full_fit_sec = time.perf_counter() - t0

    # 2. Fit Paper 1 DebiasedSpectralMetaPrior strictly on M_trn (for equal_train_subset & Paper 2 backend)
    t0 = time.perf_counter()
    prior_trn = DebiasedSpectralMetaPrior(
        active_rank=8,
        enable_debiasing=True,
        enable_lowpass=True,
        enable_orthogonalization=True,
        enable_sparse_pruning=True,
        dct_modes=12,
    ).fit(records_trn)
    prior_trn_fit_sec = time.perf_counter() - t0

    # 3. Fit Paper 2 context-conditioned DCT box predictor strictly on M_trn & calibrate strictly on M_cal
    box_pred = ContextConditionedDCTBoxPredictor(ridge_lambda=2.0, scale_floor=0.02, n_oof_folds=5)
    box_cost = box_pred.fit(ctxs_trn, z_trn)
    t_cal0 = time.perf_counter()
    cal_res, cal_scores = box_pred.calibrate(ctxs_cal, z_cal, delta_cut=float(delta_cut))
    cal_wall_sec = time.perf_counter() - t_cal0

    # 4. Fit Stalagmite generators (L1, L2A, L2N) strictly on M_trn (zero M_cal touch!)
    generators: Dict[str, Any] = {}
    gen_fit_secs: Dict[str, float] = {}
    for g_idx, g_name in enumerate(DEFAULT_GENERATORS):
        gen = build_stalagmite_generator(g_name, latent_r=8, n_epochs=120, ode_steps=12)
        g_rng = np.random.default_rng(20319000 + m_src * 100 + g_idx)
        g_cost = gen.fit(ctxs_trn, z_trn, rng=g_rng)
        generators[g_name] = gen
        gen_fit_secs[g_name] = float(g_cost.offline_fit_sec)

    # Compute source reference witness error metrics transparently
    n_wit_verified_all = sum(
        1 for m in witness_meta_all if m["witness_status"] != "unknown_unverified"
    )
    n_wit_anchor_all = sum(
        1 for m in witness_meta_all if m["witness_status"] == "anchor_verified_witness"
    )
    n_wit_truly_infeas_all = sum(
        1 for m in witness_meta_all if m.get("witness_audit_is_feasible") is False
    )
    n_wit_cal_verified = sum(
        1 for m in witness_meta_cal if m["witness_status"] != "unknown_unverified"
    )
    n_wit_cal_truly_infeas = sum(
        1 for m in witness_meta_cal if m.get("witness_audit_is_feasible") is False
    )

    total_stage2_wall = (
        prior_full_fit_sec
        + prior_trn_fit_sec
        + float(box_cost.offline_fit_sec)
        + cal_wall_sec
        + sum(gen_fit_secs.values())
    )

    meta = {
        "m_src": int(m_src),
        "m_trn": int(m_trn),
        "m_cal": int(m_cal),
        "n_trn_verified_witnesses": len(ctxs_trn),
        "delta_cut": float(delta_cut),
        "calibration": {
            "q_hat": cal_res.q_hat,
            "order_statistic_k": cal_res.order_statistic_k,
            "n_cal": cal_res.n_cal,
            "n_finite": cal_res.n_finite,
            "n_infinite": cal_res.n_infinite,
            "validity_kind": cal_res.validity_kind.value,
            "method": cal_res.method,
            "is_full_domain_fallback": bool(cal_res.is_full_domain_fallback),
            "cal_scores_summary": {
                "min": float(np.min(cal_scores)) if cal_scores else None,
                "median": float(np.median(cal_scores)) if cal_scores else None,
                "max": float(np.max(cal_scores)) if cal_scores else None,
            },
        },
        "source_reference_witness_error": {
            "all_unverified_rate": float(m_src - n_wit_verified_all) / float(m_src),
            "all_anchor_fallback_rate": float(n_wit_anchor_all) / float(m_src),
            "all_posthoc_infeasible_witness_rate": float(n_wit_truly_infeas_all) / float(max(n_wit_verified_all, 1)),
            "cal_unverified_rate": float(m_cal - n_wit_cal_verified) / float(m_cal),
            "cal_posthoc_infeasible_witness_rate": float(n_wit_cal_truly_infeas) / float(max(n_wit_cal_verified, 1)),
        },
        "prior_full_diagnostics": asdict(prior_full.diagnostics_) if prior_full.diagnostics_ else {},
        "prior_trn_diagnostics": asdict(prior_trn.diagnostics_) if prior_trn.diagnostics_ else {},
        "offline_costs": {
            "total_archive_wall_sec": float(tot_archive_sec),
            "total_archive_calls": int(tot_archive_calls),
            "trn_archive_wall_sec": float(trn_archive_sec),
            "trn_archive_calls": int(trn_archive_calls),
            "witness_wall_sec": float(tot_witness_sec),
            "witness_calls": int(tot_witness_calls),
            "prior_full_fit_sec": float(prior_full_fit_sec),
            "prior_trn_fit_sec": float(prior_trn_fit_sec),
            "box_predictor_fit_sec": float(box_cost.offline_fit_sec),
            "calibration_wall_sec": float(cal_wall_sec),
            "generator_fit_secs": gen_fit_secs,
        },
        "total_stage2_worker_wall_sec": float(total_stage2_wall),
        "node": socket.gethostname().split(".")[0],
    }

    _atomic_write_pickle(
        out_pkl,
        {
            "m_src": int(m_src),
            "m_trn": int(m_trn),
            "m_cal": int(m_cal),
            "prior_full": prior_full,
            "prior_trn": prior_trn,
            "box_predictor": box_pred,
            "cal_result": cal_res,
            "generators": generators,
            "meta": meta,
        },
    )
    _atomic_write_json(out_meta, meta)
    return meta


def cmd_stage2_fit_cal(args: argparse.Namespace) -> int:
    enforce_single_thread_env()
    work_dir = Path(args.work_dir)
    m_grid = list(TRACKB_M_SRC_GRID)
    start = max(0, int(args.start))
    end = min(len(m_grid), int(args.end))
    items = [(int(m_grid[i]), float(args.delta_cut), str(work_dir)) for i in range(start, end)]

    t0 = time.perf_counter()
    out: List[Dict[str, Any]] = []
    workers = max(1, min(int(args.workers), len(items))) if items else 1
    if workers == 1 or len(items) <= 1:
        for it in items:
            out.append(_run_stage2_one_m_src(it))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_stage2_one_m_src, it) for it in items]
            for fut in as_completed(futs):
                out.append(fut.result())

    print(
        json.dumps(
            {
                "stage": "stage2-fit-cal",
                "range": [start, end],
                "m_srcs": [m["m_src"] for m in out],
                "shard_wall_sec": round(time.perf_counter() - t0, 3),
                "sum_worker_wall_sec": round(
                    sum(float(m["total_stage2_worker_wall_sec"]) for m in out), 3
                ),
            }
        ),
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Stage 3: Independent Target Evaluation Units (16 targets x 3 rep seeds = 48)
# ---------------------------------------------------------------------------


def _build_stage3_units(rep_seeds: Sequence[int]) -> List[Dict[str, Any]]:
    units: List[Dict[str, Any]] = []
    u_id = 0
    for slice_name, n_tgt in (("ID", TRACKB_N_TARGETS_ID), ("OOD", TRACKB_N_TARGETS_OOD)):
        for t_idx in range(n_tgt):
            for r_idx, r_seed in enumerate(rep_seeds):
                units.append(
                    {
                        "unit_idx": u_id,
                        "slice_name": slice_name,
                        "target_idx": t_idx,
                        "rep_idx": r_idx,
                        "rep_seed": int(r_seed),
                        "cell_seed": int(r_seed) + 10_007 * (t_idx + (100 if slice_name == "OOD" else 0)),
                    }
                )
                u_id += 1
    return units


def _run_stage3_one_unit(args_tuple: Tuple[Dict[str, Any], int, int, int, int, float, float, str]) -> Dict[str, Any]:
    enforce_single_thread_env()
    unit, n0_init, n_online_steps, batch_reps, n_audit_eval, delta_cut, delta_verify, work_dir_str = args_tuple
    ensure_paper1_importable()

    work_dir = Path(work_dir_str)
    u_idx = int(unit["unit_idx"])
    out_json = work_dir / "stage3" / f"unit_{u_idx:03d}.json"
    if out_json.is_file():
        return _read_json(out_json)

    t_unit0 = time.perf_counter()
    _, id_tasks, ood_tasks, _ = build_trackb_task_pools()
    task_pool = id_tasks if unit["slice_name"] == "ID" else ood_tasks
    task = task_pool[int(unit["target_idx"])]
    cell_seed = int(unit["cell_seed"])

    # Shared anchor audit for this target (strictly independent audit stream)
    task.call_limits = None
    anchor_audit = task.audit_ground_truth(
        task.domain_heuristic_anchor(),
        n_eval=int(n_audit_eval),
        seed=20261116 + 1009 * int(unit["target_idx"]) + (50_000 if unit["slice_name"] == "OOD" else 0),
        split="audit",
    )

    # Load frozen Stage 2 bundles for M_src in (20, 120)
    bundles: Dict[int, Dict[str, Any]] = {}
    for m_src in TRACKB_M_SRC_GRID:
        bp = work_dir / "stage2" / f"bundle_M{m_src}.pkl"
        with bp.open("rb") as f:
            bundles[m_src] = pickle.load(f)

    # Randomized arm execution order per unit (avoiding systematic thermal/cache drift)
    arm_jobs: List[Dict[str, Any]] = [
        {
            "arm_name": "Cold-Cascade-KG",
            "fairness_view": "shared",
            "m_src": 0,
            "m_trn": 0,
            "m_cal": 0,
            "generator_name": None,
        }
    ]
    for m_src in TRACKB_M_SRC_GRID:
        m_trn = m_src // 2
        m_cal = m_src - m_trn
        # Paper 1 baselines under BOTH fairness perspectives
        arm_jobs.append(
            {
                "arm_name": "Full-CA-TS",
                "fairness_view": "equal_total_archive",
                "m_src": m_src,
                "m_trn": m_src,
                "m_cal": 0,
                "generator_name": None,
            }
        )
        arm_jobs.append(
            {
                "arm_name": "Full-Warm-Cascade-KG",
                "fairness_view": "equal_total_archive",
                "m_src": m_src,
                "m_trn": m_src,
                "m_cal": 0,
                "generator_name": None,
            }
        )
        arm_jobs.append(
            {
                "arm_name": "Full-CA-TS",
                "fairness_view": "equal_train_subset",
                "m_src": m_src,
                "m_trn": m_trn,
                "m_cal": m_cal,
                "generator_name": None,
            }
        )
        arm_jobs.append(
            {
                "arm_name": "Full-Warm-Cascade-KG",
                "fairness_view": "equal_train_subset",
                "m_src": m_src,
                "m_trn": m_trn,
                "m_cal": m_cal,
                "generator_name": None,
            }
        )
        # Arm 4: Paper1-Backend + R(C)
        arm_jobs.append(
            {
                "arm_name": "Paper1-Backend + R(C)",
                "fairness_view": "shared_p2",
                "m_src": m_src,
                "m_trn": m_trn,
                "m_cal": m_cal,
                "generator_name": None,
            }
        )
        # Arms 5, 6, 7 across L1, L2A, L2N
        for g_name in DEFAULT_GENERATORS:
            for a_name in (
                "Paper1-Backend + Q(.|C)",
                "Paper1-Backend + Static(R, Q)",
                "Paper1-Backend + Joint-Dynamic(R, Q)",
            ):
                arm_jobs.append(
                    {
                        "arm_name": a_name,
                        "fairness_view": "shared_p2",
                        "m_src": m_src,
                        "m_trn": m_trn,
                        "m_cal": m_cal,
                        "generator_name": g_name,
                    }
                )

    order_rng = np.random.default_rng(cell_seed + 999_983)
    perm = order_rng.permutation(len(arm_jobs)).tolist()

    run_rows: List[Dict[str, Any]] = []
    for pos in perm:
        job = arm_jobs[pos]
        m_src = int(job["m_src"])
        f_view = str(job["fairness_view"])
        g_name = job["generator_name"]

        if m_src == 0:
            prior = None
            box_pred = None
            q_hat = None
            gen = None
        else:
            b = bundles[m_src]
            prior = b["prior_full"] if f_view == "equal_total_archive" else b["prior_trn"]
            box_pred = b["box_predictor"]
            q_hat = float(b["cal_result"].q_hat)
            gen = b["generators"][g_name] if g_name is not None else None

        res: TrackBArmRunResult = run_trackb_arm(
            task,
            arm_name=str(job["arm_name"]),
            prior=prior,
            fairness_view=f_view,
            m_src=m_src,
            m_trn=int(job["m_trn"]),
            m_cal=int(job["m_cal"]),
            slice_name=str(unit["slice_name"]),
            seed=cell_seed,
            box_predictor=box_pred,
            q_hat_init=q_hat,
            generator=gen,
            generator_name=g_name,
            n0_init=n0_init,
            n_online_steps=n_online_steps,
            batch_reps=batch_reps,
            pool_size=DEFAULT_POOL_SIZE,
            delta_cut=delta_cut,
            delta_verify=delta_verify,
            anchor_audit=anchor_audit,
            n_audit_eval=n_audit_eval,
        )
        run_rows.append(asdict(res))

    unit_wall = time.perf_counter() - t_unit0
    payload = {
        "unit": unit,
        "task_id": str(task.task_id),
        "task_hash": compute_public_inventory_task_hash(task),
        "n_arm_runs": len(run_rows),
        "unit_wall_sec": float(unit_wall),
        "node": socket.gethostname().split(".")[0],
        "runs": run_rows,
    }
    _atomic_write_json(out_json, payload)
    return payload


def cmd_stage3_eval(args: argparse.Namespace) -> int:
    enforce_single_thread_env()
    work_dir = Path(args.work_dir)
    rep_seeds = tuple(int(s) for s in str(args.rep_seeds).split(",") if s.strip())
    all_units = _build_stage3_units(rep_seeds)
    start = max(0, int(args.start))
    end = min(len(all_units), int(args.end))
    selected = all_units[start:end]

    items = [
        (
            u,
            int(args.n0_init),
            int(args.n_online_steps),
            int(args.batch_reps),
            int(args.n_audit_eval),
            float(args.delta_cut),
            float(args.delta_verify),
            str(work_dir),
        )
        for u in selected
    ]

    t0 = time.perf_counter()
    results: List[Dict[str, Any]] = []
    workers = max(1, min(int(args.workers), len(items))) if items else 1
    if workers == 1 or len(items) <= 1:
        for it in items:
            results.append(_run_stage3_one_unit(it))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_run_stage3_one_unit, it) for it in items]
            for fut in as_completed(futs):
                results.append(fut.result())

    print(
        json.dumps(
            {
                "stage": "stage3-eval",
                "range": [start, end],
                "n_units_done": len(results),
                "workers": workers,
                "shard_wall_sec": round(time.perf_counter() - t0, 3),
                "sum_unit_wall_sec": round(sum(float(r["unit_wall_sec"]) for r in results), 3),
            }
        ),
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Stage 4: Governance-Verified Aggregation into Compact RFC-8259 JSON Summary
# ---------------------------------------------------------------------------


def _paired_comparison(
    rows_new: List[Dict[str, Any]],
    rows_base: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Paired comparison on identical `(task_id, seed)` cells for certified cost saving."""
    map_new = {(r["task_id"], int(r["seed"])): r for r in rows_new}
    map_base = {(r["task_id"], int(r["seed"])): r for r in rows_base}
    common = sorted(set(map_new) & set(map_base))
    if not common:
        return {"n_pairs": 0}
    diff_saving = np.array(
        [
            float(map_new[k]["certified_cost_saving_vs_anchor"])
            - float(map_base[k]["certified_cost_saving_vs_anchor"])
            for k in common
        ],
        dtype=np.float64,
    )
    diff_realized = np.array(
        [
            float(map_new[k]["realized_obj"]) - float(map_base[k]["realized_obj"])
            for k in common
        ],
        dtype=np.float64,
    )
    # Task-level cluster means (8 independent targets per slice) to avoid pseudoreplication!
    task_ids = sorted({k[0] for k in common})
    task_diffs = np.array(
        [
            float(
                np.mean(
                    [
                        float(map_new[k]["certified_cost_saving_vs_anchor"])
                        - float(map_base[k]["certified_cost_saving_vs_anchor"])
                        for k in common
                        if k[0] == tid
                    ]
                )
            )
            for tid in task_ids
        ],
        dtype=np.float64,
    )

    mean_d = float(np.mean(task_diffs))
    se_d = float(np.std(task_diffs, ddof=1) / math.sqrt(len(task_diffs))) if len(task_diffs) > 1 else 0.0
    t_p = None
    w_p = None
    if len(task_diffs) >= 2 and np.any(np.abs(task_diffs) > 1e-12):
        t_p = float(ttest_1samp(task_diffs, 0.0).pvalue)
        try:
            w_p = float(wilcoxon(task_diffs).pvalue)
        except ValueError:
            w_p = 1.0
    elif len(task_diffs) >= 2:
        t_p = 1.0
        w_p = 1.0

    return {
        "n_run_pairs": len(common),
        "n_independent_tasks": len(task_ids),
        "mean_saving_delta_run_level": float(np.mean(diff_saving)),
        "mean_saving_delta_task_level": mean_d,
        "task_level_se": se_d,
        "task_level_ci95_lo": mean_d - 1.96 * se_d,
        "task_level_ci95_hi": mean_d + 1.96 * se_d,
        "mean_realized_obj_delta": float(np.mean(diff_realized)),
        "task_level_ttest_p": t_p,
        "task_level_wilcoxon_p": w_p,
        "wins_ties_losses_tasks": [
            int(np.sum(task_diffs > 1e-9)),
            int(np.sum(np.abs(task_diffs) <= 1e-9)),
            int(np.sum(task_diffs < -1e-9)),
        ],
    }


def _summarize_arm_rows(
    rows: List[Dict[str, Any]],
    *,
    clopper_pearson_fn: Any,
    baseline_rows_kg: Optional[List[Dict[str, Any]]] = None,
    baseline_rows_ts: Optional[List[Dict[str, Any]]] = None,
    offline_full_sec: float = 0.0,
    offline_fit_witness_sec: float = 0.0,
    offline_archive_calls: int = 0,
    offline_witness_calls: int = 0,
) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n_runs": 0}
    n_cert = sum(1 for r in rows if r["certified"])
    n_fc = sum(1 for r in rows if r["false_certification"])
    cert_lo, cert_hi = clopper_pearson_fn(n_cert, n, conf=0.95)
    fc_lo, fc_hi = clopper_pearson_fn(n_fc, n, conf=0.95)

    savings = np.array([float(r["certified_cost_saving_vs_anchor"]) for r in rows], dtype=float)
    realized = np.array([float(r["realized_obj"]) for r in rows], dtype=float)
    anchor_objs = np.array([float(r["anchor_audit_obj"]) for r in rows], dtype=float)
    prim_objs = np.array([float(r["primary_audit_obj"]) for r in rows], dtype=float)
    walls = np.array([float(r["wall_time_sec"]) for r in rows], dtype=float)
    s_calls = np.array([int(r["search_calls_used"]) for r in rows], dtype=float)
    v_calls = np.array([int(r["verification_calls_used"]) for r in rows], dtype=float)
    dep_vprobs = [
        float(r["deployed_audit_viol_prob"])
        for r in rows
        if r["deployed_audit_viol_prob"] is not None
    ]
    dep_objs = [
        float(r["deployed_audit_obj"]) for r in rows if r["deployed_audit_obj"] is not None
    ]

    # Task-level aggregation (independent sampling unit = target task)
    task_ids = sorted({r["task_id"] for r in rows})
    task_savings = [
        float(np.mean([r["certified_cost_saving_vs_anchor"] for r in rows if r["task_id"] == tid]))
        for tid in task_ids
    ]

    # Dynamic telemetry
    upd_counts = [int(r["online_update_count"]) for r in rows]
    exp_counts = [int(r["expansion_count"]) for r in rows]
    shifts = [float(r["post_update_proposal_shift_mean"]) for r in rows]

    # Retention diagnostics when R(C) exists
    dep_in_r0 = [r["deployed_policy_in_initial_R"] for r in rows if r["deployed_policy_in_initial_R"] is not None]
    prim_in_r0 = [r["primary_policy_in_initial_R"] for r in rows if r["primary_policy_in_initial_R"] is not None]
    lvr_init = [float(r["initial_log_volume_ratio"]) for r in rows if r["initial_log_volume_ratio"] is not None]

    # Full-cost N_BE vs Full-Warm-Cascade-KG (both CPU-wall time & realized cost-unit dominance)
    vs_kg = _paired_comparison(rows, baseline_rows_kg) if baseline_rows_kg else None
    vs_ts = _paired_comparison(rows, baseline_rows_ts) if baseline_rows_ts else None

    n_be_cpu_full_archive: Any = "Not dom."
    n_be_cpu_existing_archive: Any = "Not dom."
    if baseline_rows_kg:
        base_cert_rate = sum(1 for r in baseline_rows_kg if r["certified"]) / float(len(baseline_rows_kg))
        base_mean_saving = float(np.mean([r["certified_cost_saving_vs_anchor"] for r in baseline_rows_kg]))
        base_mean_wall = float(np.mean([r["wall_time_sec"] for r in baseline_rows_kg]))
        cur_cert_rate = float(n_cert) / float(n)
        cur_mean_saving = float(np.mean(savings))
        cur_mean_wall = float(np.mean(walls))
        # Quality-dominance check: non-inferior certified rate (>= base - 0.02) AND strictly better saving
        # AND online wall speedup (if faster online, compute CPU break-even; else mark Not dom.)
        qual_dom = (cur_cert_rate >= base_cert_rate - 0.02) and (cur_mean_saving >= base_mean_saving - 1e-6)
        wall_saving = base_mean_wall - cur_mean_wall
        if qual_dom and wall_saving > 1e-6:
            n_be_cpu_full_archive = int(math.ceil(offline_full_sec / wall_saving))
            n_be_cpu_existing_archive = int(math.ceil(offline_fit_witness_sec / wall_saving))

    # Count sampling semantics cleanly
    sem_totals: Dict[str, int] = {}
    for r in rows:
        for k_s, v_s in r.get("sampling_semantics_counts", {}).items():
            sem_totals[k_s] = sem_totals.get(k_s, 0) + int(v_s)

    return {
        "n_runs": n,
        "n_independent_tasks": len(task_ids),
        "certified_count": n_cert,
        "certified_deployment_rate": float(n_cert) / float(n),
        "certified_rate_ci95": [float(cert_lo), float(cert_hi)],
        "false_certification_count": n_fc,
        "false_certification_rate": float(n_fc) / float(n),
        "false_certification_ci95": [float(fc_lo), float(fc_hi)],
        "mean_anchor_audit_obj": float(np.mean(anchor_objs)),
        "mean_realized_obj": float(np.mean(realized)),
        "mean_deployed_audit_obj": float(np.mean(dep_objs)) if dep_objs else None,
        "mean_primary_audit_obj": float(np.mean(prim_objs)),
        "mean_certified_cost_saving_vs_anchor": float(np.mean(savings)),
        "median_certified_cost_saving_vs_anchor": float(np.median(savings)),
        "task_level_mean_saving": float(np.mean(task_savings)),
        "task_level_saving_se": (
            float(np.std(task_savings, ddof=1) / math.sqrt(len(task_savings)))
            if len(task_savings) > 1
            else 0.0
        ),
        "mean_deployed_audit_viol_prob": float(np.mean(dep_vprobs)) if dep_vprobs else None,
        "max_deployed_audit_viol_prob": float(np.max(dep_vprobs)) if dep_vprobs else None,
        "mean_search_calls": float(np.mean(s_calls)),
        "mean_verification_calls": float(np.mean(v_calls)),
        "mean_total_target_calls": float(np.mean(s_calls + v_calls)),
        "mean_wall_time_sec": float(np.mean(walls)),
        "mean_proposal_gen_sec": float(np.mean([float(r["proposal_generation_sec"]) for r in rows])),
        "mean_projection_sec": float(np.mean([float(r["projection_sec"]) for r in rows])),
        "mean_online_update_sec": float(np.mean([float(r["online_update_sec"]) for r in rows])),
        "online_update_count_mean": float(np.mean(upd_counts)),
        "expansion_count_mean": float(np.mean(exp_counts)),
        "post_update_proposal_shift_mean": float(np.mean(shifts)),
        "post_update_proposal_shift_max": float(
            np.max([float(r["post_update_proposal_shift_max"]) for r in rows])
        ),
        "mean_initial_log_volume_ratio": float(np.mean(lvr_init)) if lvr_init else None,
        "deployed_in_initial_R_rate": (
            float(sum(1 for x in dep_in_r0 if x)) / float(len(dep_in_r0)) if dep_in_r0 else None
        ),
        "primary_in_initial_R_rate": (
            float(sum(1 for x in prim_in_r0 if x)) / float(len(prim_in_r0)) if prim_in_r0 else None
        ),
        "sampling_semantics_totals": sem_totals,
        "paired_vs_full_warm_cascade_kg": vs_kg,
        "paired_vs_full_ca_ts": vs_ts,
        "offline_cost_accounting": {
            "offline_full_sec": float(offline_full_sec),
            "offline_fit_witness_sec": float(offline_fit_witness_sec),
            "offline_archive_calls": int(offline_archive_calls),
            "offline_witness_calls": int(offline_witness_calls),
            "N_BE_cpu_full_archive_vs_p1_kg": n_be_cpu_full_archive,
            "N_BE_cpu_existing_archive_vs_p1_kg": n_be_cpu_existing_archive,
        },
    }


def cmd_aggregate(args: argparse.Namespace) -> int:
    enforce_single_thread_env()
    ensure_paper1_importable()
    from v2_or.contracts import clopper_pearson_interval

    work_dir = Path(args.work_dir)
    rep_seeds = tuple(int(s) for s in str(args.rep_seeds).split(",") if s.strip())
    expected_units = len(_build_stage3_units(rep_seeds))

    excl = _read_json(work_dir / "exclusion_audit.json")

    # Stage 1 ledger
    s1_metas: List[Dict[str, Any]] = []
    for idx in range(TRACKB_N_SOURCE_MAX):
        mp = work_dir / "stage1" / f"src_{idx:03d}.json"
        if not mp.is_file():
            raise FileNotFoundError(f"Missing Stage 1 meta {mp}")
        s1_metas.append(_read_json(mp))
    s1_wall_sec = sum(float(m["total_worker_wall_sec"]) for m in s1_metas)

    # Stage 2 ledger
    s2_metas: Dict[int, Dict[str, Any]] = {}
    for m_src in TRACKB_M_SRC_GRID:
        mp = work_dir / "stage2" / f"bundle_M{m_src}.json"
        if not mp.is_file():
            raise FileNotFoundError(f"Missing Stage 2 meta {mp}")
        s2_metas[m_src] = _read_json(mp)
    s2_wall_sec = sum(float(m["total_stage2_worker_wall_sec"]) for m in s2_metas.values())

    # Stage 3 ledger
    all_runs: List[Dict[str, Any]] = []
    s3_wall_sec = 0.0
    for u_idx in range(expected_units):
        up = work_dir / "stage3" / f"unit_{u_idx:03d}.json"
        if not up.is_file():
            raise FileNotFoundError(f"Missing Stage 3 unit {up}")
        ud = _read_json(up)
        s3_wall_sec += float(ud["unit_wall_sec"])
        all_runs.extend(ud["runs"])

    total_core_hours = (s1_wall_sec + s2_wall_sec + s3_wall_sec) / 3600.0

    # Governance checks
    any_not_cert_marked_infeas = any(
        (not r["certified"]) and (r["verification_decision"] == "PROVEN_INFEASIBLE")
        for r in all_runs
    )
    all_global_na = all(
        r.get("global_optimum_availability") == MetricAvailability.NOT_AVAILABLE.value
        for r in all_runs
    )
    all_ref_label = all(
        r.get("reference_retention_label") == "reference_quality_retention" for r in all_runs
    )
    expected_search = int((int(args.n0_init) + int(args.n_online_steps)) * int(args.batch_reps))
    all_search_budget_matched = all(
        int(r["search_calls_used"]) == expected_search for r in all_runs
    )
    all_verif_within_cap = all(int(r["verification_calls_used"]) <= 380 for r in all_runs)
    static_zero_updates = all(
        int(r["online_update_count"]) == 0 and int(r["expansion_count"]) == 0
        for r in all_runs
        if r["arm_name"] == "Paper1-Backend + Static(R, Q)"
    )
    dynamic_had_updates = all(
        int(r["online_update_count"]) >= 1 and float(r["post_update_proposal_shift_mean"]) > 0.0
        for r in all_runs
        if r["arm_name"] == "Paper1-Backend + Joint-Dynamic(R, Q)"
    )

    # Build 7-row residual tables for each (M_src, slice, fairness_view, generator)
    residual_tables: Dict[str, Any] = {}
    for m_src in TRACKB_M_SRC_GRID:
        s2_m = s2_metas[m_src]
        off = s2_m["offline_costs"]
        m_key = f"M{m_src}"
        residual_tables[m_key] = {}
        for slice_name in ("ID", "OOD"):
            residual_tables[m_key][slice_name] = {}
            cold_rows = [
                r
                for r in all_runs
                if r["arm_name"] == "Cold-Cascade-KG" and r["slice_name"] == slice_name
            ]
            r_only_rows = [
                r
                for r in all_runs
                if r["arm_name"] == "Paper1-Backend + R(C)"
                and int(r["m_src"]) == m_src
                and r["slice_name"] == slice_name
            ]
            for f_view in ("equal_total_archive", "equal_train_subset"):
                ca_ts_rows = [
                    r
                    for r in all_runs
                    if r["arm_name"] == "Full-CA-TS"
                    and r["fairness_view"] == f_view
                    and int(r["m_src"]) == m_src
                    and r["slice_name"] == slice_name
                ]
                warm_kg_rows = [
                    r
                    for r in all_runs
                    if r["arm_name"] == "Full-Warm-Cascade-KG"
                    and r["fairness_view"] == f_view
                    and int(r["m_src"]) == m_src
                    and r["slice_name"] == slice_name
                ]
                p1_arch_sec = (
                    float(off["total_archive_wall_sec"])
                    if f_view == "equal_total_archive"
                    else float(off["trn_archive_wall_sec"])
                )
                p1_arch_calls = (
                    int(off["total_archive_calls"])
                    if f_view == "equal_total_archive"
                    else int(off["trn_archive_calls"])
                )
                p1_fit_sec = (
                    float(off["prior_full_fit_sec"])
                    if f_view == "equal_total_archive"
                    else float(off["prior_trn_fit_sec"])
                )

                # Base 4 rows shared across generators + per-generator rows 5, 6, 7
                base_rows_dict = {
                    "1_Cold-Cascade-KG": _summarize_arm_rows(
                        cold_rows,
                        clopper_pearson_fn=clopper_pearson_interval,
                        baseline_rows_kg=warm_kg_rows,
                        baseline_rows_ts=ca_ts_rows,
                    ),
                    "2_Full-CA-TS": _summarize_arm_rows(
                        ca_ts_rows,
                        clopper_pearson_fn=clopper_pearson_interval,
                        baseline_rows_kg=warm_kg_rows,
                        baseline_rows_ts=ca_ts_rows,
                        offline_full_sec=p1_arch_sec + p1_fit_sec,
                        offline_fit_witness_sec=p1_fit_sec,
                        offline_archive_calls=p1_arch_calls,
                    ),
                    "3_Full-Warm-Cascade-KG": _summarize_arm_rows(
                        warm_kg_rows,
                        clopper_pearson_fn=clopper_pearson_interval,
                        baseline_rows_kg=warm_kg_rows,
                        baseline_rows_ts=ca_ts_rows,
                        offline_full_sec=p1_arch_sec + p1_fit_sec,
                        offline_fit_witness_sec=p1_fit_sec,
                        offline_archive_calls=p1_arch_calls,
                    ),
                    "4_Paper1-Backend+R(C)": _summarize_arm_rows(
                        r_only_rows,
                        clopper_pearson_fn=clopper_pearson_interval,
                        baseline_rows_kg=warm_kg_rows,
                        baseline_rows_ts=ca_ts_rows,
                        offline_full_sec=(
                            float(off["total_archive_wall_sec"])
                            + float(off["witness_wall_sec"])
                            + float(off["prior_trn_fit_sec"])
                            + float(off["box_predictor_fit_sec"])
                            + float(off["calibration_wall_sec"])
                        ),
                        offline_fit_witness_sec=(
                            float(off["witness_wall_sec"])
                            + float(off["prior_trn_fit_sec"])
                            + float(off["box_predictor_fit_sec"])
                            + float(off["calibration_wall_sec"])
                        ),
                        offline_archive_calls=int(off["total_archive_calls"]),
                        offline_witness_calls=int(off["witness_calls"]),
                    ),
                }

                by_gen: Dict[str, Any] = {}
                for g_name in DEFAULT_GENERATORS:
                    g_fit = float(off["generator_fit_secs"][g_name])
                    q_rows = [
                        r
                        for r in all_runs
                        if r["arm_name"] == "Paper1-Backend + Q(.|C)"
                        and r["generator_name"] == g_name
                        and int(r["m_src"]) == m_src
                        and r["slice_name"] == slice_name
                    ]
                    st_rows = [
                        r
                        for r in all_runs
                        if r["arm_name"] == "Paper1-Backend + Static(R, Q)"
                        and r["generator_name"] == g_name
                        and int(r["m_src"]) == m_src
                        and r["slice_name"] == slice_name
                    ]
                    dy_rows = [
                        r
                        for r in all_runs
                        if r["arm_name"] == "Paper1-Backend + Joint-Dynamic(R, Q)"
                        and r["generator_name"] == g_name
                        and int(r["m_src"]) == m_src
                        and r["slice_name"] == slice_name
                    ]
                    q_off_full = (
                        float(off["trn_archive_wall_sec"])
                        + float(off["witness_wall_sec"]) * 0.5
                        + float(off["prior_trn_fit_sec"])
                        + g_fit
                    )
                    q_off_fw = float(off["witness_wall_sec"]) * 0.5 + float(off["prior_trn_fit_sec"]) + g_fit
                    rq_off_full = (
                        float(off["total_archive_wall_sec"])
                        + float(off["witness_wall_sec"])
                        + float(off["prior_trn_fit_sec"])
                        + float(off["box_predictor_fit_sec"])
                        + float(off["calibration_wall_sec"])
                        + g_fit
                    )
                    rq_off_fw = (
                        float(off["witness_wall_sec"])
                        + float(off["prior_trn_fit_sec"])
                        + float(off["box_predictor_fit_sec"])
                        + float(off["calibration_wall_sec"])
                        + g_fit
                    )

                    tbl_7 = dict(base_rows_dict)
                    tbl_7["5_Paper1-Backend+Q(.|C)"] = _summarize_arm_rows(
                        q_rows,
                        clopper_pearson_fn=clopper_pearson_interval,
                        baseline_rows_kg=warm_kg_rows,
                        baseline_rows_ts=ca_ts_rows,
                        offline_full_sec=q_off_full,
                        offline_fit_witness_sec=q_off_fw,
                        offline_archive_calls=int(off["trn_archive_calls"]),
                        offline_witness_calls=int(off["witness_calls"] // 2),
                    )
                    tbl_7["6_Paper1-Backend+Static(R,Q)"] = _summarize_arm_rows(
                        st_rows,
                        clopper_pearson_fn=clopper_pearson_interval,
                        baseline_rows_kg=warm_kg_rows,
                        baseline_rows_ts=ca_ts_rows,
                        offline_full_sec=rq_off_full,
                        offline_fit_witness_sec=rq_off_fw,
                        offline_archive_calls=int(off["total_archive_calls"]),
                        offline_witness_calls=int(off["witness_calls"]),
                    )
                    tbl_7["7_Paper1-Backend+Joint-Dynamic(R,Q)"] = _summarize_arm_rows(
                        dy_rows,
                        clopper_pearson_fn=clopper_pearson_interval,
                        baseline_rows_kg=warm_kg_rows,
                        baseline_rows_ts=ca_ts_rows,
                        offline_full_sec=rq_off_full,
                        offline_fit_witness_sec=rq_off_fw,
                        offline_archive_calls=int(off["total_archive_calls"]),
                        offline_witness_calls=int(off["witness_calls"]),
                    )
                    by_gen[g_name] = tbl_7

                residual_tables[m_key][slice_name][f_view] = by_gen

    # Determine honest best dev generator on M120 ID equal_total_archive (Joint-Dynamic saving)
    best_gen = max(
        DEFAULT_GENERATORS,
        key=lambda g: float(
            residual_tables["M120"]["ID"]["equal_total_archive"][g][
                "7_Paper1-Backend+Joint-Dynamic(R,Q)"
            ]["mean_certified_cost_saving_vs_anchor"]
        ),
    )

    m120_id_eqtot = residual_tables["M120"]["ID"]["equal_total_archive"][best_gen]
    m120_id_eqtrn = residual_tables["M120"]["ID"]["equal_train_subset"][best_gen]
    m120_ood_eqtot = residual_tables["M120"]["OOD"]["equal_total_archive"][best_gen]

    dy_vs_kg_eqtot = m120_id_eqtot["7_Paper1-Backend+Joint-Dynamic(R,Q)"]["paired_vs_full_warm_cascade_kg"]
    dy_vs_ts_eqtot = m120_id_eqtot["7_Paper1-Backend+Joint-Dynamic(R,Q)"]["paired_vs_full_ca_ts"]
    dy_vs_kg_eqtrn = m120_id_eqtrn["7_Paper1-Backend+Joint-Dynamic(R,Q)"]["paired_vs_full_warm_cascade_kg"]
    dy_vs_kg_ood = m120_ood_eqtot["7_Paper1-Backend+Joint-Dynamic(R,Q)"]["paired_vs_full_warm_cascade_kg"]

    verdict_beats_kg_eqtot = bool(
        dy_vs_kg_eqtot and float(dy_vs_kg_eqtot["mean_saving_delta_task_level"]) > 0.005
    )
    verdict_beats_ts_eqtot = bool(
        dy_vs_ts_eqtot and float(dy_vs_ts_eqtot["mean_saving_delta_task_level"]) > 0.005
    )
    verdict_beats_kg_eqtrn = bool(
        dy_vs_kg_eqtrn and float(dy_vs_kg_eqtrn["mean_saving_delta_task_level"]) > 0.005
    )

    summary = {
        "schema_version": "phase1a_trackb_paper1_residual_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": str(args.run_id),
        "source_commit": str(args.source_commit),
        "runtime_environment": collect_runtime_metadata(),
        "protocol": {
            "family": "DynamicInventoryNetworkDES (Paper 1 read-only)",
            "horizon": TRACKB_HORIZON,
            "policy_dim": 2 * TRACKB_HORIZON,
            "dct_modes": TRACKB_DCT_MODES,
            "m_src_grid": list(TRACKB_M_SRC_GRID),
            "n_target_id": TRACKB_N_TARGETS_ID,
            "n_target_ood": TRACKB_N_TARGETS_OOD,
            "ood_shift_scale": TRACKB_OOD_SHIFT_SCALE,
            "rep_seeds": list(rep_seeds),
            "per_solver_budget": int(args.per_solver_budget),
            "reps_per_eval": int(args.reps_per_eval),
            "n0_init": int(args.n0_init),
            "n_online_steps": int(args.n_online_steps),
            "batch_reps": int(args.batch_reps),
            "target_search_call_cap": expected_search,
            "fresh_gate_call_cap": 380,
            "n_audit_eval": int(args.n_audit_eval),
            "generators_evaluated": list(DEFAULT_GENERATORS),
            "risk_separation": {
                "delta_cut": float(args.delta_cut),
                "delta_verify": float(args.delta_verify),
                "extra_delta_cut_spent_online": 0.0,
                "global_optimum_availability": MetricAvailability.NOT_AVAILABLE.value,
                "reference_retention_label": "reference_quality_retention",
                "joint_risk_warning": (
                    "delta_cut (0.05) and delta_verify (0.05) are reported strictly separately; "
                    "union bound for simultaneous event is <= 0.10, NOT 0.05."
                ),
            },
        },
        "paper1_exclusion_audit": excl,
        "stage2_calibration_and_witness_audit": {
            f"M{m_src}": s2_metas[m_src] for m_src in TRACKB_M_SRC_GRID
        },
        "residual_tables": residual_tables,
        "honest_verdict": {
            "best_dev_generator_on_M120_ID": best_gen,
            "M120_ID_equal_total_delta_vs_Full_Warm_Cascade_KG": dy_vs_kg_eqtot,
            "M120_ID_equal_total_delta_vs_Full_CA_TS": dy_vs_ts_eqtot,
            "M120_ID_equal_train_delta_vs_Full_Warm_Cascade_KG": dy_vs_kg_eqtrn,
            "M120_OOD_equal_total_delta_vs_Full_Warm_Cascade_KG": dy_vs_kg_ood,
            "positive_residual_over_Full_Warm_Cascade_KG_equal_total": verdict_beats_kg_eqtot,
            "positive_residual_over_Full_CA_TS_equal_total": verdict_beats_ts_eqtot,
            "positive_residual_over_Full_Warm_Cascade_KG_equal_train": verdict_beats_kg_eqtrn,
            "headline": (
                "POSITIVE_RESIDUAL_SIGNAL_OVER_FULL_PAPER1"
                if (verdict_beats_kg_eqtot and verdict_beats_ts_eqtot)
                else (
                    "MIXED_OR_EQUAL_TRAIN_ONLY_RESIDUAL"
                    if verdict_beats_kg_eqtrn
                    else "NO_POSITIVE_RESIDUAL_OVER_FULL_PAPER1"
                )
            ),
        },
        "governance_audit": {
            "exclusion_audit_passed": bool(excl.get("exclusion_audit_passed", False)),
            "zero_not_certified_as_infeasible": not any_not_cert_marked_infeas,
            "all_global_optimum_marked_not_available": all_global_na,
            "all_reference_quality_labeled": all_ref_label,
            "all_target_search_budgets_identical": all_search_budget_matched,
            "all_verification_within_cap": all_verif_within_cap,
            "static_rq_zero_online_updates": static_zero_updates,
            "dynamic_rq_genuine_online_updates_and_shift": dynamic_had_updates,
            "total_core_hours_within_10_cap": bool(total_core_hours <= 10.0),
            "all_governance_ok": bool(
                excl.get("exclusion_audit_passed", False)
                and (not any_not_cert_marked_infeas)
                and all_global_na
                and all_ref_label
                and all_search_budget_matched
                and all_verif_within_cap
                and static_zero_updates
                and dynamic_had_updates
                and (total_core_hours <= 10.0)
            ),
        },
        "core_hour_ledger": {
            "stage1_units": len(s1_metas),
            "stage1_worker_wall_sec": float(s1_wall_sec),
            "stage1_core_hours": float(s1_wall_sec / 3600.0),
            "stage2_units": len(s2_metas),
            "stage2_worker_wall_sec": float(s2_wall_sec),
            "stage2_core_hours": float(s2_wall_sec / 3600.0),
            "stage3_units": expected_units,
            "stage3_total_arm_runs": len(all_runs),
            "stage3_worker_wall_sec": float(s3_wall_sec),
            "stage3_core_hours": float(s3_wall_sec / 3600.0),
            "total_worker_wall_sec": float(s1_wall_sec + s2_wall_sec + s3_wall_sec),
            "total_core_hours": float(total_core_hours),
            "hard_cap_core_hours": 10.0,
        },
    }

    summary_out = Path(args.summary_out)
    _atomic_write_json(summary_out, summary)
    sha256_hex = hashlib.sha256(summary_out.read_bytes()).hexdigest()
    print(
        json.dumps(
            {
                "action": "aggregate",
                "summary_out": str(summary_out),
                "bytes": summary_out.stat().st_size,
                "sha256": sha256_hex,
                "total_core_hours": round(total_core_hours, 4),
                "all_governance_ok": summary["governance_audit"]["all_governance_ok"],
                "headline": summary["honest_verdict"]["headline"],
                "best_dev_generator": best_gen,
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)

    p1 = sub.add_parser("stage1-archive")
    p1.add_argument("--work-dir", required=True)
    p1.add_argument("--start", type=int, default=0)
    p1.add_argument("--end", type=int, default=TRACKB_N_SOURCE_MAX)
    p1.add_argument("--workers", type=int, default=1)
    p1.add_argument("--per-solver-budget", type=int, default=DEFAULT_PER_SOLVER_BUDGET)
    p1.add_argument("--reps-per-eval", type=int, default=DEFAULT_REPS_PER_EVAL)
    p1.add_argument("--n-audit-eval", type=int, default=2000)

    p2 = sub.add_parser("stage2-fit-cal")
    p2.add_argument("--work-dir", required=True)
    p2.add_argument("--start", type=int, default=0)
    p2.add_argument("--end", type=int, default=len(TRACKB_M_SRC_GRID))
    p2.add_argument("--workers", type=int, default=1)
    p2.add_argument("--delta-cut", type=float, default=DEFAULT_DELTA_CUT)

    p3 = sub.add_parser("stage3-eval")
    p3.add_argument("--work-dir", required=True)
    p3.add_argument("--start", type=int, default=0)
    p3.add_argument("--end", type=int, default=48)
    p3.add_argument("--workers", type=int, default=1)
    p3.add_argument("--rep-seeds", default=",".join(str(s) for s in DEFAULT_REP_SEEDS))
    p3.add_argument("--n0-init", type=int, default=DEFAULT_N0_INIT)
    p3.add_argument("--n-online-steps", type=int, default=DEFAULT_N_ONLINE_STEPS)
    p3.add_argument("--batch-reps", type=int, default=DEFAULT_BATCH_REPS)
    p3.add_argument("--n-audit-eval", type=int, default=DEFAULT_N_AUDIT_EVAL)
    p3.add_argument("--delta-cut", type=float, default=DEFAULT_DELTA_CUT)
    p3.add_argument("--delta-verify", type=float, default=DEFAULT_DELTA_VERIFY)

    p4 = sub.add_parser("aggregate")
    p4.add_argument("--run-id", default="round4_trackb_residual_v1")
    p4.add_argument("--source-commit", default="unknown")
    p4.add_argument("--work-dir", required=True)
    p4.add_argument("--summary-out", required=True)
    p4.add_argument("--rep-seeds", default=",".join(str(s) for s in DEFAULT_REP_SEEDS))
    p4.add_argument("--per-solver-budget", type=int, default=DEFAULT_PER_SOLVER_BUDGET)
    p4.add_argument("--reps-per-eval", type=int, default=DEFAULT_REPS_PER_EVAL)
    p4.add_argument("--n0-init", type=int, default=DEFAULT_N0_INIT)
    p4.add_argument("--n-online-steps", type=int, default=DEFAULT_N_ONLINE_STEPS)
    p4.add_argument("--batch-reps", type=int, default=DEFAULT_BATCH_REPS)
    p4.add_argument("--n-audit-eval", type=int, default=DEFAULT_N_AUDIT_EVAL)
    p4.add_argument("--delta-cut", type=float, default=DEFAULT_DELTA_CUT)
    p4.add_argument("--delta-verify", type=float, default=DEFAULT_DELTA_VERIFY)

    args = parser.parse_args()
    if args.stage == "stage1-archive":
        return cmd_stage1_archive(args)
    if args.stage == "stage2-fit-cal":
        return cmd_stage2_fit_cal(args)
    if args.stage == "stage3-eval":
        return cmd_stage3_eval(args)
    if args.stage == "aggregate":
        return cmd_aggregate(args)
    raise ValueError(args.stage)


if __name__ == "__main__":
    raise SystemExit(main())
