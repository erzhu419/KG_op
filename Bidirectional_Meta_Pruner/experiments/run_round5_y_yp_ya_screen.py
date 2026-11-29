"""Round-5 Wave 2A: Final <= 1.0 Core-Hour Y / YP / YA Screening Runner (GPT-6 Pro §3.2–§3.3).

Compares EXACTLY 4 arms under the frozen quality service (r_cut=0.01, r_target=0.02, T_{stat,2%}):
  1. Online-Cold : full-domain HiGHS (T_{stat,2%} delivered by global 2% cert U <= 1.02 * L_global)
  2. Y-Cut-Only  : S_ind = max_j |y_j - p_j(C)| (pairs=(), include_total=False)
  3. YP-Cut-Only : re-jointly-calibrated on ONE witness S_YP = max{S_ind/s_ind, S_pair/s_P}
                   (pairs=public_nn_pairs, include_total=False)
  4. YA-Cut-Only : re-jointly-calibrated on ONE witness S_YA = max{S_ind/s_ind, S_pair/s_P, S_total/s_T}
                   (pairs=public_nn_pairs, include_total=True)

Protocol contracts (GPT-6 Pro §3.2–§3.3 & Wave 1A P1-A/B/C):
- Reuses EXACT frozen train-only L1 predictor and frozen train-OOF scales (s_ind, s_pair, s_total)
  from immutable `phase1a_tracka_v1` / `round4_tracka_ya` (ZERO retraining, ZERO extra grid).
- Reuses EXISTING calibration reference MILPs & saved candidate pools from immutable
  `round4_tracka_ya/stage1_raw` (`60` Primary cal 20286000..59, `25` Mixed cal 20296000..24),
  ZERO extra witness MIPs.
- Filters every candidate strictly through the 1% witness-quality condition
  K_0.01(C_i) = {(y,e) in F(C_i) : J(y,e) <= 1.01 * L_i} using exact `verify_first_stage_lp_recourse`
  (ZERO unverified points; tasks with no verified 1% witness stay `unknown` (+inf), NEVER dropped).
- Computes `min_{x in verified_pool_1pct} S_g(C_i, x)` for g in {Y, YP, YA} on the EXACT SAME
  common verified 1% pool and asserts `q_YP <= q_YA` under split-conformal (delta_cut=0.05).
- Uses Wave 1A's patched `solve_milp_with_discovery(..., r_cut=0.01, r_target=0.02,
  deadline_monotonic=t_arm0 + 30.0)` and `BinaryAggregateCutDomain(...,
  empty_binary_fallback="monotone_nearest_union")` with randomized arm execution order
  INCLUDING `Online-Cold` per target block across the 16 existing dev targets
  (`8` Primary 20287000..07 + `8` Mixed 20297000..07).
- Selects single frozen winner R_star using equal-weighted pooled 30s capped mean T_{stat,2%}
  across F_primary and F_mixed with strict `< 5%` simplicity tiebreak order `Y -> YP -> YA`.
- Hard core-hour cap: `<= 1.0 core-hour` (theoretical solver bound 16 * 4 * 30 / 3600 = 0.533).
"""

from __future__ import annotations

import os

# Enforce single-threaded CPU execution BEFORE importing numpy/scipy/torch/highspy
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import pickle
import re
import socket
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

torch.set_num_threads(1)

import src.benchmarks.track_a_phase1a_adapter as adapter_mod
from experiments.run_phase1a_tracka_cluster import (
    ALLOWED_CLUSTER_NODES,
    MAX_WORKERS_PER_NODE,
    _cost_to_dict,
    _deterministic_seed,
    _file_sha256,
    _peak_rss_mb,
    _rel_gap_to_l_ref,
    _restricted_incumbent_gap,
    _stats_with_inf,
    _truth_record_from_dict,
    json_safe_float,
    parse_safe_float,
    resolve_source_commit,
    sanitize_json,
    write_json_atomic,
)
from src.benchmarks.track_a_2sp_cflp import (
    TrackACFLPInstance,
    build_structured_context,
    verify_first_stage_lp_recourse,
)
from src.benchmarks.track_a_phase1a_adapter import (
    build_ya_trial_manifest,
    exact_vector_hash,
    first_hit_from_events,
    freeze_binary_aggregate_scales_on_train_fold,
    instantiate_phase1a_instance,
    solve_milp_with_discovery,
)
from src.benchmarks.track_a_pilot_generator import compute_manifest_hash
from src.core.config import collect_runtime_metadata, make_rng
from src.core.interfaces import (
    CostBreakdown,
    CutDomain,
    StructuredContext,
    TruthRecord,
    ValidityKind,
    VerificationDecision,
)
from src.stalactite.calibration import (
    CalibrationResult,
    calibrate_pac_binomial,
    calibrate_split_conformal,
    compute_binary_aggregate_score,
    compute_binary_aggregate_score_components,
    derive_public_facility_pairs,
    required_eps_r_for_stat_quality,
)
from src.stalactite.explicit_cuts import (
    BinaryAggregateCutDomain,
    FullDomainCut,
    compute_domain_signature_hash,
)
from src.stalactite.monotone_relaxation import MonotoneRegionTracker
from src.stalagmite.l1_parametric_law import L1ParametricLaw

HARD_CORE_HOUR_CAP: float = 1.0
R_CUT_FROZEN: float = 0.01
R_TARGET_FROZEN: float = 0.02
TIEBREAK_REL_IMPROV_THRESHOLD: float = 0.05

GEOMETRY_NAMES: Tuple[str, ...] = ("Y", "YP", "YA")
SIMPLICITY_ORDER: Tuple[str, ...] = ("Y", "YP", "YA")
ARM_NAMES: Tuple[str, ...] = (
    "Online-Cold",
    "Y-Cut-Only",
    "YP-Cut-Only",
    "YA-Cut-Only",
)
GEOM_TO_ARM: Dict[str, str] = {
    "Y": "Y-Cut-Only",
    "YP": "YP-Cut-Only",
    "YA": "YA-Cut-Only",
}

DEFAULT_SOURCE_YA_DIR = "/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster/round4_tracka_ya"
DEFAULT_SOURCE_V1_DIR = "/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster/phase1a_tracka_v1"
DEFAULT_WORK_DIR = "/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster/round5_y_yp_ya_screen"


def _screen_code_hashes() -> Dict[str, str]:
    return {
        "calibration_sha256": _file_sha256(REPO_ROOT / "src" / "stalactite" / "calibration.py"),
        "explicit_cuts_sha256": _file_sha256(REPO_ROOT / "src" / "stalactite" / "explicit_cuts.py"),
        "monotone_relaxation_sha256": _file_sha256(
            REPO_ROOT / "src" / "stalactite" / "monotone_relaxation.py"
        ),
        "adapter_sha256": _file_sha256(
            REPO_ROOT / "src" / "benchmarks" / "track_a_phase1a_adapter.py"
        ),
        "screen_runner_sha256": _file_sha256(Path(__file__).resolve()),
    }


def effective_delta_cut(delta_cut: Optional[float], smoke: bool) -> float:
    if delta_cut is not None:
        return float(delta_cut)
    return 0.20 if smoke else 0.05


def build_manifest(smoke: bool = False) -> List[Dict[str, Any]]:
    """Reuse EXACT frozen Round-4 YA disjoint seeds (60+8 Primary, 25+8 Mixed)."""
    if smoke:
        return build_ya_trial_manifest(
            n_primary_cal=5,
            n_primary_dev=2,
            n_mixed_cal=5,
            n_mixed_dev=2,
            n_fac=6,
            n_cust=12,
            n_scen=4,
            n_regions=3,
        )
    return build_ya_trial_manifest(
        n_primary_cal=60,
        n_primary_dev=8,
        n_mixed_cal=25,
        n_mixed_dev=8,
        n_fac=24,
        n_cust=48,
        n_scen=32,
        n_regions=6,
    )


def build_families() -> List[Dict[str, Any]]:
    return [
        {
            "family_idx": 0,
            "family_id": "F_primary",
            "cal_role": "ya_primary_cal",
            "dev_role": "ya_primary_dev",
            "v1_config_key": "F_primary_M120",
        },
        {
            "family_idx": 1,
            "family_id": "F_mixed",
            "cal_role": "ya_mixed_cal",
            "dev_role": "ya_mixed_dev",
            "v1_config_key": "F_mixed_M50",
        },
    ]


def build_eval_units(manifest: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_role: Dict[str, List[Dict[str, Any]]] = {}
    for row in manifest:
        by_role.setdefault(str(row["role"]), []).append(row)
    for rows in by_role.values():
        rows.sort(key=lambda r: int(r["role_index"]))

    units: List[Dict[str, Any]] = []
    u_idx = 0
    for fam in build_families():
        for sp in by_role[fam["dev_role"]]:
            units.append(
                {
                    "unit_index": u_idx,
                    "family_idx": int(fam["family_idx"]),
                    "family_id": str(fam["family_id"]),
                    "stage1_index": int(sp["stage1_index"]),
                    "instance_id": str(sp["instance_id"]),
                    "role": str(sp["role"]),
                    "role_index": int(sp["role_index"]),
                    "seed": int(sp["seed"]),
                }
            )
            u_idx += 1
    return units


def build_screen_governance(
    *,
    stage: str,
    run_id: str,
    manifest_hash: str,
    source_commit: str,
    smoke: bool,
    spec_params: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "run_id": str(run_id),
        "suite": "round5_y_yp_ya_screen_smoke" if smoke else "round5_y_yp_ya_screen",
        "stage": str(stage),
        "smoke": bool(smoke),
        "manifest_hash": str(manifest_hash),
        "source_commit": str(source_commit),
        **_screen_code_hashes(),
        "spec_params": sanitize_json(spec_params),
    }


def verify_screen_governance(record: Dict[str, Any], expected: Dict[str, Any], label: str) -> None:
    gov = record.get("run_governance")
    if not isinstance(gov, dict):
        raise RuntimeError(f"[{label}] Missing run_governance block")
    for key in (
        "run_id",
        "suite",
        "stage",
        "smoke",
        "manifest_hash",
        "source_commit",
        "calibration_sha256",
        "explicit_cuts_sha256",
        "monotone_relaxation_sha256",
        "adapter_sha256",
        "screen_runner_sha256",
    ):
        if gov.get(key) != expected.get(key):
            raise RuntimeError(
                f"[{label}] Governance mismatch on {key}: saved={gov.get(key)!r} != expected={expected.get(key)!r}"
            )
    saved_sp = gov.get("spec_params")
    exp_sp = expected.get("spec_params")
    if not isinstance(saved_sp, dict) or not isinstance(exp_sp, dict):
        raise RuntimeError(f"[{label}] Missing spec_params in run_governance")
    for k, exp_v in exp_sp.items():
        if k not in saved_sp:
            raise RuntimeError(f"[{label}] Missing spec_params[{k!r}]")
        sv = saved_sp[k]
        if isinstance(exp_v, float):
            if abs(parse_safe_float(sv) - exp_v) > 1e-12:
                raise RuntimeError(f"[{label}] spec_params[{k!r}] mismatch: {sv} != {exp_v}")
        elif sv != exp_v:
            raise RuntimeError(f"[{label}] spec_params[{k!r}] mismatch: {sv!r} != {exp_v!r}")


# ---------------------------------------------------------------------------
# Pure Core Logic: 1% Witness Filter, Common-Pool Joint Y/YP/YA Calibration,
# HiGHS Log Diagnostics, and Pre-Registered R* Selection Rule
# ---------------------------------------------------------------------------


def filter_verified_1pct_witness_pool(
    instance: TrackACFLPInstance,
    truth_record: TruthRecord,
    candidate_pool: Sequence[np.ndarray],
    *,
    r_cut: float = R_CUT_FROZEN,
    feas_tol: float = 1e-7,
    int_tol: float = 1e-7,
) -> Dict[str, Any]:
    """Filter candidate pool strictly through K_{r_cut}(C_i) via exact LP recourse verification.

    ZERO unverified points are ever accepted: every unique candidate (truth_record.primal_solution
    plus candidate_pool) is verified independently via `verify_first_stage_lp_recourse`, checked
    for exact subject match, feasibility/integrality <= 1e-7, and conservative objective upper
    bound <= (1 + r_cut) * L_i. Rejects restricted-domain TruthRecords and hash mismatches.
    """
    if (
        truth_record.instance_hash != instance.instance_hash
        or truth_record.scenario_hash != instance.scenario_hash
    ):
        raise ValueError("TruthRecord instance_hash/scenario_hash does not match instance")
    if truth_record.is_restricted_domain:
        raise ValueError(
            "P0-1 violation: cannot construct K_{r_cut} from a restricted-domain TruthRecord"
        )
    rc = float(r_cut)
    if not math.isfinite(rc) or rc < 0.0:
        raise ValueError(f"r_cut must be finite and >= 0, got {r_cut}")

    t0 = time.perf_counter()
    l_i = float(truth_record.dual_bound)
    if math.isfinite(l_i) and l_i < 0.0:
        raise ValueError(f"r_cut witness filter requires L_i >= 0, got {l_i}")

    d_first = 2 * instance.n_fac
    if not math.isfinite(l_i):
        return {
            "status": "unknown",
            "full_lower_bound": l_i,
            "r_cut": rc,
            "obj_budget": math.inf,
            "n_raw_candidates": 0,
            "n_unique_candidates": 0,
            "n_verified_feasible": 0,
            "n_verified_eligible": 0,
            "verified_pool": [],
            "wall_sec": time.perf_counter() - t0,
        }

    eff_epsilon = rc * l_i
    obj_budget = l_i + eff_epsilon
    safety_margin = 1e-7 if eff_epsilon >= 1e-5 else 0.0

    raw_candidates: List[Tuple[str, np.ndarray]] = []
    if truth_record.primal_solution is not None:
        raw_candidates.append(
            ("truth_primal", np.asarray(truth_record.primal_solution, dtype=np.float64))
        )
    for x in candidate_pool:
        raw_candidates.append(("saved_pool", np.asarray(x, dtype=np.float64)))

    seen_keys: Dict[Tuple[Tuple[int, ...], bytes], np.ndarray] = {}
    verified_pool: List[Dict[str, Any]] = []
    n_verified_feasible = 0

    for src, cand in raw_candidates:
        cand_arr = np.ascontiguousarray(cand, dtype=np.float64).ravel()
        if cand_arr.size != d_first or not np.all(np.isfinite(cand_arr)):
            continue
        cand_exact = np.ascontiguousarray(
            np.where(cand_arr == 0.0, 0.0, cand_arr), dtype=np.float64
        )
        key = (cand_exact.shape, cand_exact.tobytes())
        if key in seen_keys and np.array_equal(seen_keys[key], cand_exact):
            continue
        seen_keys[key] = cand_exact.copy()

        ver = verify_first_stage_lp_recourse(instance, cand_exact)
        ver_feas = float(ver.metadata.get("feasibility_residual", math.inf))
        ver_int = float(ver.metadata.get("integrality_residual", math.inf))
        subject_ok = False
        if ver.subject_payload is not None:
            subj = np.asarray(ver.subject_payload, dtype=np.float64).ravel()
            if subj.shape == cand_exact.shape and np.all(np.isfinite(subj)):
                subj_canon = np.where(subj == 0.0, 0.0, subj)
                subject_ok = bool(np.array_equal(subj_canon, cand_exact))

        if (
            ver.decision == VerificationDecision.VERIFIED_FEASIBLE
            and subject_ok
            and math.isfinite(ver_feas)
            and math.isfinite(ver_int)
            and ver_feas <= float(feas_tol)
            and ver_int <= float(int_tol)
        ):
            n_verified_feasible += 1
            obj_ub = float(ver.objective_interval[1])
            obj_lb = float(ver.objective_interval[0])
            conservative_obj = obj_ub + safety_margin
            if math.isfinite(obj_ub) and obj_ub <= obj_budget and conservative_obj <= obj_budget:
                verified_pool.append(
                    {
                        "x": cand_exact.copy(),
                        "source": src,
                        "objective_lb": obj_lb,
                        "objective_ub": obj_ub,
                        "feasibility_residual": ver_feas,
                        "integrality_residual": ver_int,
                        "certificate_id": str(ver.certificate_id),
                        "subject_hash": hashlib.sha256(cand_exact.tobytes()).hexdigest()[:16],
                    }
                )

    wall_sec = time.perf_counter() - t0
    return {
        "status": "verified_pool_nonempty" if verified_pool else "unknown",
        "full_lower_bound": l_i,
        "r_cut": rc,
        "obj_budget": obj_budget,
        "n_raw_candidates": len(raw_candidates),
        "n_unique_candidates": len(seen_keys),
        "n_verified_feasible": n_verified_feasible,
        "n_verified_eligible": len(verified_pool),
        "verified_pool": verified_pool,
        "wall_sec": wall_sec,
    }


def _cal_result_to_dict(cr: CalibrationResult) -> Dict[str, Any]:
    return {
        "q_hat": json_safe_float(cr.q_hat),
        "order_statistic_k": cr.order_statistic_k,
        "n_cal": int(cr.n_cal),
        "n_finite": int(cr.n_finite),
        "n_infinite": int(cr.n_infinite),
        "delta_cut": float(cr.delta_cut),
        "beta_cal": float(cr.beta_cal) if cr.beta_cal is not None else None,
        "validity_kind": cr.validity_kind.value,
        "method": str(cr.method),
        "is_full_domain_fallback": bool(cr.is_full_domain_fallback),
        "achieved_tail_bound": (
            json_safe_float(cr.achieved_tail_bound)
            if cr.achieved_tail_bound is not None
            else None
        ),
    }


def calibrate_common_pool_y_yp_ya(
    cal_instances: Sequence[TrackACFLPInstance],
    cal_truth_records: Sequence[TruthRecord],
    cal_candidate_pools: Sequence[Sequence[np.ndarray]],
    l1_model: Any,
    *,
    s_ind: float,
    s_pair: float,
    s_total: float,
    r_cut: float = R_CUT_FROZEN,
    delta_cut: float = 0.05,
    beta_cal: float = 0.05,
    cal_instance_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Jointly calibrate Y, YP, YA on the EXACT SAME verified 1% witness pool (ZERO extra MIPs).

    - Y  : S_Y(C, y)  = max_j |y_j - p_j(C)|
    - YP : S_YP(C, y) = max{S_ind(C, y) / s_ind, S_pair(C, y) / s_pair} on ONE witness
    - YA : S_YA(C, y) = max{S_ind(C, y) / s_ind, S_pair(C, y) / s_pair, S_total(C, y) / s_total} on ONE witness

    Tasks with empty verified 1% pool are preserved as +inf ('unknown'), NEVER dropped.
    Explicitly asserts elementwise `S_YP_i <= S_YA_i` and `q_YP <= q_YA` on the common pool!
    """
    t0 = time.perf_counter()
    n_cal = len(cal_instances)
    if not (len(cal_truth_records) == n_cal and len(cal_candidate_pools) == n_cal):
        raise ValueError("Mismatched calibration list lengths")
    if s_ind <= 0.0 or s_pair <= 0.0 or s_total <= 0.0:
        raise ValueError(f"Scales must be strictly positive: {(s_ind, s_pair, s_total)}")

    scores: Dict[str, np.ndarray] = {
        g: np.full(n_cal, np.inf, dtype=np.float64) for g in GEOMETRY_NAMES
    }
    controlling_block_counts: Dict[str, Dict[str, int]] = {
        "Y": {"ind": 0, "unknown": 0},
        "YP": {"ind": 0, "pair": 0, "unknown": 0},
        "YA": {"ind": 0, "pair": 0, "total": 0, "unknown": 0},
    }
    pool_filter_wall_sec = 0.0
    eligible_counts: List[int] = []
    unique_counts: List[int] = []
    feasible_counts: List[int] = []
    unknown_task_ids: List[str] = []

    for i in range(n_cal):
        inst = cal_instances[i]
        ctx = build_structured_context(inst)
        inst_id = str(cal_instance_ids[i]) if cal_instance_ids is not None else str(inst.instance_id)
        pred_stats = l1_model.predict_marginal_stats(ctx)
        p_bin = np.asarray(pred_stats["bin_prob"], dtype=np.float64).ravel()
        pairs_i = derive_public_facility_pairs(facility_coords=inst.facility_coords)

        filt = filter_verified_1pct_witness_pool(
            inst,
            cal_truth_records[i],
            cal_candidate_pools[i],
            r_cut=r_cut,
        )
        pool_filter_wall_sec += float(filt["wall_sec"])
        vpool = filt["verified_pool"]
        eligible_counts.append(int(filt["n_verified_eligible"]))
        unique_counts.append(int(filt["n_unique_candidates"]))
        feasible_counts.append(int(filt["n_verified_feasible"]))

        if not vpool:
            unknown_task_ids.append(inst_id)
            for g in GEOMETRY_NAMES:
                scores[g][i] = math.inf
                controlling_block_counts[g]["unknown"] += 1
            continue

        best_y = math.inf
        best_yp = math.inf
        best_yp_ctrl = "ind"
        best_ya = math.inf
        best_ya_ctrl = "ind"

        for entry in vpool:
            y_bin = np.asarray(entry["x"][: inst.n_fac], dtype=np.float64)
            comps = compute_binary_aggregate_score_components(
                y_bin, p_bin, pairs=pairs_i, include_total=True
            )
            sc_y = compute_binary_aggregate_score(
                y_bin,
                p_bin,
                pairs=(),
                include_total=False,
                s_ind=1.0,
                s_pair=1.0,
                s_total=1.0,
            )
            sc_yp = compute_binary_aggregate_score(
                y_bin,
                p_bin,
                pairs=pairs_i,
                include_total=False,
                s_ind=s_ind,
                s_pair=s_pair,
                s_total=s_total,
            )
            sc_ya = compute_binary_aggregate_score(
                y_bin,
                p_bin,
                pairs=pairs_i,
                include_total=True,
                s_ind=s_ind,
                s_pair=s_pair,
                s_total=s_total,
            )
            if sc_yp > sc_ya + 1e-12:
                raise AssertionError(
                    f"Single-witness dominance violated on {inst_id}: S_YP={sc_yp} > S_YA={sc_ya}"
                )

            if sc_y < best_y:
                best_y = sc_y
            if sc_yp < best_yp:
                best_yp = sc_yp
                t_ind = comps["raw_s_ind"] / max(float(s_ind), 1e-6)
                t_pair = comps["raw_s_pair"] / max(float(s_pair), 1e-6) if pairs_i else -1.0
                best_yp_ctrl = "pair" if t_pair > t_ind + 1e-12 else "ind"
            if sc_ya < best_ya:
                best_ya = sc_ya
                t_ind = comps["raw_s_ind"] / max(float(s_ind), 1e-6)
                t_pair = comps["raw_s_pair"] / max(float(s_pair), 1e-6) if pairs_i else -1.0
                t_tot = comps["raw_s_total"] / max(float(s_total), 1e-6)
                if t_tot > max(t_ind, t_pair) + 1e-12:
                    best_ya_ctrl = "total"
                elif t_pair > t_ind + 1e-12:
                    best_ya_ctrl = "pair"
                else:
                    best_ya_ctrl = "ind"

        if best_yp > best_ya + 1e-12:
            raise AssertionError(
                f"Common-pool dominance violated on {inst_id}: min S_YP={best_yp} > min S_YA={best_ya}"
            )
        scores["Y"][i] = best_y
        scores["YP"][i] = best_yp
        scores["YA"][i] = best_ya
        controlling_block_counts["Y"]["ind"] += 1
        controlling_block_counts["YP"][best_yp_ctrl] += 1
        controlling_block_counts["YA"][best_ya_ctrl] += 1

    cal_out: Dict[str, Any] = {}
    q_split: Dict[str, float] = {}
    q_pac: Dict[str, float] = {}
    for g in GEOMETRY_NAMES:
        arr = scores[g]
        c_split = calibrate_split_conformal(arr, delta_cut=delta_cut)
        c_pac = calibrate_pac_binomial(arr, delta_cut=delta_cut, beta_cal=beta_cal)
        q_split[g] = float(c_split.q_hat)
        q_pac[g] = float(c_pac.q_hat)
        fin = arr[np.isfinite(arr)]
        cal_out[g] = {
            "n_cal": int(n_cal),
            "n_unknown": int(np.sum(np.isposinf(arr))),
            "split_conformal": _cal_result_to_dict(c_split),
            "pac_binomial": _cal_result_to_dict(c_pac),
            "controlling_block_counts": dict(controlling_block_counts[g]),
            "finite_score_median": json_safe_float(float(np.median(fin))) if fin.size > 0 else "+inf",
            "finite_score_q95": json_safe_float(float(np.quantile(fin, 0.95))) if fin.size > 0 else "+inf",
            "finite_score_max": json_safe_float(float(np.max(fin))) if fin.size > 0 else "+inf",
            "scores": [json_safe_float(float(v)) for v in arr.tolist()],
        }

    # Mathematical invariant on common verified 1% pool: q_YP <= q_YA!
    if math.isfinite(q_split["YA"]):
        if not (math.isfinite(q_split["YP"]) and q_split["YP"] <= q_split["YA"] + 1e-12):
            raise AssertionError(
                f"Split-conformal q_YP <= q_YA violated on common pool: q_YP={q_split['YP']} > q_YA={q_split['YA']}"
            )
    if math.isfinite(q_pac["YA"]):
        if not (math.isfinite(q_pac["YP"]) and q_pac["YP"] <= q_pac["YA"] + 1e-12):
            raise AssertionError(
                f"PAC q_YP <= q_YA violated on common pool: q_YP={q_pac['YP']} > q_YA={q_pac['YA']}"
            )

    total_wall = time.perf_counter() - t0
    return {
        "r_cut": float(r_cut),
        "delta_cut": float(delta_cut),
        "beta_cal": float(beta_cal),
        "extra_witness_mips_run": 0,
        "common_pool_verified_via_exact_lp_recourse": True,
        "q_YP_le_q_YA_split_conformal_ok": True,
        "q_YP_le_q_YA_pac_ok": True,
        "scales_used": {
            "s_ind": json_safe_float(s_ind),
            "s_pair": json_safe_float(s_pair),
            "s_total": json_safe_float(s_total),
        },
        "common_pool_stats": {
            "n_cal": int(n_cal),
            "n_unknown": len(unknown_task_ids),
            "unknown_task_ids": unknown_task_ids,
            "mean_unique_candidates": json_safe_float(float(np.mean(unique_counts))) if unique_counts else 0.0,
            "mean_verified_feasible": json_safe_float(float(np.mean(feasible_counts))) if feasible_counts else 0.0,
            "mean_verified_1pct_eligible": json_safe_float(float(np.mean(eligible_counts))) if eligible_counts else 0.0,
            "min_verified_1pct_eligible": int(min(eligible_counts)) if eligible_counts else 0,
            "max_verified_1pct_eligible": int(max(eligible_counts)) if eligible_counts else 0,
        },
        "geometries": cal_out,
        "pool_filter_wall_sec": json_safe_float(pool_filter_wall_sec),
        "calibration_wall_sec": json_safe_float(total_wall),
    }


def select_frozen_geometry_r_star(
    pooled_capped_means: Dict[str, float],
    *,
    tiebreak_rel_threshold: float = TIEBREAK_REL_IMPROV_THRESHOLD,
) -> Dict[str, Any]:
    """Pre-registered GPT-6 Pro §3.3 winner selection rule on pooled 30s capped mean T_{stat,2%}.

    Rule:
    1. Find the geometry in {Y, YP, YA} with the lowest equal-weighted pooled 30s capped mean
       T_{stat,2%} (breaking exact ties by simpler order Y -> YP -> YA).
    2. If its relative improvement over ANY simpler geometry (preceding it in strict order
       Y -> YP -> YA) is strictly `< 5%`, choose the simplest such geometry!
    """
    for g in SIMPLICITY_ORDER:
        if g not in pooled_capped_means:
            raise ValueError(f"Missing required geometry {g!r} in pooled_capped_means")
        val = float(pooled_capped_means[g])
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"pooled_capped_means[{g!r}] must be finite and >= 0, got {val}")

    means = {g: float(pooled_capped_means[g]) for g in SIMPLICITY_ORDER}
    lowest_geom = min(SIMPLICITY_ORDER, key=lambda g: (means[g], SIMPLICITY_ORDER.index(g)))
    m_best = means[lowest_geom]
    best_idx = SIMPLICITY_ORDER.index(lowest_geom)

    def _rel_improv(base_val: float, cand_val: float) -> float:
        if base_val <= 1e-12:
            return 0.0
        return float((base_val - cand_val) / base_val)

    winner = lowest_geom
    selected_via_tiebreak = False
    tiebreak_checks: List[Dict[str, Any]] = []
    rationale = (
        f"{lowest_geom} achieved the lowest pooled 30s capped mean T_stat_2pct ({m_best:.4f}s) "
        f"with >= {100.0 * tiebreak_rel_threshold:.1f}% relative improvement over all simpler geometries."
        if best_idx > 0
        else f"Y achieved the lowest pooled 30s capped mean T_stat_2pct ({m_best:.4f}s) and is the simplest geometry."
    )

    for simpler_g in SIMPLICITY_ORDER[:best_idx]:
        m_s = means[simpler_g]
        rel = _rel_improv(m_s, m_best)
        triggered = bool(rel < float(tiebreak_rel_threshold) - 1e-12)
        tiebreak_checks.append(
            {
                "simpler_geometry": simpler_g,
                "simpler_pooled_mean_sec": json_safe_float(m_s),
                "lowest_geometry": lowest_geom,
                "lowest_pooled_mean_sec": json_safe_float(m_best),
                "rel_improvement_of_lowest_over_simpler": json_safe_float(rel),
                "rel_improvement_pct": json_safe_float(100.0 * rel),
                "below_5pct_threshold": triggered,
            }
        )
        if triggered and not selected_via_tiebreak:
            winner = simpler_g
            selected_via_tiebreak = True
            rationale = (
                f"Lowest pooled 30s capped mean was {lowest_geom} ({m_best:.4f}s), "
                f"but its relative improvement over simpler {simpler_g} ({m_s:.4f}s) was "
                f"{100.0 * rel:.2f}% (< {100.0 * tiebreak_rel_threshold:.1f}% tiebreak threshold); "
                f"per strict Y -> YP -> YA simplicity rule, froze R_star = {simpler_g}."
            )

    pairwise_rel_pct = {
        "YP_over_Y_pct": json_safe_float(100.0 * _rel_improv(means["Y"], means["YP"])),
        "YA_over_Y_pct": json_safe_float(100.0 * _rel_improv(means["Y"], means["YA"])),
        "YA_over_YP_pct": json_safe_float(100.0 * _rel_improv(means["YP"], means["YA"])),
    }

    return {
        "R_star": winner,
        "R_star_arm": GEOM_TO_ARM[winner],
        "lowest_raw_geometry": lowest_geom,
        "selected_via_5pct_simplicity_tiebreak": selected_via_tiebreak,
        "tiebreak_rel_threshold": float(tiebreak_rel_threshold),
        "simplicity_order": list(SIMPLICITY_ORDER),
        "pooled_30s_capped_mean_T_stat_2pct": {g: json_safe_float(means[g]) for g in SIMPLICITY_ORDER},
        "pairwise_rel_improvement_pct": pairwise_rel_pct,
        "tiebreak_checks": tiebreak_checks,
        "rationale": rationale,
    }


def parse_highs_log_diagnostics(log_text: Optional[str]) -> Dict[str, Any]:
    """Parse HiGHS 1.x presolve counts, LP iteration breakdown, timing, restarts, and root time."""
    out: Dict[str, Any] = {
        "presolve_rows": None,
        "presolve_rows_removed": None,
        "presolve_cols": None,
        "presolve_cols_removed": None,
        "presolve_nnz": None,
        "presolve_nnz_removed": None,
        "presolve_not_reduced": None,
        "log_lp_iterations": None,
        "log_lp_iters_strong_br": None,
        "log_lp_iters_separation": None,
        "log_lp_iters_heuristics": None,
        "log_presolve_sec": None,
        "log_solve_sec": None,
        "log_postsolve_sec": None,
        "log_restarts_count": 0,
        "log_root_time_sec": None,
        "log_root_lp_iters": None,
    }
    if not log_text:
        return out

    m_pre = re.search(
        r"Presolve reductions:\s*rows\s+(\d+)\(-(\d+)\);\s*columns\s+(\d+)\(-(\d+)\);\s*nonzeros\s+(\d+)\(-(\d+)\)",
        log_text,
    )
    if m_pre:
        out["presolve_rows"] = int(m_pre.group(1))
        out["presolve_rows_removed"] = int(m_pre.group(2))
        out["presolve_cols"] = int(m_pre.group(3))
        out["presolve_cols_removed"] = int(m_pre.group(4))
        out["presolve_nnz"] = int(m_pre.group(5))
        out["presolve_nnz_removed"] = int(m_pre.group(6))
        out["presolve_not_reduced"] = bool(
            out["presolve_rows_removed"] == 0
            and out["presolve_cols_removed"] == 0
            and out["presolve_nnz_removed"] == 0
        )

    m_lpi = re.search(r"^\s*LP iterations\s+(\d+)", log_text, flags=re.MULTILINE)
    if m_lpi:
        out["log_lp_iterations"] = int(m_lpi.group(1))
    m_sb = re.search(r"^\s*(\d+)\s+\(strong br\.\)", log_text, flags=re.MULTILINE)
    if m_sb:
        out["log_lp_iters_strong_br"] = int(m_sb.group(1))
    m_sep = re.search(r"^\s*(\d+)\s+\(separation\)", log_text, flags=re.MULTILINE)
    if m_sep:
        out["log_lp_iters_separation"] = int(m_sep.group(1))
    m_heur = re.search(r"^\s*(\d+)\s+\(heuristics\)", log_text, flags=re.MULTILINE)
    if m_heur:
        out["log_lp_iters_heuristics"] = int(m_heur.group(1))

    m_tpre = re.search(r"^\s*([0-9]+(?:\.[0-9]+)?)\s+\(Presolve\)", log_text, flags=re.MULTILINE)
    if m_tpre:
        out["log_presolve_sec"] = float(m_tpre.group(1))
    m_tsol = re.search(r"^\s*([0-9]+(?:\.[0-9]+)?)\s+\(Solve\)", log_text, flags=re.MULTILINE)
    if m_tsol:
        out["log_solve_sec"] = float(m_tsol.group(1))
    m_tpost = re.search(r"^\s*([0-9]+(?:\.[0-9]+)?)\s+\(Postsolve\)", log_text, flags=re.MULTILINE)
    if m_tpost:
        out["log_postsolve_sec"] = float(m_tpost.group(1))

    out["log_restarts_count"] = len(re.findall(r"inactive integer columns,\s*restarting", log_text))

    # Parse last root-node row (Proc. == 0) in B&B table
    in_table = False
    last_root_time: Optional[float] = None
    last_root_lpi: Optional[int] = None
    for raw_ln in log_text.splitlines():
        ln = raw_ln.strip()
        if ln.startswith("Src") and "BestBound" in ln and "BestSol" in ln:
            in_table = True
            continue
        if ln.startswith("Solving report"):
            break
        if not in_table or not ln:
            continue
        parts = ln.split()
        offset = 1 if (len(parts) >= 11 and not parts[0].lstrip("-").isdigit()) else 0
        if len(parts) < offset + 11:
            continue
        try:
            proc_nodes = int(parts[offset])
            lp_iters = int(parts[-2])
            t_str = parts[-1]
            if not t_str.endswith("s"):
                continue
            t_val = float(t_str[:-1])
        except ValueError:
            continue
        if proc_nodes == 0:
            last_root_time = t_val
            last_root_lpi = lp_iters
        elif proc_nodes > 0:
            break

    out["log_root_time_sec"] = last_root_time
    out["log_root_lp_iters"] = last_root_lpi
    return out


def solve_milp_with_diagnostics(
    instance: TrackACFLPInstance,
    *,
    time_limit: float,
    mip_rel_gap: float,
    random_seed: int,
    cut_constraints: Optional[CutDomain],
    is_restricted_domain: bool,
    r_cut: float = R_CUT_FROZEN,
    r_target: float = R_TARGET_FROZEN,
    region_epoch: int = 0,
    deadline_monotonic: Optional[float] = None,
) -> Tuple[TruthRecord, Dict[str, Any], Dict[str, Any]]:
    """Call Wave 1A's patched `solve_milp_with_discovery` and capture HiGHS info/presolve diagnostics.

    Zero edits to `src/`: temporarily wraps `_build_extensive_milp` and `_parse_root_bound_from_log`
    within this single-threaded subprocess call and restores both in `finally:`.
    """
    orig_build = adapter_mod._build_extensive_milp
    orig_parse = adapter_mod._parse_root_bound_from_log
    captured: Dict[str, Any] = {}

    def _capture_build(*args: Any, **kwargs: Any) -> Any:
        res = orig_build(*args, **kwargs)
        captured["highs"] = res[0]
        return res

    def _capture_parse(log_text: str) -> Any:
        captured["log_text"] = log_text
        return orig_parse(log_text)

    adapter_mod._build_extensive_milp = _capture_build
    adapter_mod._parse_root_bound_from_log = _capture_parse
    try:
        rec, tel = solve_milp_with_discovery(
            instance,
            time_limit=float(time_limit),
            mip_rel_gap=float(mip_rel_gap),
            random_seed=int(random_seed),
            warmstart_x=None,
            cut_constraints=cut_constraints,
            is_restricted_domain=bool(is_restricted_domain),
            r_cut=float(r_cut),
            r_target=float(r_target),
            region_epoch=int(region_epoch),
            deadline_monotonic=deadline_monotonic,
        )
    finally:
        adapter_mod._build_extensive_milp = orig_build
        adapter_mod._parse_root_bound_from_log = orig_parse

    diag: Dict[str, Any] = {
        "simplex_iteration_count": None,
        "ipm_iteration_count": None,
        "crossover_iteration_count": None,
        "pdlp_iteration_count": None,
        "primal_dual_integral": None,
        "orig_lp_rows": None,
        "orig_lp_cols": None,
        "orig_lp_nnz": None,
    }
    h = captured.get("highs")
    if h is not None and not bool(tel.get("skipped_run_before_solve", False)):
        try:
            info = h.getInfo()
            diag["simplex_iteration_count"] = int(getattr(info, "simplex_iteration_count", -1))
            diag["ipm_iteration_count"] = int(getattr(info, "ipm_iteration_count", -1))
            diag["crossover_iteration_count"] = int(getattr(info, "crossover_iteration_count", -1))
            diag["pdlp_iteration_count"] = int(getattr(info, "pdlp_iteration_count", -1))
            pdi = float(getattr(info, "primal_dual_integral", math.nan))
            diag["primal_dual_integral"] = json_safe_float(pdi) if math.isfinite(pdi) else None
        except Exception:
            pass
        try:
            lp = h.getLp()
            diag["orig_lp_rows"] = int(lp.num_row_)
            diag["orig_lp_cols"] = int(lp.num_col_)
            diag["orig_lp_nnz"] = int(len(lp.a_matrix_.value_))
        except Exception:
            pass

    diag.update(parse_highs_log_diagnostics(captured.get("log_text")))
    return rec, tel, diag


# ---------------------------------------------------------------------------
# Arm Execution Helpers (Unified 30s Deadline, Exact T_{stat,2%})
# ---------------------------------------------------------------------------


def _arm_rel_time(mono_ts: Optional[float], t_arm0: float, arm_limit: float) -> float:
    if mono_ts is None or not math.isfinite(float(mono_ts)):
        return math.inf
    rel = float(mono_ts) - float(t_arm0)
    return rel if (0.0 <= rel <= float(arm_limit) + 1e-9) else math.inf


def _censor_arm_time(t_val: float, arm_limit: float) -> float:
    return float(t_val) if (math.isfinite(t_val) and t_val <= float(arm_limit) + 1e-9) else math.inf


def _capped_time(t_val: float, arm_limit: float) -> float:
    return float(min(t_val, arm_limit)) if math.isfinite(t_val) else float(arm_limit)


def _run_online_cold_arm(
    *,
    inst: TrackACFLPInstance,
    l_ref: float,
    arm_time_limit: float,
    mip_rel_gap: float,
    seed: int,
    r_cut: float = R_CUT_FROZEN,
    r_target: float = R_TARGET_FROZEN,
) -> Dict[str, Any]:
    t_arm0 = time.perf_counter()
    deadline_mono = t_arm0 + float(arm_time_limit)
    k2_thresh = 1.02 * l_ref if (math.isfinite(l_ref) and l_ref > 0.0) else math.inf
    k1_thresh = 1.01 * l_ref if (math.isfinite(l_ref) and l_ref > 0.0) else math.inf

    t_solve_rel = time.perf_counter() - t_arm0
    rec, tel, diag = solve_milp_with_diagnostics(
        inst,
        time_limit=arm_time_limit,
        mip_rel_gap=mip_rel_gap,
        random_seed=seed,
        cut_constraints=None,
        is_restricted_domain=False,
        r_cut=r_cut,
        r_target=r_target,
        region_epoch=0,
        deadline_monotonic=deadline_mono,
    )
    assert rec.is_restricted_domain is False
    raw_tk2 = first_hit_from_events(tel["incumbent_events"], k2_thresh)
    raw_tk1 = first_hit_from_events(tel["incumbent_events"], k1_thresh)
    tk2 = _censor_arm_time(
        t_solve_rel + float(tel["build_sec"]) + raw_tk2 if math.isfinite(raw_tk2) else math.inf,
        arm_time_limit,
    )
    tk1 = _censor_arm_time(
        t_solve_rel + float(tel["build_sec"]) + raw_tk1 if math.isfinite(raw_tk1) else math.inf,
        arm_time_limit,
    )
    t_global_2pct = _arm_rel_time(tel.get("t_cert_global_2pct_monotonic"), t_arm0, arm_time_limit)
    t_stat_2pct = _arm_rel_time(tel.get("t_cert_stat_target_monotonic"), t_arm0, arm_time_limit)
    delivered_g2 = bool(
        tel.get("domain_subject_ok")
        and tel.get("delivered_global_2pct_within_deadline")
        and math.isfinite(t_global_2pct)
    )
    delivered_stat = bool(
        tel.get("domain_subject_ok")
        and tel.get("delivered_stat_within_deadline")
        and math.isfinite(t_stat_2pct)
    )
    if not delivered_stat:
        t_stat_2pct = math.inf
    if not delivered_g2:
        t_global_2pct = math.inf
    p_val = float(rec.primal_value)
    obs_wall = time.perf_counter() - t_arm0

    return {
        "arm_name": "Online-Cold",
        "geometry_tag": "FullDomain",
        "validity_kind": ValidityKind.DETERMINISTIC.value,
        "q_hat": None,
        "domain_signature_hash": None,
        "domain_is_full_domain_degenerate": True,
        "arm_time_limit_sec": json_safe_float(arm_time_limit),
        "fell_back_to_full_domain": False,
        "fallback_reason": None,
        "is_restricted_domain": False,
        "bound_scope": str(tel["bound_scope"]),
        "region_epoch": int(tel["region_epoch"]),
        "r_cut": float(r_cut),
        "r_target": float(r_target),
        "status": str(rec.status),
        "domain_subject_ok": bool(tel.get("domain_subject_ok")),
        "primal_value": json_safe_float(p_val),
        "achieved_primal_U": json_safe_float(tel["achieved_primal_U"]),
        "achieved_dual_L": json_safe_float(tel["achieved_dual_L"]),
        "dual_bound": json_safe_float(rec.dual_bound),
        "restricted_dual_bound": None,
        "actual_gap": json_safe_float(tel["actual_gap"]),
        "rel_gap_to_L_ref": json_safe_float(_rel_gap_to_l_ref(p_val, l_ref)),
        "returned_subject_hash": exact_vector_hash(rec.primal_solution),
        "returned_in_R": bool(rec.primal_solution is not None),
        "T_stat_2pct": json_safe_float(t_stat_2pct),
        "T_stat_2pct_capped": json_safe_float(_capped_time(t_stat_2pct, arm_time_limit)),
        "delivered_stat_within_deadline": delivered_stat,
        "T_global_2pct": json_safe_float(t_global_2pct),
        "T_global_2pct_capped": json_safe_float(_capped_time(t_global_2pct, arm_time_limit)),
        "delivered_global_2pct_within_deadline": delivered_g2,
        "T_K_2pct": json_safe_float(tk2),
        "T_K_2pct_capped": json_safe_float(_capped_time(tk2, arm_time_limit)),
        "hit_K_2pct": bool(math.isfinite(tk2)),
        "T_K_1pct": json_safe_float(tk1),
        "T_K_1pct_capped": json_safe_float(_capped_time(tk1, arm_time_limit)),
        "hit_K_1pct": bool(math.isfinite(tk1)),
        "observed_wall_sec": json_safe_float(obs_wall),
        "build_sec": json_safe_float(tel["build_sec"]),
        "solver_run_sec": json_safe_float(tel["solver_run_sec"]),
        "root_dual_bound": json_safe_float(tel["root_dual_bound"]),
        "mip_node_count": int(tel["mip_node_count"]),
        "post_deadline_events_censored_count": int(tel.get("post_deadline_events_censored_count", 0)),
        "terminated_within_deadline": bool(tel.get("terminated_within_deadline", False)),
        "highs_diagnostics": diag,
        "cost_breakdown": _cost_to_dict(
            CostBreakdown(oracle_calls=1, wall_sec=obs_wall, subsolve_sec=obs_wall)
        ),
    }


def _run_cut_only_arm(
    *,
    inst: TrackACFLPInstance,
    cut_domain: BinaryAggregateCutDomain,
    full_domain_sig: str,
    q_hat: float,
    geometry_tag: str,
    l_ref: float,
    arm_time_limit: float,
    mip_rel_gap: float,
    seed: int,
    r_cut: float = R_CUT_FROZEN,
    r_target: float = R_TARGET_FROZEN,
) -> Dict[str, Any]:
    """Run Y / YP / YA Cut-Only arm under unified 30s deadline & frozen (r_cut=0.01, r_target=0.02).

    If `cut_domain` degenerates to the exact full domain (q_hat == +inf OR zero fixed binaries
    and zero aggregate rows, verified by `dom_sig == full_domain_sig`), runs with
    `is_restricted_domain=False` so its lower bound is legitimately recognized as a global bound
    (per GPT-6 Pro §6.4: a global 2% certificate delivers the 2% quality service!).
    """
    t_arm0 = time.perf_counter()
    deadline_mono = t_arm0 + float(arm_time_limit)
    k2_thresh = 1.02 * l_ref if (math.isfinite(l_ref) and l_ref > 0.0) else math.inf
    k1_thresh = 1.01 * l_ref if (math.isfinite(l_ref) and l_ref > 0.0) else math.inf

    dom_sig = compute_domain_signature_hash(cut_domain)
    dom_spec = cut_domain.export_solver_constraints()
    is_full_degenerate = bool(
        (not math.isfinite(q_hat))
        or cut_domain.fell_back_to_full_domain
        or dom_spec["is_full_domain"]
        or (dom_sig == full_domain_sig)
    )
    tracker = MonotoneRegionTracker(initial_domain=cut_domain, initial_q_hat=q_hat)

    if is_full_degenerate:
        reason = (
            "infinite_calibrated_q_hat"
            if not math.isfinite(q_hat)
            else "domain_identical_to_full_domain"
        )
        if not math.isfinite(q_hat):
            tracker.fallback_to_full_domain(reason=reason)
        t_solve_rel = time.perf_counter() - t_arm0
        rec, tel, diag = solve_milp_with_diagnostics(
            inst,
            time_limit=arm_time_limit,
            mip_rel_gap=mip_rel_gap,
            random_seed=seed,
            cut_constraints=None,
            is_restricted_domain=False,
            r_cut=r_cut,
            r_target=r_target,
            region_epoch=0,
            deadline_monotonic=deadline_mono,
        )
        raw_tk2 = first_hit_from_events(tel["incumbent_events"], k2_thresh)
        raw_tk1 = first_hit_from_events(tel["incumbent_events"], k1_thresh)
        tk2 = _censor_arm_time(
            t_solve_rel + float(tel["build_sec"]) + raw_tk2 if math.isfinite(raw_tk2) else math.inf,
            arm_time_limit,
        )
        tk1 = _censor_arm_time(
            t_solve_rel + float(tel["build_sec"]) + raw_tk1 if math.isfinite(raw_tk1) else math.inf,
            arm_time_limit,
        )
        t_global_2pct = _arm_rel_time(tel.get("t_cert_global_2pct_monotonic"), t_arm0, arm_time_limit)
        t_stat_2pct = _arm_rel_time(tel.get("t_cert_stat_target_monotonic"), t_arm0, arm_time_limit)
        delivered_g2 = bool(
            tel.get("domain_subject_ok")
            and tel.get("delivered_global_2pct_within_deadline")
            and math.isfinite(t_global_2pct)
        )
        delivered_stat = bool(
            tel.get("domain_subject_ok")
            and tel.get("delivered_stat_within_deadline")
            and math.isfinite(t_stat_2pct)
        )
        if not delivered_stat:
            t_stat_2pct = math.inf
        if not delivered_g2:
            t_global_2pct = math.inf
        p_val = float(rec.primal_value)
        obs_wall = time.perf_counter() - t_arm0
        return {
            "arm_name": GEOM_TO_ARM[geometry_tag],
            "geometry_tag": geometry_tag,
            "validity_kind": ValidityKind.FINITE_SAMPLE.value,
            "q_hat": json_safe_float(q_hat),
            "domain_signature_hash": dom_sig,
            "domain_is_full_domain_degenerate": True,
            "arm_time_limit_sec": json_safe_float(arm_time_limit),
            "fell_back_to_full_domain": bool(not math.isfinite(q_hat)),
            "fallback_reason": reason,
            "is_restricted_domain": False,
            "bound_scope": str(tel["bound_scope"]),
            "region_epoch": int(tel["region_epoch"]),
            "r_cut": float(r_cut),
            "r_target": float(r_target),
            "status": str(rec.status),
            "domain_subject_ok": bool(tel.get("domain_subject_ok")),
            "primal_value": json_safe_float(p_val),
            "achieved_primal_U": json_safe_float(tel["achieved_primal_U"]),
            "achieved_dual_L": json_safe_float(tel["achieved_dual_L"]),
            "dual_bound": json_safe_float(rec.dual_bound),
            "restricted_dual_bound": None,
            "actual_gap": json_safe_float(tel["actual_gap"]),
            "rel_gap_to_L_ref": json_safe_float(_rel_gap_to_l_ref(p_val, l_ref)),
            "returned_subject_hash": exact_vector_hash(rec.primal_solution),
            "returned_in_R": bool(rec.primal_solution is not None),
            "T_stat_2pct": json_safe_float(t_stat_2pct),
            "T_stat_2pct_capped": json_safe_float(_capped_time(t_stat_2pct, arm_time_limit)),
            "delivered_stat_within_deadline": delivered_stat,
            "T_global_2pct": json_safe_float(t_global_2pct),
            "T_global_2pct_capped": json_safe_float(_capped_time(t_global_2pct, arm_time_limit)),
            "delivered_global_2pct_within_deadline": delivered_g2,
            "T_K_2pct": json_safe_float(tk2),
            "T_K_2pct_capped": json_safe_float(_capped_time(tk2, arm_time_limit)),
            "hit_K_2pct": bool(math.isfinite(tk2)),
            "T_K_1pct": json_safe_float(tk1),
            "T_K_1pct_capped": json_safe_float(_capped_time(tk1, arm_time_limit)),
            "hit_K_1pct": bool(math.isfinite(tk1)),
            "observed_wall_sec": json_safe_float(obs_wall),
            "build_sec": json_safe_float(tel["build_sec"]),
            "solver_run_sec": json_safe_float(tel["solver_run_sec"]),
            "root_dual_bound": json_safe_float(tel["root_dual_bound"]),
            "mip_node_count": int(tel["mip_node_count"]),
            "post_deadline_events_censored_count": int(
                tel.get("post_deadline_events_censored_count", 0)
            ),
            "terminated_within_deadline": bool(tel.get("terminated_within_deadline", False)),
            "highs_diagnostics": diag,
            "cost_breakdown": _cost_to_dict(
                CostBreakdown(oracle_calls=1, wall_sec=obs_wall, subsolve_sec=obs_wall)
            ),
        }

    # Genuinely restricted Cut-Only solve
    t_rest_rel = time.perf_counter() - t_arm0
    rest_rec, rest_tel, rest_diag = solve_milp_with_diagnostics(
        inst,
        time_limit=arm_time_limit,
        mip_rel_gap=mip_rel_gap,
        random_seed=seed,
        cut_constraints=tracker.current_domain,
        is_restricted_domain=True,
        r_cut=r_cut,
        r_target=r_target,
        region_epoch=0,
        deadline_monotonic=deadline_mono,
    )
    assert rest_rec.is_restricted_domain is True
    rest_gap, rest_hash, rest_in_r = _restricted_incumbent_gap(rest_rec, tracker.current_domain)

    needs_fb = bool(
        rest_rec.status == "infeasible"
        or rest_rec.primal_solution is None
        or not math.isfinite(rest_rec.primal_value)
    )
    if needs_fb:
        tracker.fallback_to_full_domain(reason=f"restricted_milp_{rest_rec.status}")
        rem_fb = max(0.0, deadline_mono - time.perf_counter())
        if rem_fb <= 0.005:
            obs_wall = time.perf_counter() - t_arm0
            return {
                "arm_name": GEOM_TO_ARM[geometry_tag],
                "geometry_tag": geometry_tag,
                "validity_kind": ValidityKind.FINITE_SAMPLE.value,
                "q_hat": json_safe_float(q_hat),
                "domain_signature_hash": dom_sig,
                "domain_is_full_domain_degenerate": False,
                "arm_time_limit_sec": json_safe_float(arm_time_limit),
                "fell_back_to_full_domain": True,
                "fallback_reason": f"restricted_milp_{rest_rec.status}_fallback_skipped_no_budget",
                "is_restricted_domain": False,
                "bound_scope": "global",
                "region_epoch": 1,
                "r_cut": float(r_cut),
                "r_target": float(r_target),
                "status": "time_limit",
                "domain_subject_ok": False,
                "primal_value": "+inf",
                "achieved_primal_U": "+inf",
                "achieved_dual_L": "-inf",
                "dual_bound": "-inf",
                "restricted_dual_bound": json_safe_float(rest_rec.dual_bound),
                "actual_gap": "+inf",
                "rel_gap_to_L_ref": "+inf",
                "returned_subject_hash": None,
                "returned_in_R": False,
                "T_stat_2pct": "+inf",
                "T_stat_2pct_capped": json_safe_float(arm_time_limit),
                "delivered_stat_within_deadline": False,
                "T_global_2pct": "+inf",
                "T_global_2pct_capped": json_safe_float(arm_time_limit),
                "delivered_global_2pct_within_deadline": False,
                "T_K_2pct": "+inf",
                "T_K_2pct_capped": json_safe_float(arm_time_limit),
                "hit_K_2pct": False,
                "T_K_1pct": "+inf",
                "T_K_1pct_capped": json_safe_float(arm_time_limit),
                "hit_K_1pct": False,
                "observed_wall_sec": json_safe_float(obs_wall),
                "build_sec": json_safe_float(rest_tel["build_sec"]),
                "solver_run_sec": json_safe_float(rest_tel["solver_run_sec"]),
                "root_dual_bound": json_safe_float(rest_tel["root_dual_bound"]),
                "mip_node_count": int(rest_tel["mip_node_count"]),
                "post_deadline_events_censored_count": int(
                    rest_tel.get("post_deadline_events_censored_count", 0)
                ),
                "terminated_within_deadline": False,
                "highs_diagnostics": rest_diag,
                "cost_breakdown": _cost_to_dict(
                    CostBreakdown(oracle_calls=1, wall_sec=obs_wall, subsolve_sec=obs_wall, failed_retries=1)
                ),
            }

        t_fb_rel = time.perf_counter() - t_arm0
        fb_rec, fb_tel, fb_diag = solve_milp_with_diagnostics(
            inst,
            time_limit=rem_fb,
            mip_rel_gap=mip_rel_gap,
            random_seed=seed,
            cut_constraints=None,
            is_restricted_domain=False,
            r_cut=r_cut,
            r_target=r_target,
            region_epoch=1,
            deadline_monotonic=deadline_mono,
        )
        obs_wall = time.perf_counter() - t_arm0
        fb_tk2 = first_hit_from_events(fb_tel["incumbent_events"], k2_thresh)
        fb_tk1 = first_hit_from_events(fb_tel["incumbent_events"], k1_thresh)
        tk2 = _censor_arm_time(
            t_fb_rel + float(fb_tel["build_sec"]) + fb_tk2 if math.isfinite(fb_tk2) else math.inf,
            arm_time_limit,
        )
        tk1 = _censor_arm_time(
            t_fb_rel + float(fb_tel["build_sec"]) + fb_tk1 if math.isfinite(fb_tk1) else math.inf,
            arm_time_limit,
        )
        t_global_2pct = _arm_rel_time(fb_tel.get("t_cert_global_2pct_monotonic"), t_arm0, arm_time_limit)
        t_stat_2pct = _arm_rel_time(fb_tel.get("t_cert_stat_target_monotonic"), t_arm0, arm_time_limit)
        delivered_g2 = bool(
            fb_tel.get("domain_subject_ok")
            and fb_tel.get("delivered_global_2pct_within_deadline")
            and math.isfinite(t_global_2pct)
        )
        delivered_stat = bool(
            fb_tel.get("domain_subject_ok")
            and fb_tel.get("delivered_stat_within_deadline")
            and math.isfinite(t_stat_2pct)
        )
        if not delivered_stat:
            t_stat_2pct = math.inf
        if not delivered_g2:
            t_global_2pct = math.inf
        final_p = float(fb_rec.primal_value)
        return {
            "arm_name": GEOM_TO_ARM[geometry_tag],
            "geometry_tag": geometry_tag,
            "validity_kind": ValidityKind.FINITE_SAMPLE.value,
            "q_hat": json_safe_float(q_hat),
            "domain_signature_hash": dom_sig,
            "domain_is_full_domain_degenerate": False,
            "arm_time_limit_sec": json_safe_float(arm_time_limit),
            "fell_back_to_full_domain": True,
            "fallback_reason": f"restricted_milp_{rest_rec.status}",
            "is_restricted_domain": False,
            "bound_scope": str(fb_tel["bound_scope"]),
            "region_epoch": int(fb_tel["region_epoch"]),
            "r_cut": float(r_cut),
            "r_target": float(r_target),
            "status": str(fb_rec.status),
            "domain_subject_ok": bool(fb_tel.get("domain_subject_ok")),
            "primal_value": json_safe_float(final_p),
            "achieved_primal_U": json_safe_float(fb_tel["achieved_primal_U"]),
            "achieved_dual_L": json_safe_float(fb_tel["achieved_dual_L"]),
            "dual_bound": json_safe_float(fb_rec.dual_bound),
            "restricted_dual_bound": json_safe_float(rest_rec.dual_bound),
            "actual_gap": json_safe_float(fb_tel["actual_gap"]),
            "rel_gap_to_L_ref": json_safe_float(_rel_gap_to_l_ref(final_p, l_ref)),
            "returned_subject_hash": exact_vector_hash(fb_rec.primal_solution),
            "returned_in_R": bool(
                fb_rec.primal_solution is not None and cut_domain.contains(fb_rec.primal_solution, tol=1e-6)
            ),
            "T_stat_2pct": json_safe_float(t_stat_2pct),
            "T_stat_2pct_capped": json_safe_float(_capped_time(t_stat_2pct, arm_time_limit)),
            "delivered_stat_within_deadline": delivered_stat,
            "T_global_2pct": json_safe_float(t_global_2pct),
            "T_global_2pct_capped": json_safe_float(_capped_time(t_global_2pct, arm_time_limit)),
            "delivered_global_2pct_within_deadline": delivered_g2,
            "T_K_2pct": json_safe_float(tk2),
            "T_K_2pct_capped": json_safe_float(_capped_time(tk2, arm_time_limit)),
            "hit_K_2pct": bool(math.isfinite(tk2)),
            "T_K_1pct": json_safe_float(tk1),
            "T_K_1pct_capped": json_safe_float(_capped_time(tk1, arm_time_limit)),
            "hit_K_1pct": bool(math.isfinite(tk1)),
            "observed_wall_sec": json_safe_float(obs_wall),
            "build_sec": json_safe_float(float(rest_tel["build_sec"]) + float(fb_tel["build_sec"])),
            "solver_run_sec": json_safe_float(
                float(rest_tel["solver_run_sec"]) + float(fb_tel["solver_run_sec"])
            ),
            "root_dual_bound": json_safe_float(fb_tel["root_dual_bound"]),
            "mip_node_count": int(rest_tel["mip_node_count"]) + int(fb_tel["mip_node_count"]),
            "post_deadline_events_censored_count": int(
                rest_tel.get("post_deadline_events_censored_count", 0)
            )
            + int(fb_tel.get("post_deadline_events_censored_count", 0)),
            "terminated_within_deadline": bool(fb_tel.get("terminated_within_deadline", False)),
            "highs_diagnostics": fb_diag,
            "cost_breakdown": _cost_to_dict(
                CostBreakdown(oracle_calls=2, wall_sec=obs_wall, subsolve_sec=obs_wall, failed_retries=1)
            ),
        }

    # Normal restricted solve without fallback
    raw_tk2 = first_hit_from_events(rest_tel["incumbent_events"], k2_thresh)
    raw_tk1 = first_hit_from_events(rest_tel["incumbent_events"], k1_thresh)
    tk2 = _censor_arm_time(
        t_rest_rel + float(rest_tel["build_sec"]) + raw_tk2 if math.isfinite(raw_tk2) else math.inf,
        arm_time_limit,
    )
    tk1 = _censor_arm_time(
        t_rest_rel + float(rest_tel["build_sec"]) + raw_tk1 if math.isfinite(raw_tk1) else math.inf,
        arm_time_limit,
    )
    t_stat_2pct = _arm_rel_time(rest_tel.get("t_cert_stat_target_monotonic"), t_arm0, arm_time_limit)
    delivered_stat = bool(
        rest_in_r
        and rest_tel.get("domain_subject_ok")
        and rest_tel.get("delivered_stat_within_deadline")
        and math.isfinite(t_stat_2pct)
    )
    if not delivered_stat:
        t_stat_2pct = math.inf
    final_p = float(rest_rec.primal_value)
    obs_wall = time.perf_counter() - t_arm0

    return {
        "arm_name": GEOM_TO_ARM[geometry_tag],
        "geometry_tag": geometry_tag,
        "validity_kind": ValidityKind.FINITE_SAMPLE.value,
        "q_hat": json_safe_float(q_hat),
        "domain_signature_hash": dom_sig,
        "domain_is_full_domain_degenerate": False,
        "arm_time_limit_sec": json_safe_float(arm_time_limit),
        "fell_back_to_full_domain": False,
        "fallback_reason": None,
        "is_restricted_domain": True,
        "bound_scope": str(rest_tel["bound_scope"]),
        "region_epoch": int(rest_tel["region_epoch"]),
        "r_cut": float(r_cut),
        "r_target": float(r_target),
        "status": str(rest_rec.status),
        "domain_subject_ok": bool(rest_tel.get("domain_subject_ok") and rest_in_r),
        "primal_value": json_safe_float(final_p),
        "achieved_primal_U": json_safe_float(rest_tel["achieved_primal_U"]),
        "achieved_dual_L": json_safe_float(rest_tel["achieved_dual_L"]),
        "dual_bound": None,
        "restricted_dual_bound": json_safe_float(rest_rec.dual_bound),
        "restricted_gap": json_safe_float(rest_gap) if rest_gap is not None else None,
        "actual_gap": json_safe_float(rest_tel["actual_gap"]),
        "rel_gap_to_L_ref": json_safe_float(_rel_gap_to_l_ref(final_p, l_ref)),
        "returned_subject_hash": rest_hash,
        "returned_in_R": rest_in_r,
        "T_stat_2pct": json_safe_float(t_stat_2pct),
        "T_stat_2pct_capped": json_safe_float(_capped_time(t_stat_2pct, arm_time_limit)),
        "delivered_stat_within_deadline": delivered_stat,
        "T_global_2pct": "+inf",
        "T_global_2pct_capped": json_safe_float(arm_time_limit),
        "delivered_global_2pct_within_deadline": False,
        "T_K_2pct": json_safe_float(tk2),
        "T_K_2pct_capped": json_safe_float(_capped_time(tk2, arm_time_limit)),
        "hit_K_2pct": bool(math.isfinite(tk2)),
        "T_K_1pct": json_safe_float(tk1),
        "T_K_1pct_capped": json_safe_float(_capped_time(tk1, arm_time_limit)),
        "hit_K_1pct": bool(math.isfinite(tk1)),
        "observed_wall_sec": json_safe_float(obs_wall),
        "build_sec": json_safe_float(rest_tel["build_sec"]),
        "solver_run_sec": json_safe_float(rest_tel["solver_run_sec"]),
        "root_dual_bound": json_safe_float(rest_tel["root_dual_bound"]),
        "mip_node_count": int(rest_tel["mip_node_count"]),
        "post_deadline_events_censored_count": int(
            rest_tel.get("post_deadline_events_censored_count", 0)
        ),
        "terminated_within_deadline": bool(rest_tel.get("terminated_within_deadline", False)),
        "highs_diagnostics": rest_diag,
        "cost_breakdown": _cost_to_dict(
            CostBreakdown(oracle_calls=1, wall_sec=obs_wall, subsolve_sec=obs_wall)
        ),
    }


# ---------------------------------------------------------------------------
# Stage 1: Zero-Extra-MIP Common-Pool 1% Calibration (F_primary + F_mixed)
# ---------------------------------------------------------------------------


def _cal_spec_params(
    fam: Dict[str, Any],
    *,
    r_cut: float,
    r_target: float,
    delta_cut: float,
    beta_cal: float,
) -> Dict[str, Any]:
    return {
        "family_idx": int(fam["family_idx"]),
        "family_id": str(fam["family_id"]),
        "v1_config_key": str(fam["v1_config_key"]),
        "r_cut": float(r_cut),
        "r_target": float(r_target),
        "delta_cut": float(delta_cut),
        "beta_cal": float(beta_cal),
        "common_verified_pool_only": True,
        "extra_witness_mips_run": 0,
    }


def _load_source_stage1_record(source_ya_dir: Path, spec: Dict[str, Any]) -> Dict[str, Any]:
    idx = int(spec["stage1_index"])
    path = source_ya_dir / "stage1_raw" / f"inst_{idx:03d}.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing read-only Round-4 YA Stage-1 record: {path}")
    rec = json.loads(path.read_text(encoding="utf-8"))
    if str(rec.get("instance_id")) != str(spec["instance_id"]):
        raise RuntimeError(
            f"Instance ID mismatch in {path}: {rec.get('instance_id')!r} != {spec['instance_id']!r}"
        )
    if int(rec["spec"]["seed"]) != int(spec["seed"]):
        raise RuntimeError(
            f"Seed mismatch in {path}: {rec['spec']['seed']} != {spec['seed']}"
        )
    return rec


def _prepare_smoke_stage1_cache(work_dir: Path, manifest: List[Dict[str, Any]]) -> Path:
    """Self-contained tiny smoke stage1 reference cache (6/12/4 instances, offline local tests only)."""
    raw_dir = work_dir / "smoke_ref_stage1_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for spec in manifest:
        idx = int(spec["stage1_index"])
        p = raw_dir / f"inst_{idx:03d}.json"
        if p.exists():
            continue
        inst = instantiate_phase1a_instance(spec)
        rec, tel = solve_milp_with_discovery(
            inst, time_limit=10.0, mip_rel_gap=1e-4, random_seed=int(spec["seed"])
        )
        payload = {
            "stage1_index": idx,
            "instance_id": str(spec["instance_id"]),
            "role": str(spec["role"]),
            "family_id": str(spec["family_id"]),
            "spec": spec,
            "truth_record": {
                "instance_hash": rec.instance_hash,
                "scenario_hash": rec.scenario_hash,
                "solver_name": rec.solver_name,
                "solver_version": rec.solver_version,
                "status": rec.status,
                "primal_value": json_safe_float(rec.primal_value),
                "dual_bound": json_safe_float(rec.dual_bound),
                "mip_gap": json_safe_float(rec.mip_gap),
                "feasibility_residual": json_safe_float(rec.feasibility_residual),
                "integrality_residual": json_safe_float(rec.integrality_residual),
                "optimality_tolerance": json_safe_float(rec.optimality_tolerance),
                "verification_cost": json_safe_float(rec.verification_cost),
                "primal_solution": (
                    [round(float(v), 10) for v in rec.primal_solution.ravel().tolist()]
                    if rec.primal_solution is not None
                    else None
                ),
                "is_restricted_domain": False,
            },
            "incumbent_pool": [
                [round(float(v), 10) for v in np.asarray(vec, dtype=np.float64).ravel().tolist()]
                for vec in tel["incumbent_pool"]
            ],
            "total_wall_sec": json_safe_float(tel["total_wall_sec"]),
            "mip_node_count": int(tel["mip_node_count"]),
        }
        write_json_atomic(p, payload)
    return work_dir


def cmd_calibrate(args: argparse.Namespace) -> int:
    """Calibrate Y, YP, YA on the exact common verified 1% witness pool (ZERO extra witness MIPs)."""
    torch.set_num_threads(1)
    manifest = build_manifest(smoke=args.smoke)
    manifest_hash = compute_manifest_hash(manifest)
    source_commit = resolve_source_commit(args.source_commit)
    eff_delta = effective_delta_cut(args.delta_cut, args.smoke)
    r_cut = float(args.r_cut)
    r_target = float(args.r_target)
    work_dir = Path(args.work_dir).resolve()
    cal_dir = work_dir / "stage1_cal"
    cal_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        _prepare_smoke_stage1_cache(work_dir, manifest)

    results_summary: Dict[str, Any] = {}
    for fam in build_families():
        t_fam0 = time.perf_counter()
        fid = fam["family_id"]
        gov = build_screen_governance(
            stage="stage1_cal",
            run_id=args.run_id,
            manifest_hash=manifest_hash,
            source_commit=source_commit,
            smoke=args.smoke,
            spec_params=_cal_spec_params(
                fam,
                r_cut=r_cut,
                r_target=r_target,
                delta_cut=eff_delta,
                beta_cal=float(args.beta_cal),
            ),
        )

        if args.smoke:
            sm_base = 20289100 if fid == "F_primary" else 20299100
            exp_cap = 0.20 if fid == "F_primary" else 0.40
            lam_e = 1.0 if fid == "F_primary" else 2.5
            trn_insts: List[TrackACFLPInstance] = []
            trn_ctxs: List[StructuredContext] = []
            trn_sols: List[np.ndarray] = []
            for k in range(4):
                sp_tr = {
                    "instance_id": f"r5_smoke_trn_{fid}_{k:02d}",
                    "seed": sm_base + k,
                    "gamma": 1.35,
                    "lambda_F": 2.5,
                    "xi": 0.03,
                    "expansion_cap_ratio": exp_cap,
                    "lambda_E": lam_e,
                    "demand_multiplier": 1.0,
                    "n_fac": 6,
                    "n_cust": 12,
                    "n_scen": 4,
                    "n_regions": 3,
                }
                inst_tr = instantiate_phase1a_instance(sp_tr)
                rec_tr, _ = solve_milp_with_discovery(
                    inst_tr, time_limit=10.0, mip_rel_gap=1e-4, random_seed=sp_tr["seed"]
                )
                assert rec_tr.primal_solution is not None
                trn_insts.append(inst_tr)
                trn_ctxs.append(build_structured_context(inst_tr))
                trn_sols.append(rec_tr.primal_solution.copy())
            l1 = L1ParametricLaw(max_rank=4, ridge_alpha=1.0, min_std=0.03)
            l1.fit(trn_ctxs, trn_sols, encode_fn=None, rng=make_rng(301 + int(fam["family_idx"])))
            ya_scales = freeze_binary_aggregate_scales_on_train_fold(
                trn_insts, trn_ctxs, trn_sols, max_rank=4
            )
            source_ya_bundle_sha256 = "smoke_in_memory"
            source_v1_pkl_sha256 = "smoke_in_memory"
            ref_stage1_root = work_dir / "smoke_ref_stage1_raw"
        else:
            source_ya_dir = Path(args.source_ya_dir).resolve()
            ya_bundle_path = source_ya_dir / "stage2_cal" / f"{fid}_bundle.pkl"
            if not ya_bundle_path.exists():
                raise FileNotFoundError(f"Missing frozen Round-4 YA bundle: {ya_bundle_path}")
            source_ya_bundle_sha256 = _file_sha256(ya_bundle_path)
            with open(ya_bundle_path, "rb") as fh:
                ya_bundle = pickle.load(fh)
            l1 = ya_bundle["models"]["L1"]
            ya_scales = dict(ya_bundle["YA_scales"])
            source_v1_pkl_sha256 = str(ya_bundle["source_v1_pkl_sha256"])

            # Cross-check immutable phase1a_tracka_v1 pickle SHA-256 if accessible
            v1_pkl_path = (
                Path(args.source_v1_dir).resolve()
                / "stage2_models"
                / f"{fam['v1_config_key']}.pkl"
            )
            if v1_pkl_path.exists():
                actual_v1_sha = _file_sha256(v1_pkl_path)
                if actual_v1_sha != source_v1_pkl_sha256:
                    raise RuntimeError(
                        f"Frozen v1 pickle SHA mismatch for {fid}: {actual_v1_sha} != {source_v1_pkl_sha256}"
                    )
            ref_stage1_root = source_ya_dir / "stage1_raw"

        s_ind = float(ya_scales["s_ind"])
        s_pair = float(ya_scales["s_pair"])
        s_total = float(ya_scales["s_total"])

        cal_specs = sorted(
            [m for m in manifest if m["role"] == fam["cal_role"]],
            key=lambda r: int(r["role_index"]),
        )
        cal_insts: List[TrackACFLPInstance] = []
        cal_truths: List[TruthRecord] = []
        cal_pools: List[List[np.ndarray]] = []
        cal_ids: List[str] = []
        for sp in cal_specs:
            p_s1 = ref_stage1_root / f"inst_{int(sp['stage1_index']):03d}.json"
            s1 = json.loads(p_s1.read_text(encoding="utf-8"))
            if str(s1["instance_id"]) != str(sp["instance_id"]):
                raise RuntimeError(f"Cal instance_id mismatch in {p_s1}")
            inst = instantiate_phase1a_instance(sp)
            cal_insts.append(inst)
            cal_truths.append(_truth_record_from_dict(s1["truth_record"]))
            cal_pools.append([np.asarray(v, dtype=np.float64) for v in s1["incumbent_pool"]])
            cal_ids.append(str(sp["instance_id"]))

        cal_result = calibrate_common_pool_y_yp_ya(
            cal_insts,
            cal_truths,
            cal_pools,
            l1,
            s_ind=s_ind,
            s_pair=s_pair,
            s_total=s_total,
            r_cut=r_cut,
            delta_cut=eff_delta,
            beta_cal=float(args.beta_cal),
            cal_instance_ids=cal_ids,
        )
        stage_wall_sec = time.perf_counter() - t_fam0

        bundle = {
            "family": fam,
            "run_governance": gov,
            "source_ya_bundle_sha256": source_ya_bundle_sha256,
            "source_v1_pkl_sha256": source_v1_pkl_sha256,
            "models": {"L1": l1},
            "YA_scales": ya_scales,
            "cal_instance_ids": cal_ids,
            "calibration": cal_result,
            "stage1_cal_wall_sec": stage_wall_sec,
        }
        pkl_out = cal_dir / f"{fid}_bundle.pkl"
        tmp_pkl = pkl_out.with_name(pkl_out.name + f".tmp.{os.getpid()}")
        with open(tmp_pkl, "wb") as fh:
            pickle.dump(bundle, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp_pkl.replace(pkl_out)

        cal_json = {
            "family": fam,
            "node": socket.gethostname().split(".")[0],
            "run_governance": gov,
            "source_ya_bundle_sha256": source_ya_bundle_sha256,
            "source_v1_pkl_sha256": source_v1_pkl_sha256,
            "YA_scales": ya_scales,
            "cal_instance_ids": cal_ids,
            "calibration": cal_result,
            "stage1_cal_wall_sec": json_safe_float(stage_wall_sec),
            "peak_rss_mb": json_safe_float(_peak_rss_mb()),
        }
        write_json_atomic(cal_dir / f"{fid}_cal.json", cal_json)

        results_summary[fid] = {
            "q_Y": cal_result["geometries"]["Y"]["split_conformal"]["q_hat"],
            "q_YP": cal_result["geometries"]["YP"]["split_conformal"]["q_hat"],
            "q_YA": cal_result["geometries"]["YA"]["split_conformal"]["q_hat"],
            "k": cal_result["geometries"]["Y"]["split_conformal"]["order_statistic_k"],
            "n_cal": cal_result["common_pool_stats"]["n_cal"],
            "n_unknown": cal_result["common_pool_stats"]["n_unknown"],
            "stage1_cal_wall_sec": round(stage_wall_sec, 4),
        }

    print(
        json.dumps(
            {"stage": "r5-y-yp-ya-calibrate", "status": "complete", "families": results_summary},
            indent=2,
        ),
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Stage 2: 4-Arm Randomized Block Evaluation on Existing 16 Dev Targets
# ---------------------------------------------------------------------------


def _eval_spec_params(
    unit: Dict[str, Any],
    *,
    arm_time_limit: float,
    mip_rel_gap: float,
    r_cut: float,
    r_target: float,
    delta_cut: float,
    beta_cal: float,
) -> Dict[str, Any]:
    return {
        **unit,
        "arm_time_limit": float(arm_time_limit),
        "mip_rel_gap": float(mip_rel_gap),
        "r_cut": float(r_cut),
        "r_target": float(r_target),
        "delta_cut": float(delta_cut),
        "beta_cal": float(beta_cal),
    }


def cmd_eval_single(args: argparse.Namespace) -> int:
    torch.set_num_threads(1)
    t_u0 = time.perf_counter()
    manifest = build_manifest(smoke=args.smoke)
    manifest_hash = compute_manifest_hash(manifest)
    source_commit = resolve_source_commit(args.source_commit)
    families = build_families()
    units = build_eval_units(manifest)
    eff_delta = effective_delta_cut(args.delta_cut, args.smoke)
    r_cut = float(args.r_cut)
    r_target = float(args.r_target)
    arm_tl = float(args.arm_time_limit)
    mip_gap = float(args.mip_rel_gap)

    u_idx = int(args.unit_index)
    if not (0 <= u_idx < len(units)):
        raise ValueError(f"unit_index={u_idx} out of [0, {len(units)})")
    unit = units[u_idx]
    fam = families[int(unit["family_idx"])]
    spec = manifest[int(unit["stage1_index"])]
    work_dir = Path(args.work_dir).resolve()

    # Load ex-post reference (NEVER leaked to any arm!)
    ref_root = (
        (work_dir / "smoke_ref_stage1_raw")
        if args.smoke
        else (Path(args.source_ya_dir).resolve() / "stage1_raw")
    )
    ref_s1 = json.loads((ref_root / f"inst_{int(spec['stage1_index']):03d}.json").read_text(encoding="utf-8"))
    if str(ref_s1["instance_id"]) != str(spec["instance_id"]):
        raise RuntimeError(f"Ex-post ref instance_id mismatch for {spec['instance_id']}")
    ref_truth = _truth_record_from_dict(ref_s1["truth_record"])
    ref_pool = [np.asarray(v, dtype=np.float64) for v in ref_s1["incumbent_pool"]]
    l_ref = float(ref_truth.dual_bound)
    u_ref = float(ref_truth.primal_value)

    # Load verified Stage-1 calibration bundle
    bundle_path = work_dir / "stage1_cal" / f"{fam['family_id']}_bundle.pkl"
    with open(bundle_path, "rb") as fh:
        bundle = pickle.load(fh)
    exp_cal_gov = build_screen_governance(
        stage="stage1_cal",
        run_id=args.run_id,
        manifest_hash=manifest_hash,
        source_commit=source_commit,
        smoke=args.smoke,
        spec_params=_cal_spec_params(
            fam, r_cut=r_cut, r_target=r_target, delta_cut=eff_delta, beta_cal=float(args.beta_cal)
        ),
    )
    verify_screen_governance(bundle, exp_cal_gov, f"eval-load-cal {fam['family_id']}")

    l1: L1ParametricLaw = bundle["models"]["L1"]
    s_ind = float(bundle["YA_scales"]["s_ind"])
    s_pair = float(bundle["YA_scales"]["s_pair"])
    s_total = float(bundle["YA_scales"]["s_total"])
    cal_geoms = bundle["calibration"]["geometries"]
    q_Y = parse_safe_float(cal_geoms["Y"]["split_conformal"]["q_hat"])
    q_YP = parse_safe_float(cal_geoms["YP"]["split_conformal"]["q_hat"])
    q_YA = parse_safe_float(cal_geoms["YA"]["split_conformal"]["q_hat"])

    inst = instantiate_phase1a_instance(spec)
    ctx = build_structured_context(inst)
    st = l1.predict_marginal_stats(ctx)
    pairs_t = derive_public_facility_pairs(facility_coords=inst.facility_coords)

    dom_full = FullDomainCut(ctx)
    full_sig = compute_domain_signature_hash(dom_full)

    dom_Y = BinaryAggregateCutDomain(
        context=ctx,
        q_hat=q_Y,
        q_prob_bin=st["bin_prob"],
        pairs=(),
        include_total=False,
        s_ind=1.0,
        s_pair=1.0,
        s_total=1.0,
        empty_binary_fallback="monotone_nearest_union",
    )
    dom_YP = BinaryAggregateCutDomain(
        context=ctx,
        q_hat=q_YP,
        q_prob_bin=st["bin_prob"],
        pairs=pairs_t,
        include_total=False,
        s_ind=s_ind,
        s_pair=s_pair,
        s_total=s_total,
        empty_binary_fallback="monotone_nearest_union",
    )
    dom_YA = BinaryAggregateCutDomain(
        context=ctx,
        q_hat=q_YA,
        q_prob_bin=st["bin_prob"],
        pairs=pairs_t,
        include_total=True,
        s_ind=s_ind,
        s_pair=s_pair,
        s_total=s_total,
        empty_binary_fallback="monotone_nearest_union",
    )

    # Ex-post retention audit on verified 1% and 2% target pools (NEVER leaked to arms!)
    expost_1pct = filter_verified_1pct_witness_pool(inst, ref_truth, ref_pool, r_cut=r_cut)
    expost_2pct = filter_verified_1pct_witness_pool(inst, ref_truth, ref_pool, r_cut=r_target)
    vpool_1pct = [entry["x"] for entry in expost_1pct["verified_pool"]]
    vpool_2pct = [entry["x"] for entry in expost_2pct["verified_pool"]]

    geometry_audit: Dict[str, Any] = {}
    for g_name, dom_obj, q_val in (("Y", dom_Y, q_Y), ("YP", dom_YP, q_YP), ("YA", dom_YA, q_YA)):
        sig = compute_domain_signature_hash(dom_obj)
        vf = dom_obj.log_volume_and_fixing()
        cold_in_r = bool(
            ref_truth.primal_solution is not None
            and dom_obj.contains(ref_truth.primal_solution, tol=1e-6)
        )
        any_k1_in_r = any(dom_obj.contains(x, tol=1e-6) for x in vpool_1pct)
        any_k2_in_r = any(dom_obj.contains(x, tol=1e-6) for x in vpool_2pct)
        pruned_frac = float(vf["binary_combinatorial_pruned_fraction"])
        geometry_audit[g_name] = {
            "q_hat": json_safe_float(q_val),
            "domain_signature_hash": sig,
            "domain_differs_from_full_domain": bool(sig != full_sig),
            "n_fixed_binaries": int(round(vf["n_fixed_binaries"])),
            "binary_fixing_fraction": json_safe_float(vf["binary_fixing_fraction"]),
            "n_aggregate_rows": int(round(vf["n_aggregate_rows"])),
            "n_active_pair_constraints": int(round(vf["n_active_pair_constraints"])),
            "n_pair_at_least_one": int(round(vf["n_pair_at_least_one"])),
            "n_pair_exact_one": int(round(vf["n_pair_exact_one"])),
            "n_pair_at_most_one": int(round(vf["n_pair_at_most_one"])),
            "total_cardinality_bounds": [
                int(round(vf["total_cardinality_lb"])),
                int(round(vf["total_cardinality_ub"])),
            ],
            "binary_combinatorial_retention_ratio": json_safe_float(
                vf["binary_combinatorial_retention_ratio"]
            ),
            "binary_combinatorial_pruned_fraction": json_safe_float(pruned_frac),
            "combinatorial_pruning_pct": json_safe_float(100.0 * pruned_frac),
            "binary_combinatorial_log2_reduction": json_safe_float(
                vf["binary_combinatorial_log2_reduction"]
            ),
            "cold_opt_in_R": cold_in_r,
            "any_K1pct_in_R": any_k1_in_r,
            "any_K2pct_in_R": any_k2_in_r,
        }

    # Randomized arm execution order INCLUDING Online-Cold per target block
    rng_order = make_rng(_deterministic_seed("r5_y_yp_ya_arm_order", unit["instance_id"], spec["seed"]))
    arm_order = list(ARM_NAMES)
    rng_order.shuffle(arm_order)

    seed = int(spec["seed"])
    arms: Dict[str, Any] = {}
    for pos, arm_name in enumerate(arm_order):
        if arm_name == "Online-Cold":
            res = _run_online_cold_arm(
                inst=inst,
                l_ref=l_ref,
                arm_time_limit=arm_tl,
                mip_rel_gap=mip_gap,
                seed=seed,
                r_cut=r_cut,
                r_target=r_target,
            )
        elif arm_name == "Y-Cut-Only":
            res = _run_cut_only_arm(
                inst=inst,
                cut_domain=dom_Y,
                full_domain_sig=full_sig,
                q_hat=q_Y,
                geometry_tag="Y",
                l_ref=l_ref,
                arm_time_limit=arm_tl,
                mip_rel_gap=mip_gap,
                seed=seed,
                r_cut=r_cut,
                r_target=r_target,
            )
        elif arm_name == "YP-Cut-Only":
            res = _run_cut_only_arm(
                inst=inst,
                cut_domain=dom_YP,
                full_domain_sig=full_sig,
                q_hat=q_YP,
                geometry_tag="YP",
                l_ref=l_ref,
                arm_time_limit=arm_tl,
                mip_rel_gap=mip_gap,
                seed=seed,
                r_cut=r_cut,
                r_target=r_target,
            )
        elif arm_name == "YA-Cut-Only":
            res = _run_cut_only_arm(
                inst=inst,
                cut_domain=dom_YA,
                full_domain_sig=full_sig,
                q_hat=q_YA,
                geometry_tag="YA",
                l_ref=l_ref,
                arm_time_limit=arm_tl,
                mip_rel_gap=mip_gap,
                seed=seed,
                r_cut=r_cut,
                r_target=r_target,
            )
        else:
            raise ValueError(f"Unknown arm {arm_name!r}")
        res["execution_position"] = int(pos)
        arms[arm_name] = res

    gov = build_screen_governance(
        stage="stage2_eval",
        run_id=args.run_id,
        manifest_hash=manifest_hash,
        source_commit=source_commit,
        smoke=args.smoke,
        spec_params=_eval_spec_params(
            unit,
            arm_time_limit=arm_tl,
            mip_rel_gap=mip_gap,
            r_cut=r_cut,
            r_target=r_target,
            delta_cut=eff_delta,
            beta_cal=float(args.beta_cal),
        ),
    )

    payload = {
        "unit": unit,
        "node": socket.gethostname().split(".")[0],
        "run_governance": gov,
        "ex_post_reference": {
            "L_ref": json_safe_float(l_ref),
            "U_ref": json_safe_float(u_ref),
            "ref_status": str(ref_truth.status),
            "ref_wall_sec": ref_s1["total_wall_sec"],
            "ref_mip_node_count": int(ref_s1["mip_node_count"]),
            "n_verified_1pct_pool": int(expost_1pct["n_verified_eligible"]),
            "n_verified_2pct_pool": int(expost_2pct["n_verified_eligible"]),
        },
        "public_facility_pairs": [list(p) for p in pairs_t],
        "geometry_audit": geometry_audit,
        "arm_execution_order": arm_order,
        "arms": arms,
        "unit_wall_sec": json_safe_float(time.perf_counter() - t_u0),
        "peak_rss_mb": json_safe_float(_peak_rss_mb()),
        "runtime_metadata": collect_runtime_metadata(),
    }
    write_json_atomic(Path(args.out_path), payload)
    print(
        json.dumps(
            {
                "stage": "r5-y-yp-ya-eval-single",
                "unit_index": u_idx,
                "family_id": unit["family_id"],
                "instance_id": unit["instance_id"],
                "arm_order": arm_order,
                "T_stat_2pct_capped": {
                    a: arms[a]["T_stat_2pct_capped"] for a in ARM_NAMES
                },
                "unit_wall_sec": payload["unit_wall_sec"],
            }
        ),
        flush=True,
    )
    return 0


def cmd_eval_shard(args: argparse.Namespace) -> int:
    node = socket.gethostname().split(".")[0]
    if not (args.smoke or args.allow_non_cluster_smoke) and node not in ALLOWED_CLUSTER_NODES:
        raise RuntimeError(f"Round-5 Y/YP/YA screen shards MUST run on node001-node006, got {node}")

    manifest = build_manifest(smoke=args.smoke)
    manifest_hash = compute_manifest_hash(manifest)
    source_commit = resolve_source_commit(args.source_commit)
    units = build_eval_units(manifest)
    eff_delta = effective_delta_cut(args.delta_cut, args.smoke)

    start = int(args.start)
    end = len(units) if int(args.end) < 0 else int(args.end)
    if not (0 <= start < end <= len(units)):
        raise ValueError(f"Invalid eval shard range [{start}, {end}) for {len(units)} units")

    eff_workers = max(1, min(int(args.workers), MAX_WORKERS_PER_NODE, end - start))
    work_dir = Path(args.work_dir).resolve()
    raw_dir = work_dir / "stage2_raw"
    logs_dir = work_dir / "stage2_logs"
    shards_dir = work_dir / "shards"
    for d in (raw_dir, logs_dir, shards_dir):
        d.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    completed: List[int] = []
    skipped: List[int] = []
    pending: List[int] = []
    failures: List[Dict[str, Any]] = []
    total_items = end - start

    for idx in range(start, end):
        out_file = raw_dir / f"unit_{idx:03d}.json"
        if out_file.exists():
            exp_gov = build_screen_governance(
                stage="stage2_eval",
                run_id=args.run_id,
                manifest_hash=manifest_hash,
                source_commit=source_commit,
                smoke=args.smoke,
                spec_params=_eval_spec_params(
                    units[idx],
                    arm_time_limit=float(args.arm_time_limit),
                    mip_rel_gap=float(args.mip_rel_gap),
                    r_cut=float(args.r_cut),
                    r_target=float(args.r_target),
                    delta_cut=eff_delta,
                    beta_cal=float(args.beta_cal),
                ),
            )
            verify_screen_governance(
                json.loads(out_file.read_text(encoding="utf-8")), exp_gov, f"eval-resume unit_{idx:03d}"
            )
            skipped.append(idx)
            completed.append(idx)
        else:
            pending.append(idx)

    child_env = os.environ.copy()
    child_env["OMP_NUM_THREADS"] = "1"
    child_env["MKL_NUM_THREADS"] = "1"
    child_env["OPENBLAS_NUM_THREADS"] = "1"
    child_env["NUMEXPR_NUM_THREADS"] = "1"
    child_env["CUDA_VISIBLE_DEVICES"] = ""
    child_env["PYTHONPATH"] = str(REPO_ROOT)
    child_env["BMP_SOURCE_COMMIT"] = source_commit

    def _run_one(idx: int) -> Tuple[int, int, str]:
        out_file = raw_dir / f"unit_{idx:03d}.json"
        log_file = logs_dir / f"unit_{idx:03d}.log"
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "eval-single",
            "--run-id",
            str(args.run_id),
            "--source-commit",
            str(source_commit),
            "--work-dir",
            str(work_dir),
            "--source-ya-dir",
            str(args.source_ya_dir),
            "--unit-index",
            str(idx),
            "--out-path",
            str(out_file),
            "--arm-time-limit",
            str(args.arm_time_limit),
            "--mip-rel-gap",
            str(args.mip_rel_gap),
            "--r-cut",
            str(args.r_cut),
            "--r-target",
            str(args.r_target),
            "--delta-cut",
            str(eff_delta),
            "--beta-cal",
            str(args.beta_cal),
        ]
        if args.smoke:
            cmd.append("--smoke")
        proc = subprocess.run(cmd, env=child_env, text=True, capture_output=True)
        log_file.write_text(
            f"CMD: {' '.join(cmd)}\nRC: {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}\n",
            encoding="utf-8",
        )
        return idx, proc.returncode, (proc.stderr or proc.stdout)[-800:]

    if pending:
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            futs = {pool.submit(_run_one, idx): idx for idx in pending}
            for fut in as_completed(futs):
                idx, rc, tail = fut.result()
                if rc == 0 and (raw_dir / f"unit_{idx:03d}.json").exists():
                    completed.append(idx)
                    print(
                        "SCHEDULEURM_PROGRESS "
                        + json.dumps(
                            {
                                "current": len(completed),
                                "total": total_items,
                                "unit": "r5_y_yp_ya_eval_unit",
                                "elapsed_seconds": round(time.monotonic() - t0, 3),
                            }
                        ),
                        flush=True,
                    )
                else:
                    failures.append({"unit_index": idx, "returncode": rc, "tail": tail})

    receipt = {
        "stage": "r5-y-yp-ya-eval-shard",
        "status": "complete" if not failures else "failed",
        "run_id": args.run_id,
        "manifest_hash": manifest_hash,
        "source_commit": source_commit,
        "node": node,
        "start": start,
        "end": end,
        "effective_workers": eff_workers,
        "completed_count": len(completed),
        "skipped_existing_count": len(skipped),
        "failures": failures,
        "shard_wall_sec": json_safe_float(time.monotonic() - t0),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json_atomic(shards_dir / f"eval_shard_{start:03d}_{end:03d}.json", receipt)
    print(json.dumps(receipt), flush=True)
    return 0 if not failures else 1


# ---------------------------------------------------------------------------
# Stage 3: Governance-Verified Aggregation, R* Selection & <= 1.0 Core-Hr Ledger
# ---------------------------------------------------------------------------


def _safe_opt_stats(vals: Sequence[Optional[Any]]) -> Dict[str, Any]:
    nums = [
        float(v)
        for v in vals
        if v is not None and isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) >= 0.0
    ]
    if not nums:
        return {"n_valid": 0, "mean": None, "median": None, "q25": None, "q75": None}
    arr = np.asarray(nums, dtype=np.float64)
    return {
        "n_valid": int(arr.size),
        "mean": json_safe_float(float(np.mean(arr))),
        "median": json_safe_float(float(np.median(arr))),
        "q25": json_safe_float(float(np.quantile(arr, 0.25))),
        "q75": json_safe_float(float(np.quantile(arr, 0.75))),
    }


def _summarize_arm_rows(arows: List[Dict[str, Any]], arm_tl: float) -> Dict[str, Any]:
    n_t = len(arows)
    t_stat_raw = [parse_safe_float(a["T_stat_2pct"]) for a in arows]
    t_stat_cap = [parse_safe_float(a["T_stat_2pct_capped"]) for a in arows]
    t_g2_raw = [parse_safe_float(a["T_global_2pct"]) for a in arows]
    t_tk2_raw = [parse_safe_float(a["T_K_2pct"]) for a in arows]
    t_tk1_raw = [parse_safe_float(a["T_K_1pct"]) for a in arows]
    obs_walls = [parse_safe_float(a["observed_wall_sec"]) for a in arows]
    act_gaps = [parse_safe_float(a["actual_gap"]) for a in arows]
    rel_gaps = [parse_safe_float(a["rel_gap_to_L_ref"]) for a in arows]
    nodes = [float(a["mip_node_count"]) for a in arows]
    diags = [a.get("highs_diagnostics", {}) for a in arows]

    return {
        "count": int(n_t),
        "validity_kind": arows[0]["validity_kind"],
        "T_stat_2pct": _stats_with_inf(t_stat_raw, cap_for_unreached=arm_tl),
        "T_stat_2pct_capped_mean": json_safe_float(float(np.mean(t_stat_cap))),
        "T_stat_2pct_capped_median": json_safe_float(float(np.median(t_stat_cap))),
        "delivered_stat_rate": json_safe_float(
            sum(1 for a in arows if a["delivered_stat_within_deadline"]) / float(max(1, n_t))
        ),
        "delivered_stat_count": int(sum(1 for a in arows if a["delivered_stat_within_deadline"])),
        "T_global_2pct": _stats_with_inf(t_g2_raw, cap_for_unreached=arm_tl),
        "delivered_global_2pct_rate": json_safe_float(
            sum(1 for a in arows if a["delivered_global_2pct_within_deadline"]) / float(max(1, n_t))
        ),
        "T_K_2pct": _stats_with_inf(t_tk2_raw, cap_for_unreached=arm_tl),
        "hit_K_2pct_rate": json_safe_float(
            sum(1 for a in arows if a["hit_K_2pct"]) / float(max(1, n_t))
        ),
        "T_K_1pct": _stats_with_inf(t_tk1_raw, cap_for_unreached=arm_tl),
        "hit_K_1pct_rate": json_safe_float(
            sum(1 for a in arows if a["hit_K_1pct"]) / float(max(1, n_t))
        ),
        "observed_wall_sec": _stats_with_inf(obs_walls),
        "observed_wall_max_sec": json_safe_float(float(max(obs_walls))) if obs_walls else 0.0,
        "actual_gap": _stats_with_inf(act_gaps),
        "rel_gap_to_L_ref": _stats_with_inf(rel_gaps),
        "mip_node_count": _stats_with_inf(nodes),
        "is_restricted_domain_rate": json_safe_float(
            sum(1 for a in arows if a["is_restricted_domain"]) / float(max(1, n_t))
        ),
        "domain_is_full_domain_degenerate_rate": json_safe_float(
            sum(1 for a in arows if a.get("domain_is_full_domain_degenerate")) / float(max(1, n_t))
        ),
        "fell_back_to_full_domain_rate": json_safe_float(
            sum(1 for a in arows if a.get("fell_back_to_full_domain")) / float(max(1, n_t))
        ),
        "highs_diagnostics_summary": {
            "simplex_iteration_count": _safe_opt_stats(
                [d.get("simplex_iteration_count") for d in diags]
            ),
            "log_lp_iterations": _safe_opt_stats([d.get("log_lp_iterations") for d in diags]),
            "log_lp_iters_heuristics": _safe_opt_stats(
                [d.get("log_lp_iters_heuristics") for d in diags]
            ),
            "presolve_rows": _safe_opt_stats([d.get("presolve_rows") for d in diags]),
            "presolve_rows_removed": _safe_opt_stats([d.get("presolve_rows_removed") for d in diags]),
            "presolve_cols": _safe_opt_stats([d.get("presolve_cols") for d in diags]),
            "presolve_cols_removed": _safe_opt_stats([d.get("presolve_cols_removed") for d in diags]),
            "presolve_nnz_removed": _safe_opt_stats([d.get("presolve_nnz_removed") for d in diags]),
            "log_presolve_sec": _safe_opt_stats([d.get("log_presolve_sec") for d in diags]),
            "log_solve_sec": _safe_opt_stats([d.get("log_solve_sec") for d in diags]),
            "log_root_time_sec": _safe_opt_stats([d.get("log_root_time_sec") for d in diags]),
            "log_restarts_count": _safe_opt_stats([d.get("log_restarts_count") for d in diags]),
        },
    }


def _compute_paired_block(f_recs: List[Dict[str, Any]], arm_tl: float) -> Dict[str, Any]:
    paired_specs = [
        ("YP-Cut-Only", "Y-Cut-Only", "YP_vs_Y"),
        ("YA-Cut-Only", "Y-Cut-Only", "YA_vs_Y"),
        ("YA-Cut-Only", "YP-Cut-Only", "YA_vs_YP"),
        ("Y-Cut-Only", "Online-Cold", "Y_vs_Online_Cold"),
        ("YP-Cut-Only", "Online-Cold", "YP_vs_Online_Cold"),
        ("YA-Cut-Only", "Online-Cold", "YA_vs_Online_Cold"),
    ]
    out: Dict[str, Any] = {}
    for new_a, base_a, lbl in paired_specs:
        base_ts = [parse_safe_float(r["arms"][base_a]["T_stat_2pct_capped"]) for r in f_recs]
        new_ts = [parse_safe_float(r["arms"][new_a]["T_stat_2pct_capped"]) for r in f_recs]
        base_tk2 = [parse_safe_float(r["arms"][base_a]["T_K_2pct_capped"]) for r in f_recs]
        new_tk2 = [parse_safe_float(r["arms"][new_a]["T_K_2pct_capped"]) for r in f_recs]
        base_w = [parse_safe_float(r["arms"][base_a]["observed_wall_sec"]) for r in f_recs]
        new_w = [parse_safe_float(r["arms"][new_a]["observed_wall_sec"]) for r in f_recs]
        base_n = [float(r["arms"][base_a]["mip_node_count"]) for r in f_recs]
        new_n = [float(r["arms"][new_a]["mip_node_count"]) for r in f_recs]
        m_b_ts = float(np.mean(base_ts))
        m_n_ts = float(np.mean(new_ts))
        m_b_tk2 = float(np.mean(base_tk2))
        m_n_tk2 = float(np.mean(new_tk2))
        m_b_w = float(np.mean(base_w))
        m_n_w = float(np.mean(new_w))
        m_b_n = float(np.mean(base_n))
        m_n_n = float(np.mean(new_n))
        out[lbl] = {
            "new_arm": new_a,
            "base_arm": base_a,
            "n_paired": len(f_recs),
            "T_stat_2pct_capped_savings_sec": _stats_with_inf(
                [b - n for b, n in zip(base_ts, new_ts)]
            ),
            "T_stat_2pct_capped_rel_improvement_pct": json_safe_float(
                100.0 * (m_b_ts - m_n_ts) / max(m_b_ts, 1e-12)
            ),
            "T_K_2pct_capped_savings_sec": _stats_with_inf(
                [b - n for b, n in zip(base_tk2, new_tk2)]
            ),
            "T_K_2pct_capped_rel_improvement_pct": json_safe_float(
                100.0 * (m_b_tk2 - m_n_tk2) / max(m_b_tk2, 1e-12)
            ),
            "observed_wall_savings_sec": _stats_with_inf([b - n for b, n in zip(base_w, new_w)]),
            "observed_wall_rel_improvement_pct": json_safe_float(
                100.0 * (m_b_w - m_n_w) / max(m_b_w, 1e-12)
            ),
            "mip_node_reduction": _stats_with_inf([b - n for b, n in zip(base_n, new_n)]),
            "mip_node_rel_reduction_pct": json_safe_float(
                100.0 * (m_b_n - m_n_n) / max(m_b_n, 1e-12)
            ),
        }
    return out


def cmd_aggregate(args: argparse.Namespace) -> int:
    manifest = build_manifest(smoke=args.smoke)
    manifest_hash = compute_manifest_hash(manifest)
    source_commit = resolve_source_commit(args.source_commit)
    families = build_families()
    units = build_eval_units(manifest)
    eff_delta = effective_delta_cut(args.delta_cut, args.smoke)
    arm_tl = float(args.arm_time_limit)
    mip_gap = float(args.mip_rel_gap)
    r_cut = float(args.r_cut)
    r_target = float(args.r_target)
    work_dir = Path(args.work_dir).resolve()

    # 1) Load & verify Stage-1 calibration JSONs
    s1_by_fam: Dict[str, Dict[str, Any]] = {}
    s1_wall_sum = 0.0
    for fam in families:
        fid = fam["family_id"]
        p = work_dir / "stage1_cal" / f"{fid}_cal.json"
        rec = json.loads(p.read_text(encoding="utf-8"))
        exp_gov = build_screen_governance(
            stage="stage1_cal",
            run_id=args.run_id,
            manifest_hash=manifest_hash,
            source_commit=source_commit,
            smoke=args.smoke,
            spec_params=_cal_spec_params(
                fam, r_cut=r_cut, r_target=r_target, delta_cut=eff_delta, beta_cal=float(args.beta_cal)
            ),
        )
        verify_screen_governance(rec, exp_gov, f"agg-s1 {fid}")
        s1_by_fam[fid] = rec
        s1_wall_sum += parse_safe_float(rec["stage1_cal_wall_sec"])

    # 2) Load & verify Stage-2 eval JSONs
    s2_recs: List[Dict[str, Any]] = []
    s2_wall_sum = 0.0
    for u in units:
        p = work_dir / "stage2_raw" / f"unit_{int(u['unit_index']):03d}.json"
        rec = json.loads(p.read_text(encoding="utf-8"))
        exp_gov = build_screen_governance(
            stage="stage2_eval",
            run_id=args.run_id,
            manifest_hash=manifest_hash,
            source_commit=source_commit,
            smoke=args.smoke,
            spec_params=_eval_spec_params(
                u,
                arm_time_limit=arm_tl,
                mip_rel_gap=mip_gap,
                r_cut=r_cut,
                r_target=r_target,
                delta_cut=eff_delta,
                beta_cal=float(args.beta_cal),
            ),
        )
        verify_screen_governance(rec, exp_gov, f"agg-s2 unit_{int(u['unit_index']):03d}")
        s2_recs.append(rec)
        s2_wall_sum += parse_safe_float(rec["unit_wall_sec"])

    total_wall_sec = s1_wall_sum + s2_wall_sum
    total_core_hours = total_wall_sec / 3600.0
    theoretical_solver_bound_core_hours = (len(units) * len(ARM_NAMES) * arm_tl) / 3600.0
    compute_ledger = {
        "hard_core_hour_cap": HARD_CORE_HOUR_CAP,
        "theoretical_solver_bound_core_hours": json_safe_float(theoretical_solver_bound_core_hours),
        "within_core_hour_cap": bool(total_core_hours <= HARD_CORE_HOUR_CAP),
        "extra_witness_mips_run": 0,
        "extra_reference_milps_run": 0,
        "stages": [
            {
                "stage": "stage1_common_pool_1pct_calibration_zero_extra_mips",
                "unit_count": len(s1_by_fam),
                "sum_actual_worker_wall_sec": json_safe_float(s1_wall_sum),
                "core_hours": json_safe_float(s1_wall_sum / 3600.0),
            },
            {
                "stage": "stage2_4arm_randomized_dev_eval",
                "unit_count": len(s2_recs),
                "sum_actual_worker_wall_sec": json_safe_float(s2_wall_sum),
                "core_hours": json_safe_float(s2_wall_sum / 3600.0),
            },
        ],
        "total_actual_worker_wall_sec": json_safe_float(total_wall_sec),
        "total_core_hours": json_safe_float(total_core_hours),
    }

    family_summaries: Dict[str, Any] = {}
    for fam in families:
        fid = fam["family_id"]
        s1 = s1_by_fam[fid]
        f_recs = sorted(
            [r for r in s2_recs if r["unit"]["family_id"] == fid],
            key=lambda r: int(r["unit"]["role_index"]),
        )
        n_t = len(f_recs)

        cal_compact: Dict[str, Any] = {}
        for g in GEOMETRY_NAMES:
            cg = s1["calibration"]["geometries"][g]
            cal_compact[g] = {
                "n_cal": int(cg["n_cal"]),
                "n_unknown": int(cg["n_unknown"]),
                "split_conformal": cg["split_conformal"],
                "pac_binomial": cg["pac_binomial"],
                "controlling_block_counts": cg["controlling_block_counts"],
                "finite_score_median": cg["finite_score_median"],
                "finite_score_q95": cg["finite_score_q95"],
                "finite_score_max": cg["finite_score_max"],
            }

        geom_sum: Dict[str, Any] = {}
        for g in GEOMETRY_NAMES:
            grows = [r["geometry_audit"][g] for r in f_recs]
            geom_sum[g] = {
                "q_hat": grows[0]["q_hat"],
                "domain_differs_from_full_rate": json_safe_float(
                    sum(1 for x in grows if x["domain_differs_from_full_domain"]) / float(max(1, n_t))
                ),
                "n_fixed_binaries": _stats_with_inf([float(x["n_fixed_binaries"]) for x in grows]),
                "binary_fixing_fraction": _stats_with_inf(
                    [parse_safe_float(x["binary_fixing_fraction"]) for x in grows]
                ),
                "n_aggregate_rows": _stats_with_inf([float(x["n_aggregate_rows"]) for x in grows]),
                "n_active_pair_constraints": _stats_with_inf(
                    [float(x["n_active_pair_constraints"]) for x in grows]
                ),
                "n_pair_at_least_one": _stats_with_inf([float(x["n_pair_at_least_one"]) for x in grows]),
                "n_pair_exact_one": _stats_with_inf([float(x["n_pair_exact_one"]) for x in grows]),
                "n_pair_at_most_one": _stats_with_inf([float(x["n_pair_at_most_one"]) for x in grows]),
                "combinatorial_pruning_pct": _stats_with_inf(
                    [parse_safe_float(x["combinatorial_pruning_pct"]) for x in grows]
                ),
                "binary_combinatorial_log2_reduction": _stats_with_inf(
                    [parse_safe_float(x["binary_combinatorial_log2_reduction"]) for x in grows]
                ),
                "cold_opt_in_R_rate": json_safe_float(
                    sum(1 for x in grows if x["cold_opt_in_R"]) / float(max(1, n_t))
                ),
                "any_K1pct_in_R_rate": json_safe_float(
                    sum(1 for x in grows if x["any_K1pct_in_R"]) / float(max(1, n_t))
                ),
                "any_K2pct_in_R_rate": json_safe_float(
                    sum(1 for x in grows if x["any_K2pct_in_R"]) / float(max(1, n_t))
                ),
            }

        arms_sum = {
            aname: _summarize_arm_rows([r["arms"][aname] for r in f_recs], arm_tl)
            for aname in ARM_NAMES
        }
        paired_out = _compute_paired_block(f_recs, arm_tl)

        per_target: List[Dict[str, Any]] = []
        for r in f_recs:
            row_t: Dict[str, Any] = {
                "target_id": r["unit"]["instance_id"],
                "seed": int(r["unit"]["seed"]),
                "arm_execution_order": r["arm_execution_order"],
                "ref_status": r["ex_post_reference"]["ref_status"],
            }
            for g in GEOMETRY_NAMES:
                ga = r["geometry_audit"][g]
                row_t[f"{g}_n_fixed"] = int(ga["n_fixed_binaries"])
                row_t[f"{g}_n_agg_rows"] = int(ga["n_aggregate_rows"])
                row_t[f"{g}_comb_pruned_pct"] = ga["combinatorial_pruning_pct"]
                row_t[f"{g}_cold_opt_in_R"] = bool(ga["cold_opt_in_R"])
                row_t[f"{g}_any_K1pct_in_R"] = bool(ga["any_K1pct_in_R"])
            for an in ARM_NAMES:
                tag = an.replace("-", "_")
                ar = r["arms"][an]
                row_t[f"{tag}_T_stat_2pct"] = ar["T_stat_2pct"]
                row_t[f"{tag}_T_stat_2pct_capped"] = ar["T_stat_2pct_capped"]
                row_t[f"{tag}_delivered_stat"] = bool(ar["delivered_stat_within_deadline"])
                row_t[f"{tag}_T_K_2pct"] = ar["T_K_2pct"]
                row_t[f"{tag}_T_global_2pct"] = ar["T_global_2pct"]
                row_t[f"{tag}_obs_wall"] = ar["observed_wall_sec"]
                row_t[f"{tag}_actual_gap"] = ar["actual_gap"]
                row_t[f"{tag}_nodes"] = int(ar["mip_node_count"])
                row_t[f"{tag}_lp_iters"] = ar["highs_diagnostics"].get("log_lp_iterations")
                row_t[f"{tag}_simplex_iters"] = ar["highs_diagnostics"].get(
                    "simplex_iteration_count"
                )
            per_target.append(row_t)

        family_summaries[fid] = {
            "source_ya_bundle_sha256": s1["source_ya_bundle_sha256"],
            "source_v1_pkl_sha256": s1["source_v1_pkl_sha256"],
            "YA_scales": s1["YA_scales"],
            "common_pool_stats": s1["calibration"]["common_pool_stats"],
            "q_YP_le_q_YA_split_conformal_ok": bool(
                s1["calibration"]["q_YP_le_q_YA_split_conformal_ok"]
            ),
            "calibration": cal_compact,
            "geometry_and_retention": geom_sum,
            "arms": arms_sum,
            "paired_comparisons": paired_out,
            "per_target_table": per_target,
        }

    # Equal-weighted pooled metrics across F_primary and F_mixed (GPT-6 Pro §3.3)
    pooled_arms: Dict[str, Any] = {}
    for aname in ARM_NAMES:
        p_arm = family_summaries["F_primary"]["arms"][aname]
        m_arm = family_summaries["F_mixed"]["arms"][aname]
        pooled_t_stat_cap = 0.5 * (
            parse_safe_float(p_arm["T_stat_2pct_capped_mean"])
            + parse_safe_float(m_arm["T_stat_2pct_capped_mean"])
        )
        pooled_deliv_stat = 0.5 * (
            parse_safe_float(p_arm["delivered_stat_rate"])
            + parse_safe_float(m_arm["delivered_stat_rate"])
        )
        pooled_tk2_cap = 0.5 * (
            parse_safe_float(p_arm["T_K_2pct"]["mean_capped"])
            + parse_safe_float(m_arm["T_K_2pct"]["mean_capped"])
        )
        pooled_tg2_cap = 0.5 * (
            parse_safe_float(p_arm["T_global_2pct"]["mean_capped"])
            + parse_safe_float(m_arm["T_global_2pct"]["mean_capped"])
        )
        pooled_deliv_g2 = 0.5 * (
            parse_safe_float(p_arm["delivered_global_2pct_rate"])
            + parse_safe_float(m_arm["delivered_global_2pct_rate"])
        )
        pooled_wall = 0.5 * (
            parse_safe_float(p_arm["observed_wall_sec"]["mean"])
            + parse_safe_float(m_arm["observed_wall_sec"]["mean"])
        )
        pooled_nodes = 0.5 * (
            parse_safe_float(p_arm["mip_node_count"]["mean"])
            + parse_safe_float(m_arm["mip_node_count"]["mean"])
        )
        p_lpi = p_arm["highs_diagnostics_summary"]["log_lp_iterations"]["mean"]
        m_lpi = m_arm["highs_diagnostics_summary"]["log_lp_iterations"]["mean"]
        pooled_lpi = (
            json_safe_float(0.5 * (float(p_lpi) + float(m_lpi)))
            if (p_lpi is not None and m_lpi is not None)
            else None
        )
        pooled_arms[aname] = {
            "weighting": "equal_weight_F_primary_and_F_mixed",
            "T_stat_2pct_capped_mean": json_safe_float(pooled_t_stat_cap),
            "delivered_stat_rate": json_safe_float(pooled_deliv_stat),
            "T_K_2pct_capped_mean": json_safe_float(pooled_tk2_cap),
            "T_global_2pct_capped_mean": json_safe_float(pooled_tg2_cap),
            "delivered_global_2pct_rate": json_safe_float(pooled_deliv_g2),
            "observed_wall_mean_sec": json_safe_float(pooled_wall),
            "mip_node_mean": json_safe_float(pooled_nodes),
            "log_lp_iterations_mean": pooled_lpi,
        }

    pooled_geom_means = {
        g: parse_safe_float(pooled_arms[GEOM_TO_ARM[g]]["T_stat_2pct_capped_mean"])
        for g in GEOMETRY_NAMES
    }
    r_star_selection = select_frozen_geometry_r_star(
        pooled_geom_means, tiebreak_rel_threshold=TIEBREAK_REL_IMPROV_THRESHOLD
    )
    cold_pooled_mean = parse_safe_float(pooled_arms["Online-Cold"]["T_stat_2pct_capped_mean"])
    r_star_selection["pooled_Online_Cold_T_stat_2pct_capped_mean"] = json_safe_float(cold_pooled_mean)
    r_star_selection["rel_improvement_over_Online_Cold_pct"] = {
        g: json_safe_float(100.0 * (cold_pooled_mean - pooled_geom_means[g]) / max(cold_pooled_mean, 1e-12))
        for g in GEOMETRY_NAMES
    }

    summary = {
        "governance_audit": {
            "run_id": args.run_id,
            "suite": "round5_y_yp_ya_screen_smoke" if args.smoke else "round5_y_yp_ya_screen",
            "smoke": bool(args.smoke),
            "manifest_hash": manifest_hash,
            "source_commit": source_commit,
            "r_cut": r_cut,
            "r_target": r_target,
            "stat_gap_threshold": json_safe_float(required_eps_r_for_stat_quality(r_target, r_cut)),
            "delta_cut": eff_delta,
            "beta_cal": float(args.beta_cal),
            "arm_time_limit": arm_tl,
            "mip_rel_gap": mip_gap,
            "empty_binary_fallback": "monotone_nearest_union",
            "n_families_verified": len(s1_by_fam),
            "n_eval_units_verified": len(s2_recs),
            "all_governance_ok": True,
            **_screen_code_hashes(),
            "aggregated_utc": datetime.now(timezone.utc).isoformat(),
        },
        "compute_ledger": compute_ledger,
        "r_star_selection": r_star_selection,
        "pooled_equal_weight_arms": pooled_arms,
        "families": family_summaries,
    }

    out_path = (
        Path(args.summary_out).resolve()
        if args.summary_out
        else (work_dir / "round5_tracka_y_yp_ya_screen_summary.json")
    )
    n_bytes = write_json_atomic(out_path, summary, compact=True)
    if n_bytes >= 1024 * 1024:
        raise RuntimeError(f"Screen summary exceeded 1 MB limit ({n_bytes} bytes): {out_path}")

    # Strict RFC-8259 verification (reject NaN / bare Infinity)
    def _reject_nonstandard(token: str) -> Any:
        raise ValueError(f"Non-standard JSON constant {token!r} found in {out_path}")

    json.loads(out_path.read_text(encoding="utf-8"), parse_constant=_reject_nonstandard)

    print(
        json.dumps(
            {
                "stage": "r5-y-yp-ya-aggregate",
                "status": "complete",
                "summary_out": str(out_path),
                "summary_bytes": n_bytes,
                "summary_sha256": _file_sha256(out_path),
                "R_star": r_star_selection["R_star"],
                "pooled_T_stat_2pct_capped": r_star_selection["pooled_30s_capped_mean_T_stat_2pct"],
                "total_core_hours": compute_ledger["total_core_hours"],
                "within_core_hour_cap": compute_ledger["within_core_hour_cap"],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--run-id", default="round5_y_yp_ya_screen_v1")
    p.add_argument("--source-commit", default="auto")
    p.add_argument("--arm-time-limit", type=float, default=30.0)
    p.add_argument("--mip-rel-gap", type=float, default=1e-4)
    p.add_argument("--r-cut", type=float, default=R_CUT_FROZEN)
    p.add_argument("--r-target", type=float, default=R_TARGET_FROZEN)
    p.add_argument("--delta-cut", type=float, default=None)
    p.add_argument("--beta-cal", type=float, default=0.05)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--allow-non-cluster-smoke", action="store_true")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="subcommand", required=True)

    pc = sub.add_parser("calibrate")
    _add_common(pc)
    pc.add_argument("--work-dir", default=DEFAULT_WORK_DIR)
    pc.add_argument("--source-ya-dir", default=DEFAULT_SOURCE_YA_DIR)
    pc.add_argument("--source-v1-dir", default=DEFAULT_SOURCE_V1_DIR)

    pes = sub.add_parser("eval-single")
    _add_common(pes)
    pes.add_argument("--work-dir", default=DEFAULT_WORK_DIR)
    pes.add_argument("--source-ya-dir", default=DEFAULT_SOURCE_YA_DIR)
    pes.add_argument("--unit-index", type=int, required=True)
    pes.add_argument("--out-path", required=True)

    pe = sub.add_parser("eval-shard")
    _add_common(pe)
    pe.add_argument("--work-dir", default=DEFAULT_WORK_DIR)
    pe.add_argument("--source-ya-dir", default=DEFAULT_SOURCE_YA_DIR)
    pe.add_argument("--start", type=int, default=0)
    pe.add_argument("--end", type=int, default=-1)
    pe.add_argument("--workers", type=int, default=1)

    pa = sub.add_parser("aggregate")
    _add_common(pa)
    pa.add_argument("--work-dir", default=DEFAULT_WORK_DIR)
    pa.add_argument("--summary-out", default=None)

    args = parser.parse_args()
    if args.subcommand == "calibrate":
        return cmd_calibrate(args)
    if args.subcommand == "eval-single":
        return cmd_eval_single(args)
    if args.subcommand == "eval-shard":
        return cmd_eval_shard(args)
    if args.subcommand == "aggregate":
        return cmd_aggregate(args)
    raise ValueError(args.subcommand)


if __name__ == "__main__":
    raise SystemExit(main())
