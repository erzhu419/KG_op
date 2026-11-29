#!/usr/bin/env python3
"""Path 2A Step 2A-0: Bounded Native Primal-Dual Separation & Offline-Witness Dev Gate.

Strict compliance with GPT-6 Pro Round-8 Review §§6.2, 6.5 (2026-11-29):
- Maximum 4 pre-declared native grids x 12 fresh disjoint dev targets = 48 instances.
- Hard compute budget cap: <= 6.0 core-hours total (worst-case 48 * 210s = 2.80 core-hours).
- Selection depends EXCLUSIVELY on native full-domain primal-dual separation and offline
  1% witness feasibility (ZERO YA vs NN comparisons, ZERO archive training, ZERO filtering
  by NN failure).
- Uses the 100% unmodified `generate_track_a_pilot_instance` generator, `solve_milp_with_discovery`,
  and `solve_fixed_y_lp_completion` (single-threaded HiGHS, OMP/MKL/OPENBLAS=1).
- If none of the 4 pre-declared grids passes the gate, HARD STOP -> pivot to Path 2B (NEVER
  hunt a 5th or 6th grid).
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
import hashlib
import json
import math
import socket
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import highspy
import numpy as np

from src.benchmarks.track_a_phase1a_adapter import (
    first_hit_from_events,
    pilot_to_cflp_instance,
    solve_fixed_y_lp_completion,
    solve_milp_with_discovery,
)
from src.benchmarks.track_a_pilot_generator import (
    TrackAPilotInstance,
    build_exp_sweep_18_manifest,
    build_pilot_48_manifest,
    build_extensive_form_milp,
    generate_track_a_pilot_instance,
    get_highspy_version,
    verify_pairwise_non_dominance,
)

# 4 pre-declared native grids (FIXED EX-ANTE BEFORE ANY SOLVER CALL; NO 5TH GRID ALLOWED)
PREDECLARED_GRIDS: Tuple[Dict[str, Any], ...] = (
    {
        "grid_index": 0,
        "grid_id": "G1_scale36_prim_xi0p01",
        "description": "Direct scale-up of F_primary (I=36, J=72, S=32, R=6 -> 3 pairs/region = 18 pairs) with tighter substitute perturbation xi=0.01.",
        "n_fac": 36,
        "n_cust": 72,
        "n_scen": 32,
        "n_regions": 6,
        "gamma": 1.35,
        "lambda_F": 2.5,
        "xi": 0.01,
        "expansion_cap_ratio": 0.20,
        "lambda_E": 1.0,
        "seed_base": 20400000,
    },
    {
        "grid_index": 1,
        "grid_id": "G2_scale36_sub_g2p2_lF2p5",
        "description": "Scale-up (36/72/32, R=6, xi=0.01) with substitutable capacity slack gamma=2.20 (~50% open -> y_a+y_b=1 regime) at F_primary lambda_F=2.5.",
        "n_fac": 36,
        "n_cust": 72,
        "n_scen": 32,
        "n_regions": 6,
        "gamma": 2.20,
        "lambda_F": 2.5,
        "xi": 0.01,
        "expansion_cap_ratio": 0.20,
        "lambda_E": 1.0,
        "seed_base": 20401000,
    },
    {
        "grid_index": 2,
        "grid_id": "G3_scale24_sub_g2p2_lF5p0",
        "description": "Current LP size (24/48/32, R=6, 12 pairs) with substitutable excess capacity gamma=2.20, higher fixed-charge integrality lambda_F=5.0, xi=0.01.",
        "n_fac": 24,
        "n_cust": 48,
        "n_scen": 32,
        "n_regions": 6,
        "gamma": 2.20,
        "lambda_F": 5.0,
        "xi": 0.01,
        "expansion_cap_ratio": 0.20,
        "lambda_E": 1.0,
        "seed_base": 20402000,
    },
    {
        "grid_index": 3,
        "grid_id": "G4_scale36_sub_g2p2_lF5p0",
        "description": "Joint scale (36/72/32, R=6, 18 pairs) + substitutable excess capacity gamma=2.20 + high fixed-charge integrality lambda_F=5.0 + xi=0.01.",
        "n_fac": 36,
        "n_cust": 72,
        "n_scen": 32,
        "n_regions": 6,
        "gamma": 2.20,
        "lambda_F": 5.0,
        "xi": 0.01,
        "expansion_cap_ratio": 0.20,
        "lambda_E": 1.0,
        "seed_base": 20403000,
    },
)

N_TARGETS_PER_GRID: int = 12
ONLINE_HORIZON_SEC: float = 30.0
OFFLINE_REF_TIME_LIMIT_SEC: float = 180.0
LP_RELAX_TIME_LIMIT_SEC: float = 15.0
HEUR_ROUNDING_CAP_SEC: float = 4.0
BUDGET_CAP_CORE_HOURS: float = 6.0


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
    os.replace(tmp, path)


def _collect_all_prior_seeds() -> Dict[str, set]:
    """Collect every Track A seed ever used in prior cohorts to guarantee 100% disjointness."""
    prior: Dict[str, set] = {}
    prior["pilot_48"] = {int(x["seed"]) for x in build_pilot_48_manifest()}
    prior["sweep_18"] = {int(x["seed"]) for x in build_exp_sweep_18_manifest()}

    p1b_path = REPO_ROOT / "experiments" / "phase1b_tracka_frozen_manifest.json"
    p1b = json.loads(p1b_path.read_text(encoding="utf-8"))
    p1b_seeds: set = set()
    for reg in p1b["regimes"].values():
        for arch in reg["archives"]:
            for _, s in arch["train_items"]:
                p1b_seeds.add(int(s))
            for _, s in arch["cal_items"]:
                p1b_seeds.add(int(s))
        for _, s in reg["id_targets"]:
            p1b_seeds.add(int(s))
    prior["phase1b_tracka"] = p1b_seeds

    # Also reserve broad prior Phase 1A / Round-4 / local smoke seed ranges explicitly
    prior["phase1a_and_round4_reserved"] = set(range(20280000, 20299999))
    prior["local_smoke_reserved"] = set(range(999000, 999100))
    return prior


def build_manifest(out_path: Path) -> Dict[str, Any]:
    prior = _collect_all_prior_seeds()
    items: List[Dict[str, Any]] = []
    seen_seeds: set = set()
    idx = 0
    for grid in PREDECLARED_GRIDS:
        for rep in range(N_TARGETS_PER_GRID):
            seed = int(grid["seed_base"] + rep)
            if seed in seen_seeds:
                raise AssertionError(f"Duplicate seed {seed}")
            seen_seeds.add(seed)
            for cname, cseeds in prior.items():
                if seed in cseeds:
                    raise AssertionError(f"Seed {seed} collides with prior cohort {cname}")
            inst_id = f"p2a_dg_{grid['grid_id']}_t{rep:02d}"
            # Verify instance generation + pairwise non-dominance deterministically upfront
            inst = generate_track_a_pilot_instance(
                instance_id=inst_id,
                gamma=float(grid["gamma"]),
                lambda_F=float(grid["lambda_F"]),
                xi=float(grid["xi"]),
                seed=seed,
                n_fac=int(grid["n_fac"]),
                n_cust=int(grid["n_cust"]),
                n_scen=int(grid["n_scen"]),
                n_regions=int(grid["n_regions"]),
                cell_id=grid["grid_id"],
                expansion_cap_ratio=float(grid["expansion_cap_ratio"]),
                lambda_E=float(grid["lambda_E"]),
            )
            audit = verify_pairwise_non_dominance(inst)
            if not (audit["non_duplicate_ok"] and audit["non_dominated_ok"]):
                raise AssertionError(f"Pairwise non-dominance failed on {inst_id}: {audit}")
            items.append(
                {
                    "item_index": idx,
                    "grid_index": int(grid["grid_index"]),
                    "grid_id": str(grid["grid_id"]),
                    "replicate_index": int(rep),
                    "instance_id": inst_id,
                    "seed": seed,
                    "n_fac": int(grid["n_fac"]),
                    "n_cust": int(grid["n_cust"]),
                    "n_scen": int(grid["n_scen"]),
                    "n_regions": int(grid["n_regions"]),
                    "gamma": float(grid["gamma"]),
                    "lambda_F": float(grid["lambda_F"]),
                    "xi": float(grid["xi"]),
                    "expansion_cap_ratio": float(grid["expansion_cap_ratio"]),
                    "lambda_E": float(grid["lambda_E"]),
                    "instance_hash": inst.instance_hash,
                    "scenario_hash": inst.scenario_hash,
                    "gamma_realized": float(inst.gamma_realized),
                }
            )
            idx += 1

    canonical = json.dumps(items, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest_sha256 = hashlib.sha256(canonical).hexdigest()

    payload = {
        "schema_version": "path2a_dev_gate_manifest_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_authority": "GPT-6 Pro Round-8 Review §§6.2, 6.5 (2026-11-29)",
        "selection_policy": {
            "max_grids": 4,
            "n_targets_per_grid": N_TARGETS_PER_GRID,
            "budget_cap_core_hours": BUDGET_CAP_CORE_HOURS,
            "online_horizon_sec": ONLINE_HORIZON_SEC,
            "offline_ref_time_limit_sec": OFFLINE_REF_TIME_LIMIT_SEC,
            "primal_accessibility_rule": ">= 9/12 dev targets reach offline-audited 2% (U_t <= 1.02 * L_ref) within 5.0s",
            "dual_proof_hardness_rule": "<= 8/12 dev targets prove full-domain deterministic global 2% (U_t <= 1.02 * L_t) within 30.0s",
            "offline_witness_feasibility_rule": "Verified 1% offline witness (U <= 1.01 * L) achieved on >= 11/12 (ideally 12/12) within offline limit so n_cal=60 split-conformal k=58 does not degenerate to q_(58)=+inf",
            "zero_ya_nn_selection_bias": True,
            "hard_stop_if_all_4_fail": "Pivot immediately to Path 2B; NEVER add a 5th or 6th grid.",
        },
        "seed_disjointness_verified": {
            "n_dev_gate_seeds": len(seen_seeds),
            "prior_cohorts_checked": sorted(prior.keys()),
            "overlap_count": 0,
            "all_pairwise_non_dominated_ok": True,
            "reserved_confirmation_seed_block": [20410000, 20499999],
        },
        "manifest_items_sha256": manifest_sha256,
        "grids": list(PREDECLARED_GRIDS),
        "items": items,
    }
    _atomic_write_json(out_path, payload)
    return payload


def solve_pure_lp_relaxation(
    pilot_inst: TrackAPilotInstance,
    time_limit: float = LP_RELAX_TIME_LIMIT_SEC,
) -> Dict[str, Any]:
    """Solve pure continuous LP relaxation (all y_i in [0, 1]) single-threaded via HiGHS."""
    t0 = time.perf_counter()
    h, _, dims = build_extensive_form_milp(
        pilot_inst, time_limit=float(time_limit), mip_rel_gap=1e-6, random_seed=0
    )
    n_fac = pilot_inst.n_fac
    h.changeColsIntegrality(
        n_fac,
        np.arange(n_fac, dtype=np.int32),
        np.full(n_fac, int(highspy.HighsVarType.kContinuous), dtype=np.int32),
    )
    t_build = time.perf_counter() - t0
    t_s0 = time.perf_counter()
    st = h.run()
    solve_sec = time.perf_counter() - t_s0
    wall_sec = time.perf_counter() - t0
    mstat = h.getModelStatus()
    ok = bool(st == highspy.HighsStatus.kOk and mstat == highspy.HighsModelStatus.kOptimal)
    if not ok:
        return {
            "ok": False,
            "status": str(mstat),
            "z_lp": math.nan,
            "y_lp": None,
            "n_fractional_y": None,
            "lp_build_sec": t_build,
            "lp_solve_sec": solve_sec,
            "lp_wall_sec": wall_sec,
            "dims": dims,
        }
    info = h.getInfo()
    sol = h.getSolution()
    y_lp = np.clip(np.asarray(sol.col_value[:n_fac], dtype=np.float64), 0.0, 1.0)
    n_frac = int(np.sum((y_lp > 0.01) & (y_lp < 0.99)))
    return {
        "ok": True,
        "status": "optimal",
        "z_lp": float(info.objective_function_value),
        "y_lp": y_lp,
        "n_fractional_y": n_frac,
        "lp_build_sec": t_build,
        "lp_solve_sec": solve_sec,
        "lp_wall_sec": wall_sec,
        "dims": dims,
    }


def _generate_lp_rounded_candidates(y_lp: np.ndarray, seed: int) -> List[np.ndarray]:
    """Purely instance-native LP-relaxation rounding candidates (ZERO archive, ZERO YA, ZERO NN)."""
    n_fac = int(y_lp.size)
    raw_cands: List[np.ndarray] = []

    # 1) Pair-aware winner rounding from y_lp (purely local LP structure)
    y_pair = np.zeros(n_fac, dtype=np.float64)
    for p in range(n_fac // 2):
        ia, ib = 2 * p, 2 * p + 1
        s = float(y_lp[ia] + y_lp[ib])
        k = int(np.clip(round(s), 0, 2))
        if k == 2:
            y_pair[ia] = 1.0
            y_pair[ib] = 1.0
        elif k == 1:
            if y_lp[ia] >= y_lp[ib]:
                y_pair[ia] = 1.0
            else:
                y_pair[ib] = 1.0
    raw_cands.append(y_pair)

    # 2) Deterministic threshold roundings
    for tau in (0.50, 0.35, 0.65, 0.25, 0.75):
        raw_cands.append((y_lp >= tau).astype(np.float64))

    # 3) Two seeded randomized roundings around y_lp
    rng = np.random.default_rng(int(seed) + 31337)
    for _ in range(2):
        raw_cands.append((rng.uniform(0.0, 1.0, size=n_fac) < y_lp).astype(np.float64))

    # Deduplicate preserving order
    unique: List[np.ndarray] = []
    seen: set = set()
    for y in raw_cands:
        key = tuple(int(v) for v in y)
        if key not in seen:
            seen.add(key)
            unique.append(y)
    return unique


def _compute_pairs_open_0_1_2(y_bin: Optional[np.ndarray]) -> Optional[List[int]]:
    if y_bin is None:
        return None
    n_fac = int(y_bin.size)
    counts = [0, 0, 0]
    for p in range(n_fac // 2):
        s = int(round(float(y_bin[2 * p]) + float(y_bin[2 * p + 1])))
        s = max(0, min(2, s))
        counts[s] += 1
    return counts


def _compute_expected_unmet_fraction(
    pilot_inst: TrackAPilotInstance,
    primal_x: Optional[np.ndarray],
) -> Optional[float]:
    if primal_x is None:
        return None
    n_fac = pilot_inst.n_fac
    y_bin = np.round(primal_x[:n_fac])
    e_vec = np.clip(primal_x[n_fac : 2 * n_fac], 0.0, pilot_inst.max_expansion * y_bin)
    tot_cap = float(np.sum(pilot_inst.base_capacity * y_bin + e_vec))
    scen_d = np.sum(pilot_inst.demands, axis=1)
    # Lower bound on unmet fraction from aggregate capacity shortfall
    agg_short = np.maximum(0.0, scen_d - tot_cap)
    return float(pilot_inst.scenario_probs @ agg_short) / max(pilot_inst.expected_total_demand, 1e-12)


def evaluate_single_item(
    spec: Dict[str, Any],
    *,
    online_horizon_sec: float = ONLINE_HORIZON_SEC,
    offline_time_limit_sec: float = OFFLINE_REF_TIME_LIMIT_SEC,
) -> Dict[str, Any]:
    """Run native primal-dual separation & offline-witness feasibility audit on one instance."""
    t_item_start = time.perf_counter()
    pilot_inst = generate_track_a_pilot_instance(
        instance_id=spec["instance_id"],
        gamma=float(spec["gamma"]),
        lambda_F=float(spec["lambda_F"]),
        xi=float(spec["xi"]),
        seed=int(spec["seed"]),
        n_fac=int(spec["n_fac"]),
        n_cust=int(spec["n_cust"]),
        n_scen=int(spec["n_scen"]),
        n_regions=int(spec["n_regions"]),
        cell_id=spec["grid_id"],
        expansion_cap_ratio=float(spec["expansion_cap_ratio"]),
        lambda_E=float(spec["lambda_E"]),
    )
    cflp_inst = pilot_to_cflp_instance(pilot_inst)

    # 1) Pure LP relaxation + LP-rounding warm-started 30s full-domain solve (single 30s clock!)
    t_warm_arm0 = time.perf_counter()
    warm_deadline = t_warm_arm0 + float(online_horizon_sec)
    lp_res = solve_pure_lp_relaxation(pilot_inst, time_limit=min(LP_RELAX_TIME_LIMIT_SEC, online_horizon_sec * 0.5))

    heur_events: List[List[float]] = []
    best_heur_x: Optional[np.ndarray] = None
    best_heur_val = math.inf
    heur_n_completed = 0
    if lp_res["ok"] and lp_res["y_lp"] is not None:
        cands = _generate_lp_rounded_candidates(lp_res["y_lp"], seed=int(spec["seed"]))
        heur_cap_mono = min(warm_deadline - 1.0, time.perf_counter() + float(HEUR_ROUNDING_CAP_SEC))
        for y_cand in cands:
            now = time.perf_counter()
            if now >= heur_cap_mono:
                break
            rem_lp = max(0.05, heur_cap_mono - now)
            comp = solve_fixed_y_lp_completion(
                cflp_inst,
                y_cand,
                time_limit=rem_lp,
                deadline_monotonic=heur_cap_mono,
            )
            t_rel = time.perf_counter() - t_warm_arm0
            if comp.get("status_ok") and comp.get("x_full") is not None:
                heur_n_completed += 1
                obj_val = float(comp["objective"])
                if math.isfinite(obj_val) and obj_val < best_heur_val:
                    best_heur_val = obj_val
                    best_heur_x = np.asarray(comp["x_full"], dtype=np.float64).copy()
                    heur_events.append([round(t_rel, 6), obj_val])

    heur_prep_sec = time.perf_counter() - t_warm_arm0
    rem_warm_sec = max(0.0, warm_deadline - time.perf_counter())
    rec_warm, tel_warm = solve_milp_with_discovery(
        cflp_inst,
        time_limit=rem_warm_sec,
        mip_rel_gap=1e-4,
        random_seed=int(spec["seed"]) % 1000003,
        warmstart_x=best_heur_x,
        is_restricted_domain=False,
        r_cut=0.01,
        r_target=0.02,
        deadline_monotonic=warm_deadline,
    )
    # Shift MILP incumbent timestamps onto the unified warm-arm clock
    warm_combined_events: List[List[float]] = list(heur_events)
    for t_ev, u_ev in tel_warm.get("incumbent_events", []):
        warm_combined_events.append([round(heur_prep_sec + float(t_ev), 6), float(u_ev)])
    warm_combined_events.sort(key=lambda pair: pair[0])

    t_global_2pct_warm: Optional[float] = None
    if tel_warm.get("delivered_global_2pct_within_deadline") and tel_warm.get("t_cert_global_2pct") is not None:
        t_cand = heur_prep_sec + float(tel_warm["t_cert_global_2pct"])
        if t_cand <= float(online_horizon_sec) + 1e-6:
            t_global_2pct_warm = t_cand

    # 2) Full-domain cold offline reference & witness solve (up to 180s)
    rec_ref, tel_ref = solve_milp_with_discovery(
        cflp_inst,
        time_limit=float(offline_time_limit_sec),
        mip_rel_gap=1e-4,
        random_seed=int(spec["seed"]) % 1000003,
        warmstart_x=None,
        is_restricted_domain=False,
        r_cut=0.01,
        r_target=0.02,
    )

    u_ref = float(rec_ref.primal_value)
    l_ref = float(rec_ref.dual_bound)
    valid_l_ref = bool(math.isfinite(l_ref) and l_ref > 0.0 and math.isfinite(u_ref))
    rel_gap_ref = float((u_ref - l_ref) / l_ref) if valid_l_ref else math.inf

    # Ex-post offline 2% primal discovery times using L_ref
    thresh_2pct = 1.02 * l_ref if valid_l_ref else -math.inf
    t_k_2pct_cold = first_hit_from_events(tel_ref.get("incumbent_events", []), thresh_2pct) if valid_l_ref else math.inf
    t_k_2pct_warm = first_hit_from_events(warm_combined_events, thresh_2pct) if valid_l_ref else math.inf

    t_cert_2pct_cold = tel_ref.get("T_cert_2pct")
    t_cert_1pct_cold = tel_ref.get("T_cert_1pct")
    t_cert_2pct_cold_f = float(t_cert_2pct_cold) if (t_cert_2pct_cold is not None and math.isfinite(float(t_cert_2pct_cold))) else math.inf
    t_cert_1pct_cold_f = float(t_cert_1pct_cold) if (t_cert_1pct_cold is not None and math.isfinite(float(t_cert_1pct_cold))) else math.inf

    # Verified 1% witness feasibility (U <= 1.01 * L_t)
    w1_by_60 = bool(t_cert_1pct_cold_f <= 60.0)
    w1_by_120 = bool(t_cert_1pct_cold_f <= 120.0)
    w1_by_180 = bool(t_cert_1pct_cold_f <= float(offline_time_limit_sec) + 1e-6 or (valid_l_ref and rel_gap_ref <= 0.01 + 1e-9))

    # Pure LP relaxation gap vs U_ref
    z_lp = float(lp_res["z_lp"]) if lp_res.get("ok") else math.nan
    pure_lp_gap = float((u_ref - z_lp) / u_ref) if (math.isfinite(z_lp) and math.isfinite(u_ref) and u_ref > 0.0) else math.nan

    y_ref_bin = np.round(rec_ref.primal_solution[: pilot_inst.n_fac]) if rec_ref.primal_solution is not None else None
    pairs_012 = _compute_pairs_open_0_1_2(y_ref_bin)
    open_frac = float(np.mean(y_ref_bin)) if y_ref_bin is not None else math.nan
    agg_unmet = _compute_expected_unmet_fraction(pilot_inst, rec_ref.primal_solution)

    item_wall_sec = time.perf_counter() - t_item_start
    return {
        "item_index": int(spec["item_index"]),
        "grid_index": int(spec["grid_index"]),
        "grid_id": str(spec["grid_id"]),
        "replicate_index": int(spec["replicate_index"]),
        "instance_id": str(spec["instance_id"]),
        "seed": int(spec["seed"]),
        "n_fac": int(spec["n_fac"]),
        "n_cust": int(spec["n_cust"]),
        "n_scen": int(spec["n_scen"]),
        "gamma": float(spec["gamma"]),
        "lambda_F": float(spec["lambda_F"]),
        "xi": float(spec["xi"]),
        "instance_hash": pilot_inst.instance_hash,
        "scenario_hash": pilot_inst.scenario_hash,
        "node": socket.gethostname(),
        "highspy_version": get_highspy_version(),
        "item_wall_sec": round(item_wall_sec, 6),
        "lp_relax": {
            "ok": bool(lp_res["ok"]),
            "z_lp": z_lp if math.isfinite(z_lp) else None,
            "pure_lp_gap_to_Uref": round(pure_lp_gap, 6) if math.isfinite(pure_lp_gap) else None,
            "n_fractional_y": lp_res.get("n_fractional_y"),
            "lp_wall_sec": round(float(lp_res["lp_wall_sec"]), 6),
            "dims": lp_res.get("dims"),
        },
        "warm_full_30s": {
            "heur_n_completed": int(heur_n_completed),
            "heur_prep_sec": round(heur_prep_sec, 6),
            "best_heur_val": best_heur_val if math.isfinite(best_heur_val) else None,
            "warmstart_accepted": bool(tel_warm.get("warmstart_accepted")),
            "T_K_2pct_warm": round(t_k_2pct_warm, 6) if math.isfinite(t_k_2pct_warm) else None,
            "hit_2pct_by_5s_warm": bool(math.isfinite(t_k_2pct_warm) and t_k_2pct_warm <= 5.0),
            "delivered_global_2pct_30s_warm": bool(t_global_2pct_warm is not None),
            "T_global_2pct_warm": round(t_global_2pct_warm, 6) if t_global_2pct_warm is not None else None,
            "mip_nodes_warm": int(tel_warm.get("mip_node_count", 0)),
            "final_gap_warm": round(float(rec_warm.mip_gap), 6) if math.isfinite(float(rec_warm.mip_gap)) else None,
            "observed_wall_sec_warm": round(float(tel_warm.get("observed_wall_sec", 0.0)), 6),
        },
        "cold_ref_180s": {
            "status": str(rec_ref.status),
            "U_ref": round(u_ref, 6) if math.isfinite(u_ref) else None,
            "L_ref": round(l_ref, 6) if math.isfinite(l_ref) else None,
            "rel_gap_U_over_L": round(rel_gap_ref, 6) if math.isfinite(rel_gap_ref) else None,
            "mip_gap": round(float(rec_ref.mip_gap), 6) if math.isfinite(float(rec_ref.mip_gap)) else None,
            "root_dual_bound": tel_ref.get("root_dual_bound"),
            "root_bound_gap_to_Uref": round(float(tel_ref["root_bound_gap_to_final_incumbent"]), 6)
            if tel_ref.get("root_bound_gap_to_final_incumbent") is not None
            else None,
            "mip_nodes_180s": int(tel_ref.get("mip_node_count", 0)),
            "T_first_incumbent_cold": round(float(tel_ref["T_first_incumbent"]), 6)
            if tel_ref.get("T_first_incumbent") is not None and math.isfinite(float(tel_ref["T_first_incumbent"]))
            else None,
            "T_K_2pct_cold": round(t_k_2pct_cold, 6) if math.isfinite(t_k_2pct_cold) else None,
            "hit_2pct_by_5s_cold": bool(math.isfinite(t_k_2pct_cold) and t_k_2pct_cold <= 5.0),
            "T_global_2pct_cold": round(t_cert_2pct_cold_f, 6) if math.isfinite(t_cert_2pct_cold_f) else None,
            "delivered_global_2pct_30s_cold": bool(t_cert_2pct_cold_f <= float(online_horizon_sec) + 1e-6),
            "T_witness_1pct_cold": round(t_cert_1pct_cold_f, 6) if math.isfinite(t_cert_1pct_cold_f) else None,
            "witness_1pct_by_60s": w1_by_60,
            "witness_1pct_by_120s": w1_by_120,
            "witness_1pct_by_180s": w1_by_180,
            "observed_wall_sec_180s": round(float(tel_ref.get("observed_wall_sec", 0.0)), 6),
            "open_facility_fraction": round(open_frac, 4) if math.isfinite(open_frac) else None,
            "pairs_open_0_1_2": pairs_012,
            "agg_capacity_shortfall_frac": round(agg_unmet, 6) if agg_unmet is not None else None,
        },
    }


def _worker_run_one(args_tuple: Tuple[Dict[str, Any], str, float, float]) -> Dict[str, Any]:
    spec, out_dir_str, online_h, offline_tl = args_tuple
    out_path = Path(out_dir_str) / f"item_{int(spec['item_index']):03d}_{spec['instance_id']}.json"
    if out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))
    res = evaluate_single_item(
        spec,
        online_horizon_sec=online_h,
        offline_time_limit_sec=offline_tl,
    )
    _atomic_write_json(out_path, res)
    return res


def run_shard(
    manifest_path: Path,
    work_dir: Path,
    start_idx: int,
    end_idx: int,
    workers: int,
    shard_id: str,
    online_horizon_sec: float = ONLINE_HORIZON_SEC,
    offline_time_limit_sec: float = OFFLINE_REF_TIME_LIMIT_SEC,
) -> Dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    all_items = manifest["items"]
    shard_items = [x for x in all_items if start_idx <= int(x["item_index"]) < end_idx]
    items_dir = work_dir / "items"
    receipts_dir = work_dir / "receipts"
    items_dir.mkdir(parents=True, exist_ok=True)
    receipts_dir.mkdir(parents=True, exist_ok=True)

    eff_workers = max(1, min(int(workers), len(shard_items)))
    t0 = time.perf_counter()
    results: List[Dict[str, Any]] = []
    if eff_workers == 1:
        for spec in shard_items:
            results.append(_worker_run_one((spec, str(items_dir), online_horizon_sec, offline_time_limit_sec)))
    else:
        with ProcessPoolExecutor(max_workers=eff_workers) as ex:
            futs = [
                ex.submit(_worker_run_one, (spec, str(items_dir), online_horizon_sec, offline_time_limit_sec))
                for spec in shard_items
            ]
            for fut in as_completed(futs):
                results.append(fut.result())

    wall_sec = time.perf_counter() - t0
    sum_item_wall_sec = float(sum(float(r["item_wall_sec"]) for r in results))
    core_hours_eff = float(eff_workers) * wall_sec / 3600.0
    core_hours_item_sum = sum_item_wall_sec / 3600.0
    receipt = {
        "shard_id": shard_id,
        "node": socket.gethostname(),
        "start_idx": int(start_idx),
        "end_idx": int(end_idx),
        "n_items": len(results),
        "eff_workers": eff_workers,
        "wall_sec": round(wall_sec, 6),
        "sum_item_wall_sec": round(sum_item_wall_sec, 6),
        "core_hours_eff_workers_wall": round(core_hours_eff, 8),
        "core_hours_item_wall_sum": round(core_hours_item_sum, 8),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_json(receipts_dir / f"receipt_{shard_id}.json", receipt)
    print(json.dumps(receipt, indent=2), flush=True)
    return receipt


def _safe_stats(vals: Sequence[Optional[float]]) -> Dict[str, Any]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return {"n_finite": 0, "mean": None, "median": None, "min": None, "max": None}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "n_finite": int(arr.size),
        "mean": round(float(np.mean(arr)), 4),
        "median": round(float(np.median(arr)), 4),
        "min": round(float(np.min(arr)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def aggregate_results(manifest_path: Path, work_dir: Path, out_json: Path) -> Dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items_dir = work_dir / "items"
    receipts_dir = work_dir / "receipts"

    loaded: Dict[int, Dict[str, Any]] = {}
    for p in sorted(items_dir.glob("item_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        loaded[int(d["item_index"])] = d

    missing = [int(x["item_index"]) for x in manifest["items"] if int(x["item_index"]) not in loaded]
    receipts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(receipts_dir.glob("receipt_*.json"))]
    total_ch_eff = round(sum(float(r["core_hours_eff_workers_wall"]) for r in receipts), 8)
    total_ch_sum = round(sum(float(r["core_hours_item_wall_sum"]) for r in receipts), 8)

    grid_summaries: List[Dict[str, Any]] = []
    passing_grids: List[str] = []
    for grid in manifest["grids"]:
        gid = str(grid["grid_id"])
        rows = [loaded[idx] for idx in sorted(loaded.keys()) if loaded[idx]["grid_id"] == gid]
        n = len(rows)

        hit_5s_cold = sum(1 for r in rows if r["cold_ref_180s"]["hit_2pct_by_5s_cold"])
        hit_5s_warm = sum(1 for r in rows if r["warm_full_30s"]["hit_2pct_by_5s_warm"])
        g30_cold = sum(1 for r in rows if r["cold_ref_180s"]["delivered_global_2pct_30s_cold"])
        g30_warm = sum(1 for r in rows if r["warm_full_30s"]["delivered_global_2pct_30s_warm"])
        w1_60 = sum(1 for r in rows if r["cold_ref_180s"]["witness_1pct_by_60s"])
        w1_120 = sum(1 for r in rows if r["cold_ref_180s"]["witness_1pct_by_120s"])
        w1_180 = sum(1 for r in rows if r["cold_ref_180s"]["witness_1pct_by_180s"])

        # Gate evaluation (strictly per GPT-6 Pro §§6.2, 6.5 — NO YA/NN peeking)
        # Primal accessibility: >= 9/12 reach offline 2% in <= 5s (under warm native LP-rounding OR cold)
        primal_ok_warm = bool(n == N_TARGETS_PER_GRID and hit_5s_warm >= 9)
        primal_ok_cold = bool(n == N_TARGETS_PER_GRID and hit_5s_cold >= 9)
        # Dual proof hardness: <= 8/12 prove deterministic global 2% in 30s (checked on BOTH cold AND warm!)
        dual_hard_cold = bool(n == N_TARGETS_PER_GRID and g30_cold <= 8)
        dual_hard_warm = bool(n == N_TARGETS_PER_GRID and g30_warm <= 8)
        # Offline valid 1% witness feasibility: >= 11/12 (<=1/12 failure rate so n_cal=60 k=58 viable)
        witness_ok_180 = bool(n == N_TARGETS_PER_GRID and w1_180 >= 11)
        witness_ok_120 = bool(n == N_TARGETS_PER_GRID and w1_120 >= 11)
        witness_ok_60 = bool(n == N_TARGETS_PER_GRID and w1_60 >= 11)

        # Strict overall pass: primal <=5s (warm or cold) AND dual STILL fails >33% even with warm-start AND witness viable at <=180s
        strict_gate_pass = bool((primal_ok_warm or primal_ok_cold) and dual_hard_warm and witness_ok_180)
        if strict_gate_pass:
            passing_grids.append(gid)

        pairs_0 = [r["cold_ref_180s"]["pairs_open_0_1_2"][0] for r in rows if r["cold_ref_180s"]["pairs_open_0_1_2"]]
        pairs_1 = [r["cold_ref_180s"]["pairs_open_0_1_2"][1] for r in rows if r["cold_ref_180s"]["pairs_open_0_1_2"]]
        pairs_2 = [r["cold_ref_180s"]["pairs_open_0_1_2"][2] for r in rows if r["cold_ref_180s"]["pairs_open_0_1_2"]]

        grid_summaries.append(
            {
                "grid_id": gid,
                "params": {
                    "n_fac": grid["n_fac"],
                    "n_cust": grid["n_cust"],
                    "n_scen": grid["n_scen"],
                    "n_regions": grid["n_regions"],
                    "gamma": grid["gamma"],
                    "lambda_F": grid["lambda_F"],
                    "xi": grid["xi"],
                },
                "n_completed": n,
                "primal_hit_2pct_by_5s_cold": f"{hit_5s_cold}/{n}",
                "primal_hit_2pct_by_5s_warm": f"{hit_5s_warm}/{n}",
                "global_2pct_proved_30s_cold": f"{g30_cold}/{n}",
                "global_2pct_proved_30s_warm": f"{g30_warm}/{n}",
                "offline_witness_1pct_by_60s": f"{w1_60}/{n}",
                "offline_witness_1pct_by_120s": f"{w1_120}/{n}",
                "offline_witness_1pct_by_180s": f"{w1_180}/{n}",
                "gate_checks": {
                    "primal_ok_cold_ge9": primal_ok_cold,
                    "primal_ok_warm_ge9": primal_ok_warm,
                    "dual_hard_cold_le8": dual_hard_cold,
                    "dual_hard_warm_le8": dual_hard_warm,
                    "witness_ok_60s_ge11": witness_ok_60,
                    "witness_ok_120s_ge11": witness_ok_120,
                    "witness_ok_180s_ge11": witness_ok_180,
                    "strict_gate_pass": strict_gate_pass,
                },
                "timing_and_structure": {
                    "lp_wall_sec": _safe_stats([r["lp_relax"]["lp_wall_sec"] for r in rows]),
                    "pure_lp_gap_to_Uref": _safe_stats([r["lp_relax"]["pure_lp_gap_to_Uref"] for r in rows]),
                    "n_fractional_y_lp": _safe_stats([r["lp_relax"]["n_fractional_y"] for r in rows]),
                    "root_bound_gap_to_Uref": _safe_stats([r["cold_ref_180s"]["root_bound_gap_to_Uref"] for r in rows]),
                    "T_K_2pct_cold": _safe_stats([r["cold_ref_180s"]["T_K_2pct_cold"] for r in rows]),
                    "T_K_2pct_warm": _safe_stats([r["warm_full_30s"]["T_K_2pct_warm"] for r in rows]),
                    "T_global_2pct_cold": _safe_stats([r["cold_ref_180s"]["T_global_2pct_cold"] for r in rows]),
                    "T_global_2pct_warm": _safe_stats([r["warm_full_30s"]["T_global_2pct_warm"] for r in rows]),
                    "T_witness_1pct_cold": _safe_stats([r["cold_ref_180s"]["T_witness_1pct_cold"] for r in rows]),
                    "rel_gap_at_180s": _safe_stats([r["cold_ref_180s"]["rel_gap_U_over_L"] for r in rows]),
                    "mip_nodes_180s": _safe_stats([r["cold_ref_180s"]["mip_nodes_180s"] for r in rows]),
                    "open_facility_fraction": _safe_stats([r["cold_ref_180s"]["open_facility_fraction"] for r in rows]),
                    "pairs_open_0_mean": round(float(np.mean(pairs_0)), 2) if pairs_0 else None,
                    "pairs_open_1_mean": round(float(np.mean(pairs_1)), 2) if pairs_1 else None,
                    "pairs_open_2_mean": round(float(np.mean(pairs_2)), 2) if pairs_2 else None,
                    "agg_capacity_shortfall_frac": _safe_stats(
                        [r["cold_ref_180s"]["agg_capacity_shortfall_frac"] for r in rows]
                    ),
                },
            }
        )

    summary = {
        "schema_version": "path2a_dev_gate_summary_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_items_sha256": manifest["manifest_items_sha256"],
        "n_expected_items": len(manifest["items"]),
        "n_loaded_items": len(loaded),
        "missing_item_indices": missing,
        "all_complete": len(missing) == 0,
        "budget_cap_core_hours": BUDGET_CAP_CORE_HOURS,
        "total_core_hours_eff_workers_wall": total_ch_eff,
        "total_core_hours_item_wall_sum": total_ch_sum,
        "within_6h_budget_cap": bool(total_ch_eff <= BUDGET_CAP_CORE_HOURS),
        "n_passing_grids": len(passing_grids),
        "passing_grid_ids": passing_grids,
        "gate_decision": (
            "DEV_GATE_PASS_SELECT_FROZEN_GRID_FOR_PATH2A_PREREG"
            if passing_grids
            else "DEV_GATE_FAIL_HARD_STOP_PIVOT_TO_PATH2B"
        ),
        "receipts": receipts,
        "grid_summaries": grid_summaries,
        "per_item_compact": [loaded[k] for k in sorted(loaded.keys())],
    }
    _atomic_write_json(out_json, summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Path 2A Step 2A-0 Bounded Native Dev Gate")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_m = sub.add_parser("build-manifest")
    p_m.add_argument("--out", type=Path, default=REPO_ROOT / "experiments" / "path2a_dev_gate_manifest.json")

    p_s = sub.add_parser("run-shard")
    p_s.add_argument("--manifest", type=Path, default=REPO_ROOT / "experiments" / "path2a_dev_gate_manifest.json")
    p_s.add_argument("--work-dir", type=Path, required=True)
    p_s.add_argument("--start-idx", type=int, required=True)
    p_s.add_argument("--end-idx", type=int, required=True)
    p_s.add_argument("--workers", type=int, default=16)
    p_s.add_argument("--shard-id", type=str, required=True)
    p_s.add_argument("--online-horizon", type=float, default=ONLINE_HORIZON_SEC)
    p_s.add_argument("--offline-limit", type=float, default=OFFLINE_REF_TIME_LIMIT_SEC)

    p_a = sub.add_parser("aggregate")
    p_a.add_argument("--manifest", type=Path, default=REPO_ROOT / "experiments" / "path2a_dev_gate_manifest.json")
    p_a.add_argument("--work-dir", type=Path, required=True)
    p_a.add_argument("--out", type=Path, default=REPO_ROOT / "experiments" / "path2a_dev_gate_summary.json")

    args = ap.parse_args()
    if args.cmd == "build-manifest":
        m = build_manifest(args.out)
        print(
            json.dumps(
                {
                    "ok": True,
                    "out": str(args.out),
                    "n_items": len(m["items"]),
                    "manifest_items_sha256": m["manifest_items_sha256"],
                    "seed_disjointness_verified": m["seed_disjointness_verified"],
                },
                indent=2,
            )
        )
    elif args.cmd == "run-shard":
        run_shard(
            manifest_path=args.manifest,
            work_dir=args.work_dir,
            start_idx=args.start_idx,
            end_idx=args.end_idx,
            workers=args.workers,
            shard_id=args.shard_id,
            online_horizon_sec=args.online_horizon,
            offline_time_limit_sec=args.offline_limit,
        )
    elif args.cmd == "aggregate":
        s = aggregate_results(args.manifest, args.work_dir, args.out)
        print(
            json.dumps(
                {
                    "ok": True,
                    "all_complete": s["all_complete"],
                    "total_core_hours_eff_workers_wall": s["total_core_hours_eff_workers_wall"],
                    "within_6h_budget_cap": s["within_6h_budget_cap"],
                    "gate_decision": s["gate_decision"],
                    "passing_grid_ids": s["passing_grid_ids"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
