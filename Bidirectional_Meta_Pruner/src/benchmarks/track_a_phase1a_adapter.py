"""Phase 1A Track A Adapter: 24/48/32 Pilot->CFLP Bridge, Metered LP Completion & Discovery Metrics.

Implements GPT-6 Pro Round-2 Review §2.4, §3.2, §4.2-4.5, §5.1-5.2 contracts:
- Zero-duplication bridge converting `TrackAPilotInstance` (I=24, J=48, S=32) to
  `TrackACFLPInstance` while preserving frozen network/scenario parameters and supporting
  strictly paired Demand-Stress OOD (`1.25x` demand on identical frozen networks).
- Disjoint Phase 1A Track A manifest builder (`218` Stage-1 instances across `F_primary`
  and `F_mixed`, explicitly verified 100% disjoint from Pilot-48 and Option-B Sweep-18 seeds).
- Metered Fixed-`y` Joint LP Completion (`solve_fixed_y_lp_completion`): given binary `y`,
  optimizes `e in [0, e_bar * y]` and all `S` recourse LPs jointly (`threads=1`), explicitly
  billed under `CostBreakdown.subsolve_sec` (NEVER free verification).
- Single-threaded MILP solver with direct scalar first-hit discovery telemetry:
  `T_first_incumbent`, `T_gap_2pct`, `T_cert_2pct`, `T_gap_1pct`, `T_cert_1pct`, full
  untruncated `(t, U_t)` primal event trace for ex-post `T_K_2pct = H(1.02 * L_ref)` and
  `H_2pct_U_ref = H(1.02 * U_ref)` (NEVER leaking `L_ref` to the algorithm!), `incumbent_pool`,
  `root_bound_gap_to_final_incumbent`, and 4-level HiGHS `setSolution` telemetry.
- Training-fold-only OOF `(a_b, a_c)` scale freezing and Pool-only / Uniform-Hybrid /
  Quantile-Adaptive-Hybrid witness calibration under Upper-Bound Dominance (§4.2-4.3).
"""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import highspy
import numpy as np
from scipy import sparse

from src.benchmarks.track_a_2sp_cflp import (
    TrackACFLPInstance,
    _build_extensive_milp,
    _build_warmstart_full_vector,
    _check_cut_satisfaction,
    _extract_cut_spec,
    build_structured_context,
    check_first_stage_residuals,
    create_demand_stress_instance,
    find_epsilon_opt_witness,
    get_highspy_version,
)
from src.benchmarks.track_a_pilot_generator import (
    TrackAPilotInstance,
    build_exp_sweep_18_manifest,
    build_pilot_48_manifest,
    compute_manifest_hash,
    generate_track_a_pilot_instance,
)
from src.core.interfaces import (
    CostBreakdown,
    CutDomain,
    StructuredContext,
    TruthRecord,
)
from src.stalactite.calibration import (
    CalibrationResult,
    calibrate_eb_small_m,
    calibrate_pac_binomial,
    calibrate_split_conformal,
    compute_raw_binary_score,
    compute_raw_continuous_score,
)
from src.stalagmite.l1_parametric_law import L1ParametricLaw

# Phase 1A Track A frozen seed bases (100% disjoint from Pilot-48 [20261100..20268105]
# and Option-B Sweep-18 [20270100..20270105]).
PHASE1A_PRIMARY_TRAIN_BASE_SEED: int = 20280000  # 60 instances: 20280000..20280059
PHASE1A_PRIMARY_CAL_BASE_SEED: int = 20281000    # 60 instances: 20281000..20281059
PHASE1A_PRIMARY_ID_BASE_SEED: int = 20285000     # 16 instances: 20285000..20285015
PHASE1A_MIXED_TRAIN_BASE_SEED: int = 20290000    # 25 instances: 20290000..20290024
PHASE1A_MIXED_CAL_BASE_SEED: int = 20291000      # 25 instances: 20291000..20291024
PHASE1A_MIXED_ID_BASE_SEED: int = 20295000       # 16 instances: 20295000..20295015

PHASE1A_M_SRC_GRID: Tuple[int, ...] = (8, 20, 50, 120)
PHASE1A_MIXED_M_SRC: int = 50
PHASE1A_N_TARGETS_PER_SLICE: int = 16
PHASE1A_OOD_DEMAND_MULT: float = 1.25


def build_phase1a_tracka_manifest(
    *,
    n_primary_train: int = 60,
    n_primary_cal: int = 60,
    n_primary_targets: int = PHASE1A_N_TARGETS_PER_SLICE,
    n_mixed_train: int = 25,
    n_mixed_cal: int = 25,
    n_mixed_targets: int = PHASE1A_N_TARGETS_PER_SLICE,
    n_fac: int = 24,
    n_cust: int = 48,
    n_scen: int = 32,
    n_regions: int = 6,
) -> List[Dict[str, Any]]:
    """Build deterministic Stage-1 manifest for Phase 1A Track A (`218` instances by default).

    Verifies strict seed disjointness from both Pilot-48 and Option-B Sweep-18 cohorts.
    """
    prior_seeds = {int(r["seed"]) for r in build_pilot_48_manifest()} | {
        int(r["seed"]) for r in build_exp_sweep_18_manifest()
    }

    manifest: List[Dict[str, Any]] = []
    idx = 0

    def _append_group(
        *,
        role: str,
        family_id: str,
        prefix: str,
        count: int,
        base_seed: int,
        expansion_cap_ratio: float,
        lambda_E: float,
        demand_multiplier: float = 1.0,
        pair_prefix: Optional[str] = None,
    ) -> None:
        nonlocal idx
        for local_i in range(count):
            seed = int(base_seed + local_i)
            if seed in prior_seeds:
                raise ValueError(
                    f"Phase 1A seed {seed} ({role}) overlaps prior Pilot-48 / Sweep-18 cohorts!"
                )
            inst_id = f"{prefix}_{local_i:03d}"
            pair_source_id = f"{pair_prefix}_{local_i:03d}" if pair_prefix else None
            manifest.append(
                {
                    "stage1_index": idx,
                    "role": role,
                    "role_index": local_i,
                    "family_id": family_id,
                    "instance_id": inst_id,
                    "pair_source_id": pair_source_id,
                    "seed": seed,
                    "gamma": 1.35,
                    "lambda_F": 2.5,
                    "xi": 0.03,
                    "expansion_cap_ratio": float(expansion_cap_ratio),
                    "lambda_E": float(lambda_E),
                    "demand_multiplier": float(demand_multiplier),
                    "n_fac": int(n_fac),
                    "n_cust": int(n_cust),
                    "n_scen": int(n_scen),
                    "n_regions": int(n_regions),
                }
            )
            idx += 1

    # Primary family F_primary: g1p35_lF2p5_xi0p03 (e_bar=0.20*K_i, lambda_E=1.0)
    _append_group(
        role="primary_train",
        family_id="F_primary",
        prefix="p1a_prim_trn",
        count=n_primary_train,
        base_seed=PHASE1A_PRIMARY_TRAIN_BASE_SEED,
        expansion_cap_ratio=0.20,
        lambda_E=1.0,
    )
    _append_group(
        role="primary_cal",
        family_id="F_primary",
        prefix="p1a_prim_cal",
        count=n_primary_cal,
        base_seed=PHASE1A_PRIMARY_CAL_BASE_SEED,
        expansion_cap_ratio=0.20,
        lambda_E=1.0,
    )
    _append_group(
        role="primary_id",
        family_id="F_primary",
        prefix="p1a_prim_id",
        count=n_primary_targets,
        base_seed=PHASE1A_PRIMARY_ID_BASE_SEED,
        expansion_cap_ratio=0.20,
        lambda_E=1.0,
    )
    _append_group(
        role="primary_ood_1p25x",
        family_id="F_primary",
        prefix="p1a_prim_ood125",
        count=n_primary_targets,
        base_seed=PHASE1A_PRIMARY_ID_BASE_SEED,
        expansion_cap_ratio=0.20,
        lambda_E=1.0,
        demand_multiplier=PHASE1A_OOD_DEMAND_MULT,
        pair_prefix="p1a_prim_id",
    )

    # Co-Primary Mixed-Expansion Contrast family F_mixed (e_bar=0.40*K_i, lambda_E=2.5)
    _append_group(
        role="mixed_train",
        family_id="F_mixed",
        prefix="p1a_mix_trn",
        count=n_mixed_train,
        base_seed=PHASE1A_MIXED_TRAIN_BASE_SEED,
        expansion_cap_ratio=0.40,
        lambda_E=2.5,
    )
    _append_group(
        role="mixed_cal",
        family_id="F_mixed",
        prefix="p1a_mix_cal",
        count=n_mixed_cal,
        base_seed=PHASE1A_MIXED_CAL_BASE_SEED,
        expansion_cap_ratio=0.40,
        lambda_E=2.5,
    )
    _append_group(
        role="mixed_id",
        family_id="F_mixed",
        prefix="p1a_mix_id",
        count=n_mixed_targets,
        base_seed=PHASE1A_MIXED_ID_BASE_SEED,
        expansion_cap_ratio=0.40,
        lambda_E=2.5,
    )

    # Verify non-OOD seeds are pairwise distinct across all roles
    non_ood = [m["seed"] for m in manifest if m["role"] != "primary_ood_1p25x"]
    if len(set(non_ood)) != len(non_ood):
        raise AssertionError("Duplicate seed detected among non-OOD Phase 1A roles!")
    return manifest


def pilot_to_cflp_instance(
    pilot_inst: TrackAPilotInstance,
    *,
    demand_multiplier: float = 1.0,
    override_instance_id: Optional[str] = None,
) -> TrackACFLPInstance:
    """Convert `TrackAPilotInstance` to `TrackACFLPInstance`, optionally applying frozen-network demand stress."""
    base_cflp = TrackACFLPInstance(
        instance_id=override_instance_id or pilot_inst.instance_id,
        n_fac=int(pilot_inst.n_fac),
        n_cust=int(pilot_inst.n_cust),
        n_scen=int(pilot_inst.n_scen),
        fixed_cost=pilot_inst.fixed_cost.copy(),
        expansion_cost=pilot_inst.expansion_cost.copy(),
        base_capacity=pilot_inst.base_capacity.copy(),
        max_expansion=pilot_inst.max_expansion.copy(),
        ship_cost=pilot_inst.ship_cost.copy(),
        demands=pilot_inst.demands.copy(),
        scenario_probs=pilot_inst.scenario_probs.copy(),
        penalty_unmet=float(pilot_inst.penalty_unmet),
        facility_coords=pilot_inst.facility_coords.copy(),
        customer_coords=pilot_inst.customer_coords.copy(),
        metadata={
            "seed": int(pilot_inst.seed),
            "cell_id": str(pilot_inst.cell_id),
            "gamma_target": float(pilot_inst.gamma_target),
            "gamma_realized": float(pilot_inst.gamma_realized),
            "lambda_F": float(pilot_inst.lambda_F),
            "xi": float(pilot_inst.xi),
            "expansion_cap_ratio": float(pilot_inst.expansion_cap_ratio),
            "lambda_E": float(pilot_inst.lambda_E),
            "demand_multiplier": float(demand_multiplier),
            "pilot_instance_hash": str(pilot_inst.instance_hash),
            "pilot_scenario_hash": str(pilot_inst.scenario_hash),
        },
    )
    if abs(float(demand_multiplier) - 1.0) > 1e-12:
        stressed = create_demand_stress_instance(base_cflp, demand_multiplier=float(demand_multiplier))
        return TrackACFLPInstance(
            instance_id=override_instance_id or pilot_inst.instance_id,
            n_fac=stressed.n_fac,
            n_cust=stressed.n_cust,
            n_scen=stressed.n_scen,
            fixed_cost=stressed.fixed_cost,
            expansion_cost=stressed.expansion_cost,
            base_capacity=stressed.base_capacity,
            max_expansion=stressed.max_expansion,
            ship_cost=stressed.ship_cost,
            demands=stressed.demands,
            scenario_probs=stressed.scenario_probs,
            penalty_unmet=stressed.penalty_unmet,
            facility_coords=stressed.facility_coords,
            customer_coords=stressed.customer_coords,
            metadata=dict(base_cflp.metadata),
        )
    return base_cflp


def instantiate_phase1a_instance(spec: Dict[str, Any]) -> TrackACFLPInstance:
    """Instantiate a `TrackACFLPInstance` deterministically from a Phase 1A manifest entry."""
    pilot_inst = generate_track_a_pilot_instance(
        instance_id=str(spec["instance_id"]),
        gamma=float(spec["gamma"]),
        lambda_F=float(spec["lambda_F"]),
        xi=float(spec["xi"]),
        seed=int(spec["seed"]),
        n_fac=int(spec["n_fac"]),
        n_cust=int(spec["n_cust"]),
        n_scen=int(spec["n_scen"]),
        n_regions=int(spec["n_regions"]),
        expansion_cap_ratio=float(spec["expansion_cap_ratio"]),
        lambda_E=float(spec["lambda_E"]),
    )
    return pilot_to_cflp_instance(
        pilot_inst,
        demand_multiplier=float(spec.get("demand_multiplier", 1.0)),
        override_instance_id=str(spec["instance_id"]),
    )


def compute_facility_expansion_summary(
    y_bin: np.ndarray,
    u_cont: np.ndarray,
    max_expansion: np.ndarray,
) -> Dict[str, Any]:
    """Compute aggregate `R_E` and per-facility expansion ratio `r_i = e_i / e_bar_i` on `{i: y_i=1}`."""
    n_fac = int(y_bin.size)
    open_mask = np.asarray(y_bin, dtype=np.float64) > 0.5
    open_count = int(np.sum(open_mask))
    open_frac = float(open_count) / float(max(1, n_fac))
    u_pos = np.maximum(0.0, np.asarray(u_cont, dtype=np.float64))
    e_bar = np.asarray(max_expansion, dtype=np.float64)
    open_exp_cap = float(np.sum(e_bar[open_mask]))
    r_agg = float(np.sum(u_pos[open_mask])) / open_exp_cap if open_exp_cap > 1e-12 else 0.0
    if open_count == 0:
        return {
            "open_facility_count": 0,
            "open_facility_fraction": 0.0,
            "R_E": 0.0,
            "f_low": 0.0,
            "f_int": 0.0,
            "f_high": 0.0,
            "f_zero_1e6": 0.0,
            "f_strict_interior_1e6": 0.0,
            "f_full_1e6": 0.0,
        }
    r_open = np.clip(u_pos[open_mask] / np.maximum(e_bar[open_mask], 1e-15), 0.0, 1.0)
    return {
        "open_facility_count": open_count,
        "open_facility_fraction": open_frac,
        "R_E": r_agg,
        "f_low": float(np.mean(r_open <= 0.05)),
        "f_int": float(np.mean((r_open > 0.05) & (r_open < 0.95))),
        "f_high": float(np.mean(r_open >= 0.95)),
        "f_zero_1e6": float(np.mean(r_open <= 1e-6)),
        "f_strict_interior_1e6": float(np.mean((r_open > 1e-6) & (r_open < 1.0 - 1e-6))),
        "f_full_1e6": float(np.mean(r_open >= 1.0 - 1e-6)),
    }


def solve_fixed_y_lp_completion(
    instance: TrackACFLPInstance,
    y_fixed: np.ndarray,
    *,
    e_lb: Optional[np.ndarray] = None,
    e_ub: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """GPT-6 Pro §5.2 Metered Completion LP: given binary `y`, jointly optimize `e` & recourse LPs.

    Explicitly billed as `CostBreakdown.subsolve_sec` (NEVER free verification).
    Optional `e_lb`/`e_ub` allow restricted-domain completion inside a CutDomain box.
    """
    t0 = time.perf_counter()
    n_fac = instance.n_fac
    n_cust = instance.n_cust
    n_scen = instance.n_scen
    n_scen_block = n_fac * n_cust + n_cust
    n_cols = n_fac + n_scen * n_scen_block
    inf = highspy.kHighsInf

    y_raw = np.asarray(y_fixed, dtype=np.float64).ravel()
    if y_raw.size != n_fac or not np.all(np.isfinite(y_raw)):
        wall = time.perf_counter() - t0
        return {
            "status_ok": False,
            "solution": None,
            "objective": float(np.inf),
            "fixed_opening_cost": float(np.inf),
            "expansion_plus_recourse_cost": float(np.inf),
            "max_lp_infeas": float(np.inf),
            "feasibility_residual": float(np.inf),
            "integrality_residual": float(np.inf),
            "wall_sec": wall,
            "solver_run_sec": 0.0,
            "cost_ledger": CostBreakdown(
                oracle_calls=1,
                verification_samples=0,
                wall_sec=wall,
                subsolve_sec=wall,
                failed_retries=1,
            ),
        }

    y_bin = np.round(np.clip(y_raw, 0.0, 1.0))
    fixed_open_cost = float(np.dot(instance.fixed_cost, y_bin))

    eff_e_lb = np.zeros(n_fac, dtype=np.float64)
    eff_e_ub = np.maximum(0.0, instance.max_expansion * y_bin)
    if e_lb is not None:
        eff_e_lb = np.maximum(eff_e_lb, np.asarray(e_lb, dtype=np.float64).ravel())
        # Closed facilities must have e_i == 0
        eff_e_lb = np.where(y_bin > 0.5, eff_e_lb, 0.0)
    if e_ub is not None:
        eff_e_ub = np.minimum(eff_e_ub, np.maximum(0.0, np.asarray(e_ub, dtype=np.float64).ravel()))

    if np.any(eff_e_lb > eff_e_ub + 1e-12):
        wall = time.perf_counter() - t0
        return {
            "status_ok": False,
            "solution": None,
            "objective": float(np.inf),
            "fixed_opening_cost": fixed_open_cost,
            "expansion_plus_recourse_cost": float(np.inf),
            "max_lp_infeas": float(np.inf),
            "feasibility_residual": float(np.inf),
            "integrality_residual": 0.0,
            "wall_sec": wall,
            "solver_run_sec": 0.0,
            "cost_ledger": CostBreakdown(
                oracle_calls=1,
                verification_samples=0,
                wall_sec=wall,
                subsolve_sec=wall,
                failed_retries=1,
            ),
        }
    eff_e_lb = np.minimum(eff_e_lb, eff_e_ub)

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("log_to_console", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("primal_feasibility_tolerance", 1e-8)
    h.setOptionValue("dual_feasibility_tolerance", 1e-8)

    col_lb = np.zeros(n_cols, dtype=np.float64)
    col_ub = np.full(n_cols, inf, dtype=np.float64)
    col_lb[:n_fac] = eff_e_lb
    col_ub[:n_fac] = eff_e_ub

    col_cost = np.zeros(n_cols, dtype=np.float64)
    col_cost[:n_fac] = instance.expansion_cost
    flat_ship = instance.ship_cost.ravel()
    for s in range(n_scen):
        prob = float(instance.scenario_probs[s])
        start = n_fac + s * n_scen_block
        col_cost[start : start + n_fac * n_cust] = prob * flat_ship
        col_cost[start + n_fac * n_cust : start + n_scen_block] = prob * instance.penalty_unmet

    h.addVars(n_cols, col_lb, col_ub)
    h.changeColsCost(n_cols, np.arange(n_cols, dtype=np.int32), col_cost)

    n_cap_rows = n_scen * n_fac
    cap_r_list: List[np.ndarray] = []
    cap_c_list: List[np.ndarray] = []
    cap_v_list: List[np.ndarray] = []
    fac_idx = np.arange(n_fac, dtype=np.int32)
    flow_local_r = np.repeat(fac_idx, n_cust)
    flow_local_c = np.arange(n_fac * n_cust, dtype=np.int32)

    for s in range(n_scen):
        r_base = s * n_fac
        s_col_base = n_fac + s * n_scen_block
        cap_r_list.extend([r_base + fac_idx, r_base + flow_local_r])
        cap_c_list.extend([fac_idx, s_col_base + flow_local_c])
        cap_v_list.extend(
            [-np.ones(n_fac, dtype=np.float64), np.ones(n_fac * n_cust, dtype=np.float64)]
        )
    lb_cap = np.full(n_cap_rows, -inf, dtype=np.float64)
    ub_cap = np.tile(np.maximum(0.0, instance.base_capacity * y_bin), n_scen)

    n_dem_rows = n_scen * n_cust
    row_offset_dem = n_cap_rows
    dem_r_list: List[np.ndarray] = []
    dem_c_list: List[np.ndarray] = []
    dem_v_list: List[np.ndarray] = []
    cust_idx = np.arange(n_cust, dtype=np.int32)
    dem_flow_r = np.repeat(cust_idx, n_fac)
    dem_flow_c = (np.tile(fac_idx, n_cust) * n_cust) + np.repeat(cust_idx, n_fac)

    for s in range(n_scen):
        r_base = row_offset_dem + s * n_cust
        s_col_base = n_fac + s * n_scen_block
        slack_base = s_col_base + n_fac * n_cust
        dem_r_list.extend([r_base + dem_flow_r, r_base + cust_idx])
        dem_c_list.extend([s_col_base + dem_flow_c, slack_base + cust_idx])
        dem_v_list.extend(
            [np.ones(n_fac * n_cust, dtype=np.float64), np.ones(n_cust, dtype=np.float64)]
        )
    lb_dem = instance.demands.ravel().copy()
    ub_dem = instance.demands.ravel().copy()

    total_rows = n_cap_rows + n_dem_rows
    csr = sparse.csr_matrix(
        (
            np.concatenate(cap_v_list + dem_v_list),
            (np.concatenate(cap_r_list + dem_r_list), np.concatenate(cap_c_list + dem_c_list)),
        ),
        shape=(total_rows, n_cols),
    )
    h.addRows(
        total_rows,
        np.concatenate([lb_cap, lb_dem]),
        np.concatenate([ub_cap, ub_dem]),
        int(csr.nnz),
        csr.indptr.astype(np.int32),
        csr.indices.astype(np.int32),
        csr.data,
    )

    t_solve0 = time.perf_counter()
    st = h.run()
    solver_run_sec = time.perf_counter() - t_solve0
    if st != highspy.HighsStatus.kOk or h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        wall = time.perf_counter() - t0
        return {
            "status_ok": False,
            "solution": None,
            "objective": float(np.inf),
            "fixed_opening_cost": fixed_open_cost,
            "expansion_plus_recourse_cost": float(np.inf),
            "max_lp_infeas": float(np.inf),
            "feasibility_residual": float(np.inf),
            "integrality_residual": 0.0,
            "wall_sec": wall,
            "solver_run_sec": solver_run_sec,
            "cost_ledger": CostBreakdown(
                oracle_calls=1,
                verification_samples=n_scen,
                wall_sec=wall,
                subsolve_sec=wall,
                failed_retries=1,
            ),
        }

    info = h.getInfo()
    sol = h.getSolution()
    e_comp = np.clip(
        np.asarray(sol.col_value[:n_fac], dtype=np.float64),
        eff_e_lb,
        eff_e_ub,
    )
    x_comp = np.concatenate([y_bin, e_comp], axis=0)
    f_res, i_res = check_first_stage_residuals(instance, x_comp)
    max_lp_infeas = float(max(0.0, info.max_primal_infeasibility))
    lp_var_obj = float(info.objective_function_value)
    wall = time.perf_counter() - t0
    return {
        "status_ok": True,
        "solution": x_comp,
        "objective": fixed_open_cost + lp_var_obj,
        "fixed_opening_cost": fixed_open_cost,
        "expansion_plus_recourse_cost": lp_var_obj,
        "max_lp_infeas": max_lp_infeas,
        "feasibility_residual": max(f_res, max_lp_infeas),
        "integrality_residual": i_res,
        "wall_sec": wall,
        "solver_run_sec": solver_run_sec,
        "cost_ledger": CostBreakdown(
            oracle_calls=1,
            verification_samples=n_scen,
            wall_sec=wall,
            subsolve_sec=wall,
        ),
    }


def first_hit_from_events(events: Sequence[Sequence[float]], threshold: float) -> float:
    """Return earliest timestamp `t` in `(t, obj)` events where `obj <= threshold`."""
    if not math.isfinite(threshold):
        return math.inf
    for pair in events:
        t_val = float(pair[0])
        u_val = float(pair[1])
        if math.isfinite(t_val) and math.isfinite(u_val) and u_val <= threshold + 1e-12:
            return t_val
    return math.inf


def _parse_root_bound_from_log(log_text: str) -> Optional[float]:
    best_root_db: Optional[float] = None
    in_table = False
    for raw_ln in log_text.splitlines():
        ln = raw_ln.strip()
        if ln.startswith("Src") and "BestBound" in ln and "BestSol" in ln:
            in_table = True
            continue
        if not in_table or not ln:
            continue
        parts = ln.split()
        offset = 1 if (len(parts) >= 8 and not parts[0].lstrip("-").isdigit()) else 0
        if len(parts) < offset + 6:
            continue
        try:
            proc_nodes = int(parts[offset])
            bound_val = float(parts[offset + 4])
        except ValueError:
            continue
        if proc_nodes == 0 and math.isfinite(bound_val) and abs(bound_val) < 1e19:
            best_root_db = bound_val if best_root_db is None else max(best_root_db, bound_val)
    return best_root_db


def solve_milp_with_discovery(
    instance: TrackACFLPInstance,
    *,
    time_limit: float = 60.0,
    mip_rel_gap: float = 1e-4,
    random_seed: int = 0,
    warmstart_x: Optional[np.ndarray] = None,
    cut_constraints: Optional[Union[CutDomain, Dict[str, Any]]] = None,
    is_restricted_domain: bool = False,
    baseline_cold_record: Optional[TruthRecord] = None,
    baseline_cold_nodes: Optional[int] = None,
) -> Tuple[TruthRecord, Dict[str, Any]]:
    """Single-threaded HiGHS solve with direct scalar discovery timestamps & warm-start audit.

    NEVER receives `L_ref`; ex-post `T_K_2pct` is evaluated externally from `incumbent_events`.
    """
    cut_spec = _extract_cut_spec(cut_constraints)
    log_fd, log_path = tempfile.mkstemp(prefix="highs_p1a_", suffix=".log")
    os.close(log_fd)

    try:
        t0 = time.perf_counter()
        h, _, _ = _build_extensive_milp(
            instance=instance,
            time_limit=time_limit,
            mip_rel_gap=mip_rel_gap,
            cut_spec=cut_spec,
            log_path=log_path,
        )
        h.setOptionValue("random_seed", int(random_seed) % 2147483647)
        build_sec = time.perf_counter() - t0

        warmstart_attempted = warmstart_x is not None
        api_call_ok: Optional[bool] = None
        api_return_status: Optional[str] = None
        candidate_feasible: Optional[bool] = None
        warmstart_accepted: Optional[bool] = None
        warmstart_improved: Optional[bool] = None
        cand_feas_res: Optional[float] = None
        cand_int_res: Optional[float] = None
        warmstart_prep_sec = 0.0

        if warmstart_x is not None:
            tw0 = time.perf_counter()
            ws_arr = np.asarray(warmstart_x, dtype=np.float64).ravel()
            cand_feas_res, cand_int_res = check_first_stage_residuals(
                instance, ws_arr[: 2 * instance.n_fac]
            )
            cut_ok = _check_cut_satisfaction(ws_arr[: 2 * instance.n_fac], cut_spec, tol=1e-6)
            candidate_feasible = bool(
                cand_feas_res <= 1e-6 and cand_int_res <= 1e-6 and cut_ok
            )
            full_ws = _build_warmstart_full_vector(instance, ws_arr, candidate_feasible)
            sol_in = highspy.HighsSolution()
            sol_in.col_value = full_ws.tolist()
            st_ws = h.setSolution(sol_in)
            api_return_status = str(st_ws)
            api_call_ok = bool(st_ws == highspy.HighsStatus.kOk)
            warmstart_prep_sec = time.perf_counter() - tw0

        incumbent_pool: List[np.ndarray] = []
        incumbent_events: List[Tuple[float, float]] = []
        best_seen_primal = math.inf
        best_root_dual = -math.inf
        t_first_incumbent = math.inf
        t_gap_2pct = math.inf
        t_cert_2pct = math.inf
        t_gap_1pct = math.inf
        t_cert_1pct = math.inf
        callback_error_count = 0
        t_run0 = time.perf_counter()

        def _update_gap_thresholds(t_now: float, p_val: float, d_val: float) -> None:
            nonlocal t_gap_2pct, t_cert_2pct, t_gap_1pct, t_cert_1pct
            if not (math.isfinite(p_val) and math.isfinite(d_val)):
                return
            if abs(p_val) > 1e18 or abs(d_val) > 1e18:
                return
            rel_gap = max(0.0, (p_val - d_val) / max(abs(p_val), 1e-12))
            if rel_gap <= 0.02 + 1e-12 and not math.isfinite(t_gap_2pct):
                t_gap_2pct = t_now
            if d_val >= 0.0 and p_val <= 1.02 * d_val + 1e-12 and not math.isfinite(t_cert_2pct):
                t_cert_2pct = t_now
            if rel_gap <= 0.01 + 1e-12 and not math.isfinite(t_gap_1pct):
                t_gap_1pct = t_now
            if d_val >= 0.0 and p_val <= 1.01 * d_val + 1e-12 and not math.isfinite(t_cert_1pct):
                t_cert_1pct = t_now

        def _on_improving_solution(event: Any) -> None:
            nonlocal callback_error_count, best_seen_primal, t_first_incumbent
            try:
                t_now = time.perf_counter() - t_run0
                data = getattr(event, "data_out", None)
                if data is None:
                    return
                raw_sol = getattr(data, "mip_solution", None)
                p_val = float(getattr(data, "mip_primal_bound", math.inf))
                d_val = float(getattr(data, "mip_dual_bound", -math.inf))
                if math.isfinite(p_val) and abs(p_val) < 1e18:
                    if not math.isfinite(t_first_incumbent):
                        t_first_incumbent = t_now
                    if p_val < best_seen_primal - 1e-9:
                        best_seen_primal = p_val
                        incumbent_events.append((t_now, p_val))
                    _update_gap_thresholds(t_now, p_val, d_val)
                if raw_sol is not None:
                    sol = np.asarray(raw_sol[: 2 * instance.n_fac], dtype=np.float64).copy()
                    if (
                        sol.size == 2 * instance.n_fac
                        and np.all(np.isfinite(sol))
                        and not any(np.array_equal(sol, old) for old in incumbent_pool)
                    ):
                        incumbent_pool.append(sol)
                        if len(incumbent_pool) > 32:
                            del incumbent_pool[:-32]
            except Exception:
                callback_error_count += 1

        def _on_mip_logging(event: Any) -> None:
            nonlocal callback_error_count, best_root_dual, best_seen_primal, t_first_incumbent
            try:
                t_now = time.perf_counter() - t_run0
                data = getattr(event, "data_out", None)
                if data is None:
                    return
                nodes = int(getattr(data, "mip_node_count", 0))
                p_val = float(getattr(data, "mip_primal_bound", math.inf))
                d_val = float(getattr(data, "mip_dual_bound", -math.inf))
                if nodes == 0 and math.isfinite(d_val) and abs(d_val) < 1e18:
                    best_root_dual = max(best_root_dual, d_val)
                if math.isfinite(p_val) and abs(p_val) < 1e18:
                    if not math.isfinite(t_first_incumbent):
                        t_first_incumbent = t_now
                    if p_val < best_seen_primal - 1e-9:
                        best_seen_primal = p_val
                        incumbent_events.append((t_now, p_val))
                _update_gap_thresholds(t_now, p_val, d_val)
            except Exception:
                callback_error_count += 1

        cb_imp_ok = False
        cb_log_ok = False
        try:
            h.cbMipImprovingSolution.subscribe(_on_improving_solution)
            cb_imp_ok = True
        except Exception:
            cb_imp_ok = False
        try:
            h.cbMipLogging.subscribe(_on_mip_logging)
            cb_log_ok = True
        except Exception:
            cb_log_ok = False

        t_run0 = time.perf_counter()
        run_st = h.run()
        solver_run_sec = time.perf_counter() - t_run0
        total_wall_sec = time.perf_counter() - t0
        model_status = h.getModelStatus()
        info = h.getInfo()
        sol_out = h.getSolution()

        h.setOptionValue("log_file", "")
        with open(log_path, "r", encoding="utf-8", errors="replace") as lf:
            log_text = lf.read()
    finally:
        if os.path.exists(log_path):
            try:
                os.remove(log_path)
            except OSError:
                pass

    ws_log_lines = [
        ln.strip()
        for ln in log_text.splitlines()
        if any(
            kw in ln.lower()
            for kw in (
                "assessing feasibility of mip solution",
                "mip start solution is feasible",
                "infeasibilities",
                "attempting to find feasible solution by solving lp",
            )
        )
    ]
    highs_assessed_exact_feasible = any(
        "assessing feasibility of mip solution" in ln.lower() and ln.lower().endswith(": feasible")
        for ln in ws_log_lines
    )
    highs_mip_start_feasible = any(
        "mip start solution is feasible" in ln.lower() for ln in ws_log_lines
    )
    if warmstart_attempted:
        warmstart_accepted = bool(
            api_call_ok and candidate_feasible and highs_assessed_exact_feasible and highs_mip_start_feasible
        )

    if model_status == highspy.HighsModelStatus.kOptimal:
        status_str = "optimal"
    elif model_status == highspy.HighsModelStatus.kTimeLimit:
        status_str = "time_limit"
    elif model_status == highspy.HighsModelStatus.kInfeasible:
        status_str = "infeasible"
    else:
        status_str = "unknown" if run_st == highspy.HighsStatus.kOk else "unknown"

    has_primal = bool(
        sol_out.value_valid
        and len(sol_out.col_value) >= 2 * instance.n_fac
        and status_str != "infeasible"
    )

    if has_primal:
        full_col = np.asarray(sol_out.col_value, dtype=np.float64)
        primal_x = full_col[: 2 * instance.n_fac].copy()
        primal_val = float(info.objective_function_value)
        dual_bd = float(info.mip_dual_bound)
        raw_gap = float(info.mip_gap)
        if not np.isfinite(raw_gap):
            denom = max(abs(primal_val), 1e-12)
            mip_gap = abs(primal_val - dual_bd) / denom if np.isfinite(dual_bd) else math.inf
        else:
            mip_gap = raw_gap
        f_res_1, i_res_1 = check_first_stage_residuals(instance, primal_x)
        h_infeas = (
            float(info.max_primal_infeasibility)
            if np.isfinite(info.max_primal_infeasibility)
            else math.inf
        )
        h_int = (
            float(info.max_integrality_violation)
            if np.isfinite(info.max_integrality_violation)
            else math.inf
        )
        feas_res = max(f_res_1, max(0.0, h_infeas))
        int_res = max(i_res_1, max(0.0, h_int))

        if not math.isfinite(t_first_incumbent):
            t_first_incumbent = solver_run_sec
        if primal_val < best_seen_primal - 1e-9:
            incumbent_events.append((solver_run_sec, primal_val))
        _update_gap_thresholds(solver_run_sec, primal_val, dual_bd)
    else:
        primal_x = None
        primal_val = math.inf
        dual_bd = math.inf if status_str == "infeasible" else float(getattr(info, "mip_dual_bound", -math.inf))
        mip_gap = math.inf
        feas_res = math.inf
        int_res = math.inf

    if primal_x is not None and not any(np.array_equal(primal_x, x) for x in incumbent_pool):
        incumbent_pool.append(primal_x.copy())

    log_root_db = _parse_root_bound_from_log(log_text)
    if log_root_db is not None:
        best_root_dual = max(best_root_dual, log_root_db) if math.isfinite(best_root_dual) else log_root_db
    root_bound_gap_to_final_incumbent = (
        max(0.0, (primal_val - best_root_dual) / max(abs(primal_val), 1e-12))
        if (math.isfinite(primal_val) and math.isfinite(best_root_dual))
        else math.inf
    )

    mip_nodes = int(max(0, getattr(info, "mip_node_count", 0)))
    if warmstart_attempted and baseline_cold_record is not None:
        improved_primal = bool(
            math.isfinite(primal_val) and primal_val < baseline_cold_record.primal_value - 1e-6
        )
        improved_nodes = bool(
            baseline_cold_nodes is not None and mip_nodes < baseline_cold_nodes
        )
        improved_time = bool(total_wall_sec < baseline_cold_record.verification_cost * 0.98)
        warmstart_improved = bool(
            warmstart_accepted and (improved_primal or improved_nodes or improved_time)
        )

    exp_summary = (
        compute_facility_expansion_summary(
            np.round(primal_x[: instance.n_fac]),
            primal_x[instance.n_fac :],
            instance.max_expansion,
        )
        if primal_x is not None
        else None
    )

    record = TruthRecord(
        instance_hash=instance.instance_hash,
        scenario_hash=instance.scenario_hash,
        solver_name="HiGHS",
        solver_version=get_highspy_version(),
        status=status_str,
        primal_value=primal_val,
        dual_bound=dual_bd,
        mip_gap=mip_gap,
        feasibility_residual=feas_res,
        integrality_residual=int_res,
        optimality_tolerance=float(mip_rel_gap),
        verification_cost=total_wall_sec,
        primal_solution=primal_x,
        warmstart_attempted=warmstart_attempted,
        warmstart_accepted=warmstart_accepted,
        warmstart_improved=warmstart_improved,
        is_restricted_domain=bool(is_restricted_domain),
    )

    telemetry: Dict[str, Any] = {
        "callback_registered_ok": bool(cb_imp_ok and cb_log_ok),
        "callback_error_count": int(callback_error_count),
        "mip_node_count": mip_nodes,
        "build_sec": build_sec,
        "warmstart_prep_sec": warmstart_prep_sec,
        "solver_run_sec": solver_run_sec,
        "total_wall_sec": total_wall_sec,
        "T_first_incumbent": t_first_incumbent,
        "T_gap_2pct": t_gap_2pct,
        "T_cert_2pct": t_cert_2pct,
        "T_gap_1pct": t_gap_1pct,
        "T_cert_1pct": t_cert_1pct,
        "root_dual_bound": best_root_dual,
        "root_bound_gap_to_final_incumbent": root_bound_gap_to_final_incumbent,
        "incumbent_events": [[round(t, 6), float(u)] for t, u in incumbent_events],
        "incumbent_pool": incumbent_pool,
        "api_call_ok": api_call_ok,
        "api_return_status": api_return_status,
        "candidate_feasible": candidate_feasible,
        "candidate_feasibility_residual": cand_feas_res,
        "candidate_integrality_residual": cand_int_res,
        "highs_assessed_exact_feasible": highs_assessed_exact_feasible if warmstart_attempted else None,
        "highs_mip_start_feasible": highs_mip_start_feasible if warmstart_attempted else None,
        "warmstart_accepted": warmstart_accepted,
        "warmstart_improved": warmstart_improved,
        "expansion_summary": exp_summary,
        "is_restricted_domain": bool(is_restricted_domain),
    }
    return record, telemetry


def freeze_joint_score_scales_on_train_fold(
    train_contexts: Sequence[StructuredContext],
    train_solutions: Sequence[np.ndarray],
    *,
    ridge_alpha: float = 1.0,
    max_rank: int = 8,
    min_std: float = 0.03,
    tail_quantile: float = 0.90,
) -> Dict[str, Any]:
    """Freeze joint score weights `(a_b, a_c)` STRICTLY on the training fold via OOF CV.

    Zero calibration or test data are ever accessed, preserving exact split-conformal
    exchangeability (Theorem 1').
    """
    t0 = time.perf_counter()
    n = len(train_contexts)
    if n != len(train_solutions) or n < 2:
        raise ValueError(f"Need at least 2 training tasks for OOF scale freezing, got {n}")

    n_folds = n if n <= 10 else 5
    fold_ids = np.arange(n) % n_folds

    s_bin_oof: List[float] = []
    s_cont_oof: List[float] = []
    for fold in range(n_folds):
        tr_idx = [i for i in range(n) if fold_ids[i] != fold]
        va_idx = [i for i in range(n) if fold_ids[i] == fold]
        m = L1ParametricLaw(max_rank=max_rank, ridge_alpha=ridge_alpha, min_std=min_std)
        m.fit([train_contexts[i] for i in tr_idx], [train_solutions[i] for i in tr_idx])
        for vi in va_idx:
            ctx = train_contexts[vi]
            x = np.asarray(train_solutions[vi], dtype=np.float64).ravel()
            st = m.predict_marginal_stats(ctx)
            sb = compute_raw_binary_score(x[ctx.bin_indices], st["bin_prob"])
            sc = compute_raw_continuous_score(
                x[ctx.cont_indices], st["cont_mean"], st["cont_std"], scale_floor=1e-6
            )
            s_bin_oof.append(sb)
            s_cont_oof.append(sc)

    sb_arr = np.asarray(s_bin_oof, dtype=np.float64)
    sc_arr = np.asarray(s_cont_oof, dtype=np.float64)
    a_b = float(np.clip(np.quantile(sb_arr, tail_quantile), 0.15, 1.0))
    a_c = float(max(np.quantile(sc_arr, tail_quantile), 0.50))
    wall = time.perf_counter() - t0
    return {
        "a_b": a_b,
        "a_c": a_c,
        "n_train": int(n),
        "n_folds": int(n_folds),
        "tail_quantile": float(tail_quantile),
        "oof_s_bin_median": float(np.median(sb_arr)),
        "oof_s_bin_q90": float(np.quantile(sb_arr, 0.90)),
        "oof_s_bin_max": float(np.max(sb_arr)),
        "oof_s_cont_median": float(np.median(sc_arr)),
        "oof_s_cont_q90": float(np.quantile(sc_arr, 0.90)),
        "oof_s_cont_max": float(np.max(sc_arr)),
        "wall_sec": wall,
    }


def run_witness_calibration_suite(
    cal_instances: Sequence[TrackACFLPInstance],
    cal_truth_records: Sequence[TruthRecord],
    cal_incumbent_pools: Sequence[List[np.ndarray]],
    cal_score_specs: Sequence[Dict[str, Any]],
    *,
    relative_gap_r: float = 0.02,
    delta_cut: float = 0.05,
    beta_cal: float = 0.05,
    short_mip_time_limit: float = 2.0,
    uniform_batch_budget_sec: float = 180.0,
    adaptive_batch_budget_sec: float = 40.0,
) -> Dict[str, Any]:
    """Compare Pool-only, Uniform Hybrid (Pool+2.0s Short-MIP), and Quantile-Adaptive Hybrid.

    Strictly honors Upper-Bound Dominance (§4.2-4.3):
    - Every calibration task is preserved (never drops timeouts or `+inf` unknowns).
    - Every refined task takes `min(S_bar_pool, S_bar_short)` using verified `K_r(C_i)` witnesses.
    - Quantile-Adaptive Hybrid refines ONLY `+inf` tasks and the current `k`-th order-statistic
      task until either the active `k`-th task is already refined or `adaptive_batch_budget_sec`
      is reached.
    """
    n_cal = len(cal_instances)
    if not (
        len(cal_truth_records) == n_cal
        and len(cal_incumbent_pools) == n_cal
        and len(cal_score_specs) == n_cal
    ):
        raise ValueError("Mismatched calibration list lengths")

    # 1) Pool-only pass across ALL n_cal tasks
    pool_scores = np.full(n_cal, np.inf, dtype=np.float64)
    pool_secs = np.zeros(n_cal, dtype=np.float64)
    pool_statuses: List[str] = []
    pool_eligible_counts: List[int] = []

    for i in range(n_cal):
        res_p = find_epsilon_opt_witness(
            cal_instances[i],
            cal_truth_records[i],
            cal_score_specs[i],
            relative_gap_r=relative_gap_r,
            time_limit=0.0,
            incumbent_pool=cal_incumbent_pools[i],
            run_score_mip=False,
        )
        pool_scores[i] = float(res_p["score_upper_bound"])
        pool_secs[i] = float(res_p["offline_witness_sec"])
        pool_statuses.append(str(res_p["status"]))
        pool_eligible_counts.append(int(res_p["eligible_pool_size"]))

    total_pool_sec = float(np.sum(pool_secs))

    # Cache Short-MIP refinement per task so Uniform and Adaptive share identical verified witness results
    # while accounting for EACH strategy's exact incurred Short-MIP wall time!
    short_cache: Dict[int, Dict[str, Any]] = {}

    def _refine_task_short_mip(task_i: int) -> Dict[str, Any]:
        if task_i not in short_cache:
            res_h = find_epsilon_opt_witness(
                cal_instances[task_i],
                cal_truth_records[task_i],
                cal_score_specs[task_i],
                relative_gap_r=relative_gap_r,
                time_limit=short_mip_time_limit,
                incumbent_pool=cal_incumbent_pools[task_i],
                run_score_mip=True,
            )
            short_cache[task_i] = {
                "score": float(min(pool_scores[task_i], float(res_h["score_upper_bound"]))),
                "raw_short_score": float(res_h["short_mip_score"]),
                "status": str(res_h["status"]),
                "score_mip_status": str(res_h["score_mip_status"]),
                "wall_sec": float(res_h["offline_witness_sec"]),
                "used_score_mip_dual_bound": bool(res_h["used_score_mip_dual_bound"]),
            }
        return short_cache[task_i]

    # 2) Quantile-Adaptive Hybrid pass (starts from Pool-only scores, refines ONLY controlling tasks)
    adapt_scores = pool_scores.copy()
    adapt_refined: set[int] = set()
    adapt_extra_sec = 0.0
    adapt_improved_count = 0
    adapt_order_trace: List[Dict[str, Any]] = []

    cal_init = calibrate_split_conformal(adapt_scores, delta_cut=delta_cut)
    target_k = cal_init.order_statistic_k
    if target_k is not None:
        while total_pool_sec + adapt_extra_sec < adaptive_batch_budget_sec:
            # First target unrefined +inf tasks blocking finiteness
            inf_unrefined = [
                idx for idx in range(n_cal) if np.isposinf(adapt_scores[idx]) and idx not in adapt_refined
            ]
            if inf_unrefined:
                pick = inf_unrefined[0]
                reason = "unknown_inf_task"
            else:
                # Stable sort by score; pick current k-th order statistic task (0-based target_k - 1)
                order = np.argsort(adapt_scores, kind="mergesort")
                pivot = int(order[target_k - 1])
                if pivot in adapt_refined:
                    break
                pick = pivot
                reason = f"rank_k_{target_k}_pivot"

            prev_sc = float(adapt_scores[pick])
            ref = _refine_task_short_mip(pick)
            adapt_refined.add(pick)
            # Incremental extra cost above Pool-only (short_mip call includes verification of pool;
            # charge full short_mip call wall time conservatively so we NEVER undercount!)
            adapt_extra_sec += ref["wall_sec"]
            new_sc = float(min(prev_sc, ref["score"]))
            if new_sc < prev_sc - 1e-12:
                adapt_improved_count += 1
            adapt_scores[pick] = new_sc
            adapt_order_trace.append(
                {
                    "task_index": int(pick),
                    "reason": reason,
                    "prev_score": prev_sc if math.isfinite(prev_sc) else "+inf",
                    "new_score": new_sc if math.isfinite(new_sc) else "+inf",
                    "wall_sec": round(ref["wall_sec"], 6),
                }
            )

    # 3) Uniform Hybrid pass (Pool + 2.0s Short-MIP on every task up to uniform_batch_budget_sec)
    unif_scores = pool_scores.copy()
    unif_extra_sec = 0.0
    unif_run_count = 0
    unif_improved_count = 0
    unif_budget_exhausted = False
    for i in range(n_cal):
        if total_pool_sec + unif_extra_sec >= uniform_batch_budget_sec:
            unif_budget_exhausted = True
            break
        ref = _refine_task_short_mip(i)
        unif_run_count += 1
        unif_extra_sec += ref["wall_sec"]
        if ref["score"] < unif_scores[i] - 1e-12:
            unif_improved_count += 1
        unif_scores[i] = float(min(unif_scores[i], ref["score"]))

    def _summarize_mode(scores_arr: np.ndarray, total_witness_sec: float, label: str, extra_meta: Dict[str, Any]) -> Dict[str, Any]:
        c_marg = calibrate_split_conformal(scores_arr, delta_cut=delta_cut)
        c_pac = calibrate_pac_binomial(scores_arr, delta_cut=delta_cut, beta_cal=beta_cal)
        c_eb = calibrate_eb_small_m(scores_arr, delta_cut=delta_cut) if n_cal < 20 else None
        fin = scores_arr[np.isfinite(scores_arr)]

        def _cal_to_dict(cr: Optional[CalibrationResult]) -> Optional[Dict[str, Any]]:
            if cr is None:
                return None
            return {
                "q_hat": float(cr.q_hat) if math.isfinite(cr.q_hat) else "+inf",
                "order_statistic_k": cr.order_statistic_k,
                "n_cal": int(cr.n_cal),
                "n_finite": int(cr.n_finite),
                "n_infinite": int(cr.n_infinite),
                "validity_kind": cr.validity_kind.value,
                "method": cr.method,
                "is_full_domain_fallback": bool(cr.is_full_domain_fallback),
                "achieved_tail_bound": cr.achieved_tail_bound,
            }

        return {
            "mode": label,
            "n_cal": int(n_cal),
            "n_unknown": int(np.sum(np.isposinf(scores_arr))),
            "total_witness_sec": float(total_witness_sec),
            "mean_witness_sec_per_task": float(total_witness_sec / max(1, n_cal)),
            "finite_score_median": float(np.median(fin)) if fin.size > 0 else "+inf",
            "finite_score_q95": float(np.quantile(fin, 0.95)) if fin.size > 0 else "+inf",
            "finite_score_max": float(np.max(fin)) if fin.size > 0 else "+inf",
            "split_conformal": _cal_to_dict(c_marg),
            "pac_binomial": _cal_to_dict(c_pac),
            "eb_small_m": _cal_to_dict(c_eb),
            "scores": [float(s) if math.isfinite(s) else "+inf" for s in scores_arr.tolist()],
            **extra_meta,
        }

    return {
        "relative_gap_r": float(relative_gap_r),
        "delta_cut": float(delta_cut),
        "beta_cal": float(beta_cal),
        "short_mip_time_limit": float(short_mip_time_limit),
        "pool_only": _summarize_mode(
            pool_scores,
            total_pool_sec,
            "pool_only",
            {
                "mean_eligible_pool_size": float(np.mean(pool_eligible_counts)) if pool_eligible_counts else 0.0,
            },
        ),
        "quantile_adaptive_hybrid": _summarize_mode(
            adapt_scores,
            total_pool_sec + adapt_extra_sec,
            "quantile_adaptive_hybrid",
            {
                "n_short_mip_run": int(len(adapt_refined)),
                "n_short_mip_improved": int(adapt_improved_count),
                "extra_short_mip_sec": float(adapt_extra_sec),
                "adaptive_budget_sec": float(adaptive_batch_budget_sec),
                "refinement_trace": adapt_order_trace,
            },
        ),
        "uniform_hybrid": _summarize_mode(
            unif_scores,
            total_pool_sec + unif_extra_sec,
            "uniform_hybrid",
            {
                "n_short_mip_run": int(unif_run_count),
                "n_short_mip_improved": int(unif_improved_count),
                "extra_short_mip_sec": float(unif_extra_sec),
                "uniform_budget_sec": float(uniform_batch_budget_sec),
                "budget_exhausted": bool(unif_budget_exhausted),
            },
        ),
    }
