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

from dataclasses import dataclass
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
    verify_first_stage_lp_recourse,
)
from src.benchmarks.track_a_pilot_generator import (
    TrackAPilotInstance,
    build_exp_sweep_18_manifest,
    build_pilot_48_manifest,
    compute_manifest_hash,
    generate_track_a_pilot_instance,
)
from src.core.config import make_rng
from src.core.interfaces import (
    CostBreakdown,
    CutDomain,
    SampleResult,
    SamplingSemantics,
    StructuredContext,
    TruthRecord,
    VerificationDecision,
)
from src.stalactite.calibration import (
    CalibrationResult,
    calibrate_eb_small_m,
    calibrate_pac_binomial,
    calibrate_split_conformal,
    compute_binary_aggregate_score,
    compute_binary_aggregate_score_components,
    compute_raw_binary_score,
    compute_raw_continuous_score,
    derive_public_facility_pairs,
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

# Round-4 J/Y/YA fresh disjoint seed bases (100% disjoint from Pilot-48, Sweep-18, and Phase 1A v1)
YA_TRIAL_PRIMARY_CAL_BASE_SEED: int = 20286000   # 60 NEW cal: 20286000..20286059
YA_TRIAL_PRIMARY_DEV_BASE_SEED: int = 20287000   # 8 NEW dev:  20287000..20287007
YA_TRIAL_MIXED_CAL_BASE_SEED: int = 20296000     # 25 NEW cal: 20296000..20296024
YA_TRIAL_MIXED_DEV_BASE_SEED: int = 20297000     # 8 NEW dev:  20297000..20297007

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


def validate_lp_completion_output(
    *,
    instance: TrackACFLPInstance,
    y_bin: np.ndarray,
    eff_e_lb: np.ndarray,
    eff_e_ub: np.ndarray,
    raw_e: np.ndarray,
    lp_var_obj: float,
    max_primal_infeasibility: float,
    fixed_open_cost: float,
    feas_tol: float = 1e-6,
    int_tol: float = 1e-6,
) -> Tuple[bool, Optional[np.ndarray], Dict[str, Any]]:
    """Verify LP completion solution finiteness & residuals BEFORE clipping or max() (P1-5)."""
    n_fac = instance.n_fac
    raw_e_arr = np.asarray(raw_e, dtype=np.float64).ravel()
    if raw_e_arr.size != n_fac or not np.all(np.isfinite(raw_e_arr)):
        return False, None, {
            "failure_reason": "non_finite_lp_solution",
            "max_lp_infeas": float(np.inf),
            "feasibility_residual": float(np.inf),
            "integrality_residual": float(np.inf),
        }
    if not math.isfinite(float(lp_var_obj)) or not math.isfinite(float(fixed_open_cost)):
        return False, None, {
            "failure_reason": "non_finite_lp_objective",
            "max_lp_infeas": float(np.inf),
            "feasibility_residual": float(np.inf),
            "integrality_residual": 0.0,
        }
    raw_infeas = float(max_primal_infeasibility)
    if not math.isfinite(raw_infeas):
        return False, None, {
            "failure_reason": "non_finite_lp_infeasibility_metric",
            "max_lp_infeas": float(np.inf),
            "feasibility_residual": float(np.inf),
            "integrality_residual": 0.0,
        }
    if raw_infeas < 0.0:
        raw_infeas = 0.0

    # Check raw solution bounds and first-stage coupling BEFORE any clipping
    lb_viol = float(np.max(np.maximum(0.0, eff_e_lb - raw_e_arr)))
    ub_viol = float(np.max(np.maximum(0.0, raw_e_arr - eff_e_ub)))
    raw_bound_viol = max(lb_viol, ub_viol)
    raw_x = np.concatenate([y_bin, raw_e_arr], axis=0)
    raw_f_res, raw_i_res = check_first_stage_residuals(instance, raw_x)
    total_raw_feas = max(raw_f_res, raw_bound_viol, raw_infeas)

    if (
        not math.isfinite(total_raw_feas)
        or not math.isfinite(raw_i_res)
        or total_raw_feas > float(feas_tol)
        or raw_i_res > float(int_tol)
    ):
        return False, None, {
            "failure_reason": "lp_residual_exceeds_tolerance",
            "max_lp_infeas": raw_infeas,
            "feasibility_residual": total_raw_feas,
            "integrality_residual": raw_i_res,
            "raw_bound_violation": raw_bound_viol,
        }

    # Only clip tiny numerical noise (<= feas_tol) AFTER verifying raw tolerances
    e_comp = np.clip(raw_e_arr, eff_e_lb, eff_e_ub)
    x_comp = np.concatenate([y_bin, e_comp], axis=0)
    clip_f_res, clip_i_res = check_first_stage_residuals(instance, x_comp)
    final_feas = max(total_raw_feas, clip_f_res)
    final_int = max(raw_i_res, clip_i_res)
    if final_feas > float(feas_tol) or final_int > float(int_tol):
        return False, None, {
            "failure_reason": "clipped_lp_residual_exceeds_tolerance",
            "max_lp_infeas": raw_infeas,
            "feasibility_residual": final_feas,
            "integrality_residual": final_int,
        }

    return True, x_comp, {
        "failure_reason": None,
        "max_lp_infeas": raw_infeas,
        "feasibility_residual": final_feas,
        "integrality_residual": final_int,
        "raw_bound_violation": raw_bound_viol,
    }


def solve_fixed_y_lp_completion(
    instance: TrackACFLPInstance,
    y_fixed: np.ndarray,
    *,
    e_lb: Optional[np.ndarray] = None,
    e_ub: Optional[np.ndarray] = None,
    feas_tol: float = 1e-6,
    int_tol: float = 1e-6,
    time_limit: Optional[float] = None,
    deadline_monotonic: Optional[float] = None,
) -> Dict[str, Any]:
    """GPT-6 Pro §5.2, P1-5 & P1-C Metered Completion LP: given binary `y`, jointly optimize `e` & recourse LPs.

    Explicitly billed as `CostBreakdown.subsolve_sec` (NEVER free verification).
    P1-5 / P1-C hardening:
    - Does NOT silently zero positive caller `e_lb` when `y_i = 0`; returns `status_ok=False`
      with contract infeasibility instead.
    - Verifies finite solution, finite objective, and finite solver/first-stage residuals
      against declared tolerances BEFORE clipping or `max(0.0, ...)`.
    - Computes remaining time `rem = deadline_monotonic - time.perf_counter()` AFTER model build
      and RIGHT BEFORE `h.run()`; skips `h.run()` if `rem <= 0.005` and censors completions
      finishing strictly after `deadline_monotonic` while recording full `observed_wall_sec`.
    """
    t0 = time.perf_counter()
    eff_deadline = math.inf
    if deadline_monotonic is not None:
        dl_val = float(deadline_monotonic)
        eff_deadline = dl_val if math.isfinite(dl_val) else (t0 - 1.0)
    if time_limit is not None:
        tl_f = float(time_limit)
        if not math.isfinite(tl_f) or tl_f <= 0.0:
            eff_deadline = t0 - 1.0
        else:
            eff_deadline = min(eff_deadline, t0 + tl_f)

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
            "failure_reason": "invalid_y_fixed",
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

    phys_e_lb = np.zeros(n_fac, dtype=np.float64)
    phys_e_ub = np.maximum(0.0, instance.max_expansion * y_bin)
    eff_e_lb = phys_e_lb.copy()
    eff_e_ub = phys_e_ub.copy()

    if e_lb is not None:
        caller_lb = np.asarray(e_lb, dtype=np.float64).ravel()
        if caller_lb.size != n_fac or np.any(np.isnan(caller_lb)) or np.any(np.isposinf(caller_lb)):
            wall = time.perf_counter() - t0
            return {
                "status_ok": False,
                "failure_reason": "invalid_caller_e_lb",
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
        # P1-5: NEVER silently zero positive caller e_lb when y_i == 0 (even tiny > 0.0)!
        closed_conflict = (y_bin < 0.5) & (caller_lb > 0.0)
        if np.any(closed_conflict):
            wall = time.perf_counter() - t0
            return {
                "status_ok": False,
                "failure_reason": "caller_e_lb_incompatible_with_closed_facility",
                "conflicting_facilities": np.flatnonzero(closed_conflict).tolist(),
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
        eff_e_lb = np.maximum(eff_e_lb, caller_lb)

    if e_ub is not None:
        caller_ub = np.asarray(e_ub, dtype=np.float64).ravel()
        if caller_ub.size != n_fac or np.any(np.isnan(caller_ub)) or np.any(np.isneginf(caller_ub)):
            wall = time.perf_counter() - t0
            return {
                "status_ok": False,
                "failure_reason": "invalid_caller_e_ub",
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
        eff_e_ub = np.minimum(eff_e_ub, caller_ub)

    if np.any(eff_e_lb > eff_e_ub + 1e-12):
        wall = time.perf_counter() - t0
        return {
            "status_ok": False,
            "failure_reason": "inconsistent_e_bounds",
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

    explicit_nonpos_tl = bool(
        time_limit is not None and (not math.isfinite(float(time_limit)) or float(time_limit) <= 0.0)
    )
    pre_build_rem = (eff_deadline - time.perf_counter()) if math.isfinite(eff_deadline) else math.inf
    if explicit_nonpos_tl or (math.isfinite(eff_deadline) and pre_build_rem <= 0.005):
        wall = time.perf_counter() - t0
        return {
            "status_ok": False,
            "status": "time_limit",
            "failure_reason": (
                "deadline_exhausted_before_lp"
                if explicit_nonpos_tl
                else "deadline_exhausted_before_solve"
            ),
            "solution": None,
            "objective": float(np.inf),
            "fixed_opening_cost": fixed_open_cost,
            "expansion_plus_recourse_cost": float(np.inf),
            "max_lp_infeas": float(np.inf),
            "feasibility_residual": float(np.inf),
            "integrality_residual": 0.0,
            "wall_sec": wall,
            "observed_wall_sec": wall,
            "solver_run_sec": 0.0,
            "remaining_budget_before_run_sec": max(0.0, pre_build_rem) if math.isfinite(pre_build_rem) else None,
            "solver_time_limit_passed_sec": None,
            "skipped_run_before_solve": True,
            "completed_within_deadline": False,
            "t_available_monotonic": None,
            "cost_ledger": CostBreakdown(
                oracle_calls=0,
                verification_samples=0,
                wall_sec=wall,
                subsolve_sec=wall,
                failed_retries=1,
            ),
        }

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

    rem_before_run: Optional[float] = None
    solver_tl_passed: Optional[float] = None
    if math.isfinite(eff_deadline):
        rem_before_run = float(eff_deadline - time.perf_counter())
        if rem_before_run <= 0.005:
            wall = time.perf_counter() - t0
            return {
                "status_ok": False,
                "status": "time_limit",
                "failure_reason": "deadline_exhausted_before_solve",
                "solution": None,
                "objective": float(np.inf),
                "fixed_opening_cost": fixed_open_cost,
                "expansion_plus_recourse_cost": float(np.inf),
                "max_lp_infeas": float(np.inf),
                "feasibility_residual": float(np.inf),
                "integrality_residual": 0.0,
                "wall_sec": wall,
                "observed_wall_sec": wall,
                "solver_run_sec": 0.0,
                "remaining_budget_before_run_sec": max(0.0, rem_before_run),
                "solver_time_limit_passed_sec": None,
                "skipped_run_before_solve": True,
                "completed_within_deadline": False,
                "t_available_monotonic": None,
                "cost_ledger": CostBreakdown(
                    oracle_calls=0,
                    verification_samples=0,
                    wall_sec=wall,
                    subsolve_sec=wall,
                    failed_retries=1,
                ),
            }
        solver_tl_passed = float(rem_before_run)
        h.setOptionValue("time_limit", solver_tl_passed)

    t_solve0 = time.perf_counter()
    st = h.run()
    t_solve_end = time.perf_counter()
    solver_run_sec = t_solve_end - t_solve0
    completed_within_deadline = bool(
        (not math.isfinite(eff_deadline)) or (t_solve_end <= eff_deadline)
    )
    model_status = h.getModelStatus()
    sol = h.getSolution()
    if not completed_within_deadline:
        wall = time.perf_counter() - t0
        return {
            "status_ok": False,
            "status": "time_limit",
            "failure_reason": "completed_after_deadline",
            "solution": None,
            "objective": float(np.inf),
            "fixed_opening_cost": fixed_open_cost,
            "expansion_plus_recourse_cost": float(np.inf),
            "max_lp_infeas": float(np.inf),
            "feasibility_residual": float(np.inf),
            "integrality_residual": 0.0,
            "wall_sec": wall,
            "observed_wall_sec": wall,
            "solver_run_sec": solver_run_sec,
            "remaining_budget_before_run_sec": rem_before_run,
            "solver_time_limit_passed_sec": solver_tl_passed,
            "skipped_run_before_solve": False,
            "completed_within_deadline": False,
            "t_available_monotonic": None,
            "cost_ledger": CostBreakdown(
                oracle_calls=1,
                verification_samples=n_scen,
                wall_sec=wall,
                subsolve_sec=wall,
                failed_retries=1,
            ),
        }
    if (
        st != highspy.HighsStatus.kOk
        or model_status != highspy.HighsModelStatus.kOptimal
        or not sol.value_valid
        or len(sol.col_value) < n_fac
    ):
        wall = time.perf_counter() - t0
        return {
            "status_ok": False,
            "status": (
                "time_limit"
                if model_status == highspy.HighsModelStatus.kTimeLimit
                else str(model_status)
            ),
            "failure_reason": f"solver_not_optimal_{model_status}",
            "solution": None,
            "objective": float(np.inf),
            "fixed_opening_cost": fixed_open_cost,
            "expansion_plus_recourse_cost": float(np.inf),
            "max_lp_infeas": float(np.inf),
            "feasibility_residual": float(np.inf),
            "integrality_residual": 0.0,
            "wall_sec": wall,
            "observed_wall_sec": wall,
            "solver_run_sec": solver_run_sec,
            "remaining_budget_before_run_sec": rem_before_run,
            "solver_time_limit_passed_sec": solver_tl_passed,
            "skipped_run_before_solve": False,
            "completed_within_deadline": completed_within_deadline,
            "t_available_monotonic": None,
            "cost_ledger": CostBreakdown(
                oracle_calls=1,
                verification_samples=n_scen,
                wall_sec=wall,
                subsolve_sec=wall,
                failed_retries=1,
            ),
        }

    info = h.getInfo()
    lp_var_obj = float(info.objective_function_value)
    valid_ok, x_comp, val_meta = validate_lp_completion_output(
        instance=instance,
        y_bin=y_bin,
        eff_e_lb=eff_e_lb,
        eff_e_ub=eff_e_ub,
        raw_e=np.asarray(sol.col_value[:n_fac], dtype=np.float64),
        lp_var_obj=lp_var_obj,
        max_primal_infeasibility=float(info.max_primal_infeasibility),
        fixed_open_cost=fixed_open_cost,
        feas_tol=feas_tol,
        int_tol=int_tol,
    )
    wall = time.perf_counter() - t0
    if not valid_ok or x_comp is None:
        return {
            "status_ok": False,
            "status": "numerical_failure",
            "failure_reason": val_meta["failure_reason"],
            "solution": None,
            "objective": float(np.inf),
            "fixed_opening_cost": fixed_open_cost,
            "expansion_plus_recourse_cost": float(np.inf),
            "max_lp_infeas": val_meta["max_lp_infeas"],
            "feasibility_residual": val_meta["feasibility_residual"],
            "integrality_residual": val_meta["integrality_residual"],
            "wall_sec": wall,
            "observed_wall_sec": wall,
            "solver_run_sec": solver_run_sec,
            "remaining_budget_before_run_sec": rem_before_run,
            "solver_time_limit_passed_sec": solver_tl_passed,
            "skipped_run_before_solve": False,
            "completed_within_deadline": completed_within_deadline,
            "t_available_monotonic": None,
            "cost_ledger": CostBreakdown(
                oracle_calls=1,
                verification_samples=n_scen,
                wall_sec=wall,
                subsolve_sec=wall,
                failed_retries=1,
            ),
        }

    return {
        "status_ok": True,
        "status": "optimal",
        "failure_reason": None,
        "solution": x_comp,
        "objective": fixed_open_cost + lp_var_obj,
        "fixed_opening_cost": fixed_open_cost,
        "expansion_plus_recourse_cost": lp_var_obj,
        "max_lp_infeas": val_meta["max_lp_infeas"],
        "feasibility_residual": val_meta["feasibility_residual"],
        "integrality_residual": val_meta["integrality_residual"],
        "wall_sec": wall,
        "observed_wall_sec": wall,
        "solver_run_sec": solver_run_sec,
        "remaining_budget_before_run_sec": rem_before_run,
        "solver_time_limit_passed_sec": solver_tl_passed,
        "skipped_run_before_solve": False,
        "completed_within_deadline": completed_within_deadline,
        "t_available_monotonic": float(t_solve_end),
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


@dataclass
class InBudgetSolverStateSnapshot:
    """Atomic in-budget solver state S_{<=D} updated strictly when t_abs <= eff_deadline (R5-1).

    Unifies `(x, U, L, gap, proof_status, t_available, region_epoch, subject_hash)` so post-deadline
    solver returns can NEVER leak a different equal-objective subject, a late dual bound, a mixed
    gap, or a post-deadline `optimal` status into online records, pools, ledgers, or feedback.
    """

    primal_x: Optional[np.ndarray] = None
    primal_val: float = math.inf
    dual_bound: float = -math.inf
    mip_gap: float = math.inf
    proof_status: str = "time_limit"
    t_available_monotonic: Optional[float] = None
    primal_t_available_monotonic: Optional[float] = None
    dual_t_available_monotonic: Optional[float] = None
    region_epoch: int = 0
    subject_hash: Optional[str] = None
    feas_res: float = math.inf
    int_res: float = math.inf
    domain_subject_ok: bool = False
    in_budget_proven_optimal: bool = False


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
    r_cut: float = 0.01,
    r_target: float = 0.02,
    region_epoch: int = 0,
    deadline_monotonic: Optional[float] = None,
) -> Tuple[TruthRecord, Dict[str, Any]]:
    """Single-threaded HiGHS solve with direct scalar discovery timestamps, P1-B certificate delivery, P1-C & R5-1 deadline snapshot.

    NEVER receives `L_ref`; ex-post `T_K_2pct` is evaluated externally from `incumbent_events`.
    P1-B: Tracks live `t_cert_stat_target` and `t_cert_global_2pct` crossings inside HiGHS callbacks
    and at solver termination, recording explicit per-run certificate delivery telemetry.
    P1-C / R5-1: Computes remaining time `rem = eff_deadline - time.perf_counter()` AFTER model build and
    warm-start preparation, RIGHT BEFORE calling `h.run()`. Skips `h.run()` when `rem <= 0.005`,
    maintains a single atomic in-budget state snapshot S_{<=D} updated strictly when `t_abs <= eff_deadline`,
    unconditionally restores `(x, U, L, gap, status)` from S_{<=D} whenever `t_run_end_abs > eff_deadline`,
    quarantines raw late terminal state exclusively in `telemetry["late_post_deadline_audit"]`,
    and records full `observed_wall_sec`.
    """
    t0 = time.perf_counter()
    eff_deadline = math.inf
    if deadline_monotonic is not None:
        dl_val = float(deadline_monotonic)
        eff_deadline = dl_val if math.isfinite(dl_val) else (t0 - 1.0)
    tl_f = float(time_limit)
    if math.isfinite(tl_f):
        if tl_f <= 0.0:
            eff_deadline = t0 - 1.0
        else:
            eff_deadline = min(eff_deadline, t0 + tl_f)

    is_rest = bool(is_restricted_domain)
    bound_scope = "restricted_epoch" if is_rest else "global"
    rc_f = float(r_cut)
    rt_f = float(r_target)
    if is_rest:
        stat_valid_spec = bool(
            math.isfinite(rc_f) and math.isfinite(rt_f) and rc_f >= 0.0 and rt_f >= rc_f
        )
        stat_gap_threshold = (
            float(1.0 - (1.0 + rc_f) / (1.0 + rt_f)) if stat_valid_spec else -1.0
        )
        stat_ratio = float((1.0 + rt_f) / (1.0 + rc_f)) if stat_valid_spec else -1.0
    else:
        stat_valid_spec = bool(math.isfinite(rt_f) and rt_f >= 0.0)
        stat_gap_threshold = (
            float(1.0 - 1.0 / (1.0 + rt_f)) if stat_valid_spec else -1.0
        )
        stat_ratio = float(1.0 + rt_f) if stat_valid_spec else -1.0

    def _make_deadline_skipped_result(
        *,
        build_sec_val: float,
        warmstart_prep_sec_val: float,
        rem_sec_val: float,
        ws_attempted: bool,
        api_ok: Optional[bool],
        api_status: Optional[str],
        cand_feas: Optional[bool],
        cand_f_res: Optional[float],
        cand_i_res: Optional[float],
    ) -> Tuple[TruthRecord, Dict[str, Any]]:
        obs_wall = time.perf_counter() - t0
        rec_skip = TruthRecord(
            instance_hash=instance.instance_hash,
            scenario_hash=instance.scenario_hash,
            solver_name="HiGHS",
            solver_version=get_highspy_version(),
            status="time_limit",
            primal_value=math.inf,
            dual_bound=-math.inf,
            mip_gap=math.inf,
            feasibility_residual=math.inf,
            integrality_residual=math.inf,
            optimality_tolerance=float(mip_rel_gap),
            verification_cost=obs_wall,
            primal_solution=None,
            warmstart_attempted=ws_attempted,
            warmstart_accepted=False if ws_attempted else None,
            warmstart_improved=False if (ws_attempted and baseline_cold_record is not None) else None,
            is_restricted_domain=is_rest,
        )
        tel_skip: Dict[str, Any] = {
            "callback_registered_ok": False,
            "callback_error_count": 0,
            "mip_node_count": 0,
            "build_sec": float(build_sec_val),
            "warmstart_prep_sec": float(warmstart_prep_sec_val),
            "solver_run_sec": 0.0,
            "total_wall_sec": obs_wall,
            "observed_wall_sec": obs_wall,
            "T_first_incumbent": math.inf,
            "T_gap_2pct": math.inf,
            "T_cert_2pct": math.inf,
            "T_gap_1pct": math.inf,
            "T_cert_1pct": math.inf,
            "root_dual_bound": -math.inf,
            "root_bound_gap_to_final_incumbent": math.inf,
            "incumbent_events": [],
            "incumbent_pool": [],
            "api_call_ok": api_ok,
            "api_return_status": api_status,
            "candidate_feasible": cand_feas,
            "candidate_feasibility_residual": cand_f_res,
            "candidate_integrality_residual": cand_i_res,
            "highs_assessed_exact_feasible": None,
            "highs_mip_start_feasible": None,
            "warmstart_accepted": False if ws_attempted else None,
            "warmstart_improved": False if (ws_attempted and baseline_cold_record is not None) else None,
            "expansion_summary": None,
            "is_restricted_domain": is_rest,
            # P1-B certificate delivery telemetry
            "actual_gap": math.inf,
            "achieved_primal_U": math.inf,
            "achieved_dual_L": -math.inf,
            "bound_scope": bound_scope,
            "region_epoch": int(region_epoch),
            "r_cut": rc_f,
            "r_target": rt_f,
            "stat_gap_threshold": stat_gap_threshold,
            "t_cert_stat_target": math.inf,
            "t_cert_global_2pct": math.inf,
            "t_cert_stat_target_monotonic": None,
            "t_cert_global_2pct_monotonic": None,
            "delivered_stat_within_deadline": False,
            "delivered_global_2pct_within_deadline": False,
            "domain_subject_ok": False,
            # P1-C / R5-1 deadline & atomic in-budget snapshot telemetry
            "failure_reason": "deadline_exhausted_before_solve",
            "skipped_run_before_solve": True,
            "remaining_budget_before_run_sec": max(0.0, float(rem_sec_val)),
            "solver_time_limit_passed_sec": None,
            "post_deadline_events_censored_count": 0,
            "terminated_within_deadline": False,
            "primal_within_deadline": False,
            "primal_t_available_monotonic": None,
            "dual_t_available_monotonic": None,
            "in_budget_subject_hash": None,
            "in_budget_proven_optimal": False,
            "in_budget_state_snapshot": {
                "primal_value": math.inf,
                "dual_bound": -math.inf,
                "mip_gap": math.inf,
                "proof_status": "time_limit",
                "t_available_monotonic": None,
                "primal_t_available_monotonic": None,
                "dual_t_available_monotonic": None,
                "region_epoch": int(region_epoch),
                "subject_hash": None,
            },
            "late_post_deadline_audit": None,
        }
        return rec_skip, tel_skip

    if math.isfinite(eff_deadline):
        pre_rem = float(eff_deadline - time.perf_counter())
        if pre_rem <= 0.005:
            return _make_deadline_skipped_result(
                build_sec_val=0.0,
                warmstart_prep_sec_val=0.0,
                rem_sec_val=pre_rem,
                ws_attempted=warmstart_x is not None,
                api_ok=None,
                api_status=None,
                cand_feas=None,
                cand_f_res=None,
                cand_i_res=None,
            )

    cut_spec = _extract_cut_spec(cut_constraints)
    log_fd, log_path = tempfile.mkstemp(prefix="highs_p1a_", suffix=".log")
    os.close(log_fd)

    def _check_subject_in_domain(x_vec: np.ndarray) -> Tuple[bool, float, float]:
        f_r, i_r = check_first_stage_residuals(instance, x_vec)
        cut_ok = (
            bool(cut_constraints.contains(x_vec, tol=1e-6))
            if isinstance(cut_constraints, CutDomain)
            else _check_cut_satisfaction(x_vec, cut_spec, tol=1e-6)
        )
        ok_dom = bool(
            math.isfinite(f_r)
            and math.isfinite(i_r)
            and f_r <= 1e-6
            and i_r <= 1e-6
            and cut_ok
        )
        return ok_dom, float(f_r), float(i_r)

    skipped_before_run = False
    rem_before_run: float = float(time_limit)
    solver_tl_passed: Optional[float] = None
    build_sec = 0.0
    warmstart_prep_sec = 0.0
    warmstart_attempted = warmstart_x is not None
    api_call_ok: Optional[bool] = None
    api_return_status: Optional[str] = None
    candidate_feasible: Optional[bool] = None
    warmstart_accepted: Optional[bool] = None
    warmstart_improved: Optional[bool] = None
    cand_feas_res: Optional[float] = None
    cand_int_res: Optional[float] = None

    incumbent_pool: List[np.ndarray] = []
    incumbent_events: List[Tuple[float, float]] = []
    best_seen_primal = math.inf
    snapshot = InBudgetSolverStateSnapshot(region_epoch=int(region_epoch))
    late_post_deadline_audit: Optional[Dict[str, Any]] = None
    primal_within_deadline: bool = False
    primal_t_available_mono: Optional[float] = None
    dual_t_available_mono: Optional[float] = None
    in_budget_proven_optimal: bool = False
    best_root_dual = -math.inf
    t_first_incumbent = math.inf
    t_gap_2pct = math.inf
    t_cert_2pct = math.inf
    t_gap_1pct = math.inf
    t_cert_1pct = math.inf
    t_cert_stat_target = math.inf
    t_cert_stat_target_mono: Optional[float] = None
    t_cert_global_2pct = math.inf
    t_cert_global_2pct_mono: Optional[float] = None
    callback_error_count = 0
    post_deadline_events_censored = 0
    cb_imp_ok = False
    cb_log_ok = False
    solver_run_sec = 0.0
    t_run_end_abs = t0
    terminated_within_deadline = False
    run_st = highspy.HighsStatus.kOk
    model_status = highspy.HighsModelStatus.kTimeLimit
    info = None
    sol_out = None
    log_text = ""

    def _update_snapshot_in_budget(
        t_abs: float,
        *,
        sol_x: Optional[np.ndarray] = None,
        p_val: float = math.inf,
        d_val: float = -math.inf,
    ) -> None:
        if math.isfinite(eff_deadline) and t_abs > eff_deadline:
            return
        if math.isfinite(d_val) and abs(d_val) < 1e18:
            if d_val > snapshot.dual_bound:
                snapshot.dual_bound = float(d_val)
                snapshot.dual_t_available_monotonic = float(t_abs)
                snapshot.t_available_monotonic = float(t_abs)
        if sol_x is not None:
            sol_arr = np.asarray(sol_x[: 2 * instance.n_fac], dtype=np.float64).copy()
            if sol_arr.size == 2 * instance.n_fac and np.all(np.isfinite(sol_arr)):
                ok_dom, f_s, i_s = _check_subject_in_domain(sol_arr)
                if ok_dom:
                    if math.isfinite(p_val) and abs(p_val) < 1e18:
                        if snapshot.primal_x is None or p_val < snapshot.primal_val - 1e-9:
                            snapshot.primal_x = sol_arr.copy()
                            snapshot.primal_val = float(p_val)
                            snapshot.subject_hash = exact_vector_hash(sol_arr)
                            snapshot.primal_t_available_monotonic = float(t_abs)
                            snapshot.t_available_monotonic = float(t_abs)
                            snapshot.feas_res = f_s
                            snapshot.int_res = i_s
                            snapshot.domain_subject_ok = True
                    if not any(np.array_equal(sol_arr, old) for old in incumbent_pool):
                        incumbent_pool.append(sol_arr)
                        if len(incumbent_pool) > 32:
                            del incumbent_pool[:-32]
        if (
            snapshot.primal_x is not None
            and snapshot.domain_subject_ok
            and math.isfinite(snapshot.primal_val)
            and math.isfinite(snapshot.dual_bound)
            and abs(snapshot.dual_bound) < 1e18
        ):
            snap_gap = max(
                0.0,
                (snapshot.primal_val - snapshot.dual_bound) / max(abs(snapshot.primal_val), 1e-12),
            )
            snapshot.mip_gap = snap_gap
            if snap_gap <= float(mip_rel_gap) + 1e-12:
                snapshot.in_budget_proven_optimal = True
                snapshot.proof_status = "optimal"

    try:
        t_build0 = time.perf_counter()
        init_tl = (
            max(0.005, float(eff_deadline - t_build0))
            if math.isfinite(eff_deadline)
            else float(time_limit)
        )
        h, _, _ = _build_extensive_milp(
            instance=instance,
            time_limit=init_tl,
            mip_rel_gap=mip_rel_gap,
            cut_spec=cut_spec,
            log_path=log_path,
        )
        h.setOptionValue("random_seed", int(random_seed) % 2147483647)
        build_sec = time.perf_counter() - t_build0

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

        # Pre-check before registering callbacks; final exact deduction occurs right before h.run() below!
        if math.isfinite(eff_deadline):
            rem_before_run = float(eff_deadline - time.perf_counter())
            if rem_before_run <= 0.005:
                skipped_before_run = True
                h.setOptionValue("log_file", "")
        else:
            rem_before_run = float(time_limit)
            solver_tl_passed = float(time_limit)

        if not skipped_before_run:
            t_run0 = time.perf_counter()

            def _update_gap_thresholds(t_now: float, t_abs: float, p_val: float, d_val: float) -> None:
                nonlocal t_gap_2pct, t_cert_2pct, t_gap_1pct, t_cert_1pct
                nonlocal t_cert_stat_target, t_cert_stat_target_mono
                nonlocal t_cert_global_2pct, t_cert_global_2pct_mono
                if math.isfinite(eff_deadline) and t_abs > eff_deadline:
                    return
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
                if (
                    (not is_rest)
                    and d_val >= 0.0
                    and p_val <= 1.02 * d_val + 1e-12
                    and not math.isfinite(t_cert_global_2pct)
                ):
                    t_cert_global_2pct = float(t_abs - t0)
                    t_cert_global_2pct_mono = float(t_abs)
                if (
                    stat_valid_spec
                    and d_val >= 0.0
                    and p_val <= stat_ratio * d_val + 1e-12
                    and not math.isfinite(t_cert_stat_target)
                ):
                    t_cert_stat_target = float(t_abs - t0)
                    t_cert_stat_target_mono = float(t_abs)

            def _on_improving_solution(event: Any) -> None:
                nonlocal callback_error_count, best_seen_primal, t_first_incumbent
                nonlocal post_deadline_events_censored
                try:
                    t_abs = time.perf_counter()
                    if math.isfinite(eff_deadline) and t_abs > eff_deadline:
                        post_deadline_events_censored += 1
                        return
                    t_now = t_abs - t_run0
                    data = getattr(event, "data_out", None)
                    if data is None:
                        return
                    raw_sol = getattr(data, "mip_solution", None)
                    raw_p = getattr(data, "mip_primal_bound", math.inf)
                    raw_d = getattr(data, "mip_dual_bound", -math.inf)
                    p_val = float(raw_p) if raw_p is not None else math.inf
                    d_val = float(raw_d) if raw_d is not None else -math.inf
                    _update_snapshot_in_budget(t_abs, sol_x=raw_sol, p_val=p_val, d_val=d_val)
                    if math.isfinite(p_val) and abs(p_val) < 1e18:
                        if not math.isfinite(t_first_incumbent):
                            t_first_incumbent = t_now
                        if p_val < best_seen_primal - 1e-9:
                            best_seen_primal = p_val
                            incumbent_events.append((t_now, p_val))
                        eff_p = (
                            snapshot.primal_val
                            if (snapshot.primal_x is not None and math.isfinite(snapshot.primal_val))
                            else p_val
                        )
                        eff_d = snapshot.dual_bound if math.isfinite(snapshot.dual_bound) else d_val
                        _update_gap_thresholds(t_now, t_abs, eff_p, eff_d)
                except Exception:
                    callback_error_count += 1

            def _on_mip_logging(event: Any) -> None:
                nonlocal callback_error_count, best_root_dual, best_seen_primal, t_first_incumbent
                nonlocal post_deadline_events_censored
                try:
                    t_abs = time.perf_counter()
                    if math.isfinite(eff_deadline) and t_abs > eff_deadline:
                        post_deadline_events_censored += 1
                        return
                    t_now = t_abs - t_run0
                    data = getattr(event, "data_out", None)
                    if data is None:
                        return
                    nodes = int(getattr(data, "mip_node_count", 0))
                    raw_p = getattr(data, "mip_primal_bound", math.inf)
                    raw_d = getattr(data, "mip_dual_bound", -math.inf)
                    p_val = float(raw_p) if raw_p is not None else math.inf
                    d_val = float(raw_d) if raw_d is not None else -math.inf
                    if nodes == 0 and math.isfinite(d_val) and abs(d_val) < 1e18:
                        best_root_dual = max(best_root_dual, d_val)
                    _update_snapshot_in_budget(t_abs, sol_x=None, p_val=p_val, d_val=d_val)
                    if math.isfinite(p_val) and abs(p_val) < 1e18:
                        if not math.isfinite(t_first_incumbent):
                            t_first_incumbent = t_now
                        if p_val < best_seen_primal - 1e-9:
                            best_seen_primal = p_val
                            incumbent_events.append((t_now, p_val))
                    eff_p = (
                        snapshot.primal_val
                        if (snapshot.primal_x is not None and math.isfinite(snapshot.primal_val))
                        else p_val
                    )
                    eff_d = snapshot.dual_bound if math.isfinite(snapshot.dual_bound) else d_val
                    _update_gap_thresholds(t_now, t_abs, eff_p, eff_d)
                except Exception:
                    callback_error_count += 1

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

            # P1-C: Final remaining budget deduction AFTER callback registration, RIGHT BEFORE h.run()!
            if math.isfinite(eff_deadline):
                rem_before_run = float(eff_deadline - time.perf_counter())
                if rem_before_run <= 0.005:
                    skipped_before_run = True
                    h.setOptionValue("log_file", "")
                else:
                    solver_tl_passed = float(rem_before_run)
                    h.setOptionValue("time_limit", solver_tl_passed)

            if not skipped_before_run:
                t_run0 = time.perf_counter()
                run_st = h.run()
                t_run_end_abs = time.perf_counter()
                solver_run_sec = t_run_end_abs - t_run0
                terminated_within_deadline = bool(
                    (not math.isfinite(eff_deadline)) or (t_run_end_abs <= eff_deadline)
                )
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

    if skipped_before_run:
        return _make_deadline_skipped_result(
            build_sec_val=build_sec,
            warmstart_prep_sec_val=warmstart_prep_sec,
            rem_sec_val=rem_before_run,
            ws_attempted=warmstart_attempted,
            api_ok=api_call_ok,
            api_status=api_return_status,
            cand_feas=candidate_feasible,
            cand_f_res=cand_feas_res,
            cand_i_res=cand_int_res,
        )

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
        raw_status_str = "optimal"
    elif model_status == highspy.HighsModelStatus.kTimeLimit:
        raw_status_str = "time_limit"
    elif model_status == highspy.HighsModelStatus.kInfeasible:
        raw_status_str = "infeasible"
    else:
        raw_status_str = "unknown" if run_st == highspy.HighsStatus.kOk else "unknown"

    assert sol_out is not None and info is not None
    raw_has_primal = bool(
        sol_out.value_valid
        and len(sol_out.col_value) >= 2 * instance.n_fac
        and raw_status_str != "infeasible"
    )

    raw_primal_x: Optional[np.ndarray] = None
    raw_primal_val: float = math.inf
    raw_dual_bd: float = (
        math.inf
        if raw_status_str == "infeasible"
        else float(getattr(info, "mip_dual_bound", -math.inf))
    )
    raw_subject_hash: Optional[str] = None
    raw_mip_gap: float = math.inf
    raw_feas_res: float = math.inf
    raw_int_res: float = math.inf
    raw_domain_subject_ok: bool = False

    if raw_has_primal:
        full_col = np.asarray(sol_out.col_value, dtype=np.float64)
        raw_primal_x = full_col[: 2 * instance.n_fac].copy()
        raw_subject_hash = exact_vector_hash(raw_primal_x)
        raw_primal_val = float(info.objective_function_value)
        raw_dual_bd = float(info.mip_dual_bound)
        info_gap = float(info.mip_gap)
        if not np.isfinite(info_gap):
            denom = max(abs(raw_primal_val), 1e-12)
            raw_mip_gap = (
                abs(raw_primal_val - raw_dual_bd) / denom
                if (math.isfinite(raw_dual_bd) and abs(raw_dual_bd) < 1e18)
                else math.inf
            )
        else:
            raw_mip_gap = info_gap
        f_res_1, i_res_1 = check_first_stage_residuals(instance, raw_primal_x)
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
        raw_feas_res = max(f_res_1, max(0.0, h_infeas))
        raw_int_res = max(i_res_1, max(0.0, h_int))
        cut_ok_final = (
            bool(cut_constraints.contains(raw_primal_x, tol=1e-6))
            if isinstance(cut_constraints, CutDomain)
            else _check_cut_satisfaction(raw_primal_x, cut_spec, tol=1e-6)
        )
        raw_domain_subject_ok = bool(
            math.isfinite(raw_primal_val)
            and math.isfinite(raw_feas_res)
            and math.isfinite(raw_int_res)
            and raw_feas_res <= 1e-6
            and raw_int_res <= 1e-6
            and cut_ok_final
        )

    if terminated_within_deadline:
        status_str = raw_status_str
        has_primal = raw_has_primal
        primal_x = raw_primal_x
        primal_val = raw_primal_val
        feas_res = raw_feas_res
        int_res = raw_int_res
        domain_subject_ok = raw_domain_subject_ok
        mip_gap = raw_mip_gap

        if raw_status_str == "infeasible":
            dual_bd = math.inf
            primal_within_deadline = False
            primal_t_available_mono = None
            dual_t_available_mono = float(t_run_end_abs)
            in_budget_proven_optimal = False
        else:
            if math.isfinite(raw_dual_bd) and abs(raw_dual_bd) < 1e18:
                if (
                    snapshot.dual_t_available_monotonic is not None
                    and raw_dual_bd <= snapshot.dual_bound + 1e-12
                ):
                    dual_bd = float(max(raw_dual_bd, snapshot.dual_bound))
                    dual_t_available_mono = float(snapshot.dual_t_available_monotonic)
                else:
                    dual_bd = float(raw_dual_bd)
                    dual_t_available_mono = float(t_run_end_abs)
            elif math.isfinite(snapshot.dual_bound) and abs(snapshot.dual_bound) < 1e18:
                dual_bd = float(snapshot.dual_bound)
                dual_t_available_mono = snapshot.dual_t_available_monotonic
            else:
                dual_bd = -math.inf
                dual_t_available_mono = None

            if has_primal and domain_subject_ok and primal_x is not None:
                primal_within_deadline = True
                if (
                    snapshot.primal_x is not None
                    and np.array_equal(primal_x, snapshot.primal_x)
                    and abs(primal_val - snapshot.primal_val) <= 1e-9
                    and snapshot.primal_t_available_monotonic is not None
                ):
                    primal_t_available_mono = float(snapshot.primal_t_available_monotonic)
                else:
                    primal_t_available_mono = float(t_run_end_abs)
                if not math.isfinite(t_first_incumbent):
                    t_first_incumbent = solver_run_sec
                if primal_val < best_seen_primal - 1e-9:
                    incumbent_events.append((solver_run_sec, primal_val))
                _update_gap_thresholds(solver_run_sec, t_run_end_abs, primal_val, dual_bd)
                in_budget_proven_optimal = bool(
                    status_str == "optimal" or snapshot.in_budget_proven_optimal
                )
            else:
                primal_within_deadline = False
                primal_t_available_mono = None
                in_budget_proven_optimal = False
    else:
        # R5-1: Strict atomic rollback to S_{<=D} whenever t_run_end_abs > eff_deadline!
        # Quarantine raw late terminal state exclusively in telemetry["late_post_deadline_audit"].
        late_post_deadline_audit = {
            "status": raw_status_str,
            "primal_val": (
                float(raw_primal_val)
                if (raw_has_primal and math.isfinite(raw_primal_val))
                else None
            ),
            "dual_bd": (
                float(raw_dual_bd)
                if (math.isfinite(raw_dual_bd) and abs(raw_dual_bd) < 1e18)
                else None
            ),
            "subject_hash": raw_subject_hash,
            "t_run_end_abs": float(t_run_end_abs),
            "eff_deadline": float(eff_deadline) if math.isfinite(eff_deadline) else None,
        }
        late_primal_differs = bool(
            raw_has_primal
            and math.isfinite(raw_primal_val)
            and (
                snapshot.primal_x is None
                or raw_subject_hash != snapshot.subject_hash
                or raw_primal_val < snapshot.primal_val - 1e-9
            )
        )
        late_dual_differs = bool(
            math.isfinite(raw_dual_bd)
            and abs(raw_dual_bd) < 1e18
            and raw_dual_bd > snapshot.dual_bound + 1e-9
        )
        late_status_differs = bool(
            raw_status_str in ("optimal", "infeasible")
            and not snapshot.in_budget_proven_optimal
        )
        if late_primal_differs or late_dual_differs or late_status_differs:
            post_deadline_events_censored += 1

        # 1. UNCONDITIONALLY restore primal_x, primal_val, subject_hash from S_{<=D}
        if (
            snapshot.primal_x is not None
            and math.isfinite(snapshot.primal_val)
            and snapshot.domain_subject_ok
        ):
            primal_x = snapshot.primal_x.copy()
            primal_val = float(snapshot.primal_val)
            feas_res = float(snapshot.feas_res)
            int_res = float(snapshot.int_res)
            has_primal = True
            domain_subject_ok = True
            primal_within_deadline = True
            primal_t_available_mono = snapshot.primal_t_available_monotonic
        else:
            primal_x = None
            primal_val = math.inf
            feas_res = math.inf
            int_res = math.inf
            has_primal = False
            domain_subject_ok = False
            primal_within_deadline = False
            primal_t_available_mono = None

        # 2. UNCONDITIONALLY restore dual_bd ONLY from best_in_budget_dual (-math.inf if none <= D)
        if math.isfinite(snapshot.dual_bound) and abs(snapshot.dual_bound) < 1e18:
            dual_bd = float(snapshot.dual_bound)
            dual_t_available_mono = snapshot.dual_t_available_monotonic
        else:
            dual_bd = -math.inf
            dual_t_available_mono = None

        # 3. Recompute mip_gap strictly from the restored in-budget (primal_val, dual_bd) pair
        if (
            has_primal
            and math.isfinite(primal_val)
            and math.isfinite(dual_bd)
            and abs(dual_bd) < 1e18
        ):
            mip_gap = max(0.0, (primal_val - dual_bd) / max(abs(primal_val), 1e-12))
        else:
            mip_gap = math.inf

        # 4. NEVER expose status="optimal" unless in_budget_proven_optimal was established <= D
        in_budget_proven_optimal = bool(
            snapshot.in_budget_proven_optimal
            and has_primal
            and domain_subject_ok
            and math.isfinite(mip_gap)
            and mip_gap <= float(mip_rel_gap) + 1e-12
        )
        status_str = "optimal" if in_budget_proven_optimal else "time_limit"

        # Keep incumbent_events strictly consistent with restored S_{<=D}
        if has_primal and math.isfinite(primal_val):
            incumbent_events = [
                (ev_t, ev_u) for ev_t, ev_u in incumbent_events if ev_u >= primal_val - 1e-9
            ]
        else:
            incumbent_events = []
            t_first_incumbent = math.inf

    actual_gap = (
        max(0.0, (primal_val - dual_bd) / max(abs(primal_val), 1e-12))
        if (
            has_primal
            and math.isfinite(primal_val)
            and math.isfinite(dual_bd)
            and abs(dual_bd) < 1e18
        )
        else math.inf
    )

    if not (
        domain_subject_ok
        and has_primal
        and math.isfinite(primal_val)
        and math.isfinite(dual_bd)
        and abs(dual_bd) < 1e18
        and dual_bd >= 0.0
        and stat_valid_spec
        and primal_val <= stat_ratio * dual_bd + 1e-12
    ):
        t_cert_stat_target = math.inf
        t_cert_stat_target_mono = None

    if not (
        (not is_rest)
        and domain_subject_ok
        and has_primal
        and math.isfinite(primal_val)
        and math.isfinite(dual_bd)
        and abs(dual_bd) < 1e18
        and dual_bd >= 0.0
        and primal_val <= 1.02 * dual_bd + 1e-12
    ):
        t_cert_global_2pct = math.inf
        t_cert_global_2pct_mono = None

    delivered_stat_within_deadline = bool(
        domain_subject_ok
        and math.isfinite(t_cert_stat_target)
        and t_cert_stat_target_mono is not None
        and ((not math.isfinite(eff_deadline)) or (t_cert_stat_target_mono <= eff_deadline))
    )
    delivered_global_2pct_within_deadline = bool(
        (not is_rest)
        and domain_subject_ok
        and math.isfinite(t_cert_global_2pct)
        and t_cert_global_2pct_mono is not None
        and ((not math.isfinite(eff_deadline)) or (t_cert_global_2pct_mono <= eff_deadline))
    )

    if (
        primal_x is not None
        and primal_within_deadline
        and domain_subject_ok
        and not any(np.array_equal(primal_x, x) for x in incumbent_pool)
    ):
        incumbent_pool.append(primal_x.copy())

    if terminated_within_deadline:
        log_root_db = _parse_root_bound_from_log(log_text)
        if log_root_db is not None:
            best_root_dual = (
                max(best_root_dual, log_root_db) if math.isfinite(best_root_dual) else log_root_db
            )
    root_bound_gap_to_final_incumbent = (
        max(0.0, (primal_val - best_root_dual) / max(abs(primal_val), 1e-12))
        if (math.isfinite(primal_val) and math.isfinite(best_root_dual))
        else math.inf
    )

    # Measure FULL actual wall-clock AFTER log cleanup (P1-C)
    observed_wall_sec = time.perf_counter() - t0
    total_wall_sec = observed_wall_sec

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

    in_budget_subject_hash = (
        exact_vector_hash(primal_x) if (primal_x is not None and primal_within_deadline) else None
    )
    snap_avail_times = [
        t for t in (primal_t_available_mono, dual_t_available_mono) if t is not None
    ]
    snapshot_t_available_mono = max(snap_avail_times) if snap_avail_times else None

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
        is_restricted_domain=is_rest,
    )

    telemetry: Dict[str, Any] = {
        "callback_registered_ok": bool(cb_imp_ok and cb_log_ok),
        "callback_error_count": int(callback_error_count),
        "mip_node_count": mip_nodes,
        "build_sec": build_sec,
        "warmstart_prep_sec": warmstart_prep_sec,
        "solver_run_sec": solver_run_sec,
        "total_wall_sec": total_wall_sec,
        "observed_wall_sec": observed_wall_sec,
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
        "is_restricted_domain": is_rest,
        # P1-B certificate delivery telemetry
        "actual_gap": actual_gap,
        "achieved_primal_U": primal_val,
        "achieved_dual_L": dual_bd,
        "bound_scope": bound_scope,
        "region_epoch": int(region_epoch),
        "r_cut": rc_f,
        "r_target": rt_f,
        "stat_gap_threshold": stat_gap_threshold,
        "t_cert_stat_target": t_cert_stat_target,
        "t_cert_global_2pct": t_cert_global_2pct,
        "t_cert_stat_target_monotonic": t_cert_stat_target_mono,
        "t_cert_global_2pct_monotonic": t_cert_global_2pct_mono,
        "delivered_stat_within_deadline": delivered_stat_within_deadline,
        "delivered_global_2pct_within_deadline": delivered_global_2pct_within_deadline,
        "domain_subject_ok": domain_subject_ok,
        # P1-C / R5-1 deadline & atomic in-budget snapshot telemetry
        "failure_reason": None,
        "skipped_run_before_solve": False,
        "remaining_budget_before_run_sec": max(0.0, float(rem_before_run)),
        "solver_time_limit_passed_sec": solver_tl_passed,
        "post_deadline_events_censored_count": int(post_deadline_events_censored),
        "terminated_within_deadline": terminated_within_deadline,
        "primal_within_deadline": bool(primal_within_deadline),
        "primal_t_available_monotonic": primal_t_available_mono,
        "dual_t_available_monotonic": dual_t_available_mono,
        "in_budget_subject_hash": in_budget_subject_hash,
        "in_budget_proven_optimal": bool(in_budget_proven_optimal),
        "in_budget_state_snapshot": {
            "primal_value": primal_val,
            "dual_bound": dual_bd,
            "mip_gap": mip_gap,
            "proof_status": status_str,
            "t_available_monotonic": snapshot_t_available_mono,
            "primal_t_available_monotonic": primal_t_available_mono,
            "dual_t_available_monotonic": dual_t_available_mono,
            "region_epoch": int(region_epoch),
            "subject_hash": in_budget_subject_hash,
        },
        "late_post_deadline_audit": late_post_deadline_audit,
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


# ---------------------------------------------------------------------------
# P1-1: True CRN Shared Proposal Stream Indexed by (target_id, model_id, replicate, proposal_index)
# ---------------------------------------------------------------------------

def exact_vector_hash(vec: Optional[np.ndarray]) -> Optional[str]:
    """Compute exact IEEE-754 float64 SHA-256 digest (canonicalizing only -0.0 -> +0.0)."""
    if vec is None:
        return None
    arr = np.ascontiguousarray(np.asarray(vec, dtype=np.float64).ravel())
    if not np.all(np.isfinite(arr)):
        return None
    canon = np.ascontiguousarray(np.where(arr == 0.0, 0.0, arr), dtype=np.float64)
    return hashlib.sha256(canon.tobytes()).hexdigest()[:16]


def _crn_proposal_seed(
    target_id: str,
    model_id: str,
    replicate: int,
    proposal_index: int,
    salt: str = "bmp_crn_stream_v1",
) -> int:
    key = f"{salt}|{target_id}|{model_id}|rep{int(replicate)}|p{int(proposal_index)}"
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


class SharedCRNProposalStream:
    """Batch-size-invariant CRN raw proposal stream indexed by (target_id, model_id, replicate, idx).

    Implements GPT-6 Pro Round-3 P1-1:
    - Each raw proposal `p_idx` is drawn independently from its canonical seed
      `(salt, target_id, model_id, replicate, p_idx)` via `model.sample(ctx, n=1, mode="base")`.
    - Consequently, Full-Domain (`batch=16`) and Bi/Rejection (`batch=64`) consume the
      EXACT same prefix of raw proposals (`16/16` exact bit-identity when all are accepted).
    - Records canonical `proposal_id`, `raw_candidate_hash`, and metered per-proposal gen time.
    """

    def __init__(
        self,
        model_obj: Any,
        context: StructuredContext,
        *,
        target_id: str,
        model_id: str,
        replicate: int = 0,
        salt: str = "bmp_crn_stream_v1",
    ) -> None:
        self.model_obj = model_obj
        self.context = context
        self.target_id = str(target_id)
        self.model_id = str(model_id)
        self.replicate = int(replicate)
        self.salt = str(salt)
        self._cache: Dict[int, Dict[str, Any]] = {}

    def proposal_id(self, proposal_index: int) -> str:
        return f"{self.target_id}|{self.model_id}|rep{self.replicate}|p{int(proposal_index):05d}"

    def get_proposal(self, proposal_index: int) -> Dict[str, Any]:
        idx = int(proposal_index)
        if idx < 0:
            raise ValueError(f"proposal_index must be >= 0, got {idx}")
        if idx not in self._cache:
            rng_i = make_rng(
                _crn_proposal_seed(
                    self.target_id, self.model_id, self.replicate, idx, salt=self.salt
                )
            )
            t0 = time.perf_counter()
            sr = self.model_obj.sample(
                self.context, n=1, rng=rng_i, cut_domain=None, mode="base"
            )
            gen_sec = time.perf_counter() - t0
            raw_x = np.asarray(sr.samples[0], dtype=np.float64).ravel().copy()
            self._cache[idx] = {
                "proposal_index": idx,
                "proposal_id": self.proposal_id(idx),
                "raw_x": raw_x,
                "raw_candidate_hash": exact_vector_hash(raw_x),
                "gen_sec": float(max(gen_sec, float(sr.wall_sec))),
            }
        return self._cache[idx]

    def draw_slice(self, start_idx: int, count: int) -> List[Dict[str, Any]]:
        return [self.get_proposal(start_idx + offset) for offset in range(int(count))]

    def consume_base(
        self,
        n: int,
        *,
        batch_size: Optional[int] = None,
        deadline_monotonic: Optional[float] = None,
    ) -> SampleResult:
        """Consume proposals 0..n-1 from the shared CRN stream (independent of batch_size)."""
        if n <= 0:
            raise ValueError(f"n must be >= 1, got {n}")
        _ = batch_size
        t_obs0 = time.perf_counter()
        items: List[Dict[str, Any]] = []
        deadline_hit = False
        for offset in range(int(n)):
            if deadline_monotonic is not None and time.perf_counter() >= float(deadline_monotonic):
                deadline_hit = True
                break
            items.append(self.get_proposal(offset))
        obs_wall = time.perf_counter() - t_obs0
        samples = (
            np.stack([it["raw_x"].copy() for it in items], axis=0)
            if items
            else np.zeros((0, self.context.dim), dtype=np.float64)
        )
        gen_wall = float(sum(it["gen_sec"] for it in items))
        return SampleResult(
            samples=samples,
            sampling_semantics=SamplingSemantics.BASE_GENERATOR,
            wall_sec=gen_wall,
            accepted_ratio=1.0,
            metadata={
                "strategy": "shared_crn_base",
                "target_id": self.target_id,
                "model_id": self.model_id,
                "replicate": self.replicate,
                "generation_sec": gen_wall,
                "observed_wall_sec": obs_wall,
                "deadline_exhausted": deadline_hit,
                "proposal_indices": [int(it["proposal_index"]) for it in items],
                "proposal_ids": [str(it["proposal_id"]) for it in items],
                "raw_candidate_hashes": [str(it["raw_candidate_hash"]) for it in items],
                "per_proposal_gen_sec": [float(it["gen_sec"]) for it in items],
                "effective_cost_per_returned_sample": gen_wall / float(max(1, len(items))),
            },
        )

    def consume_rejection(
        self,
        cut_domain: CutDomain,
        n: int,
        *,
        batch_size: int = 64,
        max_rejection_factor: int = 64,
        accept_fn: Optional[Callable[[np.ndarray], bool]] = None,
        repair_fn: Optional[Callable[[StructuredContext, np.ndarray, float], Any]] = None,
        repair_budget: float = 1.0,
        deadline_monotonic: Optional[float] = None,
    ) -> SampleResult:
        """Rejection-filter the EXACT same shared CRN stream in chunks of `batch_size` (P1-1).

        If all proposals in 0..n-1 are accepted, returns the EXACT same `n` rows, `proposal_id`s,
        and `raw_candidate_hash`es as `consume_base(n)` regardless of `batch_size`.
        """
        if n <= 0:
            raise ValueError(f"n must be >= 1, got {n}")
        t_obs0 = time.perf_counter()
        check_fn = accept_fn if accept_fn is not None else (lambda x: bool(cut_domain.contains(x)))

        max_draws = max(n, n * int(max_rejection_factor))
        eff_batch = max(1, min(int(batch_size), max_draws))

        accepted_rows: List[np.ndarray] = []
        accepted_ids: List[str] = []
        accepted_hashes: List[str] = []
        accepted_indices: List[int] = []
        examined_until_n = 0
        total_batch_accepted = 0
        total_batch_drawn = 0
        total_gen_sec = 0.0
        cursor = 0
        deadline_hit = False

        while len(accepted_rows) < n and total_batch_drawn < max_draws:
            if deadline_monotonic is not None and time.perf_counter() >= float(deadline_monotonic):
                deadline_hit = True
                break
            k_draw = min(eff_batch, max_draws - total_batch_drawn)
            batch_items = self.draw_slice(cursor, k_draw)
            cursor += k_draw
            total_batch_drawn += k_draw
            for item in batch_items:
                total_gen_sec += float(item["gen_sec"])
                if len(accepted_rows) < n:
                    examined_until_n += 1
                if check_fn(item["raw_x"]):
                    total_batch_accepted += 1
                    if len(accepted_rows) < n:
                        accepted_rows.append(item["raw_x"].copy())
                        accepted_ids.append(str(item["proposal_id"]))
                        accepted_hashes.append(str(item["raw_candidate_hash"]))
                        accepted_indices.append(int(item["proposal_index"]))

        acc_ratio = float(total_batch_accepted) / float(max(total_batch_drawn, 1))
        haldane_rho = (
            float(len(accepted_rows) - 1) / float(examined_until_n - 1)
            if (len(accepted_rows) >= n and n >= 2 and examined_until_n >= 2)
            else None
        )

        if len(accepted_rows) == n or deadline_hit:
            obs_wall = time.perf_counter() - t_obs0
            samples = (
                np.stack(accepted_rows, axis=0)
                if accepted_rows
                else np.zeros((0, self.context.dim), dtype=np.float64)
            )
            return SampleResult(
                samples=samples,
                sampling_semantics=SamplingSemantics.EXACT_CONDITIONAL_REJECTION,
                wall_sec=total_gen_sec,
                accepted_ratio=acc_ratio,
                metadata={
                    "strategy": "shared_crn_rejection",
                    "target_id": self.target_id,
                    "model_id": self.model_id,
                    "replicate": self.replicate,
                    "batch_size": eff_batch,
                    "requested_n": int(n),
                    "accepted_count": int(len(accepted_rows)),
                    "examined_until_n": int(examined_until_n),
                    "total_batch_accepted": int(total_batch_accepted),
                    "total_batch_drawn": int(total_batch_drawn),
                    "haldane_rho_hat": haldane_rho,
                    "haldane_condition": "conditional_on_non_truncated_completion",
                    "empirical_run_acceptance_ratio": acc_ratio,
                    "rejection_exhausted": bool(deadline_hit and len(accepted_rows) < n),
                    "deadline_exhausted": deadline_hit,
                    "generation_sec": total_gen_sec,
                    "observed_wall_sec": obs_wall,
                    "projection_sec": 0.0,
                    "repair_sec": 0.0,
                    "n_failed_projections": 0,
                    "all_in_domain": True,
                    "proposal_indices": accepted_indices,
                    "proposal_ids": accepted_ids,
                    "raw_candidate_hashes": accepted_hashes,
                    "effective_cost_per_returned_sample": total_gen_sec / float(max(1, len(accepted_rows))),
                },
            )

        # Honest fallback when rejection budget is exhausted: pull next proposals & project/repair
        need = n - len(accepted_rows)
        fb_items = self.draw_slice(cursor, need)
        proj_sec = 0.0
        rep_sec = 0.0
        used_repair = False
        fallback_rows: List[np.ndarray] = []
        fallback_receipts: List[Dict[str, Any]] = []
        for item in fb_items:
            if deadline_monotonic is not None and time.perf_counter() >= float(deadline_monotonic):
                deadline_hit = True
                break
            total_gen_sec += float(item["gen_sec"])
            pr = cut_domain.project_continuous(item["raw_x"])
            proj_sec += float(pr.wall_sec)
            cur = pr.x_proj
            if self.context.d_bin > 0 or not cut_domain.contains(cur):
                rr = cut_domain.repair_discrete(cur, budget=repair_budget)
                rep_sec += float(rr.wall_sec)
                cur = rr.solution
                used_repair = True
            if repair_fn is not None:
                r2 = repair_fn(self.context, cur, repair_budget)
                rep_sec += float(r2.wall_sec)
                cur = r2.solution
                used_repair = True
            in_dom = bool(check_fn(cur))
            fallback_receipts.append(
                {
                    "status": pr.status,
                    "residual": float(pr.residual),
                    "iterations": int(pr.iterations),
                    "in_domain": in_dom,
                }
            )
            fallback_rows.append(cur)
            accepted_ids.append(str(item["proposal_id"]))
            accepted_hashes.append(str(item["raw_candidate_hash"]))
            accepted_indices.append(int(item["proposal_index"]))

        all_rows = accepted_rows + fallback_rows
        obs_wall = time.perf_counter() - t_obs0
        samples = (
            np.stack(all_rows, axis=0)
            if all_rows
            else np.zeros((0, self.context.dim), dtype=np.float64)
        )
        total_wall = total_gen_sec + proj_sec + rep_sec
        sem = (
            SamplingSemantics.REPAIRED_PUSHFORWARD
            if used_repair
            else SamplingSemantics.PROJECTED_PUSHFORWARD
        )
        n_failed_proj = sum(
            1
            for rec in fallback_receipts
            if rec["status"] in ("failed", "max_iter") or not rec["in_domain"]
        )
        return SampleResult(
            samples=samples,
            sampling_semantics=sem,
            wall_sec=total_wall,
            accepted_ratio=acc_ratio,
            metadata={
                "strategy": "shared_crn_rejection_fallback",
                "target_id": self.target_id,
                "model_id": self.model_id,
                "replicate": self.replicate,
                "batch_size": eff_batch,
                "requested_n": int(n),
                "accepted_count": int(len(accepted_rows)),
                "examined_until_n": int(examined_until_n),
                "total_batch_accepted": int(total_batch_accepted),
                "total_batch_drawn": int(total_batch_drawn),
                "haldane_rho_hat": haldane_rho,
                "haldane_condition": "conditional_on_non_truncated_completion",
                "empirical_run_acceptance_ratio": acc_ratio,
                "rejection_exhausted": True,
                "deadline_exhausted": deadline_hit,
                "generation_sec": total_gen_sec,
                "observed_wall_sec": obs_wall,
                "projection_sec": proj_sec,
                "repair_sec": rep_sec,
                "projection_receipts": fallback_receipts,
                "n_failed_projections": int(n_failed_proj),
                "all_in_domain": bool(all(r["in_domain"] for r in fallback_receipts)),
                "proposal_indices": accepted_indices,
                "proposal_ids": accepted_ids,
                "raw_candidate_hashes": accepted_hashes,
                "effective_cost_per_returned_sample": total_wall / float(max(1, len(all_rows))),
            },
        )


# ---------------------------------------------------------------------------
# Round-4 J/Y/YA Manifest, Train-Fold OOF Scale Freezing & Binary-Aggregate Witness Suite
# ---------------------------------------------------------------------------

def build_ya_trial_manifest(
    *,
    n_primary_cal: int = 60,
    n_primary_dev: int = 8,
    n_mixed_cal: int = 25,
    n_mixed_dev: int = 8,
    n_fac: int = 24,
    n_cust: int = 48,
    n_scen: int = 32,
    n_regions: int = 6,
) -> List[Dict[str, Any]]:
    """Build fresh disjoint Round-4 J/Y/YA trial manifest (`101` instances by default).

    Strictly verifies 100% seed disjointness from Pilot-48, Sweep-18, AND Phase 1A v1!
    """
    prior_seeds = (
        {int(r["seed"]) for r in build_pilot_48_manifest()}
        | {int(r["seed"]) for r in build_exp_sweep_18_manifest()}
        | {int(r["seed"]) for r in build_phase1a_tracka_manifest()}
    )

    manifest: List[Dict[str, Any]] = []
    idx = 0

    def _append(
        *,
        role: str,
        family_id: str,
        prefix: str,
        count: int,
        base_seed: int,
        expansion_cap_ratio: float,
        lambda_E: float,
    ) -> None:
        nonlocal idx
        for local_i in range(count):
            seed = int(base_seed + local_i)
            if seed in prior_seeds:
                raise ValueError(
                    f"YA trial seed {seed} ({role}) overlaps prior Pilot-48 / Sweep-18 / Phase 1A v1!"
                )
            manifest.append(
                {
                    "stage1_index": idx,
                    "role": role,
                    "role_index": local_i,
                    "family_id": family_id,
                    "instance_id": f"{prefix}_{local_i:03d}",
                    "seed": seed,
                    "gamma": 1.35,
                    "lambda_F": 2.5,
                    "xi": 0.03,
                    "expansion_cap_ratio": float(expansion_cap_ratio),
                    "lambda_E": float(lambda_E),
                    "demand_multiplier": 1.0,
                    "n_fac": int(n_fac),
                    "n_cust": int(n_cust),
                    "n_scen": int(n_scen),
                    "n_regions": int(n_regions),
                }
            )
            idx += 1

    _append(
        role="ya_primary_cal",
        family_id="F_primary",
        prefix="ya_prim_cal",
        count=n_primary_cal,
        base_seed=YA_TRIAL_PRIMARY_CAL_BASE_SEED,
        expansion_cap_ratio=0.20,
        lambda_E=1.0,
    )
    _append(
        role="ya_primary_dev",
        family_id="F_primary",
        prefix="ya_prim_dev",
        count=n_primary_dev,
        base_seed=YA_TRIAL_PRIMARY_DEV_BASE_SEED,
        expansion_cap_ratio=0.20,
        lambda_E=1.0,
    )
    _append(
        role="ya_mixed_cal",
        family_id="F_mixed",
        prefix="ya_mix_cal",
        count=n_mixed_cal,
        base_seed=YA_TRIAL_MIXED_CAL_BASE_SEED,
        expansion_cap_ratio=0.40,
        lambda_E=2.5,
    )
    _append(
        role="ya_mixed_dev",
        family_id="F_mixed",
        prefix="ya_mix_dev",
        count=n_mixed_dev,
        base_seed=YA_TRIAL_MIXED_DEV_BASE_SEED,
        expansion_cap_ratio=0.40,
        lambda_E=2.5,
    )

    seeds = [m["seed"] for m in manifest]
    if len(set(seeds)) != len(seeds):
        raise AssertionError("Duplicate seed detected inside YA trial manifest!")
    return manifest


def freeze_binary_aggregate_scales_on_train_fold(
    train_instances: Sequence[TrackACFLPInstance],
    train_contexts: Sequence[StructuredContext],
    train_solutions: Sequence[np.ndarray],
    *,
    ridge_alpha: float = 1.0,
    max_rank: int = 8,
    min_std: float = 0.03,
    tail_quantile: float = 0.90,
    s_ind_floor: float = 0.15,
    s_pair_floor: float = 0.15,
    s_total_floor: float = 0.50,
) -> Dict[str, Any]:
    """Freeze YA single-witness joint scales (s_ind, s_pair, s_total) strictly on train OOF.

    Uses public facility coordinate greedy nearest-neighbor pairs P(C_i) for each training
    instance. Zero calibration or target tasks are ever accessed (Theorem 1' exchangeability).
    """
    t0 = time.perf_counter()
    n = len(train_contexts)
    if n != len(train_solutions) or n != len(train_instances) or n < 2:
        raise ValueError(f"Need at least 2 training tasks for YA OOF scale freezing, got {n}")

    n_folds = n if n <= 10 else 5
    fold_ids = np.arange(n) % n_folds

    s_ind_oof: List[float] = []
    s_pair_oof: List[float] = []
    s_total_oof: List[float] = []
    for fold in range(n_folds):
        tr_idx = [i for i in range(n) if fold_ids[i] != fold]
        va_idx = [i for i in range(n) if fold_ids[i] == fold]
        m = L1ParametricLaw(max_rank=max_rank, ridge_alpha=ridge_alpha, min_std=min_std)
        m.fit([train_contexts[i] for i in tr_idx], [train_solutions[i] for i in tr_idx])
        for vi in va_idx:
            ctx = train_contexts[vi]
            inst = train_instances[vi]
            x = np.asarray(train_solutions[vi], dtype=np.float64).ravel()
            st = m.predict_marginal_stats(ctx)
            pairs_i = derive_public_facility_pairs(facility_coords=inst.facility_coords)
            comps = compute_binary_aggregate_score_components(
                x[ctx.bin_indices],
                st["bin_prob"],
                pairs=pairs_i,
                include_total=True,
            )
            s_ind_oof.append(float(comps["raw_s_ind"]))
            s_pair_oof.append(float(comps["raw_s_pair"]))
            s_total_oof.append(float(comps["raw_s_total"]))

    ind_arr = np.asarray(s_ind_oof, dtype=np.float64)
    pair_arr = np.asarray(s_pair_oof, dtype=np.float64)
    tot_arr = np.asarray(s_total_oof, dtype=np.float64)

    s_ind = float(max(float(np.quantile(ind_arr, tail_quantile)), float(s_ind_floor)))
    s_pair = float(max(float(np.quantile(pair_arr, tail_quantile)), float(s_pair_floor)))
    s_total = float(max(float(np.quantile(tot_arr, tail_quantile)), float(s_total_floor)))
    wall = time.perf_counter() - t0
    return {
        "s_ind": s_ind,
        "s_pair": s_pair,
        "s_total": s_total,
        "n_train": int(n),
        "n_folds": int(n_folds),
        "tail_quantile": float(tail_quantile),
        "floors": {"s_ind": s_ind_floor, "s_pair": s_pair_floor, "s_total": s_total_floor},
        "oof_s_ind_median": float(np.median(ind_arr)),
        "oof_s_ind_q90": float(np.quantile(ind_arr, 0.90)),
        "oof_s_ind_max": float(np.max(ind_arr)),
        "oof_s_pair_median": float(np.median(pair_arr)),
        "oof_s_pair_q90": float(np.quantile(pair_arr, 0.90)),
        "oof_s_pair_max": float(np.max(pair_arr)),
        "oof_s_total_median": float(np.median(tot_arr)),
        "oof_s_total_q90": float(np.quantile(tot_arr, 0.90)),
        "oof_s_total_max": float(np.max(tot_arr)),
        "wall_sec": wall,
    }


def find_binary_aggregate_witness(
    instance: TrackACFLPInstance,
    truth_record: TruthRecord,
    score_spec: Dict[str, Any],
    *,
    relative_gap_r: float = 0.02,
    time_limit: float = 2.0,
    incumbent_pool: Optional[List[np.ndarray]] = None,
    run_score_mip: bool = True,
) -> Dict[str, Any]:
    """P0-1 compliant witness finder for Y (binary-only) and YA (binary+pair+total) scores.

    Honors ALL P0-1 contracts:
    - Rejects instance/scenario hash mismatches and restricted-domain TruthRecords.
    - Optimizes the EXACT single-witness epigraph score S_Y or S_YA over K_r(C_i) when
      `run_score_mip=True` and `time_limit > 0`.
    - Independently verifies every candidate (short_mip, fallback, pool) via exact LP recourse
      using raw IEEE-754 float64 byte cache and exact subject verification.
    - NEVER returns or substitutes the score-MIP dual bound (`used_score_mip_dual_bound=False`).
    - Meters full build + solve + verification + cleanup wall time in `offline_witness_sec`.
    """
    if (
        truth_record.instance_hash != instance.instance_hash
        or truth_record.scenario_hash != instance.scenario_hash
    ):
        raise ValueError("truth record does not match instance and scenario")
    if truth_record.is_restricted_domain:
        raise ValueError(
            "P0-1 violation prevented: cannot construct K_r from a restricted-domain TruthRecord!"
        )
    if not np.isfinite(relative_gap_r) or float(relative_gap_r) < 0.0:
        raise ValueError("relative_gap_r must be finite and nonnegative")

    t0 = time.perf_counter()
    L_i = float(truth_record.dual_bound)
    U_i = float(truth_record.primal_value)
    if np.isfinite(L_i) and L_i < 0.0:
        raise ValueError("relative_gap_r requires nonnegative lower bound L_i >= 0")

    q_prob = np.asarray(score_spec["bin_pred"], dtype=np.float64).ravel()
    if q_prob.size != instance.n_fac:
        raise ValueError(f"bin_pred length {q_prob.size} != n_fac {instance.n_fac}")
    pairs = [(int(p[0]), int(p[1])) for p in score_spec.get("pairs", ())]
    include_total = bool(score_spec.get("include_total", False))
    s_ind = max(float(score_spec.get("s_ind", 1.0)), 1e-6)
    s_pair = max(float(score_spec.get("s_pair", 1.0)), 1e-6)
    s_total = max(float(score_spec.get("s_total", 1.0)), 1e-6)

    def _eval_y_score(x_vec: np.ndarray) -> float:
        return compute_binary_aggregate_score(
            x_vec[: instance.n_fac],
            q_prob,
            pairs=pairs,
            include_total=include_total,
            s_ind=s_ind,
            s_pair=s_pair,
            s_total=s_total,
        )

    receipt: Dict[str, Any] = {
        "instance_hash": instance.instance_hash,
        "scenario_hash": instance.scenario_hash,
        "full_lower_bound": L_i,
        "relative_gap_r": float(relative_gap_r),
        "pool_size": len(incumbent_pool or []),
        "eligible_pool_size": 0,
        "fallback_score": np.inf,
        "pool_score": np.inf,
        "short_mip_score": np.inf,
        "final_score": np.inf,
        "score_mip_status": "not_run",
        "requested_cap": float(time_limit),
        "witness_hash": None,
        "verification_receipt": None,
    }

    if not np.isfinite(L_i):
        wall = time.perf_counter() - t0
        return {
            **receipt,
            "status": "unknown",
            "witness_valid": False,
            "witness_x": None,
            "witness_objective": np.inf,
            "score_upper_bound": np.inf,
            "used_score_mip_dual_bound": False,
            "offline_witness_sec": wall,
            "cost_ledger": CostBreakdown(wall_sec=wall, offline_witness_sec=wall),
        }

    eff_epsilon = float(relative_gap_r) * L_i
    obj_budget = L_i + eff_epsilon
    lp_safety_margin = 1e-6 if eff_epsilon >= 1e-5 else 0.0
    mip_obj_rhs = obj_budget - lp_safety_margin
    incumbent_proves_nonempty = bool(
        np.isfinite(U_i)
        and np.isfinite(truth_record.feasibility_residual)
        and np.isfinite(truth_record.integrality_residual)
        and truth_record.feasibility_residual <= 1e-6
        and truth_record.integrality_residual <= 1e-6
        and U_i <= obj_budget
    )

    d_first = 2 * instance.n_fac
    candidates_to_check: List[Tuple[str, np.ndarray]] = []
    ran_mip_oracle = False

    if run_score_mip and float(time_limit) > 0.0:
        h, orig_col_cost, _ = _build_extensive_milp(
            instance=instance,
            time_limit=time_limit,
            mip_rel_gap=1e-4,
            cut_spec=None,
            log_path=None,
        )
        n_cols = orig_col_cost.size
        inf = highspy.kHighsInf

        nz_idx = np.flatnonzero(np.abs(orig_col_cost) > 0.0).astype(np.int32)
        h.addRow(-inf, mip_obj_rhs, int(nz_idx.size), nz_idx, orig_col_cost[nz_idx])
        h.changeColsCost(
            n_cols, np.arange(n_cols, dtype=np.int32), np.zeros(n_cols, dtype=np.float64)
        )

        tau_col = n_cols
        h.addVar(0.0, inf)
        h.changeColCost(tau_col, 1.0)

        m = instance.n_fac
        # Individual binary epigraph rows: |y_j - p_j| <= s_ind * tau
        for j in range(m):
            h.addRow(
                -inf,
                float(q_prob[j]),
                2,
                np.array([j, tau_col], dtype=np.int32),
                np.array([1.0, -s_ind]),
            )
            h.addRow(
                -inf,
                float(-q_prob[j]),
                2,
                np.array([j, tau_col], dtype=np.int32),
                np.array([-1.0, -s_ind]),
            )

        # Pair sum epigraph rows: |y_i + y_j - mu_p| <= s_pair * tau
        for i_fac, j_fac in pairs:
            mu_p = float(q_prob[i_fac] + q_prob[j_fac])
            h.addRow(
                -inf,
                mu_p,
                3,
                np.array([i_fac, j_fac, tau_col], dtype=np.int32),
                np.array([1.0, 1.0, -s_pair]),
            )
            h.addRow(
                -inf,
                -mu_p,
                3,
                np.array([i_fac, j_fac, tau_col], dtype=np.int32),
                np.array([-1.0, -1.0, -s_pair]),
            )

        # Total cardinality epigraph rows: |sum_j y_j - mu_T| <= s_total * tau
        if include_total:
            mu_t = float(np.sum(q_prob))
            cols_t = np.append(np.arange(m, dtype=np.int32), np.int32(tau_col))
            vals_pos = np.append(np.ones(m, dtype=np.float64), -s_total)
            vals_neg = np.append(-np.ones(m, dtype=np.float64), -s_total)
            h.addRow(-inf, mu_t, int(cols_t.size), cols_t, vals_pos)
            h.addRow(-inf, -mu_t, int(cols_t.size), cols_t, vals_neg)

        if incumbent_proves_nonempty and truth_record.primal_solution is not None:
            full_inc = _build_warmstart_full_vector(instance, truth_record.primal_solution, True)
            init_tau = _eval_y_score(truth_record.primal_solution)
            full_inc = np.append(full_inc, init_tau)
            ws_sol = highspy.HighsSolution()
            ws_sol.col_value = full_inc.tolist()
            h.setSolution(ws_sol)

        h.run()
        ran_mip_oracle = True
        sol_out = h.getSolution()
        m_status = h.getModelStatus()
        receipt["score_mip_status"] = str(m_status)
        if (
            sol_out.value_valid
            and len(sol_out.col_value) >= d_first
            and m_status != highspy.HighsModelStatus.kInfeasible
        ):
            cand = np.asarray(sol_out.col_value[:d_first], dtype=np.float64)
            cand[: instance.n_fac] = np.round(cand[: instance.n_fac])
            candidates_to_check.append(("short_mip", cand))
    else:
        receipt["score_mip_status"] = "skipped_pool_only"

    if incumbent_proves_nonempty and truth_record.primal_solution is not None:
        candidates_to_check.append(
            ("fallback", np.asarray(truth_record.primal_solution, dtype=np.float64).copy())
        )
    candidates_to_check.extend(
        ("pool", np.asarray(x, dtype=np.float64).copy()) for x in (incumbent_pool or [])
    )

    best_witness: Optional[np.ndarray] = None
    best_score = np.inf
    best_obj = np.inf
    internal_ver_ledger = CostBreakdown()
    verified_cache: Dict[Tuple[Tuple[int, ...], bytes], Tuple[np.ndarray, Any]] = {}

    for candidate_source, cand in candidates_to_check:
        cand_arr = np.ascontiguousarray(cand, dtype=np.float64).ravel()
        if cand_arr.size != d_first or not np.all(np.isfinite(cand_arr)):
            continue
        cand_exact = np.ascontiguousarray(np.where(cand_arr == 0.0, 0.0, cand_arr), dtype=np.float64)
        cand_key = (cand_exact.shape, cand_exact.tobytes())
        cached = verified_cache.get(cand_key)
        if cached is not None and np.array_equal(cached[0], cand_exact):
            ver = cached[1]
        else:
            ver = verify_first_stage_lp_recourse(instance, cand_exact)
            verified_cache[cand_key] = (cand_exact.copy(), ver)
            internal_ver_ledger.add(ver.cost_ledger)
        ver_feas = float(ver.metadata.get("feasibility_residual", np.inf))
        ver_int = float(ver.metadata.get("integrality_residual", np.inf))
        subject_ok = False
        if ver.subject_payload is not None:
            subj = np.asarray(ver.subject_payload, dtype=np.float64).ravel()
            if subj.shape == cand_exact.shape and np.all(np.isfinite(subj)):
                subj_canon = np.where(subj == 0.0, 0.0, subj)
                subject_ok = bool(np.array_equal(subj_canon, cand_exact))
        conservative_obj = float(ver.objective_interval[1]) + (
            1e-7 if eff_epsilon >= 1e-5 else 0.0
        )
        if (
            ver.decision == VerificationDecision.VERIFIED_FEASIBLE
            and subject_ok
            and np.isfinite(ver_feas)
            and np.isfinite(ver_int)
            and ver_feas <= 1e-7
            and ver_int <= 1e-7
            and float(ver.objective_interval[1]) <= obj_budget
            and conservative_obj <= obj_budget
        ):
            sc = _eval_y_score(cand_exact)
            if candidate_source == "pool":
                receipt["eligible_pool_size"] += 1
            score_key = candidate_source + "_score"
            receipt[score_key] = min(receipt[score_key], float(sc))
            if sc < best_score:
                exact_hash = hashlib.sha256(cand_exact.tobytes()).hexdigest()[:16]
                receipt["verification_receipt"] = {
                    "certificate_id": ver.certificate_id,
                    "decision": ver.decision.value,
                    "objective_interval": list(ver.objective_interval),
                    "feasibility_residual": ver_feas,
                    "integrality_residual": ver_int,
                    "subject_hash_exact": exact_hash,
                }
                best_score = sc
                best_witness = cand_exact.copy()
                best_obj = float(ver.objective_interval[1])

    wall = time.perf_counter() - t0
    witness_ledger = CostBreakdown(
        oracle_calls=internal_ver_ledger.oracle_calls + (1 if ran_mip_oracle else 0),
        verification_samples=internal_ver_ledger.verification_samples,
        wall_sec=wall,
        offline_witness_sec=wall,
    )

    if best_witness is None or not np.isfinite(best_score):
        return {
            **receipt,
            "status": "unknown",
            "witness_valid": False,
            "witness_x": None,
            "witness_objective": np.inf,
            "score_upper_bound": np.inf,
            "used_score_mip_dual_bound": False,
            "offline_witness_sec": wall,
            "cost_ledger": witness_ledger,
        }

    receipt["final_score"] = float(best_score)
    receipt["witness_hash"] = exact_vector_hash(best_witness)
    return {
        **receipt,
        "status": "verified_witness",
        "witness_valid": True,
        "witness_x": best_witness,
        "witness_objective": best_obj,
        "score_upper_bound": float(best_score),
        "used_score_mip_dual_bound": False,
        "offline_witness_sec": wall,
        "cost_ledger": witness_ledger,
    }


def run_binary_aggregate_witness_calibration_suite(
    cal_instances: Sequence[TrackACFLPInstance],
    cal_truth_records: Sequence[TruthRecord],
    cal_incumbent_pools: Sequence[List[np.ndarray]],
    cal_score_specs: Sequence[Dict[str, Any]],
    *,
    relative_gap_r: float = 0.02,
    delta_cut: float = 0.05,
    beta_cal: float = 0.05,
    short_mip_time_limit: float = 2.0,
    adaptive_batch_budget_sec: float = 40.0,
    run_uniform: bool = False,
    uniform_batch_budget_sec: float = 120.0,
) -> Dict[str, Any]:
    """Pool-only + Quantile-Adaptive Hybrid (+ optional Uniform) calibration for Y / YA scores."""
    n_cal = len(cal_instances)
    if not (
        len(cal_truth_records) == n_cal
        and len(cal_incumbent_pools) == n_cal
        and len(cal_score_specs) == n_cal
    ):
        raise ValueError("Mismatched calibration list lengths")

    pool_scores = np.full(n_cal, np.inf, dtype=np.float64)
    pool_secs = np.zeros(n_cal, dtype=np.float64)
    pool_eligible_counts: List[int] = []

    for i in range(n_cal):
        res_p = find_binary_aggregate_witness(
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
        pool_eligible_counts.append(int(res_p["eligible_pool_size"]))

    total_pool_sec = float(np.sum(pool_secs))
    short_cache: Dict[int, Dict[str, Any]] = {}

    def _refine_task(task_i: int) -> Dict[str, Any]:
        if task_i not in short_cache:
            res_h = find_binary_aggregate_witness(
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

    adapt_scores = pool_scores.copy()
    adapt_refined: set[int] = set()
    adapt_extra_sec = 0.0
    adapt_improved_count = 0
    adapt_order_trace: List[Dict[str, Any]] = []

    cal_init = calibrate_split_conformal(adapt_scores, delta_cut=delta_cut)
    target_k = cal_init.order_statistic_k
    if target_k is not None:
        while total_pool_sec + adapt_extra_sec < adaptive_batch_budget_sec:
            inf_unrefined = [
                idx for idx in range(n_cal) if np.isposinf(adapt_scores[idx]) and idx not in adapt_refined
            ]
            if inf_unrefined:
                pick = inf_unrefined[0]
                reason = "unknown_inf_task"
            else:
                order = np.argsort(adapt_scores, kind="mergesort")
                pivot = int(order[target_k - 1])
                if pivot in adapt_refined:
                    break
                pick = pivot
                reason = f"rank_k_{target_k}_pivot"

            prev_sc = float(adapt_scores[pick])
            ref = _refine_task(pick)
            adapt_refined.add(pick)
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

    def _summarize(scores_arr: np.ndarray, total_w_sec: float, label: str, extra: Dict[str, Any]) -> Dict[str, Any]:
        c_marg = calibrate_split_conformal(scores_arr, delta_cut=delta_cut)
        c_pac = calibrate_pac_binomial(scores_arr, delta_cut=delta_cut, beta_cal=beta_cal)
        fin = scores_arr[np.isfinite(scores_arr)]

        def _cr(cr: CalibrationResult) -> Dict[str, Any]:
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
            "total_witness_sec": float(total_w_sec),
            "mean_witness_sec_per_task": float(total_w_sec / max(1, n_cal)),
            "finite_score_median": float(np.median(fin)) if fin.size > 0 else "+inf",
            "finite_score_q95": float(np.quantile(fin, 0.95)) if fin.size > 0 else "+inf",
            "finite_score_max": float(np.max(fin)) if fin.size > 0 else "+inf",
            "split_conformal": _cr(c_marg),
            "pac_binomial": _cr(c_pac),
            "scores": [float(s) if math.isfinite(s) else "+inf" for s in scores_arr.tolist()],
            **extra,
        }

    out: Dict[str, Any] = {
        "relative_gap_r": float(relative_gap_r),
        "delta_cut": float(delta_cut),
        "beta_cal": float(beta_cal),
        "short_mip_time_limit": float(short_mip_time_limit),
        "pool_only": _summarize(
            pool_scores,
            total_pool_sec,
            "pool_only",
            {"mean_eligible_pool_size": float(np.mean(pool_eligible_counts)) if pool_eligible_counts else 0.0},
        ),
        "quantile_adaptive_hybrid": _summarize(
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
    }

    if run_uniform:
        unif_scores = pool_scores.copy()
        unif_extra_sec = 0.0
        unif_run_count = 0
        unif_improved_count = 0
        unif_budget_exhausted = False
        for i in range(n_cal):
            if total_pool_sec + unif_extra_sec >= uniform_batch_budget_sec:
                unif_budget_exhausted = True
                break
            ref = _refine_task(i)
            unif_run_count += 1
            unif_extra_sec += ref["wall_sec"]
            if ref["score"] < unif_scores[i] - 1e-12:
                unif_improved_count += 1
            unif_scores[i] = float(min(unif_scores[i], ref["score"]))
        out["uniform_hybrid"] = _summarize(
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
        )

    return out
