"""Phase 0 Deterministic 12-Facility Micro-Profiling for Track A (GPT-6 Pro §4.2).

Runs single-threaded (`threads = 1`, `OMP/MKL/OpenBLAS = 1`) deterministic micro-profiling
over 3 instances x {8, 32} scenarios (`n_fac = 12`, `n_cust = 24`) and writes RFC-8259
compliant JSON evidence to `experiments/phase0_tracka_12fac_profile.json` covering ALL 7
mandatory profiling items from GPT-6 Pro §4.2:
1. Full-problem primal, dual, gap, tolerances, feasibility & integrality residuals, status;
2. Fixed first-stage LP recourse verification time & exact objective match;
3. Offline epsilon_opt-near-optimal witness construction cost, validity, and S_bar_i (plus
   unclosed/empty-K_i unknown/+inf audit);
4. Real `setSolution` telemetry (API call ok, candidate feasible, HiGHS accepted, warm vs cold
   solve time/nodes/primal, plus intentional infeasible warm-start negative tests);
5. Full-domain vs restricted-domain certificate separation (`is_restricted_domain=True`,
   restricted dual > full primal >= full dual, and P0-1 witness refusal guard);
6. Itemized end-to-end cost & failure ledger across generation, filtering, projection, repair,
   restricted subsolve, LP verification, retries, timeouts, and preserved failures;
7. Exact package/solver versions, single-thread settings, and deterministic instance/scenario hashes.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

# Enforce single-threaded environment prior to numerical work (AGENTS.md)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import pytest
import scipy
import torch

torch.set_num_threads(1)

from src.benchmarks.track_a_2sp_cflp import (
    TrackACFLPInstance,
    build_structured_context,
    decode_solution,
    encode_solution,
    track_a_latent_stats_to_native,
    find_epsilon_opt_witness,
    generate_track_a_instance,
    get_highspy_version,
    repair_candidate,
    solve_full_milp_with_telemetry,
    solve_restricted_milp,
    verify_first_stage_lp_recourse,
)
from src.core.interfaces import (
    CostBreakdown,
    CutDomain,
    CutGeometry,
    ProjectionResult,
    ProtectedReferenceRule,
    RepairResult,
    SampleResult,
    SamplingSemantics,
    TruthRecord,
    VerificationDecision,
)
from src.stalagmite import L1ParametricLaw, L2AnalyticGMM, L2NeuralCFM


class _ProfileMixedBoxCut(CutDomain):
    """Lightweight explicit mixed-integer box cut used to profile filtering/projection/subsolve."""

    geometry = CutGeometry.MIXED_INTEGER
    protected_reference_rule = ProtectedReferenceRule.SET_EPSILON_NEAR_OPT
    sampling_semantics = SamplingSemantics.BOX_UNIFORM

    def __init__(
        self,
        n_fac: int,
        binary_allowed: List[List[int]],
        cont_lb: np.ndarray,
        cont_ub: np.ndarray,
        full_cont_ub: np.ndarray,
    ) -> None:
        self.n_fac = n_fac
        self.binary_allowed = binary_allowed
        self.cont_lb = np.asarray(cont_lb, dtype=np.float64)
        self.cont_ub = np.asarray(cont_ub, dtype=np.float64)
        self.full_cont_ub = np.asarray(full_cont_ub, dtype=np.float64)

    def contains(self, x: np.ndarray, tol: float = 1e-9) -> bool:
        arr = np.asarray(x, dtype=np.float64).ravel()
        y = arr[: self.n_fac]
        u = arr[self.n_fac :]
        for j, allowed in enumerate(self.binary_allowed):
            if not any(abs(y[j] - float(b)) <= tol for b in allowed):
                return False
        if np.any(u < self.cont_lb - tol) or np.any(u > self.cont_ub + tol):
            return False
        return True

    def project_continuous(self, x: np.ndarray) -> ProjectionResult:
        t0 = time.perf_counter()
        arr = np.asarray(x, dtype=np.float64).ravel().copy()
        u_orig = arr[self.n_fac :].copy()
        u_proj = np.clip(u_orig, self.cont_lb, self.cont_ub)
        arr[self.n_fac :] = u_proj
        res = float(np.linalg.norm(u_proj - u_orig, ord=2))
        return ProjectionResult(
            x_proj=arr,
            residual=res,
            iterations=1,
            status="exact",
            wall_sec=time.perf_counter() - t0,
        )

    def sample(self, n: int, rng: np.random.Generator) -> SampleResult:
        t0 = time.perf_counter()
        rows = np.empty((n, 2 * self.n_fac), dtype=np.float64)
        for j, allowed in enumerate(self.binary_allowed):
            rows[:, j] = rng.choice(allowed, size=n).astype(np.float64)
        rows[:, self.n_fac :] = rng.uniform(
            self.cont_lb[None, :], self.cont_ub[None, :], size=(n, self.n_fac)
        )
        return SampleResult(
            samples=rows,
            sampling_semantics=SamplingSemantics.BOX_UNIFORM,
            wall_sec=time.perf_counter() - t0,
            accepted_ratio=1.0,
        )

    def repair_discrete(self, x: np.ndarray, budget: float = 1.0) -> RepairResult:
        t0 = time.perf_counter()
        arr = np.asarray(x, dtype=np.float64).ravel().copy()
        orig = arr.copy()
        for j, allowed in enumerate(self.binary_allowed):
            if len(allowed) == 1:
                arr[j] = float(allowed[0])
            else:
                arr[j] = 1.0 if arr[j] >= 0.5 else 0.0
        arr[self.n_fac :] = np.clip(arr[self.n_fac :], self.cont_lb, self.cont_ub)
        dist = float(np.linalg.norm(arr - orig, ord=2))
        return RepairResult(
            solution=arr,
            status="feasible",
            distance_moved=dist,
            objective_delta_bound=None,
            wall_sec=time.perf_counter() - t0,
        )

    def export_solver_constraints(self) -> Dict[str, Any]:
        lb = np.concatenate([np.zeros(self.n_fac, dtype=np.float64), self.cont_lb])
        ub = np.concatenate([np.ones(self.n_fac, dtype=np.float64), self.cont_ub])
        return {
            "lb": lb,
            "ub": ub,
            "binary_allowed_sets": self.binary_allowed,
        }

    def log_volume_and_fixing(self) -> Dict[str, float]:
        fixed_count = sum(1 for a in self.binary_allowed if len(a) == 1)
        ratios = np.maximum(self.cont_ub - self.cont_lb, 1e-12) / np.maximum(
            self.full_cont_ub, 1e-12
        )
        return {
            "log_volume_ratio": float(np.sum(np.log(ratios))),
            "binary_fixing_fraction": float(fixed_count) / float(self.n_fac),
        }


def _json_safe_float(val: Optional[float]) -> Any:
    if val is None:
        return None
    f = float(val)
    if np.isnan(f):
        return "nan"
    if np.isposinf(f):
        return "+inf"
    if np.isneginf(f):
        return "-inf"
    return round(f, 8)


def run_phase0_profiling(output_path: Optional[Path] = None) -> Dict[str, Any]:
    t_global_start = time.perf_counter()
    rng = np.random.default_rng(20261129)

    # -------------------------------------------------------------------------
    # Build tiny training archive (6 instances, 12 facilities, 8 scenarios)
    # to fit L1, L2-Analytic, and L2-Neural for end-to-end cost & semantics audit
    # -------------------------------------------------------------------------
    archive_ledger = CostBreakdown()
    trn_contexts = []
    trn_solutions = []
    for k in range(6):
        inst_trn = generate_track_a_instance(
            instance_id=f"trn12_{k:02d}",
            n_fac=12,
            n_cust=24,
            n_scen=8,
            seed=500 + 17 * k,
        )
        tr_rec, _ = solve_full_milp_with_telemetry(
            inst_trn, time_limit=15.0, mip_rel_gap=1e-4, auto_compare_cold=False
        )
        archive_ledger.oracle_calls += 1
        archive_ledger.offline_archive_sec += tr_rec.verification_cost
        archive_ledger.wall_sec += tr_rec.verification_cost
        assert tr_rec.primal_solution is not None
        trn_contexts.append(build_structured_context(inst_trn))
        trn_solutions.append(tr_rec.primal_solution)

    l1_model = L1ParametricLaw(max_rank=4, ridge_alpha=1.0)
    l2a_model = L2AnalyticGMM(n_components=2, cov_reg=1e-3, eig_floor=1e-4, use_langevin=False)
    l2n_model = L2NeuralCFM(space_mode="latent_r", latent_r=4, hidden_dim=48, n_epochs=80, ode_steps=12)

    fit_l1 = l1_model.fit(trn_contexts, trn_solutions, encode_fn=encode_solution, rng=rng, stats_to_native_fn=track_a_latent_stats_to_native)
    fit_l2a = l2a_model.fit(trn_contexts, trn_solutions, encode_fn=encode_solution, rng=rng)
    fit_l2n = l2n_model.fit(trn_contexts, trn_solutions, encode_fn=encode_solution, rng=rng)

    # -------------------------------------------------------------------------
    # Profile 3 target instances x {8, 32} scenarios (n_fac=12, n_cust=24)
    # -------------------------------------------------------------------------
    target_seeds = [1001, 1002, 1003]
    scenario_counts = [8, 32]

    item1_full_truth_records: List[Dict[str, Any]] = []
    item2_lp_recourse_timings: List[Dict[str, Any]] = []
    item3_witness_records: List[Dict[str, Any]] = []
    item4_warmstart_telemetry: List[Dict[str, Any]] = []
    item5_certificate_separation: List[Dict[str, Any]] = []
    instance_hashes: List[Dict[str, Any]] = []

    aggregate_ledger = CostBreakdown()
    aggregate_ledger.add(archive_ledger)
    aggregate_ledger.add(fit_l1)
    aggregate_ledger.add(fit_l2a)
    aggregate_ledger.add(fit_l2n)

    observed_failures_and_timeouts: Dict[str, int] = {
        "infeasible_warmstart_rejected": 0,
        "infeasible_lp_verification_caught": 0,
        "observed_short_timeout_preserved": 0,
        "restricted_certificate_blocked_from_witness": 0,
    }
    synthetic_contract_audits: Dict[str, Any] = {}
    stalagmite_pipeline_summary: List[Dict[str, Any]] = []
    cached_ref_s08_inst: Optional[TrackACFLPInstance] = None
    cached_ref_s08_truth: Optional[TruthRecord] = None
    cached_ref_s32_inst: Optional[TrackACFLPInstance] = None

    for idx, seed in enumerate(target_seeds):
        for n_scen in scenario_counts:
            inst_id = f"prof12_inst{idx:02d}_s{n_scen:02d}"
            inst = generate_track_a_instance(
                instance_id=inst_id,
                n_fac=12,
                n_cust=24,
                n_scen=n_scen,
                seed=seed,
            )
            ctx = build_structured_context(inst)
            instance_hashes.append(
                {
                    "instance_id": inst_id,
                    "seed": seed,
                    "n_fac": inst.n_fac,
                    "n_cust": inst.n_cust,
                    "n_scen": inst.n_scen,
                    "instance_hash": inst.instance_hash,
                    "scenario_hash": inst.scenario_hash,
                }
            )

            # 1. Cold full-domain MILP truth solve
            cold_truth, cold_tel = solve_full_milp_with_telemetry(
                inst, time_limit=30.0, mip_rel_gap=1e-4, warmstart_x=None, auto_compare_cold=False
            )
            assert cold_truth.primal_solution is not None
            aggregate_ledger.oracle_calls += 1
            aggregate_ledger.wall_sec += cold_truth.verification_cost
            if idx == 0 and n_scen == 8:
                cached_ref_s08_inst = inst
                cached_ref_s08_truth = cold_truth
            if idx == 0 and n_scen == 32:
                cached_ref_s32_inst = inst

            item1_full_truth_records.append(
                {
                    "instance_id": inst_id,
                    "n_scen": n_scen,
                    "status": cold_truth.status,
                    "primal_value": _json_safe_float(cold_truth.primal_value),
                    "dual_bound": _json_safe_float(cold_truth.dual_bound),
                    "mip_gap": _json_safe_float(cold_truth.mip_gap),
                    "optimality_tolerance": _json_safe_float(cold_truth.optimality_tolerance),
                    "feasibility_residual": _json_safe_float(cold_truth.feasibility_residual),
                    "integrality_residual": _json_safe_float(cold_truth.integrality_residual),
                    "mip_node_count": int(cold_tel["mip_node_count"]),
                    "cold_solve_wall_sec": _json_safe_float(cold_truth.verification_cost),
                    "is_restricted_domain": cold_truth.is_restricted_domain,
                }
            )

            # 2. Fixed first-stage LP recourse verification timing & exact match check
            ver_res = verify_first_stage_lp_recourse(inst, cold_truth.primal_solution)
            aggregate_ledger.add(ver_res.cost_ledger)
            lp_obj = ver_res.objective_interval[1]
            abs_obj_diff = abs(lp_obj - cold_truth.primal_value)
            item2_lp_recourse_timings.append(
                {
                    "instance_id": inst_id,
                    "n_scen": n_scen,
                    "decision": ver_res.decision.value,
                    "lp_verification_sec": _json_safe_float(ver_res.cost_ledger.verification_sec),
                    "milp_cold_solve_sec": _json_safe_float(cold_truth.verification_cost),
                    "milp_to_lp_time_ratio": _json_safe_float(
                        cold_truth.verification_cost / max(ver_res.cost_ledger.verification_sec, 1e-9)
                    ),
                    "abs_objective_diff_vs_milp": _json_safe_float(abs_obj_diff),
                }
            )

            # 3. Offline relative-quality K_r(C) witness construction (v1.2.2 P0-1 / §3.2 / §3.5)
            l1_stats = l1_model.predict_marginal_stats(ctx)
            score_spec = {
                "bin_pred": l1_stats["bin_prob"],
                "cont_pred": l1_stats["cont_mean"],
                "cont_scale": l1_stats["cont_std"],
                "a_b": 1.0,
                "a_c": 2.5,
            }
            rel_gap_r = 0.02
            inc_pool = cold_tel.get("incumbent_pool", [])
            wit_pool = find_epsilon_opt_witness(
                inst,
                cold_truth,
                score_spec,
                relative_gap_r=rel_gap_r,
                time_limit=0.0,
                incumbent_pool=inc_pool,
                run_score_mip=False,
            )
            aggregate_ledger.add(wit_pool["cost_ledger"])
            wit = find_epsilon_opt_witness(
                inst,
                cold_truth,
                score_spec,
                relative_gap_r=rel_gap_r,
                time_limit=2.0,
                incumbent_pool=inc_pool,
                run_score_mip=True,
            )
            aggregate_ledger.add(wit["cost_ledger"])
            item3_witness_records.append(
                {
                    "instance_id": inst_id,
                    "n_scen": n_scen,
                    "callback_registered_ok": bool(cold_tel.get("callback_registered_ok", False)),
                    "declared_quality_rule": wit["declared_quality_rule"],
                    "score_model_hash": wit["score_model_hash"],
                    "full_lower_bound": _json_safe_float(wit["full_lower_bound"]),
                    "pool_size": int(wit["pool_size"]),
                    "eligible_pool_size": int(wit["eligible_pool_size"]),
                    "pool_only_status": wit_pool["status"],
                    "pool_only_score_S_bar": _json_safe_float(wit_pool["score_upper_bound"]),
                    "pool_only_sec": _json_safe_float(wit_pool["offline_witness_sec"]),
                    "fallback_score": _json_safe_float(wit["fallback_score"]),
                    "pool_score": _json_safe_float(wit["pool_score"]),
                    "short_mip_score": _json_safe_float(wit["short_mip_score"]),
                    "score_mip_status": wit["score_mip_status"],
                    "requested_cap": _json_safe_float(wit["requested_cap"]),
                    "status": wit["status"],
                    "witness_valid": bool(wit["witness_valid"]),
                    "incumbent_proves_nonempty": bool(wit["incumbent_proves_nonempty"]),
                    "witness_objective": _json_safe_float(wit["witness_objective"]),
                    "objective_budget_upper": _json_safe_float(wit["objective_budget_upper"]),
                    "score_upper_bound_S_bar": _json_safe_float(wit["score_upper_bound"]),
                    "witness_hash": wit["witness_hash"],
                    "verification_receipt": wit["verification_receipt"],
                    "used_score_mip_dual_bound": bool(wit["used_score_mip_dual_bound"]),
                    "offline_witness_sec": _json_safe_float(wit["offline_witness_sec"]),
                }
            )

            # 4. Real `setSolution` telemetry: valid candidate warm-start vs cold solve
            warm_truth, warm_tel = solve_full_milp_with_telemetry(
                inst,
                time_limit=30.0,
                mip_rel_gap=1e-4,
                warmstart_x=cold_truth.primal_solution,
                baseline_cold_record=cold_truth,
                baseline_cold_nodes=int(cold_tel["mip_node_count"]),
            )
            aggregate_ledger.oracle_calls += 1
            aggregate_ledger.wall_sec += warm_truth.verification_cost
            item4_warmstart_telemetry.append(
                {
                    "instance_id": inst_id,
                    "n_scen": n_scen,
                    "case": "valid_feasible_warmstart",
                    "api_call_ok": warm_tel["api_call_ok"],
                    "candidate_feasible": warm_tel["candidate_feasible"],
                    "highs_assessed_exact_feasible": warm_tel["highs_assessed_exact_feasible"],
                    "warmstart_accepted": warm_truth.warmstart_accepted,
                    "warmstart_improved": warm_truth.warmstart_improved,
                    "cold_wall_sec": _json_safe_float(cold_truth.verification_cost),
                    "warm_wall_sec": _json_safe_float(warm_truth.verification_cost),
                    "speedup_ratio": _json_safe_float(
                        cold_truth.verification_cost / max(warm_truth.verification_cost, 1e-9)
                    ),
                    "cold_nodes": int(cold_tel["mip_node_count"]),
                    "warm_nodes": int(warm_tel["mip_node_count"]),
                    "cold_primal": _json_safe_float(cold_truth.primal_value),
                    "warm_primal": _json_safe_float(warm_truth.primal_value),
                }
            )

            # Intentional infeasible warm-start negative tests (on first instance, both 8 & 32 scen):
            # (a) Row-infeasible integer candidate (y_1=0 while u_1=u_max): API returns kOk,
            #     yet candidate_feasible=False and HiGHS rejects exact warm-start inside run()!
            # (b) Integrality-violating fractional candidate (y_0=0.5): API immediately returns non-kOk!
            if idx == 0:
                row_bad_ws = cold_truth.primal_solution.copy()
                row_bad_ws[1] = 0.0
                row_bad_ws[12 + 1] = float(inst.max_expansion[1])  # Violates u_1 <= u_1^max * y_1
                rb_truth, rb_tel = solve_full_milp_with_telemetry(
                    inst,
                    time_limit=30.0,
                    mip_rel_gap=1e-4,
                    warmstart_x=row_bad_ws,
                    baseline_cold_record=cold_truth,
                    baseline_cold_nodes=int(cold_tel["mip_node_count"]),
                )
                aggregate_ledger.oracle_calls += 1
                aggregate_ledger.wall_sec += rb_truth.verification_cost
                if not rb_truth.warmstart_accepted:
                    aggregate_ledger.failed_retries += 1
                    observed_failures_and_timeouts["infeasible_warmstart_rejected"] += 1
                item4_warmstart_telemetry.append(
                    {
                        "instance_id": inst_id,
                        "n_scen": n_scen,
                        "case": "intentional_row_infeasible_integer_warmstart",
                        "api_call_ok": rb_tel["api_call_ok"],
                        "api_return_status": rb_tel["api_return_status"],
                        "candidate_feasible": rb_tel["candidate_feasible"],
                        "candidate_feasibility_residual": _json_safe_float(
                            rb_tel["candidate_feasibility_residual"]
                        ),
                        "candidate_integrality_residual": _json_safe_float(
                            rb_tel["candidate_integrality_residual"]
                        ),
                        "highs_assessed_exact_feasible": rb_tel["highs_assessed_exact_feasible"],
                        "warmstart_accepted": rb_truth.warmstart_accepted,
                        "warmstart_improved": rb_truth.warmstart_improved,
                        "post_solve_status": rb_truth.status,
                    }
                )

                frac_bad_ws = cold_truth.primal_solution.copy()
                frac_bad_ws[0] = 0.5  # Violates binary integrality at setSolution API boundary
                fb_truth, fb_tel = solve_full_milp_with_telemetry(
                    inst,
                    time_limit=30.0,
                    mip_rel_gap=1e-4,
                    warmstart_x=frac_bad_ws,
                    baseline_cold_record=cold_truth,
                    baseline_cold_nodes=int(cold_tel["mip_node_count"]),
                )
                aggregate_ledger.oracle_calls += 1
                aggregate_ledger.wall_sec += fb_truth.verification_cost
                if not fb_truth.warmstart_accepted:
                    aggregate_ledger.failed_retries += 1
                    observed_failures_and_timeouts["infeasible_warmstart_rejected"] += 1
                item4_warmstart_telemetry.append(
                    {
                        "instance_id": inst_id,
                        "n_scen": n_scen,
                        "case": "intentional_fractional_nonintegral_warmstart",
                        "api_call_ok": fb_tel["api_call_ok"],
                        "api_return_status": fb_tel["api_return_status"],
                        "candidate_feasible": fb_tel["candidate_feasible"],
                        "candidate_feasibility_residual": _json_safe_float(
                            fb_tel["candidate_feasibility_residual"]
                        ),
                        "candidate_integrality_residual": _json_safe_float(
                            fb_tel["candidate_integrality_residual"]
                        ),
                        "highs_assessed_exact_feasible": fb_tel["highs_assessed_exact_feasible"],
                        "warmstart_accepted": fb_truth.warmstart_accepted,
                        "warmstart_improved": fb_truth.warmstart_improved,
                        "post_solve_status": fb_truth.status,
                    }
                )

            # 5. Full-domain vs restricted-domain certificate separation
            # Force closed all facilities that opened in the true optimal solution (keep at most 1 open)
            opt_y = np.round(cold_truth.primal_solution[:12]).astype(int)
            open_indices = np.flatnonzero(opt_y == 1)
            restricted_allowed: List[List[int]] = [[0, 1] for _ in range(12)]
            for f_idx in open_indices[: max(1, open_indices.size - 1)]:
                restricted_allowed[int(f_idx)] = [0]
            restricted_cut = _ProfileMixedBoxCut(
                n_fac=12,
                binary_allowed=restricted_allowed,
                cont_lb=np.zeros(12, dtype=np.float64),
                cont_ub=0.5 * inst.max_expansion,
                full_cont_ub=inst.max_expansion,
            )
            t_sub0 = time.perf_counter()
            rest_truth = solve_restricted_milp(
                inst, restricted_cut, time_limit=15.0, mip_rel_gap=1e-4
            )
            sub_sec = time.perf_counter() - t_sub0
            aggregate_ledger.oracle_calls += 1
            aggregate_ledger.subsolve_sec += sub_sec
            aggregate_ledger.wall_sec += sub_sec

            refused_restricted_witness = False
            try:
                find_epsilon_opt_witness(inst, rest_truth, score_spec, relative_gap_r=rel_gap_r)
            except ValueError:
                refused_restricted_witness = True
                observed_failures_and_timeouts["restricted_certificate_blocked_from_witness"] += 1

            item5_certificate_separation.append(
                {
                    "instance_id": inst_id,
                    "n_scen": n_scen,
                    "full_is_restricted_domain": cold_truth.is_restricted_domain,
                    "restricted_is_restricted_domain": rest_truth.is_restricted_domain,
                    "full_dual_bound": _json_safe_float(cold_truth.dual_bound),
                    "full_primal_value": _json_safe_float(cold_truth.primal_value),
                    "restricted_dual_bound": _json_safe_float(rest_truth.dual_bound),
                    "restricted_primal_value": _json_safe_float(rest_truth.primal_value),
                    "restricted_dual_minus_full_dual": _json_safe_float(
                        rest_truth.dual_bound - cold_truth.dual_bound
                    ),
                    "witness_builder_rejected_restricted_record": refused_restricted_witness,
                }
            )

            # 6. End-to-end generation -> projection -> repair -> verification micro-pass on S=8
            if n_scen == 8:
                friendly_allowed = [[0, 1] for _ in range(12)]
                friendly_cut = _ProfileMixedBoxCut(
                    n_fac=12,
                    binary_allowed=friendly_allowed,
                    cont_lb=np.zeros(12, dtype=np.float64),
                    cont_ub=0.85 * inst.max_expansion,
                    full_cont_ub=inst.max_expansion,
                )
                for model in (l1_model, l2a_model, l2n_model):
                    s_base = model.sample(
                        ctx, n=4, rng=rng, cut_domain=friendly_cut, mode="base", decode_fn=decode_solution
                    )
                    aggregate_ledger.generation_sec += s_base.wall_sec
                    aggregate_ledger.wall_sec += s_base.wall_sec

                    proj_sec_local = 0.0
                    rep_sec_local = 0.0
                    ver_sec_local = 0.0
                    best_cand_obj = np.inf
                    for row in s_base.samples:
                        p_out = friendly_cut.project_continuous(row)
                        proj_sec_local += p_out.wall_sec
                        r_out = repair_candidate(ctx, p_out.x_proj, budget=1.0)
                        rep_sec_local += r_out.wall_sec
                        v_out = verify_first_stage_lp_recourse(inst, r_out.solution)
                        ver_sec_local += v_out.cost_ledger.verification_sec
                        aggregate_ledger.oracle_calls += 1
                        aggregate_ledger.verification_samples += v_out.sample_count
                        best_cand_obj = min(best_cand_obj, v_out.objective_interval[1])

                    aggregate_ledger.projection_sec += proj_sec_local
                    aggregate_ledger.repair_sec += rep_sec_local
                    aggregate_ledger.verification_sec += ver_sec_local
                    aggregate_ledger.wall_sec += proj_sec_local + rep_sec_local + ver_sec_local

                    stalagmite_pipeline_summary.append(
                        {
                            "instance_id": inst_id,
                            "model": model.name,
                            "base_semantics": s_base.sampling_semantics.value,
                            "generation_sec": _json_safe_float(s_base.wall_sec),
                            "projection_sec": _json_safe_float(proj_sec_local),
                            "repair_sec": _json_safe_float(rep_sec_local),
                            "lp_verification_sec": _json_safe_float(ver_sec_local),
                            "best_verified_objective": _json_safe_float(best_cand_obj),
                            "relative_excess_vs_optimal": _json_safe_float(
                                (best_cand_obj - cold_truth.primal_value)
                                / max(abs(cold_truth.primal_value), 1e-9)
                            ),
                        }
                    )

    # Explicit observed timeout & failure preservation checks (all costs accounted in aggregate_ledger):
    assert cached_ref_s08_inst is not None and cached_ref_s08_truth is not None
    assert cached_ref_s32_inst is not None

    # (a) REAL short-time-limit HiGHS solve on 12-fac S=32 to observe genuine status="time_limit"
    real_timeout_truth, _ = solve_full_milp_with_telemetry(
        cached_ref_s32_inst,
        time_limit=0.05,
        mip_rel_gap=1e-4,
        warmstart_x=None,
        auto_compare_cold=False,
    )
    aggregate_ledger.oracle_calls += 1
    aggregate_ledger.wall_sec += real_timeout_truth.verification_cost
    if real_timeout_truth.status == "time_limit":
        observed_failures_and_timeouts["observed_short_timeout_preserved"] += 1

    real_timeout_wit = find_epsilon_opt_witness(
        cached_ref_s32_inst,
        real_timeout_truth,
        score_linear_weights=np.ones(24, dtype=np.float64),
        epsilon_opt=0.0,
        time_limit=0.5,
    )
    aggregate_ledger.add(real_timeout_wit["cost_ledger"])
    item3_witness_records.append(
        {
            "instance_id": "prof12_inst00_s32_real_short_timeout",
            "n_scen": 32,
            "is_synthetic_audit": False,
            "source_solver_status": real_timeout_truth.status,
            "source_mip_gap": _json_safe_float(real_timeout_truth.mip_gap),
            "epsilon_opt": 0.0,
            "status": real_timeout_wit["status"],
            "witness_valid": bool(real_timeout_wit["witness_valid"]),
            "incumbent_proves_nonempty": bool(real_timeout_wit["incumbent_proves_nonempty"]),
            "witness_objective": _json_safe_float(real_timeout_wit["witness_objective"]),
            "objective_budget_upper": _json_safe_float(real_timeout_wit["objective_budget_upper"]),
            "score_upper_bound_S_bar": _json_safe_float(real_timeout_wit["score_upper_bound"]),
            "used_score_mip_dual_bound": bool(real_timeout_wit["used_score_mip_dual_bound"]),
            "offline_witness_sec": _json_safe_float(real_timeout_wit["offline_witness_sec"]),
        }
    )

    # (b) Synthetic contract audit (explicitly labeled synthetic): empty K_i(0) -> status="unknown", S_bar=+inf
    synthetic_unclosed = TruthRecord(
        instance_hash=cached_ref_s08_inst.instance_hash,
        scenario_hash=cached_ref_s08_inst.scenario_hash,
        solver_name=cached_ref_s08_truth.solver_name,
        solver_version=cached_ref_s08_truth.solver_version,
        status="time_limit",
        primal_value=cached_ref_s08_truth.primal_value * 1.25,
        dual_bound=cached_ref_s08_truth.dual_bound * 0.70,
        mip_gap=0.44,
        feasibility_residual=0.0,
        integrality_residual=0.0,
        optimality_tolerance=1e-4,
        verification_cost=0.001,
        primal_solution=cached_ref_s08_truth.primal_solution,
        is_restricted_domain=False,
    )
    unknown_wit = find_epsilon_opt_witness(
        cached_ref_s08_inst,
        synthetic_unclosed,
        score_linear_weights=np.ones(24, dtype=np.float64),
        epsilon_opt=0.0,
        time_limit=2.0,
    )
    aggregate_ledger.add(unknown_wit["cost_ledger"])
    synthetic_contract_audits["empty_inner_set_unknown_witness"] = {
        "is_synthetic_audit": True,
        "status": unknown_wit["status"],
        "witness_valid": bool(unknown_wit["witness_valid"]),
        "score_upper_bound_S_bar": _json_safe_float(unknown_wit["score_upper_bound"]),
        "preserved_as_inf": bool(
            unknown_wit["status"] == "unknown" and np.isinf(unknown_wit["score_upper_bound"])
        ),
        "offline_witness_sec": _json_safe_float(unknown_wit["offline_witness_sec"]),
    }

    # (c) Infeasible first-stage candidate verification caught deterministically
    infeas_cand = np.zeros(24, dtype=np.float64)
    infeas_cand[12] = 10.0  # y_0 = 0 while u_0 = 10 > 0
    infeas_ver = verify_first_stage_lp_recourse(cached_ref_s08_inst, infeas_cand)
    aggregate_ledger.add(infeas_ver.cost_ledger)
    if infeas_ver.decision == VerificationDecision.PROVEN_INFEASIBLE:
        aggregate_ledger.failed_retries += 1
        observed_failures_and_timeouts["infeasible_lp_verification_caught"] += 1

    total_script_wall_sec = time.perf_counter() - t_global_start

    # Compact timing aggregates by scenario count (8 vs 32)
    summary_by_scenarios: Dict[str, Any] = {}
    for s_cnt in scenario_counts:
        s_truths = [r for r in item1_full_truth_records if r["n_scen"] == s_cnt]
        s_lps = [r for r in item2_lp_recourse_timings if r["n_scen"] == s_cnt]
        s_wits = [r for r in item3_witness_records if r["n_scen"] == s_cnt and r["status"] == "verified"]
        s_ws = [
            r for r in item4_warmstart_telemetry
            if r["n_scen"] == s_cnt and r["case"] == "valid_feasible_warmstart"
        ]
        summary_by_scenarios[f"S={s_cnt}"] = {
            "mean_cold_milp_sec": _json_safe_float(
                float(np.mean([r["cold_solve_wall_sec"] for r in s_truths]))
            ),
            "mean_cold_nodes": _json_safe_float(
                float(np.mean([r["mip_node_count"] for r in s_truths]))
            ),
            "mean_lp_recourse_verification_sec": _json_safe_float(
                float(np.mean([r["lp_verification_sec"] for r in s_lps]))
            ),
            "mean_milp_to_lp_speedup": _json_safe_float(
                float(np.mean([r["milp_to_lp_time_ratio"] for r in s_lps]))
            ),
            "mean_offline_witness_sec": _json_safe_float(
                float(np.mean([r["offline_witness_sec"] for r in s_wits]))
            ),
            "mean_warmstart_milp_sec": _json_safe_float(
                float(np.mean([r["warm_wall_sec"] for r in s_ws]))
            ),
            "mean_warmstart_speedup": _json_safe_float(
                float(np.mean([r["speedup_ratio"] for r in s_ws]))
            ),
            "all_valid_warmstarts_accepted": all(bool(r["warmstart_accepted"]) for r in s_ws),
            "warmstart_improved_count": sum(1 for r in s_ws if r["warmstart_improved"]),
        }

    ledger_dict = {k: (_json_safe_float(v) if isinstance(v, float) else int(v)) for k, v in asdict(aggregate_ledger).items()}

    report: Dict[str, Any] = {
        "schema_version": "bmp_phase0_tracka_profile_v1.2.2",
        "total_profile_wall_sec": _json_safe_float(total_script_wall_sec),
        "summary_by_scenarios": summary_by_scenarios,
        "item_1_full_problem_bounds_and_residuals": item1_full_truth_records,
        "item_2_lp_recourse_verification_timings": item2_lp_recourse_timings,
        "item_3_epsilon_opt_witness_construction": item3_witness_records,
        "item_4_set_solution_warmstart_telemetry": item4_warmstart_telemetry,
        "item_5_full_vs_restricted_certificate_separation": item5_certificate_separation,
        "item_6_itemized_cost_and_failure_ledger": {
            "cost_breakdown": ledger_dict,
            "offline_fit_sec_by_model": {
                "L1_ParametricLaw": _json_safe_float(fit_l1.offline_fit_sec),
                "L2_AnalyticGMM": _json_safe_float(fit_l2a.offline_fit_sec),
                "L2_NeuralCFM_latent_r": _json_safe_float(fit_l2n.offline_fit_sec),
            },
            "observed_failures_and_timeouts": observed_failures_and_timeouts,
            "synthetic_contract_audits": synthetic_contract_audits,
            "stalagmite_candidate_pipeline": stalagmite_pipeline_summary,
        },
        "item_7_environment_threads_and_hashes": {
            "versions": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "highspy": get_highspy_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "torch": torch.__version__,
                "pytest": pytest.__version__,
            },
            "threads": {
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
                "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
                "torch_num_threads": int(torch.get_num_threads()),
                "highs_threads": 1,
                "vram_bytes": 0,
            },
            "deterministic_hashes": instance_hashes,
        },
    }

    if output_path is None:
        output_path = Path(__file__).resolve().parent / "phase0_tracka_12fac_profile.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    out_file = Path(__file__).resolve().parent / "phase0_tracka_12fac_profile.json"
    rep = run_phase0_profiling(out_file)
    print(f"Wrote Phase 0 Track A profile to {out_file}")
    print(json.dumps(rep["summary_by_scenarios"], indent=2))
