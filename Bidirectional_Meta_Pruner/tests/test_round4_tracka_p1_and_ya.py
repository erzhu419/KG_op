"""Round-4 Track A Unit Tests: P1-1..P1-5 Closure & J/Y/YA BinaryAggregateCutDomain Contracts.

Covers:
1. P1-1: True CRN SharedCRNProposalStream 16/16 exact prefix identity across batch=16 vs batch=64
   for L1ParametricLaw, L2AnalyticGMM, and L2NeuralCFM (with proposal_id & raw_candidate_hash).
2. P1-2: Canonical domain_signature() across FullDomainCut, MixedBoxCutDomain, and
   BinaryAggregateCutDomain, plus equivalent_localization guard emitting N_BE=None (+inf).
3. P1-3: Service-separated N_BE_K, N_BE_R, N_BE_global, and N_BE_stat_quality (r_total formula).
4. P1-4: Zero no-op update_online/reset_online calls in static Bi-Pruner arms.
5. P1-5: Hardened solve_fixed_y_lp_completion (positive e_lb on closed facility rejected,
   NaN/residual checks BEFORE clipping/max), unified arm-level deadline, and subject-bound
   restricted_gap.
6. Public greedy-NN facility pairing (permutation-equivariant, zero index-parity reliance),
   single-witness YA score & BinaryAggregateCutDomain (exact DP count, monotone widening,
   q=+inf removes all cuts, HiGHS A_ub/b_ub enforcement, Y leaves continuous bounds untouched),
   P0-1 binary-aggregate witness finder, and 101-instance disjoint YA trial manifest.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, List
from unittest.mock import patch

import numpy as np
import pytest

from experiments.run_phase1a_tracka_cluster import (
    _restricted_incumbent_gap,
    _run_bi_pruner_arm,
    _run_cut_only_arm,
    compute_guarded_witness_breakeven,
    compute_service_separated_breakeven_for_cell,
)
from src.benchmarks.track_a_2sp_cflp import (
    build_structured_context,
    permute_instance,
)
from src.benchmarks.track_a_phase1a_adapter import (
    SharedCRNProposalStream,
    build_phase1a_tracka_manifest,
    build_ya_trial_manifest,
    find_binary_aggregate_witness,
    freeze_binary_aggregate_scales_on_train_fold,
    instantiate_phase1a_instance,
    run_binary_aggregate_witness_calibration_suite,
    solve_fixed_y_lp_completion,
    solve_milp_with_discovery,
    validate_lp_completion_output,
)
from src.benchmarks.track_a_pilot_generator import (
    build_exp_sweep_18_manifest,
    build_pilot_48_manifest,
)
from src.core.interfaces import SamplingSemantics, TruthRecord, ValidityKind
from src.stalactite.calibration import (
    compute_binary_aggregate_score,
    compute_combined_stat_quality_gap,
    decompose_mixed_score,
    derive_public_facility_pairs,
    required_eps_r_for_stat_quality,
)
from src.stalactite.explicit_cuts import (
    BinaryAggregateCutDomain,
    FullDomainCut,
    MixedBoxCutDomain,
    compute_domain_signature_hash,
)
from src.stalagmite.l1_parametric_law import L1ParametricLaw
from src.stalagmite.l2_analytic_gmm import L2AnalyticGMM
from src.stalagmite.l2_neural_cfm import L2NeuralCFM


def _make_tiny_spec(seed: int, idx: int = 0, *, exp_cap: float = 0.40, lam_e: float = 2.5) -> dict:
    return {
        "stage1_index": idx,
        "role": "tiny",
        "role_index": idx,
        "family_id": "F_mixed",
        "instance_id": f"r4_tiny_{seed}_{idx:02d}",
        "seed": seed,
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


def _build_fitted_tiny_models():
    insts = [instantiate_phase1a_instance(_make_tiny_spec(40000 + i, idx=i)) for i in range(4)]
    ctxs = [build_structured_context(inst) for inst in insts]
    sols = []
    for inst in insts:
        rec, _ = solve_milp_with_discovery(inst, time_limit=10.0, mip_rel_gap=1e-4, random_seed=1)
        assert rec.primal_solution is not None
        sols.append(rec.primal_solution)

    l1 = L1ParametricLaw(max_rank=4, ridge_alpha=1.0, min_std=0.03)
    l1.fit(ctxs, sols, rng=np.random.default_rng(11))
    l2a = L2AnalyticGMM(n_components=2, cov_reg=1e-3, eig_floor=1e-4, use_langevin=False)
    l2a.fit(ctxs, sols, rng=np.random.default_rng(12))
    l2n = L2NeuralCFM(
        space_mode="latent_r", latent_r=4, hidden_dim=32, n_epochs=15, ode_solver="heun", ode_steps=4
    )
    l2n.fit(ctxs, sols, rng=np.random.default_rng(13))

    tgt_inst = instantiate_phase1a_instance(_make_tiny_spec(40100, idx=0))
    tgt_ctx = build_structured_context(tgt_inst)
    return insts, ctxs, sols, (l1, l2a, l2n), tgt_inst, tgt_ctx


# ---------------------------------------------------------------------------
# P1-1: True Shared CRN Proposal Stream (16/16 Exact Prefix Identity)
# ---------------------------------------------------------------------------

def test_p1_1_shared_crn_exact_16_of_16_prefix_identity_across_batch_sizes() -> None:
    _, _, _, (l1, l2a, l2n), _, tgt_ctx = _build_fitted_tiny_models()
    full_dom = FullDomainCut(tgt_ctx)

    for model_id, model_obj in (("L1", l1), ("L2A", l2a), ("L2N", l2n)):
        # Independent streams with identical (target_id, model_id, replicate)
        stream_base = SharedCRNProposalStream(
            model_obj, tgt_ctx, target_id=tgt_ctx.instance_id, model_id=model_id, replicate=0
        )
        stream_rej = SharedCRNProposalStream(
            model_obj, tgt_ctx, target_id=tgt_ctx.instance_id, model_id=model_id, replicate=0
        )

        res_base16 = stream_base.consume_base(n=16, batch_size=16)
        res_rej64 = stream_rej.consume_rejection(
            cut_domain=full_dom, n=16, batch_size=64, max_rejection_factor=16
        )

        assert res_base16.samples.shape == (16, tgt_ctx.dim)
        assert res_rej64.samples.shape == (16, tgt_ctx.dim)
        assert np.array_equal(res_base16.samples, res_rej64.samples), (
            f"P1-1 FAILED for {model_id}: batch=16 base vs batch=64 rejection differed!"
        )
        assert res_base16.metadata["proposal_ids"] == res_rej64.metadata["proposal_ids"]
        assert res_base16.metadata["raw_candidate_hashes"] == res_rej64.metadata["raw_candidate_hashes"]
        assert len(res_base16.metadata["proposal_ids"]) == 16
        assert res_base16.metadata["proposal_ids"][0] == f"{tgt_ctx.instance_id}|{model_id}|rep0|p00000"
        assert res_base16.metadata["proposal_ids"][15] == f"{tgt_ctx.instance_id}|{model_id}|rep0|p00015"
        assert res_rej64.sampling_semantics == SamplingSemantics.EXACT_CONDITIONAL_REJECTION


# ---------------------------------------------------------------------------
# P1-2: Canonical domain_signature() & equivalent_localization N_BE_W Guard
# ---------------------------------------------------------------------------

def test_p1_2_domain_signature_semantics_and_equivalent_localization_guard() -> None:
    inst = instantiate_phase1a_instance(_make_tiny_spec(40200))
    ctx = build_structured_context(inst)
    p_bin = np.array([0.85, 0.20, 0.50, 0.15, 0.90, 0.45], dtype=np.float64)
    mu_c = 0.5 * inst.max_expansion
    sig_c = 0.2 * inst.max_expansion

    full_dom = FullDomainCut(ctx)
    box_inf = MixedBoxCutDomain(ctx, q_hat=math.inf, q_prob_bin=p_bin, mu_cont=mu_c, sigma_cont=sig_c)
    # Huge finite q_hat where q_b >= 1 and continuous box clips identically to [ctx_lb, ctx_ub]
    box_clipped_full = MixedBoxCutDomain(ctx, q_hat=50.0, q_prob_bin=p_bin, mu_cont=mu_c, sigma_cont=sig_c)
    ya_inf = BinaryAggregateCutDomain(
        ctx, q_hat=math.inf, q_prob_bin=p_bin, pairs=[(0, 1), (2, 3), (4, 5)], include_total=True
    )

    h_full = compute_domain_signature_hash(full_dom)
    assert compute_domain_signature_hash(box_inf) == h_full
    assert compute_domain_signature_hash(box_clipped_full) == h_full
    assert compute_domain_signature_hash(ya_inf) == h_full

    # Tiny q difference crossing a binary allowed set boundary MUST produce distinct signatures!
    # At coord 1, p_bin[1] = 0.20 => |1 - 0.20| = 0.80.
    # For q_b = 0.80 - 1e-11, b=1 is excluded ([0]); for q_b = 0.80 + 1e-11, b=1 is allowed ([0, 1]).
    box_before = MixedBoxCutDomain(
        ctx, q_hat=0.80 - 1e-11, q_prob_bin=p_bin, mu_cont=mu_c, sigma_cont=sig_c, a_b=1.0, a_c=100.0
    )
    box_after = MixedBoxCutDomain(
        ctx, q_hat=0.80 + 1e-11, q_prob_bin=p_bin, mu_cont=mu_c, sigma_cont=sig_c, a_b=1.0, a_c=100.0
    )
    assert box_before.binary_allowed_sets[1] == [0]
    assert box_after.binary_allowed_sets[1] == [0, 1]
    assert box_before.domain_signature_hash() != box_after.domain_signature_hash()

    # Guarded N_BE_W MUST emit N_BE=None (+inf), reason="equivalent_localization" even with positive noise savings
    guarded_eq = compute_guarded_witness_breakeven(
        delta_c_w=2.56,
        raw_online_savings=0.05,  # Positive sequential execution noise!
        quality_dominates=True,
        quality_reason="ok",
        refined_domain_signatures=[h_full] * 16,
        pool_domain_signatures=[h_full] * 16,
    )
    assert guarded_eq["N_BE"] is None
    assert guarded_eq["N_BE_exact"] == "+inf"
    assert guarded_eq["reason"] == "equivalent_localization"
    assert guarded_eq["equivalent_localization"] is True
    assert abs(guarded_eq["raw_online_savings_noise_diagnostic_sec"] - 0.05) < 1e-9

    # When at least one target differs in domain_signature, finite N_BE is allowed
    sigs_ref = [h_full] * 15 + [box_before.domain_signature_hash()]
    guarded_diff = compute_guarded_witness_breakeven(
        delta_c_w=3.75,
        raw_online_savings=0.80,
        quality_dominates=True,
        quality_reason="ok",
        refined_domain_signatures=sigs_ref,
        pool_domain_signatures=[h_full] * 16,
    )
    assert guarded_diff["equivalent_localization"] is False
    assert guarded_diff["N_BE"] == 5


# ---------------------------------------------------------------------------
# P1-3: Service-Separated Break-Even & Combined Statistical Quality Gap
# ---------------------------------------------------------------------------

def test_p1_3_combined_stat_quality_and_service_separated_breakeven() -> None:
    # GPT-6 Pro §5.2 exact numeric checks
    r_tot = compute_combined_stat_quality_gap(0.02, 1e-4)
    assert abs(r_tot - (1.02 / 0.9999 - 1.0)) < 1e-12
    assert abs(r_tot - 0.020102010201) < 1e-9
    eps_req = required_eps_r_for_stat_quality(0.02, 0.01)
    assert abs(eps_req - (1.0 - 1.01 / 1.02)) < 1e-12

    # Mock cell with Target-Only, Gen-Only-LPComp-L2N (100% K_2pct hit, 0.9% gap), Cut-Only-AdaptiveHybrid (restricted), FullDom-WarmStart-L2N (global)
    recs = [
        {
            "arms": {
                "Target-Only": {
                    "status": "optimal",
                    "is_restricted_domain": False,
                    "achieved_primal_U": 100.0,
                    "achieved_dual_L": 100.0,
                    "total_wall_sec": 20.0,
                    "T_K_2pct": 8.0,
                    "T_cert_2pct": 8.2,
                },
                "Gen-Only-LPComp-L2N": {"total_wall_sec": 2.0, "T_K_2pct": 0.4},
                "Cut-Only-AdaptiveHybrid": {
                    "status": "optimal",
                    "is_restricted_domain": True,
                    "achieved_primal_U": 100.0,
                    "achieved_dual_L": 100.0,
                    "total_wall_sec": 15.0,
                    "T_K_2pct": 6.0,
                },
                "FullDom-WarmStart-L2N": {
                    "status": "optimal",
                    "is_restricted_domain": False,
                    "achieved_primal_U": 100.0,
                    "achieved_dual_L": 100.0,
                    "total_wall_sec": 18.0,
                    "T_K_2pct": 0.5,
                    "T_cert_2pct": 5.0,
                },
            }
        }
        for _ in range(4)
    ]
    arms_cell = {
        "Target-Only": {
            "validity_kind": "deterministic",
            "hit_K_2pct_rate": 1.0,
            "rel_gap_to_L_ref": {"median": 0.0001},
            "is_restricted_domain_rate": 0.0,
        },
        "Gen-Only-LPComp-L2N": {
            "validity_kind": "deterministic",
            "hit_K_2pct_rate": 1.0,
            "rel_gap_to_L_ref": {"median": 0.009},  # > Cold + 0.005, yet 100% K_0.02 hit!
            "is_restricted_domain_rate": 0.0,
        },
        "Cut-Only-AdaptiveHybrid": {
            "validity_kind": "finite_sample",
            "hit_K_2pct_rate": 1.0,
            "K_2pct_retained_rate": 1.0,
            "K_2pct_retained_in_R_rate": 1.0,
            "rel_gap_to_L_ref": {"median": 0.0001},
            "is_restricted_domain_rate": 1.0,
        },
        "FullDom-WarmStart-L2N": {
            "validity_kind": "deterministic",
            "hit_K_2pct_rate": 1.0,
            "rel_gap_to_L_ref": {"median": 0.0001},
            "is_restricted_domain_rate": 0.0,
        },
    }
    s2_rec = {
        "offline_costs": {
            "offline_archive_train_sec": 100.0,
            "offline_archive_total_sec": 200.0,
            "offline_fit_sec_by_arm_family": {
                "Gen-Only-L2N": 2.0,
                "FullDom-WarmStart-L2N": 2.0,
                "Cut-Only": 1.0,
            },
            "witness_sec_by_mode": {"quantile_adaptive_hybrid": 5.0},
        }
    }

    be_id = compute_service_separated_breakeven_for_cell(
        cell_key="ID_primary_M120",
        slice_id="ID_primary",
        recs=recs,
        arms_cell=arms_cell,
        s2_rec=s2_rec,
        time_limit=60.0,
        mip_rel_gap=1e-4,
        delta_cut=0.05,
    )
    # LPComp gets finite N_BE_K (102 / 7.6 = 14) and NO global certificate!
    assert be_id["Gen-Only-LPComp-L2N"]["N_BE_K"]["full_archive"]["N_BE"] == 14
    assert be_id["Gen-Only-LPComp-L2N"]["N_BE_global"]["N_BE"] is None
    assert be_id["Gen-Only-LPComp-L2N"]["N_BE_global"]["service_applicable"] is False

    # Restricted Cut-Only gets NO global certificate, while FullDom-WarmStart gets finite N_BE_global!
    assert be_id["Cut-Only-AdaptiveHybrid"]["N_BE_global"]["N_BE"] is None
    assert be_id["Cut-Only-AdaptiveHybrid"]["N_BE_global"]["reason"] == "no_global_dual_certificate_restricted_domain"
    assert be_id["FullDom-WarmStart-L2N"]["N_BE_global"]["global_opt_wall_full_archive"]["N_BE"] == 51
    assert abs(be_id["Cut-Only-AdaptiveHybrid"]["N_BE_stat_quality"]["r_total"] - r_tot) < 1e-7

    # OOD slice MUST mark exchangeability_holds = False
    be_ood = compute_service_separated_breakeven_for_cell(
        cell_key="OOD_demand_1p25x_M120",
        slice_id="OOD_demand_1p25x",
        recs=recs,
        arms_cell=arms_cell,
        s2_rec=s2_rec,
        time_limit=60.0,
        mip_rel_gap=1e-4,
        delta_cut=0.05,
    )
    assert be_ood["Cut-Only-AdaptiveHybrid"]["N_BE_stat_quality"]["exchangeability_holds"] is False
    assert (
        be_ood["Cut-Only-AdaptiveHybrid"]["N_BE_stat_quality"]["vs_cold_T_cert_2pct_full_archive"]["reason"]
        == "ood_no_exchangeability_coverage_claim"
    )


# ---------------------------------------------------------------------------
# P1-4: Static Bi-Pruner Never Calls update_online / reset_online
# ---------------------------------------------------------------------------

def test_p1_4_static_bi_pruner_zero_unbilled_online_update() -> None:
    _, _, _, (l1, _, l2n), tgt_inst, tgt_ctx = _build_fitted_tiny_models()
    cold_rec, cold_tel = solve_milp_with_discovery(tgt_inst, time_limit=10.0, mip_rel_gap=1e-4, random_seed=5)
    st = l1.predict_marginal_stats(tgt_ctx)
    dom = MixedBoxCutDomain(
        tgt_ctx,
        q_hat=2.0,
        q_prob_bin=st["bin_prob"],
        mu_cont=st["cont_mean"],
        sigma_cont=st["cont_std"],
        a_b=1.0,
        a_c=2.0,
    )
    stream = SharedCRNProposalStream(
        l2n, tgt_ctx, target_id=tgt_ctx.instance_id, model_id="L2N", replicate=0
    )

    with patch.object(l2n, "update_online", side_effect=AssertionError("P1-4 violation: update_online called!")) as m_upd:
        out = _run_bi_pruner_arm(
            inst=tgt_inst,
            ctx=tgt_ctx,
            model_obj=l2n,
            cut_domain=dom,
            q_hat=2.0,
            validity_kind=ValidityKind.FINITE_SAMPLE.value,
            k_samples=4,
            rng=np.random.default_rng(99),
            cold_truth=cold_rec,
            cold_nodes=int(cold_tel["mip_node_count"]),
            l_ref=float(cold_rec.dual_bound),
            time_limit=10.0,
            mip_rel_gap=1e-4,
            seed=5,
            proposal_stream=stream,
        )
        assert m_upd.call_count == 0
    assert out["arm_execution_regime"] == "static_localization_plus_conditional_generation"
    assert out["online_feedback_active"] is False
    assert out["online_update_count"] == 0
    assert "online_update_diagnostics" not in out


# ---------------------------------------------------------------------------
# P1-5: LPComp Hardening, Unified Arm Deadline & In-Domain Restricted Gap
# ---------------------------------------------------------------------------

def test_p1_5_lpcomp_hardening_rejects_closed_positive_e_lb_and_nonfinite_outputs() -> None:
    inst = instantiate_phase1a_instance(_make_tiny_spec(40300))
    y_test = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0], dtype=np.float64)

    # Positive caller e_lb on closed facility 1 (y_1 = 0) MUST return status_ok=False (never zero e_lb!)
    bad_e_lb = np.zeros(inst.n_fac, dtype=np.float64)
    bad_e_lb[1] = 0.25
    res_bad = solve_fixed_y_lp_completion(inst, y_test, e_lb=bad_e_lb)
    assert res_bad["status_ok"] is False
    assert res_bad["solution"] is None
    assert res_bad["failure_reason"] == "caller_e_lb_incompatible_with_closed_facility"
    assert 1 in res_bad["conflicting_facilities"]

    # Validate_lp_completion_output catches NaN infeas, NaN solution, and raw bound violation BEFORE clipping!
    eff_lb = np.zeros(inst.n_fac, dtype=np.float64)
    eff_ub = inst.max_expansion * y_test
    valid_e = 0.5 * eff_ub

    ok_nan_infeas, sol_nan_infeas, meta_ni = validate_lp_completion_output(
        instance=inst,
        y_bin=y_test,
        eff_e_lb=eff_lb,
        eff_e_ub=eff_ub,
        raw_e=valid_e,
        lp_var_obj=100.0,
        max_primal_infeasibility=float("nan"),
        fixed_open_cost=50.0,
    )
    assert ok_nan_infeas is False and sol_nan_infeas is None
    assert meta_ni["failure_reason"] == "non_finite_lp_infeasibility_metric"

    bad_e_viol = valid_e.copy()
    bad_e_viol[0] = eff_ub[0] + 1e-2  # Exceeds 1e-6 tolerance before clipping!
    ok_viol, sol_viol, meta_v = validate_lp_completion_output(
        instance=inst,
        y_bin=y_test,
        eff_e_lb=eff_lb,
        eff_e_ub=eff_ub,
        raw_e=bad_e_viol,
        lp_var_obj=100.0,
        max_primal_infeasibility=0.0,
        fixed_open_cost=50.0,
    )
    assert ok_viol is False and sol_viol is None
    assert meta_v["failure_reason"] == "lp_residual_exceeds_tolerance"


def test_p1_5_unified_arm_deadline_and_in_domain_restricted_gap_binding() -> None:
    inst = instantiate_phase1a_instance(_make_tiny_spec(40400))
    ctx = build_structured_context(inst)
    cold_rec, cold_tel = solve_milp_with_discovery(inst, time_limit=10.0, mip_rel_gap=1e-4, random_seed=7)
    assert cold_rec.primal_solution is not None

    # Create an INFEASIBLE BinaryAggregateCutDomain (e.g., force y_0 + y_1 <= 0 AND y_0 = 1)
    # Use contradictory A_ub/b_ub via BinaryAggregateCutDomain with total_bounds forced empty?
    # Simpler: fix y_0=1, y_1=1 via q_prob=[1,1,...] and q_hat=0.01, and pair (0,1) with mu_p=2 vs fake cut:
    # Actually construct a valid MixedBoxCutDomain whose continuous e_lb > 0 on a facility fixed to y=0?
    # Even cleaner: force infeasible cut_domain with y_0=0 and e_0 in [1.0, e_bar_0] via MixedBoxCutDomain!
    p_bin = np.zeros(inst.n_fac, dtype=np.float64)
    mu_c = inst.max_expansion.copy()  # wants e_i = e_bar_i while y_i = 0 => MILP infeasible!
    sig_c = 0.01 * inst.max_expansion
    infeas_dom = MixedBoxCutDomain(
        ctx, q_hat=0.1, q_prob_bin=p_bin, mu_cont=mu_c, sigma_cont=sig_c, a_b=1.0, a_c=1.0
    )

    cold_s1_mock = {
        "truth_record": {
            "status": cold_rec.status,
            "primal_value": cold_rec.primal_value,
            "dual_bound": cold_rec.dual_bound,
        },
        "T_K_2pct": 0.1,
        "T_cert_2pct": 0.1,
        "T_gap_2pct": 0.1,
        "total_wall_sec": cold_tel["total_wall_sec"],
        "solver_run_sec": cold_tel["solver_run_sec"],
        "mip_node_count": cold_tel["mip_node_count"],
    }

    arm_budget = 8.0
    out_fb = _run_cut_only_arm(
        inst=inst,
        cut_domain=infeas_dom,
        q_hat=0.1,
        validity_kind=ValidityKind.FINITE_SAMPLE.value,
        cold_s1=cold_s1_mock,
        cold_truth=cold_rec,
        l_ref=float(cold_rec.dual_bound),
        time_limit=arm_budget,
        mip_rel_gap=1e-4,
        seed=7,
    )
    assert out_fb["fell_back_to_full_domain"] is True
    assert out_fb["remaining_budget_before_fallback_sec"] is not None
    # Unified deadline: fallback budget is strictly less than full arm_budget!
    assert out_fb["remaining_budget_before_fallback_sec"] < arm_budget
    assert abs(
        out_fb["remaining_budget_before_fallback_sec"]
        - max(0.0, arm_budget - out_fb["restricted_attempt_wall_sec"])
    ) < 1e-5
    assert out_fb["returned_subject_hash"] is not None
    assert out_fb["restricted_gap"] is None  # Fallback is full-domain, not restricted!

    # Subject-binding check for _restricted_incumbent_gap: out-of-domain incumbent MUST yield None!
    fake_rec = TruthRecord(
        instance_hash=inst.instance_hash,
        scenario_hash=inst.scenario_hash,
        solver_name="HiGHS",
        solver_version="test",
        status="optimal",
        primal_value=1000.0,
        dual_bound=999.0,
        mip_gap=0.001,
        feasibility_residual=0.0,
        integrality_residual=0.0,
        optimality_tolerance=1e-4,
        verification_cost=1.0,
        primal_solution=cold_rec.primal_solution,
        is_restricted_domain=True,
    )
    # cold_rec.primal_solution violates infeas_dom (y=0, e=e_bar)
    gap_out, sh_out, in_r_out = _restricted_incumbent_gap(fake_rec, infeas_dom)
    assert in_r_out is False
    assert gap_out is None
    assert sh_out is not None


# ---------------------------------------------------------------------------
# Public Facility Pairing, Y/YA BinaryAggregateCutDomain & Witness Finder
# ---------------------------------------------------------------------------

def test_public_facility_pairs_permutation_equivariant_no_index_parity() -> None:
    inst = instantiate_phase1a_instance(_make_tiny_spec(40500))
    orig_pairs = derive_public_facility_pairs(facility_coords=inst.facility_coords)
    assert len(orig_pairs) == inst.n_fac // 2
    # On TrackAPilotInstance with xi=0.03, nearest physical neighbors are the generated pairs
    assert orig_pairs == [(0, 1), (2, 3), (4, 5)]

    # Apply a non-trivial facility permutation breaking all (2p, 2p+1) parity!
    perm = np.array([5, 2, 0, 4, 1, 3], dtype=np.int64)
    inst_p = permute_instance(inst, perm)
    perm_pairs = derive_public_facility_pairs(facility_coords=inst_p.facility_coords)

    # Map original pairs through inverse permutation and compare as unordered sets of unordered pairs
    inv_perm = np.argsort(perm)
    expected_perm_pairs = sorted(
        (min(int(inv_perm[i]), int(inv_perm[j])), max(int(inv_perm[i]), int(inv_perm[j])))
        for i, j in orig_pairs
    )
    assert perm_pairs == expected_perm_pairs
    # Verify perm_pairs is NOT [(0,1),(2,3),(4,5)] (proving zero reliance on index parity!)
    assert perm_pairs != [(0, 1), (2, 3), (4, 5)]


def test_binary_aggregate_cut_domain_y_ya_dp_monotone_and_highs_enforcement() -> None:
    inst = instantiate_phase1a_instance(_make_tiny_spec(40600))
    ctx = build_structured_context(inst)
    pairs = derive_public_facility_pairs(facility_coords=inst.facility_coords)

    # Case 1: Zero single-variable fixing, yet pair constraint y_0+y_1 == 1 prunes >=50% of binary patterns!
    p_bin = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    dom_ya = BinaryAggregateCutDomain(
        ctx,
        q_hat=0.45,
        q_prob_bin=p_bin,
        pairs=pairs,
        include_total=True,
        s_ind=2.0,   # q_ind = 0.90 >= 0.5 => NO single variable fixed!
        s_pair=0.8,  # q_pair = 0.36 => mu_p=1.0 => [0.64, 1.36] => exact 1 per pair!
        s_total=2.0, # q_total = 0.90 => mu_T=3.0 => [3, 3]
    )
    vf = dom_ya.log_volume_and_fixing()
    assert vf["n_fixed_binaries"] == 0.0
    assert vf["n_pair_exact_one"] == 3.0
    assert vf["n_aggregate_rows"] >= 6.0

    # Exact DP count MUST match brute-force enumeration over all 2^6 = 64 binary vectors!
    brute_count = 0
    for bits in itertools.product((0, 1), repeat=inst.n_fac):
        yb = np.asarray(bits, dtype=np.float64)
        if dom_ya.contains_binary(yb):
            brute_count += 1
    assert brute_count == 8  # 2^3 = 8 choices with exact 1 open in each of 3 pairs
    assert int(round(vf["n_feasible_binary_patterns"])) == brute_count
    assert abs(vf["binary_combinatorial_pruned_fraction"] - (1.0 - 8.0 / 64.0)) < 1e-12

    # Continuous bounds MUST remain 100% untouched (NO uncalibrated e-box!)
    assert np.array_equal(dom_ya.lb_cut[ctx.cont_indices], dom_ya.ctx_lb[ctx.cont_indices])
    assert np.array_equal(dom_ya.ub_cut[ctx.cont_indices], dom_ya.ctx_ub[ctx.cont_indices])

    # Exported A_ub, b_ub MUST be enforced by HiGHS restricted MILP!
    rest_rec, _ = solve_milp_with_discovery(
        inst, cut_constraints=dom_ya, is_restricted_domain=True, time_limit=10.0, mip_rel_gap=1e-4
    )
    assert rest_rec.status == "optimal"
    assert rest_rec.primal_solution is not None
    assert dom_ya.contains(rest_rec.primal_solution, tol=1e-6)
    y_sol = np.round(rest_rec.primal_solution[: inst.n_fac])
    for i, j in pairs:
        assert int(y_sol[i] + y_sol[j]) == 1

    # Monotone widening widens ALL rows simultaneously, and q -> +inf removes ALL learned constraints
    dom_wide = dom_ya.rebuild_with_q_hat(1.5)
    assert dom_wide.is_superset_of(dom_ya)
    dom_inf = dom_ya.rebuild_with_q_hat(math.inf)
    assert dom_inf.is_superset_of(dom_wide)
    assert dom_inf.A_ub is None and dom_inf.b_ub is None
    assert dom_inf.domain_signature_hash() == FullDomainCut(ctx).domain_signature_hash()

    # Pure Y domain (pairs=(), include_total=False): no A_ub, no continuous shrinking
    dom_y = BinaryAggregateCutDomain(
        ctx, q_hat=0.60, q_prob_bin=np.array([0.9, 0.1, 0.5, 0.5, 0.8, 0.2]), pairs=(), include_total=False
    )
    assert dom_y.A_ub is None and dom_y.b_ub is None
    assert np.array_equal(dom_y.lb_cut[ctx.cont_indices], dom_y.ctx_lb[ctx.cont_indices])
    assert np.array_equal(dom_y.ub_cut[ctx.cont_indices], dom_y.ctx_ub[ctx.cont_indices])
    assert dom_y.binary_allowed_sets[0] == [1]
    assert dom_y.binary_allowed_sets[1] == [0]


def test_ya_single_witness_calibration_dominance_and_manifest_disjointness() -> None:
    # 1) Manifest disjointness check (101 fresh seeds disjoint from Pilot-48, Sweep-18, Phase 1A v1)
    ya_man = build_ya_trial_manifest()
    assert len(ya_man) == 101
    prior = (
        {int(r["seed"]) for r in build_pilot_48_manifest()}
        | {int(r["seed"]) for r in build_exp_sweep_18_manifest()}
        | {int(r["seed"]) for r in build_phase1a_tracka_manifest()}
    )
    ya_seeds = {int(r["seed"]) for r in ya_man}
    assert prior.isdisjoint(ya_seeds)
    assert len(ya_seeds) == 101

    # 2) GPT-6 Pro §4.3 single-witness score property: if S_YA(C, y*) <= q_hat, then y* in R_YA(C)
    trn_insts, trn_ctxs, trn_sols, (l1, _, _), _, _ = _build_fitted_tiny_models()
    ya_scales = freeze_binary_aggregate_scales_on_train_fold(trn_insts, trn_ctxs, trn_sols, max_rank=4)
    assert ya_scales["s_ind"] >= 0.15 and ya_scales["s_pair"] >= 0.15 and ya_scales["s_total"] >= 0.50

    cal_insts = [instantiate_phase1a_instance(_make_tiny_spec(40700 + i, idx=i)) for i in range(5)]
    cal_truths: List[TruthRecord] = []
    cal_pools: List[List[np.ndarray]] = []
    cal_specs: List[dict] = []
    for inst in cal_insts:
        rec, tel = solve_milp_with_discovery(inst, time_limit=10.0, mip_rel_gap=1e-4, random_seed=3)
        cal_truths.append(rec)
        cal_pools.append(tel["incumbent_pool"])
        ctx = build_structured_context(inst)
        st = l1.predict_marginal_stats(ctx)
        pairs_i = derive_public_facility_pairs(facility_coords=inst.facility_coords)
        cal_specs.append(
            {
                "bin_pred": st["bin_prob"],
                "pairs": pairs_i,
                "include_total": True,
                "s_ind": ya_scales["s_ind"],
                "s_pair": ya_scales["s_pair"],
                "s_total": ya_scales["s_total"],
            }
        )

    # Rejects restricted TruthRecord (P0-1)
    bad_tr = TruthRecord(**{**cal_truths[0].__dict__, "is_restricted_domain": True})
    with pytest.raises(ValueError, match="restricted-domain"):
        find_binary_aggregate_witness(cal_insts[0], bad_tr, cal_specs[0])

    # Witness finder never uses score-MIP dual bound & produces verified witness
    w_res = find_binary_aggregate_witness(
        cal_insts[0], cal_truths[0], cal_specs[0], relative_gap_r=0.02, time_limit=1.0, incumbent_pool=cal_pools[0]
    )
    assert w_res["used_score_mip_dual_bound"] is False
    assert w_res["witness_valid"] is True
    assert w_res["witness_x"] is not None

    # Witness score == S_YA(witness) and witness lies inside BinaryAggregateCutDomain(q_hat=score)
    q_w = float(w_res["score_upper_bound"])
    dom_w = BinaryAggregateCutDomain(
        build_structured_context(cal_insts[0]),
        q_hat=q_w,
        q_prob_bin=cal_specs[0]["bin_pred"],
        pairs=cal_specs[0]["pairs"],
        include_total=True,
        s_ind=ya_scales["s_ind"],
        s_pair=ya_scales["s_pair"],
        s_total=ya_scales["s_total"],
    )
    assert dom_w.contains(w_res["witness_x"], tol=1e-6)

    # Calibration suite Upper-Bound Dominance: q_adapt <= q_pool
    suite = run_binary_aggregate_witness_calibration_suite(
        cal_insts,
        cal_truths,
        cal_pools,
        cal_specs,
        relative_gap_r=0.02,
        delta_cut=0.20,
        short_mip_time_limit=1.0,
        adaptive_batch_budget_sec=10.0,
        run_uniform=False,
    )
    q_pool = suite["pool_only"]["split_conformal"]["q_hat"]
    q_adapt = suite["quantile_adaptive_hybrid"]["split_conformal"]["q_hat"]
    assert isinstance(q_pool, float) and isinstance(q_adapt, float)
    assert q_adapt <= q_pool + 1e-12


def test_decompose_mixed_score_identifies_controlling_continuous_block() -> None:
    inst = instantiate_phase1a_instance(_make_tiny_spec(40800))
    ctx = build_structured_context(inst)
    y = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    e = np.array([inst.max_expansion[0], 0.0, inst.max_expansion[2], 0.0, inst.max_expansion[4], 0.0])
    x = np.concatenate([y, e])
    p_bin = np.array([0.8, 0.2, 0.8, 0.2, 0.8, 0.2])
    mu_c = 0.5 * inst.max_expansion
    sig_c = 0.05 * inst.max_expansion  # Small std -> large continuous residual!
    dec = decompose_mixed_score(ctx, x, q_prob_bin=p_bin, mu_cont=mu_c, sigma_cont=sig_c, a_b=0.9, a_c=3.0)
    assert dec["controlling_block"] == "continuous"
    assert dec["controlling_coordinate"].startswith("e_")
    assert dec["continuous_score"] > dec["binary_score"]


def test_codex_round4_p1_monotone_ya_empty_fallback_len_guard_and_lp_deadline() -> None:
    """Regression tests for all 4 Codex Round-4 Tier-1 P1 findings."""
    from src.core.interfaces import StructuredContext
    # 1) Exact Codex counterexample: p=(0.4, 0.6), unit scales, raising q from 0.30 -> 0.45 -> 0.65 -> +inf
    ctx = StructuredContext(
        instance_id="codex_ya_monotone",
        global_features=np.zeros(1),
        item_features=np.zeros((2, 1)),
        variable_types=np.array(["bin", "bin"], dtype=object),
        bounds=(np.zeros(2), np.ones(2)),
    )
    probs = np.array([0.4, 0.6], dtype=np.float64)
    qs = [0.10, 0.30, 0.45, 0.65, 1.05, float("inf")]
    all_pts = [np.array([float(a), float(b)]) for a in (0, 1) for b in (0, 1)]
    prev_set = set()
    for qv in qs:
        dom = BinaryAggregateCutDomain(
            ctx,
            q_hat=qv,
            q_prob_bin=probs,
            pairs=[(0, 1)],
            include_total=True,
            s_ind=1.0,
            s_pair=1.0,
            s_total=1.0,
        )
        curr_set = {tuple(pt.tolist()) for pt in all_pts if dom.contains(pt)}
        assert prev_set.issubset(curr_set), f"Monotonicity violated at q={qv}: {prev_set} not <= {curr_set}"
        prev_set = curr_set
    assert len(prev_set) == 4

    # Also test fractional mu_p = 0.4 + 0.35 = 0.75 (empty aggregate interval at q=0.10 -> nearest int 1, monotone up)
    probs_frac = np.array([0.4, 0.35], dtype=np.float64)
    prev_set2 = set()
    for qv in [0.05, 0.20, 0.45, 0.70, 1.50, float("inf")]:
        dom2 = BinaryAggregateCutDomain(
            ctx,
            q_hat=qv,
            q_prob_bin=probs_frac,
            pairs=[(0, 1)],
            include_total=True,
            s_ind=1.0,
            s_pair=1.0,
            s_total=1.0,
        )
        curr_set2 = {tuple(pt.tolist()) for pt in all_pts if dom2.contains(pt)}
        assert prev_set2.issubset(curr_set2)
        prev_set2 = curr_set2
    assert len(prev_set2) == 4

    # 2) Equivalence guard rejects unequal-length signature lists sharing a prefix
    be_unequal = compute_guarded_witness_breakeven(
        delta_c_w=5.0,
        raw_online_savings=1.0,
        quality_dominates=True,
        quality_reason="ok",
        refined_domain_signatures=["sig_a", "sig_b"],
        pool_domain_signatures=["sig_a"],
    )
    assert be_unequal["equivalent_localization"] is False

    # 3) LP completion rejects tiny positive caller e_lb <= 1e-12 when y_i == 0 and honors time_limit <= 0
    inst = instantiate_phase1a_instance(_make_tiny_spec(40801))
    y_zero_first = np.array([0.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    tiny_lb = np.array([1e-15, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    res_tiny = solve_fixed_y_lp_completion(inst, y_zero_first, e_lb=tiny_lb)
    assert res_tiny["status_ok"] is False
    assert res_tiny["failure_reason"] == "caller_e_lb_incompatible_with_closed_facility"

    res_expired = solve_fixed_y_lp_completion(inst, y_zero_first, time_limit=0.0)
    assert res_expired["status_ok"] is False
    assert res_expired["failure_reason"] == "deadline_exhausted_before_lp"

    # 4) Track B delta_verify parity guard rejects != 0.05
    from src.benchmarks.track_b_paper1_residual import ensure_paper1_importable, run_trackb_arm
    ensure_paper1_importable()
    from v2_or.simulators.inventory_des import sample_inventory_tasks
    prob_b = sample_inventory_tasks(1, seed=20319999, horizons=(48,), shift_scale=1.0)[0]
    with pytest.raises(ValueError, match="delta_verify == 0.05"):
        run_trackb_arm(
            prob_b,
            arm_name="Cold-Cascade-KG",
            prior=None,
            fairness_view="equal_total_archive",
            m_src=20,
            m_trn=10,
            m_cal=10,
            slice_name="ID",
            seed=1,
            delta_verify=0.10,
        )
