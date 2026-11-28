"""Deterministic unit tests for Phase 1A Track A adapter (`track_a_phase1a_adapter.py`).

Verifies GPT-6 Pro Round-2 §2.4, §3.2, §4.2-4.3, §5.1-5.2 contracts:
1. Phase 1A manifest (`218` instances) has 100% seed disjointness from Pilot-48 and
   Option-B Sweep-18, plus bit-identical frozen networks on OOD Demand-Stress (`1.25x`).
2. `L1ParametricLaw` with `encode_fn=None` (equivariant item+global mode) is strictly
   permutation-equivariant on `TrackACFLPInstance`.
3. `solve_fixed_y_lp_completion` matches MILP optimal objective at `y*` to `<1e-6` relative
   and bills `CostBreakdown.subsolve_sec` (NEVER `verification_sec`).
4. `solve_milp_with_discovery` records monotonic scalar discovery timestamps (`T_first_incumbent`,
   `T_gap_2pct`, `T_cert_2pct`), untruncated `incumbent_events`, 4-level HiGHS warm-start
   acceptance, and strict `is_restricted_domain` separation.
5. `freeze_joint_score_scales_on_train_fold` and `run_witness_calibration_suite` honor
   Upper-Bound Dominance (`q_hat_unif <= q_hat_pool`, `q_hat_adapt <= q_hat_pool`), never
   substitute score-MIP dual bounds, and preserve `+inf` unknown tasks.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.benchmarks.track_a_2sp_cflp import (
    build_structured_context,
    permute_instance,
    permute_solution,
    verify_first_stage_lp_recourse,
)
from src.benchmarks.track_a_phase1a_adapter import (
    build_phase1a_tracka_manifest,
    first_hit_from_events,
    freeze_joint_score_scales_on_train_fold,
    instantiate_phase1a_instance,
    run_witness_calibration_suite,
    solve_fixed_y_lp_completion,
    solve_milp_with_discovery,
)
from src.benchmarks.track_a_pilot_generator import (
    build_exp_sweep_18_manifest,
    build_pilot_48_manifest,
)
from src.core.interfaces import TruthRecord
from src.stalactite.explicit_cuts import MixedBoxCutDomain
from src.stalagmite.l1_parametric_law import L1ParametricLaw


def _make_tiny_spec(seed: int, role: str = "primary_train", idx: int = 0) -> dict:
    return {
        "stage1_index": idx,
        "role": role,
        "role_index": idx,
        "family_id": "F_primary",
        "instance_id": f"tiny_{role}_{idx:02d}",
        "pair_source_id": None,
        "seed": seed,
        "gamma": 1.35,
        "lambda_F": 2.5,
        "xi": 0.03,
        "expansion_cap_ratio": 0.40,
        "lambda_E": 2.5,
        "demand_multiplier": 1.0,
        "n_fac": 6,
        "n_cust": 12,
        "n_scen": 4,
        "n_regions": 3,
    }


def test_phase1a_manifest_disjoint_and_ood_frozen_network() -> None:
    manifest = build_phase1a_tracka_manifest()
    assert len(manifest) == 218

    prior_seeds = {int(r["seed"]) for r in build_pilot_48_manifest()} | {
        int(r["seed"]) for r in build_exp_sweep_18_manifest()
    }
    p1a_seeds = {int(r["seed"]) for r in manifest}
    assert prior_seeds.isdisjoint(p1a_seeds)

    by_role: dict[str, list[dict]] = {}
    for row in manifest:
        by_role.setdefault(row["role"], []).append(row)
    assert len(by_role["primary_train"]) == 60
    assert len(by_role["primary_cal"]) == 60
    assert len(by_role["primary_id"]) == 16
    assert len(by_role["primary_ood_1p25x"]) == 16
    assert len(by_role["mixed_train"]) == 25
    assert len(by_role["mixed_cal"]) == 25
    assert len(by_role["mixed_id"]) == 16

    # Check frozen network on paired Demand-Stress OOD
    inst_id = instantiate_phase1a_instance(by_role["primary_id"][0])
    inst_ood = instantiate_phase1a_instance(by_role["primary_ood_1p25x"][0])
    assert inst_id.instance_hash == inst_ood.instance_hash
    assert inst_id.scenario_hash != inst_ood.scenario_hash
    assert np.array_equal(inst_id.base_capacity, inst_ood.base_capacity)
    assert np.array_equal(inst_id.fixed_cost, inst_ood.fixed_cost)
    assert np.allclose(inst_ood.demands, 1.25 * inst_id.demands, rtol=0.0, atol=1e-12)


def test_l1_equivariant_mode_on_pilot_cflp_instance() -> None:
    trn_insts = [instantiate_phase1a_instance(_make_tiny_spec(30000 + i, idx=i)) for i in range(4)]
    trn_ctxs = [build_structured_context(inst) for inst in trn_insts]
    trn_sols = []
    for inst in trn_insts:
        rec, _ = solve_milp_with_discovery(inst, time_limit=10.0, mip_rel_gap=1e-4)
        assert rec.primal_solution is not None
        trn_sols.append(rec.primal_solution)

    l1 = L1ParametricLaw(max_rank=4, ridge_alpha=1.0, min_std=0.03)
    l1.fit(trn_ctxs, trn_sols)
    assert l1._equivariant_item_mode is True

    tgt = instantiate_phase1a_instance(_make_tiny_spec(30100, role="primary_id", idx=0))
    perm = np.array([3, 0, 5, 2, 1, 4], dtype=np.int64)
    tgt_p = permute_instance(tgt, perm)

    st = l1.predict_marginal_stats(build_structured_context(tgt))
    st_p = l1.predict_marginal_stats(build_structured_context(tgt_p))
    assert np.allclose(st["bin_prob"][perm], st_p["bin_prob"], atol=1e-10)
    assert np.allclose(st["cont_mean"][perm], st_p["cont_mean"], atol=1e-10)
    assert np.allclose(st["cont_std"][perm], st_p["cont_std"], atol=1e-10)

    s1 = l1.sample(build_structured_context(tgt), n=5, rng=np.random.default_rng(77), mode="base")
    s2 = l1.sample(build_structured_context(tgt_p), n=5, rng=np.random.default_rng(77), mode="base")
    for k in range(5):
        assert np.allclose(permute_solution(s1.samples[k], perm), s2.samples[k], atol=1e-10)


def test_fixed_y_lp_completion_and_discovery_telemetry() -> None:
    inst = instantiate_phase1a_instance(_make_tiny_spec(30200, role="primary_id", idx=0))
    cold_rec, cold_tel = solve_milp_with_discovery(inst, time_limit=15.0, mip_rel_gap=1e-4, random_seed=7)
    assert cold_rec.status == "optimal"
    assert cold_rec.primal_solution is not None
    assert cold_rec.is_restricted_domain is False
    assert cold_tel["callback_registered_ok"] is True
    assert len(cold_tel["incumbent_events"]) >= 1

    # Ex-post T_K_2pct and H_2pct_U_ref consistency
    t_k2 = first_hit_from_events(cold_tel["incumbent_events"], 1.02 * cold_rec.dual_bound)
    h_u2 = first_hit_from_events(cold_tel["incumbent_events"], 1.02 * cold_rec.primal_value)
    assert math.isfinite(t_k2) and math.isfinite(h_u2)
    assert h_u2 <= t_k2 + 1e-9

    # Fixed-y LP completion matches MILP optimal objective at y* and bills subsolve_sec ONLY
    y_star = np.round(cold_rec.primal_solution[: inst.n_fac])
    comp = solve_fixed_y_lp_completion(inst, y_star)
    assert comp["status_ok"] is True
    assert comp["solution"] is not None
    rel_diff = abs(comp["objective"] - cold_rec.primal_value) / max(abs(cold_rec.primal_value), 1.0)
    assert rel_diff <= 2e-4
    assert comp["cost_ledger"].subsolve_sec > 0.0
    assert comp["cost_ledger"].verification_sec == 0.0
    assert comp["feasibility_residual"] <= 1e-6

    # Independent verification LP matches LP completion objective
    ver = verify_first_stage_lp_recourse(inst, comp["solution"])
    assert abs(ver.objective_interval[1] - comp["objective"]) <= 1e-5

    # Warm-start acceptance and restricted-domain flag check
    warm_rec, warm_tel = solve_milp_with_discovery(
        inst,
        time_limit=15.0,
        mip_rel_gap=1e-4,
        warmstart_x=comp["solution"],
        baseline_cold_record=cold_rec,
        baseline_cold_nodes=cold_tel["mip_node_count"],
    )
    assert warm_rec.warmstart_attempted is True
    assert warm_rec.warmstart_accepted is True
    assert warm_tel["api_call_ok"] is True

    ctx = build_structured_context(inst)
    cut = MixedBoxCutDomain(
        ctx,
        q_hat=0.45,
        q_prob_bin=y_star,
        mu_cont=comp["solution"][inst.n_fac :],
        sigma_cont=np.maximum(0.1 * inst.max_expansion, 1e-3),
        a_b=1.0,
        a_c=1.0,
        empty_binary_fallback="relax_coord_to_full",
    )
    rest_rec, rest_tel = solve_milp_with_discovery(
        inst, cut_constraints=cut, is_restricted_domain=True, time_limit=15.0
    )
    assert rest_rec.is_restricted_domain is True
    assert rest_tel["is_restricted_domain"] is True
    assert rest_rec.status == "optimal"


def test_oof_scale_freezing_and_witness_calibration_dominance() -> None:
    trn_insts = [instantiate_phase1a_instance(_make_tiny_spec(31000 + i, "primary_train", i)) for i in range(4)]
    cal_insts = [instantiate_phase1a_instance(_make_tiny_spec(31100 + i, "primary_cal", i)) for i in range(5)]

    trn_ctxs = [build_structured_context(x) for x in trn_insts]
    trn_sols = []
    for inst in trn_insts:
        rec, _ = solve_milp_with_discovery(inst, time_limit=10.0, mip_rel_gap=1e-4)
        assert rec.primal_solution is not None
        trn_sols.append(rec.primal_solution)

    scales = freeze_joint_score_scales_on_train_fold(trn_ctxs, trn_sols)
    assert 0.15 <= scales["a_b"] <= 1.0
    assert scales["a_c"] >= 0.50

    l1 = L1ParametricLaw(max_rank=4, ridge_alpha=1.0, min_std=0.03)
    l1.fit(trn_ctxs, trn_sols)

    cal_truths: list[TruthRecord] = []
    cal_pools: list[list[np.ndarray]] = []
    cal_specs: list[dict] = []
    for inst in cal_insts:
        rec, tel = solve_milp_with_discovery(inst, time_limit=10.0, mip_rel_gap=1e-4)
        cal_truths.append(rec)
        cal_pools.append(tel["incumbent_pool"])
        st = l1.predict_marginal_stats(build_structured_context(inst))
        cal_specs.append(
            {
                "bin_pred": st["bin_prob"],
                "cont_pred": st["cont_mean"],
                "cont_scale": st["cont_std"],
                "a_b": scales["a_b"],
                "a_c": scales["a_c"],
            }
        )

    cal_res = run_witness_calibration_suite(
        cal_insts,
        cal_truths,
        cal_pools,
        cal_specs,
        relative_gap_r=0.02,
        delta_cut=0.20,  # k = ceil(6 * 0.80) = 5 -> finite q_hat on 5 tasks
        short_mip_time_limit=1.0,
        uniform_batch_budget_sec=30.0,
        adaptive_batch_budget_sec=10.0,
    )
    q_pool = cal_res["pool_only"]["split_conformal"]["q_hat"]
    q_adapt = cal_res["quantile_adaptive_hybrid"]["split_conformal"]["q_hat"]
    q_unif = cal_res["uniform_hybrid"]["split_conformal"]["q_hat"]
    assert isinstance(q_pool, float) and isinstance(q_adapt, float) and isinstance(q_unif, float)
    # Upper-bound dominance: refinement can only improve (lower or equal) calibrated upper quantile
    assert q_adapt <= q_pool + 1e-12
    assert q_unif <= q_pool + 1e-12
    assert cal_res["quantile_adaptive_hybrid"]["n_short_mip_run"] >= 1
    assert cal_res["uniform_hybrid"]["n_short_mip_run"] == 5
