"""Unit & contract wiring tests for Track A (`highspy`), Phase 0 profiling, and Stalagmites.

Verifies all v1.2.1 requirements assigned to `carbon-tracka-highspy`:
1. Isolated `.venv_bmp` `highspy` version & strict `threads = 1` / `torch_num_threads = 1`.
2. Permutation equivariance of Track A `StructuredContext`, `encode_solution`, `decode_solution`,
   and objective invariance + P0-7 distinct `distance_moved` vs `objective_delta_bound`.
3. Exact agreement between full MILP primal value and `verify_first_stage_lp_recourse`.
4. Real `setSolution` telemetry for both valid warm-start and infeasible negative candidates.
5. P0-1 `find_epsilon_opt_witness` verification, `unknown`/`+inf` handling, and `is_restricted_domain=True`
   certificate separation guard.
6. All 3 Stalagmites (`L1ParametricLaw`, `L2AnalyticGMM`, `L2NeuralCFM`) fit, sample, online update,
   rank/space_mode invariants, and exact `SamplingSemantics` (P0-4).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import highspy
import numpy as np
import pytest
import torch

from src.benchmarks.track_a_2sp_cflp import (
    build_structured_context,
    create_demand_stress_instance,
    decode_solution,
    encode_solution,
    evaluate_surrogate_score,
    track_a_latent_stats_to_native,
    find_epsilon_opt_witness,
    generate_track_a_instance,
    get_highspy_version,
    permute_instance,
    permute_solution,
    repair_candidate,
    solve_full_milp,
    solve_full_milp_with_telemetry,
    solve_restricted_milp,
    verify_first_stage_lp_recourse,
)
from src.core.interfaces import (
    CutDomain,
    CutGeometry,
    ProjectionResult,
    ProtectedReferenceRule,
    RepairResult,
    SampleResult,
    SamplingSemantics,
    TruthRecord,
    ValidityKind,
    VerificationDecision,
    VerificationScope,
)
from src.stalagmite import L1ParametricLaw, L2AnalyticGMM, L2NeuralCFM


class _DummyBoxCut(CutDomain):
    """Minimal self-contained CutDomain for testing Stalagmite SamplingSemantics contracts."""

    geometry = CutGeometry.MIXED_INTEGER
    protected_reference_rule = ProtectedReferenceRule.SET_EPSILON_NEAR_OPT
    sampling_semantics = SamplingSemantics.BOX_UNIFORM

    def __init__(self, lb: np.ndarray, ub: np.ndarray, n_bin: int, fix_zero_idx: List[int]) -> None:
        self.lb = lb.copy()
        self.ub = ub.copy()
        self.n_bin = n_bin
        self.fix_zero_idx = set(fix_zero_idx)
        for idx in self.fix_zero_idx:
            self.ub[idx] = 0.0

    def contains(self, x: np.ndarray, tol: float = 1e-9) -> bool:
        arr = np.asarray(x, dtype=np.float64).ravel()
        if np.any(arr < self.lb - tol) or np.any(arr > self.ub + tol):
            return False
        y = arr[: self.n_bin]
        if np.any(np.minimum(np.abs(y), np.abs(y - 1.0)) > tol):
            return False
        return True

    def project_continuous(self, x: np.ndarray) -> ProjectionResult:
        arr = np.asarray(x, dtype=np.float64).ravel().copy()
        orig = arr.copy()
        arr[self.n_bin :] = np.clip(arr[self.n_bin :], self.lb[self.n_bin :], self.ub[self.n_bin :])
        res = float(np.linalg.norm(arr - orig))
        return ProjectionResult(x_proj=arr, residual=res, iterations=1, status="exact", wall_sec=1e-5)

    def sample(self, n: int, rng: np.random.Generator) -> SampleResult:
        out = np.zeros((n, self.lb.size), dtype=np.float64)
        for j in range(self.n_bin):
            if j not in self.fix_zero_idx:
                out[:, j] = rng.integers(0, 2, size=n).astype(np.float64)
        out[:, self.n_bin :] = rng.uniform(
            self.lb[self.n_bin :], self.ub[self.n_bin :], size=(n, self.lb.size - self.n_bin)
        )
        return SampleResult(samples=out, sampling_semantics=SamplingSemantics.BOX_UNIFORM, wall_sec=1e-5)

    def repair_discrete(self, x: np.ndarray, budget: float = 1.0) -> RepairResult:
        arr = np.asarray(x, dtype=np.float64).ravel().copy()
        orig = arr.copy()
        arr[: self.n_bin] = (arr[: self.n_bin] >= 0.5).astype(np.float64)
        for idx in self.fix_zero_idx:
            arr[idx] = 0.0
        arr[self.n_bin :] = np.clip(arr[self.n_bin :], self.lb[self.n_bin :], self.ub[self.n_bin :])
        return RepairResult(
            solution=arr,
            status="feasible",
            distance_moved=float(np.linalg.norm(arr - orig)),
            objective_delta_bound=None,
            wall_sec=1e-5,
        )

    def export_solver_constraints(self) -> Dict[str, Any]:
        allowed = [[0] if j in self.fix_zero_idx else [0, 1] for j in range(self.n_bin)]
        return {"lb": self.lb, "ub": self.ub, "binary_allowed_sets": allowed}

    def log_volume_and_fixing(self) -> Dict[str, float]:
        return {
            "log_volume_ratio": -0.2,
            "binary_fixing_fraction": len(self.fix_zero_idx) / max(self.n_bin, 1),
        }


def test_isolated_highspy_env_and_single_thread() -> None:
    ver = get_highspy_version()
    assert ver and ver != "unknown"
    highspy_path = Path(highspy.__file__).resolve()
    assert ".venv_bmp" in str(highspy_path), f"highspy must resolve inside .venv_bmp, got {highspy_path}"
    assert ".venv_bmp" in str(Path(sys.prefix).resolve())

    inst = generate_track_a_instance("thread_chk", n_fac=6, n_cust=12, n_scen=4, seed=11)
    _, tel = solve_full_milp_with_telemetry(inst, time_limit=10.0, auto_compare_cold=False)
    assert tel["threads"] == 1


def test_track_a_permutation_equivariance_and_p0_7_repair_units() -> None:
    inst = generate_track_a_instance("eq_test", n_fac=12, n_cust=24, n_scen=8, seed=202)
    ctx = build_structured_context(inst)
    assert ctx.d_bin == 12 and ctx.d_cont == 12 and ctx.dim == 24

    rng = np.random.default_rng(99)
    perm = rng.permutation(12)
    inst_p = permute_instance(inst, perm)
    ctx_p = build_structured_context(inst_p)

    # Global features must be strictly invariant under facility permutation
    np.testing.assert_allclose(ctx.global_features, ctx_p.global_features, rtol=1e-12, atol=1e-12)
    # Item features must permute equivariantly
    np.testing.assert_allclose(ctx.item_features[perm], ctx_p.item_features, rtol=1e-12, atol=1e-12)

    y = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 0], dtype=np.float64)
    u = y * (0.4 * inst.max_expansion)
    x = np.concatenate([y, u])
    x_p = permute_solution(x, perm)

    # Objective invariance
    v1 = verify_first_stage_lp_recourse(inst, x)
    v2 = verify_first_stage_lp_recourse(inst_p, x_p)
    assert v1.decision == VerificationDecision.VERIFIED_FEASIBLE
    assert v2.decision == VerificationDecision.VERIFIED_FEASIBLE
    assert abs(v1.objective_interval[0] - v2.objective_interval[0]) <= 1e-8

    # Canonical encoding invariance & exact round-trip decoding
    z1 = encode_solution(ctx, x)
    z2 = encode_solution(ctx_p, x_p)
    np.testing.assert_allclose(z1, z2, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(decode_solution(ctx, z1, np.random.default_rng(1)), x, atol=1e-9)

    # Equivariant decoding from arbitrary latent vector z
    z_rand = rng.standard_normal(24)
    dec_orig = decode_solution(ctx, z_rand, np.random.default_rng(7))
    dec_perm = decode_solution(ctx_p, z_rand, np.random.default_rng(7))
    np.testing.assert_allclose(permute_solution(dec_orig, perm), dec_perm, rtol=1e-12, atol=1e-12)

    # P0-7: repair_candidate reports distinct geometric distance_moved vs cost objective_delta_bound
    raw_bad = x.copy()
    raw_bad[1] = 0.0  # Closed facility
    raw_bad[12 + 1] = 0.8 * inst.max_expansion[1]  # Positive expansion on closed facility
    rep = repair_candidate(ctx, raw_bad, budget=0.0)
    assert rep.status == "feasible"
    assert rep.distance_moved > 0.0
    assert rep.objective_delta_bound is not None
    assert rep.objective_delta_bound > rep.distance_moved  # Distinct monetary cost scale (M_pen * du)
    v_rep = verify_first_stage_lp_recourse(inst, rep.solution)
    assert v_rep.decision == VerificationDecision.VERIFIED_FEASIBLE


def test_milp_vs_lp_recourse_exact_agreement_and_infeasible_rejection() -> None:
    inst = generate_track_a_instance("milp_lp_match", n_fac=12, n_cust=24, n_scen=8, seed=303)
    truth = solve_full_milp(inst, time_limit=20.0, mip_rel_gap=1e-5, auto_compare_cold=False)
    assert truth.status == "optimal"
    assert not truth.is_restricted_domain
    assert truth.primal_solution is not None
    assert truth.feasibility_residual <= 1e-6
    assert truth.integrality_residual <= 1e-6

    ver = verify_first_stage_lp_recourse(inst, truth.primal_solution)
    assert ver.decision == VerificationDecision.VERIFIED_FEASIBLE
    assert ver.validity_kind == ValidityKind.DETERMINISTIC
    assert ver.scope == VerificationScope.FULL_POINT
    assert not ver.authorizes_hard_exclusion(VerificationScope.FULL_POINT)
    assert abs(ver.objective_interval[0] - truth.primal_value) <= 1e-4

    # Infeasible coupling candidate -> PROVEN_INFEASIBLE (authorizes FULL_POINT exclusion ONLY with matching provenance)
    bad_x = np.zeros(24, dtype=np.float64)
    bad_x[12] = 5.0
    ver_bad = verify_first_stage_lp_recourse(inst, bad_x)
    assert ver_bad.decision == VerificationDecision.PROVEN_INFEASIBLE
    assert ver_bad.instance_hash == inst.instance_hash
    assert ver_bad.authorizes_hard_exclusion(
        VerificationScope.FULL_POINT,
        target_instance_hash=inst.instance_hash,
        target_subject=bad_x,
    )
    assert not ver_bad.authorizes_hard_exclusion(VerificationScope.FULL_POINT)
    assert not ver_bad.authorizes_hard_exclusion(
        VerificationScope.FULL_POINT,
        target_instance_hash="wrong_hash",
        target_subject=bad_x,
    )
    assert not ver_bad.authorizes_hard_exclusion(
        VerificationScope.BINARY_CONFIGURATION,
        target_instance_hash=inst.instance_hash,
        target_subject=bad_x[:12],
    )


def test_set_solution_valid_and_infeasible_telemetry() -> None:
    inst = generate_track_a_instance("ws_test", n_fac=12, n_cust=24, n_scen=8, seed=1001)
    cold_truth, cold_tel = solve_full_milp_with_telemetry(
        inst, time_limit=20.0, mip_rel_gap=1e-4, warmstart_x=None, auto_compare_cold=False
    )
    assert cold_truth.primal_solution is not None

    # 1. Valid feasible warm-start
    warm_truth, warm_tel = solve_full_milp_with_telemetry(
        inst,
        time_limit=20.0,
        mip_rel_gap=1e-4,
        warmstart_x=cold_truth.primal_solution,
        baseline_cold_record=cold_truth,
        baseline_cold_nodes=int(cold_tel["mip_node_count"]),
    )
    assert warm_truth.warmstart_attempted is True
    assert warm_tel["api_call_ok"] is True
    assert warm_tel["candidate_feasible"] is True
    assert warm_tel["highs_assessed_exact_feasible"] is True
    assert warm_truth.warmstart_accepted is True
    assert isinstance(warm_truth.warmstart_improved, bool)
    assert abs(warm_truth.primal_value - cold_truth.primal_value) <= 1e-3 * abs(cold_truth.primal_value)

    # 2a. Row-infeasible integer warm-start (y_1=0, u_1=u_max > 0):
    #     Demonstrates why GPT-6 Pro §4.2 separates api_call_ok from warmstart_accepted:
    #     setSolution() returns kOk (api_call_ok=True), yet candidate_feasible=False and HiGHS rejects it!
    row_bad_ws = cold_truth.primal_solution.copy()
    row_bad_ws[1] = 0.0
    row_bad_ws[13] = float(inst.max_expansion[1])
    rb_truth, rb_tel = solve_full_milp_with_telemetry(
        inst,
        time_limit=20.0,
        mip_rel_gap=1e-4,
        warmstart_x=row_bad_ws,
        baseline_cold_record=cold_truth,
        baseline_cold_nodes=int(cold_tel["mip_node_count"]),
    )
    assert rb_truth.warmstart_attempted is True
    assert rb_tel["api_call_ok"] is True
    assert rb_tel["candidate_feasible"] is False
    assert rb_tel["highs_assessed_exact_feasible"] is False
    assert rb_truth.warmstart_accepted is False
    assert rb_truth.warmstart_improved is False

    # 2b. Fractional non-integer warm-start (y_0 = 0.5):
    #     Rejected directly at the setSolution() API boundary (api_call_ok=False)!
    frac_bad_ws = cold_truth.primal_solution.copy()
    frac_bad_ws[0] = 0.5
    fb_truth, fb_tel = solve_full_milp_with_telemetry(
        inst,
        time_limit=20.0,
        mip_rel_gap=1e-4,
        warmstart_x=frac_bad_ws,
        baseline_cold_record=cold_truth,
        baseline_cold_nodes=int(cold_tel["mip_node_count"]),
    )
    assert fb_truth.warmstart_attempted is True
    assert fb_tel["api_call_ok"] is False
    assert fb_tel["candidate_feasible"] is False
    assert fb_truth.warmstart_accepted is False
    assert fb_truth.warmstart_improved is False


def test_p0_1_witness_and_restricted_domain_separation() -> None:
    inst = generate_track_a_instance("wit_test", n_fac=12, n_cust=24, n_scen=8, seed=404)
    full_truth = solve_full_milp(inst, time_limit=20.0, mip_rel_gap=1e-4, auto_compare_cold=False)
    assert full_truth.primal_solution is not None

    weights = np.concatenate([np.ones(12), np.full(12, 0.05)])
    eps_opt = 0.03 * abs(full_truth.primal_value)
    wit = find_epsilon_opt_witness(inst, full_truth, weights, epsilon_opt=eps_opt, time_limit=10.0)
    assert wit["status"] == "verified"
    assert wit["witness_valid"] is True
    assert wit["used_score_mip_dual_bound"] is False
    assert wit["offline_witness_sec"] > 0.0
    assert np.isfinite(wit["score_upper_bound"])
    # P0-1 strict witness bound (zero positive slack above L_i + eps_opt, Codex Finding #1)
    assert wit["witness_objective"] <= full_truth.dual_bound + eps_opt
    # Witness optimizing score over K_i(eps_opt) must achieve score <= incumbent's score
    inc_score = float(np.dot(weights, full_truth.primal_solution))
    assert wit["score_upper_bound"] <= inc_score + 1e-6

    # Restricted-domain solve must set is_restricted_domain=True and have strictly higher bound
    opt_y = np.round(full_truth.primal_solution[:12]).astype(int)
    open_ids = [int(i) for i in np.flatnonzero(opt_y == 1)]
    ctx = build_structured_context(inst)
    lb, ub = ctx.bounds
    cut = _DummyBoxCut(lb=lb, ub=ub, n_bin=12, fix_zero_idx=open_ids[:-1])
    rest_truth = solve_restricted_milp(inst, cut, time_limit=15.0, mip_rel_gap=1e-4)
    assert rest_truth.is_restricted_domain is True
    assert rest_truth.dual_bound > full_truth.dual_bound + 1.0

    # P0-1 guard: restricted TruthRecord must be rejected by find_epsilon_opt_witness
    with pytest.raises(ValueError, match="restricted-domain"):
        find_epsilon_opt_witness(inst, rest_truth, weights, epsilon_opt=eps_opt)

    # Empty K_i(epsilon_opt) / unclosed gap -> status="unknown" and score_upper_bound=+inf
    fake_unclosed = TruthRecord(
        instance_hash=inst.instance_hash,
        scenario_hash=inst.scenario_hash,
        solver_name="HiGHS",
        solver_version=get_highspy_version(),
        status="time_limit",
        primal_value=full_truth.primal_value * 1.5,
        dual_bound=full_truth.dual_bound * 0.5,
        mip_gap=0.66,
        feasibility_residual=0.0,
        integrality_residual=0.0,
        optimality_tolerance=1e-4,
        verification_cost=0.01,
        primal_solution=full_truth.primal_solution,
        is_restricted_domain=False,
    )
    wit_unk = find_epsilon_opt_witness(inst, fake_unclosed, weights, epsilon_opt=0.0, time_limit=3.0)
    assert wit_unk["status"] == "unknown"
    assert wit_unk["witness_valid"] is False
    assert np.isinf(wit_unk["score_upper_bound"])


def test_all_three_stalagmites_contracts_and_semantics() -> None:
    rng = np.random.default_rng(777)
    contexts = []
    solutions = []
    for k in range(5):
        inst = generate_track_a_instance(f"st_trn_{k}", n_fac=8, n_cust=16, n_scen=4, seed=600 + k)
        ctx = build_structured_context(inst)
        y = (inst.fixed_cost < np.median(inst.fixed_cost)).astype(np.float64)
        u = y * (0.35 * inst.max_expansion)
        contexts.append(ctx)
        solutions.append(np.concatenate([y, u]))

    target_inst = generate_track_a_instance("st_tgt", n_fac=8, n_cust=16, n_scen=4, seed=699)
    target_ctx = build_structured_context(target_inst)
    lb, ub = target_ctx.bounds
    cut = _DummyBoxCut(lb=lb, ub=0.8 * ub, n_bin=8, fix_zero_idx=[0])

    # Check rank cap on L1: n_train=5, max_rank=10 -> effective_rank <= 4
    l1 = L1ParametricLaw(max_rank=10)
    l2a = L2AnalyticGMM(n_components=2, use_langevin=False)
    l2n_r = L2NeuralCFM(space_mode="latent_r", latent_r=3, n_epochs=40, ode_steps=8)
    l2n_d = L2NeuralCFM(space_mode="full_d", n_epochs=40, ode_steps=8)

    assert l2n_r.uses_latent_flow is True
    assert l2n_r.low_rank_manifold_theorem_applicable is False
    assert l2n_d.low_rank_manifold_theorem_applicable is False

    for model in (l1, l2a, l2n_r, l2n_d):
        cb = model.fit(contexts, solutions, encode_fn=encode_solution, rng=rng)
        assert cb.offline_fit_sec > 0.0

        # Critical P0-4 check: mode="base" MUST emit BASE_GENERATOR even if cut_domain is provided!
        s_base = model.sample(
            target_ctx, n=5, rng=rng, cut_domain=cut, mode="base", decode_fn=decode_solution
        )
        assert s_base.sampling_semantics == SamplingSemantics.BASE_GENERATOR
        assert s_base.samples.shape == (5, 16)

        # Exact rejection against cut_domain
        s_rej = model.sample(
            target_ctx,
            n=3,
            rng=rng,
            cut_domain=cut,
            mode="rejection",
            decode_fn=decode_solution,
        )
        if not s_rej.metadata.get("rejection_exhausted", False):
            assert s_rej.sampling_semantics == SamplingSemantics.EXACT_CONDITIONAL_REJECTION
            for row in s_rej.samples:
                assert cut.contains(row)

        # Continuous projection pushforward
        s_proj = model.sample(
            target_ctx, n=4, rng=rng, cut_domain=cut, mode="project", decode_fn=decode_solution
        )
        assert s_proj.sampling_semantics == SamplingSemantics.PROJECTED_PUSHFORWARD

        # Repaired pushforward
        s_rep = model.sample(
            target_ctx,
            n=4,
            rng=rng,
            cut_domain=cut,
            mode="repair",
            decode_fn=decode_solution,
            repair_fn=repair_candidate,
        )
        assert s_rep.sampling_semantics == SamplingSemantics.REPAIRED_PUSHFORWARD

        # Online update + collapse warning check
        diag = model.update_online(
            target_ctx,
            solutions[:3],
            [100.0, 105.0, 112.0],
            encode_fn=encode_solution,
        )
        assert set(diag.keys()) == {"effective_n", "variance_ratio", "collapse_warning"}
        assert diag["effective_n"] > 1.0

        # Degenerate extreme objective spike -> effective_n ~ 1.0 -> collapse_warning == 1.0
        diag_collapse = model.update_online(
            target_ctx,
            [solutions[0], solutions[0], solutions[1]],
            [1.0, 1e6, 1e6],
            encode_fn=encode_solution,
        )
        assert diag_collapse["collapse_warning"] == 1.0

    assert l1.effective_rank <= min(l1.max_rank, len(contexts) - 1, l1.latent_dim)
    assert torch.get_num_threads() == 1

    # Optional Langevin MCMC flag on L2AnalyticGMM -> APPROXIMATE_CONDITIONAL_MCMC
    l2_mcmc = L2AnalyticGMM(n_components=2, use_langevin=True, langevin_steps=5)
    l2_mcmc.fit(contexts, solutions, encode_fn=encode_solution, decode_fn=decode_solution, rng=rng)
    s_mcmc = l2_mcmc.sample(
        target_ctx, n=3, rng=rng, cut_domain=cut, mode="base"
    )
    assert s_mcmc.sampling_semantics == SamplingSemantics.APPROXIMATE_CONDITIONAL_MCMC


def test_end_to_end_bidirectional_loop_with_stalactite_and_tracka_highspy() -> None:
    """Verify seamless cross-module integration with MixedBoxCutDomain & BidirectionalLoop."""
    from src.core.interfaces import RiskAccounts
    from src.rendezvous.bidirectional_loop import BidirectionalLoop
    from src.stalactite.explicit_cuts import MixedBoxCutDomain

    rng = np.random.default_rng(1234)
    trn_ctxs, trn_sols = [], []
    for k in range(5):
        inst = generate_track_a_instance(f"e2e_trn_{k}", n_fac=8, n_cust=16, n_scen=4, seed=800 + k)
        trn_ctxs.append(build_structured_context(inst))
        y = (inst.fixed_cost < np.median(inst.fixed_cost)).astype(np.float64)
        trn_sols.append(np.concatenate([y, y * (0.4 * inst.max_expansion)]))

    l1 = L1ParametricLaw(max_rank=3)
    l1.fit(trn_ctxs, trn_sols, encode_fn=encode_solution, decode_fn=decode_solution, rng=rng, stats_to_native_fn=track_a_latent_stats_to_native)
    l2a = L2AnalyticGMM(n_components=2)
    l2a.fit(trn_ctxs, trn_sols, encode_fn=encode_solution, decode_fn=decode_solution, rng=rng)

    tgt_inst = generate_track_a_instance("e2e_tgt", n_fac=8, n_cust=16, n_scen=4, seed=899)
    tgt_ctx = build_structured_context(tgt_inst)
    stats = l1.predict_marginal_stats(tgt_ctx)

    cut_dom = MixedBoxCutDomain(
        context=tgt_ctx,
        q_hat=0.80,
        q_prob_bin=stats["bin_prob"],
        mu_cont=stats["cont_mean"],
        sigma_cont=stats["cont_std"],
        a_b=1.0,
        a_c=2.0,
    )
    rest_rec = solve_restricted_milp(tgt_inst, cut_dom, time_limit=10.0)
    assert rest_rec.is_restricted_domain is True

    loop = BidirectionalLoop(
        context=tgt_ctx,
        initial_cut_domain=cut_dom,
        risk_accounts=RiskAccounts(delta_cut=0.05, delta_verify=0.05, baseline_budget_share=0.25),
        total_budget=8,
        evaluate_and_verify_fn=lambda c, x, br, d_slot: (
            lambda v: (v.objective_interval[1], v)
        )(verify_first_stage_lp_recourse(tgt_inst, x)),
        initial_q_hat=0.80,
        stalagmite=l2a,
        stalagmite_mode="base",
        repair_fn=lambda c, x: repair_candidate(c, x, budget=1.0),
        objective_is_deterministic=True,
    )
    run_res = loop.run(seed=42)
    assert run_res.b0_protection_audit["holds"] is True
    assert np.isfinite(run_res.deployment.objective_estimate)
    # All learning draws passed through repair_fn -> REPAIRED_PUSHFORWARD (Codex Finding #2)
    assert all(
        sem == SamplingSemantics.REPAIRED_PUSHFORWARD
        for sem in run_res.sampling_semantics_trace
    )

    # Codex Finding #5: tied item features explicitly detected & rejected under strict_unique=True
    from src.stalagmite.l1_parametric_law import has_tied_item_features

    assert has_tied_item_features(tgt_ctx.item_features) is False
    tied_items = tgt_ctx.item_features.copy()
    tied_items[1] = tied_items[0]
    assert has_tied_item_features(tied_items) is True
    from src.core.interfaces import StructuredContext

    tied_ctx = StructuredContext(
        instance_id="tied",
        global_features=tgt_ctx.global_features,
        item_features=tied_items,
        variable_types=tgt_ctx.variable_types,
        bounds=tgt_ctx.bounds,
    )
    with pytest.raises(ValueError, match="Tied or rounded-equal item_features"):
        encode_solution(tied_ctx, np.zeros(tgt_ctx.dim), strict_unique=True)

    # Codex Finding #7: unbiased rejection acceptance ratio == 1.0 on always-accepting FullDomainCut
    from src.stalactite.explicit_cuts import FullDomainCut

    full_cut = FullDomainCut(tgt_ctx)
    s_rej_full = l1.sample(
        tgt_ctx, n=1, rng=rng, cut_domain=full_cut, mode="rejection", decode_fn=decode_solution
    )
    assert s_rej_full.accepted_ratio == 1.0


# ==============================================================================
# GPT-6 Pro Round-1 Code Audit Regression Tests (A1, C, D, E, F, §1.4, §2.1)
# ==============================================================================


def test_gpt6pro_defect_a1_hash_guards_relative_k_r_and_witness_pool_receipt() -> None:
    """Verify A1 hash checks, exact K_r(C) rule, HiGHS callback pool, and witness audit receipts."""
    inst = generate_track_a_instance("a1_inst", n_fac=12, n_cust=24, n_scen=8, seed=1001)
    inst_other = generate_track_a_instance("a1_other", n_fac=12, n_cust=24, n_scen=8, seed=1002)
    inst_diff_scen = create_demand_stress_instance(inst, demand_multiplier=1.15)
    assert inst_diff_scen.instance_hash == inst.instance_hash
    assert inst_diff_scen.scenario_hash != inst.scenario_hash

    truth, tel = solve_full_milp_with_telemetry(inst, time_limit=20.0, mip_rel_gap=1e-4)
    assert tel["callback_registered_ok"] is True
    assert len(tel["incumbent_pool"]) >= 1
    weights = np.concatenate([np.ones(12), np.full(12, 0.05)])

    # Wrong instance_hash OR same network + wrong scenario_hash MUST raise ValueError!
    with pytest.raises(ValueError, match="does not match"):
        find_epsilon_opt_witness(inst_other, truth, weights, relative_gap_r=0.02)
    with pytest.raises(ValueError, match="does not match"):
        find_epsilon_opt_witness(inst_diff_scen, truth, weights, relative_gap_r=0.02)
    with pytest.raises(ValueError, match="at most one"):
        find_epsilon_opt_witness(inst, truth, weights, epsilon_opt=1.0, relative_gap_r=0.02)

    # Pool-only vs Pool + 2.0s Short-MIP with exact K_r(C) = {x : J(x) <= (1+r) L(C)}
    wit_pool = find_epsilon_opt_witness(
        inst,
        truth,
        weights,
        relative_gap_r=0.02,
        time_limit=0.0,
        incumbent_pool=tel["incumbent_pool"],
        run_score_mip=False,
    )
    wit_mip = find_epsilon_opt_witness(
        inst,
        truth,
        weights,
        relative_gap_r=0.02,
        time_limit=2.0,
        incumbent_pool=tel["incumbent_pool"],
        run_score_mip=True,
    )
    for w in (wit_pool, wit_mip):
        assert w["status"] == "verified"
        assert w["declared_quality_rule"] == {"type": "relative_gap_r", "relative_gap_r": 0.02}
        assert w["objective_budget_upper"] == pytest.approx(1.02 * truth.dual_bound, rel=1e-12)
        assert w["witness_objective"] <= 1.02 * truth.dual_bound
        assert w["score_model_hash"] and w["witness_hash"]
        assert w["verification_receipt"]["decision"] == "VERIFIED_FEASIBLE"
    assert wit_pool["score_mip_status"] == "skipped_pool_only"
    assert wit_mip["score_upper_bound"] <= wit_pool["score_upper_bound"] + 1e-9

    # Non-finite dual_bound cleanly returns status="unknown", score_upper_bound=+inf
    bad_lb = TruthRecord(
        instance_hash=inst.instance_hash,
        scenario_hash=inst.scenario_hash,
        solver_name="HiGHS",
        solver_version=get_highspy_version(),
        status="unknown",
        primal_value=np.inf,
        dual_bound=-np.inf,
        mip_gap=np.inf,
        feasibility_residual=np.inf,
        integrality_residual=np.inf,
        optimality_tolerance=1e-4,
        verification_cost=0.0,
        primal_solution=None,
        is_restricted_domain=False,
    )
    wit_inf = find_epsilon_opt_witness(inst, bad_lb, weights, relative_gap_r=0.02)
    assert wit_inf["status"] == "unknown" and np.isinf(wit_inf["score_upper_bound"])


def test_gpt6pro_defect_c_2fac_native_coords_and_permutation_equivariance() -> None:
    """Exact GPT-6 Pro C 2-facility counterexample + full 12-fac permutation equivariance."""
    from src.core.interfaces import StructuredContext
    from src.stalactite.explicit_cuts import MixedBoxCutDomain

    # Facility 0 has item_feature [10.0], Facility 1 has [1.0] -> canonical sort reverses [0, 1] -> [1, 0]!
    ctx2 = StructuredContext(
        instance_id="c_2fac",
        global_features=np.array([2.0]),
        item_features=np.array([[10.0, 2.0], [1.0, 5.0]], dtype=np.float64),
        variable_types=np.array(["bin", "bin", "cont", "cont"]),
        bounds=(np.array([0.0, 0.0, 0.0, 0.0]), np.array([1.0, 1.0, 10.0, 20.0])),
    )
    sol_native = np.array([1.0, 0.0, 8.0, 4.0], dtype=np.float64)

    # Custom encode_fn WITHOUT stats_to_native_fn MUST raise ValueError!
    l1_no_codec = L1ParametricLaw(max_rank=2)
    l1_no_codec.fit([ctx2, ctx2, ctx2], [sol_native] * 3, encode_fn=encode_solution)
    with pytest.raises(ValueError, match="stats_to_native_fn"):
        l1_no_codec.predict_marginal_stats(ctx2)

    # With track_a_latent_stats_to_native: returns native [~1, ~0] and [~8, ~4], NOT reversed!
    l1_ok = L1ParametricLaw(max_rank=2, ridge_alpha=1e-4)
    l1_ok.fit(
        [ctx2, ctx2, ctx2, ctx2],
        [sol_native] * 4,
        encode_fn=encode_solution,
        stats_to_native_fn=track_a_latent_stats_to_native,
    )
    st = l1_ok.predict_marginal_stats(ctx2)
    assert st["bin_prob"][0] > 0.85 and st["bin_prob"][1] < 0.15
    assert abs(st["cont_mean"][0] - 8.0) < 0.5 and abs(st["cont_mean"][1] - 4.0) < 0.5

    # Full 12-facility permutation equivariance for predict_marginal_stats, score, and cut.contains
    rng = np.random.default_rng(55)
    ctxs, sols = [], []
    for k in range(5):
        inst_k = generate_track_a_instance(f"c12_{k}", n_fac=12, n_cust=24, n_scen=4, seed=900 + k)
        ctxs.append(build_structured_context(inst_k))
        y = (inst_k.fixed_cost < np.median(inst_k.fixed_cost)).astype(np.float64)
        sols.append(np.concatenate([y, y * (0.4 * inst_k.max_expansion)]))
    l1_12 = L1ParametricLaw(max_rank=3)
    l1_12.fit(ctxs, sols, encode_fn=encode_solution, stats_to_native_fn=track_a_latent_stats_to_native)

    inst_t = generate_track_a_instance("c12_tgt", n_fac=12, n_cust=24, n_scen=4, seed=999)
    perm = rng.permutation(12)
    inst_tp = permute_instance(inst_t, perm)
    ctx_t = build_structured_context(inst_t)
    ctx_tp = build_structured_context(inst_tp)

    st_t = l1_12.predict_marginal_stats(ctx_t)
    st_tp = l1_12.predict_marginal_stats(ctx_tp)
    np.testing.assert_allclose(st_t["bin_prob"][perm], st_tp["bin_prob"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(st_t["cont_mean"][perm], st_tp["cont_mean"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(st_t["cont_std"][perm], st_tp["cont_std"], rtol=1e-10, atol=1e-10)

    x_test = np.concatenate(
        [np.array([1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1], dtype=float), 0.35 * inst_t.max_expansion]
    )
    x_test_p = permute_solution(x_test, perm)
    spec_t = {"bin_pred": st_t["bin_prob"], "cont_pred": st_t["cont_mean"], "cont_scale": st_t["cont_std"], "a_b": 1.0, "a_c": 2.0}
    spec_tp = {"bin_pred": st_tp["bin_prob"], "cont_pred": st_tp["cont_mean"], "cont_scale": st_tp["cont_std"], "a_b": 1.0, "a_c": 2.0}
    sc_t = evaluate_surrogate_score(x_test, spec_t)
    sc_tp = evaluate_surrogate_score(x_test_p, spec_tp)
    assert sc_t == pytest.approx(sc_tp, rel=1e-10, abs=1e-10)

    cut_t = MixedBoxCutDomain(ctx_t, q_hat=sc_t + 0.05, q_prob_bin=st_t["bin_prob"], mu_cont=st_t["cont_mean"], sigma_cont=st_t["cont_std"], a_b=1.0, a_c=2.0)
    cut_tp = MixedBoxCutDomain(ctx_tp, q_hat=sc_tp + 0.05, q_prob_bin=st_tp["bin_prob"], mu_cont=st_tp["cont_mean"], sigma_cont=st_tp["cont_std"], a_b=1.0, a_c=2.0)
    assert cut_t.contains(x_test) == cut_tp.contains(x_test_p)


def test_gpt6pro_defect_d_cfm_online_batch_size_invariance_and_defect_f() -> None:
    """Verify L2NeuralCFM post-update singleton vs batch invariance (Defect D) and Defect F."""
    from src.core.interfaces import StructuredContext

    rng = np.random.default_rng(314)
    ctxs, sols = [], []
    for k in range(6):
        c = StructuredContext(
            instance_id=f"cfm_c_{k}",
            global_features=np.array([float(k) * 0.2, 1.0]),
            item_features=np.arange(4, dtype=float).reshape(4, 1) + 0.01 * k,
            variable_types=np.array(["cont"] * 4),
            bounds=(np.zeros(4), np.ones(4)),
        )
        ctxs.append(c)
        sols.append(np.clip(0.3 + 0.1 * k + rng.normal(0.0, 0.08, size=4), 0.0, 1.0))

    cfm = L2NeuralCFM(space_mode="latent_r", latent_r=2, hidden_dim=32, n_epochs=40, ode_steps=8)
    assert cfm.uses_latent_flow is True
    assert cfm.low_rank_manifold_theorem_applicable is False
    assert (
        cfm.check_covering_assumptions(
            fixed_discrete_mode=True,
            uses_discontinuous_rounding=False,
            compact_latent=True,
            lipschitz_decoder=True,
        )
        is False
    )  # Not fitted yet

    cfm.fit(ctxs, sols, rng=rng)
    assert cfm.low_rank_manifold_theorem_applicable is False
    assert (
        cfm.check_covering_assumptions(
            fixed_discrete_mode=True,
            uses_discontinuous_rounding=False,
            compact_latent=True,
            lipschitz_decoder=True,
        )
        is True
    )
    assert (
        cfm.check_covering_assumptions(
            fixed_discrete_mode=True,
            uses_discontinuous_rounding=True,
            compact_latent=True,
            lipschitz_decoder=True,
        )
        is False
    )

    tgt = ctxs[0]
    cfm.update_online(tgt, [np.array([0.7, 0.6, 0.5, 0.4]), np.array([0.8, 0.7, 0.6, 0.5])], [1.0, 2.0])

    # Compare 200 singleton calls (n=1) vs 1 batch call (n=200) -> identical underlying distribution!
    rng_s = np.random.default_rng(77)
    rng_b = np.random.default_rng(88)
    singletons = np.vstack([cfm.sample(tgt, n=1, rng=rng_s, mode="base").samples for _ in range(200)])
    batch = cfm.sample(tgt, n=200, rng=rng_b, mode="base").samples

    # Singleton draws must NOT collapse to a constant point (variance > 0!) and match batch stats
    assert float(np.mean(np.var(singletons, axis=0))) > 1e-4
    np.testing.assert_allclose(np.mean(singletons, axis=0), np.mean(batch, axis=0), atol=0.08)
    np.testing.assert_allclose(np.std(singletons, axis=0), np.std(batch, axis=0), atol=0.06)

    # Also verify exact-step invariance: identical z0 draws produce identical outputs for k=1 vs k=2
    z0_two = np.array([[0.3, -0.7], [-1.1, 0.5]], dtype=np.float32)
    raw_batch = cfm._integrate_flow_from_z0(tgt, z0_two)
    raw_s0 = cfm._integrate_flow_from_z0(tgt, z0_two[0:1])
    raw_s1 = cfm._integrate_flow_from_z0(tgt, z0_two[1:2])
    np.testing.assert_allclose(raw_batch[0], raw_s0[0], atol=1e-5)
    np.testing.assert_allclose(raw_batch[1], raw_s1[0], atol=1e-5)


def test_gpt6pro_sec14_repair_reference_sec21_stress_and_auto_compare_cold() -> None:
    """Verify repair_candidate raw reference consistency, demand stress isolation, and default auto_compare_cold=False."""
    inst = generate_track_a_instance("stress_base", n_fac=8, n_cust=16, n_scen=4, seed=412)
    ctx = build_structured_context(inst)

    # Out-of-bounds raw candidate: even after clipping to feasible [1, u_max], raw reference movement > 0
    raw_oob = np.concatenate([np.full(8, 1.3), inst.max_expansion + 5.0])
    rep = repair_candidate(ctx, raw_oob, budget=1.0)
    assert rep.status == "feasible"
    assert rep.distance_moved > 0.0
    assert rep.objective_delta_bound is not None and rep.objective_delta_bound > 0.0

    # Demand stress freezes network parameters & instance_hash while scaling ONLY demands
    stressed = create_demand_stress_instance(inst, demand_multiplier=1.25)
    assert stressed.instance_hash == inst.instance_hash
    assert stressed.scenario_hash != inst.scenario_hash
    np.testing.assert_array_equal(stressed.fixed_cost, inst.fixed_cost)
    np.testing.assert_array_equal(stressed.expansion_cost, inst.expansion_cost)
    np.testing.assert_array_equal(stressed.base_capacity, inst.base_capacity)
    np.testing.assert_array_equal(stressed.max_expansion, inst.max_expansion)
    np.testing.assert_array_equal(stressed.ship_cost, inst.ship_cost)
    np.testing.assert_allclose(stressed.demands, 1.25 * inst.demands, rtol=1e-12, atol=1e-12)

    # Default auto_compare_cold=False must NOT run a hidden extra cold MILP solve
    ws = np.concatenate([np.ones(8), np.zeros(8)])
    _, tel = solve_full_milp_with_telemetry(inst, time_limit=10.0, warmstart_x=ws)
    assert tel["cold_wall_sec"] is None and tel["cold_nodes"] is None


def test_gpt6pro_round2_witness_cache_exact_match_counterexample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exact GPT-6 Pro Round-2 §2.2 counterexample:
    A=(1, 0) and B=(1, 4e-13) share the same 12-decimal rounded hash, with
    J(1, u) = 1 + 1e9 * u, S(1, u) = -u, L = 1, r = 0.
    Exact unrounded verification cache MUST verify A and B separately, reject B (J=1.0004 > 1),
    and return A with matching subject hash and certificate!
    """
    import src.benchmarks.track_a_2sp_cflp as ta_mod
    from src.core.interfaces import CostBreakdown, VerificationResult

    inst = generate_track_a_instance("cache_1fac", n_fac=1, n_cust=2, n_scen=2, seed=77)
    x_a = np.array([1.0, 0.0], dtype=np.float64)
    x_b = np.array([1.0, 4e-13], dtype=np.float64)
    # Confirm they collide under the old 12-decimal rounded hash helper!
    assert ta_mod._sha256_arrays(x_a) == ta_mod._sha256_arrays(x_b)

    verify_calls: List[np.ndarray] = []

    def _analytic_verifier(
        inst_arg: Any, x_first_stage: np.ndarray, feas_tol: float = 1e-6, int_tol: float = 1e-6
    ) -> VerificationResult:
        arr = np.asarray(x_first_stage, dtype=np.float64).ravel().copy()
        verify_calls.append(arr)
        obj = 1.0 + 1e9 * float(arr[1])
        return VerificationResult(
            decision=VerificationDecision.VERIFIED_FEASIBLE,
            validity_kind=ValidityKind.DETERMINISTIC,
            scope=VerificationScope.FULL_POINT,
            objective_interval=(obj, obj),
            risk_level=0.0,
            sample_count=1,
            certificate_id=f"cert_{len(verify_calls)}",
            cost_ledger=CostBreakdown(oracle_calls=1, verification_samples=1, wall_sec=1e-4, verification_sec=1e-4),
            metadata={"feasibility_residual": 0.0, "integrality_residual": 0.0},
            instance_hash=inst_arg.instance_hash,
            subject_payload=arr,
        )

    monkeypatch.setattr(ta_mod, "verify_first_stage_lp_recourse", _analytic_verifier)

    truth = TruthRecord(
        instance_hash=inst.instance_hash,
        scenario_hash=inst.scenario_hash,
        solver_name="Analytic",
        solver_version="test",
        status="optimal",
        primal_value=1.0,
        dual_bound=1.0,
        mip_gap=0.0,
        feasibility_residual=0.0,
        integrality_residual=0.0,
        optimality_tolerance=0.0,
        verification_cost=0.0,
        primal_solution=x_a.copy(),
        is_restricted_domain=False,
    )
    # Linear score S(1, u) = 0*y - 1*u -> S(A)=0, S(B)=-4e-13 < S(A)!
    weights = np.array([0.0, -1.0], dtype=np.float64)
    wit = find_epsilon_opt_witness(
        inst,
        truth,
        weights,
        relative_gap_r=0.0,
        time_limit=0.0,
        incumbent_pool=[x_a.copy(), x_b.copy()],
        run_score_mip=False,
    )

    # A (fallback + pool exact duplicate -> 1 call) and B (distinct raw bytes -> 2nd call!)
    assert len(verify_calls) == 2
    assert wit["status"] == "verified"
    assert wit["witness_valid"] is True
    assert wit["witness_x"] is not None
    assert np.array_equal(wit["witness_x"], x_a)
    assert wit["witness_objective"] == pytest.approx(1.0, abs=0.0)
    assert wit["score_upper_bound"] == pytest.approx(0.0, abs=0.0)
    assert wit["verification_receipt"]["certificate_id"] == "cert_1"
    assert wit["witness_hash"] == wit["verification_receipt"]["subject_hash_exact"]



