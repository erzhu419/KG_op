"""Synthetic Track S counterexample & sanity suite (v1.2.1 §4.1 G0 gate).

Implements all 6 unified counterexample IDs from GPT-6 Pro Round-2 review §4.1 plus
`unimodal_low_rank_sanity`:
1. `boundary_optimum`
2. `hidden_external_valley`
3. `symmetric_multiple_optima`
4. `multimodal_switch`
5. `thin_or_fragmented_feasible_set`
6. `increasing_effective_rank`
7. `unimodal_low_rank_sanity`
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, Tuple

import numpy as np

from src.core.config import make_rng
from src.core.interfaces import (
    CostBreakdown,
    DeploymentOutcome,
    MetricAvailability,
    RepairResult,
    RiskAccounts,
    SamplingSemantics,
    StructuredContext,
    ValidityKind,
    VerificationDecision,
    VerificationResult,
    VerificationScope,
)
from src.rendezvous.bidirectional_loop import BidirectionalLoop
from src.rendezvous.budget_guard import BudgetGuard, compute_cost_ratio_metrics
from src.stalactite.calibration import (
    calibrate_pac_binomial,
    calibrate_split_conformal,
    check_latent_covering_applicability,
    compute_witness_set_score,
    evaluate_mixed_score,
)
from src.stalactite.explicit_cuts import (
    FullDomainCut,
    MixedBoxCutDomain,
    UnionOfBoxesCutDomain,
    apply_cut_sampling_strategy,
)
from src.stalactite.monotone_relaxation import MonotoneRegionTracker

COUNTEREXAMPLE_IDS: Tuple[str, ...] = (
    "boundary_optimum",
    "hidden_external_valley",
    "symmetric_multiple_optima",
    "multimodal_switch",
    "thin_or_fragmented_feasible_set",
    "increasing_effective_rank",
)

ALL_TRACK_S_SCENARIO_IDS: Tuple[str, ...] = COUNTEREXAMPLE_IDS + (
    "unimodal_low_rank_sanity",
)


@dataclass(frozen=True)
class CounterexampleReport:
    """Structured diagnostic report for a single Track S counterexample scenario."""

    scenario_id: str
    passed: bool
    metric_availability: MetricAvailability
    assertions: Dict[str, bool]
    diagnostics: Dict[str, Any] = field(default_factory=dict)


def _make_cont_context(instance_id: str, lb: np.ndarray, ub: np.ndarray) -> StructuredContext:
    d = int(lb.size)
    return StructuredContext(
        instance_id=instance_id,
        global_features=np.array([1.0], dtype=float),
        item_features=np.ones((d, 1), dtype=float),
        variable_types=np.array(["cont"] * d),
        bounds=(np.asarray(lb, dtype=float), np.asarray(ub, dtype=float)),
    )


def run_boundary_optimum(seed: int = 42) -> CounterexampleReport:
    """1. `boundary_optimum`: J(x) = -x, p(x) = x <= alpha -> x* = alpha.

    Verifies:
    - Default soft-ranking certification retains boundary optimum x* = alpha in the
      admissible candidate pool and rejects NOT_CERTIFIED hard cuts.
    - Explicit hard inner shrinkage (p(x) <= alpha - gamma_K) deletes x* = alpha and
      incurs strict conservatism loss v_K* - v* = gamma_K > 0.
    """
    alpha = 0.70
    gamma_k = 0.08
    x_star = np.array([alpha], dtype=float)
    v_star = -alpha

    ctx = _make_cont_context("track_s_boundary_optimum", np.array([0.0]), np.array([1.0]))
    full_dom = FullDomainCut(ctx)
    tracker = MonotoneRegionTracker(initial_domain=full_dom, initial_q_hat=np.inf)

    # Finite-sample screen at boundary x* = alpha returns NOT_CERTIFIED (never PROVEN_INFEASIBLE)
    ver_boundary_screen = VerificationResult(
        decision=VerificationDecision.NOT_CERTIFIED,
        validity_kind=ValidityKind.FINITE_SAMPLE,
        scope=VerificationScope.FULL_POINT,
        objective_interval=(v_star, v_star),
        risk_level=0.01,
        sample_count=50,
        certificate_id="cert_boundary_screen",
        cost_ledger=CostBreakdown(verification_samples=50, verification_sec=1e-4),
    )
    hard_cut_authorized = tracker.try_add_hard_exclusion(
        ver_boundary_screen,
        target_scope=VerificationScope.FULL_POINT,
        excluded_point_or_pattern=x_star,
    )

    # Candidate grid including exact boundary optimum x* = alpha
    grid = np.array([[0.50], [0.60], [alpha - gamma_k], [alpha], [0.85]], dtype=float)

    def _eval_true_feasible(
        _c: StructuredContext, x: np.ndarray, _branch: str, _delta: float
    ) -> Tuple[float, VerificationResult]:
        val = float(x[0])
        obj = -val
        if val <= alpha + 1e-12:
            dec = VerificationDecision.VERIFIED_FEASIBLE
        else:
            dec = VerificationDecision.PROVEN_INFEASIBLE
        return obj, VerificationResult(
            decision=dec,
            validity_kind=ValidityKind.DETERMINISTIC,
            scope=VerificationScope.FULL_POINT,
            objective_interval=(obj, obj),
            risk_level=0.0,
            sample_count=1,
            certificate_id=f"det_{val:.4f}",
        )

    idx_soft = [0]

    def _proposal_from_grid(
        _dom: FullDomainCut, _rng: np.random.Generator
    ) -> Tuple[np.ndarray, SamplingSemantics, float]:
        pt = grid[idx_soft[0] % len(grid)].copy()
        idx_soft[0] += 1
        return pt, SamplingSemantics.BASE_GENERATOR, 1e-6

    risk = RiskAccounts(delta_cut=0.05, delta_verify=0.05, baseline_budget_share=0.0)
    loop_soft = BidirectionalLoop(
        context=ctx,
        initial_cut_domain=full_dom,
        risk_accounts=risk,
        total_budget=len(grid),
        evaluate_and_verify_fn=_eval_true_feasible,
        local_proposal_fn=_proposal_from_grid,
        certification_mode="soft_ranking",
        soft_cert_margin_fn=lambda x: float((alpha - gamma_k) - x[0]),
        exploration_floor=0.0,
        exploration_scale=0.1,
    )
    # Use deterministic proposal sequence via exploration_scale>0 & controlled seed
    loop_soft.budget_guard.exploration_scale = 1e-12
    res_soft = loop_soft.run(seed=seed)

    idx_hard = [0]

    def _proposal_from_grid_hard(
        _dom: FullDomainCut, _rng: np.random.Generator
    ) -> Tuple[np.ndarray, SamplingSemantics, float]:
        pt = grid[idx_hard[0] % len(grid)].copy()
        idx_hard[0] += 1
        return pt, SamplingSemantics.BASE_GENERATOR, 1e-6

    def _hard_inner_admissible(x: np.ndarray) -> bool:
        return bool(float(x[0]) <= alpha - gamma_k + 1e-12)

    loop_hard = BidirectionalLoop(
        context=ctx,
        initial_cut_domain=full_dom,
        risk_accounts=risk,
        total_budget=len(grid),
        evaluate_and_verify_fn=_eval_true_feasible,
        local_proposal_fn=_proposal_from_grid_hard,
        certification_mode="hard_inner_shrinkage",
        hard_inner_admissible_fn=_hard_inner_admissible,
        exploration_floor=0.0,
        exploration_scale=1e-12,
    )
    res_hard = loop_hard.run(seed=seed)

    soft_retained_x_star = (
        res_soft.deployment.solution is not None
        and abs(float(res_soft.deployment.solution[0]) - alpha) <= 1e-9
    )
    hard_deleted_x_star = not _hard_inner_admissible(x_star) and (
        res_hard.deployment.objective_estimate >= -(alpha - gamma_k) - 1e-9
    )
    conservatism_cost = res_hard.deployment.objective_estimate - res_soft.deployment.objective_estimate

    checks = {
        "not_certified_never_authorizes_hard_cut": (not hard_cut_authorized),
        "x_star_still_in_domain": tracker.current_domain.contains(x_star),
        "soft_ranking_retains_boundary_optimum": bool(soft_retained_x_star),
        "hard_shrinkage_deletes_boundary_optimum": bool(hard_deleted_x_star),
        "conservatism_cost_strictly_positive": bool(conservatism_cost > 0.05),
    }
    return CounterexampleReport(
        scenario_id="boundary_optimum",
        passed=all(checks.values()),
        metric_availability=MetricAvailability.TRUE_OPTIMAL_SET,
        assertions=checks,
        diagnostics={
            "alpha": alpha,
            "gamma_k": gamma_k,
            "soft_best_objective": res_soft.deployment.objective_estimate,
            "hard_best_objective": res_hard.deployment.objective_estimate,
            "conservatism_cost": conservatism_cost,
        },
    )


def run_hidden_external_valley(seed: int = 42) -> CounterexampleReport:
    """2. `hidden_external_valley`: R_meta = [-1, 1] has J = x^2, hidden valley at x = 3.

    Verifies:
    - Actual global evaluations enter the oracle (ledger.global_eval_count > 0) and probe
      outside R_meta = [-1, 1].
    - Independent B_0 Target-Only branch uses its reserved budget floor(eta_B * B) on X(C)
      untouched by R_meta.
    - Pathwise deterministic protection J(x_out(B)) <= J(x_base(B_0)) holds strictly.
    """
    ctx = _make_cont_context("track_s_hidden_valley", np.array([-5.0]), np.array([5.0]))
    r_meta = MixedBoxCutDomain(
        context=ctx,
        q_hat=1.0,
        mu_cont=np.array([0.0]),
        sigma_cont=np.array([1.0]),
        a_b=1.0,
        a_c=1.0,
    )

    def _obj(x: np.ndarray) -> float:
        v = float(x[0])
        return min(v * v, -4.0 + 4.0 * ((v - 3.0) ** 2))

    def _eval_det(
        _c: StructuredContext, x: np.ndarray, _branch: str, _delta: float
    ) -> Tuple[float, VerificationResult]:
        val = _obj(x)
        return val, VerificationResult(
            decision=VerificationDecision.VERIFIED_FEASIBLE,
            validity_kind=ValidityKind.DETERMINISTIC,
            scope=VerificationScope.FULL_POINT,
            objective_interval=(val, val),
            risk_level=0.0,
            sample_count=1,
            certificate_id="det_eval",
            cost_ledger=CostBreakdown(verification_samples=1, verification_sec=1e-6),
        )

    risk = RiskAccounts(delta_cut=0.05, delta_verify=0.05, baseline_budget_share=0.25)
    loop = BidirectionalLoop(
        context=ctx,
        initial_cut_domain=r_meta,
        risk_accounts=risk,
        total_budget=60,
        evaluate_and_verify_fn=_eval_det,
        initial_q_hat=1.0,
        objective_is_deterministic=True,
        exploration_floor=0.25,
        mismatch_widen_patience=12,
    )
    res = loop.run(seed=seed)

    # Pure trapped local comparison (no global kernel, no baseline) cannot get < 0
    rng_trapped = make_rng(seed)
    trapped_samples = r_meta.sample(60, rng_trapped).samples
    trapped_best = min(_obj(row) for row in trapped_samples)

    learn_external_evals = sum(
        1 for c in res.learning_history if abs(float(c.x[0])) > 1.0 + 1e-9
    )
    base_external_evals = sum(
        1 for c in res.baseline_history if abs(float(c.x[0])) > 1.0 + 1e-9
    )

    checks = {
        "r_meta_excludes_hidden_valley": (not r_meta.contains(np.array([3.0]))),
        "trapped_local_cannot_beat_zero": bool(trapped_best >= 0.0),
        "global_eval_count_positive": bool(res.ledger.global_eval_count > 0),
        "learning_probed_outside_r_meta": bool(learn_external_evals > 0),
        "baseline_b0_budget_exact": bool(res.ledger.used_baseline_budget == 15),
        "baseline_b0_untouched_by_r_meta": bool(base_external_evals > 0),
        "b0_pathwise_protection_holds": bool(
            res.b0_protection_audit["guarantee_applicable"]
            and res.b0_protection_audit["holds"]
            and res.deployment.objective_estimate <= res.best_baseline_objective + 1e-12
        ),
        "discovered_negative_external_valley": bool(
            res.deployment.objective_estimate < -1.0
        ),
    }
    return CounterexampleReport(
        scenario_id="hidden_external_valley",
        passed=all(checks.values()),
        metric_availability=MetricAvailability.TRUE_OPTIMAL_SET,
        assertions=checks,
        diagnostics={
            "global_eval_count": res.ledger.global_eval_count,
            "learn_external_evals": learn_external_evals,
            "base_external_evals": base_external_evals,
            "trapped_best": trapped_best,
            "best_baseline_objective": res.best_baseline_objective,
            "deployed_objective": res.deployment.objective_estimate,
        },
    )


def run_symmetric_multiple_optima(seed: int = 42) -> CounterexampleReport:
    """3. `symmetric_multiple_optima`: symmetric binary optima + q_b < 0.5 empty set.

    Verifies:
    - Set-level witness score S_bar_i = min_{x in K_i} S(C_i, x) is invariant to arbitrary
      tie-breaking between symmetric optima {(1,0,0,0), (0,1,0,0)}, whereas naive point
      scores inflate dramatically when tie-breaking picks the unaligned optimum.
    - When q_b < 0.5 creates B_j(C) = empty on symmetric coordinates q_hat_j = 0.5,
      MixedBoxCutDomain explicitly detects empty_binary_coords and applies deterministic
      fallback without crashing or silently masking.
    """
    _ = make_rng(seed)
    ctx = StructuredContext(
        instance_id="track_s_symmetric_optima",
        global_features=np.array([1.0]),
        item_features=np.ones((6, 1)),
        variable_types=np.array(["bin", "bin", "bin", "bin", "cont", "cont"]),
        bounds=(np.zeros(6, dtype=float), np.ones(6, dtype=float)),
    )
    opt_a = np.array([1.0, 0.0, 0.0, 0.0, 0.2, 0.2])
    opt_b = np.array([0.0, 1.0, 0.0, 0.0, 0.2, 0.2])

    # Asymmetric predictor preferring mode A: q_prob = [0.90, 0.10, 0.05, 0.05]
    q_asym = np.array([0.90, 0.10, 0.05, 0.05])
    mu_c = np.array([0.2, 0.2])
    sg_c = np.array([0.1, 0.1])

    def _score_fn(c: StructuredContext, x: np.ndarray) -> float:
        return evaluate_mixed_score(
            c, x, q_prob_bin=q_asym, mu_cont=mu_c, sigma_cont=sg_c, a_b=1.0, a_c=1.0
        )

    # Arbitrary point-label selection depends on solver tie-break (0.10 vs 0.90!)
    point_score_if_a = _score_fn(ctx, opt_a)
    point_score_if_b = _score_fn(ctx, opt_b)

    # Set-level minimum witness over K_i(0) = {opt_a, opt_b} is invariant to ordering
    witness_order_1 = min([opt_a, opt_b], key=lambda w: _score_fn(ctx, w))
    witness_order_2 = min([opt_b, opt_a], key=lambda w: _score_fn(ctx, w))
    s_bar_1 = compute_witness_set_score(
        _score_fn,
        ctx,
        witness_order_1,
        primal_val=0.0,
        dual_bound=0.0,
        epsilon_opt=0.0,
        feasibility_verified=True,
    )
    s_bar_2 = compute_witness_set_score(
        _score_fn,
        ctx,
        witness_order_2,
        primal_val=0.0,
        dual_bound=0.0,
        epsilon_opt=0.0,
        feasibility_verified=True,
    )

    # Symmetric predictor q_sym = [0.5, 0.5, 0.05, 0.05] with tight q_hat = 0.35 -> q_b = 0.35 < 0.5
    q_sym = np.array([0.50, 0.50, 0.05, 0.05])
    cut_relax = MixedBoxCutDomain(
        context=ctx,
        q_hat=0.35,
        q_prob_bin=q_sym,
        mu_cont=mu_c,
        sigma_cont=sg_c,
        a_b=1.0,
        a_c=1.0,
        empty_binary_fallback="relax_to_nearest_or_full",
    )
    cut_full_fb = MixedBoxCutDomain(
        context=ctx,
        q_hat=0.35,
        q_prob_bin=q_sym,
        mu_cont=mu_c,
        sigma_cont=sg_c,
        a_b=1.0,
        a_c=1.0,
        empty_binary_fallback="fallback_full_domain",
    )

    checks = {
        "point_score_sensitive_to_tie_break": bool(
            abs(point_score_if_b - point_score_if_a) > 0.75
        ),
        "set_score_invariant_to_representative_order": bool(
            abs(s_bar_1 - s_bar_2) <= 1e-12 and abs(s_bar_1 - 0.10) <= 1e-12
        ),
        "empty_binary_coords_explicitly_detected": (
            cut_relax.had_empty_binary_sets and cut_relax.empty_binary_coords == [0, 1]
        ),
        "relax_fallback_preserves_both_symmetric_optima": (
            cut_relax.contains(opt_a)
            and cut_relax.contains(opt_b)
            and cut_relax.binary_allowed_sets[2] == [0]
            and cut_relax.binary_allowed_sets[3] == [0]
        ),
        "full_domain_fallback_clean": (
            cut_full_fb.fell_back_to_full_domain
            and cut_full_fb.contains(opt_a)
            and cut_full_fb.contains(opt_b)
        ),
    }
    return CounterexampleReport(
        scenario_id="symmetric_multiple_optima",
        passed=all(checks.values()),
        metric_availability=MetricAvailability.TRUE_OPTIMAL_SET,
        assertions=checks,
        diagnostics={
            "point_score_if_a": point_score_if_a,
            "point_score_if_b": point_score_if_b,
            "set_witness_score": s_bar_1,
            "empty_binary_coords": cut_relax.empty_binary_coords,
        },
    )


def run_multimodal_switch(seed: int = 42) -> CounterexampleReport:
    """4. `multimodal_switch`: 2-mode landscape around (-2,-2) and (+2,+2).

    Verifies:
    - UnionOfBoxesCutDomain covers both modes while excluding the high-cost midpoint (0,0)
      and cross-mode chimeras (-2,+2) via same-mode joint score S = min_m S_m.
    - SamplingSemantics strictly distinguishes BASE_GENERATOR vs PROJECTED_PUSHFORWARD vs
      EXACT_CONDITIONAL_REJECTION (never mislabeling projection as conditional sampling).
    """
    rng = make_rng(seed)
    ctx = _make_cont_context(
        "track_s_multimodal_switch", np.array([-4.0, -4.0]), np.array([4.0, 4.0])
    )
    mode_1 = MixedBoxCutDomain(
        context=ctx,
        q_hat=0.5,
        mu_cont=np.array([-2.0, -2.0]),
        sigma_cont=np.array([1.0, 1.0]),
    )
    mode_2 = MixedBoxCutDomain(
        context=ctx,
        q_hat=0.5,
        mu_cont=np.array([2.0, 2.0]),
        sigma_cont=np.array([1.0, 1.0]),
    )
    union_dom = UnionOfBoxesCutDomain(modes=[mode_1, mode_2])

    # Conditional bimodal Gaussian generator Q(x | C) wider than mode boxes
    def _bimodal_base_gen(n: int, r: np.random.Generator) -> np.ndarray:
        if n == 0:
            return np.zeros((0, 2), dtype=float)
        comps = r.integers(0, 2, size=n)
        centers = np.where(comps[:, None] == 0, -2.0, 2.0)
        raw = centers + r.normal(0.0, 0.9, size=(n, 2))
        return np.clip(raw, -4.0, 4.0)

    sr_base = apply_cut_sampling_strategy(
        _bimodal_base_gen, union_dom, 200, rng, strategy="base"
    )
    sr_proj = apply_cut_sampling_strategy(
        _bimodal_base_gen, union_dom, 200, rng, strategy="projection"
    )
    sr_rej = apply_cut_sampling_strategy(
        _bimodal_base_gen, union_dom, 200, rng, strategy="rejection"
    )

    # Boundary pileup signature: projected pushforward puts mass exactly on box faces {|x_j| in {1.5, 2.5}}
    proj_on_boundary = np.mean(
        np.any(
            np.isclose(np.abs(sr_proj.samples), 1.5, atol=1e-9)
            | np.isclose(np.abs(sr_proj.samples), 2.5, atol=1e-9),
            axis=1,
        )
    )
    rej_on_boundary = np.mean(
        np.any(
            np.isclose(np.abs(sr_rej.samples), 1.5, atol=1e-9)
            | np.isclose(np.abs(sr_rej.samples), 2.5, atol=1e-9),
            axis=1,
        )
    )

    chimera_pt = np.array([-2.0, 2.0])
    midpoint = np.array([0.0, 0.0])

    checks = {
        "covers_both_modes": (
            union_dom.contains(np.array([-2.0, -2.0]))
            and union_dom.contains(np.array([2.0, 2.0]))
        ),
        "excludes_midpoint_and_cross_mode_chimera": (
            (not union_dom.contains(midpoint))
            and (not union_dom.contains(chimera_pt))
            and union_dom.evaluate_score(chimera_pt) > 0.5
        ),
        "base_semantics_exact": (
            sr_base.sampling_semantics == SamplingSemantics.BASE_GENERATOR
        ),
        "projection_never_labeled_conditional": (
            sr_proj.sampling_semantics == SamplingSemantics.PROJECTED_PUSHFORWARD
            and sr_proj.sampling_semantics
            != SamplingSemantics.EXACT_CONDITIONAL_REJECTION
        ),
        "rejection_labeled_exact_conditional": (
            sr_rej.sampling_semantics == SamplingSemantics.EXACT_CONDITIONAL_REJECTION
            and sr_rej.accepted_ratio is not None
            and 0.0 < sr_rej.accepted_ratio < 1.0
        ),
        "projected_pushforward_exhibits_boundary_pileup": bool(
            proj_on_boundary > rej_on_boundary + 0.15
        ),
    }
    return CounterexampleReport(
        scenario_id="multimodal_switch",
        passed=all(checks.values()),
        metric_availability=MetricAvailability.TRUE_OPTIMAL_SET,
        assertions=checks,
        diagnostics={
            "chimera_same_mode_score": union_dom.evaluate_score(chimera_pt),
            "proj_boundary_fraction": float(proj_on_boundary),
            "rej_boundary_fraction": float(rej_on_boundary),
            "rejection_accepted_ratio": sr_rej.accepted_ratio,
        },
    )


def run_thin_or_fragmented_feasible_set(seed: int = 42) -> CounterexampleReport:
    """5. `thin_or_fragmented_feasible_set`: zero-measure equality manifold in [0, 1]^4.

    Feasible manifold F = {x in [0, 1]^4 : sum_j x_j = 1, x_0 = x_1}, nu(F) = 0 under
    ambient box uniform.
    Verifies:
    - Without a feasible-support kernel or repair, reachability check flags
      `assumption_not_applicable == True` and `reachability_valid == False`.
    - With an explicit simplex/subspace repair operator, `assumption_not_applicable == False`
      and repaired points satisfy manifold equalities within 1e-10.
    - RepairResult reports distinct Euclidean `distance_moved` vs `objective_delta_bound`
      (scaled by Lipschitz constant L_J != 1, enforcing P0-7).
    """
    rng = make_rng(seed)
    ctx = _make_cont_context(
        "track_s_thin_manifold", np.zeros(4, dtype=float), np.ones(4, dtype=float)
    )
    x_star = np.array([0.30, 0.30, 0.25, 0.15], dtype=float)
    lipschitz_j = 5.0  # J(x) = 5.0 * ||x - x*||_2

    audit_unrepaired = BudgetGuard.check_global_reachability(
        has_zero_measure_equality_manifold=True,
        has_feasible_kernel=False,
        has_feasible_repair=False,
    )
    audit_repaired_unverified = BudgetGuard.check_global_reachability(
        has_zero_measure_equality_manifold=True,
        has_feasible_kernel=False,
        has_feasible_repair=True,
    )
    audit_repaired_verified = BudgetGuard.check_global_reachability(
        has_zero_measure_equality_manifold=True,
        has_feasible_kernel=False,
        has_feasible_repair=True,
        good_set_support_verified=True,
    )

    # Ambient box uniform hits zero-measure manifold with probability 0
    ambient_draws = FullDomainCut(ctx).sample(256, rng).samples
    ambient_manifold_hits = sum(
        1
        for row in ambient_draws
        if abs(float(np.sum(row)) - 1.0) <= 1e-8 and abs(float(row[0] - row[1])) <= 1e-8
    )

    def _manifold_repair(_c: StructuredContext, x: np.ndarray) -> RepairResult:
        t0 = time.perf_counter()
        y = np.asarray(x, dtype=float).copy()
        # Enforce x_0 = x_1 first, then Euclidean projection onto simplex {z >= 0, sum z = 1}
        # preserving z_0 = z_1 via weighted simplex projection on (u, z_2, z_3) with z_0=z_1=u
        avg01 = 0.5 * (y[0] + y[1])
        v = np.maximum(0.0, np.array([avg01, avg01, y[2], y[3]], dtype=float))
        s = float(np.sum(v))
        if s <= 1e-12:
            sol = np.array([0.25, 0.25, 0.25, 0.25], dtype=float)
        else:
            sol = v / s
            # Re-symmetrize exact float parity
            m01 = 0.5 * (sol[0] + sol[1])
            sol[0] = m01
            sol[1] = m01
            sol /= float(np.sum(sol))
        dist = float(np.linalg.norm(sol - x))
        obj_delta = lipschitz_j * dist
        return RepairResult(
            solution=sol,
            status="feasible",
            distance_moved=dist,
            objective_delta_bound=obj_delta,
            wall_sec=time.perf_counter() - t0,
        )

    test_pt = np.array([0.8, 0.2, 0.7, 0.5], dtype=float)
    rep = _manifold_repair(ctx, test_pt)
    eq_res = max(abs(float(np.sum(rep.solution)) - 1.0), abs(float(rep.solution[0] - rep.solution[1])))
    actual_obj_diff = abs(
        lipschitz_j * float(np.linalg.norm(rep.solution - x_star))
        - lipschitz_j * float(np.linalg.norm(test_pt - x_star))
    )

    checks = {
        "unrepaired_flags_assumption_not_applicable": (
            audit_unrepaired["assumption_not_applicable"] is True
            and audit_unrepaired["reachability_valid"] is False
            and audit_unrepaired["nu_good_set_positive"] is False
            and audit_unrepaired["feasible_repair_supplied"] is False
        ),
        "ambient_uniform_zero_hits": (ambient_manifold_hits == 0),
        "repaired_separates_feasible_support_from_good_set_mass": (
            audit_repaired_unverified["assumption_not_applicable"] is False
            and audit_repaired_unverified["feasible_repair_supplied"] is True
            and audit_repaired_unverified["nu_good_set_positive"] is None
            and audit_repaired_unverified["reachability_valid"] is None
            and audit_repaired_verified["nu_good_set_positive"] is True
            and audit_repaired_verified["reachability_valid"] is True
        ),
        "repaired_solution_on_manifold": (eq_res <= 1e-10),
        "distance_and_objective_delta_units_distinct": (
            rep.objective_delta_bound is not None
            and rep.distance_moved > 0.0
            and abs(rep.objective_delta_bound - lipschitz_j * rep.distance_moved) <= 1e-12
            and abs(rep.objective_delta_bound - rep.distance_moved) > 1e-3
            and actual_obj_diff <= rep.objective_delta_bound + 1e-12
        ),
    }
    return CounterexampleReport(
        scenario_id="thin_or_fragmented_feasible_set",
        passed=all(checks.values()),
        metric_availability=MetricAvailability.TRUE_OPTIMAL_SET,
        assertions=checks,
        diagnostics={
            "ambient_manifold_hits": ambient_manifold_hits,
            "repair_distance_moved": rep.distance_moved,
            "repair_objective_delta_bound": rep.objective_delta_bound,
            "manifold_equality_residual": eq_res,
        },
    )


def run_increasing_effective_rank(seed: int = 42) -> CounterexampleReport:
    """6. `increasing_effective_rank`: full-rank & discrete-rounding decoding audit (P0-7).

    Verifies:
    - Fixed-discrete-mode low-rank smooth decoder (r=2 < d=8) satisfies Theorem 2' §3.1
      covering bound applicability with dimension_reduction_active == True.
    - Full-rank decoding (r=d=8) explicitly sets dimension_reduction_active == False
      (refusing low-rank covering reduction claims).
    - Discontinuous discrete-rounding decoding x_bin = I[G(z) >= 0.5] exhibits unbounded
      empirical slope across threshold and is explicitly rejected (`applicable == False`).
    """
    _ = make_rng(seed)

    # Discontinuous rounding jump demonstration around z = 0.5
    z_minus = np.array([0.5 - 1e-6])
    z_plus = np.array([0.5 + 1e-6])
    decoded_minus = (z_minus >= 0.5).astype(float)
    decoded_plus = (z_plus >= 0.5).astype(float)
    empirical_secant = float(
        np.linalg.norm(decoded_plus - decoded_minus) / np.linalg.norm(z_plus - z_minus)
    )

    audit_low_rank_fixed = check_latent_covering_applicability(
        latent_dim=2,
        ambient_dim=8,
        fixed_discrete_mode=True,
        uses_discontinuous_rounding=False,
        lipschitz_g=1.5,
        lipschitz_j=2.0,
        eps_manifold=0.05,
        h_mesh=0.10,
        repair_distance_bound=0.02,
    )
    audit_full_rank = check_latent_covering_applicability(
        latent_dim=8,
        ambient_dim=8,
        fixed_discrete_mode=True,
        uses_discontinuous_rounding=False,
        lipschitz_g=1.0,
        lipschitz_j=2.0,
        eps_manifold=0.0,
        h_mesh=0.10,
    )
    audit_discrete_rounding = check_latent_covering_applicability(
        latent_dim=2,
        ambient_dim=8,
        fixed_discrete_mode=True,
        uses_discontinuous_rounding=True,
        lipschitz_g=1.5,
        lipschitz_j=2.0,
    )
    audit_unfixed_mode = check_latent_covering_applicability(
        latent_dim=2,
        ambient_dim=8,
        fixed_discrete_mode=False,
        uses_discontinuous_rounding=False,
        lipschitz_g=1.5,
        lipschitz_j=2.0,
    )

    expected_bound = 2.0 * (0.05 + 1.5 * 0.10 + 0.02)
    checks = {
        "discrete_rounding_secant_blowup": bool(empirical_secant > 1e5),
        "low_rank_fixed_mode_applicable": (
            audit_low_rank_fixed["applicable"] is True
            and audit_low_rank_fixed["dimension_reduction_active"] is True
            and abs(audit_low_rank_fixed["suboptimality_upper_bound"] - expected_bound)
            <= 1e-12
        ),
        "full_rank_rejects_dimension_reduction_claim": (
            audit_full_rank["applicable"] is True
            and audit_full_rank["dimension_reduction_active"] is False
        ),
        "discontinuous_rounding_rejected": (
            audit_discrete_rounding["applicable"] is False
        ),
        "unfixed_discrete_mode_rejected": (audit_unfixed_mode["applicable"] is False),
    }
    return CounterexampleReport(
        scenario_id="increasing_effective_rank",
        passed=all(checks.values()),
        metric_availability=MetricAvailability.TRUE_OPTIMAL_SET,
        assertions=checks,
        diagnostics={
            "empirical_rounding_secant": empirical_secant,
            "low_rank_bound": audit_low_rank_fixed["suboptimality_upper_bound"],
            "full_rank_reason": audit_full_rank["reason"],
            "rounding_rejection_reason": audit_discrete_rounding["reason"],
        },
    )


def run_unimodal_low_rank_sanity(seed: int = 42) -> CounterexampleReport:
    """7. `unimodal_low_rank_sanity`: end-to-end calibration, retention, and cost ratio."""
    rng = make_rng(seed)
    d = 6
    r = 2
    basis = np.zeros((d, r), dtype=float)
    basis[:3, 0] = 1.0 / math.sqrt(3.0)
    basis[3:, 1] = 1.0 / math.sqrt(3.0)

    ctx = _make_cont_context(
        "track_s_unimodal_sanity", np.full(d, -5.0), np.full(d, 5.0)
    )
    sigma_pred = np.full(d, 0.35)

    # Generate M_cal = 60 exchangeable calibration tasks around predicted low-rank center
    cal_scores = []
    for i in range(60):
        z_true = rng.normal(0.0, 1.0, size=r)
        mu_i = basis @ z_true
        x_star_i = mu_i + basis @ rng.normal(0.0, 0.25, size=r)
        c_i = _make_cont_context(f"cal_{i}", np.full(d, -5.0), np.full(d, 5.0))
        s_i = compute_witness_set_score(
            lambda c, x, m=mu_i: evaluate_mixed_score(
                c, x, mu_cont=m, sigma_cont=sigma_pred, a_b=1.0, a_c=1.0
            ),
            c_i,
            x_star_i,
            primal_val=0.0,
            dual_bound=0.0,
            epsilon_opt=0.05,
            feasibility_verified=True,
        )
        cal_scores.append(s_i)

    cal_marginal = calibrate_split_conformal(cal_scores, delta_cut=0.05)
    cal_pac = calibrate_pac_binomial(cal_scores, delta_cut=0.05, beta_cal=0.05)

    z_tgt = np.array([0.8, -0.6], dtype=float)
    mu_tgt = basis @ z_tgt
    x_star_tgt = mu_tgt + basis @ np.array([0.15, -0.10], dtype=float)

    cut_dom = MixedBoxCutDomain(
        context=ctx,
        q_hat=cal_marginal.q_hat,
        mu_cont=mu_tgt,
        sigma_cont=sigma_pred,
        a_b=1.0,
        a_c=1.0,
    )

    # Estimate (p, rho, kappa) under a low-rank subspace-aligned conditional generator Q(x|C)
    # vs. unaligned full-dimensional isotropic draws (illustrating ambient box collapse)
    latent_draws = rng.normal(0.0, 0.75, size=(4000, r))
    gen_draws = np.clip(
        mu_tgt + (latent_draws @ basis.T) + rng.normal(0.0, 0.04, size=(4000, d)),
        -5.0,
        5.0,
    )
    ambient_draws = np.clip(mu_tgt + rng.normal(0.0, 0.85, size=(4000, d)), -5.0, 5.0)
    rho_ambient_emp = float(
        np.mean([cut_dom.contains(row) for row in ambient_draws])
    )

    eps_good = 0.08
    good_mask = np.sum((gen_draws - x_star_tgt) ** 2, axis=1) <= eps_good
    in_r_mask = np.array([cut_dom.contains(row) for row in gen_draws], dtype=bool)
    p_emp = float(np.mean(good_mask))
    rho_emp = float(np.mean(in_r_mask))
    kappa_emp = (
        float(np.sum(good_mask & in_r_mask)) / float(np.sum(good_mask))
        if np.any(good_mask)
        else 0.0
    )
    cost_metrics = compute_cost_ratio_metrics(
        p=p_emp,
        rho=rho_emp,
        kappa=kappa_emp,
        c_g=0.01,
        c_r=0.01 / max(rho_emp, 1e-6),
        c_v_bar=1.0,
        c_v_bar_r=1.0,
        beta=0.05,
    )

    def _eval_sanity(
        _c: StructuredContext, x: np.ndarray, _branch: str, _delta: float
    ) -> Tuple[float, VerificationResult]:
        val = float(np.sum((x - x_star_tgt) ** 2))
        return val, VerificationResult(
            decision=VerificationDecision.VERIFIED_FEASIBLE,
            validity_kind=ValidityKind.DETERMINISTIC,
            scope=VerificationScope.FULL_POINT,
            objective_interval=(val, val),
            risk_level=0.0,
            sample_count=1,
            certificate_id="sanity_det",
            cost_ledger=CostBreakdown(verification_samples=1, verification_sec=1e-6),
        )

    loop = BidirectionalLoop(
        context=ctx,
        initial_cut_domain=cut_dom,
        risk_accounts=RiskAccounts(delta_cut=0.05, delta_verify=0.05, baseline_budget_share=0.25),
        total_budget=40,
        evaluate_and_verify_fn=_eval_sanity,
        initial_q_hat=cal_marginal.q_hat,
    )
    run_res = loop.run(seed=seed)

    checks = {
        "marginal_60_gives_rank_58": (cal_marginal.order_statistic_k == 58),
        "pac_60_gives_rank_60": (cal_pac.order_statistic_k == 60),
        "target_optimum_retained": cut_dom.contains(x_star_tgt),
        "complementarity_kappa_exceeds_rho": bool(kappa_emp > rho_emp > 0.0),
        "rejection_speedup_achieved": bool(cost_metrics["rejection_strict_speedup"]),
        "deployed_certified_and_beat_or_matched_b0": (
            run_res.deployment.outcome == DeploymentOutcome.DEPLOY_CERTIFIED
            and run_res.b0_protection_audit["holds"] is True
        ),
    }
    return CounterexampleReport(
        scenario_id="unimodal_low_rank_sanity",
        passed=all(checks.values()),
        metric_availability=MetricAvailability.TRUE_OPTIMAL_SET,
        assertions=checks,
        diagnostics={
            "q_hat_marginal": cal_marginal.q_hat,
            "q_hat_pac": cal_pac.q_hat,
            "p_emp": p_emp,
            "rho_emp": rho_emp,
            "rho_ambient_emp": rho_ambient_emp,
            "kappa_emp": kappa_emp,
            "expected_cost_ratio": cost_metrics["expected_cost_ratio"],
            "deployed_objective": run_res.deployment.objective_estimate,
        },
    )


def run_all_track_s_counterexamples(seed: int = 42) -> Dict[str, CounterexampleReport]:
    """Execute all 6 unified Track S counterexamples + unimodal_low_rank_sanity."""
    runners = {
        "boundary_optimum": run_boundary_optimum,
        "hidden_external_valley": run_hidden_external_valley,
        "symmetric_multiple_optima": run_symmetric_multiple_optima,
        "multimodal_switch": run_multimodal_switch,
        "thin_or_fragmented_feasible_set": run_thin_or_fragmented_feasible_set,
        "increasing_effective_rank": run_increasing_effective_rank,
        "unimodal_low_rank_sanity": run_unimodal_low_rank_sanity,
    }
    return {sid: fn(seed=seed) for sid, fn in runners.items()}
