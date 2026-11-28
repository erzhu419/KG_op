"""Comprehensive Phase 0 (G0) contract & Track S counterexample test suite (v1.2.1).

Verifies 100% of mathematical & engineering contracts across:
- `src.core.config`
- `src.stalactite.calibration` (P0-1, P0-2, P0-7)
- `src.stalactite.explicit_cuts` (P0-2, P0-4)
- `src.stalactite.monotone_relaxation` (P0-5)
- `src.rendezvous.budget_guard` (P0-3, P0-5, P0-6, P0-7)
- `src.rendezvous.bidirectional_loop`
- `src.benchmarks.track_s_counterexamples` (all 6 unified counterexamples + sanity)
"""

from __future__ import annotations

import math
import os

import numpy as np
import pytest
from scipy import stats

from src.benchmarks.track_s_counterexamples import (
    ALL_TRACK_S_SCENARIO_IDS,
    COUNTEREXAMPLE_IDS,
    run_all_track_s_counterexamples,
    run_boundary_optimum,
    run_hidden_external_valley,
    run_increasing_effective_rank,
    run_multimodal_switch,
    run_symmetric_multiple_optima,
    run_thin_or_fragmented_feasible_set,
    run_unimodal_low_rank_sanity,
)
from src.core.config import (
    collect_runtime_metadata,
    enforce_single_thread_env,
    hash_array,
    hash_dict,
    make_rng,
    spawn_rngs,
)
from src.core.interfaces import (
    CostBreakdown,
    CutGeometry,
    DeploymentOutcome,
    MetricAvailability,
    RiskAccounts,
    SamplingSemantics,
    StructuredContext,
    ValidityKind,
    VerificationDecision,
    VerificationResult,
    VerificationScope,
)
from src.rendezvous.bidirectional_loop import BidirectionalLoop
from src.rendezvous.budget_guard import (
    BudgetGuard,
    check_rejection_speedup,
    compute_cost_ratio_metrics,
    compute_hit_count,
)
from src.stalactite.calibration import (
    audit_witness_set_score,
    calibrate_eb_small_m,
    calibrate_pac_binomial,
    calibrate_split_conformal,
    check_latent_covering_applicability,
    compute_joint_score,
    compute_witness_set_score,
    evaluate_mixed_score,
    joint_thresholds,
)
from src.stalactite.explicit_cuts import (
    ContinuousPolytopeCutDomain,
    FullDomainCut,
    MixedBoxCutDomain,
    UnionOfBoxesCutDomain,
    apply_cut_sampling_strategy,
    estimate_region_mass,
)
from src.stalactite.monotone_relaxation import MonotoneRegionTracker, is_superset_domain


@pytest.fixture(autouse=True)
def _single_thread_guard() -> None:
    snap = enforce_single_thread_env(strict=False)
    assert snap["is_single_thread_compliant"] is True


def _sample_mixed_context(d_bin: int = 3, d_cont: int = 2) -> StructuredContext:
    d = d_bin + d_cont
    vtypes = np.array(["bin"] * d_bin + ["cont"] * d_cont)
    lb = np.array([0.0] * d_bin + [-2.0] * d_cont, dtype=float)
    ub = np.array([1.0] * d_bin + [2.0] * d_cont, dtype=float)
    return StructuredContext(
        instance_id="test_mixed_ctx",
        global_features=np.array([1.0, 0.5], dtype=float),
        item_features=np.ones((d, 2), dtype=float),
        variable_types=vtypes,
        bounds=(lb, ub),
    )


# ==============================================================================
# 1. Core Config, RNG Streams, Single-Thread Guard & Deterministic Hashing
# ==============================================================================


def test_config_rng_determinism_and_hashing(monkeypatch: pytest.MonkeyPatch) -> None:
    r1 = make_rng(12345)
    r2 = make_rng(12345)
    assert np.allclose(r1.normal(size=8), r2.normal(size=8))

    s_a1, s_b1 = spawn_rngs(999, 2)
    s_a2, s_b2 = spawn_rngs(999, 2)
    draw_a1 = s_a1.uniform(size=6)
    draw_b1 = s_b1.uniform(size=6)
    assert np.allclose(draw_a1, s_a2.uniform(size=6))
    assert np.allclose(draw_b1, s_b2.uniform(size=6))
    assert not np.allclose(draw_a1, draw_b1)

    a_pos = np.array([0.0, 1.5, -2.5], dtype=np.float64)
    a_neg_zero = np.array([-0.0, 1.5, -2.5], dtype=np.float64)
    assert hash_array(a_pos) == hash_array(a_neg_zero)
    assert hash_array(np.zeros((2, 3))) != hash_array(np.zeros((3, 2)))

    d1 = {"b": 2, "a": np.array([1.0, 2.0]), "mode": CutGeometry.BOX}
    d2 = {"mode": CutGeometry.BOX, "a": np.array([1.0, 2.0]), "b": 2}
    assert hash_dict(d1) == hash_dict(d2)

    meta = collect_runtime_metadata(extra={"phase": "G0"})
    assert meta["numpy_version"] == np.__version__
    assert meta["extra"]["phase"] == "G0"

    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    with pytest.raises(RuntimeError, match="Single-thread execution policy violated"):
        enforce_single_thread_env(strict=True)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")


# ==============================================================================
# 2. Stalactite Calibration Contracts (Split-Conformal, PAC, P0-1, EB, P0-2)
# ==============================================================================


def test_split_conformal_exact_small_m_and_grid_ranks() -> None:
    # n=4, 10 at delta_cut=0.05 -> +inf fallback
    for n_small in (0, 4, 10, 18):
        scores = np.arange(1.0, n_small + 1.0)
        res = calibrate_split_conformal(scores, delta_cut=0.05)
        assert math.isinf(res.q_hat)
        assert res.order_statistic_k is None
        assert res.is_full_domain_fallback is True
        assert res.validity_kind == ValidityKind.FINITE_SAMPLE

    # Exact float-boundary check: n=19 -> (20 * 0.95) = 19 exact, n=59 -> (60 * 0.95) = 57 exact
    res_19 = calibrate_split_conformal(np.arange(1.0, 20.0), delta_cut=0.05)
    assert res_19.order_statistic_k == 19
    assert res_19.q_hat == 19.0

    res_59 = calibrate_split_conformal(np.arange(1.0, 60.0), delta_cut=0.05)
    assert res_59.order_statistic_k == 57
    assert res_59.q_hat == 57.0

    # Standard Phase 1 grid: n=25 -> k=25 (max); n=60 -> k=58
    scores_25 = np.arange(1.0, 26.0)
    res_25 = calibrate_split_conformal(scores_25, delta_cut=0.05)
    assert res_25.order_statistic_k == 25
    assert res_25.q_hat == 25.0

    scores_60 = np.arange(1.0, 61.0)
    res_60 = calibrate_split_conformal(scores_60, delta_cut=0.05)
    assert res_60.order_statistic_k == 58
    assert res_60.q_hat == 58.0


def test_split_conformal_preserves_infinite_unknown_witnesses() -> None:
    # 58 finite scores + 2 +inf ('unknown' witnesses): k=58 on n=60 is finite (58.0)
    scores_two_inf = np.concatenate([np.arange(1.0, 59.0), [np.inf, np.inf]])
    res_ok = calibrate_split_conformal(scores_two_inf, delta_cut=0.05)
    assert res_ok.n_cal == 60
    assert res_ok.n_infinite == 2
    assert res_ok.order_statistic_k == 58
    assert res_ok.q_hat == 58.0

    # 57 finite scores + 3 +inf: k=58 hits +inf naturally without dropping tasks!
    scores_three_inf = np.concatenate([np.arange(1.0, 58.0), [np.inf, np.inf, np.inf]])
    res_inf = calibrate_split_conformal(scores_three_inf, delta_cut=0.05)
    assert res_inf.n_cal == 60
    assert res_inf.n_infinite == 3
    assert res_inf.order_statistic_k == 58
    assert math.isinf(res_inf.q_hat)
    assert res_inf.is_full_domain_fallback is True

    with pytest.raises(ValueError, match="NaN"):
        calibrate_split_conformal([0.1, np.nan, 0.3], delta_cut=0.05)
    with pytest.raises(ValueError, match="-inf"):
        calibrate_split_conformal([0.1, -np.inf, 0.3], delta_cut=0.05)


def test_pac_binomial_exact_n59_threshold() -> None:
    # For delta_cut = beta_cal = 0.05: n <= 58 must fall back to +inf; n = 59 -> k = 59; n = 60 -> k = 60
    for n_fail in (4, 10, 25, 58):
        res_f = calibrate_pac_binomial(
            np.arange(1.0, n_fail + 1.0), delta_cut=0.05, beta_cal=0.05
        )
        assert math.isinf(res_f.q_hat)
        assert res_f.order_statistic_k is None
        assert res_f.is_full_domain_fallback is True

    res_59 = calibrate_pac_binomial(
        np.arange(1.0, 60.0), delta_cut=0.05, beta_cal=0.05
    )
    assert res_59.order_statistic_k == 59
    assert res_59.q_hat == 59.0
    assert res_59.achieved_tail_bound is not None and res_59.achieved_tail_bound <= 0.05

    res_60 = calibrate_pac_binomial(
        np.arange(1.0, 61.0), delta_cut=0.05, beta_cal=0.05
    )
    assert res_60.order_statistic_k == 60
    assert res_60.q_hat == 60.0

    # Interior order statistic for larger calibration size n=200
    res_200 = calibrate_pac_binomial(
        np.arange(1.0, 201.0), delta_cut=0.05, beta_cal=0.05
    )
    assert res_200.order_statistic_k is not None
    k200 = res_200.order_statistic_k
    assert k200 < 200
    assert stats.binom.sf(k200 - 1, 200, 0.95) <= 0.05
    assert stats.binom.sf(k200 - 2, 200, 0.95) > 0.05


def test_witness_set_score_p0_1_and_eb_model_based_tag() -> None:
    ctx = _sample_mixed_context(d_bin=2, d_cont=1)
    q_bin = np.array([0.8, 0.2])
    mu_c = np.array([0.0])
    sg_c = np.array([1.0])

    def _sfn(c: StructuredContext, x: np.ndarray) -> float:
        return evaluate_mixed_score(c, x, q_prob_bin=q_bin, mu_cont=mu_c, sigma_cont=sg_c)

    x_wit = np.array([1.0, 0.0, 0.5])
    # Default feasibility_verified=False MUST conservatively return +inf (Codex Finding #1)
    assert math.isinf(
        compute_witness_set_score(
            _sfn, ctx, x_wit, primal_val=10.04, dual_bound=10.00, epsilon_opt=0.05
        )
    )

    # Valid witness in K_i(epsilon_opt) with explicit feasibility_verified=True
    s_ok = compute_witness_set_score(
        _sfn,
        ctx,
        x_wit,
        primal_val=10.04,
        dual_bound=10.00,
        epsilon_opt=0.05,
        feasibility_verified=True,
    )
    assert math.isclose(s_ok, 0.5, rel_tol=0.0, abs_tol=1e-12)

    # Strict membership (default tol=0.0): even 1e-6 above dual_bound + epsilon_opt -> +inf
    assert math.isinf(
        compute_witness_set_score(
            _sfn,
            ctx,
            x_wit,
            primal_val=10.050001,
            dual_bound=10.00,
            epsilon_opt=0.05,
            feasibility_verified=True,
        )
    )

    # Gap exceeds epsilon_opt -> witness NOT proven in K_i(epsilon_opt) -> +inf ('unknown')
    s_gap = compute_witness_set_score(
        _sfn,
        ctx,
        x_wit,
        primal_val=10.20,
        dual_bound=10.00,
        epsilon_opt=0.05,
        feasibility_verified=True,
    )
    assert math.isinf(s_gap)

    # Missing or unverified witness -> +inf
    assert math.isinf(
        compute_witness_set_score(
            _sfn,
            ctx,
            None,
            primal_val=10.0,
            dual_bound=10.0,
            epsilon_opt=0.1,
            feasibility_verified=True,
        )
    )
    assert math.isinf(
        compute_witness_set_score(
            _sfn,
            ctx,
            x_wit,
            primal_val=10.0,
            dual_bound=10.0,
            epsilon_opt=0.1,
            feasibility_verified=False,
        )
    )

    # Passing score-MIP dual lower bound or restricted-domain dual bound MUST raise ValueError
    with pytest.raises(ValueError, match="score-MIP dual lower bounds"):
        compute_witness_set_score(
            _sfn,
            ctx,
            x_wit,
            primal_val=10.0,
            dual_bound=10.0,
            epsilon_opt=0.1,
            score_mip_dual_bound=0.12,
        )
    with pytest.raises(ValueError, match="restricted-domain"):
        compute_witness_set_score(
            _sfn,
            ctx,
            x_wit,
            primal_val=10.0,
            dual_bound=10.0,
            epsilon_opt=0.1,
            is_restricted_dual_bound=True,
        )

    # Small-M EB fallback MUST be tagged MODEL_BASED, never FINITE_SAMPLE
    eb_4 = calibrate_eb_small_m([0.2, 0.4, 0.3, 0.5], delta_cut=0.05)
    assert eb_4.validity_kind == ValidityKind.MODEL_BASED
    assert eb_4.validity_kind.value == "model_based"
    assert eb_4.metadata["distribution_free"] is False
    assert math.isfinite(eb_4.q_hat)


def test_joint_mixed_score_and_thresholds_p0_2() -> None:
    a_b, a_c = 0.4, 2.5
    q_hat = 1.2
    q_b, q_c = joint_thresholds(q_hat, a_b=a_b, a_c=a_c)
    assert math.isclose(q_b, 0.48, abs_tol=1e-12)
    assert math.isclose(q_c, 3.00, abs_tol=1e-12)

    qb_inf, qc_inf = joint_thresholds(np.inf, a_b=a_b, a_c=a_c)
    assert math.isinf(qb_inf) and math.isinf(qc_inf)

    # Exact sublevel equivalence: S <= q_hat iff s_bin <= q_b and s_cont <= q_c
    rng = make_rng(7)
    for _ in range(50):
        sb = float(rng.uniform(0.0, 1.0))
        sc = float(rng.uniform(0.0, 5.0))
        s_joint = compute_joint_score(
            s_bin=sb, s_cont=sc, a_b=a_b, a_c=a_c, has_bin=True, has_cont=True
        )
        assert (s_joint <= q_hat + 1e-12) == (
            (sb <= q_b + 1e-12) and (sc <= q_c + 1e-12)
        )

    # Single-variable-type regimes
    assert math.isclose(
        compute_joint_score(0.6, None, a_b=0.5, a_c=1.0, has_bin=True, has_cont=False),
        1.2,
    )
    assert math.isclose(
        compute_joint_score(None, 3.0, a_b=0.5, a_c=1.5, has_bin=False, has_cont=True),
        2.0,
    )


# ==============================================================================
# 3. Explicit Cut Geometries & Honest SamplingSemantics
# ==============================================================================


def test_mixed_box_binary_regimes_and_empty_set_fallbacks() -> None:
    ctx = _sample_mixed_context(d_bin=3, d_cont=2)
    q_prob = np.array([0.15, 0.45, 0.50])
    mu_c = np.array([0.0, 0.5])
    sg_c = np.array([0.5, 0.5])

    # Regime 1: q_b >= 1.0 -> all binary sets {0, 1}
    dom_wide = MixedBoxCutDomain(
        ctx, q_hat=1.2, q_prob_bin=q_prob, mu_cont=mu_c, sigma_cont=sg_c
    )
    assert dom_wide.geometry == CutGeometry.MIXED_INTEGER
    assert dom_wide.sampling_semantics == SamplingSemantics.REPAIRED_PUSHFORWARD
    assert all(dom_wide.binary_allowed_sets[j] == [0, 1] for j in (0, 1, 2))
    assert dom_wide.had_empty_binary_sets is False

    # Regime 2: 0.5 <= q_b < 1.0 (q_b = 0.6) -> j=0 fixed to [0], j=1,2 unfixed [0,1]
    dom_mid = MixedBoxCutDomain(
        ctx, q_hat=0.6, q_prob_bin=q_prob, mu_cont=mu_c, sigma_cont=sg_c
    )
    assert dom_mid.binary_allowed_sets[0] == [0]
    assert dom_mid.binary_allowed_sets[1] == [0, 1]
    assert dom_mid.binary_allowed_sets[2] == [0, 1]
    assert dom_mid.had_empty_binary_sets is False

    # Regime 3: q_b < 0.5 (q_b = 0.3) -> j=0 gives [0], j=1 (0.45) & j=2 (0.50) are EMPTY!
    dom_tight = MixedBoxCutDomain(
        ctx,
        q_hat=0.3,
        q_prob_bin=q_prob,
        mu_cont=mu_c,
        sigma_cont=sg_c,
        empty_binary_fallback="relax_to_nearest_or_full",
    )
    assert dom_tight.had_empty_binary_sets is True
    assert dom_tight.empty_binary_coords == [1, 2]
    assert dom_tight.binary_allowed_sets[0] == [0]
    assert dom_tight.binary_allowed_sets[1] == [0]  # nearest to 0.45 is 0
    assert dom_tight.binary_allowed_sets[2] == [0, 1]  # tied at 0.50 -> full {0, 1}

    pr = dom_tight.project_continuous(np.array([0.0, 0.0, 1.0, 10.0, -10.0]))
    assert pr.status == "exact" and pr.iterations == 1 and pr.residual == 0.0
    assert dom_tight.contains(pr.x_proj)

    # Pure continuous box -> CutGeometry.BOX & exact SamplingSemantics.BOX_UNIFORM
    ctx_box = StructuredContext(
        instance_id="pure_box",
        global_features=np.array([1.0]),
        item_features=np.ones((2, 1)),
        variable_types=np.array(["cont", "cont"]),
        bounds=(np.array([-2.0, -2.0]), np.array([2.0, 2.0])),
    )
    dom_pure_box = MixedBoxCutDomain(
        ctx_box, q_hat=1.0, mu_cont=np.zeros(2), sigma_cont=np.full(2, 0.5)
    )
    assert dom_pure_box.geometry == CutGeometry.BOX
    assert dom_pure_box.sampling_semantics == SamplingSemantics.BOX_UNIFORM
    sr_box = dom_pure_box.sample(16, make_rng(3))
    assert sr_box.sampling_semantics == SamplingSemantics.BOX_UNIFORM
    assert all(dom_pure_box.contains(row) for row in sr_box.samples)


def test_continuous_polytope_dykstra_and_honest_semantics() -> None:
    ctx = StructuredContext(
        instance_id="poly_ctx",
        global_features=np.array([1.0]),
        item_features=np.ones((2, 1)),
        variable_types=np.array(["cont", "cont"]),
        bounds=(np.array([0.0, 0.0]), np.array([2.0, 2.0])),
    )
    # Triangle {x >= 0 : x_0 + x_1 <= 1.0}
    A_ub = np.array([[1.0, 1.0]], dtype=float)
    b_ub = np.array([1.0], dtype=float)

    poly_proj = ContinuousPolytopeCutDomain(
        ctx, A_ub=A_ub, b_ub=b_ub, sampling_mode="projected_pushforward"
    )
    assert poly_proj.geometry == CutGeometry.CONTINUOUS_POLYTOPE
    assert poly_proj.sampling_semantics == SamplingSemantics.PROJECTED_PUSHFORWARD

    # Exact Euclidean projection of (1.5, 1.5) onto {x >= 0 : x_0 + x_1 <= 1} is (0.5, 0.5)
    pr = poly_proj.project_continuous(np.array([1.5, 1.5]))
    assert pr.status in ("exact", "converged")
    assert pr.residual <= 1e-8
    assert np.allclose(pr.x_proj, np.array([0.5, 0.5]), atol=1e-6)

    # 1-Lipschitz non-expansiveness check toward x* in R
    x_star = np.array([0.2, 0.3])
    assert poly_proj.contains(x_star)
    ext = np.array([1.8, 0.9])
    pr_ext = poly_proj.project_continuous(ext)
    assert np.linalg.norm(pr_ext.x_proj - x_star) <= np.linalg.norm(ext - x_star) + 1e-7

    sr_p = poly_proj.sample(20, make_rng(11))
    assert sr_p.sampling_semantics == SamplingSemantics.PROJECTED_PUSHFORWARD
    assert all(poly_proj.contains(row, tol=1e-6) for row in sr_p.samples)

    poly_hr = ContinuousPolytopeCutDomain(
        ctx, A_ub=A_ub, b_ub=b_ub, sampling_mode="hit_and_run"
    )
    sr_hr = poly_hr.sample(20, make_rng(12))
    assert sr_hr.sampling_semantics == SamplingSemantics.APPROXIMATE_HIT_AND_RUN
    assert all(poly_hr.contains(row, tol=1e-6) for row in sr_hr.samples)

    # Never allow mislabeling as box_uniform or exact_conditional_rejection
    for forbidden in ("box_uniform", "exact_conditional_rejection"):
        with pytest.raises(ValueError, match="Honest SamplingSemantics violation"):
            ContinuousPolytopeCutDomain(
                ctx, A_ub=A_ub, b_ub=b_ub, sampling_mode=forbidden
            )


def test_union_of_boxes_same_mode_score_and_membership() -> None:
    ctx = _sample_mixed_context(d_bin=2, d_cont=2)
    m1 = MixedBoxCutDomain(
        ctx,
        q_hat=0.3,
        q_prob_bin=np.array([0.95, 0.05]),
        mu_cont=np.array([-1.0, -1.0]),
        sigma_cont=np.array([0.5, 0.5]),
    )
    m2 = MixedBoxCutDomain(
        ctx,
        q_hat=0.3,
        q_prob_bin=np.array([0.05, 0.95]),
        mu_cont=np.array([1.0, 1.0]),
        sigma_cont=np.array([0.5, 0.5]),
    )
    u_dom = UnionOfBoxesCutDomain([m1, m2])
    assert u_dom.geometry == CutGeometry.UNION_OF_BOXES
    assert u_dom.contains(np.array([1.0, 0.0, -1.0, -1.0]))
    assert u_dom.contains(np.array([0.0, 1.0, 1.0, 1.0]))
    # Cross-mode chimera (binary from mode 1, continuous from mode 2) MUST be rejected!
    chimera = np.array([1.0, 0.0, 1.0, 1.0])
    assert not u_dom.contains(chimera)
    assert u_dom.evaluate_score(chimera) > 0.3

    sr = u_dom.sample(24, make_rng(21))
    assert sr.sampling_semantics == SamplingSemantics.REPAIRED_PUSHFORWARD
    assert all(u_dom.contains(row) for row in sr.samples)


# ==============================================================================
# 4. Monotone Relaxation & 4-State Hard-Exclusion Guard
# ==============================================================================


def test_monotone_region_tracker_and_hard_cut_guard() -> None:
    ctx = _sample_mixed_context(d_bin=2, d_cont=2)
    r0 = MixedBoxCutDomain(
        ctx,
        q_hat=0.4,
        q_prob_bin=np.array([0.9, 0.1]),
        mu_cont=np.array([0.0, 0.0]),
        sigma_cont=np.array([0.5, 0.5]),
    )
    tracker = MonotoneRegionTracker(initial_domain=r0, initial_q_hat=0.4)

    # Monotone widening succeeds and spends zero extra delta_cut
    r1 = tracker.widen_threshold(0.8)
    assert is_superset_domain(r1, r0)
    assert tracker.extra_delta_cut_spent == 0.0
    assert tracker.expansion_count == 1

    # Shrinking q_hat MUST fail
    with pytest.raises(ValueError, match="Cannot shrink"):
        tracker.widen_threshold(0.6)

    # Shifting center online so old box is no longer a subset MUST fail
    drifted = MixedBoxCutDomain(
        ctx,
        q_hat=0.9,
        q_prob_bin=np.array([0.9, 0.1]),
        mu_cont=np.array([1.5, 1.5]),
        sigma_cont=np.array([0.5, 0.5]),
    )
    with pytest.raises(ValueError, match="Monotone invariant violated"):
        tracker.expand_to_domain(drifted, new_q_hat=0.9)

    # Fallback to FullDomainCut succeeds monotonically
    r_full = tracker.fallback_to_full_domain()
    assert isinstance(r_full, FullDomainCut)
    assert tracker.extra_delta_cut_spent == 0.0

    # Hard exclusion authorization guard checks
    not_cert = VerificationResult(
        decision=VerificationDecision.NOT_CERTIFIED,
        validity_kind=ValidityKind.FINITE_SAMPLE,
        scope=VerificationScope.REGION,
        objective_interval=(0.0, 1.0),
        risk_level=0.01,
        sample_count=30,
        certificate_id="nc_1",
    )
    assert not tracker.try_add_hard_exclusion(not_cert, VerificationScope.FULL_POINT)

    stat_infeas = VerificationResult(
        decision=VerificationDecision.PROVEN_INFEASIBLE,
        validity_kind=ValidityKind.FINITE_SAMPLE,
        scope=VerificationScope.REGION,
        objective_interval=(math.inf, math.inf),
        risk_level=0.01,
        sample_count=30,
        certificate_id="stat_inf",
    )
    assert not tracker.try_add_hard_exclusion(stat_infeas, VerificationScope.FULL_POINT)

    bad_pt = np.array([1.0, 1.0, 0.2, -0.2])
    point_det_infeas = VerificationResult(
        decision=VerificationDecision.PROVEN_INFEASIBLE,
        validity_kind=ValidityKind.DETERMINISTIC,
        scope=VerificationScope.FULL_POINT,
        objective_interval=(math.inf, math.inf),
        risk_level=0.0,
        sample_count=1,
        certificate_id="pt_det_inf",
        instance_hash=ctx.instance_hash,
        subject_payload=bad_pt.copy(),
    )
    # Single full point infeasibility CANNOT exclude an entire binary configuration!
    assert not tracker.try_add_hard_exclusion(
        point_det_infeas,
        VerificationScope.BINARY_CONFIGURATION,
        excluded_point_or_pattern=bad_pt[:2],
    )
    # Single full point deterministic infeasibility CANNOT exclude a nearby perturbed point (exact match only!)
    assert not tracker.try_add_hard_exclusion(
        point_det_infeas,
        VerificationScope.FULL_POINT,
        excluded_point_or_pattern=bad_pt + np.array([0.0, 0.0, 5e-10, 0.0]),
    )
    # Caller cannot override domain instance_hash with a conflicting hash!
    assert not tracker.try_add_hard_exclusion(
        point_det_infeas,
        VerificationScope.FULL_POINT,
        excluded_point_or_pattern=bad_pt,
        target_instance_hash="forged_other_hash",
    )
    # Absent instance_hash on certificate MUST be rejected!
    no_hash_infeas = VerificationResult(
        decision=VerificationDecision.PROVEN_INFEASIBLE,
        validity_kind=ValidityKind.DETERMINISTIC,
        scope=VerificationScope.FULL_POINT,
        objective_interval=(math.inf, math.inf),
        risk_level=0.0,
        sample_count=1,
        certificate_id="pt_no_hash",
        instance_hash=None,
        subject_payload=bad_pt.copy(),
    )
    assert not no_hash_infeas.authorizes_hard_exclusion(
        VerificationScope.FULL_POINT,
        target_instance_hash=None,
        target_subject=bad_pt,
    )
    # Single full point deterministic infeasibility CAN exclude that exact full point
    assert tracker.try_add_hard_exclusion(
        point_det_infeas,
        VerificationScope.FULL_POINT,
        excluded_point_or_pattern=bad_pt,
    )
    assert tracker.is_excluded_by_hard_cuts(bad_pt)


# ==============================================================================
# 5. BudgetGuard, Shared FWER, 4 Deployment States, Cost Ratio & Hit Counts
# ==============================================================================


def test_budget_guard_shared_fwer_and_four_deployment_outcomes() -> None:
    risk = RiskAccounts(delta_cut=0.05, delta_verify=0.05, baseline_budget_share=0.25)
    guard = BudgetGuard(total_budget=20, risk_accounts=risk, objective_is_deterministic=True)
    assert guard.ledger.baseline_budget_cap == 5
    assert guard.ledger.learning_budget_cap == 15

    # Summable exploration schedule must be rejected
    with pytest.raises(ValueError, match="sum_"):
        BudgetGuard(
            total_budget=20,
            risk_accounts=risk,
            exploration_floor=0.0,
            exploration_scale=1.0,
            exploration_power=2.0,
        )

    # Shared verification FWER across BOTH branches: 0.03 + 0.03 = 0.06 > 0.05 -> ValueError!
    guard.allocate_verify_risk("learning", 0.03)
    with pytest.raises(ValueError, match="Verification FWER budget exceeded"):
        guard.allocate_verify_risk("baseline_b0", 0.03)
    guard.allocate_verify_risk("baseline_b0", 0.02)
    assert math.isclose(guard.ledger.spent_verify_risk, 0.05, abs_tol=1e-12)

    # Non-deterministic verification with zero/negative/NaN risk MUST be rejected (Codex Finding #3)
    stat_guard = BudgetGuard(total_budget=10, risk_accounts=risk, objective_is_deterministic=False)
    for bad_risk in (0.0, -0.01, math.nan):
        bad_ver = VerificationResult(
            decision=VerificationDecision.VERIFIED_FEASIBLE,
            validity_kind=ValidityKind.FINITE_SAMPLE,
            scope=VerificationScope.FULL_POINT,
            objective_interval=(1.0, 1.0),
            risk_level=bad_risk,
            sample_count=10,
            certificate_id="bad_stat",
        )
        with pytest.raises(ValueError, match="P0-5 violation"):
            stat_guard.record_evaluation("learning", np.array([0.0, 0.0]), 1.0, bad_ver)
    # Valid preallocated risk slot can be consumed ONCE, not double-spent
    stat_guard.allocate_verify_risk("learning", 0.02)
    good_stat_ver = VerificationResult(
        decision=VerificationDecision.VERIFIED_FEASIBLE,
        validity_kind=ValidityKind.FINITE_SAMPLE,
        scope=VerificationScope.FULL_POINT,
        objective_interval=(1.0, 1.0),
        risk_level=0.02,
        sample_count=10,
        certificate_id="ok_stat",
    )
    stat_guard.record_evaluation(
        "learning", np.array([0.0, 0.0]), 1.0, good_stat_ver, preallocated_risk_slot=0.02
    )
    with pytest.raises(ValueError, match="insufficient preallocated risk balance"):
        stat_guard.record_evaluation(
            "learning", np.array([0.0, 0.0]), 1.0, good_stat_ver, preallocated_risk_slot=0.02
        )

    # Without certified candidates: ABSTAIN vs DEPLOY_KNOWN_SAFE vs DEPLOY_UNCERTIFIED_OVERRIDE
    res_abstain = guard.select_deployment_outcome()
    assert res_abstain.outcome == DeploymentOutcome.ABSTAIN
    assert res_abstain.solution is None

    sq = np.array([0.0, 0.0])
    res_safe = guard.select_deployment_outcome(
        known_safe_solution=sq, known_safe_objective=2.5
    )
    assert res_safe.outcome == DeploymentOutcome.DEPLOY_KNOWN_SAFE
    assert res_safe.verified_certificate_id == "known_safe_status_quo"

    res_override = guard.select_deployment_outcome(
        allow_uncertified_override=True,
        override_solution=np.array([1.0, 1.0]),
        override_objective=1.8,
    )
    assert res_override.outcome == DeploymentOutcome.DEPLOY_UNCERTIFIED_OVERRIDE
    assert res_override.verified_certificate_id is None  # Never counted as E_FC!

    # Add certified solutions to both branches and verify DEPLOY_CERTIFIED + B_0 protection
    ver_ok = VerificationResult(
        decision=VerificationDecision.VERIFIED_FEASIBLE,
        validity_kind=ValidityKind.DETERMINISTIC,
        scope=VerificationScope.FULL_POINT,
        objective_interval=(1.0, 1.0),
        risk_level=0.0,
        sample_count=1,
        certificate_id="ok_det",
    )
    guard.record_evaluation("baseline_b0", np.array([0.5, 0.5]), 1.2, ver_ok)
    guard.record_evaluation(
        "learning", np.array([0.1, 0.1]), 0.8, ver_ok, is_global_draw=True
    )
    assert guard.ledger.global_eval_count == 1
    res_cert = guard.select_deployment_outcome()
    assert res_cert.outcome == DeploymentOutcome.DEPLOY_CERTIFIED
    assert res_cert.branch_source == "learning"
    assert math.isclose(res_cert.objective_estimate, 0.8)
    assert guard.verify_b0_pathwise_protection(res_cert)["holds"] is True

    # Noisy objective mode refuses to claim deterministic pathwise true-J inequality (P0-6)
    noisy_guard = BudgetGuard(
        total_budget=10, risk_accounts=risk, objective_is_deterministic=False
    )
    assert (
        noisy_guard.verify_b0_pathwise_protection(res_cert)["guarantee_applicable"]
        is False
    )


def test_cost_ratio_p0_3_and_hit_count_boundaries_p0_7() -> None:
    # Hit-count boundary checks (P0-7 + Codex Finding #6)
    assert compute_hit_count(1.0, beta=0.05) == 1
    with pytest.raises(ValueError, match="in \\[0, 1\\]"):
        compute_hit_count(1.2, beta=0.05)
    assert math.isinf(compute_hit_count(0.0, beta=0.05))
    assert compute_hit_count(0.5, beta=0.05) == math.ceil(math.log(0.05) / math.log(0.5))

    # Zero-measure region rho=0 -> conditioning undefined (NEVER hit_count=1 or ratio=0!)
    m_zero_rho = compute_cost_ratio_metrics(
        p=0.1, rho=0.0, kappa=0.0, c_g=1.0, c_r=1.0, c_v_bar=2.0
    )
    assert m_zero_rho["conditioning_defined"] is False
    assert m_zero_rho["p_r"] is None
    assert math.isinf(m_zero_rho["hit_count_conditional"])
    assert math.isinf(m_zero_rho["expected_cost_ratio"])
    assert m_zero_rho["rejection_strict_speedup"] is False

    # Incoherent probabilities kappa * p > rho MUST raise ValueError
    with pytest.raises(ValueError, match="Incoherent probabilities"):
        compute_cost_ratio_metrics(p=0.5, rho=0.2, kappa=0.8, c_g=1.0, c_v_bar=2.0)

    # Case A: kappa > rho AND c_v/c_g > (1-kappa)/(kappa-rho) -> strict speedup (< 1)
    # kappa=0.8, rho=0.2 -> threshold = 0.2 / 0.6 = 1/3. With c_g=1, c_v=2 -> 2 > 1/3 -> gain!
    m_gain = compute_cost_ratio_metrics(
        p=0.1, rho=0.2, kappa=0.8, c_g=1.0, c_r=5.0, c_v_bar=2.0, c_v_bar_r=2.0
    )
    assert m_gain["rejection_concentration_ok"] is True
    assert m_gain["rejection_strict_speedup"] is True
    assert m_gain["expected_cost_ratio"] < 1.0

    # Case B: kappa > rho BUT c_v/c_g <= (1-kappa)/(kappa-rho) -> NO net speedup (>= 1)!
    m_cheap_v = compute_cost_ratio_metrics(
        p=0.1, rho=0.2, kappa=0.8, c_g=1.0, c_r=5.0, c_v_bar=0.2, c_v_bar_r=0.2
    )
    assert m_cheap_v["rejection_concentration_ok"] is True
    assert m_cheap_v["rejection_strict_speedup"] is False
    assert m_cheap_v["expected_cost_ratio"] > 1.0

    # Case C: Over-pruning kappa < rho -> NEVER speeds up even when verification is huge!
    m_bad_cut = compute_cost_ratio_metrics(
        p=0.1, rho=0.5, kappa=0.2, c_g=1.0, c_r=2.0, c_v_bar=100.0, c_v_bar_r=100.0
    )
    assert m_bad_cut["rejection_concentration_ok"] is False
    assert m_bad_cut["rejection_strict_speedup"] is False
    assert m_bad_cut["expected_cost_ratio"] > 1.0
    assert m_bad_cut["expected_trials_conditional"] > m_bad_cut["expected_trials_base"]


# ==============================================================================
# 6. All 6 Unified Track S Counterexamples + Unimodal Low-Rank Sanity
# ==============================================================================


def test_track_s_exact_scenario_ids() -> None:
    assert COUNTEREXAMPLE_IDS == (
        "boundary_optimum",
        "hidden_external_valley",
        "symmetric_multiple_optima",
        "multimodal_switch",
        "thin_or_fragmented_feasible_set",
        "increasing_effective_rank",
    )
    assert len(ALL_TRACK_S_SCENARIO_IDS) == 7


@pytest.mark.parametrize(
    "runner,expected_id",
    [
        (run_boundary_optimum, "boundary_optimum"),
        (run_hidden_external_valley, "hidden_external_valley"),
        (run_symmetric_multiple_optima, "symmetric_multiple_optima"),
        (run_multimodal_switch, "multimodal_switch"),
        (run_thin_or_fragmented_feasible_set, "thin_or_fragmented_feasible_set"),
        (run_increasing_effective_rank, "increasing_effective_rank"),
        (run_unimodal_low_rank_sanity, "unimodal_low_rank_sanity"),
    ],
)
def test_individual_track_s_counterexample(runner, expected_id: str) -> None:
    report = runner(seed=42)
    assert report.scenario_id == expected_id
    assert report.metric_availability == MetricAvailability.TRUE_OPTIMAL_SET
    failed_assertions = [k for k, v in report.assertions.items() if not v]
    assert report.passed is True, f"{expected_id} failed assertions: {failed_assertions}"


def test_run_all_track_s_counterexamples_deterministic() -> None:
    suite_1 = run_all_track_s_counterexamples(seed=101)
    suite_2 = run_all_track_s_counterexamples(seed=101)
    assert tuple(suite_1.keys()) == ALL_TRACK_S_SCENARIO_IDS
    for sid in ALL_TRACK_S_SCENARIO_IDS:
        assert suite_1[sid].passed is True
        assert suite_1[sid].assertions == suite_2[sid].assertions
        assert suite_1[sid].diagnostics == suite_2[sid].diagnostics

    # Multi-seed stability check across all 7 scenarios
    for seed_val in (0, 7, 42, 2026):
        suite_s = run_all_track_s_counterexamples(seed=seed_val)
        for sid, rep in suite_s.items():
            assert rep.passed is True, f"{sid} failed at seed={seed_val}: {rep.assertions}"


def test_codex_regression_unbiased_rejection_and_loop_final_semantics() -> None:
    """Regression checks for Codex Findings #2, #4, and #7."""
    # Finding #7: Always-accepting rejection batch of 16 for n=1 MUST report accepted_ratio == 1.0
    ctx = StructuredContext(
        instance_id="rej_unbiased",
        global_features=np.array([1.0]),
        item_features=np.ones((2, 1)),
        variable_types=np.array(["cont", "cont"]),
        bounds=(np.array([-1.0, -1.0]), np.array([1.0, 1.0])),
    )
    full_dom = FullDomainCut(ctx)
    sr_one = apply_cut_sampling_strategy(
        lambda k, r: np.zeros((k, 2), dtype=float),
        full_dom,
        n=1,
        rng=make_rng(1),
        strategy="rejection",
    )
    assert sr_one.accepted_ratio == 1.0
    assert sr_one.metadata["examined_until_n"] == 1
    assert sr_one.metadata["total_batch_accepted"] == sr_one.metadata["total_batch_drawn"]

    # Failed repair MUST NOT mislabel unchanged candidate as REPAIRED_PUSHFORWARD
    def _always_det_ok_fail(_c, x, _b, _d):
        val = float(np.sum(x ** 2))
        return val, VerificationResult(
            decision=VerificationDecision.VERIFIED_FEASIBLE,
            validity_kind=ValidityKind.DETERMINISTIC,
            scope=VerificationScope.FULL_POINT,
            objective_interval=(val, val),
            risk_level=0.0,
            sample_count=1,
            certificate_id="det",
        )

    from src.core.interfaces import RepairResult

    loop_fail_rep = BidirectionalLoop(
        context=ctx,
        initial_cut_domain=full_dom,
        risk_accounts=RiskAccounts(delta_cut=0.05, delta_verify=0.05, baseline_budget_share=0.0),
        total_budget=3,
        evaluate_and_verify_fn=_always_det_ok_fail,
        local_proposal_fn=lambda _d, _r: (
            np.array([0.2, 0.2]),
            SamplingSemantics.BASE_GENERATOR,
            1e-6,
        ),
        repair_fn=lambda _c, x: RepairResult(
            solution=x,
            status="failed",
            distance_moved=0.0,
            objective_delta_bound=None,
            wall_sec=1e-6,
        ),
        exploration_floor=0.0,
        exploration_scale=1e-12,
    )
    res_fail_rep = loop_fail_rep.run(seed=5)
    assert all(s == SamplingSemantics.BASE_GENERATOR for s in res_fail_rep.sampling_semantics_trace)

    # Atomic budget guard: rejected evaluation must NOT consume branch budget, and tiny 1e-13 risk cannot use 0 slot
    ag = BudgetGuard(
        total_budget=10,
        risk_accounts=RiskAccounts(delta_cut=0.05, delta_verify=0.05, baseline_budget_share=0.2),
        objective_is_deterministic=False,
    )
    tiny_ver = VerificationResult(
        decision=VerificationDecision.VERIFIED_FEASIBLE,
        validity_kind=ValidityKind.FINITE_SAMPLE,
        scope=VerificationScope.FULL_POINT,
        objective_interval=(1.0, 1.0),
        risk_level=1e-13,
        sample_count=10,
        certificate_id="tiny",
    )
    with pytest.raises(ValueError, match="preallocated_risk_slot"):
        ag.record_evaluation(
            "learning", np.zeros(2), 1.0, tiny_ver, preallocated_risk_slot=0.0
        )
    assert ag.ledger.used_learning_budget == 0

    # Findings #2 & #4: Repair overrides local semantics; custom global kernel is not BOX_UNIFORM;
    # hard_inner_shrinkage redraw updates semantics AND clears is_global!
    from src.core.interfaces import RepairResult

    def _always_det_ok(_c, x, _b, _d):
        val = float(np.sum(x ** 2))
        return val, VerificationResult(
            decision=VerificationDecision.VERIFIED_FEASIBLE,
            validity_kind=ValidityKind.DETERMINISTIC,
            scope=VerificationScope.FULL_POINT,
            objective_interval=(val, val),
            risk_level=0.0,
            sample_count=1,
            certificate_id="det",
        )

    risk = RiskAccounts(delta_cut=0.05, delta_verify=0.05, baseline_budget_share=0.0)

    # Custom global kernel without repair -> BASE_GENERATOR (not BOX_UNIFORM)
    loop_custom = BidirectionalLoop(
        context=ctx,
        initial_cut_domain=full_dom,
        risk_accounts=risk,
        total_budget=4,
        evaluate_and_verify_fn=_always_det_ok,
        global_kernel_fn=lambda _c, _r: np.array([0.1, 0.1]),
        exploration_floor=1.0,
    )
    res_custom = loop_custom.run(seed=5)
    assert all(s == SamplingSemantics.BASE_GENERATOR for s in res_custom.sampling_semantics_trace)

    # Local draw + external repair -> REPAIRED_PUSHFORWARD
    loop_rep = BidirectionalLoop(
        context=ctx,
        initial_cut_domain=full_dom,
        risk_accounts=risk,
        total_budget=4,
        evaluate_and_verify_fn=_always_det_ok,
        local_proposal_fn=lambda _d, _r: (
            np.array([0.2, 0.2]),
            SamplingSemantics.EXACT_CONDITIONAL_REJECTION,
            1e-6,
        ),
        repair_fn=lambda _c, x: RepairResult(
            solution=np.clip(x, -0.5, 0.5),
            status="feasible",
            distance_moved=0.0,
            objective_delta_bound=0.0,
            wall_sec=1e-6,
        ),
        exploration_floor=0.0,
        exploration_scale=1e-12,
    )
    res_rep = loop_rep.run(seed=5)
    assert all(s == SamplingSemantics.REPAIRED_PUSHFORWARD for s in res_rep.sampling_semantics_trace)

    # Hard-shrinkage redraw replacing global draw -> clears is_global and marks reachability invalid
    loop_hs = BidirectionalLoop(
        context=ctx,
        initial_cut_domain=full_dom,
        risk_accounts=risk,
        total_budget=4,
        evaluate_and_verify_fn=_always_det_ok,
        global_kernel_fn=lambda _c, _r: np.array([0.95, 0.95]),
        certification_mode="hard_inner_shrinkage",
        hard_inner_admissible_fn=lambda x: bool(x[0] <= 0.5),
        exploration_floor=1.0,
    )
    res_hs = loop_hs.run(seed=5)
    assert res_hs.metadata["global_draws_filtered_by_hard_shrinkage"] > 0
    assert res_hs.reachability_audit["reachability_valid"] is False
    assert res_hs.ledger.global_eval_count < 4
    assert any(
        s == SamplingSemantics.EXACT_CONDITIONAL_REJECTION
        for s in res_hs.sampling_semantics_trace
    )


# ==============================================================================
# 7. GPT-6 Pro Round-1 Code Audit Regression Tests (A2, B, E, G, §1.3)
# ==============================================================================


def test_gpt6pro_defect_a2_provenance_and_region_counterexample() -> None:
    """Exact GPT-6 Pro A2 counterexample: D = {(0, z) : z <= 0.25} cannot exclude y=0 or (0, 1)."""
    ctx = StructuredContext(
        instance_id="a2_ctx",
        global_features=np.array([1.0]),
        item_features=np.ones((2, 1)),
        variable_types=np.array(["bin", "cont"]),
        bounds=(np.array([0.0, 0.0]), np.array([1.0, 1.0])),
        metadata={"instance_hash": "hash_inst_A"},
    )
    region_d = {"y": 0.0, "z_max": 0.25}

    def _region_contains(reg: dict, scope: VerificationScope, target: np.ndarray) -> bool:
        # Only a full point (0, z) with z <= 0.25 is contained in D; y=0 covers z in [0,1] > D!
        if scope != VerificationScope.FULL_POINT:
            return False
        arr = np.asarray(target, dtype=float).ravel()
        return bool(arr.size == 2 and abs(arr[0] - reg["y"]) <= 1e-9 and arr[1] <= reg["z_max"] + 1e-9)

    ver_region = VerificationResult(
        decision=VerificationDecision.PROVEN_INFEASIBLE,
        validity_kind=ValidityKind.DETERMINISTIC,
        scope=VerificationScope.REGION,
        objective_interval=(math.inf, math.inf),
        risk_level=0.0,
        sample_count=1,
        certificate_id="reg_D",
        instance_hash="hash_inst_A",
        subject_region=region_d,
    )
    # Without region_contains_fn, REGION NEVER auto-widens!
    assert not ver_region.authorizes_hard_exclusion(
        VerificationScope.BINARY_CONFIGURATION,
        target_instance_hash="hash_inst_A",
        target_subject=np.array([0.0]),
    )
    assert not ver_region.authorizes_hard_exclusion(
        VerificationScope.FULL_POINT,
        target_instance_hash="hash_inst_A",
        target_subject=np.array([0.0, 0.2]),
    )
    # With explicit region_contains_fn: (0, 0.2) authorized; (0, 1.0) and y=0 REJECTED!
    assert ver_region.authorizes_hard_exclusion(
        VerificationScope.FULL_POINT,
        target_instance_hash="hash_inst_A",
        target_subject=np.array([0.0, 0.2]),
        region_contains_fn=_region_contains,
    )
    assert not ver_region.authorizes_hard_exclusion(
        VerificationScope.FULL_POINT,
        target_instance_hash="hash_inst_A",
        target_subject=np.array([0.0, 1.0]),
        region_contains_fn=_region_contains,
    )
    assert not ver_region.authorizes_hard_exclusion(
        VerificationScope.BINARY_CONFIGURATION,
        target_instance_hash="hash_inst_A",
        target_subject=np.array([0.0]),
        region_contains_fn=_region_contains,
    )
    # Wrong instance_hash MUST be rejected!
    assert not ver_region.authorizes_hard_exclusion(
        VerificationScope.FULL_POINT,
        target_instance_hash="hash_inst_B",
        target_subject=np.array([0.0, 0.2]),
        region_contains_fn=_region_contains,
    )

    # MonotoneRegionTracker extracts instance_hash from context.metadata automatically
    tracker = MonotoneRegionTracker(initial_domain=FullDomainCut(ctx), initial_q_hat=math.inf)
    assert tracker.try_add_hard_exclusion(
        ver_region,
        VerificationScope.FULL_POINT,
        excluded_point_or_pattern=np.array([0.0, 0.2]),
        region_contains_fn=_region_contains,
    )
    assert not tracker.try_add_hard_exclusion(
        ver_region,
        VerificationScope.BINARY_CONFIGURATION,
        excluded_point_or_pattern=np.array([0.0]),
        region_contains_fn=_region_contains,
    )
    # Ungrounded certificate (subject_payload=None) NEVER authorizes hard exclusion
    ungrounded = VerificationResult(
        decision=VerificationDecision.PROVEN_INFEASIBLE,
        validity_kind=ValidityKind.DETERMINISTIC,
        scope=VerificationScope.FULL_POINT,
        objective_interval=(math.inf, math.inf),
        risk_level=0.0,
        sample_count=1,
        certificate_id="ungrounded",
        instance_hash="hash_inst_A",
    )
    assert not ungrounded.authorizes_hard_exclusion(
        VerificationScope.FULL_POINT, target_instance_hash="hash_inst_A"
    )
    # Interleaved bin_indices=[1, 3] respected by BINARY_CONFIGURATION -> FULL_POINT check
    ver_bin = VerificationResult(
        decision=VerificationDecision.PROVEN_INFEASIBLE,
        validity_kind=ValidityKind.DETERMINISTIC,
        scope=VerificationScope.BINARY_CONFIGURATION,
        objective_interval=(math.inf, math.inf),
        risk_level=0.0,
        sample_count=1,
        certificate_id="bin_interleaved",
        instance_hash="hash_inst_A",
        subject_payload=np.array([1.0, 0.0]),
    )
    assert ver_bin.authorizes_hard_exclusion(
        VerificationScope.FULL_POINT,
        target_instance_hash="hash_inst_A",
        target_subject=np.array([9.9, 1.0, 8.8, 0.0]),
        bin_indices=np.array([1, 3]),
    )
    assert not ver_bin.authorizes_hard_exclusion(
        VerificationScope.FULL_POINT,
        target_instance_hash="hash_inst_A",
        target_subject=np.array([1.0, 0.0, 8.8, 1.0]),
        bin_indices=np.array([1, 3]),
    )


def test_gpt6pro_defect_b_exact_polytope_normal_counterexample() -> None:
    """Exact GPT-6 Pro B counterexample: perturbed A_ub normal on [0, 1e4]^2 fails superset check."""
    ctx = StructuredContext(
        instance_id="poly_b_ctx",
        global_features=np.array([1.0]),
        item_features=np.ones((2, 1)),
        variable_types=np.array(["cont", "cont"]),
        bounds=(np.array([0.0, 0.0]), np.array([1e4, 1e4])),
    )
    r0 = ContinuousPolytopeCutDomain(
        ctx,
        A_ub=np.array([[1.0, 1.0]], dtype=float),
        b_ub=np.array([1e4], dtype=float),
    )
    r1_perturbed = ContinuousPolytopeCutDomain(
        ctx,
        A_ub=np.array([[1.0 + 5e-10, 1.0 - 5e-10]], dtype=float),
        b_ub=np.array([1e4], dtype=float),
    )
    corner = np.array([1e4, 0.0], dtype=float)
    assert r0.contains(corner, tol=1e-9)
    assert not r1_perturbed.contains(corner, tol=1e-9)
    assert not is_superset_domain(r1_perturbed, r0)

    tracker = MonotoneRegionTracker(initial_domain=r0, initial_q_hat=1.0)
    with pytest.raises(ValueError, match="Monotone invariant violated"):
        tracker.expand_to_domain(r1_perturbed, new_q_hat=1.0)

    r2_valid = ContinuousPolytopeCutDomain(
        ctx,
        A_ub=np.array([[1.0, 1.0]], dtype=float),
        b_ub=np.array([1e4 + 1.0], dtype=float),
    )
    assert is_superset_domain(r2_valid, r0)
    tracker.expand_to_domain(r2_valid, new_q_hat=1.0)


def test_gpt6pro_defect_e_mocked_clock_no_double_counting(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mocked-clock test: 2.0s generation + 3.0s verification => exact 2.0/3.0/1/5.0 ledger."""
    import src.rendezvous.bidirectional_loop as bl_mod
    import src.rendezvous.budget_guard as bg_mod
    import src.stalactite.explicit_cuts as ec_mod

    clock = [0.0]

    def _fake_clock() -> float:
        return clock[0]

    monkeypatch.setattr(bl_mod.time, "perf_counter", _fake_clock)
    monkeypatch.setattr(bg_mod.time, "perf_counter", _fake_clock)
    monkeypatch.setattr(ec_mod.time, "perf_counter", _fake_clock)

    ctx = StructuredContext(
        instance_id="clock_ctx",
        global_features=np.array([1.0]),
        item_features=np.ones((2, 1)),
        variable_types=np.array(["cont", "cont"]),
        bounds=(np.array([-1.0, -1.0]), np.array([1.0, 1.0])),
    )
    full_dom = FullDomainCut(ctx)

    def _prop(_dom, _rng):
        clock[0] += 2.0
        return np.array([0.25, -0.25]), SamplingSemantics.BASE_GENERATOR, 2.0

    def _eval(_c, x, _br, _d):
        clock[0] += 3.0
        val = float(np.sum(x ** 2))
        ver = VerificationResult(
            decision=VerificationDecision.VERIFIED_FEASIBLE,
            validity_kind=ValidityKind.DETERMINISTIC,
            scope=VerificationScope.FULL_POINT,
            objective_interval=(val, val),
            risk_level=0.0,
            sample_count=1,
            certificate_id="clock_ok",
            cost_ledger=CostBreakdown(oracle_calls=1, wall_sec=3.0, verification_sec=3.0),
            subject_payload=x.copy(),
        )
        return val, ver

    loop = BidirectionalLoop(
        context=ctx,
        initial_cut_domain=full_dom,
        risk_accounts=RiskAccounts(delta_cut=0.05, delta_verify=0.05, baseline_budget_share=0.0),
        total_budget=1,
        evaluate_and_verify_fn=_eval,
        local_proposal_fn=_prop,
        exploration_floor=0.0,
        exploration_scale=1e-12,
    )
    res = loop.run(seed=7)
    costs = res.ledger.costs
    assert costs.generation_sec == pytest.approx(2.0, abs=1e-12)
    assert costs.verification_sec == pytest.approx(3.0, abs=1e-12)
    assert costs.oracle_calls == 1
    assert costs.wall_sec == pytest.approx(5.0, abs=1e-12)


def test_gpt6pro_defect_g_strict_zero_slack_and_effective_epsilon() -> None:
    """Strict zero slack rejects tol > 0 by default; non-strict logs effective_epsilon_opt."""
    ctx = _sample_mixed_context(d_bin=1, d_cont=1)
    x = np.array([1.0, 0.0])
    sfn = lambda _c, _x: 0.25

    with pytest.raises(ValueError, match="tol"):
        audit_witness_set_score(
            sfn, ctx, x, primal_val=10.0, dual_bound=10.0, epsilon_opt=0.0, feasibility_verified=True, tol=1e-6
        )
    for bad_tol in (math.nan, math.inf, -1e-6):
        with pytest.raises(ValueError):
            audit_witness_set_score(
                sfn, ctx, x, primal_val=10.0, dual_bound=10.0, epsilon_opt=0.0, feasibility_verified=True, tol=bad_tol, strict_zero_slack=False
            )
    with pytest.raises(ValueError):
        audit_witness_set_score(
            sfn, ctx, x, primal_val=10.0, dual_bound=10.0, epsilon_opt=math.inf, feasibility_verified=True
        )
    score, meta = audit_witness_set_score(
        sfn,
        ctx,
        x,
        primal_val=10.05005,
        dual_bound=10.0,
        epsilon_opt=0.05,
        feasibility_verified=True,
        tol=1e-4,
        strict_zero_slack=False,
    )
    assert score == pytest.approx(0.25)
    assert meta["effective_epsilon_opt"] == pytest.approx(0.0501)


def test_gpt6pro_sec13_fixed_n_region_mass_continuous_fallback_and_projection_receipts() -> None:
    """Verify fixed-N estimate_region_mass, MixedBox continuous fallback restoring binaries, and projection failure receipts."""
    # 1. Fixed-N independent region mass estimator
    ctx1d = StructuredContext(
        instance_id="mass_1d",
        global_features=np.array([1.0]),
        item_features=np.ones((1, 1)),
        variable_types=np.array(["cont"]),
        bounds=(np.array([0.0]), np.array([1.0])),
    )
    box_half = MixedBoxCutDomain(
        ctx1d, q_hat=0.25, mu_cont=np.array([0.5]), sigma_cont=np.array([1.0])
    )
    est = estimate_region_mass(
        lambda k, r: r.uniform(0.0, 1.0, size=(k, 1)), box_half, n_samples=2000, rng=make_rng(123)
    )
    assert est["n_samples"] == 2000
    assert est["rho_hat"] == pytest.approx(est["accepted_n"] / 2000.0)
    assert abs(est["rho_hat"] - 0.5) < 0.05

    # 2. MixedBox continuous collapse with fallback_full_domain MUST restore binary_allowed_sets!
    ctx_mix = _sample_mixed_context(d_bin=2, d_cont=1)
    dom_cb = MixedBoxCutDomain(
        ctx_mix,
        q_hat=0.6,
        q_prob_bin=np.array([0.95, 0.05]),  # Would fix [1], [0] if no full-domain fallback
        mu_cont=np.array([50.0]),  # Completely outside [-2, 2]
        sigma_cont=np.array([0.1]),
        empty_binary_fallback="fallback_full_domain",
    )
    assert dom_cb.fell_back_to_full_domain is True
    assert dom_cb.empty_continuous_coords == [2]
    assert dom_cb.binary_allowed_sets[0] == [0, 1]
    assert dom_cb.binary_allowed_sets[1] == [0, 1]
    np.testing.assert_allclose(dom_cb.lb_cut, ctx_mix.bounds[0])
    np.testing.assert_allclose(dom_cb.ub_cut, ctx_mix.bounds[1])

    # 3. Projection failure receipts preserved on empty/infeasible polytope
    ctx_infeas_poly = StructuredContext(
        instance_id="infeas_poly",
        global_features=np.array([1.0]),
        item_features=np.ones((2, 1)),
        variable_types=np.array(["cont", "cont"]),
        bounds=(np.array([0.0, 0.0]), np.array([2.0, 2.0])),
    )
    # Contradictory halfspaces: x0 + x1 <= 0.5 AND -(x0 + x1) <= -2.5 (i.e. x0 + x1 >= 2.5)
    infeas_poly = ContinuousPolytopeCutDomain(
        ctx_infeas_poly,
        A_ub=np.array([[1.0, 1.0], [-1.0, -1.0]], dtype=float),
        b_ub=np.array([0.5, -2.5], dtype=float),
        max_proj_iter=5,
    )
    sr_fail = apply_cut_sampling_strategy(
        lambda k, r: r.uniform(0.0, 2.0, size=(k, 2)),
        infeas_poly,
        n=4,
        rng=make_rng(9),
        strategy="projection",
    )
    assert sr_fail.metadata["all_in_domain"] is False
    assert sr_fail.metadata["n_failed_projections"] == 4
    assert len(sr_fail.metadata["projection_receipts"]) == 4

    # 4. L1 apply_sampling_mode preserves projection failure receipts in project, repair, and exhausted rejection modes!
    from src.stalagmite.l1_parametric_law import apply_sampling_mode

    for mode_name in ("project", "repair", "rejection"):
        sr_l1_fail = apply_sampling_mode(
            raw_draw_fn=lambda k, r: r.uniform(0.0, 2.0, size=(k, 2)),
            context=ctx_infeas_poly,
            n=3,
            rng=make_rng(17),
            cut_domain=infeas_poly,
            mode=mode_name,
            repair_fn=None,
            max_rejection_factor=2,
        )
        assert sr_l1_fail.metadata["all_in_domain"] is False
        assert sr_l1_fail.metadata["n_failed_projections"] == 3
        assert len(sr_l1_fail.metadata["projection_receipts"]) == 3


def test_gpt6pro_round2_hard_cut_exact_point_cross_context_superset_and_loop_receipts() -> None:
    """Exact GPT-6 Pro Round-2 §2.3 & §2.4 regressions:
    1. FULL_POINT hard-cut query matches exact point only ([-5e-10] cannot exclude feasible [0.0]).
    2. is_superset_domain binds variable_types, instance_hash, and semantic_coordinate_map.
    3. BidirectionalLoop propagates Stalagmite projection failure receipts into run metadata,
       and L1/L2A/L2N effective_cost_per_returned_sample syncs with outer wall_sec.
    """
    # 1. Exact GPT-6 Pro §2.3 counterexample: F = {x >= 0}, bad_pt = [-5e-10] -> [0.0] NOT excluded!
    ctx_1d = StructuredContext(
        instance_id="exact_pt_ctx",
        global_features=np.array([1.0]),
        item_features=np.ones((1, 1)),
        variable_types=np.array(["cont"]),
        bounds=(np.array([-1.0]), np.array([1.0])),
    )
    tracker = MonotoneRegionTracker(initial_domain=FullDomainCut(ctx_1d), initial_q_hat=math.inf)
    bad_pt = np.array([-5e-10], dtype=float)
    ver_bad = VerificationResult(
        decision=VerificationDecision.PROVEN_INFEASIBLE,
        validity_kind=ValidityKind.DETERMINISTIC,
        scope=VerificationScope.FULL_POINT,
        objective_interval=(math.inf, math.inf),
        risk_level=0.0,
        sample_count=1,
        certificate_id="infeas_neg_5e10",
        instance_hash=ctx_1d.instance_hash,
        subject_payload=bad_pt.copy(),
    )
    assert tracker.try_add_hard_exclusion(
        ver_bad, VerificationScope.FULL_POINT, excluded_point_or_pattern=bad_pt
    )
    assert tracker.is_excluded_by_hard_cuts(bad_pt) is True
    assert tracker.is_excluded_by_hard_cuts(np.array([0.0], dtype=float)) is False

    # 2. Exact GPT-6 Pro §2.3 counterexample: continuous [0,1] vs binary {0,1} or different task
    ctx_cont = StructuredContext(
        instance_id="same_id",
        global_features=np.array([1.0]),
        item_features=np.ones((1, 1)),
        variable_types=np.array(["cont"]),
        bounds=(np.array([0.0]), np.array([1.0])),
    )
    ctx_bin = StructuredContext(
        instance_id="same_id",
        global_features=np.array([1.0]),
        item_features=np.ones((1, 1)),
        variable_types=np.array(["bin"]),
        bounds=(np.array([0.0]), np.array([1.0])),
    )
    ctx_other_task = StructuredContext(
        instance_id="other_id",
        global_features=np.array([1.0]),
        item_features=np.ones((1, 1)),
        variable_types=np.array(["cont"]),
        bounds=(np.array([0.0]), np.array([1.0])),
    )
    assert is_superset_domain(FullDomainCut(ctx_bin), FullDomainCut(ctx_cont)) is False
    assert is_superset_domain(FullDomainCut(ctx_other_task), FullDomainCut(ctx_cont)) is False

    # 3. BidirectionalLoop propagates projection failure receipts from Stalagmite into run metadata
    from src.stalagmite.l1_parametric_law import L1ParametricLaw

    ctx_poly = StructuredContext(
        instance_id="loop_proj_fail",
        global_features=np.array([1.0]),
        item_features=np.array([[1.0], [2.0]], dtype=float),
        variable_types=np.array(["cont", "cont"]),
        bounds=(np.array([0.0, 0.0]), np.array([2.0, 2.0])),
    )
    infeas_poly = ContinuousPolytopeCutDomain(
        ctx_poly,
        A_ub=np.array([[1.0, 1.0], [-1.0, -1.0]], dtype=float),
        b_ub=np.array([0.5, -2.5], dtype=float),
        max_proj_iter=4,
    )
    l1 = L1ParametricLaw(max_rank=2)
    l1.fit([ctx_poly, ctx_poly], [np.array([0.5, 0.5]), np.array([1.0, 1.0])], rng=make_rng(3))
    sr_check = l1.sample(ctx_poly, n=4, rng=make_rng(4), cut_domain=infeas_poly, mode="project")
    assert sr_check.metadata["effective_cost_per_returned_sample"] == pytest.approx(
        sr_check.wall_sec / 4.0, rel=1e-12
    )

    loop = BidirectionalLoop(
        context=ctx_poly,
        initial_cut_domain=infeas_poly,
        risk_accounts=RiskAccounts(delta_cut=0.05, delta_verify=0.05, baseline_budget_share=0.0),
        total_budget=3,
        evaluate_and_verify_fn=lambda c, x, br, d: (
            0.0,
            VerificationResult(
                decision=VerificationDecision.VERIFIED_FEASIBLE,
                validity_kind=ValidityKind.DETERMINISTIC,
                scope=VerificationScope.FULL_POINT,
                objective_interval=(0.0, 0.0),
                risk_level=0.0,
                sample_count=1,
                certificate_id="ok",
                instance_hash=c.instance_hash,
                subject_payload=x.copy(),
            ),
        ),
        stalagmite=l1,
        stalagmite_mode="project",
        exploration_floor=0.0,
        exploration_scale=1e-12,
    )
    res = loop.run(seed=19)
    assert res.metadata["n_failed_projections_total"] == 3
    assert res.metadata["all_in_domain_every_step"] is False
    assert len(res.metadata["projection_receipts"]) == 3



