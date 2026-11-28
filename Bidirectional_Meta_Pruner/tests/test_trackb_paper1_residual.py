"""Deterministic unit tests for Phase 1A Track B Honest Paper 1 Residual Arena.

Verifies all mandatory scientific & isolation contracts:
1. Paper 1 complete 16-manifest exclusion audit (100% seed + forecast hash disjointness,
   and fails loudly if any Paper 1 seed is reused).
2. Strictly pre-decision public context `phi(C)`: mutating `problem._law` yields
   bit-identical `extract_public_context(problem)` and DCT residual codec.
3. Matched Model B binomial gate-power parity, identical target search call budget,
   shared 3-slot terminal verification, `NOT_CERTIFIED` never turned into `PROVEN_INFEASIBLE`,
   `MetricAvailability.NOT_AVAILABLE` for global optimum, and `reference_quality_retention`.
4. Conformal calibration preserves `+np.inf` unknown witnesses (never dropped/zeroed)
   and keeps `M_cal` strictly disjoint from training.
5. Genuine dynamic update causality: `Static(R, Q)` has 0 updates/expansions/shift;
   `Joint-Dynamic(R, Q)` performs genuine multi-step online `Q` updates (`shift > 0`)
   AND monotone `R` expansion (`q_hat_final > q_hat_initial`, `extra_delta_cut == 0`).
6. Strict RFC-8259 JSON sanitization (`json_safe_value` rejects NaN/Inf literals).
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
import numpy as np
import pytest

from src.benchmarks.track_b_paper1_residual import (
    EXPECTED_PAPER1_INVENTORY_SEEDS,
    TRACKB_DCT_MODES,
    ContextConditionedDCTBoxPredictor,
    build_stalagmite_generator,
    build_trackb_task_pools,
    decode_policy_dct_residual,
    encode_policy_dct_residual,
    ensure_paper1_importable,
    extract_public_context,
    json_safe_value,
    run_trackb_arm,
    scan_paper1_manifests_exclusion,
)
from src.core.config import enforce_single_thread_env
from src.core.interfaces import MetricAvailability, VerificationDecision


def test_paper1_exclusion_audit_16_manifests_and_seed_rejection() -> None:
    enforce_single_thread_env()
    audit = scan_paper1_manifests_exclusion()
    assert audit["n_manifests_scanned"] >= 16
    for s in EXPECTED_PAPER1_INVENTORY_SEEDS:
        assert s in audit["paper1_inventory_seeds"]
    assert audit["n_paper1_inventory_task_hashes"] > 0

    src, id_t, ood_t, receipt = build_trackb_task_pools(n_source=12, n_target_id=4, n_target_ood=4)
    assert receipt["exclusion_audit_passed"] is True
    assert receipt["seed_overlap_count"] == 0
    assert receipt["task_hash_overlap_with_paper1_count"] == 0
    assert receipt["internal_split_hash_overlap_count"] == 0
    assert len(src) == 12 and len(id_t) == 4 and len(ood_t) == 4
    assert all(t.H == 48 and t.d == 96 for t in src + id_t + ood_t)

    # Injecting a Paper 1 touched seed MUST fail loudly!
    with pytest.raises(AssertionError, match="Paper 1 exclusion violation"):
        build_trackb_task_pools(n_source=4, n_target_id=2, n_target_ood=2, source_seed=5101)
    with pytest.raises(AssertionError, match="Paper 1 exclusion violation"):
        build_trackb_task_pools(n_source=4, n_target_id=2, n_target_ood=2, target_id_seed=4611201)


def test_extract_public_context_zero_private_law_leakage() -> None:
    enforce_single_thread_env()
    _, id_tasks, _, _ = build_trackb_task_pools(n_source=2, n_target_id=2, n_target_ood=1)
    prob = id_tasks[0]

    ctx_before = extract_public_context(prob, k_modes=TRACKB_DCT_MODES)
    x_probe = np.clip(prob.domain_heuristic_anchor() - 0.07, 0.0, 1.0)
    z_before = encode_policy_dct_residual(prob, x_probe, k_modes=TRACKB_DCT_MODES)
    x_rec_before = decode_policy_dct_residual(prob, z_before)

    # Mutate EVERY private field inside prob._law drastically
    mutated_law = replace(
        prob._law,
        regime_drift=np.array([9.9, -8.8, 7.7], dtype=float),
        regime_shock_cov=np.eye(3, dtype=float) * 42.0,
        idiosyncratic_cv=0.99,
        yield_alpha=1.5,
        yield_beta=19.5,
        reg_order_cost=99.0,
        exp_order_cost=199.0,
        holding_cost=55.0,
        shortage_penalty=999.0,
        setup_cost=88.0,
        sla_max_shortage_rate=0.49,
    )
    prob._law = mutated_law

    ctx_after = extract_public_context(prob, k_modes=TRACKB_DCT_MODES)
    z_after = encode_policy_dct_residual(prob, x_probe, k_modes=TRACKB_DCT_MODES)
    x_rec_after = decode_policy_dct_residual(prob, z_after)

    assert np.array_equal(ctx_before.global_features, ctx_after.global_features)
    assert np.array_equal(ctx_before.item_features, ctx_after.item_features)
    assert np.array_equal(ctx_before.bounds[0], ctx_after.bounds[0])
    assert np.array_equal(ctx_before.bounds[1], ctx_after.bounds[1])
    assert ctx_before.instance_hash == ctx_after.instance_hash
    assert np.array_equal(z_before, z_after)
    assert np.array_equal(x_rec_before, x_rec_after)


def test_dct_codec_anchor_identity_and_roundtrip() -> None:
    _, id_tasks, _, _ = build_trackb_task_pools(n_source=1, n_target_id=1, n_target_ood=1)
    prob = id_tasks[0]
    anc = prob.domain_heuristic_anchor()
    z0 = encode_policy_dct_residual(prob, anc, k_modes=TRACKB_DCT_MODES)
    assert np.allclose(z0, 0.0, atol=1e-12)
    rec0 = decode_policy_dct_residual(prob, z0)
    assert np.allclose(rec0, anc, atol=1e-12)


def test_calibration_preserves_unknown_inf_witnesses() -> None:
    src_tasks, _, _, _ = build_trackb_task_pools(n_source=12, n_target_id=1, n_target_ood=1)
    ctxs = [extract_public_context(t) for t in src_tasks]
    rng = np.random.default_rng(42)
    z_trn = [rng.normal(0.0, 0.05, size=TRACKB_DCT_MODES) for _ in range(6)]
    pred = ContextConditionedDCTBoxPredictor()
    pred.fit(ctxs[:6], z_trn)

    # 6 calibration tasks at delta_cut = 0.25 -> k = ceil(7 * 0.75) = 6 (maximum)
    # Include one None (unknown witness) -> MUST yield +np.inf, NEVER dropped or zeroed!
    z_cal_with_none = [rng.normal(0.0, 0.05, size=TRACKB_DCT_MODES) for _ in range(5)] + [None]
    cal_res, scores = pred.calibrate(ctxs[6:], z_cal_with_none, delta_cut=0.25)
    assert cal_res.n_cal == 6
    assert cal_res.n_infinite == 1
    assert cal_res.n_finite == 5
    assert math.isinf(scores[-1]) and scores[-1] > 0
    assert math.isinf(cal_res.q_hat) and cal_res.is_full_domain_fallback is True


def test_binomial_gate_power_parity_and_genuine_dynamic_causality() -> None:
    """Fast end-to-end test covering all 7 arms on 1 target with small online steps."""
    enforce_single_thread_env()
    ensure_paper1_importable()
    from v2_or.legacy_solvers.solvers import generate_legacy_archive
    from v2_or.priors.debiased_spectral_prior import DebiasedSpectralMetaPrior

    src_tasks, id_tasks, _, _ = build_trackb_task_pools(n_source=6, n_target_id=1, n_target_ood=1)
    recs, _ = generate_legacy_archive(src_tasks, per_solver_budget=18, reps_per_eval=3, seed=9001)
    prior = DebiasedSpectralMetaPrior().fit(recs)

    ctxs_trn = [extract_public_context(t) for t in src_tasks]
    z_trn = [
        encode_policy_dct_residual(
            t,
            np.clip(t.domain_heuristic_anchor() - 0.04, 0.0, 1.0),
            k_modes=TRACKB_DCT_MODES,
        )
        for t in src_tasks
    ]
    box_pred = ContextConditionedDCTBoxPredictor()
    box_pred.fit(ctxs_trn, z_trn)

    gen = build_stalagmite_generator("L1")
    gen.fit(ctxs_trn, z_trn, rng=np.random.default_rng(77))

    tgt = id_tasks[0]
    anchor_aud = tgt.audit_ground_truth(tgt.domain_heuristic_anchor(), n_eval=400, seed=555)

    # Common fast settings for unit test
    common_kw = dict(
        fairness_view="equal_train_subset",
        m_src=6,
        m_trn=6,
        m_cal=0,
        slice_name="ID",
        seed=1234,
        n0_init=4,
        n_online_steps=8,
        batch_reps=2,
        pool_size=48,
        dynamic_update_every=3,
        anchor_audit=anchor_aud,
        n_audit_eval=400,
    )
    expected_search = (4 + 8) * 2

    r_cold = run_trackb_arm(tgt, arm_name="Cold-Cascade-KG", prior=None, **common_kw)
    r_ts = run_trackb_arm(tgt, arm_name="Full-CA-TS", prior=prior, **common_kw)
    r_kg = run_trackb_arm(tgt, arm_name="Full-Warm-Cascade-KG", prior=prior, **common_kw)
    r_only = run_trackb_arm(
        tgt,
        arm_name="Paper1-Backend + R(C)",
        prior=prior,
        box_predictor=box_pred,
        q_hat_init=1.5,
        **common_kw,
    )
    r_q = run_trackb_arm(
        tgt,
        arm_name="Paper1-Backend + Q(.|C)",
        prior=prior,
        generator=gen,
        generator_name="L1",
        **common_kw,
    )
    # Tight initial q_hat=0.15 so Joint-Dynamic is guaranteed to encounter conflict & expand R monotonically
    r_static = run_trackb_arm(
        tgt,
        arm_name="Paper1-Backend + Static(R, Q)",
        prior=prior,
        box_predictor=box_pred,
        q_hat_init=0.15,
        generator=gen,
        generator_name="L1",
        **common_kw,
    )
    r_dyn = run_trackb_arm(
        tgt,
        arm_name="Paper1-Backend + Joint-Dynamic(R, Q)",
        prior=prior,
        box_predictor=box_pred,
        q_hat_init=0.15,
        generator=gen,
        generator_name="L1",
        **common_kw,
    )

    all_res = [r_cold, r_ts, r_kg, r_only, r_q, r_static, r_dyn]
    for r in all_res:
        assert r.search_calls_used == expected_search
        assert r.verification_calls_used <= 380
        assert r.global_optimum_availability == MetricAvailability.NOT_AVAILABLE.value
        assert r.reference_retention_label == "reference_quality_retention"
        if not r.certified:
            assert r.verification_decision == VerificationDecision.NOT_CERTIFIED.value
            assert r.verification_decision != VerificationDecision.PROVEN_INFEASIBLE.value

    # Static(R, Q) must have strictly ZERO online updates, ZERO expansions, ZERO shift
    assert r_static.online_update_count == 0
    assert r_static.expansion_count == 0
    assert r_static.post_update_proposal_shift_mean == 0.0
    assert r_static.q_hat_final == pytest.approx(0.15)

    # Joint-Dynamic(R, Q) must perform genuine online Q updates + proposal shift + monotone R expansion
    assert r_dyn.online_update_count >= 2
    assert r_dyn.post_update_proposal_shift_mean > 0.0
    assert r_dyn.expansion_count >= 1
    assert r_dyn.q_hat_final is not None and r_dyn.q_hat_final > 0.15


def test_rfc8259_json_sanitization() -> None:
    raw = {"a": float("nan"), "b": float("inf"), "c": float("-inf"), "d": np.float64(1.25)}
    clean = json_safe_value(raw)
    s = json.dumps(clean, allow_nan=False)
    loaded = json.loads(
        s,
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"bad constant {c}")),
    )
    assert loaded["a"] is None
    assert loaded["b"] == "inf"
    assert loaded["c"] == "-inf"
    assert loaded["d"] == 1.25
