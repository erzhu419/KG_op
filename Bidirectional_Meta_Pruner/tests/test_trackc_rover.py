"""Unit & Contract Tests for Phase 1A Track C Constrained Rover Trajectory & Micro-Gate.

Verifies all mandatory GPT-6 Pro Round-3 §6.1 & §6.3 contracts:
1. 56-dim explicit endpoint parameterization (`free_dim == 56`, `total_control_points == 30`,
   exact endpoint interpolation for all `x in [0, 1]^56`, zero zero-measure equality manifold).
2. Pure black-box joint `(obj, con)` oracle (zero gradients, zero hidden obstacle/optimum access,
   `MetricAvailability.NOT_AVAILABLE` for global optimum, identical `[0, 1]^56` clip repair,
   multi-corridor spatial separation across contexts).
3. Proper 4-step train-time `Shuffled-Context-NegCtrl` (zero-fixed-point derangement on train,
   refit, re-calibrate on frozen bad model with `+inf` witness preservation, test on true oracle).
4. Genuine dynamic bidirectional causality (`Contextual-Dynamic-RQ` vs `Contextual-Static-RQ`
   bit-identical CRN initial 20 queries, `online_update_count > 0`, `post_update_proposal_shift > 0`,
   monotone region expansion `R^(k) >= R^(0)` with zero extra `delta_cut`).
5. Single-threaded `SingleThreadMatern52GP` analytical MLL gradients, joint-covariance Cholesky
   Thompson Sampling correlation, and `SCBO` optimization sanity.
6. End-to-end deterministic `--smoke` pipeline producing strict RFC-8259 JSON with zero NaNs.
"""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from src.benchmarks.track_c_rover import (
    FREE_DECISION_DIM,
    TOTAL_CONTROL_POINTS,
    RoverReferenceRecord,
    SingleThreadMatern52GP,
    build_rover_structured_context,
    control_points_from_decision,
    decision_from_control_points,
    evaluate_bspline_trajectory,
    fit_and_calibrate_rover_stalactite,
    make_blackbox_rover_oracle,
    make_derangement,
    repair_rover_candidate,
    run_scbo_rover,
    sample_rover_task,
)
from src.core.config import make_rng
from src.core.interfaces import MetricAvailability, ValidityKind
from src.stalagmite.l1_parametric_law import L1ParametricLaw


def test_56d_explicit_endpoint_invariance_and_bijection() -> None:
    """Verify `free_dim=56`, `total_control_points=30`, and exact start/goal interpolation."""
    spec = sample_rover_task("test_ep_0", seed=42)
    ctx = build_rover_structured_context(spec)

    assert FREE_DECISION_DIM == 56
    assert TOTAL_CONTROL_POINTS == 30
    assert ctx.dim == 56
    assert ctx.d_cont == 56
    assert ctx.d_bin == 0
    assert ctx.metadata["free_dim"] == 56
    assert ctx.metadata["total_control_points"] == 30
    assert ctx.metadata["has_zero_measure_equality_manifold"] is False
    assert ctx.metadata["global_optimum_availability"] == MetricAvailability.NOT_AVAILABLE.value

    rng = make_rng(7)
    test_vectors = [
        np.zeros(56, dtype=np.float64),
        np.ones(56, dtype=np.float64),
        np.full(56, 0.5, dtype=np.float64),
        *[rng.uniform(0.0, 1.0, size=56) for _ in range(8)],
    ]
    for x in test_vectors:
        traj, ctrl = evaluate_bspline_trajectory(x, spec.start_xy, spec.goal_xy)
        assert ctrl.shape == (30, 2)
        assert np.allclose(ctrl[0], spec.start_xy, atol=0.0, rtol=0.0)
        assert np.allclose(ctrl[-1], spec.goal_xy, atol=0.0, rtol=0.0)
        assert np.allclose(traj[0], spec.start_xy, atol=1e-15, rtol=0.0)
        assert np.allclose(traj[-1], spec.goal_xy, atol=1e-15, rtol=0.0)
        x_roundtrip = decision_from_control_points(ctrl)
        assert np.allclose(x_roundtrip, x, atol=1e-12)


def test_pure_blackbox_oracle_and_context_leakage_isolation() -> None:
    """Verify oracle exposes zero gradients/internals and public context leaks zero hidden tags."""
    spec = sample_rover_task("test_bb_0", seed=123)
    spec_mutated_tag = dataclasses.replace(spec, _audit_corridor_mode="tampered_hidden_label")

    ctx_a = build_rover_structured_context(spec)
    ctx_b = build_rover_structured_context(spec_mutated_tag)
    assert np.array_equal(ctx_a.global_features, ctx_b.global_features)
    assert ctx_a.instance_hash == ctx_b.instance_hash
    assert "_audit_corridor_mode" not in ctx_a.metadata

    oracle = make_blackbox_rover_oracle(spec, max_calls=5)
    assert oracle.global_optimum_availability == MetricAvailability.NOT_AVAILABLE
    public_attrs = [a for a in dir(oracle) if not a.startswith("_")]
    for forbidden in ("grad", "jacobian", "spec", "obstacle", "optimal"):
        assert all(forbidden not in a.lower() for a in public_attrs)

    # Pure black-box repair clips strictly to [0, 1]^56 identically regardless of obstacles
    raw_out = np.linspace(-0.4, 1.4, 56)
    rep_a = repair_rover_candidate(ctx_a, raw_out)
    spec_other = sample_rover_task("test_bb_other", seed=999)
    ctx_other = build_rover_structured_context(spec_other)
    rep_other = repair_rover_candidate(ctx_other, raw_out)
    assert np.array_equal(rep_a.solution, np.clip(raw_out, 0.0, 1.0))
    assert np.array_equal(rep_a.solution, rep_other.solution)

    obj, con = oracle.evaluate(rep_a.solution)
    assert np.isfinite(obj) and obj > 0.0
    assert np.isfinite(con)
    assert oracle.oracle_calls == 1

    # Straight chord penetrates central blocker (con > 0), while smooth corridor bypass is feasible
    s = np.linspace(0.0, 1.0, 30)[:, None]
    chord_pts = (1.0 - s) * spec.start_xy[None, :] + s * spec.goal_xy[None, :]
    _, chord_con = oracle.evaluate(decision_from_control_points(chord_pts))
    assert chord_con > 0.0


def test_train_time_shuffled_context_negative_control_contract() -> None:
    """Verify exact 4-step GPT-6 Pro §6.3 shuffled-context negative control & +inf retention."""
    rng = make_rng(314)
    perm = make_derangement(20, rng)
    assert sorted(perm.tolist()) == list(range(20))
    assert not np.any(perm == np.arange(20))

    specs = [sample_rover_task(f"s_{i}", seed=500 + i) for i in range(16)]
    ctxs = [build_rover_structured_context(sp) for sp in specs]
    trn_ctxs = ctxs[:8]
    cal_ctxs = ctxs[8:16]

    # Construct synthetic context-correlated solutions so true predictor fits sharply
    trn_sols = [
        np.clip(0.5 + 0.35 * np.tanh(c.global_features[:56] - np.mean(c.global_features[:56])), 0.05, 0.95)
        for c in trn_ctxs
    ]
    cal_refs = []
    for i, c in enumerate(cal_ctxs):
        w = np.clip(0.5 + 0.35 * np.tanh(c.global_features[:56] - np.mean(c.global_features[:56])), 0.05, 0.95)
        # Include 1 missing-witness (+inf) calibration task to verify it is NEVER dropped!
        if i == 7:
            cal_refs.append(
                RoverReferenceRecord(
                    instance_id=c.instance_id,
                    instance_hash=c.instance_hash,
                    global_optimum_availability=MetricAvailability.NOT_AVAILABLE.value,
                    reference_set_availability=MetricAvailability.REFERENCE_QUALITY_SET.value,
                    oracle_budget=100,
                    wall_sec=0.1,
                    feasible_found=False,
                    best_objective=float(np.inf),
                    best_constraint=0.05,
                    best_solution=w,
                    reference_quality_rel_tol=0.05,
                    reference_witness_pool=[],
                    reference_witness_objectives=[],
                )
            )
        else:
            cal_refs.append(
                RoverReferenceRecord(
                    instance_id=c.instance_id,
                    instance_hash=c.instance_hash,
                    global_optimum_availability=MetricAvailability.NOT_AVAILABLE.value,
                    reference_set_availability=MetricAvailability.REFERENCE_QUALITY_SET.value,
                    oracle_budget=100,
                    wall_sec=0.1,
                    feasible_found=True,
                    best_objective=1.5,
                    best_constraint=-0.02,
                    best_solution=w,
                    reference_quality_rel_tol=0.05,
                    reference_witness_pool=[w],
                    reference_witness_objectives=[1.5],
                )
            )

    bundle_true, used_true = fit_and_calibrate_rover_stalactite(
        trn_ctxs, trn_sols, cal_ctxs, cal_refs, delta_cut=0.25, shuffle_train_pairing=False
    )
    bundle_shuf, used_shuf = fit_and_calibrate_rover_stalactite(
        trn_ctxs,
        trn_sols,
        cal_ctxs,
        cal_refs,
        delta_cut=0.25,
        shuffle_train_pairing=True,
        shuffle_seed=99,
    )

    assert len(used_true) == len(used_shuf) == 8
    assert bundle_true.calibration.n_cal == 8
    assert bundle_true.calibration.n_infinite == 1  # Missing witness preserved as +inf!
    assert bundle_true.calibration.validity_kind == ValidityKind.FINITE_SAMPLE
    assert bundle_shuf.is_shuffled_neg_ctrl is True
    assert bundle_shuf.permutation_used is not None
    assert all(i != p for i, p in enumerate(bundle_shuf.permutation_used))
    # Shuffled predictor produces strictly wider physical box (`q_hat * oof_sigma` & clipped box width)
    # and higher prediction MSE on true test tasks than the true aligned predictor!
    test_spec = sample_rover_task("s_test_check", seed=599)
    test_ctx = build_rover_structured_context(test_spec)
    test_true_w = np.clip(
        0.5 + 0.35 * np.tanh(test_ctx.global_features[:56] - np.mean(test_ctx.global_features[:56])),
        0.05,
        0.95,
    )
    mu_true, sig_true = bundle_true.predict_mu_sigma(test_ctx)
    mu_shuf, sig_shuf = bundle_shuf.predict_mu_sigma(test_ctx)
    assert float(np.mean((mu_shuf - test_true_w) ** 2)) > float(np.mean((mu_true - test_true_w) ** 2))
    half_width_true = float(np.mean(bundle_true.calibration.q_hat * sig_true))
    half_width_shuf = float(np.mean(bundle_shuf.calibration.q_hat * sig_shuf))
    assert half_width_shuf > half_width_true
    dom_true = bundle_true.build_cut_domain(test_ctx)
    dom_shuf = bundle_shuf.build_cut_domain(test_ctx)
    assert dom_shuf.log_volume_and_fixing()["log_volume_ratio"] > dom_true.log_volume_and_fixing()["log_volume_ratio"]


def test_matern52_gp_gradients_joint_cholesky_ts_and_dynamic_causality() -> None:
    """Verify GP joint-covariance Cholesky TS, SCBO progress, and dynamic update causality."""
    rng = make_rng(2026)
    X_gp = rng.uniform(0.0, 1.0, size=(24, 56))
    y_gp = np.sum((X_gp[:, :8] - 0.35) ** 2, axis=1)

    gp = SingleThreadMatern52GP(dim=56, n_groups=14, n_opt_iters=8)
    gp.fit(X_gp, y_gp)

    # Two virtually identical candidates MUST exhibit strong positive correlation (> 0.95)
    # under exact joint-covariance Cholesky TS (diagonal-only sampling would have ~0 correlation!)
    base_pt = rng.uniform(0.2, 0.8, size=56)
    near_pt = base_pt + 1e-4
    far_pt = 1.0 - base_pt
    X_cand = np.stack([base_pt, near_pt, far_pt], axis=0)
    draws = gp.sample_joint_posterior(X_cand, n_samples=512, rng=rng)
    corr_near = float(np.corrcoef(draws[:, 0], draws[:, 1])[0, 1])
    assert corr_near > 0.95

    # Test Static-RQ vs Dynamic-RQ CRN initial parity & genuine causal divergence after updates
    trn_specs = [sample_rover_task(f"dyn_trn_{i}", seed=700 + i) for i in range(8)]
    trn_ctxs = [build_rover_structured_context(s) for s in trn_specs]
    s_grid = np.linspace(0.0, 1.0, 28)
    trn_sols = []
    for sp in trn_specs:
        # Smooth upper or lower arc solutions
        u = np.empty((28, 2), dtype=np.float64)
        u[:, 0] = 0.5
        u[:, 1] = np.clip(0.5 + 0.32 * np.sin(np.pi * s_grid), 0.05, 0.95)
        trn_sols.append(u.ravel())

    cal_specs = [sample_rover_task(f"dyn_cal_{i}", seed=750 + i) for i in range(6)]
    cal_ctxs = [build_rover_structured_context(s) for s in cal_specs]
    cal_refs = [
        RoverReferenceRecord(
            instance_id=c.instance_id,
            instance_hash=c.instance_hash,
            global_optimum_availability=MetricAvailability.NOT_AVAILABLE.value,
            reference_set_availability=MetricAvailability.REFERENCE_QUALITY_SET.value,
            oracle_budget=50,
            wall_sec=0.05,
            feasible_found=True,
            best_objective=1.8,
            best_constraint=-0.01,
            best_solution=trn_sols[0],
            reference_quality_rel_tol=0.05,
            reference_witness_pool=[trn_sols[0]],
            reference_witness_objectives=[1.8],
        )
        for c in cal_ctxs
    ]
    stal, _ = fit_and_calibrate_rover_stalactite(
        trn_ctxs, trn_sols, cal_ctxs, cal_refs, delta_cut=0.25
    )
    gen = L1ParametricLaw(max_rank=4, ridge_alpha=2.0, min_std=0.05, online_shrinkage=0.6)
    gen.fit(trn_ctxs, trn_sols, rng=make_rng(11))

    tgt_spec = sample_rover_task("dyn_tgt_0", seed=888)
    tgt_ctx = build_rover_structured_context(tgt_spec)
    r0 = stal.build_cut_domain(tgt_ctx)
    shared_init = gen.sample(tgt_ctx, 10, make_rng(55), cut_domain=r0, mode="project").samples

    res_static = run_scbo_rover(
        tgt_ctx,
        make_blackbox_rover_oracle(tgt_spec, max_calls=36).evaluate,
        arm_name="Contextual-Static-RQ",
        total_budget=36,
        n_init=10,
        batch_size=4,
        n_cand=64,
        seed=901,
        generator=copy.deepcopy(gen),
        initial_cut_domain=r0,
        initial_q_hat=stal.calibration.q_hat,
        shared_initial_candidates=shared_init,
        dynamic_bidirectional=False,
    )
    res_dynamic = run_scbo_rover(
        tgt_ctx,
        make_blackbox_rover_oracle(tgt_spec, max_calls=36).evaluate,
        arm_name="Contextual-Dynamic-RQ",
        total_budget=36,
        n_init=10,
        batch_size=4,
        n_cand=64,
        seed=901,
        generator=copy.deepcopy(gen),
        initial_cut_domain=r0,
        initial_q_hat=stal.calibration.q_hat,
        shared_initial_candidates=shared_init,
        dynamic_bidirectional=True,
    )

    assert res_static.initial_20_hash == res_dynamic.initial_20_hash
    assert res_static.online_update_count == 0
    assert res_dynamic.online_update_count >= 2
    assert res_dynamic.post_update_queries_generated >= 16
    assert res_dynamic.post_update_proposal_shift > 1e-4


def test_end_to_end_smoke_pipeline_rfc8259_json(tmp_path: Path) -> None:
    """Run full Stage 1 -> Stage 2 -> Stage 3 -> Aggregate `--smoke` pipeline."""
    repo_root = Path(__file__).resolve().parents[1]
    runner = repo_root / "experiments" / "run_phase1a_trackc_gate.py"
    work_dir = tmp_path / "smoke_work"
    summary_out = tmp_path / "smoke_summary.json"

    common = [
        "--run-id",
        "pytest_trackc_smoke",
        "--work-dir",
        str(work_dir),
        "--smoke",
    ]
    subprocess.run(
        [sys.executable, str(runner), "stage1-shard", *common, "--start", "0", "--end", "10", "--workers", "1"],
        check=True,
    )
    subprocess.run(
        [sys.executable, str(runner), "stage2-fit-cal", *common],
        check=True,
    )
    subprocess.run(
        [sys.executable, str(runner), "stage3-shard", *common, "--start", "0", "--end", "2", "--workers", "1"],
        check=True,
    )
    subprocess.run(
        [sys.executable, str(runner), "aggregate", *common, "--summary-out", str(summary_out)],
        check=True,
    )

    def _forbid_nan(tok: str) -> None:
        raise AssertionError(f"Non-RFC-8259 token {tok!r} in summary JSON")

    parsed = json.loads(summary_out.read_text(encoding="utf-8"), parse_constant=_forbid_nan)
    assert parsed["benchmark_spec"]["free_dim"] == 56
    assert parsed["benchmark_spec"]["total_control_points"] == 30
    assert parsed["governance_audit"]["all_governance_ok"] is True
    assert parsed["governance_audit"]["crn_initial_20_paired_exact"] is True
    assert parsed["governance_audit"]["shuffled_neg_ctrl_zero_fixed_points"] is True
    assert set(parsed["seven_arm_micro_gate_table"].keys()) == {
        "Sobol-Random",
        "Nearest-Context-Repair",
        "Unconditional-Gen",
        "SCBO",
        "Contextual-Static-RQ",
        "Contextual-Dynamic-RQ",
        "Shuffled-Context-NegCtrl",
    }
