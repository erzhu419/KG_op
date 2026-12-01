"""Unit tests for Option C Study 2 (FC-MCNF Conformal Localization & Clarke-Stellato ICML 2026)."""

from __future__ import annotations

import math
import numpy as np
import pytest

from src.benchmarks.optionc_loose_lp_families import (
    build_mcnf_highs,
    generate_mcnf_instance,
    solve_lp_value,
)
from src.stalactite.mcnf_localization import (
    EPS_FP,
    MCNFPrediction,
    calibrate_mcnf_localization,
    chernoff_lr_log2_cardinality_bound,
    compute_mcnf_score_components,
    cuts_contain_binary,
    evaluate_mcnf_variant_score,
    export_mcnf_cuts,
    extract_mcnf_predecision_features,
    train_mcnf_localization_model,
)
from src.baselines.conformal_early_stopping import (
    _exact_cs_rank,
    build_clarke_stellato_covariates,
    record_mcnf_solver_trace,
    run_clarke_stellato_online,
    train_and_calibrate_clarke_stellato,
)


def test_lr_linear_cut_exact_algebraic_identity() -> None:
    """Verify sum_e log((1-p_e)/p_e) y_e <= tau - sum_{e:y_hat=1} w_e  <=>  S_LR(C, y) <= tau."""
    rng = np.random.default_rng(12345)
    E = 24
    for _ in range(40):
        p = rng.uniform(0.01, 0.99, size=E)
        y_hat = (p >= 0.5).astype(np.float64)
        w = np.abs(np.log(p / (1.0 - p)))
        coeffs = np.log((1.0 - p) / p)
        offset = float(np.sum(w[y_hat >= 0.5]))
        # Check MAP vector gives exact 0
        assert abs(float(np.dot(coeffs, y_hat)) + offset) <= 1e-12
        for _ in range(5):
            y = rng.integers(0, 2, size=E).astype(np.float64)
            s_lr = float(np.sum(w * np.abs(y - y_hat)))
            lhs_plus_offset = float(np.dot(coeffs, y)) + offset
            assert abs(s_lr - lhs_plus_offset) <= 1e-10


def test_chernoff_lr_cardinality_bound_exact_bruteforce() -> None:
    """Verify Theorem 2(b) Chernoff bound >= exact brute-force count on {0,1}^10."""
    rng = np.random.default_rng(2026)
    E = 10
    all_y = ((np.arange(1 << E)[:, None] >> np.arange(E)[None, :]) & 1).astype(np.float64)
    for _ in range(30):
        p = rng.uniform(0.02, 0.98, size=E)
        y_hat = (p >= 0.5).astype(np.float64)
        w = np.abs(np.log(p / (1.0 - p)))
        scores = np.sum(w[None, :] * np.abs(all_y - y_hat[None, :]), axis=1)
        for tau in (0.0, 1.5, 4.0, 8.0, 15.0):
            exact_cnt = int(np.sum(scores <= tau + 1e-12))
            log2_ub = chernoff_lr_log2_cardinality_bound(p, tau)
            assert exact_cnt <= (2.0 ** log2_ub) + 1e-7
            assert log2_ub <= float(E) + 1e-9


def test_ood_generators_complete_recourse_and_id_determinism() -> None:
    inst_id_1 = generate_mcnf_instance(seed=42, n_nodes=10, n_arcs=36, n_comm=14)
    inst_id_2 = generate_mcnf_instance(seed=42, n_nodes=10, n_arcs=36, n_comm=14, ood_mode=None)
    assert np.array_equal(inst_id_1.comm_dem, inst_id_2.comm_dem)
    assert np.array_equal(inst_id_1.fixed_cost, inst_id_2.fixed_cost)

    for mode in ("demand_shift", "cost_shift"):
        inst_ood = generate_mcnf_instance(seed=42, n_nodes=10, n_arcs=36, n_comm=14, ood_mode=mode)
        # Complete recourse even with y = 0
        h_zero, _ = build_mcnf_highs(inst_ood, lp_relaxation=True, fixed_y=np.zeros(inst_ood.n_arcs))
        z0, _ = solve_lp_value(h_zero)
        assert math.isfinite(z0) and z0 > 0.0


def test_mcnf_localization_end_to_end_and_witness_containment() -> None:
    """Verify training, +inf calibration safety, cut export, and exact witness containment."""
    insts = [generate_mcnf_instance(seed=500 + i, n_nodes=9, n_arcs=30, n_comm=12) for i in range(12)]
    feats = [extract_mcnf_predecision_features(ins) for ins in insts]
    ys = []
    for ins in insts:
        tr = record_mcnf_solver_trace(ins, time_limit=5.0, mip_rel_gap=1e-2)
        assert tr.y_final is not None
        ys.append(tr.y_final)

    model = train_mcnf_localization_model(feats[:6], ys[:6], seed=7, n_oof_folds=3, hidden=16, epochs=25)
    assert 0.0 <= model.oof_diagnostics["oof_arc_accuracy"] <= 1.0

    # Verify all variants preserve exact witness containment for every cal instance with score <= q_hat
    for variant in ("coord_only", "lr_only", "ham_only", "agg_only", "agg_lr", "lr_tot"):
        spec = calibrate_mcnf_localization(
            model,
            cal_feats=feats[6:],
            cal_witness_ys=ys[6:],
            cal_witness_verified=[True] * 6,
            variant=variant,
            delta_cut=0.20,
        )
        assert math.isfinite(spec.q_hat)
        for f_i, y_i in zip(feats[6:], ys[6:]):
            pred_i = model.predict(f_i)
            s_i = evaluate_mcnf_variant_score(compute_mcnf_score_components(y_i, pred_i, f_i), model.oof_scales, variant)
            cuts_i = export_mcnf_cuts(pred_i, f_i, spec)
            if s_i <= spec.q_hat + 1e-12:
                assert cuts_contain_binary(cuts_i, y_i), f"Witness missed for {variant}: s={s_i}, q={spec.q_hat}"
            # Verify LP with exported cuts is always feasible (complete recourse via outsourcing slack)
            h_lp, _ = build_mcnf_highs(
                insts[6],
                lp_relaxation=True,
                bin_lb_ub=(cuts_i.bin_lb, cuts_i.bin_ub),
                extra_aggregate_rows=cuts_i.extra_aggregate_rows,
                extra_weighted_rows=cuts_i.extra_weighted_rows,
            )
            z_cut, _ = solve_lp_value(h_lp)
            assert math.isfinite(z_cut) and z_cut > 0.0

    # Verify +inf preservation when witnesses are unverified
    spec_inf = calibrate_mcnf_localization(
        model,
        cal_feats=feats[6:],
        cal_witness_ys=[None] * 6,
        cal_witness_verified=[False] * 6,
        variant="agg_lr",
        delta_cut=0.20,
    )
    assert math.isinf(spec_inf.q_hat)
    cuts_inf = export_mcnf_cuts(model.predict(feats[6]), feats[6], spec_inf)
    assert cuts_inf.is_full_domain


def test_clarke_stellato_rank_and_online_callback() -> None:
    """Verify exact Theorem 4.1 rank (c=60, alpha=0.05 -> n=58) and live callback stopping."""
    assert _exact_cs_rank(60, 0.05) == 58
    assert _exact_cs_rank(20, 0.05) == 20
    assert _exact_cs_rank(19, 0.05) == 19

    insts = [generate_mcnf_instance(seed=900 + i, n_nodes=9, n_arcs=30, n_comm=12) for i in range(10)]
    feats = [extract_mcnf_predecision_features(ins) for ins in insts]
    traces = [record_mcnf_solver_trace(ins, time_limit=5.0, mip_rel_gap=1e-3, dt=0.1) for ins in insts]
    z_lps = [f.z_lp for f in feats]
    u_refs = [tr.u_final for tr in traces]
    l_refs = [tr.l_final for tr in traces]
    ctxs = [f.global_features for f in feats]

    cs_model = train_and_calibrate_clarke_stellato(
        trn_traces=traces[:5],
        trn_z_lp=z_lps[:5],
        trn_u_ref=u_refs[:5],
        trn_ctx=ctxs[:5],
        cal_traces=traces[5:9],
        cal_z_lp=z_lps[5:9],
        cal_l_ref=l_refs[5:9],
        cal_ctx=ctxs[5:9],
        epsilon=0.02,
        alpha=0.20,
        dt=0.1,
        hidden_size=16,
        epochs=15,
        seed=11,
    )
    assert cs_model.kappa >= 0.0
    res = run_clarke_stellato_online(
        insts[9],
        cs_model=cs_model,
        z_lp=z_lps[9],
        context_summary=ctxs[9],
        budget_sec=5.0,
    )
    assert math.isfinite(res["u_final"])
    assert res["stop_reason"] in ("conformal_early_stop", "deterministic_gap", "time_limit")
    assert res["total_wall_sec"] <= 6.0
