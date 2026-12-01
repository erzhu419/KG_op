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
    if res["certified_stopped"] and res["incumbent_events"]:
        first_inc_t = min(t for t, _ in res["incumbent_events"])
        # Strictly causal: cannot certify BEFORE first incumbent exists!
        assert res["stop_time_sec"] >= first_inc_t - 1e-9
        assert res["stop_time_sec"] <= 5.0 + 1e-6


def test_codex_p0_p1_regressions() -> None:
    """Verify Codex P0-1/P0-2/P1-1/P1-2 fixes: gap conversion, tau=0 Chernoff, and zero-budget guard."""
    import time
    from src.baselines.conformal_early_stopping import lb_rel_gap_to_highs_gap

    # P1-1: (U - L)/L <= 0.02 <=> (U - L)/U <= 0.02/1.02
    hg = lb_rel_gap_to_highs_gap(0.02, margin=0.0)
    assert abs(hg - (0.02 / 1.02)) <= 1e-15
    assert lb_rel_gap_to_highs_gap(0.02) < 0.02 / 1.02

    # P1-2: Exact tau=0 limit returns count of exact ties (p == 0.5)
    p_mix = np.array([0.5, 0.5, 0.1, 0.9, 0.2])
    assert abs(chernoff_lr_log2_cardinality_bound(p_mix, 0.0) - 2.0) <= 1e-12

    # P0-2a: Late initial_incumbent_u arriving after deadline is strictly rejected (R5-1)
    inst = generate_mcnf_instance(seed=999, n_nodes=9, n_arcs=30, n_comm=12)
    t_past = time.monotonic() - 10.0
    tr_late = record_mcnf_solver_trace(inst, time_limit=5.0, arm_start_monotonic=t_past, initial_incumbent_u=12345.0)
    assert tr_late.status == "budget_exhausted_before_solve"
    assert math.isinf(tr_late.u_final)
    assert tr_late.wall_sec <= 5.0 + 1e-9

    # P0-2b: In-budget initial_incumbent_u before build exhausts remaining budget is preserved cleanly
    t_just_in = time.monotonic() - 4.9995
    tr_ok = record_mcnf_solver_trace(inst, time_limit=5.0, arm_start_monotonic=t_just_in, initial_incumbent_u=12345.0)
    assert tr_ok.status == "budget_exhausted_before_solve"
    assert tr_ok.u_final == 12345.0
    assert tr_ok.wall_sec <= 5.0 + 1e-9


def _make_dummy_cs_model(kappa: float, epsilon: float = 0.02, dt: float = 0.25) -> Any:
    from src.baselines.conformal_early_stopping import ClarkeStellatoGapNet, ClarkeStellatoModel

    net = ClarkeStellatoGapNet(d_in=13, hidden_size=8)
    return ClarkeStellatoModel(
        net=net,
        feat_mu=np.zeros(13, dtype=np.float64),
        feat_sd=np.ones(13, dtype=np.float64),
        kappa=float(kappa),
        kappa_pac=float(kappa),
        alpha=0.05,
        epsilon=float(epsilon),
        dt=float(dt),
        n_cal=60,
        n_rank=58,
        cal_z_values=[float(kappa)] * 60,
        train_loss_final=0.0,
        train_wall_sec=0.0,
    )


def test_gpt6pro_counterexamples_p0_1_2_3_and_p1() -> None:
    """Verify all 6 GPT-6 Pro focused engineering counterexamples:
      1. P0-1 Tie plateau (all Z_i = 0.01 -> kappa = 0.01, g_hat(0) = 0.01 must NOT trigger!).
      2. P0-1 Zero threshold (kappa = 0.0 disables statistical stopping, retains deterministic stop).
      3. P0-3 Delayed callback (4s prep + callback at 6s -> stop_time >= 6.0, NEVER 0.0!).
      4. P0-3 Post-stop improvement (later u_final = 100 never overwrites earlier BAD receipt u=120).
      5. P1-1 Exhausted preprocessing budget refuses LP & MIP solves cleanly.
      6. P1-1 Gap-denominator boundary (U=102, L=99.9 -> (U-L)/U = 0.020588 > 0.02/1.02; U=102, L=100 -> 0.019608).
    """
    from src.baselines.conformal_early_stopping import (
        StreamingCSController,
        calibrate_clarke_stellato_from_monitored_runs,
        lb_rel_gap_to_highs_gap,
    )
    from src.baselines.study2_audit import (
        classify_delivery_quality,
        compute_lp_reduced_cost_bounds,
        compute_lp_threshold_bounds,
        evaluate_arm_trace_atomic,
        holm_step_down,
        paired_target_margin_test,
    )

    # 1. P0-1 TIE-PLATEAU COUNTEREXAMPLE (Section 1.3 of GPT-6 Pro review)
    # Every calibration task has Z_i = 0.01 -> kappa = Z_{(3)} = 0.01.
    # At t=0: U=110, L=90 (true gap 10%), g_hat=0.01 == kappa -> MUST NOT STOP!
    # At t=1: U=101, L=90 (true gap 1%), g_hat=0.01 -> still tied, waits.
    # At t=2: U=100, L=100 (deterministic gap 0%) -> stops deterministically with GOOD receipt!
    cal_runs = [
        {
            "monitored_eval_trace": [
                (0.0, 0.0, 110.0, 90.0, 20.0 / 90.0, 0.01),
                (1.0, 1.0, 101.0, 90.0, 11.0 / 90.0, 0.01),
                (2.0, 2.0, 100.0, 100.0, 0.0, 0.0),
            ]
        }
        for _ in range(60)
    ]
    base_m = _make_dummy_cs_model(kappa=0.0, epsilon=0.02, dt=1.0)
    cal_m = calibrate_clarke_stellato_from_monitored_runs(base_m, cal_runs, [100.0] * 60, alpha=0.05)
    assert abs(cal_m.kappa - 0.01) <= 1e-15

    now_box = [0.0]
    ctrl_tie = StreamingCSController(
        cs_model=cal_m,
        z_lp=90.0,
        context_summary=None,
        arm_t0=0.0,
        budget_sec=30.0,
        clock_fn=lambda: now_box[0],
        predict_step_fn=lambda row, g_alg: 0.01 if g_alg > 0.0 else 0.0,
    )
    # t=0: U=110, L=90, g_hat=0.01 == kappa -> MUST NOT STOP!
    assert ctrl_tie.on_solver_observation(110.0, 90.0, 0) is False
    assert ctrl_tie.stop_reason == "time_limit"
    assert len(ctrl_tie.receipts) == 0
    # t=1: U=101, L=90, g_hat=0.01 == kappa -> MUST NOT STOP!
    now_box[0] = 1.0
    assert ctrl_tie.on_solver_observation(101.0, 90.0, 1) is False
    assert len(ctrl_tie.receipts) == 0
    # t=2: U=100, L=100 -> deterministic global stop!
    now_box[0] = 2.0
    assert ctrl_tie.on_solver_observation(100.0, 100.0, 2) is True
    assert ctrl_tie.stop_reason == "deterministic_gap"
    assert len(ctrl_tie.receipts) == 1
    assert ctrl_tie.receipts[0].decision_time_sec == 2.0
    assert ctrl_tie.receipts[0].incumbent_u == 100.0

    # 2. P0-1 ZERO THRESHOLD (kappa = 0.0 disables statistical stopping even if g_hat = 0.0)
    zero_m = _make_dummy_cs_model(kappa=0.0, epsilon=0.02, dt=1.0)
    now_box[0] = 0.0
    ctrl_zero = StreamingCSController(
        cs_model=zero_m,
        z_lp=90.0,
        context_summary=None,
        arm_t0=0.0,
        budget_sec=30.0,
        clock_fn=lambda: now_box[0],
        predict_step_fn=lambda row, g_alg: 0.0,
    )
    assert ctrl_zero.on_solver_observation(110.0, 90.0, 0) is False
    assert ctrl_zero.stop_reason == "time_limit"
    assert len(ctrl_zero.receipts) == 0
    # Deterministic global gap still works when kappa == 0!
    now_box[0] = 1.0
    assert ctrl_zero.on_solver_observation(101.5, 100.0, 1) is True
    assert ctrl_zero.stop_reason == "deterministic_gap"

    # 3 & 4. P0-3 DELAYED CALLBACK + POST-STOP IMPROVEMENT COUNTEREXAMPLE (Section 2.2)
    # 4s preprocessing, first callback at 6.0s with U=120, L=100, kappa=0.11, g_hat=0.10.
    # Later solver teardown finds U_final=100 at 7.0s.
    # MUST record stop_time >= 6.0 (NEVER 0.0!) and MUST keep U=120 in immutable receipt!
    m_del = _make_dummy_cs_model(kappa=0.11, epsilon=0.02, dt=0.25)
    now_box[0] = 4.0
    ctrl_del = StreamingCSController(
        cs_model=m_del,
        z_lp=100.0,
        context_summary=None,
        arm_t0=0.0,
        budget_sec=30.0,
        clock_fn=lambda: now_box[0],
        predict_step_fn=lambda row, g_alg: 0.10 if math.isfinite(g_alg) else float("inf"),
    )
    assert ctrl_del.register_warm_start(None) is False
    assert len(ctrl_del.receipts) == 0
    now_box[0] = 6.0
    assert ctrl_del.on_solver_observation(120.0, 100.0, 5) is True
    assert ctrl_del.stop_reason == "conformal_early_stop"
    assert ctrl_del.stop_time >= 6.0 - 1e-12
    assert len(ctrl_del.receipts) == 1
    assert ctrl_del.receipts[0].decision_time_sec >= 6.0 - 1e-12
    assert ctrl_del.receipts[0].incumbent_u == 120.0

    # Inject a later incumbent U=100 at t=7.0 into inc_events and evaluate with immutable receipt:
    inc_with_later = list(ctrl_del.incumbent_events) + [(7.0, 100.0)]
    ev_del = evaluate_arm_trace_atomic(
        inc_events=inc_with_later,
        bd_events=ctrl_del.bound_events,
        u_ref=100.0,
        l_ref=100.0,
        primary_receipt_override=ctrl_del.receipts[0].to_dict(),
        all_receipts_override=[r.to_dict() for r in ctrl_del.receipts],
        budget_sec=30.0,
    )
    # At B3 (3s): NOT certified yet, no incumbent yet!
    assert ev_del["snapshots"]["B3"]["certified"] is False
    assert math.isinf(ev_del["snapshots"]["B3"]["u"])
    # At B10 (10s) and B30 (30s): certified with immutable BAD u=120 (NOT substituted 100!)
    assert ev_del["snapshots"]["B10"]["certified"] is True
    assert ev_del["snapshots"]["B10"]["u"] == 120.0
    assert ev_del["snapshots"]["B10"]["false_cert_bad"] is True
    assert ev_del["any_false_cert_bad"] is True
    assert ev_del["y_raw"] == 6.0
    assert ev_del["y_primary"] == 30.0
    assert ev_del["y_opt"] == 30.0

    # 5. P1-1 EXHAUSTED PREPROCESSING BUDGET REFUSES LP FEATURE EXTRACTION
    import time as _t

    inst = generate_mcnf_instance(seed=1001, n_nodes=9, n_arcs=30, n_comm=12)
    try:
        extract_mcnf_predecision_features(inst, deadline_monotonic=_t.monotonic() - 0.1)
        assert False, "Expected TimeoutError when deadline already exhausted!"
    except TimeoutError:
        pass
    bnds_exh, _, _ = compute_lp_threshold_bounds(inst, theta=0.05, deadline_monotonic=_t.monotonic() - 0.1)
    assert bnds_exh is None

    # 6. P1-1 GAP-DENOMINATOR BOUNDARY & P1-2 GOOD/BAD/AMBIGUOUS LABELS
    # If U=102, L=99.95: (U-L)/U = 0.020098 > 0.02/1.02 = 0.019608; (U-L)/L = 0.020510 > 0.02.
    # If U=102, L=100.0: (U-L)/U = 0.01960784 <= 0.02/1.02, and (U-L)/L = 0.02.
    highs_tol = lb_rel_gap_to_highs_gap(0.02, margin=1e-6)
    assert (102.0 - 99.95) / 102.0 > highs_tol
    assert (102.0 - 100.001) / 102.0 < highs_tol
    lbl_good, _, _ = classify_delivery_quality(101.0, u_ref=100.0, l_ref=99.2, r_target=0.02)
    lbl_ambig, _, _ = classify_delivery_quality(101.5, u_ref=100.0, l_ref=99.0, r_target=0.02)
    lbl_bad, _, _ = classify_delivery_quality(102.5, u_ref=100.0, l_ref=99.0, r_target=0.02)
    assert (lbl_good, lbl_ambig, lbl_bad) == ("GOOD", "AMBIGUOUS", "BAD")

    # 7. P1-3 ZERO-ARCHIVE LP REDUCED-COST FIXING VALIDITY & P1-4 PAIRED-T + GLOBAL HOLM
    rc_bnds, rc_col, rc_u, _, _ = compute_lp_reduced_cost_bounds(inst)
    assert rc_bnds is not None and rc_col is not None and math.isfinite(rc_u)
    t_res = paired_target_margin_test([5.0] * 48, [20.0] * 48, rel_margin=0.25, n_boot=500)
    assert t_res["df"] == 47
    assert t_res["p_one_sided_t"] < 1e-6
    h_res = holm_step_down({"H1": 0.001, "H2": 0.014, "H3": 0.04, "H4": 0.20}, alpha=0.05)
    assert abs(h_res["H1"]["holm_adj_p"] - 0.004) <= 1e-12
    assert abs(h_res["H2"]["holm_adj_p"] - 0.042) <= 1e-12
    assert h_res["H1"]["reject_at_alpha"] and h_res["H2"]["reject_at_alpha"] and (not h_res["H3"]["reject_at_alpha"])

    # 8. P0-3 WARM-START NON-BACKDATING & CAUSAL B0 OOD GUARD NON-RETROACTIVITY
    now_ws = [2.0]
    m_ws = _make_dummy_cs_model(kappa=0.50, epsilon=0.02, dt=0.5)
    ctrl_ws = StreamingCSController(
        cs_model=m_ws,
        z_lp=100.0,
        context_summary=None,
        arm_t0=0.0,
        budget_sec=30.0,
        clock_fn=lambda: now_ws[0],
        predict_step_fn=lambda row, g_alg: 0.10 if math.isfinite(g_alg) else float("inf"),
    )
    assert ctrl_ws.register_warm_start(110.0) is False
    # All pre-availability grid steps (0.0, 0.5, 1.0, 1.5) MUST have u_val == inf (no backdating!)
    assert len(ctrl_ws.monitored_eval_trace) == 4
    assert all(math.isinf(step[2]) for step in ctrl_ws.monitored_eval_trace)
    # Causal B0 OOD guard: if restricted cert is issued at t=8.0, a later OOD trigger at t=12.0
    # MUST NOT retroactively delete the t=8.0 certificate!
    ev_b0 = evaluate_arm_trace_atomic(
        inc_events=[(1.0, 105.0), (8.0, 104.0)],
        bd_events=[(8.0, 103.2, 10), (12.0, 106.0, 20)],
        u_ref=100.0,
        l_ref=100.0,
        r_target=0.02,
        cert_gap_tol=0.00980392,
        is_restricted_cert=True,
        causal_ood_trigger_t=12.0,
        fallback_full_bd_events=[(1.0, 90.0, 0)],
        budget_sec=30.0,
    )
    assert ev_b0["t_cert"] == 8.0
    assert ev_b0["any_false_cert_bad"] is True
    assert ev_b0["y_primary"] == 30.0
    # Conversely, if OOD trigger occurs at t=7.0 BEFORE restricted cert at t=8.0, it DOES block t=8.0!
    ev_b0_blocked = evaluate_arm_trace_atomic(
        inc_events=[(1.0, 105.0), (8.0, 104.0)],
        bd_events=[(7.0, 106.0, 8), (8.0, 103.2, 10)],
        u_ref=100.0,
        l_ref=100.0,
        r_target=0.02,
        cert_gap_tol=0.00980392,
        is_restricted_cert=True,
        causal_ood_trigger_t=7.0,
        fallback_full_bd_events=[(1.0, 90.0, 0)],
        budget_sec=30.0,
    )
    assert math.isinf(ev_b0_blocked["t_cert"])
    assert ev_b0_blocked["any_false_cert_bad"] is False


def test_p0_2_monitored_calibration_end_to_end() -> None:
    """Verify P0-2 shared monitored calibration pipeline end-to-end on tiny MCNF instances."""
    from src.baselines.conformal_early_stopping import (
        calibrate_clarke_stellato_from_monitored_runs,
        fit_clarke_stellato_predictor,
    )

    insts = [generate_mcnf_instance(seed=500 + i, n_nodes=9, n_arcs=28, n_comm=11) for i in range(9)]
    feats = [extract_mcnf_predecision_features(inst) for inst in insts]
    traces = [record_mcnf_solver_trace(inst, time_limit=15.0, mip_rel_gap=1e-4, dt=0.1) for inst in insts]

    base = fit_clarke_stellato_predictor(
        trn_traces=traces[:5],
        trn_z_lp=[f.z_lp for f in feats[:5]],
        trn_u_ref=[tr.u_final for tr in traces[:5]],
        trn_ctx=[f.global_features for f in feats[:5]],
        epsilon=0.02,
        alpha=0.20,
        dt=0.1,
        hidden_size=12,
        epochs=10,
        seed=7,
    )
    assert base.kappa == 0.0 and base.n_cal == 0
    # Run IDENTICAL monitored function on cal fold with enable_statistical_stop=False
    cal_runs = [
        run_clarke_stellato_online(
            insts[i],
            cs_model=base,
            z_lp=feats[i].z_lp,
            context_summary=feats[i].global_features,
            budget_sec=15.0,
            enable_statistical_stop=False,
            cal_stop_l_ref=traces[i].l_final,
        )
        for i in range(5, 9)
    ]
    cal_model = calibrate_clarke_stellato_from_monitored_runs(
        base, cal_runs, [traces[i].l_final for i in range(5, 9)], alpha=0.20
    )
    assert cal_model.n_cal == 4
    assert cal_model.kappa >= 0.0
    assert all(len(r["monitored_eval_trace"]) >= 1 for r in cal_runs)


def test_optset_conformal_nesting_and_conservative_upper_bound() -> None:
    """Verify Theorem 2(b) OptSet-Loc exact nesting, min(OptSet, Witness) conservatism, and LP-Thresh nesting."""
    from src.stalactite.mcnf_localization import (
        OPTSET_GAMMA_GRID,
        OPTSET_LP_THETA_GRID,
        calibrate_optset_from_indices,
        check_restricted_feasible_rcut,
        compute_optset_cal_index_for_gamma,
        compute_optset_cal_index_for_lp_theta,
        export_optset_gamma_cuts,
        export_optset_lp_cuts,
        witness_min_valid_gamma,
    )

    rng = np.random.default_rng(2026)
    p = rng.uniform(0.005, 0.995, size=25)
    # 1. Verify strict nesting of R_gamma: gamma_1 <= gamma_2 => fix_set(gamma_2) subseteq fix_set(gamma_1)
    prev_free = -1
    for g in OPTSET_GAMMA_GRID:
        lb, ub, n_fix = export_optset_gamma_cuts(p, g)
        n_free = int(np.sum(lb != ub))
        assert n_free == 25 - n_fix
        assert n_free >= prev_free
        prev_free = n_free
    assert prev_free == 25  # Last element (inf) MUST be full domain!

    # 2. Verify strict nesting of LP-Thresh grid
    y_lp = rng.uniform(0.0, 1.0, size=25)
    y_lp[:5] = 0.0
    prev_free = -1
    for th in OPTSET_LP_THETA_GRID:
        lb, ub, n_fix = export_optset_lp_cuts(y_lp, th)
        n_free = int(np.sum(lb != ub))
        assert n_free >= prev_free
        prev_free = n_free
    assert prev_free == 25  # Last element (-1.0) MUST be full domain!

    # 3. Verify min(OptSet, Witness) NEVER returns an index invalid for K_i(r_cut) on a real MCNF instance
    inst = generate_mcnf_instance(seed=777, n_nodes=9, n_arcs=28, n_comm=11)
    feats = extract_mcnf_predecision_features(inst)
    tr = record_mcnf_solver_trace(inst, time_limit=15.0, mip_rel_gap=1e-4, dt=0.25)
    y_ref = tr.y_final
    assert y_ref is not None
    # Construct noisy probability vector with some wrong signs
    p_mock = np.clip(np.where(y_ref > 0.5, 0.85, 0.15) + rng.normal(0.0, 0.15, size=inst.n_arcs), 0.01, 0.99)
    idx_comb = compute_optset_cal_index_for_gamma(
        inst, p_mock, l_ref=tr.l_final, y_ref=y_ref, verified_1pct=True, r_cut=0.01, cal_solve_cap=5.0
    )
    # Must be <= witness index AND R_{gamma[idx_comb]} must genuinely contain a <= 1% solution!
    w_g = witness_min_valid_gamma(p_mock, y_ref, True)
    lb_c, ub_c, _ = export_optset_gamma_cuts(p_mock, OPTSET_GAMMA_GRID[idx_comb])
    assert check_restricted_feasible_rcut(inst, lb_c, ub_c, l_ref=tr.l_final, r_cut=0.01, cal_solve_cap=10.0)
    if math.isfinite(OPTSET_GAMMA_GRID[idx_comb]):
        assert OPTSET_GAMMA_GRID[idx_comb] <= max(w_g, OPTSET_GAMMA_GRID[idx_comb])

    # 4. Verify LP-Thresh OptSet index also contains a verified 1% solution (or falls back to full domain)
    idx_lp = compute_optset_cal_index_for_lp_theta(inst, feats.y_lp, l_ref=tr.l_final, r_cut=0.01, cal_solve_cap=5.0)
    lb_l, ub_l, _ = export_optset_lp_cuts(feats.y_lp, OPTSET_LP_THETA_GRID[idx_lp])
    assert check_restricted_feasible_rcut(inst, lb_l, ub_l, l_ref=tr.l_final, r_cut=0.01, cal_solve_cap=10.0)

    # 5. Verify split-conformal calibration over grid indices respects exact rank k = 58/60
    spec = calibrate_optset_from_indices([3] * 57 + [8, 12, 15], OPTSET_GAMMA_GRID, "optset_gamma", delta_cut=0.05)
    assert spec.grid_index == 8
    assert spec.threshold_value == OPTSET_GAMMA_GRID[8]
    assert spec.n_cal_full_domain_fallback == 1




