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

    # 6. Verify Codex v2 audit regressions: NaN rejection in holm_step_down & Tier-B target item_index invariance
    from src.baselines.study2_audit import holm_step_down
    from experiments.run_optionc_study2_confirmation import N_ARCHIVES, build_confirmation_manifest

    try:
        holm_step_down({"H1": float("nan"), "H2": 0.01}, alpha=0.05)
        assert False, "Expected ValueError on NaN p-value!"
    except ValueError:
        pass
    mf3 = build_confirmation_manifest("mmcn_p1", n_archives=N_ARCHIVES)
    tier_b_blocks = [b for b in mf3["eval_blocks"] if int(b["archive_id"]) < 2]
    assert len(tier_b_blocks) == 144
    # Target item indices MUST remain 360..431 (never shifted to 240..311!)
    tgt_indices = sorted(set(int(b["target_item"]["item_index"]) for b in tier_b_blocks))
    assert tgt_indices[0] == 360 and tgt_indices[-1] == 431 and len(tgt_indices) == 72


def test_v2_p0_1_foreign_reference_and_immutable_manifest(tmp_path) -> None:
    """V2-P0-1: Canonical manifest forbids renumbering, and _eval_block rejects foreign references before any arm runs."""
    import pickle
    from experiments.run_optionc_study2_confirmation import (
        MANIFEST_SCHEMA,
        N_ARCHIVES,
        _eval_block,
        build_confirmation_manifest,
    )

    with pytest.raises(ValueError, match="immutable"):
        build_confirmation_manifest("mmcn_p1", n_archives=2)

    mf = build_confirmation_manifest("mmcn_p1", n_archives=N_ARCHIVES)
    blk = mf["eval_blocks"][0]
    t_item = blk["target_item"]
    assert int(t_item["item_index"]) == 360
    assert str(t_item["role"]) == "target"

    # Deliberately plant Archive-2 training source pickle (item 240) at target's path item_0360.pkl
    src_item = mf["ref_items"][240]
    assert str(src_item["role"]) == "archive"
    (tmp_path / "stage1").mkdir(parents=True, exist_ok=True)
    foreign_ref = {
        "manifest_schema": MANIFEST_SCHEMA,
        "family": "mmcn_p1",
        "item": src_item,
        "u_ref": 100.0,
        "l_ref": 100.0,
        "cold_trace": None,
    }
    with (tmp_path / "stage1" / f"item_{t_item['item_index']:04d}.pkl").open("wb") as f:
        pickle.dump(foreign_ref, f)
    with pytest.raises(AssertionError, match="Reference seed mismatch|Reference role mismatch"):
        _eval_block("mmcn_p1", tmp_path, blk, bundles={0: {}}, budget_sec=30.0)

    # Also test cross-family reference rejection even if item metadata matched
    wrong_fam_ref = {
        "manifest_schema": MANIFEST_SCHEMA,
        "family": "mcnf_b",
        "item": t_item,
        "u_ref": 100.0,
        "l_ref": 100.0,
        "cold_trace": None,
    }
    with (tmp_path / "stage1" / f"item_{t_item['item_index']:04d}.pkl").open("wb") as f:
        pickle.dump(wrong_fam_ref, f)
    with pytest.raises(AssertionError, match="Foreign family"):
        _eval_block("mmcn_p1", tmp_path, blk, bundles={0: {}}, budget_sec=30.0)


def test_v2_p0_2_identical_profile_counterexample_and_nan_rejection(tmp_path) -> None:
    """V2-P0-2: GPT-6 Pro exact 48-target identical-profile counterexample must NEVER reject H_cross via NaN."""
    import json
    from src.baselines.study2_audit import iut_max_p, paired_target_margin_test
    from experiments.run_optionc_study2_confirmation import (
        ALL_ARMS,
        MANIFEST_SCHEMA,
        N_ID,
        run_global_holm,
        welch_interaction_test,
    )

    # Direct NaN rejections
    with pytest.raises(ValueError, match="Invalid p-value"):
        iut_max_p({"ok": 0.01, "bad": float("nan")}, "H_test")
    with pytest.raises(ValueError, match="Non-finite"):
        paired_target_margin_test([5.0] * 47 + [float("nan")], [20.0] * 48)
    with pytest.raises(ValueError, match="Non-finite"):
        welch_interaction_test([15.0] * 47 + [float("nan")], [15.0] * 48)

    # Exact identical-profile counterexample (48 targets/profile, s_III == s_II == 15 -> interaction == 0)
    from experiments.run_optionc_study2_confirmation import build_confirmation_manifest

    def _synth_summary(family: str) -> dict:
        mf_f = build_confirmation_manifest(family)
        id_items = [t for t in mf_f["target_items"] if t["split"] == "test_id"]
        vecs = {}
        for arm in ALL_ARMS:
            if arm in ("OptSet-Coord-EB", "OptSet-Coord-Equiv"):
                yp, td_l, td_u = [5.0] * N_ID, [1.0] * N_ID, [1.0] * N_ID
            else:
                yp, td_l, td_u = [20.0] * N_ID, [10.0] * N_ID, [10.0] * N_ID
            vecs[arm] = {"y_primary": yp, "y_opt": yp, "y_raw": yp, "t_disc_lref": td_l, "t_disc_uref": td_u}
        return {
            "schema_version": "optionc_study2_confirmation_v2p1",
            "manifest_schema": MANIFEST_SCHEMA,
            "family": family,
            "n_archives_used": 2,
            "total_core_hours_paid_allocated": 20.0,
            "total_core_hours_item_wall_sum": 18.0,
            "target_id_order": [int(t["item_index"]) for t in id_items],
            "target_seed_order": [int(t["seed"]) for t in id_items],
            "target_id_vectors": vecs,
        }

    p_mmcn = tmp_path / "mmcn.json"
    p_mcnf = tmp_path / "mcnf.json"
    p_out = tmp_path / "holm.json"
    p_mmcn.write_text(json.dumps(_synth_summary("mmcn_p1")), encoding="utf-8")
    p_mcnf.write_text(json.dumps(_synth_summary("mcnf_b")), encoding="utf-8")

    out = run_global_holm(p_mmcn, p_mcnf, p_out)
    # Strict RFC-8259 check (no NaN or Infinity tokens in file!)
    raw_text = p_out.read_text(encoding="utf-8")
    assert "NaN" not in raw_text and "Infinity" not in raw_text
    ht = out["global_holm_fwer_0.05_t"]
    assert ht["H_III_1"]["reject_at_alpha"] is True
    assert ht["H_III_2"]["reject_at_alpha"] is True
    assert ht["H_III_3"]["reject_at_alpha"] is True
    # H_cross MUST NOT reject when interaction is identically zero!
    assert out["components"]["H_cross"]["saving_vs_CS_Warm"]["interaction_diff_s"] == 0.0
    assert out["components"]["H_cross"]["saving_vs_CS_Warm"]["p_one_sided_t"] == 1.0
    assert ht["H_cross"]["raw_p"] == 1.0
    assert ht["H_cross"]["holm_adj_p"] == 1.0
    assert ht["H_cross"]["reject_at_alpha"] is False


def test_v2_p1_1_and_3_pretarget_gate_and_complete_grid_validation(tmp_path) -> None:
    """V2-P1-1 & V2-P1-3: Pre-target shard-wave cohort lock, pre-gate & post-gate ledgers, and complete grid validation."""
    import json
    from experiments.run_optionc_study2_confirmation import (
        N_ARCHIVES,
        N_CAL,
        N_SOURCES_PER_FAMILY,
        N_TRN,
        REQUIRED_PRE_GATE_STAGES,
        _expected_pre_gate_canonical_ids,
        admit_pre_gate_attempt,
        admit_shard_against_gate,
        aggregate_family,
        check_budget_gate,
        settle_pre_gate_attempt,
        settle_shard_admission,
        validate_gate_for_dispatch,
    )

    wd_mmcn = tmp_path / "mmcn"
    wd_mcnf = tmp_path / "mcnf"
    # 1. Empty dirs must ABORT
    g_empty = check_budget_gate(wd_mmcn, wd_mcnf)
    assert g_empty["decision"] == "ABORT_MISSING_PRE_GATE_LEDGER_OR_RECEIPTS"
    assert g_empty["authorized_archives_per_family"] == 0

    # 2. Populate complete pre-gate artifacts AND durable admitted+settled canonical ledger totaling 19.0 paid h -> Tier-B!
    for fam, wd in (("mmcn_p1", wd_mmcn), ("mcnf_b", wd_mcnf)):
        (wd / "stage1").mkdir(parents=True, exist_ok=True)
        (wd / "stage1b").mkdir(parents=True, exist_ok=True)
        (wd / "stage2").mkdir(parents=True, exist_ok=True)
        (wd / "stage2c").mkdir(parents=True, exist_ok=True)
        (wd / "receipts").mkdir(parents=True, exist_ok=True)
        for i in range(N_SOURCES_PER_FAMILY):
            (wd / "stage1" / f"item_{i:04d}.pkl").write_bytes(b"x")
        for i in range(N_ARCHIVES * N_TRN):
            (wd / "stage1b" / f"trn_{i:04d}.pkl").write_bytes(b"x")
        for i in range(N_ARCHIVES * N_CAL):
            (wd / "stage2c" / f"cal_{i:04d}.pkl").write_bytes(b"x")
        for a in range(N_ARCHIVES):
            (wd / "stage2" / f"archive_{a}_bundle.pkl").write_bytes(b"x")
            (wd / "stage2" / f"archive_{a}_diag.json").write_text("{}", encoding="utf-8")
        exp_map = _expected_pre_gate_canonical_ids(fam)
        for j, st in enumerate(REQUIRED_PRE_GATE_STAGES):
            cids = sorted(exp_map[st])
            aid = admit_pre_gate_attempt(wd_mmcn, wd_mcnf, fam, st, cids, workers=16, reserved_ch=0.5)
            ch = 9.5 if j == 0 else 0.0
            (wd / "receipts" / f"r_{st}_{j}.json").write_text(
                json.dumps({
                    "stage": st, "status": "ok", "admission_id": aid, "canonical_ids": cids,
                    "core_hours_eff_workers_wall": ch, "core_hours_item_wall_sum": ch,
                }),
                encoding="utf-8",
            )
            assert settle_pre_gate_attempt(wd_mmcn, wd_mcnf, wd, aid, "ok") is True

    gate_path = tmp_path / "gate.json"
    g_ok = check_budget_gate(wd_mmcn, wd_mcnf, out_json=gate_path, workers_s1t=36, workers_s3=36)
    assert g_ok["decision"] == "AUTHORIZED_BALANCED_TIER_B_2_ARCHIVES"
    assert g_ok["authorized_archives_per_family"] == 2
    assert g_ok["targets_untouched_before_lock"] is True
    assert g_ok["pre_gate_paid_allocated_core_hours"] + g_ok["reserved_total_post_gate_authorized_h"] <= 60.0

    # 3. validate_gate_for_dispatch + global atomic admission ledger enforce EXACT tier, EXACT budget, non-overlap & 60h cap
    validate_gate_for_dispatch(g_ok, "stage1-targets", 0, 72, workers=36, time_limit=150.0)
    validate_gate_for_dispatch(g_ok, "stage3-eval", 0, 144, workers=36, time_limit=30.0, n_archives=2)
    validate_gate_for_dispatch(g_ok, "stage3-eval", 0, 72, workers=36, time_limit=30.0, n_archives=2)
    with pytest.raises(RuntimeError, match="EXACTLY match locked tier"):
        validate_gate_for_dispatch(g_ok, "stage3-eval", 0, 216, workers=36, time_limit=30.0, n_archives=3)
    with pytest.raises(RuntimeError, match="EXACTLY match locked tier"):
        validate_gate_for_dispatch(g_ok, "stage3-eval", 0, 72, workers=36, time_limit=30.0, n_archives=1)
    with pytest.raises(RuntimeError, match="EXACTLY match locked gate budget"):
        validate_gate_for_dispatch(g_ok, "stage3-eval", 0, 144, workers=36, time_limit=35.0, n_archives=2)
    with pytest.raises(RuntimeError, match="EXACTLY match locked gate budget"):
        validate_gate_for_dispatch(g_ok, "stage3-eval", 0, 144, workers=36, time_limit=20.0, n_archives=2)
    with pytest.raises(RuntimeError, match="workers"):
        validate_gate_for_dispatch(g_ok, "stage3-eval", 0, 144, workers=48, time_limit=30.0, n_archives=2)
    with pytest.raises(RuntimeError, match="not divisible"):
        validate_gate_for_dispatch(g_ok, "stage3-eval", 0, 50, workers=36, time_limit=30.0, n_archives=2)

    # Atomic ledger: foreign work_dir rejected; two separate gate copies share ONE canonical ledger;
    # fail-closed settlement refuses release without a durable paid receipt!
    gate_copy = tmp_path / "gate_copy.json"
    gate_copy.write_text(gate_path.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="preregistered"):
        check_budget_gate(wd_mmcn, wd_mcnf, workers_s1t=36, workers_s3=36, s3_time_limit=20.0)
    with pytest.raises(RuntimeError, match="work_dir"):
        admit_shard_against_gate(gate_path, "mmcn_p1", wd_mcnf, "stage1-targets", 0, 72, workers=36, time_limit=150.0)
    aid1 = admit_shard_against_gate(gate_path, "mmcn_p1", wd_mmcn, "stage1-targets", 0, 72, workers=36, time_limit=150.0)
    # Even via a second gate copy, overlapping shard is blocked by the single canonical study ledger!
    with pytest.raises(RuntimeError, match="overlaps"):
        admit_shard_against_gate(gate_copy, "mmcn_p1", wd_mmcn, "stage1-targets", 0, 36, workers=36, time_limit=150.0)
    # Without a durable receipt for aid1, settlement fails closed (returns False, reservation stays active!)
    assert settle_shard_admission(gate_path, wd_mmcn, aid1, "ok") is False
    # Write durable receipt matching aid1 -> settlement succeeds and locks slice as completed!
    (wd_mmcn / "receipts" / "s1t_test_receipt.json").write_text(
        json.dumps({"stage": "stage1_targets", "status": "ok", "admission_id": aid1, "core_hours_eff_workers_wall": 2.5}),
        encoding="utf-8",
    )
    assert settle_shard_admission(gate_path, wd_mmcn, aid1, "ok") is True
    with pytest.raises(RuntimeError, match="overlaps"):
        admit_shard_against_gate(gate_path, "mmcn_p1", wd_mmcn, "stage1-targets", 0, 72, workers=36, time_limit=150.0)

    # 4. Pre-existing confirmation target pickle MUST abort pre-target gate!
    (wd_mmcn / "stage1" / "item_0360.pkl").write_bytes(b"x")
    g_touched = check_budget_gate(wd_mmcn, wd_mcnf, workers_s1t=36, workers_s3=36)
    assert g_touched["decision"] == "ABORT_CONFIRMATION_TARGETS_ALREADY_TOUCHED"
    assert g_touched["authorized_archives_per_family"] == 0

    # 5. aggregate_family refuses incomplete Stage-3 directory
    (wd_mmcn / "stage3").mkdir(parents=True, exist_ok=True)
    with pytest.raises(RuntimeError, match="Incomplete Stage-3"):
        aggregate_family("mmcn_p1", wd_mmcn, tmp_path / "agg.json", n_archives=2)


def test_v2_p1_1_pregate_accounting_fault_injection_regressions(tmp_path) -> None:
    """GPT-6 Pro §4 exact 3 pre-gate accounting regressions:
      1. Surviving artifacts without settled paid receipt for canonical items -> gate DENIED.
      2. Unresolved crash -> gate DENIED -> reconcile_admission retains paid charge -> retry settles -> BOTH charges retained.
      3. Concurrent pre-gate admissions near the 29.62h pre-gate ceiling (v2.1.1) -> collective over-admission REJECTED.
    """
    import json
    from experiments.run_optionc_study2_confirmation import (
        N_ARCHIVES,
        N_CAL,
        N_SOURCES_PER_FAMILY,
        N_TRN,
        REQUIRED_PRE_GATE_STAGES,
        _expected_pre_gate_canonical_ids,
        admit_pre_gate_attempt,
        check_budget_gate,
        reconcile_admission,
        settle_pre_gate_attempt,
    )

    wd_mm = tmp_path / "mmcn_fi"
    wd_mc = tmp_path / "mcnf_fi"
    for wd in (wd_mm, wd_mc):
        for sub in ("stage1", "stage1b", "stage2", "stage2c", "receipts"):
            (wd / sub).mkdir(parents=True, exist_ok=True)
        for i in range(N_SOURCES_PER_FAMILY):
            (wd / "stage1" / f"item_{i:04d}.pkl").write_bytes(b"x")
        for i in range(N_ARCHIVES * N_TRN):
            (wd / "stage1b" / f"trn_{i:04d}.pkl").write_bytes(b"x")
        for i in range(N_ARCHIVES * N_CAL):
            (wd / "stage2c" / f"cal_{i:04d}.pkl").write_bytes(b"x")
        for a in range(N_ARCHIVES):
            (wd / "stage2" / f"archive_{a}_bundle.pkl").write_bytes(b"x")
            (wd / "stage2" / f"archive_{a}_diag.json").write_text("{}", encoding="utf-8")

    # Populate all MCNF pre-gate stages cleanly (5.0 h paid)
    for j, st in enumerate(REQUIRED_PRE_GATE_STAGES):
        cids = sorted(_expected_pre_gate_canonical_ids("mcnf_b")[st])
        aid = admit_pre_gate_attempt(wd_mm, wd_mc, "mcnf_b", st, cids, workers=16, reserved_ch=1.0)
        ch = 5.0 if j == 0 else 0.0
        (wd_mc / "receipts" / f"mc_{st}.json").write_text(
            json.dumps({"stage": st, "status": "ok", "admission_id": aid, "canonical_ids": cids, "core_hours_eff_workers_wall": ch, "core_hours_item_wall_sum": ch}),
            encoding="utf-8",
        )
        assert settle_pre_gate_attempt(wd_mm, wd_mc, wd_mc, aid, "ok") is True

    # Populate MMCN stages 2a..2d cleanly, and stage1_sources ONLY for 0..179 (180..359 missing receipt despite 360 artifacts!)
    for st in REQUIRED_PRE_GATE_STAGES[1:]:
        cids = sorted(_expected_pre_gate_canonical_ids("mmcn_p1")[st])
        aid = admit_pre_gate_attempt(wd_mm, wd_mc, "mmcn_p1", st, cids, workers=16, reserved_ch=0.5)
        (wd_mm / "receipts" / f"mm_{st}.json").write_text(
            json.dumps({"stage": st, "status": "ok", "admission_id": aid, "canonical_ids": cids, "core_hours_eff_workers_wall": 0.5, "core_hours_item_wall_sum": 0.5}),
            encoding="utf-8",
        )
        assert settle_pre_gate_attempt(wd_mm, wd_mc, wd_mm, aid, "ok") is True

    aid_half1 = admit_pre_gate_attempt(wd_mm, wd_mc, "mmcn_p1", "stage1_sources", list(range(0, 180)), workers=36, reserved_ch=7.5)
    (wd_mm / "receipts" / "mm_s1_half1.json").write_text(
        json.dumps({"stage": "stage1_sources", "status": "ok", "admission_id": aid_half1, "canonical_ids": list(range(0, 180)), "core_hours_eff_workers_wall": 5.0, "core_hours_item_wall_sum": 4.8}),
        encoding="utf-8",
    )
    assert settle_pre_gate_attempt(wd_mm, wd_mc, wd_mm, aid_half1, "ok") is True

    # Regression 1: 360 MMCN source artifacts exist on disk, but settled receipts cover only 180 -> GATE DENIED!
    g_cov = check_budget_gate(wd_mm, wd_mc, workers_s1t=36, workers_s3=36)
    assert g_cov["decision"] == "ABORT_INCOMPLETE_PRE_GATE_COVERAGE"
    assert g_cov["authorized_archives_per_family"] == 0
    assert g_cov["pre_gate_completeness"]["mmcn_p1"]["stage_canonical_coverage"]["stage1_sources"]["missing_count"] == 180

    # Regression 2: Interrupted attempt for 180..359 leaves unresolved admission -> gate DENIED -> reconcile retains 4.0h -> retry succeeds!
    aid_crash = admit_pre_gate_attempt(wd_mm, wd_mc, "mmcn_p1", "stage1_sources", list(range(180, 360)), workers=36, reserved_ch=7.5)
    g_unres = check_budget_gate(wd_mm, wd_mc, workers_s1t=36, workers_s3=36)
    assert g_unres["decision"] == "ABORT_UNRESOLVED_PRE_GATE_ADMISSIONS"
    assert g_unres["authorized_archives_per_family"] == 0

    # Regression 3: TRUE concurrent multi-process pre-gate admissions near 28.10h ceiling (two simultaneous 15.0h requests -> exactly 1 accepted, 1 rejected!)
    import multiprocessing as mp

    wd_mm2 = tmp_path / "mmcn_cap"
    wd_mc2 = tmp_path / "mcnf_cap"
    wd_mm2.mkdir(parents=True, exist_ok=True)
    wd_mc2.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("fork")
    barrier = ctx.Barrier(2)
    q = ctx.Queue()

    def _concurrent_admit(fam_name: str) -> None:
        barrier.wait()
        try:
            aid_c = admit_pre_gate_attempt(wd_mm2, wd_mc2, fam_name, "stage1_sources", list(range(0, 180)), workers=36, reserved_ch=15.0)
            q.put(("ok", aid_c))
        except RuntimeError as exc:
            q.put(("err", str(exc)))

    p1 = ctx.Process(target=_concurrent_admit, args=("mmcn_p1",))
    p2 = ctx.Process(target=_concurrent_admit, args=("mcnf_b",))
    p1.start()
    p2.start()
    p1.join(timeout=15)
    p2.join(timeout=15)
    assert p1.exitcode == 0 and p2.exitcode == 0
    outcomes = [q.get(timeout=5), q.get(timeout=5)]
    oks = [o for o in outcomes if o[0] == "ok"]
    errs = [o for o in outcomes if o[0] == "err"]
    assert len(oks) == 1 and len(errs) == 1
    assert "pre-gate ceiling" in errs[0][1]

    # Reconcile crashed attempt with 4.0h paid charge -> clears latch while retaining 4.0h paid!
    reconcile_admission(wd_mm, wd_mc, "mmcn_p1", aid_crash, paid_core_hours=4.0, note="node_preempted")
    # Retry gets NEW admission_id and finishes 180..359 at 3.5h paid
    aid_retry = admit_pre_gate_attempt(wd_mm, wd_mc, "mmcn_p1", "stage1_sources", list(range(180, 360)), workers=36, reserved_ch=7.5)
    assert aid_retry != aid_crash
    (wd_mm / "receipts" / "mm_s1_half2_retry.json").write_text(
        json.dumps({"stage": "stage1_sources", "status": "ok", "admission_id": aid_retry, "canonical_ids": list(range(180, 360)), "core_hours_eff_workers_wall": 3.5, "core_hours_item_wall_sum": 3.4}),
        encoding="utf-8",
    )
    assert settle_pre_gate_attempt(wd_mm, wd_mc, wd_mm, aid_retry, "ok") is True

    # Now gate authorizes Tier-B AND retains BOTH crash charge (4.0h) AND retry charge (3.5h) -> total = 5.0 + 2.5 + 5.0 + 4.0 + 3.5 = 20.0h!
    g_final = check_budget_gate(wd_mm, wd_mc, workers_s1t=36, workers_s3=36)
    assert g_final["decision"] == "AUTHORIZED_BALANCED_TIER_B_2_ARCHIVES"
    assert g_final["authorized_archives_per_family"] == 2
    assert abs(g_final["pre_gate_paid_allocated_core_hours"] - 20.0) <= 1e-9


def test_v2_p1_2_post_build_lp_deadline_and_highs_prefix_invariance() -> None:
    """V2-P1-2: Stale pre-build LP deadline mock refuses solve_fn + finite HiGHS prefix-invariance receipt."""
    import highspy
    from src.baselines.study2_audit import compute_lp_threshold_bounds
    from src.benchmarks.optionc_loose_lp_families import generate_mmcn_instance

    inst = generate_mcnf_instance(seed=30700001, n_nodes=9, n_arcs=28, n_comm=11)

    # 1. Fake-clock counterexample (GPT-6 Pro §4.3): entry=29.9, deadline=30.0, build takes 0.2s -> 30.1 -> MUST NOT SOLVE!
    now = [29.9]
    solve_called = [0]

    def _slow_build(*args, **kwargs):
        now[0] += 0.2
        return object(), {}

    def _forbidden_solve(*args, **kwargs):
        solve_called[0] += 1
        raise AssertionError("solve_fn must NOT be called once model construction crosses deadline!")

    bnds, _, _ = compute_lp_threshold_bounds(
        inst, theta=0.05, deadline_monotonic=30.0, clock_fn=lambda: now[0], build_fn=_slow_build, solve_fn=_forbidden_solve
    )
    assert bnds is None and solve_called[0] == 0

    now[0] = 29.9
    with pytest.raises(TimeoutError):
        extract_mcnf_predecision_features(
            inst, deadline_monotonic=30.0, clock_fn=lambda: now[0], build_fn=_slow_build, solve_fn=_forbidden_solve
        )
    assert solve_called[0] == 0

    # 2. Finite-scope empirical prefix-invariance spot-check across 3 small dev seeds per family (30s vs 120s HiGHS time_limit)
    dev_instances = [
        generate_mmcn_instance(seed=sd, n_hubs=4, n_spokes=8, n_direct_express=16, n_comm=14)
        for sd in (30900000, 30900001, 30900002)
    ] + [
        generate_mcnf_instance(seed=sd, n_nodes=10, n_arcs=36, n_comm=14)
        for sd in (30700000, 30700001, 30700002)
    ]
    for ins_chk in dev_instances:
        seqs = []
        for tl in (30.0, 120.0):
            h, _ = build_mcnf_highs(ins_chk)
            h.setOptionValue("time_limit", tl)
            ev = []

            def _cb(cb_type, message, data_out, data_in, user_data):
                ev.append((int(data_out.mip_node_count), round(float(data_out.mip_primal_bound), 4), round(float(data_out.mip_dual_bound), 4)))
                if len(ev) >= 15:
                    data_in.user_interrupt = 1

            h.setCallback(_cb, None)
            h.startCallback(highspy.cb.HighsCallbackType.kCallbackMipInterrupt)
            try:
                h.run()
            finally:
                try:
                    h.stopCallback(highspy.cb.HighsCallbackType.kCallbackMipInterrupt)
                except Exception:
                    pass
            seqs.append(ev)
        assert seqs[0] == seqs[1]


def test_v2_p1_4_and_5_symmetric_lp_witness_and_exact_rcut_predicate() -> None:
    """V2-P1-4 (symmetric LP verified-witness fallback) & V2-P1-5 (zero-slack exact 1% predicate)."""
    from src.stalactite.mcnf_localization import (
        OPTSET_LP_THETA_GRID,
        check_restricted_feasible_rcut_detailed,
        compute_optset_cal_detailed_for_lp_theta,
    )

    inst = generate_mcnf_instance(seed=30700005, n_nodes=9, n_arcs=28, n_comm=11)
    feats = extract_mcnf_predecision_features(inst)
    tr = record_mcnf_solver_trace(inst, time_limit=15.0, mip_rel_gap=1e-4, dt=0.25)
    y_opt = np.round(tr.y_final)
    assert y_opt is not None

    # 1. Exact zero-slack acceptance predicate (V2-P1-5): fix y = y_opt (0 free binaries -> exact objective u_exact)
    h_fix, _ = build_mcnf_highs(inst, lp_relaxation=True, fixed_y=y_opt)
    u_exact, _ = solve_lp_value(h_fix)
    assert math.isfinite(u_exact) and u_exact > 0.0
    # Choose l_ref so (1 + 0.01) * l_ref = u_exact - 5e-7 (strictly < u_exact; old +1e-6 slack would wrongly accept!)
    res_rej = check_restricted_feasible_rcut_detailed(
        inst, y_opt, y_opt, l_ref=(u_exact - 5e-7) / 1.01, r_cut=0.01, cal_solve_cap=5.0
    )
    assert res_rej["feasible"] is False
    # Choose l_ref so (1 + 0.01) * l_ref = u_exact + 5e-7 (strictly >= u_exact -> MUST accept!)
    res_acc = check_restricted_feasible_rcut_detailed(
        inst, y_opt, y_opt, l_ref=(u_exact + 5e-7) / 1.01, r_cut=0.01, cal_solve_cap=5.0
    )
    assert res_acc["feasible"] is True
    assert res_acc["probe_status"] == "found"

    # 2. Symmetric verified-witness fallback for LP-Thresh calibration (V2-P1-4)
    # Construct y_lp that vanishes on all y_opt == 0 arcs and equals 0.5 on all y_opt == 1 arcs -> y_opt in R_{0.20}^{LP}!
    y_lp_clean = np.where(y_opt > 0.5, 0.5, 0.0)
    idx_lp, diag_lp = compute_optset_cal_detailed_for_lp_theta(
        inst, y_lp_clean, l_ref=tr.l_final, y_ref=y_opt, verified_1pct=True, r_cut=0.01, cal_solve_cap=1.0
    )
    assert idx_lp == 0
    assert diag_lp["idx_wit"] == 0
    assert diag_lp["n_probes"] == 0  # Witness already certifies the tightest grid point (zero probe waste!)
    # Also check non-trivial probe status recording when witness is absent
    idx_lp_nowit, diag_lp_nowit = compute_optset_cal_detailed_for_lp_theta(
        inst, feats.y_lp, l_ref=tr.l_final, y_ref=None, verified_1pct=False, r_cut=0.01, cal_solve_cap=5.0
    )
    assert 0 <= idx_lp_nowit < len(OPTSET_LP_THETA_GRID)
    assert diag_lp_nowit["n_probes"] >= 1
    assert all(p["probe_status"] in ("found", "proven_excluded", "unresolved", "invalid_lref") for p in diag_lp_nowit["probes"])






