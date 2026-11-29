"""Round-5 Wave 1A Deterministic Unit Tests: P1-A, P1-B, P1-C Core Contracts.

Covers EVERY GPT-6 Pro Round-4 §2 P1-A, P1-B, P1-C defect and regression guard:
1. P1-A: Strictly universal monotonicity A_bar(q) = A_raw(q) U N for BOTH
   MixedBoxCutDomain and BinaryAggregateCutDomain (Counterexample 1: p=(0.4, 0.6),
   q: 0.30 -> 0.45; Counterexample 2: p=0.5 + 4e-13, q: 0.30 -> 0.499999999999;
   pair/total integer interval union-hull near-tie stress test; raw conformal
   sublevel preservation A_raw(q) <= A_bar(q); zero relax_coord_to_full overrides
   in production runners; MonotoneRegionTracker & is_superset_domain dispatch for
   BinaryAggregateCutDomain <-> FullDomainCut).
2. P1-B: Per-run actual certificate delivery telemetry in solve_milp_with_discovery
   (r_cut=0.01, r_target=0.02 -> stat_gap_threshold=1/102), evaluate_run_certificate_delivery,
   GPT-6 Pro exact counterexample (status="time_limit", U_R=100, L_R=50, actual_gap=0.5,
   configured mip_rel_gap=1e-4 -> delivered_stat=False, NO finite N_BE_stat_quality),
   early-crossing time_limit positive case (U_R <= (1.02/1.01)*L_R at t_cert <= tau ->
   delivered_stat=True), N_BE_R per-target identical domain_signature gate, and
   N_BE_global actual delivered global cert + tau censoring.
3. P1-C: True end-to-end absolute deadline D = t_0 + tau with post-build/post-warmstart
   pre-h.run() budget deduction and clean skip when rem <= 0.005 (both LPComp and MILP),
   post-deadline incumbent & certificate censoring while full observed_wall_sec is
   recorded, and single arm-start deadline_monotonic + dual clock separation
   (observed_wall_sec vs accounted_standalone_sec) in run_tracka_ya_trial.py.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path
import time
from typing import Any, Dict, List
from unittest.mock import patch

import highspy
import numpy as np
import pytest

from experiments.run_phase1a_tracka_cluster import (
    compute_service_separated_breakeven_for_cell,
    evaluate_run_certificate_delivery,
)
from experiments.run_tracka_ya_trial import (
    _run_fresh_cut_only_arm,
    _run_online_cold_arm,
    _run_qy_lpcomp_arm,
)
from src.benchmarks.track_a_2sp_cflp import build_structured_context
from src.benchmarks.track_a_phase1a_adapter import (
    SharedCRNProposalStream,
    instantiate_phase1a_instance,
    solve_fixed_y_lp_completion,
    solve_milp_with_discovery,
)
from src.core.interfaces import (
    SampleResult,
    SamplingSemantics,
    StructuredContext,
)
from src.stalactite.calibration import (
    compute_combined_stat_quality_gap,
    derive_public_facility_pairs,
    required_eps_r_for_stat_quality,
)
from src.stalactite.explicit_cuts import (
    BinaryAggregateCutDomain,
    FullDomainCut,
    MixedBoxCutDomain,
)
from src.stalactite.monotone_relaxation import (
    MonotoneRegionTracker,
    is_superset_domain,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_binary_ctx(d_bin: int, name: str = "bin_ctx") -> StructuredContext:
    return StructuredContext(
        instance_id=name,
        global_features=np.zeros(1, dtype=np.float64),
        item_features=np.zeros((d_bin, 1), dtype=np.float64),
        variable_types=np.array(["bin"] * d_bin, dtype=object),
        bounds=(np.zeros(d_bin, dtype=np.float64), np.ones(d_bin, dtype=np.float64)),
    )


def _make_mixed_ctx(d_bin: int, d_cont: int, name: str = "mix_ctx") -> StructuredContext:
    vtypes = np.array(["bin"] * d_bin + ["cont"] * d_cont, dtype=object)
    lb = np.concatenate([np.zeros(d_bin), np.full(d_cont, -1.0)])
    ub = np.concatenate([np.ones(d_bin), np.full(d_cont, 2.0)])
    return StructuredContext(
        instance_id=name,
        global_features=np.zeros(1, dtype=np.float64),
        item_features=np.zeros((d_bin + d_cont, 1), dtype=np.float64),
        variable_types=vtypes,
        bounds=(lb, ub),
    )


def _make_tiny_cflp(seed: int = 50100) -> Any:
    spec = {
        "stage1_index": 0,
        "role": "tiny_r5",
        "role_index": 0,
        "family_id": "F_mixed",
        "instance_id": f"r5_tiny_{seed}",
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
    return instantiate_phase1a_instance(spec)


# ---------------------------------------------------------------------------
# P1-A: Strictly Universal Monotonicity, Production Wiring & Tracker Dispatch
# ---------------------------------------------------------------------------

def test_p1a_counterexample1_p_0p4_0p6_monotone_union_both_domains() -> None:
    """GPT-6 Pro §2 P1-A Counterexample 1: p=(0.4, 0.6), q: 0.30 -> 0.45."""
    ctx_b = _make_binary_ctx(2, "ce1_bin")
    ctx_m = _make_mixed_ctx(2, 1, "ce1_mix")
    probs = np.array([0.4, 0.6], dtype=np.float64)
    mu_c = np.array([0.5], dtype=np.float64)
    sig_c = np.array([0.2], dtype=np.float64)
    all_bin_pts = [np.array([float(a), float(b)]) for a in (0, 1) for b in (0, 1)]

    # Verify default fallback is strictly monotone_nearest_union on both classes
    dom_ba_default = BinaryAggregateCutDomain(
        ctx_b, q_hat=0.30, q_prob_bin=probs, pairs=[(0, 1)], include_total=True
    )
    dom_mb_default = MixedBoxCutDomain(
        ctx_m, q_hat=0.30, q_prob_bin=probs, mu_cont=mu_c, sigma_cont=sig_c
    )
    assert dom_ba_default.empty_binary_fallback == "monotone_nearest_union"
    assert dom_mb_default.empty_binary_fallback == "monotone_nearest_union"

    for strat in ("monotone_nearest_union", "relax_to_nearest_or_full", "relax_to_nearest"):
        qs = [0.0, 0.10, 0.30, 0.45, 0.65, 1.05, math.inf]
        prev_ba_pts = set()
        prev_ba_dom = None
        prev_mb_dom = None
        for qv in qs:
            dom_ba = BinaryAggregateCutDomain(
                ctx_b,
                q_hat=qv,
                q_prob_bin=probs,
                pairs=[(0, 1)],
                include_total=True,
                s_ind=1.0,
                s_pair=1.0,
                s_total=1.0,
                empty_binary_fallback=strat,
            )
            dom_mb = MixedBoxCutDomain(
                ctx_m,
                q_hat=qv,
                q_prob_bin=probs,
                mu_cont=mu_c,
                sigma_cont=sig_c,
                a_b=1.0,
                a_c=1.0,
                empty_binary_fallback=strat,
            )
            # Raw conformal sublevel ALWAYS contained in A_bar(q)
            for j in (0, 1):
                assert set(dom_ba.raw_binary_allowed_sets[j]).issubset(
                    set(dom_ba.binary_allowed_sets[j])
                )
                assert set(dom_mb.raw_binary_allowed_sets[j]).issubset(
                    set(dom_mb.binary_allowed_sets[j])
                )
            curr_pts = {tuple(pt.tolist()) for pt in all_bin_pts if dom_ba.contains(pt)}
            assert prev_ba_pts.issubset(curr_pts), f"{strat} shrunk at q={qv}"
            if prev_ba_dom is not None:
                assert dom_ba.is_superset_of(prev_ba_dom)
                assert is_superset_domain(dom_ba, prev_ba_dom)
            if prev_mb_dom is not None:
                assert is_superset_domain(dom_mb, prev_mb_dom)
            prev_ba_pts = curr_pts
            prev_ba_dom = dom_ba
            prev_mb_dom = dom_mb

        # At q=0.30 and q=0.45 specifically, (0,1) is retained and no point is dropped!
        d30 = BinaryAggregateCutDomain(
            ctx_b, q_hat=0.30, q_prob_bin=probs, pairs=[(0, 1)], include_total=True, empty_binary_fallback=strat
        )
        d45 = BinaryAggregateCutDomain(
            ctx_b, q_hat=0.45, q_prob_bin=probs, pairs=[(0, 1)], include_total=True, empty_binary_fallback=strat
        )
        pts30 = {tuple(pt.tolist()) for pt in all_bin_pts if d30.contains(pt)}
        pts45 = {tuple(pt.tolist()) for pt in all_bin_pts if d45.contains(pt)}
        assert pts30 == {(0.0, 1.0)}
        assert pts45 == {(0.0, 1.0)}
        assert pts30.issubset(pts45)


def test_p1a_counterexample2_near_tie_0p5_plus_4e13_monotone_union() -> None:
    """GPT-6 Pro §2 P1-A Counterexample 2: p = 0.5 + 4e-13, q: 0.30 -> 0.499999999999."""
    p_near = np.array([0.5 + 4e-13], dtype=np.float64)
    ctx_b = _make_binary_ctx(1, "ce2_bin")
    ctx_m = _make_mixed_ctx(1, 1, "ce2_mix")
    mu_c = np.array([0.5], dtype=np.float64)
    sig_c = np.array([0.5], dtype=np.float64)

    for strat in ("monotone_nearest_union", "relax_to_nearest_or_full", "relax_to_nearest"):
        # BinaryAggregateCutDomain
        ba_30 = BinaryAggregateCutDomain(
            ctx_b, q_hat=0.30, q_prob_bin=p_near, empty_binary_fallback=strat
        )
        ba_499 = BinaryAggregateCutDomain(
            ctx_b, q_hat=0.499999999999, q_prob_bin=p_near, empty_binary_fallback=strat
        )
        ba_60 = BinaryAggregateCutDomain(
            ctx_b, q_hat=0.60, q_prob_bin=p_near, empty_binary_fallback=strat
        )
        # Confirm raw_binary_allowed_sets hits the exact near-tie transition [] -> [1]
        assert ba_30.raw_binary_allowed_sets[0] == []
        assert ba_499.raw_binary_allowed_sets[0] == [1]
        # Union-closure rule keeps fixed N={0,1} at BOTH q=0.30 and q=0.499999999999!
        assert ba_30.binary_allowed_sets[0] == [0, 1]
        assert ba_499.binary_allowed_sets[0] == [0, 1]
        assert ba_60.binary_allowed_sets[0] == [0, 1]
        assert ba_499.is_superset_of(ba_30)
        assert ba_60.is_superset_of(ba_499)

        # MixedBoxCutDomain
        mb_30 = MixedBoxCutDomain(
            ctx_m, q_hat=0.30, q_prob_bin=p_near, mu_cont=mu_c, sigma_cont=sig_c, empty_binary_fallback=strat
        )
        mb_499 = MixedBoxCutDomain(
            ctx_m,
            q_hat=0.499999999999,
            q_prob_bin=p_near,
            mu_cont=mu_c,
            sigma_cont=sig_c,
            empty_binary_fallback=strat,
        )
        assert mb_30.raw_binary_allowed_sets[0] == []
        assert mb_499.raw_binary_allowed_sets[0] == [1]
        assert mb_30.binary_allowed_sets[0] == [0, 1]
        assert mb_499.binary_allowed_sets[0] == [0, 1]
        assert is_superset_domain(mb_499, mb_30)


def test_p1a_pair_total_union_hull_near_tie_and_universal_stress() -> None:
    """Verify pair/total union-hull monotonicity on near-ties and random sweeps + raw inclusion."""
    ctx = _make_binary_ctx(4, "pair_total_union")
    # Pair (0,1) has mu_p = 0.5 + 4e-13; Pair (2,3) has mu_p = 1.5 - 4e-13; total mu_T = 2.0
    probs_tie = np.array([0.25 + 2e-13, 0.25 + 2e-13, 0.75 - 2e-13, 0.75 - 2e-13], dtype=np.float64)
    pairs = [(0, 1), (2, 3)]
    q_grid = [
        0.0,
        0.10,
        0.30,
        0.4999999985,
        0.499999999999,
        0.50,
        0.5000000015,
        0.75,
        1.0,
        1.5,
        2.5,
        math.inf,
    ]
    all_vecs = [np.asarray(bits, dtype=np.float64) for bits in itertools.product((0, 1), repeat=4)]

    prev_pts = set()
    prev_dom = None
    for qv in q_grid:
        dom = BinaryAggregateCutDomain(
            ctx,
            q_hat=qv,
            q_prob_bin=probs_tie,
            pairs=pairs,
            include_total=True,
            s_ind=1.0,
            s_pair=1.0,
            s_total=1.0,
        )
        # Verify raw conformal sublevel {y : S_YA(y) <= q} is ALWAYS contained in dom!
        for v in all_vecs:
            if dom.evaluate_score(v) <= qv + 1e-12:
                assert dom.contains(v), f"Raw conformal point {v} dropped at q={qv}!"
        curr_pts = {tuple(v.tolist()) for v in all_vecs if dom.contains(v)}
        assert prev_pts.issubset(curr_pts), f"Monotonicity violated at q={qv}"
        if prev_dom is not None:
            assert dom.is_superset_of(prev_dom)
            assert is_superset_domain(dom, prev_dom)
        prev_pts = curr_pts
        prev_dom = dom
    assert len(prev_pts) == 16
    assert prev_dom is not None
    assert prev_dom.domain_signature_hash() == FullDomainCut(ctx).domain_signature_hash()

    # Stress-test 25 deterministic random probability vectors (incl. near-ties & extremes)
    rng = np.random.default_rng(20261129)
    ctx_m = _make_mixed_ctx(4, 2, "stress_mix")
    for trial in range(25):
        p_rand = rng.uniform(0.0, 1.0, size=4)
        if trial % 5 == 0:
            p_rand[0] = 0.5 + 3e-13
            p_rand[1] = 0.5 - 3e-13
        mu_c = rng.uniform(-3.0, 4.0, size=2)  # Intentionally includes out-of-bounds centers!
        sig_c = rng.uniform(0.05, 0.5, size=2)
        s_ind, s_pair, s_total = rng.uniform(0.3, 1.8, size=3)

        prev_ba = None
        prev_mb = None
        for qv in (0.0, 0.05, 0.25, 0.499999999, 0.500000001, 0.9, 2.0, math.inf):
            d_ba = BinaryAggregateCutDomain(
                ctx,
                q_hat=qv,
                q_prob_bin=p_rand,
                pairs=pairs,
                include_total=True,
                s_ind=float(s_ind),
                s_pair=float(s_pair),
                s_total=float(s_total),
            )
            d_mb = MixedBoxCutDomain(
                ctx_m,
                q_hat=qv,
                q_prob_bin=p_rand,
                mu_cont=mu_c,
                sigma_cont=sig_c,
                a_b=float(s_ind),
                a_c=float(s_total),
            )
            for v in all_vecs:
                if d_ba.evaluate_score(v) <= qv + 1e-12:
                    assert d_ba.contains(v)
            if prev_ba is not None:
                assert d_ba.is_superset_of(prev_ba)
                assert is_superset_domain(d_ba, prev_ba)
            if prev_mb is not None:
                assert is_superset_domain(d_mb, prev_mb)
            prev_ba = d_ba
            prev_mb = d_mb


def test_p1a_production_runners_use_monotone_strategy_no_relax_coord_override() -> None:
    """Ensure ZERO 'relax_coord_to_full' overrides remain in production Track A runners."""
    for rel in (
        "experiments/run_tracka_ya_trial.py",
        "experiments/run_phase1a_tracka_cluster.py",
    ):
        src_text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "relax_coord_to_full" not in src_text, (
            f"Found forbidden 'relax_coord_to_full' override in production runner {rel}!"
        )


def test_p1a_monotone_relaxation_tracker_binary_aggregate_dispatch() -> None:
    """Verify is_superset_domain, _seed_characteristic_anchors & widen_threshold for BinaryAggregateCutDomain."""
    ctx = _make_mixed_ctx(4, 2, "ba_tracker_ctx")
    probs = np.array([0.4, 0.6, 0.85, 0.15], dtype=np.float64)
    pairs = [(0, 1), (2, 3)]

    dom_30 = BinaryAggregateCutDomain(
        ctx, q_hat=0.30, q_prob_bin=probs, pairs=pairs, include_total=True
    )
    dom_70 = dom_30.rebuild_with_q_hat(0.70)
    dom_inf = dom_30.rebuild_with_q_hat(math.inf)
    full_dom = FullDomainCut(ctx)

    # is_superset_domain handles BinaryAggregateCutDomain <-> BinaryAggregateCutDomain & FullDomainCut both ways
    assert is_superset_domain(dom_70, dom_30) is True
    assert is_superset_domain(dom_30, dom_70) is False
    assert is_superset_domain(full_dom, dom_30) is True
    assert is_superset_domain(dom_inf, full_dom) is True
    assert is_superset_domain(dom_30, full_dom) is False

    # MonotoneRegionTracker seeds anchors and widens cleanly through widen_threshold
    tracker = MonotoneRegionTracker(initial_domain=dom_30, initial_q_hat=0.30)
    assert len(tracker.anchor_witnesses) >= 1
    assert all(dom_30.contains(a, tol=1e-9) for a in tracker.anchor_witnesses)

    # Reject shrinking threshold
    with pytest.raises(ValueError, match="Cannot shrink q_hat"):
        tracker.widen_threshold(0.20)

    # Reject drifted-center BinaryAggregateCutDomain that drops covered points
    drifted = BinaryAggregateCutDomain(
        ctx,
        q_hat=0.30,
        q_prob_bin=np.array([0.95, 0.05, 0.05, 0.95], dtype=np.float64),
        pairs=pairs,
        include_total=True,
    )
    with pytest.raises(ValueError, match="Monotone invariant violated"):
        tracker.expand_to_domain(drifted, new_q_hat=0.30)

    # Monotone threshold widening + +inf fallback to FullDomainCut
    d1 = tracker.widen_threshold(0.45, reason="epoch1_probe_widen")
    assert isinstance(d1, BinaryAggregateCutDomain)
    d2 = tracker.widen_threshold(0.85, reason="epoch2_widen")
    assert isinstance(d2, BinaryAggregateCutDomain)
    d3 = tracker.widen_threshold(math.inf, reason="full_domain_fallback")
    assert isinstance(d3, FullDomainCut)
    assert tracker.expansion_count == 3
    assert tracker.extra_delta_cut_spent == 0.0
    assert all(d3.contains(a, tol=1e-9) for a in tracker.anchor_witnesses)


# ---------------------------------------------------------------------------
# P1-B: Per-Run Actual Certificate Delivery & Eligibility Gates
# ---------------------------------------------------------------------------

def test_p1b_solve_milp_certificate_telemetry_restricted_vs_global() -> None:
    """Verify solve_milp_with_discovery tracks t_cert_stat_target, t_cert_global_2pct & bound_scope."""
    inst = _make_tiny_cflp(50200)
    ctx = build_structured_context(inst)

    # Global solve with r_cut=0.01, r_target=0.02
    g_rec, g_tel = solve_milp_with_discovery(
        inst,
        time_limit=10.0,
        mip_rel_gap=1e-4,
        random_seed=3,
        is_restricted_domain=False,
        r_cut=0.01,
        r_target=0.02,
        region_epoch=0,
    )
    assert g_rec.status == "optimal"
    assert g_tel["bound_scope"] == "global"
    assert g_tel["region_epoch"] == 0
    assert g_tel["delivered_global_2pct_within_deadline"] is True
    assert g_tel["delivered_stat_within_deadline"] is True
    assert math.isfinite(g_tel["t_cert_global_2pct"])
    assert math.isfinite(g_tel["t_cert_stat_target"])
    assert g_tel["t_cert_global_2pct"] <= g_tel["observed_wall_sec"] + 1e-6
    assert g_tel["actual_gap"] <= 1e-3
    assert math.isfinite(g_tel["achieved_primal_U"])
    assert math.isfinite(g_tel["achieved_dual_L"])

    # Restricted solve: MUST have bound_scope="restricted_epoch", stat_gap_threshold=1/102, NO global cert!
    y_opt = np.round(g_rec.primal_solution[: inst.n_fac])
    pairs = derive_public_facility_pairs(facility_coords=inst.facility_coords)
    dom_ya = BinaryAggregateCutDomain(
        ctx,
        q_hat=0.35,
        q_prob_bin=np.clip(0.8 * y_opt + 0.1, 0.05, 0.95),
        pairs=pairs,
        include_total=True,
        s_ind=1.0,
        s_pair=1.0,
        s_total=1.0,
    )
    r_rec, r_tel = solve_milp_with_discovery(
        inst,
        time_limit=10.0,
        mip_rel_gap=1e-4,
        random_seed=3,
        cut_constraints=dom_ya,
        is_restricted_domain=True,
        r_cut=0.01,
        r_target=0.02,
        region_epoch=2,
    )
    assert r_rec.status == "optimal"
    assert r_tel["bound_scope"] == "restricted_epoch"
    assert r_tel["region_epoch"] == 2
    assert r_tel["stat_gap_threshold"] == pytest.approx(1.0 / 102.0, abs=1e-12)
    assert r_tel["delivered_stat_within_deadline"] is True
    assert math.isfinite(r_tel["t_cert_stat_target"])
    assert r_tel["t_cert_stat_target"] <= r_tel["observed_wall_sec"] + 1e-6
    # Restricted solve MUST NEVER deliver a global 2% certificate!
    assert r_tel["delivered_global_2pct_within_deadline"] is False
    assert math.isinf(r_tel["t_cert_global_2pct"])


def test_p1b_gpt6pro_counterexample_u100_l50_rejected_and_early_time_limit_cert_accepted() -> None:
    """Reproduce GPT-6 Pro §2 P1-B U_R=100, L_R=50 counterexample + positive early-cert time_limit case."""
    # 1) Exact GPT-6 Pro counterexample: configured mip_rel_gap=1e-4, but actual U_R=100, L_R=50 (gap=0.5)!
    bad_run = {
        "status": "time_limit",
        "is_restricted_domain": True,
        "bound_scope": "restricted_epoch",
        "domain_signature_hash": "sig_R_adapt",
        "solver_subject_hash": "subj_abc",
        "solver_in_R": True,
        "achieved_primal_U": 100.0,
        "achieved_dual_L": 50.0,
        "actual_gap": 0.5,
        "configured_mip_rel_gap": 1e-4,
        "total_wall_sec": 15.0,
        "T_K_2pct": 6.0,
    }
    ev_bad_legacy = evaluate_run_certificate_delivery(
        bad_run,
        time_limit=30.0,
        r_cut=0.02,
        r_target=compute_combined_stat_quality_gap(0.02, 1e-4),
    )
    assert ev_bad_legacy["delivered_stat"] is False
    assert ev_bad_legacy["actual_gap"] == pytest.approx(0.5)
    assert math.isinf(ev_bad_legacy["t_cert_stat"])
    assert ev_bad_legacy["t_cert_stat_censored"] == pytest.approx(30.0)
    assert ev_bad_legacy["stat_reason"] == "actual_gap_exceeds_stat_threshold"

    ev_bad_r5 = evaluate_run_certificate_delivery(
        bad_run, time_limit=30.0, r_cut=0.01, r_target=0.02
    )
    assert ev_bad_r5["delivered_stat"] is False

    # Feed exact counterexample into compute_service_separated_breakeven_for_cell -> NO finite N_BE_stat_quality!
    recs_bad = [
        {
            "arms": {
                "Target-Only": {
                    "status": "optimal",
                    "is_restricted_domain": False,
                    "achieved_primal_U": 100.0,
                    "achieved_dual_L": 100.0,
                    "total_wall_sec": 25.0,
                    "T_K_2pct": 12.0,
                    "T_cert_2pct": 15.0,
                },
                "Cut-Only-AdaptiveHybrid": dict(bad_run),
            }
        }
        for _ in range(4)
    ]
    arms_cell_common = {
        "Target-Only": {
            "validity_kind": "deterministic",
            "hit_K_2pct_rate": 1.0,
            "rel_gap_to_L_ref": {"median": 0.0},
            "is_restricted_domain_rate": 0.0,
        },
        "Cut-Only-AdaptiveHybrid": {
            "validity_kind": "finite_sample",
            "hit_K_2pct_rate": 1.0,
            "K_2pct_retained_rate": 1.0,
            "K_2pct_retained_in_R_rate": 1.0,
            "rel_gap_to_L_ref": {"median": 0.005},
            "is_restricted_domain_rate": 1.0,
        },
    }
    s2_mock = {
        "offline_costs": {
            "offline_archive_train_sec": 50.0,
            "offline_archive_total_sec": 80.0,
            "offline_fit_sec_by_arm_family": {
                "Cut-Only": 1.0,
                "Bi-Pruner-L2N": 2.0,
                "FullDom-WarmStart-L2N": 2.0,
            },
            "witness_sec_by_mode": {"pool_only": 1.0, "quantile_adaptive_hybrid": 4.0},
        }
    }
    be_bad = compute_service_separated_breakeven_for_cell(
        cell_key="ID_primary_M120",
        slice_id="ID_primary",
        recs=recs_bad,
        arms_cell=arms_cell_common,
        s2_rec=s2_mock,
        time_limit=30.0,
        mip_rel_gap=1e-4,
        delta_cut=0.05,
        r_cut=0.02,
    )
    stat_bad = be_bad["Cut-Only-AdaptiveHybrid"]["N_BE_stat_quality"]
    assert stat_bad["stat_delivery_rate"] == 0.0
    assert stat_bad["vs_cold_T_cert_2pct_full_archive"]["N_BE"] == "Not dom."
    assert stat_bad["vs_cold_T_cert_2pct_excl_archive"]["N_BE"] == "Not dom."
    assert stat_bad["vs_cold_full_wall_full_archive_reference_only"]["N_BE"] == "Not dom."
    assert (
        stat_bad["vs_cold_T_cert_2pct_full_archive"]["reason"]
        == "stat_quality_certificate_not_delivered"
    )

    # 2) Positive time_limit case: already crossed U_R <= (1.02/1.01)*L_R at t_cert=4.2 <= tau=30!
    early_tl_run = {
        "status": "time_limit",
        "is_restricted_domain": True,
        "bound_scope": "restricted_epoch",
        "domain_signature_hash": "sig_R_adapt",
        "solver_subject_hash": "subj_ok",
        "solver_in_R": True,
        "achieved_primal_U": 100.5,
        "achieved_dual_L": 100.0,  # 100.5 <= (1.02/1.01)*100.0 = 100.9901, gap=0.004975 <= 1/102
        "t_cert_stat_target": 4.2,
        "total_wall_sec": 30.02,
        "observed_wall_sec": 30.02,
        "T_K_2pct": 3.5,
    }
    ev_early = evaluate_run_certificate_delivery(
        early_tl_run,
        time_limit=30.0,
        r_cut=0.01,
        r_target=0.02,
        expected_domain_signature="sig_R_adapt",
    )
    assert ev_early["delivered_stat"] is True
    assert ev_early["t_cert_stat"] == pytest.approx(4.2)
    assert ev_early["stat_cert_time_kind"] == "exact_crossing"

    # Domain mismatch or out-of-R solver incumbent MUST reject!
    ev_dom_mismatch = evaluate_run_certificate_delivery(
        early_tl_run,
        time_limit=30.0,
        r_cut=0.01,
        r_target=0.02,
        expected_domain_signature="sig_R_OTHER",
    )
    assert ev_dom_mismatch["delivered_stat"] is False
    ev_out_r = evaluate_run_certificate_delivery(
        {**early_tl_run, "solver_in_R": False}, time_limit=30.0, r_cut=0.01, r_target=0.02
    )
    assert ev_out_r["delivered_stat"] is False

    # Missing crossing timestamp + valid final bounds within tau -> final_termination_upper_bound
    no_cross_in_budget = {
        "status": "optimal",
        "is_restricted_domain": True,
        "bound_scope": "restricted_epoch",
        "solver_in_R": True,
        "achieved_primal_U": 100.5,
        "achieved_dual_L": 100.0,
        "total_wall_sec": 9.0,
    }
    ev_ub = evaluate_run_certificate_delivery(
        no_cross_in_budget, time_limit=30.0, r_cut=0.01, r_target=0.02
    )
    assert ev_ub["delivered_stat"] is True
    assert ev_ub["t_cert_stat"] == pytest.approx(9.0)
    assert ev_ub["stat_cert_time_kind"] == "final_termination_upper_bound"

    # In compute_service_separated_breakeven_for_cell with r_cut=0.01, r_target=0.02,
    # early_tl_run earns FINITE N_BE_stat_quality using actual 4.2s vs Cold 15.0s!
    recs_good = [
        {
            "arms": {
                "Target-Only": recs_bad[0]["arms"]["Target-Only"],
                "Cut-Only-AdaptiveHybrid": dict(early_tl_run),
            }
        }
        for _ in range(4)
    ]
    be_good = compute_service_separated_breakeven_for_cell(
        cell_key="ID_primary_M120",
        slice_id="ID_primary",
        recs=recs_good,
        arms_cell=arms_cell_common,
        s2_rec=s2_mock,
        time_limit=30.0,
        mip_rel_gap=1e-4,
        delta_cut=0.05,
        r_cut=0.01,
        r_target=0.02,
    )
    stat_good = be_good["Cut-Only-AdaptiveHybrid"]["N_BE_stat_quality"]
    assert stat_good["stat_delivery_rate"] == pytest.approx(1.0)
    assert stat_good["eps_R"] == pytest.approx(required_eps_r_for_stat_quality(0.02, 0.01))
    # Offline full cost = 80 + 1 + 4 = 85; savings = 15.0 - 4.2 = 10.8 -> ceil(85 / 10.8) = 8
    assert stat_good["vs_cold_T_cert_2pct_full_archive"]["N_BE"] == 8


def test_p1b_nbe_r_domain_signature_gate_and_nbe_global_delivery_censoring() -> None:
    """Verify N_BE_R rejects differing domains and N_BE_global requires actual global cert + censors."""
    s2_mock = {
        "offline_costs": {
            "offline_archive_train_sec": 50.0,
            "offline_archive_total_sec": 80.0,
            "offline_fit_sec_by_arm_family": {
                "Cut-Only": 1.0,
                "Bi-Pruner-L2N": 3.0,
                "FullDom-WarmStart-L2N": 2.0,
            },
            "witness_sec_by_mode": {"pool_only": 1.0, "quantile_adaptive_hybrid": 4.0},
        }
    }
    recs = []
    for idx in range(4):
        sig_adapt = f"sig_adapt_{idx}"
        sig_pool = f"sig_pool_{idx}" if idx == 2 else sig_adapt  # Differs on target 2!
        # FullDom delivers global 2% cert on 2/4 targets (4.0s), fails on 2/4 (time_limit U=100,L=50 -> censored at 30s)
        fd_rec = (
            {
                "status": "optimal",
                "is_restricted_domain": False,
                "achieved_primal_U": 100.0,
                "achieved_dual_L": 100.0,
                "total_wall_sec": 8.0,
                "T_K_2pct": 2.0,
                "T_cert_2pct": 4.0,
            }
            if idx < 2
            else {
                "status": "time_limit",
                "is_restricted_domain": False,
                "achieved_primal_U": 100.0,
                "achieved_dual_L": 50.0,
                "total_wall_sec": 30.0,
                "T_K_2pct": 2.0,
                "T_cert_2pct": "+inf",
            }
        )
        recs.append(
            {
                "arms": {
                    "Target-Only": {
                        "status": "optimal",
                        "is_restricted_domain": False,
                        "achieved_primal_U": 100.0,
                        "achieved_dual_L": 100.0,
                        "total_wall_sec": 25.0,
                        "T_K_2pct": 10.0,
                        "T_cert_2pct": 20.0,
                    },
                    "Cut-Only-AdaptiveHybrid": {
                        "status": "optimal",
                        "is_restricted_domain": True,
                        "domain_signature_hash": sig_adapt,
                        "achieved_primal_U": 100.0,
                        "achieved_dual_L": 100.0,
                        "total_wall_sec": 12.0,
                        "T_K_2pct": 5.0,
                    },
                    "Cut-Only-Pool": {
                        "status": "optimal",
                        "is_restricted_domain": True,
                        "domain_signature_hash": sig_pool,
                        "achieved_primal_U": 100.0,
                        "achieved_dual_L": 100.0,
                        "total_wall_sec": 9.0,
                        "T_K_2pct": 4.0,
                    },
                    "Bi-Pruner-L2N": {
                        "status": "optimal",
                        "is_restricted_domain": True,
                        "domain_signature_hash": sig_adapt,  # Identical R on ALL 4 targets!
                        "achieved_primal_U": 100.0,
                        "achieved_dual_L": 100.0,
                        "total_wall_sec": 8.0,
                        "T_K_2pct": 2.0,
                    },
                    "FullDom-WarmStart-L2N": fd_rec,
                }
            }
        )
    arms_cell = {
        "Target-Only": {
            "validity_kind": "deterministic",
            "hit_K_2pct_rate": 1.0,
            "rel_gap_to_L_ref": {"median": 0.0},
            "is_restricted_domain_rate": 0.0,
        },
        "Cut-Only-AdaptiveHybrid": {
            "validity_kind": "finite_sample",
            "hit_K_2pct_rate": 1.0,
            "K_2pct_retained_rate": 1.0,
            "K_2pct_retained_in_R_rate": 1.0,
            "rel_gap_to_L_ref": {"median": 0.0},
            "is_restricted_domain_rate": 1.0,
        },
        "Cut-Only-Pool": {
            "validity_kind": "finite_sample",
            "hit_K_2pct_rate": 1.0,
            "K_2pct_retained_rate": 1.0,
            "K_2pct_retained_in_R_rate": 1.0,
            "rel_gap_to_L_ref": {"median": 0.0},
            "is_restricted_domain_rate": 1.0,
        },
        "Bi-Pruner-L2N": {
            "validity_kind": "finite_sample",
            "hit_K_2pct_rate": 1.0,
            "K_2pct_retained_rate": 1.0,
            "K_2pct_retained_in_R_rate": 1.0,
            "rel_gap_to_L_ref": {"median": 0.0},
            "is_restricted_domain_rate": 1.0,
        },
        "FullDom-WarmStart-L2N": {
            "validity_kind": "deterministic",
            "hit_K_2pct_rate": 1.0,
            "rel_gap_to_L_ref": {"median": 0.0},
            "is_restricted_domain_rate": 0.0,
        },
    }

    be = compute_service_separated_breakeven_for_cell(
        cell_key="ID_primary_M120",
        slice_id="ID_primary",
        recs=recs,
        arms_cell=arms_cell,
        s2_rec=s2_mock,
        time_limit=30.0,
        mip_rel_gap=1e-4,
        delta_cut=0.05,
        r_cut=0.01,
        r_target=0.02,
    )
    # 1) N_BE_R rejects Cut-Only-Pool (domain differs on target 2)
    r_pool = be["Cut-Only-Pool"]["N_BE_R"]
    assert r_pool["service_applicable"] is False
    assert r_pool["N_BE"] is None
    assert r_pool["reason"] == "different_restricted_domains_not_same_R_service"
    assert r_pool["n_targets_identical_domain_signature"] == 3

    # 2) N_BE_R accepts Bi-Pruner-L2N (identical domain_signature on 4/4 targets)
    r_bi = be["Bi-Pruner-L2N"]["N_BE_R"]
    assert r_bi["service_applicable"] is True
    assert r_bi["n_targets_identical_domain_signature"] == 4
    # Marginal offline = (3+4) - (1+4) = 2.0; savings = 12 - 8 = 4.0 -> N_BE = 1
    assert r_bi["marginal_over_cut_only"]["N_BE"] == 1

    # 3) N_BE_global censors undelivered runs at tau=30 and reports 0.5 delivery rate < Cold 1.0
    g_fd = be["FullDom-WarmStart-L2N"]["N_BE_global"]
    assert g_fd["global_cert_2pct_delivery_rate"] == pytest.approx(0.5)
    assert g_fd["comparator_global_cert_2pct_delivery_rate"] == pytest.approx(1.0)
    assert g_fd["global_opt_delivery_rate"] == pytest.approx(0.5)
    # Censored mean for FullDom cert2 = (4+4+30+30)/4 = 17.0 vs Cold 20.0 -> savings=3.0,
    # YET quality_dominates=False because delivery rate 0.5 < 1.0!
    assert g_fd["global_cert_2pct_full_archive"]["online_savings_sec"] == pytest.approx(3.0)
    assert g_fd["global_cert_2pct_full_archive"]["N_BE"] == "Not dom."
    assert g_fd["global_cert_2pct_full_archive"]["reason"] == "global_cert_2pct_rate_below_cold"
    assert g_fd["global_opt_wall_full_archive"]["N_BE"] == "Not dom."


# ---------------------------------------------------------------------------
# P1-C: End-to-End Absolute Deadline, Post-Deadline Censoring & Dual Clocks
# ---------------------------------------------------------------------------

def test_p1c_pre_run_budget_deduction_and_clean_skip_lp_and_milp() -> None:
    """Verify rem = deadline - now is computed AFTER build/warmstart & skips h.run() when <= 0.005."""
    inst = _make_tiny_cflp(50300)
    y_open = np.ones(inst.n_fac, dtype=np.float64)

    # 1) LPComp: deadline expires right after model build (before h.run()) -> h.run() NEVER called!
    real_pc = time.perf_counter
    base_t = real_pc()
    # Set deadline 0.05s from now, then advance simulated clock past deadline when addRows finishes
    lp_calls = {"add_rows_done": False}
    orig_add_rows = highspy.Highs.addRows

    def _add_rows_mark(self, *args, **kwargs):
        res = orig_add_rows(self, *args, **kwargs)
        lp_calls["add_rows_done"] = True
        return res

    def _fake_pc_lp():
        return (base_t + 0.20) if lp_calls["add_rows_done"] else (base_t + 0.001)

    with (
        patch.object(highspy.Highs, "addRows", _add_rows_mark),
        patch.object(highspy.Highs, "run", side_effect=AssertionError("LP h.run() must be skipped!")),
        patch("src.benchmarks.track_a_phase1a_adapter.time.perf_counter", side_effect=_fake_pc_lp),
    ):
        res_lp = solve_fixed_y_lp_completion(
            inst, y_open, deadline_monotonic=base_t + 0.05
        )
    assert res_lp["status_ok"] is False
    assert res_lp["status"] == "time_limit"
    assert res_lp["failure_reason"] == "deadline_exhausted_before_solve"
    assert res_lp["skipped_run_before_solve"] is True
    assert res_lp["solver_run_sec"] == 0.0
    assert res_lp["observed_wall_sec"] > 0.0

    # 2) LPComp: normal solve with build consuming 0.15s out of 1.0s budget -> time_limit passed to HiGHS <= 0.85s!
    lp_stage = {"built": False}
    orig_add_rows_2 = highspy.Highs.addRows

    def _add_rows_2(self, *args, **kwargs):
        res = orig_add_rows_2(self, *args, **kwargs)
        lp_stage["built"] = True
        return res

    def _fake_pc_lp_deduct():
        return (base_t + 0.15) if lp_stage["built"] else (base_t + 0.0)

    with (
        patch.object(highspy.Highs, "addRows", _add_rows_2),
        patch("src.benchmarks.track_a_phase1a_adapter.time.perf_counter", side_effect=_fake_pc_lp_deduct),
    ):
        res_lp_ok = solve_fixed_y_lp_completion(
            inst, y_open, time_limit=1.0, deadline_monotonic=base_t + 1.0
        )
    assert res_lp_ok["status_ok"] is True
    assert res_lp_ok["skipped_run_before_solve"] is False
    assert res_lp_ok["solver_time_limit_passed_sec"] == pytest.approx(0.85, abs=1e-6)

    # 3) MILP: deadline expires during build+warmstart prep -> MILP h.run() NEVER called!
    milp_stage = {"ws_set": False, "milp_run_called": False}
    orig_set_sol = highspy.Highs.setSolution
    orig_highs_run = highspy.Highs.run

    def _set_sol_mark(self, *args, **kwargs):
        res = orig_set_sol(self, *args, **kwargs)
        milp_stage["ws_set"] = True
        return res

    def _guarded_milp_run(self, *args, **kwargs):
        if milp_stage["ws_set"]:
            milp_stage["milp_run_called"] = True
            raise AssertionError("MILP h.run() must be skipped after deadline exhaustion!")
        return orig_highs_run(self, *args, **kwargs)

    def _fake_pc_milp_skip():
        return (base_t + 0.50) if milp_stage["ws_set"] else (base_t + 0.001)

    ws_vec = np.concatenate([y_open, np.zeros(inst.n_fac, dtype=np.float64)])
    with (
        patch.object(highspy.Highs, "setSolution", _set_sol_mark),
        patch.object(highspy.Highs, "run", _guarded_milp_run),
        patch("src.benchmarks.track_a_phase1a_adapter.time.perf_counter", side_effect=_fake_pc_milp_skip),
    ):
        rec_skip, tel_skip = solve_milp_with_discovery(
            inst,
            time_limit=1.0,
            warmstart_x=ws_vec,
            deadline_monotonic=base_t + 0.10,
        )
    assert milp_stage["ws_set"] is True
    assert milp_stage["milp_run_called"] is False
    assert rec_skip.status == "time_limit"
    assert tel_skip["failure_reason"] == "deadline_exhausted_before_solve"
    assert tel_skip["skipped_run_before_solve"] is True
    assert tel_skip["solver_run_sec"] == 0.0
    assert tel_skip["delivered_stat_within_deadline"] is False
    assert tel_skip["delivered_global_2pct_within_deadline"] is False
    assert tel_skip["observed_wall_sec"] > 0.0

    # 4) MILP: build+warmstart consumes 0.30s out of 5.0s deadline -> HiGHS receives time_limit=4.70s!
    milp_stage2 = {"ws_set": False}

    def _set_sol_mark2(self, *args, **kwargs):
        res = orig_set_sol(self, *args, **kwargs)
        milp_stage2["ws_set"] = True
        return res

    def _fake_pc_milp_deduct():
        return (base_t + 0.30) if milp_stage2["ws_set"] else (base_t + 0.0)

    with (
        patch.object(highspy.Highs, "setSolution", _set_sol_mark2),
        patch("src.benchmarks.track_a_phase1a_adapter.time.perf_counter", side_effect=_fake_pc_milp_deduct),
    ):
        rec_ok, tel_ok = solve_milp_with_discovery(
            inst,
            time_limit=5.0,
            warmstart_x=ws_vec,
            deadline_monotonic=base_t + 5.0,
        )
    assert rec_ok.status == "optimal"
    assert tel_ok["skipped_run_before_solve"] is False
    assert tel_ok["solver_time_limit_passed_sec"] == pytest.approx(4.70, abs=1e-6)


def test_p1c_post_deadline_incumbent_and_cert_censored_while_full_wall_recorded() -> None:
    """Incumbent or cert strictly AFTER deadline_monotonic MUST be censored, while observed_wall_sec records full wall."""
    inst = _make_tiny_cflp(50400)
    y_open = np.ones(inst.n_fac, dtype=np.float64)
    base_t = 1000.0
    deadline = base_t + 1.0  # D = 1001.0

    # 1) MILP: h.run() starts at 1000.1 (rem=0.9 > 0.005), runs, and every callback/termination is at 1001.25 > D!
    milp_state = {"in_run": False, "after_run": False}
    orig_run = highspy.Highs.run

    def _wrapped_run(self, *args, **kwargs):
        milp_state["in_run"] = True
        res = orig_run(self, *args, **kwargs)
        milp_state["after_run"] = True
        return res

    def _fake_pc_post():
        if milp_state["after_run"]:
            return base_t + 1.30  # Includes cleanup time strictly after deadline
        if milp_state["in_run"]:
            return base_t + 1.25  # Callback / finish strictly after deadline 1001.0!
        return base_t + 0.10

    with (
        patch.object(highspy.Highs, "run", _wrapped_run),
        patch("src.benchmarks.track_a_phase1a_adapter.time.perf_counter", side_effect=_fake_pc_post),
    ):
        rec, tel = solve_milp_with_discovery(
            inst,
            time_limit=1.0,
            deadline_monotonic=deadline,
            is_restricted_domain=False,
        )
    # R5-1: Even though HiGHS returned optimal after the deadline, NO in-budget hit, dual, optimal status, or cert is credited!
    assert rec.status == "time_limit"
    assert rec.primal_solution is None
    assert math.isinf(rec.primal_value)
    assert rec.dual_bound == -math.inf
    assert tel["terminated_within_deadline"] is False
    assert tel["primal_within_deadline"] is False
    assert tel["in_budget_proven_optimal"] is False
    assert tel["primal_t_available_monotonic"] is None
    assert tel["dual_t_available_monotonic"] is None
    assert tel["late_post_deadline_audit"] is not None
    assert tel["late_post_deadline_audit"]["status"] == "optimal"
    assert tel["incumbent_events"] == []
    assert tel["incumbent_pool"] == []
    assert math.isinf(tel["T_first_incumbent"])
    assert math.isinf(tel["t_cert_stat_target"])
    assert math.isinf(tel["t_cert_global_2pct"])
    assert tel["delivered_stat_within_deadline"] is False
    assert tel["delivered_global_2pct_within_deadline"] is False
    assert tel["post_deadline_events_censored_count"] >= 1
    # Full actual wall-clock including cleanup (1001.30 - 1000.10 = 1.20s) IS still recorded!
    assert tel["observed_wall_sec"] == pytest.approx(1.20, abs=1e-6)
    assert tel["total_wall_sec"] == pytest.approx(1.20, abs=1e-6)

    # 2) LPComp: finishes strictly after deadline -> censored (status_ok=False), full wall billed!
    lp_state = {"in_run": False, "after_run": False}

    def _wrapped_lp_run(self, *args, **kwargs):
        lp_state["in_run"] = True
        res = orig_run(self, *args, **kwargs)
        lp_state["after_run"] = True
        return res

    def _fake_pc_lp_post():
        if lp_state["after_run"]:
            return base_t + 1.15
        if lp_state["in_run"]:
            return base_t + 1.12
        return base_t + 0.05

    with (
        patch.object(highspy.Highs, "run", _wrapped_lp_run),
        patch("src.benchmarks.track_a_phase1a_adapter.time.perf_counter", side_effect=_fake_pc_lp_post),
    ):
        res_lp = solve_fixed_y_lp_completion(
            inst, y_open, time_limit=1.0, deadline_monotonic=deadline
        )
    assert res_lp["status_ok"] is False
    assert res_lp["failure_reason"] == "completed_after_deadline"
    assert res_lp["solution"] is None
    assert res_lp["completed_within_deadline"] is False
    assert res_lp["observed_wall_sec"] == pytest.approx(1.10, abs=1e-6)
    assert res_lp["cost_ledger"].wall_sec == pytest.approx(1.10, abs=1e-6)


class _DummyCachedModel:
    """Fast deterministic generator whose SampleResult claims standalone gen_sec=0.12s per draw."""

    def __init__(self, x_proto: np.ndarray, claimed_gen_sec: float = 0.12) -> None:
        self.x_proto = np.asarray(x_proto, dtype=np.float64).ravel().copy()
        self.claimed_gen_sec = float(claimed_gen_sec)

    def sample(
        self,
        context: StructuredContext,
        n: int,
        rng: np.random.Generator,
        cut_domain: Any = None,
        mode: str = "base",
    ) -> SampleResult:
        _ = (context, cut_domain, mode)
        rows = np.tile(self.x_proto[None, :], (int(n), 1))
        # Tiny deterministic perturbation on continuous coords only
        rows[:, context.cont_indices] += rng.uniform(-1e-4, 1e-4, size=(int(n), context.d_cont))
        return SampleResult(
            samples=rows,
            sampling_semantics=SamplingSemantics.BASE_GENERATOR,
            wall_sec=self.claimed_gen_sec * float(n),
            accepted_ratio=1.0,
            metadata={},
        )


def test_p1c_ya_trial_single_deadline_and_dual_clock_separation() -> None:
    """Verify run_tracka_ya_trial arms propagate deadline_monotonic & separate observed vs accounted clocks."""
    inst = _make_tiny_cflp(50500)
    ctx = build_structured_context(inst)

    cold_rec, _ = solve_milp_with_discovery(inst, time_limit=10.0, mip_rel_gap=1e-4, random_seed=1)
    assert cold_rec.primal_solution is not None
    l_ref = float(cold_rec.dual_bound)
    y_opt = np.round(cold_rec.primal_solution[: inst.n_fac])
    pairs = derive_public_facility_pairs(facility_coords=inst.facility_coords)
    dom_ya = BinaryAggregateCutDomain(
        ctx,
        q_hat=0.35,
        q_prob_bin=np.clip(0.8 * y_opt + 0.1, 0.05, 0.95),
        pairs=pairs,
        include_total=True,
    )

    # 1) Online-Cold & Cut-Only emit both clocks + P1-B delivery fields
    res_cold = _run_online_cold_arm(
        inst=inst, l_ref=l_ref, arm_time_limit=10.0, mip_rel_gap=1e-4, seed=1
    )
    assert res_cold["delivered_global_2pct_within_deadline"] is True
    assert res_cold["delivered_stat_within_deadline"] is True
    assert res_cold["bound_scope"] == "global"
    assert res_cold["observed_wall_sec"] > 0.0
    assert res_cold["accounted_standalone_sec"] == pytest.approx(res_cold["observed_wall_sec"])

    res_cut = _run_fresh_cut_only_arm(
        inst=inst,
        cut_domain=dom_ya,
        q_hat=0.35,
        geometry_tag="YA",
        l_ref=l_ref,
        arm_time_limit=10.0,
        mip_rel_gap=1e-4,
        seed=1,
    )
    assert res_cut["bound_scope"] == "restricted_epoch"
    assert res_cut["delivered_stat_within_deadline"] is True
    assert res_cut["delivered_global_2pct_within_deadline"] is False
    assert res_cut["observed_wall_sec"] > 0.0
    assert res_cut["accounted_standalone_sec"] == pytest.approx(res_cut["observed_wall_sec"])

    # 2) Shared CRN stream: second arm reuses cached proposals (obs_gen ~0s, accounted_gen = 4*0.12 = 0.48s)
    dummy_model = _DummyCachedModel(cold_rec.primal_solution, claimed_gen_sec=0.12)
    stream = SharedCRNProposalStream(
        dummy_model, ctx, target_id=inst.instance_id, model_id="dummy", replicate=0
    )
    res_fd_qy = _run_qy_lpcomp_arm(
        inst=inst,
        proposal_stream=stream,
        cut_domain=None,
        q_hat=None,
        k_samples=4,
        l_ref=l_ref,
        arm_time_limit=10.0,
        mip_rel_gap=1e-4,
        seed=1,
    )
    res_ya_qy = _run_qy_lpcomp_arm(
        inst=inst,
        proposal_stream=stream,
        cut_domain=dom_ya,
        q_hat=0.35,
        k_samples=4,
        l_ref=l_ref,
        arm_time_limit=10.0,
        mip_rel_gap=1e-4,
        seed=1,
    )
    # Dual clock separation MUST explicitly distinguish physical observed_wall_sec vs replayed accounted_standalone_sec!
    assert res_ya_qy["accounted_generation_sec"] >= 0.48 - 1e-6
    assert res_ya_qy["observed_generation_sec"] < 0.10
    assert res_ya_qy["accounted_standalone_sec"] > res_ya_qy["observed_wall_sec"] + 0.30
    assert res_fd_qy["delivered_global_2pct_within_deadline"] is True
    assert res_ya_qy["delivered_stat_within_deadline"] is True
    assert res_ya_qy["delivered_global_2pct_within_deadline"] is False
    assert res_ya_qy["bound_scope"] == "restricted_epoch"

    # 3) Exhausted arm_time_limit cleanly skips LPComp & MILP without crashing
    res_zero = _run_qy_lpcomp_arm(
        inst=inst,
        proposal_stream=stream,
        cut_domain=dom_ya,
        q_hat=0.35,
        k_samples=4,
        l_ref=l_ref,
        arm_time_limit=0.001,
        mip_rel_gap=1e-4,
        seed=1,
    )
    assert res_zero["status"] == "time_limit"
    assert res_zero["solver_run_sec"] == 0.0
    assert res_zero["delivered_stat_within_deadline"] is False


def test_codex_round5_p1_actual_gap_override_legacy_global_and_b0_protected_budget() -> None:
    """Regression tests for all 3 Codex Round-5 Tier-1 P1 findings."""
    # 1) P1-B: Restricted record with tight U_R/L_R BUT inconsistent actual_gap=0.5 MUST be denied!
    inconsistent_gap_run = {
        "status": "time_limit",
        "is_restricted_domain": True,
        "bound_scope": "restricted_epoch",
        "domain_signature_hash": "sig_R_same",
        "solver_subject_hash": "subj_123",
        "solver_in_R": True,
        "achieved_primal_U": 100.0,
        "achieved_dual_L": 99.5,
        "actual_gap": 0.5,  # Disagrees with U/L and exceeds 1/102!
        "t_cert_stat_target": 5.0,
        "total_wall_sec": 10.0,
    }
    ev_incons = evaluate_run_certificate_delivery(
        inconsistent_gap_run, time_limit=30.0, r_cut=0.01, r_target=0.02
    )
    assert ev_incons["delivered_stat"] is False
    assert ev_incons["stat_reason"] == "actual_gap_exceeds_stat_threshold"

    # 2) P1-B: Legacy record with NO U or L fields MUST NOT be credited for global_2pct or global_opt!
    legacy_no_bounds = {
        "status": "optimal",
        "is_restricted_domain": False,
        "bound_scope": "global",
        "T_cert_2pct": 5.0,
        "total_wall_sec": 12.0,
    }
    ev_legacy = evaluate_run_certificate_delivery(
        legacy_no_bounds, time_limit=30.0, r_cut=0.0, r_target=0.02
    )
    assert ev_legacy["delivered_global_2pct"] is False
    assert ev_legacy["delivered_global_opt"] is False
    assert ev_legacy["global_reason"] == "missing_explicit_global_bounds"

    # 3) P1-C / R5-1: MILP solve_milp_with_discovery exposes primal_within_deadline & quarantines late state strictly in late_post_deadline_audit
    inst = _make_tiny_cflp(51901)
    now = time.perf_counter()
    _, tel_ok = solve_milp_with_discovery(
        inst, time_limit=10.0, mip_rel_gap=1e-4, random_seed=1, deadline_monotonic=now + 10.0
    )
    assert tel_ok["primal_within_deadline"] is True
    assert "late_post_deadline_primal_value" not in tel_ok
    assert tel_ok["late_post_deadline_audit"] is None

    # 4) R5-2: Expired arm_deadline violates the protected B_0 reservation BEFORE start -> budget_contract_failed!
    from src.rendezvous.tracka_dynamic_protocol import RegionBoundLedger, _run_protected_b0_branch
    ctx = build_structured_context(inst)
    t_now = time.perf_counter()
    b0_ledger = RegionBoundLedger()
    # Pass an already-expired arm_deadline (simulating learning teardown past 24s!) with b0_budget_sec=2.0
    b0_out = _run_protected_b0_branch(
        inst=inst,
        ctx=ctx,
        b0_seed=17,
        b0_budget_sec=2.0,
        arm_deadline=t_now - 0.5,
        t_arm0=t_now - 30.5,
        horizon_sec=30.0,
        mip_rel_gap=1e-4,
        r_target=0.02,
        bound_ledger=b0_ledger,
        b0_epoch_tag=3,
    )
    assert b0_out["b0_reservation_ok"] is False
    assert b0_out["budget_contract_failed"] is True
    assert b0_out["budget_contract_failure_reason"] == "b0_6s_reservation_violated_before_start"
    assert b0_out["valid_30s_service_result"] is False
    assert b0_out["b0_primal_solution"] is None
    assert math.isinf(b0_out["b0_primal_obj"])
    assert b0_out["b0_t_available_monotonic"] is None
    assert b0_out["b0_status"] == "budget_contract_failed"
