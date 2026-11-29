"""Deterministic Unit & Smoke Tests for Round 5 Wave 2B:
- Exogenous innovation vs generator state hash causality (GPT-6 Pro §4.4)
- Cross-boundary probe expansion & monotone widening (§4.3)
- 75%-rejection annealing trigger & never-tighten invariant (§4.3)
- Programmatic RegionBoundLedger bound invalidation & global bound persistence (§4.5)
- Pathwise B_0 protection J_out <= J_{B_0, actual} & unified deadline (§4.2)
- All 5 protocol arms (Dynamic-RQ, Epoch-Matched Static-RQ, Monolithic Static-RQ,
  Cut/Gen Portfolio, Nearest-Context + LPComp) (§4.6 & §6.2)
- Spatial-Redistribution OOD exact total-demand conservation (§6.3)
- Frozen Phase 1B manifest structure, <250KB, RFC-8259, and 100% seed disjointness (§§6–7)
- End-to-end local --smoke test of `run_round5_dynamic_microcheck.py`
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

torch.set_num_threads(1)

from experiments.phase1b_tracka_manifest_spec import (
    build_phase1b_tracka_manifest,
    verify_phase1b_manifest_disjointness,
    write_frozen_phase1b_manifest,
)
from src.benchmarks.track_a_2sp_cflp import build_structured_context
from src.benchmarks.track_a_phase1a_adapter import (
    instantiate_phase1a_instance,
    solve_milp_with_discovery,
)
from src.core.config import make_rng
from src.rendezvous.tracka_dynamic_protocol import (
    DynamicProtocolConfig,
    ExogenousInnovationGeneratorStream,
    FrozenScorerSpec,
    RegionBoundLedger,
    _clone_generator_for_arm,
    _select_pathwise_protected_output,
    apply_spatial_redistribution_ood,
    compare_dynamic_vs_static_provenance,
    compute_generator_state_hash,
    decide_monotone_region_update,
    run_cut_gen_portfolio_arm,
    run_dynamic_rq_arm,
    run_epoch_matched_static_rq_arm,
    run_monolithic_static_rq_arm,
    run_nearest_context_lpcomp_arm,
    select_spatial_ood_region,
)
from src.stalactite.calibration import derive_public_facility_pairs
from src.stalactite.explicit_cuts import FullDomainCut, compute_domain_signature_hash
from src.stalactite.monotone_relaxation import MonotoneRegionTracker
from src.stalagmite.l1_parametric_law import L1ParametricLaw
from src.stalagmite.l2_neural_cfm import L2NeuralCFM


def _make_small_training_bundle(seed_base: int = 990100):
    """Build tiny 6/12/4 Track A instances + fitted L1 & L2N for fast deterministic unit tests."""
    insts, ctxs, sols = [], [], []
    for k in range(5):
        sp = {
            "instance_id": f"ut_small_{k:02d}",
            "seed": seed_base + k,
            "gamma": 1.35,
            "lambda_F": 2.5,
            "xi": 0.03,
            "expansion_cap_ratio": 0.20,
            "lambda_E": 1.0,
            "demand_multiplier": 1.0,
            "n_fac": 6,
            "n_cust": 12,
            "n_scen": 4,
            "n_regions": 3,
        }
        inst = instantiate_phase1a_instance(sp)
        rec, _ = solve_milp_with_discovery(inst, time_limit=5.0, mip_rel_gap=1e-4, random_seed=sp["seed"])
        assert rec.primal_solution is not None
        insts.append(inst)
        ctxs.append(build_structured_context(inst))
        sols.append(rec.primal_solution.copy())

    l1 = L1ParametricLaw(max_rank=4, ridge_alpha=1.0, min_std=0.03)
    l1.fit(ctxs[:4], sols[:4], encode_fn=None, rng=make_rng(11))
    l2n = L2NeuralCFM(
        space_mode="latent_r",
        latent_r=4,
        hidden_dim=32,
        n_epochs=20,
        ode_solver="heun",
        ode_steps=6,
    )
    l2n.fit(ctxs[:4], sols[:4], encode_fn=None, rng=make_rng(22))
    return insts, ctxs, sols, l1, l2n


def test_exogenous_innovation_vs_generator_state_causality() -> None:
    """GPT-6 Pro §4.4: Exogenous innovation decoupled from mutable generator state Q_t."""
    insts, ctxs, sols, _, l2n = _make_small_training_bundle(990100)
    target_ctx = ctxs[4]

    gen_static = _clone_generator_for_arm(l2n, target_ctx.instance_id)
    gen_dynamic = _clone_generator_for_arm(l2n, target_ctx.instance_id)

    stream_static = ExogenousInnovationGeneratorStream(
        gen_static, target_ctx, target_id="tgt_causality", archive_id="arch_0"
    )
    stream_dynamic = ExogenousInnovationGeneratorStream(
        gen_dynamic, target_ctx, target_id="tgt_causality", archive_id="arch_0"
    )

    # Epoch 0: identical state hash -> 100% bit-identical proposals on identical innovation_ids
    h0_static = stream_static.current_state_hash()
    h0_dynamic = stream_dynamic.current_state_hash()
    assert h0_static == h0_dynamic

    required_keys = {
        "innovation_id",
        "generator_state_hash",
        "proposal_id",
        "raw_candidate_hash",
        "region_epoch",
        "domain_signature",
    }
    for idx in range(6):
        ps = stream_static.draw_proposal(epoch=0, proposal_idx=idx, region_epoch=0, domain_signature="sig0")
        pd = stream_dynamic.draw_proposal(epoch=0, proposal_idx=idx, region_epoch=0, domain_signature="sig0")
        assert required_keys.issubset(ps.keys())
        assert required_keys.issubset(pd.keys())
        assert ps["innovation_id"] == pd["innovation_id"]
        assert ps["generator_state_hash"] == pd["generator_state_hash"] == h0_static
        assert ps["proposal_id"] == pd["proposal_id"]
        assert ps["raw_candidate_hash"] == pd["raw_candidate_hash"]
        assert ps["y_candidate_hash"] == pd["y_candidate_hash"]

    # Online update on gen_dynamic ONLY -> state hash MUST mutate and NEVER reuse pre-update proposals
    gen_dynamic.update_online(target_ctx, [sols[0], sols[1], sols[4]], [1000.0, 950.0, 800.0])
    h1_dynamic = compute_generator_state_hash(gen_dynamic, target_ctx)
    assert h1_dynamic != h0_dynamic
    assert compute_generator_state_hash(gen_static, target_ctx) == h0_static

    raw_divergences = 0
    for idx in range(12):
        ps = stream_static.draw_proposal(epoch=1, proposal_idx=idx, region_epoch=1, domain_signature="sig1")
        pd = stream_dynamic.draw_proposal(epoch=1, proposal_idx=idx, region_epoch=1, domain_signature="sig1")
        assert ps["innovation_id"] == pd["innovation_id"]
        assert ps["generator_state_hash"] == h0_static
        assert pd["generator_state_hash"] == h1_dynamic
        assert ps["proposal_id"] != pd["proposal_id"]
        if ps["raw_candidate_hash"] != pd["raw_candidate_hash"]:
            raw_divergences += 1
    assert raw_divergences == 12

    # Second online update mutates state again and transforms SAME innovation_id anew (no caching!)
    pd_before = stream_dynamic.draw_proposal(epoch=1, proposal_idx=0, region_epoch=1, domain_signature="sig1")
    gen_dynamic.update_online(target_ctx, [sols[2], sols[3]], [700.0, 650.0])
    h2_dynamic = compute_generator_state_hash(gen_dynamic, target_ctx)
    assert h2_dynamic != h1_dynamic
    pd_after = stream_dynamic.draw_proposal(epoch=1, proposal_idx=0, region_epoch=1, domain_signature="sig1")
    assert pd_before["innovation_id"] == pd_after["innovation_id"]
    assert pd_before["generator_state_hash"] != pd_after["generator_state_hash"]
    assert pd_before["raw_candidate_hash"] != pd_after["raw_candidate_hash"]


def test_cross_boundary_probe_expansion_and_frozen_scorer_immutability() -> None:
    """GPT-6 Pro §§4.1 & 4.3: Cross-boundary probe expands q_t -> max(q_t, S_0(y_probe)), frozen scorer immutable."""
    insts, ctxs, _, l1, _ = _make_small_training_bundle(990200)
    inst = insts[4]
    ctx = ctxs[4]
    st = l1.predict_marginal_stats(ctx)
    p0 = np.asarray(st["bin_prob"], dtype=np.float64)
    pairs = derive_public_facility_pairs(facility_coords=inst.facility_coords)

    # Pick a tight q_0 so a flipped binary probe lies strictly outside R_0
    scorer = FrozenScorerSpec(
        geometry_tag="YA",
        q_prob_bin=p0,
        pairs=pairs,
        include_total=True,
        s_ind=0.8,
        s_pair=1.0,
        s_total=1.2,
        q_0=0.40,
        r_cut=0.01,
        r_target=0.02,
    )
    fp0 = scorer.fingerprint()
    # Frozen probability array must be read-only
    with pytest.raises(ValueError):
        scorer.q_prob_bin[0] = 0.123

    dom0 = scorer.build_domain(ctx, q_hat=scorer.q_0)
    tracker = MonotoneRegionTracker(initial_domain=dom0, initial_q_hat=scorer.q_0)

    # Build an out-of-region binary probe (anti-correlated with p0)
    y_probe = (p0 < 0.5).astype(np.float64)
    x_probe = np.concatenate([y_probe, np.zeros(inst.n_fac, dtype=np.float64)])
    assert not dom0.contains_binary(y_probe, tol=1e-6)
    probe_score = scorer.evaluate_score(x_probe)
    assert probe_score > scorer.q_0

    # Relative improvement 5e-4 < 1e-3 MUST NOT trigger expansion
    dec_small = decide_monotone_region_update(
        current_q_hat=tracker.current_q_hat,
        scorer=scorer,
        best_in_region_obj_before_epoch=1000.0,
        best_in_region_obj_after_epoch=1000.0,
        prior_epoch_milp_status="time_limit",
        out_of_region_probes=[(x_probe, 999.5)],
        proposal_rejection_rate=0.20,
    )
    assert dec_small["action"] == "keep"
    assert dec_small["new_q_hat"] == pytest.approx(scorer.q_0)

    # Relative improvement 2e-3 >= 1e-3 MUST trigger q_{t+1} = max(q_t, S_0(C, y_probe))
    dec_big = decide_monotone_region_update(
        current_q_hat=tracker.current_q_hat,
        scorer=scorer,
        best_in_region_obj_before_epoch=1000.0,
        best_in_region_obj_after_epoch=1000.0,
        prior_epoch_milp_status="time_limit",
        out_of_region_probes=[(x_probe, 998.0)],
        proposal_rejection_rate=0.20,
    )
    assert dec_big["action"] == "widen_probe"
    assert dec_big["new_q_hat"] == pytest.approx(max(scorer.q_0, probe_score))

    dom1 = tracker.widen_threshold(dec_big["new_q_hat"], reason=dec_big["reason"])
    assert tracker.expansion_count == 1
    assert tracker.extra_delta_cut_spent == 0.0
    assert dom1.contains_binary(y_probe, tol=1e-6)
    assert scorer.fingerprint() == fp0


def test_75pct_rejection_annealing_trigger_and_never_tighten() -> None:
    """GPT-6 Pro §4.3: No >=1e-3 improvement AND >=75% rejection -> q=+inf, never tightening again."""
    insts, ctxs, _, l1, _ = _make_small_training_bundle(990300)
    inst, ctx = insts[4], ctxs[4]
    scorer = FrozenScorerSpec.from_l1_and_geometry(
        geometry_tag="YP",
        inst=inst,
        ctx=ctx,
        l1_model=l1,
        q_0=0.45,
        s_ind=0.8,
        s_pair=1.0,
    )
    dom0 = scorer.build_domain(ctx)
    tracker = MonotoneRegionTracker(initial_domain=dom0, initial_q_hat=scorer.q_0)

    # 74% rejection without improvement -> keep
    dec_74 = decide_monotone_region_update(
        current_q_hat=tracker.current_q_hat,
        scorer=scorer,
        best_in_region_obj_before_epoch=1000.0,
        best_in_region_obj_after_epoch=999.5,  # 5e-4 < 1e-3 -> not improved
        prior_epoch_milp_status="time_limit",
        out_of_region_probes=[],
        proposal_rejection_rate=0.74,
    )
    assert dec_74["action"] == "keep"

    # 90% rejection WITH >=1e-3 improvement -> keep
    dec_imp = decide_monotone_region_update(
        current_q_hat=tracker.current_q_hat,
        scorer=scorer,
        best_in_region_obj_before_epoch=1000.0,
        best_in_region_obj_after_epoch=998.0,  # 2e-3 >= 1e-3 -> improved
        prior_epoch_milp_status="time_limit",
        out_of_region_probes=[],
        proposal_rejection_rate=0.90,
    )
    assert dec_imp["action"] == "keep"

    # Exact 75% rejection WITHOUT >=1e-3 improvement -> anneal to +inf!
    dec_75 = decide_monotone_region_update(
        current_q_hat=tracker.current_q_hat,
        scorer=scorer,
        best_in_region_obj_before_epoch=1000.0,
        best_in_region_obj_after_epoch=999.5,
        prior_epoch_milp_status="time_limit",
        out_of_region_probes=[],
        proposal_rejection_rate=0.75,
    )
    assert dec_75["action"] == "anneal_full_domain"
    assert math.isinf(dec_75["new_q_hat"])

    full_dom = tracker.fallback_to_full_domain(reason=dec_75["reason"])
    assert isinstance(full_dom, FullDomainCut)
    assert compute_domain_signature_hash(full_dom) == compute_domain_signature_hash(FullDomainCut(ctx))

    # Never tighten again once at +inf!
    dec_after = decide_monotone_region_update(
        current_q_hat=tracker.current_q_hat,
        scorer=scorer,
        best_in_region_obj_before_epoch=1000.0,
        best_in_region_obj_after_epoch=1000.0,
        prior_epoch_milp_status="time_limit",
        out_of_region_probes=[],
        proposal_rejection_rate=0.0,
    )
    assert dec_after["action"] == "keep" and math.isinf(dec_after["new_q_hat"])
    with pytest.raises(ValueError):
        tracker.widen_threshold(0.80)


def test_region_bound_ledger_programmatic_invalidation_and_global_persistence() -> None:
    """GPT-6 Pro §4.5: Expansion invalidates prior restricted lower bounds (raises ValueError),
    preserves incumbent warm-start, preserves historical T_{stat,2%}, and allows B_0 global bounds."""
    ledger = RegionBoundLedger()
    ledger.register_epoch(0, "sig_R0", 0.90, False)
    ledger.record_lower_bound(0, "restricted_epoch", 100.0, domain_signature_hash="sig_R0")
    x0 = np.array([1.0, 0.0, 1.0, 0.0, 2.0, 0.0])
    ledger.update_incumbent(x0, 100.5, region_epoch=0, source="epoch0_milp")
    # Establish historical T_{stat,2%} certificate on valid epoch 0: 100.5 <= (1.02/1.01)*100.0 = 100.9901
    ledger.record_stat_certificate(
        region_epoch=0,
        bound_scope="restricted_epoch",
        domain_signature_hash="sig_R0",
        achieved_primal_U=100.5,
        achieved_dual_L=100.0,
        t_cert_rel_sec=2.4,
        r_cut=0.01,
        r_target=0.02,
    )
    # Record B_0 global bound (valid across all epochs!)
    ledger.record_lower_bound(3, "global", 95.0, domain_signature_hash="sig_FULL", source="protected_b0")

    assert ledger.get_bound(0, "restricted_epoch", query_epoch=0) == pytest.approx(100.0)
    assert ledger.best_valid_lower_bound(0) == (pytest.approx(100.0), "restricted_epoch", 0)

    # Expand R_0 -> R_1
    ev = ledger.on_region_expansion(
        old_epoch=0,
        new_epoch=1,
        new_domain_signature_hash="sig_R1",
        new_q_hat=1.25,
        new_is_full_domain=False,
        reason="cross_boundary_probe_improvement",
    )
    assert 0 in ev["invalidated_restricted_epochs"]

    # Querying invalidated epoch 0 restricted bound MUST raise ValueError!
    with pytest.raises(ValueError, match="INVALID"):
        ledger.get_bound(0, "restricted_epoch", query_epoch=1)
    with pytest.raises(ValueError, match="INVALID"):
        ledger.get_bound(0, "restricted_epoch")
    # Recording new bound into invalidated epoch 0 MUST raise ValueError!
    with pytest.raises(ValueError):
        ledger.record_lower_bound(0, "restricted_epoch", 101.0, domain_signature_hash="sig_R0")

    # Global B_0 bound remains valid across all epochs!
    assert ledger.get_bound(3, "global", query_epoch=1) == pytest.approx(95.0)
    assert ledger.best_valid_lower_bound(1) == (pytest.approx(95.0), "global", 3)

    # Old feasible incumbent carried forward & historical T_{stat,2%} preserved!
    assert ledger.best_incumbent_x is not None and np.array_equal(ledger.best_incumbent_x, x0)
    assert ledger.best_incumbent_obj == pytest.approx(100.5)
    earliest = ledger.earliest_stat_certificate()
    assert earliest is not None and earliest.t_cert_rel_sec == pytest.approx(2.4)
    assert earliest.region_epoch == 0

    # Epoch 1 gets its own valid restricted lower bound
    ledger.record_lower_bound(1, "restricted_epoch", 98.0, domain_signature_hash="sig_R1")
    assert ledger.get_bound(1, "restricted_epoch", query_epoch=1) == pytest.approx(98.0)
    assert ledger.best_valid_lower_bound(1) == (pytest.approx(98.0), "restricted_epoch", 1)


def test_spatial_redistribution_ood_exact_demand_conservation() -> None:
    """GPT-6 Pro §6.3: Exact per-scenario total demand conservation & deterministic region hash."""
    sp = {
        "instance_id": "ya_prim_dev_000",
        "seed": 20287000,
        "gamma": 1.35,
        "lambda_F": 2.5,
        "xi": 0.03,
        "expansion_cap_ratio": 0.20,
        "lambda_E": 1.0,
        "demand_multiplier": 1.0,
        "n_fac": 24,
        "n_cust": 48,
        "n_scen": 32,
        "n_regions": 6,
    }
    inst = instantiate_phase1a_instance(sp)
    tid = "ya_prim_dev_000"
    expected_g = int(hashlib.sha256(tid.encode("utf-8")).hexdigest(), 16) % 6
    assert select_spatial_ood_region(tid, n_regions=6) == expected_g

    ood_inst = apply_spatial_redistribution_ood(inst, target_id=tid)
    assert ood_inst.metadata["ood_region_g"] == expected_g

    # Exact total demand conservation for EVERY scenario s=0..31!
    orig_totals = np.sum(inst.demands, axis=1)
    ood_totals = np.sum(ood_inst.demands, axis=1)
    assert np.allclose(ood_totals, orig_totals, rtol=1e-12, atol=1e-11)

    # Expected total demand & gamma exactly conserved, while spatial ratio shifts by exact 1.6 / 0.88!
    in_mask = np.zeros(48, dtype=bool)
    in_mask[8 * expected_g : 8 * (expected_g + 1)] = True
    ratio_per_cust = ood_inst.demands[0] / inst.demands[0]
    ratio_in_vs_out = float(np.mean(ratio_per_cust[in_mask]) / np.mean(ratio_per_cust[~in_mask]))
    assert ratio_in_vs_out == pytest.approx(1.6 / 0.88, rel=1e-12)

    # Network arrays strictly unchanged; context global total demand conserved; facility shipping shares shift
    assert np.array_equal(ood_inst.fixed_cost, inst.fixed_cost)
    assert np.array_equal(ood_inst.base_capacity, inst.base_capacity)
    assert np.array_equal(ood_inst.ship_cost, inst.ship_cost)
    ctx_id = build_structured_context(inst)
    ctx_ood = build_structured_context(ood_inst)
    assert ctx_ood.global_features[3] == pytest.approx(ctx_id.global_features[3], rel=1e-12)
    assert ctx_ood.global_features[6] == pytest.approx(ctx_id.global_features[6], rel=1e-12)
    assert not np.allclose(ctx_ood.item_features[:, 5], ctx_id.item_features[:, 5])


def test_b0_pathwise_protection_and_all_five_arms() -> None:
    """Verify pathwise B_0 protection (incl. adversarial bad learning solution) and all 5 arm runners."""
    insts, ctxs, sols, l1, l2n = _make_small_training_bundle(990400)
    inst, ctx = insts[4], ctxs[4]

    # 1) Adversarial pathwise protection test: learning worse than B_0 -> MUST output B_0!
    pw = _select_pathwise_protected_output(
        inst=inst,
        learn_sol=sols[4],
        learn_obj=50000.0,
        learn_source="bad_learning",
        b0_sol=sols[4],
        b0_obj=12000.0,
    )
    assert pw["J_out"] == pytest.approx(12000.0)
    assert pw["output_source"] == "protected_b0_branch"
    assert pw["b0_pathwise_protected"] is True

    # 2) Run all 5 protocol arms on tiny instance with compact schedule
    scorer = FrozenScorerSpec.from_l1_and_geometry(
        geometry_tag="YA",
        inst=inst,
        ctx=ctx,
        l1_model=l1,
        q_0=1.20,
        s_ind=0.9,
        s_pair=1.1,
        s_total=1.5,
    )
    cfg = DynamicProtocolConfig(
        total_horizon_sec=4.5,
        learning_cap_sec=3.5,
        b0_budget_sec=1.0,
        epoch_windows=((0.0, 1.0), (1.0, 2.2), (2.2, 3.5)),
        epoch_lp_quotas=(4, 6, 6),
        epoch_unfiltered_probes=(2, 2, 2),
        max_rejection_draws_per_epoch=24,
        portfolio_cut_budget_sec=1.5,
        portfolio_gen_budget_sec=2.0,
        portfolio_gen_lp_quota=4,
        nn_lp_quota=4,
    )

    dyn = run_dynamic_rq_arm(
        inst=inst, ctx=ctx, scorer=scorer, base_generator=l2n,
        target_id="ut_tgt_4", archive_id="arch_0", base_seed=42, config=cfg,
    )
    ep_sta = run_epoch_matched_static_rq_arm(
        inst=inst, ctx=ctx, scorer=scorer, base_generator=l2n,
        target_id="ut_tgt_4", archive_id="arch_0", base_seed=42, config=cfg,
    )
    mono_sta = run_monolithic_static_rq_arm(
        inst=inst, ctx=ctx, scorer=scorer, base_generator=l2n,
        target_id="ut_tgt_4", archive_id="arch_0", base_seed=42, config=cfg,
    )
    port = run_cut_gen_portfolio_arm(
        inst=inst, ctx=ctx, scorer=scorer, base_generator=l2n,
        target_id="ut_tgt_4", archive_id="arch_0", base_seed=42, config=cfg,
    )
    nn = run_nearest_context_lpcomp_arm(
        inst=inst, ctx=ctx, archive_contexts=ctxs[:4], archive_solutions=sols[:4],
        target_id="ut_tgt_4", archive_id="arch_0", base_seed=42, config=cfg,
    )

    for res in (dyn, ep_sta, mono_sta, port):
        assert res["b0_pathwise_protected"] is True
        assert res["J_out"] <= res["J_b0_actual"] + 1e-9
        assert res["b0_audit"]["b0_warmstart_attempted"] is False
        assert res["b0_audit"]["b0_is_restricted_domain"] is False
        assert res["scorer_immutable_ok"] is True
        assert res["observed_wall_sec"] <= cfg.total_horizon_sec + 0.35
        assert res["learning_wall_sec"] <= cfg.learning_cap_sec + 0.35

    # Identical B_0 seed across comparable arms
    assert (
        dyn["b0_audit"]["b0_seed"]
        == ep_sta["b0_audit"]["b0_seed"]
        == mono_sta["b0_audit"]["b0_seed"]
        == port["b0_audit"]["b0_seed"]
    )
    assert math.isfinite(nn["J_out"]) and nn["total_lp_completed"] >= 1

    # Exogenous innovation provenance causality check between Dynamic-RQ and Epoch-Matched Static-RQ
    cmp = compare_dynamic_vs_static_provenance(dyn, ep_sta)
    assert cmp["epoch0_bit_identical_ok"] is True
    assert cmp["post_epoch0_state_mutation_ok"] is True
    assert cmp["post_epoch0_raw_divergence_ok"] is True
    assert dyn["generator_state_hash_mutated_after_ep0"] is True
    assert ep_sta["generator_state_hash_mutated_after_ep0"] is False


def test_phase1b_frozen_manifest_structure_and_seed_disjointness(tmp_path: Path) -> None:
    """GPT-6 Pro §§6–7: Verify Phase 1B manifest counts, <250KB, RFC-8259, and 100% seed disjointness."""
    out_file = tmp_path / "phase1b_test_manifest.json"
    receipt = write_frozen_phase1b_manifest(out_file, r_star_geometry="YP")
    assert receipt["bytes"] < 250_000
    assert receipt["audit"]["all_disjoint_ok"] is True
    assert receipt["audit"]["n_archive_seeds"] == 960
    assert receipt["audit"]["n_id_targets"] == 144
    assert receipt["audit"]["n_ood_targets"] == 144
    assert receipt["audit"]["n_unique_fresh_seeds"] == 1104
    for cohort_name, ov in receipt["audit"]["prior_overlaps"].items():
        assert ov == 0, f"Overlap with {cohort_name}"

    def _reject_const(c: str):
        raise ValueError(f"Non-RFC8259: {c}")

    parsed = json.loads(out_file.read_text(encoding="utf-8"), parse_constant=_reject_const)
    assert parsed["n_arms_max"] == 10
    assert parsed["n_arms_active"] == 10
    assert parsed["compute_and_cluster_policy"]["hard_core_hour_cap"] == 130.0
    assert len(parsed["statistical_inference_plan"]["holm_family"]["hypotheses"]) == 3
    assert parsed["models_and_calibration"]["calibration"]["r_cut"] == 0.01
    assert parsed["models_and_calibration"]["calibration"]["r_target"] == 0.02

    # If R_star == Y, Arm 10 deduplicates cleanly -> 9 active arms
    m_y = build_phase1b_tracka_manifest(r_star_geometry="Y")
    assert m_y["n_arms_active"] == 9
    assert verify_phase1b_manifest_disjointness(m_y)["all_disjoint_ok"] is True

    # Also verify committed repo file experiments/phase1b_tracka_frozen_manifest.json exists & passes!
    repo_manifest = REPO_ROOT / "experiments" / "phase1b_tracka_frozen_manifest.json"
    assert repo_manifest.exists()
    repo_data = json.loads(repo_manifest.read_text(encoding="utf-8"), parse_constant=_reject_const)
    assert verify_phase1b_manifest_disjointness(repo_data)["all_disjoint_ok"] is True


def test_round5_microcheck_runner_smoke_end_to_end(tmp_path: Path) -> None:
    """Run full 3-stage local --smoke test of `run_round5_dynamic_microcheck.py`."""
    runner = REPO_ROOT / "experiments" / "run_round5_dynamic_microcheck.py"
    work_dir = tmp_path / "smoke_work"
    summary_out = tmp_path / "smoke_summary.json"
    env = {
        **dict(__import__("os").environ),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONPATH": str(REPO_ROOT),
    }

    for cmd in (
        [
            sys.executable, str(runner), "stage1-precheck",
            "--work-dir", str(work_dir), "--geometry", "YA", "--smoke", "--allow-non-cluster-smoke",
        ],
        [
            sys.executable, str(runner), "stage2-shard",
            "--work-dir", str(work_dir), "--geometry", "YA", "--start", "0", "--end", "8",
            "--workers", "1", "--smoke", "--allow-non-cluster-smoke",
        ],
        [
            sys.executable, str(runner), "aggregate",
            "--work-dir", str(work_dir), "--geometry", "YA", "--smoke", "--allow-non-cluster-smoke",
            "--summary-out", str(summary_out),
        ],
    ):
        proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
        assert proc.returncode == 0, f"Command failed: {cmd}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    def _reject_const(c: str):
        raise ValueError(f"Non-RFC8259: {c}")

    summary = json.loads(summary_out.read_text(encoding="utf-8"), parse_constant=_reject_const)
    assert summary["governance_audit"]["zero_confirmation_targets_touched"] is True
    assert summary["compute_ledger"]["within_0p25_core_hour_cap"] is True
    c = summary["dynamic_microcheck_contracts"]
    assert c["n_scenarios"] == 8
    assert c["n_arm_runs"] == 24
    assert c["all_epoch0_bit_identical"] is True
    assert c["all_post_epoch0_state_hash_mutated"] is True
    assert c["all_post_epoch0_raw_hash_diverged"] is True
    assert c["all_runs_b0_pathwise_protected"] is True
    assert c["all_scenarios_b0_seeds_identical"] is True
    assert c["all_runs_scorer_immutable"] is True
    assert c["all_live_expansions_invalidated_prior_bounds_ok"] is True
