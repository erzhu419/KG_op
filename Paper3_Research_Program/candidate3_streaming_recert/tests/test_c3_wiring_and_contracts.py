"""Warning-Strict Contract, Causal No-Lookahead, Replay, and Isolation Suite (`SR-SWO`)."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.linalg import cho_factor, cho_solve

from experiments import run_c3_qual_probe as probe
from experiments import dispatch_c3_cluster as dispatcher
from experiments.dispatch_c3_cluster import (
    C3_GIT_BRANCH,
    EXPLICIT_NODES,
    FROZEN_REMOTE_ROOTS,
    REMOTE_C3_ROOT,
    _check_canonical_disjointness,
    resolve_c3_run_paths,
)
from experiments.run_c3_qual_probe import (
    C3_ROOT,
    _load_strict_json_object,
    _write_json_exclusive,
    aggregate_c3_qual_probe,
    build_c3_manifest,
    run_c3_shard,
    shard_filename,
)
from src.benchmarks import (
    ALL_DOMAINS,
    ALL_REGIMES,
    C3_CELLS,
    DEFAULT_B_SIM,
    DEFAULT_R_EVAL,
    build_c3_benchmark,
    sobol_unit_points,
    verify_c3_population_regime_separation,
)
from src.models import (
    HedgedBettingOneSidedTest,
    MixtureSRBettingEDetector,
    NaiveFixedSampleZDetector,
    SAASMatern52GP,
    TwoSampleCovariateDriftDetector,
    hurwitz_alpha_spending_delta,
    sample_exact_psd,
)
from src.models.betting_edetector import JITTER_DIAG, _matern52_ard_kernel
from src.optimizers import (
    C3_ARMS,
    PERIODIC_CHECKPOINT_EPOCHS,
    episode_budget_for_arm,
    replay_c3_arm,
    run_c3_arm,
)
from src.optimizers.sr_swo_arms import _post_episode_detector_update, _switching_gate_decision


def test_builtin_ru_prefilter_and_stream_isolation() -> None:
    for dom in ALL_DOMAINS:
        bench = build_c3_benchmark(dom, "DriftA_IrrelevantShift_Then_AbruptBreach", R_test=512)
        X_rand = sobol_unit_points(bench.dim, 256, seed=19)
        eta1, eta2 = bench.map_eta_pair(X_rand)
        w1, w2 = bench.cvar_weights
        t1, t2 = bench.tau_limits
        assert np.all(w1 * eta1 <= t1 + 1e-15)
        assert np.all(w2 * eta2 <= t2 + 1e-15)

        for i in range(16):
            (lo1, hi1), (lo2, hi2) = bench.tight_G_bounds(X_rand[i])
            assert lo1 <= 0.0 and lo2 <= 0.0 and lo1 < hi1 and lo2 < hi2

        for reg in ALL_REGIMES:
            sh = bench._get_ground_truth_shocks(reg)
            F_m, G_t = bench._eval_batch_on_shocks(X_rand[:12], sh)
            assert np.all((F_m >= bench.F_bounds[0]) & (F_m <= bench.F_bounds[1]))
            for i in range(12):
                (lo1, hi1), (lo2, hi2) = bench.tight_G_bounds(X_rand[i])
                assert np.all((G_t[i, :, 0] >= lo1 - 1e-12) & (G_t[i, :, 0] <= hi1 + 1e-12))
                assert np.all((G_t[i, :, 1] >= lo2 - 1e-12) & (G_t[i, :, 1] <= hi2 + 1e-12))

        x0 = bench.x_init_deployed()
        live1 = bench.observe_live_epoch(x0, seed=3, epoch_k=1)["F_live"]
        live2 = bench.observe_live_epoch(x0, seed=3, epoch_k=1)["F_live"]
        sim1, _, _ = bench.evaluate_sim_slot(x0, seed=3, arm_name="SR-SWO", epoch_k=1, sim_slot_idx=1, n_reps=48)
        assert np.array_equal(live1, live2)
        assert not np.allclose(live1, sim1)


@pytest.fixture(scope="module")
def population_gate():
    return verify_c3_population_regime_separation(R_pop=200_000)


def test_population_regime_separation_and_familywise_radius(population_gate) -> None:
    from src.benchmarks import static_reference_policies

    res = population_gate
    assert res["all_gates_pass"] is True and res["failures"] == []
    assert res["n_simultaneous_bounds"] == 2 * 5 * 8 * 2
    assert res["hoeffding_familywise_alpha"] == 0.001
    alpha = res["hoeffding_familywise_alpha"] / res["n_simultaneous_bounds"]
    assert res["hoeffding_per_bound_alpha"] == alpha
    scale = np.sqrt(np.log(2.0 / alpha) / (2.0 * 200_000))
    for dom in ALL_DOMAINS:
        drec = res["domains"][dom]
        assert drec["regime1_single_epoch_ks_trigger_rate"] >= 0.90
        bench = build_c3_benchmark(dom)
        refs = static_reference_policies(bench)
        assert set(refs) == {"x_init_deployed", "midpoint_0p5", "corner_0p2", "corner_0p8",
                             "nominal_policy", "convex_2A_2B_split"}
        policies = {**refs, "witness_2A": bench.witness_2A(), "witness_2B": bench.witness_2B()}
        for regime in ALL_REGIMES:
            for name, policy in policies.items():
                row = drec["regimes"][regime][name]
                radii = np.array([hi - lo for lo, hi in bench.tight_G_bounds(policy)]) * scale
                mean = np.array(row["g_mean"])
                np.testing.assert_allclose(row["g_hoeff_lcb"], mean - radii, atol=1e-12, rtol=0)
                np.testing.assert_allclose(row["g_hoeff_ucb"], mean + radii, atol=1e-12, rtol=0)
        for regime, names in (
            ("Regime2A_PrimaryBreach", refs),
            ("Regime2B_SecondaryBreach", ("x_init_deployed", "witness_2A", "convex_2A_2B_split")),
        ):
            for name in names:
                assert max(drec["regimes"][regime][name]["g_hoeff_lcb"]) > 0.05


@pytest.mark.parametrize("failed_regime", ["Regime2A_PrimaryBreach", "Regime2B_SecondaryBreach"])
def test_population_gate_requires_each_breach_separately(population_gate, monkeypatch, failed_regime) -> None:
    from src.benchmarks import NonStationaryOpsBenchmark

    def with_marginal_split(bench, X, regime, **kwargs):
        table = population_gate["domains"][bench.domain]["regimes"][regime].copy()
        if bench.domain == ALL_DOMAINS[0] and regime == failed_regime:
            table["convex_2A_2B_split"] = dict(
                table["convex_2A_2B_split"], g_hoeff_lcb=[0.05, -0.1], max_viol_hoeff_lcb=0.05,
            )
        return list(table.values())

    monkeypatch.setattr(NonStationaryOpsBenchmark, "evaluate_population_hoeffding", with_marginal_split)
    result = verify_c3_population_regime_separation()
    assert result["all_gates_pass"] is False
    assert len(result["failures"]) == 1
    assert f"{ALL_DOMAINS[0]}/{failed_regime}/convex_2A_2B_split" in result["failures"][0]


def test_mixture_sr_edetector_supermartingale_and_shift_invariance() -> None:
    # Degenerate bounds: L >= 0 -> immediate alarm; U <= 0 -> factor 1
    det_deg_alarm = MixtureSRBettingEDetector([(0.0, 1.0), (-0.5, 1.0)], arl_threshold=6000.0)
    assert det_deg_alarm.alarmed is True
    out_deg = det_deg_alarm.update_epoch(np.array([[0.2, -0.1], [0.3, -0.2]], dtype=np.float64))
    assert out_deg["triggered"] is True

    det_deg_safe = MixtureSRBettingEDetector([(-1.0, 0.0), (-0.8, -0.1)], arl_threshold=6000.0)
    out_safe = det_deg_safe.update_epoch(np.full((48, 2), -0.3, dtype=np.float64))
    assert out_safe["triggered"] is False
    assert abs(out_safe["sr_stat_end"] - 48.0) < 1e-12

    # Exact conditional supermartingale identity: E[bar_R_t - t | F_{t-1}] <= bar_R_{t-1} - (t - 1)
    det_base = MixtureSRBettingEDetector([(-0.5, 1.5), (-0.8, 1.2)], arl_threshold=1e9)
    det_base.update_epoch(np.array([[0.4, -0.1], [-0.2, 0.3]], dtype=np.float64))
    r_prev = det_base.sr_stat
    # Discrete two-point null laws: P(G1=-0.5)=0.75, P(G1=+1.5)=0.25 (E=0); P(G2=-0.8)=0.65, P(G2=+1.2)=0.35 (E=-0.1<=0)
    exp_next = 0.0
    for g1, p1 in ((-0.5, 0.75), (1.5, 0.25)):
        for g2, p2 in ((-0.8, 0.65), (1.2, 0.35)):
            d_copy = MixtureSRBettingEDetector([(-0.5, 1.5), (-0.8, 1.2)], arl_threshold=1e9)
            d_copy.R_mat = det_base.R_mat.copy()
            d_copy.n_obs_since_reset = det_base.n_obs_since_reset
            info = d_copy.update_epoch(np.array([[g1, g2]], dtype=np.float64))
            exp_next += (p1 * p2) * info["sr_stat_end"]
    assert exp_next <= r_prev + 1.0 + 1e-12

    # Invariance under Regime1 policy-irrelevant shift + fast post-breach detection in Regime2A
    bench = build_c3_benchmark(
        "MultiEchelonInventory30D_Drift", "DriftA_IrrelevantShift_Then_AbruptBreach", R_test=512
    )
    x0 = bench.x_init_deployed()
    sr_det = MixtureSRBettingEDetector(bench.tight_G_bounds(x0), arl_threshold=6000.0)
    ks_det = TwoSampleCovariateDriftDetector(bench.n_covariates)
    _ = NaiveFixedSampleZDetector()

    ks_triggered_irrel = False
    for k in range(1, 13):
        obs = bench.observe_live_epoch(x0, seed=0, epoch_k=k)
        assert sr_det.update_epoch(obs["G_live"])["triggered"] is False
        if ks_det.update_epoch(obs["covariates"])["triggered"]:
            ks_triggered_irrel = True
    assert ks_triggered_irrel is True

    obs_breach = bench.observe_live_epoch(x0, seed=0, epoch_k=13)
    assert sr_det.update_epoch(obs_breach["G_live"])["triggered"] is True


def test_sr_crossing_resets_in_epoch_even_without_an_episode() -> None:
    det = MixtureSRBettingEDetector([(-1.0, 1.0)])
    obs = np.r_[np.ones(18), -np.ones(30)].reshape(-1, 1)
    first = det.update_epoch(obs)
    assert first["triggered"] and first["sr_stat_epoch_max"] >= det.arl_threshold
    fresh = MixtureSRBettingEDetector(det.bounds)
    tail = fresh.update_epoch(obs[first["alarm_scen_offset"]:])
    assert first["sr_stat_end"] == tail["sr_stat_end"]
    assert first["n_obs_since_reset"] == tail["n_obs_since_reset"]

    second = det.update_epoch(-np.ones((48, 1)))
    assert second["sr_stat_epoch_max"] < det.arl_threshold
    assert second["triggered"] is False and second["alarm_scen_offset"] is None


def test_detection_delay_requires_post_onset_episode() -> None:
    bench = build_c3_benchmark(*C3_CELLS[0], R_eval=1, R_test=1)
    for arm, budget in (("SR-SWO", 0), ("Periodic-Certified-Reopt", 1)):
        receipt = run_c3_arm(arm, bench, seed=0, B_sim=budget)
        breach = receipt["epoch_trajectory"][12:-1]
        assert any(rec["triggered"] for rec in breach)
        assert not any(rec["episode_ran"] for rec in breach)
        assert receipt["first_breach_detection_delay_epochs"] == bench.n_epochs - 13 + 1


def test_empirical_profit_hurdle_and_sr_reset_on_hold_and_switch() -> None:
    bench = build_c3_benchmark(*C3_CELLS[0], R_test=1)
    x_cur = bench.x_init_deployed()
    designs = np.stack([x_cur, 0.5 * x_cur])
    det = MixtureSRBettingEDetector(bench.tight_G_bounds(x_cur))
    for gain, reason in ((18., "hysteresis_hold"), (18.01, "value_upgrade")):
        det.update_epoch(np.zeros((3, 2)))
        x_next, switched, decision, _ = _switching_gate_decision(
            designs, np.array([0., gain]), -np.ones((2, 2)), [True, True], c_sw=18.,
        )
        assert decision == reason and switched == (gain > 18.)
        _post_episode_detector_update("SR-SWO", det, bench, x_next, switched)
        assert np.array_equal(x_next, designs[int(switched)])
        assert det.bounds == tuple(bench.tight_G_bounds(x_next))
        assert det.n_obs_since_reset == 0 and not det.R_mat.any()


def test_hurwitz_betting_test_and_saas_gp_numerics() -> None:
    deltas = [hurwitz_alpha_spending_delta(s, alpha=0.05) for s in range(1, 20_000)]
    assert sum(deltas) <= 0.05 + 1e-15
    assert all(deltas[i] > deltas[i + 1] for i in range(50))

    # HedgedBettingOneSidedTest Cert C certifies interior safe mean and does not falsely reject positive mean
    rng = np.random.Generator(np.random.PCG64(777))
    safe_samples = np.where(rng.random(1024) < 0.92, -0.35, 0.80)
    t_safe = HedgedBettingOneSidedTest(-0.50, 2.00, mu_0=0.0, null_direction="ge")
    t_safe.update_batch(safe_samples)
    assert t_safe.rejects(hurwitz_alpha_spending_delta(1, 0.05)) is True

    unsafe_samples = np.where(rng.random(1024) < 0.50, -0.10, 0.40)
    t_unsafe = HedgedBettingOneSidedTest(-0.50, 2.00, mu_0=0.0, null_direction="ge")
    t_unsafe.update_batch(unsafe_samples)
    assert t_unsafe.rejects(0.01) is False

    # SAASMatern52GP analytical gradient check, Dubrule LOO exactness, and zero-jitter PSD sampling
    X = rng.uniform(0.0, 1.0, size=(14, 6))
    y = np.sin(3.0 * X[:, 0]) + 0.5 * X[:, 1]
    v_obs = np.full(14, 0.01, dtype=np.float64)
    gp = SAASMatern52GP(max_iter=20).fit(X, y, obs_vars=v_obs)

    assert gp.y_norm is not None and gp.obs_vars_norm is not None
    diff = X[:, None, :] - X[None, :, :]
    diff_sq_2d = (diff * diff).reshape(14 * 14, 6)
    eye_n = np.eye(14, dtype=np.float64)
    th0 = np.array([0.1, -0.2, 0.3, 0.0, 0.2, -0.1, 0.15, -4.5], dtype=np.float64)
    val0, grad0 = gp._neg_log_post_fixed_tau(th0, 0.1, gp.y_norm, gp.obs_vars_norm, diff_sq_2d, eye_n, 6, -4.0)
    assert np.isfinite(val0)
    eps = 1e-6
    for idx in range(len(th0)):
        tp = th0.copy()
        tm = th0.copy()
        tp[idx] += eps
        tm[idx] -= eps
        vp, _ = gp._neg_log_post_fixed_tau(tp, 0.1, gp.y_norm, gp.obs_vars_norm, diff_sq_2d, eye_n, 6, -4.0)
        vm, _ = gp._neg_log_post_fixed_tau(tm, 0.1, gp.y_norm, gp.obs_vars_norm, diff_sq_2d, eye_n, 6, -4.0)
        assert abs(grad0[idx] - (vp - vm) / (2.0 * eps)) < 1e-4

    # Exact Dubrule LOO check against direct leave-one-out GLS solve on index 0
    assert gp.lengthscales is not None and gp.loo_mean_orig is not None
    K_full = _matern52_ard_kernel(X, X, gp.lengthscales, gp.signal_var) + np.diag(
        gp.obs_vars_norm + gp.noise_var + JITTER_DIAG
    )
    K_sub = K_full[1:, 1:]
    L_sub = cho_factor(K_sub, lower=True)
    ones = np.ones(13, dtype=np.float64)
    k_inv_1 = cho_solve(L_sub, ones)
    beta_sub = float(ones @ cho_solve(L_sub, gp.y_norm[1:])) / float(ones @ k_inv_1)
    pred0_norm = beta_sub + float(K_full[0, 1:] @ cho_solve(L_sub, gp.y_norm[1:] - beta_sub))
    pred0_orig = gp.y_mean + gp.y_std * pred0_norm
    assert abs(float(gp.loo_mean_orig[0]) - pred0_orig) < 1e-5

    # Zero-jitter exact rank-1 PSD sampling check
    u_vec = np.array([1.0, -2.0, 0.5, 3.0], dtype=np.float64)
    cov_rank1 = np.outer(u_vec, u_vec)
    draws = sample_exact_psd(np.zeros(4), cov_rank1, rng, n_samples=16)
    ratios = draws[:, 1] / draws[:, 0]
    assert np.allclose(ratios, -2.0, atol=1e-10)


def test_causal_no_lookahead_equal_cap_and_fail_closed_replay(tmp_path: Path) -> None:
    # Equal 18*R per-trigger cap across all 3 adaptive arms + causal periodic schedule
    assert PERIODIC_CHECKPOINT_EPOCHS == (3, 7, 11, 15, 19, 23)
    for arm in ("Covariate-Drift-Certified-Reopt", "Naive-PValue-Certified-Reopt", "SR-SWO"):
        assert episode_budget_for_arm(arm, DEFAULT_B_SIM, DEFAULT_B_SIM, DEFAULT_R_EVAL) == 18 * DEFAULT_R_EVAL
    assert (
        episode_budget_for_arm("Periodic-Certified-Reopt", DEFAULT_B_SIM, DEFAULT_B_SIM, DEFAULT_R_EVAL)
        == 6 * DEFAULT_R_EVAL
    )

    # Strict causal k -> k+1 check on DriftA: Epoch 13 MUST execute under x^{(13)} == x^{(0)}
    bench = build_c3_benchmark(
        "MultiEchelonInventory30D_Drift", "DriftA_IrrelevantShift_Then_AbruptBreach", R_test=512
    )
    res_sr = run_c3_arm("SR-SWO", bench, seed=0)
    dep = np.asarray(res_sr["raw_receipt"]["deployed_policies"], dtype=np.float64)
    ep_recs = res_sr["raw_receipt"]["epoch_records"]
    assert np.array_equal(dep[0], bench.x_init_deployed())
    assert np.array_equal(dep[12], bench.x_init_deployed())  # Epoch 13 operates x^{(0)} BEFORE end-of-13 repair!
    assert ep_recs[12]["triggered"] is True
    assert ep_recs[12]["switched_into_epoch"] is False
    assert ep_recs[12]["switched_for_next_epoch"] is True
    assert ep_recs[13]["switched_into_epoch"] is True
    assert ep_recs[-1]["triggered"] is False and ep_recs[-1]["switch_reason"] == "horizon_end"

    X_sim = np.asarray(res_sr["raw_receipt"]["X_sim_obs"], dtype=np.float64).reshape(-1, bench.dim)
    replayed = replay_c3_arm("SR-SWO", bench, seed=0, X_sim_obs=X_sim)
    assert np.allclose(dep, replayed["deployed_policies"])

    # Build a small custom cohort (1 seed x 4 cells, R_test=256, B_sim=6*256, R_eval=256) to test aggregator & tamper guards fast
    run_id = "c3_unit_test_v1"
    shards_dir = tmp_path / "shards"
    manifest = build_c3_manifest(
        run_id,
        repo_root=C3_ROOT,
        seeds=[0],
        B_sim=6 * 256,
        R_eval=256,
        R_test=256,
        n_cand=64,
    )
    manifest_p = tmp_path / "manifest.json"
    _write_json_exclusive(manifest_p, json.dumps(manifest, indent=2) + "\n")
    with pytest.raises(FileExistsError):
        _write_json_exclusive(manifest_p, "{}\n")

    first_shard_p = None
    for dom, prof in C3_CELLS:
        sh = run_c3_shard(
            dom,
            prof,
            0,
            run_id=run_id,
            code_sha256=manifest["code_sha256"],
            spec_sha256=manifest["spec_sha256"],
            jobs_sha256=manifest["jobs_sha256"],
            B_sim=6 * 256,
            R_eval=256,
            R_test=256,
            n_cand=64,
        )
        sp = shards_dir / shard_filename(dom, prof, 0)
        _write_json_exclusive(sp, json.dumps(sh) + "\n")
        if first_shard_p is None:
            first_shard_p = sp

    agg_ok = aggregate_c3_qual_probe(
        shards_dir, manifest_p, allow_custom_cohort=True, R_pop=4_000
    )
    assert agg_ok["cohort_complete"] is True
    assert agg_ok["n_shards_loaded"] == agg_ok["n_shards_verified"] == agg_ok["expected_total_shards"] == 4
    assert agg_ok["verdict"] in (probe.C3_QUAL_PASS_VERDICT, probe.C3_QUAL_FAIL_VERDICT)

    # Tamper 1: Falsify cached cum_safe_net_utility -> must fail closed!
    assert first_shard_p is not None
    orig_obj = _load_strict_json_object(first_shard_p)
    tampered = copy.deepcopy(orig_obj)
    tampered["arms"]["SR-SWO"]["cum_safe_net_utility"] += 50.0
    t_dir = tmp_path / "shards_tampered_util"
    for fp in shards_dir.glob("*.json"):
        obj = tampered if fp.name == first_shard_p.name else _load_strict_json_object(fp)
        _write_json_exclusive(t_dir / fp.name, json.dumps(obj) + "\n")
    agg_bad = aggregate_c3_qual_probe(t_dir, manifest_p, allow_custom_cohort=True, R_pop=4_000)
    assert agg_bad["verdict"] == "INVALID_COHORT"
    assert agg_bad["cohort_complete"] is False

    # Tamper 2: Falsify alpha_cert -> must fail closed!
    tampered_alpha = copy.deepcopy(orig_obj)
    tampered_alpha["arms"]["SR-SWO"]["alpha_cert"] = 0.25
    t_dir2 = tmp_path / "shards_tampered_alpha"
    for fp in shards_dir.glob("*.json"):
        obj = tampered_alpha if fp.name == first_shard_p.name else _load_strict_json_object(fp)
        _write_json_exclusive(t_dir2 / fp.name, json.dumps(obj) + "\n")
    agg_bad2 = aggregate_c3_qual_probe(t_dir2, manifest_p, allow_custom_cohort=True, R_pop=4_000)
    assert agg_bad2["verdict"] == "INVALID_COHORT"


@pytest.mark.parametrize("arm,budget", [("Periodic-Certified-Reopt", 12), ("SR-SWO", 6)])
def test_proposal_replay_rejects_injected_seed_and_swapped_thompson_rows(arm, budget) -> None:
    bench = build_c3_benchmark(*C3_CELLS[0], R_eval=1, R_test=1)
    receipt = run_c3_arm(arm, bench, seed=0, B_sim=budget, n_cand=8)
    kwargs = dict(
        B_sim=budget, n_cand=8, c_sw=probe.DEFAULT_C_SW, alpha_cert=probe.DEFAULT_ALPHA_CERT,
        arl_threshold=probe.DEFAULT_ARL_THRESHOLD, expected_x_sha=probe.compute_array_sha256(bench.x_init_deployed()),
    )
    probe._verify_arm_receipt(receipt, arm, bench, 0, **kwargs)
    raw = receipt["raw_receipt"]
    proposals = raw["X_sim_obs"]
    if arm == "Periodic-Certified-Reopt":
        assert raw["slot_records"][1]["role"] == "episode_init"
        proposals[1] = (0.5 * bench.x_init_deployed()).tolist()
    else:
        bo_rows = [i for i, rec in enumerate(raw["slot_records"]) if rec["role"] == "saas_scbo_step"]
        a, b = bo_rows
        proposals[a], proposals[b] = proposals[b], proposals[a]
    with pytest.raises(ValueError, match="X_sim_obs proposal mismatch"):
        probe._verify_arm_receipt(receipt, arm, bench, 0, **kwargs)


def test_arm_receipt_binds_evaluation_and_live_dimensions() -> None:
    bench = build_c3_benchmark(*C3_CELLS[0], R_eval=1, R_test=7, n_obs_live=4)
    arm = "Static-Incumbent"
    receipt = run_c3_arm(arm, bench, seed=0, B_sim=1)
    for field in ("R_test", "n_epochs", "n_obs_live"):
        expected = getattr(bench, field)
        assert type(receipt[field]) is int and receipt[field] == expected
        for value in (None, "nan", [], False, float(expected), expected + 1):
            changed = receipt.copy()
            if value is None:
                del changed[field]
            else:
                changed[field] = value
            with pytest.raises(ValueError, match=rf"arm\.{field}"):
                probe._verify_arm_receipt(
                    changed, arm, bench, 0, B_sim=1, c_sw=probe.DEFAULT_C_SW,
                    alpha_cert=probe.DEFAULT_ALPHA_CERT, arl_threshold=probe.DEFAULT_ARL_THRESHOLD,
                    expected_x_sha=probe.compute_array_sha256(bench.x_init_deployed()),
                )


@pytest.mark.parametrize("field", ["bootstrap_seed", "bootstrap_n_resamples"])
def test_manifest_binds_frozen_bootstrap(field, tmp_path) -> None:
    shards = tmp_path / "shards"
    shards.mkdir()
    manifest = build_c3_manifest("bootstrap_test")
    path = tmp_path / "manifest.json"
    for value in (manifest[field] + 1, False, float(manifest[field]), None):
        data = manifest.copy()
        if value is None:
            del data[field]
        else:
            data[field] = value
        path.write_text(json.dumps(data), encoding="utf-8")
        result = aggregate_c3_qual_probe(shards, path)
        assert result["verdict"] == "INVALID_COHORT"
        assert any(field in msg for msg in result["violations"])


def test_frozen_aggregate_cli_rejects_r_pop_override(tmp_path) -> None:
    shards = tmp_path / "shards"
    shards.mkdir()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(build_c3_manifest("r_pop_test")), encoding="utf-8")
    output = tmp_path / "result.json"
    proc = subprocess.run(
        [sys.executable, "-m", "experiments.run_c3_qual_probe", "aggregate", "--shards-dir", str(shards),
         "--manifest", str(manifest), "--out-json", str(output), "--r-pop", "199999"],
        cwd=C3_ROOT, capture_output=True, text=True,
    )
    assert proc.returncode == 2
    result = _load_strict_json_object(output)
    assert result["verdict"] == "INVALID_COHORT" and result["cohort_complete"] is False
    assert any("R_pop" in msg and "200000" in msg for msg in result["violations"])


def test_qualification_requires_positive_paired_lcbs_and_candidate_soundness(monkeypatch, tmp_path) -> None:
    # Score controlled verified outcomes. Gains of [0, 1] have a positive median but a zero 95% LCB.
    manifest = build_c3_manifest("gate_predicates", seeds=[0, 1], R_eval=1, R_test=1)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    shards = tmp_path / "shards"
    shards.mkdir()
    template = run_c3_arm("Static-Incumbent", build_c3_benchmark(*C3_CELLS[0], R_test=1), 0, B_sim=0)
    for dom, profile in C3_CELLS:
        for seed in manifest["seeds"]:
            key = dict(domain=dom, drift_profile=profile, seed=seed)
            (shards / shard_filename(dom, profile, seed)).write_text(json.dumps(key), encoding="utf-8")

    def verified_scores(key, manifest):
        seed = key["seed"]
        arms = {}
        for name in C3_ARMS:
            sr = name == "SR-SWO"
            arms[name] = dict(
                template, cum_safe_net_utility=seed if sr else 0,
                epoch_feasibility_rate=seed if sr else 0, any_candidate_false_certification=sr,
                pre_breach_false_alarm_triggers=1 if sr else 1 + seed,
                pre_breach_false_alarm_switches=0 if sr else 1,
                first_breach_detection_delay_epochs=0 if sr else seed,
            )
        return {**key, "arms": arms}, []

    monkeypatch.setattr(probe, "_reconstruct_and_verify_shard", verified_scores)
    result = aggregate_c3_qual_probe(shards, path, allow_custom_cohort=True, R_pop=32)
    gates = result["gates"]
    util = gates["gate1_net_utility_dominance"]
    assert util["all_4_cells_mean_and_median_pass"] and not util["domain_95lcb_and_median_pass"]
    cert = gates["gate2_nonstationary_safety_and_cert"]
    assert cert["overall_post_repair_false_certification_rate"] == 0
    assert cert["overall_candidate_false_certification_rate"] == 1 and not cert["post_repair_cert_soundness_pass"]
    assert not cert["feasibility_lift_vs_static_and_periodic_pass"]
    alarms = gates["gate3_false_alarm_and_delay_discipline"]
    assert alarms["false_alarm_switch_95lcb_pass"] and not alarms["false_alarm_trigger_95lcb_pass"]
    assert not alarms["faster_detection_than_periodic_95lcb_pass"]


def test_cluster_dispatcher_5root_disjointness_and_dry_run() -> None:
    assert len(FROZEN_REMOTE_ROOTS) == 5
    assert C3_GIT_BRANCH == "paper3/streaming-recert-swo"
    assert EXPLICIT_NODES == "node001,node002,node003,node004,node005,node006"

    paths = resolve_c3_run_paths("c3_qual_v1")
    canon_ok = [PurePosixPath(p) for p in (REMOTE_C3_ROOT, paths["run_dir"], *FROZEN_REMOTE_ROOTS)]
    _check_canonical_disjointness(canon_ok)

    # Overlapping subpath must raise RuntimeError
    bad_canon = [
        PurePosixPath(FROZEN_REMOTE_ROOTS[4] + "/nested_c3"),
        PurePosixPath(paths["run_dir"]),
        *(PurePosixPath(p) for p in FROZEN_REMOTE_ROOTS),
    ]
    with pytest.raises(RuntimeError):
        _check_canonical_disjointness(bad_canon)

    proc = subprocess.run(
        [sys.executable, "-m", "experiments.dispatch_c3_cluster", "submit", "--run-id", "c3_qual_v1", "--dry-run"],
        cwd=str(C3_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[C3 DRY RUN]" in proc.stdout
    assert "submit-cpu-batch" in proc.stdout
    assert "--use-total-cores" not in proc.stdout


def test_live_submit_requires_population_gate_before_staging(monkeypatch) -> None:
    gate = Mock(return_value={"all_gates_pass": False, "failures": ["2A margin"]})
    stage = Mock(side_effect=RuntimeError("reached branch verification"))
    monkeypatch.setattr(dispatcher, "verify_c3_population_regime_separation", gate)
    monkeypatch.setattr(dispatcher, "_verify_committed_branch_digests", stage)
    dispatcher.stage_and_submit_c3("c3_qual_v1", dry_run=True)
    gate.assert_not_called()
    with pytest.raises(RuntimeError, match="Gate 4.*2A margin"):
        dispatcher.stage_and_submit_c3("c3_qual_v1")
    gate.assert_called_once_with(R_pop=200_000)
    stage.assert_not_called()
    gate.return_value = {"all_gates_pass": True, "failures": []}
    with pytest.raises(RuntimeError, match="reached branch verification"):
        dispatcher.stage_and_submit_c3("c3_qual_v1")
    stage.assert_called_once()


def _mock_collection_scheduler(monkeypatch, paths, status, summary_bytes=b"", *, changed=False):
    events = []

    def run_on(node, cmd, **kwargs):
        assert node == "node001"
        if cmd.startswith("realpath -m -- "):
            roots = [dispatcher.REMOTE_C3_ROOT, paths["run_dir"], *FROZEN_REMOTE_ROOTS]
            assert cmd.split()[3:] == roots
            events.append("roots")
            return 0, "\n".join(roots), ""
        if "stat -c" in cmd:
            assert all(root in cmd for root in FROZEN_REMOTE_ROOTS)
            events.append("stat")
            return 0, "changed" if changed and events.count("stat") == 2 else "frozen", ""
        if "INCOMPLETE_COHORT" in cmd:
            assert events == ["roots", "stat"]
            return 0, status, ""
        assert "chmod -R a-w" in cmd and events[:2] == ["roots", "stat"]
        events.append("seal")
        return 0, hashlib.sha256(summary_bytes).hexdigest() + "  " + paths["summary_json"], ""

    monkeypatch.setattr(dispatcher, "_load_scheduler", lambda: Mock(run_on=run_on))
    return events


def test_collect_validates_existing_and_scheduled_summaries(monkeypatch, tmp_path) -> None:
    paths = resolve_c3_run_paths("c3_qual_v1")
    manifest = build_c3_manifest(paths["run_id"])
    keys = ("schema_version", "run_id", "expected_total_shards", "code_sha256", "spec_sha256", "jobs_sha256")
    summary = {key: manifest[key] for key in keys}
    summary.update(cohort_complete=True, n_shards_loaded=60, verdict="C3_QUAL_FAIL_EXHAUSTED_CANDIDATES")
    out = tmp_path / "published.json"

    def collect(raw, status="SUMMARY_EXISTS", *, changed=False):
        events = _mock_collection_scheduler(monkeypatch, paths, status, raw, changed=changed)

        def run(cmd, **kwargs):
            if "rsync" in cmd:
                data = {paths["manifest_file"]: json.dumps(manifest).encode(), paths["summary_json"]: raw}
                Path(cmd[-1]).write_bytes(data[cmd[-2].split(":", 1)[1]])
                return subprocess.CompletedProcess(cmd, 0)
            if "submit" in cmd:
                assert events == ["roots", "stat"] and "chmod -R a-w" in cmd[cmd.index("--cmd") + 1]
                return subprocess.CompletedProcess(cmd, 0, "submitted t31\n", "")
            assert "dispatch" in cmd or "wait-for" in cmd
            return subprocess.CompletedProcess(cmd, 0, "1 done, 0 failed, 0 cancelled", "")

        monkeypatch.setattr(dispatcher.subprocess, "run", run)
        try:
            dispatcher.collect_c3(paths["run_id"], str(out))
        finally:
            assert events == ["roots", "stat", "seal", "stat"]

    raw = json.dumps(summary).encode()
    invalid_json = [b"{", b"[]"]
    for extra in (b',"verdict":"C3_QUAL_FAIL_EXHAUSTED_CANDIDATES"}', b',"x":NaN}', b',"x":Infinity}', b',"x":1e999}'):
        invalid_json.append(raw[:-1] + extra)
    for invalid in invalid_json:
        with pytest.raises(ValueError):
            collect(invalid)
        assert not out.exists()
    wrong = {
        "schema_version": True, "run_id": "wrong_id", "n_shards_loaded": 59,
        "expected_total_shards": 59, "cohort_complete": 1, "verdict": "INVALID_COHORT",
        "code_sha256": "a" * 64, "spec_sha256": "b" * 64, "jobs_sha256": "c" * 64,
    }
    for field, value in wrong.items():
        with pytest.raises(ValueError, match=field):
            collect(json.dumps({**summary, field: value}).encode())
        assert not out.exists()
    with pytest.raises(RuntimeError, match="Isolation violation"):
        collect(raw, changed=True)
    assert not out.exists()
    for status in ("SUMMARY_EXISTS", "READY_TO_COLLECT"):
        if status == "READY_TO_COLLECT":
            raw = json.dumps({**summary, "verdict": "C3_QUAL_PASS_PROMOTE_FULL_PAPER"}).encode()
        collect(raw, status)
        assert out.read_bytes() == raw
        out.unlink()


def test_scheduled_collect_surfaces_invalid_cohort_log(monkeypatch, tmp_path) -> None:
    # Execute only the aggregate command against a malformed local fixture.
    monkeypatch.setattr(dispatcher, "REMOTE_C3_ROOT", str(tmp_path))
    monkeypatch.setattr(dispatcher, "REMOTE_PYTHON", sys.executable)
    paths = resolve_c3_run_paths("test_collect")
    paths["snap_dir"] = str(C3_ROOT)
    Path(paths["collect_dir"]).mkdir(parents=True)
    Path(paths["shards_dir"]).mkdir()
    Path(paths["manifest_file"]).write_text("{", encoding="utf-8")
    monkeypatch.setattr(dispatcher, "resolve_c3_run_paths", lambda _: paths)
    events = _mock_collection_scheduler(monkeypatch, paths, "READY_TO_COLLECT")
    run_local = subprocess.run
    task_log = ""

    def scheduler(cmd, **kwargs):
        nonlocal task_log
        action = cmd[2]
        if action == "submit":
            assert events == ["roots", "stat"]
            job = run_local(["bash", "-c", cmd[cmd.index("--cmd") + 1]], capture_output=True, text=True)
            assert job.returncode == 2
            task_log = job.stderr
            return subprocess.CompletedProcess(cmd, 0, "submitted t32\n", "")
        if action == "dispatch":
            return subprocess.CompletedProcess(cmd, 0)
        if action == "wait-for":
            return subprocess.CompletedProcess(cmd, 0, "0 done, 1 failed, 0 cancelled", "")
        assert action == "task-log" and cmd[3] == "t32"
        return subprocess.CompletedProcess(cmd, 0, task_log, "")

    monkeypatch.setattr(dispatcher.subprocess, "run", scheduler)
    out = tmp_path / "local.json"
    with pytest.raises(RuntimeError, match="INVALID_COHORT") as error:
        dispatcher.collect_c3(paths["run_id"], str(out))
    assert "manifest" in str(error.value).lower() and not out.exists()
    assert events == ["roots", "stat", "stat"]
