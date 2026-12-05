"""Warning-Strict Contract, Causal No-Lookahead, Replay, and Isolation Suite (`SR-SWO`)."""

from __future__ import annotations

import copy
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys

import numpy as np
import pytest
from scipy.linalg import cho_factor, cho_solve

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


def test_population_regime_separation_and_anti_static_midpoint() -> None:
    res = verify_c3_population_regime_separation(R_pop=200_000, conf_level=0.999)
    assert res["all_gates_pass"] is True, f"Population gate failed: {res['failures']}"
    for dom in ALL_DOMAINS:
        drec = res["domains"][dom]
        assert drec["regime1_single_epoch_ks_trigger_rate"] >= 0.95
        assert drec["regimes"]["Regime2A_PrimaryBreach"]["convex_2A_2B_split"]["max_viol_hoeff_lcb"] > 0.05
        assert drec["regimes"]["Regime2B_SecondaryBreach"]["convex_2A_2B_split"]["max_viol_hoeff_lcb"] > 0.05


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
    assert agg_ok["n_shards_verified"] == 4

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
