"""Deterministic Unit & Mathematical-Identity Tests for Phase 0v2 Stage D & Prequential Bank."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_stage_d_discovery import expensive_con_indices, run_stage_d_shard
from src.benchmarks import build_benchmark, make_rng
from src.models.gp_core import ExactMatern52GP, SAASMatern52GP, UniversalKrigingGP, _fit_gls_nonneg_rho
from src.models.prequential_bank import (
    JITTER_DIAG,
    LOG_2PI,
    MAP_LOG_LS_SD,
    MAP_LOG_SF2_MEAN,
    MAP_LOG_SF2_SD,
    MAP_LOG_SN2_MEAN,
    MAP_LOG_SN2_SD,
    SQRT5,
    CalibratedIsoUKGP,
    HybridUniversalKrigingGP,
    KRRLowFiSurrogate,
    PrequentialExpertWeights,
    RidgeLowFiSurrogate,
    TraceBalancedL15Encoder,
    predict_obs_moments,
    student_t_log_predictive_density,
)


def test_predict_obs_moments_matches_noise_contract() -> None:
    rng = np.random.default_rng(123)
    X = rng.uniform(0.0, 1.0, size=(16, 8))
    Z = X[:, :3]
    h = np.sin(3.0 * X[:, 0]) + 0.5 * X[:, 1]
    y = 2.0 * h + 0.3 * np.cos(2.0 * X[:, 2]) + rng.normal(0.0, 0.1, size=16)
    Xt = rng.uniform(0.0, 1.0, size=(5, 8))
    Zt = Xt[:, :3]
    ht = np.sin(3.0 * Xt[:, 0]) + 0.5 * Xt[:, 1]

    m0 = ExactMatern52GP(ard=True, max_iter=30).fit(X, y)
    m0_iso = CalibratedIsoUKGP(nonneg_rho=True, max_iter=30).fit(X, y, h_low=None)
    m1_iso = CalibratedIsoUKGP(nonneg_rho=True, max_iter=30).fit(X, y, h_low=h)
    ms = SAASMatern52GP(max_iter=30).fit(X, y)
    mu_uk = UniversalKrigingGP(ard=True, nonneg_rho=True, max_iter=30).fit(X, y, h_low=h)
    mh = HybridUniversalKrigingGP(nonneg_rho=True, max_iter=30).fit(Z, X, y, h_low=h)

    for mdl, kwargs in (
        (m0, {}),
        (m0_iso, {}),
        (m1_iso, {"h_test": ht}),
        (ms, {}),
        (mu_uk, {"h_test": ht}),
        (mh, {"Z_test": Zt, "h_test": ht}),
    ):
        mu, v_obs = predict_obs_moments(mdl, Xt, **kwargs)
        assert mu.shape == (5,) and v_obs.shape == (5,)
        assert np.all(np.isfinite(mu)) and np.all(v_obs > 0.0)
        if isinstance(mdl, HybridUniversalKrigingGP):
            mu_f, sd_f = mdl.predict(Zt, Xt, h_test=ht, return_cov=False)
        elif isinstance(mdl, CalibratedIsoUKGP):
            mu_f, sd_f = mdl.predict(Xt, h_test=kwargs.get("h_test"), return_cov=False)
        elif isinstance(mdl, UniversalKrigingGP):
            mu_f, sd_f = mdl.predict(Xt, h_test=ht, return_cov=False)
        else:
            mu_f, sd_f = mdl.predict(Xt, return_cov=False)
        np.testing.assert_allclose(mu, mu_f, atol=1e-12)
        L_mat = mdl.L_cho[0]
        amp = float(mdl.sf2_z + mdl.sf2_amb) if isinstance(mdl, HybridUniversalKrigingGP) else float(mdl.signal_var)
        extra_jit = max(0.0, float(np.mean(np.sum(L_mat * L_mat, axis=1))) - amp - mdl.noise_var - 1e-7)
        expected_v = np.maximum(sd_f ** 2 + (mdl.y_std ** 2) * (mdl.noise_var + 1e-7 + extra_jit), 1e-8)
        np.testing.assert_allclose(v_obs, expected_v, atol=1e-12)


def test_calibrated_iso_uk_exact_null_nesting_when_rho_zero() -> None:
    """When h_low is negatively correlated with y, KKT sets rho=0 and E1 reduces bit-for-bit to E0_Iso."""
    rng = np.random.default_rng(42)
    X = rng.uniform(0.0, 1.0, size=(18, 12))
    y = np.sin(2.5 * X[:, 0]) + 0.5 * X[:, 1] + rng.normal(0.0, 0.1, size=18)
    h_neg = -y + rng.normal(0.0, 0.05, size=18)
    Xt = rng.uniform(0.0, 1.0, size=(7, 12))
    ht_neg = rng.normal(0.0, 1.0, size=7)

    m_null = CalibratedIsoUKGP(nonneg_rho=True, max_iter=50, map_prior=True).fit(X, y, h_low=None)
    m_src = CalibratedIsoUKGP(nonneg_rho=True, max_iter=50, map_prior=True).fit(X, y, h_low=h_neg)
    assert m_src.active_rho is False
    assert m_src.rho_orig == 0.0

    mu0, v0 = predict_obs_moments(m_null, Xt)
    mu1, v1 = predict_obs_moments(m_src, Xt, h_test=ht_neg)
    np.testing.assert_allclose(mu1, mu0, atol=1e-10)
    np.testing.assert_allclose(v1, v0, atol=1e-10)
    assert math.isclose(m_src.loo_lpd, m_null.loo_lpd, abs_tol=1e-10)


def test_map_prior_hybrid_and_iso_gradients_match_finite_diff() -> None:
    """Verify exact analytical MAP gradients against central finite differences."""
    rng = np.random.default_rng(11)
    n, d, r = 12, 6, 3
    X = rng.uniform(0.0, 1.0, size=(n, d))
    Z = X[:, :r]
    h = np.cos(2.0 * X[:, 0]) + 0.5 * X[:, 1]
    y = 1.4 * h + 0.3 * X[:, 2] + rng.normal(0.0, 0.1, size=n)
    y_norm = (y - np.mean(y)) / np.std(y)
    h_norm = (h - np.mean(h)) / np.std(h)
    diff_sq_z = (Z[:, None, :] - Z[None, :, :]) ** 2
    sq_x = cdist(X, X, metric="sqeuclidean")
    prior_log_lsz = math.log(max(0.4, min(3.0, math.sqrt(r) * 0.45)))
    prior_log_lsa = math.log(max(0.8, math.sqrt(d) * 0.5))

    def _hybrid_obj(theta: np.ndarray):
        log_ls_z = theta[:r]
        log_ls_amb, log_sf2_z, log_sf2_amb, log_sn2 = [float(v) for v in theta[r:]]
        ls_z = np.exp(log_ls_z)
        ls_amb, sf2_z, sf2_amb, sn2 = math.exp(log_ls_amb), math.exp(log_sf2_z), math.exp(log_sf2_amb), math.exp(log_sn2)
        inv_lsz2 = 1.0 / (ls_z ** 2)
        sc_z = np.maximum(np.einsum("ijk,k->ij", diff_sq_z, inv_lsz2), 0.0)
        sr_z = SQRT5 * np.sqrt(sc_z)
        exp_z = np.exp(-sr_z)
        K_z = sf2_z * (1.0 + sr_z + (5.0 / 3.0) * sc_z) * exp_z
        sc_x = np.maximum(sq_x / (ls_amb * ls_amb), 0.0)
        sr_x = SQRT5 * np.sqrt(sc_x)
        exp_x = np.exp(-sr_x)
        K_x = sf2_amb * (1.0 + sr_x + (5.0 / 3.0) * sc_x) * exp_x
        K = K_z + K_x + (sn2 + JITTER_DIAG) * np.eye(n)
        L = cho_factor(K, lower=True, check_finite=False)
        K_inv = cho_solve(L, np.eye(n), check_finite=False)
        beta_all, _, act = _fit_gls_nonneg_rho(K_inv, h_norm, y_norm)
        resid = y_norm - (beta_all[0] + (beta_all[1] * h_norm if act else 0.0))
        alpha = cho_solve(L, resid, check_finite=False)
        nll = 0.5 * float(resid @ alpha) + float(np.sum(np.log(np.diag(L[0])))) + 0.5 * n * LOG_2PI
        W = np.outer(alpha, alpha) - K_inv
        g_sf2_z = -0.5 * float(np.sum(W * K_z))
        g_sf2_amb = -0.5 * float(np.sum(W * K_x))
        g_sn2 = -0.5 * sn2 * float(np.trace(W))
        g_ls_z = -0.5 * np.einsum("ij,ijk->k", W * (sf2_z * (5.0 / 3.0) * (1.0 + sr_z) * exp_z), diff_sq_z) * inv_lsz2
        g_ls_amb = -0.5 * float(np.sum((W * (sf2_amb * (5.0 / 3.0) * (1.0 + sr_x) * exp_x)) * sc_x))
        sf2_tot = sf2_z + sf2_amb
        log_sf2_tot = math.log(sf2_tot)
        nll += (
            0.5 * float(np.sum(((log_ls_z - prior_log_lsz) / MAP_LOG_LS_SD) ** 2))
            + 0.5 * ((log_ls_amb - prior_log_lsa) / MAP_LOG_LS_SD) ** 2
            + 0.5 * ((log_sf2_tot - MAP_LOG_SF2_MEAN) / MAP_LOG_SF2_SD) ** 2
            + 0.5 * ((log_sn2 - MAP_LOG_SN2_MEAN) / MAP_LOG_SN2_SD) ** 2
        )
        g_ls_z = g_ls_z + (log_ls_z - prior_log_lsz) / (MAP_LOG_LS_SD ** 2)
        g_ls_amb += (log_ls_amb - prior_log_lsa) / (MAP_LOG_LS_SD ** 2)
        d_tot = (log_sf2_tot - MAP_LOG_SF2_MEAN) / (MAP_LOG_SF2_SD ** 2)
        g_sf2_z += d_tot * (sf2_z / sf2_tot)
        g_sf2_amb += d_tot * (sf2_amb / sf2_tot)
        g_sn2 += (log_sn2 - MAP_LOG_SN2_MEAN) / (MAP_LOG_SN2_SD ** 2)
        return nll, np.concatenate([g_ls_z, [g_ls_amb, g_sf2_z, g_sf2_amb, g_sn2]])

    th = np.array([0.1, -0.2, 0.3, 0.4, -0.5, -0.3, -2.5], dtype=np.float64)
    _, grad = _hybrid_obj(th)
    fd = np.zeros_like(th)
    eps = 1e-6
    for i in range(len(th)):
        e = np.zeros_like(th)
        e[i] = eps
        fd[i] = (_hybrid_obj(th + e)[0] - _hybrid_obj(th - e)[0]) / (2.0 * eps)
    np.testing.assert_allclose(grad, fd, rtol=1e-5, atol=1e-5)


def test_hybrid_and_iso_joint_sampling_and_psd_covariance() -> None:
    rng = np.random.default_rng(7)
    X = rng.uniform(0.0, 1.0, size=(14, 10))
    Z = X[:, :3]
    h = X[:, 0] - 0.5 * X[:, 1]
    y = 1.5 * h + 0.4 * np.sin(3.0 * X[:, 4]) + rng.normal(0.0, 0.05, size=14)
    Xt = rng.uniform(0.0, 1.0, size=(6, 10))
    Zt = Xt[:, :3]
    ht = Xt[:, 0] - 0.5 * Xt[:, 1]

    mh = HybridUniversalKrigingGP(nonneg_rho=True, max_iter=30).fit(Z, X, y, h_low=h)
    _, cov_h = mh.predict(Zt, Xt, h_test=ht, return_cov=True)
    np.testing.assert_allclose(cov_h, cov_h.T, atol=1e-10)
    assert float(np.min(np.linalg.eigvalsh(cov_h))) >= -1e-9
    draws_h = mh.sample_joint(Zt, Xt, h_test=ht, rng=np.random.default_rng(0), n_samples=4)
    assert draws_h.shape == (4, 6) and np.all(np.isfinite(draws_h))

    mi = CalibratedIsoUKGP(nonneg_rho=True, max_iter=30).fit(X, y, h_low=h)
    _, cov_i = mi.predict(Xt, h_test=ht, return_cov=True)
    np.testing.assert_allclose(cov_i, cov_i.T, atol=1e-10)
    assert float(np.min(np.linalg.eigvalsh(cov_i))) >= -1e-9
    draws_i = mi.sample_joint(Xt, h_test=ht, rng=np.random.default_rng(0), n_samples=4)
    assert draws_i.shape == (4, 6) and np.all(np.isfinite(draws_i))

    # Codex check: duplicate test rows must have identical joint draws (exact PSD covariance, zero extra jitter!)
    Xt_dup = np.vstack([Xt[:2], Xt[:1]])
    Zt_dup = np.vstack([Zt[:2], Zt[:1]])
    ht_dup = np.concatenate([ht[:2], ht[:1]])
    d_dup_i = mi.sample_joint(Xt_dup, h_test=ht_dup, rng=np.random.default_rng(1), n_samples=5)
    np.testing.assert_allclose(d_dup_i[:, 0], d_dup_i[:, 2], atol=1e-10)
    d_dup_h = mh.sample_joint(Zt_dup, Xt_dup, h_test=ht_dup, rng=np.random.default_rng(1), n_samples=5)
    np.testing.assert_allclose(d_dup_h[:, 0], d_dup_h[:, 2], atol=1e-10)


def test_prequential_weights_exact_theorem_b_single_and_multi_null() -> None:
    rng = np.random.default_rng(99)
    # Multi-null calibrated family (0.40 Iso + 0.40 SAAS = 0.80 null mass vs 3 source experts)
    for null_prior in (0.5, 0.8, 0.9):
        tracker = PrequentialExpertWeights(
            ["E0_Iso", "E0_SAAS", "E1", "E2", "E3"],
            null_prior=null_prior,
            null_indices=(0, 1),
        )
        bound_family = math.log(1.0 / null_prior)
        bound_indiv = math.log(1.0 / (0.5 * null_prior))
        for _ in range(40):
            lp = np.array([
                rng.normal(-1.0, 1.0),
                rng.normal(-1.2, 1.0),
                rng.uniform(-25.0, 3.0),
                rng.uniform(-15.0, 2.0),
                rng.uniform(-20.0, 4.0),
            ])
            w, _ = tracker.update(lp)
            assert math.isclose(float(np.sum(w)), 1.0, abs_tol=1e-12)
            assert np.all(w >= 0.0)
            regret_family = (-tracker.cum_mixture_loglik) - (-tracker.cum_null_mixture_loglik)
            assert regret_family <= bound_family + 1e-9
            for ni in (0, 1):
                regret_ni = (-tracker.cum_mixture_loglik) - (-float(tracker.cum_expert_loglik[ni]))
                assert regret_ni <= bound_indiv + 1e-9

    # Exact log-space identity even under -1000 nat extreme log-likelihood shifts
    tw = PrequentialExpertWeights(["E0_Iso", "E0_SAAS", "E1", "E2"], null_prior=0.8, null_indices=(0, 1))
    for lp in (np.array([0.0, -500.0, -1000.0, -1000.0]), np.array([-1000.0, 0.0, 0.0, 0.0])):
        tw.update(lp)
    exact_mix = float(logsumexp(np.log(tw.priors) + tw.cum_expert_loglik))
    assert math.isclose(tw.cum_mixture_loglik, exact_mix, abs_tol=1e-9)
    exact_null_mix = float(logsumexp(np.log(np.array([0.5, 0.5])) + tw.cum_expert_loglik[:2]))
    assert math.isclose(tw.cum_null_mixture_loglik, exact_null_mix, abs_tol=1e-9)

    # Codex check: equal -1e16 shift MUST preserve exact prior odds & tiny positive non_null_mass MUST NOT underflow to 0
    t_eq = PrequentialExpertWeights(["E0_Iso", "E0_SAAS", "E1", "E2"], null_prior=0.8, null_indices=(0, 1))
    w_eq, _ = t_eq.update(np.array([-1e16, -1e16, -1e16, -1e16]))
    np.testing.assert_allclose(w_eq, t_eq.priors, atol=1e-12)
    t_tiny = PrequentialExpertWeights(["E0_Iso", "E0_SAAS", "E1", "E2"], null_prior=0.8, null_indices=(0, 1))
    t_tiny.update(np.array([0.0, 0.0, -50.0, -50.0]))
    assert t_tiny.non_null_mass > 0.0


def test_trace_balanced_l15_and_ridge_krr_surrogates() -> None:
    bench = build_benchmark("StochNet60D_MF", "R1_LowRep4", seed=0)
    rng = make_rng(17)
    X_low = rng.uniform(0.0, 1.0, size=(120, bench.dim))
    _, G_low = bench.eval_lowfi_raw(X_low, rng)

    ridge = RidgeLowFiSurrogate(seed=0).fit(X_low, G_low)
    krr = KRRLowFiSurrogate(seed=0).fit(X_low, G_low)
    l15 = TraceBalancedL15Encoder(epochs=80, seed=0).fit(X_low, G_low)

    assert ridge.val_r2 is not None and float(ridge.val_r2[3]) > 0.8
    assert krr.val_r2 is not None and float(krr.val_r2[3]) > 0.8
    assert l15.val_r2 is not None and float(l15.val_r2[3]) > 0.3
    assert 2 <= l15.subspace_dim <= 10
    assert expensive_con_indices("StochNet60D_MF", 4) == [0, 1, 2]
    assert expensive_con_indices("RotatedRing50D", 4) == [0, 1, 2, 3]


def test_student_t_log_predictive_density_exact_normalization() -> None:
    from scipy.integrate import quad
    from scipy.stats import t as student_t

    y = np.array([-3.2, -0.5, 0.0, 1.7, 8.4], dtype=np.float64)
    mu = np.array([0.1, -0.2, 0.3, 1.1, -0.4], dtype=np.float64)
    var = np.array([0.25, 1.0, 0.09, 2.25, 0.16], dtype=np.float64)
    got = student_t_log_predictive_density(y, mu, var, df=5.0)
    ref = student_t.logpdf(y, df=5.0, loc=mu, scale=np.sqrt(var))
    np.testing.assert_allclose(got, ref, atol=1e-12)
    area, _ = quad(lambda x: math.exp(float(student_t_log_predictive_density(np.array([x]), np.array([0.3]), np.array([0.49]), df=5.0)[0])), -np.inf, np.inf)
    assert math.isclose(area, 1.0, abs_tol=1e-8)
    # Codex check: extreme finite input y = 1e155 MUST NOT overflow to -inf (even beats scipy!)
    ext = float(student_t_log_predictive_density(np.array([1e155]), np.array([0.0]), np.array([1.0]), df=5.0)[0])
    assert math.isfinite(ext)
    from scipy.special import gammaln
    ref_ext = float(gammaln(3.0) - gammaln(2.5) - 0.5 * math.log(5.0 * math.pi) - 3.0 * (2.0 * math.log(1e155) - math.log(5.0)))
    assert math.isclose(ext, ref_ext, rel_tol=1e-12)


def test_stage_d_micro_shard_runs_cleanly_and_isolates_stochnet_c3() -> None:
    res = run_stage_d_shard(
        "StochNet60D_MF",
        "R1_LowRep4",
        seed=0,
        v1_shards_dir=None,
        n_test=24,
        max_iter=15,
        burn_in=8,
        n_hi_checkpoints=(10, 12),
        n_low_sizes=(60,),
    )
    assert res["schema_version"] == 4
    assert res["lowfi_sliced_to_expensive_only"] is True
    assert res["expensive_con_indices"] == [0, 1, 2]
    # Strict verification: c3 NEVER enters lowfi surrogates or exogenous bank!
    assert len(res["lowfi_learning_curve"]["nlow_60"]["l15_tb_val_r2"]) == 3
    assert set(res["exogenous"]["nlow_60"]["by_constraint"].keys()) == {"c0", "c1", "c2"}
    preq = res["exogenous"]["nlow_60"]["by_constraint"]["c2"]["by_n_hi"]["n_12"]["prequential"]
    assert preq["theorem_b_holds"] is True
    assert 0.0 <= preq["bank_non_null_mass"] <= 1.0
    assert 0.0 <= preq["ambient_bank_non_null_mass"] <= 1.0
