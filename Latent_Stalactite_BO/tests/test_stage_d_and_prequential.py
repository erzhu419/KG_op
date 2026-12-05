"""Deterministic Unit & Mathematical-Identity Tests for Phase 0v2 Stage D & Prequential Bank."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_stage_d_discovery import run_stage_d_shard
from src.benchmarks import build_benchmark, make_rng
from src.models.gp_core import ExactMatern52GP, SAASMatern52GP, UniversalKrigingGP
from src.models.prequential_bank import (
    HybridUniversalKrigingGP,
    KRRLowFiSurrogate,
    PrequentialExpertWeights,
    RidgeLowFiSurrogate,
    TraceBalancedL15Encoder,
    predict_obs_moments,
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
    ms = SAASMatern52GP(max_iter=30).fit(X, y)
    mu_uk = UniversalKrigingGP(ard=True, nonneg_rho=True, max_iter=30).fit(X, y, h_low=h)
    mh = HybridUniversalKrigingGP(nonneg_rho=True, max_iter=30).fit(Z, X, y, h_low=h)

    for mdl, kwargs in (
        (m0, {}),
        (ms, {}),
        (mu_uk, {"h_test": ht}),
        (mh, {"Z_test": Zt, "h_test": ht}),
    ):
        mu, v_obs = predict_obs_moments(mdl, Xt, **kwargs)
        assert mu.shape == (5,) and v_obs.shape == (5,)
        assert np.all(np.isfinite(mu)) and np.all(v_obs > 0.0)
        # Check exact identity vs latent prediction + y_std^2 * (noise_var + 1e-7)
        if isinstance(mdl, HybridUniversalKrigingGP):
            mu_f, sd_f = mdl.predict(Zt, Xt, h_test=ht, return_cov=False)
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


def test_hybrid_uk_joint_sampling_and_psd_covariance() -> None:
    rng = np.random.default_rng(7)
    X = rng.uniform(0.0, 1.0, size=(14, 10))
    Z = X[:, :3]
    h = X[:, 0] - 0.5 * X[:, 1]
    y = 1.5 * h + 0.4 * np.sin(3.0 * X[:, 4]) + rng.normal(0.0, 0.05, size=14)
    mh = HybridUniversalKrigingGP(nonneg_rho=True, max_iter=30).fit(Z, X, y, h_low=h)
    Xt = rng.uniform(0.0, 1.0, size=(6, 10))
    Zt = Xt[:, :3]
    ht = Xt[:, 0] - 0.5 * Xt[:, 1]
    mu, cov = mh.predict(Zt, Xt, h_test=ht, return_cov=True)
    assert cov.shape == (6, 6)
    np.testing.assert_allclose(cov, cov.T, atol=1e-10)
    eigvals = np.linalg.eigvalsh(cov)
    assert float(np.min(eigvals)) >= -1e-9
    draws = mh.sample_joint(Zt, Xt, h_test=ht, rng=np.random.default_rng(0), n_samples=4)
    assert draws.shape == (4, 6) and np.all(np.isfinite(draws))


def test_prequential_weights_exact_theorem_b_pathwise_bound() -> None:
    rng = np.random.default_rng(99)
    for null_prior in (0.5, 0.8, 0.9):
        tracker = PrequentialExpertWeights(["E0", "E1", "E2", "E3"], null_prior=null_prior)
        bound = math.log(1.0 / null_prior)
        for _ in range(40):
            # Adversarial log densities: source experts alternate between terrible (-25) and strong (+3)
            lp = np.array([rng.normal(-1.0, 1.0), rng.uniform(-25.0, 3.0), rng.uniform(-15.0, 2.0), rng.uniform(-20.0, 4.0)])
            w, _ = tracker.update(lp)
            assert math.isclose(float(np.sum(w)), 1.0, abs_tol=1e-12)
            assert np.all(w >= 0.0)
            regret_vs_e0 = (-tracker.cum_mixture_loglik) - (-float(tracker.cum_expert_loglik[0]))
            assert regret_vs_e0 <= bound + 1e-9

    # Exact log-space identity even under -1000 nat extreme log-likelihood shifts (Codex check!)
    from scipy.special import logsumexp
    tw = PrequentialExpertWeights(["E0", "E1", "E2", "E3"], null_prior=0.8)
    for lp in (np.array([0.0, -1000.0, -1000.0, -1000.0]), np.array([-1000.0, 0.0, 0.0, 0.0])):
        tw.update(lp)
    exact_mix = float(logsumexp(np.log(tw.priors) + tw.cum_expert_loglik))
    assert math.isclose(tw.cum_mixture_loglik, exact_mix, abs_tol=1e-9)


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


def test_stage_d_micro_shard_runs_cleanly() -> None:
    res = run_stage_d_shard(
        "CoupledTrig50D",
        "R1_Aligned",
        seed=0,
        v1_shards_dir=None,
        n_test=24,
        max_iter=15,
        n_hi_checkpoints=(8, 10),
        n_low_sizes=(60,),
    )
    assert res["domain"] == "CoupledTrig50D"
    preq = res["exogenous"]["nlow_60"]["by_constraint"]["c0"]["by_n_hi"]["n_10"]["prequential"]
    assert preq["theorem_b_holds"] is True
    assert 0.0 <= preq["bank_non_null_mass"] <= 1.0
