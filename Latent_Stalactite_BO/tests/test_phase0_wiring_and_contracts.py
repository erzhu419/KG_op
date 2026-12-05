"""Deterministic Unit, Mathematical-Identity, Isolation & P0 Regression Tests for Paper 3."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.linalg import cho_factor, cho_solve

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.dispatch_phase0_cluster import validate_run_id
from experiments.run_phase0_kill_gate import aggregate_shards, compute_code_provenance_sha256
from src.benchmarks import build_benchmark
from src.models.gp_core import (
    ExactMatern52GP,
    SAASMatern52GP,
    UniversalKrigingGP,
    _exact_per_fold_constrained_loo,
    _matern52_ard_kernel,
    _safe_cholesky,
)
from src.models.l15_stalactite import LOOGatedConstraintModel
from src.optimizers.arms import ALL_ARMS, _SCBOTrustRegion, run_arm


def test_strict_isolation_no_paper1_paper2_imports() -> None:
    """Paper 3 code MUST NOT import anything from Paper 1 or Paper 2 packages."""
    forbidden = ("sc_olh_kg", "sc-olh-kg", "bidirectional_meta_pruner", "track_c_rover", "track_a_")
    for folder in (ROOT / "src", ROOT / "experiments"):
        for py in folder.rglob("*.py"):
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [a.name.lower() for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module.lower()]
                else:
                    continue
                for nm in names:
                    for bad in forbidden:
                        assert bad not in nm, f"Forbidden cross-paper import {nm!r} in {py}"


def test_anti_cheating_no_handcoded_poly_basis() -> None:
    """Layer-1.5 Stalactite learner & optimizer MUST NOT use hand-coded polynomial features."""
    forbidden_tokens = ("_poly2", "PolynomialFeatures", "(X - 0.5) ** 2", "(x - 0.5) ** 2")
    for rel in ("src/models/l15_stalactite.py", "src/optimizers/arms.py"):
        txt = (ROOT / rel).read_text(encoding="utf-8")
        for tok in forbidden_tokens:
            assert tok not in txt, f"Hand-coded polynomial token {tok!r} found in {rel}"
        ast.parse(txt)


def test_p0_1_cholesky_joint_sampling_exact_covariance() -> None:
    """P0-1 regression: _safe_cholesky must zero upper triangle so L @ L^T == cov exactly."""
    cov = np.array([[4.0, 2.0, -1.0], [2.0, 5.0, 0.5], [-1.0, 0.5, 3.0]], dtype=np.float64)
    L, lower = _safe_cholesky(cov, base_jitter=1e-12)
    assert lower is True
    assert np.allclose(np.triu(L, k=1), 0.0), "Upper triangle of Cholesky factor must be zero!"
    np.testing.assert_allclose(L @ L.T, cov, atol=1e-9)

    # Empirical covariance of ExactMatern52GP.sample_joint matches predict(return_cov=True)
    rng = np.random.default_rng(101)
    X_tr = rng.uniform(0.0, 1.0, size=(12, 3))
    y_tr = np.sin(3.0 * X_tr[:, 0]) + 0.5 * X_tr[:, 1]
    gp = ExactMatern52GP(ard=True, max_iter=40).fit(X_tr, y_tr)
    X_te = rng.uniform(0.0, 1.0, size=(4, 3))
    mu_true, cov_true = gp.predict(X_te, return_cov=True)
    draws = gp.sample_joint(X_te, np.random.default_rng(7), n_samples=6000)
    emp_cov = np.cov(draws, rowvar=False)
    np.testing.assert_allclose(np.mean(draws, axis=0), mu_true, atol=0.05)
    np.testing.assert_allclose(emp_cov, cov_true, atol=0.06)


def test_p0_2_partially_closed_l15_gate_no_crash() -> None:
    """P0-2 regression: partially closed weights [0.85, 0.0, 0.15] must predict & sample cleanly."""
    rng = np.random.default_rng(42)
    X_hi = rng.uniform(0.0, 1.0, size=(14, 8))
    Z_hi = X_hi[:, :3]
    h_hi = np.sin(2.0 * Z_hi[:, 0]) + 0.5 * Z_hi[:, 1]
    y_hi = 0.8 * h_hi + rng.normal(0.0, 0.1, size=14)
    gm = LOOGatedConstraintModel(conservative_null_prior=1.5, use_latent_subspace=True).fit(
        X_hi, y_hi, Z_hi=Z_hi, h_low_hi=h_hi, lowfi_valid=True
    )
    # Force partially closed weights below 0.25 proposal threshold
    gm.weights = np.array([0.8551, 0.0, 0.1449], dtype=np.float64)
    X_te = rng.uniform(0.0, 1.0, size=(20, 8))
    Z_te = X_te[:, :3]
    h_te = np.sin(2.0 * Z_te[:, 0]) + 0.5 * Z_te[:, 1]
    mu, sd, pf = gm.predict_moments_and_pfeas(X_te, Z_test=Z_te, h_test=h_te)
    assert mu.shape == (20,) and np.all(np.isfinite(mu)) and np.all(sd > 0.0)
    assert np.all((pf >= 0.0) & (pf <= 1.0))
    for k in range(30):
        draw = gm.sample_bma_joint(X_te, Z_test=Z_te, h_test=h_te, rng=np.random.default_rng(k))
        assert draw.shape == (20,) and np.all(np.isfinite(draw))


def test_p0_3_per_fold_constrained_loo_matches_bruteforce_sign_flip() -> None:
    """P0-3 regression: per-fold active-set constrained LOO matches brute-force refit even on sign flip."""
    # Construct n=7 dataset where full-data GLS has rho > 0, but deleting i=0 flips rho_{-0} <= 0!
    n = 7
    K = np.eye(n, dtype=np.float64)
    K_inv = np.eye(n, dtype=np.float64)
    h = np.array([3.0, -1.0, 1.0, -1.0, 1.0, -0.5, 0.5], dtype=np.float64)
    y = np.array([2.5, 0.6, -0.5, 0.4, -0.6, 0.2, -0.2], dtype=np.float64)

    loo_m, loo_v = _exact_per_fold_constrained_loo(K, K_inv, h, y, nonneg_rho=True)

    # Brute-force fold-by-fold constrained refit
    bf_m = np.zeros(n)
    bf_v = np.zeros(n)
    for i in range(n):
        idx = np.arange(n) != i
        hm, ym = h[idx], y[idx]
        Hm = np.column_stack([np.ones(n - 1), hm])
        beta2 = np.linalg.lstsq(Hm, ym, rcond=None)[0]
        if beta2[1] > 0.0:
            A_inv = np.linalg.inv(Hm.T @ Hm)
            hi_row = np.array([1.0, h[i]])
            bf_m[i] = float(hi_row @ beta2)
            bf_v[i] = float(1.0 + hi_row @ A_inv @ hi_row)
        else:
            bf_m[i] = float(np.mean(ym))
            bf_v[i] = float(1.0 + 1.0 / (n - 1))

    np.testing.assert_allclose(loo_m, bf_m, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(loo_v, bf_v, atol=1e-10, rtol=1e-10)

    # Also verify full UniversalKrigingGP LOO against brute force with correlated Matérn kernel
    rng = np.random.default_rng(1234)
    n2, r2 = 16, 4
    Z = rng.uniform(0.0, 1.0, size=(n2, r2))
    h2 = np.sin(2.5 * Z[:, 0]) + 0.5 * Z[:, 1]
    y2 = 1.3 * h2 - 0.4 + 0.3 * np.cos(3.0 * Z[:, 2]) + rng.normal(0.0, 0.05, size=n2)
    uk = UniversalKrigingGP(ard=True, nonneg_rho=True, max_iter=40).fit(Z, y2, h_low=h2)
    assert uk.active_rho is True and uk.lengthscales is not None
    assert uk.loo_mean_orig is not None and uk.loo_var_orig is not None

    y_norm = (y2 - uk.y_mean) / uk.y_std
    h_norm = (h2 - uk.h_mean) / uk.h_std
    bf_m2, bf_v2 = np.zeros(n2), np.zeros(n2)
    for i in range(n2):
        mask = np.arange(n2) != i
        Zm, ym, hm = Z[mask], y_norm[mask], h_norm[mask]
        Zi = Z[i : i + 1]
        K_mm = _matern52_ard_kernel(Zm, Zm, uk.lengthscales, uk.signal_var) + (
            uk.noise_var + 1e-7
        ) * np.eye(n2 - 1)
        L_mm = cho_factor(K_mm, lower=True)
        Hm = np.column_stack([np.ones(n2 - 1), hm])
        KiH = cho_solve(L_mm, Hm)
        A = Hm.T @ KiH
        A_inv = np.linalg.inv(A)
        beta = A_inv @ (KiH.T @ ym)
        if beta[1] > 0.0:
            Hi = np.array([[1.0, h_norm[i]]])
        else:
            Hm = np.ones((n2 - 1, 1))
            Hi = np.ones((1, 1))
            KiH = cho_solve(L_mm, Hm)
            A_inv = np.linalg.inv(Hm.T @ KiH)
            beta = A_inv @ (KiH.T @ ym)
        alpha = cho_solve(L_mm, ym - Hm @ beta)
        k_s = _matern52_ard_kernel(Zi, Zm, uk.lengthscales, uk.signal_var)
        V = cho_solve(L_mm, k_s.T)
        u = Hi.T - Hm.T @ V
        bf_m2[i] = uk.y_mean + uk.y_std * float((Hi @ beta)[0] + (k_s @ alpha)[0])
        bf_v2[i] = (uk.y_std ** 2) * float(
            uk.signal_var + uk.noise_var + 1e-7 - (k_s @ V)[0, 0] + (u.T @ (A_inv @ u))[0, 0]
        )
    np.testing.assert_allclose(uk.loo_mean_orig, bf_m2, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(uk.loo_var_orig, bf_v2, atol=1e-6, rtol=1e-6)


def test_p0_4_trust_region_infeasible_improvement_is_success() -> None:
    """P0-4 regression: improving infeasible points must expand/succeed, never fail via inf-inf."""
    tr = _SCBOTrustRegion(dim=50)
    # Initialize from infeasible initial batch -> counters stay 0!
    f_init = np.array([5.0, 4.0, 6.0])
    G_init = np.array([[2.0, 1.0], [1.5, 0.5], [3.0, 2.0]])
    tr.initialize_from_batch(f_init, G_init)
    assert tr.success_count == 0 and tr.fail_count == 0
    assert tr.best_min_viol == pytest.approx(2.0)

    # 3 strictly improving infeasible updates must increment success_count and DOUBLE length!
    for v in (1.5, 1.0, 0.5):
        tr.update(5.0, np.array([v, 0.0]))
    assert tr.length == pytest.approx(1.6)
    assert tr.best_min_viol == pytest.approx(0.5)
    assert tr.fail_count == 0


def test_p0_5_aggregator_blocks_incomplete_cohort(tmp_path: Path) -> None:
    """P0-5 regression: incomplete cohort MUST NOT return GO."""
    # Write only 1 valid shard out of 120 -> MUST return INCOMPLETE_COHORT
    fake_snap = {
        "hi_used": 40,
        "low_used": 600,
        "found_any": 1.0,
        "best_feas_obj": 1.0,
        "penalized_best_obj": 1.0,
        "feasible_utility": 5.0,
        "feas_rate": 0.5,
    }
    shard = {
        "schema_version": 2,
        "code_sha256": compute_code_provenance_sha256(),
        "domain": "CoupledTrig50D",
        "regime": "R1_Aligned",
        "seed": 0,
        "emp_feas_vol": 0.01,
        "shared_l15_subspace_dim": 6,
        "shared_l15_val_r2": [0.9],
        "budget_contract": {"n_init": 10, "n_hi_dual": 40, "n_hi_pure": 80, "n_low": 600, "n_cand": 800},
        "arms": {
            arm: {
                "mean_gate_non_null": 0.9 if arm == "L15-Stalactite-SCBO" else None,
                "final_gate_non_null": 0.9 if arm == "L15-Stalactite-SCBO" else None,
                "cost_snapshots": {
                    k: fake_snap for k in ("ratio_500", "ratio_100", "ratio_50", "ratio_30", "ratio_15", "equal_nhi_40")
                },
            }
            for arm in ALL_ARMS
        },
    }
    (tmp_path / "shard__CoupledTrig50D__R1_Aligned__s00.json").write_text(json.dumps(shard))
    agg = aggregate_shards(tmp_path)
    assert agg["kill_gate_verdict"]["COHORT_COMPLETE"] is False
    assert agg["kill_gate_verdict"]["OVERALL_VERDICT"] == "INCOMPLETE_COHORT"


def test_p0_6_validate_run_id_blocks_traversal() -> None:
    """P0-6 regression: invalid run_id values must raise ValueError."""
    assert validate_run_id("phase0_kill_gate_v1") == "phase0_kill_gate_v1"
    for bad in ("../evil", "a/b", "", "bad space", ".hidden"):
        with pytest.raises(ValueError):
            validate_run_id(bad)


def test_saas_gp_identifies_sparse_dimensions() -> None:
    """SAASMatern52GP must assign shorter lengthscales to active dimensions than noise dims."""
    rng = np.random.default_rng(77)
    n, d = 35, 25
    X = rng.uniform(0.0, 1.0, size=(n, d))
    y = np.sin(4.0 * X[:, 0]) + 1.2 * (X[:, 1] - 0.5) ** 2 + rng.normal(0.0, 0.03, size=n)
    gp = SAASMatern52GP(max_iter=70).fit(X, y)
    assert gp.lengthscales is not None
    active_ls = float(np.mean(gp.lengthscales[:2]))
    inactive_ls = float(np.median(gp.lengthscales[2:]))
    assert active_ls < inactive_ls * 0.6


def test_loo_gate_accepts_signal_and_rejects_wrong_physics() -> None:
    """LOO-LPD stacking gate must open on aligned signal and shut off on wrong/garbage low-fi."""
    rng = np.random.default_rng(2026)
    n, d = 30, 30
    X = rng.uniform(0.0, 1.0, size=(n, d))
    Z_true = X[:, :3]
    y_true = np.sin(3.0 * Z_true[:, 0]) + 0.8 * Z_true[:, 1] - 0.6 * Z_true[:, 2]

    h_good = y_true + 0.25 * Z_true[:, 0] - 0.15 + rng.normal(0.0, 0.05, size=n)
    gm_good = LOOGatedConstraintModel(conservative_null_prior=1.5, use_latent_subspace=True).fit(
        X, y_true, Z_hi=Z_true, h_low_hi=h_good, lowfi_valid=True
    )
    assert float(1.0 - gm_good.weights[0]) > 0.70

    Z_wrong = X[:, 10:13]
    h_wrong = np.cos(3.5 * Z_wrong[:, 0]) - 0.9 * Z_wrong[:, 1] + 0.5 * Z_wrong[:, 2]
    gm_wrong = LOOGatedConstraintModel(conservative_null_prior=1.5, use_latent_subspace=True).fit(
        X, y_true, Z_hi=Z_wrong, h_low_hi=h_wrong, lowfi_valid=True
    )
    assert float(gm_wrong.weights[0]) > 0.70


def test_benchmark_feasibility_and_decoy_contracts() -> None:
    """All 4 benchmarks must have non-empty narrow feasibility and valid ceilings."""
    from scipy.stats.qmc import Sobol

    for dom, reg in (
        ("CoupledTrig50D", "R1_Aligned"),
        ("RotatedRing50D", "R1_Aligned"),
        ("Rover56D_MF", "R1_CoarsePhysics"),
        ("StochNet60D_MF", "R1_LowRep4"),
    ):
        b = build_benchmark(dom, reg, seed=0)
        X = Sobol(d=b.dim, scramble=True, seed=11).random_base2(12)
        f_h, G_h = b.eval_highfi_raw(X)
        feas = np.all(G_h <= 0.0, axis=1)
        vol = float(np.mean(feas))
        assert 0.0002 <= vol <= 0.12, f"{dom} feasible vol={vol:.5f} out of narrow target range"
        assert float(np.max(f_h[feas])) < b.f_infeas_ceiling


@pytest.mark.parametrize(
    "domain,regime",
    [
        ("CoupledTrig50D", "R1_Aligned"),
        ("Rover56D_MF", "R2_BiasedMap"),
        ("StochNet60D_MF", "R3_MismatchedDist"),
    ],
)
def test_micro_wiring_all_6_arms_deterministic(domain: str, regime: str) -> None:
    """End-to-end deterministic micro-wiring smoke test across all 6 arms (incl. odd n_cand)."""
    b = build_benchmark(domain, regime, seed=0)
    for arm in ALL_ARMS:
        r1 = run_arm(
            arm_name=arm,
            benchmark=b,
            seed=0,
            n_init=6,
            n_hi_dual=9,
            n_hi_pure=11,
            n_low=96,
            n_cand=121,  # odd n_cand tests exact cardinality P1 fix!
        )
        expected_hi = 11 if arm in ("SCBO", "SAAS-SCBO") else 9
        expected_lo = 0 if arm in ("SCBO", "SAAS-SCBO") else 96
        assert r1["n_highfi_calls"] == expected_hi
        assert r1["n_lowfi_calls"] == expected_lo
        assert np.all(np.isfinite(r1["anytime_penalized_best_obj"]))
        assert "ratio_100" in r1["cost_snapshots"]
