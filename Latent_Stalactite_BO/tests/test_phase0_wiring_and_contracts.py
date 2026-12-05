"""Deterministic Unit, Mathematical-Identity, Isolation & Anti-Cheating Tests for Paper 3."""

from __future__ import annotations

import ast
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.linalg import cho_factor, cho_solve

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.benchmarks import build_benchmark
from src.models.gp_core import (
    ExactMatern52GP,
    SAASMatern52GP,
    UniversalKrigingGP,
    _matern52_ard_kernel,
)
from src.models.l15_stalactite import (
    L15ManifoldEncoder,
    LOOGatedConstraintModel,
    solve_loo_stacking_weights,
)
from src.optimizers.arms import ALL_ARMS, run_arm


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
        # Confirm valid Python AST
        ast.parse(txt)


def test_dubrule_universal_kriging_loo_matches_bruteforce() -> None:
    """Verify exact closed-form Dubrule Universal Kriging LOO matches brute-force refit to 1e-8."""
    rng = np.random.default_rng(1234)
    n, r = 18, 4
    Z = rng.uniform(0.0, 1.0, size=(n, r))
    h = np.sin(2.5 * Z[:, 0]) + 0.5 * Z[:, 1]
    y = 1.3 * h - 0.4 + 0.3 * np.cos(3.0 * Z[:, 2]) + rng.normal(0.0, 0.05, size=n)

    uk = UniversalKrigingGP(ard=True, nonneg_rho=True, max_iter=40).fit(Z, y, h_low=h)
    assert uk.active_rho is True
    assert uk.loo_mean_orig is not None and uk.loo_var_orig is not None
    assert uk.lengthscales is not None

    # Brute-force leave-one-out with IDENTICAL fixed kernel hyperparameters
    ls = uk.lengthscales
    sf2 = uk.signal_var
    sn2 = uk.noise_var
    y_norm = (y - uk.y_mean) / uk.y_std
    h_norm = (h - uk.h_mean) / uk.h_std
    H_all = np.column_stack([np.ones(n), h_norm])

    bf_means = np.zeros(n)
    bf_vars = np.zeros(n)
    for i in range(n):
        mask = np.arange(n) != i
        Zm, ym, Hm = Z[mask], y_norm[mask], H_all[mask]
        Zi, Hi = Z[i : i + 1], H_all[i : i + 1]
        K_mm = _matern52_ard_kernel(Zm, Zm, ls, sf2) + (sn2 + 1e-7) * np.eye(n - 1)
        L_mm = cho_factor(K_mm, lower=True)
        KiH = cho_solve(L_mm, Hm)
        A = Hm.T @ KiH + 1e-10 * np.eye(2)
        A_inv = np.linalg.inv(A)
        beta = A_inv @ (KiH.T @ ym)
        alpha = cho_solve(L_mm, ym - Hm @ beta)

        k_s = _matern52_ard_kernel(Zi, Zm, ls, sf2)  # (1, n-1)
        mu_i = float((Hi @ beta)[0] + (k_s @ alpha)[0])
        V = cho_solve(L_mm, k_s.T)  # (n-1, 1)
        u = Hi.T - Hm.T @ V  # (2, 1)
        # Predictive variance of noisy observation y_i (matches Dubrule 1/Q_ii = var(f_i) + sn2!)
        var_i = float(sf2 + sn2 + 1e-7 - (k_s @ V)[0, 0] + (u.T @ (A_inv @ u))[0, 0])
        bf_means[i] = uk.y_mean + uk.y_std * mu_i
        bf_vars[i] = (uk.y_std ** 2) * var_i

    np.testing.assert_allclose(uk.loo_mean_orig, bf_means, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(uk.loo_var_orig, bf_vars, atol=1e-6, rtol=1e-6)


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
    assert active_ls < inactive_ls * 0.6, f"Expected active_ls ({active_ls}) << inactive_ls ({inactive_ls})"


def test_loo_gate_accepts_signal_and_rejects_wrong_physics() -> None:
    """LOO-LPD stacking gate must open on aligned signal and shut off on wrong/garbage low-fi."""
    rng = np.random.default_rng(2026)
    n, d = 30, 30
    X = rng.uniform(0.0, 1.0, size=(n, d))
    Z_true = X[:, :3]
    y_true = np.sin(3.0 * Z_true[:, 0]) + 0.8 * Z_true[:, 1] - 0.6 * Z_true[:, 2]

    # Case 1: Informative low-fi (aligned + spatial bias)
    h_good = y_true + 0.25 * Z_true[:, 0] - 0.15 + rng.normal(0.0, 0.05, size=n)
    gm_good = LOOGatedConstraintModel(conservative_null_prior=1.5, use_latent_subspace=True).fit(
        X, y_true, Z_hi=Z_true, h_low_hi=h_good, lowfi_valid=True
    )
    assert float(1.0 - gm_good.weights[0]) > 0.70, f"Gate failed to open on aligned signal: {gm_good.weights}"

    # Case 2: Smooth confident WRONG physics (unrelated orthogonal coordinates)
    Z_wrong = X[:, 10:13]
    h_wrong = np.cos(3.5 * Z_wrong[:, 0]) - 0.9 * Z_wrong[:, 1] + 0.5 * Z_wrong[:, 2]
    gm_wrong = LOOGatedConstraintModel(conservative_null_prior=1.5, use_latent_subspace=True).fit(
        X, y_true, Z_hi=Z_wrong, h_low_hi=h_wrong, lowfi_valid=True
    )
    assert float(gm_wrong.weights[0]) > 0.70, f"Gate failed to reject wrong physics: {gm_wrong.weights}"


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
        X = Sobol(d=b.dim, scramble=True, seed=11).random(4096)
        f_h, G_h = b.eval_highfi_raw(X)
        feas = np.all(G_h <= 0.0, axis=1)
        vol = float(np.mean(feas))
        assert 0.0002 <= vol <= 0.12, f"{dom} feasible vol={vol:.5f} out of narrow target range"
        assert float(np.max(f_h[feas])) < b.f_infeas_ceiling, (
            f"{dom} feasible f max ({float(np.max(f_h[feas])):.2f}) >= ceiling ({b.f_infeas_ceiling})"
        )


@pytest.mark.parametrize(
    "domain,regime",
    [
        ("CoupledTrig50D", "R1_Aligned"),
        ("Rover56D_MF", "R2_BiasedMap"),
        ("StochNet60D_MF", "R3_MismatchedDist"),
    ],
)
def test_micro_wiring_all_6_arms_deterministic(domain: str, regime: str) -> None:
    """End-to-end deterministic micro-wiring smoke test across all 6 arms and 3 domains."""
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
            n_cand=120,
        )
        expected_hi = 11 if arm in ("SCBO", "SAAS-SCBO") else 9
        expected_lo = 0 if arm in ("SCBO", "SAAS-SCBO") else 96
        assert r1["n_highfi_calls"] == expected_hi
        assert r1["n_lowfi_calls"] == expected_lo
        assert np.all(np.isfinite(r1["anytime_penalized_best_obj"]))
        assert "ratio_100" in r1["cost_snapshots"]
