"""Exact Single-Threaded Analytical-Gradient GP, Universal Kriging, and SAAS-GP Models.

Provides:
  - `ExactMatern52GP`: Matérn-5/2 ARD GP with analytical gradients, exact Dubrule
    constant-mean Leave-One-Out (LOO) mean/variance, and exact lower-triangular joint Cholesky sampling.
  - `SAASMatern52GP`: 4-grid fixed-tau LOO-LPD MAP Sparse Axis-Aligned Subspace GP (Eriksson & Jankowiak 2021 Supplement §A.2 adaptation)
    with hierarchical Half-Cauchy shrinkage prior on inverse squared lengthscales.
  - `UniversalKrigingGP`: Autoregressive Universal Kriging `y(x) = rho * h(x) + b + delta(z)`
    with non-negative GLS `rho >= 0`, exact profiled marginal likelihood, exact Universal
    Kriging posterior covariance (accounting for `(b, rho)` uncertainty), and exact per-fold
    active-set constrained LOO (at fixed kernel hyperparameters) via rank-1 Dubrule updates.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

SQRT5 = math.sqrt(5.0)
LOG_2PI = math.log(2.0 * math.pi)


def _matern52_ard_kernel(
    X1: np.ndarray,
    X2: np.ndarray,
    lengthscales: np.ndarray,
    signal_var: float,
) -> np.ndarray:
    """Matérn-5/2 ARD kernel matrix K(X1, X2)."""
    inv_ls = 1.0 / np.maximum(lengthscales, 1e-6)
    A = X1 * inv_ls[None, :]
    B = X2 * inv_ls[None, :]
    sq = (
        np.sum(A ** 2, axis=1, keepdims=True)
        + np.sum(B ** 2, axis=1, keepdims=True).T
        - 2.0 * (A @ B.T)
    )
    sq = np.maximum(sq, 0.0)
    r = np.sqrt(sq)
    sr = SQRT5 * r
    return float(signal_var) * (1.0 + sr + (5.0 / 3.0) * sq) * np.exp(-sr)


def _safe_cholesky(K: np.ndarray, base_jitter: float = 1e-7) -> Tuple[np.ndarray, bool]:
    """Cholesky factorization returning strictly lower-triangular factor `(L_lower, True)`."""
    n = K.shape[0]
    K_sym = 0.5 * (K + K.T)
    jitter = base_jitter
    for _ in range(8):
        try:
            K_jit = K_sym + jitter * np.eye(n, dtype=np.float64)
            c, lower = cho_factor(K_jit, lower=True, check_finite=False)
            # P0-1 FIX: zero out unused upper triangle left untouched by SciPy LAPACK potrf!
            return np.tril(c), lower
        except np.linalg.LinAlgError:
            jitter *= 10.0
    vals, vecs = np.linalg.eigh(K_sym)
    vals = np.maximum(vals, 1e-5)
    K_psd = (vecs * vals[None, :]) @ vecs.T
    c, lower = cho_factor(K_psd, lower=True, check_finite=False)
    return np.tril(c), lower


def _dubrule_loo(
    K_inv: np.ndarray,
    H: np.ndarray,
    y: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact Dubrule (1983) Universal Kriging GLS estimate & closed-form LOO.

    Returns (beta_gls, A_inv, loo_mean, loo_var) for unconstrained GLS on design matrix H.
    """
    n, p = H.shape
    KiH = K_inv @ H  # (n, p)
    A = H.T @ KiH  # (p, p)
    A_reg = A + 1e-10 * np.eye(p, dtype=np.float64)
    A_inv = np.linalg.inv(A_reg)
    beta = A_inv @ (KiH.T @ y)  # (p,)
    Q = K_inv - KiH @ (A_inv @ KiH.T)
    Qy = Q @ y
    q_diag = np.diag(Q)
    safe_q = np.maximum(q_diag, 1e-10)
    loo_mean = y - Qy / safe_q
    loo_var = 1.0 / safe_q
    return beta, A_inv, loo_mean, loo_var


def _fit_gls_nonneg_rho(
    K_inv: np.ndarray,
    h_vec: Optional[np.ndarray],
    y: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Exact GLS estimate under the smooth non-negativity constraint rho >= 0.

    Returns (beta_2, A_inv_active, active_rho) where beta_2 = [b, rho].
    No discontinuous upper-bound reset: smooth KKT boundary at rho = 0 only.
    """
    n = len(y)
    ones = np.ones((n, 1), dtype=np.float64)
    if h_vec is None or float(np.std(h_vec)) < 1e-8 or n <= 4:
        Ki1 = K_inv @ ones
        a11 = float((ones.T @ Ki1)[0, 0]) + 1e-10
        b0 = float((Ki1.T @ y)[0]) / a11
        return np.array([b0, 0.0], dtype=np.float64), np.array([[1.0 / a11]], dtype=np.float64), False

    H2 = np.column_stack([ones[:, 0], h_vec])
    KiH = K_inv @ H2
    A = H2.T @ KiH
    # Check well-conditioned rank before inverting 2x2 Gram matrix
    det = float(A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0])
    if det > 1e-10 * max(1.0, float(A[0, 0] * A[1, 1])):
        A_inv = np.linalg.inv(A)
        beta2 = A_inv @ (KiH.T @ y)
        if float(beta2[1]) > 0.0:
            return beta2, A_inv, True

    # Boundary active: rho = 0 -> exact constant-mean GLS
    Ki1 = K_inv @ ones
    a11 = float((ones.T @ Ki1)[0, 0]) + 1e-10
    b0 = float((Ki1.T @ y)[0]) / a11
    return np.array([b0, 0.0], dtype=np.float64), np.array([[1.0 / a11]], dtype=np.float64), False


def _exact_per_fold_constrained_loo(
    K: np.ndarray,
    K_inv: np.ndarray,
    h_vec: Optional[np.ndarray],
    y: np.ndarray,
    nonneg_rho: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact per-fold active-set LOO predictive mean and variance at fixed kernel K (P0-3 FIX).

    For each deletion fold i = 0..n-1:
      - Obtains K_{-i}^{-1} in O(n^2) via exact Schur complement downdate from K_inv:
          K_{-i}^{-1} = K_inv_{-i,-i} - (K_inv_{-i,i} K_inv_{i,-i}) / K_inv_{ii}
      - Solves the exact fold-i GLS active set (rho_{-i} >= 0 if nonneg_rho else unconstrained),
        explicitly falling back to constant-mean H=[1] if fold-i h_{-i} is rank-deficient!
      - Evaluates exact fold-i Universal Kriging noisy-observation predictive mean & variance.
    """
    n = len(y)
    ones = np.ones((n, 1), dtype=np.float64)
    if h_vec is None or n <= 4:
        _, _, lm1, lv1 = _dubrule_loo(K_inv, ones, y)
        return lm1, lv1

    # Unconstrained constant-mean LOO as exact fallback when fold i has rho_{-i} <= 0 or rank drop
    _, _, lm_const, lv_const = _dubrule_loo(K_inv, ones, y)
    loo_mean = np.empty(n, dtype=np.float64)
    loo_var = np.empty(n, dtype=np.float64)

    for i in range(n):
        idx = np.arange(n) != i
        k_ii_inv = float(K_inv[i, i])
        if k_ii_inv <= 1e-12:
            loo_mean[i] = lm_const[i]
            loo_var[i] = lv_const[i]
            continue

        # Exact Schur downdate for K_{-i}^{-1}
        col_i = K_inv[idx, i]  # (n-1,)
        K_mm_inv = K_inv[np.ix_(idx, idx)] - np.outer(col_i, col_i) / k_ii_inv

        hm = h_vec[idx]
        ym = y[idx]
        k_s = K[i, idx]  # (n-1,)

        use_slope = False
        if float(np.std(hm)) > 1e-8 and len(ym) > 4:
            Hm = np.column_stack([np.ones(n - 1, dtype=np.float64), hm])
            KiH = K_mm_inv @ Hm
            A = Hm.T @ KiH
            det = float(A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0])
            if det > 1e-10 * max(1.0, float(A[0, 0] * A[1, 1])):
                A_inv = np.linalg.inv(A)
                beta_fold = A_inv @ (KiH.T @ ym)
                if (not nonneg_rho) or float(beta_fold[1]) > 0.0:
                    use_slope = True
                    hi_row = np.array([1.0, float(h_vec[i])], dtype=np.float64)
                    resid = ym - Hm @ beta_fold
                    v_vec = K_mm_inv @ k_s  # (n-1,)
                    u_vec = hi_row - Hm.T @ v_vec  # (2,)
                    loo_mean[i] = float(hi_row @ beta_fold + k_s @ (K_mm_inv @ resid))
                    # Noise-inclusive observation predictive variance (matches K[i, i] = sf2 + sn2 + jit)
                    var_i = float(K[i, i] - k_s @ v_vec + u_vec @ (A_inv @ u_vec))
                    loo_var[i] = max(var_i, 1e-10)

        if not use_slope:
            loo_mean[i] = lm_const[i]
            loo_var[i] = lv_const[i]

    return loo_mean, loo_var


class ExactMatern52GP:
    """Matérn-5/2 ARD Gaussian Process with analytical-gradient MLL and exact LOO."""

    def __init__(
        self,
        ard: bool = True,
        ls_bounds: Tuple[float, float] = (0.05, 20.0),
        noise_bounds: Tuple[float, float] = (1e-5, 0.5),
        max_iter: int = 80,
    ) -> None:
        self.ard = bool(ard)
        self.ls_bounds = ls_bounds
        self.noise_bounds = noise_bounds
        self.max_iter = int(max_iter)

        self.X_train: Optional[np.ndarray] = None
        self.y_mean: float = 0.0
        self.y_std: float = 1.0
        self.y_norm: Optional[np.ndarray] = None
        self.lengthscales: Optional[np.ndarray] = None
        self.signal_var: float = 1.0
        self.noise_var: float = 1e-3
        self.L_cho: Optional[Tuple[np.ndarray, bool]] = None
        self.K_inv: Optional[np.ndarray] = None
        self.beta0: float = 0.0
        self.A_inv: Optional[np.ndarray] = None
        self.alpha: Optional[np.ndarray] = None
        self.loo_mean_orig: Optional[np.ndarray] = None
        self.loo_var_orig: Optional[np.ndarray] = None
        self.loo_lpd: float = -1e9

    def _neg_log_mll_and_grad(
        self,
        theta: np.ndarray,
        X: np.ndarray,
        y: np.ndarray,
        diff_sq: np.ndarray,
    ) -> Tuple[float, np.ndarray]:
        n, d = X.shape
        if self.ard:
            log_ls = theta[:d]
            log_sf2 = float(theta[d])
            log_sn2 = float(theta[d + 1])
            ls = np.exp(log_ls)
        else:
            log_ls = np.full(d, float(theta[0]), dtype=np.float64)
            log_sf2 = float(theta[1])
            log_sn2 = float(theta[2])
            ls = np.exp(log_ls)

        sf2 = math.exp(log_sf2)
        sn2 = math.exp(log_sn2)

        inv_ls2 = 1.0 / (ls ** 2)
        scaled_sq = np.maximum(np.einsum("ijk,k->ij", diff_sq, inv_ls2), 0.0)
        r = np.sqrt(scaled_sq)
        sr = SQRT5 * r
        exp_sr = np.exp(-sr)
        K_f = sf2 * (1.0 + sr + (5.0 / 3.0) * scaled_sq) * exp_sr
        K = K_f + (sn2 + 1e-7) * np.eye(n, dtype=np.float64)

        try:
            L = cho_factor(K, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e8, np.zeros_like(theta)

        alpha = cho_solve(L, y, check_finite=False)
        log_det = 2.0 * float(np.sum(np.log(np.diag(L[0]))))
        nll = 0.5 * float(y @ alpha) + 0.5 * log_det + 0.5 * n * LOG_2PI

        K_inv = cho_solve(L, np.eye(n, dtype=np.float64), check_finite=False)
        W = np.outer(alpha, alpha) - K_inv

        g_sf2 = -0.5 * float(np.sum(W * K_f))
        g_sn2 = -0.5 * sn2 * float(np.trace(W))

        common = sf2 * (5.0 / 3.0) * (1.0 + sr) * exp_sr
        WC = W * common
        if self.ard:
            g_ls = -0.5 * np.einsum("ij,ijk->k", WC, diff_sq) * inv_ls2
            grad = np.concatenate([g_ls, [g_sf2, g_sn2]])
        else:
            g_ls_scalar = -0.5 * float(np.sum(WC * scaled_sq))
            grad = np.array([g_ls_scalar, g_sf2, g_sn2], dtype=np.float64)
        return nll, grad

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ExactMatern52GP":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        n, d = X_arr.shape

        self.X_train = X_arr.copy()
        self.y_mean = float(np.mean(y_arr))
        y_std = float(np.std(y_arr))
        self.y_std = y_std if y_std > 1e-8 else 1.0
        self.y_norm = (y_arr - self.y_mean) / self.y_std

        diff = X_arr[:, None, :] - X_arr[None, :, :]
        diff_sq = diff ** 2

        log_ls_lo, log_ls_hi = math.log(self.ls_bounds[0]), math.log(self.ls_bounds[1])
        log_sf_lo, log_sf_hi = math.log(0.05), math.log(10.0)
        log_sn_lo, log_sn_hi = math.log(self.noise_bounds[0]), math.log(self.noise_bounds[1])

        if self.ard:
            init_ls = math.log(max(0.5, min(3.0, math.sqrt(d) * 0.35)))
            x0 = np.concatenate([np.full(d, init_ls), [0.0, math.log(1e-2)]])
            bounds = [(log_ls_lo, log_ls_hi)] * d + [(log_sf_lo, log_sf_hi), (log_sn_lo, log_sn_hi)]
        else:
            init_ls = math.log(max(0.5, min(3.0, math.sqrt(d) * 0.35)))
            x0 = np.array([init_ls, 0.0, math.log(1e-2)], dtype=np.float64)
            bounds = [(log_ls_lo, log_ls_hi), (log_sf_lo, log_sf_hi), (log_sn_lo, log_sn_hi)]

        res = minimize(
            self._neg_log_mll_and_grad,
            x0,
            args=(X_arr, self.y_norm, diff_sq),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": self.max_iter, "ftol": 1e-6},
        )
        theta = res.x
        if self.ard:
            self.lengthscales = np.exp(theta[:d])
            self.signal_var = float(math.exp(theta[d]))
            self.noise_var = float(math.exp(theta[d + 1]))
        else:
            self.lengthscales = np.full(d, float(math.exp(theta[0])), dtype=np.float64)
            self.signal_var = float(math.exp(theta[1]))
            self.noise_var = float(math.exp(theta[2]))

        K_f = _matern52_ard_kernel(X_arr, X_arr, self.lengthscales, self.signal_var)
        K = K_f + (self.noise_var + 1e-7) * np.eye(n, dtype=np.float64)
        self.L_cho = _safe_cholesky(K, base_jitter=1e-8)
        self.K_inv = cho_solve(self.L_cho, np.eye(n, dtype=np.float64), check_finite=False)

        ones = np.ones((n, 1), dtype=np.float64)
        beta, A_inv, loo_m, loo_v = _dubrule_loo(self.K_inv, ones, self.y_norm)
        self.beta0 = float(beta[0])
        self.A_inv = A_inv
        self.alpha = cho_solve(self.L_cho, self.y_norm - self.beta0, check_finite=False)

        self.loo_mean_orig = self.y_mean + self.y_std * loo_m
        self.loo_var_orig = np.maximum((self.y_std ** 2) * loo_v, 1e-8)
        self.loo_lpd = float(
            np.mean(
                -0.5 * LOG_2PI
                - 0.5 * np.log(self.loo_var_orig)
                - 0.5 * ((y_arr - self.loo_mean_orig) ** 2) / self.loo_var_orig
            )
        )
        return self

    def predict(
        self, X_test: np.ndarray, return_cov: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        assert self.X_train is not None and self.lengthscales is not None
        assert self.L_cho is not None and self.alpha is not None and self.A_inv is not None
        Xt = np.atleast_2d(np.asarray(X_test, dtype=np.float64))
        k_s = _matern52_ard_kernel(Xt, self.X_train, self.lengthscales, self.signal_var)
        mu_norm = self.beta0 + k_s @ self.alpha
        mu = self.y_mean + self.y_std * mu_norm

        V = cho_solve(self.L_cho, k_s.T, check_finite=False)
        ones_t = np.ones((1, len(Xt)), dtype=np.float64)
        u = ones_t - np.sum(V, axis=0, keepdims=True)
        a_inv = float(self.A_inv[0, 0])

        if return_cov:
            K_ss = _matern52_ard_kernel(Xt, Xt, self.lengthscales, self.signal_var)
            cov_norm = K_ss - k_s @ V + a_inv * (u.T @ u)
            cov_norm = 0.5 * (cov_norm + cov_norm.T)
            return mu, (self.y_std ** 2) * cov_norm

        var_norm = self.signal_var - np.sum(k_s * V.T, axis=1) + a_inv * (u[0] ** 2)
        sd = self.y_std * np.sqrt(np.maximum(var_norm, 1e-10))
        return mu, sd

    def sample_joint(
        self, X_test: np.ndarray, rng: np.random.Generator, n_samples: int = 1
    ) -> np.ndarray:
        """Exact joint posterior samples of shape (n_samples, len(X_test)) using lower-tri Cholesky."""
        mu, cov = self.predict(X_test, return_cov=True)
        n_t = len(mu)
        L_lower, _ = _safe_cholesky(cov, base_jitter=1e-7)
        Z = rng.normal(0.0, 1.0, size=(n_t, n_samples))
        samples = mu[:, None] + L_lower @ Z
        return samples.T


class SAASMatern52GP(ExactMatern52GP):
    """Documented 4-Grid LOO-Selected MAP-SAAS GP (Eriksson & Jankowiak 2021, UAI Supplement).

    Fits penalized MAP lengthscales under eta_k = ls_k^{-2} ~ HalfCauchy(tau) across the
    documented 4-point sparsity grid tau in {1e-3, 1e-2, 1e-1, 1.0} and selects the winning
    shrinkage scale tau* by exact Dubrule Leave-One-Out Log-Predictive Density (LOO-LPD).
    """

    TAU_GRID: Tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0)

    def __init__(
        self,
        tau_grid: Tuple[float, ...] = TAU_GRID,
        ls_bounds: Tuple[float, float] = (0.05, 50.0),
        noise_bounds: Tuple[float, float] = (1e-5, 0.5),
        max_iter: int = 75,
    ) -> None:
        super().__init__(ard=True, ls_bounds=ls_bounds, noise_bounds=noise_bounds, max_iter=max_iter)
        self.tau_grid = tuple(float(t) for t in tau_grid)
        self.tau_hat: float = 0.1

    def _neg_log_post_fixed_tau_and_grad(
        self,
        theta: np.ndarray,
        tau: float,
        X: np.ndarray,
        y: np.ndarray,
        diff_sq: np.ndarray,
    ) -> Tuple[float, np.ndarray]:
        d = X.shape[1]
        nll, g_theta = self._neg_log_mll_and_grad(theta, X, y, diff_sq)

        tau2 = tau * tau
        log_ls = theta[:d]
        log_eta = -2.0 * log_ls
        eta = np.exp(log_eta)
        eta2 = eta * eta

        # -sum_k log p(log_eta_k | tau) = sum_k [-log_eta_k + log(tau^2 + eta_k^2)] + const
        denom = tau2 + eta2
        nlp_eta = float(np.sum(-log_eta + np.log(denom)))
        g_log_ls_prior = -2.0 * (-1.0 + 2.0 * eta2 / denom)

        log_sf2 = float(theta[d])
        nlp_sf = 0.25 * (log_sf2 ** 2)
        g_sf_prior = 0.5 * log_sf2

        total_obj = nll + nlp_eta + nlp_sf
        grad = g_theta.copy()
        grad[:d] += g_log_ls_prior
        grad[d] += g_sf_prior
        return total_obj, grad

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SAASMatern52GP":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        n, d = X_arr.shape

        self.X_train = X_arr.copy()
        self.y_mean = float(np.mean(y_arr))
        y_std = float(np.std(y_arr))
        self.y_std = y_std if y_std > 1e-8 else 1.0
        self.y_norm = (y_arr - self.y_mean) / self.y_std

        diff = X_arr[:, None, :] - X_arr[None, :, :]
        diff_sq = diff ** 2

        log_ls_lo, log_ls_hi = math.log(self.ls_bounds[0]), math.log(self.ls_bounds[1])
        log_sf_lo, log_sf_hi = math.log(0.05), math.log(10.0)
        log_sn_lo, log_sn_hi = math.log(self.noise_bounds[0]), math.log(self.noise_bounds[1])
        bounds = [(log_ls_lo, log_ls_hi)] * d + [(log_sf_lo, log_sf_hi), (log_sn_lo, log_sn_hi)]

        ones = np.ones((n, 1), dtype=np.float64)
        best_lpd = -1e18
        best_bundle = None

        for tau in self.tau_grid:
            ls_init = min(15.0, max(0.5, 1.0 / math.sqrt(max(tau, 1e-3))))
            theta0 = np.concatenate([np.full(d, math.log(ls_init)), [0.0, math.log(1e-2)]])
            res = minimize(
                self._neg_log_post_fixed_tau_and_grad,
                theta0,
                args=(tau, X_arr, self.y_norm, diff_sq),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": self.max_iter, "ftol": 1e-6},
            )
            th = res.x
            ls = np.exp(th[:d])
            sf2 = float(math.exp(th[d]))
            sn2 = float(math.exp(th[d + 1]))

            K_f = _matern52_ard_kernel(X_arr, X_arr, ls, sf2)
            K = K_f + (sn2 + 1e-7) * np.eye(n, dtype=np.float64)
            L_cho = _safe_cholesky(K, base_jitter=1e-8)
            K_inv = cho_solve(L_cho, np.eye(n, dtype=np.float64), check_finite=False)
            beta, A_inv, loo_m, loo_v = _dubrule_loo(K_inv, ones, self.y_norm)
            loo_m_orig = self.y_mean + self.y_std * loo_m
            loo_v_orig = np.maximum((self.y_std ** 2) * loo_v, 1e-8)
            lpd = float(
                np.mean(
                    -0.5 * LOG_2PI
                    - 0.5 * np.log(loo_v_orig)
                    - 0.5 * ((y_arr - loo_m_orig) ** 2) / loo_v_orig
                )
            )
            if lpd > best_lpd:
                best_lpd = lpd
                best_bundle = (tau, ls, sf2, sn2, L_cho, K_inv, float(beta[0]), A_inv, loo_m_orig, loo_v_orig)

        assert best_bundle is not None
        (
            self.tau_hat,
            self.lengthscales,
            self.signal_var,
            self.noise_var,
            self.L_cho,
            self.K_inv,
            self.beta0,
            self.A_inv,
            self.loo_mean_orig,
            self.loo_var_orig,
        ) = best_bundle
        self.alpha = cho_solve(self.L_cho, self.y_norm - self.beta0, check_finite=False)
        self.loo_lpd = best_lpd
        return self


class UniversalKrigingGP:
    """Universal Kriging Co-Kriging GP: y(x) = b + rho * h(x) + delta(z).

    Supports:
      - `nonneg_rho=True` (smooth KKT boundary at rho >= 0, zero upper-bound discontinuity)
      - Exact profiled MLL optimization (consistent `n > 4` guard in profiling and final fit)
      - Exact per-fold active-set constrained LOO at fixed kernel hyperparameters (P0-3 FIX)
      - Exact lower-triangular Cholesky joint posterior sampling (P0-1 FIX)
    """

    def __init__(
        self,
        ard: bool = True,
        nonneg_rho: bool = True,
        ls_bounds: Tuple[float, float] = (0.05, 20.0),
        noise_bounds: Tuple[float, float] = (1e-5, 0.5),
        max_iter: int = 70,
    ) -> None:
        self.ard = bool(ard)
        self.nonneg_rho = bool(nonneg_rho)
        self.ls_bounds = ls_bounds
        self.noise_bounds = noise_bounds
        self.max_iter = int(max_iter)

        self.Z_train: Optional[np.ndarray] = None
        self.h_mean: float = 0.0
        self.h_std: float = 1.0
        self.y_mean: float = 0.0
        self.y_std: float = 1.0
        self.y_norm: Optional[np.ndarray] = None
        self.H_train: Optional[np.ndarray] = None
        self.active_rho: bool = False
        self.rho_orig: float = 0.0
        self.bias_orig: float = 0.0
        self.beta_norm: Optional[np.ndarray] = None
        self.A_inv: Optional[np.ndarray] = None
        self.lengthscales: Optional[np.ndarray] = None
        self.signal_var: float = 1.0
        self.noise_var: float = 1e-3
        self.L_cho: Optional[Tuple[np.ndarray, bool]] = None
        self.alpha: Optional[np.ndarray] = None
        self.loo_mean_orig: Optional[np.ndarray] = None
        self.loo_var_orig: Optional[np.ndarray] = None
        self.loo_lpd: float = -1e9

    def _fit_kernel_and_beta(
        self, Z: np.ndarray, h_norm: Optional[np.ndarray], y_norm: np.ndarray
    ) -> Tuple[np.ndarray, float, float]:
        n, r = Z.shape
        diff_sq = (Z[:, None, :] - Z[None, :, :]) ** 2

        can_use_h = h_norm is not None and float(np.std(h_norm)) > 1e-8 and n > 4
        if can_use_h:
            assert h_norm is not None
            rho0 = float(np.dot(h_norm, y_norm) / max(float(np.dot(h_norm, h_norm)), 1e-8))
            if self.nonneg_rho:
                rho0 = max(0.0, rho0)
            res0 = y_norm - rho0 * h_norm
            H_full = np.column_stack([np.ones(n, dtype=np.float64), h_norm])
        else:
            res0 = y_norm.copy()
            H_full = np.ones((n, 1), dtype=np.float64)

        def _profiled_nll_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            if self.ard:
                ls = np.exp(theta[:r])
                sf2 = math.exp(float(theta[r]))
                sn2 = math.exp(float(theta[r + 1]))
            else:
                ls = np.full(r, math.exp(float(theta[0])), dtype=np.float64)
                sf2 = math.exp(float(theta[1]))
                sn2 = math.exp(float(theta[2]))

            inv_ls2 = 1.0 / (ls ** 2)
            scaled_sq = np.maximum(np.einsum("ijk,k->ij", diff_sq, inv_ls2), 0.0)
            dist = np.sqrt(scaled_sq)
            sr = SQRT5 * dist
            exp_sr = np.exp(-sr)
            K_f = sf2 * (1.0 + sr + (5.0 / 3.0) * scaled_sq) * exp_sr
            K = K_f + (sn2 + 1e-7) * np.eye(n, dtype=np.float64)

            try:
                L = cho_factor(K, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                return 1e8, np.zeros_like(theta)

            K_inv = cho_solve(L, np.eye(n, dtype=np.float64), check_finite=False)
            if self.nonneg_rho and can_use_h:
                beta_all, _, act = _fit_gls_nonneg_rho(K_inv, h_norm, y_norm)
                resid = y_norm - (beta_all[0] + (beta_all[1] * h_norm if act else 0.0))
            else:
                beta_u, _, _, _ = _dubrule_loo(K_inv, H_full, y_norm)
                resid = y_norm - H_full @ beta_u

            alpha = cho_solve(L, resid, check_finite=False)
            log_det = 2.0 * float(np.sum(np.log(np.diag(L[0]))))
            nll = 0.5 * float(resid @ alpha) + 0.5 * log_det + 0.5 * n * LOG_2PI

            W = np.outer(alpha, alpha) - K_inv
            g_sf2 = -0.5 * float(np.sum(W * K_f))
            g_sn2 = -0.5 * sn2 * float(np.trace(W))
            common = sf2 * (5.0 / 3.0) * (1.0 + sr) * exp_sr
            WC = W * common
            if self.ard:
                g_ls = -0.5 * np.einsum("ij,ijk->k", WC, diff_sq) * inv_ls2
                grad = np.concatenate([g_ls, [g_sf2, g_sn2]])
            else:
                g_ls_s = -0.5 * float(np.sum(WC * scaled_sq))
                grad = np.array([g_ls_s, g_sf2, g_sn2], dtype=np.float64)
            return nll, grad

        log_ls_lo, log_ls_hi = math.log(self.ls_bounds[0]), math.log(self.ls_bounds[1])
        log_sf_lo, log_sf_hi = math.log(1e-3), math.log(10.0)
        log_sn_lo, log_sn_hi = math.log(self.noise_bounds[0]), math.log(self.noise_bounds[1])
        init_sf2 = max(0.05, float(np.var(res0)))
        init_ls = math.log(max(0.4, min(3.0, math.sqrt(r) * 0.45)))

        if self.ard:
            x0 = np.concatenate([np.full(r, init_ls), [math.log(init_sf2), math.log(1e-2)]])
            bounds = [(log_ls_lo, log_ls_hi)] * r + [(log_sf_lo, log_sf_hi), (log_sn_lo, log_sn_hi)]
        else:
            x0 = np.array([init_ls, math.log(init_sf2), math.log(1e-2)], dtype=np.float64)
            bounds = [(log_ls_lo, log_ls_hi), (log_sf_lo, log_sf_hi), (log_sn_lo, log_sn_hi)]

        res = minimize(
            _profiled_nll_and_grad,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": self.max_iter, "ftol": 1e-6},
        )
        t = res.x
        if self.ard:
            return np.exp(t[:r]), float(math.exp(t[r])), float(math.exp(t[r + 1]))
        return np.full(r, float(math.exp(t[0])), dtype=np.float64), float(math.exp(t[1])), float(
            math.exp(t[2])
        )

    def fit(
        self, Z: np.ndarray, y: np.ndarray, h_low: Optional[np.ndarray] = None
    ) -> "UniversalKrigingGP":
        Z_arr = np.atleast_2d(np.asarray(Z, dtype=np.float64))
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        n = len(y_arr)

        self.Z_train = Z_arr.copy()
        self.y_mean = float(np.mean(y_arr))
        y_std = float(np.std(y_arr))
        self.y_std = y_std if y_std > 1e-8 else 1.0
        self.y_norm = (y_arr - self.y_mean) / self.y_std

        if h_low is not None:
            h_arr = np.asarray(h_low, dtype=np.float64).ravel()
            self.h_mean = float(np.mean(h_arr))
            h_std = float(np.std(h_arr))
            self.h_std = h_std if h_std > 1e-8 else 1.0
            h_norm: Optional[np.ndarray] = (
                (h_arr - self.h_mean) / self.h_std if (h_std > 1e-8 and n > 4) else None
            )
        else:
            self.h_mean = 0.0
            self.h_std = 1.0
            h_norm = None

        self.lengthscales, self.signal_var, self.noise_var = self._fit_kernel_and_beta(
            Z_arr, h_norm, self.y_norm
        )
        K_f = _matern52_ard_kernel(Z_arr, Z_arr, self.lengthscales, self.signal_var)
        K = K_f + (self.noise_var + 1e-7) * np.eye(n, dtype=np.float64)
        self.L_cho = _safe_cholesky(K, base_jitter=1e-8)
        K_used = self.L_cho[0] @ self.L_cho[0].T
        K_inv = cho_solve(self.L_cho, np.eye(n, dtype=np.float64), check_finite=False)

        if self.nonneg_rho:
            beta_all, A_inv, act = _fit_gls_nonneg_rho(K_inv, h_norm, self.y_norm)
            self.active_rho = act
            if act:
                assert h_norm is not None
                self.H_train = np.column_stack([np.ones(n, dtype=np.float64), h_norm])
                self.beta_norm = beta_all[:2].copy()
            else:
                self.H_train = np.ones((n, 1), dtype=np.float64)
                self.beta_norm = np.array([beta_all[0]], dtype=np.float64)
            self.A_inv = A_inv
        else:
            if h_norm is not None and n > 4:
                self.H_train = np.column_stack([np.ones(n, dtype=np.float64), h_norm])
                self.active_rho = True
            else:
                self.H_train = np.ones((n, 1), dtype=np.float64)
                self.active_rho = False
            beta_u, A_inv, _, _ = _dubrule_loo(K_inv, self.H_train, self.y_norm)
            self.beta_norm = beta_u.copy()
            self.A_inv = A_inv

        # Exact per-fold active-set LOO using the exact factorized matrix K_used (0 jitter mismatch!)
        loo_m, loo_v = _exact_per_fold_constrained_loo(
            K=K_used, K_inv=K_inv, h_vec=h_norm, y=self.y_norm, nonneg_rho=self.nonneg_rho
        )

        resid = self.y_norm - self.H_train @ self.beta_norm
        self.alpha = cho_solve(self.L_cho, resid, check_finite=False)

        if self.active_rho:
            self.rho_orig = float(self.beta_norm[1] * (self.y_std / self.h_std))
            self.bias_orig = float(
                self.y_mean + self.y_std * self.beta_norm[0] - self.rho_orig * self.h_mean
            )
        else:
            self.rho_orig = 0.0
            self.bias_orig = float(self.y_mean + self.y_std * self.beta_norm[0])

        self.loo_mean_orig = self.y_mean + self.y_std * loo_m
        self.loo_var_orig = np.maximum((self.y_std ** 2) * loo_v, 1e-8)
        self.loo_lpd = float(
            np.mean(
                -0.5 * LOG_2PI
                - 0.5 * np.log(self.loo_var_orig)
                - 0.5 * ((y_arr - self.loo_mean_orig) ** 2) / self.loo_var_orig
            )
        )
        return self

    def predict(
        self,
        Z_test: np.ndarray,
        h_test: Optional[np.ndarray] = None,
        return_cov: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        assert self.Z_train is not None and self.lengthscales is not None
        assert self.L_cho is not None and self.alpha is not None
        assert self.H_train is not None and self.beta_norm is not None and self.A_inv is not None

        Zt = np.atleast_2d(np.asarray(Z_test, dtype=np.float64))
        n_t = len(Zt)
        if self.active_rho:
            if h_test is None:
                raise ValueError("h_test required when active_rho=True")
            ht_norm = (np.asarray(h_test, dtype=np.float64).ravel() - self.h_mean) / self.h_std
            H_t = np.column_stack([np.ones(n_t, dtype=np.float64), ht_norm])
        else:
            H_t = np.ones((n_t, 1), dtype=np.float64)

        k_s = _matern52_ard_kernel(Zt, self.Z_train, self.lengthscales, self.signal_var)
        mu_norm = H_t @ self.beta_norm + k_s @ self.alpha
        mu = self.y_mean + self.y_std * mu_norm

        V = cho_solve(self.L_cho, k_s.T, check_finite=False)
        u = H_t.T - self.H_train.T @ V

        if return_cov:
            K_ss = _matern52_ard_kernel(Zt, Zt, self.lengthscales, self.signal_var)
            cov_norm = K_ss - k_s @ V + u.T @ (self.A_inv @ u)
            cov_norm = 0.5 * (cov_norm + cov_norm.T)
            return mu, (self.y_std ** 2) * cov_norm

        quad_u = np.sum(u * (self.A_inv @ u), axis=0)
        var_norm = self.signal_var - np.sum(k_s * V.T, axis=1) + quad_u
        sd = self.y_std * np.sqrt(np.maximum(var_norm, 1e-10))
        return mu, sd

    def sample_joint(
        self,
        Z_test: np.ndarray,
        h_test: Optional[np.ndarray],
        rng: np.random.Generator,
        n_samples: int = 1,
    ) -> np.ndarray:
        """Exact joint posterior samples using strictly lower-triangular Cholesky factor."""
        mu, cov = self.predict(Z_test, h_test=h_test, return_cov=True)
        n_t = len(mu)
        L_lower, _ = _safe_cholesky(cov, base_jitter=1e-7)
        Z = rng.normal(0.0, 1.0, size=(n_t, n_samples))
        return (mu[:, None] + L_lower @ Z).T
