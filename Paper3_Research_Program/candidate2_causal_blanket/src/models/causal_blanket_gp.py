"""Standalone Causal-Blanket GP Models & Per-Node Prequential Misspecification Shield.

Standalone implementation inside `candidate2_causal_blanket` (zero cross-project imports):
  - `ExactMatern52GP`: ARD Matérn-5/2 GP with bounded MAP noise floor and Dubrule LOO.
  - `SAASMatern52GP`: 4-grid LOO-selected Half-Cauchy SAAS ARD Matérn-5/2 GP
    (shared identically across `SAAS-MAP-SCBO`, `Composite-Global-SAAS`, `Expanded-Blanket`,
    and `Full-Ambient SAAS`).
  - `sample_exact_psd`, `predict_obs_moments`, `student_t_log_predictive_density(df=5.0)`.
  - `PrequentialExpertWeights`: unit-rate online Bayesian prediction weights satisfying Theorem B.
  - `PerNodeSafeBlanketBank`: strictly causal 3-expert bank per subsystem node `v = 0..M-1`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from src.benchmarks.network_benchmarks import CausalBlanketGraphSpec

SQRT5: float = math.sqrt(5.0)
LOG_2PI: float = math.log(2.0 * math.pi)
JITTER_DIAG: float = 1e-7

# Weakly-informative log-noise regularizer preventing small-n deterministic variance collapse
LOG_SN2_PRIOR_MEAN: float = math.log(0.012)
LOG_SN2_PRIOR_SD: float = 1.85

BANK_EXPERT_NAMES: Tuple[str, ...] = (
    "Local-Blanket",
    "Expanded-Blanket",
    "Full-Ambient-SAAS",
)
BANK_PRIOR_WEIGHTS: Tuple[float, ...] = (0.50, 0.25, 0.25)


def _fast_logsumexp(a: np.ndarray) -> float:
    arr = np.asarray(a, dtype=np.float64).ravel()
    m = float(np.max(arr))
    if not math.isfinite(m):
        return m
    with np.errstate(over="ignore", under="ignore"):
        return m + math.log(float(np.sum(np.exp(arr - m))))


def _matern52_ard_kernel(
    X1: np.ndarray,
    X2: np.ndarray,
    lengthscales: np.ndarray,
    signal_var: float,
) -> np.ndarray:
    inv_ls = 1.0 / np.maximum(lengthscales, 1e-6)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        A = X1 * inv_ls[None, :]
        B = X2 * inv_ls[None, :]
        sq = (
            np.sum(A * A, axis=1, keepdims=True)
            + np.sum(B * B, axis=1, keepdims=True).T
            - 2.0 * (A @ B.T)
        )
        sq = np.maximum(sq, 0.0)
        r = np.sqrt(sq)
        sr = SQRT5 * r
        return float(signal_var) * (1.0 + sr + (5.0 / 3.0) * sq) * np.exp(-sr)


def _safe_cholesky(K: np.ndarray, base_jitter: float = 1e-7) -> Tuple[np.ndarray, bool]:
    n = K.shape[0]
    K_sym = 0.5 * (K + K.T)
    eye_n = np.eye(n, dtype=np.float64)
    jitter = base_jitter
    for _ in range(8):
        try:
            c, lower = cho_factor(K_sym + jitter * eye_n, lower=True, check_finite=False)
            return np.tril(c), lower
        except np.linalg.LinAlgError:
            jitter *= 10.0
    vals, vecs = np.linalg.eigh(K_sym)
    vals = np.maximum(vals, 1e-5)
    K_psd = (vecs * vals[None, :]) @ vecs.T
    c, lower = cho_factor(K_psd, lower=True, check_finite=False)
    return np.tril(c), lower


def _dubrule_const_loo(
    K_inv: np.ndarray,
    y: np.ndarray,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Exact Dubrule (1983) constant-mean GLS `(beta0, a_inv, loo_mean, loo_var)`."""
    row_sums = np.sum(K_inv, axis=1)
    a11 = float(np.sum(row_sums)) + 1e-10
    a_inv = 1.0 / a11
    beta0 = float(row_sums @ y) * a_inv
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        Qy = K_inv @ y - row_sums * beta0
        q_diag = np.diag(K_inv) - (row_sums * row_sums) * a_inv
    safe_q = np.maximum(q_diag, 1e-10)
    loo_mean = y - Qy / safe_q
    loo_var = 1.0 / safe_q
    return beta0, a_inv, loo_mean, loo_var


def sample_exact_psd(
    mu: np.ndarray,
    cov: np.ndarray,
    rng: np.random.Generator,
    n_samples: int = 1,
    neg_eig_tol: float = 1e-6,
) -> np.ndarray:
    """Draw exact multivariate normal samples without inflating PSD covariance by diagonal jitter."""
    tol = float(neg_eig_tol)
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError(f"neg_eig_tol must be finite and >= 0, got {neg_eig_tol!r}")
    mu_arr = np.asarray(mu, dtype=np.float64).ravel()
    cov_arr = np.asarray(cov, dtype=np.float64)
    if cov_arr.ndim != 2 or cov_arr.shape[0] != cov_arr.shape[1] or cov_arr.shape[0] != len(mu_arr):
        raise ValueError(f"Invalid shapes in sample_exact_psd: mu={mu_arr.shape}, cov={cov_arr.shape}")
    if not (np.all(np.isfinite(mu_arr)) and np.all(np.isfinite(cov_arr))):
        raise ValueError("Non-finite mean or covariance passed to sample_exact_psd")
    cov_sym = 0.5 * cov_arr + 0.5 * cov_arr.T
    max_abs = float(np.max(np.abs(cov_sym), initial=0.0))
    unit = max_abs if max_abs > 1e150 else 1.0
    cov_factor = cov_sym / unit if unit != 1.0 else cov_sym
    n = len(mu_arr)
    z = rng.standard_normal(size=(n, int(n_samples)))
    err_msg = "Covariance matrix is materially indefinite or overflows finite sampling"
    try:
        L, _ = cho_factor(cov_factor, lower=True, check_finite=True)
    except np.linalg.LinAlgError:
        vals, vecs = np.linalg.eigh(cov_factor)
        if not (np.all(np.isfinite(vals)) and np.all(np.isfinite(vecs))):
            raise ValueError(err_msg)
        max_eig = float(np.max(vals))
        scale = max(1.0 / unit, max_eig)
        if float(np.min(vals)) < -tol * scale or not math.isfinite(max_eig * unit):
            raise ValueError(err_msg)
        factor = vecs * np.sqrt(np.maximum(vals, 0.0) * unit)
    else:
        if not np.all(np.isfinite(L)):
            raise ValueError(err_msg)
        factor = np.tril(L)
        if unit != 1.0:
            factor *= math.sqrt(unit)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        out = (mu_arr[:, None] + factor @ z).T
    if not np.all(np.isfinite(out)):
        raise ValueError(err_msg)
    return out


class ExactMatern52GP:
    """ARD Matérn-5/2 GP with fast BLAS analytical gradients, bounded noise floor, and exact LOO."""

    def __init__(
        self,
        ard: bool = True,
        ls_bounds: Tuple[float, float] = (0.05, 25.0),
        noise_bounds: Tuple[float, float] = (5e-4, 1.5),
        max_iter: int = 55,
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
        self.noise_var: float = 1e-2
        self.L_cho: Optional[Tuple[np.ndarray, bool]] = None
        self.K_inv: Optional[np.ndarray] = None
        self.beta0: float = 0.0
        self.a_inv: float = 1.0
        self.alpha: Optional[np.ndarray] = None
        self.loo_mean_orig: Optional[np.ndarray] = None
        self.loo_var_orig: Optional[np.ndarray] = None
        self.loo_lpd: float = -1e9

    def _neg_log_mll_and_grad(
        self,
        theta: np.ndarray,
        y: np.ndarray,
        diff_sq_2d: np.ndarray,
        eye_n: np.ndarray,
        d: int,
    ) -> Tuple[float, np.ndarray]:
        n = len(y)
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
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
            inv_ls2 = 1.0 / (ls * ls)
            scaled_sq = np.maximum((diff_sq_2d @ inv_ls2).reshape(n, n), 0.0)
            r = np.sqrt(scaled_sq)
            sr = SQRT5 * r
            exp_sr = np.exp(-sr)
            K_f = sf2 * (1.0 + sr + (5.0 / 3.0) * scaled_sq) * exp_sr
            K = K_f + (sn2 + JITTER_DIAG) * eye_n

            if not np.all(np.isfinite(K)):
                return 1e8, np.zeros_like(theta)
            try:
                L = cho_factor(K, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                return 1e8, np.zeros_like(theta)

            alpha = cho_solve(L, y, check_finite=False)
            diag_L = np.diag(L[0])
            if np.any(diag_L <= 0.0):
                return 1e8, np.zeros_like(theta)
            log_det = 2.0 * float(np.sum(np.log(diag_L)))
            nll = 0.5 * float(y @ alpha) + 0.5 * log_det + 0.5 * n * LOG_2PI

            # Bounded weakly-informative noise prior (prevents small-n deterministic variance collapse)
            sn_diff = (log_sn2 - LOG_SN2_PRIOR_MEAN) / LOG_SN2_PRIOR_SD
            nll += 0.5 * (sn_diff * sn_diff)

            K_inv = cho_solve(L, eye_n, check_finite=False)
            W = np.outer(alpha, alpha) - K_inv
            g_sf2 = -0.5 * float(np.sum(W * K_f))
            g_sn2 = -0.5 * sn2 * float(np.trace(W)) + sn_diff / LOG_SN2_PRIOR_SD

            common = sf2 * (5.0 / 3.0) * (1.0 + sr) * exp_sr
            WC = W * common
            if self.ard:
                g_ls = -0.5 * (WC.ravel() @ diff_sq_2d) * inv_ls2
                grad = np.concatenate([g_ls, [g_sf2, g_sn2]])
            else:
                g_ls_s = -0.5 * float(np.sum(WC * scaled_sq))
                grad = np.array([g_ls_s, g_sf2, g_sn2], dtype=np.float64)

            if not (math.isfinite(nll) and np.all(np.isfinite(grad))):
                return 1e8, np.zeros_like(theta)
            return nll, grad

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ExactMatern52GP":
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        n, d = X_arr.shape

        self.X_train = X_arr.copy()
        self.y_mean = float(np.mean(y_arr))
        y_std = float(np.std(y_arr))
        self.y_std = y_std if y_std > 1e-8 else 1.0
        self.y_norm = (y_arr - self.y_mean) / self.y_std

        diff = X_arr[:, None, :] - X_arr[None, :, :]
        diff_sq_2d = (diff * diff).reshape(n * n, d)
        eye_n = np.eye(n, dtype=np.float64)

        log_ls_lo, log_ls_hi = math.log(self.ls_bounds[0]), math.log(self.ls_bounds[1])
        log_sf_lo, log_sf_hi = math.log(0.05), math.log(10.0)
        log_sn_lo, log_sn_hi = math.log(self.noise_bounds[0]), math.log(self.noise_bounds[1])

        init_ls = math.log(max(0.45, min(3.0, math.sqrt(d) * 0.35)))
        if self.ard:
            x0 = np.concatenate([np.full(d, init_ls), [0.0, LOG_SN2_PRIOR_MEAN]])
            bounds = [(log_ls_lo, log_ls_hi)] * d + [(log_sf_lo, log_sf_hi), (log_sn_lo, log_sn_hi)]
        else:
            x0 = np.array([init_ls, 0.0, LOG_SN2_PRIOR_MEAN], dtype=np.float64)
            bounds = [(log_ls_lo, log_ls_hi), (log_sf_lo, log_sf_hi), (log_sn_lo, log_sn_hi)]

        res = minimize(
            self._neg_log_mll_and_grad,
            x0,
            args=(self.y_norm, diff_sq_2d, eye_n, d),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": self.max_iter, "ftol": 1e-5},
        )
        th = res.x
        if self.ard:
            self.lengthscales = np.exp(th[:d])
            self.signal_var = float(math.exp(th[d]))
            self.noise_var = float(math.exp(th[d + 1]))
        else:
            self.lengthscales = np.full(d, float(math.exp(th[0])), dtype=np.float64)
            self.signal_var = float(math.exp(th[1]))
            self.noise_var = float(math.exp(th[2]))

        K_f = _matern52_ard_kernel(X_arr, X_arr, self.lengthscales, self.signal_var)
        K = K_f + (self.noise_var + JITTER_DIAG) * eye_n
        self.L_cho = _safe_cholesky(K, base_jitter=1e-8)
        self.K_inv = cho_solve(self.L_cho, eye_n, check_finite=False)
        self.beta0, self.a_inv, loo_m, loo_v = _dubrule_const_loo(self.K_inv, self.y_norm)
        self.alpha = cho_solve(self.L_cho, self.y_norm - self.beta0, check_finite=False)

        self.loo_mean_orig = self.y_mean + self.y_std * loo_m
        self.loo_var_orig = np.maximum((self.y_std * self.y_std) * loo_v, 1e-8)
        self.loo_lpd = float(
            np.mean(
                -0.5 * LOG_2PI
                - 0.5 * np.log(self.loo_var_orig)
                - 0.5 * ((y_arr - self.loo_mean_orig) ** 2) / self.loo_var_orig
            )
        )
        return self

    def predict(self, X_test: np.ndarray, return_cov: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        assert self.X_train is not None and self.lengthscales is not None
        assert self.L_cho is not None and self.alpha is not None
        Xt = np.atleast_2d(np.asarray(X_test, dtype=np.float64))
        k_s = _matern52_ard_kernel(Xt, self.X_train, self.lengthscales, self.signal_var)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            mu_norm = self.beta0 + k_s @ self.alpha
            mu = self.y_mean + self.y_std * mu_norm
            V = cho_solve(self.L_cho, k_s.T, check_finite=False)
            u = 1.0 - np.sum(V, axis=0, keepdims=True)
            if return_cov:
                K_ss = _matern52_ard_kernel(Xt, Xt, self.lengthscales, self.signal_var)
                cov_norm = K_ss - k_s @ V + self.a_inv * (u.T @ u)
                cov_norm = 0.5 * (cov_norm + cov_norm.T)
                return mu, (self.y_std * self.y_std) * cov_norm
            var_norm = self.signal_var - np.sum(k_s * V.T, axis=1) + self.a_inv * (u[0] * u[0])
            sd = self.y_std * np.sqrt(np.maximum(var_norm, 1e-10))
            return mu, sd


class SAASMatern52GP(ExactMatern52GP):
    """4-Grid LOO-Selected Half-Cauchy MAP-SAAS GP (Eriksson & Jankowiak 2021 Supplement)."""

    TAU_GRID: Tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0)

    def __init__(
        self,
        tau_grid: Tuple[float, ...] = TAU_GRID,
        ls_bounds: Tuple[float, float] = (0.05, 50.0),
        noise_bounds: Tuple[float, float] = (5e-4, 1.5),
        max_iter: int = 50,
    ) -> None:
        super().__init__(ard=True, ls_bounds=ls_bounds, noise_bounds=noise_bounds, max_iter=max_iter)
        self.tau_grid = tuple(float(t) for t in tau_grid)
        self.tau_hat: float = 0.1

    def _neg_log_post_fixed_tau(
        self,
        theta: np.ndarray,
        tau: float,
        y: np.ndarray,
        diff_sq_2d: np.ndarray,
        eye_n: np.ndarray,
        d: int,
    ) -> Tuple[float, np.ndarray]:
        nll, g_theta = self._neg_log_mll_and_grad(theta, y, diff_sq_2d, eye_n, d)
        if nll >= 1e7:
            return nll, g_theta
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            tau2 = tau * tau
            log_ls = theta[:d]
            log_eta = -2.0 * log_ls
            eta = np.exp(log_eta)
            eta2 = eta * eta
            denom = tau2 + eta2
            nlp_eta = float(np.sum(-log_eta + np.log(denom)))
            g_log_ls_prior = -2.0 * (-1.0 + 2.0 * eta2 / denom)
            log_sf2 = float(theta[d])
            nlp_sf = 0.25 * (log_sf2 * log_sf2)
            g_sf_prior = 0.5 * log_sf2

            total = nll + nlp_eta + nlp_sf
            grad = g_theta.copy()
            grad[:d] += g_log_ls_prior
            grad[d] += g_sf_prior
            if not (math.isfinite(total) and np.all(np.isfinite(grad))):
                return 1e8, np.zeros_like(theta)
            return total, grad

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SAASMatern52GP":
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        n, d = X_arr.shape

        self.X_train = X_arr.copy()
        self.y_mean = float(np.mean(y_arr))
        y_std = float(np.std(y_arr))
        self.y_std = y_std if y_std > 1e-8 else 1.0
        self.y_norm = (y_arr - self.y_mean) / self.y_std

        diff = X_arr[:, None, :] - X_arr[None, :, :]
        diff_sq_2d = (diff * diff).reshape(n * n, d)
        eye_n = np.eye(n, dtype=np.float64)

        log_ls_lo, log_ls_hi = math.log(self.ls_bounds[0]), math.log(self.ls_bounds[1])
        log_sf_lo, log_sf_hi = math.log(0.05), math.log(10.0)
        log_sn_lo, log_sn_hi = math.log(self.noise_bounds[0]), math.log(self.noise_bounds[1])
        bounds = [(log_ls_lo, log_ls_hi)] * d + [(log_sf_lo, log_sf_hi), (log_sn_lo, log_sn_hi)]

        best_lpd = -1e18
        best_bundle = None
        for tau in self.tau_grid:
            ls_init = min(15.0, max(0.5, 1.0 / math.sqrt(max(tau, 1e-3))))
            theta0 = np.concatenate([np.full(d, math.log(ls_init)), [0.0, LOG_SN2_PRIOR_MEAN]])
            res = minimize(
                self._neg_log_post_fixed_tau,
                theta0,
                args=(tau, self.y_norm, diff_sq_2d, eye_n, d),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": self.max_iter, "ftol": 1e-5},
            )
            th = res.x
            ls = np.exp(th[:d])
            sf2 = float(math.exp(th[d]))
            sn2 = float(math.exp(th[d + 1]))

            K = _matern52_ard_kernel(X_arr, X_arr, ls, sf2) + (sn2 + JITTER_DIAG) * eye_n
            L_cho = _safe_cholesky(K, base_jitter=1e-8)
            K_inv = cho_solve(L_cho, eye_n, check_finite=False)
            beta0, a_inv, loo_m, loo_v = _dubrule_const_loo(K_inv, self.y_norm)
            loo_m_orig = self.y_mean + self.y_std * loo_m
            loo_v_orig = np.maximum((self.y_std * self.y_std) * loo_v, 1e-8)
            lpd = float(
                np.mean(
                    -0.5 * LOG_2PI
                    - 0.5 * np.log(loo_v_orig)
                    - 0.5 * ((y_arr - loo_m_orig) ** 2) / loo_v_orig
                )
            )
            if lpd > best_lpd:
                best_lpd = lpd
                best_bundle = (tau, ls, sf2, sn2, L_cho, K_inv, beta0, a_inv, loo_m_orig, loo_v_orig)

        assert best_bundle is not None
        (
            self.tau_hat,
            self.lengthscales,
            self.signal_var,
            self.noise_var,
            self.L_cho,
            self.K_inv,
            self.beta0,
            self.a_inv,
            self.loo_mean_orig,
            self.loo_var_orig,
        ) = best_bundle
        self.alpha = cho_solve(self.L_cho, self.y_norm - self.beta0, check_finite=False)
        self.loo_lpd = best_lpd
        return self


def sample_gp_joint(
    model: ExactMatern52GP,
    X_test: np.ndarray,
    rng: np.random.Generator,
    n_samples: int = 1,
    neg_eig_tol: float = 1e-6,
) -> np.ndarray:
    """Zero-jitter exact PSD joint posterior sampler for any GP surrogate."""
    mu, cov = model.predict(X_test, return_cov=True)
    return sample_exact_psd(mu, cov, rng, n_samples=n_samples, neg_eig_tol=neg_eig_tol)


def predict_obs_moments(model: ExactMatern52GP, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Matched observation-predictive `(mean_orig, var_obs_orig)` including fitted noise + jitter."""
    mu, sd_f = model.predict(X_test, return_cov=False)
    ystd = float(model.y_std)
    nvar = float(model.noise_var)
    extra_jit = 0.0
    if model.L_cho is not None:
        L_mat = model.L_cho[0]
        diag_mean = float(np.mean(np.sum(L_mat * L_mat, axis=1)))
        extra_jit = max(0.0, diag_mean - float(model.signal_var) - nvar - JITTER_DIAG)
    var_obs = np.maximum(sd_f * sd_f + (ystd * ystd) * (nvar + JITTER_DIAG + extra_jit), 1e-8)
    return mu, var_obs


def student_t_log_predictive_density(
    y_true: np.ndarray,
    mu: np.ndarray,
    var_obs: np.ndarray,
    df: float = 5.0,
) -> np.ndarray:
    """Normalized Student-t(df) log-predictive density (overflow-safe across arbitrarily large |z|)."""
    if isinstance(df, bool):
        raise ValueError("df must be finite and strictly positive")
    nu = float(df)
    if not math.isfinite(nu) or nu <= 0.0:
        raise ValueError("df must be finite and strictly positive")
    y = np.asarray(y_true, dtype=np.float64).ravel()
    m = np.asarray(mu, dtype=np.float64).ravel()
    v = np.asarray(var_obs, dtype=np.float64).ravel()
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(m)) and np.all(np.isfinite(v))):
        raise ValueError("y_true, mu, and var_obs must be finite")
    if not np.all(v > 0.0):
        raise ValueError("var_obs must be strictly positive")
    sd = np.sqrt(v)
    with np.errstate(over="ignore"):
        abs_resid = np.abs(y - m)
        abs_z = abs_resid / sd
    norm_const = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi)
    large = abs_z > 1e8
    log_term = np.empty_like(abs_z)
    if np.any(~large):
        z_s = abs_z[~large]
        log_term[~large] = np.log1p((z_s * z_s) / nu)
    if np.any(large):
        z_b = abs_z[large]
        log_z = np.log(z_b)
        with np.errstate(over="ignore", under="ignore"):
            overflowed = ~np.isfinite(z_b)
            if np.any(overflowed):
                # Recover the log-ratio when finite inputs overflow subtraction or division.
                idx = np.zeros_like(large)
                idx[large] = overflowed
                y_b, m_b, sd_b, resid_b = np.broadcast_arrays(y, m, sd, abs_resid)
                log_resid = np.log(resid_b[idx])
                resid_overflowed = idx & ~np.isfinite(resid_b)
                log_resid[~np.isfinite(log_resid)] = np.logaddexp(
                    np.log(np.abs(y_b[resid_overflowed])), np.log(np.abs(m_b[resid_overflowed]))
                )
                log_z[overflowed] = log_resid - np.log(sd_b[idx])
            log_term[large] = 2.0 * log_z - math.log(nu) + np.log1p(np.exp(math.log(nu) - 2.0 * log_z))
    return norm_const - np.log(sd) - 0.5 * (nu + 1.0) * log_term


class CausalParentScaler:
    """Strictly causal prefix scaler mapping parent states `Y[:, cols]` to `[0,1]`-matched dispersion."""

    def __init__(self, cols: Sequence[int]) -> None:
        self.cols: Tuple[int, ...] = tuple(int(c) for c in cols)
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def fit(self, Y_train_prefix: np.ndarray) -> "CausalParentScaler":
        if not self.cols:
            self.mean_ = np.empty(0, dtype=np.float64)
            self.scale_ = np.empty(0, dtype=np.float64)
            return self
        sub = np.atleast_2d(np.asarray(Y_train_prefix, dtype=np.float64))[:, self.cols]
        self.mean_ = np.mean(sub, axis=0)
        self.scale_ = np.maximum(np.std(sub, axis=0), 1e-4)
        return self

    def transform(self, Y_nodes: np.ndarray) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(Y_nodes, dtype=np.float64))
        if not self.cols:
            return np.empty((len(arr), 0), dtype=np.float64)
        assert self.mean_ is not None and self.scale_ is not None
        sub = arr[:, self.cols]
        return 0.5 + 0.28 * (sub - self.mean_[None, :]) / self.scale_[None, :]


class PrequentialExpertWeights:
    """Unit-rate online Bayesian prediction weights satisfying exact pathwise Theorem B."""

    def __init__(
        self,
        expert_names: Sequence[str] = BANK_EXPERT_NAMES,
        prior_weights: Sequence[float] = BANK_PRIOR_WEIGHTS,
    ) -> None:
        self.expert_names = list(expert_names)
        k = len(self.expert_names)
        priors_raw = np.asarray(prior_weights, dtype=np.float64).ravel()
        if len(priors_raw) != k or not np.all(np.isfinite(priors_raw)) or np.any(priors_raw <= 0.0):
            raise ValueError("prior_weights must be finite and strictly positive")
        log_p = np.log(priors_raw)
        log_p = log_p - _fast_logsumexp(log_p)
        self.priors = np.exp(log_p)
        self.log_weights = log_p.copy()
        self.cum_expert_loglik = np.zeros(k, dtype=np.float64)
        self.cum_mixture_loglik: float = 0.0
        self.n_updates: int = 0

    @property
    def weights(self) -> np.ndarray:
        lw = self.log_weights - _fast_logsumexp(self.log_weights)
        return np.exp(lw)

    def update(self, step_log_densities: np.ndarray) -> Tuple[np.ndarray, float]:
        lp = np.asarray(step_log_densities, dtype=np.float64).ravel()
        if len(lp) != len(self.expert_names) or not np.all(np.isfinite(lp)):
            raise ValueError(f"Invalid step_log_densities: {lp}")
        lp_max = float(np.max(lp))
        lp_rel = lp - lp_max
        log_w_before = self.log_weights - _fast_logsumexp(self.log_weights)
        mix_lp = lp_max + _fast_logsumexp(log_w_before + lp_rel)

        self.cum_mixture_loglik += mix_lp
        self.cum_expert_loglik += lp
        new_lw = log_w_before + lp_rel
        self.log_weights = new_lw - _fast_logsumexp(new_lw)
        self.n_updates += 1
        return self.weights, mix_lp

    def theorem_b_slacks(self) -> np.ndarray:
        """Return `(L_{k} + log(1/pi_{k,0})) - L_{mix}` for each expert k (must be >= 0 pathwise)."""
        mix_nll = -self.cum_mixture_loglik
        exp_nll = -self.cum_expert_loglik
        penalties = -np.log(self.priors)
        return (exp_nll + penalties) - mix_nll


class PerNodeSafeBlanketBank:
    """Per-node 3-expert causal blanket bank (`Local`, `Expanded`, `Full-Ambient SAAS`)."""

    def __init__(
        self,
        graph_spec: CausalBlanketGraphSpec,
        *,
        prior_weights: Sequence[float] = BANK_PRIOR_WEIGHTS,
        t_warm: int = 10,
        df: float = 5.0,
        local_max_iter: int = 55,
        saas_max_iter: int = 45,
    ) -> None:
        self.graph_spec = graph_spec
        self.n_nodes = int(graph_spec.n_nodes)
        self.t_warm = int(t_warm)
        self.df = float(df)
        self.local_max_iter = int(local_max_iter)
        self.saas_max_iter = int(saas_max_iter)
        self.trackers: List[PrequentialExpertWeights] = [
            PrequentialExpertWeights(BANK_EXPERT_NAMES, prior_weights) for _ in range(self.n_nodes)
        ]
        self.step_receipts: List[Dict[str, Any]] = []
        self.weights_trajectory: List[List[List[float]]] = []

        self._fitted_n: int = 0
        self._scalers_loc: List[CausalParentScaler] = []
        self._scalers_exp: List[CausalParentScaler] = []
        self._experts: List[Tuple[ExactMatern52GP, SAASMatern52GP, SAASMatern52GP]] = []

    def _fit_prefix_models(
        self, X_prefix: np.ndarray, Y_prefix: np.ndarray
    ) -> Tuple[
        List[CausalParentScaler],
        List[CausalParentScaler],
        List[Tuple[ExactMatern52GP, SAASMatern52GP, SAASMatern52GP]],
    ]:
        X_tr = np.atleast_2d(np.asarray(X_prefix, dtype=np.float64))
        Y_tr = np.atleast_2d(np.asarray(Y_prefix, dtype=np.float64))
        sc_loc_all: List[CausalParentScaler] = []
        sc_exp_all: List[CausalParentScaler] = []
        models_all: List[Tuple[ExactMatern52GP, SAASMatern52GP, SAASMatern52GP]] = []

        for v in range(self.n_nodes):
            sc_l = CausalParentScaler(self.graph_spec.local_parent_nodes[v]).fit(Y_tr)
            sc_e = CausalParentScaler(self.graph_spec.expanded_parent_nodes[v]).fit(Y_tr)
            Z_l = np.hstack([X_tr[:, self.graph_spec.local_x_idx[v]], sc_l.transform(Y_tr)])
            Z_e = np.hstack([X_tr[:, self.graph_spec.expanded_x_idx[v]], sc_e.transform(Y_tr)])
            yv = Y_tr[:, v]

            m0 = ExactMatern52GP(ard=True, max_iter=self.local_max_iter).fit(Z_l, yv)
            m1 = SAASMatern52GP(max_iter=self.saas_max_iter).fit(Z_e, yv)
            # Expert 2 takes ONLY pure x (zero parent state inputs!)
            m2 = SAASMatern52GP(max_iter=self.saas_max_iter).fit(X_tr, yv)
            sc_loc_all.append(sc_l)
            sc_exp_all.append(sc_e)
            models_all.append((m0, m1, m2))
        return sc_loc_all, sc_exp_all, models_all

    def _score_point_against_models(
        self,
        step_idx: int,
        n_train: int,
        x_pt: np.ndarray,
        y_pt: np.ndarray,
        sc_loc_all: Sequence[CausalParentScaler],
        sc_exp_all: Sequence[CausalParentScaler],
        models_all: Sequence[Tuple[ExactMatern52GP, SAASMatern52GP, SAASMatern52GP]],
    ) -> None:
        x_2d = np.atleast_2d(np.asarray(x_pt, dtype=np.float64))
        y_2d = np.atleast_2d(np.asarray(y_pt, dtype=np.float64))

        mu_mat: List[List[float]] = []
        var_mat: List[List[float]] = []
        lp_mat: List[List[float]] = []
        wb_mat: List[List[float]] = []
        wa_mat: List[List[float]] = []

        for v in range(self.n_nodes):
            wb = self.trackers[v].weights.tolist()
            m0, m1, m2 = models_all[v]
            z_l = np.hstack([x_2d[:, self.graph_spec.local_x_idx[v]], sc_loc_all[v].transform(y_2d)])
            z_e = np.hstack([x_2d[:, self.graph_spec.expanded_x_idx[v]], sc_exp_all[v].transform(y_2d)])

            mu0, v0 = predict_obs_moments(m0, z_l)
            mu1, v1 = predict_obs_moments(m1, z_e)
            mu2, v2 = predict_obs_moments(m2, x_2d)

            mus = np.array([float(mu0[0]), float(mu1[0]), float(mu2[0])], dtype=np.float64)
            vas = np.array([float(v0[0]), float(v1[0]), float(v2[0])], dtype=np.float64)
            yv_true = np.full(3, float(y_2d[0, v]), dtype=np.float64)
            lps = student_t_log_predictive_density(yv_true, mus, vas, df=self.df)
            wa, _ = self.trackers[v].update(lps)

            mu_mat.append(mus.tolist())
            var_mat.append(vas.tolist())
            lp_mat.append(lps.tolist())
            wb_mat.append(wb)
            wa_mat.append(wa.tolist())

        self.weights_trajectory.append(wa_mat)
        self.step_receipts.append(
            {
                "step_idx": int(step_idx),
                "n_train": int(n_train),
                "mu": mu_mat,
                "var_obs": var_mat,
                "lp_t5": lp_mat,
                "weights_before": wb_mat,
                "weights_after": wa_mat,
            }
        )

    def warmup_causal_init(self, X_init: np.ndarray, Y_init: np.ndarray) -> None:
        """Score initial points `s = t_warm .. len(X_init)-1` strictly out-of-sample on `0..s-1`."""
        X_arr = np.atleast_2d(np.asarray(X_init, dtype=np.float64))
        Y_arr = np.atleast_2d(np.asarray(Y_init, dtype=np.float64))
        n_init = len(X_arr)
        for s in range(self.t_warm, n_init):
            sc_l, sc_e, mdls = self._fit_prefix_models(X_arr[:s], Y_arr[:s])
            self._score_point_against_models(s, s, X_arr[s], Y_arr[s], sc_l, sc_e, mdls)

    def fit_current_step(self, X_obs: np.ndarray, Y_obs: np.ndarray) -> None:
        """Fit all 3 experts per node on current observed dataset `0..t-1`."""
        self._scalers_loc, self._scalers_exp, self._experts = self._fit_prefix_models(X_obs, Y_obs)
        self._fitted_n = int(len(X_obs))

    def sample_forward_dag(
        self,
        X_cand: np.ndarray,
        mix_rng: np.random.Generator,
        ts_rng: np.random.Generator,
    ) -> Tuple[np.ndarray, List[int]]:
        """Sample expert per node in `topo_order` and forward-propagate joint candidate samples."""
        assert self._fitted_n > 0 and len(self._experts) == self.n_nodes
        Xc = np.atleast_2d(np.asarray(X_cand, dtype=np.float64))
        Y_tilde = np.zeros((len(Xc), self.n_nodes), dtype=np.float64)
        chosen_experts = [0] * self.n_nodes

        for v in self.graph_spec.topo_order:
            w_v = self.trackers[v].weights
            k_v = int(mix_rng.choice(len(BANK_EXPERT_NAMES), p=w_v))
            chosen_experts[v] = k_v
            m0, m1, m2 = self._experts[v]
            if k_v == 0:
                z_c = np.hstack([Xc[:, self.graph_spec.local_x_idx[v]], self._scalers_loc[v].transform(Y_tilde)])
                Y_tilde[:, v] = sample_gp_joint(m0, z_c, ts_rng, n_samples=1)[0]
            elif k_v == 1:
                z_c = np.hstack([Xc[:, self.graph_spec.expanded_x_idx[v]], self._scalers_exp[v].transform(Y_tilde)])
                Y_tilde[:, v] = sample_gp_joint(m1, z_c, ts_rng, n_samples=1)[0]
            else:
                Y_tilde[:, v] = sample_gp_joint(m2, Xc, ts_rng, n_samples=1)[0]
        return Y_tilde, chosen_experts

    def score_and_update_from_fitted(self, x_new: np.ndarray, y_new: np.ndarray, step_idx: int) -> None:
        """Causally score newly observed `(x_new, y_new)` against already-frozen `0..step_idx-1` models."""
        if int(step_idx) != self._fitted_n:
            raise RuntimeError(f"Causal step mismatch: step_idx={step_idx} != fitted_n={self._fitted_n}")
        self._score_point_against_models(
            step_idx, self._fitted_n, x_new, y_new, self._scalers_loc, self._scalers_exp, self._experts
        )

    def summary(self) -> Dict[str, Any]:
        slacks = np.vstack([tr.theorem_b_slacks() for tr in self.trackers])
        min_slack = float(np.min(slacks))
        hold_all = bool(min_slack >= -1e-10)
        final_w = [tr.weights.tolist() for tr in self.trackers]
        return {
            "expert_names": list(BANK_EXPERT_NAMES),
            "prior_weights": [float(p) for p in self.trackers[0].priors],
            "t_warm": self.t_warm,
            "df": self.df,
            "n_scored_steps": int(self.trackers[0].n_updates),
            "theorem_b_slack": slacks.tolist(),
            "theorem_b_min_slack": min_slack,
            "theorem_b_hold_all_nodes": hold_all,
            "per_node_final_weights": final_w,
            "weights_trajectory": self.weights_trajectory,
        }
