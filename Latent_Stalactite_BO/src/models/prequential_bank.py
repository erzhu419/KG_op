"""Prequential Multi-Expert Constraint Bank for Paper 3 Phase 0v2 (Option B(i)).

Strictly additive module — leaves archived Phase 0 v1 (`l15_stalactite.py`) untouched!
Implements:
  1. `predict_obs_moments`: matched observation-predictive target v_y(x) = v_f(x) + s_y^2 * (noise_var + 1e-7)
     for ExactMatern52GP, SAASMatern52GP, UniversalKrigingGP, and HybridUniversalKrigingGP.
  2. Low-fidelity surrogate bank trained strictly on low-fi (X_low, G_low) prefixes:
       - `RidgeLowFiSurrogate`: Huber-cleaned CV-tuned L2 Ridge regression
       - `KRRLowFiSurrogate`: Huber-cleaned CV-tuned isotropic RBF Kernel Ridge Regression
       - `TraceBalancedL15Encoder`: validation-selected group-lasso lambda in {0.0, 3e-3, 1.5e-2}
         + reliability-weighted trace-balanced Jacobian Gram matrix C_tilde = sum_j a_j C_j / (tr(C_j) + eps)
  3. `HybridUniversalKrigingGP`: Universal Kriging with nonnegative GLS slope (rho >= 0) and
     latent-ARD + isotropic-ambient residual kernel:
       k(x, x') = sigma_z^2 * k_M52_ARD(U^T x, U^T x') + sigma_amb^2 * k_M52_iso(x, x')
     (r_eff + 4 covariance parameters + trend/slope parameters).
  4. `PrequentialExpertWeights`: exact unit-rate online Bayesian prediction weighting
     w_{k,t} propto pi_{k,0} * prod_{s=t0}^{t-1} p_{k,s}(y_s | D_s) satisfying the pathwise
     cumulative log-loss inequality sum -log q_s(y_s) <= sum -log p_{0,s}(y_s) + log(1 / pi_{0,0}).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.stats import norm
import torch
import torch.nn as nn

from src.models.gp_core import (
    ExactMatern52GP,
    SAASMatern52GP,
    UniversalKrigingGP,
    _exact_per_fold_constrained_loo,
    _fit_gls_nonneg_rho,
    _matern52_ard_kernel,
    _safe_cholesky,
)
from src.models.l15_stalactite import _GroupSparseBottleneckNet

LOG_2PI = math.log(2.0 * math.pi)
SQRT5 = math.sqrt(5.0)
JITTER_DIAG = 1e-7


def _fast_logsumexp(a: np.ndarray) -> float:
    """Exact overflow/underflow-safe scalar logsumexp without SciPy dispatch overhead."""
    arr = np.asarray(a, dtype=np.float64).ravel()
    m = float(np.max(arr))
    if not math.isfinite(m):
        return m
    return m + math.log(float(np.sum(np.exp(arr - m))))


def predict_obs_moments(
    model: Any,
    X_test: np.ndarray,
    *,
    Z_test: Optional[np.ndarray] = None,
    h_test: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return matched observation-predictive `(mean_orig, var_obs_orig)` in original response units.

    Matches the observation-predictive target `v_y(x) = v_f(x) + s_y^2 * (noise_var + 1e-7)`
    used by analytic LOO and forward prequential scoring.
    """
    if isinstance(model, HybridUniversalKrigingGP):
        assert Z_test is not None
        mu, sd_f = model.predict(Z_test, X_test, h_test=h_test, return_cov=False)
    elif isinstance(model, CalibratedIsoUKGP):
        mu, sd_f = model.predict(X_test, h_test=h_test, return_cov=False)
    elif isinstance(model, UniversalKrigingGP):
        feat = Z_test if (Z_test is not None and model.Z_train is not None and Z_test.shape[1] == model.Z_train.shape[1]) else X_test
        mu, sd_f = model.predict(feat, h_test=h_test, return_cov=False)
    else:
        mu, sd_f = model.predict(X_test, return_cov=False)
    ystd = float(getattr(model, "y_std", 1.0))
    nvar = float(getattr(model, "noise_var", 1e-5))
    # Match exact diagonal jitter & 1e-8 variance floor used by analytic LOO
    extra_jit = 0.0
    l_cho = getattr(model, "L_cho", None)
    if l_cho is not None:
        L_mat = l_cho[0]
        amp = float(model.sf2_z + model.sf2_amb) if isinstance(model, HybridUniversalKrigingGP) else float(getattr(model, "signal_var", 1.0))
        diag_mean = float(np.mean(np.sum(L_mat * L_mat, axis=1)))
        extra_jit = max(0.0, diag_mean - amp - nvar - JITTER_DIAG)
    var_obs = np.maximum(sd_f ** 2 + (ystd ** 2) * (nvar + JITTER_DIAG + extra_jit), 1e-8)
    return mu, var_obs


def log_predictive_density(y_true: np.ndarray, mu: np.ndarray, var_obs: np.ndarray) -> np.ndarray:
    """Pointwise Gaussian log-predictive density in original units."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    m = np.asarray(mu, dtype=np.float64).ravel()
    v = np.maximum(np.asarray(var_obs, dtype=np.float64).ravel(), 1e-10)
    return -0.5 * LOG_2PI - 0.5 * np.log(v) - 0.5 * ((y - m) ** 2) / v


def student_t_log_predictive_density(
    y_true: np.ndarray,
    mu: np.ndarray,
    var_obs: np.ndarray,
    df: float = 5.0,
) -> np.ndarray:
    """Proper normalized Student-t(df) log-predictive density in original units.

    Bounding tail sensitivity logarithmically eliminates single-outlier small-n variance-inflation
    gaming on skewed constraints while remaining a valid normalized probability density
    (integral == 1), preserving exact pathwise Theorem B log-loss regret bounds verbatim.
    Uses overflow-safe log-scale evaluation for arbitrarily large finite residuals (e.g. |z| > 1e150).
    """
    nu = float(df)
    if nu <= 0.0:
        raise ValueError("df must be strictly positive")
    y = np.asarray(y_true, dtype=np.float64).ravel()
    m = np.asarray(mu, dtype=np.float64).ravel()
    v = np.maximum(np.asarray(var_obs, dtype=np.float64).ravel(), 1e-10)
    sd = np.sqrt(v)
    abs_z = np.abs(y - m) / sd
    norm_const = math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi)
    # Overflow-safe log(1 + z^2 / nu): switch to 2*log(|z|) - log(nu) + log1p(nu / z^2) for |z| > 1e8
    large = abs_z > 1e8
    log_term = np.empty_like(abs_z)
    if np.any(~large):
        z_small = abs_z[~large]
        log_term[~large] = np.log1p((z_small * z_small) / nu)
    if np.any(large):
        z_big = abs_z[large]
        log_z = np.log(z_big)
        log_term[large] = 2.0 * log_z - math.log(nu) + np.log1p(np.exp(math.log(nu) - 2.0 * log_z))
    return norm_const - np.log(sd) - 0.5 * (nu + 1.0) * log_term


def predictive_diagnostics(y_true: np.ndarray, mu: np.ndarray, var_obs: np.ndarray) -> Dict[str, float]:
    """Decompose predictive quality: LPD, mean log-var, z^2, 90/95% coverage, MSE, R^2, feas-Brier."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    m = np.asarray(mu, dtype=np.float64).ravel()
    v = np.maximum(np.asarray(var_obs, dtype=np.float64).ravel(), 1e-10)
    sd = np.sqrt(v)
    err = y - m
    z2 = (err ** 2) / v
    lpd = -0.5 * LOG_2PI - 0.5 * np.log(v) - 0.5 * z2
    mse = float(np.mean(err ** 2))
    var_y = float(np.var(y))
    r2 = float(1.0 - mse / var_y) if var_y > 1e-12 else 0.0
    p_feas = np.clip(norm.cdf(-m / sd), 0.0, 1.0)
    y_feas = (y <= 0.0).astype(np.float64)
    brier = float(np.mean((p_feas - y_feas) ** 2))
    return {
        "mean_lpd": float(np.mean(lpd)),
        "mean_log_var": float(np.mean(np.log(v))),
        "mean_z2": float(np.mean(z2)),
        "cov90": float(np.mean(np.abs(err) <= 1.6448536269514722 * sd)),
        "cov95": float(np.mean(np.abs(err) <= 1.959963984540054 * sd)),
        "mse": mse,
        "r2": r2,
        "pfeas_brier": brier,
    }


def _huber_clip_standardize(G_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Median/MAD robust standardization + 3.5-MAD Winsorization (outlier-safe)."""
    med = np.median(G_arr, axis=0)
    mad = 1.4826 * np.median(np.abs(G_arr - med[None, :]), axis=0)
    scale = np.where(mad > 1e-6, mad, np.maximum(np.std(G_arr, axis=0), 1e-4))
    G_std = np.clip((G_arr - med[None, :]) / scale[None, :], -3.5, 3.5)
    return G_std, med, scale


class RidgeLowFiSurrogate:
    """Huber-cleaned CV-tuned L2 Ridge surrogate on raw x in [0,1]^d."""

    ALPHA_GRID: Tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0, 100.0)

    def __init__(self, seed: int = 0) -> None:
        self.seed = int(seed)
        self.y_med: Optional[np.ndarray] = None
        self.y_scale: Optional[np.ndarray] = None
        self.W: Optional[np.ndarray] = None  # (d + 1, m)
        self.best_alphas: List[float] = []
        self.val_r2: Optional[np.ndarray] = None

    def fit(self, X_low: np.ndarray, G_low: np.ndarray) -> "RidgeLowFiSurrogate":
        X_arr = np.asarray(X_low, dtype=np.float64)
        G_arr = np.asarray(G_low, dtype=np.float64)
        if G_arr.ndim == 1:
            G_arr = G_arr[:, None]
        n, d = X_arr.shape
        m = G_arr.shape[1]
        G_std, med, scale = _huber_clip_standardize(G_arr)
        self.y_med = med
        self.y_scale = scale

        Xc = X_arr - 0.5
        Phi = np.hstack([np.ones((n, 1), dtype=np.float64), Xc])
        reg_diag = np.ones(d + 1, dtype=np.float64)
        reg_diag[0] = 1e-6  # unpenalized intercept

        rng = np.random.default_rng(self.seed + 1111)
        perm = rng.permutation(n)
        n_folds = min(5, max(2, n // 10))
        folds = np.array_split(perm, n_folds)

        W_all = np.zeros((d + 1, m), dtype=np.float64)
        val_r2 = np.zeros(m, dtype=np.float64)
        self.best_alphas = []

        for j in range(m):
            best_a = 1.0
            best_mse = float("inf")
            best_preds = np.zeros(n, dtype=np.float64)
            yj = G_std[:, j]
            for alpha in self.ALPHA_GRID:
                oof = np.zeros(n, dtype=np.float64)
                for fidx in folds:
                    mask = np.ones(n, dtype=bool)
                    mask[fidx] = False
                    P_tr = Phi[mask]
                    A = P_tr.T @ P_tr + float(alpha) * np.diag(reg_diag)
                    b = P_tr.T @ yj[mask]
                    w = np.linalg.solve(A, b)
                    oof[fidx] = Phi[fidx] @ w
                mse = float(np.mean((yj - oof) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_a = float(alpha)
                    best_preds = oof
            A_full = Phi.T @ Phi + best_a * np.diag(reg_diag)
            W_all[:, j] = np.linalg.solve(A_full, Phi.T @ yj)
            self.best_alphas.append(best_a)
            vy = float(np.var(yj))
            val_r2[j] = float(1.0 - np.mean((yj - best_preds) ** 2) / vy) if vy > 1e-12 else 0.0

        self.W = W_all
        self.val_r2 = val_r2
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.W is not None and self.y_med is not None and self.y_scale is not None
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        Phi = np.hstack([np.ones((len(X_arr), 1), dtype=np.float64), X_arr - 0.5])
        return self.y_med[None, :] + self.y_scale[None, :] * (Phi @ self.W)


class KRRLowFiSurrogate:
    """Huber-cleaned CV-tuned isotropic RBF Kernel Ridge Regression on raw x in [0,1]^d."""

    LS_MULT_GRID: Tuple[float, ...] = (0.4, 0.8, 1.5)
    ALPHA_GRID: Tuple[float, ...] = (1e-2, 1e-1, 1.0)

    def __init__(self, seed: int = 0) -> None:
        self.seed = int(seed)
        self.X_train: Optional[np.ndarray] = None
        self.y_med: Optional[np.ndarray] = None
        self.y_scale: Optional[np.ndarray] = None
        self.ls_per_con: List[float] = []
        self.alpha_per_con: List[float] = []
        self.dual_weights: List[np.ndarray] = []
        self.val_r2: Optional[np.ndarray] = None

    def fit(self, X_low: np.ndarray, G_low: np.ndarray) -> "KRRLowFiSurrogate":
        X_arr = np.asarray(X_low, dtype=np.float64)
        G_arr = np.asarray(G_low, dtype=np.float64)
        if G_arr.ndim == 1:
            G_arr = G_arr[:, None]
        n, d = X_arr.shape
        m = G_arr.shape[1]
        G_std, med, scale = _huber_clip_standardize(G_arr)
        self.X_train = X_arr.copy()
        self.y_med = med
        self.y_scale = scale

        sq_d = cdist(X_arr, X_arr, metric="sqeuclidean")
        base_ls = math.sqrt(float(d)) * 0.65

        # Fast exact analytic LOO for KRR: y - y_hat_loo = (K_reg^{-1} y) / diag(K_reg^{-1})
        self.ls_per_con = []
        self.alpha_per_con = []
        self.dual_weights = []
        val_r2 = np.zeros(m, dtype=np.float64)

        # Precompute kernel factorizations across the 3x3 grid once for all constraints!
        cand_cache: List[Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]] = []
        eye_n = np.eye(n, dtype=np.float64)
        for lm in self.LS_MULT_GRID:
            ls = base_ls * lm
            K = np.exp(-0.5 * sq_d / (ls * ls))
            for alpha in self.ALPHA_GRID:
                K_reg = K + float(alpha) * eye_n
                L = cho_factor(K_reg, lower=True, check_finite=False)
                K_inv = cho_solve(L, eye_n, check_finite=False)
                inv_diag = np.maximum(np.diag(K_inv), 1e-10)
                cand_cache.append((ls, float(alpha), L[0], K_inv, inv_diag))

        for j in range(m):
            yj = G_std[:, j]
            best_mse = float("inf")
            best_entry: Optional[Tuple[float, float, np.ndarray]] = None
            for ls, alpha, L_mat, K_inv, inv_diag in cand_cache:
                w = cho_solve((L_mat, True), yj, check_finite=False)
                loo_err = w / inv_diag
                mse = float(np.mean(loo_err ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_entry = (ls, alpha, w)
            assert best_entry is not None
            ls_b, alpha_b, w_b = best_entry
            self.ls_per_con.append(ls_b)
            self.alpha_per_con.append(alpha_b)
            self.dual_weights.append(w_b)
            vy = float(np.var(yj))
            val_r2[j] = float(1.0 - best_mse / vy) if vy > 1e-12 else 0.0

        self.val_r2 = val_r2
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.X_train is not None and self.y_med is not None and self.y_scale is not None
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        sq_d = cdist(X_arr, self.X_train, metric="sqeuclidean")
        m = len(self.dual_weights)
        out = np.zeros((len(X_arr), m), dtype=np.float64)
        for j in range(m):
            ls = self.ls_per_con[j]
            K = np.exp(-0.5 * sq_d / (ls * ls))
            out[:, j] = self.y_med[j] + self.y_scale[j] * (K @ self.dual_weights[j])
        return out


class TraceBalancedL15Encoder:
    """Validation-tuned group-lasso Bottleneck MLP + Trace-Balanced Active Subspace.

    Fixes both Round 4 defects:
      1. Selects `group_lasso_lambda in {0.0, 3e-3, 1.5e-2}` strictly by low-fi validation loss
         so dense operators (e.g. Rover56D) never collapse W_1 -> 0.
      2. Trace-normalizes each constraint's Jacobian Gram matrix C_j / (tr(C_j) + eps) weighted
         by reliability a_j = max(val_r2_j, 0.0) so a single high-gradient constraint cannot
         starve other constraints while unreliable noise heads get zero weight.
    """

    LAMBDA_GRID: Tuple[float, ...] = (0.0, 3e-3, 1.5e-2)

    def __init__(
        self,
        bottleneck_rank: int = 12,
        max_subspace_dim: int = 10,
        energy_threshold: float = 0.96,
        weight_decay: float = 1e-3,
        epochs: int = 240,
        lr: float = 8e-3,
        seed: int = 0,
    ) -> None:
        self.bottleneck_rank = int(bottleneck_rank)
        self.max_subspace_dim = int(max_subspace_dim)
        self.energy_threshold = float(energy_threshold)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.seed = int(seed)

        self.dim: int = 0
        self.n_con: int = 0
        self.selected_lambda: float = 0.0
        self.net: Optional[_GroupSparseBottleneckNet] = None
        self.y_med: Optional[np.ndarray] = None
        self.y_scale: Optional[np.ndarray] = None
        self.U_sub: Optional[np.ndarray] = None
        self.z_min: Optional[np.ndarray] = None
        self.z_span: Optional[np.ndarray] = None
        self.val_r2: Optional[np.ndarray] = None
        self.subspace_dim: int = 0

    def _train_single(
        self,
        xt: torch.Tensor,
        yt: torch.Tensor,
        xv: torch.Tensor,
        yv: torch.Tensor,
        d: int,
        m: int,
        grp_lam: float,
        seed_offset: int,
    ) -> Tuple[float, _GroupSparseBottleneckNet]:
        torch.manual_seed(self.seed + seed_offset)
        rank = min(self.bottleneck_rank, d)
        net = _GroupSparseBottleneckNet(dim=d, n_con=m, rank=rank, hidden=64)
        huber = nn.HuberLoss(reduction="mean", delta=1.35)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=5e-4)

        best_val = float("inf")
        best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        patience_cnt = 0

        for ep in range(self.epochs):
            net.train()
            opt.zero_grad()
            pred = net(xt)
            data_loss = huber(pred, yt)
            if grp_lam > 0.0:
                W1 = net.bottleneck.weight
                col_norms = torch.sqrt(torch.sum(W1 * W1, dim=0) + 1e-8)
                loss = data_loss + float(grp_lam) * torch.mean(col_norms)
            else:
                loss = data_loss
            loss.backward()
            opt.step()
            sched.step()

            if (ep + 1) % 4 == 0 or ep == self.epochs - 1:
                net.eval()
                with torch.no_grad():
                    vloss = float(huber(net(xv), yv).item())
                if vloss < best_val - 1e-4:
                    best_val = vloss
                    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                    patience_cnt = 0
                else:
                    patience_cnt += 1
                    if patience_cnt >= 10 and ep >= 60:
                        break

        net.load_state_dict(best_state)
        net.eval()
        return best_val, net

    def fit(self, X_low: np.ndarray, G_low: np.ndarray) -> "TraceBalancedL15Encoder":
        torch.set_num_threads(1)
        X_arr = np.asarray(X_low, dtype=np.float64)
        G_arr = np.asarray(G_low, dtype=np.float64)
        n, d = X_arr.shape
        m = G_arr.shape[1]
        self.dim = d
        self.n_con = m

        med = np.median(G_arr, axis=0)
        mad = 1.4826 * np.median(np.abs(G_arr - med[None, :]), axis=0)
        scale = np.where(mad > 1e-6, mad, np.maximum(np.std(G_arr, axis=0), 1e-4))
        self.y_med = med
        self.y_scale = scale
        G_std = (G_arr - med[None, :]) / scale[None, :]

        rng = np.random.default_rng(self.seed + 31337)
        perm = rng.permutation(n)
        n_val = max(16, int(0.20 * n))
        val_idx = perm[:n_val]
        trn_idx = perm[n_val:]

        X_c = X_arr - 0.5
        xt = torch.tensor(X_c[trn_idx], dtype=torch.float32)
        yt = torch.tensor(G_std[trn_idx], dtype=torch.float32)
        xv = torch.tensor(X_c[val_idx], dtype=torch.float32)
        yv = torch.tensor(G_std[val_idx], dtype=torch.float32)

        best_val = float("inf")
        best_net: Optional[_GroupSparseBottleneckNet] = None
        best_lam = 0.0
        for idx, lam in enumerate(self.LAMBDA_GRID):
            vloss, net = self._train_single(xt, yt, xv, yv, d, m, lam, seed_offset=idx * 101)
            if vloss < best_val:
                best_val = vloss
                best_net = net
                best_lam = lam

        assert best_net is not None
        self.net = best_net
        self.selected_lambda = float(best_lam)

        with torch.no_grad():
            vp = best_net(xv).numpy().astype(np.float64)
        yv_np = G_std[val_idx]
        vres = yv_np - vp
        vmad = 1.4826 * np.median(np.abs(vres - np.median(vres, axis=0)[None, :]), axis=0)
        v_inlier = np.abs(vres) <= 3.0 * np.maximum(vmad[None, :], 0.15)
        r2_list = []
        for j in range(m):
            mask = v_inlier[:, j]
            if int(mask.sum()) < 8:
                r2_list.append(0.0)
            else:
                yt_j = yv_np[mask, j]
                yp_j = vp[mask, j]
                ss_tot = float(np.sum((yt_j - np.mean(yt_j)) ** 2)) + 1e-10
                ss_res = float(np.sum((yt_j - yp_j) ** 2))
                r2_list.append(float(1.0 - ss_res / ss_tot))
        self.val_r2 = np.array(r2_list, dtype=np.float64)

        # Trace-balanced reliability-weighted Jacobian Gram matrix C_tilde = sum_j a_j C_j / (tr(C_j) + eps)
        # Cap reliability weight at val_r2=0.15 so a deterministic 0.95 constraint cannot starve noisy 0.15 constraints!
        n_jac = min(256, n)
        x_jac = torch.tensor(X_c[:n_jac], dtype=torch.float32, requires_grad=True)
        out_jac = best_net(x_jac)
        rel_w = np.clip(self.val_r2 / 0.15, 0.0, 1.0)
        if float(np.sum(rel_w)) <= 1e-8:
            rel_w = np.ones(m, dtype=np.float64)
        rel_w = rel_w / float(np.sum(rel_w))

        C = np.zeros((d, d), dtype=np.float64)
        for j in range(m):
            grads = torch.autograd.grad(
                out_jac[:, j].sum(), x_jac, retain_graph=(j < m - 1), create_graph=False
            )[0]
            G_j = grads.detach().numpy().astype(np.float64)
            C_j = (G_j.T @ G_j) / float(n_jac)
            tr_j = float(np.trace(C_j))
            C += float(rel_w[j]) * (C_j / (tr_j + 1e-3))

        C = 0.5 * (C + C.T)
        eigvals, eigvecs = np.linalg.eigh(C)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]

        total_energy = float(np.sum(eigvals))
        if total_energy <= 1e-12:
            r_eff = min(4, d)
        else:
            cum = np.cumsum(eigvals) / total_energy
            r_eff = int(np.searchsorted(cum, self.energy_threshold) + 1)
            r_eff = max(2, min(r_eff, self.max_subspace_dim, d))

        U = eigvecs[:, :r_eff].copy()
        for k in range(r_eff):
            idx_max = int(np.argmax(np.abs(U[:, k])))
            if U[idx_max, k] < 0.0:
                U[:, k] = -U[:, k]

        self.U_sub = U
        self.subspace_dim = r_eff
        Z_all = X_arr @ U
        self.z_min = np.min(Z_all, axis=0)
        self.z_span = np.maximum(np.max(Z_all, axis=0) - self.z_min, 1e-3)
        return self

    def project(self, X: np.ndarray) -> np.ndarray:
        assert self.U_sub is not None and self.z_min is not None and self.z_span is not None
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        return (X_arr @ self.U_sub - self.z_min[None, :]) / self.z_span[None, :]

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.net is not None and self.y_med is not None and self.y_scale is not None
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        xt = torch.tensor(X_arr - 0.5, dtype=torch.float32)
        self.net.eval()
        with torch.no_grad():
            g_std = self.net(xt).numpy().astype(np.float64)
        return self.y_med[None, :] + self.y_scale[None, :] * g_std


def sample_exact_psd(
    mu: np.ndarray,
    cov: np.ndarray,
    rng: np.random.Generator,
    n_samples: int = 1,
    neg_eig_tol: float = 1e-6,
) -> np.ndarray:
    """Draw exact multivariate normal samples without inflating returned PSD covariance with jitter.

    Strictly rejects nonfinite inputs, invalid `neg_eig_tol`, and materially indefinite matrices
    (`min_eig < -neg_eig_tol * scale`); clips only tiny numerical-roundoff negatives in
    `[-neg_eig_tol * scale, 0.0]` to `0.0`.
    """
    tol = float(neg_eig_tol)
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError(f"neg_eig_tol must be finite and >= 0, got {neg_eig_tol!r}")
    mu_arr = np.asarray(mu, dtype=np.float64).ravel()
    cov_arr = np.asarray(cov, dtype=np.float64)
    if cov_arr.ndim != 2 or cov_arr.shape[0] != cov_arr.shape[1] or cov_arr.shape[0] != len(mu_arr):
        raise ValueError(f"Invalid shapes for sample_exact_psd: mu={mu_arr.shape}, cov={cov_arr.shape}")
    if not (np.all(np.isfinite(mu_arr)) and np.all(np.isfinite(cov_arr))):
        raise ValueError("Non-finite mean or covariance passed to sample_exact_psd")
    cov_sym = 0.5 * cov_arr + 0.5 * cov_arr.T
    max_abs = float(np.max(np.abs(cov_sym), initial=0.0))
    # Use scaled units for both factorizations when LAPACK intermediates could overflow.
    unit = max_abs if max_abs > 1e150 else 1.0
    cov_factor = cov_sym / unit if unit != 1.0 else cov_sym
    n = len(mu_arr)
    z = rng.standard_normal(size=(n, int(n_samples)))
    sampling_error = "Covariance matrix is materially indefinite or overflows finite sampling"
    try:
        L, _ = cho_factor(cov_factor, lower=True, check_finite=True)
    except np.linalg.LinAlgError:
        try:
            vals, vecs = np.linalg.eigh(cov_factor)
        except np.linalg.LinAlgError as exc:
            raise ValueError(sampling_error) from exc
        if not (np.all(np.isfinite(vals)) and np.all(np.isfinite(vecs))):
            raise ValueError(sampling_error)
        max_eig = float(np.max(vals))
        # Compare in the same units as vals, preserving the absolute tolerance floor.
        scale = max(1.0 / unit, max_eig)
        if float(np.min(vals)) < -tol * scale or not math.isfinite(max_eig * unit):
            raise ValueError(sampling_error)
        factor = vecs * np.sqrt(np.maximum(vals, 0.0) * unit)
    else:
        if not np.all(np.isfinite(L)):
            raise ValueError(sampling_error)
        factor = np.tril(L)
        if unit != 1.0:
            factor *= math.sqrt(unit)
    with np.errstate(over="ignore", invalid="ignore"):
        out = (mu_arr[:, None] + factor @ z).T
    if not np.all(np.isfinite(out)):
        raise ValueError(sampling_error)
    return out


_sample_exact_psd = sample_exact_psd


def _matern52_iso_kernel(X1: np.ndarray, X2: np.ndarray, ls: float, sf2: float) -> np.ndarray:
    sq = np.maximum(cdist(X1, X2, metric="sqeuclidean") / (ls * ls), 0.0)
    dist = np.sqrt(sq)
    sr = SQRT5 * dist
    return sf2 * (1.0 + sr + (5.0 / 3.0) * sq) * np.exp(-sr)


# Shared weakly-informative MAP prior constants on standardized (unit-variance) targets
MAP_LOG_SN2_MEAN = math.log(0.03)
MAP_LOG_SN2_SD = 1.5
MAP_LOG_SF2_MEAN = 0.0
MAP_LOG_SF2_SD = 1.2
MAP_LOG_LS_SD = 1.5


class CalibratedIsoUKGP:
    """Calibrated MAP-regularized Isotropic Matérn-5/2 Universal Kriging GP.

    Unifies the isotropic source-free null (`h_low=None`, `E0_IsoAmbient`) and isotropic-residual
    source-transfer experts (`h_low=h_ridge` / `h_krr`, `E1_Ridge_IsoRes` / `E2_KRR_IsoRes`)
    under the EXACT SAME kernel, bounds, and weakly-informative MAP hyperparameter prior!
    Consequently, whenever `nonneg_rho=True` hits the KKT boundary `rho = 0`, `E1`/`E2` reduce
    bit-for-bit to `E0_IsoAmbient` — eliminating calibration asymmetry on R3.
    """

    def __init__(
        self,
        nonneg_rho: bool = True,
        noise_bounds: Tuple[float, float] = (1e-3, 1.5),
        max_iter: int = 60,
        map_prior: bool = True,
    ) -> None:
        self.nonneg_rho = bool(nonneg_rho)
        self.noise_bounds = noise_bounds
        self.max_iter = int(max_iter)
        self.map_prior = bool(map_prior)

        self.X_train: Optional[np.ndarray] = None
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
        self.ls_amb: float = 1.0
        self.signal_var: float = 1.0
        self.noise_var: float = 0.03
        self.L_cho: Optional[Tuple[np.ndarray, bool]] = None
        self.alpha: Optional[np.ndarray] = None
        self.loo_mean_orig: Optional[np.ndarray] = None
        self.loo_var_orig: Optional[np.ndarray] = None
        self.loo_lpd: float = -1e9

    def fit(self, X: np.ndarray, y: np.ndarray, h_low: Optional[np.ndarray] = None) -> "CalibratedIsoUKGP":
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        n, d = X_arr.shape

        self.X_train = X_arr.copy()
        self.y_mean = float(np.mean(y_arr))
        self.y_std = float(np.std(y_arr))
        if self.y_std < 1e-8:
            self.y_std = 1.0
        y_norm = (y_arr - self.y_mean) / self.y_std
        self.y_norm = y_norm

        h_norm: Optional[np.ndarray] = None
        if h_low is not None:
            h_arr = np.asarray(h_low, dtype=np.float64).ravel()
            h_std = float(np.std(h_arr))
            if h_std > 1e-8:
                self.h_mean = float(np.mean(h_arr))
                self.h_std = h_std
                h_norm = (h_arr - self.h_mean) / self.h_std
            else:
                self.h_mean = float(np.mean(h_arr))
                self.h_std = 1.0

        sq_x = cdist(X_arr, X_arr, metric="sqeuclidean")
        can_use_h = h_norm is not None and n > 4
        H_full = np.column_stack([np.ones(n, dtype=np.float64), h_norm]) if can_use_h else np.ones((n, 1), dtype=np.float64)
        prior_log_ls = math.log(max(0.8, math.sqrt(d) * 0.5))

        def _obj_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            log_ls = float(theta[0])
            log_sf2 = float(theta[1])
            log_sn2 = float(theta[2])
            ls = math.exp(log_ls)
            sf2 = math.exp(log_sf2)
            sn2 = math.exp(log_sn2)

            sc_x = np.maximum(sq_x / (ls * ls), 0.0)
            dist_x = np.sqrt(sc_x)
            sr_x = SQRT5 * dist_x
            exp_x = np.exp(-sr_x)
            K_x = sf2 * (1.0 + sr_x + (5.0 / 3.0) * sc_x) * exp_x
            K = K_x + (sn2 + JITTER_DIAG) * np.eye(n, dtype=np.float64)

            try:
                L = cho_factor(K, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                return 1e8, np.zeros_like(theta)

            K_inv = cho_solve(L, np.eye(n, dtype=np.float64), check_finite=False)
            if self.nonneg_rho and can_use_h:
                assert h_norm is not None
                beta_all, _, act = _fit_gls_nonneg_rho(K_inv, h_norm, y_norm)
                resid = y_norm - (beta_all[0] + (beta_all[1] * h_norm if act else 0.0))
            else:
                A = H_full.T @ K_inv @ H_full + 1e-10 * np.eye(H_full.shape[1])
                beta_u = np.linalg.solve(A, H_full.T @ (K_inv @ y_norm))
                resid = y_norm - H_full @ beta_u

            alpha = cho_solve(L, resid, check_finite=False)
            log_det = 2.0 * float(np.sum(np.log(np.diag(L[0]))))
            nll = 0.5 * float(resid @ alpha) + 0.5 * log_det + 0.5 * n * LOG_2PI

            W = np.outer(alpha, alpha) - K_inv
            g_sf2 = -0.5 * float(np.sum(W * K_x))
            g_sn2 = -0.5 * sn2 * float(np.trace(W))
            cx = sf2 * (5.0 / 3.0) * (1.0 + sr_x) * exp_x
            g_ls = -0.5 * float(np.sum((W * cx) * sc_x))

            if self.map_prior:
                nll += (
                    0.5 * ((log_ls - prior_log_ls) / MAP_LOG_LS_SD) ** 2
                    + 0.5 * ((log_sf2 - MAP_LOG_SF2_MEAN) / MAP_LOG_SF2_SD) ** 2
                    + 0.5 * ((log_sn2 - MAP_LOG_SN2_MEAN) / MAP_LOG_SN2_SD) ** 2
                )
                g_ls += (log_ls - prior_log_ls) / (MAP_LOG_LS_SD ** 2)
                g_sf2 += (log_sf2 - MAP_LOG_SF2_MEAN) / (MAP_LOG_SF2_SD ** 2)
                g_sn2 += (log_sn2 - MAP_LOG_SN2_MEAN) / (MAP_LOG_SN2_SD ** 2)

            return nll, np.array([g_ls, g_sf2, g_sn2], dtype=np.float64)

        log_amb_lo, log_amb_hi = math.log(0.25), math.log(max(20.0, math.sqrt(d) * 4.0))
        log_sf_lo, log_sf_hi = math.log(0.02), math.log(10.0)
        log_sn_lo, log_sn_hi = math.log(self.noise_bounds[0]), math.log(self.noise_bounds[1])

        x0 = np.array([prior_log_ls, 0.0, MAP_LOG_SN2_MEAN], dtype=np.float64)
        bounds = [(log_amb_lo, log_amb_hi), (log_sf_lo, log_sf_hi), (log_sn_lo, log_sn_hi)]
        res = minimize(
            _obj_and_grad,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": self.max_iter, "ftol": 1e-6},
        )
        self.ls_amb = float(math.exp(res.x[0]))
        self.signal_var = float(math.exp(res.x[1]))
        self.noise_var = float(math.exp(res.x[2]))

        K = _matern52_iso_kernel(X_arr, X_arr, self.ls_amb, self.signal_var) + (
            self.noise_var + JITTER_DIAG
        ) * np.eye(n, dtype=np.float64)
        L_cho = _safe_cholesky(K, base_jitter=1e-9)
        self.L_cho = L_cho
        K_inv = cho_solve(L_cho, np.eye(n, dtype=np.float64), check_finite=False)
        K_used = L_cho[0] @ L_cho[0].T

        if can_use_h:
            assert h_norm is not None
            if self.nonneg_rho:
                beta_all, A_inv, act = _fit_gls_nonneg_rho(K_inv, h_norm, y_norm)
                self.active_rho = act
                if act:
                    self.H_train = np.column_stack([np.ones(n, dtype=np.float64), h_norm])
                    self.beta_norm = beta_all
                    self.A_inv = A_inv
                    self.rho_orig = float(beta_all[1] * self.y_std / self.h_std)
                    self.bias_orig = float(self.y_mean + beta_all[0] * self.y_std - self.rho_orig * self.h_mean)
                else:
                    self.H_train = np.ones((n, 1), dtype=np.float64)
                    self.beta_norm = np.array([beta_all[0]], dtype=np.float64)
                    self.A_inv = A_inv
                    self.rho_orig = 0.0
                    self.bias_orig = float(self.y_mean + beta_all[0] * self.y_std)
                loo_m_n, loo_v_n = _exact_per_fold_constrained_loo(K_used, K_inv, h_norm, y_norm, nonneg_rho=True)
            else:
                self.active_rho = True
                self.H_train = np.column_stack([np.ones(n, dtype=np.float64), h_norm])
                A = self.H_train.T @ K_inv @ self.H_train + 1e-10 * np.eye(2)
                self.A_inv = np.linalg.inv(A)
                self.beta_norm = self.A_inv @ (self.H_train.T @ (K_inv @ y_norm))
                self.rho_orig = float(self.beta_norm[1] * self.y_std / self.h_std)
                self.bias_orig = float(self.y_mean + self.beta_norm[0] * self.y_std - self.rho_orig * self.h_mean)
                loo_m_n, loo_v_n = _exact_per_fold_constrained_loo(K_used, K_inv, h_norm, y_norm, nonneg_rho=False)
        else:
            self.active_rho = False
            self.H_train = np.ones((n, 1), dtype=np.float64)
            a11 = float(np.sum(K_inv)) + 1e-10
            self.A_inv = np.array([[1.0 / a11]], dtype=np.float64)
            b0 = float(np.sum(K_inv @ y_norm) / a11)
            self.beta_norm = np.array([b0], dtype=np.float64)
            self.rho_orig = 0.0
            self.bias_orig = float(self.y_mean + b0 * self.y_std)
            loo_m_n, loo_v_n = _exact_per_fold_constrained_loo(K_used, K_inv, None, y_norm, nonneg_rho=False)

        resid = y_norm - self.H_train @ self.beta_norm
        self.alpha = cho_solve(L_cho, resid, check_finite=False)
        self.loo_mean_orig = self.y_mean + self.y_std * loo_m_n
        self.loo_var_orig = np.maximum((self.y_std ** 2) * loo_v_n, 1e-8)
        self.loo_lpd = float(np.mean(log_predictive_density(y_arr, self.loo_mean_orig, self.loo_var_orig)))
        return self

    def predict(
        self,
        X_test: np.ndarray,
        h_test: Optional[np.ndarray] = None,
        return_cov: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        assert (
            self.X_train is not None
            and self.L_cho is not None
            and self.alpha is not None
            and self.beta_norm is not None
            and self.H_train is not None
            and self.A_inv is not None
        )
        Xt = np.atleast_2d(np.asarray(X_test, dtype=np.float64))
        nt = len(Xt)
        if self.active_rho:
            if h_test is None:
                raise ValueError("h_test is required when active_rho=True")
            ht_n = (np.asarray(h_test, dtype=np.float64).ravel() - self.h_mean) / self.h_std
            H_t = np.column_stack([np.ones(nt, dtype=np.float64), ht_n])
        else:
            H_t = np.ones((nt, 1), dtype=np.float64)

        K_s = _matern52_iso_kernel(Xt, self.X_train, self.ls_amb, self.signal_var)
        mu_norm = H_t @ self.beta_norm + K_s @ self.alpha
        mu_orig = self.y_mean + self.y_std * mu_norm

        V = cho_solve(self.L_cho, K_s.T, check_finite=False)
        R = H_t.T - self.H_train.T @ V

        if return_cov:
            K_ss = _matern52_iso_kernel(Xt, Xt, self.ls_amb, self.signal_var)
            cov_n = K_ss - K_s @ V + R.T @ (self.A_inv @ R)
            cov_n = 0.5 * (cov_n + cov_n.T)
            return mu_orig, (self.y_std ** 2) * cov_n

        var_n = self.signal_var - np.sum(K_s.T * V, axis=0) + np.sum(R * (self.A_inv @ R), axis=0)
        sd_orig = self.y_std * np.sqrt(np.maximum(var_n, 1e-10))
        return mu_orig, sd_orig

    def sample_joint(
        self,
        X_test: np.ndarray,
        h_test: Optional[np.ndarray],
        rng: np.random.Generator,
        n_samples: int = 1,
    ) -> np.ndarray:
        mu, cov = self.predict(X_test, h_test=h_test, return_cov=True)
        return _sample_exact_psd(mu, cov, rng, n_samples=n_samples)


class HybridUniversalKrigingGP:
    """Universal Kriging with nonnegative slope + Hybrid Latent-ARD + Isotropic-Ambient Residual Kernel.

    Covariance:
      k(x, x') = sigma_z^2 * k_M52_ARD(z, z') + sigma_amb^2 * k_M52_iso(x, x')
    Total covariance hyperparameters = r_eff + 4 (r_eff latent lengthscales, 1 isotropic ambient
    lengthscale, 2 amplitudes, 1 observation noise variance), plus GLS mean (b, rho >= 0).
    Uses the exact matched weakly-informative MAP prior on (ls_amb, sf2_z+sf2_amb, sn2) as
    `CalibratedIsoUKGP` so small-n prequential steps never suffer noise_var -> 1e-5 collapses.
    """

    def __init__(
        self,
        nonneg_rho: bool = True,
        ls_bounds: Tuple[float, float] = (0.05, 20.0),
        noise_bounds: Tuple[float, float] = (1e-3, 1.5),
        max_iter: int = 70,
        map_prior: bool = True,
    ) -> None:
        self.nonneg_rho = bool(nonneg_rho)
        self.ls_bounds = ls_bounds
        self.noise_bounds = noise_bounds
        self.max_iter = int(max_iter)
        self.map_prior = bool(map_prior)

        self.Z_train: Optional[np.ndarray] = None
        self.X_train: Optional[np.ndarray] = None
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
        self.ls_z: Optional[np.ndarray] = None
        self.ls_amb: float = 1.0
        self.sf2_z: float = 0.5
        self.sf2_amb: float = 0.5
        self.noise_var: float = 0.03
        self.L_cho: Optional[Tuple[np.ndarray, bool]] = None
        self.alpha: Optional[np.ndarray] = None
        self.loo_mean_orig: Optional[np.ndarray] = None
        self.loo_var_orig: Optional[np.ndarray] = None
        self.loo_lpd: float = -1e9

    def fit(
        self, Z: np.ndarray, X: np.ndarray, y: np.ndarray, h_low: Optional[np.ndarray] = None
    ) -> "HybridUniversalKrigingGP":
        Z_arr = np.atleast_2d(np.asarray(Z, dtype=np.float64))
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        n, r = Z_arr.shape
        d = X_arr.shape[1]

        self.Z_train = Z_arr.copy()
        self.X_train = X_arr.copy()
        self.y_mean = float(np.mean(y_arr))
        self.y_std = float(np.std(y_arr))
        if self.y_std < 1e-8:
            self.y_std = 1.0
        y_norm = (y_arr - self.y_mean) / self.y_std
        self.y_norm = y_norm

        h_norm: Optional[np.ndarray] = None
        if h_low is not None:
            h_arr = np.asarray(h_low, dtype=np.float64).ravel()
            h_std = float(np.std(h_arr))
            if h_std > 1e-8:
                self.h_mean = float(np.mean(h_arr))
                self.h_std = h_std
                h_norm = (h_arr - self.h_mean) / self.h_std
            else:
                self.h_mean = float(np.mean(h_arr))
                self.h_std = 1.0

        diff_sq_z = (Z_arr[:, None, :] - Z_arr[None, :, :]) ** 2
        sq_x = cdist(X_arr, X_arr, metric="sqeuclidean")
        can_use_h = h_norm is not None and n > 4
        H_full = np.column_stack([np.ones(n, dtype=np.float64), h_norm]) if can_use_h else np.ones((n, 1), dtype=np.float64)
        prior_log_lsz = math.log(max(0.4, min(3.0, math.sqrt(r) * 0.45)))
        prior_log_lsa = math.log(max(0.8, math.sqrt(d) * 0.5))

        def _nll_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            log_ls_z = theta[:r]
            log_ls_amb = float(theta[r])
            log_sf2_z = float(theta[r + 1])
            log_sf2_amb = float(theta[r + 2])
            log_sn2 = float(theta[r + 3])

            ls_z = np.exp(log_ls_z)
            ls_amb = math.exp(log_ls_amb)
            sf2_z = math.exp(log_sf2_z)
            sf2_amb = math.exp(log_sf2_amb)
            sn2 = math.exp(log_sn2)

            inv_lsz2 = 1.0 / (ls_z ** 2)
            sc_z = np.maximum(np.einsum("ijk,k->ij", diff_sq_z, inv_lsz2), 0.0)
            dist_z = np.sqrt(sc_z)
            sr_z = SQRT5 * dist_z
            exp_z = np.exp(-sr_z)
            K_z = sf2_z * (1.0 + sr_z + (5.0 / 3.0) * sc_z) * exp_z

            sc_x = np.maximum(sq_x / (ls_amb * ls_amb), 0.0)
            dist_x = np.sqrt(sc_x)
            sr_x = SQRT5 * dist_x
            exp_x = np.exp(-sr_x)
            K_x = sf2_amb * (1.0 + sr_x + (5.0 / 3.0) * sc_x) * exp_x

            K = K_z + K_x + (sn2 + JITTER_DIAG) * np.eye(n, dtype=np.float64)
            try:
                L = cho_factor(K, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                return 1e8, np.zeros_like(theta)

            K_inv = cho_solve(L, np.eye(n, dtype=np.float64), check_finite=False)
            if self.nonneg_rho and can_use_h:
                assert h_norm is not None
                beta_all, _, act = _fit_gls_nonneg_rho(K_inv, h_norm, y_norm)
                resid = y_norm - (beta_all[0] + (beta_all[1] * h_norm if act else 0.0))
            else:
                A = H_full.T @ K_inv @ H_full + 1e-10 * np.eye(H_full.shape[1])
                beta_u = np.linalg.solve(A, H_full.T @ (K_inv @ y_norm))
                resid = y_norm - H_full @ beta_u

            alpha = cho_solve(L, resid, check_finite=False)
            log_det = 2.0 * float(np.sum(np.log(np.diag(L[0]))))
            nll = 0.5 * float(resid @ alpha) + 0.5 * log_det + 0.5 * n * LOG_2PI

            W = np.outer(alpha, alpha) - K_inv
            g_sf2_z = -0.5 * float(np.sum(W * K_z))
            g_sf2_amb = -0.5 * float(np.sum(W * K_x))
            g_sn2 = -0.5 * sn2 * float(np.trace(W))

            cz = sf2_z * (5.0 / 3.0) * (1.0 + sr_z) * exp_z
            g_ls_z = -0.5 * np.einsum("ij,ijk->k", W * cz, diff_sq_z) * inv_lsz2

            cx = sf2_amb * (5.0 / 3.0) * (1.0 + sr_x) * exp_x
            g_ls_amb = -0.5 * float(np.sum((W * cx) * sc_x))

            if self.map_prior:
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

            grad = np.concatenate([g_ls_z, [g_ls_amb, g_sf2_z, g_sf2_amb, g_sn2]])
            return nll, grad

        log_ls_lo, log_ls_hi = math.log(self.ls_bounds[0]), math.log(self.ls_bounds[1])
        log_amb_lo, log_amb_hi = math.log(0.25), math.log(max(20.0, math.sqrt(d) * 4.0))
        log_sf_lo, log_sf_hi = math.log(1e-3), math.log(10.0)
        log_sn_lo, log_sn_hi = math.log(self.noise_bounds[0]), math.log(self.noise_bounds[1])

        x0 = np.concatenate([
            np.full(r, prior_log_lsz),
            [prior_log_lsa, math.log(0.4), math.log(0.4), MAP_LOG_SN2_MEAN],
        ])
        bounds = (
            [(log_ls_lo, log_ls_hi)] * r
            + [(log_amb_lo, log_amb_hi), (log_sf_lo, log_sf_hi), (log_sf_lo, log_sf_hi), (log_sn_lo, log_sn_hi)]
        )

        res = minimize(
            _nll_and_grad,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": self.max_iter, "ftol": 1e-6},
        )
        t = res.x
        self.ls_z = np.exp(t[:r])
        self.ls_amb = float(math.exp(t[r]))
        self.sf2_z = float(math.exp(t[r + 1]))
        self.sf2_amb = float(math.exp(t[r + 2]))
        self.noise_var = float(math.exp(t[r + 3]))

        K = (
            _matern52_ard_kernel(Z_arr, Z_arr, self.ls_z, self.sf2_z)
            + _matern52_iso_kernel(X_arr, X_arr, self.ls_amb, self.sf2_amb)
            + (self.noise_var + JITTER_DIAG) * np.eye(n, dtype=np.float64)
        )
        L_cho = _safe_cholesky(K, base_jitter=1e-9)
        self.L_cho = L_cho
        K_inv = cho_solve(L_cho, np.eye(n, dtype=np.float64), check_finite=False)
        K_used = L_cho[0] @ L_cho[0].T

        if can_use_h:
            assert h_norm is not None
            if self.nonneg_rho:
                beta_all, A_inv, act = _fit_gls_nonneg_rho(K_inv, h_norm, y_norm)
                self.active_rho = act
                if act:
                    self.H_train = np.column_stack([np.ones(n, dtype=np.float64), h_norm])
                    self.beta_norm = beta_all
                    self.A_inv = A_inv
                    self.rho_orig = float(beta_all[1] * self.y_std / self.h_std)
                    self.bias_orig = float(self.y_mean + beta_all[0] * self.y_std - self.rho_orig * self.h_mean)
                else:
                    self.H_train = np.ones((n, 1), dtype=np.float64)
                    self.beta_norm = np.array([beta_all[0]], dtype=np.float64)
                    self.A_inv = A_inv
                    self.rho_orig = 0.0
                    self.bias_orig = float(self.y_mean + beta_all[0] * self.y_std)
                loo_m_n, loo_v_n = _exact_per_fold_constrained_loo(K_used, K_inv, h_norm, y_norm, nonneg_rho=True)
            else:
                self.active_rho = True
                self.H_train = np.column_stack([np.ones(n, dtype=np.float64), h_norm])
                A = self.H_train.T @ K_inv @ self.H_train + 1e-10 * np.eye(2)
                self.A_inv = np.linalg.inv(A)
                self.beta_norm = self.A_inv @ (self.H_train.T @ (K_inv @ y_norm))
                self.rho_orig = float(self.beta_norm[1] * self.y_std / self.h_std)
                self.bias_orig = float(self.y_mean + self.beta_norm[0] * self.y_std - self.rho_orig * self.h_mean)
                loo_m_n, loo_v_n = _exact_per_fold_constrained_loo(K_used, K_inv, h_norm, y_norm, nonneg_rho=False)
        else:
            self.active_rho = False
            self.H_train = np.ones((n, 1), dtype=np.float64)
            a11 = float(np.sum(K_inv)) + 1e-10
            self.A_inv = np.array([[1.0 / a11]], dtype=np.float64)
            b0 = float(np.sum(K_inv @ y_norm) / a11)
            self.beta_norm = np.array([b0], dtype=np.float64)
            self.rho_orig = 0.0
            self.bias_orig = float(self.y_mean + b0 * self.y_std)
            loo_m_n, loo_v_n = _exact_per_fold_constrained_loo(K_used, K_inv, None, y_norm, nonneg_rho=False)

        resid = y_norm - self.H_train @ self.beta_norm
        self.alpha = cho_solve(L_cho, resid, check_finite=False)
        self.loo_mean_orig = self.y_mean + self.y_std * loo_m_n
        self.loo_var_orig = np.maximum((self.y_std ** 2) * loo_v_n, 1e-8)
        self.loo_lpd = float(np.mean(log_predictive_density(y_arr, self.loo_mean_orig, self.loo_var_orig)))
        return self

    def predict(
        self,
        Z_test: np.ndarray,
        X_test: np.ndarray,
        h_test: Optional[np.ndarray] = None,
        return_cov: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return latent-function `(mean_orig, sd_latent_orig)` (or full covariance if `return_cov=True`)."""
        assert (
            self.Z_train is not None
            and self.X_train is not None
            and self.L_cho is not None
            and self.alpha is not None
            and self.beta_norm is not None
            and self.H_train is not None
            and self.A_inv is not None
            and self.ls_z is not None
        )
        Zt = np.atleast_2d(np.asarray(Z_test, dtype=np.float64))
        Xt = np.atleast_2d(np.asarray(X_test, dtype=np.float64))
        nt = len(Xt)
        if self.active_rho:
            if h_test is None:
                raise ValueError("h_test is required when active_rho=True")
            ht_n = (np.asarray(h_test, dtype=np.float64).ravel() - self.h_mean) / self.h_std
            H_t = np.column_stack([np.ones(nt, dtype=np.float64), ht_n])
        else:
            H_t = np.ones((nt, 1), dtype=np.float64)

        K_s = (
            _matern52_ard_kernel(Zt, self.Z_train, self.ls_z, self.sf2_z)
            + _matern52_iso_kernel(Xt, self.X_train, self.ls_amb, self.sf2_amb)
        )
        mu_norm = H_t @ self.beta_norm + K_s @ self.alpha
        mu_orig = self.y_mean + self.y_std * mu_norm

        V = cho_solve(self.L_cho, K_s.T, check_finite=False)
        R = H_t.T - self.H_train.T @ V

        if return_cov:
            K_ss = (
                _matern52_ard_kernel(Zt, Zt, self.ls_z, self.sf2_z)
                + _matern52_iso_kernel(Xt, Xt, self.ls_amb, self.sf2_amb)
            )
            cov_n = K_ss - K_s @ V + R.T @ (self.A_inv @ R)
            cov_n = 0.5 * (cov_n + cov_n.T)
            return mu_orig, (self.y_std ** 2) * cov_n

        var_n = (self.sf2_z + self.sf2_amb) - np.sum(K_s.T * V, axis=0) + np.sum(R * (self.A_inv @ R), axis=0)
        sd_orig = self.y_std * np.sqrt(np.maximum(var_n, 1e-10))
        return mu_orig, sd_orig

    def sample_joint(
        self,
        Z_test: np.ndarray,
        X_test: np.ndarray,
        h_test: Optional[np.ndarray],
        rng: np.random.Generator,
        n_samples: int = 1,
    ) -> np.ndarray:
        mu, cov = self.predict(Z_test, X_test, h_test=h_test, return_cov=True)
        return _sample_exact_psd(mu, cov, rng, n_samples=n_samples)


class PrequentialExpertWeights:
    """Exact unit-rate online Bayesian prediction weighting (Theorem B).

    Maintains log-weights `log_w_k = log(pi_{k,0}) + sum_{s} log p_{k,s}(y_s | D_s)`
    with NO arbitrary tempering, forgetting, or zero-snapping so the cumulative
    mixture log-loss satisfies:
      - Against every individual expert k:
          sum_s -log q_s(y_s) <= sum_s -log p_{k,s}(y_s) + log(1 / pi_{k,0})
      - Against the entire null family M_0 (prior mass Pi_0 = sum_{k in M_0} pi_{k,0}):
          sum_s -log q_s(y_s) <= sum_s -log q_{0,s}(y_s) + log(1 / Pi_0).
    """

    def __init__(
        self,
        expert_names: Sequence[str],
        null_prior: float = 0.80,
        *,
        prior_weights: Optional[Sequence[float]] = None,
        null_indices: Sequence[int] = (0,),
    ) -> None:
        self.expert_names = list(expert_names)
        k = len(self.expert_names)
        if k < 1:
            raise ValueError("Need at least one expert")
        self.null_indices = tuple(sorted(set(int(i) for i in null_indices)))
        if not self.null_indices or any(i < 0 or i >= k for i in self.null_indices):
            raise ValueError("Invalid null_indices")
        if prior_weights is not None:
            priors_raw = np.asarray(prior_weights, dtype=np.float64).ravel()
            if len(priors_raw) != k or not np.all(np.isfinite(priors_raw)) or np.any(priors_raw <= 0.0):
                raise ValueError("prior_weights must be finite and strictly positive with length == len(expert_names)")
            # Overflow-safe log-space normalization (handles finite extremes like [1e308, 1e308] cleanly!)
            log_p = np.log(priors_raw)
            log_p = log_p - _fast_logsumexp(log_p)
            priors = np.exp(log_p)
        elif k == len(self.null_indices):
            priors = np.full(k, 1.0 / float(k), dtype=np.float64)
        else:
            if not math.isfinite(float(null_prior)) or not (0.0 < float(null_prior) < 1.0):
                raise ValueError(f"null_prior must be strictly in (0, 1), got {null_prior!r}")
            n_null = len(self.null_indices)
            n_src = k - n_null
            priors = np.empty(k, dtype=np.float64)
            null_set = set(self.null_indices)
            for idx in range(k):
                priors[idx] = (float(null_prior) / float(n_null)) if idx in null_set else ((1.0 - float(null_prior)) / float(n_src))
        if not np.all(np.isfinite(priors)) or np.any(priors <= 0.0):
            raise ValueError("Normalized expert priors underflowed or became invalid")
        self.priors = priors
        self.null_prior_mass = float(np.sum(priors[list(self.null_indices)]))
        self.src_indices = tuple(i for i in range(k) if i not in set(self.null_indices))
        self.log_weights = np.log(priors)
        self.log_weights = self.log_weights - _fast_logsumexp(self.log_weights)
        # Exact null-only mixture tracker for family-level Theorem B verification (log-space normalized!)
        log_null_p = np.log(priors[list(self.null_indices)])
        self.null_log_weights = log_null_p - _fast_logsumexp(log_null_p)
        if not (
            np.all(np.isfinite(self.log_weights))
            and np.all(np.isfinite(self.null_log_weights))
            and math.isfinite(self.null_prior_mass)
            and self.null_prior_mass > 0.0
        ):
            raise ValueError("Invalid normalized log weights or null prior mass")
        self.cum_expert_loglik = np.zeros(k, dtype=np.float64)
        self.cum_mixture_loglik: float = 0.0
        self.cum_null_mixture_loglik: float = 0.0
        self.n_updates: int = 0

    @property
    def weights(self) -> np.ndarray:
        lw = self.log_weights - _fast_logsumexp(self.log_weights)
        return np.exp(lw)

    @property
    def null_mass(self) -> float:
        lw = self.log_weights - _fast_logsumexp(self.log_weights)
        return float(math.exp(_fast_logsumexp(lw[list(self.null_indices)])))

    @property
    def non_null_mass(self) -> float:
        if not self.src_indices:
            return 0.0
        lw = self.log_weights - _fast_logsumexp(self.log_weights)
        return float(math.exp(_fast_logsumexp(lw[list(self.src_indices)])))

    def update(self, step_log_densities: np.ndarray) -> Tuple[np.ndarray, float]:
        """Update with vector `log p_{k,s}(y_s)` produced BEFORE observing `y_s` (exact shift-invariant log-space)."""
        lp = np.asarray(step_log_densities, dtype=np.float64).ravel()
        if len(lp) != len(self.expert_names):
            raise ValueError("step_log_densities length mismatch")
        if not np.all(np.isfinite(lp)):
            raise ValueError(f"Non-finite log-predictive density passed to PrequentialExpertWeights.update: {lp}")
        # Shift by max(lp) when updating normalized log-weights so equal huge shifts (e.g. -1e16)
        # NEVER erase prior odds via float64 precision absorption!
        lp_max = float(np.max(lp))
        lp_rel = lp - lp_max
        log_w_before = self.log_weights - _fast_logsumexp(self.log_weights)
        mix_lp = lp_max + _fast_logsumexp(log_w_before + lp_rel)

        lp_null = lp[list(self.null_indices)]
        lp_null_max = float(np.max(lp_null))
        lp_null_rel = lp_null - lp_null_max
        log_wn_before = self.null_log_weights - _fast_logsumexp(self.null_log_weights)
        null_mix_lp = lp_null_max + _fast_logsumexp(log_wn_before + lp_null_rel)

        self.cum_mixture_loglik += mix_lp
        self.cum_null_mixture_loglik += null_mix_lp
        self.cum_expert_loglik += lp
        new_lw = log_w_before + lp_rel
        self.log_weights = new_lw - _fast_logsumexp(new_lw)
        new_lwn = log_wn_before + lp_null_rel
        self.null_log_weights = new_lwn - _fast_logsumexp(new_lwn)
        self.n_updates += 1
        return self.weights, mix_lp
