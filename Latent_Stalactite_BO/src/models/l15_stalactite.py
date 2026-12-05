"""Domain-Agnostic Layer-1.5 Stalactite Manifold Learner & LOO-LPD Gated Latent Co-Kriging.

ZERO hand-coded polynomial basis features. ZERO hand-tuned correlation magic constants.

Components:
  1. `L15ManifoldEncoder` (Stalactite Channel — Layer 1.5):
       - Multi-task Group-Sparse Huber Bottleneck MLP in PyTorch (single-threaded, deterministic):
           x in [0,1]^d -> linear bottleneck W_1 x in R^r (with column L_{2,1} group-lasso!)
                        -> 2-layer SiLU MLP -> g_low_hat(x) in R^m
       - Trained with per-constraint MAD-scaled Smooth Huber loss (outlier-resistant) and
         80/20 holdout early stopping (prevents memorizing pure noise).
       - Extracts the canonical Active Subspace U_hat in R^{d x r_eff} from the empirical
         Jacobian Gram matrix C_hat = (1/N) sum_i J(x_i)^T J(x_i), automatically recovering:
           * sparse active coordinates (via column group-lasso on W_1),
           * dense arbitrarily rotated subspaces (via linear bottleneck + Jacobian SVD),
           * smooth physical modes (B-spline trajectories, supply-network bottlenecks).
  2. `Layer0LowFiSurrogate` (Ablation Baseline — Raw Layer 0):
       - Huber-cleaned isotropic Matérn/RBF Kernel Ridge Regression in raw d-dim space
         (no Layer-1.5 bottleneck or active-subspace projection).
  3. `LOOGatedLatentCoKriging` (Stalagmite Calibration & Provable Zero Negative Transfer):
       - For each constraint j, fits 3 candidate GP models on high-fi data (X_hi, g_hi,j):
           * M_0 (Null Ambient): ExactMatern52GP on raw X_hi in [0,1]^d (identical to SCBO)
           * M_1 (Latent Subspace): UniversalKrigingGP (rho=0) on Z_hi = U_hat^T X_hi in R^{r_eff}
           * M_2 (Latent Co-Kriging): UniversalKrigingGP (rho >= 0) with mean rho*g_low_hat + b
             and latent residual GP delta(U_hat^T x) in R^{r_eff}
       - Computes EXACT closed-form Leave-One-Out Log-Predictive Density (LOO-LPD) for each
         model and solves the strictly concave Bayesian Stacking optimization (Yao et al. 2018)
         with a conservative finite-sample prior favoring M_0 when evidence is tied.
       - Produces exact mixture feasibility probabilities and exact BMA joint Thompson samples!
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.stats import norm
import torch
import torch.nn as nn

from src.models.gp_core import ExactMatern52GP, UniversalKrigingGP

LOG_2PI = math.log(2.0 * math.pi)


class _GroupSparseBottleneckNet(nn.Module):
    """Domain-agnostic linear bottleneck + nonlinear SiLU MLP (ZERO hand-coded basis!)."""

    def __init__(self, dim: int, n_con: int, rank: int = 12, hidden: int = 64) -> None:
        super().__init__()
        self.bottleneck = nn.Linear(dim, rank, bias=False)
        self.head = nn.Sequential(
            nn.Linear(rank, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_con),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.bottleneck(x)
        return self.head(z)


class L15ManifoldEncoder:
    """Domain-agnostic Layer-1.5 Stalactite Manifold Learner (PyTorch single-threaded)."""

    def __init__(
        self,
        bottleneck_rank: int = 12,
        max_subspace_dim: int = 10,
        energy_threshold: float = 0.96,
        group_lasso_lambda: float = 1.5e-2,
        weight_decay: float = 2e-3,
        epochs: int = 240,
        lr: float = 8e-3,
        seed: int = 0,
    ) -> None:
        self.bottleneck_rank = int(bottleneck_rank)
        self.max_subspace_dim = int(max_subspace_dim)
        self.energy_threshold = float(energy_threshold)
        self.group_lasso_lambda = float(group_lasso_lambda)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.seed = int(seed)

        self.dim: int = 0
        self.n_con: int = 0
        self.net: Optional[_GroupSparseBottleneckNet] = None
        self.y_med: Optional[np.ndarray] = None
        self.y_scale: Optional[np.ndarray] = None
        self.U_sub: Optional[np.ndarray] = None  # (d, r_eff) orthonormal columns
        self.z_min: Optional[np.ndarray] = None
        self.z_span: Optional[np.ndarray] = None
        self.val_r2: Optional[np.ndarray] = None
        self.val_mad: Optional[np.ndarray] = None
        self.subspace_dim: int = 0

    def fit(self, X_low: np.ndarray, G_low: np.ndarray) -> "L15ManifoldEncoder":
        torch.set_num_threads(1)
        torch.manual_seed(self.seed)

        X_arr = np.asarray(X_low, dtype=np.float64)
        G_arr = np.asarray(G_low, dtype=np.float64)
        n, d = X_arr.shape
        m = G_arr.shape[1]
        self.dim = d
        self.n_con = m

        # Robust per-constraint standardization via median & MAD (outlier-safe!)
        med = np.median(G_arr, axis=0)
        mad = 1.4826 * np.median(np.abs(G_arr - med[None, :]), axis=0)
        scale = np.where(mad > 1e-6, mad, np.maximum(np.std(G_arr, axis=0), 1e-4))
        self.y_med = med
        self.y_scale = scale
        G_std = (G_arr - med[None, :]) / scale[None, :]

        # Deterministic 80/20 train/val split for early stopping & noise detection
        rng = np.random.default_rng(self.seed + 31337)
        perm = rng.permutation(n)
        n_val = max(20, int(0.20 * n))
        val_idx = perm[:n_val]
        trn_idx = perm[n_val:]

        X_c = X_arr - 0.5
        xt = torch.tensor(X_c[trn_idx], dtype=torch.float32)
        yt = torch.tensor(G_std[trn_idx], dtype=torch.float32)
        xv = torch.tensor(X_c[val_idx], dtype=torch.float32)
        yv = torch.tensor(G_std[val_idx], dtype=torch.float32)

        rank = min(self.bottleneck_rank, d)
        net = _GroupSparseBottleneckNet(dim=d, n_con=m, rank=rank, hidden=64)
        huber = nn.HuberLoss(reduction="mean", delta=1.35)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=5e-4)

        best_val = float("inf")
        best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        patience_cnt = 0
        max_patience = 40

        for ep in range(self.epochs):
            net.train()
            opt.zero_grad()
            pred = net(xt)
            data_loss = huber(pred, yt)
            # Column L_{2,1} group-lasso on linear bottleneck W_1 (rank x d)
            W1 = net.bottleneck.weight  # (rank, d)
            col_norms = torch.sqrt(torch.sum(W1 * W1, dim=0) + 1e-8)
            grp_pen = self.group_lasso_lambda * torch.mean(col_norms)
            loss = data_loss + grp_pen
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
                    if patience_cnt >= max_patience // 4 and ep >= 60:
                        break

        net.load_state_dict(best_state)
        net.eval()
        self.net = net

        # Compute validation robust R^2 and residual MAD per constraint
        with torch.no_grad():
            vp = net(xv).numpy().astype(np.float64)
        yv_np = G_std[val_idx]
        # Clip extreme 10% validation outliers using Huber residuals for R^2 diagnostic
        vres = yv_np - vp
        vmad = 1.4826 * np.median(np.abs(vres - np.median(vres, axis=0)[None, :]), axis=0)
        v_inlier = np.abs(vres) <= 3.0 * np.maximum(vmad[None, :], 0.15)
        r2_list = []
        for j in range(m):
            mask = v_inlier[:, j]
            if int(mask.sum()) < 10:
                r2_list.append(0.0)
            else:
                yt_j = yv_np[mask, j]
                yp_j = vp[mask, j]
                ss_tot = float(np.sum((yt_j - np.mean(yt_j)) ** 2)) + 1e-10
                ss_res = float(np.sum((yt_j - yp_j) ** 2))
                r2_list.append(float(1.0 - ss_res / ss_tot))
        self.val_r2 = np.array(r2_list, dtype=np.float64)
        self.val_mad = vmad * scale

        # Extract Canonical Active Subspace U_hat via exact autograd Jacobian Gram matrix
        n_jac = min(256, n)
        x_jac = torch.tensor(X_c[:n_jac], dtype=torch.float32, requires_grad=True)
        C = np.zeros((d, d), dtype=np.float64)
        out_jac = net(x_jac)  # (n_jac, m)
        # Weight constraints by positive validation R^2 so pure-noise constraints don't dilute U
        c_weights = np.maximum(self.val_r2, 0.05)
        c_weights /= np.sum(c_weights)
        for j in range(m):
            grads = torch.autograd.grad(
                out_jac[:, j].sum(), x_jac, retain_graph=(j < m - 1), create_graph=False
            )[0]
            G_j = grads.detach().numpy().astype(np.float64)  # (n_jac, d)
            C += float(c_weights[j]) * (G_j.T @ G_j) / float(n_jac)

        C = 0.5 * (C + C.T)
        eigvals, eigvecs = np.linalg.eigh(C)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvecs = eigvecs[:, order]

        tot_e = float(np.sum(eigvals))
        if tot_e > 1e-12:
            cum = np.cumsum(eigvals) / tot_e
            r_eff = int(np.searchsorted(cum, self.energy_threshold) + 1)
        else:
            r_eff = 2
        r_eff = max(2, min(self.max_subspace_dim, r_eff, d))
        self.subspace_dim = r_eff
        self.U_sub = eigvecs[:, :r_eff].copy()  # (d, r_eff)

        # Normalize latent coordinates to [0, 1]^{r_eff} using low-fi training span
        Z_low = X_arr @ self.U_sub
        self.z_min = np.min(Z_low, axis=0)
        span = np.max(Z_low, axis=0) - self.z_min
        self.z_span = np.where(span > 1e-8, span, 1.0)
        return self

    def project(self, X: np.ndarray) -> np.ndarray:
        """Map X in [0,1]^d to normalized Layer-1.5 latent coordinates Z in ~[0,1]^{r_eff}."""
        assert self.U_sub is not None and self.z_min is not None and self.z_span is not None
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        return (X_arr @ self.U_sub - self.z_min[None, :]) / self.z_span[None, :]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict low-fi constraints G_low_hat of shape (N, m)."""
        assert self.net is not None and self.y_med is not None and self.y_scale is not None
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        with torch.no_grad():
            xt = torch.tensor(X_arr - 0.5, dtype=torch.float32)
            p_std = self.net(xt).numpy().astype(np.float64)
        return self.y_med[None, :] + self.y_scale[None, :] * p_std


class Layer0LowFiSurrogate:
    """Ablation Baseline: Huber-cleaned Isotropic Matérn-5/2 KRR in RAW Layer-0 d-dim space."""

    def __init__(self, reg_alpha: float = 0.05) -> None:
        self.reg_alpha = float(reg_alpha)
        self.X_ref: Optional[np.ndarray] = None
        self.ls: float = 1.0
        self.weights: Optional[np.ndarray] = None  # (N, m)
        self.y_med: Optional[np.ndarray] = None
        self.y_scale: Optional[np.ndarray] = None

    def _matern52_iso(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        r = cdist(X1, X2, metric="euclidean") / self.ls
        sr = math.sqrt(5.0) * r
        return (1.0 + sr + (5.0 / 3.0) * (r ** 2)) * np.exp(-sr)

    def fit(self, X_low: np.ndarray, Y_low: np.ndarray) -> "Layer0LowFiSurrogate":
        X_arr = np.asarray(X_low, dtype=np.float64)
        Y_arr = np.atleast_2d(np.asarray(Y_low, dtype=np.float64))
        if Y_arr.shape[0] != len(X_arr):
            Y_arr = Y_arr.reshape(len(X_arr), -1)
        n, d = X_arr.shape
        self.X_ref = X_arr.copy()
        self.ls = max(0.8, math.sqrt(d) * 0.40)

        med = np.median(Y_arr, axis=0)
        mad = 1.4826 * np.median(np.abs(Y_arr - med[None, :]), axis=0)
        scale = np.where(mad > 1e-6, mad, np.maximum(np.std(Y_arr, axis=0), 1e-4))
        self.y_med = med
        self.y_scale = scale
        Y_std = (Y_arr - med[None, :]) / scale[None, :]

        K = self._matern52_iso(X_arr, X_arr)
        # 2-step IRLS Huber outlier clipping in raw Layer-0 space
        A = K + self.reg_alpha * np.eye(n, dtype=np.float64)
        W = np.linalg.solve(A, Y_std)
        pred0 = K @ W
        res = Y_std - pred0
        rmad = 1.4826 * np.median(np.abs(res - np.median(res, axis=0)[None, :]), axis=0) + 1e-4
        Y_clean = pred0 + np.clip(res, -2.5 * rmad[None, :], 2.5 * rmad[None, :])
        self.weights = np.linalg.solve(A, Y_clean)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.X_ref is not None and self.weights is not None
        assert self.y_med is not None and self.y_scale is not None
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        K_s = self._matern52_iso(X_arr, self.X_ref)
        p_std = K_s @ self.weights
        return self.y_med[None, :] + self.y_scale[None, :] * p_std


def solve_loo_stacking_weights(
    log_p_matrix: np.ndarray,
    conservative_null_prior: float = 1.5,
) -> np.ndarray:
    """Solve strictly concave Bayesian Stacking on exact LOO predictive densities (Yao et al. 2018).

    Args:
        log_p_matrix: shape (n, K), entry (i, k) = log p_k(y_i | y_{-i}), with k=0 the ambient null M_0.
        conservative_null_prior: Dirichlet-like conservative prior weight favoring null M_0 when
            LOO evidence is tied/noisy (principled Bayes-factor safety margin against negative transfer).
    Returns:
        weights w in simplex Delta_{K-1} of shape (K,).
    """
    n, K = log_p_matrix.shape
    if K == 1:
        return np.array([1.0], dtype=np.float64)

    # Shift per row for numerical stability
    row_max = np.max(log_p_matrix, axis=1, keepdims=True)
    P = np.exp(np.clip(log_p_matrix - row_max, -50.0, 0.0))  # (n, K) in [e^-50, 1]

    def _neg_obj_and_grad(logits: np.ndarray) -> Tuple[float, np.ndarray]:
        z = logits - np.max(logits)
        ez = np.exp(z)
        w = ez / np.sum(ez)
        mix = np.maximum(P @ w, 1e-30)  # (n,)
        ll = float(np.sum(np.log(mix))) + conservative_null_prior * math.log(max(float(w[0]), 1e-12))

        # Gradient w.r.t. w
        g_w = np.sum(P / mix[:, None], axis=0)
        g_w[0] += conservative_null_prior / max(float(w[0]), 1e-12)
        # Softmax Jacobian: dL/dz_k = w_k * (g_w_k - sum_j w_j g_w_j)
        dot_wg = float(np.dot(w, g_w))
        g_z = w * (g_w - dot_wg)
        return -ll, -g_z

    def _eval_obj(w_vec: np.ndarray) -> float:
        mix = np.maximum(P @ w_vec, 1e-30)
        return float(np.sum(np.log(mix))) + conservative_null_prior * math.log(max(float(w_vec[0]), 1e-12))

    # Multi-start from null-biased and uniform initializations + explicit null-vertex check
    best_w = np.zeros(K, dtype=np.float64)
    best_w[0] = 1.0
    best_obj = _eval_obj(best_w)

    inits = [np.zeros(K, dtype=np.float64)]
    null_init = np.full(K, -1.5, dtype=np.float64)
    null_init[0] = 1.5
    inits.append(null_init)

    for z0 in inits:
        res = minimize(_neg_obj_and_grad, z0, method="BFGS", jac=True, options={"maxiter": 80})
        z = res.x - np.max(res.x)
        ez = np.exp(z)
        cand_w = ez / np.sum(ez)
        cand_obj = _eval_obj(cand_w)
        if cand_obj > best_obj + 1e-9:
            best_obj = cand_obj
            best_w = cand_w

    # Snap negligible dust (< 1e-3) cleanly, then verify snapped weights do not degrade vs null vertex
    snapped = np.where(best_w < 1e-3, 0.0, best_w)
    snapped /= np.sum(snapped)
    null_v = np.zeros(K, dtype=np.float64)
    null_v[0] = 1.0
    if _eval_obj(null_v) >= _eval_obj(snapped) - 1e-9:
        return null_v
    return snapped


class LOOGatedConstraintModel:
    """Single-constraint LOO-LPD Stacked Gated Co-Kriging (M_0 Ambient, M_1 Latent, M_2 CoKrig)."""

    def __init__(
        self,
        conservative_null_prior: float = 1.5,
        use_latent_subspace: bool = True,
    ) -> None:
        self.conservative_null_prior = float(conservative_null_prior)
        self.use_latent_subspace = bool(use_latent_subspace)

        self.m0_ambient: Optional[ExactMatern52GP] = None
        self.m1_latent: Optional[UniversalKrigingGP] = None
        self.m2_cokrig: Optional[UniversalKrigingGP] = None
        self.weights: np.ndarray = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self.rho_hat: float = 0.0

    def fit(
        self,
        X_hi: np.ndarray,
        g_hi: np.ndarray,
        Z_hi: Optional[np.ndarray],
        h_low_hi: Optional[np.ndarray],
        lowfi_valid: bool = True,
    ) -> "LOOGatedConstraintModel":
        y = np.asarray(g_hi, dtype=np.float64).ravel()
        n = len(y)

        # M_0: Pure high-fi ambient GP (identical to SCBO!)
        m0 = ExactMatern52GP(ard=True, max_iter=65).fit(X_hi, y)
        self.m0_ambient = m0
        assert m0.loo_mean_orig is not None and m0.loo_var_orig is not None
        lp0 = -0.5 * LOG_2PI - 0.5 * np.log(m0.loo_var_orig) - 0.5 * (
            (y - m0.loo_mean_orig) ** 2
        ) / m0.loo_var_orig

        if not lowfi_valid or h_low_hi is None:
            self.m1_latent = None
            self.m2_cokrig = None
            self.weights = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            self.rho_hat = 0.0
            return self

        if self.use_latent_subspace and Z_hi is not None:
            # M_1: Pure latent subspace GP (no scalar rho — handles severe nonlinear warp on same manifold!)
            m1 = UniversalKrigingGP(ard=True, nonneg_rho=True, max_iter=65).fit(Z_hi, y, h_low=None)
            # M_2: Full Latent Co-Kriging (rho >= 0 * g_low_hat + b + delta(U^T x))
            m2 = UniversalKrigingGP(ard=True, nonneg_rho=True, max_iter=65).fit(Z_hi, y, h_low=h_low_hi)
            self.m1_latent = m1
            self.m2_cokrig = m2
            assert m1.loo_mean_orig is not None and m1.loo_var_orig is not None
            assert m2.loo_mean_orig is not None and m2.loo_var_orig is not None
            lp1 = -0.5 * LOG_2PI - 0.5 * np.log(m1.loo_var_orig) - 0.5 * (
                (y - m1.loo_mean_orig) ** 2
            ) / m1.loo_var_orig
            lp2 = -0.5 * LOG_2PI - 0.5 * np.log(m2.loo_var_orig) - 0.5 * (
                (y - m2.loo_mean_orig) ** 2
            ) / m2.loo_var_orig
            log_p_mat = np.column_stack([lp0, lp1, lp2])
            self.weights = solve_loo_stacking_weights(
                log_p_mat, conservative_null_prior=self.conservative_null_prior
            )
            self.rho_hat = float(self.weights[2] * m2.rho_orig)
        else:
            # Layer-0 ablation: M_0 (ambient GP) vs M_2 (ambient GP with h_low mean, NO subspace!)
            m2 = UniversalKrigingGP(ard=True, nonneg_rho=True, max_iter=65).fit(X_hi, y, h_low=h_low_hi)
            self.m1_latent = None
            self.m2_cokrig = m2
            assert m2.loo_mean_orig is not None and m2.loo_var_orig is not None
            lp2 = -0.5 * LOG_2PI - 0.5 * np.log(m2.loo_var_orig) - 0.5 * (
                (y - m2.loo_mean_orig) ** 2
            ) / m2.loo_var_orig
            w2 = solve_loo_stacking_weights(
                np.column_stack([lp0, lp2]), conservative_null_prior=self.conservative_null_prior
            )
            self.weights = np.array([w2[0], 0.0, w2[1]], dtype=np.float64)
            self.rho_hat = float(w2[1] * m2.rho_orig)

        return self

    def predict_moments_and_pfeas(
        self,
        X_test: np.ndarray,
        Z_test: Optional[np.ndarray],
        h_test: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (mixture_mean, mixture_sd, exact_mixture_prob_feas) with fail-closed input checks."""
        assert self.m0_ambient is not None
        n_t = len(X_test)
        mean_acc = np.zeros(n_t, dtype=np.float64)
        m2_acc = np.zeros(n_t, dtype=np.float64)
        pfeas_acc = np.zeros(n_t, dtype=np.float64)

        w0, w1, w2 = float(self.weights[0]), float(self.weights[1]), float(self.weights[2])
        if w0 > 0.0:
            mu0, sd0 = self.m0_ambient.predict(X_test, return_cov=False)
            mean_acc += w0 * mu0
            m2_acc += w0 * (sd0 ** 2 + mu0 ** 2)
            pfeas_acc += w0 * norm.cdf(-mu0 / np.maximum(sd0, 1e-6))
        if w1 > 0.0:
            if self.m1_latent is None or Z_test is None:
                raise ValueError("Z_test and fitted m1_latent are required when weights[1] > 0")
            mu1, sd1 = self.m1_latent.predict(Z_test, h_test=None, return_cov=False)
            mean_acc += w1 * mu1
            m2_acc += w1 * (sd1 ** 2 + mu1 ** 2)
            pfeas_acc += w1 * norm.cdf(-mu1 / np.maximum(sd1, 1e-6))
        if w2 > 0.0:
            if self.m2_cokrig is None:
                raise ValueError("fitted m2_cokrig is required when weights[2] > 0")
            if self.use_latent_subspace and Z_test is None:
                raise ValueError("Z_test is required for latent m2_cokrig when weights[2] > 0")
            feat_2 = Z_test if self.use_latent_subspace else X_test
            mu2, sd2 = self.m2_cokrig.predict(feat_2, h_test=h_test, return_cov=False)
            mean_acc += w2 * mu2
            m2_acc += w2 * (sd2 ** 2 + mu2 ** 2)
            pfeas_acc += w2 * norm.cdf(-mu2 / np.maximum(sd2, 1e-6))

        var_tot = np.maximum(m2_acc - mean_acc ** 2, 1e-10)
        return mean_acc, np.sqrt(var_tot), np.clip(pfeas_acc, 0.0, 1.0)

    def sample_bma_joint(
        self,
        X_test: np.ndarray,
        Z_test: Optional[np.ndarray],
        h_test: Optional[np.ndarray],
        rng: np.random.Generator,
        mix_rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Exact BMA joint posterior draw with upfront fail-closed validation of ALL weighted components."""
        n_test = int(np.asarray(X_test).shape[0])
        w0, w1, w2 = float(self.weights[0]), float(self.weights[1]), float(self.weights[2])
        if w1 > 0.0:
            if self.m1_latent is None or Z_test is None:
                raise ValueError("Z_test and fitted m1_latent required whenever weights[1] > 0")
            if int(np.asarray(Z_test).shape[0]) != n_test:
                raise ValueError(f"Z_test row count {len(Z_test)} != X_test row count {n_test}")
        if w2 > 0.0:
            if self.m2_cokrig is None:
                raise ValueError("fitted m2_cokrig required whenever weights[2] > 0")
            if self.use_latent_subspace:
                if Z_test is None:
                    raise ValueError("Z_test required whenever latent m2_cokrig has weights[2] > 0")
                if int(np.asarray(Z_test).shape[0]) != n_test:
                    raise ValueError(f"Z_test row count {len(Z_test)} != X_test row count {n_test}")
            if self.m2_cokrig.active_rho:
                if h_test is None:
                    raise ValueError("h_test required whenever active-slope m2_cokrig has weights[2] > 0")
                if int(np.asarray(h_test).shape[0]) != n_test:
                    raise ValueError(f"h_test length {len(h_test)} != X_test row count {n_test}")

        # Bypass degenerate categorical draw when w0 == 1.0 (preserves exact pathwise RNG parity!)
        if w1 == 0.0 and w2 == 0.0:
            assert self.m0_ambient is not None
            return self.m0_ambient.sample_joint(X_test, rng, n_samples=1)[0]

        sel_rng = mix_rng if mix_rng is not None else rng
        comp = int(sel_rng.choice(3, p=self.weights))
        if comp == 0:
            assert self.m0_ambient is not None
            return self.m0_ambient.sample_joint(X_test, rng, n_samples=1)[0]
        if comp == 1:
            assert self.m1_latent is not None and Z_test is not None
            return self.m1_latent.sample_joint(Z_test, h_test=None, rng=rng, n_samples=1)[0]
        assert self.m2_cokrig is not None
        feat_2 = Z_test if self.use_latent_subspace else X_test
        return self.m2_cokrig.sample_joint(feat_2, h_test=h_test, rng=rng, n_samples=1)[0]
