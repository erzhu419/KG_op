"""Domain 1: Non-Polynomial & Arbitrarily Rotated 50D Synthetic Stress Benchmarks.

Two structurally distinct 50D benchmarks (both MINIMIZE f_hi s.t. G_hi <= 0):
  1. `CoupledTrig50D` (s=12 sparse active coordinates, non-polynomial sin + pairwise
     cross-products + radial coupling — NOT representable by diagonal quadratics).
  2. `RotatedRing50D` (dense Haar-orthogonal 10D subspace U in R^{50x10} with ZERO
     coordinate sparsity — tests whether Layer-1.5 Active Subspace recovers arbitrary
     non-axis-aligned constraint manifolds where coordinate-sparse SAASBO/Lasso stall).

Three low-fi regimes (ALL with decoy low-fi objective f_low whose optimum is far from x*):
  - `R1_Aligned`: noisy + 10%-outlier-corrupted low-fi constraints.
  - `R2_NonlinearShift`: spatial + nonlinear optimistic distortion shifting low-fi feasible
    pocket away from x* (trapping HardFilter).
  - `R3_Garbage`: 100% pure unrelated random noise constraints (zero-negative-transfer test).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from src.benchmarks.base import DualChannelBenchmark, make_rng


class NonPoly50DBenchmark(DualChannelBenchmark):
    """50D non-polynomial sparse (`CoupledTrig50D`) or dense rotated (`RotatedRing50D`) benchmark."""

    VALID_VARIANTS = ("CoupledTrig50D", "RotatedRing50D")
    VALID_REGIMES = ("R1_Aligned", "R2_NonlinearShift", "R3_Garbage")

    def __init__(self, variant: str, regime: str, seed: int) -> None:
        if variant not in self.VALID_VARIANTS:
            raise ValueError(f"Unknown variant={variant!r}")
        if regime not in self.VALID_REGIMES:
            raise ValueError(f"Unknown regime={regime!r}")

        self.name = variant
        self.variant = variant
        self.regime = regime
        self.dim = 50
        self.n_con = 4
        self.seed = int(seed)
        self.f_infeas_ceiling = 6.0
        self.natural_cost_ratio = 100.0

        salt = 73 if variant == "CoupledTrig50D" else 139
        rng = make_rng(self.seed * 6131 + salt)

        self.center = rng.uniform(0.36, 0.64, size=self.dim)

        if variant == "CoupledTrig50D":
            perm = rng.permutation(self.dim)
            self.obj_idx = perm[:8]
            self.con_idx = perm[:12]
            u = rng.normal(0.0, 1.0, size=12)
            u /= np.linalg.norm(u)
            self.u_dir = u
            self.opt_x = self.center.copy()
            self.opt_x[self.con_idx] = np.clip(self.center[self.con_idx] + 0.44 * u, 0.10, 0.90)
            self.W_trig = rng.normal(0.0, 1.0, size=(self.n_con, 12))
            self.W_trig /= np.linalg.norm(self.W_trig, axis=1, keepdims=True)
            self.W_trig2 = rng.normal(0.0, 1.0, size=(self.n_con, 12))
            self.W_trig2 /= np.linalg.norm(self.W_trig2, axis=1, keepdims=True)
            self.bias_vec = rng.normal(0.0, 1.0, size=12)
            self.bias_vec /= np.linalg.norm(self.bias_vec)
            # Precompute opt reference values
            dc_opt = self.opt_x[self.con_idx] - self.center[self.con_idx]
            self._trig_opt_raw = np.array(
                [self._trig_raw_single(dc_opt[None, :], j)[0] for j in range(self.n_con)],
                dtype=np.float64,
            )
        else:
            # Dense Haar-orthogonal 10D subspace U in R^{50 x 10} (ZERO coordinate sparsity!)
            G_mat = rng.normal(0.0, 1.0, size=(self.dim, 10))
            Q, _ = np.linalg.qr(G_mat)
            self.U_sub = Q[:, :10].copy()  # orthonormal columns: U^T U = I_10
            # Objective active directions live in first 6 subspace coords
            self.U_obj = self.U_sub[:, :6].copy()
            u = rng.normal(0.0, 1.0, size=10)
            u /= np.linalg.norm(u)
            self.u_sub = u
            v1 = rng.normal(0.0, 1.0, size=10)
            v1 -= (v1 @ u) * u
            v1 /= np.linalg.norm(v1)
            v2 = rng.normal(0.0, 1.0, size=10)
            v2 -= (v2 @ u) * u + (v2 @ v1) * v1
            v2 /= np.linalg.norm(v2)
            self.v1_sub = v1
            self.v2_sub = v2
            # Construct opt_x strictly inside [0.10, 0.90]^50 along U_sub @ u
            step_vec = self.U_sub @ (0.55 * u)
            max_abs = float(np.max(np.abs(step_vec)))
            scale = min(1.0, 0.24 / max(max_abs, 1e-8))
            self.opt_x = np.clip(self.center + scale * step_vec, 0.10, 0.90)
            self.z_opt = (self.opt_x - self.center) @ self.U_sub  # (10,)
            self.r_opt = float(np.linalg.norm(self.z_opt))
            self.u_opt_unit = self.z_opt / max(self.r_opt, 1e-8)
            self.bias_sub = rng.normal(0.0, 1.0, size=10)
            self.bias_sub -= (self.bias_sub @ self.u_opt_unit) * self.u_opt_unit
            self.bias_sub /= np.linalg.norm(self.bias_sub)

        self.decoy_x = np.clip(1.0 - self.opt_x, 0.10, 0.90)
        # Fixed instance-level constraint dispersion (row-independent outlier scaling!)
        X_ref_scale = rng.uniform(0.0, 1.0, size=(512, self.dim))
        _, G_ref_scale = self._eval_highfi_impl(X_ref_scale)
        self._fixed_con_sd = np.maximum(np.std(G_ref_scale, axis=0), 0.15)

    def _trig_raw_single(self, dc: np.ndarray, j: int) -> np.ndarray:
        r2 = np.sum(dc ** 2, axis=1)
        proj1 = dc @ self.W_trig[j]
        proj2 = dc @ self.W_trig2[j]
        cross = dc[:, (2 * j) % 12] * dc[:, (2 * j + 1) % 12]
        return np.sin(2.1 * proj1) + 0.35 * np.cos(2.4 * proj2) + 0.45 * r2 + 0.40 * cross

    def _eval_highfi_impl(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.variant == "CoupledTrig50D":
            d_opt = X[:, self.obj_idx] - self.opt_x[self.obj_idx]
            reward = 5.0 * np.exp(-2.5 * np.sum(d_opt ** 2, axis=1)) + 0.4 * np.cos(
                3.0 * np.linalg.norm(d_opt, axis=1)
            )
            f = 5.4 - reward  # Minimize in [0, 5.8]; f(opt_x) = 0.0
            dc = X[:, self.con_idx] - self.center[self.con_idx]
            g_cols = [
                self._trig_raw_single(dc, j) - (self._trig_opt_raw[j] + 0.09)
                for j in range(self.n_con)
            ]
            G = np.column_stack(g_cols)
            return f, G
        else:
            z = (X - self.center) @ self.U_sub  # (N, 10)
            dz_obj = z[:, :6] - self.z_opt[:6]
            reward = 5.0 * np.exp(-3.5 * np.sum(dz_obj ** 2, axis=1)) + 0.4 * np.cos(
                3.0 * np.linalg.norm(dz_obj, axis=1)
            )
            f = 5.4 - reward  # Minimize in [0, 5.8]; f(opt_x) = 0.0
            r2 = np.sum(z ** 2, axis=1)
            # Non-convex rotated shell + directional half-space + trig-warped tube
            g0 = r2 - (self.r_opt + 0.16) ** 2
            g1 = (max(self.r_opt - 0.12, 0.05)) ** 2 - r2
            g2 = -(z @ self.u_opt_unit) + 0.42 * self.r_opt
            p1 = z @ self.v1_sub
            p2 = z @ self.v2_sub
            g3 = p1 ** 2 + p2 ** 2 + 0.08 * np.sin(3.0 * (z @ self.u_opt_unit)) - 0.24
            G = np.column_stack([g0, g1, g2, g3])
            return f, G

    def _eval_lowfi_impl(
        self, X: np.ndarray, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray]:
        f_t, G_t = self._eval_highfi_impl(X)
        n = len(X)

        # Decoy low-fi objective: minimized near decoy_x (opposite corner from opt_x!)
        if self.variant == "CoupledTrig50D":
            d_dec = X[:, self.obj_idx] - self.decoy_x[self.obj_idx]
        else:
            d_dec = (X - self.decoy_x) @ self.U_obj
        decoy_reward = 4.8 * np.exp(-2.5 * np.sum(d_dec ** 2, axis=1))
        f_low = 0.20 * f_t + (5.0 - decoy_reward) + rng.normal(0.0, 0.5, size=n)

        if self.regime == "R3_Garbage":
            G_low = rng.normal(0.0, 0.8, size=(n, self.n_con))
            return f_low, G_low

        G_low = G_t + rng.normal(0.0, 0.08, size=(n, self.n_con))
        if self.regime == "R2_NonlinearShift":
            if self.variant == "CoupledTrig50D":
                dc = X[:, self.con_idx] - self.center[self.con_idx]
                s_proj = dc @ self.bias_vec
                u_proj = dc @ self.u_dir
            else:
                z = (X - self.center) @ self.U_sub
                s_proj = z @ self.bias_sub
                u_proj = z @ self.u_opt_unit
            # Nonlinear + optimistic spatial shift preserving Gaussian measurement noise
            G_low[:, 0] += 0.55 * s_proj + 0.18 * np.sin(2.5 * s_proj) - 0.22
            G_low[:, 1] += -0.45 * s_proj - 0.18
            G_low[:, 2] += 0.35 * u_proj - 0.20
            G_low[:, 3] += 0.25 * (s_proj ** 2) - 0.14

        # 10% gross heavy-tailed outliers scaled by fixed per-instance dispersion (row-independent!)
        out = rng.random((n, self.n_con)) < 0.10
        if np.any(out):
            for j in range(self.n_con):
                mj = out[:, j]
                if np.any(mj):
                    cnt = int(mj.sum())
                    G_low[mj, j] += (
                        rng.choice([-1.0, 1.0], size=cnt)
                        * rng.uniform(2.5, 4.5, size=cnt)
                        * float(self._fixed_con_sd[j])
                    )

        return f_low, G_low
