"""Domain 2: Real-Physics 56D Multi-Fidelity Constrained Rover Trajectory Planning (`Rover56D_MF`).

Self-contained implementation inspired by Eriksson & Poloczek (2021, AISTATS) 60D constrained
rover trajectory benchmark with clamped cubic B-spline endpoints (56 free continuous variables
in [0, 1]^56, 3 physical constraints: obstacle clearance, curvature, actuator step energy).

Natural Physical Multi-Fidelity Structure (ZERO artificial noise needed):
  - High-Fidelity Oracle (`N_t = 200` fine collocation points):
      * Exact trajectory obstacle penetration across 5 circular obstacles + clearance margin
      * Exact fine-grid curvature violation & actuator step-energy violation
      * Full traversal cost f_hi = arc_length + steep nonlinear terrain hill cost + smoothness
  - Low-Fidelity Stalactite Channel (`N_t = 24` coarse collocation + fast kinematic check):
      * 8.3x coarser discretization (naturally creates optimistic discretization bias on narrow gaps)
      * Terrain-blind decoy proxy objective f_low = control-polygon Euclidean arc length
        (ignores nonlinear terrain hills — shortest path crosses high-cost hills!)
      * Regimes:
          - `R1_CoarsePhysics`: coarse N_t=24 collocation + mild lidar noise (sigma=0.008) + 5% glitches.
          - `R2_BiasedMap`: coarse N_t=24 + optimistically shrunken (-20% radius) and spatially
            shifted obstacle map (makes colliding paths look feasible to HardFilter!).
          - `R3_WrongMap`: smooth, deterministic, internally consistent WRONG randomized obstacle
            map (low-fi R^2 ~ 0.99 internally, yet wrong geometry — hardest zero-negative-transfer test!).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy.interpolate import BSpline

from src.benchmarks.base import DualChannelBenchmark, make_rng

TOTAL_CONTROL_POINTS: int = 30
FREE_INTERIOR_POINTS: int = 28
FREE_DECISION_DIM: int = 56
BSPLINE_DEGREE: int = 3
N_COLLOCATION_HI: int = 200
N_COLLOCATION_LOW: int = 24
INTERIOR_X_FLEX: float = 0.36
INTERIOR_Y_MIN: float = 0.03
INTERIOR_Y_SPAN: float = 0.94


@dataclass(frozen=True)
class _BSplineBasis:
    B: np.ndarray  # (N_t, 30)
    B_d1: np.ndarray  # (N_t, 30)
    B_d2: np.ndarray  # (N_t, 30)
    dt: float
    nominal_s: np.ndarray  # (28,)
    S_int: np.ndarray  # (28, 28)
    B_end: np.ndarray  # (28, 2)


_BASIS_CACHE: Dict[int, _BSplineBasis] = {}


def _get_basis(n_collocation: int) -> _BSplineBasis:
    n_t = int(n_collocation)
    if n_t in _BASIS_CACHE:
        return _BASIS_CACHE[n_t]

    n_ctrl = TOTAL_CONTROL_POINTS
    deg = BSPLINE_DEGREE
    internal = np.linspace(0.0, 1.0, n_ctrl - deg + 1, dtype=np.float64)
    knots = np.concatenate([np.zeros(deg), internal, np.ones(deg)])
    t_grid = np.linspace(0.0, 1.0, n_t, dtype=np.float64)
    eye = np.eye(n_ctrl, dtype=np.float64)
    spl = BSpline(knots, eye, deg, extrapolate=False)
    B = np.asarray(spl(t_grid), dtype=np.float64)
    B_d1 = np.asarray(spl.derivative(1)(t_grid), dtype=np.float64)
    B_d2 = np.asarray(spl.derivative(2)(t_grid), dtype=np.float64)
    B[0, :] = 0.0
    B[0, 0] = 1.0
    B[-1, :] = 0.0
    B[-1, -1] = 1.0

    nom_s = np.arange(1, n_ctrl - 1, dtype=np.float64) / float(n_ctrl - 1)
    m_int = FREE_INTERIOR_POINTS
    T1 = 0.50 * np.eye(m_int, dtype=np.float64)
    for k in range(m_int - 1):
        T1[k, k + 1] = 0.25
        T1[k + 1, k] = 0.25
    E1 = np.zeros((m_int, 2), dtype=np.float64)
    E1[0, 0] = 0.25
    E1[-1, 1] = 0.25

    S_int = np.eye(m_int, dtype=np.float64)
    B_end = np.zeros((m_int, 2), dtype=np.float64)
    for _ in range(2):
        B_end = T1 @ B_end + E1
        S_int = T1 @ S_int
    S_int = 0.995 * S_int + 0.005 * np.eye(m_int, dtype=np.float64)
    B_end = 0.995 * B_end

    basis = _BSplineBasis(
        B=B,
        B_d1=B_d1,
        B_d2=B_d2,
        dt=1.0 / float(n_t - 1),
        nominal_s=nom_s,
        S_int=S_int,
        B_end=B_end,
    )
    _BASIS_CACHE[n_t] = basis
    return basis


class Rover56DMFBiasBenchmark(DualChannelBenchmark):
    """56D Multi-Fidelity Constrained Rover Trajectory Planning Benchmark."""

    VALID_REGIMES = ("R1_CoarsePhysics", "R2_BiasedMap", "R3_WrongMap")

    def __init__(self, regime: str, seed: int) -> None:
        if regime not in self.VALID_REGIMES:
            raise ValueError(f"Unknown regime={regime!r}")
        self.name = "Rover56D_MF"
        self.regime = regime
        self.dim = FREE_DECISION_DIM
        self.n_con = 3
        self.seed = int(seed)
        self.f_infeas_ceiling = 38.0
        self.natural_cost_ratio = 100.0

        rng = make_rng(self.seed * 8831 + 29)
        x0 = float(rng.uniform(0.06, 0.11))
        x1 = float(rng.uniform(0.89, 0.94))
        y0 = float(rng.uniform(0.26, 0.74))
        y1 = float(rng.uniform(0.26, 0.74))
        self.start_xy = np.array([x0, y0], dtype=np.float64)
        self.goal_xy = np.array([x1, y1], dtype=np.float64)

        # 5 obstacles forming a tight corridor (4 equiprobable homotopy topologies)
        mode_idx = int(rng.integers(0, 4))
        s_stations = np.array(
            [
                rng.uniform(0.21, 0.25),
                rng.uniform(0.35, 0.39),
                rng.uniform(0.48, 0.52),
                rng.uniform(0.61, 0.65),
                rng.uniform(0.75, 0.79),
            ],
            dtype=np.float64,
        )
        cx = x0 + s_stations * (x1 - x0)
        cy_chord = y0 + s_stations * (y1 - y0)

        obs_y = np.empty(5, dtype=np.float64)
        obs_r = np.empty(5, dtype=np.float64)
        if mode_idx == 0:  # upper arch
            obs_y[2] = np.clip(cy_chord[2] + rng.uniform(-0.01, 0.01), 0.22, 0.72)
            obs_r[2] = rng.uniform(0.072, 0.086)
            obs_y[1] = np.clip(cy_chord[1] - rng.uniform(0.14, 0.18), 0.10, 0.70)
            obs_r[1] = rng.uniform(0.068, 0.080)
            obs_y[3] = np.clip(cy_chord[3] - rng.uniform(0.14, 0.18), 0.10, 0.70)
            obs_r[3] = rng.uniform(0.068, 0.080)
            obs_y[0] = np.clip(cy_chord[0] - rng.uniform(0.18, 0.23), 0.08, 0.68)
            obs_r[0] = rng.uniform(0.052, 0.064)
            obs_y[4] = np.clip(cy_chord[4] - rng.uniform(0.18, 0.23), 0.08, 0.68)
            obs_r[4] = rng.uniform(0.052, 0.064)
            bump_y = np.clip(cy_chord[[1, 2, 3]] + np.array([0.14, 0.18, 0.14]), 0.12, 0.90)
            shift_sign = 1.0
        elif mode_idx == 1:  # lower arch
            obs_y[2] = np.clip(cy_chord[2] + rng.uniform(-0.01, 0.01), 0.28, 0.78)
            obs_r[2] = rng.uniform(0.072, 0.086)
            obs_y[1] = np.clip(cy_chord[1] + rng.uniform(0.14, 0.18), 0.30, 0.90)
            obs_r[1] = rng.uniform(0.068, 0.080)
            obs_y[3] = np.clip(cy_chord[3] + rng.uniform(0.14, 0.18), 0.30, 0.90)
            obs_r[3] = rng.uniform(0.068, 0.080)
            obs_y[0] = np.clip(cy_chord[0] + rng.uniform(0.18, 0.23), 0.32, 0.92)
            obs_r[0] = rng.uniform(0.052, 0.064)
            obs_y[4] = np.clip(cy_chord[4] + rng.uniform(0.18, 0.23), 0.32, 0.92)
            obs_r[4] = rng.uniform(0.052, 0.064)
            bump_y = np.clip(cy_chord[[1, 2, 3]] - np.array([0.14, 0.18, 0.14]), 0.10, 0.88)
            shift_sign = -1.0
        elif mode_idx == 2:  # rising S-chicane
            obs_y[0] = np.clip(cy_chord[0] + rng.uniform(0.11, 0.16), 0.25, 0.88)
            obs_r[0] = rng.uniform(0.062, 0.075)
            obs_y[1] = np.clip(cy_chord[1] + rng.uniform(0.08, 0.13), 0.25, 0.88)
            obs_r[1] = rng.uniform(0.068, 0.080)
            obs_y[2] = np.clip(cy_chord[2] + rng.uniform(-0.02, 0.02), 0.25, 0.75)
            obs_r[2] = rng.uniform(0.055, 0.066)
            obs_y[3] = np.clip(cy_chord[3] - rng.uniform(0.08, 0.13), 0.12, 0.75)
            obs_r[3] = rng.uniform(0.068, 0.080)
            obs_y[4] = np.clip(cy_chord[4] - rng.uniform(0.11, 0.16), 0.12, 0.75)
            obs_r[4] = rng.uniform(0.062, 0.075)
            bump_y = np.clip(cy_chord[[1, 2, 3]] + np.array([-0.14, 0.02, 0.14]), 0.12, 0.88)
            shift_sign = 1.0
        else:  # falling S-chicane
            obs_y[0] = np.clip(cy_chord[0] - rng.uniform(0.11, 0.16), 0.12, 0.75)
            obs_r[0] = rng.uniform(0.062, 0.075)
            obs_y[1] = np.clip(cy_chord[1] - rng.uniform(0.08, 0.13), 0.12, 0.75)
            obs_r[1] = rng.uniform(0.068, 0.080)
            obs_y[2] = np.clip(cy_chord[2] + rng.uniform(-0.02, 0.02), 0.25, 0.75)
            obs_r[2] = rng.uniform(0.055, 0.066)
            obs_y[3] = np.clip(cy_chord[3] + rng.uniform(0.08, 0.13), 0.25, 0.88)
            obs_r[3] = rng.uniform(0.068, 0.080)
            obs_y[4] = np.clip(cy_chord[4] + rng.uniform(0.11, 0.16), 0.25, 0.88)
            obs_r[4] = rng.uniform(0.062, 0.075)
            bump_y = np.clip(cy_chord[[1, 2, 3]] + np.array([0.14, -0.02, -0.14]), 0.12, 0.88)
            shift_sign = -1.0

        self.obs_centers = np.column_stack([cx, obs_y])  # (5, 2)
        self.obs_radii = obs_r  # (5,)
        self.clearance = float(rng.uniform(0.005, 0.008))
        self.max_curv = float(rng.uniform(0.135, 0.155))
        self.max_step_energy = float(rng.uniform(0.28, 0.34))

        # 3 strong terrain hills (expensive in f_hi, completely invisible to terrain-blind f_low!)
        self.bump_centers = np.column_stack([cx[[1, 2, 3]], bump_y])  # (3, 2)
        self.bump_widths = rng.uniform(0.10, 0.14, size=3)
        self.bump_amps = rng.uniform(7.5, 10.5, size=3)

        # Low-fi obstacle maps for R2_BiasedMap & R3_WrongMap
        self.obs_centers_r2 = self.obs_centers.copy()
        self.obs_centers_r2[:, 1] = np.clip(
            self.obs_centers[:, 1] - shift_sign * rng.uniform(0.025, 0.040, size=5), 0.05, 0.95
        )
        self.obs_radii_r2 = self.obs_radii * rng.uniform(0.68, 0.78, size=5)

        rng_wrong = make_rng(self.seed * 99991 + 777)
        self.obs_centers_r3 = np.column_stack(
            [rng_wrong.uniform(0.18, 0.82, size=5), rng_wrong.uniform(0.15, 0.85, size=5)]
        )
        self.obs_radii_r3 = rng_wrong.uniform(0.06, 0.09, size=5)
        self.r3_perm = rng_wrong.permutation(FREE_DECISION_DIM)
        self.r3_flip = rng_wrong.random(FREE_DECISION_DIM) < 0.5
        self.r3_W = rng_wrong.normal(0.0, 1.0, size=(FREE_DECISION_DIM, 3))
        self.r3_W /= np.linalg.norm(self.r3_W, axis=0, keepdims=True)

    def _control_points_batch(self, X: np.ndarray, basis: _BSplineBasis) -> np.ndarray:
        """Vectorized mapping (N, 56) -> (N, 30, 2)."""
        n = len(X)
        u = X.reshape(n, FREE_INTERIOR_POINTS, 2)
        raw_int = np.empty_like(u)
        raw_int[:, :, 0] = (1.0 - INTERIOR_X_FLEX) * basis.nominal_s[None, :] + INTERIOR_X_FLEX * u[:, :, 0]
        raw_int[:, :, 1] = INTERIOR_Y_MIN + INTERIOR_Y_SPAN * u[:, :, 1]

        ends = np.stack([self.start_xy, self.goal_xy], axis=0)  # (2, 2)
        end_term = basis.B_end @ ends  # (28, 2)
        int_pts = np.einsum("ij,njk->nik", basis.S_int, raw_int) + end_term[None, :, :]

        ctrl = np.empty((n, TOTAL_CONTROL_POINTS, 2), dtype=np.float64)
        ctrl[:, 0, :] = self.start_xy[None, :]
        ctrl[:, -1, :] = self.goal_xy[None, :]
        ctrl[:, 1:-1, :] = int_pts
        return ctrl

    def _eval_physics(
        self,
        X: np.ndarray,
        n_collocation: int,
        obs_centers: np.ndarray,
        obs_radii: np.ndarray,
        clearance: float,
        include_terrain: bool,
    ) -> Tuple[np.ndarray, np.ndarray]:
        basis = _get_basis(n_collocation)
        ctrl = self._control_points_batch(X, basis)  # (N, 30, 2)
        traj = np.einsum("ti,nid->ntd", basis.B, ctrl)  # (N, N_t, 2)

        # Segment lengths & arc length
        seg = traj[:, 1:, :] - traj[:, :-1, :]  # (N, N_t-1, 2)
        seg_len = np.linalg.norm(seg, axis=2)  # (N, N_t-1)
        arc_len = np.sum(seg_len, axis=1)  # (N,)

        # Control-polygon discrete curvature & actuator step energy
        d1_ctrl = ctrl[:, 1:, :] - ctrl[:, :-1, :]  # (N, 29, 2)
        d2_ctrl = ctrl[:, 2:, :] - 2.0 * ctrl[:, 1:-1, :] + ctrl[:, :-2, :]  # (N, 28, 2)
        max_poly_curv = np.max(np.linalg.norm(d2_ctrl, axis=2), axis=1)  # (N,)
        step_energy = np.sum(np.sum(d1_ctrl ** 2, axis=2), axis=1)  # (N,)
        smooth_energy = np.sum(np.sum(d2_ctrl ** 2, axis=2), axis=1)  # (N,)

        # Obstacle penetration: max_{t, k} (r_k + clearance - ||traj_t - c_k||)
        diff = traj[:, :, None, :] - obs_centers[None, None, :, :]  # (N, N_t, 5, 2)
        dists = np.linalg.norm(diff, axis=3)  # (N, N_t, 5)
        pen = (obs_radii[None, None, :] + clearance) - dists  # (N, N_t, 5)
        g_obs = np.max(pen, axis=(1, 2))  # (N,), <= 0 iff obstacle-clear

        g_curv = (max_poly_curv - self.max_curv) * 4.0  # scaled to O(0.1..1)
        g_energy = (step_energy - self.max_step_energy) * 2.5

        if include_terrain:
            # Arc-weighted nonlinear Gaussian terrain hill cost
            mid = 0.5 * (traj[:, 1:, :] + traj[:, :-1, :])  # (N, N_t-1, 2)
            tdiff = mid[:, :, None, :] - self.bump_centers[None, None, :, :]  # (N, N_t-1, 3, 2)
            sq = np.sum(tdiff ** 2, axis=3)  # (N, N_t-1, 3)
            hill = np.sum(
                self.bump_amps[None, None, :] * np.exp(-sq / (2.0 * (self.bump_widths[None, None, :] ** 2))),
                axis=2,
            )  # (N, N_t-1)
            terrain_cost = np.sum(hill * seg_len, axis=1)
            f = arc_len + terrain_cost + 1.2 * step_energy + 4.0 * smooth_energy
        else:
            # Terrain-blind decoy proxy objective (pure Euclidean polygon length!)
            ctrl_len = np.sum(np.linalg.norm(d1_ctrl, axis=2), axis=1)
            f = ctrl_len

        G = np.column_stack([g_obs, g_curv, g_energy])
        return f, G

    def _eval_highfi_impl(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self._eval_physics(
            X,
            n_collocation=N_COLLOCATION_HI,
            obs_centers=self.obs_centers,
            obs_radii=self.obs_radii,
            clearance=self.clearance,
            include_terrain=True,
        )

    def _eval_lowfi_impl(
        self, X: np.ndarray, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray]:
        n = len(X)
        if self.regime == "R1_CoarsePhysics":
            f_low, G_low = self._eval_physics(
                X,
                n_collocation=N_COLLOCATION_LOW,
                obs_centers=self.obs_centers,
                obs_radii=self.obs_radii,
                clearance=self.clearance,
                include_terrain=False,
            )
            G_low = G_low + rng.normal(0.0, 0.008, size=(n, self.n_con))
            # 5% lidar outlier spikes
            out = rng.random((n, self.n_con)) < 0.05
            if np.any(out):
                G_low[out] += rng.choice([-1.0, 1.0], size=int(out.sum())) * rng.uniform(
                    0.15, 0.35, size=int(out.sum())
                )
            return f_low, G_low

        if self.regime == "R2_BiasedMap":
            f_low, G_low = self._eval_physics(
                X,
                n_collocation=N_COLLOCATION_LOW,
                obs_centers=self.obs_centers_r2,
                obs_radii=self.obs_radii_r2,
                clearance=0.25 * self.clearance,
                include_terrain=False,
            )
            # Also optimistic bias on curvature/energy checks in coarse planner
            G_low[:, 1] -= 0.035
            G_low[:, 2] -= 0.040
            G_low = G_low + rng.normal(0.0, 0.010, size=(n, self.n_con))
            out = rng.random((n, self.n_con)) < 0.05
            if np.any(out):
                G_low[out] += rng.choice([-1.0, 1.0], size=int(out.sum())) * rng.uniform(
                    0.15, 0.35, size=int(out.sum())
                )
            return f_low, G_low

        # R3_WrongMap: smooth, internally coherent WRONG nonlinear surrogate physics
        # on random orthogonal projections (R^2~0.99 internally, ~0 corr with true Rover constraints!)
        X_wrong = X[:, self.r3_perm].copy()
        X_wrong[:, self.r3_flip] = 1.0 - X_wrong[:, self.r3_flip]
        f_low, _ = self._eval_physics(
            X_wrong,
            n_collocation=N_COLLOCATION_LOW,
            obs_centers=self.obs_centers_r3,
            obs_radii=self.obs_radii_r3,
            clearance=self.clearance,
            include_terrain=False,
        )
        proj = (X - 0.5) @ self.r3_W
        G_low = np.column_stack(
            [
                0.08 * np.sin(3.0 * proj[:, 0]) + 0.04 * (proj[:, 1] ** 2) - 0.01,
                0.15 * np.cos(2.8 * proj[:, 1]) + 0.10 * proj[:, 2],
                0.12 * np.sin(2.5 * proj[:, 2]) - 0.08 * proj[:, 0],
            ]
        ) + rng.normal(0.0, 0.005, size=(n, self.n_con))
        return f_low, G_low
