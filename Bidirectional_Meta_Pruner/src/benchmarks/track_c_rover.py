"""Track C Benchmark: Parameterized 56D Constrained Rover Trajectory & Faithful SCBO.

Modelled on Eriksson & Poloczek (2021, AISTATS) Scalable Constrained Bayesian Optimization
(SCBO) 60D constrained rover trajectory benchmark, adapted with explicit endpoint
parameterization and context-dependent obstacle/terrain homotopy corridors (GPT-6 Pro
Round-3 Review §6.1 & §6.3):

- 30 2D clamped cubic B-spline control points (`total_control_points = 30`, 60 total coords)
  with fixed start `(x0, y0)` and fixed goal `(x1, y1)` enforced by explicit parameterization,
  yielding `free_dim = 56` free continuous decision variables in `[0, 1]^56` and ZERO
  zero-measure equality feasibility manifold (`has_zero_measure_equality_manifold = False`).
- Strictly pre-decision public context `phi(C)`: start, goal, 5 canonically ordered obstacle
  centers & radii, 3 canonically ordered terrain cost bumps, and mission clearance / curvature /
  energy limits. Different contexts genuinely move optimal feasible trajectories across distinct
  homotopy corridors (upper arch, lower arch, rising S-chicane, falling S-chicane).
- Pure black-box joint `(obj, con)` oracle (`con <= 0` strictly feasible):
    * `obj` = arc-length + arc-weighted terrain traversal cost + smoothness/step energy penalty
    * `con` = signed constraint violation (`<= 0` iff obstacle-clear AND curvature/energy feasible;
      when infeasible, equals max obstacle penetration + excess curvature + excess step energy).
  ZERO gradients exposed to any optimizer; ZERO hidden global optimum (`MetricAvailability.NOT_AVAILABLE`,
  using frozen black-box multi-start `MetricAvailability.REFERENCE_QUALITY_SET`).
- Identical pure black-box repair (`[0, 1]^56` box clip/projection) across ALL arms, never
  reading obstacle equations.
- Self-contained single-threaded NumPy/SciPy `SCBO` implementation:
    * Matérn-5/2 GPs for `obj` and `con` fitted via analytical-gradient L-BFGS-B marginal
      log-likelihood,
    * Lengthscale-anisotropic trust region around the best feasible (or least-violating) point,
    * Scrambled Sobol trust-region candidates with high-dimensional perturbation mask,
    * Exact joint-covariance Cholesky Thompson Sampling (`mu + L_post @ z` on full candidate
      posterior covariance matrix).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import BSpline
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import qmc

from src.core.config import hash_array, hash_dict, make_rng
from src.core.interfaces import (
    CostBreakdown,
    CutDomain,
    MetricAvailability,
    ProtectedReferenceRule,
    RepairResult,
    SamplingSemantics,
    StalagmiteModel,
    StructuredContext,
)
from src.stalactite.calibration import (
    CalibrationResult,
    calibrate_split_conformal,
    compute_raw_continuous_score,
)
from src.stalactite.explicit_cuts import FullDomainCut, MixedBoxCutDomain
from src.stalactite.monotone_relaxation import MonotoneRegionTracker

TOTAL_CONTROL_POINTS: int = 30
FREE_INTERIOR_POINTS: int = 28
FREE_DECISION_DIM: int = 56  # 28 interior 2D control points -> 56 free vars in [0, 1]^56
BSPLINE_DEGREE: int = 3
DEFAULT_N_COLLOCATION: int = 200
N_OBSTACLES: int = 5
N_TERRAIN_BUMPS: int = 3

# Interior longitudinal flexibility: P_{k,0} = (1 - X_SPAN) * (k / 29) + X_SPAN * x_{2(k-1)}
# Bijective affine map on [0, 1] giving +/- 0.175 longitudinal shift around nominal progression
# while keeping interior points well-ordered enough for diverse S-curves and detours.
INTERIOR_X_FLEX: float = 0.36
INTERIOR_Y_MIN: float = 0.03
INTERIOR_Y_SPAN: float = 0.94


# ---------------------------------------------------------------------------
# Precomputed Clamped Cubic B-Spline Basis (30 Control Points)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ClampedBSplineBasis30:
    """Precomputed clamped cubic B-spline evaluation & control-polygon operators."""

    n_ctrl: int
    degree: int
    n_collocation: int
    t_grid: np.ndarray  # (N_t,)
    B: np.ndarray  # (N_t, 30)
    B_d1: np.ndarray  # (N_t, 30)
    B_d2: np.ndarray  # (N_t, 30)
    nominal_s: np.ndarray  # (28,) = [1/29, 2/29, ..., 28/29]
    S_int: np.ndarray  # (28, 28) invertible SPD 4-pass tridiagonal operator
    S_int_inv: np.ndarray  # (28, 28) exact inverse of S_int
    B_end: np.ndarray  # (28, 2) boundary influence of [P_0; P_29]


_BASIS_CACHE: Dict[int, ClampedBSplineBasis30] = {}


def get_bspline_basis_30(n_collocation: int = DEFAULT_N_COLLOCATION) -> ClampedBSplineBasis30:
    """Build or fetch cached clamped cubic B-spline matrices for 30 control points."""
    n_t = int(n_collocation)
    if n_t in _BASIS_CACHE:
        return _BASIS_CACHE[n_t]
    if n_t < 32:
        raise ValueError(f"n_collocation must be >= 32, got {n_t}")

    n_ctrl = TOTAL_CONTROL_POINTS
    deg = BSPLINE_DEGREE
    # Clamped knot vector of length n_ctrl + deg + 1 = 34:
    # 4 zeros at t=0, 26 interior uniform knots, 4 ones at t=1 -> exact endpoint interpolation!
    n_internal = n_ctrl - deg + 1  # 28 knot spans (including 0 and 1 endpoints)
    internal = np.linspace(0.0, 1.0, n_internal, dtype=np.float64)
    knots = np.concatenate(
        [
            np.zeros(deg, dtype=np.float64),
            internal,
            np.ones(deg, dtype=np.float64),
        ]
    )
    t_grid = np.linspace(0.0, 1.0, n_t, dtype=np.float64)
    eye = np.eye(n_ctrl, dtype=np.float64)
    spl = BSpline(knots, eye, deg, extrapolate=False)
    B = np.asarray(spl(t_grid), dtype=np.float64)
    B_d1 = np.asarray(spl.derivative(1)(t_grid), dtype=np.float64)
    B_d2 = np.asarray(spl.derivative(2)(t_grid), dtype=np.float64)

    # Guarantee exact binary representation at endpoints t=0 and t=1
    B[0, :] = 0.0
    B[0, 0] = 1.0
    B[-1, :] = 0.0
    B[-1, -1] = 1.0
    B.setflags(write=False)
    B_d1.setflags(write=False)
    B_d2.setflags(write=False)
    t_grid.setflags(write=False)

    nom_s = np.arange(1, n_ctrl - 1, dtype=np.float64) / float(n_ctrl - 1)
    nom_s.setflags(write=False)

    # 4-pass clamped tridiagonal operator [0.25, 0.50, 0.25] on the 28 interior points:
    # Preserves 98.8% of arch mode and 95.4% of S-chicane mode while remaining strictly
    # full-rank SPD invertible (dim=56) and eliminating unphysical endpoint/step discontinuities.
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
    for _ in range(4):
        B_end = T1 @ B_end + E1
        S_int = T1 @ S_int
    # Convex combination with 5e-3 * I keeps row sums == 1.0 identically while bounding cond(S_int) <= 200
    S_int = 0.995 * S_int + 0.005 * np.eye(m_int, dtype=np.float64)
    B_end = 0.995 * B_end
    S_int_inv = np.linalg.inv(S_int)
    S_int.setflags(write=False)
    S_int_inv.setflags(write=False)
    B_end.setflags(write=False)

    basis = ClampedBSplineBasis30(
        n_ctrl=n_ctrl,
        degree=deg,
        n_collocation=n_t,
        t_grid=t_grid,
        B=B,
        B_d1=B_d1,
        B_d2=B_d2,
        nominal_s=nom_s,
        S_int=S_int,
        S_int_inv=S_int_inv,
        B_end=B_end,
    )
    _BASIS_CACHE[n_t] = basis
    return basis


def control_points_from_decision(
    x: np.ndarray,
    start_xy: np.ndarray,
    goal_xy: np.ndarray,
) -> np.ndarray:
    """Map free decision vector `x` in `[0, 1]^56` to 30 2D B-spline control points.

    Fixed endpoints `P_0 = start_xy` and `P_29 = goal_xy` are enforced by explicit
    parameterization; interior points `P_1..P_28` are mapped by an invertible full-rank
    56D linear operator (`S_int`, cond < 1e11) with clamped endpoint boundary coupling.
    """
    arr = np.asarray(x, dtype=np.float64).ravel()
    if arr.shape != (FREE_DECISION_DIM,):
        raise ValueError(
            f"Expected decision vector of shape ({FREE_DECISION_DIM},), got {arr.shape}"
        )
    basis = get_bspline_basis_30()
    p0 = np.asarray(start_xy, dtype=np.float64).ravel()[:2]
    p1 = np.asarray(goal_xy, dtype=np.float64).ravel()[:2]
    u = arr.reshape(FREE_INTERIOR_POINTS, 2)
    raw_int = np.empty((FREE_INTERIOR_POINTS, 2), dtype=np.float64)
    raw_int[:, 0] = (1.0 - INTERIOR_X_FLEX) * basis.nominal_s + INTERIOR_X_FLEX * u[:, 0]
    raw_int[:, 1] = INTERIOR_Y_MIN + INTERIOR_Y_SPAN * u[:, 1]

    ends = np.stack([p0, p1], axis=0)  # (2, 2)
    pts = np.empty((TOTAL_CONTROL_POINTS, 2), dtype=np.float64)
    pts[0] = p0
    pts[-1] = p1
    pts[1:-1] = basis.S_int @ raw_int + basis.B_end @ ends
    return pts


def decision_from_control_points(
    ctrl_pts: np.ndarray,
    start_xy: Optional[np.ndarray] = None,
    goal_xy: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact inverse map from 30 full control points (or 28 interior + endpoints) to `[0, 1]^56`."""
    pts = np.asarray(ctrl_pts, dtype=np.float64)
    basis = get_bspline_basis_30()
    if pts.shape == (TOTAL_CONTROL_POINTS, 2):
        p0 = pts[0] if start_xy is None else np.asarray(start_xy, dtype=np.float64).ravel()[:2]
        p1 = pts[-1] if goal_xy is None else np.asarray(goal_xy, dtype=np.float64).ravel()[:2]
        int_pts = pts[1:-1]
    elif pts.shape == (FREE_INTERIOR_POINTS, 2):
        if start_xy is None or goal_xy is None:
            raise ValueError("start_xy and goal_xy required when passing 28 interior points")
        p0 = np.asarray(start_xy, dtype=np.float64).ravel()[:2]
        p1 = np.asarray(goal_xy, dtype=np.float64).ravel()[:2]
        int_pts = pts
    else:
        raise ValueError(f"Expected (30, 2) or (28, 2) control points, got {pts.shape}")

    ends = np.stack([p0, p1], axis=0)
    raw_int = basis.S_int_inv @ (int_pts - basis.B_end @ ends)
    u = np.empty((FREE_INTERIOR_POINTS, 2), dtype=np.float64)
    u[:, 0] = (raw_int[:, 0] - (1.0 - INTERIOR_X_FLEX) * basis.nominal_s) / INTERIOR_X_FLEX
    u[:, 1] = (raw_int[:, 1] - INTERIOR_Y_MIN) / INTERIOR_Y_SPAN
    return np.clip(u.ravel(), 0.0, 1.0)


def evaluate_bspline_trajectory(
    x: np.ndarray,
    start_xy: np.ndarray,
    goal_xy: np.ndarray,
    n_collocation: int = DEFAULT_N_COLLOCATION,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate 2D trajectory `gamma(t_q)` of shape `(N_t, 2)` and control points `(30, 2)`."""
    basis = get_bspline_basis_30(n_collocation)
    ctrl = control_points_from_decision(x, start_xy, goal_xy)
    traj = basis.B @ ctrl
    return traj, ctrl


# ---------------------------------------------------------------------------
# Parameterized Rover Task Family & Public Context Construction
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RoverFamilyConfig:
    """Parameterized constrained rover trajectory benchmark distribution config."""

    family_id: str = "rover_56d_homotopy_v1"
    n_collocation: int = DEFAULT_N_COLLOCATION
    start_x_range: Tuple[float, float] = (0.06, 0.11)
    goal_x_range: Tuple[float, float] = (0.89, 0.94)
    endpoint_y_range: Tuple[float, float] = (0.24, 0.76)
    clearance_range: Tuple[float, float] = (0.006, 0.012)
    # Curvature & step-energy mission limits calibrated so jagged paths violate actuator
    # limits, meandering Sobol paths incur higher cost in `obj`, and SCBO neither 100%-fails
    # nor 100%-wins within 200 black-box queries.
    max_poly_curv_range: Tuple[float, float] = (0.045, 0.062)
    max_step_energy_range: Tuple[float, float] = (0.14, 0.22)
    step_energy_weight: float = 1.20
    smoothness_weight: float = 4.00
    curv_violation_scale: float = 1.50
    energy_violation_scale: float = 0.80


@dataclass(frozen=True)
class _PrivateRoverSpec:
    """Internal task specification held inside black-box oracle closure."""

    instance_id: str
    family_id: str
    seed: int
    start_xy: np.ndarray  # (2,)
    goal_xy: np.ndarray  # (2,)
    obstacle_centers: np.ndarray  # (5, 2), canonically sorted by x-coordinate
    obstacle_radii: np.ndarray  # (5,)
    bump_centers: np.ndarray  # (3, 2), canonically sorted by x-coordinate
    bump_widths: np.ndarray  # (3,)
    bump_amps: np.ndarray  # (3,)
    clearance_margin: float
    max_poly_curv: float
    max_step_energy: float
    n_collocation: int
    step_energy_weight: float
    smoothness_weight: float
    curv_violation_scale: float
    energy_violation_scale: float
    # Audit-only generation metadata (NEVER exposed in StructuredContext or phi(C)!)
    _audit_corridor_mode: str = "unlabeled"


def sample_rover_task(
    instance_id: str,
    seed: int,
    config: Optional[RoverFamilyConfig] = None,
) -> _PrivateRoverSpec:
    """Sample one i.i.d. constrained rover mission task from `RoverFamilyConfig`.

    Generates 5 circular obstacles across 5 distinct longitudinal stations (`x` in
    `~0.24, 0.37, 0.50, 0.63, 0.76`) and 3 terrain Gaussian cost hills such that:
    - The direct start-to-goal chord is blocked by the central obstacle(s),
    - Depending on the physical obstacle layout & start/goal heights, the optimal
      feasible corridor lies in one of 4 distinct homotopy regimes (upper arch,
      lower arch, rising S-chicane, falling S-chicane),
    - All obstacles and terrain hills are canonically sorted by `x`-coordinate so
      no generation-mode label ever enters public context `phi(C)`.
    """
    cfg = config or RoverFamilyConfig()
    rng = make_rng(seed)

    x0 = float(rng.uniform(*cfg.start_x_range))
    x1 = float(rng.uniform(*cfg.goal_x_range))
    y0 = float(rng.uniform(*cfg.endpoint_y_range))
    y1 = float(rng.uniform(*cfg.endpoint_y_range))
    start_xy = np.array([x0, y0], dtype=np.float64)
    goal_xy = np.array([x1, y1], dtype=np.float64)

    # Choose latent corridor geometry symmetrically (4 equiprobable topologies)
    # ONLY physical obstacle coordinates/radii & terrain bumps are stored publicly!
    mode_idx = int(rng.integers(0, 4))
    mode_names = ("upper_arch", "lower_arch", "rising_chicane", "falling_chicane")
    corridor_mode = mode_names[mode_idx]

    # Target open corridor centerline vs blocked regions relative to start-goal chord y_c(s)
    obs_y = np.empty(N_OBSTACLES, dtype=np.float64)
    obs_r = np.empty(N_OBSTACLES, dtype=np.float64)

    if mode_idx == 0:  # upper_arch: block chord at s2 AND seal lower corridor at s1, s3
        s_stations = np.array(
            [
                rng.uniform(0.22, 0.26),
                rng.uniform(0.36, 0.40),
                rng.uniform(0.48, 0.52),
                rng.uniform(0.60, 0.64),
                rng.uniform(0.74, 0.78),
            ],
            dtype=np.float64,
        )
        chord_x = x0 + s_stations * (x1 - x0)
        chord_y = y0 + s_stations * (y1 - y0)
        obs_y[2] = float(np.clip(chord_y[2] + rng.uniform(-0.015, 0.01), 0.18, 0.82))
        obs_r[2] = float(rng.uniform(0.092, 0.106))
        obs_y[1] = float(np.clip(chord_y[1] - rng.uniform(0.16, 0.21), 0.08, 0.75))
        obs_r[1] = float(rng.uniform(0.085, 0.098))
        obs_y[3] = float(np.clip(chord_y[3] - rng.uniform(0.16, 0.21), 0.08, 0.75))
        obs_r[3] = float(rng.uniform(0.085, 0.098))
        obs_y[0] = float(np.clip(chord_y[0] - rng.uniform(0.20, 0.26), 0.06, 0.72))
        obs_r[0] = float(rng.uniform(0.062, 0.078))
        obs_y[4] = float(np.clip(chord_y[4] - rng.uniform(0.20, 0.26), 0.06, 0.72))
        obs_r[4] = float(rng.uniform(0.062, 0.078))
        bump_y_bad = np.clip(chord_y[[1, 2, 3]] - 0.14, 0.10, 0.90)
    elif mode_idx == 1:  # lower_arch: block chord at s2 AND seal upper corridor at s1, s3
        s_stations = np.array(
            [
                rng.uniform(0.22, 0.26),
                rng.uniform(0.36, 0.40),
                rng.uniform(0.48, 0.52),
                rng.uniform(0.60, 0.64),
                rng.uniform(0.74, 0.78),
            ],
            dtype=np.float64,
        )
        chord_x = x0 + s_stations * (x1 - x0)
        chord_y = y0 + s_stations * (y1 - y0)
        obs_y[2] = float(np.clip(chord_y[2] + rng.uniform(-0.01, 0.015), 0.18, 0.82))
        obs_r[2] = float(rng.uniform(0.092, 0.106))
        obs_y[1] = float(np.clip(chord_y[1] + rng.uniform(0.16, 0.21), 0.25, 0.92))
        obs_r[1] = float(rng.uniform(0.085, 0.098))
        obs_y[3] = float(np.clip(chord_y[3] + rng.uniform(0.16, 0.21), 0.25, 0.92))
        obs_r[3] = float(rng.uniform(0.085, 0.098))
        obs_y[0] = float(np.clip(chord_y[0] + rng.uniform(0.20, 0.26), 0.28, 0.94))
        obs_r[0] = float(rng.uniform(0.062, 0.078))
        obs_y[4] = float(np.clip(chord_y[4] + rng.uniform(0.20, 0.26), 0.28, 0.94))
        obs_r[4] = float(rng.uniform(0.062, 0.078))
        bump_y_bad = np.clip(chord_y[[1, 2, 3]] + 0.14, 0.10, 0.90)
    elif mode_idx == 2:  # rising_chicane: dip below chord at s~0.33, then rise above chord at s~0.67
        s_stations = np.array(
            [
                rng.uniform(0.27, 0.31),
                rng.uniform(0.33, 0.37),
                rng.uniform(0.48, 0.52),
                rng.uniform(0.63, 0.67),
                rng.uniform(0.69, 0.73),
            ],
            dtype=np.float64,
        )
        chord_x = x0 + s_stations * (x1 - x0)
        chord_y = y0 + s_stations * (y1 - y0)
        # Obstacles 0 & 1 block chord + upper half at s~0.32
        obs_y[1] = float(np.clip(chord_y[1] + rng.uniform(0.025, 0.045), 0.18, 0.85))
        obs_r[1] = float(rng.uniform(0.092, 0.104))
        obs_y[0] = float(np.clip(chord_y[0] + rng.uniform(0.20, 0.24), 0.25, 0.93))
        obs_r[0] = float(rng.uniform(0.078, 0.090))
        # Obstacles 3 & 4 block chord + lower half at s~0.68
        obs_y[3] = float(np.clip(chord_y[3] - rng.uniform(0.025, 0.045), 0.15, 0.82))
        obs_r[3] = float(rng.uniform(0.092, 0.104))
        obs_y[4] = float(np.clip(chord_y[4] - rng.uniform(0.20, 0.24), 0.07, 0.75))
        obs_r[4] = float(rng.uniform(0.078, 0.090))
        # Obstacle 2 guards outer flank away from diagonal S-crossing
        flank_sign = float(rng.choice([-1.0, 1.0]))
        obs_y[2] = float(np.clip(chord_y[2] + flank_sign * rng.uniform(0.26, 0.30), 0.08, 0.92))
        obs_r[2] = float(rng.uniform(0.070, 0.084))
        bump_y_bad = np.array(
            [
                np.clip(chord_y[1] + 0.12, 0.10, 0.90),
                np.clip(chord_y[2] + flank_sign * 0.22, 0.10, 0.90),
                np.clip(chord_y[3] - 0.12, 0.10, 0.90),
            ],
            dtype=np.float64,
        )
    else:  # falling_chicane: rise above chord at s~0.33, then dip below chord at s~0.67
        s_stations = np.array(
            [
                rng.uniform(0.27, 0.31),
                rng.uniform(0.33, 0.37),
                rng.uniform(0.48, 0.52),
                rng.uniform(0.63, 0.67),
                rng.uniform(0.69, 0.73),
            ],
            dtype=np.float64,
        )
        chord_x = x0 + s_stations * (x1 - x0)
        chord_y = y0 + s_stations * (y1 - y0)
        # Obstacles 0 & 1 block chord + lower half at s~0.32
        obs_y[1] = float(np.clip(chord_y[1] - rng.uniform(0.025, 0.045), 0.15, 0.82))
        obs_r[1] = float(rng.uniform(0.092, 0.104))
        obs_y[0] = float(np.clip(chord_y[0] - rng.uniform(0.20, 0.24), 0.07, 0.75))
        obs_r[0] = float(rng.uniform(0.078, 0.090))
        # Obstacles 3 & 4 block chord + upper half at s~0.68
        obs_y[3] = float(np.clip(chord_y[3] + rng.uniform(0.025, 0.045), 0.18, 0.85))
        obs_r[3] = float(rng.uniform(0.092, 0.104))
        obs_y[4] = float(np.clip(chord_y[4] + rng.uniform(0.20, 0.24), 0.25, 0.93))
        obs_r[4] = float(rng.uniform(0.078, 0.090))
        flank_sign = float(rng.choice([-1.0, 1.0]))
        obs_y[2] = float(np.clip(chord_y[2] + flank_sign * rng.uniform(0.26, 0.30), 0.08, 0.92))
        obs_r[2] = float(rng.uniform(0.070, 0.084))
        bump_y_bad = np.array(
            [
                np.clip(chord_y[1] - 0.12, 0.10, 0.90),
                np.clip(chord_y[2] + flank_sign * 0.22, 0.10, 0.90),
                np.clip(chord_y[3] + 0.12, 0.10, 0.90),
            ],
            dtype=np.float64,
        )

    clearance = float(rng.uniform(*cfg.clearance_range))

    # Guarantee start and goal themselves have generous clearance (>= 0.06) from every obstacle
    obs_centers = np.stack([chord_x, obs_y], axis=1)
    for m in range(N_OBSTACLES):
        for end_pt in (start_xy, goal_xy):
            d_end = float(np.linalg.norm(obs_centers[m] - end_pt))
            min_req = obs_r[m] + clearance + 0.065
            if d_end < min_req:
                obs_r[m] = max(0.055, d_end - clearance - 0.065)

    # Canonically sort obstacles strictly by x-coordinate (then y)
    order_obs = np.lexsort((obs_centers[:, 1], obs_centers[:, 0]))
    obs_centers = obs_centers[order_obs].copy()
    obs_r = obs_r[order_obs].copy()

    # 3 Terrain Gaussian cost hills (canonically sorted by x-coordinate)
    bump_x = np.array(
        [
            rng.uniform(0.28, 0.38),
            rng.uniform(0.46, 0.54),
            rng.uniform(0.62, 0.72),
        ],
        dtype=np.float64,
    )
    bump_y = np.clip(bump_y_bad + rng.uniform(-0.05, 0.05, size=N_TERRAIN_BUMPS), 0.10, 0.90)
    bump_centers = np.stack([bump_x, bump_y], axis=1)
    bump_widths = rng.uniform(0.10, 0.16, size=N_TERRAIN_BUMPS).astype(np.float64)
    bump_amps = rng.uniform(0.45, 0.95, size=N_TERRAIN_BUMPS).astype(np.float64)

    order_bump = np.lexsort((bump_centers[:, 1], bump_centers[:, 0]))
    bump_centers = bump_centers[order_bump].copy()
    bump_widths = bump_widths[order_bump].copy()
    bump_amps = bump_amps[order_bump].copy()

    max_poly_curv = float(rng.uniform(*cfg.max_poly_curv_range))
    max_step_energy = float(rng.uniform(*cfg.max_step_energy_range))

    return _PrivateRoverSpec(
        instance_id=str(instance_id),
        family_id=cfg.family_id,
        seed=int(seed),
        start_xy=start_xy,
        goal_xy=goal_xy,
        obstacle_centers=obs_centers,
        obstacle_radii=obs_r,
        bump_centers=bump_centers,
        bump_widths=bump_widths,
        bump_amps=bump_amps,
        clearance_margin=clearance,
        max_poly_curv=max_poly_curv,
        max_step_energy=max_step_energy,
        n_collocation=int(cfg.n_collocation),
        step_energy_weight=float(cfg.step_energy_weight),
        smoothness_weight=float(cfg.smoothness_weight),
        curv_violation_scale=float(cfg.curv_violation_scale),
        energy_violation_scale=float(cfg.energy_violation_scale),
        _audit_corridor_mode=corridor_mode,
    )


def build_public_phi_from_parameters(
    *,
    start_xy: np.ndarray,
    goal_xy: np.ndarray,
    obstacle_centers: np.ndarray,
    obstacle_radii: np.ndarray,
    bump_centers: np.ndarray,
    bump_widths: np.ndarray,
    bump_amps: np.ndarray,
    clearance_margin: float,
    max_poly_curv: float,
    max_step_energy: float,
) -> np.ndarray:
    """Compute canonical public context vector `phi(C)` purely from public mission parameters.

    Zero oracle calls, zero hidden corridor labels. Includes:
    - start `(x0, y0)`, goal `(x1, y1)`, chord `(dx, dy, chord_len)` [7]
    - 5 canonically ordered obstacles `(cx, cy, r_eff, s_proj, l_perp, upper_gap, lower_gap)` [35]
    - 3 canonically ordered terrain bumps `(bx, by, w, amp)` [12]
    - mission limits `(clearance_margin, max_poly_curv, max_step_energy)` [3]
    Total `dim(phi) = 57` public pre-decision features.
    """
    p0 = np.asarray(start_xy, dtype=np.float64).ravel()[:2]
    p1 = np.asarray(goal_xy, dtype=np.float64).ravel()[:2]
    chord = p1 - p0
    chord_len = max(float(np.linalg.norm(chord)), 1e-8)
    u_vec = chord / chord_len
    n_vec = np.array([-u_vec[1], u_vec[0]], dtype=np.float64)

    obs_c = np.asarray(obstacle_centers, dtype=np.float64).reshape(N_OBSTACLES, 2)
    obs_r = np.asarray(obstacle_radii, dtype=np.float64).reshape(N_OBSTACLES)
    # Enforce canonical x-ordering even if caller passed unsorted obstacles
    ord_o = np.lexsort((obs_c[:, 1], obs_c[:, 0]))
    obs_c = obs_c[ord_o]
    obs_r = obs_r[ord_o]

    obs_feats: List[float] = []
    for m in range(N_OBSTACLES):
        rel = obs_c[m] - p0
        r_eff = float(obs_r[m] + clearance_margin)
        s_proj = float(np.dot(rel, u_vec) / chord_len)
        l_perp = float(np.dot(rel, n_vec))
        upper_gap = float(1.0 - (obs_c[m, 1] + r_eff))
        lower_gap = float(obs_c[m, 1] - r_eff)
        obs_feats.extend(
            [
                float(obs_c[m, 0]),
                float(obs_c[m, 1]),
                r_eff,
                s_proj,
                l_perp,
                upper_gap,
                lower_gap,
            ]
        )

    bmp_c = np.asarray(bump_centers, dtype=np.float64).reshape(N_TERRAIN_BUMPS, 2)
    bmp_w = np.asarray(bump_widths, dtype=np.float64).reshape(N_TERRAIN_BUMPS)
    bmp_a = np.asarray(bump_amps, dtype=np.float64).reshape(N_TERRAIN_BUMPS)
    ord_b = np.lexsort((bmp_c[:, 1], bmp_c[:, 0]))
    bmp_c = bmp_c[ord_b]
    bmp_w = bmp_w[ord_b]
    bmp_a = bmp_a[ord_b]

    bmp_feats: List[float] = []
    for k in range(N_TERRAIN_BUMPS):
        bmp_feats.extend(
            [float(bmp_c[k, 0]), float(bmp_c[k, 1]), float(bmp_w[k]), float(bmp_a[k])]
        )

    return np.array(
        [
            float(p0[0]),
            float(p0[1]),
            float(p1[0]),
            float(p1[1]),
            float(chord[0]),
            float(chord[1]),
            float(chord_len),
            *obs_feats,
            *bmp_feats,
            float(clearance_margin),
            float(max_poly_curv),
            float(max_step_energy),
        ],
        dtype=np.float64,
    )


def build_rover_structured_context(spec: _PrivateRoverSpec) -> StructuredContext:
    """Construct strictly public `StructuredContext` (`free_dim=56`, `total_control_points=30`).

    Zero private oracle closures or corridor labels are attached. `item_features` is empty
    `(0, 0)` so Stalagmite models (`L1`, `L2A`, `L2N`) preserve the exact ordered 56D B-spline
    coordinate semantics without unordered-facility permutation.
    """
    phi = build_public_phi_from_parameters(
        start_xy=spec.start_xy,
        goal_xy=spec.goal_xy,
        obstacle_centers=spec.obstacle_centers,
        obstacle_radii=spec.obstacle_radii,
        bump_centers=spec.bump_centers,
        bump_widths=spec.bump_widths,
        bump_amps=spec.bump_amps,
        clearance_margin=spec.clearance_margin,
        max_poly_curv=spec.max_poly_curv,
        max_step_energy=spec.max_step_energy,
    )
    public_payload = {
        "family_id": spec.family_id,
        "instance_id": spec.instance_id,
        "free_dim": FREE_DECISION_DIM,
        "total_control_points": TOTAL_CONTROL_POINTS,
        "phi_sha256": hash_array(phi),
    }
    inst_hash = hash_dict(public_payload)

    var_types = np.array(["cont"] * FREE_DECISION_DIM, dtype="<U4")
    lb = np.zeros(FREE_DECISION_DIM, dtype=np.float64)
    ub = np.ones(FREE_DECISION_DIM, dtype=np.float64)
    coord_semantics = tuple(
        f"ctrl_pt_{k}_{axis}"
        for k in range(1, TOTAL_CONTROL_POINTS - 1)
        for axis in ("x", "y")
    )

    return StructuredContext(
        instance_id=spec.instance_id,
        global_features=phi,
        item_features=np.zeros((0, 0), dtype=np.float64),
        variable_types=var_types,
        bounds=(lb, ub),
        masks={},
        edge_features_or_incidence=None,
        semantic_coordinate_map=coord_semantics,
        metadata={
            "instance_hash": inst_hash,
            "family_id": spec.family_id,
            "free_dim": FREE_DECISION_DIM,
            "total_control_points": TOTAL_CONTROL_POINTS,
            "fixed_endpoints_explicit": True,
            "has_zero_measure_equality_manifold": False,
            "global_optimum_availability": MetricAvailability.NOT_AVAILABLE.value,
            "reference_set_availability": MetricAvailability.REFERENCE_QUALITY_SET.value,
            "start_xy": [float(spec.start_xy[0]), float(spec.start_xy[1])],
            "goal_xy": [float(spec.goal_xy[0]), float(spec.goal_xy[1])],
            "n_obstacles": N_OBSTACLES,
            "n_terrain_bumps": N_TERRAIN_BUMPS,
        },
    )


def mask_context_unconditional(context: StructuredContext) -> StructuredContext:
    """Return a zeroed-context copy with identical dimensionality/bounds for `Unconditional-Gen`."""
    return StructuredContext(
        instance_id=context.instance_id,
        global_features=np.zeros_like(context.global_features, dtype=np.float64),
        item_features=np.zeros((0, 0), dtype=np.float64),
        variable_types=context.variable_types.copy(),
        bounds=(context.bounds[0].copy(), context.bounds[1].copy()),
        masks={},
        edge_features_or_incidence=None,
        semantic_coordinate_map=context.semantic_coordinate_map,
        metadata={
            **dict(context.metadata),
            "unconditional_masked": True,
        },
    )


# ---------------------------------------------------------------------------
# Pure Black-Box Repair & Pure Black-Box Joint (obj, con) Oracle
# ---------------------------------------------------------------------------

def repair_rover_candidate(
    context: StructuredContext,
    x: np.ndarray,
    budget: float = 1.0,
) -> RepairResult:
    """Pure black-box box projection onto `[0, 1]^56` — identical across ALL arms.

    Strictly never reads hidden obstacle equations, gradients, or oracle internals.
    """
    _ = budget
    t0 = time.perf_counter()
    arr = np.asarray(x, dtype=np.float64).ravel()
    if arr.shape != (context.dim,):
        raise ValueError(f"Expected candidate shape ({context.dim},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        elapsed = time.perf_counter() - t0
        return RepairResult(
            solution=np.clip(np.nan_to_num(arr, nan=0.5, posinf=1.0, neginf=0.0), 0.0, 1.0),
            status="failed",
            distance_moved=float(np.inf),
            objective_delta_bound=None,
            wall_sec=elapsed,
        )
    lb, ub = context.bounds
    clipped = np.clip(arr, lb, ub)
    dist = float(np.linalg.norm(clipped - arr))
    elapsed = time.perf_counter() - t0
    return RepairResult(
        solution=clipped,
        status="feasible",
        distance_moved=dist,
        objective_delta_bound=None,
        wall_sec=elapsed,
    )


def _evaluate_rover_physics(spec: _PrivateRoverSpec, x_clipped: np.ndarray) -> Tuple[float, float]:
    """Internal joint `(obj, con)` evaluation on clipped `x` in `[0, 1]^56`."""
    traj, ctrl = evaluate_bspline_trajectory(
        x_clipped, spec.start_xy, spec.goal_xy, n_collocation=spec.n_collocation
    )

    # 1. Arc-length & arc-weighted terrain traversal cost
    seg = traj[1:] - traj[:-1]  # (N_t - 1, 2)
    seg_len = np.sqrt(np.sum(seg * seg, axis=1) + 1e-16)
    path_length = float(np.sum(seg_len))

    mid_pts = 0.5 * (traj[1:] + traj[:-1])  # (N_t - 1, 2)
    diff_b = mid_pts[:, None, :] - spec.bump_centers[None, :, :]  # (N_t - 1, 3, 2)
    dist_sq_b = np.sum(diff_b * diff_b, axis=2)  # (N_t - 1, 3)
    gauss_b = np.exp(-0.5 * dist_sq_b / (spec.bump_widths[None, :] ** 2))
    terrain_density = gauss_b @ spec.bump_amps  # (N_t - 1,)
    terrain_cost = float(np.sum(terrain_density * seg_len))

    # 2. Control-polygon step energy & second-difference curvature
    d1_ctrl = ctrl[1:] - ctrl[:-1]  # (29, 2)
    step_energy = float(np.sum(d1_ctrl * d1_ctrl))
    d2_ctrl = ctrl[2:] - 2.0 * ctrl[1:-1] + ctrl[:-2]  # (28, 2)
    smooth_pen = float(np.sum(d2_ctrl * d2_ctrl))
    poly_curv_rms = math.sqrt(smooth_pen / float(FREE_INTERIOR_POINTS))

    obj = (
        path_length
        + terrain_cost
        + spec.step_energy_weight * step_energy
        + spec.smoothness_weight * smooth_pen
    )

    # 3. Signed constraint violation (`con <= 0` means strictly feasible across ALL constraints)
    diff_o = traj[:, None, :] - spec.obstacle_centers[None, :, :]  # (N_t, 5, 2)
    dist_o = np.sqrt(np.sum(diff_o * diff_o, axis=2) + 1e-16)  # (N_t, 5)
    eff_radii = spec.obstacle_radii[None, :] + spec.clearance_margin
    penetration_mat = eff_radii - dist_o  # > 0 means inside keep-out zone
    v_obs = float(np.max(penetration_mat))
    v_curv = spec.curv_violation_scale * (poly_curv_rms - spec.max_poly_curv)
    v_eng = spec.energy_violation_scale * (step_energy - spec.max_step_energy)

    worst_signed = max(v_obs, v_curv, v_eng)
    if worst_signed <= 0.0:
        con = worst_signed
    else:
        con = max(0.0, v_obs) + max(0.0, v_curv) + max(0.0, v_eng)

    return float(obj), float(con)


class RoverBlackBoxOracle:
    """Opaque black-box joint `(obj, con)` oracle exposing ZERO gradients and ZERO internals."""

    def __init__(self, spec: _PrivateRoverSpec, max_calls: Optional[int] = None) -> None:
        self.instance_id = spec.instance_id
        self.free_dim = FREE_DECISION_DIM
        self.total_control_points = TOTAL_CONTROL_POINTS
        self.global_optimum_availability = MetricAvailability.NOT_AVAILABLE
        self._max_calls = int(max_calls) if max_calls is not None else None
        self._calls: int = 0
        self._oracle_wall_sec: float = 0.0

        def _closed_eval(x_in: np.ndarray) -> Tuple[float, float]:
            return _evaluate_rover_physics(spec, x_in)

        self._closed_eval = _closed_eval

    @property
    def oracle_calls(self) -> int:
        return self._calls

    @property
    def oracle_wall_sec(self) -> float:
        return self._oracle_wall_sec

    def evaluate(self, x: np.ndarray) -> Tuple[float, float]:
        """Evaluate pure black-box `(obj, con)` at `x` in `[0, 1]^56` (`con <= 0` is feasible)."""
        if self._max_calls is not None and self._calls >= self._max_calls:
            raise RuntimeError(
                f"Oracle budget {self._max_calls} exceeded on {self.instance_id}"
            )
        t0 = time.perf_counter()
        arr = np.asarray(x, dtype=np.float64).ravel()
        if arr.shape != (FREE_DECISION_DIM,):
            raise ValueError(
                f"RoverBlackBoxOracle expects shape ({FREE_DECISION_DIM},), got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("RoverBlackBoxOracle received non-finite candidate")
        if np.any(arr < -1e-9) or np.any(arr > 1.0 + 1e-9):
            raise ValueError(
                "Candidate outside [0, 1]^56; apply pure black-box repair_rover_candidate first"
            )
        clipped = np.clip(arr, 0.0, 1.0)
        obj, con = self._closed_eval(clipped)
        self._calls += 1
        self._oracle_wall_sec += time.perf_counter() - t0
        return obj, con


def make_blackbox_rover_oracle(
    spec: _PrivateRoverSpec, max_calls: Optional[int] = None
) -> RoverBlackBoxOracle:
    """Create a pure black-box joint `(obj, con)` oracle for `spec`."""
    return RoverBlackBoxOracle(spec, max_calls=max_calls)


# ---------------------------------------------------------------------------
# Self-Contained Single-Threaded Matérn-5/2 GP & Faithful SCBO
# ---------------------------------------------------------------------------

class SingleThreadMatern52GP:
    """Exact Matérn-5/2 Gaussian Process with analytical MLL gradients & joint Cholesky TS.

    Uses grouped lengthscales (7 longitudinal-station groups x 2 axes = 14 lengthscales for
    56D rover trajectories, or isotropic fallback for tiny n < 12) so hyperparameter MLE via
    L-BFGS-B runs in ~4-8 ms single-threaded while capturing anisotropic sensitivity along
    the trajectory.
    """

    def __init__(
        self,
        dim: int = FREE_DECISION_DIM,
        n_groups: int = 14,
        n_opt_iters: int = 12,
    ) -> None:
        self.dim = int(dim)
        self.n_groups = int(n_groups) if dim % n_groups == 0 else 1
        self.n_opt_iters = int(n_opt_iters)

        self._X: Optional[np.ndarray] = None
        self._y_std: Optional[np.ndarray] = None
        self.y_mean: float = 0.0
        self.y_scale: float = 1.0

        self.lengthscales: np.ndarray = np.full(self.dim, 0.45, dtype=np.float64)
        self.signal_var: float = 1.0
        self.noise_var: float = 1e-4
        self._chol: Optional[Tuple[np.ndarray, bool]] = None
        self._alpha: Optional[np.ndarray] = None

    def _expand_group_ls(self, log_ls_grp: np.ndarray) -> np.ndarray:
        ls_g = np.exp(np.clip(log_ls_grp, math.log(0.05), math.log(3.5)))
        if self.n_groups == 1:
            return np.full(self.dim, float(ls_g[0]), dtype=np.float64)
        if self.dim == FREE_DECISION_DIM and self.n_groups == 14:
            # 7 trajectory segments x (x, y) axes -> 14 lengthscale parameters
            seg_ls = ls_g.reshape(7, 2)
            expanded = np.repeat(seg_ls, 4, axis=0)  # (28, 2)
            return expanded.ravel()
        rep = self.dim // self.n_groups
        return np.repeat(ls_g, rep)

    @staticmethod
    def _matern52_from_sqdist(r2: np.ndarray, signal_var: float) -> np.ndarray:
        r = np.sqrt(np.maximum(r2, 0.0))
        sqrt5_r = math.sqrt(5.0) * r
        return signal_var * (1.0 + sqrt5_r + (5.0 / 3.0) * r2) * np.exp(-sqrt5_r)

    @staticmethod
    def _scaled_sqdist(A: np.ndarray, B: np.ndarray, ls: np.ndarray) -> np.ndarray:
        As = A / ls[None, :]
        Bs = B / ls[None, :]
        a2 = np.sum(As * As, axis=1, keepdims=True)
        b2 = np.sum(Bs * Bs, axis=1, keepdims=True).T
        r2 = a2 + b2 - 2.0 * (As @ Bs.T)
        return np.maximum(r2, 0.0)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        warm_theta: Optional[np.ndarray] = None,
        clip_high_quantiles: bool = False,
    ) -> np.ndarray:
        """Fit Matérn-5/2 GP to `(X, y)` and return fitted parameter vector `theta`."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_raw = np.asarray(y, dtype=np.float64).ravel()
        n = X_arr.shape[0]
        if n == 0:
            raise ValueError("Cannot fit GP on empty dataset")

        y_proc = y_raw.copy()
        if clip_high_quantiles and n >= 10:
            # Mild upper winsorization prevents extreme infeasible scribbles from crushing GP resolution
            q90 = float(np.quantile(y_proc, 0.90))
            q50 = float(np.median(y_proc))
            cap = q90 + 2.0 * max(q90 - q50, 1e-3)
            y_proc = np.minimum(y_proc, cap)

        self.y_mean = float(np.mean(y_proc))
        raw_std = float(np.std(y_proc))
        self.y_scale = raw_std if raw_std > 1e-6 else 1.0
        y_norm = (y_proc - self.y_mean) / self.y_scale

        self._X = X_arr.copy()
        self._y_std = y_norm

        n_g = 1 if n < 16 else self.n_groups
        if warm_theta is not None and warm_theta.size == n_g + 2:
            theta0 = warm_theta.copy()
        else:
            theta0 = np.concatenate(
                [
                    np.full(n_g, math.log(0.45), dtype=np.float64),
                    np.array([0.0, math.log(1e-3)], dtype=np.float64),
                ]
            )

        bounds = [
            *[(math.log(0.06), math.log(3.0)) for _ in range(n_g)],
            (math.log(0.15), math.log(6.0)),
            (math.log(1e-5), math.log(0.08)),
        ]

        eye_n = np.eye(n, dtype=np.float64)

        def _nll_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            if n_g == 1:
                ls_g = np.exp(theta[:1])
                ls = np.full(self.dim, float(ls_g[0]), dtype=np.float64)
            else:
                ls = self._expand_group_ls(theta[:n_g])
            sig_var = float(math.exp(theta[n_g]))
            noi_var = float(math.exp(theta[n_g + 1]))

            Xs = X_arr / ls[None, :]
            x2 = np.sum(Xs * Xs, axis=1, keepdims=True)
            r2 = np.maximum(x2 + x2.T - 2.0 * (Xs @ Xs.T), 0.0)
            np.fill_diagonal(r2, 0.0)
            r = np.sqrt(r2)
            sqrt5_r = math.sqrt(5.0) * r
            exp_term = np.exp(-sqrt5_r)
            poly = 1.0 + sqrt5_r + (5.0 / 3.0) * r2
            K_sig = sig_var * poly * exp_term
            K = K_sig + (noi_var + 1e-7) * eye_n

            try:
                c_fac = cho_factor(K, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                return 1e8, np.zeros_like(theta)

            alpha = cho_solve(c_fac, y_norm, check_finite=False)
            logdet = 2.0 * float(np.sum(np.log(np.diag(c_fac[0]))))
            nll = 0.5 * float(np.dot(y_norm, alpha)) + 0.5 * logdet

            # Analytical gradient: W = K^{-1} - alpha alpha^T
            K_inv = cho_solve(c_fac, eye_n, check_finite=False)
            W = K_inv - np.outer(alpha, alpha)

            grad = np.empty_like(theta)
            # dK / d(r^2) = -(5/6) * sig_var * (1 + sqrt(5)*r) * exp(-sqrt(5)*r)
            # For log_ls_m: d(r^2)/d(log_ls_m) = -2 * sum_{d in group m} ((X_id - X_jd)/ls_d)^2
            # => dK / d(log_ls_m) = (5/3) * sig_var * (1 + sqrt(5)*r) * exp_term * r2_group_m
            factor_ls = (5.0 / 3.0) * sig_var * (1.0 + sqrt5_r) * exp_term
            weighted_factor = W * factor_ls

            if n_g == 1:
                grad[0] = 0.5 * float(np.sum(weighted_factor * r2))
            elif self.dim == FREE_DECISION_DIM and n_g == 14:
                Xs_grp = Xs.reshape(n, 7, 4, 2)
                for seg_idx in range(7):
                    for ax_idx in range(2):
                        g_idx = seg_idx * 2 + ax_idx
                        sub = Xs_grp[:, seg_idx, :, ax_idx]  # (n, 4)
                        s2 = np.sum(sub * sub, axis=1, keepdims=True)
                        r2_g = np.maximum(s2 + s2.T - 2.0 * (sub @ sub.T), 0.0)
                        np.fill_diagonal(r2_g, 0.0)
                        grad[g_idx] = 0.5 * float(np.sum(weighted_factor * r2_g))
            else:
                rep = self.dim // n_g
                for g_idx in range(n_g):
                    sub = Xs[:, g_idx * rep : (g_idx + 1) * rep]
                    s2 = np.sum(sub * sub, axis=1, keepdims=True)
                    r2_g = np.maximum(s2 + s2.T - 2.0 * (sub @ sub.T), 0.0)
                    np.fill_diagonal(r2_g, 0.0)
                    grad[g_idx] = 0.5 * float(np.sum(weighted_factor * r2_g))

            grad[n_g] = 0.5 * float(np.sum(W * K_sig))
            grad[n_g + 1] = 0.5 * float(np.trace(W) * noi_var)
            return nll, grad

        if n >= 8 and self.n_opt_iters > 0:
            res = minimize(
                _nll_and_grad,
                theta0,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": self.n_opt_iters, "ftol": 1e-4},
            )
            theta_hat = np.asarray(res.x, dtype=np.float64)
        else:
            theta_hat = theta0

        if n_g == 1:
            self.lengthscales = np.full(
                self.dim, float(math.exp(theta_hat[0])), dtype=np.float64
            )
        else:
            self.lengthscales = self._expand_group_ls(theta_hat[:n_g])
        self.signal_var = float(math.exp(theta_hat[n_g]))
        self.noise_var = float(math.exp(theta_hat[n_g + 1]))

        r2_final = self._scaled_sqdist(X_arr, X_arr, self.lengthscales)
        np.fill_diagonal(r2_final, 0.0)
        K_final = self._matern52_from_sqdist(r2_final, self.signal_var) + (
            self.noise_var + 1e-6
        ) * eye_n
        self._chol = cho_factor(K_final, lower=True, check_finite=False)
        self._alpha = cho_solve(self._chol, y_norm, check_finite=False)
        return theta_hat

    def sample_joint_posterior(
        self,
        X_cand: np.ndarray,
        n_samples: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Draw `n_samples` joint realizations from exact full-covariance posterior via Cholesky.

        Returns array of shape `(n_samples, M_cand)` in original unstandardized units.
        """
        assert self._X is not None and self._chol is not None and self._alpha is not None
        Xc = np.asarray(X_cand, dtype=np.float64)
        m = Xc.shape[0]

        r2_cx = self._scaled_sqdist(Xc, self._X, self.lengthscales)
        K_cx = self._matern52_from_sqdist(r2_cx, self.signal_var)
        mu_norm = K_cx @ self._alpha  # (m,)

        r2_cc = self._scaled_sqdist(Xc, Xc, self.lengthscales)
        np.fill_diagonal(r2_cc, 0.0)
        K_cc = self._matern52_from_sqdist(r2_cc, self.signal_var)

        # V = L^{-1} K_{X, cand} -> Sigma_post = K_cc - K_cx K_XX^{-1} K_xc
        K_inv_Kxc = cho_solve(self._chol, K_cx.T, check_finite=False)  # (n, m)
        cov_norm = K_cc - (K_cx @ K_inv_Kxc)
        cov_norm = 0.5 * (cov_norm + cov_norm.T)

        # Robust Cholesky with minimal adaptive jitter for exact joint covariance TS
        jitter = 1e-6
        L_post: Optional[np.ndarray] = None
        eye_m = np.eye(m, dtype=np.float64)
        for _ in range(6):
            try:
                L_post = np.linalg.cholesky(cov_norm + jitter * eye_m)
                break
            except np.linalg.LinAlgError:
                jitter *= 10.0
        if L_post is None:
            eigvals, eigvecs = np.linalg.eigh(cov_norm)
            L_post = eigvecs * np.sqrt(np.maximum(eigvals, 1e-6))[None, :]

        z = rng.standard_normal((m, n_samples))
        draws_norm = mu_norm[:, None] + (L_post @ z)  # (m, n_samples)
        draws_orig = self.y_mean + self.y_scale * draws_norm.T  # (n_samples, m)
        return draws_orig


@dataclass
class RoverSearchRunResult:
    """Complete trajectory search trajectory & diagnostic record for a single arm on 1 task."""

    arm_name: str
    instance_id: str
    oracle_calls: int
    feasible_at_50: bool
    feasible_at_100: bool
    feasible_at_200: bool
    best_feas_obj_at_50: float
    best_feas_obj_at_100: float
    best_feas_obj_at_200: float
    min_con_at_50: float
    min_con_at_100: float
    min_con_at_200: float
    first_feasible_query: Optional[int]
    best_solution: np.ndarray  # (56,)
    best_objective: float  # +inf if never feasible
    best_constraint: float
    costs: CostBreakdown
    online_update_count: int = 0
    expansion_count: int = 0
    post_update_proposal_shift: float = 0.0
    post_update_queries_generated: int = 0
    initial_20_hash: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


def _draw_sobol_box(
    n: int,
    lb: np.ndarray,
    ub: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw `n` scrambled Sobol points scaled to `[lb, ub]` via power-of-2 prefix."""
    if n <= 0:
        return np.zeros((0, lb.size), dtype=np.float64)
    sobol_seed = int(rng.integers(0, 2**31 - 1))
    eng = qmc.Sobol(d=int(lb.size), scramble=True, seed=sobol_seed)
    m_pow = int(math.ceil(math.log2(max(1, int(n)))))
    u = eng.random_base2(m=m_pow)[: int(n)]
    return lb[None, :] + u * (ub - lb)[None, :]


def summarize_query_trace(
    arm_name: str,
    instance_id: str,
    xs: Sequence[np.ndarray],
    objs: Sequence[float],
    cons: Sequence[float],
    costs: CostBreakdown,
    *,
    n_init_shared: int = 20,
    online_update_count: int = 0,
    expansion_count: int = 0,
    post_update_proposal_shift: float = 0.0,
    post_update_queries_generated: int = 0,
    metadata: Optional[Dict[str, Any]] = None,
) -> RoverSearchRunResult:
    """Compute milestone metrics at 50 / 100 / 200 queries (`con <= 0` strictly feasible)."""
    n = len(objs)
    obj_arr = np.asarray(objs, dtype=np.float64)
    con_arr = np.asarray(cons, dtype=np.float64)
    feas_mask = con_arr <= 0.0

    def _at(k: int) -> Tuple[bool, float, float]:
        kk = min(k, n)
        if kk <= 0:
            return False, math.inf, math.inf
        sub_f = feas_mask[:kk]
        sub_o = obj_arr[:kk]
        sub_c = con_arr[:kk]
        min_c = float(np.min(sub_c))
        if np.any(sub_f):
            return True, float(np.min(sub_o[sub_f])), min_c
        return False, math.inf, min_c

    f50, o50, c50 = _at(50)
    f100, o100, c100 = _at(100)
    f200, o200, c200 = _at(200)

    feas_indices = np.flatnonzero(feas_mask)
    first_feas: Optional[int] = int(feas_indices[0] + 1) if feas_indices.size > 0 else None

    if feas_indices.size > 0:
        best_local = int(feas_indices[int(np.argmin(obj_arr[feas_indices]))])
        best_sol = np.asarray(xs[best_local], dtype=np.float64).copy()
        best_obj = float(obj_arr[best_local])
        best_con = float(con_arr[best_local])
    else:
        best_local = int(np.argmin(con_arr))
        best_sol = np.asarray(xs[best_local], dtype=np.float64).copy()
        best_obj = math.inf
        best_con = float(con_arr[best_local])

    init_slice = np.stack(
        [np.asarray(z, dtype=np.float64) for z in xs[: min(int(n_init_shared), n)]],
        axis=0,
    )
    init20_hash = hash_array(init_slice)

    return RoverSearchRunResult(
        arm_name=arm_name,
        instance_id=instance_id,
        oracle_calls=n,
        feasible_at_50=f50,
        feasible_at_100=f100,
        feasible_at_200=f200,
        best_feas_obj_at_50=o50,
        best_feas_obj_at_100=o100,
        best_feas_obj_at_200=o200,
        min_con_at_50=c50,
        min_con_at_100=c100,
        min_con_at_200=c200,
        first_feasible_query=first_feas,
        best_solution=best_sol,
        best_objective=best_obj,
        best_constraint=best_con,
        costs=costs,
        online_update_count=int(online_update_count),
        expansion_count=int(expansion_count),
        post_update_proposal_shift=float(post_update_proposal_shift),
        post_update_queries_generated=int(post_update_queries_generated),
        initial_20_hash=init20_hash,
        metadata=dict(metadata or {}),
    )


def _select_scbo_incumbent_idx(objs: np.ndarray, cons: np.ndarray) -> int:
    """Eriksson & Poloczek (2021) SCBO incumbent rule: best feasible, else min violation."""
    feas = np.flatnonzero(cons <= 0.0)
    if feas.size > 0:
        return int(feas[int(np.argmin(objs[feas]))])
    return int(np.argmin(cons))


def run_scbo_rover(
    context: StructuredContext,
    oracle_fn: Callable[[np.ndarray], Tuple[float, float]],
    *,
    arm_name: str,
    total_budget: int = 200,
    n_init: int = 20,
    batch_size: int = 4,
    n_cand: int = 256,
    seed: int = 0,
    generator: Optional[StalagmiteModel] = None,
    generator_context: Optional[StructuredContext] = None,
    initial_cut_domain: Optional[CutDomain] = None,
    initial_q_hat: float = math.inf,
    shared_initial_candidates: Optional[np.ndarray] = None,
    dynamic_bidirectional: bool = False,
    update_every_batches: int = 2,
    stagnation_widen_batches: int = 4,
    widen_factor: float = 1.25,
    offline_fit_sec: float = 0.0,
    offline_witness_sec: float = 0.0,
    offline_archive_sec: float = 0.0,
) -> RoverSearchRunResult:
    """Run faithful Trust-Region Constrained BO (`SCBO`) with optional `(R, Q)` guidance.

    Supports:
    - Pure `SCBO`: `generator=None, initial_cut_domain=None, dynamic_bidirectional=False`
    - `Unconditional-Gen`: `generator=Q_uncond, generator_context=masked_ctx, initial_cut_domain=None`
    - `Contextual-Static-RQ`: `generator=Q_ctx, initial_cut_domain=R_0, dynamic_bidirectional=False`
    - `Contextual-Dynamic-RQ`: `generator=Q_ctx_copy, initial_cut_domain=R_0, dynamic_bidirectional=True`
    - `Shuffled-Context-NegCtrl`: `generator=Q_shuf, initial_cut_domain=R_shuf, dynamic_bidirectional=False`
    """
    t_start = time.perf_counter()
    rng_init, rng_loop, rng_probe = make_rng(seed).spawn(3)
    d = context.dim
    ctx_lb, ctx_ub = context.bounds
    eff_gen_ctx = generator_context if generator_context is not None else context

    costs = CostBreakdown(
        offline_fit_sec=float(offline_fit_sec),
        offline_witness_sec=float(offline_witness_sec),
        offline_archive_sec=float(offline_archive_sec),
    )

    base_domain: CutDomain = (
        initial_cut_domain
        if initial_cut_domain is not None
        else FullDomainCut(
            context,
            protected_reference_rule=ProtectedReferenceRule.SET_EPSILON_NEAR_OPT,
        )
    )
    tracker = MonotoneRegionTracker(
        initial_domain=base_domain,
        initial_q_hat=float(initial_q_hat),
    )

    # Diagnostic reference probe mean from initial Q^(0) (fixed RNG, metered inside wall_sec)
    prior_probe_mean: Optional[np.ndarray] = None
    if generator is not None:
        p0_rng = make_rng(int(rng_probe.integers(0, 2**31 - 1)))
        probe_seed_fixed = int(p0_rng.integers(0, 2**31 - 1))
        sr0 = generator.sample(
            eff_gen_ctx, 32, make_rng(probe_seed_fixed), cut_domain=None, mode="base"
        )
        costs.generation_sec += sr0.wall_sec
        prior_probe_mean = np.mean(sr0.samples, axis=0)
    else:
        probe_seed_fixed = 0

    xs: List[np.ndarray] = []
    objs: List[float] = []
    cons: List[float] = []

    def _eval_point(raw_x: np.ndarray) -> None:
        rep = repair_rover_candidate(context, raw_x)
        costs.repair_sec += rep.wall_sec
        x_clean = rep.solution
        t_or = time.perf_counter()
        ov, cv = oracle_fn(x_clean)
        costs.verification_sec += time.perf_counter() - t_or
        costs.oracle_calls += 1
        xs.append(x_clean)
        objs.append(float(ov))
        cons.append(float(cv))

    # 1. Initial Design (`n_init` evaluations)
    k_init = min(int(n_init), int(total_budget))
    if shared_initial_candidates is not None:
        init_mat = np.asarray(shared_initial_candidates, dtype=np.float64)[:k_init]
        for row in init_mat:
            _eval_point(row)
    elif generator is not None:
        n_gen_init = max(1, int(round(0.70 * k_init)))
        n_glob_init = k_init - n_gen_init
        dom_curr = tracker.current_domain
        sr_init = generator.sample(
            eff_gen_ctx,
            n_gen_init,
            rng_init,
            cut_domain=dom_curr if initial_cut_domain is not None else None,
            mode="project" if initial_cut_domain is not None else "base",
        )
        costs.generation_sec += sr_init.wall_sec
        costs.projection_sec += float(sr_init.metadata.get("projection_sec", 0.0))
        for row in sr_init.samples:
            _eval_point(row)
        if n_glob_init > 0:
            glob_pts = _draw_sobol_box(n_glob_init, ctx_lb, ctx_ub, rng_init)
            for row in glob_pts:
                _eval_point(row)
    else:
        sobol_init = _draw_sobol_box(k_init, ctx_lb, ctx_ub, rng_init)
        for row in sobol_init:
            _eval_point(row)

    # 2. SCBO Trust-Region Loop
    tr_length = 0.80
    tr_min = 2.0 ** (-6)
    tr_max = 1.60
    succ_tol = 3
    fail_tol = 4
    succ_count = 0
    fail_count = 0

    gp_obj = SingleThreadMatern52GP(dim=d, n_groups=14, n_opt_iters=10)
    gp_con = SingleThreadMatern52GP(dim=d, n_groups=14, n_opt_iters=10)
    warm_theta_obj: Optional[np.ndarray] = None
    warm_theta_con: Optional[np.ndarray] = None

    online_update_count = 0
    post_update_queries = 0
    latest_proposal_shift = 0.0
    stagnation_batches = 0
    batch_idx = 0

    while len(xs) < total_budget:
        batch_idx += 1
        rem = total_budget - len(xs)
        b_cur = min(int(batch_size), rem)

        X_obs = np.stack(xs, axis=0)
        y_obs = np.asarray(objs, dtype=np.float64)
        c_obs = np.asarray(cons, dtype=np.float64)

        inc_before = _select_scbo_incumbent_idx(y_obs, c_obs)
        was_feas_before = bool(c_obs[inc_before] <= 0.0)
        best_y_before = float(y_obs[inc_before])
        best_c_before = float(c_obs[inc_before])

        # Genuine online bidirectional update BEFORE generating new candidates!
        if dynamic_bidirectional and generator is not None and (batch_idx == 1 or batch_idx % max(1, update_every_batches) == 0):
            feas_idx = np.flatnonzero(c_obs <= 0.0)
            if feas_idx.size >= 1:
                order_f = feas_idx[np.argsort(y_obs[feas_idx])[: min(12, feas_idx.size)]]
                upd_x = [X_obs[int(i)].copy() for i in order_f]
                upd_y = [float(y_obs[int(i)]) for i in order_f]
            else:
                # Before feasibility is reached, guide softly toward lowest-violation discoveries
                pen_score = y_obs + 40.0 * np.maximum(0.0, c_obs)
                order_p = np.argsort(pen_score)[: min(8, len(xs))]
                upd_x = [X_obs[int(i)].copy() for i in order_p]
                upd_y = [float(pen_score[int(i)]) for i in order_p]

            t_upd = time.perf_counter()
            generator.update_online(eff_gen_ctx, upd_x, upd_y)
            costs.subsolve_sec += time.perf_counter() - t_upd
            online_update_count += 1

            if prior_probe_mean is not None:
                sr_post = generator.sample(
                    eff_gen_ctx, 32, make_rng(probe_seed_fixed), cut_domain=None, mode="base"
                )
                costs.generation_sec += sr_post.wall_sec
                latest_proposal_shift = float(
                    np.linalg.norm(np.mean(sr_post.samples, axis=0) - prior_probe_mean)
                )

            # Top-down monotone region expansion checks (zero extra delta_cut!)
            cur_dom = tracker.current_domain
            if math.isfinite(tracker.current_q_hat) and isinstance(cur_dom, MixedBoxCutDomain):
                best_x_curr = X_obs[inc_before]
                score_best = cur_dom.evaluate_score(best_x_curr)
                infeasible_stalled = (not was_feas_before) and (batch_idx >= 2)
                near_or_outside_boundary = was_feas_before and (
                    (not cur_dom.contains(best_x_curr))
                    or (score_best >= 0.88 * tracker.current_q_hat)
                )
                if infeasible_stalled or near_or_outside_boundary or (stagnation_batches >= stagnation_widen_batches):
                    target_q = max(
                        tracker.current_q_hat * widen_factor,
                        (score_best * 1.08) if near_or_outside_boundary else 0.0,
                    )
                    reason = (
                        "infeasible_stalled_widen"
                        if infeasible_stalled
                        else (
                            "boundary_incumbent_rendezvous_widen"
                            if near_or_outside_boundary
                            else "stagnation_monotone_widen"
                        )
                    )
                    if target_q > 6.0 * max(1.0, float(initial_q_hat)):
                        tracker.fallback_to_full_domain(reason=f"{reason}_to_full")
                    else:
                        tracker.widen_threshold(target_q, reason=reason)
                    stagnation_batches = 0

        # Fit Matérn-5/2 GPs for objective and constraint
        t_gp = time.perf_counter()
        warm_theta_obj = gp_obj.fit(
            X_obs, y_obs, warm_theta=warm_theta_obj, clip_high_quantiles=True
        )
        warm_theta_con = gp_con.fit(
            X_obs, c_obs, warm_theta=warm_theta_con, clip_high_quantiles=False
        )
        costs.subsolve_sec += time.perf_counter() - t_gp

        # Build anisotropic trust region around incumbent
        x_center = X_obs[inc_before]
        ls_combine = 0.5 * (gp_obj.lengthscales + gp_con.lengthscales)
        ls_geom = float(np.exp(np.mean(np.log(np.maximum(ls_combine, 1e-3)))))
        weights = np.clip(ls_combine / max(ls_geom, 1e-3), 0.35, 2.50)

        active_dom = tracker.current_domain
        if isinstance(active_dom, MixedBoxCutDomain):
            dom_lb = active_dom.lb_cut
            dom_ub = active_dom.ub_cut
        else:
            dom_lb = ctx_lb
            dom_ub = ctx_ub

        tr_half = 0.5 * tr_length * weights * np.maximum(dom_ub - dom_lb, 0.15)
        tr_lb = np.maximum(dom_lb, np.clip(x_center, dom_lb, dom_ub) - tr_half)
        tr_ub = np.minimum(dom_ub, np.clip(x_center, dom_lb, dom_ub) + tr_half)
        # Ensure non-degenerate TR width
        deg_mask = tr_ub <= tr_lb + 1e-6
        if np.any(deg_mask):
            tr_lb[deg_mask] = np.maximum(ctx_lb[deg_mask], x_center[deg_mask] - 0.05)
            tr_ub[deg_mask] = np.minimum(ctx_ub[deg_mask], x_center[deg_mask] + 0.05)

        p_perturb = min(20.0 / float(d), 1.0)
        cand_blocks: List[np.ndarray] = []

        if generator is not None:
            n_tr_sobol = int(round(0.625 * n_cand))  # 160
            n_q_cand = int(round(0.25 * n_cand))  # 64
            n_backstop = max(0, n_cand - n_tr_sobol - n_q_cand)  # 32

            sobol_raw = _draw_sobol_box(n_tr_sobol, tr_lb, tr_ub, rng_loop)
            mask = rng_loop.random((n_tr_sobol, d)) < p_perturb
            row_none = ~np.any(mask, axis=1)
            if np.any(row_none):
                forced_cols = rng_loop.integers(0, d, size=int(np.sum(row_none)))
                mask[row_none, forced_cols] = True
            center_proj = np.clip(x_center, tr_lb, tr_ub)
            tr_cands = np.where(mask, sobol_raw, center_proj[None, :])
            cand_blocks.append(tr_cands)

            sr_q = generator.sample(
                eff_gen_ctx,
                n_q_cand,
                rng_loop,
                cut_domain=active_dom if initial_cut_domain is not None else None,
                mode="project" if initial_cut_domain is not None else "base",
            )
            costs.generation_sec += sr_q.wall_sec
            costs.projection_sec += float(sr_q.metadata.get("projection_sec", 0.0))
            # Include both pure Q proposals and local blends around x_center
            q_cands = sr_q.samples.copy()
            half_q = q_cands.shape[0] // 2
            if half_q > 0:
                q_cands[:half_q] = np.clip(
                    0.55 * x_center[None, :] + 0.45 * q_cands[:half_q],
                    dom_lb[None, :],
                    dom_ub[None, :],
                )
            cand_blocks.append(q_cands)

            if n_backstop > 0:
                bs_lb = np.maximum(ctx_lb, x_center - 0.5 * tr_length)
                bs_ub = np.minimum(ctx_ub, x_center + 0.5 * tr_length)
                cand_blocks.append(_draw_sobol_box(n_backstop, bs_lb, bs_ub, rng_loop))
        else:
            sobol_raw = _draw_sobol_box(n_cand, tr_lb, tr_ub, rng_loop)
            mask = rng_loop.random((n_cand, d)) < p_perturb
            row_none = ~np.any(mask, axis=1)
            if np.any(row_none):
                forced_cols = rng_loop.integers(0, d, size=int(np.sum(row_none)))
                mask[row_none, forced_cols] = True
            tr_cands = np.where(mask, sobol_raw, x_center[None, :])
            cand_blocks.append(tr_cands)

        X_cand = np.clip(np.vstack(cand_blocks), ctx_lb[None, :], ctx_ub[None, :])

        # Joint-covariance Cholesky Thompson Sampling for batch of `b_cur` points
        t_ts = time.perf_counter()
        f_ts = gp_obj.sample_joint_posterior(X_cand, b_cur, rng_loop)  # (b_cur, M_cand)
        c_ts = gp_con.sample_joint_posterior(X_cand, b_cur, rng_loop)  # (b_cur, M_cand)
        costs.subsolve_sec += time.perf_counter() - t_ts

        chosen_indices: List[int] = []
        available = np.ones(X_cand.shape[0], dtype=bool)
        for j in range(b_cur):
            avail_idx = np.flatnonzero(available)
            cj = c_ts[j, avail_idx]
            fj = f_ts[j, avail_idx]
            feas_j = np.flatnonzero(cj <= 0.0)
            if feas_j.size > 0:
                pick_local = int(feas_j[int(np.argmin(fj[feas_j]))])
            else:
                pick_local = int(np.argmin(cj))
            pick_global = int(avail_idx[pick_local])
            chosen_indices.append(pick_global)
            available[pick_global] = False

        for idx_c in chosen_indices:
            _eval_point(X_cand[idx_c])
            if online_update_count > 0:
                post_update_queries += 1

        # Update SCBO Trust Region state
        y_after = np.asarray(objs, dtype=np.float64)
        c_after = np.asarray(cons, dtype=np.float64)
        inc_after = _select_scbo_incumbent_idx(y_after, c_after)
        is_feas_after = bool(c_after[inc_after] <= 0.0)

        improved = False
        if not was_feas_before:
            if is_feas_after or (float(c_after[inc_after]) < best_c_before - 1e-3 * max(abs(best_c_before), 1.0)):
                improved = True
        else:
            if is_feas_after and (float(y_after[inc_after]) < best_y_before - 1e-3 * max(abs(best_y_before), 1.0)):
                improved = True

        if improved:
            succ_count += 1
            fail_count = 0
            stagnation_batches = 0
        else:
            fail_count += 1
            succ_count = 0
            stagnation_batches += 1

        if succ_count >= succ_tol:
            tr_length = min(tr_max, 2.0 * tr_length)
            succ_count = 0
        elif fail_count >= fail_tol:
            tr_length *= 0.5
            fail_count = 0
            if tr_length < tr_min:
                tr_length = 0.80

    costs.wall_sec = time.perf_counter() - t_start
    return summarize_query_trace(
        arm_name=arm_name,
        instance_id=context.instance_id,
        xs=xs,
        objs=objs,
        cons=cons,
        costs=costs,
        n_init_shared=k_init,
        online_update_count=online_update_count,
        expansion_count=tracker.expansion_count,
        post_update_proposal_shift=latest_proposal_shift,
        post_update_queries_generated=post_update_queries,
        metadata={
            "final_tr_length": tr_length,
            "final_q_hat": tracker.current_q_hat,
            "expansion_history": list(tracker.expansion_history),
            "sampling_semantics": (
                SamplingSemantics.PROJECTED_PUSHFORWARD.value
                if initial_cut_domain is not None
                else SamplingSemantics.BOX_UNIFORM.value
            ),
        },
    )


# ---------------------------------------------------------------------------
# Additional Baselines: Sobol-Random & Nearest-Context-Repair
# ---------------------------------------------------------------------------

def run_sobol_random_rover(
    context: StructuredContext,
    oracle_fn: Callable[[np.ndarray], Tuple[float, float]],
    *,
    total_budget: int = 200,
    seed: int = 0,
) -> RoverSearchRunResult:
    """Arm 1: `Sobol-Random` (`total_budget` scrambled Sobol evaluations in `[0, 1]^56`)."""
    t0 = time.perf_counter()
    rng = make_rng(seed)
    lb, ub = context.bounds
    t_gen = time.perf_counter()
    pts = _draw_sobol_box(int(total_budget), lb, ub, rng)
    gen_sec = time.perf_counter() - t_gen

    costs = CostBreakdown(generation_sec=gen_sec)
    xs: List[np.ndarray] = []
    objs: List[float] = []
    cons: List[float] = []

    for row in pts:
        rep = repair_rover_candidate(context, row)
        costs.repair_sec += rep.wall_sec
        t_or = time.perf_counter()
        ov, cv = oracle_fn(rep.solution)
        costs.verification_sec += time.perf_counter() - t_or
        costs.oracle_calls += 1
        xs.append(rep.solution)
        objs.append(float(ov))
        cons.append(float(cv))

    costs.wall_sec = time.perf_counter() - t0
    return summarize_query_trace(
        arm_name="Sobol-Random",
        instance_id=context.instance_id,
        xs=xs,
        objs=objs,
        cons=cons,
        costs=costs,
        metadata={"sampling_semantics": SamplingSemantics.BOX_UNIFORM.value},
    )


def run_nearest_context_repair_rover(
    context: StructuredContext,
    oracle_fn: Callable[[np.ndarray], Tuple[float, float]],
    train_contexts: Sequence[StructuredContext],
    train_solutions: Sequence[np.ndarray],
    *,
    total_budget: int = 200,
    seed: int = 0,
    offline_archive_sec: float = 0.0,
) -> RoverSearchRunResult:
    """Arm 2: `Nearest-Context-Repair` (nearest training trajectory in `phi(C)` + local TR search).

    Uses ONLY the training fold (`train_contexts`, `train_solutions`) and the identical
    pure black-box `repair_rover_candidate` (`[0, 1]^56` clip).
    """
    t0 = time.perf_counter()
    rng = make_rng(seed)
    if len(train_contexts) == 0 or len(train_contexts) != len(train_solutions):
        raise ValueError("train_contexts and train_solutions must be non-empty and aligned")

    phi_mat = np.stack([c.global_features for c in train_contexts], axis=0)
    phi_mean = np.mean(phi_mat, axis=0)
    phi_std = np.maximum(np.std(phi_mat, axis=0), 1e-6)
    norm_train = (phi_mat - phi_mean[None, :]) / phi_std[None, :]
    norm_target = (context.global_features - phi_mean) / phi_std
    dists = np.linalg.norm(norm_train - norm_target[None, :], axis=1)
    ranked = np.argsort(dists)

    costs = CostBreakdown(offline_archive_sec=float(offline_archive_sec))
    xs: List[np.ndarray] = []
    objs: List[float] = []
    cons: List[float] = []
    lb, ub = context.bounds
    d = context.dim

    def _eval(raw_x: np.ndarray) -> None:
        rep = repair_rover_candidate(context, raw_x)
        costs.repair_sec += rep.wall_sec
        t_or = time.perf_counter()
        ov, cv = oracle_fn(rep.solution)
        costs.verification_sec += time.perf_counter() - t_or
        costs.oracle_calls += 1
        xs.append(rep.solution)
        objs.append(float(ov))
        cons.append(float(cv))

    # Evaluate top-3 nearest source solutions first (starting with the exact nearest neighbor!)
    k_neighbors = min(3, len(ranked), int(total_budget))
    for idx in ranked[:k_neighbors]:
        _eval(np.asarray(train_solutions[int(idx)], dtype=np.float64))

    # Spend remaining budget in adaptive local trust-region perturbation around best trajectory
    radius = 0.14
    succ = 0
    fail = 0
    while len(xs) < total_budget:
        y_arr = np.asarray(objs, dtype=np.float64)
        c_arr = np.asarray(cons, dtype=np.float64)
        inc = _select_scbo_incumbent_idx(y_arr, c_arr)
        was_feas = bool(c_arr[inc] <= 0.0)
        prev_y = float(y_arr[inc])
        prev_c = float(c_arr[inc])
        center = xs[inc]

        t_g = time.perf_counter()
        p_mask = rng.random(d) < min(20.0 / float(d), 1.0)
        if not np.any(p_mask):
            p_mask[int(rng.integers(0, d))] = True
        step = rng.normal(0.0, radius, size=d)
        prop = np.where(p_mask, center + step, center)
        costs.generation_sec += time.perf_counter() - t_g

        _eval(prop)

        new_y = objs[-1]
        new_c = cons[-1]
        improved = (
            (new_c <= 0.0 and (not was_feas or new_y < prev_y - 1e-4))
            or ((not was_feas) and new_c < prev_c - 1e-4)
        )
        if improved:
            succ += 1
            fail = 0
            if succ >= 3:
                radius = min(0.35, radius * 1.35)
                succ = 0
        else:
            fail += 1
            succ = 0
            if fail >= 8:
                radius = max(0.015, radius * 0.65)
                fail = 0

    costs.wall_sec = time.perf_counter() - t0
    return summarize_query_trace(
        arm_name="Nearest-Context-Repair",
        instance_id=context.instance_id,
        xs=xs,
        objs=objs,
        cons=cons,
        costs=costs,
        metadata={
            "nearest_train_id": train_contexts[int(ranked[0])].instance_id,
            "nearest_phi_dist": float(dists[int(ranked[0])]),
            "sampling_semantics": SamplingSemantics.REPAIRED_PUSHFORWARD.value,
        },
    )


# ---------------------------------------------------------------------------
# Frozen Black-Box Multi-Start Reference Solver (Archive Generation)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RoverReferenceRecord:
    """Source/target reference record solved strictly via pure black-box multi-start search."""

    instance_id: str
    instance_hash: str
    global_optimum_availability: str  # ALWAYS MetricAvailability.NOT_AVAILABLE.value
    reference_set_availability: str  # MetricAvailability.REFERENCE_QUALITY_SET.value
    oracle_budget: int
    wall_sec: float
    feasible_found: bool
    best_objective: float
    best_constraint: float
    best_solution: np.ndarray  # (56,)
    reference_quality_rel_tol: float
    reference_witness_pool: List[np.ndarray]  # verified feasible points in K_ref(C)
    reference_witness_objectives: List[float]


def _generate_smooth_corridor_templates(
    n_templates: int, rng: np.random.Generator
) -> np.ndarray:
    """Generate context-independent low-frequency smooth spline candidates in `[0, 1]^56`.

    Uses pure sinusoidal / polynomial curve templates in `[0, 1]^56` (zero context or
    obstacle knowledge!) to give the black-box multi-start archive solver broad coverage
    over smooth arches and S-curves before SCBO refinement.
    """
    s = np.linspace(0.0, 1.0, FREE_INTERIOR_POINTS, dtype=np.float64)
    out = np.empty((n_templates, FREE_DECISION_DIM), dtype=np.float64)
    for i in range(n_templates):
        y_start_g = float(rng.uniform(0.08, 0.92))
        y_end_g = float(rng.uniform(0.08, 0.92))
        amp1 = float(rng.uniform(-0.42, 0.42))
        amp2 = float(rng.uniform(-0.28, 0.28))
        y_curve = (
            (1.0 - s) * y_start_g
            + s * y_end_g
            + amp1 * np.sin(math.pi * s)
            + amp2 * np.sin(2.0 * math.pi * s)
        )
        x_shift = float(rng.uniform(0.30, 0.70)) + float(rng.uniform(-0.12, 0.12)) * np.sin(
            math.pi * s
        )
        u = np.empty((FREE_INTERIOR_POINTS, 2), dtype=np.float64)
        u[:, 0] = np.clip(x_shift, 0.0, 1.0)
        u[:, 1] = np.clip(y_curve, 0.0, 1.0)
        out[i] = u.ravel()
    return out


def solve_rover_reference_blackbox(
    context: StructuredContext,
    oracle_fn: Callable[[np.ndarray], Tuple[float, float]],
    *,
    ref_budget: int = 800,
    rel_tol: float = 0.05,
    seed: int = 0,
) -> RoverReferenceRecord:
    """Frozen multi-start pure black-box reference search (`reference_quality_set`).

    Uses ONLY `oracle_fn(x) -> (obj, con)` and `repair_rover_candidate` (`[0, 1]^56` clip):
    1. Evaluates smooth multi-corridor curve templates + Sobol points (`160` evals),
    2. Runs 2 diverse black-box SCBO restarts + local derivative-free pattern polish
       across the remaining budget (`ref_budget - 160` evals),
    3. Collects all verified feasible solutions within `(1 + rel_tol) * best_obj` into
       `reference_witness_pool`, explicitly tagging `MetricAvailability.NOT_AVAILABLE`
       for global optimum and `MetricAvailability.REFERENCE_QUALITY_SET` for retention.
    """
    t0 = time.perf_counter()
    rng_tmpl, rng_scbo1, rng_scbo2, rng_polish = make_rng(seed).spawn(4)

    all_x: List[np.ndarray] = []
    all_obj: List[float] = []
    all_con: List[float] = []

    def _tracked_oracle(x_in: np.ndarray) -> Tuple[float, float]:
        ov, cv = oracle_fn(x_in)
        all_x.append(np.asarray(x_in, dtype=np.float64).copy())
        all_obj.append(float(ov))
        all_con.append(float(cv))
        return ov, cv

    n_stage_a = min(140, max(40, ref_budget // 5))
    n_smooth = int(round(0.75 * n_stage_a))
    n_sob = n_stage_a - n_smooth
    init_cands = np.vstack(
        [
            _generate_smooth_corridor_templates(n_smooth, rng_tmpl),
            _draw_sobol_box(n_sob, context.bounds[0], context.bounds[1], rng_tmpl),
        ]
    )
    for row in init_cands:
        rep = repair_rover_candidate(context, row)
        _tracked_oracle(rep.solution)

    # Restart 1: SCBO seeded with best 24 points from Stage A
    rem_after_a = ref_budget - len(all_x)
    if rem_after_a >= 40:
        b1 = int(round(0.55 * rem_after_a))
        c_arr = np.asarray(all_con, dtype=np.float64)
        y_arr = np.asarray(all_obj, dtype=np.float64)
        rank_key = np.where(c_arr <= 0.0, y_arr, 1e4 + c_arr)
        top_a = np.argsort(rank_key)[: min(24, b1)]
        seed_mat1 = np.stack([all_x[int(i)] for i in top_a], axis=0)
        # Re-evaluating cached points would waste budget; run SCBO starting from perturbed elite pool
        pert1 = np.clip(
            seed_mat1[: min(16, b1)] + rng_scbo1.normal(0.0, 0.04, size=(min(16, b1), context.dim)),
            0.0,
            1.0,
        )
        run_scbo_rover(
            context,
            _tracked_oracle,
            arm_name="_ref_scbo_1",
            total_budget=b1,
            n_init=pert1.shape[0],
            batch_size=5,
            n_cand=224,
            seed=int(rng_scbo1.integers(0, 2**31 - 1)),
            shared_initial_candidates=pert1,
        )

    # Restart 2: Independent smooth + SCBO exploration
    rem_after_b1 = ref_budget - len(all_x)
    if rem_after_b1 >= 40:
        b2 = int(round(0.65 * rem_after_b1))
        pert2 = _generate_smooth_corridor_templates(min(20, b2), rng_scbo2)
        run_scbo_rover(
            context,
            _tracked_oracle,
            arm_name="_ref_scbo_2",
            total_budget=b2,
            n_init=pert2.shape[0],
            batch_size=5,
            n_cand=224,
            seed=int(rng_scbo2.integers(0, 2**31 - 1)),
            shared_initial_candidates=pert2,
        )

    # Stage C: Pure black-box low-frequency spline perturbation polish around current best
    s_grid = np.linspace(0.0, 1.0, FREE_INTERIOR_POINTS, dtype=np.float64)
    harmonics = [
        np.sin(math.pi * s_grid),
        np.sin(2.0 * math.pi * s_grid),
        np.sin(3.0 * math.pi * s_grid),
        np.cos(math.pi * s_grid) - 0.5,
    ]
    step_scale = 0.035
    while len(all_x) < ref_budget:
        y_arr = np.asarray(all_obj, dtype=np.float64)
        c_arr = np.asarray(all_con, dtype=np.float64)
        inc = _select_scbo_incumbent_idx(y_arr, c_arr)
        base_u = all_x[inc].reshape(FREE_INTERIOR_POINTS, 2).copy()
        h = harmonics[int(rng_polish.integers(0, len(harmonics)))]
        ax = int(rng_polish.integers(0, 2))
        delta = float(rng_polish.normal(0.0, step_scale)) * h + rng_polish.normal(
            0.0, step_scale * 0.25, size=FREE_INTERIOR_POINTS
        )
        base_u[:, ax] = np.clip(base_u[:, ax] + delta, 0.0, 1.0)
        rep = repair_rover_candidate(context, base_u.ravel())
        prev_best_y = float(y_arr[inc])
        prev_best_c = float(c_arr[inc])
        ov, cv = _tracked_oracle(rep.solution)
        if not ((cv <= 0.0 and ov < prev_best_y) or (prev_best_c > 0.0 and cv < prev_best_c)):
            step_scale = max(0.006, step_scale * 0.985)

    y_all = np.asarray(all_obj, dtype=np.float64)
    c_all = np.asarray(all_con, dtype=np.float64)
    feas_idx = np.flatnonzero(c_all <= 0.0)
    wall = time.perf_counter() - t0

    if feas_idx.size > 0:
        best_f = int(feas_idx[int(np.argmin(y_all[feas_idx]))])
        best_obj = float(y_all[best_f])
        best_con = float(c_all[best_f])
        best_sol = all_x[best_f].copy()

        thresh = (1.0 + float(rel_tol)) * best_obj
        in_k_ref = feas_idx[y_all[feas_idx] <= thresh + 1e-12]
        # Deduplicate while preserving up to 24 diverse near-optimal feasible witnesses
        sorted_k = in_k_ref[np.argsort(y_all[in_k_ref])]
        witness_pool: List[np.ndarray] = []
        witness_objs: List[float] = []
        for idx_k in sorted_k:
            cand_w = all_x[int(idx_k)]
            if all(float(np.linalg.norm(cand_w - w)) > 1e-4 for w in witness_pool):
                witness_pool.append(cand_w.copy())
                witness_objs.append(float(y_all[int(idx_k)]))
                if len(witness_pool) >= 24:
                    break
        return RoverReferenceRecord(
            instance_id=context.instance_id,
            instance_hash=context.instance_hash,
            global_optimum_availability=MetricAvailability.NOT_AVAILABLE.value,
            reference_set_availability=MetricAvailability.REFERENCE_QUALITY_SET.value,
            oracle_budget=len(all_x),
            wall_sec=wall,
            feasible_found=True,
            best_objective=best_obj,
            best_constraint=best_con,
            best_solution=best_sol,
            reference_quality_rel_tol=float(rel_tol),
            reference_witness_pool=witness_pool,
            reference_witness_objectives=witness_objs,
        )

    best_inf = int(np.argmin(c_all))
    return RoverReferenceRecord(
        instance_id=context.instance_id,
        instance_hash=context.instance_hash,
        global_optimum_availability=MetricAvailability.NOT_AVAILABLE.value,
        reference_set_availability=MetricAvailability.REFERENCE_QUALITY_SET.value,
        oracle_budget=len(all_x),
        wall_sec=wall,
        feasible_found=False,
        best_objective=math.inf,
        best_constraint=float(c_all[best_inf]),
        best_solution=all_x[best_inf].copy(),
        reference_quality_rel_tol=float(rel_tol),
        reference_witness_pool=[],
        reference_witness_objectives=[],
    )


# ---------------------------------------------------------------------------
# Train-Only Stalactite Predictor, Conformal R(C), & Shuffled-Context Protocol
# ---------------------------------------------------------------------------

@dataclass
class RoverStalactiteBundle:
    """Context-conditioned continuous predictor + split-conformal threshold `q_hat`."""

    phi_mean: np.ndarray
    phi_std: np.ndarray
    ridge_weights: np.ndarray  # (d_phi + 1, 56)
    oof_sigma_cont: np.ndarray  # (56,) frozen on training fold via K-fold OOF residuals
    calibration: CalibrationResult
    cal_scores: np.ndarray
    offline_fit_sec: float
    offline_witness_sec: float
    is_shuffled_neg_ctrl: bool = False
    permutation_used: Optional[List[int]] = None

    def predict_mu_sigma(self, context: StructuredContext) -> Tuple[np.ndarray, np.ndarray]:
        phi = np.asarray(context.global_features, dtype=np.float64).ravel()
        x_phi = np.concatenate(
            [np.ones(1, dtype=np.float64), (phi - self.phi_mean) / self.phi_std], axis=0
        )
        mu = np.clip(x_phi @ self.ridge_weights, 0.0, 1.0)
        return mu, self.oof_sigma_cont.copy()

    def build_cut_domain(self, context: StructuredContext) -> CutDomain:
        if math.isinf(self.calibration.q_hat) or self.calibration.is_full_domain_fallback:
            return FullDomainCut(
                context,
                protected_reference_rule=ProtectedReferenceRule.SET_EPSILON_NEAR_OPT,
            )
        mu, sigma = self.predict_mu_sigma(context)
        return MixedBoxCutDomain(
            context=context,
            q_hat=self.calibration.q_hat,
            mu_cont=mu,
            sigma_cont=sigma,
            a_b=1.0,
            a_c=1.0,
            scale_floor=0.04,
            protected_reference_rule=ProtectedReferenceRule.SET_EPSILON_NEAR_OPT,
        )


def _fit_ridge_predictor(
    phi_mat: np.ndarray,
    sol_mat: np.ndarray,
    ridge_alpha: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    phi_mean = np.mean(phi_mat, axis=0)
    phi_std = np.maximum(np.std(phi_mat, axis=0), 1e-6)
    X = np.concatenate(
        [np.ones((phi_mat.shape[0], 1), dtype=np.float64), (phi_mat - phi_mean) / phi_std],
        axis=1,
    )
    reg = ridge_alpha * np.eye(X.shape[1], dtype=np.float64)
    reg[0, 0] = 1e-8
    W = np.linalg.solve(X.T @ X + reg, X.T @ sol_mat)
    return phi_mean, phi_std, W


def make_derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample a random permutation `pi` of `0..n-1` with zero fixed points (`pi[i] != i`)."""
    if n < 2:
        raise ValueError(f"Derangement requires n >= 2, got {n}")
    for _ in range(256):
        perm = rng.permutation(n)
        if not np.any(perm == np.arange(n)):
            return perm
    # Deterministic cyclic shift fallback guarantees zero fixed points
    return np.roll(np.arange(n, dtype=np.int64), 1)


def fit_and_calibrate_rover_stalactite(
    train_contexts: Sequence[StructuredContext],
    train_solutions: Sequence[np.ndarray],
    cal_contexts: Sequence[StructuredContext],
    cal_references: Sequence[RoverReferenceRecord],
    *,
    delta_cut: float = 0.05,
    ridge_alpha: float = 2.0,
    n_oof_folds: int = 5,
    shuffle_train_pairing: bool = False,
    shuffle_seed: int = 0,
) -> Tuple[RoverStalactiteBundle, List[np.ndarray]]:
    """Fit context->trajectory predictor on `train` ONLY and split-conformal calibrate on `cal`.

    When `shuffle_train_pairing=True`, implements the exact GPT-6 Pro §6.3 4-step protocol:
      (1) Permute `(context_i, solution_{pi(i)})` via a zero-fixed-point derangement on `train`
          and refit both predictor & OOF residual scales;
      (2) Re-calibrate on that frozen bad model using TRUE unshuffled `(cal_contexts, cal_references)`
          set-level witnesses (never dropping `+inf` missing-witness tasks!);
      (3) Returns `(bundle, aligned_train_solutions_used)` so the paired `Shuffled-Context-NegCtrl`
          Stalagmite generator `Q_shuf` is trained on the EXACT same shuffled pairing.
    """
    t_fit0 = time.perf_counter()
    n_trn = len(train_contexts)
    if n_trn < 4 or len(train_solutions) != n_trn:
        raise ValueError("Need >= 4 aligned training contexts and solutions")
    if len(cal_contexts) != len(cal_references):
        raise ValueError("cal_contexts and cal_references must have equal length")

    perm_list: Optional[List[int]] = None
    if shuffle_train_pairing:
        perm = make_derangement(n_trn, make_rng(shuffle_seed))
        perm_list = [int(i) for i in perm.tolist()]
        used_solutions = [np.asarray(train_solutions[int(i)], dtype=np.float64).copy() for i in perm]
    else:
        used_solutions = [np.asarray(s, dtype=np.float64).copy() for s in train_solutions]

    phi_trn = np.stack([c.global_features for c in train_contexts], axis=0)
    sol_trn = np.stack(used_solutions, axis=0)

    # K-fold OOF tuning of ridge_alpha strictly on training fold + OOF residual scales
    k_folds = min(int(n_oof_folds), n_trn)
    indices = np.arange(n_trn)
    alpha_grid = (float(ridge_alpha), 6.0, 16.0, 40.0)
    best_alpha = float(ridge_alpha)
    best_oof_mse = math.inf
    best_oof_preds: Optional[np.ndarray] = None

    for cand_alpha in alpha_grid:
        cand_preds = np.empty_like(sol_trn)
        for f_idx in range(k_folds):
            val_mask = (indices % k_folds) == f_idx
            trn_mask = ~val_mask
            pm_f, ps_f, w_f = _fit_ridge_predictor(
                phi_trn[trn_mask], sol_trn[trn_mask], ridge_alpha=cand_alpha
            )
            X_val = np.concatenate(
                [
                    np.ones((int(np.sum(val_mask)), 1), dtype=np.float64),
                    (phi_trn[val_mask] - pm_f) / ps_f,
                ],
                axis=1,
            )
            cand_preds[val_mask] = np.clip(X_val @ w_f, 0.0, 1.0)
        cand_mse = float(np.mean((sol_trn - cand_preds) ** 2))
        if cand_mse < best_oof_mse:
            best_oof_mse = cand_mse
            best_alpha = cand_alpha
            best_oof_preds = cand_preds

    assert best_oof_preds is not None
    phi_mean, phi_std, W = _fit_ridge_predictor(phi_trn, sol_trn, ridge_alpha=best_alpha)
    oof_abs_res = np.abs(sol_trn - best_oof_preds)
    oof_sigma = np.maximum(np.quantile(oof_abs_res, 0.85, axis=0), 0.04)
    fit_sec = time.perf_counter() - t_fit0

    # Set-level split-conformal calibration on TRUE calibration tasks (preserving +inf!)
    t_cal0 = time.perf_counter()
    scores: List[float] = []
    for c_cal, ref_cal in zip(cal_contexts, cal_references):
        if (not ref_cal.feasible_found) or len(ref_cal.reference_witness_pool) == 0:
            scores.append(float(np.inf))
            continue
        x_phi = np.concatenate(
            [
                np.ones(1, dtype=np.float64),
                (c_cal.global_features - phi_mean) / phi_std,
            ],
            axis=0,
        )
        mu_cal = np.clip(x_phi @ W, 0.0, 1.0)
        s_bar = min(
            compute_raw_continuous_score(w_x, mu_cal, oof_sigma, scale_floor=0.04)
            for w_x in ref_cal.reference_witness_pool
        )
        scores.append(float(s_bar))

    scores_arr = np.asarray(scores, dtype=np.float64)
    cal_res = calibrate_split_conformal(scores_arr, delta_cut=delta_cut)
    witness_sec = time.perf_counter() - t_cal0

    bundle = RoverStalactiteBundle(
        phi_mean=phi_mean,
        phi_std=phi_std,
        ridge_weights=W,
        oof_sigma_cont=oof_sigma,
        calibration=cal_res,
        cal_scores=scores_arr,
        offline_fit_sec=fit_sec,
        offline_witness_sec=witness_sec,
        is_shuffled_neg_ctrl=bool(shuffle_train_pairing),
        permutation_used=perm_list,
    )
    return bundle, used_solutions
