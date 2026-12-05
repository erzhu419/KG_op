"""Anytime-Valid Shiryaev-Roberts Betting E-Detectors, Berger IUT Cert C & SAAS Matérn-5/2 GP (`SR-SWO`).

Implements (matched 1:1 to `docs/01_literature_and_theory_brief.md` Theorems 1-3):
  1. `MixtureSRBettingEDetector`: Exact finite-grid mixture Shiryaev-Roberts Betting E-Detector
     (`G = 7` multipliers `(0.04, 0.08, 0.15, 0.25, 0.40, 0.58, 0.72)`, `c = 0.75`, threshold
     `A = 6000.0` scenarios = `125` stationary epochs) on bounded `G_j(x_cur, omega)` observables
     with exact `ARL_0 >= A` and zero-trigger invariance to policy-irrelevant covariate shifts.
  2. `hurwitz_alpha_spending_delta` & `HedgedBettingOneSidedTest`: Campaign-wide Hurwitz
     alpha-spending schedule and predictable clamped ONS betting supermartingale for Berger IUT
     Certificate C (`alpha_cert = 0.05`).
  3. `TwoSampleCovariateDriftDetector` & `NaiveFixedSampleZDetector`: Paired baseline detectors.
  4. `SAASMatern52GP`: 4-grid Dubrule-LOO-selected Half-Cauchy SAAS ARD Matérn-5/2 GP with exact
     analytical gradients, standardized variance cap `25.0`, predictive variance floor `1e-10`,
     and zero-jitter `sample_exact_psd`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import ks_2samp

SQRT5: float = math.sqrt(5.0)
LOG_2PI: float = math.log(2.0 * math.pi)
JITTER_DIAG: float = 1e-7

HOMO_LOG_SN2_PRIOR_MEAN: float = math.log(5e-3)
HET_LOG_SN2_PRIOR_MEAN: float = math.log(3e-4)
LOG_SN2_PRIOR_SD: float = 2.0

SR_DEFAULT_GRID: Tuple[float, ...] = (0.04, 0.08, 0.15, 0.25, 0.40, 0.58, 0.72)
SR_DEFAULT_C_CLAMP: float = 0.75
SR_DEFAULT_ARL_THRESHOLD: float = 6000.0
NAIVE_Z_CRIT_95: float = 1.6448536269514722
DEFAULT_KS_ALPHA: float = 0.01


def hurwitz_alpha_spending_delta(
    s: int,
    alpha: float = 0.05,
    *,
    p: float = 1.35,
    t0: float = 20.0,
) -> float:
    """Exact closed-form Hurwitz spending `delta_s(alpha)` satisfying `sum_{s>=1} delta_s <= alpha`."""
    slot = int(s)
    if slot < 1:
        raise ValueError(f"Global slot index s must be >= 1, got {s!r}")
    a = float(alpha)
    if not (0.0 < a < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")
    exp_p = float(p)
    shift = float(t0)
    if exp_p <= 1.0 or shift < 0.0:
        raise ValueError(f"Require p > 1 and t0 >= 0, got p={p!r}, t0={t0!r}")
    inv_cp = ((1.0 + shift) ** (-exp_p)) + ((1.0 + shift) ** (1.0 - exp_p)) / (exp_p - 1.0)
    cp = 1.0 / inv_cp
    return a * cp * ((float(slot) + shift) ** (-exp_p))


class MixtureSRBettingEDetector:
    """Finite-grid mixture Shiryaev-Roberts Betting E-Detector over `m` bounded risk constraints.

    Maintains `R_{j,t}^{(g)} = (R_{j,t-1}^{(g)} + 1) * E_{j,t}^{(g)}` for `j in 1..m` and
    `gamma_g in grid_multipliers`, with `E_{j,t}^{(g)} = 1 + (gamma_g / |L_j|) * G_{j,t}` on
    interior `[L_j, U_j]` (`L_j < 0 < U_j`), `L_j >= 0 -> immediate alarm`, and `U_j <= 0 -> E = 1`.
    Signals alarm as soon as `bar_R_t = (1 / (m * G)) * sum_{j,g} R_{j,t}^{(g)} >= arl_threshold`.
    """

    def __init__(
        self,
        g_bounds: Sequence[Tuple[float, float]],
        *,
        arl_threshold: float = SR_DEFAULT_ARL_THRESHOLD,
        grid_multipliers: Sequence[float] = SR_DEFAULT_GRID,
        c_clamp: float = SR_DEFAULT_C_CLAMP,
        bound_tol: float = 1e-9,
    ) -> None:
        thr = float(arl_threshold)
        c_f = float(c_clamp)
        tol_f = float(bound_tol)
        if not math.isfinite(thr) or thr <= 0.0:
            raise ValueError(f"arl_threshold must be finite and > 0, got {arl_threshold!r}")
        if not (0.0 < c_f < 1.0):
            raise ValueError(f"c_clamp must lie in (0, 1), got {c_clamp!r}")
        if not math.isfinite(tol_f) or tol_f < 0.0:
            raise ValueError(f"bound_tol must be finite and >= 0, got {bound_tol!r}")
        grid = np.asarray(tuple(float(g) for g in grid_multipliers), dtype=np.float64)
        if grid.ndim != 1 or len(grid) == 0 or not np.all(np.isfinite(grid)):
            raise ValueError("grid_multipliers must be a non-empty finite 1D sequence")
        if np.any(grid <= 0.0) or np.any(grid > c_f):
            raise ValueError(f"All grid_multipliers must lie in (0, c_clamp={c_f}]")

        self.arl_threshold = thr
        self.grid = grid
        self.c_clamp = c_f
        self.bound_tol = tol_f
        self.n_grid = int(len(grid))

        self.n_constraints: int = 0
        self.bounds: Tuple[Tuple[float, float], ...] = ()
        self._modes: Tuple[str, ...] = ()
        self.R_mat: np.ndarray = np.empty((0, self.n_grid), dtype=np.float64)
        self.n_obs_since_reset: int = 0
        self.sr_stat: float = 0.0
        self.max_sr_stat: float = 0.0
        self.alarmed: bool = False
        self.reset_for_policy(g_bounds)

    def reset_for_policy(self, g_bounds: Sequence[Tuple[float, float]]) -> None:
        """Reset all Shiryaev-Roberts components cleanly for a newly deployed policy."""
        parsed: List[Tuple[float, float]] = []
        modes: List[str] = []
        for lo_raw, hi_raw in g_bounds:
            lo_f = float(lo_raw)
            hi_f = float(hi_raw)
            if not (math.isfinite(lo_f) and math.isfinite(hi_f)) or hi_f < lo_f:
                raise ValueError(f"Invalid G bound pair ({lo_raw!r}, {hi_raw!r})")
            parsed.append((lo_f, hi_f))
            if lo_f >= 0.0:
                modes.append("degenerate_alarm")
            elif hi_f <= 0.0:
                modes.append("degenerate_safe")
            else:
                modes.append("interior")
        if len(parsed) == 0:
            raise ValueError("g_bounds must contain at least one constraint")

        self.n_constraints = len(parsed)
        self.bounds = tuple(parsed)
        self._modes = tuple(modes)
        self.R_mat = np.zeros((self.n_constraints, self.n_grid), dtype=np.float64)
        self.n_obs_since_reset = 0
        if "degenerate_alarm" in self._modes:
            self.sr_stat = float("inf")
            self.max_sr_stat = float("inf")
            self.alarmed = True
        else:
            self.sr_stat = 0.0
            self.max_sr_stat = 0.0
            self.alarmed = False

    def update_epoch(self, G_epoch: np.ndarray) -> Dict[str, Any]:
        """Ingest `(n_obs, m)` live risk observations sequentially and return alarm diagnostics."""
        arr = np.atleast_2d(np.asarray(G_epoch, dtype=np.float64))
        if arr.shape[1] != self.n_constraints or len(arr) == 0:
            raise ValueError(f"Expected non-empty G_epoch of shape (n_obs, {self.n_constraints}), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Non-finite observation in MixtureSRBettingEDetector.update_epoch")

        for j, (lo_j, hi_j) in enumerate(self.bounds):
            tol = self.bound_tol * max(1.0, abs(lo_j), abs(hi_j))
            col = arr[:, j]
            if np.any(col < lo_j - tol) or np.any(col > hi_j + tol):
                raise ValueError(
                    f"G_epoch[:, {j}] in [{float(np.min(col))}, {float(np.max(col))}] violates "
                    f"declared bounds [{lo_j}, {hi_j}] beyond tol={tol:.2e}"
                )

        if "degenerate_alarm" in self._modes:
            self.n_obs_since_reset += int(len(arr))
            self.sr_stat = float("inf")
            self.max_sr_stat = float("inf")
            self.alarmed = True
            return {
                "triggered": True,
                "sr_stat_end": float("inf"),
                "sr_stat_epoch_max": float("inf"),
                "alarm_scen_offset": 1,
                "n_obs_since_reset": int(self.n_obs_since_reset),
            }

        epoch_max = 0.0
        crossed_this_epoch = False
        alarm_offset: Optional[int] = None
        R_work = self.R_mat

        for i in range(len(arr)):
            self.n_obs_since_reset += 1
            for j in range(self.n_constraints):
                lo_j, hi_j = self.bounds[j]
                mode_j = self._modes[j]
                if mode_j == "degenerate_safe":
                    R_work[j] = R_work[j] + 1.0
                else:
                    g_val = float(min(hi_j, max(lo_j, float(arr[i, j]))))
                    factors = 1.0 + self.grid * (g_val / (-lo_j))
                    # Clamp catastrophic float overflow cleanly above threshold while keeping exact monotonicity
                    with np.errstate(over="ignore"):
                        R_work[j] = np.minimum((R_work[j] + 1.0) * factors, 1e120)
            bar_R = float(np.mean(R_work))
            if bar_R > epoch_max:
                epoch_max = bar_R
            if bar_R > self.max_sr_stat:
                self.max_sr_stat = bar_R
            if bar_R >= self.arl_threshold:
                if not crossed_this_epoch:
                    alarm_offset = i + 1
                crossed_this_epoch = True
                R_work.fill(0.0)
                self.n_obs_since_reset = 0
                self.max_sr_stat = 0.0

        self.sr_stat = float(np.mean(R_work))
        self.alarmed = crossed_this_epoch
        return {
            "triggered": crossed_this_epoch,
            "sr_stat_end": float(self.sr_stat),
            "sr_stat_epoch_max": float(epoch_max),
            "alarm_scen_offset": alarm_offset,
            "n_obs_since_reset": int(self.n_obs_since_reset),
        }


class HedgedBettingOneSidedTest:
    """Anytime-valid predictable ONS betting supermartingale on bounded `Y_i in [lo, hi]`.

    Supports:
      - `null_direction="ge"` (`H_0^-: E[Y] >= mu_0`, rejects in favor of `E[Y] < mu_0`, Cert C)
      - `null_direction="le"` (`H_0^+: E[Y] <= mu_0`, rejects in favor of `E[Y] > mu_0`)
    """

    def __init__(
        self,
        lo: float,
        hi: float,
        mu_0: float = 0.0,
        *,
        null_direction: str = "ge",
        c_clamp: float = 0.75,
        bound_tol: float = 1e-9,
    ) -> None:
        lo_f, hi_f, mu_f, c_f, tol_f = float(lo), float(hi), float(mu_0), float(c_clamp), float(bound_tol)
        if not (math.isfinite(lo_f) and math.isfinite(hi_f) and math.isfinite(mu_f)):
            raise ValueError(f"Bounds and mu_0 must be finite: lo={lo!r}, hi={hi!r}, mu_0={mu_0!r}")
        if hi_f < lo_f:
            raise ValueError(f"Require lo <= hi, got lo={lo_f}, hi={hi_f}")
        if null_direction not in ("le", "ge"):
            raise ValueError(f"null_direction must be 'le' or 'ge', got {null_direction!r}")
        if not (0.0 < c_f < 1.0):
            raise ValueError(f"c_clamp must lie in (0, 1), got {c_clamp!r}")
        if tol_f < 0.0 or not math.isfinite(tol_f):
            raise ValueError(f"bound_tol must be finite and >= 0, got {bound_tol!r}")

        self.orig_lo = lo_f
        self.orig_hi = hi_f
        self.orig_mu_0 = mu_f
        self.null_direction = null_direction
        self.c_clamp = c_f
        self.bound_tol = tol_f

        if null_direction == "le":
            self._sign = 1.0
            self.eff_lo, self.eff_hi, self.eff_mu_0 = lo_f, hi_f, mu_f
        else:
            self._sign = -1.0
            self.eff_lo, self.eff_hi, self.eff_mu_0 = -hi_f, -lo_f, -mu_f

        self.span = self.eff_hi - self.eff_lo
        if self.eff_mu_0 < self.eff_lo:
            self._mode = "impossible_null"
            self.m_0, self.lam_bar, self.gamma_ons = 0.0, 0.0, 0.25
        elif self.eff_mu_0 >= self.eff_hi or self.span <= 0.0:
            self._mode = "certain_null"
            self.m_0, self.lam_bar, self.gamma_ons = 1.0, 0.0, 0.25
        elif self.eff_mu_0 == self.eff_lo:
            self._mode = "boundary_null"
            self.m_0, self.lam_bar, self.gamma_ons = 0.0, 0.0, 0.25
        else:
            self._mode = "interior"
            self.m_0 = (self.eff_mu_0 - self.eff_lo) / self.span
            self.lam_bar = self.c_clamp / self.m_0
            u_max = max(self.c_clamp / (1.0 - self.c_clamp), self.c_clamp * (1.0 - self.m_0) / self.m_0)
            self.gamma_ons = 1.0 / (2.0 * (1.0 + u_max))

        self.n_obs: int = 0
        self.lam: float = 0.0
        self.ons_A: float = 1.0
        self.log_M: float = 0.0
        self.max_log_M: float = 0.0

    def update_batch(self, y_batch: np.ndarray | Sequence[float]) -> float:
        """Process sequential observations `y_batch` in order and return updated `max_log_M`."""
        arr = np.asarray(y_batch, dtype=np.float64).ravel()
        if len(arr) == 0:
            return self.max_log_M
        if not np.all(np.isfinite(arr)):
            raise ValueError("Non-finite observation passed to HedgedBettingOneSidedTest")

        tol = self.bound_tol * max(1.0, abs(self.orig_lo), abs(self.orig_hi))
        if np.any(arr < self.orig_lo - tol) or np.any(arr > self.orig_hi + tol):
            raise ValueError(
                f"Observation [{float(np.min(arr))}, {float(np.max(arr))}] violates declared bounds "
                f"[{self.orig_lo}, {self.orig_hi}] beyond tol={tol:.2e}"
            )

        y_clipped = np.clip(arr, self.orig_lo, self.orig_hi)
        y_tilde = self._sign * y_clipped
        self.n_obs += int(len(y_tilde))

        if self._mode == "impossible_null":
            self.log_M = float("inf")
            self.max_log_M = float("inf")
            return self.max_log_M
        if self._mode == "certain_null":
            return self.max_log_M
        if self._mode == "boundary_null":
            if np.any(y_tilde > self.eff_lo + tol):
                self.log_M = float("inf")
                self.max_log_M = float("inf")
            return self.max_log_M
        if math.isinf(self.max_log_M):
            return self.max_log_M

        inv_span = 1.0 / self.span
        m0 = self.m_0
        lam = self.lam
        ons_A = self.ons_A
        log_M = self.log_M
        max_log_M = self.max_log_M
        lam_bar = self.lam_bar
        step_scale = 1.0 / (2.0 * self.gamma_ons)

        for y_val in y_tilde:
            z_val = (float(y_val) - self.eff_lo) * inv_span
            w_val = z_val - m0
            factor = 1.0 + lam * w_val
            log_M += math.log(factor)
            if log_M > max_log_M:
                max_log_M = log_M
            grad_z = -w_val / factor
            ons_A += grad_z * grad_z
            lam_cand = lam - step_scale * (grad_z / ons_A)
            if lam_cand <= 0.0:
                lam = 0.0
            elif lam_cand >= lam_bar:
                lam = lam_bar
            else:
                lam = lam_cand

        self.lam = lam
        self.ons_A = ons_A
        self.log_M = log_M
        self.max_log_M = max_log_M
        return self.max_log_M

    def rejects(self, delta: float) -> bool:
        """Return True iff `max_{1 <= i <= n_obs} M_i >= 1 / delta`."""
        d = float(delta)
        if not (0.0 < d < 1.0):
            raise ValueError(f"Significance level delta must lie in (0, 1), got {delta!r}")
        if self.n_obs <= 0:
            return False
        return bool(self.max_log_M >= -math.log(d))


def berger_iut_cert_c(
    G_mat: np.ndarray,
    g_bounds: Sequence[Tuple[float, float]],
    g_cheap: float,
    delta_slot: float,
) -> Tuple[bool, List[float]]:
    """Berger (1982) Intersection-Union Test Certificate C at full Hurwitz `delta_slot`."""
    arr = np.atleast_2d(np.asarray(G_mat, dtype=np.float64))
    if len(g_bounds) != arr.shape[1]:
        raise ValueError("Mismatch between G_mat columns and g_bounds length")
    if float(g_cheap) > 0.0:
        return False, [0.0 for _ in g_bounds]
    max_logs: List[float] = []
    all_pass = True
    for j, (lo_j, hi_j) in enumerate(g_bounds):
        test_j = HedgedBettingOneSidedTest(lo_j, hi_j, mu_0=0.0, null_direction="ge")
        ml = test_j.update_batch(arr[:, j])
        max_logs.append(float(min(ml, 1e6)))
        if not test_j.rejects(delta_slot):
            all_pass = False
    return all_pass, max_logs


class TwoSampleCovariateDriftDetector:
    """Distribution-free two-sample KS + Bonferroni exogenous covariate drift detector (`p < 0.01`)."""

    def __init__(self, n_covariates: int, *, alpha_ks: float = DEFAULT_KS_ALPHA) -> None:
        d_xi = int(n_covariates)
        a_f = float(alpha_ks)
        if d_xi < 1 or not (0.0 < a_f < 1.0):
            raise ValueError("Invalid n_covariates or alpha_ks")
        self.n_covariates = d_xi
        self.alpha_ks = a_f
        self._ref_batches: List[np.ndarray] = []

    def reset_for_policy(self) -> None:
        """Reset post-deploy reference window upon policy reconfiguration."""
        self._ref_batches = []

    def update_epoch(self, cov_epoch: np.ndarray) -> Dict[str, Any]:
        arr = np.atleast_2d(np.asarray(cov_epoch, dtype=np.float64))
        if arr.shape[1] != self.n_covariates or len(arr) == 0 or not np.all(np.isfinite(arr)):
            raise ValueError(f"Invalid cov_epoch shape={arr.shape} for n_covariates={self.n_covariates}")
        if len(self._ref_batches) == 0:
            self._ref_batches.append(arr.copy())
            return {
                "triggered": False,
                "bonferroni_p": 1.0,
                "max_ks_stat": 0.0,
            }
        ref = np.vstack(self._ref_batches)
        min_p = 1.0
        max_stat = 0.0
        for c in range(self.n_covariates):
            res = ks_2samp(ref[:, c], arr[:, c])
            p_c = float(res.pvalue)
            s_c = float(res.statistic)
            if p_c < min_p:
                min_p = p_c
            if s_c > max_stat:
                max_stat = s_c
        bonf_p = min(1.0, min_p * float(self.n_covariates))
        triggered = bool(bonf_p < self.alpha_ks)
        if not triggered:
            self._ref_batches.append(arr.copy())
        return {
            "triggered": triggered,
            "bonferroni_p": float(bonf_p),
            "max_ks_stat": float(max_stat),
        }


class NaiveFixedSampleZDetector:
    """Uncalibrated per-epoch one-sided Studentized z-test (`mean - 1.645 * se > 0.0`)."""

    def __init__(self, *, z_crit: float = NAIVE_Z_CRIT_95) -> None:
        z_f = float(z_crit)
        if not math.isfinite(z_f) or z_f <= 0.0:
            raise ValueError(f"z_crit must be finite and > 0, got {z_crit!r}")
        self.z_crit = z_f

    def reset_for_policy(self) -> None:
        """Stateless per-epoch test (no anytime memory)."""
        return None

    def update_epoch(self, G_epoch: np.ndarray) -> Dict[str, Any]:
        arr = np.atleast_2d(np.asarray(G_epoch, dtype=np.float64))
        if len(arr) < 2 or not np.all(np.isfinite(arr)):
            raise ValueError("G_epoch must contain >= 2 finite rows")
        means = np.mean(arr, axis=0)
        ses = np.std(arr, axis=0, ddof=1) / math.sqrt(float(len(arr)))
        lcbs = means - self.z_crit * ses
        max_lcb = float(np.max(lcbs))
        return {
            "triggered": bool(max_lcb > 0.0),
            "max_one_sided_lcb": max_lcb,
        }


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


def _safe_cholesky(K: np.ndarray, base_jitter: float = 1e-8) -> Tuple[np.ndarray, bool]:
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
    a11 = float(np.sum(row_sums)) + 1e-12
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


class SAASMatern52GP:
    """4-Grid Dubrule-LOO Half-Cauchy SAAS ARD Matérn-5/2 GP with Analytical Gradients."""

    TAU_GRID: Tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0)

    def __init__(
        self,
        tau_grid: Tuple[float, ...] = TAU_GRID,
        ls_bounds: Tuple[float, float] = (0.05, 50.0),
        noise_bounds: Tuple[float, float] = (2e-5, 1.5),
        max_iter: int = 40,
    ) -> None:
        self.tau_grid = tuple(float(t) for t in tau_grid)
        self.ls_bounds = ls_bounds
        self.noise_bounds = noise_bounds
        self.max_iter = int(max_iter)

        self.X_train: Optional[np.ndarray] = None
        self.y_mean: float = 0.0
        self.y_std: float = 1.0
        self.y_norm: Optional[np.ndarray] = None
        self.obs_vars_norm: Optional[np.ndarray] = None
        self.tau_hat: float = 0.1
        self.lengthscales: Optional[np.ndarray] = None
        self.signal_var: float = 1.0
        self.noise_var: float = 1e-3
        self.L_cho: Optional[Tuple[np.ndarray, bool]] = None
        self.K_inv: Optional[np.ndarray] = None
        self.beta0: float = 0.0
        self.a_inv: float = 1.0
        self.alpha: Optional[np.ndarray] = None
        self.loo_mean_orig: Optional[np.ndarray] = None
        self.loo_var_orig: Optional[np.ndarray] = None
        self.loo_lpd: float = -1e9

    def _neg_log_post_fixed_tau(
        self,
        theta: np.ndarray,
        tau: float,
        y_norm: np.ndarray,
        obs_vars_norm: np.ndarray,
        diff_sq_2d: np.ndarray,
        eye_n: np.ndarray,
        d: int,
        log_sn2_prior_mean: float,
    ) -> Tuple[float, np.ndarray]:
        n = len(y_norm)
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            log_ls = theta[:d]
            log_sf2 = float(theta[d])
            log_sn2 = float(theta[d + 1])
            ls = np.exp(log_ls)
            sf2 = math.exp(log_sf2)
            sn2 = math.exp(log_sn2)

            inv_ls2 = 1.0 / (ls * ls)
            scaled_sq = np.maximum((diff_sq_2d @ inv_ls2).reshape(n, n), 0.0)
            r = np.sqrt(scaled_sq)
            sr = SQRT5 * r
            exp_sr = np.exp(-sr)
            K_f = sf2 * (1.0 + sr + (5.0 / 3.0) * scaled_sq) * exp_sr
            K = K_f + np.diag(obs_vars_norm + sn2 + JITTER_DIAG)

            if not np.all(np.isfinite(K)):
                return 1e8, np.zeros_like(theta)
            try:
                L = cho_factor(K, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                return 1e8, np.zeros_like(theta)

            alpha = cho_solve(L, y_norm, check_finite=False)
            diag_L = np.diag(L[0])
            if np.any(diag_L <= 0.0):
                return 1e8, np.zeros_like(theta)
            log_det = 2.0 * float(np.sum(np.log(diag_L)))
            nll = 0.5 * float(y_norm @ alpha) + 0.5 * log_det + 0.5 * n * LOG_2PI

            sn_diff = (log_sn2 - log_sn2_prior_mean) / LOG_SN2_PRIOR_SD
            nll += 0.5 * (sn_diff * sn_diff)

            tau2 = tau * tau
            log_eta = -2.0 * log_ls
            eta = np.exp(log_eta)
            eta2 = eta * eta
            denom = tau2 + eta2
            nlp_eta = float(np.sum(-log_eta + np.log(denom)))
            g_log_ls_prior = -2.0 * (-1.0 + 2.0 * eta2 / denom)
            nlp_sf = 0.25 * (log_sf2 * log_sf2)
            g_sf_prior = 0.5 * log_sf2

            K_inv = cho_solve(L, eye_n, check_finite=False)
            W = np.outer(alpha, alpha) - K_inv
            g_sf2 = -0.5 * float(np.sum(W * K_f)) + g_sf_prior
            g_sn2 = -0.5 * sn2 * float(np.trace(W)) + sn_diff / LOG_SN2_PRIOR_SD

            common = sf2 * (5.0 / 3.0) * (1.0 + sr) * exp_sr
            WC = W * common
            g_ls = -0.5 * (WC.ravel() @ diff_sq_2d) * inv_ls2 + g_log_ls_prior

            total = nll + nlp_eta + nlp_sf
            grad = np.concatenate([g_ls, [g_sf2, g_sn2]])
            if not (math.isfinite(total) and np.all(np.isfinite(grad))):
                return 1e8, np.zeros_like(theta)
            return total, grad

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        obs_vars: Optional[np.ndarray] = None,
    ) -> "SAASMatern52GP":
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        n, d = X_arr.shape
        if len(y_arr) != n or n < 2:
            raise ValueError(f"Invalid shapes for GP fit: X={X_arr.shape}, y={y_arr.shape}")
        if not (np.all(np.isfinite(X_arr)) and np.all(np.isfinite(y_arr))):
            raise ValueError("Non-finite X or y in SAASMatern52GP.fit")

        self.X_train = X_arr.copy()
        self.y_mean = float(np.mean(y_arr))
        y_std = float(np.std(y_arr))
        self.y_std = y_std if y_std > 1e-8 else 1.0
        self.y_norm = (y_arr - self.y_mean) / self.y_std

        if obs_vars is None:
            self.obs_vars_norm = np.zeros(n, dtype=np.float64)
            prior_sn2_mean = HOMO_LOG_SN2_PRIOR_MEAN
        else:
            v_arr = np.asarray(obs_vars, dtype=np.float64).ravel()
            if len(v_arr) != n or not np.all(np.isfinite(v_arr)) or np.any(v_arr < 0.0):
                raise ValueError(f"obs_vars must be finite, >= 0, and length {n}")
            self.obs_vars_norm = np.minimum(v_arr / (self.y_std * self.y_std), 25.0)
            prior_sn2_mean = HET_LOG_SN2_PRIOR_MEAN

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
            theta0 = np.concatenate([np.full(d, math.log(ls_init)), [0.0, prior_sn2_mean]])
            res = minimize(
                self._neg_log_post_fixed_tau,
                theta0,
                args=(tau, self.y_norm, self.obs_vars_norm, diff_sq_2d, eye_n, d, prior_sn2_mean),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": self.max_iter, "ftol": 1e-5},
            )
            th = res.x
            ls = np.exp(th[:d])
            sf2 = float(math.exp(th[d]))
            sn2 = float(math.exp(th[d + 1]))

            K = _matern52_ard_kernel(X_arr, X_arr, ls, sf2) + np.diag(
                self.obs_vars_norm + sn2 + JITTER_DIAG
            )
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
        self.loo_lpd = float(best_lpd)
        self.alpha = cho_solve(self.L_cho, self.y_norm - self.beta0, check_finite=False)
        return self

    def predict(self, X_test: np.ndarray, return_cov: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """Predict latent noiseless expectation posterior `(mu, sd)` or `(mu, cov)`."""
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


def sample_gp_joint(
    gp: SAASMatern52GP,
    X_cand: np.ndarray,
    rng: np.random.Generator,
    n_samples: int = 1,
) -> np.ndarray:
    """Draw `n_samples` joint latent Thompson functions `(n_samples, len(X_cand))`."""
    mu, cov = gp.predict(X_cand, return_cov=True)
    return sample_exact_psd(mu, cov, rng=rng, n_samples=int(n_samples))
