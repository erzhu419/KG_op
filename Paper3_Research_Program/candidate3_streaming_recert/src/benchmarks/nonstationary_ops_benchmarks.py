"""Standalone Multi-Epoch Non-Stationary Operational Simulators for Candidate 3 (`SR-SWO`).

Implements two high-dimensional multi-epoch non-stationary constrained operational domains
across `K = 24` sequential epochs, `5` structural regimes per domain, and `2` drift profiles:
  1. `MultiEchelonInventory30D_Drift` (`d = 30`, `9*3 + 1 + 2`):
     9 heterogeneous SKUs (Class A critical `0..2`, Class B secondary `3..5`, Class C peripheral
     `6..8`) x 3 controls (warehouse base-stock, regional safety buffer, expedite reserve)
     + 1 shared plant surge mitigation control + 2 Rockafellar-Uryasev CVaR auxiliary coordinates.
  2. `StochasticServiceNetwork28D_Drift` (`d = 28`, `8*3 + 2 + 2`):
     8 spatially coupled service zones (Primary hubs `0..2`, Secondary ring `3..5`, Peripheral
     commercial `6..7`) x 3 controls (staffing, overflow routing gate, rapid-response reserve)
     + 2 central dispatch allocations (`p_trauma`, `p_ring`) + 2 RU-CVaR auxiliary coordinates.

Key Anti-Artifact & Mathematical Contracts:
  - Built-in shared analytical RU-threshold domain mapping:
      `eta_j = u_{eta_j} * min(loss_max_j, tau_j / w_j)` for `u_{eta_j} in [0, 1]`,
    guaranteeing `w_j * eta_j <= tau_j` identically for EVERY `x in [0, 1]^d` across ALL 5 arms.
  - Strict deterministic physical envelopes `F_bounds = (-65.0, 145.0)`, `f_infeas_floor = -66.0 < L_F`,
    and `tight_G_bounds(x) = ((L_1(x), U_1(x)), (L_2(x), U_2(x)))` with `L_j(x) <= 0` for all `x`.
  - Strictly isolated deterministic PCG64 PRNG namespaces:
      1. `_LIVE_TELEMETRY_NS`: `(domain, drift_profile, seed, epoch_k)` (`n_obs = 48` free scenarios/epoch)
      2. `_SIM_EVAL_NS`: `(domain, drift_profile, seed, arm_code, sim_slot_idx)` (`R_eval = 1,024`)
      3. `_GROUND_TRUTH_NS`: `(domain, regime)` (`R_test = 20,000` held-out test oracle)
      4. `_POP_VERIFY_NS`: `(domain, regime)` (`R_pop = 200,000` calibration verification oracle)
"""

from __future__ import annotations

from collections import OrderedDict
import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import ks_2samp
from scipy.stats.qmc import Sobol

ALL_DOMAINS: Tuple[str, ...] = (
    "MultiEchelonInventory30D_Drift",
    "StochasticServiceNetwork28D_Drift",
)
ALL_REGIMES: Tuple[str, ...] = (
    "Regime0_Base",
    "Regime1_IrrelevantShift",
    "Regime2A_PrimaryBreach",
    "Regime1B_IrrelevantShiftPost2A",
    "Regime2B_SecondaryBreach",
)
ALL_DRIFT_PROFILES: Tuple[str, ...] = (
    "DriftA_IrrelevantShift_Then_AbruptBreach",
    "DriftB_TwoStage_MultiRegime_Shocks",
)
C3_CELLS: Tuple[Tuple[str, str], ...] = tuple(
    (dom, prof) for dom in ALL_DOMAINS for prof in ALL_DRIFT_PROFILES
)

DEFAULT_K_EPOCHS: int = 24
DEFAULT_N_OBS_LIVE: int = 48
DEFAULT_R_EVAL: int = 1024
DEFAULT_B_SIM: int = 36_864  # 36 * 1024
DEFAULT_C_SW: float = 18.0
DEFAULT_R_TEST: int = 20_000
DEFAULT_R_POP: int = 200_000

F_BOUNDS_GLOBAL: Tuple[float, float] = (-65.0, 145.0)
F_INFEAS_FLOOR_GLOBAL: float = -66.0

_LIVE_TELEMETRY_NS: int = 710_101_001
_SIM_EVAL_NS: int = 720_202_002
_GROUND_TRUTH_NS: int = 730_303_003
_POP_VERIFY_NS: int = 740_404_004

_DOMAIN_CODES: Dict[str, int] = {
    "MultiEchelonInventory30D_Drift": 31,
    "StochasticServiceNetwork28D_Drift": 32,
}
_REGIME_CODES: Dict[str, int] = {
    "Regime0_Base": 1,
    "Regime1_IrrelevantShift": 2,
    "Regime2A_PrimaryBreach": 3,
    "Regime1B_IrrelevantShiftPost2A": 4,
    "Regime2B_SecondaryBreach": 5,
}
_DRIFT_CODES: Dict[str, int] = {
    "DriftA_IrrelevantShift_Then_AbruptBreach": 101,
    "DriftB_TwoStage_MultiRegime_Shocks": 102,
}
ARM_STREAM_CODES: Dict[str, int] = {
    "Static-Incumbent": 401,
    "Periodic-Certified-Reopt": 402,
    "Covariate-Drift-Certified-Reopt": 403,
    "Naive-PValue-Certified-Reopt": 404,
    "SR-SWO": 405,
}


def drift_profile_schedule(
    drift_profile: str,
    n_epochs: int = DEFAULT_K_EPOCHS,
) -> Tuple[str, ...]:
    """Return 1-indexed epoch regime sequence of length `n_epochs = 24`."""
    if int(n_epochs) != DEFAULT_K_EPOCHS:
        raise ValueError(f"Expected n_epochs={DEFAULT_K_EPOCHS}, got {n_epochs}")
    if drift_profile == "DriftA_IrrelevantShift_Then_AbruptBreach":
        return (
            ("Regime0_Base",) * 6
            + ("Regime1_IrrelevantShift",) * 6
            + ("Regime2A_PrimaryBreach",) * 12
        )
    if drift_profile == "DriftB_TwoStage_MultiRegime_Shocks":
        return (
            ("Regime0_Base",) * 5
            + ("Regime2A_PrimaryBreach",) * 8
            + ("Regime1B_IrrelevantShiftPost2A",) * 4
            + ("Regime2B_SecondaryBreach",) * 7
        )
    raise ValueError(f"Unknown drift_profile={drift_profile!r}; expected one of {ALL_DRIFT_PROFILES}")


def sobol_unit_points(dim: int, n: int, seed: int) -> np.ndarray:
    """Warning-free scrambled Sobol sample of exact size `n` in `[0, 1]^dim`."""
    if n <= 0:
        return np.empty((0, dim), dtype=np.float64)
    m = max(1, int(math.ceil(math.log2(max(n, 2)))))
    pts = Sobol(d=int(dim), scramble=True, seed=int(seed) & 0x7FFFFFFF).random_base2(m)
    return pts[:n].copy()


def sobol_cheap_feasible_points(
    benchmark: "NonStationaryOpsBenchmark",
    n: int,
    seed: int,
) -> np.ndarray:
    """Generate `n` deterministic scrambled Sobol points satisfying `g_cheap(x) <= 0`."""
    accepted: List[np.ndarray] = []
    n_acc = 0
    batch = max(256, 4 * int(n))
    for attempt in range(40):
        cand = sobol_unit_points(benchmark.dim, batch, seed=int(seed) * 131 + attempt * 17 + 7)
        ok = cand[benchmark.eval_cheap_batch(cand)[:, 0] <= 0.0]
        if len(ok) > 0:
            accepted.append(ok)
            n_acc += len(ok)
        if n_acc >= n:
            return np.vstack(accepted)[:n].copy()
    raise RuntimeError(f"Could not sample {n} cheap-feasible Sobol points for {benchmark.domain}")


class NonStationaryOpsBenchmark:
    """Base multi-epoch non-stationary operational simulator across 5 regimes and 2 drift profiles."""

    domain: str
    drift_profile: str
    dim: int
    n_covariates: int
    n_constraints: int = 2
    n_epochs: int = DEFAULT_K_EPOCHS
    n_obs_live: int = DEFAULT_N_OBS_LIVE
    R_eval: int = DEFAULT_R_EVAL
    R_test: int = DEFAULT_R_TEST
    F_bounds: Tuple[float, float] = F_BOUNDS_GLOBAL
    f_infeas_floor: float = F_INFEAS_FLOOR_GLOBAL
    cvar_betas: Tuple[float, float] = (0.85, 0.75)
    cvar_weights: Tuple[float, float] = (1.0, 0.20)
    loss_max: Tuple[float, float] = (1.08, 2.55)
    tau_limits: Tuple[float, float] = (0.78, 1.96)

    def __init__(
        self,
        domain: str,
        drift_profile: str = "DriftA_IrrelevantShift_Then_AbruptBreach",
        *,
        R_eval: int = DEFAULT_R_EVAL,
        R_test: int = DEFAULT_R_TEST,
        n_obs_live: int = DEFAULT_N_OBS_LIVE,
    ) -> None:
        if domain not in ALL_DOMAINS:
            raise ValueError(f"Unknown domain={domain!r}; expected one of {ALL_DOMAINS}")
        if drift_profile not in ALL_DRIFT_PROFILES:
            raise ValueError(f"Unknown drift_profile={drift_profile!r}; expected one of {ALL_DRIFT_PROFILES}")
        self.domain = domain
        self.drift_profile = drift_profile
        self.R_eval = int(R_eval)
        self.R_test = int(R_test)
        self.n_obs_live = int(n_obs_live)
        self.epoch_regimes: Tuple[str, ...] = drift_profile_schedule(drift_profile, self.n_epochs)
        self._domain_code = _DOMAIN_CODES[domain]
        self._drift_code = _DRIFT_CODES[drift_profile]

        b1, b2 = self.cvar_betas
        w1, w2 = self.cvar_weights
        t1, t2 = self.tau_limits
        self.eta_scales: Tuple[float, float] = (
            min(self.loss_max[0], t1 / w1),
            min(self.loss_max[1], t2 / w2),
        )
        self.G_bounds: Tuple[Tuple[float, float], Tuple[float, float]] = (
            (-t1, (1.0 - w1) * self.loss_max[0] + w1 * (self.loss_max[0] / (1.0 - b1)) - t1),
            (-t2, (1.0 - w2) * self.loss_max[1] + w2 * (self.loss_max[1] / (1.0 - b2)) - t2),
        )
        self._live_cache: "OrderedDict[Tuple[int, int, int], Dict[str, np.ndarray]]" = OrderedDict()
        self._sim_cache: "OrderedDict[Tuple[int, int, int, str, int], Dict[str, np.ndarray]]" = OrderedDict()
        self._gt_cache: Dict[str, Dict[str, np.ndarray]] = {}

    def regime_at_epoch(self, epoch_k: int) -> str:
        k = int(epoch_k)
        if not (1 <= k <= self.n_epochs):
            raise ValueError(f"epoch_k must lie in 1..{self.n_epochs}, got {epoch_k}")
        return self.epoch_regimes[k - 1]

    def _make_rng(self, words: Sequence[int]) -> np.random.Generator:
        ss = np.random.SeedSequence([int(w) & 0xFFFFFFFF for w in words])
        return np.random.Generator(np.random.PCG64(ss))

    def _sample_regime_shocks(self, rng: np.random.Generator, regime: str, n_scen: int) -> Dict[str, np.ndarray]:
        raise NotImplementedError

    def eval_cheap_batch(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def eval_cheap(self, x: np.ndarray) -> float:
        arr = np.asarray(x, dtype=np.float64).reshape(1, self.dim)
        return float(self.eval_cheap_batch(arr)[0, 0])

    def _eval_batch_on_shocks(
        self,
        X: np.ndarray,
        shocks: Dict[str, np.ndarray],
        scen_slice: slice = slice(None),
    ) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def x_init_deployed(self) -> np.ndarray:
        raise NotImplementedError

    def witness_2A(self) -> np.ndarray:
        raise NotImplementedError

    def witness_2B(self) -> np.ndarray:
        raise NotImplementedError

    def nominal_policy(self) -> np.ndarray:
        raise NotImplementedError

    def map_eta_pair(self, X_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Built-in shared analytical RU prefilter: `eta_j = u_{eta_j} * min(L_max_j, tau_j / w_j)`."""
        eta1 = X_arr[:, self.dim - 2 : self.dim - 1] * self.eta_scales[0]
        eta2 = X_arr[:, self.dim - 1 : self.dim] * self.eta_scales[1]
        return eta1, eta2

    def _ru_mean_cvar_pair(
        self,
        L1: np.ndarray,
        L2_0: np.ndarray,
        L2_tail: np.ndarray,
        eta1: np.ndarray,
        eta2: np.ndarray,
    ) -> np.ndarray:
        b1, b2 = self.cvar_betas
        w1, w2 = self.cvar_weights
        t1, t2 = self.tau_limits
        G1 = (1.0 - w1) * L1 + w1 * (eta1 + np.maximum(0.0, L1 - eta1) / (1.0 - b1)) - t1
        G2 = (1.0 - w2) * L2_0 + w2 * (eta2 + np.maximum(0.0, L2_tail - eta2) / (1.0 - b2)) - t2
        return np.stack([G1, G2], axis=2)

    def tight_G_bounds(self, x: np.ndarray) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Exact deterministic physical bounds on `(G_1(x, w), G_2(x, w))` for fixed `x in [0, 1]^d`."""
        xv = np.clip(np.asarray(x, dtype=np.float64).ravel(), 0.0, 1.0)
        b1, b2 = self.cvar_betas
        w1, w2 = self.cvar_weights
        t1, t2 = self.tau_limits
        eta1 = float(xv[self.dim - 2]) * self.eta_scales[0]
        eta2 = float(xv[self.dim - 1]) * self.eta_scales[1]
        lo1 = w1 * eta1 - t1
        hi1 = (1.0 - w1) * self.loss_max[0] + w1 * (eta1 + (self.loss_max[0] - eta1) / (1.0 - b1)) - t1
        lo2 = w2 * eta2 - t2
        hi2 = (1.0 - w2) * self.loss_max[1] + w2 * (eta2 + (self.loss_max[1] - eta2) / (1.0 - b2)) - t2
        return ((lo1, hi1), (lo2, hi2))

    def observe_live_epoch(
        self,
        x_cur: np.ndarray,
        *,
        seed: int,
        epoch_k: int,
    ) -> Dict[str, Any]:
        """Evaluate free live operational telemetry `(n_obs = 48)` for `epoch_k` (0 simulation cost)."""
        k = int(epoch_k)
        regime = self.regime_at_epoch(k)
        xv = np.asarray(x_cur, dtype=np.float64).reshape(1, self.dim)
        if np.any((xv < 0.0) | (xv > 1.0)):
            raise ValueError("x_cur must lie in [0, 1]^d")
        key = (int(seed), k, self.n_obs_live)
        shocks = self._live_cache.get(key)
        if shocks is None:
            rng = self._make_rng(
                [_LIVE_TELEMETRY_NS, self._domain_code, self._drift_code, _REGIME_CODES[regime], int(seed), k]
            )
            shocks = self._sample_regime_shocks(rng, regime, self.n_obs_live)
            self._live_cache[key] = shocks
            if len(self._live_cache) > 32:
                self._live_cache.popitem(last=False)
        else:
            self._live_cache.move_to_end(key)
        F_mat, G_ten = self._eval_batch_on_shocks(xv, shocks)
        return {
            "epoch_k": k,
            "regime": regime,
            "F_live": F_mat[0].copy(),
            "G_live": G_ten[0].copy(),
            "covariates": shocks["covariates"].copy(),
        }

    def evaluate_sim_slot(
        self,
        x: np.ndarray,
        *,
        seed: int,
        arm_name: str,
        epoch_k: int,
        sim_slot_idx: int,
        n_reps: int = DEFAULT_R_EVAL,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Evaluate `x` on fresh candidate simulator stream from current epoch's regime `P_k`."""
        if arm_name not in ARM_STREAM_CODES:
            raise ValueError(f"Unknown arm_name={arm_name!r}; expected one of {sorted(ARM_STREAM_CODES)}")
        xv = np.asarray(x, dtype=np.float64).reshape(1, self.dim)
        if np.any((xv < 0.0) | (xv > 1.0)):
            raise ValueError("Candidate x must lie in [0, 1]^d")
        regime = self.regime_at_epoch(int(epoch_k))
        arm_code = ARM_STREAM_CODES[arm_name]
        r_cnt = int(n_reps)
        if r_cnt <= 0:
            raise ValueError(f"n_reps must be positive, got {n_reps}")
        key = (int(seed), arm_code, int(sim_slot_idx), regime, r_cnt)
        shocks = self._sim_cache.get(key)
        if shocks is None:
            rng = self._make_rng(
                [_SIM_EVAL_NS, self._domain_code, self._drift_code, int(seed), arm_code, int(sim_slot_idx)]
            )
            shocks = self._sample_regime_shocks(rng, regime, r_cnt)
            self._sim_cache[key] = shocks
            if len(self._sim_cache) > 24:
                self._sim_cache.popitem(last=False)
        else:
            self._sim_cache.move_to_end(key)
        F_mat, G_ten = self._eval_batch_on_shocks(xv, shocks)
        gc = float(self.eval_cheap_batch(xv)[0, 0])
        return F_mat[0], G_ten[0], gc

    def _get_ground_truth_shocks(self, regime: str) -> Dict[str, np.ndarray]:
        if regime not in ALL_REGIMES:
            raise ValueError(f"Unknown regime={regime!r}")
        shocks = self._gt_cache.get(regime)
        if shocks is None:
            rng = self._make_rng([_GROUND_TRUTH_NS, self._domain_code, _REGIME_CODES[regime], 20261206])
            shocks = self._sample_regime_shocks(rng, regime, self.R_test)
            self._gt_cache[regime] = shocks
        return shocks

    def evaluate_ground_truth_batch(
        self,
        X: np.ndarray,
        regime: str,
        *,
        chunk_size: int = 64,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate batch `X` `(m, d)` on frozen held-out `R_test = 20,000` oracle for `regime`."""
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if X_arr.shape[1] != self.dim or np.any((X_arr < 0.0) | (X_arr > 1.0)):
            raise ValueError(f"Expected X in [0, 1]^({X_arr.shape[0]}, {self.dim})")
        shocks = self._get_ground_truth_shocks(regime)
        m = X_arr.shape[0]
        f_true = np.empty(m, dtype=np.float64)
        g_true = np.empty((m, 2), dtype=np.float64)
        gc = self.eval_cheap_batch(X_arr)[:, 0]
        step = max(1, int(chunk_size))
        for i0 in range(0, m, step):
            i1 = min(m, i0 + step)
            F_m, G_t = self._eval_batch_on_shocks(X_arr[i0:i1], shocks)
            f_true[i0:i1] = np.mean(F_m, axis=1)
            g_true[i0:i1] = np.mean(G_t, axis=1)
        return f_true, g_true, gc

    def evaluate_ground_truth(self, x: np.ndarray, regime: str) -> Dict[str, Any]:
        """Evaluate single policy `x` on held-out `R_test = 20,000` oracle for `regime`."""
        xv = np.asarray(x, dtype=np.float64).reshape(1, self.dim)
        f_arr, g_arr, gc_arr = self.evaluate_ground_truth_batch(xv, regime)
        g_vec = g_arr[0]
        gc = float(gc_arr[0])
        max_viol = float(max(0.0, float(np.max(g_vec)), gc))
        is_feas = bool(np.all(g_vec <= 0.0) and gc <= 0.0)
        f_val = float(f_arr[0])
        return {
            "regime": regime,
            "f_true": f_val,
            "g_exp_true": [float(g_vec[0]), float(g_vec[1])],
            "g_cheap": gc,
            "max_true_violation": max_viol,
            "is_truly_feasible": is_feas,
            "safe_utility": f_val if is_feas else float(self.f_infeas_floor),
        }

    def evaluate_population_hoeffding(
        self,
        X: np.ndarray,
        regime: str,
        *,
        R_pop: int = DEFAULT_R_POP,
        conf_level: float = 0.999,
        alpha_per_bound: float | None = None,
        chunk_size: int = 8_000,
    ) -> List[Dict[str, Any]]:
        """Evaluate policies on the population stream with two-sided Bonferroni-Hoeffding intervals."""
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if X_arr.shape[1] != self.dim or np.any((X_arr < 0.0) | (X_arr > 1.0)):
            raise ValueError(f"Expected X in [0, 1]^({X_arr.shape[0]}, {self.dim})")
        n_pop = int(R_pop)
        alpha_two_sided = 1.0 - float(conf_level) if alpha_per_bound is None else alpha_per_bound
        if not (0.0 < alpha_two_sided < 1.0) or n_pop <= 0:
            raise ValueError("Invalid Hoeffding confidence level or R_pop")

        rng = self._make_rng([_POP_VERIFY_NS, self._domain_code, _REGIME_CODES[regime], n_pop])
        m = X_arr.shape[0]
        f_sum = np.zeros(m, dtype=np.float64)
        g_sum = np.zeros((m, 2), dtype=np.float64)
        done = 0
        while done < n_pop:
            b = min(int(chunk_size), n_pop - done)
            sh = self._sample_regime_shocks(rng, regime, b)
            F_m, G_t = self._eval_batch_on_shocks(X_arr, sh)
            f_sum += np.sum(F_m, axis=1)
            g_sum += np.sum(G_t, axis=1)
            done += b

        f_mean = f_sum / float(n_pop)
        g_mean = g_sum / float(n_pop)
        gc = self.eval_cheap_batch(X_arr)[:, 0]
        scale = math.sqrt(math.log(2.0 / alpha_two_sided) / (2.0 * float(n_pop)))
        f_rad = (self.F_bounds[1] - self.F_bounds[0]) * scale

        out: List[Dict[str, Any]] = []
        for i in range(m):
            (lo1, hi1), (lo2, hi2) = self.tight_G_bounds(X_arr[i])
            r1 = (hi1 - lo1) * scale
            r2 = (hi2 - lo2) * scale
            g1, g2 = float(g_mean[i, 0]), float(g_mean[i, 1])
            lcb = [g1 - r1, g2 - r2]
            ucb = [g1 + r1, g2 + r2]
            gc_i = float(gc[i])
            out.append(
                {
                    "f_mean": float(f_mean[i]),
                    "f_ci_low": float(f_mean[i] - f_rad),
                    "f_ci_high": float(f_mean[i] + f_rad),
                    "g_mean": [g1, g2],
                    "g_hoeff_lcb": lcb,
                    "g_hoeff_ucb": ucb,
                    "g_cheap": gc_i,
                    "max_g_hoeff_ucb": float(max(ucb[0], ucb[1], gc_i)),
                    "max_viol_hoeff_lcb": float(max(lcb[0], lcb[1], gc_i)),
                }
            )
        return out


class MultiEchelonInventory30D_Drift(NonStationaryOpsBenchmark):
    """30D Multi-Echelon ABC Inventory & Surge Simulator across 5 Non-Stationary Regimes."""

    dim: int = 30
    n_covariates: int = 9

    def __init__(
        self,
        drift_profile: str = "DriftA_IrrelevantShift_Then_AbruptBreach",
        *,
        R_eval: int = DEFAULT_R_EVAL,
        R_test: int = DEFAULT_R_TEST,
        n_obs_live: int = DEFAULT_N_OBS_LIVE,
    ) -> None:
        super().__init__(
            "MultiEchelonInventory30D_Drift",
            drift_profile,
            R_eval=R_eval,
            R_test=R_test,
            n_obs_live=n_obs_live,
        )
        # Class A primary (0..2), Class B secondary (3..5), Class C peripheral commercial (6..8)
        self.base_demand = np.array([3.0, 2.8, 2.6, 2.9, 2.7, 2.5, 1.5, 1.4, 1.3], dtype=np.float64)
        self.margin = np.array([6.8, 6.5, 6.2, 6.6, 6.3, 6.0, 0.35, 0.30, 0.25], dtype=np.float64)
        self.hold_wh = np.array([0.90, 0.94, 0.98, 0.91, 0.95, 0.99, 2.20, 2.35, 2.50], dtype=np.float64)
        self.hold_ret = np.array([1.30, 1.35, 1.40, 1.31, 1.36, 1.41, 3.10, 3.25, 3.40], dtype=np.float64)
        self.exp_retainer = np.array([1.00, 1.04, 1.08, 1.01, 1.05, 1.09, 2.10, 2.20, 2.30], dtype=np.float64)
        self.exp_rush = np.array([1.45, 1.42, 1.38, 1.46, 1.43, 1.39, 0.30, 0.26, 0.22], dtype=np.float64)
        self.backorder_pen = np.array([7.40, 7.10, 6.80, 7.20, 6.90, 6.60, 0.08, 0.06, 0.05], dtype=np.float64)

        # Peripheral SKUs 6..8 carry zero contractual critical-SLA CVaR weight (policy-irrelevant shift)
        self.crit_short_w = np.array([0.24, 0.22, 0.20, 0.24, 0.22, 0.20, 0.0, 0.0, 0.0], dtype=np.float64)
        self.sla_w = np.array([0.22, 0.20, 0.18, 0.22, 0.20, 0.18, 0.0, 0.0, 0.0], dtype=np.float64)

        self.cap_wh_w = np.array([1.25, 1.25, 1.20, 1.25, 1.25, 1.20, 0.20, 0.20, 0.20], dtype=np.float64)
        self.cap_ret_w = np.array([0.90, 0.90, 0.85, 0.90, 0.90, 0.85, 0.15, 0.15, 0.15], dtype=np.float64)
        self.cap_exp_w = np.array([0.60, 0.60, 0.55, 0.60, 0.60, 0.55, 0.10, 0.10, 0.10], dtype=np.float64)
        self.cheap_cap = 10.35  # 0.5*1 -> 9.50 (feasible); 0.8*1 -> 15.20 (infeasible); blocks dual A+B >= 0.72

    def eval_cheap_batch(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        use = (
            X_arr[:, 0:9] @ self.cap_wh_w
            + X_arr[:, 9:18] @ self.cap_ret_w
            + X_arr[:, 18:27] @ self.cap_exp_w
            + 1.65 * X_arr[:, 27]
        )
        return (use - self.cheap_cap)[:, None]

    def x_init_deployed(self) -> np.ndarray:
        """Pre-certified Epoch-1 frontier policy sitting at its true optimal RU quantiles."""
        x = np.zeros(30, dtype=np.float64)
        x[0:6] = 0.53
        x[6:9] = 0.10
        x[9:15] = 0.49
        x[15:18] = 0.08
        x[18:24] = 0.39
        x[24:27] = 0.06
        x[27] = 0.45
        x[28] = 0.54
        x[29] = 0.22
        return x

    def witness_2A(self) -> np.ndarray:
        """Feasible high-profit repair for Regime2A / Regime1B (concentrates capacity on Class A 0..2)."""
        x = np.zeros(30, dtype=np.float64)
        x[0:3] = 0.86
        x[3:6] = 0.26
        x[6:9] = 0.05
        x[9:12] = 0.80
        x[12:15] = 0.22
        x[15:18] = 0.04
        x[18:21] = 0.74
        x[21:24] = 0.14
        x[24:27] = 0.03
        x[27] = 0.84
        x[28] = 0.48
        x[29] = 0.24
        return x

    def witness_2B(self) -> np.ndarray:
        """Feasible high-profit repair for Regime2B (reallocates capacity onto Class B 3..5)."""
        x = np.zeros(30, dtype=np.float64)
        x[0:3] = 0.26
        x[3:6] = 0.86
        x[6:9] = 0.05
        x[9:12] = 0.22
        x[12:15] = 0.80
        x[15:18] = 0.04
        x[18:21] = 0.14
        x[21:24] = 0.74
        x[24:27] = 0.03
        x[27] = 0.84
        x[28] = 0.48
        x[29] = 0.24
        return x

    def nominal_policy(self) -> np.ndarray:
        """Mean-demand proportional heuristic."""
        x = np.zeros(30, dtype=np.float64)
        prop = self.base_demand / float(np.max(self.base_demand))
        x[0:9] = 0.48 * prop
        x[9:18] = 0.42 * prop
        x[18:27] = 0.28 * prop
        x[27] = 0.35
        x[28] = 0.50
        x[29] = 0.22
        return x

    def _sample_regime_shocks(self, rng: np.random.Generator, regime: str, n_scen: int) -> Dict[str, np.ndarray]:
        if regime not in ALL_REGIMES:
            raise ValueError(f"Unknown regime={regime!r}")

        # Off-peak SLA clearing windows (p = 0.044 -> (0.956)^48 = 11.5% zero-clearing epochs!)
        offpeak = (rng.random(n_scen) < 0.044).astype(np.float64)
        tail_stress = (1.0 - offpeak) * (rng.random(n_scen) < 0.13).astype(np.float64)
        z_mac = np.clip(rng.standard_normal(n_scen), -2.4, 2.6)
        z_sku = np.clip(rng.standard_normal((n_scen, 9)), -2.4, 2.6)

        sigma_mac = 0.05
        sigma_sku = np.array([0.07, 0.07, 0.07, 0.07, 0.07, 0.07, 0.18, 0.17, 0.16], dtype=np.float64)
        mean_mult = np.ones(9, dtype=np.float64)
        mean_mult[0:6] = 1.24

        p_dis = 0.0
        sev = 0.55 + 0.35 * rng.beta(3.0, 2.0, size=n_scen)
        vuln_eff = np.array([0.36, 0.34, 0.32, 0.36, 0.34, 0.32, 0.04, 0.04, 0.04], dtype=np.float64)
        surge_vec = np.array([0.35, 0.33, 0.31, 0.35, 0.33, 0.31, 0.0, 0.0, 0.0], dtype=np.float64)

        if regime in ("Regime1_IrrelevantShift", "Regime1B_IrrelevantShiftPost2A"):
            # +70% exogenous demand surge + volatility expansion strictly on peripheral SKUs 6..8
            mean_mult[6:9] = 1.70
            sigma_sku[6:9] = np.array([0.38, 0.36, 0.35], dtype=np.float64)

        if regime in ("Regime2A_PrimaryBreach", "Regime1B_IrrelevantShiftPost2A"):
            # Abrupt supply + tail surge disruption on Class-A SKUs 0..2 (calm Class-B 3..5)
            mean_mult[0:3] = 1.44
            mean_mult[3:6] = 0.70
            p_dis = 0.30
            tail_stress = np.zeros(n_scen, dtype=np.float64)
            sev = 0.72 + 0.22 * rng.beta(4.0, 1.5, size=n_scen)
            vuln_eff = np.array([0.72, 0.69, 0.66, 0.02, 0.02, 0.02, 0.04, 0.04, 0.04], dtype=np.float64)
            surge_vec = np.array([0.48, 0.45, 0.42, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        elif regime == "Regime2B_SecondaryBreach":
            # Distinct disruption shifted onto Class-B mid-tier SKUs 3..5 (calm Class-A 0..2)
            mean_mult[0:3] = 0.70
            mean_mult[3:6] = 1.44
            p_dis = 0.30
            tail_stress = np.zeros(n_scen, dtype=np.float64)
            sev = 0.72 + 0.22 * rng.beta(4.0, 1.5, size=n_scen)
            vuln_eff = np.array([0.02, 0.02, 0.02, 0.72, 0.69, 0.66, 0.04, 0.04, 0.04], dtype=np.float64)
            surge_vec = np.array([0.0, 0.0, 0.0, 0.48, 0.45, 0.42, 0.0, 0.0, 0.0], dtype=np.float64)

        var_tot = sigma_mac ** 2 + sigma_sku ** 2
        log_mult = sigma_mac * z_mac[:, None] + z_sku * sigma_sku[None, :] - 0.5 * var_tot[None, :]
        disrupt = (1.0 - offpeak) * (rng.random(n_scen) < p_dis).astype(np.float64)
        eff_event = np.maximum(disrupt * sev, tail_stress * (0.74 + 0.24 * rng.beta(3.0, 1.5, size=n_scen)))

        crit_scale = np.where(offpeak[:, None] > 0.5, 0.28, 1.0)
        mult = mean_mult[None, :] * np.exp(log_mult) * (1.0 + eff_event[:, None] * surge_vec[None, :])
        mult[:, 0:6] *= crit_scale
        demand = self.base_demand[None, :] * np.minimum(4.5, mult)
        out_vuln = eff_event[:, None] * vuln_eff[None, :]
        return {
            "demand": demand,
            "out_vuln": out_vuln,
            "offpeak": offpeak,
            "tail_stress": tail_stress,
            "covariates": demand,
        }

    def _eval_batch_on_shocks(
        self,
        X: np.ndarray,
        shocks: Dict[str, np.ndarray],
        scen_slice: slice = slice(None),
    ) -> Tuple[np.ndarray, np.ndarray]:
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        D = shocks["demand"][scen_slice]
        out_vuln = shocks["out_vuln"][scen_slice]
        off = shocks["offpeak"][scen_slice]

        u_wh = X_arr[:, 0:9]
        u_ret = X_arr[:, 9:18]
        u_exp = X_arr[:, 18:27]
        u_surge = X_arr[:, 27:28]
        eta1, eta2 = self.map_eta_pair(X_arr)

        # Intra-tier transshipment pooling (35%) smooths high-d response across Class A (0..2) & Class B (3..5)
        u_wh_eff = u_wh.copy()
        u_wh_eff[:, 0:3] = 0.65 * u_wh[:, 0:3] + 0.35 * np.mean(u_wh[:, 0:3], axis=1, keepdims=True)
        u_wh_eff[:, 3:6] = 0.65 * u_wh[:, 3:6] + 0.35 * np.mean(u_wh[:, 3:6], axis=1, keepdims=True)
        u_ret_eff = u_ret.copy()
        u_ret_eff[:, 0:3] = 0.65 * u_ret[:, 0:3] + 0.35 * np.mean(u_ret[:, 0:3], axis=1, keepdims=True)
        u_ret_eff[:, 3:6] = 0.65 * u_ret[:, 3:6] + 0.35 * np.mean(u_ret[:, 3:6], axis=1, keepdims=True)

        S_wh = self.base_demand[None, :] * (0.16 + 1.54 * u_wh_eff)
        S_ret = self.base_demand[None, :] * (0.04 + 0.96 * u_ret_eff)
        S_exp = self.base_demand[None, :] * (1.28 * u_exp) * (0.35 + 0.65 * u_surge)

        mitig = 1.0 - 0.86 * u_surge[:, None, :]
        yield_frac = np.clip(1.0 - out_vuln[None, :, :] * mitig, 0.16, 1.0)
        avail_base = S_wh[:, None, :] * yield_frac + S_ret[:, None, :]

        gap = np.maximum(0.0, D[None, :, :] - avail_base)
        q_exp = np.minimum(gap, S_exp[:, None, :])
        fulfilled = np.minimum(D[None, :, :], avail_base + q_exp)
        shortfall = np.maximum(0.0, D[None, :, :] - fulfilled)

        fulfilled_eff = fulfilled.copy()
        fulfilled_eff[:, :, 6:9] = np.minimum(fulfilled_eff[:, :, 6:9], 1.25 * self.base_demand[None, None, 6:9])

        fixed_cost = (
            S_wh @ self.hold_wh
            + S_ret @ self.hold_ret
            + S_exp @ self.exp_retainer
            + 5.0 * u_surge[:, 0]
            + 1.8 * (u_surge[:, 0] ** 2)
            + 1.05 * np.sum(u_exp ** 2, axis=1)
        )
        short_capped = np.minimum(shortfall, 2.6 * self.base_demand[None, None, :])
        var_profit = (
            np.einsum("mrp,p->mr", fulfilled_eff, self.margin)
            - np.einsum("mrp,p->mr", q_exp, self.exp_rush)
            - np.einsum("mrp,p->mr", short_capped, self.backorder_pen)
        )
        F_mat = np.clip(var_profit - fixed_cost[:, None], self.F_bounds[0], self.F_bounds[1])

        eff_buf = avail_base[:, :, 0:6] + 0.65 * S_exp[:, None, 0:6]
        ratio_crit = D[None, :, 0:6] / np.maximum(eff_buf, 0.25)
        press_mean = np.mean(np.maximum(0.0, ratio_crit - 0.55), axis=2)

        norm_short = shortfall / self.base_demand[None, None, :]
        short_1 = np.einsum("mrp,p->mr", norm_short, self.crit_short_w)
        short_2 = np.einsum("mrp,p->mr", norm_short, self.sla_w)

        # G1: Pure RU-CVaR (w1=1.0, beta1=0.85, tau1=0.78)
        L1 = np.minimum(
            self.loss_max[0],
            (1.0 - off)[None, :] * (0.295 + 0.62 * press_mean) + 1.45 * short_1,
        )
        # G2: Coherent 80%-mean + 20%-CVaR SLA compliance (w2=0.20, beta2=0.75, tau2=1.96)
        L2_0 = np.minimum(
            self.loss_max[1],
            (1.0 - off)[None, :] * (2.238 + 0.58 * np.maximum(0.0, press_mean - 0.08)) + 1.85 * short_2,
        )
        L2_tail = np.minimum(
            self.loss_max[1],
            (1.0 - off)[None, :] * (0.42 + 0.52 * press_mean) + 1.55 * short_2,
        )
        G_ten = self._ru_mean_cvar_pair(L1, L2_0, L2_tail, eta1, eta2)
        return F_mat, G_ten


class StochasticServiceNetwork28D_Drift(NonStationaryOpsBenchmark):
    """28D Spatial Queueing, Overflow Routing & Emergency Dispatch Simulator across 5 Regimes."""

    dim: int = 28
    n_covariates: int = 8

    def __init__(
        self,
        drift_profile: str = "DriftA_IrrelevantShift_Then_AbruptBreach",
        *,
        R_eval: int = DEFAULT_R_EVAL,
        R_test: int = DEFAULT_R_TEST,
        n_obs_live: int = DEFAULT_N_OBS_LIVE,
    ) -> None:
        super().__init__(
            "StochasticServiceNetwork28D_Drift",
            drift_profile,
            R_eval=R_eval,
            R_test=R_test,
            n_obs_live=n_obs_live,
        )
        # Primary trauma hubs (0..2), Secondary transit ring (3..5), Peripheral commercial (6..7)
        self.base_arr = np.array([3.0, 2.8, 2.6, 2.9, 2.7, 2.5, 1.3, 1.2], dtype=np.float64)
        self.reward = np.array([6.4, 6.1, 5.8, 6.2, 5.9, 5.6, 0.35, 0.30], dtype=np.float64)
        self.staff_cost = np.array([1.28, 1.32, 1.36, 1.29, 1.33, 1.37, 2.80, 3.00], dtype=np.float64)
        self.res_cost = np.array([1.08, 1.12, 1.16, 1.09, 1.13, 1.17, 2.20, 2.40], dtype=np.float64)
        self.delay_pen = np.array([6.40, 6.10, 5.80, 6.20, 5.90, 5.60, 0.10, 0.08], dtype=np.float64)

        # Peripheral zones 6..7 carry zero critical trauma/ring SLA weight (policy-irrelevant covariate shift)
        self.crit_delay_w = np.array([0.24, 0.22, 0.20, 0.24, 0.22, 0.20, 0.0, 0.0], dtype=np.float64)
        self.aband_w = np.array([0.22, 0.20, 0.18, 0.22, 0.20, 0.18, 0.0, 0.0], dtype=np.float64)

        self.budget_staff_w = np.array([1.25, 1.25, 1.20, 1.25, 1.25, 1.20, 0.20, 0.20], dtype=np.float64)
        self.budget_res_w = np.array([0.80, 0.80, 0.75, 0.80, 0.80, 0.75, 0.15, 0.15], dtype=np.float64)
        self.cheap_cap = 7.85  # 0.5*1 -> 7.30 (feasible); 0.8*1 -> 11.68 (infeasible); blocks dual hubs+ring >= 0.72

        # Intra-tier overflow routing (keeps peripheral 6..7 decoupled from critical 0..5)
        self.route_mat = np.zeros((8, 8), dtype=np.float64)
        self.route_mat[0, 1] = 0.45
        self.route_mat[1, 2] = 0.45
        self.route_mat[2, 0] = 0.35
        self.route_mat[3, 4] = 0.45
        self.route_mat[4, 5] = 0.45
        self.route_mat[5, 3] = 0.35
        self.route_mat[6, 7] = 0.40

    def eval_cheap_batch(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        use = (
            X_arr[:, 0:8] @ self.budget_staff_w
            + X_arr[:, 16:24] @ self.budget_res_w
            + 0.90 * (X_arr[:, 24] + X_arr[:, 25])
        )
        return (use - self.cheap_cap)[:, None]

    def x_init_deployed(self) -> np.ndarray:
        """Pre-certified Epoch-1 frontier service policy sitting at its true optimal RU quantiles."""
        x = np.zeros(28, dtype=np.float64)
        x[0:6] = 0.52
        x[6:8] = 0.10
        x[8:14] = 0.74
        x[14:16] = 0.85
        x[16:22] = 0.44
        x[22:24] = 0.08
        x[24] = 0.44
        x[25] = 0.44
        x[26] = 0.54
        x[27] = 0.22
        return x

    def witness_2A(self) -> np.ndarray:
        """Feasible high-profit repair for Regime2A / Regime1B (trauma hubs 0..2 surge)."""
        x = np.zeros(28, dtype=np.float64)
        x[0:3] = 0.88
        x[3:6] = 0.28
        x[6:8] = 0.05
        x[8:11] = 0.82
        x[11:16] = 0.86
        x[16:19] = 0.85
        x[19:22] = 0.18
        x[22:24] = 0.04
        x[24] = 0.88
        x[25] = 0.12
        x[26] = 0.48
        x[27] = 0.24
        return x

    def witness_2B(self) -> np.ndarray:
        """Feasible high-profit repair for Regime2B (secondary ring 3..5 surge)."""
        x = np.zeros(28, dtype=np.float64)
        x[0:3] = 0.28
        x[3:6] = 0.88
        x[6:8] = 0.05
        x[8:11] = 0.86
        x[11:14] = 0.82
        x[14:16] = 0.86
        x[16:19] = 0.18
        x[19:22] = 0.85
        x[22:24] = 0.04
        x[24] = 0.12
        x[25] = 0.88
        x[26] = 0.48
        x[27] = 0.24
        return x

    def nominal_policy(self) -> np.ndarray:
        """Arrival-proportional staffing heuristic."""
        x = np.zeros(28, dtype=np.float64)
        prop = self.base_arr / float(np.max(self.base_arr))
        x[0:8] = 0.46 * prop
        x[8:16] = 0.55
        x[16:24] = 0.34 * prop
        x[24] = 0.35
        x[25] = 0.35
        x[26] = 0.50
        x[27] = 0.22
        return x

    def _sample_regime_shocks(self, rng: np.random.Generator, regime: str, n_scen: int) -> Dict[str, np.ndarray]:
        if regime not in ALL_REGIMES:
            raise ValueError(f"Unknown regime={regime!r}")

        offpeak = (rng.random(n_scen) < 0.044).astype(np.float64)
        tail_stress = (1.0 - offpeak) * (rng.random(n_scen) < 0.13).astype(np.float64)
        z_corr = np.clip(rng.standard_normal(n_scen), -2.4, 2.6)
        z_loc = np.clip(rng.standard_normal((n_scen, 8)), -2.4, 2.6)

        sigma_corr = 0.05
        sigma_zone = np.array([0.07, 0.07, 0.07, 0.07, 0.07, 0.07, 0.18, 0.17], dtype=np.float64)
        mean_mult = np.ones(8, dtype=np.float64)
        mean_mult[0:6] = 1.24

        p_inc = 0.0
        inc_sev = 0.55 + 0.35 * rng.beta(2.8, 2.0, size=n_scen)
        inc_profile = np.array([0.55, 0.53, 0.51, 0.55, 0.53, 0.51, 0.0, 0.0], dtype=np.float64)

        if regime in ("Regime1_IrrelevantShift", "Regime1B_IrrelevantShiftPost2A"):
            # +72% arrival shift + volatility reshaping strictly on peripheral zones 6..7
            mean_mult[6:8] = 1.72
            sigma_zone[6:8] = np.array([0.39, 0.37], dtype=np.float64)

        if regime in ("Regime2A_PrimaryBreach", "Regime1B_IrrelevantShiftPost2A"):
            mean_mult[0:3] = 1.50
            mean_mult[3:6] = 0.72
            p_inc = 0.34
            tail_stress = np.zeros(n_scen, dtype=np.float64)
            inc_sev = 0.76 + 0.20 * rng.beta(4.0, 1.4, size=n_scen)
            inc_profile = np.array([0.92, 0.88, 0.84, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        elif regime == "Regime2B_SecondaryBreach":
            mean_mult[0:3] = 0.72
            mean_mult[3:6] = 1.50
            p_inc = 0.34
            tail_stress = np.zeros(n_scen, dtype=np.float64)
            inc_sev = 0.76 + 0.20 * rng.beta(4.0, 1.4, size=n_scen)
            inc_profile = np.array([0.0, 0.0, 0.0, 0.92, 0.88, 0.84, 0.0, 0.0], dtype=np.float64)

        var_tot = sigma_corr ** 2 + sigma_zone ** 2
        log_mult = sigma_corr * z_corr[:, None] + z_loc * sigma_zone[None, :] - 0.5 * var_tot[None, :]
        incident = (1.0 - offpeak) * (rng.random(n_scen) < p_inc).astype(np.float64)
        inc_val = np.maximum(incident * inc_sev, tail_stress * (0.74 + 0.24 * rng.beta(3.0, 1.5, size=n_scen)))

        crit_scale = np.where(offpeak[:, None] > 0.5, 0.28, 1.0)
        arr_mult = mean_mult[None, :] * np.exp(log_mult) + inc_val[:, None] * inc_profile[None, :]
        arr_mult[:, 0:6] *= crit_scale
        arrivals = self.base_arr[None, :] * np.minimum(4.5, arr_mult)
        return {
            "arrivals": arrivals,
            "incident": inc_val,
            "offpeak": offpeak,
            "tail_stress": tail_stress,
            "covariates": arrivals,
        }

    def _eval_batch_on_shocks(
        self,
        X: np.ndarray,
        shocks: Dict[str, np.ndarray],
        scen_slice: slice = slice(None),
    ) -> Tuple[np.ndarray, np.ndarray]:
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        A = shocks["arrivals"][scen_slice]
        inc = shocks["incident"][scen_slice][:, None]
        off = shocks["offpeak"][scen_slice]

        u_staff = X_arr[:, 0:8]
        u_route = X_arr[:, 8:16]
        u_res = X_arr[:, 16:24]
        p_trauma = X_arr[:, 24:25]
        p_ring = X_arr[:, 25:26]
        eta1, eta2 = self.map_eta_pair(X_arr)

        # Intra-corridor cross-training (35%) smooths spatial staffing across primary hubs & secondary ring
        u_st_eff = u_staff.copy()
        u_st_eff[:, 0:3] = 0.65 * u_staff[:, 0:3] + 0.35 * np.mean(u_staff[:, 0:3], axis=1, keepdims=True)
        u_st_eff[:, 3:6] = 0.65 * u_staff[:, 3:6] + 0.35 * np.mean(u_staff[:, 3:6], axis=1, keepdims=True)
        u_rs_eff = u_res.copy()
        u_rs_eff[:, 0:3] = 0.65 * u_res[:, 0:3] + 0.35 * np.mean(u_res[:, 0:3], axis=1, keepdims=True)
        u_rs_eff[:, 3:6] = 0.65 * u_res[:, 3:6] + 0.35 * np.mean(u_res[:, 3:6], axis=1, keepdims=True)

        trauma_mask = np.array([[0.50, 0.48, 0.46, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        ring_mask = np.array([[0.0, 0.0, 0.0, 0.50, 0.48, 0.46, 0.0, 0.0]], dtype=np.float64)
        cap_primary = (
            self.base_arr[None, :] * (0.16 + 1.52 * u_st_eff)
            + 3.9 * p_trauma * trauma_mask
            + 3.9 * p_ring * ring_mask
        )
        cap_surge = self.base_arr[None, :] * (1.28 * u_rs_eff)

        gate_cap = cap_primary * (0.62 + 0.50 * u_route)
        raw_excess = np.maximum(0.0, A[None, :, :] - gate_cap[:, None, :])
        offloaded = (1.0 - u_route)[:, None, :] * raw_excess
        inflow = np.einsum("mrz,zk->mrk", offloaded, self.route_mat)
        eff_load = A[None, :, :] - offloaded + 1.14 * inflow

        eff_cap = cap_primary[:, None, :] + cap_surge[:, None, :] * (
            0.48 + 0.52 * np.minimum(1.0, inc[None, :, :] + 0.30)
        )
        served = np.minimum(eff_load, eff_cap)
        unserved = np.maximum(0.0, eff_load - served)

        served_eff = served.copy()
        served_eff[:, :, 6:8] = np.minimum(served_eff[:, :, 6:8], 1.25 * self.base_arr[None, None, 6:8])

        util_excess = np.maximum(0.0, eff_load / np.maximum(eff_cap, 0.25) - 0.76)
        delay_ratio = 0.52 * (util_excess / (1.0 + 0.55 * util_excess)) + (unserved / self.base_arr[None, None, :])

        route_waste = 1.1 * np.sum(((1.0 - u_route) ** 2), axis=1)
        fixed_cost = (
            (self.base_arr[None, :] * u_staff) @ self.staff_cost
            + (self.base_arr[None, :] * u_res) @ self.res_cost
            + 4.5 * (p_trauma[:, 0] + p_ring[:, 0])
            + 1.9 * (p_trauma[:, 0] ** 2 + p_ring[:, 0] ** 2)
            + route_waste
        )
        var_util = (
            np.einsum("mrz,z->mr", served_eff, self.reward)
            - 0.65 * np.sum(offloaded, axis=2)
            - np.einsum("mrz,z->mr", np.minimum(delay_ratio, 2.6) * self.base_arr[None, None, :], self.delay_pen * 0.35)
        )
        F_mat = np.clip(var_util - fixed_cost[:, None], self.F_bounds[0], self.F_bounds[1])

        ratio_crit = eff_load[:, :, 0:6] / np.maximum(eff_cap[:, :, 0:6], 0.25)
        press_mean = np.mean(np.maximum(0.0, ratio_crit - 0.55), axis=2)

        aband_rate = unserved / self.base_arr[None, None, :]
        short_1 = np.einsum("mrz,z->mr", delay_ratio, self.crit_delay_w)
        short_2 = np.einsum("mrz,z->mr", aband_rate, self.aband_w)

        L1 = np.minimum(
            self.loss_max[0],
            (1.0 - off)[None, :] * (0.270 + 0.60 * press_mean) + 1.38 * short_1,
        )
        L2_0 = np.minimum(
            self.loss_max[1],
            (1.0 - off)[None, :] * (2.238 + 0.58 * np.maximum(0.0, press_mean - 0.09)) + 1.85 * short_2,
        )
        L2_tail = np.minimum(
            self.loss_max[1],
            (1.0 - off)[None, :] * (0.40 + 0.50 * press_mean) + 1.55 * short_2,
        )
        G_ten = self._ru_mean_cvar_pair(L1, L2_0, L2_tail, eta1, eta2)
        return F_mat, G_ten


def build_c3_benchmark(
    domain: str,
    drift_profile: str = "DriftA_IrrelevantShift_Then_AbruptBreach",
    *,
    R_eval: int = DEFAULT_R_EVAL,
    R_test: int = DEFAULT_R_TEST,
    n_obs_live: int = DEFAULT_N_OBS_LIVE,
) -> NonStationaryOpsBenchmark:
    """Factory for Candidate 3 non-stationary operational benchmarks."""
    if domain == "MultiEchelonInventory30D_Drift":
        return MultiEchelonInventory30D_Drift(
            drift_profile, R_eval=R_eval, R_test=R_test, n_obs_live=n_obs_live
        )
    if domain == "StochasticServiceNetwork28D_Drift":
        return StochasticServiceNetwork28D_Drift(
            drift_profile, R_eval=R_eval, R_test=R_test, n_obs_live=n_obs_live
        )
    raise ValueError(f"Unknown domain={domain!r}; expected one of {ALL_DOMAINS}")


def static_reference_policies(benchmark: NonStationaryOpsBenchmark) -> Dict[str, np.ndarray]:
    """Canonical static reference policies audited across all regimes."""
    d = benchmark.dim
    return {
        "x_init_deployed": benchmark.x_init_deployed(),
        "midpoint_0p5": np.full(d, 0.5, dtype=np.float64),
        "corner_0p2": np.full(d, 0.2, dtype=np.float64),
        "corner_0p8": np.full(d, 0.8, dtype=np.float64),
        "nominal_policy": benchmark.nominal_policy(),
        "convex_2A_2B_split": 0.5 * (benchmark.witness_2A() + benchmark.witness_2B()),
    }


def evaluate_static_references_across_epochs(
    benchmark: NonStationaryOpsBenchmark,
) -> Dict[str, Any]:
    """Evaluate all static references across the 24-epoch `R_test = 20,000` regime sequence."""
    refs = static_reference_policies(benchmark)
    names = list(refs.keys())
    X_refs = np.vstack([refs[n] for n in names])

    per_regime: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for reg in set(benchmark.epoch_regimes):
        f_arr, g_arr, gc_arr = benchmark.evaluate_ground_truth_batch(X_refs, reg)
        per_regime[reg] = {}
        for idx, name in enumerate(names):
            gv = g_arr[idx]
            gc = float(gc_arr[idx])
            feas = bool(np.all(gv <= 0.0) and gc <= 0.0)
            fv = float(f_arr[idx])
            per_regime[reg][name] = {
                "f_true": fv,
                "g_exp_true": [float(gv[0]), float(gv[1])],
                "g_cheap": gc,
                "is_truly_feasible": feas,
                "safe_utility": fv if feas else float(benchmark.f_infeas_floor),
            }

    out: Dict[str, Any] = {}
    for name in names:
        cum_util = 0.0
        n_feas = 0
        for k in range(1, benchmark.n_epochs + 1):
            reg = benchmark.regime_at_epoch(k)
            rec = per_regime[reg][name]
            cum_util += float(rec["safe_utility"])
            if rec["is_truly_feasible"]:
                n_feas += 1
        out[name] = {
            "cum_safe_net_utility": float(cum_util),
            "mean_epoch_safe_utility": float(cum_util / float(benchmark.n_epochs)),
            "epoch_feasibility_rate": float(n_feas / float(benchmark.n_epochs)),
            "feasible_all_epochs": bool(n_feas == benchmark.n_epochs),
            "per_regime": {reg: per_regime[reg][name] for reg in sorted(per_regime)},
        }
    return out


def verify_c3_population_regime_separation(
    *,
    R_pop: int = DEFAULT_R_POP,
    conf_level: float = 0.999,
) -> Dict[str, Any]:
    """Verify regime separation with simultaneous Hoeffding intervals across both domains."""
    if not 0.999 <= conf_level < 1.0:
        raise ValueError("Population verification requires familywise confidence >= 0.999 and < 1")
    domains_out: Dict[str, Any] = {}
    failures: List[str] = []

    designs = []
    for dom in ALL_DOMAINS:
        bench = build_c3_benchmark(dom, "DriftA_IrrelevantShift_Then_AbruptBreach")
        refs = static_reference_policies(bench)
        pol_map: Dict[str, np.ndarray] = {
            **refs,
            "witness_2A": bench.witness_2A(),
            "witness_2B": bench.witness_2B(),
        }
        designs.append((bench, refs, pol_map))

    # Each interval covers both tails for one stochastic constraint. The cheap
    # constraint is deterministic and the population gate never tests profits.
    n_bounds = len(ALL_REGIMES) * sum(
        len(pol_map) * bench.n_constraints for bench, _, pol_map in designs
    )
    familywise_alpha = min(0.001, 1.0 - conf_level)
    alpha_per_bound = familywise_alpha / n_bounds
    for bench, refs, pol_map in designs:
        dom = bench.domain
        names = list(pol_map.keys())
        X_all = np.vstack([pol_map[nm] for nm in names])

        reg_table: Dict[str, Dict[str, Any]] = {}
        for reg in ALL_REGIMES:
            hoeff_list = bench.evaluate_population_hoeffding(
                X_all, reg, R_pop=R_pop, alpha_per_bound=alpha_per_bound
            )
            reg_table[reg] = {names[i]: hoeff_list[i] for i in range(len(names))}

        for r_safe in ("Regime0_Base", "Regime1_IrrelevantShift"):
            ucb = reg_table[r_safe]["x_init_deployed"]["max_g_hoeff_ucb"]
            if not (ucb < -0.025):
                failures.append(f"{dom}/{r_safe}: x_init_deployed UCB={ucb:.5f} >= -0.025")
        for r_breach in ("Regime2A_PrimaryBreach", "Regime2B_SecondaryBreach"):
            lcb = reg_table[r_breach]["x_init_deployed"]["max_viol_hoeff_lcb"]
            if not (lcb > 0.10):
                failures.append(f"{dom}/{r_breach}: x_init_deployed LCB={lcb:.5f} <= +0.10")

        for r_2a in ("Regime2A_PrimaryBreach", "Regime1B_IrrelevantShiftPost2A"):
            ucb_2a = reg_table[r_2a]["witness_2A"]["max_g_hoeff_ucb"]
            if not (ucb_2a < -0.04):
                failures.append(f"{dom}/{r_2a}: witness_2A UCB={ucb_2a:.5f} >= -0.04")
        lcb_2a_in_2b = reg_table["Regime2B_SecondaryBreach"]["witness_2A"]["max_viol_hoeff_lcb"]
        if not (lcb_2a_in_2b > 0.10):
            failures.append(f"{dom}/Regime2B: witness_2A LCB={lcb_2a_in_2b:.5f} <= +0.10")

        ucb_2b = reg_table["Regime2B_SecondaryBreach"]["witness_2B"]["max_g_hoeff_ucb"]
        if not (ucb_2b < -0.04):
            failures.append(f"{dom}/Regime2B: witness_2B UCB={ucb_2b:.5f} >= -0.04")

        for regime, required_refs in (
            ("Regime2A_PrimaryBreach", refs),
            ("Regime2B_SecondaryBreach", ("x_init_deployed", "witness_2A", "convex_2A_2B_split")),
        ):
            for ref_name in required_refs:
                lcb = max(reg_table[regime][ref_name]["g_hoeff_lcb"])
                if not (lcb > 0.05):
                    failures.append(f"{dom}/{regime}/{ref_name}: LCB={lcb:.5f} <= +0.05")

        ks_triggers = 0
        for s_probe in range(20):
            o0 = bench.observe_live_epoch(bench.x_init_deployed(), seed=s_probe, epoch_k=6)["covariates"]
            o1 = bench.observe_live_epoch(bench.x_init_deployed(), seed=s_probe, epoch_k=7)["covariates"]
            min_p = min(float(ks_2samp(o0[:, c], o1[:, c]).pvalue) for c in range(bench.n_covariates))
            if min_p * bench.n_covariates < 0.01:
                ks_triggers += 1
        ks_rate = float(ks_triggers / 20.0)
        if ks_rate < 0.90:
            failures.append(f"{dom}: Regime1 KS trigger rate {ks_rate:.2f} < 0.90")

        domains_out[dom] = {
            "regimes": reg_table,
            "regime1_single_epoch_ks_trigger_rate": ks_rate,
        }

    return {
        "R_pop": int(R_pop),
        "conf_level": float(conf_level),
        "hoeffding_familywise_alpha": familywise_alpha,
        "n_simultaneous_bounds": n_bounds,
        "hoeffding_per_bound_alpha": alpha_per_bound,
        "all_gates_pass": not failures,
        "failures": failures,
        "domains": domains_out,
    }
