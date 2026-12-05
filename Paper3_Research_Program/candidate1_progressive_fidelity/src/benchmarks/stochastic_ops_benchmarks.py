"""Method-Independent Stochastic Operational Simulators for Candidate 1 (`ECPF-SCBO`).

Implements two high-dimensional multi-scenario stochastic constrained operational domains,
each across two heavy-tailed / disruption regimes:
  1. `MultiEchelonInventory30D` (`d = 30`, `9*3 + 1 + 2`):
     9 heterogeneous ABC products x 3 controls (warehouse base-stock, retail safety buffer,
     expedite reserve) + 1 shared plant surge capacity + 2 Rockafellar-Uryasev CVaR
     auxiliary thresholds `(eta_1, eta_2)`.
  2. `StochasticServiceNetwork28D` (`d = 28`, `8*3 + 2 + 2`):
     8 spatially coupled service zones x 3 controls (staffing, overflow routing gate,
     rapid-response surge reserve) + 2 system-wide dispatch priorities + 2 Rockafellar-Uryasev
     CVaR auxiliary thresholds `(eta_1, eta_2)`.

Key Mathematical & Audit Contracts:
  - Strict deterministic per-scenario physical bounds `F_bounds = (L_F, U_F)` and
    `G_bounds = ((L_G1, U_G1), (L_G2, U_G2))` holding for EVERY `x in [0, 1]^d` and EVERY scenario.
  - Zero-leakage fresh per-candidate CRN streams seeded deterministically from
    `(domain, regime, stream_kind, seed, stream_idx)`, strictly disjoint from the held-out
    ground-truth oracle `evaluate_ground_truth(x)` (`R_test = 10,000`).
  - Anti-artifact geometry: `x = 0.5*1`, `0.2*1`, `0.8*1`, and naive equal/mean-demand
    nominal heuristics are either infeasible on `R_test` or far below achievable feasible objective.
"""

from __future__ import annotations

from collections import OrderedDict
import math
from typing import Any, Dict, Sequence, Tuple

import numpy as np
from scipy.stats.qmc import Sobol

ALL_DOMAINS: Tuple[str, ...] = ("MultiEchelonInventory30D", "StochasticServiceNetwork28D")
ALL_REGIMES: Tuple[str, ...] = ("RegimeA_HeteroscedasticRiskTight", "RegimeB_RareDisruptionTight")
C1_CELLS: Tuple[Tuple[str, str], ...] = tuple(
    (dom, reg) for dom in ALL_DOMAINS for reg in ALL_REGIMES
)

DEFAULT_FULL_R: int = 1024
DEFAULT_R_TEST: int = 10_000

_STREAM_KIND_CODES: Dict[str, int] = {
    "ref_crn": 101,
    "init": 202,
    "Full-R-SAAS-SCBO": 301,
    "Certified-Full-R-SAAS-SCBO": 302,
    "Certified-Fixed-Low-r-Verify": 303,
    "Certified-Fixed-Low-r-Verify-Audit": 304,
    "Uncertified-Progressive-SCBO": 305,
    "ECPF-SCBO": 306,
}
_GROUND_TRUTH_NAMESPACE: int = 918_273_645


def _clipped_payoff_diff_bounds(delta_fc: float, bv: float, span: float) -> Tuple[float, float]:
    """Enclose clipped differences using monotonicity and nonexpansiveness."""
    if bv == 0.0 and delta_fc == 0.0:
        return (0.0, 0.0)
    raw_lo = -delta_fc - bv
    raw_hi = -delta_fc + bv
    # Applying the same clip to both payoffs shrinks their difference toward zero.
    lo = max(-span, min(raw_lo, 0.0) - 1e-12)
    hi = min(span, max(raw_hi, 0.0) + 1e-12)
    return (lo, hi)


def sobol_unit_points(dim: int, n: int, seed: int) -> np.ndarray:
    """Warning-free scrambled Sobol sample of exact size `n` in `[0, 1]^dim`."""
    if n <= 0:
        return np.empty((0, dim), dtype=np.float64)
    m = max(1, int(math.ceil(math.log2(max(n, 2)))))
    pts = Sobol(d=int(dim), scramble=True, seed=int(seed) & 0x7FFFFFFF).random_base2(m)
    return pts[:n].copy()


def sobol_cheap_feasible_points(
    benchmark: "StochasticOpsBenchmark",
    n: int,
    seed: int,
) -> np.ndarray:
    """Generate `n` deterministic scrambled Sobol points satisfying `g_cheap(x) <= 0`."""
    accepted = []
    n_acc = 0
    batch = max(256, 4 * int(n))
    for attempt in range(32):
        cand = sobol_unit_points(benchmark.dim, batch, seed=int(seed) * 131 + attempt * 17 + 7)
        ok = cand[benchmark.eval_cheap_batch(cand)[:, 0] <= 0.0]
        if len(ok) > 0:
            accepted.append(ok)
            n_acc += len(ok)
        if n_acc >= n:
            return np.vstack(accepted)[:n].copy()
    raise RuntimeError(f"Could not sample {n} cheap-feasible Sobol points for {benchmark.domain}")


class StochasticOpsBenchmark:
    """Base interface for multi-scenario stochastic operational simulation benchmarks."""

    domain: str
    regime: str
    dim: int
    n_constraints: int = 2
    full_R: int = DEFAULT_FULL_R
    R_test: int = DEFAULT_R_TEST
    F_bounds: Tuple[float, float]
    G_bounds: Tuple[Tuple[float, float], Tuple[float, float]]
    f_infeas_floor: float
    cvar_betas: Tuple[float, float] = (0.90, 0.80)
    loss_max: Tuple[float, float]
    tau_limits: Tuple[float, float]

    def __init__(self, domain: str, regime: str, full_R: int = DEFAULT_FULL_R, R_test: int = DEFAULT_R_TEST) -> None:
        if domain not in ALL_DOMAINS:
            raise ValueError(f"Unknown domain={domain!r}; expected one of {ALL_DOMAINS}")
        if regime not in ALL_REGIMES:
            raise ValueError(f"Unknown regime={regime!r}; expected one of {ALL_REGIMES}")
        self.domain = domain
        self.regime = regime
        self.full_R = int(full_R)
        self.R_test = int(R_test)
        self._domain_code = 11 if domain == "MultiEchelonInventory30D" else 22
        self._regime_code = 1 if regime == "RegimeA_HeteroscedasticRiskTight" else 2
        self._stream_cache: "OrderedDict[Tuple[int, int, int, int], Dict[str, np.ndarray]]" = OrderedDict()
        self._ref_shocks: Dict[str, np.ndarray] = {}
        self._gt_shocks: Dict[str, np.ndarray] = {}

    def _make_rng(self, namespace: int, seed: int, stream_idx: int) -> np.random.Generator:
        ss = np.random.SeedSequence(
            [
                int(namespace),
                int(self._domain_code),
                int(self._regime_code),
                int(seed) & 0xFFFFFFFF,
                int(stream_idx) & 0xFFFFFFFF,
            ]
        )
        return np.random.Generator(np.random.PCG64(ss))

    def _get_stream_shocks(self, seed: int, stream_kind: str, stream_idx: int, total_reps: int) -> Dict[str, np.ndarray]:
        if stream_kind not in _STREAM_KIND_CODES:
            raise ValueError(f"Unknown stream_kind={stream_kind!r}; expected one of {sorted(_STREAM_KIND_CODES)}")
        key = (_STREAM_KIND_CODES[stream_kind], int(seed), int(stream_idx), int(total_reps))
        cached = self._stream_cache.get(key)
        if cached is not None:
            self._stream_cache.move_to_end(key)
            return cached
        rng = self._make_rng(_STREAM_KIND_CODES[stream_kind], int(seed), int(stream_idx))
        shocks = self._sample_shocks(rng, int(total_reps))
        self._stream_cache[key] = shocks
        if len(self._stream_cache) > 24:
            self._stream_cache.popitem(last=False)
        return shocks

    def _sample_shocks(self, rng: np.random.Generator, n_scen: int) -> Dict[str, np.ndarray]:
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
        scen_slice: slice,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(F_mat, G_ten)` of shapes `(m, r)` and `(m, r, 2)`."""
        raise NotImplementedError

    def nominal_policy(self) -> np.ndarray:
        """Domain deterministic mean-demand / equal-service nominal heuristic in `[0, 1]^d`."""
        raise NotImplementedError

    def tight_G_bounds(self, x: np.ndarray) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Exact `H_{t-1}`-measurable physical bounds on `(G_1(x, w), G_2(x, w))` for fixed `x`."""
        xv = np.clip(np.asarray(x, dtype=np.float64).ravel(), 0.0, 1.0)
        t1, t2 = self.tau_limits
        eta1 = float(xv[self.dim - 2]) * self.loss_max[0]
        eta2 = float(xv[self.dim - 1]) * self.loss_max[1]
        b1, b2 = self.cvar_betas
        lo1 = eta1 - t1
        hi1 = eta1 + (self.loss_max[0] - eta1) / (1.0 - b1) - t1
        lo2 = 0.5 * eta2 - t2
        hi2 = 0.5 * self.loss_max[1] + 0.5 * (eta2 + (self.loss_max[1] - eta2) / (1.0 - b2)) - t2
        return ((lo1, hi1), (lo2, hi2))

    def crn_diff_bounds(self, x: np.ndarray, x_inc: np.ndarray) -> Tuple[float, float]:
        """Exact global physical bounds on `F(x, w) - F(x_inc, w)`."""
        _ = (x, x_inc)
        span = float(self.F_bounds[1] - self.F_bounds[0])
        return (-span, span)

    def evaluate_scenarios(
        self,
        x: np.ndarray,
        scenario_indices: Sequence[int] | np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Evaluate `x` on indices from the reference CRN pool `0..full_R-1`."""
        xv = np.asarray(x, dtype=np.float64).reshape(1, self.dim)
        if np.any((xv < 0.0) | (xv > 1.0)):
            raise ValueError("Design point x must lie in [0, 1]^d")
        idx = np.asarray(scenario_indices, dtype=np.int64).ravel()
        if len(idx) == 0 or np.any((idx < 0) | (idx >= self.full_R)):
            raise ValueError(f"scenario_indices must be non-empty and in [0, {self.full_R - 1}]")
        sub_shocks = {k: v[idx] for k, v in self._ref_shocks.items()}
        F_m, G_t = self._eval_batch_on_shocks(xv, sub_shocks, slice(None))
        gc = float(self.eval_cheap_batch(xv)[0, 0])
        return F_m[0], G_t[0], gc

    def evaluate_candidate_stream(
        self,
        x: np.ndarray,
        *,
        seed: int,
        stream_kind: str,
        stream_idx: int,
        start_rep: int = 0,
        end_rep: int = DEFAULT_FULL_R,
        total_stream_reps: int = DEFAULT_FULL_R,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Evaluate `x` on slice `[start_rep:end_rep]` of fresh candidate stream `(seed, stream_kind, stream_idx)`."""
        s0, s1, tot = int(start_rep), int(end_rep), int(total_stream_reps)
        if not (0 <= s0 < s1 <= tot):
            raise ValueError(f"Invalid stream slice [{s0}:{s1}] for total_stream_reps={tot}")
        xv = np.asarray(x, dtype=np.float64).reshape(1, self.dim)
        if np.any((xv < 0.0) | (xv > 1.0)):
            raise ValueError("Design point x must lie in [0, 1]^d")
        shocks = self._get_stream_shocks(int(seed), stream_kind, int(stream_idx), tot)
        F_m, G_t = self._eval_batch_on_shocks(xv, shocks, slice(s0, s1))
        gc = float(self.eval_cheap_batch(xv)[0, 0])
        return F_m[0], G_t[0], gc

    def evaluate_ground_truth_batch(self, X: np.ndarray, chunk_size: int = 64) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate batch `X` `(m, d)` on strictly disjoint held-out `R_test = 10,000` oracle."""
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if X_arr.shape[1] != self.dim or np.any((X_arr < 0.0) | (X_arr > 1.0)):
            raise ValueError(f"Expected X in [0, 1]^({X_arr.shape[0]}, {self.dim})")
        m = X_arr.shape[0]
        f_true = np.empty(m, dtype=np.float64)
        g_true = np.empty((m, 2), dtype=np.float64)
        gc = self.eval_cheap_batch(X_arr)[:, 0]
        for i0 in range(0, m, max(1, int(chunk_size))):
            i1 = min(m, i0 + max(1, int(chunk_size)))
            F_m, G_t = self._eval_batch_on_shocks(X_arr[i0:i1], self._gt_shocks, slice(None))
            f_true[i0:i1] = np.mean(F_m, axis=1)
            g_true[i0:i1] = np.mean(G_t, axis=1)
        return f_true, g_true, gc

    def evaluate_ground_truth(self, x: np.ndarray) -> Dict[str, Any]:
        """Evaluate single design `x` on held-out `R_test = 10,000` ground-truth scenarios."""
        xv = np.asarray(x, dtype=np.float64).reshape(1, self.dim)
        f_arr, g_arr, gc_arr = self.evaluate_ground_truth_batch(xv)
        g_vec = g_arr[0]
        gc = float(gc_arr[0])
        max_viol = float(max(0.0, float(np.max(g_vec)), gc))
        is_feas = bool(np.all(g_vec <= 0.0) and gc <= 0.0)
        f_val = float(f_arr[0])
        return {
            "f_true": f_val,
            "g_exp_true": [float(g_vec[0]), float(g_vec[1])],
            "g_cheap": gc,
            "max_true_violation": max_viol,
            "is_truly_feasible": is_feas,
            "true_feas_obj": f_val if is_feas else float(self.f_infeas_floor),
            "true_feas_margin_over_floor": (f_val - float(self.f_infeas_floor)) if is_feas else 0.0,
        }


class MultiEchelonInventory30D(StochasticOpsBenchmark):
    """30D Multi-Echelon ABC Inventory, Expedite & Shared Surge Simulator with RU-CVaR Constraints."""

    dim: int = 30

    def __init__(self, regime: str, full_R: int = DEFAULT_FULL_R, R_test: int = DEFAULT_R_TEST) -> None:
        super().__init__("MultiEchelonInventory30D", regime, full_R=full_R, R_test=R_test)
        # 9 heterogeneous SKUs: Class A (0..2), Class B (3..5), Class C (6..8)
        self.base_demand = np.array([3.0, 2.7, 2.4, 1.7, 1.5, 1.3, 1.4, 1.3, 1.2], dtype=np.float64)
        self.margin = np.array([6.8, 6.4, 6.0, 3.2, 2.8, 2.5, 0.50, 0.40, 0.30], dtype=np.float64)
        self.hold_wh = np.array([0.52, 0.55, 0.58, 1.05, 1.15, 1.25, 3.20, 3.40, 3.60], dtype=np.float64)
        self.hold_ret = np.array([0.88, 0.92, 0.96, 1.85, 2.00, 2.15, 4.50, 4.75, 5.00], dtype=np.float64)
        self.exp_retainer = np.array([0.65, 0.65, 0.70, 1.35, 1.45, 1.55, 2.70, 2.85, 3.00], dtype=np.float64)
        self.exp_rush = np.array([1.30, 1.25, 1.20, 1.65, 1.70, 1.75, 2.50, 2.60, 2.70], dtype=np.float64)
        self.backorder_pen = np.array([7.60, 7.10, 6.60, 2.20, 1.90, 1.60, 0.20, 0.15, 0.10], dtype=np.float64)
        self.crit_short_w = np.array([0.33, 0.29, 0.25, 0.05, 0.04, 0.025, 0.006, 0.005, 0.004], dtype=np.float64)
        self.sla_w = np.array([0.26, 0.24, 0.21, 0.10, 0.08, 0.06, 0.02, 0.018, 0.012], dtype=np.float64)
        self.vuln = np.array([0.84, 0.80, 0.76, 0.38, 0.34, 0.30, 0.10, 0.08, 0.06], dtype=np.float64)
        self.cap_wh_w = np.array([1.0, 1.0, 0.95, 1.15, 1.20, 1.25, 2.35, 2.50, 2.65], dtype=np.float64)
        self.cap_ret_w = np.array([0.75, 0.75, 0.70, 0.90, 0.95, 1.00, 1.85, 1.95, 2.05], dtype=np.float64)
        self.cap_exp_w = np.array([0.45, 0.45, 0.40, 0.50, 0.50, 0.55, 0.90, 0.95, 1.00], dtype=np.float64)

        if regime == "RegimeA_HeteroscedasticRiskTight":
            self.p_disrupt = 0.08
            self.sigma_mac = 0.32
            self.sigma_sku = np.array([0.56, 0.52, 0.48, 0.34, 0.30, 0.28, 0.20, 0.18, 0.16], dtype=np.float64)
            self.outage_surge = 0.38
            self.tau_limits = (0.55, 0.35)
        else:
            self.p_disrupt = 0.04
            self.sigma_mac = 0.28
            self.sigma_sku = np.array([0.46, 0.44, 0.42, 0.30, 0.28, 0.26, 0.18, 0.16, 0.15], dtype=np.float64)
            self.outage_surge = 0.68
            self.tau_limits = (0.46, 0.31)

        self.cheap_cap = 16.6  # x=0.5*1 uses ~16.15 (cheap-feasible); x=0.8*1 uses ~25.84 (infeasible)
        self.loss_max = (0.64, 0.46)
        b1, b2 = self.cvar_betas
        t1, t2 = self.tau_limits
        self.F_bounds = (-65.0, 145.0)
        self.G_bounds = (
            (-t1, self.loss_max[0] / (1.0 - b1) - t1),
            (-t2, 0.5 * self.loss_max[1] + 0.5 * (self.loss_max[1] / (1.0 - b2)) - t2),
        )
        self.f_infeas_floor = float(self.F_bounds[0]) - 1.0

        self._ref_shocks = self._sample_shocks(self._make_rng(_STREAM_KIND_CODES["ref_crn"], 0, 0), self.full_R)
        self._gt_shocks = self._sample_shocks(
            self._make_rng(_GROUND_TRUTH_NAMESPACE, 20261205, 777777), self.R_test
        )

    def _sample_shocks(self, rng: np.random.Generator, n_scen: int) -> Dict[str, np.ndarray]:
        z_mac = np.clip(rng.standard_normal(n_scen), -3.2, 3.6)
        z_sku = np.clip(rng.standard_normal((n_scen, 9)), -3.0, 3.6)
        var_tot = self.sigma_mac ** 2 + self.sigma_sku ** 2
        log_mult = self.sigma_mac * z_mac[:, None] + z_sku * self.sigma_sku[None, :] - 0.5 * var_tot[None, :]
        outage = (rng.random(n_scen) < self.p_disrupt).astype(np.float64)
        if self.regime == "RegimeA_HeteroscedasticRiskTight":
            sev = 0.50 + 0.45 * rng.beta(3.0, 2.0, size=n_scen)
        else:
            sev = 0.78 + 0.22 * rng.beta(4.0, 1.5, size=n_scen)
        surge_vec = np.array([1.0, 1.0, 1.0, 0.45, 0.35, 0.25, 0.0, 0.0, 0.0], dtype=np.float64)
        mult = np.exp(log_mult) * (1.0 + self.outage_surge * outage[:, None] * surge_vec[None, :])
        demand = self.base_demand[None, :] * np.minimum(4.2, mult)
        return {"demand": demand, "outage": outage, "sev": sev}

    def eval_cheap_batch(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        use = (
            X_arr[:, 0:9] @ self.cap_wh_w
            + X_arr[:, 9:18] @ self.cap_ret_w
            + X_arr[:, 18:27] @ self.cap_exp_w
            + 1.65 * X_arr[:, 27]
        )
        return (use - self.cheap_cap)[:, None]

    def nominal_policy(self) -> np.ndarray:
        """Deterministic mean-demand proportional policy (ignores ABC tail-disruption skew)."""
        x = np.zeros(30, dtype=np.float64)
        prop = self.base_demand / float(np.max(self.base_demand))
        x[0:9] = 0.52 * prop
        x[9:18] = 0.42 * prop
        x[18:27] = 0.25 * prop
        x[27] = 0.30
        x[28] = 0.18
        x[29] = 0.18
        return x

    def _fixed_cost_and_stocks(self, xv: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, float]:
        u_wh = xv[0:9]
        u_ret = xv[9:18]
        u_exp = xv[18:27]
        u_surge = float(xv[27])
        S_wh = self.base_demand * (0.24 + 1.50 * u_wh)
        S_ret = self.base_demand * (0.04 + 0.92 * u_ret)
        S_exp = self.base_demand * (1.20 * u_exp) * (0.35 + 0.65 * u_surge)
        fc = float(
            S_wh @ self.hold_wh
            + S_ret @ self.hold_ret
            + S_exp @ self.exp_retainer
            + 5.4 * u_surge
            + 1.8 * (u_surge ** 2)
            + 1.15 * float(np.sum(u_exp ** 2))
        )
        return fc, S_wh, S_ret, S_exp, u_surge

    def crn_diff_bounds(self, x: np.ndarray, x_inc: np.ndarray) -> Tuple[float, float]:
        """Exact `H_{t-1}`-measurable pathwise Lipschitz CRN envelope on `F(x, w) - F(x_inc, w)`."""
        xa = np.clip(np.asarray(x, dtype=np.float64).ravel(), 0.0, 1.0)
        xb = np.clip(np.asarray(x_inc, dtype=np.float64).ravel(), 0.0, 1.0)
        fc_a, S_wh_a, S_ret_a, S_exp_a, us_a = self._fixed_cost_and_stocks(xa)
        fc_b, S_wh_b, S_ret_b, S_exp_b, us_b = self._fixed_cost_and_stocks(xb)

        d_wh = np.abs(S_wh_a - S_wh_b)
        d_ret = np.abs(S_ret_a - S_ret_b)
        d_yield = 0.82 * self.vuln * abs(us_a - us_b)
        delta_a = d_wh + np.minimum(S_wh_a, S_wh_b) * d_yield + d_ret
        delta_e = np.abs(S_exp_a - S_exp_b)

        lip_a = np.maximum(self.exp_rush, self.margin + self.backorder_pen)
        lip_e = np.maximum(
            np.abs(self.margin - self.exp_rush),
            np.abs(self.margin - self.exp_rush + self.backorder_pen),
        )
        bv = float(np.sum(lip_a * delta_a + lip_e * delta_e))
        delta_fc = fc_a - fc_b
        span = float(self.F_bounds[1] - self.F_bounds[0])
        return _clipped_payoff_diff_bounds(delta_fc, bv, span)

    def _eval_batch_on_shocks(
        self,
        X: np.ndarray,
        shocks: Dict[str, np.ndarray],
        scen_slice: slice,
    ) -> Tuple[np.ndarray, np.ndarray]:
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        D = shocks["demand"][scen_slice]  # (r, 9)
        out_sev = (shocks["outage"][scen_slice] * shocks["sev"][scen_slice])[:, None]  # (r, 1)

        u_wh = X_arr[:, 0:9]
        u_ret = X_arr[:, 9:18]
        u_exp = X_arr[:, 18:27]
        u_surge = X_arr[:, 27:28]
        t1, t2 = self.tau_limits
        eta1 = X_arr[:, 28:29] * self.loss_max[0]
        eta2 = X_arr[:, 29:30] * self.loss_max[1]

        S_wh = self.base_demand[None, :] * (0.24 + 1.50 * u_wh)  # (m, 9)
        S_ret = self.base_demand[None, :] * (0.04 + 0.92 * u_ret)  # (m, 9)
        S_exp = self.base_demand[None, :] * (1.20 * u_exp) * (0.35 + 0.65 * u_surge)  # (m, 9)

        # Effective plant-to-warehouse yield under disruption & surge protection: (m, r, 9)
        mitig = 1.0 - 0.82 * u_surge[:, None, :]  # (m, 1, 1)
        yield_frac = np.clip(1.0 - out_sev[None, :, :] * self.vuln[None, None, :] * mitig, 0.12, 1.0)
        avail_base = S_wh[:, None, :] * yield_frac + S_ret[:, None, :]  # (m, r, 9)

        gap = np.maximum(0.0, D[None, :, :] - avail_base)
        q_exp = np.minimum(gap, S_exp[:, None, :])
        fulfilled = np.minimum(D[None, :, :], avail_base + q_exp)
        shortfall = np.maximum(0.0, D[None, :, :] - fulfilled)

        # Deterministic holding + retainer + standby surge overhead: (m,)
        fixed_cost = (
            S_wh @ self.hold_wh
            + S_ret @ self.hold_ret
            + S_exp @ self.exp_retainer
            + 5.4 * u_surge[:, 0]
            + 1.8 * (u_surge[:, 0] ** 2)
            + 1.15 * np.sum(u_exp ** 2, axis=1)
        )
        # Scenario revenue minus rush expedite & capped contractual backorder: (m, r)
        short_capped = np.minimum(shortfall, 2.5 * self.base_demand[None, None, :])
        var_profit = (
            np.einsum("mrp,p->mr", fulfilled, self.margin)
            - np.einsum("mrp,p->mr", q_exp, self.exp_rush)
            - np.einsum("mrp,p->mr", short_capped, self.backorder_pen)
        )
        F_mat = np.clip(var_profit - fixed_cost[:, None], self.F_bounds[0], self.F_bounds[1])

        # Normalized per-SKU shortfall ratios bounded strictly in [0, loss_max]
        norm_short = shortfall / self.base_demand[None, None, :]  # <= 4.2
        L1 = np.minimum(self.loss_max[0], np.einsum("mrp,p->mr", norm_short, self.crit_short_w) * 1.56)
        sla_breach = np.minimum(self.loss_max[1], np.einsum("mrp,p->mr", norm_short, self.sla_w) * 1.38)
        overload = np.minimum(
            self.loss_max[1],
            0.70 * sla_breach + 0.65 * np.maximum(0.0, np.max(norm_short[:, :, :3], axis=2) - 0.14),
        )

        b1, b2 = self.cvar_betas
        G1 = eta1 + np.maximum(0.0, L1 - eta1) / (1.0 - b1) - t1
        G2 = 0.5 * sla_breach + 0.5 * (eta2 + np.maximum(0.0, overload - eta2) / (1.0 - b2)) - t2
        G_ten = np.stack([G1, G2], axis=2)
        return F_mat, G_ten


class StochasticServiceNetwork28D(StochasticOpsBenchmark):
    """28D Spatial Queueing, Overflow Routing & Emergency Dispatch Simulator with RU-CVaR Constraints."""

    dim: int = 28

    def __init__(self, regime: str, full_R: int = DEFAULT_FULL_R, R_test: int = DEFAULT_R_TEST) -> None:
        super().__init__("StochasticServiceNetwork28D", regime, full_R=full_R, R_test=R_test)
        # 8 zones: Core urban trauma hubs (0..2), Transit ring receivers (3..4), Peripheral zones (5..7)
        self.base_arr = np.array([3.1, 2.8, 2.5, 1.9, 1.7, 1.2, 1.1, 1.0], dtype=np.float64)
        self.reward = np.array([6.0, 5.6, 5.3, 3.2, 2.9, 0.60, 0.50, 0.40], dtype=np.float64)
        self.staff_cost = np.array([1.22, 1.26, 1.30, 1.65, 1.75, 4.20, 4.45, 4.70], dtype=np.float64)
        self.res_cost = np.array([1.05, 1.10, 1.15, 1.50, 1.60, 3.20, 3.40, 3.60], dtype=np.float64)
        self.delay_pen = np.array([6.40, 6.00, 5.60, 2.60, 2.30, 0.30, 0.25, 0.20], dtype=np.float64)
        self.crit_delay_w = np.array([0.33, 0.29, 0.25, 0.06, 0.05, 0.008, 0.007, 0.005], dtype=np.float64)
        self.aband_w = np.array([0.26, 0.24, 0.21, 0.12, 0.11, 0.025, 0.020, 0.015], dtype=np.float64)
        self.budget_staff_w = np.array([1.05, 1.05, 1.00, 1.20, 1.25, 2.20, 2.35, 2.50], dtype=np.float64)
        self.budget_res_w = np.array([0.65, 0.65, 0.60, 0.75, 0.80, 1.40, 1.50, 1.60], dtype=np.float64)

        # Overflow routing matrix: hubs 0..2 spill into ring 3..4; ring 3..4 spill into 5..6
        self.route_mat = np.zeros((8, 8), dtype=np.float64)
        self.route_mat[0, 3] = 0.65
        self.route_mat[0, 4] = 0.25
        self.route_mat[1, 3] = 0.35
        self.route_mat[1, 4] = 0.55
        self.route_mat[2, 4] = 0.75
        self.route_mat[2, 5] = 0.15
        self.route_mat[3, 5] = 0.55
        self.route_mat[4, 6] = 0.55

        if regime == "RegimeA_HeteroscedasticRiskTight":
            self.p_incident = 0.08
            self.sigma_corridor = 0.32
            self.sigma_zone = np.array([0.54, 0.51, 0.48, 0.34, 0.32, 0.20, 0.18, 0.16], dtype=np.float64)
            self.cascade_amp = 1.25
            self.tau_limits = (0.55, 0.35)
        else:
            self.p_incident = 0.04
            self.sigma_corridor = 0.27
            self.sigma_zone = np.array([0.44, 0.42, 0.40, 0.30, 0.28, 0.18, 0.16, 0.15], dtype=np.float64)
            self.cascade_amp = 1.52
            self.tau_limits = (0.46, 0.31)

        self.cheap_cap = 11.4  # x=0.5*1 uses ~11.02 (cheap-feasible); x=0.8*1 uses ~17.64 (infeasible)
        self.loss_max = (0.64, 0.46)
        b1, b2 = self.cvar_betas
        t1, t2 = self.tau_limits
        self.F_bounds = (-65.0, 145.0)
        self.G_bounds = (
            (-t1, self.loss_max[0] / (1.0 - b1) - t1),
            (-t2, 0.5 * self.loss_max[1] + 0.5 * (self.loss_max[1] / (1.0 - b2)) - t2),
        )
        self.f_infeas_floor = float(self.F_bounds[0]) - 1.0

        self._ref_shocks = self._sample_shocks(self._make_rng(_STREAM_KIND_CODES["ref_crn"], 0, 0), self.full_R)
        self._gt_shocks = self._sample_shocks(
            self._make_rng(_GROUND_TRUTH_NAMESPACE, 20261205, 888888), self.R_test
        )

    def _sample_shocks(self, rng: np.random.Generator, n_scen: int) -> Dict[str, np.ndarray]:
        z_corr = np.clip(rng.standard_normal(n_scen), -3.2, 3.6)
        z_loc = np.clip(rng.standard_normal((n_scen, 8)), -3.0, 3.6)
        var_tot = self.sigma_corridor ** 2 + self.sigma_zone ** 2
        log_mult = self.sigma_corridor * z_corr[:, None] + z_loc * self.sigma_zone[None, :] - 0.5 * var_tot[None, :]
        incident = (rng.random(n_scen) < self.p_incident).astype(np.float64)
        if self.regime == "RegimeA_HeteroscedasticRiskTight":
            inc_sev = 0.55 + 0.45 * rng.beta(2.8, 2.0, size=n_scen)
        else:
            inc_sev = 0.80 + 0.20 * rng.beta(4.0, 1.4, size=n_scen)
        inc_profile = np.array([1.0, 0.95, 0.88, 0.50, 0.42, 0.08, 0.05, 0.05], dtype=np.float64)
        arr_mult = np.exp(log_mult) + self.cascade_amp * (incident * inc_sev)[:, None] * inc_profile[None, :]
        arrivals = self.base_arr[None, :] * np.minimum(4.3, arr_mult)
        return {"arrivals": arrivals, "incident": incident * inc_sev}

    def eval_cheap_batch(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        use = (
            X_arr[:, 0:8] @ self.budget_staff_w
            + X_arr[:, 16:24] @ self.budget_res_w
            + 0.75 * (X_arr[:, 24] + X_arr[:, 25])
        )
        return (use - self.cheap_cap)[:, None]

    def nominal_policy(self) -> np.ndarray:
        """Deterministic arrival-proportional staffing heuristic (ignores cascade & overflow coupling)."""
        x = np.zeros(28, dtype=np.float64)
        prop = self.base_arr / float(np.max(self.base_arr))
        x[0:8] = 0.50 * prop
        x[8:16] = 0.50
        x[16:24] = 0.30 * prop
        x[24] = 0.35
        x[25] = 0.35
        x[26] = 0.18
        x[27] = 0.18
        return x

    def _service_caps_and_fixed(
        self, xv: np.ndarray
    ) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        u_staff = xv[0:8]
        u_route = xv[8:16]
        u_res = xv[16:24]
        p_trauma = float(xv[24])
        p_flex = float(xv[25])
        trauma_mask = np.array([0.36, 0.33, 0.28, 0.03, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        ring_mask = np.array([0.06, 0.06, 0.06, 0.38, 0.36, 0.08, 0.0, 0.0], dtype=np.float64)
        cap_p = self.base_arr * (0.20 + 1.45 * u_staff) + 3.2 * p_trauma * trauma_mask + 2.4 * p_flex * ring_mask
        cap_s = self.base_arr * (1.15 * u_res)
        gate = cap_p * (0.60 + 0.55 * u_route)
        route_waste = 1.6 * float(np.sum((1.0 - u_route[3:]) ** 2))
        fc = float(
            (self.base_arr * u_staff) @ self.staff_cost
            + (self.base_arr * u_res) @ self.res_cost
            + 4.8 * (p_trauma + p_flex)
            + 2.2 * (p_trauma ** 2 + p_flex ** 2)
            + route_waste
        )
        return fc, cap_p, cap_s, gate, u_route

    def crn_diff_bounds(self, x: np.ndarray, x_inc: np.ndarray) -> Tuple[float, float]:
        """Exact `H_{t-1}`-measurable pathwise Lipschitz CRN envelope on `F(x, w) - F(x_inc, w)`."""
        xa = np.clip(np.asarray(x, dtype=np.float64).ravel(), 0.0, 1.0)
        xb = np.clip(np.asarray(x_inc, dtype=np.float64).ravel(), 0.0, 1.0)
        fc_a, cp_a, cs_a, g_a, ur_a = self._service_caps_and_fixed(xa)
        fc_b, cp_b, cs_b, g_b, ur_b = self._service_caps_and_fixed(xb)

        A_max = 4.3 * self.base_arr
        d_cp = np.abs(cp_a - cp_b)
        d_cs = np.abs(cs_a - cs_b)
        d_cap = d_cp + d_cs
        d_gate = np.abs(g_a - g_b)
        d_ur = np.abs(ur_a - ur_b)

        ex_max_a = np.maximum(0.0, A_max - g_a)
        ex_max_b = np.maximum(0.0, A_max - g_b)
        d_off = np.minimum(
            (1.0 - ur_a) * d_gate + d_ur * ex_max_b,
            (1.0 - ur_b) * d_gate + d_ur * ex_max_a,
        )
        d_load = d_off + 1.18 * (d_off @ self.route_mat)

        load_max_a = A_max + 1.18 * (((1.0 - ur_a) * ex_max_a) @ self.route_mat)
        load_max_b = A_max + 1.18 * (((1.0 - ur_b) * ex_max_b) @ self.route_mat)
        cmin_a = np.maximum(cp_a + 0.40 * cs_a, 0.22)
        cmin_b = np.maximum(cp_b + 0.40 * cs_b, 0.22)
        # The two quotient expansions tie each load bound to its own denominator term.
        d_util = np.minimum(
            d_load / cmin_a + (load_max_b / (cmin_a * cmin_b)) * d_cap,
            d_load / cmin_b + (load_max_a / (cmin_a * cmin_b)) * d_cap,
        )
        d_dr = 0.58 * d_util + (d_load + d_cap) / self.base_arr

        bv = float(
            np.sum(
                self.reward * (d_load + d_cap)
                + 0.75 * d_off
                + (0.35 * self.delay_pen * self.base_arr) * d_dr
            )
        )
        delta_fc = fc_a - fc_b
        span = float(self.F_bounds[1] - self.F_bounds[0])
        return _clipped_payoff_diff_bounds(delta_fc, bv, span)

    def _eval_batch_on_shocks(
        self,
        X: np.ndarray,
        shocks: Dict[str, np.ndarray],
        scen_slice: slice,
    ) -> Tuple[np.ndarray, np.ndarray]:
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        A = shocks["arrivals"][scen_slice]  # (r, 8)
        inc = shocks["incident"][scen_slice][:, None]  # (r, 1)

        u_staff = X_arr[:, 0:8]
        u_route = X_arr[:, 8:16]
        u_res = X_arr[:, 16:24]
        p_trauma = X_arr[:, 24:25]
        p_flex = X_arr[:, 25:26]
        t1, t2 = self.tau_limits
        eta1 = X_arr[:, 26:27] * self.loss_max[0]
        eta2 = X_arr[:, 27:28] * self.loss_max[1]

        # Primary + central dispatch + surge reserve capacity per zone
        trauma_mask = np.array([[0.36, 0.33, 0.28, 0.03, 0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
        ring_mask = np.array([[0.06, 0.06, 0.06, 0.38, 0.36, 0.08, 0.0, 0.0]], dtype=np.float64)
        cap_primary = self.base_arr[None, :] * (0.20 + 1.45 * u_staff) + 3.2 * p_trauma * trauma_mask + 2.4 * p_flex * ring_mask
        cap_surge = self.base_arr[None, :] * (1.15 * u_res)  # (m, 8)

        # Overflow routing: excess above gate offloads to transit receivers with 18% transit friction
        gate_cap = cap_primary * (0.60 + 0.55 * u_route)
        raw_excess = np.maximum(0.0, A[None, :, :] - gate_cap[:, None, :])
        offloaded = (1.0 - u_route)[:, None, :] * raw_excess
        inflow = np.einsum("mrz,zk->mrk", offloaded, self.route_mat)
        eff_load = A[None, :, :] - offloaded + 1.18 * inflow  # (m, r, 8)

        eff_cap = cap_primary[:, None, :] + cap_surge[:, None, :] * (0.40 + 0.60 * np.minimum(1.0, inc[None, :, :] + 0.30))
        served = np.minimum(eff_load, eff_cap)
        unserved = np.maximum(0.0, eff_load - served)

        # Smooth bounded queueing congestion delay ratio + unserved overload
        util_excess = np.maximum(0.0, eff_load / np.maximum(eff_cap, 0.22) - 0.80)
        delay_ratio = 0.58 * (util_excess / (1.0 + 0.60 * util_excess)) + (unserved / self.base_arr[None, None, :])

        # Indiscriminate overflow routing (low u_route on peripheral zones) adds coordination cost
        route_waste = 1.6 * np.sum(((1.0 - u_route[:, 3:]) ** 2), axis=1)
        fixed_cost = (
            (self.base_arr[None, :] * u_staff) @ self.staff_cost
            + (self.base_arr[None, :] * u_res) @ self.res_cost
            + 4.8 * (p_trauma[:, 0] + p_flex[:, 0])
            + 2.2 * (p_trauma[:, 0] ** 2 + p_flex[:, 0] ** 2)
            + route_waste
        )
        var_util = (
            np.einsum("mrz,z->mr", served, self.reward)
            - 0.75 * np.sum(offloaded, axis=2)
            - np.einsum("mrz,z->mr", np.minimum(delay_ratio, 2.6) * self.base_arr[None, None, :], self.delay_pen * 0.35)
        )
        F_mat = np.clip(var_util - fixed_cost[:, None], self.F_bounds[0], self.F_bounds[1])

        L1 = np.minimum(self.loss_max[0], np.einsum("mrz,z->mr", delay_ratio, self.crit_delay_w) * 1.44)
        aband_rate = unserved / self.base_arr[None, None, :]
        aband_loss = np.minimum(self.loss_max[1], np.einsum("mrz,z->mr", aband_rate, self.aband_w) * 1.52)
        cascade_tail = np.minimum(
            self.loss_max[1],
            0.65 * aband_loss + 0.55 * np.maximum(0.0, np.max(delay_ratio[:, :, :3], axis=2) - 0.22),
        )

        b1, b2 = self.cvar_betas
        G1 = eta1 + np.maximum(0.0, L1 - eta1) / (1.0 - b1) - t1
        G2 = 0.5 * aband_loss + 0.5 * (eta2 + np.maximum(0.0, cascade_tail - eta2) / (1.0 - b2)) - t2
        G_ten = np.stack([G1, G2], axis=2)
        return F_mat, G_ten


def build_c1_benchmark(
    domain: str,
    regime: str,
    *,
    full_R: int = DEFAULT_FULL_R,
    R_test: int = DEFAULT_R_TEST,
) -> StochasticOpsBenchmark:
    """Factory for Candidate 1 operational simulation benchmarks."""
    if domain == "MultiEchelonInventory30D":
        return MultiEchelonInventory30D(regime, full_R=full_R, R_test=R_test)
    if domain == "StochasticServiceNetwork28D":
        return StochasticServiceNetwork28D(regime, full_R=full_R, R_test=R_test)
    raise ValueError(f"Unknown domain={domain!r}; expected one of {ALL_DOMAINS}")


def evaluate_reference_sanity_gate(
    benchmark: StochasticOpsBenchmark,
    n_sobol_probe: int = 2000,
    seed: int = 20261205,
) -> Dict[str, Any]:
    """Compute held-out `R_test` reference sanity diagnostics for midpoint, corners, nominal, and Sobol."""
    d = benchmark.dim
    refs = {
        "midpoint_0p5": np.full(d, 0.5, dtype=np.float64),
        "corner_0p2": np.full(d, 0.2, dtype=np.float64),
        "corner_0p8": np.full(d, 0.8, dtype=np.float64),
        "nominal_policy": benchmark.nominal_policy(),
    }
    ref_evals = {name: benchmark.evaluate_ground_truth(pt) for name, pt in refs.items()}
    X_sob = sobol_cheap_feasible_points(benchmark, int(n_sobol_probe), seed=int(seed))
    f_sob, g_sob, gc_sob = benchmark.evaluate_ground_truth_batch(X_sob, chunk_size=250)
    feas_mask = np.all(g_sob <= 0.0, axis=1) & (gc_sob <= 0.0)
    feas_frac = float(np.mean(feas_mask.astype(np.float64)))
    best_sob_feas = float(np.max(f_sob[feas_mask])) if np.any(feas_mask) else float(benchmark.f_infeas_floor)
    med_sob_feas = float(np.median(f_sob[feas_mask])) if np.any(feas_mask) else float(benchmark.f_infeas_floor)
    return {
        "domain": benchmark.domain,
        "regime": benchmark.regime,
        "references": ref_evals,
        "sobol_cheap_feasible_n": int(n_sobol_probe),
        "sobol_true_feasible_fraction": feas_frac,
        "sobol_best_true_feas_obj": best_sob_feas,
        "sobol_median_true_feas_obj": med_sob_feas,
    }
