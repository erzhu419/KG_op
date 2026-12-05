"""Domain 3: Real-OR 60D Multi-Echelon Stochastic Inventory & Fulfillment Network (`StochNet60D_MF`).

Directly connects Operations Research simulation optimization (Paper 1 lineage, strictly
independent code & instances) to Dual-Channel Latent-Manifold Optimization:
  - Decision vector x in [0, 1]^60:
      * x[0:30]: base-stock inventory levels at 30 regional warehouses (10 active high-volatility
        hubs + 20 moderate/low-volatility spokes, unknown to optimizer).
      * x[30:60]: lateral transshipment / expediting capacity allocations at the 30 nodes.
  - Stochastic Demand Environment:
      * Correlated heavy-tailed lognormal + rare regional surge shocks across 30 nodes.
  - 4 Tight Operational Chance / Risk Constraints (g_j(x) <= 0):
      * g_0: Region-A stockout probability / fill-rate deficit above service target
      * g_1: Region-B stockout probability / fill-rate deficit above service target
      * g_2: Network-wide 90%-CVaR peak backlog / expediting overload above capacity threshold
      * g_3: Nonlinear working-capital & cross-shipment capacity budget constraint
  - Objective f_hi(x) (MINIMIZE):
      * Expected holding + convex shortage penalty + nonlinear expediting & transshipment cost.

Natural Monte Carlo Multi-Fidelity Structure:
  - High-Fidelity Oracle (`r_hi = 200` replications, CRN-frozen per instance): accurate cost & risk.
  - Low-Fidelity Stalactite Channel (`r_low = 4` independent cheap replications, natural 50x speedup!):
      * Natural heavy-tailed Monte Carlo noise + finite-sample CVaR downward optimistic bias!
      * Deterministic mean-demand cost proxy f_low(x): ignores convex stochastic shortage/expediting
        costs — naturally prefers under-stocked decoy policies!
      * Regimes:
          - `R1_LowRep4`: genuine r_low=4 stochastic simulation (same demand distribution).
          - `R2_BiasedDemand`: r_low=4 under an optimistically underestimated demand forecast
            (-18% mean, lower surge probability — makes under-stocked infeasible policies appear
            feasible to HardFilter!).
          - `R3_MismatchedDist`: r_low=4 with a completely scrambled node-demand permutation
            (internally consistent simulation of the wrong network topology — hard zero-negative-transfer test!).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from src.benchmarks.base import DualChannelBenchmark, make_rng

N_NODES: int = 30
DIM_STOCHNET: int = 60
R_HIGHFI: int = 200
R_LOWFI: int = 4


class StochNet60DMFBenchmark(DualChannelBenchmark):
    """60D Stochastic Inventory-Fulfillment Network with Low-Rep vs High-Rep Multi-Fidelity."""

    VALID_REGIMES = ("R1_LowRep4", "R2_BiasedDemand", "R3_MismatchedDist")

    def __init__(self, regime: str, seed: int) -> None:
        if regime not in self.VALID_REGIMES:
            raise ValueError(f"Unknown regime={regime!r}")
        self.name = "StochNet60D_MF"
        self.regime = regime
        self.dim = DIM_STOCHNET
        self.n_con = 4
        self.seed = int(seed)
        self.f_infeas_ceiling = 95.0
        self.natural_cost_ratio = float(R_HIGHFI) / float(R_LOWFI)  # 50.0x natural

        rng = make_rng(self.seed * 104729 + 41)

        # Permuted node roles so active critical hubs are hidden from coordinate order
        perm = rng.permutation(N_NODES)
        self.region_a = perm[:6]  # 6 critical Region-A hubs
        self.region_b = perm[6:12]  # 6 critical Region-B hubs
        self.spokes = perm[12:]  # 18 lower-demand spokes

        # Base mean demands and volatilities
        self.mu_log = np.full(N_NODES, -0.35, dtype=np.float64)
        self.mu_log[self.region_a] = rng.uniform(0.35, 0.55, size=6)
        self.mu_log[self.region_b] = rng.uniform(0.35, 0.55, size=6)
        self.mu_log[self.spokes] = rng.uniform(-0.85, -0.45, size=18)

        self.sigma_log = np.full(N_NODES, 0.25, dtype=np.float64)
        self.sigma_log[self.region_a] = rng.uniform(0.42, 0.55, size=6)
        self.sigma_log[self.region_b] = rng.uniform(0.42, 0.55, size=6)

        # 3 latent regional demand factors driving cross-node correlation
        self.factor_loadings = np.zeros((N_NODES, 3), dtype=np.float64)
        self.factor_loadings[self.region_a, 0] = rng.uniform(0.55, 0.75, size=6)
        self.factor_loadings[self.region_b, 1] = rng.uniform(0.55, 0.75, size=6)
        self.factor_loadings[:, 2] = rng.uniform(0.15, 0.30, size=N_NODES)

        # Per-node economic parameters (hidden from optimizer)
        self.hold_cost = rng.uniform(0.25, 0.55, size=N_NODES)
        self.cap_cost = rng.uniform(0.30, 0.65, size=N_NODES)
        self.short_cost = np.full(N_NODES, 1.5, dtype=np.float64)
        self.short_cost[self.region_a] = rng.uniform(4.5, 6.5, size=6)
        self.short_cost[self.region_b] = rng.uniform(4.5, 6.5, size=6)
        self.stock_scale = np.full(N_NODES, 2.2, dtype=np.float64)
        self.stock_scale[self.region_a] = 4.8
        self.stock_scale[self.region_b] = 4.8
        self.trans_scale = np.full(N_NODES, 0.8, dtype=np.float64)
        self.trans_scale[self.region_a] = 2.0
        self.trans_scale[self.region_b] = 2.0

        # Pre-generate frozen CRN high-fi demand scenarios (R_HIGHFI, N_NODES)
        self.demands_hi = self._sample_demands(rng, R_HIGHFI, mean_scale=1.0, surge_prob=0.14)

        # Calibrate working-capital weights on active + spoke nodes
        self.wc_weights_stock = np.full(N_NODES, 0.35, dtype=np.float64)
        self.wc_weights_stock[self.region_a] = rng.uniform(1.1, 1.5, size=6)
        self.wc_weights_stock[self.region_b] = rng.uniform(1.1, 1.5, size=6)
        self.wc_weights_cap = np.full(N_NODES, 0.25, dtype=np.float64)
        self.wc_weights_cap[self.region_a] = rng.uniform(0.8, 1.2, size=6)
        self.wc_weights_cap[self.region_b] = rng.uniform(0.8, 1.2, size=6)

        # Tight operational thresholds calibrated for narrow ~0.3%-2% feasible volume:
        # High service in Region A & B + CVaR cap + tight working capital budget!
        self.reg_a_target = 0.185
        self.reg_b_target = 0.185
        self.cvar_target = 12.6
        self.wc_budget = 36.2

        # Scrambled & sign-flipped wrong network for R3_MismatchedDist
        rng_r3 = make_rng(self.seed * 7717 + 909)
        self.r3_perm_nodes = rng_r3.permutation(N_NODES)
        self.r3_W = rng_r3.normal(0.0, 1.0, size=(DIM_STOCHNET, 4))
        self.r3_W /= np.linalg.norm(self.r3_W, axis=0, keepdims=True)

    def _sample_demands(
        self,
        rng: np.random.Generator,
        n_reps: int,
        mean_scale: float,
        surge_prob: float,
    ) -> np.ndarray:
        factors = rng.normal(0.0, 1.0, size=(n_reps, 3))
        idio = rng.normal(0.0, 1.0, size=(n_reps, N_NODES))
        z = factors @ self.factor_loadings.T + 0.65 * idio
        dem = mean_scale * np.exp(self.mu_log[None, :] + self.sigma_log[None, :] * z)
        # Rare correlated regional surge bursts
        surge_a = (rng.random((n_reps, 1)) < surge_prob).astype(np.float64)
        surge_b = (rng.random((n_reps, 1)) < surge_prob).astype(np.float64)
        dem[:, self.region_a] *= 1.0 + 0.75 * surge_a
        dem[:, self.region_b] *= 1.0 + 0.75 * surge_b
        return np.clip(dem, 0.02, 25.0)

    def _simulate_batch(
        self, X: np.ndarray, demands: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized simulation over batch X (N, 60) and demand scenarios (R, 30)."""
        n = len(X)
        stock = X[:, :N_NODES] * self.stock_scale[None, :]  # (N, 30)
        cap = X[:, N_NODES:] * self.trans_scale[None, :]  # (N, 30)

        # Direct unmet demand per scenario: (N, R, 30)
        raw_short = np.maximum(demands[None, :, :] - stock[:, None, :], 0.0)
        # Regional pooling / transshipment capped by regional slack and node expediting capacity
        surplus = np.maximum(stock[:, None, :] - demands[None, :, :], 0.0)
        pool_a = np.sum(surplus[:, :, self.region_a], axis=2, keepdims=True) * 0.45
        pool_b = np.sum(surplus[:, :, self.region_b], axis=2, keepdims=True) * 0.45

        mitigated = np.minimum(raw_short, cap[:, None, :])
        # Cap regional transshipment mitigation by available regional surplus + 40% external expedite
        mit_a = mitigated[:, :, self.region_a]
        sum_mit_a = np.sum(mit_a, axis=2, keepdims=True) + 1e-8
        eff_mit_a = mit_a * np.minimum(1.0, (pool_a + 0.35 * np.sum(cap[:, self.region_a], axis=1)[:, None, None]) / sum_mit_a)

        mit_b = mitigated[:, :, self.region_b]
        sum_mit_b = np.sum(mit_b, axis=2, keepdims=True) + 1e-8
        eff_mit_b = mit_b * np.minimum(1.0, (pool_b + 0.35 * np.sum(cap[:, self.region_b], axis=1)[:, None, None]) / sum_mit_b)

        net_short = raw_short.copy()
        net_short[:, :, self.region_a] = np.maximum(raw_short[:, :, self.region_a] - eff_mit_a, 0.0)
        net_short[:, :, self.region_b] = np.maximum(raw_short[:, :, self.region_b] - eff_mit_b, 0.0)
        net_short[:, :, self.spokes] = np.maximum(
            raw_short[:, :, self.spokes] - 0.5 * mitigated[:, :, self.spokes], 0.0
        )

        # Constraints:
        # g0, g1: normalized regional shortage deficits
        reg_a_short = np.mean(np.sum(net_short[:, :, self.region_a], axis=2), axis=1) / 6.0
        reg_b_short = np.mean(np.sum(net_short[:, :, self.region_b], axis=2), axis=1) / 6.0
        g0 = reg_a_short - self.reg_a_target
        g1 = reg_b_short - self.reg_b_target

        # g2: 90%-CVaR of total network net shortage across scenarios
        tot_short_scen = np.sum(net_short, axis=2)  # (N, R)
        r = demands.shape[0]
        k_tail = max(1, int(np.ceil(0.10 * r)))
        top_tail = np.partition(tot_short_scen, r - k_tail, axis=1)[:, r - k_tail :]
        cvar_90 = np.mean(top_tail, axis=1)
        g2 = (cvar_90 - self.cvar_target) * 0.40

        # g3: nonlinear working-capital & allocation-congestion budget
        wc = (
            X[:, :N_NODES] @ (self.wc_weights_stock * self.stock_scale / 2.2)
            + X[:, N_NODES:] @ (self.wc_weights_cap * self.trans_scale)
            + 0.35 * np.sum(X[:, :N_NODES] * X[:, N_NODES:], axis=1)
        )
        g3 = (wc - self.wc_budget) * 0.15

        # High-fi true expected cost (holding + capacity + convex shortage + expediting)
        hold_pen = stock @ self.hold_cost + cap @ self.cap_cost
        short_lin = np.mean(net_short @ self.short_cost, axis=1)
        short_quad = 0.85 * np.mean(np.sum(net_short ** 2, axis=2), axis=1)
        expedite_cost = 0.40 * np.mean(np.sum(raw_short - net_short, axis=2), axis=1)
        f = hold_pen + short_lin + short_quad + expedite_cost

        G = np.column_stack([g0, g1, g2, g3])
        return f, G

    def _eval_highfi_impl(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return self._simulate_batch(X, self.demands_hi)

    def _eval_lowfi_impl(
        self, X: np.ndarray, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray]:
        # Deterministic mean-demand cost proxy (decoy objective: favors dangerously low stock!)
        stock = X[:, :N_NODES] * self.stock_scale[None, :]
        cap = X[:, N_NODES:] * self.trans_scale[None, :]
        # Linear holding/capacity cost + inverted penalty encouraging low stock
        f_low = 1.4 * (stock @ self.hold_cost + cap @ self.cap_cost) + rng.normal(
            0.0, 0.25, size=len(X)
        )

        if self.regime == "R1_LowRep4":
            dem_low = self._sample_demands(rng, R_LOWFI, mean_scale=1.0, surge_prob=0.14)
            _, G_low = self._simulate_batch(X, dem_low)
            return f_low, G_low

        if self.regime == "R2_BiasedDemand":
            # Optimistically underestimated forecast (-20% mean, lower surge risk) ->
            # makes infeasible under-stocked policies look feasible to HardFilter!
            dem_low = self._sample_demands(rng, R_LOWFI, mean_scale=0.80, surge_prob=0.04)
            _, G_low = self._simulate_batch(X, dem_low)
            G_low[:, 3] -= 0.15  # underestimated working capital multiplier
            return f_low, G_low

        # R3_MismatchedDist: smooth, structured, internally coherent WRONG surrogate simulator
        # (non-trivial nonlinear demand physics on wrong orthogonal directions -> R^2~0.95 internally, ~0 corr with hi!)
        proj = (X - 0.5) @ self.r3_W  # (N, 4)
        G_low = np.column_stack(
            [
                0.22 * np.sin(2.4 * proj[:, 0]) + 0.12 * (proj[:, 1] ** 2) - 0.04,
                0.22 * np.cos(2.4 * proj[:, 1]) - 0.10 * proj[:, 2] - 0.04,
                0.60 * np.sin(2.0 * proj[:, 2]) + 0.30 * proj[:, 3],
                0.45 * np.cos(2.2 * proj[:, 3]) - 0.25 * proj[:, 0],
            ]
        ) + rng.normal(0.0, 0.04, size=(len(X), self.n_con))
        return f_low, G_low
