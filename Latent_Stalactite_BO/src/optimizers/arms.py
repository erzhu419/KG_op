"""Six Matched Optimizer Arms for Paper 3 Phase 0 Anti-Cheating Kill-Gate.

All arms share:
  - Identical initial high-fi design `X_init` (N_init = 10 scrambled Sobol points)
  - Identical per-step candidate budget (`n_cand = 800`, exact joint Cholesky TS on top/full pool)
  - Identical strict `OracleMeter` cost tracking (cannot bypass high-fi/low-fi budgets)
  - Faithful Eriksson & Poloczek (2021, AISTATS) SCBO anisotropic trust-region state machine

Arms:
  1. `SCBO`: Pure high-fi Matérn-5/2 ARD GP + anisotropic TR + exact joint Constrained TS.
  2. `SAAS-SCBO`: Pure high-fi Sparse Axis-Aligned Subspace GP (Half-Cauchy prior) + SCBO TR.
  3. `MF-Joint-CK`: Standard ungated Layer-0 multi-fidelity co-kriging on BOTH f_low and g_low
     (exposes decoy-objective and garbage-constraint collapse of naive MF-BO).
  4. `Layer0-Gated-CK`: Ablation — exact same LOO-LPD gate & decoy-immune SCBO acquisition,
     but low-fi surrogate fitted in raw Layer-0 d-dim space (isolates Layer-1.5 lift).
  5. `HardFilter-L15`: Ablation — exact same trained `L15ManifoldEncoder` (identical weights),
     used as a hard low-fi feasibility filter without Stalagmite co-kriging calibration.
  6. `L15-Stalactite-SCBO`: Proposed method — Domain-agnostic Layer-1.5 Group-Sparse Huber
     Bottleneck + Active Subspace + Exact LOO-LPD Stacked Latent Co-Kriging + Decoy-Immune SCBO.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import norm
from scipy.stats.qmc import Sobol
import torch

from src.benchmarks.base import DualChannelBenchmark, OracleMeter, make_rng
from src.models.gp_core import ExactMatern52GP, SAASMatern52GP, UniversalKrigingGP
from src.models.l15_stalactite import (
    L15ManifoldEncoder,
    LOOGatedConstraintModel,
    Layer0LowFiSurrogate,
)

ALL_ARMS: Tuple[str, ...] = (
    "SCBO",
    "SAAS-SCBO",
    "MF-Joint-L15",
    "Layer0-Gated-CK",
    "HardFilter-L15",
    "L15-Stalactite-SCBO",
)


def _sobol_sample(dim: int, n: int, seed: int) -> np.ndarray:
    """Warning-free scrambled Sobol sample of exact size n via power-of-2 base draw."""
    m = max(1, int(math.ceil(math.log2(max(n, 2)))))
    pts = Sobol(d=dim, scramble=True, seed=int(seed)).random_base2(m)
    return pts[:n].copy()


@dataclass
class _SCBOTrustRegion:
    """Faithful Eriksson & Poloczek (2021) SCBO trust-region state."""

    dim: int
    length: float = 0.8
    length_min: float = 0.5 ** 7
    length_max: float = 1.6
    success_tol: int = 3
    fail_tol: int = 4
    success_count: int = 0
    fail_count: int = 0
    best_feas_val: Optional[float] = None
    best_min_viol: float = float("inf")

    def __post_init__(self) -> None:
        self.fail_tol = max(4, int(math.ceil(self.dim / 8.0)))

    def initialize_from_batch(self, f_init: np.ndarray, G_init: np.ndarray) -> None:
        """Seed TR incumbents from the initial design WITHOUT advancing adaptation counters (P0-4 FIX)."""
        feas = np.all(G_init <= 0.0, axis=1)
        if np.any(feas):
            self.best_feas_val = float(np.min(f_init[feas]))
        viols = np.sum(np.maximum(G_init, 0.0), axis=1)
        self.best_min_viol = float(np.min(viols))

    def update(self, f_new: float, g_new: np.ndarray) -> None:
        viol = float(np.sum(np.maximum(g_new, 0.0)))
        is_feas = bool(np.max(g_new) <= 0.0)
        improved = False
        if is_feas:
            if self.best_feas_val is None or f_new < self.best_feas_val - 1e-4 * max(
                1.0, abs(self.best_feas_val)
            ):
                self.best_feas_val = f_new
                improved = True
        elif self.best_feas_val is None:
            if math.isinf(self.best_min_viol) or viol < self.best_min_viol - 1e-4 * max(
                1.0, self.best_min_viol
            ):
                self.best_min_viol = viol
                improved = True

        if improved:
            self.success_count += 1
            self.fail_count = 0
        else:
            self.success_count = 0
            self.fail_count += 1

        if self.success_count >= self.success_tol:
            self.length = min(2.0 * self.length, self.length_max)
            self.success_count = 0
        elif self.fail_count >= self.fail_tol:
            self.length = max(0.5 * self.length, self.length_min)
            self.fail_count = 0
            if self.length <= self.length_min + 1e-12:
                self.length = 0.8


def _generate_tr_candidates(
    anchor: np.ndarray,
    length: float,
    lengthscales: Optional[np.ndarray],
    n_cand: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Lengthscale-anisotropic trust-region candidates with high-dim perturbation mask (SCBO)."""
    d = len(anchor)
    if lengthscales is not None and len(lengthscales) == d:
        w = np.asarray(lengthscales, dtype=np.float64)
        w = np.clip(w, 1e-3, 1e3)
        w = w / np.mean(w)
        # Geometric-mean normalization keeps TR hypervolume equal to length^d
        geom = float(np.exp(np.mean(np.log(w))))
        w = np.clip(w / max(geom, 1e-6), 0.15, 6.0)
    else:
        w = np.ones(d, dtype=np.float64)

    lb = np.clip(anchor - 0.5 * length * w, 0.0, 1.0)
    ub = np.clip(anchor + 0.5 * length * w, 0.0, 1.0)

    # Scrambled Sobol inside TR box
    sob_seed = int(rng.integers(0, 2**31 - 1))
    U = _sobol_sample(d, n_cand, sob_seed)
    pert = lb[None, :] + (ub - lb)[None, :] * U

    # SCBO coordinate perturbation probability: min(20 / d, 1.0)
    prob_pert = min(20.0 / float(d), 1.0)
    mask = rng.random((n_cand, d)) < prob_pert
    # Guarantee at least 1 perturbed coordinate per candidate
    empty_rows = ~np.any(mask, axis=1)
    if np.any(empty_rows):
        cols = rng.integers(0, d, size=int(np.sum(empty_rows)))
        mask[empty_rows, cols] = True

    cands = np.repeat(anchor[None, :], n_cand, axis=0)
    cands[mask] = pert[mask]
    return np.clip(cands, 0.0, 1.0)


def _select_scbo_ts_index(
    f_draw: np.ndarray,
    G_draws: np.ndarray,
) -> int:
    """Faithful Eriksson & Poloczek (2021) Constrained Thompson Sampling selection rule.

    1. Among candidates predicted feasible under the joint posterior sample (all G_draws <= 0),
       select argmin f_draw (MINIMIZATION).
    2. If NO candidate is feasible under the joint draw, select the candidate minimizing total
       sampled constraint violation sum_j max(G_draws_j, 0).
    """
    feas = np.all(G_draws <= 0.0, axis=1)
    if np.any(feas):
        idx_feas = np.where(feas)[0]
        return int(idx_feas[int(np.argmin(f_draw[idx_feas]))])
    viol = np.sum(np.maximum(G_draws, 0.0), axis=1)
    return int(np.argmin(viol))


def _propose_l15_corridor_points(
    encoder: L15ManifoldEncoder,
    seed_points: np.ndarray,
    n_starts: int = 16,
    n_steps: int = 35,
    lr: float = 0.05,
    bias_shift: Optional[np.ndarray] = None,
    rho_scale: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Differentiable zero-oracle-cost corridor search on the trained L15 neural surrogate.

    Finds points predicted to satisfy `rho_j * g_low_hat_j(x) + bias_j <= -margin` via
    projected gradient descent in [0, 1]^d (uses ONLY the already-trained low-fi neural net
    and optional high-fi calibration offset — ZERO extra oracle evaluations!).
    """
    assert encoder.net is not None and encoder.y_med is not None and encoder.y_scale is not None
    torch.set_num_threads(1)
    encoder.net.eval()

    x_init = np.clip(seed_points[:n_starts], 0.02, 0.98).astype(np.float32)
    x_var = torch.tensor(x_init, dtype=torch.float32, requires_grad=True)
    y_med_t = torch.tensor(encoder.y_med, dtype=torch.float32)
    y_sc_t = torch.tensor(encoder.y_scale, dtype=torch.float32)

    rho_t = (
        torch.tensor(rho_scale, dtype=torch.float32)
        if rho_scale is not None
        else torch.ones(encoder.n_con, dtype=torch.float32)
    )
    bias_t = (
        torch.tensor(bias_shift, dtype=torch.float32)
        if bias_shift is not None
        else torch.zeros(encoder.n_con, dtype=torch.float32)
    )

    opt = torch.optim.Adam([x_var], lr=lr)
    for _ in range(n_steps):
        opt.zero_grad()
        x_clamped = torch.clamp(x_var, 0.0, 1.0)
        g_pred = y_med_t + y_sc_t * encoder.net(x_clamped - 0.5)
        g_cal = rho_t * g_pred + bias_t
        # Smooth margin penalty pushing strictly inside the predicted feasible corridor
        viol = torch.relu(g_cal + 0.02)
        loss = torch.sum(viol * viol) + 0.05 * torch.sum(torch.relu(g_cal))
        loss.backward()
        opt.step()
        with torch.no_grad():
            x_var.clamp_(0.0, 1.0)

    return x_var.detach().numpy().astype(np.float64)


def _best_anchor_from_highfi(X_hi: np.ndarray, f_hi: np.ndarray, G_hi: np.ndarray) -> np.ndarray:
    feas = np.all(G_hi <= 0.0, axis=1)
    if np.any(feas):
        idx = np.where(feas)[0]
        return X_hi[int(idx[int(np.argmin(f_hi[idx]))])].copy()
    viol = np.sum(np.maximum(G_hi, 0.0), axis=1)
    return X_hi[int(np.argmin(viol))].copy()


def _select_eval_subset_for_joint_ts(
    X_cand: np.ndarray,
    mu_f: np.ndarray,
    sd_f: np.ndarray,
    p_feas: np.ndarray,
    max_joint: int = 320,
) -> np.ndarray:
    """Keep up to `max_joint` highest-priority candidates for fast exact joint Cholesky TS.

    Combines top feasibility-probability candidates, top LCB/EI-feasible candidates, and a
    diverse stride across the full candidate pool so exact Cholesky stays < 3ms per GP!
    """
    n = len(X_cand)
    if n <= max_joint:
        return np.arange(n, dtype=int)
    k1 = max_joint // 2
    k2 = max_joint // 3
    idx_pf = np.argsort(-p_feas)[:k1]
    lcb_score = -(mu_f - 1.5 * sd_f) * np.maximum(p_feas, 1e-4)
    idx_lcb = np.argsort(-lcb_score)[:k2]
    chosen = np.unique(np.concatenate([idx_pf, idx_lcb]))
    if len(chosen) < max_joint:
        rem = np.setdiff1d(np.arange(n, dtype=int), chosen, assume_unique=True)
        stride = np.linspace(0, len(rem) - 1, max_joint - len(chosen), dtype=int)
        chosen = np.concatenate([chosen, rem[stride]])
    return chosen[:max_joint]


def run_arm(
    arm_name: str,
    benchmark: DualChannelBenchmark,
    seed: int,
    n_init: int = 10,
    n_hi_dual: int = 40,
    n_hi_pure: int = 80,
    n_low: int = 600,
    n_cand: int = 800,
    shared_l15_encoder: Optional[L15ManifoldEncoder] = None,
    shared_lowfi_data: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Execute one optimizer arm on `benchmark` with strict OracleMeter accounting.

    Note: `shared_l15_encoder` and `shared_lowfi_data` allow `HardFilter-L15` and
    `L15-Stalactite-SCBO` to receive the EXACT same low-fi draw and trained Layer-1.5
    encoder (for zero-variance paired ablation), while still billing `n_low` calls cleanly
    through each arm's own `OracleMeter`!
    """
    if arm_name not in ALL_ARMS:
        raise ValueError(f"Unknown arm_name={arm_name!r}")

    t0 = time.perf_counter()
    d = benchmark.dim
    m = benchmark.n_con
    is_pure_hi = arm_name in ("SCBO", "SAAS-SCBO")
    max_hi = int(n_hi_pure if is_pure_hi else n_hi_dual)
    max_lo = 0 if is_pure_hi else int(n_low)

    low_rng = make_rng(seed * 2027 + 17)
    opt_rng = make_rng(seed * 1009 + 37 + ALL_ARMS.index(arm_name))
    meter = OracleMeter(
        benchmark=benchmark,
        low_rng=low_rng,
        max_highfi=max_hi,
        max_lowfi=max_lo,
    )

    # 1. Identical initial high-fi design across ALL 6 arms
    X_init = _sobol_sample(d, n_init, seed * 23 + 2)
    f_hi, G_hi = meter.eval_highfi(X_init)
    X_hi = X_init.copy()

    tr = _SCBOTrustRegion(dim=d)
    tr.initialize_from_batch(f_hi, G_hi)

    # 2. Low-fidelity Stalactite phase (dual-channel arms ONLY; billed strictly via OracleMeter!)
    X_low: Optional[np.ndarray] = None
    f_low: Optional[np.ndarray] = None
    G_low: Optional[np.ndarray] = None
    l15_enc: Optional[L15ManifoldEncoder] = None
    l15_f_enc: Optional[L15ManifoldEncoder] = None
    l0_g_surr: Optional[Layer0LowFiSurrogate] = None
    lowfi_fit_sec: float = 0.0

    if not is_pure_hi:
        t_lf = time.perf_counter()
        if shared_lowfi_data is not None:
            X_low_s, f_low_s, G_low_s = shared_lowfi_data
            # Bill exact n_low calls via meter and verify deterministic bit-exact match
            f_low_m, G_low_m = meter.eval_lowfi(X_low_s)
            if not np.allclose(G_low_m, G_low_s, atol=1e-10, rtol=1e-10):
                raise RuntimeError("Shared low-fi data diverged from metered low-fi oracle!")
            X_low, f_low, G_low = X_low_s, f_low_m, G_low_m
        else:
            X_low = _sobol_sample(d, n_low, seed * 23 + 1)
            f_low, G_low = meter.eval_lowfi(X_low)

        if arm_name in ("HardFilter-L15", "L15-Stalactite-SCBO", "MF-Joint-L15"):
            if shared_l15_encoder is not None:
                l15_enc = shared_l15_encoder
            else:
                l15_enc = L15ManifoldEncoder(seed=seed * 97 + 13).fit(X_low, G_low)
            if arm_name == "MF-Joint-L15":
                l15_f_enc = L15ManifoldEncoder(
                    bottleneck_rank=8, max_subspace_dim=8, epochs=180, seed=seed * 97 + 53
                ).fit(X_low, f_low[:, None])
        elif arm_name == "Layer0-Gated-CK":
            l0_g_surr = Layer0LowFiSurrogate().fit(X_low, G_low)
        lowfi_fit_sec = float(time.perf_counter() - t_lf)

    # 3. Sequential High-Fi Bayesian Optimization Loop
    n_iters = max_hi - n_init
    gate_weights_history: List[List[List[float]]] = []
    rho_history: List[List[float]] = []

    for st in range(n_iters):
        # Shared per-step global Sobol candidate pool across arms (exact n_cand cardinality!)
        n_global = n_cand // 2
        n_local_total = n_cand - n_global
        sob_pool = _sobol_sample(d, n_global, seed * 1000 + st + 30)
        feas_mask = np.all(G_hi <= 0.0, axis=1)
        has_feas = bool(np.any(feas_mask))
        gate_non_null_mean: Optional[float] = None

        # --- ARM 1 & 2: Pure High-Fi SCBO / SAAS-SCBO ---
        if arm_name in ("SCBO", "SAAS-SCBO"):
            gp_cls = SAASMatern52GP if arm_name == "SAAS-SCBO" else ExactMatern52GP
            gp_f = gp_cls(max_iter=65).fit(X_hi, f_hi)
            gp_gs = [gp_cls(max_iter=65).fit(X_hi, G_hi[:, j]) for j in range(m)]

            anchor = _best_anchor_from_highfi(X_hi, f_hi, G_hi)
            ls_ref = gp_f.lengthscales if has_feas else np.mean([g.lengthscales for g in gp_gs], axis=0)
            tr_cands = _generate_tr_candidates(anchor, tr.length, ls_ref, n_local_total, opt_rng)
            X_cand = np.vstack([tr_cands, sob_pool])

            mu_f, sd_f = gp_f.predict(X_cand, return_cov=False)
            p_feas = np.ones(len(X_cand), dtype=np.float64)
            for j in range(m):
                mg, sg = gp_gs[j].predict(X_cand, return_cov=False)
                p_feas *= norm.cdf(-mg / np.maximum(sg, 1e-6))

            sub = _select_eval_subset_for_joint_ts(X_cand, mu_f, sd_f, p_feas)
            X_sub = X_cand[sub]
            f_draw = gp_f.sample_joint(X_sub, opt_rng, n_samples=1)[0]
            G_draws = np.column_stack(
                [gp_gs[j].sample_joint(X_sub, opt_rng, n_samples=1)[0] for j in range(m)]
            )
            pick = sub[_select_scbo_ts_index(f_draw, G_draws)]
            x_next = X_cand[pick : pick + 1]

        # --- ARM 3: MF-Joint-L15 (Standard Ungated Multi-Fidelity Co-Kriging on BOTH f_low and g_low!) ---
        elif arm_name == "MF-Joint-L15":
            assert l15_f_enc is not None and l15_enc is not None
            Zf_hi = l15_f_enc.project(X_hi)
            hf_low_hi = l15_f_enc.predict(X_hi)[:, 0]
            Zg_hi = l15_enc.project(X_hi)
            hg_low_hi = l15_enc.predict(X_hi)

            uk_f = UniversalKrigingGP(ard=True, nonneg_rho=False, max_iter=60).fit(
                Zf_hi, f_hi, h_low=hf_low_hi
            )
            uk_gs = [
                UniversalKrigingGP(ard=True, nonneg_rho=False, max_iter=60).fit(
                    Zg_hi, G_hi[:, j], h_low=hg_low_hi[:, j]
                )
                for j in range(m)
            ]

            if has_feas:
                anchor = _best_anchor_from_highfi(X_hi, f_hi, G_hi)
            else:
                Zg_sob = l15_enc.project(sob_pool)
                hg_sob = l15_enc.predict(sob_pool)
                pred_g_sob = np.column_stack(
                    [uk_gs[j].predict(Zg_sob, h_test=hg_sob[:, j])[0] for j in range(m)]
                )
                anchor = sob_pool[int(np.argmin(np.sum(np.maximum(pred_g_sob, 0.0), axis=1)))].copy()

            tr_cands = _generate_tr_candidates(anchor, tr.length, None, n_local_total, opt_rng)
            X_cand = np.vstack([tr_cands, sob_pool])
            Zf_cand = l15_f_enc.project(X_cand)
            hf_cand = l15_f_enc.predict(X_cand)[:, 0]
            Zg_cand = l15_enc.project(X_cand)
            hg_cand = l15_enc.predict(X_cand)

            mu_f, sd_f = uk_f.predict(Zf_cand, h_test=hf_cand, return_cov=False)
            p_feas = np.ones(len(X_cand), dtype=np.float64)
            for j in range(m):
                mg, sg = uk_gs[j].predict(Zg_cand, h_test=hg_cand[:, j], return_cov=False)
                p_feas *= norm.cdf(-mg / np.maximum(sg, 1e-6))

            sub = _select_eval_subset_for_joint_ts(X_cand, mu_f, sd_f, p_feas)
            f_draw = uk_f.sample_joint(Zf_cand[sub], h_test=hf_cand[sub], rng=opt_rng, n_samples=1)[0]
            G_draws = np.column_stack(
                [
                    uk_gs[j].sample_joint(
                        Zg_cand[sub], h_test=hg_cand[sub, j], rng=opt_rng, n_samples=1
                    )[0]
                    for j in range(m)
                ]
            )
            pick = sub[_select_scbo_ts_index(f_draw, G_draws)]
            x_next = X_cand[pick : pick + 1]

        # --- ARM 4: Layer0-Gated-CK (Same LOO-LPD gate & decoy-immune SCBO, RAW Layer-0 surrogate!) ---
        elif arm_name == "Layer0-Gated-CK":
            assert l0_g_surr is not None
            gp_f = ExactMatern52GP(ard=True, max_iter=65).fit(X_hi, f_hi)
            hg_hi = l0_g_surr.predict(X_hi)
            gated_gs = [
                LOOGatedConstraintModel(conservative_null_prior=1.5, use_latent_subspace=False).fit(
                    X_hi, G_hi[:, j], Z_hi=None, h_low_hi=hg_hi[:, j], lowfi_valid=True
                )
                for j in range(m)
            ]
            non_null_w = [float(1.0 - gm.weights[0]) for gm in gated_gs]
            gate_non_null_mean = float(np.mean(non_null_w))
            gate_weights_history.append([gm.weights.tolist() for gm in gated_gs])
            rho_history.append([gm.rho_hat for gm in gated_gs])

            if has_feas or max(non_null_w) <= 0.25:
                anchor = _best_anchor_from_highfi(X_hi, f_hi, G_hi)
            else:
                hg_sob = l0_g_surr.predict(sob_pool)
                pf_sob = np.ones(len(sob_pool), dtype=np.float64)
                viol_sob = np.zeros(len(sob_pool), dtype=np.float64)
                for j in range(m):
                    mg, _, pfj = gated_gs[j].predict_moments_and_pfeas(
                        sob_pool, Z_test=None, h_test=hg_sob[:, j]
                    )
                    pf_sob *= pfj
                    viol_sob += np.maximum(mg, 0.0)
                anchor = (
                    sob_pool[int(np.argmax(pf_sob))].copy()
                    if float(np.max(pf_sob)) > 1e-6
                    else sob_pool[int(np.argmin(viol_sob))].copy()
                )

            tr_cands = _generate_tr_candidates(anchor, tr.length, gp_f.lengthscales, n_local_total, opt_rng)
            X_cand = np.vstack([tr_cands, sob_pool])
            hg_cand = l0_g_surr.predict(X_cand)

            mu_f, sd_f = gp_f.predict(X_cand, return_cov=False)
            p_feas = np.ones(len(X_cand), dtype=np.float64)
            for j in range(m):
                _, _, pfj = gated_gs[j].predict_moments_and_pfeas(
                    X_cand, Z_test=None, h_test=hg_cand[:, j]
                )
                p_feas *= pfj

            sub = _select_eval_subset_for_joint_ts(X_cand, mu_f, sd_f, p_feas)
            X_sub = X_cand[sub]
            f_draw = gp_f.sample_joint(X_sub, opt_rng, n_samples=1)[0]
            G_draws = np.column_stack(
                [
                    gated_gs[j].sample_bma_joint(
                        X_sub, Z_test=None, h_test=hg_cand[sub, j], rng=opt_rng
                    )
                    for j in range(m)
                ]
            )
            pick = sub[_select_scbo_ts_index(f_draw, G_draws)]
            x_next = X_cand[pick : pick + 1]

        # --- ARM 5: HardFilter-L15 (Same trained Layer-1.5 encoder, HARD filter, NO calibration!) ---
        elif arm_name == "HardFilter-L15":
            assert l15_enc is not None and X_low is not None
            gp_f = ExactMatern52GP(ard=True, max_iter=65).fit(X_hi, f_hi)

            gl_sob = l15_enc.predict(sob_pool)
            n_cor_starts = min(16, max(1, n_local_total - 1), len(sob_pool))
            top_seeds = sob_pool[np.argsort(np.sum(np.maximum(gl_sob, 0.0), axis=1))[:n_cor_starts]]
            corridor_pts = _propose_l15_corridor_points(l15_enc, top_seeds, n_starts=n_cor_starts, n_steps=30)

            if has_feas:
                anchor = _best_anchor_from_highfi(X_hi, f_hi, G_hi)
            else:
                gl_cor = l15_enc.predict(corridor_pts)
                anchor = corridor_pts[int(np.argmin(np.sum(np.maximum(gl_cor, 0.0), axis=1)))].copy()

            tr_cands = _generate_tr_candidates(
                anchor, tr.length, gp_f.lengthscales, n_local_total - len(corridor_pts), opt_rng
            )
            X_cand = np.vstack([corridor_pts, tr_cands, sob_pool])
            gl_cand = l15_enc.predict(X_cand)
            ok = np.all(gl_cand <= 0.0, axis=1)

            if np.any(ok):
                ok_idx = np.where(ok)[0]
                mu_f, sd_f = gp_f.predict(X_cand[ok_idx], return_cov=False)
                if len(ok_idx) > 320:
                    top_ok = np.argsort(mu_f - 1.5 * sd_f)[:320]
                    ok_idx = ok_idx[top_ok]
                f_draw = gp_f.sample_joint(X_cand[ok_idx], opt_rng, n_samples=1)[0]
                pick = int(ok_idx[int(np.argmin(f_draw))])
            else:
                pick = int(np.argmin(np.sum(np.maximum(gl_cand, 0.0), axis=1)))
            x_next = X_cand[pick : pick + 1]

        # --- ARM 6: L15-Stalactite-SCBO (OUR PROPOSED METHOD!) ---
        else:
            assert l15_enc is not None
            gp_f = ExactMatern52GP(ard=True, max_iter=65).fit(X_hi, f_hi)
            Z_hi = l15_enc.project(X_hi)
            gl_hi = l15_enc.predict(X_hi)
            assert l15_enc.val_r2 is not None

            gated_gs = [
                LOOGatedConstraintModel(conservative_null_prior=1.5, use_latent_subspace=True).fit(
                    X_hi,
                    G_hi[:, j],
                    Z_hi=Z_hi,
                    h_low_hi=gl_hi[:, j],
                    lowfi_valid=bool(l15_enc.val_r2[j] >= 0.05),
                )
                for j in range(m)
            ]
            non_null_w = [float(1.0 - gm.weights[0]) for gm in gated_gs]
            gate_non_null_mean = float(np.mean(non_null_w))
            gate_weights_history.append([gm.weights.tolist() for gm in gated_gs])
            rho_history.append([gm.rho_hat for gm in gated_gs])

            # `proposal_gate_open` controls ONLY corridor refinement & pre-feasibility anchor;
            # P0-2 FIX: ALWAYS supply Z_cand & gl_cand whenever ANY constraint carries non-null weight!
            proposal_gate_open = max(non_null_w) > 0.25
            any_non_null = max(non_null_w) > 0.0
            corridor_pts = np.empty((0, d), dtype=np.float64)

            if proposal_gate_open:
                rho_vec = np.array(
                    [
                        gm.m2_cokrig.rho_orig if (gm.m2_cokrig is not None and gm.weights[2] > 0.1) else 0.0
                        for gm in gated_gs
                    ],
                    dtype=np.float64,
                )
                bias_vec = np.array(
                    [
                        gm.m2_cokrig.bias_orig if (gm.m2_cokrig is not None and gm.weights[2] > 0.1) else 0.0
                        for gm in gated_gs
                    ],
                    dtype=np.float64,
                )
                if float(np.max(rho_vec)) > 0.05:
                    gl_sob = l15_enc.predict(sob_pool)
                    cal_sob = gl_sob * rho_vec[None, :] + bias_vec[None, :]
                    n_cor_starts = min(16, max(1, n_local_total - 1), len(sob_pool))
                    top_seeds = sob_pool[np.argsort(np.sum(np.maximum(cal_sob, 0.0), axis=1))[:n_cor_starts]]
                    corridor_pts = _propose_l15_corridor_points(
                        l15_enc,
                        top_seeds,
                        n_starts=n_cor_starts,
                        n_steps=30,
                        bias_shift=bias_vec,
                        rho_scale=rho_vec,
                    )

            if has_feas or not proposal_gate_open:
                anchor = _best_anchor_from_highfi(X_hi, f_hi, G_hi)
            else:
                eval_anchor_pool = (
                    np.vstack([corridor_pts, sob_pool]) if len(corridor_pts) > 0 else sob_pool
                )
                Z_ap = l15_enc.project(eval_anchor_pool)
                gl_ap = l15_enc.predict(eval_anchor_pool)
                pf_ap = np.ones(len(eval_anchor_pool), dtype=np.float64)
                viol_ap = np.zeros(len(eval_anchor_pool), dtype=np.float64)
                for j in range(m):
                    mg, _, pfj = gated_gs[j].predict_moments_and_pfeas(
                        eval_anchor_pool, Z_test=Z_ap, h_test=gl_ap[:, j]
                    )
                    pf_ap *= pfj
                    viol_ap += np.maximum(mg, 0.0)
                anchor = (
                    eval_anchor_pool[int(np.argmax(pf_ap))].copy()
                    if float(np.max(pf_ap)) > 1e-6
                    else eval_anchor_pool[int(np.argmin(viol_ap))].copy()
                )

            n_tr = n_local_total - len(corridor_pts)
            tr_cands = _generate_tr_candidates(anchor, tr.length, gp_f.lengthscales, n_tr, opt_rng)
            X_cand = (
                np.vstack([corridor_pts, tr_cands, sob_pool])
                if len(corridor_pts) > 0
                else np.vstack([tr_cands, sob_pool])
            )
            assert len(X_cand) == n_cand, f"Candidate cardinality mismatch: {len(X_cand)} != {n_cand}"
            Z_cand = l15_enc.project(X_cand) if any_non_null else None
            gl_cand = l15_enc.predict(X_cand) if any_non_null else None

            mu_f, sd_f = gp_f.predict(X_cand, return_cov=False)
            p_feas = np.ones(len(X_cand), dtype=np.float64)
            for j in range(m):
                _, _, pfj = gated_gs[j].predict_moments_and_pfeas(
                    X_cand,
                    Z_test=Z_cand,
                    h_test=(gl_cand[:, j] if gl_cand is not None else None),
                )
                p_feas *= pfj

            sub = _select_eval_subset_for_joint_ts(X_cand, mu_f, sd_f, p_feas)
            X_sub = X_cand[sub]
            Z_sub = Z_cand[sub] if Z_cand is not None else None
            f_draw = gp_f.sample_joint(X_sub, opt_rng, n_samples=1)[0]
            G_draws = np.column_stack(
                [
                    gated_gs[j].sample_bma_joint(
                        X_sub,
                        Z_test=Z_sub,
                        h_test=(gl_cand[sub, j] if gl_cand is not None else None),
                        rng=opt_rng,
                    )
                    for j in range(m)
                ]
            )
            pick = sub[_select_scbo_ts_index(f_draw, G_draws)]
            x_next = X_cand[pick : pick + 1]

        nf, nG = meter.eval_highfi(x_next, gate_non_null_mean=gate_non_null_mean)
        X_hi = np.vstack([X_hi, x_next])
        f_hi = np.concatenate([f_hi, nf])
        G_hi = np.vstack([G_hi, nG])
        tr.update(float(nf[0]), nG[0])

    wall_sec = float(time.perf_counter() - t0)

    # Equal-total-cost snapshots across cost ratios c_hi / c_low in {500, 100, 30, 15}
    # Dual budget = n_hi_dual + n_low / ratio (in high-fi units)
    cost_snapshots: Dict[str, Any] = {}
    for ratio in (500, 100, 50, 30, 15):
        tot_budget = float(n_hi_dual) + float(n_low) / float(ratio)
        cost_snapshots[f"ratio_{ratio}"] = meter.snapshot_at_cost(tot_budget, float(ratio))
    # Also exact fixed high-fi budget snapshot (N_hi = n_hi_dual, ignoring low-fi cost)
    cost_snapshots["equal_nhi_40"] = meter.snapshot_at_cost(float(n_hi_dual), float("inf"))

    # Full anytime curve (penalized_best_obj and feasible_utility at every high-fi step)
    anytime_pen = [round(e.penalized_best_obj, 6) for e in meter.trace]
    anytime_util = [round(e.feasible_utility, 6) for e in meter.trace]
    anytime_feas = [1 if e.feasible else 0 for e in meter.trace]

    final_gate_non_null = (
        float(np.mean([1.0 - w[0] for w in gate_weights_history[-1]]))
        if gate_weights_history
        else None
    )
    mean_gate_non_null = (
        float(
            np.mean(
                [
                    np.mean([1.0 - w[0] for w in step_w])
                    for step_w in gate_weights_history
                ]
            )
        )
        if gate_weights_history
        else None
    )
    final_rho_mean = float(np.mean(rho_history[-1])) if rho_history else None

    return {
        "arm": arm_name,
        "domain": benchmark.name,
        "regime": benchmark.regime,
        "seed": int(seed),
        "n_highfi_calls": meter.n_highfi_calls,
        "n_lowfi_calls": meter.n_lowfi_calls,
        "wall_sec": round(wall_sec, 3),
        "lowfi_fit_sec": round(lowfi_fit_sec, 3),
        "l15_subspace_dim": int(l15_enc.subspace_dim) if l15_enc is not None else None,
        "l15_val_r2": [round(float(v), 4) for v in l15_enc.val_r2]
        if (l15_enc is not None and l15_enc.val_r2 is not None)
        else None,
        "final_gate_non_null": round(final_gate_non_null, 4)
        if final_gate_non_null is not None
        else None,
        "mean_gate_non_null": round(mean_gate_non_null, 4)
        if mean_gate_non_null is not None
        else None,
        "final_rho_mean": round(final_rho_mean, 4) if final_rho_mean is not None else None,
        "cost_snapshots": cost_snapshots,
        "anytime_penalized_best_obj": anytime_pen,
        "anytime_feasible_utility": anytime_util,
        "anytime_feasible_flags": anytime_feas,
    }
