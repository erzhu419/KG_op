"""Seven Matched Optimizer Arms for Paper 3 Phase 0 Anti-Cheating Kill-Gate (Round 2 Hardened).

Closes P3-R1-01, P3-R1-02, P3-R1-03, P3-R1-04:
  - ZERO objective-offset-sensitive shortlist screening: exact lower-triangular Cholesky
    joint Thompson Sampling over the FULL `n_cand = 600` candidate pool (100% invariant to
    additive objective offsets f -> f + C).
  - Shared ambient policy `_propose_ambient_step` with purpose-keyed RNG streams
    (`tr_rng`, `ts_rng`, `mix_rng`) guaranteeing BIT-IDENTICAL candidates & selection
    between `SCBO-q1` and forced-null `L15-Stalactite-SCBO` both before and after feasibility.
  - Documented 4-grid fixed-tau LOO-selected MAP-SAAS (`SAAS-MAP-SCBO`, Eriksson & Jankowiak
    2021 Supplement).
  - Clean single-factor causal arms (`L15-NoCorridorGrad` isolating representation+gate from
    corridor gradient refinement; `MF-Joint-Matched` matching constraint models & proposals
    with signed-slope objective co-kriging + AMBIENT high-fi residual) alongside whole-policy
    contrasts (`Layer0-Gated-CK`, `HardFilter-L15`).
  - Full-precision serialization of gate weights (both `last_decision` on N-1 obs and explicit
    `endpoint_refit` on all N obs) plus complete raw audit receipts (`X_hi`, `f_hi`, `G_hi`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats.qmc import Sobol
import torch

from src.benchmarks.base import DualChannelBenchmark, OracleMeter, hash_array, make_rng
from src.models.gp_core import ExactMatern52GP, SAASMatern52GP, UniversalKrigingGP
from src.models.l15_stalactite import (
    L15ManifoldEncoder,
    LOOGatedConstraintModel,
    Layer0LowFiSurrogate,
)

ALL_ARMS: Tuple[str, ...] = (
    "SCBO-q1",
    "SAAS-MAP-SCBO",
    "Layer0-Gated-CK",
    "HardFilter-L15",
    "MF-Joint-Matched",
    "L15-NoCorridorGrad",
    "L15-Stalactite-SCBO",
)

PURE_HI_ARMS: Tuple[str, ...] = ("SCBO-q1", "SAAS-MAP-SCBO")


def _sobol_sample(dim: int, n: int, seed: int) -> np.ndarray:
    """Warning-free scrambled Sobol sample of exact size n via power-of-2 base draw."""
    if n <= 0:
        return np.empty((0, dim), dtype=np.float64)
    m = max(1, int(math.ceil(math.log2(max(n, 2)))))
    pts = Sobol(d=dim, scramble=True, seed=int(seed)).random_base2(m)
    return pts[:n].copy()


@dataclass
class _SCBOTrustRegion:
    """Adapted q=1 SCBO trust-region state (`fail_tol = max(4, ceil(d/8))` for N_hi <= 80)."""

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
    f_scale: float = 1.0

    def __post_init__(self) -> None:
        self.fail_tol = max(4, int(math.ceil(self.dim / 8.0)))

    def initialize_from_batch(self, f_init: np.ndarray, G_init: np.ndarray) -> None:
        """Seed TR incumbents & translation-invariant objective spread scale WITHOUT advancing counters."""
        self.f_scale = max(1.0, float(np.std(f_init)))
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
            if self.best_feas_val is None or f_new < self.best_feas_val - 1e-4 * self.f_scale:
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
    tr_rng: np.random.Generator,
) -> np.ndarray:
    """Lengthscale-anisotropic trust-region candidates with high-dim perturbation mask (SCBO)."""
    d = len(anchor)
    if n_cand <= 0:
        return np.empty((0, d), dtype=np.float64)
    if lengthscales is not None and len(lengthscales) == d:
        w = np.asarray(lengthscales, dtype=np.float64)
        w = np.clip(w, 1e-3, 1e3)
        w = w / np.mean(w)
        geom = float(np.exp(np.mean(np.log(w))))
        w = np.clip(w / max(geom, 1e-6), 0.15, 6.0)
    else:
        w = np.ones(d, dtype=np.float64)

    lb = np.clip(anchor - 0.5 * length * w, 0.0, 1.0)
    ub = np.clip(anchor + 0.5 * length * w, 0.0, 1.0)

    sob_seed = int(tr_rng.integers(0, 2**31 - 1))
    U = _sobol_sample(d, n_cand, sob_seed)
    pert = lb[None, :] + (ub - lb)[None, :] * U

    prob_pert = min(20.0 / float(d), 1.0)
    mask = tr_rng.random((n_cand, d)) < prob_pert
    empty_rows = ~np.any(mask, axis=1)
    if np.any(empty_rows):
        cols = tr_rng.integers(0, d, size=int(np.sum(empty_rows)))
        mask[empty_rows, cols] = True

    cands = np.repeat(anchor[None, :], n_cand, axis=0)
    cands[mask] = pert[mask]
    return np.clip(cands, 0.0, 1.0)


def _select_scbo_ts_index(f_draw: np.ndarray, G_draws: np.ndarray) -> int:
    """Exact Constrained Thompson Sampling (100% invariant to additive objective shifts f -> f + C)."""
    feas = np.all(G_draws <= 0.0, axis=1)
    if np.any(feas):
        idx_feas = np.where(feas)[0]
        return int(idx_feas[int(np.argmin(f_draw[idx_feas]))])
    viol = np.sum(np.maximum(G_draws, 0.0), axis=1)
    return int(np.argmin(viol))


def _best_anchor_from_highfi(X_hi: np.ndarray, f_hi: np.ndarray, G_hi: np.ndarray) -> np.ndarray:
    feas = np.all(G_hi <= 0.0, axis=1)
    if np.any(feas):
        idx = np.where(feas)[0]
        return X_hi[int(idx[int(np.argmin(f_hi[idx]))])].copy()
    viol = np.sum(np.maximum(G_hi, 0.0), axis=1)
    return X_hi[int(np.argmin(viol))].copy()


def _propose_ambient_step(
    X_hi: np.ndarray,
    f_hi: np.ndarray,
    G_hi: np.ndarray,
    gp_f: ExactMatern52GP,
    gp_gs: List[ExactMatern52GP],
    tr: _SCBOTrustRegion,
    n_cand: int,
    tr_rng: np.random.Generator,
    ts_rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Shared ambient TR + full-pool exact joint Cholesky Constrained TS step (P3-R1-02 FIX).

    Used identically by `SCBO-q1`, `SAAS-MAP-SCBO`, and exact all-null fallbacks of gated arms.
    Returns `(x_next (1, d), X_cand (n_cand, d))`.
    """
    has_feas = bool(np.any(np.all(G_hi <= 0.0, axis=1)))
    anchor = _best_anchor_from_highfi(X_hi, f_hi, G_hi)
    ls_ref = gp_f.lengthscales if has_feas else np.mean([g.lengthscales for g in gp_gs], axis=0)
    X_cand = _generate_tr_candidates(anchor, tr.length, ls_ref, n_cand, tr_rng)

    f_draw = gp_f.sample_joint(X_cand, ts_rng, n_samples=1)[0]
    G_draws = np.column_stack([g.sample_joint(X_cand, ts_rng, n_samples=1)[0] for g in gp_gs])
    pick = _select_scbo_ts_index(f_draw, G_draws)
    return X_cand[pick : pick + 1].copy(), X_cand


def _propose_l15_corridor_points(
    encoder: L15ManifoldEncoder,
    seed_points: np.ndarray,
    n_starts: int = 16,
    n_steps: int = 30,
    lr: float = 0.05,
    bias_shift: Optional[np.ndarray] = None,
    rho_scale: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Differentiable zero-oracle-cost corridor search on the trained L15 neural surrogate."""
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
        viol = torch.relu(g_cal + 0.02)
        loss = torch.sum(viol * viol) + 0.05 * torch.sum(torch.relu(g_cal))
        loss.backward()
        opt.step()
        with torch.no_grad():
            x_var.clamp_(0.0, 1.0)

    return x_var.detach().numpy().astype(np.float64)


def run_arm(
    arm_name: str,
    benchmark: DualChannelBenchmark,
    seed: int,
    n_init: int = 10,
    n_hi_dual: int = 40,
    n_hi_pure: int = 80,
    n_low: int = 600,
    n_cand: int = 600,
    shared_l15_encoder: Optional[L15ManifoldEncoder] = None,
    shared_l15_fit_sec: float = 0.0,
    shared_lowfi_data: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    force_null_gate: bool = False,
) -> Dict[str, Any]:
    """Execute one optimizer arm on `benchmark` with strict OracleMeter & full audit receipts."""
    if arm_name not in ALL_ARMS:
        raise ValueError(f"Unknown arm_name={arm_name!r}")
    if n_cand < 4:
        raise ValueError(f"n_cand must be >= 4, got {n_cand}")

    t0 = time.perf_counter()
    d = benchmark.dim
    m = benchmark.n_con
    is_pure_hi = arm_name in PURE_HI_ARMS
    max_hi = int(n_hi_pure if is_pure_hi else n_hi_dual)
    max_lo = 0 if is_pure_hi else int(n_low)

    low_rng = make_rng(seed * 2027 + 17)
    # Purpose-keyed Common Random Numbers (CRN) shared across ALL arms per seed:
    # reduces paired variance AND ensures bit-identical trajectories whenever the LOO gate naturally hits (1,0,0)!
    tr_rng = make_rng(seed * 1009 + 37)
    ts_rng = make_rng(seed * 2003 + 73)
    mix_rng = make_rng(seed * 3001 + 109)

    meter = OracleMeter(
        benchmark=benchmark,
        low_rng=low_rng,
        max_highfi=max_hi,
        max_lowfi=max_lo,
    )

    # 1. Identical initial high-fi design across ALL 7 arms
    X_init = _sobol_sample(d, n_init, seed * 23 + 2)
    f_hi, G_hi = meter.eval_highfi(X_init)
    X_hi = X_init.copy()

    tr = _SCBOTrustRegion(dim=d)
    tr.initialize_from_batch(f_hi, G_hi)

    # 2. Low-fidelity Stalactite phase (billed strictly via OracleMeter!)
    X_low: Optional[np.ndarray] = None
    f_low: Optional[np.ndarray] = None
    G_low: Optional[np.ndarray] = None
    l15_enc: Optional[L15ManifoldEncoder] = None
    l0_g_surr: Optional[Layer0LowFiSurrogate] = None
    l0_f_surr: Optional[Layer0LowFiSurrogate] = None
    own_lowfi_fit_sec: float = 0.0
    amortized_shared_enc_sec: float = 0.0
    lowfi_x_sha: Optional[str] = None
    lowfi_g_sha: Optional[str] = None

    if not is_pure_hi:
        t_lf = time.perf_counter()
        if shared_lowfi_data is not None:
            X_low_s, _, G_low_s = shared_lowfi_data
            f_low_m, G_low_m = meter.eval_lowfi(X_low_s)
            if not np.allclose(G_low_m, G_low_s, atol=1e-10, rtol=1e-10):
                raise RuntimeError("Shared low-fi data diverged from metered low-fi oracle!")
            X_low, f_low, G_low = X_low_s, f_low_m, G_low_m
        else:
            X_low = _sobol_sample(d, n_low, seed * 23 + 1)
            f_low, G_low = meter.eval_lowfi(X_low)

        lowfi_x_sha = hash_array(X_low)
        lowfi_g_sha = hash_array(G_low)

        if arm_name in (
            "HardFilter-L15",
            "MF-Joint-Matched",
            "L15-NoCorridorGrad",
            "L15-Stalactite-SCBO",
        ):
            if shared_l15_encoder is not None:
                l15_enc = shared_l15_encoder
                amortized_shared_enc_sec = float(shared_l15_fit_sec)
            else:
                l15_enc = L15ManifoldEncoder(seed=seed * 97 + 13).fit(X_low, G_low)
            if arm_name == "MF-Joint-Matched":
                # Ambient Layer-0 objective low-fi surrogate (does NOT trap high-fi residual in decoy subspace!)
                l0_f_surr = Layer0LowFiSurrogate().fit(X_low, f_low[:, None])
        elif arm_name == "Layer0-Gated-CK":
            l0_g_surr = Layer0LowFiSurrogate().fit(X_low, G_low)
        own_lowfi_fit_sec = float(time.perf_counter() - t_lf)

    # 3. Sequential High-Fi Bayesian Optimization Loop
    n_iters = max_hi - n_init
    gate_weights_history: List[List[List[float]]] = []
    rho_history: List[List[float]] = []

    for st in range(n_iters):
        feas_mask = np.all(G_hi <= 0.0, axis=1)
        has_feas = bool(np.any(feas_mask))
        gate_non_null_mean: Optional[float] = None

        # --- ARM 1 & 2: Pure High-Fi SCBO-q1 / SAAS-MAP-SCBO ---
        if arm_name in PURE_HI_ARMS:
            gp_cls = SAASMatern52GP if arm_name == "SAAS-MAP-SCBO" else ExactMatern52GP
            gp_f = gp_cls(max_iter=65).fit(X_hi, f_hi)
            gp_gs = [gp_cls(max_iter=65).fit(X_hi, G_hi[:, j]) for j in range(m)]
            x_next, _ = _propose_ambient_step(X_hi, f_hi, G_hi, gp_f, gp_gs, tr, n_cand, tr_rng, ts_rng)

        # --- ARM 3: Layer0-Gated-CK (Whole-policy contrast without Layer-1.5) ---
        elif arm_name == "Layer0-Gated-CK":
            assert l0_g_surr is not None
            gp_f = ExactMatern52GP(ard=True, max_iter=65).fit(X_hi, f_hi)
            hg_hi = l0_g_surr.predict(X_hi)
            gated_gs = [
                LOOGatedConstraintModel(conservative_null_prior=1.5, use_latent_subspace=False).fit(
                    X_hi, G_hi[:, j], Z_hi=None, h_low_hi=hg_hi[:, j], lowfi_valid=(not force_null_gate)
                )
                for j in range(m)
            ]
            non_null_w = [float(1.0 - gm.weights[0]) for gm in gated_gs]
            gate_non_null_mean = float(np.mean(non_null_w))
            gate_weights_history.append([gm.weights.tolist() for gm in gated_gs])
            rho_history.append([float(gm.rho_hat) for gm in gated_gs])

            if max(non_null_w) == 0.0:
                # Exact policy-level ambient fallback
                gp_m0s = [gm.m0_ambient for gm in gated_gs]
                assert all(g is not None for g in gp_m0s)
                x_next, _ = _propose_ambient_step(
                    X_hi, f_hi, G_hi, gp_f, gp_m0s, tr, n_cand, tr_rng, ts_rng  # type: ignore[arg-type]
                )
            else:
                proposal_gate_open = max(non_null_w) > 0.25
                if has_feas or not proposal_gate_open:
                    anchor = _best_anchor_from_highfi(X_hi, f_hi, G_hi)
                else:
                    sob_screen = _sobol_sample(d, n_cand, seed * 1000 + st + 30)
                    hg_sob = l0_g_surr.predict(sob_screen)
                    pf_sob = np.ones(len(sob_screen), dtype=np.float64)
                    viol_sob = np.zeros(len(sob_screen), dtype=np.float64)
                    for j in range(m):
                        mg, _, pfj = gated_gs[j].predict_moments_and_pfeas(
                            sob_screen, Z_test=None, h_test=hg_sob[:, j]
                        )
                        pf_sob *= pfj
                        viol_sob += np.maximum(mg, 0.0)
                    anchor = (
                        sob_screen[int(np.argmax(pf_sob))].copy()
                        if float(np.max(pf_sob)) > 1e-6
                        else sob_screen[int(np.argmin(viol_sob))].copy()
                    )

                ls_ref = (
                    gp_f.lengthscales
                    if has_feas
                    else np.mean([gm.m0_ambient.lengthscales for gm in gated_gs], axis=0)  # type: ignore[union-attr]
                )
                X_cand = _generate_tr_candidates(anchor, tr.length, ls_ref, n_cand, tr_rng)
                hg_cand = l0_g_surr.predict(X_cand)
                f_draw = gp_f.sample_joint(X_cand, ts_rng, n_samples=1)[0]
                G_draws = np.column_stack(
                    [
                        gated_gs[j].sample_bma_joint(
                            X_cand, Z_test=None, h_test=hg_cand[:, j], rng=ts_rng, mix_rng=mix_rng
                        )
                        for j in range(m)
                    ]
                )
                pick = _select_scbo_ts_index(f_draw, G_draws)
                x_next = X_cand[pick : pick + 1].copy()

        # --- ARM 4: HardFilter-L15 (Whole-policy contrast without Stalagmite calibration) ---
        elif arm_name == "HardFilter-L15":
            assert l15_enc is not None
            gp_f = ExactMatern52GP(ard=True, max_iter=65).fit(X_hi, f_hi)
            sob_screen = _sobol_sample(d, n_cand, seed * 1000 + st + 30)
            gl_sob = l15_enc.predict(sob_screen)
            n_cor = min(16, max(1, n_cand // 4))
            top_seeds = sob_screen[np.argsort(np.sum(np.maximum(gl_sob, 0.0), axis=1))[:n_cor]]
            corridor_pts = _propose_l15_corridor_points(l15_enc, top_seeds, n_starts=n_cor, n_steps=30)

            if has_feas:
                anchor = _best_anchor_from_highfi(X_hi, f_hi, G_hi)
            else:
                gl_cor = l15_enc.predict(corridor_pts)
                anchor = corridor_pts[int(np.argmin(np.sum(np.maximum(gl_cor, 0.0), axis=1)))].copy()

            tr_cands = _generate_tr_candidates(anchor, tr.length, gp_f.lengthscales, n_cand - len(corridor_pts), tr_rng)
            X_cand = np.vstack([corridor_pts, tr_cands])
            gl_cand = l15_enc.predict(X_cand)
            ok = np.all(gl_cand <= 0.0, axis=1)
            if np.any(ok):
                ok_idx = np.where(ok)[0]
                f_draw = gp_f.sample_joint(X_cand[ok_idx], ts_rng, n_samples=1)[0]
                pick = int(ok_idx[int(np.argmin(f_draw))])
            else:
                pick = int(np.argmin(np.sum(np.maximum(gl_cand, 0.0), axis=1)))
            x_next = X_cand[pick : pick + 1].copy()

        # --- ARMS 5, 6, 7: L15-Stalactite-SCBO, L15-NoCorridorGrad, MF-Joint-Matched ---
        else:
            assert l15_enc is not None and l15_enc.val_r2 is not None
            use_corridor_grad = arm_name in ("L15-Stalactite-SCBO", "MF-Joint-Matched")
            use_joint_mf_obj = arm_name == "MF-Joint-Matched"

            if use_joint_mf_obj:
                assert l0_f_surr is not None
                hf_low_hi = l0_f_surr.predict(X_hi)[:, 0]
                # Matched ambient high-fi residual UK for objective (NOT trapped in decoy subspace!)
                obj_model: Any = UniversalKrigingGP(ard=True, nonneg_rho=False, max_iter=65).fit(
                    X_hi, f_hi, h_low=hf_low_hi
                )
            else:
                obj_model = ExactMatern52GP(ard=True, max_iter=65).fit(X_hi, f_hi)

            Z_hi = l15_enc.project(X_hi)
            gl_hi = l15_enc.predict(X_hi)
            gated_gs = [
                LOOGatedConstraintModel(conservative_null_prior=1.5, use_latent_subspace=True).fit(
                    X_hi,
                    G_hi[:, j],
                    Z_hi=Z_hi,
                    h_low_hi=gl_hi[:, j],
                    lowfi_valid=(False if force_null_gate else bool(l15_enc.val_r2[j] >= 0.05)),
                )
                for j in range(m)
            ]
            non_null_w = [float(1.0 - gm.weights[0]) for gm in gated_gs]
            gate_non_null_mean = float(np.mean(non_null_w))
            gate_weights_history.append([gm.weights.tolist() for gm in gated_gs])
            rho_history.append([float(gm.rho_hat) for gm in gated_gs])

            # P3-R1-02 FIX: Exact policy-level fallback to shared `_propose_ambient_step` when all-null!
            if (not use_joint_mf_obj) and max(non_null_w) == 0.0:
                gp_m0s = [gm.m0_ambient for gm in gated_gs]
                assert all(g is not None for g in gp_m0s)
                x_next, _ = _propose_ambient_step(
                    X_hi, f_hi, G_hi, obj_model, gp_m0s, tr, n_cand, tr_rng, ts_rng  # type: ignore[arg-type]
                )
            else:
                proposal_gate_open = max(non_null_w) > 0.25
                any_non_null = max(non_null_w) > 0.0
                corridor_pts = np.empty((0, d), dtype=np.float64)
                sob_screen = _sobol_sample(d, n_cand, seed * 1000 + st + 30)

                if use_corridor_grad and proposal_gate_open:
                    rho_vec = np.array(
                        [
                            gm.m2_cokrig.rho_orig
                            if (gm.m2_cokrig is not None and gm.weights[2] > 0.1)
                            else 0.0
                            for gm in gated_gs
                        ],
                        dtype=np.float64,
                    )
                    bias_vec = np.array(
                        [
                            gm.m2_cokrig.bias_orig
                            if (gm.m2_cokrig is not None and gm.weights[2] > 0.1)
                            else 0.0
                            for gm in gated_gs
                        ],
                        dtype=np.float64,
                    )
                    if float(np.max(rho_vec)) > 0.05:
                        gl_sob = l15_enc.predict(sob_screen)
                        cal_sob = gl_sob * rho_vec[None, :] + bias_vec[None, :]
                        n_cor = min(16, max(1, n_cand // 4))
                        top_seeds = sob_screen[
                            np.argsort(np.sum(np.maximum(cal_sob, 0.0), axis=1))[:n_cor]
                        ]
                        corridor_pts = _propose_l15_corridor_points(
                            l15_enc,
                            top_seeds,
                            n_starts=n_cor,
                            n_steps=30,
                            bias_shift=bias_vec,
                            rho_scale=rho_vec,
                        )

                if has_feas or not proposal_gate_open:
                    anchor = _best_anchor_from_highfi(X_hi, f_hi, G_hi)
                else:
                    eval_ap = np.vstack([corridor_pts, sob_screen]) if len(corridor_pts) > 0 else sob_screen
                    Z_ap = l15_enc.project(eval_ap)
                    gl_ap = l15_enc.predict(eval_ap)
                    pf_ap = np.ones(len(eval_ap), dtype=np.float64)
                    viol_ap = np.zeros(len(eval_ap), dtype=np.float64)
                    for j in range(m):
                        mg, _, pfj = gated_gs[j].predict_moments_and_pfeas(
                            eval_ap, Z_test=Z_ap, h_test=gl_ap[:, j]
                        )
                        pf_ap *= pfj
                        viol_ap += np.maximum(mg, 0.0)
                    anchor = (
                        eval_ap[int(np.argmax(pf_ap))].copy()
                        if float(np.max(pf_ap)) > 1e-6
                        else eval_ap[int(np.argmin(viol_ap))].copy()
                    )

                # Match pre-feasibility anisotropy to ambient constraint lengthscales!
                ls_ref = (
                    obj_model.lengthscales
                    if has_feas
                    else np.mean([gm.m0_ambient.lengthscales for gm in gated_gs], axis=0)  # type: ignore[union-attr]
                )
                n_tr = n_cand - len(corridor_pts)
                tr_cands = _generate_tr_candidates(anchor, tr.length, ls_ref, n_tr, tr_rng)
                X_cand = np.vstack([corridor_pts, tr_cands]) if len(corridor_pts) > 0 else tr_cands
                assert len(X_cand) == n_cand

                Z_cand = l15_enc.project(X_cand) if any_non_null else None
                gl_cand = l15_enc.predict(X_cand) if any_non_null else None

                if use_joint_mf_obj:
                    assert l0_f_surr is not None
                    hf_cand = l0_f_surr.predict(X_cand)[:, 0]
                    f_draw = obj_model.sample_joint(X_cand, h_test=hf_cand, rng=ts_rng, n_samples=1)[0]
                else:
                    f_draw = obj_model.sample_joint(X_cand, ts_rng, n_samples=1)[0]

                G_draws = np.column_stack(
                    [
                        gated_gs[j].sample_bma_joint(
                            X_cand,
                            Z_test=Z_cand,
                            h_test=(gl_cand[:, j] if gl_cand is not None else None),
                            rng=ts_rng,
                            mix_rng=mix_rng,
                        )
                        for j in range(m)
                    ]
                )
                pick = _select_scbo_ts_index(f_draw, G_draws)
                x_next = X_cand[pick : pick + 1].copy()

        nf, nG = meter.eval_highfi(x_next, gate_non_null_mean=gate_non_null_mean)
        X_hi = np.vstack([X_hi, x_next])
        f_hi = np.concatenate([f_hi, nf])
        G_hi = np.vstack([G_hi, nG])
        tr.update(float(nf[0]), nG[0])

    # 4. Explicit endpoint gate refit on ALL final N_hi observations (P3-R1-01 FIX)
    endpoint_gate_weights: Optional[List[List[float]]] = None
    endpoint_gate_non_null_mean: Optional[float] = None
    if arm_name in ("L15-Stalactite-SCBO", "L15-NoCorridorGrad", "MF-Joint-Matched") and l15_enc is not None:
        assert l15_enc.val_r2 is not None
        Z_end = l15_enc.project(X_hi)
        gl_end = l15_enc.predict(X_hi)
        end_gs = [
            LOOGatedConstraintModel(conservative_null_prior=1.5, use_latent_subspace=True).fit(
                X_hi,
                G_hi[:, j],
                Z_hi=Z_end,
                h_low_hi=gl_end[:, j],
                lowfi_valid=(False if force_null_gate else bool(l15_enc.val_r2[j] >= 0.05)),
            )
            for j in range(m)
        ]
        endpoint_gate_weights = [gm.weights.tolist() for gm in end_gs]
        endpoint_gate_non_null_mean = float(np.mean([1.0 - gm.weights[0] for gm in end_gs]))
    elif arm_name == "Layer0-Gated-CK" and l0_g_surr is not None:
        hg_end = l0_g_surr.predict(X_hi)
        end_gs = [
            LOOGatedConstraintModel(conservative_null_prior=1.5, use_latent_subspace=False).fit(
                X_hi, G_hi[:, j], Z_hi=None, h_low_hi=hg_end[:, j], lowfi_valid=(not force_null_gate)
            )
            for j in range(m)
        ]
        endpoint_gate_weights = [gm.weights.tolist() for gm in end_gs]
        endpoint_gate_non_null_mean = float(np.mean([1.0 - gm.weights[0] for gm in end_gs]))

    wall_sec = float(time.perf_counter() - t0)
    wall_sec_total_incl_encoder = wall_sec + amortized_shared_enc_sec

    cost_snapshots: Dict[str, Any] = {}
    for ratio in (500, 100, 50, 30, 15):
        tot_budget = float(n_hi_dual) + float(n_low) / float(ratio)
        cost_snapshots[f"ratio_{ratio}"] = meter.snapshot_at_cost(tot_budget, float(ratio))
    cost_snapshots["equal_nhi_40"] = meter.snapshot_at_cost(float(n_hi_dual), float("inf"))

    # Full-precision (UNROUNDED!) diagnostics & complete raw audit receipt
    gate_at_last_decision = (
        float(np.mean([1.0 - w[0] for w in gate_weights_history[-1]]))
        if gate_weights_history
        else None
    )
    mean_gate_non_null = (
        float(np.mean([np.mean([1.0 - w[0] for w in step_w]) for step_w in gate_weights_history]))
        if gate_weights_history
        else None
    )
    final_rho_mean = float(np.mean(rho_history[-1])) if rho_history else None

    first_feas_step: Optional[int] = None
    for e in meter.trace:
        if e.feasible:
            first_feas_step = int(e.hi_step)
            break

    return {
        "arm": arm_name,
        "domain": benchmark.name,
        "regime": benchmark.regime,
        "seed": int(seed),
        "n_highfi_calls": int(meter.n_highfi_calls),
        "n_lowfi_calls": int(meter.n_lowfi_calls),
        "wall_sec_arm": wall_sec,
        "wall_sec_total_incl_encoder": wall_sec_total_incl_encoder,
        "own_lowfi_fit_sec": own_lowfi_fit_sec,
        "amortized_shared_enc_sec": amortized_shared_enc_sec,
        "lowfi_x_sha256": lowfi_x_sha,
        "lowfi_g_sha256": lowfi_g_sha,
        "l15_subspace_dim": int(l15_enc.subspace_dim) if l15_enc is not None else None,
        "l15_val_r2": [float(v) for v in l15_enc.val_r2]
        if (l15_enc is not None and l15_enc.val_r2 is not None)
        else None,
        "gate_at_last_decision_non_null": gate_at_last_decision,
        "gate_endpoint_refit_non_null": endpoint_gate_non_null_mean,
        "mean_gate_non_null": mean_gate_non_null,
        "endpoint_gate_weights": endpoint_gate_weights,
        "gate_weights_history": gate_weights_history,
        "rho_history": rho_history,
        "final_rho_mean": final_rho_mean,
        "first_feas_step": first_feas_step,
        "cost_snapshots": cost_snapshots,
        # Full-precision raw trajectory & decision receipts for independent rescoring / SAA validation!
        "raw_receipt": {
            "X_hi": X_hi.tolist(),
            "f_hi": f_hi.tolist(),
            "G_hi": G_hi.tolist(),
            "anytime_penalized_best_obj": [float(e.penalized_best_obj) for e in meter.trace],
            "anytime_feasible_utility": [float(e.feasible_utility) for e in meter.trace],
            "anytime_feasible_flags": [1 if e.feasible else 0 for e in meter.trace],
        },
    }
