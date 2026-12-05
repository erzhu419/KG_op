"""Phase 0v2 Stage D (v2) — Calibrated Null Family & Evaluation Identification Runner (Option B(i)).

Runs strictly on discovery seeds (0, 1, 2) across 4 R1 + 2 R3 cells (18 independent shards)
on `node001-node006` via `scheduleurm` (`vram=0`, single-threaded).

Upgrades Stage D v1 after discovering that unregularized 50-60D ARD E0 allowed E3_L15_HybridRes
to win R3 via kernel-calibration asymmetry and small-t MLE noise_var -> 1e-5 collapses:
  - Calibrated Null Family M_0 (prior mass 0.80):
      * E0_IsoAmbient (0.40): MAP-regularized Isotropic Matern-5/2 GP (`CalibratedIsoUKGP`, h_low=None)
      * E0_RegAmbientSAAS (0.40): 4-grid MAP SAAS GP (`SAASMatern52GP`)
  - Matched Source Transfer Family M_S (prior mass 0.20 -> 0.20/3 each):
      * E1_Ridge_IsoRes: `CalibratedIsoUKGP(h_low=h_ridge)` — EXACTLY nests E0_IsoAmbient at rho=0
      * E2_KRR_IsoRes: `CalibratedIsoUKGP(h_low=h_krr)` — EXACTLY nests E0_IsoAmbient at rho=0
      * E3_L15_HybridRes: `HybridUniversalKrigingGP` with matched weakly-informative MAP prior
  - Also evaluates diagnostic references (`E0_AmbientGP` unreg ARD, `E3_L15_PureLatent`) and the
    matched 4-expert `AmbientOnly` bank (`E0_Iso + E0_SAAS + E1_Ridge + E2_KRR`, prior 0.4/0.4/0.1/0.1).
  - Explicitly excludes deterministic StochNet working capital `c3` from `expensive_con_indices` (`[0,1,2]`).
"""

from __future__ import annotations

import os

for _ek in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_ek] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import uuid

import numpy as np
from scipy.stats.qmc import Sobol
import torch

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from src.benchmarks import build_benchmark, make_rng
from src.models.gp_core import ExactMatern52GP, SAASMatern52GP, UniversalKrigingGP
from src.models.l15_stalactite import L15ManifoldEncoder
from src.models.prequential_bank import (
    CalibratedIsoUKGP,
    HybridUniversalKrigingGP,
    KRRLowFiSurrogate,
    PrequentialExpertWeights,
    RidgeLowFiSurrogate,
    TraceBalancedL15Encoder,
    log_predictive_density,
    predict_obs_moments,
    predictive_diagnostics,
    student_t_log_predictive_density,
)
from src.optimizers.arms import _best_anchor_from_highfi, _generate_tr_candidates

STAGE_D_MATRIX: List[Tuple[str, str]] = [
    ("CoupledTrig50D", "R1_Aligned"),
    ("RotatedRing50D", "R1_Aligned"),
    ("RotatedRing50D", "R3_Garbage"),
    ("Rover56D_MF", "R1_CoarsePhysics"),
    ("StochNet60D_MF", "R1_LowRep4"),
    ("StochNet60D_MF", "R3_MismatchedDist"),
]

STAGE_D_SEEDS: Tuple[int, ...] = (0, 1, 2)

SOURCE_FREE_EXPERTS: Tuple[str, ...] = (
    "E0_IsoAmbient",
    "E0_RegAmbientSAAS",
    "E0_AmbientGP",
)

SOURCE_DEP_EXPERTS: Tuple[str, ...] = (
    "E1_Ridge_IsoRes",
    "E2_KRR_IsoRes",
    "E3_L15_HybridRes",
    "E3_L15_PureLatent",
)

EXPERT_NAMES: Tuple[str, ...] = SOURCE_FREE_EXPERTS + SOURCE_DEP_EXPERTS

# Pre-declared Calibrated 5-Expert Bank: 0.40 Iso + 0.40 SAAS = 0.80 Null Family vs 0.20/3 each Source
BANK_EXPERTS: Tuple[str, ...] = (
    "E0_IsoAmbient",
    "E0_RegAmbientSAAS",
    "E1_Ridge_IsoRes",
    "E2_KRR_IsoRes",
    "E3_L15_HybridRes",
)
BANK_NULL_INDICES: Tuple[int, ...] = (0, 1)

# Matched Ambient-Only Bank (drops ONLY E3_L15_HybridRes -> 0.40 Iso, 0.40 SAAS, 0.10 Ridge, 0.10 KRR)
AMBIENT_BANK_EXPERTS: Tuple[str, ...] = (
    "E0_IsoAmbient",
    "E0_RegAmbientSAAS",
    "E1_Ridge_IsoRes",
    "E2_KRR_IsoRes",
)
AMBIENT_BANK_NULL_INDICES: Tuple[int, ...] = (0, 1)


def expensive_con_indices(domain: str, n_con: int) -> List[int]:
    """Return expensive constraint indices (excludes deterministic working-capital c3 on StochNet)."""
    if domain == "StochNet60D_MF":
        return [0, 1, 2]
    return list(range(int(n_con)))


def _sobol_pts(dim: int, n: int, seed: int) -> np.ndarray:
    m = max(1, int(math.ceil(math.log2(max(n, 2)))))
    return Sobol(d=dim, scramble=True, seed=int(seed)).random_base2(m)[:n].copy()


def _fit_lowfi_bundle(X_low: np.ndarray, G_low: np.ndarray, seed: int) -> Dict[str, Any]:
    """Fit Ridge, KRR, TraceBalancedL15, and v1 L15 encoders strictly on `(X_low, G_low)`."""
    t0 = time.perf_counter()
    ridge = RidgeLowFiSurrogate(seed=seed).fit(X_low, G_low)
    t1 = time.perf_counter()
    krr = KRRLowFiSurrogate(seed=seed).fit(X_low, G_low)
    t2 = time.perf_counter()
    l15_tb = TraceBalancedL15Encoder(seed=seed + 7).fit(X_low, G_low)
    t3 = time.perf_counter()
    l15_v1 = L15ManifoldEncoder(seed=seed + 7).fit(X_low, G_low)
    t4 = time.perf_counter()
    return {
        "ridge": ridge,
        "krr": krr,
        "l15_tb": l15_tb,
        "l15_v1": l15_v1,
        "meta": {
            "n_low": int(len(X_low)),
            "ridge_val_r2": [float(v) for v in ridge.val_r2] if ridge.val_r2 is not None else [],
            "krr_val_r2": [float(v) for v in krr.val_r2] if krr.val_r2 is not None else [],
            "l15_tb_val_r2": [float(v) for v in l15_tb.val_r2] if l15_tb.val_r2 is not None else [],
            "l15_tb_lambda": float(l15_tb.selected_lambda),
            "l15_tb_subspace_dim": int(l15_tb.subspace_dim),
            "l15_v1_val_r2": [float(v) for v in l15_v1.val_r2] if l15_v1.val_r2 is not None else [],
            "l15_v1_subspace_dim": int(l15_v1.subspace_dim),
            "fit_sec": {
                "ridge": float(t1 - t0),
                "krr": float(t2 - t1),
                "l15_tb": float(t3 - t2),
                "l15_v1": float(t4 - t3),
            },
        },
    }


def _fit_one_expert(
    name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    Z_tr: Optional[np.ndarray],
    h_ridge_tr: Optional[np.ndarray],
    h_krr_tr: Optional[np.ndarray],
    h_l15_tr: Optional[np.ndarray],
    max_iter: int = 50,
) -> Any:
    if name == "E0_IsoAmbient":
        return CalibratedIsoUKGP(nonneg_rho=True, max_iter=max_iter, map_prior=True).fit(X_tr, y_tr, h_low=None)
    if name == "E0_RegAmbientSAAS":
        return SAASMatern52GP(max_iter=max_iter).fit(X_tr, y_tr)
    if name == "E0_AmbientGP":
        return ExactMatern52GP(ard=True, max_iter=max_iter).fit(X_tr, y_tr)
    if name == "E1_Ridge_IsoRes":
        return CalibratedIsoUKGP(nonneg_rho=True, max_iter=max_iter, map_prior=True).fit(X_tr, y_tr, h_low=h_ridge_tr)
    if name == "E2_KRR_IsoRes":
        return CalibratedIsoUKGP(nonneg_rho=True, max_iter=max_iter, map_prior=True).fit(X_tr, y_tr, h_low=h_krr_tr)
    if name == "E3_L15_HybridRes":
        assert Z_tr is not None
        return HybridUniversalKrigingGP(nonneg_rho=True, max_iter=max_iter, map_prior=True).fit(
            Z_tr, X_tr, y_tr, h_low=h_l15_tr
        )
    if name == "E3_L15_PureLatent":
        assert Z_tr is not None
        return UniversalKrigingGP(ard=True, nonneg_rho=True, max_iter=max_iter).fit(Z_tr, y_tr, h_low=h_l15_tr)
    raise ValueError(f"Unknown expert {name!r}")


def _predict_one_expert_obs(
    name: str,
    model: Any,
    X_te: np.ndarray,
    Z_te: Optional[np.ndarray],
    h_ridge_te: Optional[np.ndarray],
    h_krr_te: Optional[np.ndarray],
    h_l15_te: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    if name in ("E0_IsoAmbient", "E0_RegAmbientSAAS", "E0_AmbientGP"):
        return predict_obs_moments(model, X_te)
    if name == "E1_Ridge_IsoRes":
        return predict_obs_moments(model, X_te, h_test=h_ridge_te)
    if name == "E2_KRR_IsoRes":
        return predict_obs_moments(model, X_te, h_test=h_krr_te)
    if name == "E3_L15_HybridRes":
        return predict_obs_moments(model, X_te, Z_test=Z_te, h_test=h_l15_te)
    if name == "E3_L15_PureLatent":
        return predict_obs_moments(model, X_te, Z_test=Z_te, h_test=h_l15_te)
    raise ValueError(f"Unknown expert {name!r}")


def _run_full_refit_cv(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    Z: Optional[np.ndarray],
    h_ridge: Optional[np.ndarray],
    h_krr: Optional[np.ndarray],
    h_l15: Optional[np.ndarray],
    n_folds: int,
    max_iter: int = 40,
) -> Dict[str, float]:
    """True fold-refitted CV (refits normalization + hyperparameters strictly inside each training fold)."""
    n = len(y)
    folds = np.array_split(np.arange(n), min(n_folds, n))
    oof_mu = np.zeros(n, dtype=np.float64)
    oof_var = np.zeros(n, dtype=np.float64)
    for fidx in folds:
        tr = np.ones(n, dtype=bool)
        tr[fidx] = False
        m = _fit_one_expert(
            name,
            X[tr],
            y[tr],
            (Z[tr] if Z is not None else None),
            (h_ridge[tr] if h_ridge is not None else None),
            (h_krr[tr] if h_krr is not None else None),
            (h_l15[tr] if h_l15 is not None else None),
            max_iter=max_iter,
        )
        mu, var = _predict_one_expert_obs(
            name,
            m,
            X[fidx],
            (Z[fidx] if Z is not None else None),
            (h_ridge[fidx] if h_ridge is not None else None),
            (h_krr[fidx] if h_krr is not None else None),
            (h_l15[fidx] if h_l15 is not None else None),
        )
        oof_mu[fidx] = mu
        oof_var[fidx] = var
    return predictive_diagnostics(y, oof_mu, oof_var)


def _compute_preq_trace_single(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    Z: Optional[np.ndarray],
    h_ridge: Optional[np.ndarray],
    h_krr: Optional[np.ndarray],
    h_l15: Optional[np.ndarray],
    burn_in: int = 8,
    max_iter: int = 40,
    preq_df: float = 5.0,
) -> Dict[str, np.ndarray]:
    """Chronological one-step-ahead Student-t(df) trace for a single expert over t = burn_in..len(y)-1."""
    n = len(y)
    lps: List[float] = []
    mus: List[float] = []
    vars_: List[float] = []
    rhos: List[float] = []
    for t in range(burn_in, n):
        m = _fit_one_expert(
            name,
            X[:t],
            y[:t],
            (Z[:t] if Z is not None else None),
            (h_ridge[:t] if h_ridge is not None else None),
            (h_krr[:t] if h_krr is not None else None),
            (h_l15[:t] if h_l15 is not None else None),
            max_iter=max_iter,
        )
        mu_t, var_t = _predict_one_expert_obs(
            name,
            m,
            X[t : t + 1],
            (Z[t : t + 1] if Z is not None else None),
            (h_ridge[t : t + 1] if h_ridge is not None else None),
            (h_krr[t : t + 1] if h_krr is not None else None),
            (h_l15[t : t + 1] if h_l15 is not None else None),
        )
        lp = float(student_t_log_predictive_density(y[t : t + 1], mu_t, var_t, df=preq_df)[0])
        lps.append(lp)
        mus.append(float(mu_t[0]))
        vars_.append(float(var_t[0]))
        rhos.append(float(getattr(m, "rho_orig", 0.0)))
    return {
        "lp": np.asarray(lps, dtype=np.float64),
        "mu": np.asarray(mus, dtype=np.float64),
        "var": np.asarray(vars_, dtype=np.float64),
        "rho": np.asarray(rhos, dtype=np.float64),
    }


def _score_bank_from_traces(
    traces: Dict[str, Dict[str, np.ndarray]],
    y: np.ndarray,
    *,
    burn_in: int = 8,
    checkpoints: Sequence[int] = (10, 15, 40),
    null_prior: float = 0.80,
) -> Dict[str, Any]:
    """Assemble exact Theorem B bank weights & diagnostics at checkpoints from cached expert traces."""
    n = len(y)
    tracker_full = PrequentialExpertWeights(BANK_EXPERTS, null_prior=null_prior, null_indices=BANK_NULL_INDICES)
    tracker_amb = PrequentialExpertWeights(
        AMBIENT_BANK_EXPERTS, null_prior=null_prior, null_indices=AMBIENT_BANK_NULL_INDICES
    )
    all_names = [nm for nm in EXPERT_NAMES if nm in traces]
    ckpt_records: Dict[str, Any] = {}

    for step_idx, t in enumerate(range(burn_in, n)):
        lp_full = np.array([traces[nm]["lp"][step_idx] for nm in BANK_EXPERTS], dtype=np.float64)
        lp_amb = np.array([traces[nm]["lp"][step_idx] for nm in AMBIENT_BANK_EXPERTS], dtype=np.float64)
        w_full, _ = tracker_full.update(lp_full)
        w_amb, _ = tracker_amb.update(lp_amb)

        step_n = t + 1
        if step_n in checkpoints:
            y_slice = y[burn_in:step_n]
            per_exp = {}
            for nm in all_names:
                diag = predictive_diagnostics(
                    y_slice,
                    traces[nm]["mu"][: step_idx + 1],
                    traces[nm]["var"][: step_idx + 1],
                )
                diag["mean_lpd_student_t"] = float(np.mean(traces[nm]["lp"][: step_idx + 1]))
                per_exp[nm] = diag
            # Theorem B exact checks against BOTH individual nulls AND the Null Family mixture M_0
            mix_cum = float(tracker_full.cum_mixture_loglik)
            null_mix_cum = float(tracker_full.cum_null_mixture_loglik)
            regret_vs_null_mix = (-mix_cum) - (-null_mix_cum)
            bound_null_mix = math.log(1.0 / tracker_full.null_prior_mass)
            indiv_ok = all(
                ((-mix_cum) - (-float(tracker_full.cum_expert_loglik[ni])))
                <= math.log(1.0 / float(tracker_full.priors[ni])) + 1e-9
                for ni in BANK_NULL_INDICES
            )
            amb_regret = (-float(tracker_amb.cum_mixture_loglik)) - (-float(tracker_amb.cum_null_mixture_loglik))
            amb_bound = math.log(1.0 / tracker_amb.null_prior_mass)
            thm_ok = bool(
                regret_vs_null_mix <= bound_null_mix + 1e-9
                and indiv_ok
                and amb_regret <= amb_bound + 1e-9
            )

            # Source vs Null cumulative log-likelihood deltas (key HF15 probe signals!)
            null_cums = [float(tracker_full.cum_expert_loglik[i]) for i in BANK_NULL_INDICES]
            src_cums = [float(tracker_full.cum_expert_loglik[i]) for i in range(len(BANK_EXPERTS)) if i not in BANK_NULL_INDICES]
            amb_src_cums = [float(tracker_amb.cum_expert_loglik[i]) for i in range(len(AMBIENT_BANK_EXPERTS)) if i not in AMBIENT_BANK_NULL_INDICES]

            ckpt_records[f"n_{step_n}"] = {
                "n_scored": int(len(y_slice)),
                "experts": per_exp,
                "bank_weights": {bn: float(w_full[i]) for i, bn in enumerate(BANK_EXPERTS)},
                "bank_non_null_mass": float(tracker_full.non_null_mass),
                "ambient_bank_weights": {bn: float(w_amb[i]) for i, bn in enumerate(AMBIENT_BANK_EXPERTS)},
                "ambient_bank_non_null_mass": float(tracker_amb.non_null_mass),
                "cum_loglik_null_mix": null_mix_cum,
                "cum_loglik_mix": mix_cum,
                "cum_loglik_best_null": float(max(null_cums)),
                "cum_loglik_best_src": float(max(src_cums)),
                "cum_loglik_best_amb_src": float(max(amb_src_cums)),
                "dll_src_vs_null_mix": float(max(src_cums) - null_mix_cum),
                "dll_src_vs_best_null": float(max(src_cums) - max(null_cums)),
                "dll_amb_src_vs_null_mix": float(max(amb_src_cums) - float(tracker_amb.cum_null_mixture_loglik)),
                "dll_amb_src_vs_best_null": float(max(amb_src_cums) - max(null_cums)),
                "max_rho_step": float(
                    max(
                        traces["E1_Ridge_IsoRes"]["rho"][step_idx],
                        traces["E2_KRR_IsoRes"]["rho"][step_idx],
                        traces["E3_L15_HybridRes"]["rho"][step_idx],
                    )
                ),
                "theorem_b_regret_vs_null_mix": float(regret_vs_null_mix),
                "theorem_b_upper_bound": float(bound_null_mix),
                "theorem_b_holds": thm_ok,
            }

    return ckpt_records


def run_stage_d_shard(
    domain: str,
    regime: str,
    seed: int,
    *,
    v1_shards_dir: Optional[Path] = None,
    n_test: int = 200,
    max_iter: int = 45,
    burn_in: int = 8,
    preq_df: float = 5.0,
    n_hi_checkpoints: Tuple[int, ...] = (10, 15, 40),
    n_low_sizes: Tuple[int, ...] = (100, 600),
) -> Dict[str, Any]:
    """Execute complete Stage D v2 discovery diagnostics for one `(domain, regime, seed)`."""
    t0 = time.perf_counter()
    bench = build_benchmark(domain, regime, seed)
    d = bench.dim
    m = bench.n_con
    exp_cons = expensive_con_indices(domain, m)
    max_n_hi = max(n_hi_checkpoints)
    max_n_low = max(n_low_sizes)

    # Nested Sobol low-fi prefix pool (50, 100, 200, 600 share exact prefixes!)
    # STRICT ISOLATION (Codex audit fix): slice G_low to `exp_cons` BEFORE fitting ANY low-fi
    # surrogate or shared L15 encoder so deterministic StochNet c3 NEVER leaks into neural weights
    # or the active-subspace Jacobian Gram matrix!
    X_low_all = _sobol_pts(d, max(600, max_n_low), seed * 101 + 91)
    _, G_low_raw = bench.eval_lowfi_raw(X_low_all, make_rng(seed * 2027 + 17))
    G_low_exp = G_low_raw[:, exp_cons].copy()

    lowfi_bundles: Dict[int, Dict[str, Any]] = {}
    curve_meta: Dict[str, Any] = {}
    for nl in sorted(set((50, 200) + tuple(n_low_sizes))):
        if nl <= len(X_low_all):
            b_nl = _fit_lowfi_bundle(X_low_all[:nl], G_low_exp[:nl], seed=seed)
            curve_meta[f"nlow_{nl}"] = b_nl["meta"]
            if nl in n_low_sizes:
                lowfi_bundles[nl] = b_nl

    # Exogenous common high-fi Sobol design + fresh 200-pt Uniform test set
    X_hi_all = _sobol_pts(d, max_n_hi, seed * 23 + 2)
    f_hi_all, G_hi_raw = bench.eval_highfi_raw(X_hi_all)
    G_hi_all = G_hi_raw[:, exp_cons].copy()
    m_exp = len(exp_cons)

    X_unif = _sobol_pts(d, n_test, seed * 997 + 777)
    _, G_unif_raw = bench.eval_highfi_raw(X_unif)
    G_unif = G_unif_raw[:, exp_cons].copy()

    # Local TR candidate test sets built STRICTLY from training observations at each n in checkpoints
    local_tests: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for n_tr in n_hi_checkpoints:
        anchor = _best_anchor_from_highfi(X_hi_all[:n_tr], f_hi_all[:n_tr], G_hi_raw[:n_tr])
        has_feas = bool(np.any(np.all(G_hi_raw[:n_tr] <= 0.0, axis=1)))
        if has_feas:
            gp_ref = ExactMatern52GP(ard=True, max_iter=max_iter).fit(X_hi_all[:n_tr], f_hi_all[:n_tr])
            ls_ref = gp_ref.lengthscales
        else:
            ls_ref = np.mean(
                [ExactMatern52GP(ard=True, max_iter=max_iter).fit(X_hi_all[:n_tr], G_hi_all[:n_tr, j]).lengthscales for j in range(m_exp)],
                axis=0,
            )
        X_loc = _generate_tr_candidates(anchor, 0.8, ls_ref, n_test, make_rng(seed * 4001 + n_tr * 31))
        _, G_loc_raw = bench.eval_highfi_raw(X_loc)
        local_tests[n_tr] = (X_loc, G_loc_raw[:, exp_cons].copy())

    # Precompute SOURCE-FREE experts ONCE per expensive constraint
    sf_preq_traces: Dict[int, Dict[str, Dict[str, np.ndarray]]] = {}
    sf_ckpt_evals: Dict[int, Dict[int, Dict[str, Any]]] = {}
    for j in range(m_exp):
        sf_preq_traces[j] = {
            nm: _compute_preq_trace_single(
                nm, X_hi_all, G_hi_all[:, j], None, None, None, None, burn_in=burn_in, max_iter=max_iter, preq_df=preq_df
            )
            for nm in SOURCE_FREE_EXPERTS
        }
        sf_ckpt_evals[j] = {}
        for n_tr in n_hi_checkpoints:
            X_loc, G_loc = local_tests[n_tr]
            n_folds = n_tr if n_tr <= 10 else (5 if n_tr <= 15 else 8)
            sf_ckpt_evals[j][n_tr] = {}
            for nm in SOURCE_FREE_EXPERTS:
                mdl = _fit_one_expert(nm, X_hi_all[:n_tr], G_hi_all[:n_tr, j], None, None, None, None, max_iter=max_iter)
                fixed_loo = predictive_diagnostics(G_hi_all[:n_tr, j], mdl.loo_mean_orig, mdl.loo_var_orig)
                full_cv = _run_full_refit_cv(
                    nm, X_hi_all[:n_tr], G_hi_all[:n_tr, j], None, None, None, None, n_folds=n_folds, max_iter=max(25, max_iter - 10)
                )
                mu_u, var_u = _predict_one_expert_obs(nm, mdl, X_unif, None, None, None, None)
                mu_l, var_l = _predict_one_expert_obs(nm, mdl, X_loc, None, None, None, None)
                sf_ckpt_evals[j][n_tr][nm] = {
                    "fixed_loo": fixed_loo,
                    "full_refit_cv": full_cv,
                    "test_uniform": predictive_diagnostics(G_unif[:, j], mu_u, var_u),
                    "test_local_tr": predictive_diagnostics(G_loc[:, j], mu_l, var_l),
                    "noise_var": float(getattr(mdl, "noise_var", 0.0)),
                    "rho_orig": 0.0,
                }

    # Evaluate source-dependent experts across N_low in {100, 600}
    exogenous_results: Dict[str, Any] = {}
    for nl in n_low_sizes:
        bun = lowfi_bundles[nl]
        ridge_m = bun["ridge"]
        krr_m = bun["krr"]
        l15_m = bun["l15_tb"]

        h_r_hi = ridge_m.predict(X_hi_all)
        h_k_hi = krr_m.predict(X_hi_all)
        h_l_hi = l15_m.predict(X_hi_all)
        Z_hi = l15_m.project(X_hi_all)

        h_r_unif = ridge_m.predict(X_unif)
        h_k_unif = krr_m.predict(X_unif)
        h_l_unif = l15_m.predict(X_unif)
        Z_unif = l15_m.project(X_unif)

        nl_out: Dict[str, Any] = {"by_constraint": {}}
        for j in range(m_exp):
            orig_idx = exp_cons[j]
            c_out: Dict[str, Any] = {
                "orig_con_index": int(orig_idx),
                "corr_unif_ridge": float(np.corrcoef(h_r_unif[:, j], G_unif[:, j])[0, 1]) if np.std(h_r_unif[:, j]) > 1e-12 else 0.0,
                "corr_unif_krr": float(np.corrcoef(h_k_unif[:, j], G_unif[:, j])[0, 1]) if np.std(h_k_unif[:, j]) > 1e-12 else 0.0,
                "corr_unif_l15_tb": float(np.corrcoef(h_l_unif[:, j], G_unif[:, j])[0, 1]) if np.std(h_l_unif[:, j]) > 1e-12 else 0.0,
                "by_n_hi": {},
            }

            traces_j: Dict[str, Dict[str, np.ndarray]] = dict(sf_preq_traces[j])
            for nm in SOURCE_DEP_EXPERTS:
                traces_j[nm] = _compute_preq_trace_single(
                    nm,
                    X_hi_all,
                    G_hi_all[:, j],
                    Z_hi,
                    h_r_hi[:, j],
                    h_k_hi[:, j],
                    h_l_hi[:, j],
                    burn_in=burn_in,
                    max_iter=max_iter,
                    preq_df=preq_df,
                )

            preq_ckpts = _score_bank_from_traces(
                traces_j,
                G_hi_all[:, j],
                burn_in=burn_in,
                checkpoints=n_hi_checkpoints,
                null_prior=0.80,
            )

            for n_tr in n_hi_checkpoints:
                X_loc, G_loc = local_tests[n_tr]
                h_r_loc = ridge_m.predict(X_loc)[:, j]
                h_k_loc = krr_m.predict(X_loc)[:, j]
                h_l_loc = l15_m.predict(X_loc)[:, j]
                Z_loc = l15_m.project(X_loc)

                n_folds = n_tr if n_tr <= 10 else (5 if n_tr <= 15 else 8)
                exp_map: Dict[str, Any] = dict(sf_ckpt_evals[j][n_tr])
                for nm in SOURCE_DEP_EXPERTS:
                    mdl = _fit_one_expert(
                        nm,
                        X_hi_all[:n_tr],
                        G_hi_all[:n_tr, j],
                        Z_hi[:n_tr],
                        h_r_hi[:n_tr, j],
                        h_k_hi[:n_tr, j],
                        h_l_hi[:n_tr, j],
                        max_iter=max_iter,
                    )
                    fixed_loo = predictive_diagnostics(G_hi_all[:n_tr, j], mdl.loo_mean_orig, mdl.loo_var_orig)
                    full_cv = _run_full_refit_cv(
                        nm,
                        X_hi_all[:n_tr],
                        G_hi_all[:n_tr, j],
                        Z_hi[:n_tr],
                        h_r_hi[:n_tr, j],
                        h_k_hi[:n_tr, j],
                        h_l_hi[:n_tr, j],
                        n_folds=n_folds,
                        max_iter=max(25, max_iter - 10),
                    )
                    mu_u, var_u = _predict_one_expert_obs(
                        nm, mdl, X_unif, Z_unif, h_r_unif[:, j], h_k_unif[:, j], h_l_unif[:, j]
                    )
                    mu_l, var_l = _predict_one_expert_obs(
                        nm, mdl, X_loc, Z_loc, h_r_loc, h_k_loc, h_l_loc
                    )
                    exp_map[nm] = {
                        "fixed_loo": fixed_loo,
                        "full_refit_cv": full_cv,
                        "test_uniform": predictive_diagnostics(G_unif[:, j], mu_u, var_u),
                        "test_local_tr": predictive_diagnostics(G_loc[:, j], mu_l, var_l),
                        "noise_var": float(getattr(mdl, "noise_var", 0.0)),
                        "rho_orig": float(getattr(mdl, "rho_orig", 0.0)),
                    }

                c_out["by_n_hi"][f"n_{n_tr}"] = {
                    "cv_folds": int(n_folds),
                    "experts": exp_map,
                    "prequential": preq_ckpts.get(f"n_{n_tr}", {}),
                }
            nl_out["by_constraint"][f"c{orig_idx}"] = c_out
        exogenous_results[f"nlow_{nl}"] = nl_out

    # Adaptive BO History Replay from archived Phase 0 v1 SCBO-q1 trajectory (when available)
    adaptive_replay: Dict[str, Any] = {"available": False}
    if v1_shards_dir is not None:
        v1_fp = Path(v1_shards_dir) / f"shard__{domain}__{regime}__s{seed:02d}.json"
        if v1_fp.exists():
            v1_obj = json.loads(v1_fp.read_text(encoding="utf-8"))
            scbo_rec = v1_obj["arms"]["SCBO-q1"]["raw_receipt"]
            X_adap = np.asarray(scbo_rec["X_hi"][:max_n_hi], dtype=np.float64)
            G_adap_raw = np.asarray(scbo_rec["G_hi"][:max_n_hi], dtype=np.float64)
            G_adap = G_adap_raw[:, exp_cons].copy()
            adaptive_replay = {"available": True, "source_shard": v1_fp.name, "by_nlow": {}}
            # Precompute source-free adaptive replay traces ONCE per expensive constraint
            adap_sf_traces: Dict[int, Dict[str, Dict[str, np.ndarray]]] = {
                j: {
                    nm: _compute_preq_trace_single(
                        nm, X_adap, G_adap[:, j], None, None, None, None, burn_in=burn_in, max_iter=max_iter, preq_df=preq_df
                    )
                    for nm in ("E0_IsoAmbient", "E0_RegAmbientSAAS")
                }
                for j in range(m_exp)
            }
            for nl in n_low_sizes:
                bun = lowfi_bundles[nl]
                h_r_a = bun["ridge"].predict(X_adap)
                h_k_a = bun["krr"].predict(X_adap)
                h_l_a = bun["l15_tb"].predict(X_adap)
                Z_a = bun["l15_tb"].project(X_adap)
                by_c = {}
                for j in range(m_exp):
                    orig_idx = exp_cons[j]
                    tr_a = dict(adap_sf_traces[j])
                    for nm in ("E1_Ridge_IsoRes", "E2_KRR_IsoRes", "E3_L15_HybridRes"):
                        tr_a[nm] = _compute_preq_trace_single(
                            nm, X_adap, G_adap[:, j], Z_a, h_r_a[:, j], h_k_a[:, j], h_l_a[:, j], burn_in=burn_in, max_iter=max_iter, preq_df=preq_df
                        )
                    by_c[f"c{orig_idx}"] = _score_bank_from_traces(
                        tr_a, G_adap[:, j], burn_in=burn_in, checkpoints=n_hi_checkpoints, null_prior=0.80
                    )
                adaptive_replay["by_nlow"][f"nlow_{nl}"] = by_c

    return {
        "schema_version": 4,
        "domain": domain,
        "regime": regime,
        "seed": int(seed),
        "dim": int(d),
        "n_con": int(m),
        "n_con_expensive": int(m_exp),
        "expensive_con_indices": exp_cons,
        "lowfi_sliced_to_expensive_only": True,
        "burn_in": int(burn_in),
        "preq_df": float(preq_df),
        "wall_sec": float(time.perf_counter() - t0),
        "lowfi_learning_curve": curve_meta,
        "exogenous": exogenous_results,
        "adaptive_replay": adaptive_replay,
    }


def aggregate_stage_d(shards_dir: Path) -> Dict[str, Any]:
    """Aggregate Stage D v4 shards across discovery seeds (0, 1, 2) with strict shard metadata validation."""
    files = sorted(shards_dir.glob("stage_d__*.json"))
    if not files:
        raise ValueError(f"No stage_d__*.json files found in {shards_dir}")
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    schemas, burn_ins, preq_dfs, sliced_flags = set(), set(), set(), set()
    for fp in files:
        obj = json.loads(fp.read_text(encoding="utf-8"))
        schemas.add(int(obj["schema_version"]))
        burn_ins.add(int(obj["burn_in"]))
        preq_dfs.add(float(obj["preq_df"]))
        sliced_flags.add(bool(obj.get("lowfi_sliced_to_expensive_only", False)))
        grouped.setdefault((obj["domain"], obj["regime"]), []).append(obj)
    if len(schemas) != 1 or len(burn_ins) != 1 or len(preq_dfs) != 1 or len(sliced_flags) != 1:
        raise ValueError(
            f"Inconsistent shard metadata: schemas={schemas}, burn_ins={burn_ins}, preq_dfs={preq_dfs}, sliced={sliced_flags}"
        )
    schema_v = next(iter(schemas))
    burn_in_v = next(iter(burn_ins))
    preq_df_v = next(iter(preq_dfs))
    sliced_v = next(iter(sliced_flags))

    summary_cells: Dict[str, Any] = {}
    all_theorem_b_ok = True

    for (dom, reg), items in sorted(grouped.items()):
        items.sort(key=lambda x: int(x["seed"]))
        m = int(items[0]["n_con"])
        exp_cons = list(items[0].get("expensive_con_indices", expensive_con_indices(dom, m)))
        m_exp = len(exp_cons)
        cell_out: Dict[str, Any] = {
            "n_seeds": len(items),
            "seeds": [int(x["seed"]) for x in items],
            "expensive_con_indices": exp_cons,
            "wall_sec_mean": float(np.mean([x["wall_sec"] for x in items])),
            "lowfi_curve_val_r2_mean": {},
            "exogenous_n15": {},
            "exogenous_n40": {},
            "hf15_probe_per_seed_expensive": {},
            "adaptive_replay_preq": {},
            "adaptive_hf15_probe_per_seed_expensive": {},
        }

        for nl_key in ("nlow_50", "nlow_100", "nlow_200", "nlow_600"):
            if all(nl_key in x["lowfi_learning_curve"] for x in items):
                cell_out["lowfi_curve_val_r2_mean"][nl_key] = {
                    "ridge": [float(np.mean([x["lowfi_learning_curve"][nl_key]["ridge_val_r2"][j] for x in items])) for j in range(m_exp)],
                    "krr": [float(np.mean([x["lowfi_learning_curve"][nl_key]["krr_val_r2"][j] for x in items])) for j in range(m_exp)],
                    "l15_tb": [float(np.mean([x["lowfi_learning_curve"][nl_key]["l15_tb_val_r2"][j] for x in items])) for j in range(m_exp)],
                    "l15_v1": [float(np.mean([x["lowfi_learning_curve"][nl_key]["l15_v1_val_r2"][j] for x in items])) for j in range(m_exp)],
                    "l15_tb_subspace_dim": float(np.mean([x["lowfi_learning_curve"][nl_key]["l15_tb_subspace_dim"] for x in items])),
                    "l15_tb_lambdas": [x["lowfi_learning_curve"][nl_key]["l15_tb_lambda"] for x in items],
                }

        for n_key, target_dict in (("n_15", cell_out["exogenous_n15"]), ("n_40", cell_out["exogenous_n40"])):
            for nl_key in ("nlow_100", "nlow_600"):
                target_dict[nl_key] = {}
                for orig_idx in exp_cons:
                    ck = f"c{orig_idx}"
                    c_summary: Dict[str, Any] = {"experts": {}}
                    for nm in EXPERT_NAMES:
                        e_rows = [x["exogenous"][nl_key]["by_constraint"][ck]["by_n_hi"][n_key]["experts"][nm] for x in items]
                        preq_rows = [
                            x["exogenous"][nl_key]["by_constraint"][ck]["by_n_hi"][n_key]["prequential"]["experts"][nm]
                            for x in items
                        ]
                        c_summary["experts"][nm] = {
                            "fixed_loo_lpd": float(np.mean([r["fixed_loo"]["mean_lpd"] for r in e_rows])),
                            "full_cv_lpd": float(np.mean([r["full_refit_cv"]["mean_lpd"] for r in e_rows])),
                            "preq_lpd_student_t": float(np.mean([r["mean_lpd_student_t"] for r in preq_rows])),
                            "preq_lpd_gauss": float(np.mean([r["mean_lpd"] for r in preq_rows])),
                            "unif_lpd": float(np.mean([r["test_uniform"]["mean_lpd"] for r in e_rows])),
                            "unif_r2": float(np.mean([r["test_uniform"]["r2"] for r in e_rows])),
                            "unif_cov95": float(np.mean([r["test_uniform"]["cov95"] for r in e_rows])),
                            "local_lpd": float(np.mean([r["test_local_tr"]["mean_lpd"] for r in e_rows])),
                            "local_mse": float(np.mean([r["test_local_tr"]["mse"] for r in e_rows])),
                            "local_r2": float(np.mean([r["test_local_tr"]["r2"] for r in e_rows])),
                            "local_cov95": float(np.mean([r["test_local_tr"]["cov95"] for r in e_rows])),
                            "local_brier": float(np.mean([r["test_local_tr"]["pfeas_brier"] for r in e_rows])),
                            "local_z2": float(np.mean([r["test_local_tr"]["mean_z2"] for r in e_rows])),
                        }
                    preq_meta = [x["exogenous"][nl_key]["by_constraint"][ck]["by_n_hi"][n_key]["prequential"] for x in items]
                    if not all(pm.get("theorem_b_holds", False) for pm in preq_meta):
                        all_theorem_b_ok = False
                    c_summary["preq_bank_non_null_mean"] = float(np.mean([pm["bank_non_null_mass"] for pm in preq_meta]))
                    c_summary["preq_ambient_bank_non_null_mean"] = float(np.mean([pm["ambient_bank_non_null_mass"] for pm in preq_meta]))
                    c_summary["preq_dll_src_vs_null_mix_mean"] = float(np.mean([pm["dll_src_vs_null_mix"] for pm in preq_meta]))
                    c_summary["preq_dll_amb_src_vs_null_mix_mean"] = float(np.mean([pm["dll_amb_src_vs_null_mix"] for pm in preq_meta]))
                    c_summary["preq_bank_weights_mean"] = {
                        bn: float(np.mean([pm["bank_weights"][bn] for pm in preq_meta])) for bn in BANK_EXPERTS
                    }
                    target_dict[nl_key][ck] = c_summary

        # Per-seed HF15 probe summary strictly across EXPENSIVE constraints (for Stage P rule freeze!)
        for nl_key in ("nlow_100", "nlow_600"):
            seed_rows = []
            for x in items:
                pms = [x["exogenous"][nl_key]["by_constraint"][f"c{j}"]["by_n_hi"]["n_15"]["prequential"] for j in exp_cons]
                seed_rows.append({
                    "seed": int(x["seed"]),
                    "max_full_non_null": float(max(pm["bank_non_null_mass"] for pm in pms)),
                    "max_amb_non_null": float(max(pm["ambient_bank_non_null_mass"] for pm in pms)),
                    "max_dll_src_vs_null_mix": float(max(pm["dll_src_vs_null_mix"] for pm in pms)),
                    "max_dll_amb_src_vs_null_mix": float(max(pm["dll_amb_src_vs_null_mix"] for pm in pms)),
                    "sum_pos_dll_amb_vs_null_mix": float(sum(max(0.0, pm["dll_amb_src_vs_null_mix"]) for pm in pms)),
                    "max_dll_amb_src_vs_best_null": float(max(pm["dll_amb_src_vs_best_null"] for pm in pms)),
                    "sum_pos_dll_amb_vs_best_null": float(sum(max(0.0, pm["dll_amb_src_vs_best_null"]) for pm in pms)),
                    "max_rho_hf15": float(max(pm["max_rho_step"] for pm in pms)),
                })
            cell_out["hf15_probe_per_seed_expensive"][nl_key] = seed_rows

        # Adaptive BO Replay summary
        if all(x["adaptive_replay"].get("available", False) for x in items):
            for nl_key in ("nlow_100", "nlow_600"):
                cell_out["adaptive_replay_preq"][nl_key] = {}
                for orig_idx in exp_cons:
                    ck = f"c{orig_idx}"
                    cell_out["adaptive_replay_preq"][nl_key][ck] = {}
                    for n_key in ("n_10", "n_15", "n_40"):
                        pms = [x["adaptive_replay"]["by_nlow"][nl_key][ck][n_key] for x in items]
                        if not all(pm.get("theorem_b_holds", False) for pm in pms):
                            all_theorem_b_ok = False
                        cell_out["adaptive_replay_preq"][nl_key][ck][n_key] = {
                            "bank_non_null_mean": float(np.mean([pm["bank_non_null_mass"] for pm in pms])),
                            "ambient_bank_non_null_mean": float(np.mean([pm["ambient_bank_non_null_mass"] for pm in pms])),
                            "dll_src_vs_null_mix_mean": float(np.mean([pm["dll_src_vs_null_mix"] for pm in pms])),
                            "dll_amb_src_vs_null_mix_mean": float(np.mean([pm["dll_amb_src_vs_null_mix"] for pm in pms])),
                            "bank_weights_mean": {
                                bn: float(np.mean([pm["bank_weights"][bn] for pm in pms])) for bn in BANK_EXPERTS
                            },
                            "cum_loglik_null_mix_mean": float(np.mean([pm["cum_loglik_null_mix"] for pm in pms])),
                            "cum_loglik_mix_mean": float(np.mean([pm["cum_loglik_mix"] for pm in pms])),
                            "max_theorem_b_regret": float(max(pm["theorem_b_regret_vs_null_mix"] for pm in pms)),
                            "theorem_b_all_hold": all(pm["theorem_b_holds"] for pm in pms),
                        }
                # Per-seed adaptive HF15 probe summary across expensive constraints
                adap_rows = []
                for x in items:
                    pms = [x["adaptive_replay"]["by_nlow"][nl_key][f"c{j}"]["n_15"] for j in exp_cons]
                    adap_rows.append({
                        "seed": int(x["seed"]),
                        "max_full_non_null": float(max(pm["bank_non_null_mass"] for pm in pms)),
                        "max_amb_non_null": float(max(pm["ambient_bank_non_null_mass"] for pm in pms)),
                        "max_dll_src_vs_null_mix": float(max(pm["dll_src_vs_null_mix"] for pm in pms)),
                        "max_dll_amb_src_vs_null_mix": float(max(pm["dll_amb_src_vs_null_mix"] for pm in pms)),
                        "sum_pos_dll_amb_vs_null_mix": float(sum(max(0.0, pm["dll_amb_src_vs_null_mix"]) for pm in pms)),
                        "max_dll_amb_src_vs_best_null": float(max(pm["dll_amb_src_vs_best_null"] for pm in pms)),
                        "sum_pos_dll_amb_vs_best_null": float(sum(max(0.0, pm["dll_amb_src_vs_best_null"]) for pm in pms)),
                        "max_rho_hf15": float(max(pm["max_rho_step"] for pm in pms)),
                    })
                cell_out["adaptive_hf15_probe_per_seed_expensive"][nl_key] = adap_rows

        summary_cells[f"{dom}/{reg}"] = cell_out

    return {
        "schema_version": schema_v,
        "preq_df": preq_df_v,
        "burn_in": burn_in_v,
        "lowfi_sliced_to_expensive_only": sliced_v,
        "n_shards_loaded": len(files),
        "expected_total_shards": len(STAGE_D_MATRIX) * len(STAGE_D_SEEDS),
        "all_theorem_b_inequalities_hold": all_theorem_b_ok,
        "cells": summary_cells,
    }


def _exec_item(payload: Tuple[str, str, int, str, Optional[str]]) -> str:
    dom, reg, seed, out_dir_s, v1_dir_s = payload
    out_dir = Path(out_dir_s)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"stage_d__{dom}__{reg}__s{seed:02d}.json"
    res = run_stage_d_shard(
        dom,
        reg,
        seed,
        v1_shards_dir=(Path(v1_dir_s) if v1_dir_s else None),
    )
    tmp = out_dir / f".{out_p.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    tmp.write_text(json.dumps(res), encoding="utf-8")
    tmp.replace(out_p)
    return f"[STAGE-D DONE] {dom}/{reg}/s{seed:02d} wall={res['wall_sec']:.1f}s"


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper 3 Phase 0v2 Stage D v2 Discovery Runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rng = sub.add_parser("run-range")
    p_rng.add_argument("--jobs-file", required=True)
    p_rng.add_argument("--start", type=int, required=True)
    p_rng.add_argument("--end", type=int, required=True)
    p_rng.add_argument("--workers", type=int, default=1)
    p_rng.add_argument("--out-dir", required=True)
    p_rng.add_argument("--v1-shards-dir", default=None)

    p_agg = sub.add_parser("aggregate")
    p_agg.add_argument("--shards-dir", required=True)
    p_agg.add_argument("--out-json", required=True)

    args = parser.parse_args()
    if args.cmd == "run-range":
        lines = [ln.strip() for ln in Path(args.jobs_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
        items = [json.loads(ln) for ln in lines[args.start : args.end]]
        payloads = [(it["domain"], it["regime"], int(it["seed"]), args.out_dir, args.v1_shards_dir) for it in items]
        n_w = max(1, min(int(args.workers), len(payloads)))
        done = 0
        if n_w == 1:
            for p in payloads:
                msg = _exec_item(p)
                done += 1
                print(f"SCHEDULEURM_PROGRESS {done}/{len(payloads)} {msg}", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=n_w) as pool:
                for msg in pool.map(_exec_item, payloads):
                    done += 1
                    print(f"SCHEDULEURM_PROGRESS {done}/{len(payloads)} {msg}", flush=True)
    else:
        agg = aggregate_stage_d(Path(args.shards_dir))
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        txt = json.dumps(agg, indent=2)
        out_p.write_text(txt, encoding="utf-8")
        sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16]
        print(
            f"[STAGE-D AGGREGATED] shards={agg['n_shards_loaded']}/{agg['expected_total_shards']} "
            f"theorem_b_ok={agg['all_theorem_b_inequalities_hold']} sha={sha} -> {out_p}",
            flush=True,
        )


if __name__ == "__main__":
    main()
