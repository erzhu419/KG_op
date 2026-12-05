"""Phase 0v2 Stage D — Prediction & Evaluation Identification Discovery Runner (Option B(i)).

Runs strictly on discovery seeds (0, 1, 2) across 4 R1 + 2 R3 cells (18 independent shards)
on `node001-node006` via `scheduleurm` (`vram=0`, single-threaded).

Measures with matched observation-predictive variance v_y(x) = v_f(x) + s_y^2 * (noise_var + 1e-7):
  1. Low-fi learning curve across nested Sobol prefixes N_low in {50, 100, 600}.
  2. Exogenous HF designs n in {10, 15, 40} x N_low in {100, 600}:
       - Fixed-hyperparameter conditional LOO vs Full fold-refitted CV vs Chronological Prequential
       - Held-out 200-pt Uniform AND 200-pt Local TR candidate-distribution test sets (training-info only!)
       - Decomposed metrics: mean_lpd, mean_log_var, mean_z2, cov90, cov95, mse, r2, pfeas_brier
  3. Adaptive BO trajectory replay from archived `phase0_kill_gate_v1` SCBO-q1 shards on the cluster,
     verifying exact Theorem B pathwise log-loss bound and HF10/HF15/HF40 prequential weights on R1 & R3.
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
    HybridUniversalKrigingGP,
    KRRLowFiSurrogate,
    PrequentialExpertWeights,
    RidgeLowFiSurrogate,
    TraceBalancedL15Encoder,
    log_predictive_density,
    predict_obs_moments,
    predictive_diagnostics,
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

EXPERT_NAMES: Tuple[str, ...] = (
    "E0_AmbientGP",
    "E0_RegAmbientSAAS",
    "E1_Ridge_AmbientRes",
    "E2_KRR_AmbientRes",
    "E3_L15_HybridRes",
    "E3_L15_PureLatent",
)

# Pre-declared 4-expert Stage-P bank (excluding E0_SAAS and PureLatent ablation from online mixture)
BANK_EXPERTS: Tuple[str, ...] = (
    "E0_AmbientGP",
    "E1_Ridge_AmbientRes",
    "E2_KRR_AmbientRes",
    "E3_L15_HybridRes",
)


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
    Z_tr: np.ndarray,
    h_ridge_tr: np.ndarray,
    h_krr_tr: np.ndarray,
    h_l15_tr: np.ndarray,
    max_iter: int = 55,
) -> Any:
    if name == "E0_AmbientGP":
        return ExactMatern52GP(ard=True, max_iter=max_iter).fit(X_tr, y_tr)
    if name == "E0_RegAmbientSAAS":
        return SAASMatern52GP(max_iter=max_iter).fit(X_tr, y_tr)
    if name == "E1_Ridge_AmbientRes":
        return UniversalKrigingGP(ard=True, nonneg_rho=True, max_iter=max_iter).fit(X_tr, y_tr, h_low=h_ridge_tr)
    if name == "E2_KRR_AmbientRes":
        return UniversalKrigingGP(ard=True, nonneg_rho=True, max_iter=max_iter).fit(X_tr, y_tr, h_low=h_krr_tr)
    if name == "E3_L15_HybridRes":
        return HybridUniversalKrigingGP(nonneg_rho=True, max_iter=max_iter).fit(Z_tr, X_tr, y_tr, h_low=h_l15_tr)
    if name == "E3_L15_PureLatent":
        return UniversalKrigingGP(ard=True, nonneg_rho=True, max_iter=max_iter).fit(Z_tr, y_tr, h_low=h_l15_tr)
    raise ValueError(f"Unknown expert {name!r}")


def _predict_one_expert_obs(
    name: str,
    model: Any,
    X_te: np.ndarray,
    Z_te: np.ndarray,
    h_ridge_te: np.ndarray,
    h_krr_te: np.ndarray,
    h_l15_te: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    if name in ("E0_AmbientGP", "E0_RegAmbientSAAS"):
        return predict_obs_moments(model, X_te)
    if name == "E1_Ridge_AmbientRes":
        return predict_obs_moments(model, X_te, h_test=h_ridge_te)
    if name == "E2_KRR_AmbientRes":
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
    Z: np.ndarray,
    h_ridge: np.ndarray,
    h_krr: np.ndarray,
    h_l15: np.ndarray,
    n_folds: int,
    max_iter: int = 45,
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
            name, X[tr], y[tr], Z[tr], h_ridge[tr], h_krr[tr], h_l15[tr], max_iter=max_iter
        )
        mu, var = _predict_one_expert_obs(
            name, m, X[fidx], Z[fidx], h_ridge[fidx], h_krr[fidx], h_l15[fidx]
        )
        oof_mu[fidx] = mu
        oof_var[fidx] = var
    return predictive_diagnostics(y, oof_mu, oof_var)


def _run_chronological_prequential(
    experts: Sequence[str],
    X: np.ndarray,
    y: np.ndarray,
    Z: np.ndarray,
    h_ridge: np.ndarray,
    h_krr: np.ndarray,
    h_l15: np.ndarray,
    burn_in: int = 5,
    checkpoints: Sequence[int] = (10, 15, 40),
    null_prior: float = 0.80,
    max_iter: int = 45,
) -> Dict[str, Any]:
    """Strict chronological one-step-ahead prequential scoring (burn_in..len(y)-1).

    At each step t >= burn_in, fits every expert strictly on D_t = [0:t] (past-only normalization),
    scores log p_{k,t}(y_t) BEFORE revealing y_t, and updates exact Theorem B online weights.
    """
    n = len(y)
    k_all = len(experts)
    bank_indices = [experts.index(nm) for nm in BANK_EXPERTS if nm in experts]
    bank_names = [experts[i] for i in bank_indices]
    tracker = PrequentialExpertWeights(bank_names, null_prior=null_prior)

    step_lpd: Dict[str, List[float]] = {nm: [] for nm in experts}
    step_mu: Dict[str, List[float]] = {nm: [] for nm in experts}
    step_var: Dict[str, List[float]] = {nm: [] for nm in experts}
    step_y: List[float] = []
    ckpt_records: Dict[str, Any] = {}

    for t in range(burn_in, n):
        lp_vec = np.zeros(k_all, dtype=np.float64)
        for idx, nm in enumerate(experts):
            m = _fit_one_expert(
                nm, X[:t], y[:t], Z[:t], h_ridge[:t], h_krr[:t], h_l15[:t], max_iter=max_iter
            )
            mu_t, var_t = _predict_one_expert_obs(
                nm,
                m,
                X[t : t + 1],
                Z[t : t + 1],
                h_ridge[t : t + 1],
                h_krr[t : t + 1],
                h_l15[t : t + 1],
            )
            lp = float(log_predictive_density(y[t : t + 1], mu_t, var_t)[0])
            lp_vec[idx] = lp
            step_lpd[nm].append(lp)
            step_mu[nm].append(float(mu_t[0]))
            step_var[nm].append(float(var_t[0]))

        step_y.append(float(y[t]))
        w_after, _ = tracker.update(lp_vec[bank_indices])

        step_n = t + 1  # number of revealed observations after step t
        if step_n in checkpoints:
            y_arr = np.asarray(step_y, dtype=np.float64)
            per_exp = {
                nm: predictive_diagnostics(
                    y_arr,
                    np.asarray(step_mu[nm], dtype=np.float64),
                    np.asarray(step_var[nm], dtype=np.float64),
                )
                for nm in experts
            }
            e0_cum = float(tracker.cum_expert_loglik[0])
            mix_cum = float(tracker.cum_mixture_loglik)
            # Theorem B exact check: -mix_cum <= -e0_cum + log(1/null_prior)
            regret_vs_e0 = (-mix_cum) - (-e0_cum)
            bound_val = math.log(1.0 / null_prior)
            ckpt_records[f"n_{step_n}"] = {
                "n_scored": int(len(step_y)),
                "experts": per_exp,
                "bank_weights": {bn: float(w_after[i]) for i, bn in enumerate(bank_names)},
                "bank_non_null_mass": float(1.0 - w_after[0]),
                "cum_loglik_e0": e0_cum,
                "cum_loglik_mix": mix_cum,
                "theorem_b_regret_vs_e0": float(regret_vs_e0),
                "theorem_b_upper_bound": float(bound_val),
                "theorem_b_holds": bool(regret_vs_e0 <= bound_val + 1e-9),
            }

    return ckpt_records


def run_stage_d_shard(
    domain: str,
    regime: str,
    seed: int,
    *,
    v1_shards_dir: Optional[Path] = None,
    n_test: int = 200,
    max_iter: int = 50,
    n_hi_checkpoints: Tuple[int, ...] = (10, 15, 40),
    n_low_sizes: Tuple[int, ...] = (100, 600),
) -> Dict[str, Any]:
    """Execute complete Stage D discovery diagnostics for one `(domain, regime, seed)`."""
    t0 = time.perf_counter()
    bench = build_benchmark(domain, regime, seed)
    d = bench.dim
    m = bench.n_con
    max_n_hi = max(n_hi_checkpoints)
    max_n_low = max(n_low_sizes)

    # Nested Sobol low-fi prefix pool (50, 100, 600 share exact prefixes!)
    X_low_all = _sobol_pts(d, max(600, max_n_low), seed * 101 + 91)
    _, G_low_all = bench.eval_lowfi_raw(X_low_all, make_rng(seed * 2027 + 17))

    # Low-fi learning curve on 50, 100, 600
    lowfi_bundles: Dict[int, Dict[str, Any]] = {}
    curve_meta: Dict[str, Any] = {}
    for nl in sorted(set((50,) + tuple(n_low_sizes))):
        if nl <= len(X_low_all):
            b_nl = _fit_lowfi_bundle(X_low_all[:nl], G_low_all[:nl], seed=seed)
            curve_meta[f"nlow_{nl}"] = b_nl["meta"]
            if nl in n_low_sizes:
                lowfi_bundles[nl] = b_nl

    # Exogenous common high-fi Sobol design + fresh 200-pt Uniform test set
    X_hi_all = _sobol_pts(d, max_n_hi, seed * 23 + 2)
    f_hi_all, G_hi_all = bench.eval_highfi_raw(X_hi_all)

    X_unif = _sobol_pts(d, n_test, seed * 997 + 777)
    _, G_unif = bench.eval_highfi_raw(X_unif)

    # Local TR candidate test sets built STRICTLY from training observations at each n in checkpoints!
    local_tests: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for n_tr in n_hi_checkpoints:
        anchor = _best_anchor_from_highfi(X_hi_all[:n_tr], f_hi_all[:n_tr], G_hi_all[:n_tr])
        has_feas = bool(np.any(np.all(G_hi_all[:n_tr] <= 0.0, axis=1)))
        if has_feas:
            gp_ref = ExactMatern52GP(ard=True, max_iter=max_iter).fit(X_hi_all[:n_tr], f_hi_all[:n_tr])
            ls_ref = gp_ref.lengthscales
        else:
            ls_ref = np.mean(
                [ExactMatern52GP(ard=True, max_iter=max_iter).fit(X_hi_all[:n_tr], G_hi_all[:n_tr, j]).lengthscales for j in range(m)],
                axis=0,
            )
        X_loc = _generate_tr_candidates(anchor, 0.8, ls_ref, n_test, make_rng(seed * 4001 + n_tr * 31))
        _, G_loc = bench.eval_highfi_raw(X_loc)
        local_tests[n_tr] = (X_loc, G_loc)

    # Evaluate across N_low in {100, 600}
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
        for j in range(m):
            c_out: Dict[str, Any] = {
                "corr_unif_ridge": float(np.corrcoef(h_r_unif[:, j], G_unif[:, j])[0, 1]) if np.std(h_r_unif[:, j]) > 1e-12 else 0.0,
                "corr_unif_krr": float(np.corrcoef(h_k_unif[:, j], G_unif[:, j])[0, 1]) if np.std(h_k_unif[:, j]) > 1e-12 else 0.0,
                "corr_unif_l15_tb": float(np.corrcoef(h_l_unif[:, j], G_unif[:, j])[0, 1]) if np.std(h_l_unif[:, j]) > 1e-12 else 0.0,
                "by_n_hi": {},
            }

            # Chronological prequential across all checkpoints at once (5..max_n_hi-1)
            preq_ckpts = _run_chronological_prequential(
                EXPERT_NAMES,
                X_hi_all,
                G_hi_all[:, j],
                Z_hi,
                h_r_hi[:, j],
                h_k_hi[:, j],
                h_l_hi[:, j],
                burn_in=5,
                checkpoints=n_hi_checkpoints,
                null_prior=0.80,
                max_iter=max_iter,
            )

            for n_tr in n_hi_checkpoints:
                X_loc, G_loc = local_tests[n_tr]
                h_r_loc = ridge_m.predict(X_loc)[:, j]
                h_k_loc = krr_m.predict(X_loc)[:, j]
                h_l_loc = l15_m.predict(X_loc)[:, j]
                Z_loc = l15_m.project(X_loc)

                n_folds = n_tr if n_tr <= 10 else (5 if n_tr <= 15 else 8)
                exp_map: Dict[str, Any] = {}
                for nm in EXPERT_NAMES:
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
                    # Protocol 1: Fixed-hyperparameter analytic LOO
                    fixed_loo = predictive_diagnostics(
                        G_hi_all[:n_tr, j], mdl.loo_mean_orig, mdl.loo_var_orig
                    )
                    # Protocol 2: Full fold-refitted CV (exact LOO at n=10; 5-fold at n=15; 8-fold at n=40)
                    full_cv = _run_full_refit_cv(
                        nm,
                        X_hi_all[:n_tr],
                        G_hi_all[:n_tr, j],
                        Z_hi[:n_tr],
                        h_r_hi[:n_tr, j],
                        h_k_hi[:n_tr, j],
                        h_l_hi[:n_tr, j],
                        n_folds=n_folds,
                        max_iter=max(30, max_iter - 10),
                    )
                    # True held-out Uniform 200 (matched obs variance)
                    mu_u, var_u = _predict_one_expert_obs(
                        nm, mdl, X_unif, Z_unif, h_r_unif[:, j], h_k_unif[:, j], h_l_unif[:, j]
                    )
                    unif_diag = predictive_diagnostics(G_unif[:, j], mu_u, var_u)
                    # True held-out Local TR 200 (matched obs variance)
                    mu_l, var_l = _predict_one_expert_obs(
                        nm, mdl, X_loc, Z_loc, h_r_loc, h_k_loc, h_l_loc
                    )
                    loc_diag = predictive_diagnostics(G_loc[:, j], mu_l, var_l)

                    exp_map[nm] = {
                        "fixed_loo": fixed_loo,
                        "full_refit_cv": full_cv,
                        "test_uniform": unif_diag,
                        "test_local_tr": loc_diag,
                        "noise_var": float(getattr(mdl, "noise_var", 0.0)),
                        "rho_orig": float(getattr(mdl, "rho_orig", 0.0)),
                    }

                c_out["by_n_hi"][f"n_{n_tr}"] = {
                    "cv_folds": int(n_folds),
                    "experts": exp_map,
                    "prequential": preq_ckpts.get(f"n_{n_tr}", {}),
                }
            nl_out["by_constraint"][f"c{j}"] = c_out
        exogenous_results[f"nlow_{nl}"] = nl_out

    # Adaptive BO History Replay from archived Phase 0 v1 SCBO-q1 trajectory (when available)
    adaptive_replay: Dict[str, Any] = {"available": False}
    if v1_shards_dir is not None:
        v1_fp = Path(v1_shards_dir) / f"shard__{domain}__{regime}__s{seed:02d}.json"
        if v1_fp.exists():
            v1_obj = json.loads(v1_fp.read_text(encoding="utf-8"))
            scbo_rec = v1_obj["arms"]["SCBO-q1"]["raw_receipt"]
            X_adap = np.asarray(scbo_rec["X_hi"][:max_n_hi], dtype=np.float64)
            G_adap = np.asarray(scbo_rec["G_hi"][:max_n_hi], dtype=np.float64)
            adaptive_replay = {"available": True, "source_shard": v1_fp.name, "by_nlow": {}}
            for nl in n_low_sizes:
                bun = lowfi_bundles[nl]
                h_r_a = bun["ridge"].predict(X_adap)
                h_k_a = bun["krr"].predict(X_adap)
                h_l_a = bun["l15_tb"].predict(X_adap)
                Z_a = bun["l15_tb"].project(X_adap)
                by_c = {}
                for j in range(m):
                    by_c[f"c{j}"] = _run_chronological_prequential(
                        BANK_EXPERTS,
                        X_adap,
                        G_adap[:, j],
                        Z_a,
                        h_r_a[:, j],
                        h_k_a[:, j],
                        h_l_a[:, j],
                        burn_in=5,
                        checkpoints=n_hi_checkpoints,
                        null_prior=0.80,
                        max_iter=max_iter,
                    )
                adaptive_replay["by_nlow"][f"nlow_{nl}"] = by_c

    return {
        "schema_version": 1,
        "domain": domain,
        "regime": regime,
        "seed": int(seed),
        "dim": int(d),
        "n_con": int(m),
        "wall_sec": float(time.perf_counter() - t0),
        "lowfi_learning_curve": curve_meta,
        "exogenous": exogenous_results,
        "adaptive_replay": adaptive_replay,
    }


def aggregate_stage_d(shards_dir: Path) -> Dict[str, Any]:
    """Aggregate Stage D shards across discovery seeds (0, 1, 2) into compact decision report."""
    files = sorted(shards_dir.glob("stage_d__*.json"))
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for fp in files:
        obj = json.loads(fp.read_text(encoding="utf-8"))
        grouped.setdefault((obj["domain"], obj["regime"]), []).append(obj)

    summary_cells: Dict[str, Any] = {}
    all_theorem_b_ok = True

    for (dom, reg), items in sorted(grouped.items()):
        items.sort(key=lambda x: int(x["seed"]))
        m = int(items[0]["n_con"])
        cell_out: Dict[str, Any] = {
            "n_seeds": len(items),
            "seeds": [int(x["seed"]) for x in items],
            "wall_sec_mean": float(np.mean([x["wall_sec"] for x in items])),
            "lowfi_curve_val_r2_mean": {},
            "exogenous_n40": {},
            "exogenous_n15": {},
            "adaptive_replay_preq": {},
        }

        for nl_key in ("nlow_50", "nlow_100", "nlow_600"):
            if all(nl_key in x["lowfi_learning_curve"] for x in items):
                cell_out["lowfi_curve_val_r2_mean"][nl_key] = {
                    "ridge": [float(np.mean([x["lowfi_learning_curve"][nl_key]["ridge_val_r2"][j] for x in items])) for j in range(m)],
                    "krr": [float(np.mean([x["lowfi_learning_curve"][nl_key]["krr_val_r2"][j] for x in items])) for j in range(m)],
                    "l15_tb": [float(np.mean([x["lowfi_learning_curve"][nl_key]["l15_tb_val_r2"][j] for x in items])) for j in range(m)],
                    "l15_v1": [float(np.mean([x["lowfi_learning_curve"][nl_key]["l15_v1_val_r2"][j] for x in items])) for j in range(m)],
                    "l15_tb_subspace_dim": float(np.mean([x["lowfi_learning_curve"][nl_key]["l15_tb_subspace_dim"] for x in items])),
                    "l15_tb_lambdas": [x["lowfi_learning_curve"][nl_key]["l15_tb_lambda"] for x in items],
                }

        for n_key, target_dict in (("n_15", cell_out["exogenous_n15"]), ("n_40", cell_out["exogenous_n40"])):
            for nl_key in ("nlow_100", "nlow_600"):
                target_dict[nl_key] = {}
                for j in range(m):
                    ck = f"c{j}"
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
                            "preq_lpd": float(np.mean([r["mean_lpd"] for r in preq_rows])),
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
                    c_summary["preq_bank_weights_mean"] = {
                        bn: float(np.mean([pm["bank_weights"][bn] for pm in preq_meta])) for bn in BANK_EXPERTS
                    }
                    target_dict[nl_key][ck] = c_summary

        # Adaptive BO Replay summary
        if all(x["adaptive_replay"].get("available", False) for x in items):
            for nl_key in ("nlow_100", "nlow_600"):
                cell_out["adaptive_replay_preq"][nl_key] = {}
                for j in range(m):
                    ck = f"c{j}"
                    cell_out["adaptive_replay_preq"][nl_key][ck] = {}
                    for n_key in ("n_10", "n_15", "n_40"):
                        pms = [x["adaptive_replay"]["by_nlow"][nl_key][ck][n_key] for x in items]
                        if not all(pm.get("theorem_b_holds", False) for pm in pms):
                            all_theorem_b_ok = False
                        cell_out["adaptive_replay_preq"][nl_key][ck][n_key] = {
                            "bank_non_null_mean": float(np.mean([pm["bank_non_null_mass"] for pm in pms])),
                            "bank_weights_mean": {
                                bn: float(np.mean([pm["bank_weights"][bn] for pm in pms])) for bn in BANK_EXPERTS
                            },
                            "cum_loglik_e0_mean": float(np.mean([pm["cum_loglik_e0"] for pm in pms])),
                            "cum_loglik_mix_mean": float(np.mean([pm["cum_loglik_mix"] for pm in pms])),
                            "max_theorem_b_regret": float(max(pm["theorem_b_regret_vs_e0"] for pm in pms)),
                            "theorem_b_all_hold": all(pm["theorem_b_holds"] for pm in pms),
                        }

        summary_cells[f"{dom}/{reg}"] = cell_out

    return {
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
    parser = argparse.ArgumentParser(description="Paper 3 Phase 0v2 Stage D Discovery Runner")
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
