"""Frozen Stage P (Phase 0v2, Option B(i)) 7-Arm Optimizer Suite & Strict Contracts.

Strictly additive module — leaves archived Phase 0 v1 (`src/optimizers/arms.py`,
`src/models/gp_core.py`, `src/models/l15_stalactite.py`, and all benchmark `.py` files) untouched!

Implements every requirement of `Paper3_StageP_Review_Freeze_Contract.json`:
  1. Exact 7 arms:
       - `SAAS-MAP-SCBO`: strong external pure-HF control (budget B)
       - `PreqBank-NullFamily0`: matched source-free bank control (0.5 Iso + 0.5 SAAS, budget B)
       - `Layer0-Gated-CK-SAASobj`: coordinate transfer comparator with shared SAAS objective & cheap g3
       - `PreqBank-Fixed100`: calibrated 5-expert Student-t5 prequential bank at fixed N_low=100
       - `PreqBank-Fixed600`: calibrated 5-expert Student-t5 prequential bank at fixed N_low=600
       - `PreqBank-AmbientOnly600`: matched 4-expert bank ablation (0.4/0.4/0.1/0.1, no E3) at N_low=600
       - `PreqBank-Adaptive100to600`: SOLE PRIMARY CANDIDATE — starts at N_low=100, tests HF15
         `S15 >= 1.0` (StudT5[8:15] Ridge/KRR vs best(Iso, SAAS) on expensive constraints), commits +500
         low calls with NO weight/score reset (exact uninterrupted Theorem B <= log(1/0.80) per con).
  2. Shared pure-HF objective factory `make_stage_p_objective_gp()` across ALL 7 arms.
  3. Shared exact zero-jitter PSD sampler adapter `sample_gp_joint()` across ALL experts/arms.
  4. Shared exact algebraic cheap working-capital helper `eval_cheap_stochnet_g3()` on StochNet
     (zero simulator/HF calls; `c3` strictly sliced out before any low-fi learner or HF15 statistic).
  5. Query-index-keyed per-row RNG low-fi adapter `IndexedLowFiAdapter` guaranteeing exact prefix
     invariance: `eval(0, 100) + eval(100, 600) == eval(0, 600)` bit-for-bit, with future queries
     unavailable until paid.
  6. Purpose- and HF-decision-index-keyed paired RNG streams guaranteeing `Adaptive == Fixed100`
     bit-for-bit before HF15 and throughout stopped runs.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.benchmarks.base import DualChannelBenchmark, hash_array, make_rng
from src.benchmarks.stochnet_60d_mf import N_NODES, StochNet60DMFBenchmark
from src.models.gp_core import ExactMatern52GP, SAASMatern52GP, UniversalKrigingGP
from src.models.l15_stalactite import LOOGatedConstraintModel, Layer0LowFiSurrogate
from src.models.prequential_bank import (
    CalibratedIsoUKGP,
    HybridUniversalKrigingGP,
    KRRLowFiSurrogate,
    PrequentialExpertWeights,
    RidgeLowFiSurrogate,
    TraceBalancedL15Encoder,
    predict_obs_moments,
    sample_exact_psd,
    student_t_log_predictive_density,
)
from src.optimizers.arms import (
    _SCBOTrustRegion,
    _best_anchor_from_highfi,
    _generate_tr_candidates,
    _select_scbo_ts_index,
    _sobol_sample,
)

STAGE_P_ARMS: Tuple[str, ...] = (
    "SAAS-MAP-SCBO",
    "PreqBank-NullFamily0",
    "Layer0-Gated-CK-SAASobj",
    "PreqBank-Fixed100",
    "PreqBank-Fixed600",
    "PreqBank-AmbientOnly600",
    "PreqBank-Adaptive100to600",
)

STAGE_P_CELL_SPECS: Dict[Tuple[str, str], Dict[str, Any]] = {
    ("RotatedRing50D", "R1_Aligned"): {
        "domain": "RotatedRing50D",
        "regime": "R1_Aligned",
        "cost_ratio": 100,
        "budget_B": 46,
        "f_ref": 6.0,
        "f_good": 0.0,
        "expensive_con_indices": [0, 1, 2, 3],
        "has_cheap_g3": False,
        "terminal_ni_margin": 0.45,
    },
    ("RotatedRing50D", "R3_Garbage"): {
        "domain": "RotatedRing50D",
        "regime": "R3_Garbage",
        "cost_ratio": 100,
        "budget_B": 46,
        "f_ref": 6.0,
        "f_good": 0.0,
        "expensive_con_indices": [0, 1, 2, 3],
        "has_cheap_g3": False,
        "terminal_ni_margin": 0.45,
    },
    ("StochNet60D_MF", "R1_LowRep4"): {
        "domain": "StochNet60D_MF",
        "regime": "R1_LowRep4",
        "cost_ratio": 50,
        "budget_B": 52,
        "f_ref": 120.0,
        "f_good": 0.0,
        "expensive_con_indices": [0, 1, 2],
        "has_cheap_g3": True,
        "terminal_ni_margin": 5.0,
    },
    ("StochNet60D_MF", "R3_MismatchedDist"): {
        "domain": "StochNet60D_MF",
        "regime": "R3_MismatchedDist",
        "cost_ratio": 50,
        "budget_B": 52,
        "f_ref": 120.0,
        "f_good": 0.0,
        "expensive_con_indices": [0, 1, 2],
        "has_cheap_g3": True,
        "terminal_ni_margin": 5.0,
    },
}

FULL_BANK_EXPERTS: Tuple[str, ...] = (
    "E0_IsoAmbient",
    "E0_RegAmbientSAAS",
    "E1_Ridge_IsoRes",
    "E2_KRR_IsoRes",
    "E3_L15_HybridRes",
)
FULL_BANK_PRIORS: Tuple[float, ...] = (0.40, 0.40, 0.20 / 3.0, 0.20 / 3.0, 0.20 / 3.0)
FULL_BANK_NULL_INDICES: Tuple[int, ...] = (0, 1)

AMBIENT_BANK_EXPERTS: Tuple[str, ...] = (
    "E0_IsoAmbient",
    "E0_RegAmbientSAAS",
    "E1_Ridge_IsoRes",
    "E2_KRR_IsoRes",
)
AMBIENT_BANK_PRIORS: Tuple[float, ...] = (0.40, 0.40, 0.10, 0.10)
AMBIENT_BANK_NULL_INDICES: Tuple[int, ...] = (0, 1)

NULL_FAMILY_EXPERTS: Tuple[str, ...] = (
    "E0_IsoAmbient",
    "E0_RegAmbientSAAS",
)
NULL_FAMILY_PRIORS: Tuple[float, ...] = (0.50, 0.50)
NULL_FAMILY_NULL_INDICES: Tuple[int, ...] = (0, 1)

PREQ_BURN_IN: int = 8
PREQ_DF: float = 5.0
EXPERT_FIT_MAX_ITER: int = 45
OBJ_FIT_MAX_ITER: int = 65
HF15_CHECKPOINT: int = 15
HF15_COMMIT_THRESHOLD: float = 1.0
N_INIT_DEFAULT: int = 10
N_CAND_DEFAULT: int = 600


def get_cell_spec(domain: str, regime: str) -> Dict[str, Any]:
    key = (str(domain), str(regime))
    if key not in STAGE_P_CELL_SPECS:
        raise ValueError(f"Unsupported Stage P cell: {key!r}")
    return dict(STAGE_P_CELL_SPECS[key])


def make_stage_p_objective_gp() -> SAASMatern52GP:
    """Shared pure-high-fi objective GP factory used identically across all 7 Stage P arms."""
    return SAASMatern52GP(
        tau_grid=(1e-3, 1e-2, 1e-1, 1.0),
        ls_bounds=(0.05, 50.0),
        noise_bounds=(1e-5, 0.5),
        max_iter=OBJ_FIT_MAX_ITER,
    )


def eval_cheap_stochnet_g3(benchmark: DualChannelBenchmark, X: np.ndarray) -> np.ndarray:
    """Exact algebraic working-capital constraint g3 on StochNet60D_MF with ZERO simulator/HF calls."""
    if not isinstance(benchmark, StochNet60DMFBenchmark):
        raise TypeError(f"eval_cheap_stochnet_g3 requires StochNet60DMFBenchmark, got {type(benchmark).__name__}")
    X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
    wc = (
        X_arr[:, :N_NODES] @ (benchmark.wc_weights_stock * benchmark.stock_scale / 2.2)
        + X_arr[:, N_NODES:] @ (benchmark.wc_weights_cap * benchmark.trans_scale)
        + 0.35 * np.sum(X_arr[:, :N_NODES] * X_arr[:, N_NODES:], axis=1)
    )
    return (wc - benchmark.wc_budget) * 0.15


def sample_gp_joint(
    model: Any,
    X_test: np.ndarray,
    rng: np.random.Generator,
    *,
    Z_test: Optional[np.ndarray] = None,
    h_test: Optional[np.ndarray] = None,
    n_samples: int = 1,
    neg_eig_tol: float = 1e-6,
) -> np.ndarray:
    """Unified zero-jitter exact PSD latent posterior sampler adapter for ALL Stage P experts/arms."""
    if isinstance(model, HybridUniversalKrigingGP):
        assert Z_test is not None
        mu, cov = model.predict(Z_test, X_test, h_test=h_test, return_cov=True)
    elif isinstance(model, CalibratedIsoUKGP):
        mu, cov = model.predict(X_test, h_test=h_test, return_cov=True)
    elif isinstance(model, UniversalKrigingGP):
        feat = (
            Z_test
            if (Z_test is not None and model.Z_train is not None and Z_test.shape[1] == model.Z_train.shape[1])
            else X_test
        )
        mu, cov = model.predict(feat, h_test=h_test, return_cov=True)
    else:
        mu, cov = model.predict(X_test, return_cov=True)
    return sample_exact_psd(mu, cov, rng, n_samples=n_samples, neg_eig_tol=neg_eig_tol)


class IndexedLowFiAdapter:
    """Query-index-keyed per-row RNG low-fidelity oracle adapter with strict payment metering.

    Guarantees exact batch/chunk prefix invariance:
      eval_slice(0, 100) + eval_slice(100, 600) == eval_slice(0, 600) bit-for-bit,
    while preserving the per-query source distribution and keeping future responses unavailable
    until explicitly paid for.
    """

    def __init__(
        self,
        benchmark: DualChannelBenchmark,
        seed: int,
        cost_ratio: float,
        max_low_calls: int,
        *,
        schedule_size: int = 600,
        exp_cons: Optional[Sequence[int]] = None,
        row_evaluator: Optional[Callable[[np.ndarray, int], Tuple[np.ndarray, np.ndarray]]] = None,
    ) -> None:
        self.benchmark = benchmark
        self.seed = int(seed)
        self.cost_ratio = float(cost_ratio)
        self.max_low_calls = int(max_low_calls)
        self._schedule = _sobol_sample(benchmark.dim, int(schedule_size), self.seed * 23 + 1)
        if exp_cons is None:
            self.exp_cons: List[int] = list(range(benchmark.n_con))
            self._strict_full: bool = True
        else:
            self.exp_cons = [int(j) for j in exp_cons]
            if not self.exp_cons or any(j < 0 or j >= benchmark.n_con for j in self.exp_cons):
                raise ValueError(f"Invalid exp_cons={exp_cons!r} for n_con={benchmark.n_con}")
            self._strict_full = False
        self._row_evaluator = row_evaluator
        self.paid_end: int = 0
        self.X_paid: Optional[np.ndarray] = None
        self.f_paid: Optional[np.ndarray] = None
        self.G_paid: Optional[np.ndarray] = None
        self.purchase_events: List[Dict[str, Any]] = []

    @property
    def n_low_paid(self) -> int:
        return int(self.paid_end)

    def eval_slice(self, start_idx: int, end_idx: int, *, after_hf_call: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        s_i = int(start_idx)
        e_i = int(end_idx)
        if s_i != self.paid_end or e_i <= s_i:
            raise ValueError(f"Must purchase contiguous next slice starting at {self.paid_end}, got [{s_i}:{e_i}]")
        if e_i > self.max_low_calls or e_i > len(self._schedule):
            raise RuntimeError(f"Low-fi budget exceeded: requested end={e_i}, max_low_calls={self.max_low_calls}")
        n_new = e_i - s_i
        X_chunk = np.clip(self._schedule[s_i:e_i].copy(), 0.0, 1.0)
        f_chunk = np.empty(n_new, dtype=np.float64)
        G_chunk = np.empty((n_new, len(self.exp_cons)), dtype=np.float64)
        base_key = self.seed * 1000003 + 17
        for offset, q_idx in enumerate(range(s_i, e_i)):
            x_row = X_chunk[offset : offset + 1]
            if self._row_evaluator is not None:
                f_row, g_row = self._row_evaluator(x_row, q_idx)
            else:
                row_rng = make_rng(base_key + q_idx)
                f_row, g_row = self.benchmark._eval_lowfi_impl(x_row, row_rng)
            f_arr = np.asarray(f_row, dtype=np.float64).ravel()
            g_arr = np.asarray(g_row, dtype=np.float64).reshape(1, self.benchmark.n_con)
            # Slice strictly to expensive constraint columns BEFORE finiteness validation or storage
            # so excluded columns (e.g. StochNet c3) can never abort or influence source learners!
            g_exp = g_arr[0, self.exp_cons]
            if not np.all(np.isfinite(g_exp)):
                raise RuntimeError(
                    f"Non-finite low-fi expensive constraint output at q_idx={q_idx} "
                    f"in {self.benchmark.name}/{self.benchmark.regime}"
                )
            if self._strict_full and not np.all(np.isfinite(f_arr)):
                raise RuntimeError(
                    f"Non-finite low-fi objective output at q_idx={q_idx} "
                    f"in {self.benchmark.name}/{self.benchmark.regime}"
                )
            f_chunk[offset] = float(f_arr[0])
            G_chunk[offset] = g_exp

        if self.X_paid is None:
            self.X_paid = X_chunk
            self.f_paid = f_chunk
            self.G_paid = G_chunk
        else:
            assert self.f_paid is not None and self.G_paid is not None
            self.X_paid = np.vstack([self.X_paid, X_chunk])
            self.f_paid = np.concatenate([self.f_paid, f_chunk])
            self.G_paid = np.vstack([self.G_paid, G_chunk])

        self.paid_end = e_i
        self.purchase_events.append(
            {
                "after_hf_call": int(after_hf_call),
                "start_idx": s_i,
                "end_idx": e_i,
                "n_low": int(n_new),
                "cost_added": float(n_new) / self.cost_ratio,
            }
        )
        return self.X_paid.copy(), self.f_paid.copy(), self.G_paid.copy()


class _HighFiMeter:
    """Strict high-fidelity oracle meter enforcing exact HF call caps."""

    def __init__(self, benchmark: DualChannelBenchmark, max_high_calls: int) -> None:
        self.benchmark = benchmark
        self.max_high_calls = int(max_high_calls)
        self.n_high: int = 0

    def set_max_high_calls(self, new_max: int) -> None:
        if int(new_max) < self.n_high:
            raise RuntimeError(f"Cannot shrink max_high_calls to {new_max} below already-used {self.n_high}")
        self.max_high_calls = int(new_max)

    def eval_highfi(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        n = len(X_arr)
        if self.n_high + n > self.max_high_calls:
            raise RuntimeError(f"High-fi budget exceeded: {self.n_high}+{n} > {self.max_high_calls}")
        f, G = self.benchmark.eval_highfi_raw(X_arr)
        self.n_high += n
        return np.asarray(f, dtype=np.float64).ravel(), np.asarray(G, dtype=np.float64)


def _decision_rng(seed: int, purpose_code: int, hf_decision_idx: int, sub_idx: int = 0) -> np.random.Generator:
    """Deterministic paired RNG keyed strictly by `(seed, purpose_code, hf_decision_idx, sub_idx)`."""
    return make_rng(int(seed) * 1000003 + int(hf_decision_idx) * 1009 + int(purpose_code) * 97 + int(sub_idx) * 13)


def _fit_lowfi_learners(
    X_low: np.ndarray,
    G_low_exp: np.ndarray,
    *,
    seed: int,
    fit_l15: bool,
    l15_epochs: int = 240,
) -> Dict[str, Any]:
    """Fit low-fi surrogates strictly on already-sliced expensive constraint matrix `G_low_exp`."""
    G_exp = np.asarray(G_low_exp, dtype=np.float64).copy()
    if G_exp.ndim != 2 or len(G_exp) != len(X_low) or not np.all(np.isfinite(G_exp)):
        raise ValueError(f"Invalid G_low_exp for low-fi learners: shape={G_exp.shape}")
    ridge = RidgeLowFiSurrogate(seed=seed).fit(X_low, G_exp)
    krr = KRRLowFiSurrogate(seed=seed).fit(X_low, G_exp)
    l15 = TraceBalancedL15Encoder(epochs=l15_epochs, seed=seed + 7).fit(X_low, G_exp) if fit_l15 else None
    return {
        "n_low": int(len(X_low)),
        "ridge": ridge,
        "krr": krr,
        "l15": l15,
        "G_exp_sha": hash_array(G_exp),
    }


def _fit_bank_expert(
    name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    Z_tr: Optional[np.ndarray],
    h_ridge_tr: Optional[np.ndarray],
    h_krr_tr: Optional[np.ndarray],
    h_l15_tr: Optional[np.ndarray],
    *,
    max_iter: int = EXPERT_FIT_MAX_ITER,
) -> Any:
    if name == "E0_IsoAmbient":
        return CalibratedIsoUKGP(nonneg_rho=True, max_iter=max_iter, map_prior=True).fit(X_tr, y_tr, h_low=None)
    if name == "E0_RegAmbientSAAS":
        return SAASMatern52GP(max_iter=max_iter).fit(X_tr, y_tr)
    if name == "E1_Ridge_IsoRes":
        return CalibratedIsoUKGP(nonneg_rho=True, max_iter=max_iter, map_prior=True).fit(X_tr, y_tr, h_low=h_ridge_tr)
    if name == "E2_KRR_IsoRes":
        return CalibratedIsoUKGP(nonneg_rho=True, max_iter=max_iter, map_prior=True).fit(X_tr, y_tr, h_low=h_krr_tr)
    if name == "E3_L15_HybridRes":
        assert Z_tr is not None
        return HybridUniversalKrigingGP(nonneg_rho=True, max_iter=max_iter, map_prior=True).fit(
            Z_tr, X_tr, y_tr, h_low=h_l15_tr
        )
    raise ValueError(f"Unknown Stage P expert {name!r}")


def _predict_bank_expert_obs(
    name: str,
    model: Any,
    X_te: np.ndarray,
    Z_te: Optional[np.ndarray],
    h_ridge_te: Optional[np.ndarray],
    h_krr_te: Optional[np.ndarray],
    h_l15_te: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    if name in ("E0_IsoAmbient", "E0_RegAmbientSAAS"):
        return predict_obs_moments(model, X_te)
    if name == "E1_Ridge_IsoRes":
        return predict_obs_moments(model, X_te, h_test=h_ridge_te)
    if name == "E2_KRR_IsoRes":
        return predict_obs_moments(model, X_te, h_test=h_krr_te)
    if name == "E3_L15_HybridRes":
        return predict_obs_moments(model, X_te, Z_test=Z_te, h_test=h_l15_te)
    raise ValueError(f"Unknown Stage P expert {name!r}")


def _sample_bank_expert_joint(
    name: str,
    model: Any,
    X_cand: np.ndarray,
    Z_cand: Optional[np.ndarray],
    h_ridge_c: Optional[np.ndarray],
    h_krr_c: Optional[np.ndarray],
    h_l15_c: Optional[np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    if name in ("E0_IsoAmbient", "E0_RegAmbientSAAS"):
        return sample_gp_joint(model, X_cand, rng, n_samples=1)[0]
    if name == "E1_Ridge_IsoRes":
        return sample_gp_joint(model, X_cand, rng, h_test=h_ridge_c, n_samples=1)[0]
    if name == "E2_KRR_IsoRes":
        return sample_gp_joint(model, X_cand, rng, h_test=h_krr_c, n_samples=1)[0]
    if name == "E3_L15_HybridRes":
        return sample_gp_joint(model, X_cand, rng, Z_test=Z_cand, h_test=h_l15_c, n_samples=1)[0]
    raise ValueError(f"Unknown Stage P expert {name!r}")


def compute_hf15_s15_from_receipts(
    preq_step_receipts: Sequence[Dict[str, Any]],
    expert_names: Sequence[str],
    n_exp_cons: int,
) -> Tuple[float, List[float]]:
    """Compute exact frozen HF15 purchase statistic S15 from saved pre-observation receipts (t=8..14)."""
    by_t = {int(r["t"]): r for r in preq_step_receipts}
    for req_t in range(PREQ_BURN_IN, HF15_CHECKPOINT):
        if req_t not in by_t:
            raise ValueError(f"Missing required HF15 pre-observation score step t={req_t}")
    idx_iso = list(expert_names).index("E0_IsoAmbient")
    idx_saas = list(expert_names).index("E0_RegAmbientSAAS")
    idx_ridge = list(expert_names).index("E1_Ridge_IsoRes")
    idx_krr = list(expert_names).index("E2_KRR_IsoRes")

    per_con_dll: List[float] = []
    s15 = 0.0
    for j in range(int(n_exp_cons)):
        s_iso = sum(float(by_t[t]["lp_t5"][j][idx_iso]) for t in range(PREQ_BURN_IN, HF15_CHECKPOINT))
        s_saas = sum(float(by_t[t]["lp_t5"][j][idx_saas]) for t in range(PREQ_BURN_IN, HF15_CHECKPOINT))
        s_ridge = sum(float(by_t[t]["lp_t5"][j][idx_ridge]) for t in range(PREQ_BURN_IN, HF15_CHECKPOINT))
        s_krr = sum(float(by_t[t]["lp_t5"][j][idx_krr]) for t in range(PREQ_BURN_IN, HF15_CHECKPOINT))
        dll_j = max(s_ridge, s_krr) - max(s_iso, s_saas)
        per_con_dll.append(float(dll_j))
        s15 += max(0.0, float(dll_j))
    return float(s15), per_con_dll


def compute_cost_integrated_utility(
    f_hi: np.ndarray,
    G_hi: np.ndarray,
    purchase_events: Sequence[Dict[str, Any]],
    *,
    budget_B: float,
    f_ref: float,
    f_good: float,
) -> Dict[str, Any]:
    """Reconstruct exact right-continuous observed-incumbent step utility curve U(c) and A = (1/B) int_0^B U(c) dc.

    Timeline:
      - Events with `after_hf_call == 0` occur at c=0 before HF1, advancing c to `c_0 = sum(cost_added)`.
      - HF evaluation k (1-based, k = 1..n_hi) finishes at `c_k = c_prev + 1.0`, updating the observed
        best feasible objective IMMEDIATELY at `c_k` (right-continuous).
      - Any purchase event with `after_hf_call == k` (e.g., Adaptive HF15 commit of +500/r after HF15
        and before HF16) advances cost from `c_k` to `c_k + cost_added` WHILE CARRYING THE PRECEDING
        FEASIBLE INCUMBENT UTILITY CONSTANT across the purchase gap (never zeroing it or interpolating
        future HF16 improvements backward!).
    """
    f_arr = np.asarray(f_hi, dtype=np.float64).ravel()
    G_arr = np.asarray(G_hi, dtype=np.float64)
    n_hi = len(f_arr)
    if G_arr.ndim != 2 or len(G_arr) != n_hi:
        raise ValueError(f"Mismatched f_hi ({f_arr.shape}) and G_hi ({G_arr.shape})")
    if not (np.all(np.isfinite(f_arr)) and np.all(np.isfinite(G_arr))):
        raise ValueError("Non-finite f_hi or G_hi in cost utility calculation")
    B = float(budget_B)
    denom = float(f_ref) - float(f_good)
    if B <= 0.0 or denom <= 0.0:
        raise ValueError(f"Invalid budget_B={B} or f_ref={f_ref}, f_good={f_good}")

    by_after_hf: Dict[int, float] = {}
    total_low_calls = 0
    total_low_cost = 0.0
    for ev in purchase_events:
        ah = int(ev["after_hf_call"])
        ca = float(ev["cost_added"])
        nl = int(ev["n_low"])
        if ah < 0 or ah > n_hi or not math.isfinite(ca) or ca < 0.0 or nl < 0:
            raise ValueError(f"Invalid purchase event: {ev!r} for n_hi={n_hi}")
        by_after_hf[ah] = by_after_hf.get(ah, 0.0) + ca
        total_low_calls += nl
        total_low_cost += ca

    cur_cost = 0.0
    cur_u = 0.0
    best_feas_f: Optional[float] = None
    first_feas_cost: float = B
    area = 0.0

    # Pre-HF1 low-fi purchase gap (U = 0 since no HF observation exists yet)
    init_low_cost = by_after_hf.get(0, 0.0)
    if init_low_cost > 0.0:
        next_c = min(B, cur_cost + init_low_cost)
        area += cur_u * max(0.0, next_c - cur_cost)
        cur_cost = cur_cost + init_low_cost

    cost_after_hf: List[float] = []
    for k1 in range(1, n_hi + 1):
        # HF evaluation k1 spans [cur_cost, cur_cost + 1.0]; incumbent remains cur_u until observation arrives!
        c_end = cur_cost + 1.0
        seg_start = min(B, cur_cost)
        seg_end = min(B, c_end)
        if seg_end > seg_start:
            area += cur_u * (seg_end - seg_start)
        cur_cost = c_end
        cost_after_hf.append(float(cur_cost))

        # Observation k1 arrives at cur_cost (right-continuous jump)
        is_feas = bool(np.all(G_arr[k1 - 1] <= 0.0))
        if is_feas:
            fk = float(f_arr[k1 - 1])
            if best_feas_f is None:
                best_feas_f = fk
                first_feas_cost = min(B, float(cur_cost))
            elif fk < best_feas_f:
                best_feas_f = fk
            cur_u = float(np.clip((float(f_ref) - best_feas_f) / denom, 0.0, 1.0))

        # Any post-HFk purchase gap (e.g. HF15 commit) carries updated cur_u forward!
        post_gap = by_after_hf.get(k1, 0.0)
        if post_gap > 0.0:
            gap_end = cur_cost + post_gap
            g_start = min(B, cur_cost)
            g_end = min(B, gap_end)
            if g_end > g_start:
                area += cur_u * (g_end - g_start)
            cur_cost = gap_end

    # If remaining budget [cur_cost, B] exists (e.g. fractional leftover), carry terminal incumbent to B
    if cur_cost < B:
        area += cur_u * (B - cur_cost)

    if cur_cost > B + 1e-9:
        raise ValueError(f"Total spent cost {cur_cost:.6f} exceeds frozen budget B={B:.6f}")

    # Terminal penalized objective (identical convention to archived Phase 0 v1: best feasible f, else f_ref + min_viol)
    if best_feas_f is not None:
        term_feas = True
        term_best_feas = float(best_feas_f)
        term_pen_score = float(best_feas_f)
    else:
        term_feas = False
        term_best_feas = None
        min_viol = float(np.min(np.sum(np.maximum(G_arr, 0.0), axis=1)))
        term_pen_score = float(f_ref) + min_viol

    return {
        "A": float(area / B),
        "terminal_utility": float(cur_u),
        "terminal_feasible": term_feas,
        "terminal_best_feas": term_best_feas,
        "terminal_penalized_score": float(term_pen_score),
        "cost_to_first_feas_censored": float(first_feas_cost),
        "total_cost_spent": float(cur_cost),
        "total_high_calls": int(n_hi),
        "total_low_calls": int(total_low_calls),
        "total_low_cost": float(total_low_cost),
        "cost_after_hf_step": cost_after_hf,
    }


def _assemble_full_G_draws(
    bench: DualChannelBenchmark,
    X_cand: np.ndarray,
    exp_cons: Sequence[int],
    G_exp_draws: np.ndarray,
    has_cheap_g3: bool,
) -> np.ndarray:
    if not has_cheap_g3:
        return G_exp_draws
    g3_exact = eval_cheap_stochnet_g3(bench, X_cand)
    out = np.empty((len(X_cand), bench.n_con), dtype=np.float64)
    for col_pos, orig_j in enumerate(exp_cons):
        out[:, orig_j] = G_exp_draws[:, col_pos]
    out[:, 3] = g3_exact
    return out


def run_stage_p_arm(
    arm_name: str,
    benchmark: DualChannelBenchmark,
    seed: int,
    *,
    n_init: int = N_INIT_DEFAULT,
    n_cand: int = N_CAND_DEFAULT,
    expert_max_iter: int = EXPERT_FIT_MAX_ITER,
    l15_epochs: int = 240,
    lowfi_row_evaluator: Optional[Callable[[np.ndarray, int], Tuple[np.ndarray, np.ndarray]]] = None,
    budget_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute one frozen Stage P arm with complete raw receipts and strict contract enforcement."""
    if arm_name not in STAGE_P_ARMS:
        raise ValueError(f"Unknown Stage P arm {arm_name!r}")
    spec = get_cell_spec(benchmark.name, benchmark.regime)
    cost_ratio = int(spec["cost_ratio"])
    budget_B = int(budget_override if budget_override is not None else spec["budget_B"])
    f_ref = float(spec["f_ref"])
    f_good = float(spec["f_good"])
    exp_cons: List[int] = list(spec["expensive_con_indices"])
    m_exp = len(exp_cons)
    has_cheap_g3 = bool(spec["has_cheap_g3"])
    d = benchmark.dim

    t0 = time.perf_counter()
    wall_lowfi_fit = 0.0

    # Determine arm configuration strictly from frozen contract
    if arm_name in ("SAAS-MAP-SCBO", "PreqBank-NullFamily0"):
        init_low = 0
        max_low = 0
        init_max_hi = budget_B
    elif arm_name in ("Layer0-Gated-CK-SAASobj", "PreqBank-Fixed600", "PreqBank-AmbientOnly600"):
        init_low = 600
        max_low = 600
        init_max_hi = int(math.floor(budget_B - 600.0 / cost_ratio))
    elif arm_name == "PreqBank-Fixed100":
        init_low = 100
        max_low = 100
        init_max_hi = int(math.floor(budget_B - 100.0 / cost_ratio))
    elif arm_name == "PreqBank-Adaptive100to600":
        init_low = 100
        max_low = 600
        init_max_hi = int(math.floor(budget_B - 100.0 / cost_ratio))
    else:
        raise ValueError(f"Unhandled arm {arm_name!r}")

    if init_max_hi < n_init:
        raise ValueError(f"Budget too small: init_max_hi={init_max_hi} < n_init={n_init}")

    low_adapter = IndexedLowFiAdapter(
        benchmark,
        seed=seed,
        cost_ratio=cost_ratio,
        max_low_calls=max_low,
        schedule_size=600,
        exp_cons=exp_cons,
        row_evaluator=lowfi_row_evaluator,
    )
    high_meter = _HighFiMeter(benchmark, max_high_calls=init_max_hi)

    # 1. Pre-HF1 low-fi purchase & fit (strictly sliced to `exp_cons` at adapter boundary!)
    low_bundle: Optional[Dict[str, Any]] = None
    l0_surr: Optional[Layer0LowFiSurrogate] = None
    lowfi_x_sha: Optional[str] = None
    lowfi_g_exp_sha: Optional[str] = None
    lowfi_x_sha_prefix100: Optional[str] = None
    lowfi_g_exp_sha_prefix100: Optional[str] = None
    active_prefix_version: int = 0

    if init_low > 0:
        t_lf = time.perf_counter()
        X_low, _, G_low_exp = low_adapter.eval_slice(0, init_low, after_hf_call=0)
        lowfi_x_sha = hash_array(X_low)
        lowfi_g_exp_sha = hash_array(G_low_exp)
        if init_low == 100:
            lowfi_x_sha_prefix100 = lowfi_x_sha
            lowfi_g_exp_sha_prefix100 = lowfi_g_exp_sha
        if arm_name == "Layer0-Gated-CK-SAASobj":
            l0_surr = Layer0LowFiSurrogate().fit(X_low, G_low_exp)
        else:
            fit_l15 = arm_name != "PreqBank-AmbientOnly600"
            low_bundle = _fit_lowfi_learners(
                X_low, G_low_exp, seed=seed, fit_l15=fit_l15, l15_epochs=l15_epochs
            )
        active_prefix_version = int(init_low)
        wall_lowfi_fit += float(time.perf_counter() - t_lf)

    # 2. Configure bank experts & prequential trackers BEFORE initial scored observations (t=8, 9)
    is_bank_arm = arm_name.startswith("PreqBank-")
    bank_experts: Tuple[str, ...] = ()
    bank_priors: Tuple[float, ...] = ()
    bank_null_indices: Tuple[int, ...] = ()
    trackers: List[PrequentialExpertWeights] = []
    preq_step_receipts: List[Dict[str, Any]] = []
    hf15_purchase_record: Optional[Dict[str, Any]] = None

    def _source_features(X_pts: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        if low_bundle is None:
            return None, None, None, None
        hr = low_bundle["ridge"].predict(X_pts)
        hk = low_bundle["krr"].predict(X_pts)
        if low_bundle["l15"] is not None:
            hl = low_bundle["l15"].predict(X_pts)
            Z = low_bundle["l15"].project(X_pts)
        else:
            hl, Z = None, None
        return Z, hr, hk, hl

    if is_bank_arm:
        if arm_name == "PreqBank-NullFamily0":
            bank_experts = NULL_FAMILY_EXPERTS
            bank_priors = NULL_FAMILY_PRIORS
            bank_null_indices = NULL_FAMILY_NULL_INDICES
        elif arm_name == "PreqBank-AmbientOnly600":
            bank_experts = AMBIENT_BANK_EXPERTS
            bank_priors = AMBIENT_BANK_PRIORS
            bank_null_indices = AMBIENT_BANK_NULL_INDICES
        else:
            bank_experts = FULL_BANK_EXPERTS
            bank_priors = FULL_BANK_PRIORS
            bank_null_indices = FULL_BANK_NULL_INDICES

        trackers = [
            PrequentialExpertWeights(bank_experts, prior_weights=bank_priors, null_indices=bank_null_indices)
            for _ in range(m_exp)
        ]

    # 3. Identical scrambled Sobol initial HF design (n_init = 10) across ALL 7 arms
    #    Evaluate burn-in prefix [:PREQ_BURN_IN] first, then literally forecast BEFORE querying
    #    the HF oracle for each scored initial point t in [PREQ_BURN_IN, n_init) (HF9, HF10)!
    X_init = _sobol_sample(d, n_init, seed * 23 + 2)
    burn_n = min(int(PREQ_BURN_IN), int(n_init))
    f_hi, G_hi = high_meter.eval_highfi(X_init[:burn_n])
    X_hi = X_init[:burn_n].copy()
    t_burn_done = float(time.perf_counter() - t0)
    wall_sec_by_hf_step: List[float] = [t_burn_done for _ in range(burn_n)]

    for t in range(burn_n, int(n_init)):
        x_t = X_init[t : t + 1].copy()
        pre_mu_init: List[List[float]] = []
        pre_var_init: List[List[float]] = []
        w_before_init: List[List[float]] = []
        pred_ts_init: float = 0.0

        if is_bank_arm:
            Z_tr_i, hr_tr_i, hk_tr_i, hl_tr_i = _source_features(X_hi)
            Z_te_i, hr_te_i, hk_te_i, hl_te_i = _source_features(x_t)
            for j_pos, orig_j in enumerate(exp_cons):
                w_before_init.append(trackers[j_pos].weights.tolist())
                mus_j, vars_j = [], []
                for nm in bank_experts:
                    mdl = _fit_bank_expert(
                        nm,
                        X_hi,
                        G_hi[:, orig_j],
                        Z_tr_i,
                        (hr_tr_i[:, j_pos] if hr_tr_i is not None else None),
                        (hk_tr_i[:, j_pos] if hk_tr_i is not None else None),
                        (hl_tr_i[:, j_pos] if hl_tr_i is not None else None),
                        max_iter=expert_max_iter,
                    )
                    mu_t, var_t = _predict_bank_expert_obs(
                        nm,
                        mdl,
                        x_t,
                        Z_te_i,
                        (hr_te_i[:, j_pos] if hr_te_i is not None else None),
                        (hk_te_i[:, j_pos] if hk_te_i is not None else None),
                        (hl_te_i[:, j_pos] if hl_te_i is not None else None),
                    )
                    mus_j.append(float(mu_t[0]))
                    vars_j.append(float(var_t[0]))
                pre_mu_init.append(mus_j)
                pre_var_init.append(vars_j)
            pred_ts_init = float(time.perf_counter() - t0)

        # Query HF oracle strictly AFTER pre-observation forecast & monotonic timestamp are recorded!
        f_t, G_t = high_meter.eval_highfi(x_t)
        obs_ts_init = float(time.perf_counter() - t0)
        wall_sec_by_hf_step.append(obs_ts_init)
        X_hi = np.vstack([X_hi, x_t])
        f_hi = np.concatenate([f_hi, f_t])
        G_hi = np.vstack([G_hi, G_t])

        if is_bank_arm:
            step_lp: List[List[float]] = []
            w_after_all: List[List[float]] = []
            for j_pos, orig_j in enumerate(exp_cons):
                y_obs = G_t[0:1, orig_j]
                lps_j = [
                    float(
                        student_t_log_predictive_density(
                            y_obs,
                            np.array([pre_mu_init[j_pos][k]], dtype=np.float64),
                            np.array([pre_var_init[j_pos][k]], dtype=np.float64),
                            df=PREQ_DF,
                        )[0]
                    )
                    for k in range(len(bank_experts))
                ]
                w_after, _ = trackers[j_pos].update(np.asarray(lps_j, dtype=np.float64))
                step_lp.append(lps_j)
                w_after_all.append(w_after.tolist())
            preq_step_receipts.append(
                {
                    "t": int(t),
                    "hf_call_1based": int(t + 1),
                    "n_train_hf": int(t),
                    "prefix_version": int(active_prefix_version),
                    "model_version": f"prefix_{int(active_prefix_version)}__hf_{int(t)}",
                    "pred_ts_monotonic": float(pred_ts_init),
                    "obs_ts_monotonic": float(obs_ts_init),
                    "pred_before_obs": bool(pred_ts_init <= obs_ts_init),
                    "mu": pre_mu_init,
                    "var_obs": pre_var_init,
                    "lp_t5": step_lp,
                    "weights_before": w_before_init,
                    "weights_after": w_after_all,
                }
            )

    tr = _SCBOTrustRegion(dim=d)
    tr.initialize_from_batch(f_hi, G_hi)

    # 4. Sequential BO Loop (t = n_init .. current max_high_calls - 1)
    layer0_weights_hist: List[List[List[float]]] = []
    t = int(n_init)
    while t < high_meter.max_high_calls:
        has_feas = bool(np.any(np.all(G_hi <= 0.0, axis=1)))
        tr_rng = _decision_rng(seed, 1, t)
        f_ts_rng = _decision_rng(seed, 2, t)
        mix_rng = _decision_rng(seed, 3, t)

        # Shared pure-high-fi SAAS objective GP across ALL 7 arms!
        gp_f = make_stage_p_objective_gp().fit(X_hi, f_hi)

        if arm_name == "SAAS-MAP-SCBO":
            gp_gs = [SAASMatern52GP(max_iter=OBJ_FIT_MAX_ITER).fit(X_hi, G_hi[:, orig_j]) for orig_j in exp_cons]
            anchor = _best_anchor_from_highfi(X_hi, f_hi, G_hi)
            ls_ref = gp_f.lengthscales if has_feas else np.mean([g.lengthscales for g in gp_gs], axis=0)
            X_cand = _generate_tr_candidates(anchor, tr.length, ls_ref, n_cand, tr_rng)
            f_draw = sample_gp_joint(gp_f, X_cand, f_ts_rng, n_samples=1)[0]
            G_exp_draws = np.column_stack(
                [
                    sample_gp_joint(gp_gs[j_pos], X_cand, _decision_rng(seed, 4, t, j_pos), n_samples=1)[0]
                    for j_pos in range(m_exp)
                ]
            )
            G_draws = _assemble_full_G_draws(benchmark, X_cand, exp_cons, G_exp_draws, has_cheap_g3)
            pick = _select_scbo_ts_index(f_draw, G_draws)
            x_next = X_cand[pick : pick + 1].copy()

        elif arm_name == "Layer0-Gated-CK-SAASobj":
            assert l0_surr is not None
            hg_hi = l0_surr.predict(X_hi)
            gated_gs = [
                LOOGatedConstraintModel(conservative_null_prior=1.5, use_latent_subspace=False).fit(
                    X_hi, G_hi[:, orig_j], Z_hi=None, h_low_hi=hg_hi[:, j_pos], lowfi_valid=True
                )
                for j_pos, orig_j in enumerate(exp_cons)
            ]
            non_null_w = [float(1.0 - gm.weights[0]) for gm in gated_gs]
            layer0_weights_hist.append([gm.weights.tolist() for gm in gated_gs])

            proposal_gate_open = max(non_null_w) > 0.25
            if has_feas or not proposal_gate_open:
                anchor = _best_anchor_from_highfi(X_hi, f_hi, G_hi)
            else:
                sob_screen = _sobol_sample(d, n_cand, seed * 1000 + (t - n_init) + 30)
                hg_sob = l0_surr.predict(sob_screen)
                pf_sob = np.ones(len(sob_screen), dtype=np.float64)
                viol_sob = np.zeros(len(sob_screen), dtype=np.float64)
                for j_pos in range(m_exp):
                    mg, _, pfj = gated_gs[j_pos].predict_moments_and_pfeas(
                        sob_screen, Z_test=None, h_test=hg_sob[:, j_pos]
                    )
                    pf_sob *= pfj
                    viol_sob += np.maximum(mg, 0.0)
                if has_cheap_g3:
                    g3_sob = eval_cheap_stochnet_g3(benchmark, sob_screen)
                    pf_sob *= (g3_sob <= 0.0).astype(np.float64)
                    viol_sob += np.maximum(g3_sob, 0.0)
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
            hg_cand = l0_surr.predict(X_cand)
            f_draw = sample_gp_joint(gp_f, X_cand, f_ts_rng, n_samples=1)[0]
            G_exp_cols: List[np.ndarray] = []
            for j_pos in range(m_exp):
                gm = gated_gs[j_pos]
                w0 = float(gm.weights[0])
                w2 = float(gm.weights[2])
                u_mix = float(mix_rng.random())
                g_rng = _decision_rng(seed, 4, t, j_pos)
                if u_mix < w0 or gm.m2_cokrig is None or w2 <= 0.0:
                    assert gm.m0_ambient is not None
                    g_col = sample_gp_joint(gm.m0_ambient, X_cand, g_rng, n_samples=1)[0]
                else:
                    g_col = sample_gp_joint(gm.m2_cokrig, X_cand, g_rng, h_test=hg_cand[:, j_pos], n_samples=1)[0]
                G_exp_cols.append(g_col)
            G_draws = _assemble_full_G_draws(benchmark, X_cand, exp_cons, np.column_stack(G_exp_cols), has_cheap_g3)
            pick = _select_scbo_ts_index(f_draw, G_draws)
            x_next = X_cand[pick : pick + 1].copy()

        else:
            # All PreqBank-* arms & PreqBank-NullFamily0 share the EXACT SAME proposal/TR recipe!
            Z_hi_f, hr_hi_f, hk_hi_f, hl_hi_f = _source_features(X_hi)
            fitted_experts: List[Dict[str, Any]] = []
            saas_ls_list: List[np.ndarray] = []
            for j_pos, orig_j in enumerate(exp_cons):
                exp_dict: Dict[str, Any] = {}
                for nm in bank_experts:
                    mdl = _fit_bank_expert(
                        nm,
                        X_hi,
                        G_hi[:, orig_j],
                        Z_hi_f,
                        (hr_hi_f[:, j_pos] if hr_hi_f is not None else None),
                        (hk_hi_f[:, j_pos] if hk_hi_f is not None else None),
                        (hl_hi_f[:, j_pos] if hl_hi_f is not None else None),
                        max_iter=expert_max_iter,
                    )
                    exp_dict[nm] = mdl
                fitted_experts.append(exp_dict)
                saas_ls_list.append(exp_dict["E0_RegAmbientSAAS"].lengthscales)

            anchor = _best_anchor_from_highfi(X_hi, f_hi, G_hi)
            ls_ref = gp_f.lengthscales if has_feas else np.mean(saas_ls_list, axis=0)
            X_cand = _generate_tr_candidates(anchor, tr.length, ls_ref, n_cand, tr_rng)
            Z_c, hr_c, hk_c, hl_c = _source_features(X_cand)

            f_draw = sample_gp_joint(gp_f, X_cand, f_ts_rng, n_samples=1)[0]
            G_exp_cols = []
            for j_pos in range(m_exp):
                w_j = trackers[j_pos].weights
                k_sel = int(mix_rng.choice(len(bank_experts), p=w_j))
                nm_sel = bank_experts[k_sel]
                g_rng = _decision_rng(seed, 4, t, j_pos)
                g_col = _sample_bank_expert_joint(
                    nm_sel,
                    fitted_experts[j_pos][nm_sel],
                    X_cand,
                    Z_c,
                    (hr_c[:, j_pos] if hr_c is not None else None),
                    (hk_c[:, j_pos] if hk_c is not None else None),
                    (hl_c[:, j_pos] if hl_c is not None else None),
                    g_rng,
                )
                G_exp_cols.append(g_col)

            G_draws = _assemble_full_G_draws(benchmark, X_cand, exp_cons, np.column_stack(G_exp_cols), has_cheap_g3)
            pick = _select_scbo_ts_index(f_draw, G_draws)
            x_next = X_cand[pick : pick + 1].copy()

            # STRICT PRE-OBSERVATION PREDICTIONS at x_next BEFORE querying high-fi oracle!
            Z_nx, hr_nx, hk_nx, hl_nx = _source_features(x_next)
            pre_mu: List[List[float]] = []
            pre_var: List[List[float]] = []
            w_before_all = [trackers[j_pos].weights.tolist() for j_pos in range(m_exp)]
            for j_pos in range(m_exp):
                mus_j, vars_j = [], []
                for nm in bank_experts:
                    mu_nx, var_nx = _predict_bank_expert_obs(
                        nm,
                        fitted_experts[j_pos][nm],
                        x_next,
                        Z_nx,
                        (hr_nx[:, j_pos] if hr_nx is not None else None),
                        (hk_nx[:, j_pos] if hk_nx is not None else None),
                        (hl_nx[:, j_pos] if hl_nx is not None else None),
                    )
                    mus_j.append(float(mu_nx[0]))
                    vars_j.append(float(var_nx[0]))
                pre_mu.append(mus_j)
                pre_var.append(vars_j)
            pred_ts_step = float(time.perf_counter() - t0)

        # Query high-fi oracle at x_next strictly AFTER pre-observation forecast & monotonic timestamp
        f_new, G_new = high_meter.eval_highfi(x_next)
        obs_ts_step = float(time.perf_counter() - t0)
        wall_sec_by_hf_step.append(obs_ts_step)
        X_hi = np.vstack([X_hi, x_next])
        f_hi = np.concatenate([f_hi, f_new])
        G_hi = np.vstack([G_hi, G_new])
        tr.update(float(f_new[0]), G_new[0])

        # Post-observation Student-t5 prequential update using SAVED pre-observation predictions
        if is_bank_arm:
            step_lp = []
            w_after_all = []
            for j_pos, orig_j in enumerate(exp_cons):
                y_obs = G_new[0:1, orig_j]
                lps_j = [
                    float(
                        student_t_log_predictive_density(
                            y_obs,
                            np.array([pre_mu[j_pos][k]], dtype=np.float64),
                            np.array([pre_var[j_pos][k]], dtype=np.float64),
                            df=PREQ_DF,
                        )[0]
                    )
                    for k in range(len(bank_experts))
                ]
                w_after, _ = trackers[j_pos].update(np.asarray(lps_j, dtype=np.float64))
                step_lp.append(lps_j)
                w_after_all.append(w_after.tolist())
            preq_step_receipts.append(
                {
                    "t": int(t),
                    "hf_call_1based": int(t + 1),
                    "n_train_hf": int(t),
                    "prefix_version": int(active_prefix_version),
                    "model_version": f"prefix_{int(active_prefix_version)}__hf_{int(t)}",
                    "pred_ts_monotonic": float(pred_ts_step),
                    "obs_ts_monotonic": float(obs_ts_step),
                    "pred_before_obs": bool(pred_ts_step <= obs_ts_step),
                    "mu": pre_mu,
                    "var_obs": pre_var,
                    "lp_t5": step_lp,
                    "weights_before": w_before_all,
                    "weights_after": w_after_all,
                }
            )

            # HF15 Single Purchase Checkpoint strictly for PreqBank-Adaptive100to600 (after 1-based HF call 15 -> t == 14)
            if arm_name == "PreqBank-Adaptive100to600" and (t + 1) == HF15_CHECKPOINT:
                s15_val, per_con_dll = compute_hf15_s15_from_receipts(preq_step_receipts, bank_experts, m_exp)
                commit = bool(s15_val >= HF15_COMMIT_THRESHOLD)
                hf15_purchase_record = {
                    "checkpoint_hf_call": int(HF15_CHECKPOINT),
                    "S15": float(s15_val),
                    "threshold": float(HF15_COMMIT_THRESHOLD),
                    "committed": commit,
                    "per_con_dll": per_con_dll,
                    "post_commit_reset": False,
                }
                if commit:
                    t_lf2 = time.perf_counter()
                    X_low_600, _, G_low_600_exp = low_adapter.eval_slice(100, 600, after_hf_call=HF15_CHECKPOINT)
                    lowfi_x_sha = hash_array(X_low_600)
                    lowfi_g_exp_sha = hash_array(G_low_600_exp)
                    low_bundle = _fit_lowfi_learners(
                        X_low_600, G_low_600_exp, seed=seed, fit_l15=True, l15_epochs=l15_epochs
                    )
                    active_prefix_version = 600
                    wall_lowfi_fit += float(time.perf_counter() - t_lf2)
                    # Reduce remaining HF budget to exact equal-total-cost floor(B - 600/r) = 40
                    new_max_hi = int(math.floor(budget_B - 600.0 / cost_ratio))
                    high_meter.set_max_high_calls(new_max_hi)
                    # NO RESET: trackers, cumulative scores, weights, null_tracker, tr, incumbent, RNG untouched!

        t += 1

    # 5. Summarize metrics & Theorem B verification from exact raw receipts
    utility_summary = compute_cost_integrated_utility(
        f_hi, G_hi, low_adapter.purchase_events, budget_B=float(budget_B), f_ref=f_ref, f_good=f_good
    )

    theorem_b_summary: Optional[Dict[str, Any]] = None
    if is_bank_arm:
        regrets_null_mix = [
            float((-tr_j.cum_mixture_loglik) - (-tr_j.cum_null_mixture_loglik)) for tr_j in trackers
        ]
        bound_null_mix = float(math.log(1.0 / trackers[0].null_prior_mass))
        theorem_b_summary = {
            "expert_names": list(bank_experts),
            "priors": [float(p) for p in bank_priors],
            "null_indices": list(bank_null_indices),
            "null_prior_mass": float(trackers[0].null_prior_mass),
            "per_con_bound_null_mix": bound_null_mix,
            "per_con_regret_vs_null_mix": regrets_null_mix,
            "sum_regret_vs_null_mix": float(sum(regrets_null_mix)),
            "sum_bound_null_mix": float(m_exp * bound_null_mix),
            "all_hold": all(r <= bound_null_mix + 1e-9 for r in regrets_null_mix),
            "final_weights": [tr_j.weights.tolist() for tr_j in trackers],
            "final_non_null_mass": [float(tr_j.non_null_mass) for tr_j in trackers],
        }

    wall_total = float(time.perf_counter() - t0)
    return {
        "arm_name": arm_name,
        "domain": benchmark.name,
        "regime": benchmark.regime,
        "seed": int(seed),
        "budget_B": int(budget_B),
        "cost_ratio": int(cost_ratio),
        "f_ref": float(f_ref),
        "f_good": float(f_good),
        "expensive_con_indices": exp_cons,
        "has_cheap_g3": has_cheap_g3,
        "n_init": int(n_init),
        "n_cand": int(n_cand),
        "corridor_gradients": False,
        "wall_sec_total": wall_total,
        "wall_sec_lowfi_fit": float(wall_lowfi_fit),
        "wall_sec_by_hf_step": wall_sec_by_hf_step,
        "lowfi_x_sha": lowfi_x_sha,
        "lowfi_g_exp_sha": lowfi_g_exp_sha,
        "lowfi_x_sha_prefix100": lowfi_x_sha_prefix100,
        "lowfi_g_exp_sha_prefix100": lowfi_g_exp_sha_prefix100,
        "utility_summary": utility_summary,
        "hf15_purchase_record": hf15_purchase_record,
        "theorem_b_summary": theorem_b_summary,
        "raw_receipt": {
            "X_hi": X_hi.tolist(),
            "f_hi": f_hi.tolist(),
            "G_hi": G_hi.tolist(),
            "purchase_events": low_adapter.purchase_events,
            "preq_expert_names": list(bank_experts),
            "preq_priors": [float(p) for p in bank_priors],
            "preq_null_indices": list(bank_null_indices),
            "preq_step_receipts": preq_step_receipts,
            "layer0_weights_hist": layer0_weights_hist,
        },
    }
