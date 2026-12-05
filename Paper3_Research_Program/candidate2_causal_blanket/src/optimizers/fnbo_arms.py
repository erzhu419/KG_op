"""Four Fair Paired Optimizer Arms under a Shared SCBO Controller (`Safe-CB-FNSCBO`).

Arms (all receiving identical `B=50`, `n_init=15`, identical cheap-feasible `X_init`,
identical `g_cheap(x) <= 0` candidate filter, `n_cand=384`, and `sample_exact_psd`):
  1. `SAAS-MAP-SCBO`: black-box `SAASMatern52GP` on `(f_obj, g_exp[0..2])` over full `x`.
  2. `Composite-Global-SAAS`: fairness control fitting independent `SAASMatern52GP` over full `x`
     to each node state `y_v` and composing `(f_tilde, g_tilde) = Phi(X_cand, Y_tilde)`.
  3. `Naive-FN-SCBO`: rigid declared-graph Function-Network SCBO fitting `ExactMatern52GP` on
     `Local-Blanket` per node in topological order (no misspecification shield).
  4. `Safe-CB-FNSCBO`: per-node causal-blanket prequential bank (`Local`, `Expanded`,
     `Full-Ambient SAAS`) sampling `k_v ~ Categorical(w_{v,t})` in topological order.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.benchmarks.network_benchmarks import (
    NetworkSimulationBenchmark,
    sobol_cheap_feasible_points,
    sobol_unit_points,
)
from src.models.causal_blanket_gp import (
    CausalParentScaler,
    ExactMatern52GP,
    PerNodeSafeBlanketBank,
    SAASMatern52GP,
    sample_gp_joint,
)

C2_ARMS: Tuple[str, ...] = (
    "SAAS-MAP-SCBO",
    "Composite-Global-SAAS",
    "Naive-FN-SCBO",
    "Safe-CB-FNSCBO",
)

DEFAULT_BUDGET_B: int = 50
DEFAULT_N_INIT: int = 15
DEFAULT_T_WARM: int = 10
DEFAULT_N_CAND: int = 384
LOCAL_GP_MAX_ITER: int = 55
SAAS_GP_MAX_ITER: int = 45


def compute_array_sha256(arr: np.ndarray) -> str:
    """Exact SHA-256 hex digest of contiguous float64 bytes."""
    contig = np.ascontiguousarray(arr, dtype=np.float64)
    return hashlib.sha256(contig.tobytes()).hexdigest()


def _make_step_rng(seed: int, purpose: int, step_idx: int) -> np.random.Generator:
    key = (int(seed) * 1_000_003 + int(step_idx) * 1009 + int(purpose) * 97 + 17) & 0xFFFFFFFFFFFFFFFF
    return np.random.default_rng(key)


def generate_paired_cheap_feasible_init(
    benchmark: NetworkSimulationBenchmark,
    n_init: int,
    seed: int,
) -> np.ndarray:
    """Deterministic paired initial design satisfying `g_cheap(x) <= 0` bit-identically across arms."""
    return sobol_cheap_feasible_points(benchmark, int(n_init), seed=int(seed) * 2027 + 31)


@dataclass
class _SCBOTrustRegionMax:
    """SCBO trust-region controller for constrained MAXIMIZATION of `f_obj`."""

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

    def initialize_from_batch(self, f_init: np.ndarray, G_all_init: np.ndarray) -> None:
        self.f_scale = max(0.25, float(np.std(f_init)))
        feas = np.all(G_all_init <= 0.0, axis=1)
        if np.any(feas):
            self.best_feas_val = float(np.max(f_init[feas]))
        viols = np.sum(np.maximum(G_all_init, 0.0), axis=1)
        self.best_min_viol = float(np.min(viols))

    def update(self, f_new: float, g_all_new: np.ndarray) -> None:
        viol = float(np.sum(np.maximum(g_all_new, 0.0)))
        is_feas = bool(np.max(g_all_new) <= 0.0)
        improved = False
        if is_feas:
            if self.best_feas_val is None or f_new > self.best_feas_val + 1e-4 * self.f_scale:
                self.best_feas_val = (
                    f_new if self.best_feas_val is None else max(self.best_feas_val, f_new)
                )
                improved = True
            else:
                self.best_feas_val = max(self.best_feas_val, f_new)
        elif self.best_feas_val is None:
            if math.isinf(self.best_min_viol) or viol < self.best_min_viol - 1e-4 * max(1.0, self.best_min_viol):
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


def _best_anchor_max(X_obs: np.ndarray, f_obs: np.ndarray, G_all_obs: np.ndarray) -> np.ndarray:
    feas = np.all(G_all_obs <= 0.0, axis=1)
    if np.any(feas):
        idx = np.where(feas)[0]
        return X_obs[int(idx[int(np.argmax(f_obs[idx]))])].copy()
    viol = np.sum(np.maximum(G_all_obs, 0.0), axis=1)
    return X_obs[int(np.argmin(viol))].copy()


def _generate_cheap_feasible_tr_candidates(
    benchmark: NetworkSimulationBenchmark,
    anchor: np.ndarray,
    length: float,
    n_cand: int,
    tr_rng: np.random.Generator,
) -> np.ndarray:
    """Generate `n_cand` trust-region candidates strictly satisfying `g_cheap(x) <= 0`."""
    d = len(anchor)
    lb = np.clip(anchor - 0.5 * length, 0.0, 1.0)
    ub = np.clip(anchor + 0.5 * length, 0.0, 1.0)
    prob_pert = min(20.0 / float(d), 1.0)

    accepted: List[np.ndarray] = []
    n_acc = 0
    raw_pool: Optional[np.ndarray] = None
    for _ in range(5):
        batch_n = max(n_cand * 2, 256)
        sob_seed = int(tr_rng.integers(0, 2 ** 31 - 1))
        U = sobol_unit_points(d, batch_n, sob_seed)
        pert = lb[None, :] + (ub - lb)[None, :] * U
        mask = tr_rng.random((batch_n, d)) < prob_pert
        empty_rows = ~np.any(mask, axis=1)
        if np.any(empty_rows):
            cols = tr_rng.integers(0, d, size=int(np.sum(empty_rows)))
            mask[empty_rows, cols] = True
        cands = np.repeat(anchor[None, :], batch_n, axis=0)
        cands[mask] = pert[mask]
        cands = np.clip(cands, 0.0, 1.0)
        if raw_pool is None:
            raw_pool = cands
        ok = cands[benchmark.eval_cheap_batch(cands)[:, 0] <= 0.0]
        if len(ok) > 0:
            accepted.append(ok)
            n_acc += len(ok)
        if n_acc >= n_cand:
            break

    if n_acc >= n_cand:
        return np.vstack(accepted)[:n_cand].copy()

    # Convex contraction fallback toward strictly interior cheap-feasible anchor `0.95 * anchor`
    assert raw_pool is not None
    need = n_cand - n_acc
    safe_base = 0.95 * anchor
    rem = raw_pool[:need].copy()
    lo = np.zeros(need, dtype=np.float64)
    hi = np.ones(need, dtype=np.float64)
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        pts = safe_base[None, :] + mid[:, None] * (rem - safe_base[None, :])
        feas = benchmark.eval_cheap_batch(pts)[:, 0] <= 0.0
        lo = np.where(feas, mid, lo)
        hi = np.where(feas, hi, mid)
    fallback = np.clip(safe_base[None, :] + lo[:, None] * (rem - safe_base[None, :]), 0.0, 1.0)
    parts = accepted + [fallback]
    out = np.vstack(parts)[:n_cand].copy()
    assert np.all(benchmark.eval_cheap_batch(out)[:, 0] <= 1e-12)
    return out


def _select_scbo_ts_max(f_tilde: np.ndarray, G_exp_tilde: np.ndarray, G_cheap: np.ndarray) -> int:
    feas = np.all(G_exp_tilde <= 0.0, axis=1) & np.all(G_cheap <= 0.0, axis=1)
    if np.any(feas):
        idx = np.where(feas)[0]
        return int(idx[int(np.argmax(f_tilde[idx]))])
    viol = np.sum(np.maximum(G_exp_tilde, 0.0), axis=1) + np.sum(np.maximum(G_cheap, 0.0), axis=1)
    return int(np.argmin(viol))


def compute_trajectory_metrics(
    f_obj: np.ndarray,
    g_exp: np.ndarray,
    g_cheap: np.ndarray,
    *,
    f_ref_low: float,
    f_ref_high: float,
) -> Dict[str, Any]:
    """Compute exact anytime feasible utility `A` and feasibility diagnostics from raw arrays."""
    f_arr = np.asarray(f_obj, dtype=np.float64).ravel()
    ge_arr = np.atleast_2d(np.asarray(g_exp, dtype=np.float64))
    gc_arr = np.atleast_2d(np.asarray(g_cheap, dtype=np.float64))
    n = len(f_arr)
    denom = float(f_ref_high) - float(f_ref_low)
    if n == 0 or denom <= 0.0:
        raise ValueError("Invalid trajectory length or reference utility anchors")

    feas_flags = np.all(ge_arr <= 0.0, axis=1) & np.all(gc_arr <= 0.0, axis=1)
    u_curve = np.zeros(n, dtype=np.float64)
    best_feas_curve: List[Optional[float]] = []
    cur_best: Optional[float] = None
    first_feas_eval: Optional[int] = None

    for i in range(n):
        if bool(feas_flags[i]):
            fi = float(f_arr[i])
            if first_feas_eval is None:
                first_feas_eval = i + 1
            cur_best = fi if cur_best is None else max(cur_best, fi)
        best_feas_curve.append(cur_best)
        if cur_best is not None:
            u_curve[i] = float(np.clip((cur_best - float(f_ref_low)) / denom, 0.0, 1.0))

    G_all = np.hstack([ge_arr, gc_arr])
    min_viol = float(np.min(np.sum(np.maximum(G_all, 0.0), axis=1)))
    return {
        "A": float(np.mean(u_curve)),
        "final_feas_utility": float(u_curve[-1]),
        "feasible_rate": float(np.mean(feas_flags.astype(np.float64))),
        "ever_feasible": bool(cur_best is not None),
        "first_feas_eval": first_feas_eval,
        "first_feas_eval_censored": int(first_feas_eval if first_feas_eval is not None else n + 1),
        "best_feas_obj": cur_best,
        "min_total_violation": min_viol,
        "anytime_feas_utility": u_curve.tolist(),
        "feasible_flags": [bool(v) for v in feas_flags],
    }


def run_c2_arm(
    arm_name: str,
    benchmark: NetworkSimulationBenchmark,
    seed: int,
    *,
    budget_B: int = DEFAULT_BUDGET_B,
    n_init: int = DEFAULT_N_INIT,
    t_warm: int = DEFAULT_T_WARM,
    n_cand: int = DEFAULT_N_CAND,
) -> Dict[str, Any]:
    """Execute one Candidate 2 arm on `benchmark` with full raw audit receipts."""
    if arm_name not in C2_ARMS:
        raise ValueError(f"Unsupported arm_name={arm_name!r}; expected one of {C2_ARMS}")
    B = int(budget_B)
    n0 = int(n_init)
    tw = int(t_warm)
    if n0 < 4 or B < n0 or tw < 3 or tw >= n0:
        raise ValueError(f"Invalid budget configuration: B={B}, n_init={n0}, t_warm={tw}")

    t_start = time.perf_counter()
    spec = benchmark.graph_spec
    M = spec.n_nodes

    X_init = generate_paired_cheap_feasible_init(benchmark, n0, seed)
    x_init_sha = compute_array_sha256(X_init)
    f_obs, ge_obs, gc_obs, Y_obs = benchmark.evaluate_batch(X_init)
    X_obs = X_init.copy()

    tr = _SCBOTrustRegionMax(dim=benchmark.dim)
    tr.initialize_from_batch(f_obs, np.hstack([ge_obs, gc_obs]))

    bank: Optional[PerNodeSafeBlanketBank] = None
    chosen_experts_history: List[List[int]] = []
    if arm_name == "Safe-CB-FNSCBO":
        bank = PerNodeSafeBlanketBank(
            spec,
            t_warm=tw,
            df=5.0,
            local_max_iter=LOCAL_GP_MAX_ITER,
            saas_max_iter=SAAS_GP_MAX_ITER,
        )
        bank.warmup_causal_init(X_obs, Y_obs)

    for t in range(n0, B):
        G_all_obs = np.hstack([ge_obs, gc_obs])
        anchor = _best_anchor_max(X_obs, f_obs, G_all_obs)
        tr_rng = _make_step_rng(seed, purpose=1, step_idx=t)
        ts_rng = _make_step_rng(seed, purpose=2, step_idx=t)
        mix_rng = _make_step_rng(seed, purpose=3, step_idx=t)

        X_cand = _generate_cheap_feasible_tr_candidates(benchmark, anchor, tr.length, n_cand, tr_rng)
        gc_cand = benchmark.eval_cheap_batch(X_cand)

        if arm_name == "SAAS-MAP-SCBO":
            gp_f = SAASMatern52GP(max_iter=SAAS_GP_MAX_ITER).fit(X_obs, f_obs)
            gp_gs = [SAASMatern52GP(max_iter=SAAS_GP_MAX_ITER).fit(X_obs, ge_obs[:, j]) for j in range(3)]
            f_tilde = sample_gp_joint(gp_f, X_cand, ts_rng, n_samples=1)[0]
            ge_tilde = np.column_stack([sample_gp_joint(g, X_cand, ts_rng, n_samples=1)[0] for g in gp_gs])

        elif arm_name == "Composite-Global-SAAS":
            Y_tilde = np.zeros((len(X_cand), M), dtype=np.float64)
            for v in spec.topo_order:
                gp_v = SAASMatern52GP(max_iter=SAAS_GP_MAX_ITER).fit(X_obs, Y_obs[:, v])
                Y_tilde[:, v] = sample_gp_joint(gp_v, X_cand, ts_rng, n_samples=1)[0]
            f_tilde, ge_tilde = benchmark.eval_phi_batch(X_cand, Y_tilde)

        elif arm_name == "Naive-FN-SCBO":
            Y_tilde = np.zeros((len(X_cand), M), dtype=np.float64)
            for v in spec.topo_order:
                sc_l = CausalParentScaler(spec.local_parent_nodes[v]).fit(Y_obs)
                Z_tr = np.hstack([X_obs[:, spec.local_x_idx[v]], sc_l.transform(Y_obs)])
                gp_v = ExactMatern52GP(ard=True, max_iter=LOCAL_GP_MAX_ITER).fit(Z_tr, Y_obs[:, v])
                Z_cand = np.hstack([X_cand[:, spec.local_x_idx[v]], sc_l.transform(Y_tilde)])
                Y_tilde[:, v] = sample_gp_joint(gp_v, Z_cand, ts_rng, n_samples=1)[0]
            f_tilde, ge_tilde = benchmark.eval_phi_batch(X_cand, Y_tilde)

        else:
            assert bank is not None
            bank.fit_current_step(X_obs, Y_obs)
            Y_tilde, chosen_k = bank.sample_forward_dag(X_cand, mix_rng=mix_rng, ts_rng=ts_rng)
            chosen_experts_history.append(chosen_k)
            f_tilde, ge_tilde = benchmark.eval_phi_batch(X_cand, Y_tilde)

        pick = _select_scbo_ts_max(f_tilde, ge_tilde, gc_cand)
        x_next = X_cand[pick : pick + 1].copy()
        f_new, ge_new, gc_new, y_new = benchmark.evaluate_batch(x_next)

        if bank is not None:
            bank.score_and_update_from_fitted(x_next[0], y_new[0], step_idx=t)

        X_obs = np.vstack([X_obs, x_next])
        f_obs = np.concatenate([f_obs, f_new])
        ge_obs = np.vstack([ge_obs, ge_new])
        gc_obs = np.vstack([gc_obs, gc_new])
        Y_obs = np.vstack([Y_obs, y_new])
        tr.update(float(f_new[0]), np.concatenate([ge_new[0], gc_new[0]]))

    wall_sec = float(time.perf_counter() - t_start)
    metrics = compute_trajectory_metrics(
        f_obs,
        ge_obs,
        gc_obs,
        f_ref_low=benchmark.f_ref_low,
        f_ref_high=benchmark.f_ref_high,
    )

    bank_info = bank.summary() if bank is not None else None
    return {
        "arm": arm_name,
        "domain": benchmark.domain,
        "regime": benchmark.regime,
        "seed": int(seed),
        "budget_B": B,
        "n_init": n0,
        "t_warm": tw,
        "n_cand": int(n_cand),
        "x_init_sha256": x_init_sha,
        "wall_sec": wall_sec,
        "A": metrics["A"],
        "final_feas_utility": metrics["final_feas_utility"],
        "feasible_rate": metrics["feasible_rate"],
        "ever_feasible": metrics["ever_feasible"],
        "first_feas_eval": metrics["first_feas_eval"],
        "first_feas_eval_censored": metrics["first_feas_eval_censored"],
        "best_feas_obj": metrics["best_feas_obj"],
        "min_total_violation": metrics["min_total_violation"],
        "theorem_b_hold_all_nodes": bank_info["theorem_b_hold_all_nodes"] if bank_info is not None else None,
        "theorem_b_slack": bank_info["theorem_b_slack"] if bank_info is not None else None,
        "per_node_final_weights": bank_info["per_node_final_weights"] if bank_info is not None else None,
        "chosen_experts_history": chosen_experts_history if bank is not None else None,
        "raw_receipt": {
            "X_obs": X_obs.tolist(),
            "f_obs": f_obs.tolist(),
            "g_exp_obs": ge_obs.tolist(),
            "g_cheap_obs": gc_obs.tolist(),
            "Y_obs": Y_obs.tolist(),
            "anytime_feas_utility": metrics["anytime_feas_utility"],
            "feasible_flags": metrics["feasible_flags"],
            "preq_step_receipts": bank.step_receipts if bank is not None else [],
        },
    }
