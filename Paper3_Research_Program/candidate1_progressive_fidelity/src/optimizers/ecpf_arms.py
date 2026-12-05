"""Five Fair Paired Optimizer Arms under Equal Replication Budget (`ECPF-SCBO`).

All 5 arms operate under identical:
  - Total scenario-replication budget `C_tot = 40,960` (`40 * R`, `R = 1,024`, `c_upfront = 0`)
  - Paired initial cheap-feasible Sobol design `X_init` (`n_init = 12`) & `"init"` scenario streams
  - Fresh per-candidate zero-leakage CRN scenario streams (`Mechanism A`, disjoint from `R_test = 10,000`)
  - `HetSAASMatern52GP` surrogate class, Half-Cauchy `tau` grid, bounds, and exact `s_r^2 / r` noise
  - Shared SCBO Thompson Sampling acquisition and batch-size schedule, trust-region controller
    (`n_cand = 384`), and cheap algebraic filter `g_cheap(x) <= 0`. The certified arms share the
    same analytical acquisition-margin reference and the uncertified arms use zero backoff.

Arms:
  1. `Full-R-SAAS-SCBO`: Standard empirical `R = 1,024` baseline (`40` designs, `g_hat <= 0`).
  2. `Certified-Full-R-SAAS-SCBO`: Evaluates every design at `R = 1,024` (`40` designs) and promotes
     incumbents using the exact same Berger IUT `HedgedBettingOneSidedTest` Certificate C as `ECPF-SCBO`
     (isolates pure progressive early-stopping + CRN paired-pruning lift).
  3. `Certified-Fixed-Low-r-Verify`: Spends `75%` of `C_tot` (`240` designs at fixed `r_0 = 128`),
     then verifies the top `10` candidates on fresh `R = 1,024` audit streams using
     the exact same Berger IUT `HedgedBettingOneSidedTest` Certificate C (isolates adaptive progressive
     ladder vs two-stage fixed-r screen + certified audit).
  4. `Uncertified-Progressive-SCBO`: Progressive ladder `(32, 64, 128, 256, 512, 1024)` using naive
     unadjusted Gaussian `z = 1.645` early stopping & promotion from `r >= 64` (exposes safety collapse).
  5. `ECPF-SCBO`: Progressive ladder `(32, 64, 128, 256, 512, 1024)` with `HedgedBettingOneSidedTest`,
     exact Hurwitz alpha-spending (`alpha_feas = 0.05`, `alpha_prune = 0.05`), Berger IUT promotion
     (Cert C), union-split infeasibility & unconditional post-Cert-A CRN paired pruning (Cert A & B),
     and zero-waste `HetSAASMatern52GP` fusion.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.benchmarks.stochastic_ops_benchmarks import (
    StochasticOpsBenchmark,
    sobol_cheap_feasible_points,
    sobol_unit_points,
)
from src.models.betting_cs_and_hetgp import (
    HedgedBettingOneSidedTest,
    HetSAASMatern52GP,
    hurwitz_alpha_spending_delta,
    sample_gp_joint,
)

C1_ARMS: Tuple[str, ...] = (
    "Full-R-SAAS-SCBO",
    "Certified-Full-R-SAAS-SCBO",
    "Certified-Fixed-Low-r-Verify",
    "Uncertified-Progressive-SCBO",
    "ECPF-SCBO",
)

PROGRESSIVE_RUNGS: Tuple[int, ...] = (32, 64, 128, 256, 512, 1024)
CHECKPOINT_FRACTIONS: Tuple[float, ...] = (0.25, 0.50, 0.75, 1.00)

DEFAULT_C_TOT: int = 40_960
DEFAULT_N_INIT: int = 12
DEFAULT_N_CAND: int = 384
DEFAULT_FIXED_R0: int = 128
DEFAULT_VERIFY_TOPK: int = 10
DEFAULT_ALPHA_FEAS: float = 0.05
DEFAULT_ALPHA_PRUNE: float = 0.05
NAIVE_Z_CRIT: float = 1.6448536269514722
HET_GP_MAX_ITER: int = 35


def compute_array_sha256(arr: np.ndarray) -> str:
    """Exact SHA-256 hex digest of contiguous float64 bytes."""
    contig = np.ascontiguousarray(arr, dtype=np.float64)
    return hashlib.sha256(contig.tobytes()).hexdigest()


def _make_step_rng(seed: int, arm_code: int, purpose: int, step_idx: int) -> np.random.Generator:
    ss = np.random.SeedSequence(
        [
            812_345_679,
            int(seed) & 0xFFFFFFFF,
            int(arm_code) & 0xFFFFFFFF,
            int(purpose) & 0xFFFFFFFF,
            int(step_idx) & 0xFFFFFFFF,
        ]
    )
    return np.random.Generator(np.random.PCG64(ss))


def generate_paired_cheap_feasible_init(
    benchmark: StochasticOpsBenchmark,
    n_init: int = DEFAULT_N_INIT,
    seed: int = 0,
) -> np.ndarray:
    """Deterministic paired initial design satisfying `g_cheap(x) <= 0` identically across arms."""
    return sobol_cheap_feasible_points(benchmark, int(n_init), seed=int(seed) * 2027 + 31)


def sample_mean_and_mean_var(samples: np.ndarray) -> Tuple[float, float]:
    """Return `(mean, sample_variance_of_mean)` with `ddof=1` and safe positive floor."""
    arr = np.asarray(samples, dtype=np.float64).ravel()
    r = len(arr)
    if r == 0:
        raise ValueError("Cannot compute sample moments of empty array")
    mu = float(np.mean(arr))
    if r == 1:
        return mu, 1.0
    s2 = float(np.var(arr, ddof=1))
    return mu, max(s2 / float(r), 1e-10)


@dataclass
class _SCBOTrustRegionMax:
    """Batch-compatible SCBO trust-region controller for constrained maximization."""

    dim: int
    length: float = 0.5
    length_min: float = 0.5 ** 6
    length_max: float = 1.0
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

    def register_batch_outcome(self, improved: bool) -> None:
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
                self.length = 0.5

    def update_empirical_batch(self, f_batch: np.ndarray, G_all_batch: np.ndarray) -> None:
        improved = False
        for i in range(len(f_batch)):
            f_new = float(f_batch[i])
            g_vec = G_all_batch[i]
            viol = float(np.sum(np.maximum(g_vec, 0.0)))
            is_feas = bool(np.max(g_vec) <= 0.0)
            if is_feas:
                if self.best_feas_val is None or f_new > self.best_feas_val + 1e-4 * self.f_scale:
                    self.best_feas_val = f_new if self.best_feas_val is None else max(self.best_feas_val, f_new)
                    improved = True
                else:
                    self.best_feas_val = max(self.best_feas_val, f_new)
            elif self.best_feas_val is None:
                if math.isinf(self.best_min_viol) or viol < self.best_min_viol - 1e-4 * max(1.0, self.best_min_viol):
                    self.best_min_viol = viol
                    improved = True
        self.register_batch_outcome(improved)


def _best_empirical_index(f_obs: np.ndarray, G_all_obs: np.ndarray) -> Tuple[int, bool]:
    """Return `(best_idx, is_empirically_feasible)`."""
    feas = np.all(G_all_obs <= 0.0, axis=1)
    if np.any(feas):
        idx = np.where(feas)[0]
        return int(idx[int(np.argmax(f_obs[idx]))]), True
    viol = np.sum(np.maximum(G_all_obs, 0.0), axis=1)
    return int(np.argmin(viol)), False


def _generate_cheap_feasible_tr_candidates(
    benchmark: StochasticOpsBenchmark,
    anchor: np.ndarray,
    length: float,
    n_cand: int,
    tr_rng: np.random.Generator,
) -> np.ndarray:
    """Generate `n_cand` trust-region candidates strictly satisfying `g_cheap(x) <= 0`."""
    d = len(anchor)
    lb = np.clip(anchor - 0.5 * length, 0.0, 1.0)
    ub = np.clip(anchor + 0.5 * length, 0.0, 1.0)
    prob_pert = min(16.0 / float(d), 1.0)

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

    assert raw_pool is not None
    need = n_cand - n_acc
    safe_base = 0.95 * anchor
    safe_base[-2:] = anchor[-2:]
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
    out = np.vstack(accepted + [fallback])[:n_cand].copy()
    assert np.all(benchmark.eval_cheap_batch(out)[:, 0] <= 1e-12)
    return out


MAX_GP_TRAIN_POINTS: int = 256


def _select_gp_training_subset(
    X_obs: np.ndarray,
    f_var: np.ndarray,
    anchor: np.ndarray,
    max_pts: int = MAX_GP_TRAIN_POINTS,
) -> np.ndarray:
    """Deterministic precision-and-locality subset when `len(X_obs) > max_pts` (bounds O(N^3) GP cost)."""
    n = len(X_obs)
    if n <= max_pts:
        return np.arange(n, dtype=np.int64)
    dists = np.linalg.norm(X_obs - anchor[None, :], axis=1)
    # Retain top 96 highest-precision points + closest trust-region points to anchor
    n_prec = min(96, max_pts // 2)
    prec_idx = np.argsort(f_var)[:n_prec]
    rem_mask = np.ones(n, dtype=bool)
    rem_mask[prec_idx] = False
    rem_idx = np.where(rem_mask)[0]
    near_idx = rem_idx[np.argsort(dists[rem_idx])[: (max_pts - n_prec)]]
    return np.sort(np.concatenate([prec_idx, near_idx]))


def _analytical_cert_margins(
    g_var_arr: np.ndarray,
    reps_arr: Sequence[int],
    full_R: int,
    alpha_feas: float,
) -> Tuple[float, float]:
    """Shared analytical interior margin with nominal reference `delta_1(alpha_feas)`."""
    delta_ref = hurwitz_alpha_spending_delta(1, alpha_feas)
    r_col = np.maximum(np.asarray(reps_arr, dtype=np.float64).ravel(), 1.0)[:, None]
    scen_sd = np.sqrt(np.maximum(np.asarray(g_var_arr, dtype=np.float64) * r_col, 0.0))
    med_sd = np.median(scen_sd, axis=0)
    scale = math.sqrt(-2.0 * math.log(delta_ref) / float(full_R))
    return (float(med_sd[0] * scale), float(med_sd[1] * scale))


def _propose_hetgp_ts_batch(
    X_obs: np.ndarray,
    f_mean: np.ndarray,
    f_var: np.ndarray,
    g_mean: np.ndarray,
    g_var: np.ndarray,
    X_cand: np.ndarray,
    gc_cand: np.ndarray,
    ts_rng: np.random.Generator,
    batch_q: int,
    anchor: Optional[np.ndarray] = None,
    feas_margins: Tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Fit 3 `HetSAASMatern52GP` models and select `batch_q` distinct SCBO TS proposals."""
    if anchor is not None and len(X_obs) > MAX_GP_TRAIN_POINTS:
        sub = _select_gp_training_subset(X_obs, f_var, anchor, MAX_GP_TRAIN_POINTS)
        X_tr, fm_tr, fv_tr, gm_tr, gv_tr = X_obs[sub], f_mean[sub], f_var[sub], g_mean[sub], g_var[sub]
    else:
        X_tr, fm_tr, fv_tr, gm_tr, gv_tr = X_obs, f_mean, f_var, g_mean, g_var
    n_iter = HET_GP_MAX_ITER if len(X_tr) <= 160 else 25
    gp_f = HetSAASMatern52GP(max_iter=n_iter).fit(X_tr, fm_tr, obs_vars=fv_tr)
    gp_g0 = HetSAASMatern52GP(max_iter=n_iter).fit(X_tr, gm_tr[:, 0], obs_vars=gv_tr[:, 0])
    gp_g1 = HetSAASMatern52GP(max_iter=n_iter).fit(X_tr, gm_tr[:, 1], obs_vars=gv_tr[:, 1])

    q = max(1, min(int(batch_q), len(X_cand)))
    f_draws = sample_gp_joint(gp_f, X_cand, ts_rng, n_samples=q)
    g0_draws = sample_gp_joint(gp_g0, X_cand, ts_rng, n_samples=q)
    g1_draws = sample_gp_joint(gp_g1, X_cand, ts_rng, n_samples=q)

    chosen: List[int] = []
    used = np.zeros(len(X_cand), dtype=bool)
    gc_ok = gc_cand[:, 0] <= 0.0
    thr0 = -abs(float(feas_margins[0]))
    thr1 = -abs(float(feas_margins[1]))
    for b in range(q):
        feas = (g0_draws[b] <= thr0) & (g1_draws[b] <= thr1) & gc_ok & (~used)
        if np.any(feas):
            idx = np.where(feas)[0]
            pick = int(idx[int(np.argmax(f_draws[b, idx]))])
        else:
            viol = (
                np.maximum(g0_draws[b] - thr0, 0.0)
                + np.maximum(g1_draws[b] - thr1, 0.0)
                + np.maximum(gc_cand[:, 0], 0.0)
            )
            viol = np.where(used, float("inf"), viol)
            pick = int(np.argmin(viol))
        used[pick] = True
        chosen.append(pick)
    return X_cand[chosen].copy()


def _shared_batch_size(n_obs: int) -> int:
    if n_obs < 40:
        return 1
    if n_obs < 96:
        return 2
    if n_obs < 180:
        return 4
    if n_obs < 320:
        return 8
    return 16


def _next_candidate_batch(
    benchmark: StochasticOpsBenchmark,
    seed: int,
    arm_code: int,
    step: int,
    n_cand: int,
    anchor: np.ndarray,
    tr_length: float,
    X_obs: np.ndarray,
    f_mean: np.ndarray,
    f_var: np.ndarray,
    g_mean: np.ndarray,
    g_var: np.ndarray,
    feas_margins: Tuple[float, float],
    X_replay: Optional[np.ndarray],
) -> np.ndarray:
    n_obs = len(X_obs)
    q = _shared_batch_size(n_obs)
    if X_replay is not None:
        if n_obs >= len(X_replay):
            raise ValueError("X_obs ended before the evaluation state machine exhausted its screen budget")
        return X_replay[n_obs : n_obs + min(q, n_cand)]

    tr_rng = _make_step_rng(seed, arm_code=arm_code, purpose=1, step_idx=step)
    ts_rng = _make_step_rng(seed, arm_code=arm_code, purpose=2, step_idx=step)
    X_cand = _generate_cheap_feasible_tr_candidates(benchmark, anchor, tr_length, n_cand, tr_rng)
    gc_cand = benchmark.eval_cheap_batch(X_cand)
    return _propose_hetgp_ts_batch(
        X_obs, f_mean, f_var, g_mean, g_var, X_cand, gc_cand, ts_rng,
        batch_q=q, anchor=anchor, feas_margins=feas_margins,
    )


def _record_incumbent_event(
    events: List[Dict[str, Any]],
    compute_reps: int,
    x_inc: Optional[np.ndarray],
    claimed_certified: bool,
) -> None:
    x_list = (
        [float(v) for v in np.asarray(x_inc, dtype=np.float64).ravel()]
        if x_inc is not None
        else None
    )
    c_int = int(compute_reps)
    cert_b = bool(claimed_certified)
    if events:
        prev = events[-1]
        if prev["x"] == x_list and prev["claimed_certified"] == cert_b:
            return
        if prev["compute_reps"] == c_int:
            events[-1] = {"compute_reps": c_int, "x": x_list, "claimed_certified": cert_b}
            return
    events.append({"compute_reps": c_int, "x": x_list, "claimed_certified": cert_b})


def evaluate_incumbent_trajectory_on_ground_truth(
    benchmark: StochasticOpsBenchmark,
    incumbent_events: Sequence[Dict[str, Any]],
    C_tot: int,
) -> Dict[str, Any]:
    """Compute exact held-out `R_test = 10,000` anytime compute-AUC, checkpoints, and terminal metrics."""
    tot = int(C_tot)
    if tot <= 0 or not incumbent_events:
        raise ValueError("Require C_tot > 0 and non-empty incumbent_events")

    floor = float(benchmark.f_infeas_floor)
    non_null_idx = [i for i, ev in enumerate(incumbent_events) if ev["x"] is not None]
    if non_null_idx:
        X_ev = np.array([incumbent_events[i]["x"] for i in non_null_idx], dtype=np.float64)
        f_gt_sub, g_gt_sub, gc_gt_sub = benchmark.evaluate_ground_truth_batch(X_ev)
    else:
        f_gt_sub = np.empty(0, dtype=np.float64)
        g_gt_sub = np.empty((0, 2), dtype=np.float64)
        gc_gt_sub = np.empty(0, dtype=np.float64)
    sub_map = {orig_i: sub_i for sub_i, orig_i in enumerate(non_null_idx)}

    ev_evals: List[Dict[str, Any]] = []
    any_false_cert = False
    for idx, ev in enumerate(incumbent_events):
        c_rep = int(ev["compute_reps"])
        if c_rep < 0 or c_rep > tot:
            raise ValueError(f"Event compute_reps={c_rep} outside [0, {tot}]")
        if idx > 0 and c_rep <= int(incumbent_events[idx - 1]["compute_reps"]):
            raise ValueError("incumbent_events must have strictly increasing compute_reps")
        claimed = bool(ev["claimed_certified"])
        if ev["x"] is None:
            if claimed:
                raise ValueError("Null abstention incumbent cannot claim certification")
            ev_evals.append(
                {
                    "compute_reps": c_rep,
                    "has_incumbent": False,
                    "claimed_certified": False,
                    "f_true": floor,
                    "g_exp_true": [0.0, 0.0],
                    "g_cheap": 0.0,
                    "max_true_violation": 0.0,
                    "is_truly_feasible": False,
                    "true_feas_obj": floor,
                    "feas_margin_over_floor": 0.0,
                }
            )
            continue
        si = sub_map[idx]
        gv = g_gt_sub[si]
        gc = float(gc_gt_sub[si])
        is_feas = bool(np.all(gv <= 0.0) and gc <= 0.0)
        f_val = float(f_gt_sub[si])
        if claimed and not is_feas:
            any_false_cert = True
        ev_evals.append(
            {
                "compute_reps": c_rep,
                "has_incumbent": True,
                "claimed_certified": claimed,
                "f_true": f_val,
                "g_exp_true": [float(gv[0]), float(gv[1])],
                "g_cheap": gc,
                "max_true_violation": float(max(0.0, float(np.max(gv)), gc)),
                "is_truly_feasible": is_feas,
                "true_feas_obj": f_val if is_feas else floor,
                "feas_margin_over_floor": (f_val - floor) if is_feas else 0.0,
            }
        )

    area = float(ev_evals[0]["compute_reps"]) * floor
    area_margin = 0.0
    for idx, item in enumerate(ev_evals):
        c_start = int(item["compute_reps"])
        c_end = int(ev_evals[idx + 1]["compute_reps"]) if (idx + 1) < len(ev_evals) else tot
        span = float(c_end - c_start)
        area += span * float(item["true_feas_obj"])
        area_margin += span * float(item["feas_margin_over_floor"])
    anytime_auc = area / float(tot)
    anytime_margin_auc = area_margin / float(tot)

    checkpoints: List[Dict[str, Any]] = []
    for frac in CHECKPOINT_FRACTIONS:
        c_chk = int(round(frac * tot))
        active: Optional[Dict[str, Any]] = None
        for item in ev_evals:
            if int(item["compute_reps"]) <= c_chk:
                active = item
            else:
                break
        if active is None:
            checkpoints.append(
                {
                    "fraction": float(frac),
                    "compute_reps": c_chk,
                    "has_incumbent": False,
                    "claimed_certified": False,
                    "f_true": floor,
                    "g_exp_true": [0.0, 0.0],
                    "max_true_violation": 0.0,
                    "is_truly_feasible": False,
                    "true_feas_obj": floor,
                    "feas_margin_over_floor": 0.0,
                }
            )
        else:
            checkpoints.append(
                {
                    "fraction": float(frac),
                    "compute_reps": c_chk,
                    "has_incumbent": bool(active["has_incumbent"]),
                    "claimed_certified": bool(active["claimed_certified"]),
                    "f_true": float(active["f_true"]),
                    "g_exp_true": list(active["g_exp_true"]),
                    "max_true_violation": float(active["max_true_violation"]),
                    "is_truly_feasible": bool(active["is_truly_feasible"]),
                    "true_feas_obj": float(active["true_feas_obj"]),
                    "feas_margin_over_floor": float(active["feas_margin_over_floor"]),
                }
            )

    last = ev_evals[-1]
    return {
        "final_f_true": float(last["f_true"]),
        "final_g_exp_true": list(last["g_exp_true"]),
        "final_g_cheap": float(last["g_cheap"]),
        "final_max_true_violation": float(last["max_true_violation"]),
        "true_feasible_at_end": bool(last["is_truly_feasible"]),
        "claimed_certified_at_end": bool(last["claimed_certified"]),
        "false_certification_violation": bool(last["claimed_certified"] and not last["is_truly_feasible"]),
        "any_false_certification_in_trajectory": bool(any_false_cert),
        "final_true_feas_obj": float(last["true_feas_obj"]),
        "final_feas_margin_over_floor": float(last["feas_margin_over_floor"]),
        "anytime_true_feas_auc": float(anytime_auc),
        "anytime_feas_margin_auc": float(anytime_margin_auc),
        "checkpoints": checkpoints,
    }


def _check_betting_certified(
    benchmark: StochasticOpsBenchmark,
    x: np.ndarray,
    G_scen: np.ndarray,
    slot_t: int,
    alpha_feas: float,
) -> bool:
    """Berger IUT `HedgedBettingOneSidedTest` Certificate C shared across all certified arms."""
    delta_f = hurwitz_alpha_spending_delta(slot_t, alpha_feas)
    bounds = benchmark.tight_G_bounds(x)
    for j in range(2):
        t_c = HedgedBettingOneSidedTest(bounds[j][0], bounds[j][1], 0.0, null_direction="ge")
        t_c.update_batch(G_scen[:, j])
        if not t_c.rejects(delta_f):
            return False
    return True


def _run_full_r_arm(
    arm_name: str,
    benchmark: StochasticOpsBenchmark,
    seed: int,
    X_init: np.ndarray,
    *,
    C_tot: int,
    n_cand: int,
    alpha_feas: float,
    X_replay: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Execute `Full-R-SAAS-SCBO` (empirical) or `Certified-Full-R-SAAS-SCBO` (Berger IUT Cert C)."""
    certified_mode = arm_name == "Certified-Full-R-SAAS-SCBO"
    arm_code = 2 if certified_mode else 1
    R = benchmark.full_R
    n0 = len(X_init)
    X_list: List[np.ndarray] = []
    f_m_list: List[float] = []
    f_v_list: List[float] = []
    g_m_list: List[List[float]] = []
    g_v_list: List[List[float]] = []
    gc_list: List[List[float]] = []
    cand_records: List[Dict[str, Any]] = []
    events: List[Dict[str, Any]] = []

    reps_used = 0
    cand_idx = 0
    cert_inc_idx: Optional[int] = None

    def eval_one(x_pt: np.ndarray, s_kind: str) -> Tuple[bool, float, np.ndarray, float]:
        nonlocal reps_used, cand_idx, cert_inc_idx
        n_r = min(R, C_tot - reps_used)
        F_s, G_s, gc = benchmark.evaluate_candidate_stream(
            x_pt, seed=seed, stream_kind=s_kind, stream_idx=cand_idx, start_rep=0, end_rep=n_r, total_stream_reps=R
        )
        reps_used += n_r
        fm, fv = sample_mean_and_mean_var(F_s)
        g0m, g0v = sample_mean_and_mean_var(G_s[:, 0])
        g1m, g1v = sample_mean_and_mean_var(G_s[:, 1])
        emp_feas = bool(g0m <= 0.0 and g1m <= 0.0 and gc <= 0.0)
        bet_cert = _check_betting_certified(benchmark, x_pt, G_s, cand_idx + 1, alpha_feas) and (gc <= 0.0)

        X_list.append(x_pt.copy())
        f_m_list.append(fm)
        f_v_list.append(fv)
        g_m_list.append([g0m, g1m])
        g_v_list.append([g0v, g1v])
        gc_list.append([gc])

        promoted = False
        if certified_mode:
            if bet_cert and (cert_inc_idx is None or fm > f_m_list[cert_inc_idx]):
                cert_inc_idx = cand_idx
                promoted = True
            if cert_inc_idx is not None:
                _record_incumbent_event(events, reps_used, X_list[cert_inc_idx], True)
            else:
                _record_incumbent_event(events, reps_used, None, False)
            declared_cert_flag = bet_cert
        else:
            G_all = np.hstack([np.array(g_m_list, dtype=np.float64), np.array(gc_list, dtype=np.float64)])
            best_i, best_emp_feas = _best_empirical_index(np.array(f_m_list, dtype=np.float64), G_all)
            promoted = bool(best_i == cand_idx and best_emp_feas)
            if best_emp_feas:
                _record_incumbent_event(events, reps_used, X_list[best_i], True)
            else:
                _record_incumbent_event(events, reps_used, None, False)
            declared_cert_flag = emp_feas

        cand_records.append(
            {
                "cand_idx": cand_idx,
                "stream_kind": s_kind,
                "stream_idx": cand_idx,
                "reps_x": n_r,
                "reps_inc_paired": 0,
                "paired_inc_idx": None,
                "cum_reps_after": reps_used,
                "stop_reason": "full_R" if n_r == R else "budget_exhausted",
                "certified_feasible": bool(declared_cert_flag),
                "betting_certified_feasible": bool(bet_cert),
                "promoted_to_incumbent": bool(promoted),
            }
        )
        cand_idx += 1
        return promoted, fm, np.array([g0m, g1m], dtype=np.float64), gc

    for i in range(n0):
        if reps_used >= C_tot:
            break
        eval_one(X_init[i], "init")

    init_m = (
        _analytical_cert_margins(
            np.array(g_v_list, dtype=np.float64),
            [int(r["reps_x"]) for r in cand_records],
            R,
            alpha_feas,
        )
        if certified_mode
        else (0.0, 0.0)
    )
    tr = _SCBOTrustRegionMax(dim=benchmark.dim)
    G_init_all = np.hstack([np.array(g_m_list, dtype=np.float64) + np.array(init_m)[None, :], np.array(gc_list, dtype=np.float64)])
    tr.initialize_from_batch(np.array(f_m_list, dtype=np.float64), G_init_all)

    step = 0
    while reps_used < C_tot:
        X_arr = np.array(X_list, dtype=np.float64)
        fm_arr = np.array(f_m_list, dtype=np.float64)
        fv_arr = np.array(f_v_list, dtype=np.float64)
        gm_arr = np.array(g_m_list, dtype=np.float64)
        gv_arr = np.array(g_v_list, dtype=np.float64)
        gc_arr = np.array(gc_list, dtype=np.float64)
        acq_m = (
            _analytical_cert_margins(
                gv_arr, [int(r["reps_x"]) for r in cand_records], R, alpha_feas
            )
            if certified_mode
            else (0.0, 0.0)
        )
        if certified_mode and cert_inc_idx is not None:
            anchor = X_arr[cert_inc_idx].copy()
        else:
            best_i, _ = _best_empirical_index(fm_arr, np.hstack([gm_arr + np.array(acq_m)[None, :], gc_arr]))
            anchor = X_arr[best_i].copy()

        X_batch = _next_candidate_batch(
            benchmark, seed, arm_code, step, n_cand, anchor, tr.length,
            X_arr, fm_arr, fv_arr, gm_arr, gv_arr, acq_m, X_replay,
        )
        had_cert = certified_mode and (cert_inc_idx is not None)
        any_promoted = False
        f_b: List[float] = []
        g_b: List[List[float]] = []
        for row in X_batch:
            if reps_used >= C_tot:
                break
            prom, fm_new, gm_new, gc_new = eval_one(row, arm_name)
            any_promoted |= prom
            f_b.append(fm_new)
            g_b.append([gm_new[0] + acq_m[0], gm_new[1] + acq_m[1], gc_new])
        if had_cert:
            tr.register_batch_outcome(any_promoted)
        else:
            tr.update_empirical_batch(np.array(f_b, dtype=np.float64), np.array(g_b, dtype=np.float64))
        step += 1

    raw = {
        "X_obs": [x.tolist() for x in X_list],
        "f_mean_obs": f_m_list,
        "f_var_obs": f_v_list,
        "g_exp_mean_obs": g_m_list,
        "g_exp_var_obs": g_v_list,
        "g_cheap_obs": gc_list,
        "candidate_records": cand_records,
        "verify_records": [],
        "incumbent_events": events,
        "total_replications_used": reps_used,
    }
    return raw, events


def _run_certified_fixed_low_r_verify_arm(
    benchmark: StochasticOpsBenchmark,
    seed: int,
    X_init: np.ndarray,
    *,
    C_tot: int,
    n_cand: int,
    alpha_feas: float,
    r0: int = DEFAULT_FIXED_R0,
    top_k: int = DEFAULT_VERIFY_TOPK,
    X_replay: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """75% fixed `r_0 = 128` screen + 25% top-10 `R = 1,024` Berger IUT Betting-CS Cert C verification."""
    R = benchmark.full_R
    verify_budget = min(int(top_k) * R, C_tot // 4)
    screen_budget = C_tot - verify_budget
    n0 = len(X_init)

    X_list: List[np.ndarray] = []
    f_m_list: List[float] = []
    f_v_list: List[float] = []
    g_m_list: List[List[float]] = []
    g_v_list: List[List[float]] = []
    gc_list: List[List[float]] = []
    cand_records: List[Dict[str, Any]] = []
    verify_records: List[Dict[str, Any]] = []
    events: List[Dict[str, Any]] = []

    reps_used = 0
    cand_idx = 0

    def eval_screen(x_pt: np.ndarray, s_kind: str) -> Tuple[float, np.ndarray, float]:
        nonlocal reps_used, cand_idx
        n_r = min(int(r0), screen_budget - reps_used)
        F_s, G_s, gc = benchmark.evaluate_candidate_stream(
            x_pt, seed=seed, stream_kind=s_kind, stream_idx=cand_idx, start_rep=0, end_rep=n_r, total_stream_reps=R
        )
        reps_used += n_r
        fm, fv = sample_mean_and_mean_var(F_s)
        g0m, g0v = sample_mean_and_mean_var(G_s[:, 0])
        g1m, g1v = sample_mean_and_mean_var(G_s[:, 1])
        emp_feas = bool(g0m <= 0.0 and g1m <= 0.0 and gc <= 0.0)

        X_list.append(x_pt.copy())
        f_m_list.append(fm)
        f_v_list.append(fv)
        g_m_list.append([g0m, g1m])
        g_v_list.append([g0v, g1v])
        gc_list.append([gc])

        G_all = np.hstack([np.array(g_m_list, dtype=np.float64), np.array(gc_list, dtype=np.float64)])
        best_i, best_emp_feas = _best_empirical_index(np.array(f_m_list, dtype=np.float64), G_all)
        cand_records.append(
            {
                "cand_idx": cand_idx,
                "stream_kind": s_kind,
                "stream_idx": cand_idx,
                "reps_x": n_r,
                "reps_inc_paired": 0,
                "paired_inc_idx": None,
                "cum_reps_after": reps_used,
                "stop_reason": "fixed_r0" if n_r == int(r0) else "screen_budget_cap",
                "certified_feasible": False,
                "promoted_to_incumbent": bool(best_i == cand_idx and best_emp_feas),
            }
        )
        _record_incumbent_event(events, reps_used, None, False)
        cand_idx += 1
        return fm, np.array([g0m, g1m], dtype=np.float64), gc

    for i in range(n0):
        if reps_used >= screen_budget:
            break
        eval_screen(X_init[i], "init")

    init_m_fix = _analytical_cert_margins(
        np.array(g_v_list, dtype=np.float64),
        [int(r["reps_x"]) for r in cand_records],
        R,
        alpha_feas,
    )
    tr = _SCBOTrustRegionMax(dim=benchmark.dim)
    G_init_all = np.hstack([np.array(g_m_list, dtype=np.float64) + np.array(init_m_fix)[None, :], np.array(gc_list, dtype=np.float64)])
    tr.initialize_from_batch(np.array(f_m_list, dtype=np.float64), G_init_all)

    step = 0
    while reps_used < screen_budget:
        X_arr = np.array(X_list, dtype=np.float64)
        fm_arr = np.array(f_m_list, dtype=np.float64)
        fv_arr = np.array(f_v_list, dtype=np.float64)
        gm_arr = np.array(g_m_list, dtype=np.float64)
        gv_arr = np.array(g_v_list, dtype=np.float64)
        gc_arr = np.array(gc_list, dtype=np.float64)
        acq_m_fix = _analytical_cert_margins(
            gv_arr, [int(r["reps_x"]) for r in cand_records], R, alpha_feas
        )
        best_i, _ = _best_empirical_index(fm_arr, np.hstack([gm_arr + np.array(acq_m_fix)[None, :], gc_arr]))
        anchor = X_arr[best_i].copy()

        X_batch = _next_candidate_batch(
            benchmark, seed, 3, step, n_cand, anchor, tr.length,
            X_arr, fm_arr, fv_arr, gm_arr, gv_arr, acq_m_fix, X_replay,
        )
        f_b: List[float] = []
        g_b: List[List[float]] = []
        for row in X_batch:
            if reps_used >= screen_budget:
                break
            fm_n, gm_n, gc_n = eval_screen(row, "Certified-Fixed-Low-r-Verify")
            f_b.append(fm_n)
            g_b.append([float(gm_n[0]) + acq_m_fix[0], float(gm_n[1]) + acq_m_fix[1], gc_n])
        if f_b:
            tr.update_empirical_batch(np.array(f_b, dtype=np.float64), np.array(g_b, dtype=np.float64))
        step += 1

    # Phase 2: Select top-k certifiable finalists from Phase 1 and verify on fresh full-R streams via Berger IUT Cert C
    fm_all = np.array(f_m_list, dtype=np.float64)
    gm_all = np.array(g_m_list, dtype=np.float64)
    gv_all = np.array(g_v_list, dtype=np.float64)
    gc_all = np.array(gc_list, dtype=np.float64)
    rank_m = _analytical_cert_margins(
        gv_all, [int(r["reps_x"]) for r in cand_records], R, alpha_feas
    )
    G_tot = np.hstack([gm_all + np.array(rank_m)[None, :], gc_all])
    feas_idx = np.where(np.all(G_tot <= 0.0, axis=1))[0]
    infeas_idx = np.where(~np.all(G_tot <= 0.0, axis=1))[0]
    feas_sorted = feas_idx[np.argsort(-fm_all[feas_idx])] if len(feas_idx) > 0 else np.empty(0, dtype=np.int64)
    viols = np.sum(np.maximum(G_tot[infeas_idx], 0.0), axis=1)
    infeas_sorted = infeas_idx[np.argsort(viols)] if len(infeas_idx) > 0 else np.empty(0, dtype=np.int64)
    ranked_pool = np.concatenate([feas_sorted, infeas_sorted])

    best_cert_x: Optional[np.ndarray] = None
    best_cert_f = -float("inf")
    best_emp_ver_x: Optional[np.ndarray] = None
    best_emp_ver_f = -float("inf")
    best_fallback_x: Optional[np.ndarray] = None
    best_fallback_viol = float("inf")

    for audit_rank, src_idx_np in enumerate(ranked_pool):
        if reps_used >= C_tot or audit_rank >= int(top_k):
            break
        src_idx = int(src_idx_np)
        n_r = min(R, C_tot - reps_used)
        x_pt = X_list[src_idx]
        F_a, G_a, gc_a = benchmark.evaluate_candidate_stream(
            x_pt,
            seed=seed,
            stream_kind="Certified-Fixed-Low-r-Verify-Audit",
            stream_idx=audit_rank,
            start_rep=0,
            end_rep=n_r,
            total_stream_reps=R,
        )
        reps_used += n_r
        fa_m = float(np.mean(F_a))
        ga0_m = float(np.mean(G_a[:, 0]))
        ga1_m = float(np.mean(G_a[:, 1]))
        emp_ver_feas = bool(ga0_m <= 0.0 and ga1_m <= 0.0 and gc_a <= 0.0)
        bet_cert = _check_betting_certified(benchmark, x_pt, G_a, audit_rank + 1, alpha_feas) and (gc_a <= 0.0)
        viol_a = max(0.0, ga0_m) + max(0.0, ga1_m) + max(0.0, gc_a)

        if bet_cert and fa_m > best_cert_f:
            best_cert_f = fa_m
            best_cert_x = x_pt.copy()
        if emp_ver_feas and fa_m > best_emp_ver_f:
            best_emp_ver_f = fa_m
            best_emp_ver_x = x_pt.copy()
        if viol_a < best_fallback_viol:
            best_fallback_viol = viol_a
            best_fallback_x = x_pt.copy()

        verify_records.append(
            {
                "audit_idx": audit_rank,
                "source_cand_idx": src_idx,
                "reps_audit": n_r,
                "f_audit_mean": fa_m,
                "g_exp_audit_mean": [ga0_m, ga1_m],
                "g_cheap": gc_a,
                "cum_reps_after": reps_used,
                "verified_feasible": bool(bet_cert),
                "emp_verified_feasible": bool(emp_ver_feas),
            }
        )
        if best_cert_x is not None:
            _record_incumbent_event(events, reps_used, best_cert_x, True)
        else:
            _record_incumbent_event(events, reps_used, None, False)

    raw = {
        "X_obs": [x.tolist() for x in X_list],
        "f_mean_obs": f_m_list,
        "f_var_obs": f_v_list,
        "g_exp_mean_obs": g_m_list,
        "g_exp_var_obs": g_v_list,
        "g_cheap_obs": gc_list,
        "candidate_records": cand_records,
        "verify_records": verify_records,
        "incumbent_events": events,
        "total_replications_used": reps_used,
    }
    return raw, events


def _run_progressive_arm(
    arm_name: str,
    benchmark: StochasticOpsBenchmark,
    seed: int,
    X_init: np.ndarray,
    *,
    C_tot: int,
    n_cand: int,
    alpha_feas: float,
    alpha_prune: float,
    X_replay: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Shared progressive engine for `ECPF-SCBO` and `Uncertified-Progressive-SCBO`."""
    certified_mode = arm_name == "ECPF-SCBO"
    arm_code = 5 if certified_mode else 4
    R = benchmark.full_R
    rungs = tuple(r for r in PROGRESSIVE_RUNGS if r <= R)
    if not rungs or rungs[-1] != R:
        rungs = tuple(sorted(set(rungs + (R,))))
    n0 = len(X_init)

    X_list: List[np.ndarray] = []
    f_m_list: List[float] = []
    f_v_list: List[float] = []
    g_m_list: List[List[float]] = []
    g_v_list: List[List[float]] = []
    gc_list: List[List[float]] = []
    cand_records: List[Dict[str, Any]] = []
    events: List[Dict[str, Any]] = []

    reps_used = 0
    cand_idx = 0
    cert_inc_idx: Optional[int] = None

    def evaluate_progressive_candidate(x_pt: np.ndarray, s_kind: str) -> Tuple[bool, float, np.ndarray, float]:
        nonlocal reps_used, cand_idx, cert_inc_idx
        slot_t = cand_idx + 1
        active_inc_idx = cert_inc_idx
        active_inc_x = X_list[active_inc_idx].copy() if active_inc_idx is not None else None

        if certified_mode:
            delta_feas = hurwitz_alpha_spending_delta(slot_t, alpha_feas)
            n_prune_tests = 3.0 if active_inc_x is not None else 2.0
            delta_prune = hurwitz_alpha_spending_delta(slot_t, alpha_prune) / n_prune_tests
            g_bnds = benchmark.tight_G_bounds(x_pt)
            tests_A = [HedgedBettingOneSidedTest(g_bnds[j][0], g_bnds[j][1], 0.0, null_direction="le") for j in range(2)]
            tests_C = [HedgedBettingOneSidedTest(g_bnds[j][0], g_bnds[j][1], 0.0, null_direction="ge") for j in range(2)]
            if active_inc_x is not None:
                d_lo, d_hi = benchmark.crn_diff_bounds(x_pt, active_inc_x)
                test_B = HedgedBettingOneSidedTest(d_lo, d_hi, 0.0, null_direction="ge")
                test_win = HedgedBettingOneSidedTest(d_lo, d_hi, 0.0, null_direction="le")
            else:
                test_B = None
                test_win = None
        else:
            delta_feas = 0.0
            delta_prune = 0.0
            tests_A = []
            tests_C = []
            test_B = None
            test_win = None

        F_buf: List[np.ndarray] = []
        G_buf: List[np.ndarray] = []
        F_inc_buf: List[np.ndarray] = []
        gc_val = benchmark.eval_cheap(x_pt)

        cur_r = 0
        inc_r = 0
        stop_reason = "full_R"
        is_cert_feas = False
        promoted = False

        for target_r in rungs:
            rem = C_tot - reps_used
            if rem <= 0:
                stop_reason = "budget_exhausted"
                break
            step_x = min(int(target_r) - cur_r, rem)
            if step_x <= 0:
                break

            F_chunk, G_chunk, gc_val = benchmark.evaluate_candidate_stream(
                x_pt,
                seed=seed,
                stream_kind=s_kind,
                stream_idx=cand_idx,
                start_rep=cur_r,
                end_rep=cur_r + step_x,
                total_stream_reps=R,
            )
            reps_used += step_x
            cur_r += step_x
            F_buf.append(F_chunk)
            G_buf.append(G_chunk)

            F_cat = np.concatenate(F_buf)
            G_cat = np.vstack(G_buf)

            if certified_mode:
                for j in range(2):
                    tests_A[j].update_batch(G_chunk[:, j])
                    tests_C[j].update_batch(G_chunk[:, j])
                # Certificate A: Prune infeasible immediately BEFORE spending incumbent pairing reps
                if tests_A[0].rejects(delta_prune) or tests_A[1].rejects(delta_prune):
                    stop_reason = "cert_A_infeasible"
                    break
                is_cert_feas = bool(
                    tests_C[0].rejects(delta_feas) and tests_C[1].rejects(delta_feas) and (gc_val <= 0.0)
                )
                if active_inc_x is None:
                    if is_cert_feas:
                        promoted = True
                        stop_reason = "cert_C_promoted"
                        break
                    if cur_r >= R or reps_used >= C_tot:
                        stop_reason = "full_R" if cur_r >= R else "budget_exhausted"
                        break
                    continue

                # Bounded-rung post-Cert-A CRN screening on r <= 128 (zero data-peeking, caps incumbent pairing at <= 128!)
                rem_inc = C_tot - reps_used
                target_inc = min(cur_r, 128)
                if rem_inc > 0 and inc_r < target_inc:
                    step_inc = min(target_inc - inc_r, rem_inc)
                    F_inc_chunk, _, _ = benchmark.evaluate_candidate_stream(
                        active_inc_x,
                        seed=seed,
                        stream_kind=s_kind,
                        stream_idx=cand_idx,
                        start_rep=inc_r,
                        end_rep=inc_r + step_inc,
                        total_stream_reps=R,
                    )
                    reps_used += step_inc
                    inc_r += step_inc
                    F_inc_buf.append(F_inc_chunk)
                    assert test_B is not None and test_win is not None
                    D_chunk = F_cat[inc_r - step_inc : inc_r] - F_inc_chunk
                    test_B.update_batch(D_chunk)
                    test_win.update_batch(D_chunk)

                if inc_r > 0:
                    assert test_B is not None and test_win is not None
                    if test_B.rejects(delta_prune):
                        stop_reason = "cert_B_suboptimal"
                        break
                    if is_cert_feas:
                        paired_mean = float(np.mean(F_cat[:inc_r] - np.concatenate(F_inc_buf)))
                        # Running-max betting can reject after an earlier winning prefix.
                        # A nonpositive current paired mean vetoes both promotion routes.
                        if paired_mean > 0.0 and (test_win.rejects(delta_feas) or cur_r >= 256):
                            promoted = True
                            stop_reason = "cert_C_promoted"
                            break
                if cur_r >= R or reps_used >= C_tot:
                    stop_reason = "full_R" if cur_r >= R else "budget_exhausted"
                    break

            else:
                g0_m, g0_v = sample_mean_and_mean_var(G_cat[:, 0])
                g1_m, g1_v = sample_mean_and_mean_var(G_cat[:, 1])
                g0_se = math.sqrt(g0_v)
                g1_se = math.sqrt(g1_v)
                if (g0_m - NAIVE_Z_CRIT * g0_se > 0.0) or (g1_m - NAIVE_Z_CRIT * g1_se > 0.0):
                    stop_reason = "naive_z_infeasible"
                    break
                naive_feas = bool(
                    cur_r >= 64
                    and (g0_m + NAIVE_Z_CRIT * g0_se <= 0.0)
                    and (g1_m + NAIVE_Z_CRIT * g1_se <= 0.0)
                    and gc_val <= 0.0
                )
                if active_inc_x is None:
                    if naive_feas:
                        is_cert_feas = True
                        promoted = True
                        stop_reason = "naive_z_promoted"
                        break
                    if cur_r >= R or reps_used >= C_tot:
                        stop_reason = "full_R" if cur_r >= R else "budget_exhausted"
                        break
                    continue

                rem_inc = C_tot - reps_used
                if rem_inc > 0 and inc_r < cur_r:
                    step_inc = min(cur_r - inc_r, rem_inc)
                    F_inc_chunk, _, _ = benchmark.evaluate_candidate_stream(
                        active_inc_x,
                        seed=seed,
                        stream_kind=s_kind,
                        stream_idx=cand_idx,
                        start_rep=inc_r,
                        end_rep=inc_r + step_inc,
                        total_stream_reps=R,
                    )
                    reps_used += step_inc
                    inc_r += step_inc
                    F_inc_buf.append(F_inc_chunk)

                if inc_r == cur_r:
                    F_inc_cat = np.concatenate(F_inc_buf)
                    d_m, d_v = sample_mean_and_mean_var(F_cat - F_inc_cat)
                    d_se = math.sqrt(d_v)
                    if d_m + NAIVE_Z_CRIT * d_se < 0.0:
                        stop_reason = "naive_z_suboptimal"
                        break
                    if naive_feas:
                        is_cert_feas = True
                        if (d_m - NAIVE_Z_CRIT * d_se > 0.0) or (cur_r >= R and d_m > 0.0):
                            promoted = True
                            stop_reason = "naive_z_promoted"
                            break
                if cur_r >= R or reps_used >= C_tot:
                    stop_reason = "full_R" if cur_r >= R else "budget_exhausted"
                    break

        F_all = np.concatenate(F_buf)
        G_all = np.vstack(G_buf)
        fm, fv = sample_mean_and_mean_var(F_all)
        g0m, g0v = sample_mean_and_mean_var(G_all[:, 0])
        g1m, g1v = sample_mean_and_mean_var(G_all[:, 1])

        X_list.append(x_pt.copy())
        f_m_list.append(fm)
        f_v_list.append(fv)
        g_m_list.append([g0m, g1m])
        g_v_list.append([g0v, g1v])
        gc_list.append([gc_val])

        if promoted:
            cert_inc_idx = cand_idx

        cand_records.append(
            {
                "cand_idx": cand_idx,
                "stream_kind": s_kind,
                "stream_idx": cand_idx,
                "reps_x": cur_r,
                "reps_inc_paired": inc_r,
                "paired_inc_idx": active_inc_idx if inc_r > 0 else None,
                "cum_reps_after": reps_used,
                "stop_reason": stop_reason,
                "certified_feasible": bool(is_cert_feas),
                "promoted_to_incumbent": bool(promoted),
            }
        )

        if cert_inc_idx is not None:
            _record_incumbent_event(events, reps_used, X_list[cert_inc_idx], True)
        else:
            _record_incumbent_event(events, reps_used, None, False)

        cand_idx += 1
        return promoted, fm, np.array([g0m, g1m], dtype=np.float64), gc_val

    for i in range(n0):
        if reps_used >= C_tot:
            break
        evaluate_progressive_candidate(X_init[i], "init")

    init_m_p = (
        _analytical_cert_margins(
            np.array(g_v_list, dtype=np.float64),
            [int(r["reps_x"]) for r in cand_records],
            R,
            alpha_feas,
        )
        if certified_mode
        else (0.0, 0.0)
    )
    tr = _SCBOTrustRegionMax(dim=benchmark.dim)
    G_init_all = np.hstack([np.array(g_m_list, dtype=np.float64) + np.array(init_m_p)[None, :], np.array(gc_list, dtype=np.float64)])
    tr.initialize_from_batch(np.array(f_m_list, dtype=np.float64), G_init_all)

    step = 0
    while reps_used < C_tot:
        X_arr = np.array(X_list, dtype=np.float64)
        fm_arr = np.array(f_m_list, dtype=np.float64)
        fv_arr = np.array(f_v_list, dtype=np.float64)
        gm_arr = np.array(g_m_list, dtype=np.float64)
        gv_arr = np.array(g_v_list, dtype=np.float64)
        gc_arr = np.array(gc_list, dtype=np.float64)
        acq_m = (
            _analytical_cert_margins(
                gv_arr, [int(r["reps_x"]) for r in cand_records], R, alpha_feas
            )
            if certified_mode
            else (0.0, 0.0)
        )

        if cert_inc_idx is not None:
            anchor = X_arr[cert_inc_idx].copy()
        else:
            best_i, _ = _best_empirical_index(fm_arr, np.hstack([gm_arr + np.array(acq_m)[None, :], gc_arr]))
            anchor = X_arr[best_i].copy()

        X_batch = _next_candidate_batch(
            benchmark, seed, arm_code, step, n_cand, anchor, tr.length,
            X_arr, fm_arr, fv_arr, gm_arr, gv_arr, acq_m, X_replay,
        )

        had_cert_before = cert_inc_idx is not None
        any_promoted = False
        f_b: List[float] = []
        g_b: List[List[float]] = []
        for row in X_batch:
            if reps_used >= C_tot:
                break
            prom, fm_n, gm_n, gc_n = evaluate_progressive_candidate(row, arm_name)
            if prom:
                any_promoted = True
            f_b.append(fm_n)
            g_b.append([float(gm_n[0]) + acq_m[0], float(gm_n[1]) + acq_m[1], gc_n])

        if f_b:
            if had_cert_before:
                tr.register_batch_outcome(any_promoted)
            else:
                tr.update_empirical_batch(np.array(f_b, dtype=np.float64), np.array(g_b, dtype=np.float64))
        step += 1

    raw = {
        "X_obs": [x.tolist() for x in X_list],
        "f_mean_obs": f_m_list,
        "f_var_obs": f_v_list,
        "g_exp_mean_obs": g_m_list,
        "g_exp_var_obs": g_v_list,
        "g_cheap_obs": gc_list,
        "candidate_records": cand_records,
        "verify_records": [],
        "incumbent_events": events,
        "total_replications_used": reps_used,
    }
    return raw, events


def _execute_c1_arm(
    arm_name: str,
    benchmark: StochasticOpsBenchmark,
    seed: int,
    X_init: np.ndarray,
    *,
    C_tot: int,
    n_cand: int,
    alpha_feas: float,
    alpha_prune: float,
    X_replay: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    if arm_name in ("Full-R-SAAS-SCBO", "Certified-Full-R-SAAS-SCBO"):
        return _run_full_r_arm(
            arm_name, benchmark, seed, X_init, C_tot=C_tot, n_cand=n_cand, alpha_feas=alpha_feas, X_replay=X_replay
        )
    if arm_name == "Certified-Fixed-Low-r-Verify":
        return _run_certified_fixed_low_r_verify_arm(
            benchmark, seed, X_init, C_tot=C_tot, n_cand=n_cand, alpha_feas=alpha_feas, X_replay=X_replay
        )
    return _run_progressive_arm(
        arm_name, benchmark, seed, X_init, C_tot=C_tot, n_cand=n_cand,
        alpha_feas=alpha_feas, alpha_prune=alpha_prune, X_replay=X_replay,
    )


def replay_c1_arm(
    arm_name: str,
    benchmark: StochasticOpsBenchmark,
    seed: int,
    X_init: np.ndarray,
    X_obs: np.ndarray,
    *,
    C_tot: int,
    alpha_feas: float,
    alpha_prune: float,
    n_cand: int = DEFAULT_N_CAND,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Replay all evaluation decisions from observed designs, without running acquisition or truth scoring."""
    if arm_name not in C1_ARMS or C_tot <= 0 or n_cand <= 0 or len(X_init) == 0:
        raise ValueError("invalid arm or budget configuration for replay")
    if not np.array_equal(X_obs[:len(X_init)], X_init):
        raise ValueError("X_obs does not start with the paired initial design")

    raw, events = _execute_c1_arm(
        arm_name, benchmark, seed, X_init, C_tot=C_tot, n_cand=n_cand,
        alpha_feas=alpha_feas, alpha_prune=alpha_prune, X_replay=X_obs,
    )
    if raw["total_replications_used"] != C_tot:
        raise ValueError("replayed arm did not spend the full replication budget")
    if len(raw["X_obs"]) != len(X_obs):
        raise ValueError("X_obs includes designs not evaluated within the replayed screen budget")
    return raw, events


def run_c1_arm(
    arm_name: str,
    benchmark: StochasticOpsBenchmark,
    seed: int,
    *,
    C_tot: int = DEFAULT_C_TOT,
    n_init: int = DEFAULT_N_INIT,
    n_cand: int = DEFAULT_N_CAND,
    alpha_feas: float = DEFAULT_ALPHA_FEAS,
    alpha_prune: float = DEFAULT_ALPHA_PRUNE,
) -> Dict[str, Any]:
    """Execute one paired Candidate 1 arm on `benchmark` and compute ground-truth trajectory metrics."""
    if arm_name not in C1_ARMS:
        raise ValueError(f"Unsupported arm_name={arm_name!r}; expected one of {C1_ARMS}")
    tot = int(C_tot)
    n0 = int(n_init)
    if n0 < 4 or tot < n0 * 32:
        raise ValueError(f"Invalid budget configuration: C_tot={tot}, n_init={n0}")

    t_start = time.perf_counter()
    X_init = generate_paired_cheap_feasible_init(benchmark, n0, seed)
    x_init_sha = compute_array_sha256(X_init)
    raw, events = _execute_c1_arm(
        arm_name, benchmark, seed, X_init, C_tot=tot, n_cand=n_cand, alpha_feas=alpha_feas, alpha_prune=alpha_prune
    )

    wall_sec = float(time.perf_counter() - t_start)
    gt_metrics = evaluate_incumbent_trajectory_on_ground_truth(benchmark, events, tot)
    total_reps = int(raw["total_replications_used"])
    n_screened = len(raw["X_obs"])
    if total_reps > tot:
        raise RuntimeError(f"Budget overrun in {arm_name}: {total_reps} > {tot}")

    return {
        "arm": arm_name,
        "domain": benchmark.domain,
        "regime": benchmark.regime,
        "seed": int(seed),
        "C_tot": tot,
        "full_R": int(benchmark.full_R),
        "R_test": int(benchmark.R_test),
        "n_init": n0,
        "n_cand": int(n_cand),
        "alpha_feas": float(alpha_feas),
        "alpha_prune": float(alpha_prune),
        "x_init_sha256": x_init_sha,
        "wall_sec": wall_sec,
        "total_replications_used": total_reps,
        "n_candidates_screened": n_screened,
        "mean_reps_per_candidate": float(total_reps / max(1, n_screened)),
        "final_f_true": gt_metrics["final_f_true"],
        "final_g_exp_true": gt_metrics["final_g_exp_true"],
        "final_g_cheap": gt_metrics["final_g_cheap"],
        "final_max_true_violation": gt_metrics["final_max_true_violation"],
        "true_feasible_at_end": gt_metrics["true_feasible_at_end"],
        "claimed_certified_at_end": gt_metrics["claimed_certified_at_end"],
        "false_certification_violation": gt_metrics["false_certification_violation"],
        "any_false_certification_in_trajectory": gt_metrics["any_false_certification_in_trajectory"],
        "final_true_feas_obj": gt_metrics["final_true_feas_obj"],
        "final_feas_margin_over_floor": gt_metrics["final_feas_margin_over_floor"],
        "anytime_true_feas_auc": gt_metrics["anytime_true_feas_auc"],
        "anytime_feas_margin_auc": gt_metrics["anytime_feas_margin_auc"],
        "checkpoints": gt_metrics["checkpoints"],
        "raw_receipt": raw,
    }
