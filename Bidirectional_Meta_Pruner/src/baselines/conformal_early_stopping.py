"""Tie-safe, conservative-reference, relative-gap adaptation of Clarke & Stellato (ICML 2026, arXiv:2602.01476v2).

Implements Section 4 & Section 6 components for relative suboptimality target epsilon with
hardened finite-sample validity and strict R5-1 online execution semantics:
1. Dense single-threaded solver-state trajectory recording (U(t), L(t), nodes(t)) under a single
   unified monotonic deadline `arm_t0 + budget_sec` (zero post-deadline leakage).
2. Exact Clarke-Stellato covariates at uniform discretization step dt (0.25s):
   normalized U(t) and L(t), their 1s, 3s, and 5s rolling averages, algorithmic relative gap
   g_alg(t) = (U(t) - L(t)) / L(t), elapsed time t, explored B&B nodes, incumbent indicator,
   plus optional standardized pre-decision context features.
3. Squashed gap predictor (Eq. 3):
       g_hat_theta(t) = g_alg_theta(t) * sigmoid(h(X_theta(t))),
   parametrized by a 2-layer LSTM + 2-layer ReLU MLP trained on the training fold only with
   inverse-gap weighted MSE (Eqs. 4-5).
4. Tie-safe, conservative-reference conformal calibration using ONE shared causal monitored
   pipeline (`StreamingCSController` inside `run_clarke_stellato_online`):
   - Calibration runs execute the EXACT same frozen monitored procedure as deployment
     (`enable_statistical_stop=False`), matching preprocessing clocks, live LSTM monitoring,
     and strictly causal prior-state grid replay.
   - Conservative offline discovery uses L_{ref,i} <= z*(theta_i) (or deterministic global gap
     g_alg <= eps), guaranteeing T_i^{cons} >= T_i* and Z_i^{cons} <= Z_i* (with Z_i^{cons} = 0
     whenever discovery fails within horizon).
   - Deployment uses STRICT crossing `kappa > 0 and g_hat < kappa` (zero tolerance padding,
     preventing false certification on discrete score plateaus; kappa == 0 disables statistical
     stopping while retaining deterministic global-gap stopping).
5. Immutable CertificateReceipt recording exact post-inference decision timestamp, atomic
   (U, L), bound scope, and certificate type (never backdated or overwritten by later u_final).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from decimal import Decimal
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import highspy
import numpy as np
from scipy import stats
import torch
import torch.nn as nn

from src.benchmarks.optionc_loose_lp_families import (
    MCNFInstance,
    build_mcnf_highs,
    solve_lp_value,
)


# =============================================================================
# 1. Uniform-Grid Solver Trace Recording & Exact Covariate Construction
# =============================================================================

@dataclass
class SolverTrace:
    """Recorded single-threaded HiGHS trajectory."""

    times: np.ndarray               # (T_steps,) uniform grid t_s = s * dt up to wall_sec
    u_series: np.ndarray            # (T_steps,) incumbent U(t_s) (inf if none yet)
    l_series: np.ndarray            # (T_steps,) dual bound L(t_s) (-inf if none yet)
    nodes_series: np.ndarray        # (T_steps,) explored B&B nodes at t_s
    wall_sec: float
    status: str
    u_final: float
    l_final: float
    root_bound: float
    nodes_final: int
    y_final: Optional[np.ndarray]
    incumbent_events: List[Tuple[float, float]]
    bound_events: List[Tuple[float, float, int]]
    warm_start_overhead_sec: float = 0.0
    dt: float = 0.25


def _resample_trace(
    incumbent_events: List[Tuple[float, float]],
    bound_events: List[Tuple[float, float, int]],
    wall_sec: float,
    dt: float = 0.25,
    max_horizon: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Resample monotonic (U, L, nodes) event logs onto uniform step grid t_s = s * dt."""
    horizon = float(wall_sec) if max_horizon is None else min(float(wall_sec), float(max_horizon))
    n_steps = max(1, int(math.floor(horizon / dt)) + 1)
    times = np.arange(n_steps, dtype=np.float64) * float(dt)
    if times[-1] < horizon - 1e-6:
        times = np.append(times, horizon)
        n_steps = times.size

    u_s = np.full(n_steps, float("inf"), dtype=np.float64)
    l_s = np.full(n_steps, float("-inf"), dtype=np.float64)
    n_s = np.zeros(n_steps, dtype=np.float64)

    inc_sorted = sorted(incumbent_events, key=lambda x: x[0])
    bd_sorted = sorted(bound_events, key=lambda x: x[0])
    i_ptr = 0
    b_ptr = 0
    cur_u = float("inf")
    cur_l = float("-inf")
    cur_n = 0.0
    for idx, ts in enumerate(times):
        while i_ptr < len(inc_sorted) and inc_sorted[i_ptr][0] <= ts + 1e-9:
            cur_u = min(cur_u, float(inc_sorted[i_ptr][1]))
            i_ptr += 1
        while b_ptr < len(bd_sorted) and bd_sorted[b_ptr][0] <= ts + 1e-9:
            cur_l = max(cur_l, float(bd_sorted[b_ptr][1]))
            cur_n = max(cur_n, float(bd_sorted[b_ptr][2]))
            b_ptr += 1
        u_s[idx] = cur_u
        l_s[idx] = cur_l
        n_s[idx] = cur_n
    return times, u_s, l_s, n_s


def lb_rel_gap_to_highs_gap(r_lb: float, margin: float = 1e-6) -> float:
    """Convert lower-bound-denominator relative gap (U-L)/L <= r into HiGHS incumbent-denominator gap (U-L)/U."""
    r = max(0.0, float(r_lb))
    return max(0.0, r / (1.0 + r) - float(margin))


def record_mcnf_solver_trace(
    inst: MCNFInstance,
    time_limit: float = 150.0,
    mip_rel_gap: float = 1e-4,
    warm_start_col_value: Optional[np.ndarray] = None,
    warm_start_overhead_sec: float = 0.0,
    bin_lb_ub: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    extra_aggregate_rows: Optional[List[Tuple[np.ndarray, float, float]]] = None,
    extra_weighted_rows: Optional[List[Tuple[np.ndarray, np.ndarray, float, float]]] = None,
    dt: float = 0.25,
    extra_overhead_sec: float = 0.0,
    arm_start_monotonic: Optional[float] = None,
    initial_incumbent_u: Optional[float] = None,
) -> SolverTrace:
    """Run single-threaded HiGHS under a single strict absolute deadline with atomic R5-1 snapshots.

    All model construction, warm-start setup, and callback registration happen inside the unified
    deadline `arm_t0 + time_limit`. Any post-deadline HiGHS teardown progress is strictly censored.
    """
    t_now_entry = time.monotonic()
    t_pre = float(warm_start_overhead_sec) + float(extra_overhead_sec)
    arm_t0 = float(arm_start_monotonic) if arm_start_monotonic is not None else (t_now_entry - t_pre)
    arm_deadline = arm_t0 + float(time_limit)

    incumbent_events: List[Tuple[float, float]] = []
    bound_events: List[Tuple[float, float, int]] = []
    root_bound = [float("-inf")]
    best_u = [float("inf")]
    last_l = [float("-inf")]
    last_n = [-1]

    # Record verified warm-start incumbent at its exact in-budget availability time
    if initial_incumbent_u is not None and math.isfinite(float(initial_incumbent_u)):
        t_avail = min(t_now_entry - arm_t0, float(time_limit))
        if t_now_entry <= arm_deadline + 1e-12:
            best_u[0] = float(initial_incumbent_u)
            incumbent_events.append((max(0.0, t_avail), float(initial_incumbent_u)))

    # V2-P1-2: Check expired deadline BEFORE building HiGHS model (zero wasted expired work!)
    if arm_deadline - time.monotonic() <= 1e-4:
        total_wall = min(float(time_limit), max(0.0, time.monotonic() - arm_t0))
        times, u_s, l_s, n_s = _resample_trace(incumbent_events, bound_events, total_wall, dt=dt, max_horizon=float(time_limit))
        return SolverTrace(
            times=times,
            u_series=u_s,
            l_series=l_s,
            nodes_series=n_s,
            wall_sec=float(total_wall),
            status="budget_exhausted_before_solve",
            u_final=float(best_u[0]),
            l_final=float(last_l[0]),
            root_bound=float(root_bound[0]) if math.isfinite(root_bound[0]) else float(last_l[0]),
            nodes_final=max(0, int(last_n[0])),
            y_final=np.round(np.asarray(warm_start_col_value[: inst.n_arcs], dtype=np.float64)) if (warm_start_col_value is not None and math.isfinite(best_u[0])) else None,
            incumbent_events=incumbent_events,
            bound_events=bound_events,
            warm_start_overhead_sec=float(warm_start_overhead_sec),
            dt=float(dt),
        )

    h, meta = build_mcnf_highs(
        inst,
        lp_relaxation=False,
        bin_lb_ub=bin_lb_ub,
        extra_aggregate_rows=extra_aggregate_rows,
        extra_weighted_rows=extra_weighted_rows,
        warm_start_col_value=warm_start_col_value,
    )

    def _cb(cb_type, message, data_out, data_in, user_data):
        t_cb = time.monotonic()
        now = t_cb - arm_t0
        if t_cb > arm_deadline + 1e-12:
            data_in.user_interrupt = 1
            return
        try:
            u = float(data_out.mip_primal_bound)
            l = float(data_out.mip_dual_bound)
            nodes = int(data_out.mip_node_count)
        except Exception:
            return
        if math.isfinite(l) and (l > last_l[0] + 1e-9 or nodes > last_n[0]):
            last_l[0] = max(last_l[0], l)
            last_n[0] = max(last_n[0], nodes)
            bound_events.append((now, last_l[0], last_n[0]))
            if nodes <= 1 and l > root_bound[0]:
                root_bound[0] = l
        if math.isfinite(u) and u < best_u[0] - 1e-9:
            best_u[0] = u
            incumbent_events.append((now, u))

    # Deduct ALL pre-solve & model-build overhead BEFORE registering callbacks,
    # then re-check residual time AFTER callback/option setup right before h.run() (finally cleans up callbacks).
    def _exhausted_trace() -> SolverTrace:
        total_wall_ex = min(float(time_limit), max(0.0, time.monotonic() - arm_t0))
        times_ex, u_ex, l_ex, n_ex = _resample_trace(incumbent_events, bound_events, total_wall_ex, dt=dt, max_horizon=float(time_limit))
        return SolverTrace(
            times=times_ex,
            u_series=u_ex,
            l_series=l_ex,
            nodes_series=n_ex,
            wall_sec=float(total_wall_ex),
            status="budget_exhausted_before_solve",
            u_final=float(best_u[0]),
            l_final=float(last_l[0]),
            root_bound=float(root_bound[0]) if math.isfinite(root_bound[0]) else float(last_l[0]),
            nodes_final=max(0, int(last_n[0])),
            y_final=np.round(np.asarray(warm_start_col_value[: meta["n_bin"]], dtype=np.float64)) if (warm_start_col_value is not None and math.isfinite(best_u[0])) else None,
            incumbent_events=incumbent_events,
            bound_events=bound_events,
            warm_start_overhead_sec=float(warm_start_overhead_sec),
            dt=float(dt),
        )

    if arm_deadline - time.monotonic() <= 1e-4:
        return _exhausted_trace()

    h.setCallback(_cb, None)
    h.setOptionValue("mip_rel_gap", float(mip_rel_gap))
    h.startCallback(highspy.cb.HighsCallbackType.kCallbackMipImprovingSolution)
    h.startCallback(highspy.cb.HighsCallbackType.kCallbackMipInterrupt)
    try:
        rem_time = arm_deadline - time.monotonic()
        if rem_time <= 1e-4:
            return _exhausted_trace()
        h.setOptionValue("time_limit", float(rem_time))
        h.run()
    finally:
        try:
            h.stopCallback(highspy.cb.HighsCallbackType.kCallbackMipImprovingSolution)
            h.stopCallback(highspy.cb.HighsCallbackType.kCallbackMipInterrupt)
        except Exception:
            pass
    t_end = time.monotonic()
    total_wall = t_end - arm_t0
    terminated_in_budget = bool(t_end <= arm_deadline + 1e-9)

    info = h.getInfo()
    sol = h.getSolution()
    raw_status = str(h.modelStatusToString(h.getModelStatus()))
    raw_u = float(info.objective_function_value) if getattr(info, "primal_solution_status", 0) == 2 else float("inf")
    raw_l = float(info.mip_dual_bound) if math.isfinite(float(info.mip_dual_bound)) else float("-inf")
    raw_nodes = int(getattr(info, "mip_node_count", 0))
    raw_y = np.round(np.asarray(sol.col_value[: meta["n_bin"]], dtype=np.float64)) if len(sol.col_value) >= meta["n_bin"] else None

    if terminated_in_budget:
        status = raw_status
        u_final = min(best_u[0], raw_u)
        l_final = max(last_l[0], raw_l)
        nodes_final = max(0, max(last_n[0], raw_nodes))
        y_final = raw_y
        if math.isfinite(u_final) and (not incumbent_events or u_final < incumbent_events[-1][1] - 1e-9):
            incumbent_events.append((total_wall, u_final))
        if math.isfinite(l_final) and (not bound_events or l_final > bound_events[-1][1] + 1e-9 or nodes_final > bound_events[-1][2]):
            bound_events.append((total_wall, l_final, nodes_final))
    else:
        # Strict R5-1 post-deadline quarantine: unconditionally restore last in-budget callback state!
        status = "Time limit reached (R5-1 restored)"
        u_final = float(best_u[0])
        l_final = float(last_l[0])
        nodes_final = max(0, int(last_n[0]))
        y_final = raw_y if (math.isfinite(raw_u) and math.isfinite(u_final) and abs(raw_u - u_final) <= 1e-6) else None

    horizon = min(float(total_wall), float(time_limit))
    times, u_s, l_s, n_s = _resample_trace(incumbent_events, bound_events, horizon, dt=dt, max_horizon=float(time_limit))
    return SolverTrace(
        times=times,
        u_series=u_s,
        l_series=l_s,
        nodes_series=n_s,
        wall_sec=float(total_wall),
        status=status,
        u_final=float(u_final),
        l_final=float(l_final),
        root_bound=float(root_bound[0]) if math.isfinite(root_bound[0]) else float(l_final),
        nodes_final=nodes_final,
        y_final=y_final,
        incumbent_events=incumbent_events,
        bound_events=bound_events,
        warm_start_overhead_sec=float(warm_start_overhead_sec),
        dt=float(dt),
    )


def _rolling_avg(arr: np.ndarray, window_steps: int) -> np.ndarray:
    """Causal rolling mean over the last `window_steps` samples (exact trailing window)."""
    T = arr.size
    out = np.empty(T, dtype=np.float64)
    cs = np.cumsum(np.insert(arr, 0, 0.0))
    for i in range(T):
        lo = max(0, i - window_steps + 1)
        out[i] = (cs[i + 1] - cs[lo]) / float(i - lo + 1)
    return out


def compute_alg_rel_gap_series(u_series: np.ndarray, l_series: np.ndarray) -> np.ndarray:
    """Algorithmic relative optimality gap g_alg(t) = (U(t) - L(t)) / L(t) (inf if missing)."""
    T = u_series.size
    out = np.full(T, float("inf"), dtype=np.float64)
    for i in range(T):
        u, l = float(u_series[i]), float(l_series[i])
        if math.isfinite(u) and math.isfinite(l) and l > 1e-9:
            out[i] = max(0.0, (u - l) / l)
    return out


def build_clarke_stellato_covariates(
    times: np.ndarray,
    u_series: np.ndarray,
    l_series: np.ndarray,
    nodes_series: np.ndarray,
    z_lp: float,
    context_summary: Optional[np.ndarray] = None,
    dt: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct exact Clarke-Stellato Section 6.1 covariate sequence X_theta(t) and g_alg(t).

    Covariates per step (13 solver-state features + optional static context features):
      - u_norm(t), l_norm(t) normalized by z_lp (> 0) for scale invariance
      - 1s, 3s, and 5s trailing rolling averages of u_norm(t) and l_norm(t)
      - clamped g_alg(t), has_incumbent flag, has_bound flag
      - elapsed time t (scaled), log(1 + t), log(1 + nodes(t))
      - optional static context summary vector
    """
    scale = max(abs(float(z_lp)), 1.0)
    T = times.size
    has_u = np.isfinite(u_series).astype(np.float64)
    has_l = (np.isfinite(l_series) & (l_series > 0.0)).astype(np.float64)

    # Cap missing U(t) cleanly at 2.0 * scale, missing L(t) at 1.0 * scale (z_lp)
    u_clean = np.where(np.isfinite(u_series), np.clip(u_series / scale, 0.0, 5.0), 2.0)
    l_clean = np.where(has_l > 0.5, np.clip(l_series / scale, 0.0, 5.0), 1.0)

    w1 = max(1, int(round(1.0 / dt)))
    w3 = max(1, int(round(3.0 / dt)))
    w5 = max(1, int(round(5.0 / dt)))

    u_r1, u_r3, u_r5 = _rolling_avg(u_clean, w1), _rolling_avg(u_clean, w3), _rolling_avg(u_clean, w5)
    l_r1, l_r3, l_r5 = _rolling_avg(l_clean, w1), _rolling_avg(l_clean, w3), _rolling_avg(l_clean, w5)

    g_alg = compute_alg_rel_gap_series(u_series, l_series)
    g_alg_feat = np.where(np.isfinite(g_alg), np.minimum(g_alg, 2.0), 2.0)

    base = np.column_stack(
        [
            u_clean,
            l_clean,
            u_r1,
            u_r3,
            u_r5,
            l_r1,
            l_r3,
            l_r5,
            g_alg_feat,
            has_u,
            times / 30.0,
            np.log1p(np.maximum(times, 0.0)),
            np.log1p(np.maximum(nodes_series, 0.0)) / 10.0,
        ]
    ).astype(np.float64)

    if context_summary is not None and context_summary.size > 0:
        ctx_rep = np.repeat(np.asarray(context_summary, dtype=np.float64).ravel()[None, :], T, axis=0)
        X = np.hstack([base, ctx_rep])
    else:
        X = base
    return X, g_alg


# =============================================================================
# 2. Squashed LSTM+MLP Predictor & Exact Inverse-Gap Weighted Training
# =============================================================================

class ClarkeStellatoGapNet(nn.Module):
    """Exact Clarke & Stellato (ICML 2026) 2-layer LSTM + 2-layer ReLU MLP gap predictor."""

    def __init__(self, d_in: int, hidden_size: int = 128) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=d_in,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
        )
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        hc: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        out, hc_new = self.lstm(x, hc)
        raw = self.mlp(out).squeeze(-1)
        return raw, hc_new


@dataclass
class ClarkeStellatoModel:
    """Trained & conformally calibrated Clarke-Stellato (ICML 2026) early-stopping model."""

    net: ClarkeStellatoGapNet
    feat_mu: np.ndarray
    feat_sd: np.ndarray
    kappa: float
    kappa_pac: float
    alpha: float
    epsilon: float
    dt: float
    n_cal: int
    n_rank: int
    cal_z_values: List[float]
    train_loss_final: float
    train_wall_sec: float

    def predict_sequence(self, X_seq: np.ndarray, g_alg: np.ndarray) -> np.ndarray:
        """Compute squashed relative gap predictions g_hat(t) = g_alg(t) * sigmoid(h(X(t)))."""
        Z = ((X_seq - self.feat_mu) / self.feat_sd).astype(np.float32)
        self.net.eval()
        with torch.no_grad():
            raw, _ = self.net(torch.from_numpy(Z[None, :, :]))
            sig = torch.sigmoid(raw[0]).numpy().astype(np.float64)
        out = np.where(np.isfinite(g_alg), g_alg * sig, float("inf"))
        return out


@dataclass(frozen=True)
class CertificateReceipt:
    """Immutable audit receipt frozen at the exact moment a certificate/claim is issued."""

    decision_time_sec: float
    incumbent_u: float
    bound_l: float
    bound_scope: str              # 'full_domain' or 'restricted_domain'
    cert_type: str                # 'deterministic_global', 'conformal_early_stop', 'restricted_conformal', 'uncalibrated_lp_claim'
    pred_gap: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _exact_cs_rank(c: int, alpha: float) -> int:
    """Smallest n in {1..c} with n / (c + 1) >= 1 - alpha (exact Decimal)."""
    d_c = Decimal(c + 1)
    d_target = Decimal("1") - Decimal(str(alpha))
    n = int((d_c * d_target).to_integral_value(rounding="ROUND_CEILING"))
    return max(1, n)


def fit_clarke_stellato_predictor(
    trn_traces: Sequence[SolverTrace],
    trn_z_lp: Sequence[float],
    trn_u_ref: Sequence[float],
    trn_ctx: Optional[Sequence[np.ndarray]],
    epsilon: float = 0.02,
    alpha: float = 0.05,
    dt: float = 0.25,
    hidden_size: int = 128,
    epochs: int = 80,
    lr: float = 1e-3,
    weight_floor: float = 0.005,
    max_train_horizon: float = 90.0,
    seed: int = 0,
) -> ClarkeStellatoModel:
    """Fit frozen LSTM+MLP gap predictor strictly on the training fold (uncalibrated: kappa=0.0)."""
    t0 = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2 ** 31 - 1))

    trn_X_list: List[np.ndarray] = []
    trn_galg_list: List[np.ndarray] = []
    trn_y_list: List[np.ndarray] = []
    trn_w_list: List[np.ndarray] = []

    for i, tr in enumerate(trn_traces):
        mask = tr.times <= float(max_train_horizon) + 1e-9
        times_i = tr.times[mask]
        u_i = tr.u_series[mask]
        l_i = tr.l_series[mask]
        n_i = tr.nodes_series[mask]
        ctx_i = trn_ctx[i] if trn_ctx is not None else None
        X_i, g_alg_i = build_clarke_stellato_covariates(times_i, u_i, l_i, n_i, trn_z_lp[i], ctx_i, dt=dt)

        u_star = float(trn_u_ref[i])
        y_true = np.where(
            np.isfinite(u_i) & (u_star > 1e-9),
            np.maximum(0.0, (u_i - u_star) / u_star),
            float("nan"),
        )
        valid = np.isfinite(y_true) & np.isfinite(g_alg_i)
        if not np.any(valid):
            continue
        w = np.zeros_like(y_true)
        w[valid] = 1.0 / np.maximum(y_true[valid], float(weight_floor))
        w_sum = float(np.sum(w))
        if w_sum > 0.0:
            w = w / w_sum
        y_clean = np.where(valid, y_true, 0.0)
        g_clean = np.where(valid, g_alg_i, 0.0)

        trn_X_list.append(X_i)
        trn_galg_list.append(g_clean)
        trn_y_list.append(y_clean)
        trn_w_list.append(w)

    all_X = np.vstack(trn_X_list)
    feat_mu = np.mean(all_X, axis=0)
    feat_sd = np.maximum(np.std(all_X, axis=0), 1e-6)

    d_in = int(all_X.shape[1])
    net = ClarkeStellatoGapNet(d_in=d_in, hidden_size=hidden_size)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)

    n_seq = len(trn_X_list)
    max_T = max(x.shape[0] for x in trn_X_list)
    X_pad = np.zeros((n_seq, max_T, d_in), dtype=np.float32)
    G_pad = np.zeros((n_seq, max_T), dtype=np.float32)
    Y_pad = np.zeros((n_seq, max_T), dtype=np.float32)
    W_pad = np.zeros((n_seq, max_T), dtype=np.float32)
    for i in range(n_seq):
        Ti = trn_X_list[i].shape[0]
        X_pad[i, :Ti] = ((trn_X_list[i] - feat_mu) / feat_sd).astype(np.float32)
        G_pad[i, :Ti] = trn_galg_list[i].astype(np.float32)
        Y_pad[i, :Ti] = trn_y_list[i].astype(np.float32)
        W_pad[i, :Ti] = trn_w_list[i].astype(np.float32)

    Xt = torch.from_numpy(X_pad)
    Gt = torch.from_numpy(G_pad)
    Yt = torch.from_numpy(Y_pad)
    Wt = torch.from_numpy(W_pad)

    rng = np.random.default_rng(int(seed) + 23)
    batch_size = min(16, n_seq)
    final_loss = 0.0
    net.train()
    for _ in range(int(epochs)):
        perm = rng.permutation(n_seq)
        ep_loss = 0.0
        for s in range(0, n_seq, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad()
            raw, _ = net(Xt[idx])
            g_hat = Gt[idx] * torch.sigmoid(raw)
            loss = torch.sum(Wt[idx] * (g_hat - Yt[idx]) ** 2) / float(len(idx))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            ep_loss += float(loss.item()) * float(len(idx))
        final_loss = ep_loss / float(n_seq)

    net.eval()
    return ClarkeStellatoModel(
        net=net,
        feat_mu=feat_mu,
        feat_sd=feat_sd,
        kappa=0.0,
        kappa_pac=0.0,
        alpha=float(alpha),
        epsilon=float(epsilon),
        dt=float(dt),
        n_cal=0,
        n_rank=0,
        cal_z_values=[],
        train_loss_final=float(final_loss),
        train_wall_sec=float(time.monotonic() - t0),
    )


def _calibrate_kappa_from_scores(
    z_vals: Sequence[float],
    alpha: float = 0.05,
    beta_cal: float = 0.05,
) -> Tuple[float, float, int]:
    """Compute exact tie-safe conformal threshold kappa = Z_{[c+1-n]} and PAC threshold."""
    c = len(z_vals)
    if c == 0:
        return 0.0, 0.0, 0
    z_sorted = np.sort(np.asarray(z_vals, dtype=np.float64))
    n_rank = _exact_cs_rank(c, alpha)
    kappa = 0.0 if n_rank > c else float(z_sorted[c - n_rank])

    p_keep = float(Decimal("1") - Decimal(str(alpha)))
    n_pac: Optional[int] = None
    for cand in range(1, c + 1):
        if float(stats.binom.sf(cand - 1, c, p_keep)) <= float(beta_cal) + 1e-15:
            n_pac = cand
            break
    kappa_pac = float(z_sorted[c - n_pac]) if n_pac is not None else 0.0
    return kappa, kappa_pac, n_rank


def compute_conservative_score_from_monitored_trace(
    monitored_eval_trace: Sequence[Tuple[float, float, float, float, float, float]],
    l_ref: float,
    epsilon: float = 0.02,
) -> float:
    """Compute conservative calibration score Z_i^{cons} = min_{s <= T_i^{cons}} g_hat_i(t_s).

    Each entry in `monitored_eval_trace` is (decision_t, grid_t, u_val, l_val, g_alg, g_hat).
    Discovery occurs at the earliest step where EITHER:
      - (u_val - l_ref) / l_ref <= epsilon  (conservative offline bound l_ref <= z*), OR
      - g_alg <= epsilon                    (deterministic full-domain proof l_val <= z*).
    Both conditions deterministically imply t >= T_i*, hence Z_i^{cons} <= Z_i*.
    Returns 0.0 if discovery never occurred within the calibration horizon (never drops tasks).
    """
    l_ref_f = float(l_ref)
    has_lref = bool(math.isfinite(l_ref_f) and l_ref_f > 1e-9)
    running_min = float("inf")
    for _, _, u_val, l_val, g_alg, g_hat in monitored_eval_trace:
        if math.isfinite(g_hat):
            running_min = min(running_min, float(g_hat))
        hit_lref = bool(has_lref and math.isfinite(u_val) and (u_val - l_ref_f) / l_ref_f <= float(epsilon) + 1e-12)
        hit_det = bool(math.isfinite(g_alg) and g_alg <= float(epsilon) + 1e-12)
        if hit_lref or hit_det:
            return float(running_min) if math.isfinite(running_min) else 0.0
    return 0.0


def calibrate_clarke_stellato_from_monitored_runs(
    base_model: ClarkeStellatoModel,
    cal_monitored_runs: Sequence[Dict[str, Any]],
    cal_l_ref: Sequence[float],
    alpha: float = 0.05,
    beta_cal: float = 0.05,
) -> ClarkeStellatoModel:
    """Calibrate kappa from live monitored calibration runs sharing the exact deployment pipeline (P0-2)."""
    if len(cal_monitored_runs) != len(cal_l_ref):
        raise ValueError("cal_monitored_runs and cal_l_ref must have identical length.")
    z_vals = [
        compute_conservative_score_from_monitored_trace(
            run["monitored_eval_trace"], float(cal_l_ref[i]), epsilon=base_model.epsilon
        )
        for i, run in enumerate(cal_monitored_runs)
    ]
    kappa, kappa_pac, n_rank = _calibrate_kappa_from_scores(z_vals, alpha=alpha, beta_cal=beta_cal)
    return ClarkeStellatoModel(
        net=base_model.net,
        feat_mu=base_model.feat_mu.copy(),
        feat_sd=base_model.feat_sd.copy(),
        kappa=float(kappa),
        kappa_pac=float(kappa_pac),
        alpha=float(alpha),
        epsilon=float(base_model.epsilon),
        dt=float(base_model.dt),
        n_cal=len(z_vals),
        n_rank=int(n_rank),
        cal_z_values=[float(v) for v in z_vals],
        train_loss_final=float(base_model.train_loss_final),
        train_wall_sec=float(base_model.train_wall_sec),
    )


def train_and_calibrate_clarke_stellato(
    trn_traces: Sequence[SolverTrace],
    trn_z_lp: Sequence[float],
    trn_u_ref: Sequence[float],
    trn_ctx: Optional[Sequence[np.ndarray]],
    cal_traces: Sequence[SolverTrace],
    cal_z_lp: Sequence[float],
    cal_l_ref: Sequence[float],
    cal_ctx: Optional[Sequence[np.ndarray]],
    epsilon: float = 0.02,
    alpha: float = 0.05,
    beta_cal: float = 0.05,
    dt: float = 0.25,
    hidden_size: int = 128,
    epochs: int = 80,
    lr: float = 1e-3,
    weight_floor: float = 0.005,
    max_train_horizon: float = 90.0,
    seed: int = 0,
) -> ClarkeStellatoModel:
    """Offline-replay wrapper retained for fast unit tests; production uses monitored calibration (P0-2)."""
    base = fit_clarke_stellato_predictor(
        trn_traces=trn_traces,
        trn_z_lp=trn_z_lp,
        trn_u_ref=trn_u_ref,
        trn_ctx=trn_ctx,
        epsilon=epsilon,
        alpha=alpha,
        dt=dt,
        hidden_size=hidden_size,
        epochs=epochs,
        lr=lr,
        weight_floor=weight_floor,
        max_train_horizon=max_train_horizon,
        seed=seed,
    )
    z_vals: List[float] = []
    for i, tr in enumerate(cal_traces):
        ctx_i = cal_ctx[i] if cal_ctx is not None else None
        X_i, g_alg_i = build_clarke_stellato_covariates(
            tr.times, tr.u_series, tr.l_series, tr.nodes_series, cal_z_lp[i], ctx_i, dt=dt
        )
        g_hat_i = base.predict_sequence(X_i, g_alg_i)
        trace_tuples = [
            (float(tr.times[k]), float(tr.times[k]), float(tr.u_series[k]), float(tr.l_series[k]), float(g_alg_i[k]), float(g_hat_i[k]))
            for k in range(tr.times.size)
        ]
        z_vals.append(compute_conservative_score_from_monitored_trace(trace_tuples, float(cal_l_ref[i]), epsilon=epsilon))
    kappa, kappa_pac, n_rank = _calibrate_kappa_from_scores(z_vals, alpha=alpha, beta_cal=beta_cal)
    return ClarkeStellatoModel(
        net=base.net,
        feat_mu=base.feat_mu,
        feat_sd=base.feat_sd,
        kappa=float(kappa),
        kappa_pac=float(kappa_pac),
        alpha=float(alpha),
        epsilon=float(epsilon),
        dt=float(dt),
        n_cal=len(z_vals),
        n_rank=int(n_rank),
        cal_z_values=z_vals,
        train_loss_final=float(base.train_loss_final),
        train_wall_sec=float(base.train_wall_sec),
    )


# =============================================================================
# 3. Unified Strictly Causal Streaming Controller & Live Callback Execution
# =============================================================================

class StreamingCSController:
    """Shared strictly causal streaming monitor used by BOTH calibration and deployment.

    Enforces:
      - P0-1: Strict crossing `kappa > 0 and g_hat < kappa` (zero tolerance padding; kappa=0 disables).
      - P0-2: Identical preprocessing clock, prior-state grid replay, and live predictor monitoring.
      - P0-3: Actual post-inference decision timestamps and immutable `CertificateReceipt` objects;
              zero backdating (including warm-start availability) and zero `u_final` substitution.
    """

    def __init__(
        self,
        cs_model: ClarkeStellatoModel,
        z_lp: float,
        context_summary: Optional[np.ndarray],
        arm_t0: float,
        budget_sec: float,
        use_pac_kappa: bool = False,
        enable_statistical_stop: bool = True,
        cal_stop_l_ref: Optional[float] = None,
        clock_fn: Callable[[], float] = time.monotonic,
        predict_step_fn: Optional[Callable[[np.ndarray, float], float]] = None,
    ) -> None:
        self.cs_model = cs_model
        self.kappa = float(cs_model.kappa_pac if use_pac_kappa else cs_model.kappa)
        self.eps = float(cs_model.epsilon)
        self.dt = float(cs_model.dt)
        self.scale = max(abs(float(z_lp)), 1.0)
        self.w1 = max(1, int(round(1.0 / self.dt)))
        self.w3 = max(1, int(round(3.0 / self.dt)))
        self.w5 = max(1, int(round(5.0 / self.dt)))
        self.ctx_vec = (
            np.asarray(context_summary, dtype=np.float64).ravel()
            if context_summary is not None
            else np.zeros(0, dtype=np.float64)
        )
        self.arm_t0 = float(arm_t0)
        self.budget_sec = float(budget_sec)
        self.arm_deadline = self.arm_t0 + self.budget_sec
        self.enable_statistical_stop = bool(enable_statistical_stop)
        self.cal_stop_l_ref = float(cal_stop_l_ref) if (cal_stop_l_ref is not None and math.isfinite(float(cal_stop_l_ref)) and float(cal_stop_l_ref) > 1e-9) else None
        self.clock_fn = clock_fn
        self.predict_step_fn = predict_step_fn

        self.u_hist: List[float] = []
        self.l_hist: List[float] = []
        self.step_count: int = 0
        self.next_eval_t: float = 0.0
        self.hc_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

        self.best_u: float = float("inf")
        self.best_l: float = float("-inf")
        self.best_nodes: int = 0
        self.incumbent_events: List[Tuple[float, float]] = []
        self.bound_events: List[Tuple[float, float, int]] = []
        self.monitored_eval_trace: List[Tuple[float, float, float, float, float, float]] = []
        self.receipts: List[CertificateReceipt] = []

        self.stop_reason: str = "time_limit"
        self.stop_time: float = float("nan")
        self.stop_u_atomic: float = float("inf")
        self.stop_l_atomic: float = float("-inf")
        self.stop_pred_gap: float = float("inf")
        self.lstm_wall: float = 0.0
        self.cal_discovery_reached: bool = False

    def _eval_step(self, grid_t: float, u_val: float, l_val: float, nodes_val: int) -> bool:
        t_inf0 = self.clock_fn()
        if t_inf0 > self.arm_deadline + 1e-12:
            return False

        has_u = 1.0 if math.isfinite(u_val) else 0.0
        has_l = 1.0 if (math.isfinite(l_val) and l_val > 0.0) else 0.0
        u_c = float(np.clip(u_val / self.scale, 0.0, 5.0)) if has_u > 0.5 else 2.0
        l_c = float(np.clip(l_val / self.scale, 0.0, 5.0)) if has_l > 0.5 else 1.0
        self.u_hist.append(u_c)
        self.l_hist.append(l_c)

        u_r1 = float(np.mean(self.u_hist[-self.w1 :]))
        u_r3 = float(np.mean(self.u_hist[-self.w3 :]))
        u_r5 = float(np.mean(self.u_hist[-self.w5 :]))
        l_r1 = float(np.mean(self.l_hist[-self.w1 :]))
        l_r3 = float(np.mean(self.l_hist[-self.w3 :]))
        l_r5 = float(np.mean(self.l_hist[-self.w5 :]))

        g_alg = max(0.0, (u_val - l_val) / l_val) if (has_u > 0.5 and has_l > 0.5) else float("inf")
        g_feat = min(g_alg, 2.0) if math.isfinite(g_alg) else 2.0

        row = np.array(
            [
                u_c,
                l_c,
                u_r1,
                u_r3,
                u_r5,
                l_r1,
                l_r3,
                l_r5,
                g_feat,
                has_u,
                grid_t / 30.0,
                math.log1p(max(grid_t, 0.0)),
                math.log1p(max(float(nodes_val), 0.0)) / 10.0,
            ],
            dtype=np.float64,
        )
        if self.ctx_vec.size > 0:
            row = np.concatenate([row, self.ctx_vec])

        if self.predict_step_fn is not None:
            g_hat = float(self.predict_step_fn(row, g_alg))
        else:
            z_row = ((row - self.cs_model.feat_mu) / self.cs_model.feat_sd).astype(np.float32)
            with torch.no_grad():
                raw, hc_new = self.cs_model.net(torch.from_numpy(z_row[None, None, :]), self.hc_state)
                self.hc_state = hc_new
                sig = float(torch.sigmoid(raw[0, 0]).item())
            g_hat = g_alg * sig if math.isfinite(g_alg) else float("inf")

        t_inf_done = self.clock_fn()
        self.lstm_wall += max(0.0, t_inf_done - t_inf0)
        self.step_count += 1

        if t_inf_done > self.arm_deadline + 1e-12:
            return False
        # Strictly causal post-inference decision timestamp (never earlier than actual wall time!)
        decision_t = max(grid_t, t_inf_done - self.arm_t0)
        self.monitored_eval_trace.append((decision_t, grid_t, float(u_val), float(l_val), float(g_alg), float(g_hat)))

        # Calibration mode: stop AFTER conservative discovery is logged (zero effect on prefix <= T_i^cons)
        if not self.enable_statistical_stop:
            hit_lref = bool(
                self.cal_stop_l_ref is not None
                and math.isfinite(u_val)
                and (u_val - self.cal_stop_l_ref) / self.cal_stop_l_ref <= self.eps + 1e-12
            )
            hit_det = bool(math.isfinite(g_alg) and g_alg <= self.eps + 1e-12)
            if hit_lref or hit_det:
                self.cal_discovery_reached = True
                if hit_det:
                    self.stop_reason = "deterministic_gap"
                    self.stop_time = decision_t
                    self.stop_u_atomic = float(u_val)
                    self.stop_l_atomic = float(l_val)
                    self.stop_pred_gap = float(g_hat)
                    self.receipts.append(
                        CertificateReceipt(
                            decision_time_sec=decision_t,
                            incumbent_u=float(u_val),
                            bound_l=float(l_val),
                            bound_scope="full_domain",
                            cert_type="deterministic_global",
                            pred_gap=float(g_hat) if math.isfinite(g_hat) else None,
                        )
                    )
                else:
                    self.stop_reason = "cal_conservative_discovery"
                    self.stop_time = decision_t
                    self.stop_u_atomic = float(u_val)
                    self.stop_l_atomic = float(l_val)
                    self.stop_pred_gap = float(g_hat)
                return True
            return False

        # Deployment mode: deterministic global certificate first, then tie-safe strict conformal stop
        if math.isfinite(g_alg):
            if g_alg <= self.eps + 1e-12:
                self.stop_reason = "deterministic_gap"
                self.stop_time = decision_t
                self.stop_u_atomic = float(u_val)
                self.stop_l_atomic = float(l_val)
                self.stop_pred_gap = float(g_hat)
                self.receipts.append(
                    CertificateReceipt(
                        decision_time_sec=decision_t,
                        incumbent_u=float(u_val),
                        bound_l=float(l_val),
                        bound_scope="full_domain",
                        cert_type="deterministic_global",
                        pred_gap=float(g_hat) if math.isfinite(g_hat) else None,
                    )
                )
                return True
            # P0-1 TIE-SAFE STRICT CROSSING: kappa == 0 disables statistical stopping; zero +1e-12 tolerance!
            if self.kappa > 0.0 and math.isfinite(g_hat) and g_hat < self.kappa:
                self.stop_reason = "conformal_early_stop"
                self.stop_time = decision_t
                self.stop_u_atomic = float(u_val)
                self.stop_l_atomic = float(l_val)
                self.stop_pred_gap = float(g_hat)
                self.receipts.append(
                    CertificateReceipt(
                        decision_time_sec=decision_t,
                        incumbent_u=float(u_val),
                        bound_l=float(l_val),
                        bound_scope="full_domain",
                        cert_type="conformal_early_stop",
                        pred_gap=float(g_hat),
                    )
                )
                return True
        return False

    def register_warm_start(self, initial_incumbent_u: Optional[float]) -> bool:
        """Advance empty pre-availability grid steps before exposing warm-start incumbent (no backdating)."""
        t_avail_abs = self.clock_fn()
        if t_avail_abs > self.arm_deadline + 1e-12:
            return False
        t_avail = max(0.0, t_avail_abs - self.arm_t0)
        # Advance missed grid ticks strictly BEFORE warm-start existed with (inf, -inf, 0)
        while self.next_eval_t < t_avail - 1e-9:
            triggered = self._eval_step(self.next_eval_t, self.best_u, self.best_l, self.best_nodes)
            self.next_eval_t += self.dt
            if triggered:
                return True
        if initial_incumbent_u is not None and math.isfinite(float(initial_incumbent_u)):
            self.best_u = float(initial_incumbent_u)
            self.incumbent_events.append((t_avail, float(initial_incumbent_u)))
        return False

    def on_solver_observation(self, u: float, l: float, nodes: int) -> bool:
        """Process a solver callback observation strictly causally. Returns True iff solver should interrupt."""
        t_cb = self.clock_fn()
        now = t_cb - self.arm_t0
        if t_cb > self.arm_deadline + 1e-12:
            return True
        if self.stop_reason != "time_limit":
            return True

        # 1. STRICT CAUSAL REPLAY: Advance missed grid steps STRICTLY BEFORE `now` using PRIOR state!
        prev_u, prev_l, prev_nodes = self.best_u, self.best_l, self.best_nodes
        while self.next_eval_t < now - 1e-9:
            triggered = self._eval_step(self.next_eval_t, prev_u, prev_l, prev_nodes)
            self.next_eval_t += self.dt
            if triggered:
                return True

        # 2. Incorporate newly arrived state at `now`
        if math.isfinite(u) and u < self.best_u - 1e-9:
            self.best_u = u
            self.incumbent_events.append((now, u))
        if math.isfinite(l) and (l > self.best_l + 1e-9 or nodes > self.best_nodes):
            self.best_l = max(self.best_l, l)
            self.best_nodes = max(self.best_nodes, nodes)
            self.bound_events.append((now, self.best_l, self.best_nodes))

        # 3. Evaluate grid step at `now` (if reached) with newly arrived state
        while self.next_eval_t <= now + 1e-9:
            triggered = self._eval_step(self.next_eval_t, self.best_u, self.best_l, self.best_nodes)
            self.next_eval_t += self.dt
            if triggered:
                return True
        return False


def run_clarke_stellato_online(
    inst: MCNFInstance,
    cs_model: ClarkeStellatoModel,
    z_lp: float,
    context_summary: Optional[np.ndarray],
    budget_sec: float = 30.0,
    warm_start_col_value: Optional[np.ndarray] = None,
    warm_start_overhead_sec: float = 0.0,
    use_pac_kappa: bool = False,
    arm_start_monotonic: Optional[float] = None,
    initial_incumbent_u: Optional[float] = None,
    enable_statistical_stop: bool = True,
    cal_stop_l_ref: Optional[float] = None,
) -> Dict[str, Any]:
    """Run live single-threaded HiGHS with unified strictly causal monitoring (calibration & deployment).

    Enforces P0-1 (tie-safe strict crossing & kappa=0 disable), P0-2 (shared monitored pipeline),
    P0-3 (immutable CertificateReceipt, zero backdating, zero u_final substitution), and P1-1
    (single absolute deadline & HiGHS gap-denominator alignment).
    """
    torch.set_num_threads(1)
    t_now_entry = time.monotonic()
    arm_t0 = float(arm_start_monotonic) if arm_start_monotonic is not None else (t_now_entry - float(warm_start_overhead_sec))
    arm_deadline = arm_t0 + float(budget_sec)

    ctrl = StreamingCSController(
        cs_model=cs_model,
        z_lp=z_lp,
        context_summary=context_summary,
        arm_t0=arm_t0,
        budget_sec=budget_sec,
        use_pac_kappa=use_pac_kappa,
        enable_statistical_stop=enable_statistical_stop,
        cal_stop_l_ref=cal_stop_l_ref,
    )
    ctrl.register_warm_start(initial_incumbent_u)

    # Check budget BEFORE constructing HiGHS model (never run extra work after deadline)
    if time.monotonic() >= arm_deadline - 1e-4:
        total_wall = min(float(budget_sec), max(0.0, time.monotonic() - arm_t0))
        return {
            "status": "budget_exhausted_before_solve",
            "stop_reason": "time_limit",
            "certified_stopped": False,
            "stop_time_sec": float(total_wall),
            "total_wall_sec": float(total_wall),
            "warm_start_overhead_sec": float(warm_start_overhead_sec),
            "lstm_overhead_sec": float(ctrl.lstm_wall),
            "u_final": float(ctrl.best_u),
            "l_final": float(ctrl.best_l),
            "stop_u_atomic": float(ctrl.best_u),
            "stop_l_atomic": float(ctrl.best_l),
            "nodes_final": int(ctrl.best_nodes),
            "kappa": float(ctrl.kappa),
            "stop_pred_gap": float("inf"),
            "n_eval_steps": int(ctrl.step_count),
            "incumbent_events": ctrl.incumbent_events,
            "bound_events": ctrl.bound_events,
            "monitored_eval_trace": ctrl.monitored_eval_trace,
            "receipts": [r.to_dict() for r in ctrl.receipts],
            "primary_receipt": ctrl.receipts[0].to_dict() if ctrl.receipts else None,
            "terminated_in_budget": True,
            "y_final": None,
        }

    h, meta = build_mcnf_highs(
        inst,
        lp_relaxation=False,
        warm_start_col_value=warm_start_col_value,
    )
    h.setOptionValue("mip_rel_gap", lb_rel_gap_to_highs_gap(ctrl.eps))

    def _cb(cb_type, message, data_out, data_in, user_data):
        try:
            u = float(data_out.mip_primal_bound)
            l = float(data_out.mip_dual_bound)
            nodes = int(data_out.mip_node_count)
        except Exception:
            return
        if ctrl.on_solver_observation(u, l, nodes):
            data_in.user_interrupt = 1

    def _exhausted_cs_result() -> Dict[str, Any]:
        total_wall_ex = min(float(budget_sec), max(0.0, time.monotonic() - arm_t0))
        return {
            "status": "budget_exhausted_before_solve",
            "stop_reason": "time_limit",
            "certified_stopped": False,
            "stop_time_sec": float(total_wall_ex),
            "total_wall_sec": float(total_wall_ex),
            "warm_start_overhead_sec": float(warm_start_overhead_sec),
            "lstm_overhead_sec": float(ctrl.lstm_wall),
            "u_final": float(ctrl.best_u),
            "l_final": float(ctrl.best_l),
            "stop_u_atomic": float(ctrl.best_u),
            "stop_l_atomic": float(ctrl.best_l),
            "nodes_final": int(ctrl.best_nodes),
            "kappa": float(ctrl.kappa),
            "stop_pred_gap": float("inf"),
            "n_eval_steps": int(ctrl.step_count),
            "incumbent_events": ctrl.incumbent_events,
            "bound_events": ctrl.bound_events,
            "monitored_eval_trace": ctrl.monitored_eval_trace,
            "receipts": [r.to_dict() for r in ctrl.receipts],
            "primary_receipt": ctrl.receipts[0].to_dict() if ctrl.receipts else None,
            "terminated_in_budget": True,
            "y_final": None,
        }

    if arm_deadline - time.monotonic() <= 1e-4:
        return _exhausted_cs_result()

    h.setCallback(_cb, None)
    h.startCallback(highspy.cb.HighsCallbackType.kCallbackMipImprovingSolution)
    h.startCallback(highspy.cb.HighsCallbackType.kCallbackMipInterrupt)
    try:
        rem_time = arm_deadline - time.monotonic()
        if rem_time <= 1e-4:
            return _exhausted_cs_result()
        h.setOptionValue("time_limit", float(rem_time))
        h.run()
    finally:
        try:
            h.stopCallback(highspy.cb.HighsCallbackType.kCallbackMipImprovingSolution)
            h.stopCallback(highspy.cb.HighsCallbackType.kCallbackMipInterrupt)
        except Exception:
            pass
    t_end = time.monotonic()
    total_wall = t_end - arm_t0
    terminated_in_budget = bool(t_end <= arm_deadline + 1e-9)

    info = h.getInfo()
    sol = h.getSolution()
    raw_status = str(h.modelStatusToString(h.getModelStatus()))
    raw_u = float(info.objective_function_value) if getattr(info, "primal_solution_status", 0) == 2 else float("inf")
    raw_l = float(info.mip_dual_bound) if math.isfinite(float(info.mip_dual_bound)) else float("-inf")
    raw_nodes = int(getattr(info, "mip_node_count", 0))

    if ctrl.stop_reason != "time_limit":
        # Immutable atomic trigger state already frozen strictly in-budget! Never substitute later u_final!
        u_out = float(ctrl.stop_u_atomic)
        l_out = float(ctrl.stop_l_atomic)
        nodes_out = int(ctrl.best_nodes)
        status = raw_status
    elif terminated_in_budget:
        # Process terminal in-budget state (e.g., solved at root before callback tick)
        u_out = min(ctrl.best_u, raw_u)
        l_out = max(ctrl.best_l, raw_l)
        nodes_out = max(ctrl.best_nodes, raw_nodes)
        status = raw_status
        if math.isfinite(u_out) and (not ctrl.incumbent_events or u_out < ctrl.incumbent_events[-1][1] - 1e-9):
            ctrl.incumbent_events.append((total_wall, u_out))
        if math.isfinite(l_out) and (not ctrl.bound_events or l_out > ctrl.bound_events[-1][1] + 1e-9):
            ctrl.bound_events.append((total_wall, l_out, nodes_out))
        # In calibration mode, ensure terminal state is evaluated on the monitored trace if gap closed
        if not enable_statistical_stop and math.isfinite(u_out) and math.isfinite(l_out) and l_out > 1e-9:
            g_alg_end = max(0.0, (u_out - l_out) / l_out)
            if g_alg_end <= ctrl.eps + 1e-9 or (
                ctrl.cal_stop_l_ref is not None and (u_out - ctrl.cal_stop_l_ref) / ctrl.cal_stop_l_ref <= ctrl.eps + 1e-9
            ):
                ctrl._eval_step(total_wall, u_out, l_out, nodes_out)
        if math.isfinite(u_out) and math.isfinite(l_out) and l_out > 1e-9 and (u_out - l_out) / l_out <= ctrl.eps + 1e-9:
            if ctrl.stop_reason == "time_limit":
                ctrl.stop_reason = "deterministic_gap"
                ctrl.stop_time = total_wall
                ctrl.stop_u_atomic = u_out
                ctrl.stop_l_atomic = l_out
                ctrl.receipts.append(
                    CertificateReceipt(
                        decision_time_sec=total_wall,
                        incumbent_u=u_out,
                        bound_l=l_out,
                        bound_scope="full_domain",
                        cert_type="deterministic_global",
                        pred_gap=None,
                    )
                )
        else:
            ctrl.stop_time = total_wall
            ctrl.stop_u_atomic = u_out
            ctrl.stop_l_atomic = l_out
    else:
        # Strict R5-1 quarantine of post-deadline terminal teardown
        u_out = float(ctrl.best_u)
        l_out = float(ctrl.best_l)
        nodes_out = int(ctrl.best_nodes)
        status = "Time limit reached (R5-1 restored)"
        ctrl.stop_time = float(budget_sec)
        ctrl.stop_u_atomic = u_out
        ctrl.stop_l_atomic = l_out

    primary_receipt = ctrl.receipts[0] if ctrl.receipts else None
    certified = bool(
        primary_receipt is not None
        and primary_receipt.cert_type in ("conformal_early_stop", "deterministic_global")
        and primary_receipt.decision_time_sec <= float(budget_sec) + 1e-9
    )
    return {
        "status": status,
        "stop_reason": ctrl.stop_reason,
        "certified_stopped": certified,
        "stop_time_sec": float(primary_receipt.decision_time_sec) if primary_receipt is not None else float(ctrl.stop_time),
        "total_wall_sec": float(total_wall),
        "warm_start_overhead_sec": float(warm_start_overhead_sec),
        "lstm_overhead_sec": float(ctrl.lstm_wall),
        "u_final": float(u_out),
        "l_final": float(l_out),
        "stop_u_atomic": float(primary_receipt.incumbent_u) if primary_receipt is not None else float(ctrl.stop_u_atomic),
        "stop_l_atomic": float(primary_receipt.bound_l) if primary_receipt is not None else float(ctrl.stop_l_atomic),
        "nodes_final": int(nodes_out),
        "kappa": float(ctrl.kappa),
        "stop_pred_gap": float(ctrl.stop_pred_gap),
        "n_eval_steps": int(ctrl.step_count),
        "incumbent_events": ctrl.incumbent_events,
        "bound_events": ctrl.bound_events,
        "monitored_eval_trace": ctrl.monitored_eval_trace,
        "receipts": [r.to_dict() for r in ctrl.receipts],
        "primary_receipt": primary_receipt.to_dict() if primary_receipt is not None else None,
        "terminated_in_budget": terminated_in_budget,
        "y_final": np.round(np.asarray(sol.col_value[: meta["n_bin"]], dtype=np.float64)).tolist()
        if (terminated_in_budget and len(sol.col_value) >= meta["n_bin"])
        else None,
    }
