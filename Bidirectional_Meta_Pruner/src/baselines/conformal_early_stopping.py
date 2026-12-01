"""Faithful matched-risk implementation of Clarke & Stellato (ICML 2026, arXiv:2602.01476v2).

Implements exact Section 4 & Section 6 components for relative suboptimality target epsilon:
1. Dense single-threaded solver-state trajectory recording (U(t), L(t), nodes(t)) with optional
   metered warm-start primal injection.
2. Exact Clarke-Stellato covariates at uniform discretization step dt (0.25s):
   normalized U(t) and L(t), their 1s, 3s, and 5s rolling averages, algorithmic relative gap
   g_alg(t), elapsed solve time t, explored B&B nodes, incumbent indicator, plus optional
   standardized pre-decision context features (giving the baseline full context visibility).
3. Squashed gap predictor (Eq. 3):
       g_hat_theta(t) = g_alg_theta(t) * sigmoid(h(X_theta(t))),
   parametrized by a 2-layer LSTM + 2-layer ReLU MLP trained with inverse-gap weighted MSE
   (Eqs. 4-5: w_theta(t) propto 1 / max(y_theta(t), floor), normalized per trajectory).
4. Exact Theorem 4.1 conformal threshold calibration:
       Z_i = g_bar_{theta_i}(t_i^{cons}(epsilon)),  kappa = Z_{[c + 1 - n]},
   where n = ceil((c + 1) * (1 - alpha)) and conservative offline dual bound L_{ref,i} <= z*(theta_i)
   preserves exact finite-sample validity even with inexact offline reference solves (setting
   Z_i = 0.0 whenever offline discovery failed, never dropping hard calibration tasks).
5. Online live-callback early stopping: evaluates streaming LSTM at each step dt and interrupts
   HiGHS (data_in.user_interrupt = 1) at the first t <= B with a feasible incumbent where
   g_hat(t) <= kappa or deterministic algorithmic gap g_alg(t) <= epsilon.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
) -> SolverTrace:
    """Run single-threaded HiGHS and record full timestamped primal/dual/node trajectory."""
    rem_time = max(0.01, float(time_limit) - float(warm_start_overhead_sec) - float(extra_overhead_sec))
    h, meta = build_mcnf_highs(
        inst,
        lp_relaxation=False,
        bin_lb_ub=bin_lb_ub,
        extra_aggregate_rows=extra_aggregate_rows,
        extra_weighted_rows=extra_weighted_rows,
        warm_start_col_value=warm_start_col_value,
    )
    h.setOptionValue("time_limit", float(rem_time))
    h.setOptionValue("mip_rel_gap", float(mip_rel_gap))

    incumbent_events: List[Tuple[float, float]] = []
    bound_events: List[Tuple[float, float, int]] = []
    root_bound = [float("-inf")]
    best_u = [float("inf")]
    last_l = [float("-inf")]
    last_n = [-1]
    t_offset = float(warm_start_overhead_sec) + float(extra_overhead_sec)
    t0 = time.monotonic()

    def _cb(cb_type, message, data_out, data_in, user_data):
        now = t_offset + (time.monotonic() - t0)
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

    h.setCallback(_cb, None)
    h.startCallback(highspy.cb.HighsCallbackType.kCallbackMipImprovingSolution)
    h.startCallback(highspy.cb.HighsCallbackType.kCallbackMipInterrupt)

    h.run()
    solve_wall = time.monotonic() - t0
    total_wall = t_offset + solve_wall

    info = h.getInfo()
    sol = h.getSolution()
    status = str(h.modelStatusToString(h.getModelStatus()))
    u_final = float(info.objective_function_value) if getattr(info, "primal_solution_status", 0) == 2 else float("inf")
    l_final = float(info.mip_dual_bound) if math.isfinite(float(info.mip_dual_bound)) else float("-inf")
    nodes_final = int(getattr(info, "mip_node_count", 0))
    y_final = np.round(np.asarray(sol.col_value[: meta["n_bin"]], dtype=np.float64)) if len(sol.col_value) >= meta["n_bin"] else None

    if math.isfinite(u_final) and (not incumbent_events or u_final < incumbent_events[-1][1] - 1e-9):
        incumbent_events.append((total_wall, u_final))
    if math.isfinite(l_final) and (not bound_events or l_final > bound_events[-1][1] + 1e-9 or nodes_final > bound_events[-1][2]):
        bound_events.append((total_wall, max(last_l[0], l_final), max(last_n[0], nodes_final)))

    times, u_s, l_s, n_s = _resample_trace(incumbent_events, bound_events, total_wall, dt=dt)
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


def _exact_cs_rank(c: int, alpha: float) -> int:
    """Smallest n in {1..c} with n / (c + 1) >= 1 - alpha (exact Decimal)."""
    d_c = Decimal(c + 1)
    d_target = Decimal("1") - Decimal(str(alpha))
    n = int((d_c * d_target).to_integral_value(rounding="ROUND_CEILING"))
    return max(1, n)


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
    """Train LSTM+MLP predictor on training fold and calibrate kappa via Theorem 4.1 on cal fold."""
    t0 = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2 ** 31 - 1))

    # Build training sequences (strictly on training fold)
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
        # Eq. (5) inverse-gap weighting w_theta(t) propto 1 / max(y_theta(t), floor), sum(w) = 1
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

    # Pad into a single batched tensor for fast CPU training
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
            # Exact Eq. (4) average over trajectories of sum_t w_i(t) * (g_hat - y)^2
            loss = torch.sum(Wt[idx] * (g_hat - Yt[idx]) ** 2) / float(len(idx))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            ep_loss += float(loss.item()) * float(len(idx))
        final_loss = ep_loss / float(n_seq)

    net.eval()

    # Exact Theorem 4.1 Conformal Calibration on Calibration Fold (zero leakage!)
    c = len(cal_traces)
    z_vals: List[float] = []
    for i, tr in enumerate(cal_traces):
        ctx_i = cal_ctx[i] if cal_ctx is not None else None
        X_i, g_alg_i = build_clarke_stellato_covariates(
            tr.times, tr.u_series, tr.l_series, tr.nodes_series, cal_z_lp[i], ctx_i, dt=dt
        )
        Z_i_in = ((X_i - feat_mu) / feat_sd).astype(np.float32)
        with torch.no_grad():
            raw_i, _ = net(torch.from_numpy(Z_i_in[None, :, :]))
            sig_i = torch.sigmoid(raw_i[0]).numpy().astype(np.float64)
        g_hat_i = np.where(np.isfinite(g_alg_i), g_alg_i * sig_i, float("inf"))
        # Rolling minimum g_bar_i(t) = min_{0 <= s <= t} g_hat_i(s)
        g_bar_i = np.minimum.accumulate(g_hat_i)

        # Conservative offline discovery time t_i^{cons}(epsilon) using L_{ref,i} <= z*(theta_i)
        l_ref_i = float(cal_l_ref[i])
        if not (math.isfinite(l_ref_i) and l_ref_i > 1e-9):
            z_vals.append(0.0)
            continue
        g_cons_i = np.where(np.isfinite(tr.u_series), (tr.u_series - l_ref_i) / l_ref_i, float("inf"))
        hit_idx = np.where(g_cons_i <= float(epsilon) + 1e-12)[0]
        if hit_idx.size == 0:
            # Conservative fallback: discovery never occurred within horizon -> Z_i = 0.0
            z_vals.append(0.0)
        else:
            first_hit = int(hit_idx[0])
            val = float(g_bar_i[first_hit])
            z_vals.append(val if math.isfinite(val) else 0.0)

    z_sorted = np.sort(np.asarray(z_vals, dtype=np.float64))
    n_rank = _exact_cs_rank(c, alpha)
    if n_rank > c:
        kappa = 0.0
    else:
        # Theorem 4.1 / Lemma 4.2: Z_{[c + 1 - n]} (1-indexed) -> index (c - n) (0-indexed)
        kappa = float(z_sorted[c - n_rank])

    # Exact PAC threshold via binomial tail P(Bin(c, 1 - alpha) >= n_pac) <= beta_cal
    p_keep = float(Decimal("1") - Decimal(str(alpha)))
    n_pac: Optional[int] = None
    for cand in range(1, c + 1):
        if float(stats.binom.sf(cand - 1, c, p_keep)) <= float(beta_cal) + 1e-15:
            n_pac = cand
            break
    kappa_pac = float(z_sorted[c - n_pac]) if n_pac is not None else 0.0

    train_wall = time.monotonic() - t0
    return ClarkeStellatoModel(
        net=net,
        feat_mu=feat_mu,
        feat_sd=feat_sd,
        kappa=kappa,
        kappa_pac=kappa_pac,
        alpha=float(alpha),
        epsilon=float(epsilon),
        dt=float(dt),
        n_cal=c,
        n_rank=n_rank,
        cal_z_values=z_vals,
        train_loss_final=float(final_loss),
        train_wall_sec=float(train_wall),
    )


# =============================================================================
# 3. Online Live-Callback Early Stopping Execution
# =============================================================================

def run_clarke_stellato_online(
    inst: MCNFInstance,
    cs_model: ClarkeStellatoModel,
    z_lp: float,
    context_summary: Optional[np.ndarray],
    budget_sec: float = 30.0,
    warm_start_col_value: Optional[np.ndarray] = None,
    warm_start_overhead_sec: float = 0.0,
    use_pac_kappa: bool = False,
) -> Dict[str, Any]:
    """Run live single-threaded HiGHS with Clarke-Stellato callback early stopping.

    All pre-solve overhead (LP feature extraction + optional NN warm-start) and live LSTM
    inference overhead are strictly metered inside the total wall-clock budget.
    """
    torch.set_num_threads(1)
    kappa = float(cs_model.kappa_pac if use_pac_kappa else cs_model.kappa)
    eps = float(cs_model.epsilon)
    dt = float(cs_model.dt)
    scale = max(abs(float(z_lp)), 1.0)
    w1 = max(1, int(round(1.0 / dt)))
    w3 = max(1, int(round(3.0 / dt)))
    w5 = max(1, int(round(5.0 / dt)))
    ctx_vec = np.asarray(context_summary, dtype=np.float64).ravel() if context_summary is not None else np.zeros(0, dtype=np.float64)

    rem_time = max(0.01, float(budget_sec) - float(warm_start_overhead_sec))
    h, meta = build_mcnf_highs(
        inst,
        lp_relaxation=False,
        warm_start_col_value=warm_start_col_value,
    )
    h.setOptionValue("time_limit", float(rem_time))
    h.setOptionValue("mip_rel_gap", float(eps))

    # Streaming state for causal rolling averages & LSTM hidden state
    u_hist: List[float] = []
    l_hist: List[float] = []
    step_count = [0]
    next_eval_t = [0.0]
    hc_state: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None]
    stop_reason = ["time_limit"]
    stop_time = [float("nan")]
    stop_pred_gap = [float("inf")]
    lstm_wall = [0.0]
    incumbent_events: List[Tuple[float, float]] = []
    bound_events: List[Tuple[float, float, int]] = []
    best_u = [float("inf")]
    best_l = [float("-inf")]
    best_nodes = [0]

    t_offset = float(warm_start_overhead_sec)
    t0 = time.monotonic()

    def _eval_streaming_step(now: float, u_val: float, l_val: float, nodes_val: int) -> bool:
        t_inf0 = time.monotonic()
        has_u = 1.0 if math.isfinite(u_val) else 0.0
        has_l = 1.0 if (math.isfinite(l_val) and l_val > 0.0) else 0.0
        u_c = float(np.clip(u_val / scale, 0.0, 5.0)) if has_u > 0.5 else 2.0
        l_c = float(np.clip(l_val / scale, 0.0, 5.0)) if has_l > 0.5 else 1.0
        u_hist.append(u_c)
        l_hist.append(l_c)

        u_r1 = float(np.mean(u_hist[-w1:]))
        u_r3 = float(np.mean(u_hist[-w3:]))
        u_r5 = float(np.mean(u_hist[-w5:]))
        l_r1 = float(np.mean(l_hist[-w1:]))
        l_r3 = float(np.mean(l_hist[-w3:]))
        l_r5 = float(np.mean(l_hist[-w5:]))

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
                now / 30.0,
                math.log1p(max(now, 0.0)),
                math.log1p(max(float(nodes_val), 0.0)) / 10.0,
            ],
            dtype=np.float64,
        )
        if ctx_vec.size > 0:
            row = np.concatenate([row, ctx_vec])
        z_row = ((row - cs_model.feat_mu) / cs_model.feat_sd).astype(np.float32)

        with torch.no_grad():
            raw, hc_new = cs_model.net(torch.from_numpy(z_row[None, None, :]), hc_state[0])
            hc_state[0] = hc_new
            sig = float(torch.sigmoid(raw[0, 0]).item())
        lstm_wall[0] += time.monotonic() - t_inf0
        step_count[0] += 1

        if math.isfinite(g_alg):
            if g_alg <= eps + 1e-12:
                stop_reason[0] = "deterministic_gap"
                stop_time[0] = now
                stop_pred_gap[0] = g_alg * sig
                return True
            g_hat = g_alg * sig
            if g_hat <= kappa + 1e-12:
                stop_reason[0] = "conformal_early_stop"
                stop_time[0] = now
                stop_pred_gap[0] = g_hat
                return True
        return False

    def _cb(cb_type, message, data_out, data_in, user_data):
        now = t_offset + (time.monotonic() - t0)
        try:
            u = float(data_out.mip_primal_bound)
            l = float(data_out.mip_dual_bound)
            nodes = int(data_out.mip_node_count)
        except Exception:
            return
        if math.isfinite(u) and u < best_u[0] - 1e-9:
            best_u[0] = u
            incumbent_events.append((now, u))
        if math.isfinite(l) and (l > best_l[0] + 1e-9 or nodes > best_nodes[0]):
            best_l[0] = max(best_l[0], l)
            best_nodes[0] = max(best_nodes[0], nodes)
            bound_events.append((now, best_l[0], best_nodes[0]))

        # Advance uniform dt grid steps up to `now`
        while next_eval_t[0] <= now + 1e-9:
            triggered = _eval_streaming_step(next_eval_t[0], best_u[0], best_l[0], best_nodes[0])
            next_eval_t[0] += dt
            if triggered:
                data_in.user_interrupt = 1
                return

    h.setCallback(_cb, None)
    h.startCallback(highspy.cb.HighsCallbackType.kCallbackMipImprovingSolution)
    h.startCallback(highspy.cb.HighsCallbackType.kCallbackMipInterrupt)

    h.run()
    total_wall = t_offset + (time.monotonic() - t0)
    info = h.getInfo()
    sol = h.getSolution()
    status = str(h.modelStatusToString(h.getModelStatus()))

    u_final = float(info.objective_function_value) if getattr(info, "primal_solution_status", 0) == 2 else float("inf")
    l_final = float(info.mip_dual_bound) if math.isfinite(float(info.mip_dual_bound)) else float("-inf")
    nodes_final = int(getattr(info, "mip_node_count", 0))

    if stop_reason[0] == "time_limit":
        if math.isfinite(u_final) and math.isfinite(l_final) and l_final > 1e-9 and (u_final - l_final) / l_final <= eps + 1e-9:
            stop_reason[0] = "deterministic_gap"
            stop_time[0] = total_wall
        else:
            stop_time[0] = total_wall

    return {
        "status": status,
        "stop_reason": stop_reason[0],
        "certified_stopped": stop_reason[0] in ("conformal_early_stop", "deterministic_gap"),
        "stop_time_sec": float(stop_time[0]),
        "total_wall_sec": float(total_wall),
        "warm_start_overhead_sec": float(warm_start_overhead_sec),
        "lstm_overhead_sec": float(lstm_wall[0]),
        "u_final": float(u_final),
        "l_final": float(l_final),
        "nodes_final": int(nodes_final),
        "kappa": float(kappa),
        "stop_pred_gap": float(stop_pred_gap[0]),
        "n_eval_steps": int(step_count[0]),
        "incumbent_events": incumbent_events,
        "bound_events": bound_events,
        "y_final": np.round(np.asarray(sol.col_value[: meta["n_bin"]], dtype=np.float64)).tolist()
        if len(sol.col_value) >= meta["n_bin"]
        else None,
    }
