"""Set-level conformal localization for Strong-Forcing FC-MCNF (Study 2, Regime III).

Implements:
1. Strictly pre-decision, permutation-equivariant arc & node feature extraction (metered
   continuous LP relaxation + graph/economic features).
2. Equivariant arc-probability & aggregate-count predictor with 5-fold task-level OOF
   temperature scaling and strictly training-only OOF 90th-percentile block scales.
3. Four calibrated localization geometries sharing the same frozen predictor & Theorem 1
   conservative witness upper-bound calibration:
     - 'coord_only': coordinate-wise L_inf binary fixing with monotone nearest-value closure.
     - 'lr_only': single-row Conformal Log-Odds Local-Branching Cut
           S_LR(C, y) = sum_e |log(p_e / (1 - p_e))| * |y_e - y_hat_e| <= q_LR + eps_fp
       (always nonempty at y = y_hat, strictly linear in y, with exact Chernoff saddlepoint
       cardinality bound |R_LR(C; tau)| <= inf_{lam>=0} exp(lam*tau) prod_e (1 + exp(-lam*w_e))).
     - 'agg_only': joint coordinate + integer-closed total-arc & node-degree aggregate cuts.
     - 'agg_lr': full joint Conformal Log-Odds Local-Branching + integer-closed total-arc +
       node-degree + coordinate localization (single witness, zero multiple-testing inflation).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize, minimize_scalar
import torch
import torch.nn as nn

from src.benchmarks.optionc_loose_lp_families import (
    MCNFInstance,
    build_mcnf_highs,
    solve_lp_value,
)
from src.stalactite.calibration import (
    CalibrationResult,
    calibrate_pac_binomial,
    calibrate_split_conformal,
)
from src.stalactite.explicit_cuts import _nearest_binary_set, _nearest_int_interval, _union_int_interval

EPS_FP = 1e-9
PROB_CLAMP = 1e-3


# =============================================================================
# 1. Strictly Pre-Decision Permutation-Equivariant Feature Extraction
# =============================================================================

@dataclass
class MCNFPredecisionFeatures:
    """Strictly pre-decision features (continuous LP + network economics) with metered runtime."""

    arc_features: np.ndarray        # (E, D_arc)
    out_deg_features: np.ndarray    # (V, D_node)
    in_deg_features: np.ndarray     # (V, D_node)
    global_features: np.ndarray     # (D_glob,)
    y_lp: np.ndarray                # (E,)
    z_lp: float
    lp_wall_sec: float
    total_wall_sec: float
    out_arcs: List[np.ndarray]
    in_arcs: List[np.ndarray]


def extract_mcnf_predecision_features(
    inst: MCNFInstance,
    deadline_monotonic: Optional[float] = None,
    clock_fn: Callable[[], float] = time.monotonic,
    build_fn: Callable[..., Any] = build_mcnf_highs,
    solve_fn: Callable[..., Any] = solve_lp_value,
) -> MCNFPredecisionFeatures:
    """Solve continuous LP relaxation and build strictly pre-decision features.

    Note on equivariance: architecture uses zero arc IDs and shared arc/node MLP weights, so it is
    permutation-equivariant conditional on the supplied LP solution (under LP degeneracy, an
    arbitrary simplex optimum can depend on column/row ordering).
    If `deadline_monotonic` is supplied, residual time is checked BOTH before AND immediately after
    `build_mcnf_highs(...)` (V2-P1-2), and late outputs are rejected with TimeoutError.
    """
    t0 = clock_fn()
    V, E, K = inst.n_nodes, inst.n_arcs, inst.n_comm

    t_lp0 = clock_fn()
    if deadline_monotonic is not None and float(deadline_monotonic) - t_lp0 <= 1e-4:
        raise TimeoutError("Online deadline exhausted before LP feature model construction.")
    h_lp, _ = build_fn(inst, lp_relaxation=True)
    if deadline_monotonic is not None:
        rem = float(deadline_monotonic) - clock_fn()
        if rem <= 1e-4:
            raise TimeoutError("Online deadline exhausted during LP feature model construction.")
        lp_tl = rem
    else:
        lp_tl = 60.0
    z_lp, x_lp = solve_fn(h_lp, time_limit=lp_tl)
    t_lp_done = clock_fn()
    lp_wall = max(0.0, t_lp_done - t_lp0)
    if deadline_monotonic is not None and t_lp_done > float(deadline_monotonic) + 1e-9:
        raise TimeoutError("LP feature extraction completed after absolute online deadline.")
    if not math.isfinite(z_lp) or x_lp.size < E + E * K + K:
        raise TimeoutError("LP feature extraction did not reach optimality within residual deadline.")

    y_lp = np.clip(np.asarray(x_lp[:E], dtype=np.float64), 0.0, 1.0)
    flow_mat = np.asarray(x_lp[E : E + E * K], dtype=np.float64).reshape(E, K)
    flow_mat = np.maximum(flow_mat, 0.0)
    slack_lp = np.maximum(np.asarray(x_lp[E + E * K : E + E * K + K], dtype=np.float64), 0.0)

    out_arcs_list: List[List[int]] = [[] for _ in range(V)]
    in_arcs_list: List[List[int]] = [[] for _ in range(V)]
    for e in range(E):
        out_arcs_list[int(inst.arc_u[e])].append(e)
        in_arcs_list[int(inst.arc_v[e])].append(e)
    out_arcs = [np.asarray(lst, dtype=np.int32) for lst in out_arcs_list]
    in_arcs = [np.asarray(lst, dtype=np.int32) for lst in in_arcs_list]

    # Node-level demand & LP degrees
    orig_dem = np.zeros(V, dtype=np.float64)
    dest_dem = np.zeros(V, dtype=np.float64)
    orig_cnt = np.zeros(V, dtype=np.float64)
    dest_cnt = np.zeros(V, dtype=np.float64)
    direct_dem = np.zeros(E, dtype=np.float64)
    od_lookup: Dict[Tuple[int, int], float] = {}
    for k in range(K):
        ok, dk, dm = int(inst.comm_o[k]), int(inst.comm_d[k]), float(inst.comm_dem[k])
        orig_dem[ok] += dm
        dest_dem[dk] += dm
        orig_cnt[ok] += 1.0
        dest_cnt[dk] += 1.0
        od_lookup[(ok, dk)] = od_lookup.get((ok, dk), 0.0) + dm
    for e in range(E):
        direct_dem[e] = od_lookup.get((int(inst.arc_u[e]), int(inst.arc_v[e])), 0.0)

    node_out_lp = np.array([float(np.sum(y_lp[a])) if a.size > 0 else 0.0 for a in out_arcs], dtype=np.float64)
    node_in_lp = np.array([float(np.sum(y_lp[a])) if a.size > 0 else 0.0 for a in in_arcs], dtype=np.float64)
    node_out_pos = np.array([float(np.sum(y_lp[a] > 1e-4)) if a.size > 0 else 0.0 for a in out_arcs], dtype=np.float64)
    node_in_pos = np.array([float(np.sum(y_lp[a] > 1e-4)) if a.size > 0 else 0.0 for a in in_arcs], dtype=np.float64)
    node_out_frac = np.array([float(np.sum((y_lp[a] > 1e-4) & (y_lp[a] < 1.0 - 1e-4))) if a.size > 0 else 0.0 for a in out_arcs], dtype=np.float64)
    node_in_frac = np.array([float(np.sum((y_lp[a] > 1e-4) & (y_lp[a] < 1.0 - 1e-4))) if a.size > 0 else 0.0 for a in in_arcs], dtype=np.float64)
    node_out_deg_cap = np.array([float(len(a)) for a in out_arcs], dtype=np.float64)
    node_in_deg_cap = np.array([float(len(a)) for a in in_arcs], dtype=np.float64)

    tot_dem = max(float(np.sum(inst.comm_dem)), 1e-6)
    mean_f = max(float(np.mean(inst.fixed_cost)), 1e-6)
    mean_c = max(float(np.mean(inst.var_cost)), 1e-6)
    mean_u = max(float(np.mean(inst.arc_cap)), 1e-6)
    unit_full = inst.fixed_cost / np.maximum(inst.arc_cap, 1e-6) + inst.var_cost
    mean_uf = max(float(np.mean(unit_full)), 1e-6)
    z_lp_safe = max(float(z_lp), 1e-6)

    tot_flow_e = np.sum(flow_mat, axis=1)
    util_e = tot_flow_e / np.maximum(inst.arc_cap, 1e-6)
    n_comm_active_e = np.sum(flow_mat > 1e-4, axis=1) / max(float(K), 1.0)
    comm_share = flow_mat / np.maximum(inst.comm_dem[None, :], 1e-6)
    max_comm_share_e = np.max(comm_share, axis=1)
    mean_comm_share_e = np.sum(comm_share, axis=1) / np.maximum(np.sum(flow_mat > 1e-4, axis=1), 1.0)

    # Equivariant local rank/share within incident out-arcs & in-arcs
    out_share_e = np.zeros(E, dtype=np.float64)
    in_share_e = np.zeros(E, dtype=np.float64)
    out_max_e = np.zeros(E, dtype=np.float64)
    in_max_e = np.zeros(E, dtype=np.float64)
    out_fc_ratio_e = np.zeros(E, dtype=np.float64)
    in_fc_ratio_e = np.zeros(E, dtype=np.float64)
    for e in range(E):
        u, v = int(inst.arc_u[e]), int(inst.arc_v[e])
        oa, ia = out_arcs[u], in_arcs[v]
        out_share_e[e] = y_lp[e] / max(node_out_lp[u], 1e-6)
        in_share_e[e] = y_lp[e] / max(node_in_lp[v], 1e-6)
        out_max_e[e] = float(np.max(y_lp[oa])) if oa.size > 0 else 0.0
        in_max_e[e] = float(np.max(y_lp[ia])) if ia.size > 0 else 0.0
        out_fc_ratio_e[e] = inst.fixed_cost[e] / max(float(np.mean(inst.fixed_cost[oa])), 1e-6)
        in_fc_ratio_e[e] = inst.fixed_cost[e] / max(float(np.mean(inst.fixed_cost[ia])), 1e-6)

    sum_y_lp = float(np.sum(y_lp))
    n_pos_lp = float(np.sum(y_lp > 1e-4))
    n_frac_lp = float(np.sum((y_lp > 1e-4) & (y_lp < 1.0 - 1e-4)))
    n_high_lp = float(np.sum(y_lp >= 0.85))
    sum_ent_lp = float(np.sum(y_lp * (1.0 - y_lp)))
    tot_slack_ratio = float(np.sum(slack_lp)) / tot_dem

    arc_feats = np.column_stack(
        [
            y_lp,
            np.sqrt(np.maximum(y_lp, 0.0)),
            y_lp ** 2,
            (y_lp > 1e-4).astype(np.float64),
            (y_lp > 0.15).astype(np.float64),
            (y_lp > 0.50).astype(np.float64),
            (y_lp > 0.85).astype(np.float64),
            y_lp * (1.0 - y_lp),
            util_e,
            np.minimum(util_e / np.maximum(y_lp, 1e-4), 2.0) * (y_lp > 1e-4),
            n_comm_active_e,
            max_comm_share_e,
            mean_comm_share_e,
            (inst.fixed_cost * y_lp) / z_lp_safe * E,
            (inst.var_cost * tot_flow_e) / np.maximum(inst.fixed_cost, 1e-6),
            inst.fixed_cost / mean_f,
            inst.var_cost / mean_c,
            inst.arc_cap / mean_u,
            unit_full / mean_uf,
            direct_dem / np.maximum(inst.arc_cap, 1e-6),
            (direct_dem > 0.0).astype(np.float64),
            orig_dem[inst.arc_u] / tot_dem * V,
            dest_dem[inst.arc_v] / tot_dem * V,
            node_out_lp[inst.arc_u],
            node_in_lp[inst.arc_v],
            out_share_e,
            in_share_e,
            y_lp - out_max_e,
            y_lp - in_max_e,
            out_fc_ratio_e,
            in_fc_ratio_e,
            node_out_deg_cap[inst.arc_u] / max(float(E) / V, 1.0),
            node_in_deg_cap[inst.arc_v] / max(float(E) / V, 1.0),
            np.full(E, sum_y_lp / max(float(E), 1.0), dtype=np.float64),
            np.full(E, n_frac_lp / max(float(E), 1.0), dtype=np.float64),
        ]
    ).astype(np.float64)

    out_deg_feats = np.column_stack(
        [
            node_out_lp,
            node_out_pos,
            node_out_frac,
            np.ceil(np.maximum(node_out_lp - 1e-6, 0.0)),
            orig_dem / np.maximum(np.array([float(np.mean(inst.arc_cap[a])) if a.size > 0 else mean_u for a in out_arcs]), 1e-6),
            orig_cnt / max(float(K) / V, 1.0),
            node_out_deg_cap,
            np.array([float(np.max(y_lp[a])) if a.size > 0 else 0.0 for a in out_arcs]),
        ]
    ).astype(np.float64)

    in_deg_feats = np.column_stack(
        [
            node_in_lp,
            node_in_pos,
            node_in_frac,
            np.ceil(np.maximum(node_in_lp - 1e-6, 0.0)),
            dest_dem / np.maximum(np.array([float(np.mean(inst.arc_cap[a])) if a.size > 0 else mean_u for a in in_arcs]), 1e-6),
            dest_cnt / max(float(K) / V, 1.0),
            node_in_deg_cap,
            np.array([float(np.max(y_lp[a])) if a.size > 0 else 0.0 for a in in_arcs]),
        ]
    ).astype(np.float64)

    glob_feats = np.array(
        [
            sum_y_lp,
            n_pos_lp,
            n_frac_lp,
            n_high_lp,
            sum_ent_lp,
            float(np.sum(np.ceil(np.maximum(node_out_lp - 1e-6, 0.0)))),
            float(np.sum(np.ceil(np.maximum(node_in_lp - 1e-6, 0.0)))),
            tot_dem / max(mean_u * E, 1e-6),
            float(np.std(inst.comm_dem) / max(float(np.mean(inst.comm_dem)), 1e-6)),
            float(np.std(inst.fixed_cost) / mean_f),
            tot_slack_ratio,
            float(z_lp / max(mean_f * E, 1e-6)),
        ],
        dtype=np.float64,
    )

    total_wall = time.monotonic() - t0
    return MCNFPredecisionFeatures(
        arc_features=arc_feats,
        out_deg_features=out_deg_feats,
        in_deg_features=in_deg_feats,
        global_features=glob_feats,
        y_lp=y_lp,
        z_lp=float(z_lp),
        lp_wall_sec=float(lp_wall),
        total_wall_sec=float(total_wall),
        out_arcs=out_arcs,
        in_arcs=in_arcs,
    )


# =============================================================================
# 2. Equivariant Arc-Probability & Aggregate-Count Predictor
# =============================================================================

class _EquivariantArcMLP(nn.Module):
    """Residual 2-layer equivariant MLP mapping standardized per-arc features -> logit."""

    def __init__(self, d_in: int, hidden: int = 64) -> None:
        super().__init__()
        self.linear_skip = nn.Linear(d_in, 1)
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.linear_skip(x) + self.net(x)).squeeze(-1)


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float = 5.0) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    mu = np.mean(X, axis=0)
    sd = np.maximum(np.std(X, axis=0), 1e-6)
    Z = (X - mu) / sd
    d = Z.shape[1]
    y_mean = float(np.mean(y))
    w = np.linalg.solve(Z.T @ Z + float(alpha) * np.eye(d), Z.T @ (y - y_mean))
    return w, y_mean, mu, sd


def _predict_ridge(X: np.ndarray, params: Tuple[np.ndarray, float, np.ndarray, np.ndarray]) -> np.ndarray:
    w, y_mean, mu, sd = params
    return ((X - mu) / sd) @ w + y_mean


def _train_arc_mlp(
    X_trn: np.ndarray,
    y_trn: np.ndarray,
    seed: int = 0,
    hidden: int = 64,
    epochs: int = 160,
    lr: float = 3e-3,
    weight_decay: float = 2e-2,
) -> Tuple[_EquivariantArcMLP, np.ndarray, np.ndarray]:
    torch.set_num_threads(1)
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2 ** 31 - 1))

    mu = np.mean(X_trn, axis=0)
    sd = np.maximum(np.std(X_trn, axis=0), 1e-6)
    Z = ((X_trn - mu) / sd).astype(np.float32)
    Y = y_trn.astype(np.float32)

    model = _EquivariantArcMLP(Z.shape[1], hidden=hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    Xt = torch.from_numpy(Z)
    Yt = torch.from_numpy(Y)
    n = Xt.shape[0]
    batch = min(256, max(64, n // 8))
    rng = np.random.default_rng(int(seed) + 17)

    model.train()
    for _ in range(int(epochs)):
        perm = rng.permutation(n)
        for s in range(0, n, batch):
            idx = perm[s : s + batch]
            opt.zero_grad()
            logits = model(Xt[idx])
            loss = loss_fn(logits, Yt[idx])
            loss.backward()
            opt.step()

    model.eval()
    return model, mu, sd


def _predict_arc_logits(model: _EquivariantArcMLP, mu: np.ndarray, sd: np.ndarray, X: np.ndarray) -> np.ndarray:
    Z = ((X - mu) / sd).astype(np.float32)
    with torch.no_grad():
        logits = model(torch.from_numpy(Z)).numpy().astype(np.float64)
    return logits


def _sigmoid_clamped(logits: np.ndarray, temp: float = 1.0, bias: float = 0.0) -> np.ndarray:
    z = np.clip(logits / max(float(temp), 1e-3) + float(bias), -30.0, 30.0)
    p = 1.0 / (1.0 + np.exp(-z))
    return np.clip(p, PROB_CLAMP, 1.0 - PROB_CLAMP)


def _fit_temperature_scaling(oof_logits: np.ndarray, oof_y: np.ndarray) -> Tuple[float, float]:
    """Fit (temperature, bias) minimizing held-out binary NLL on OOF predictions."""
    y = oof_y.astype(np.float64)

    def _nll(params: np.ndarray) -> float:
        log_t, b = float(params[0]), float(params[1])
        t = math.exp(np.clip(log_t, -2.5, 2.5))
        p = _sigmoid_clamped(oof_logits, temp=t, bias=b)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize(_nll, x0=np.array([0.0, 0.0]), method="BFGS")
    t_opt = math.exp(float(np.clip(res.x[0], -2.5, 2.5)))
    b_opt = float(res.x[1])
    return t_opt, b_opt


@dataclass
class MCNFPrediction:
    p_arc: np.ndarray            # (E,) clamped in [PROB_CLAMP, 1-PROB_CLAMP]
    mu_total: float              # predicted total open arcs
    mu_out_deg: np.ndarray       # (V,) predicted node out-degrees
    mu_in_deg: np.ndarray        # (V,) predicted node in-degrees
    predict_wall_sec: float


def _compute_backbone_prior_feats(trn_ys: Sequence[np.ndarray], alpha0: float = 0.5) -> np.ndarray:
    """Compute strictly training-fold Beta-Binomial empirical-Bayes prior features per arc (E, 3)."""
    mat = np.vstack([np.round(np.asarray(y, dtype=np.float64)).ravel() for y in trn_ys])
    n_obs = float(mat.shape[0])
    p_bar = (np.sum(mat, axis=0) + float(alpha0)) / (n_obs + 2.0 * float(alpha0))
    p_bar = np.clip(p_bar, 1e-4, 1.0 - 1e-4)
    logit_bar = np.log(p_bar / (1.0 - p_bar))
    var_bar = p_bar * (1.0 - p_bar)
    return np.column_stack([logit_bar, p_bar, var_bar]).astype(np.float64)


def _augment_arc_feats(arc_feats: np.ndarray, prior_feats: Optional[np.ndarray]) -> np.ndarray:
    if prior_feats is None:
        return arc_feats
    return np.hstack([arc_feats, prior_feats]).astype(np.float64)


@dataclass
class MCNFLocalizationModel:
    """Frozen trained equivariant (+ optional empirical-Bayes backbone prior) predictor."""

    arc_model: _EquivariantArcMLP
    arc_mu: np.ndarray
    arc_sd: np.ndarray
    temp: float
    logit_bias: float
    total_ridge: Tuple[np.ndarray, float, np.ndarray, np.ndarray]
    out_deg_ridge: Tuple[np.ndarray, float, np.ndarray, np.ndarray]
    in_deg_ridge: Tuple[np.ndarray, float, np.ndarray, np.ndarray]
    oof_scales: Dict[str, float]
    oof_diagnostics: Dict[str, float]
    backbone_prior_feats: Optional[np.ndarray] = None

    def predict(self, feats: MCNFPredecisionFeatures) -> MCNFPrediction:
        t0 = time.monotonic()
        X_arc = _augment_arc_feats(feats.arc_features, self.backbone_prior_feats)
        logits = _predict_arc_logits(self.arc_model, self.arc_mu, self.arc_sd, X_arc)
        p_arc = _sigmoid_clamped(logits, temp=self.temp, bias=self.logit_bias)
        mu_tot = float(_predict_ridge(feats.global_features[None, :], self.total_ridge)[0])
        mu_out = _predict_ridge(feats.out_deg_features, self.out_deg_ridge)
        mu_in = _predict_ridge(feats.in_deg_features, self.in_deg_ridge)
        return MCNFPrediction(
            p_arc=p_arc,
            mu_total=float(np.clip(mu_tot, 0.0, float(p_arc.size))),
            mu_out_deg=np.clip(mu_out, 0.0, np.array([len(a) for a in feats.out_arcs], dtype=np.float64)),
            mu_in_deg=np.clip(mu_in, 0.0, np.array([len(a) for a in feats.in_arcs], dtype=np.float64)),
            predict_wall_sec=float(time.monotonic() - t0),
        )


def compute_mcnf_score_components(
    y_bin: np.ndarray,
    pred: MCNFPrediction,
    feats: MCNFPredecisionFeatures,
) -> Dict[str, float]:
    """Compute all raw nonconformity score components on the SAME binary witness y."""
    yb = np.round(np.asarray(y_bin, dtype=np.float64).ravel())
    p = np.clip(np.asarray(pred.p_arc, dtype=np.float64).ravel(), PROB_CLAMP, 1.0 - PROB_CLAMP)
    y_hat = (p >= 0.5).astype(np.float64)
    w_lr = np.abs(np.log(p / (1.0 - p)))

    raw_ind = float(np.max(np.abs(yb - p)))
    raw_lr = float(np.sum(w_lr * np.abs(yb - y_hat)))
    raw_ham = float(np.sum(np.abs(yb - y_hat)))
    raw_tot = abs(float(np.sum(yb)) - float(pred.mu_total))

    deg_res: List[float] = []
    for v, arr in enumerate(feats.out_arcs):
        if arr.size > 0:
            deg_res.append(abs(float(np.sum(yb[arr])) - float(pred.mu_out_deg[v])))
    for v, arr in enumerate(feats.in_arcs):
        if arr.size > 0:
            deg_res.append(abs(float(np.sum(yb[arr])) - float(pred.mu_in_deg[v])))
    raw_deg = float(max(deg_res)) if deg_res else 0.0

    return {
        "raw_ind": raw_ind,
        "raw_lr": raw_lr,
        "raw_ham": raw_ham,
        "raw_tot": raw_tot,
        "raw_deg": raw_deg,
    }


def evaluate_mcnf_variant_score(
    comps: Dict[str, float],
    oof_scales: Dict[str, float],
    variant: str,
    scale_floor: float = 1e-3,
) -> float:
    """Evaluate single joint nonconformity score for a chosen localization geometry."""
    s_ind = max(float(oof_scales["s_ind"]), scale_floor)
    s_lr = max(float(oof_scales["s_lr"]), scale_floor)
    s_tot = max(float(oof_scales["s_tot"]), scale_floor)
    s_deg = max(float(oof_scales["s_deg"]), scale_floor)

    if variant == "coord_only":
        return float(comps["raw_ind"])
    if variant == "lr_only":
        return float(comps["raw_lr"])
    if variant == "ham_only":
        return float(comps["raw_ham"])
    if variant == "agg_only":
        return float(max(comps["raw_ind"] / s_ind, comps["raw_tot"] / s_tot, comps["raw_deg"] / s_deg))
    if variant == "agg_lr":
        return float(
            max(
                comps["raw_lr"] / s_lr,
                comps["raw_tot"] / s_tot,
                comps["raw_deg"] / s_deg,
                comps["raw_ind"] / s_ind,
            )
        )
    if variant == "lr_tot":
        return float(max(comps["raw_lr"] / s_lr, comps["raw_tot"] / s_tot))
    if variant == "coord_lr":
        return float(max(comps["raw_ind"] / s_ind, comps["raw_lr"] / s_lr))
    raise ValueError(f"Unknown MCNF localization variant={variant!r}")


def train_mcnf_localization_model(
    trn_feats: Sequence[MCNFPredecisionFeatures],
    trn_ys: Sequence[np.ndarray],
    seed: int = 0,
    n_oof_folds: int = 5,
    hidden: int = 64,
    epochs: int = 160,
    include_backbone_prior: bool = True,
) -> MCNFLocalizationModel:
    """Train predictor + 5-fold task-level OOF temperature & block scales (zero cal leakage)."""
    n_trn = len(trn_feats)
    if n_trn < 5:
        raise ValueError(f"Need at least 5 training tasks for OOF calibration, got {n_trn}")

    # Task-level k-fold split
    rng = np.random.default_rng(int(seed) + 101)
    perm = rng.permutation(n_trn)
    folds = np.array_split(perm, min(n_oof_folds, n_trn))

    oof_logits_list: List[np.ndarray] = [np.empty(0) for _ in range(n_trn)]
    oof_tot_preds = np.zeros(n_trn, dtype=np.float64)
    oof_out_preds: List[np.ndarray] = [np.empty(0) for _ in range(n_trn)]
    oof_in_preds: List[np.ndarray] = [np.empty(0) for _ in range(n_trn)]

    for f_idx, val_idx in enumerate(folds):
        val_set = set(int(i) for i in val_idx.tolist())
        tr_idx = [i for i in range(n_trn) if i not in val_set]

        prior_f = _compute_backbone_prior_feats([trn_ys[i] for i in tr_idx]) if include_backbone_prior else None
        X_arc_tr = np.vstack([_augment_arc_feats(trn_feats[i].arc_features, prior_f) for i in tr_idx])
        y_arc_tr = np.concatenate([np.round(trn_ys[i]) for i in tr_idx])
        m_f, mu_f, sd_f = _train_arc_mlp(X_arc_tr, y_arc_tr, seed=seed + 1000 + f_idx, hidden=hidden, epochs=epochs)

        X_glob_tr = np.vstack([trn_feats[i].global_features for i in tr_idx])
        y_tot_tr = np.array([float(np.sum(np.round(trn_ys[i]))) for i in tr_idx], dtype=np.float64)
        tot_r = _fit_ridge(X_glob_tr, y_tot_tr, alpha=5.0)

        X_out_tr = np.vstack([trn_feats[i].out_deg_features for i in tr_idx])
        y_out_tr = np.concatenate(
            [np.array([float(np.sum(np.round(trn_ys[i])[a])) if a.size > 0 else 0.0 for a in trn_feats[i].out_arcs]) for i in tr_idx]
        )
        out_r = _fit_ridge(X_out_tr, y_out_tr, alpha=5.0)

        X_in_tr = np.vstack([trn_feats[i].in_deg_features for i in tr_idx])
        y_in_tr = np.concatenate(
            [np.array([float(np.sum(np.round(trn_ys[i])[a])) if a.size > 0 else 0.0 for a in trn_feats[i].in_arcs]) for i in tr_idx]
        )
        in_r = _fit_ridge(X_in_tr, y_in_tr, alpha=5.0)

        for i in val_idx.tolist():
            X_val_i = _augment_arc_feats(trn_feats[i].arc_features, prior_f)
            oof_logits_list[i] = _predict_arc_logits(m_f, mu_f, sd_f, X_val_i)
            oof_tot_preds[i] = float(_predict_ridge(trn_feats[i].global_features[None, :], tot_r)[0])
            oof_out_preds[i] = _predict_ridge(trn_feats[i].out_deg_features, out_r)
            oof_in_preds[i] = _predict_ridge(trn_feats[i].in_deg_features, in_r)

    all_oof_logits = np.concatenate(oof_logits_list)
    all_oof_y = np.concatenate([np.round(y) for y in trn_ys])
    temp, logit_bias = _fit_temperature_scaling(all_oof_logits, all_oof_y)

    # Compute OOF score components for 90th-percentile training-only block scales
    oof_raw = {"raw_ind": [], "raw_lr": [], "raw_ham": [], "raw_tot": [], "raw_deg": []}
    for i in range(n_trn):
        p_i = _sigmoid_clamped(oof_logits_list[i], temp=temp, bias=logit_bias)
        pred_i = MCNFPrediction(
            p_arc=p_i,
            mu_total=float(np.clip(oof_tot_preds[i], 0.0, float(p_i.size))),
            mu_out_deg=np.clip(oof_out_preds[i], 0.0, np.array([len(a) for a in trn_feats[i].out_arcs], dtype=np.float64)),
            mu_in_deg=np.clip(oof_in_preds[i], 0.0, np.array([len(a) for a in trn_feats[i].in_arcs], dtype=np.float64)),
            predict_wall_sec=0.0,
        )
        c_i = compute_mcnf_score_components(trn_ys[i], pred_i, trn_feats[i])
        for k in oof_raw:
            oof_raw[k].append(c_i[k])

    oof_scales = {
        "s_ind": max(float(np.quantile(oof_raw["raw_ind"], 0.90)), 0.05),
        "s_lr": max(float(np.quantile(oof_raw["raw_lr"], 0.90)), 0.25),
        "s_ham": max(float(np.quantile(oof_raw["raw_ham"], 0.90)), 1.0),
        "s_tot": max(float(np.quantile(oof_raw["raw_tot"], 0.90)), 0.5),
        "s_deg": max(float(np.quantile(oof_raw["raw_deg"], 0.90)), 0.5),
    }

    p_oof_all = _sigmoid_clamped(all_oof_logits, temp=temp, bias=logit_bias)
    oof_acc = float(np.mean((p_oof_all >= 0.5) == (all_oof_y >= 0.5)))
    oof_nll = float(-np.mean(all_oof_y * np.log(p_oof_all) + (1.0 - all_oof_y) * np.log(1.0 - p_oof_all)))
    oof_diag = {
        "oof_arc_accuracy": oof_acc,
        "oof_arc_nll": oof_nll,
        "oof_temp": float(temp),
        "oof_logit_bias": float(logit_bias),
        "oof_raw_lr_mean": float(np.mean(oof_raw["raw_lr"])),
        "oof_raw_lr_q90": float(np.quantile(oof_raw["raw_lr"], 0.90)),
        "oof_raw_ham_mean": float(np.mean(oof_raw["raw_ham"])),
        "oof_raw_tot_mae": float(np.mean(oof_raw["raw_tot"])),
        "oof_raw_deg_q90": float(np.quantile(oof_raw["raw_deg"], 0.90)),
    }

    # Final full-training-fold fit
    prior_all = _compute_backbone_prior_feats(trn_ys) if include_backbone_prior else None
    X_arc_all = np.vstack([_augment_arc_feats(f.arc_features, prior_all) for f in trn_feats])
    y_arc_all = np.concatenate([np.round(y) for y in trn_ys])
    arc_model, arc_mu, arc_sd = _train_arc_mlp(X_arc_all, y_arc_all, seed=seed + 777, hidden=hidden, epochs=epochs)

    X_glob_all = np.vstack([f.global_features for f in trn_feats])
    y_tot_all = np.array([float(np.sum(np.round(y))) for y in trn_ys], dtype=np.float64)
    total_ridge = _fit_ridge(X_glob_all, y_tot_all, alpha=5.0)

    X_out_all = np.vstack([f.out_deg_features for f in trn_feats])
    y_out_all = np.concatenate(
        [np.array([float(np.sum(np.round(trn_ys[i])[a])) if a.size > 0 else 0.0 for a in trn_feats[i].out_arcs]) for i in range(n_trn)]
    )
    out_deg_ridge = _fit_ridge(X_out_all, y_out_all, alpha=5.0)

    X_in_all = np.vstack([f.in_deg_features for f in trn_feats])
    y_in_all = np.concatenate(
        [np.array([float(np.sum(np.round(trn_ys[i])[a])) if a.size > 0 else 0.0 for a in trn_feats[i].in_arcs]) for i in range(n_trn)]
    )
    in_deg_ridge = _fit_ridge(X_in_all, y_in_all, alpha=5.0)

    return MCNFLocalizationModel(
        arc_model=arc_model,
        arc_mu=arc_mu,
        arc_sd=arc_sd,
        temp=temp,
        logit_bias=logit_bias,
        total_ridge=total_ridge,
        out_deg_ridge=out_deg_ridge,
        in_deg_ridge=in_deg_ridge,
        oof_scales=oof_scales,
        oof_diagnostics=oof_diag,
        backbone_prior_feats=prior_all,
    )


# =============================================================================
# 3. Conformal Calibration, Exact Chernoff Cardinality & Solver Cut Export
# =============================================================================

@dataclass(frozen=True)
class MCNFCalibratedSpec:
    variant: str
    q_hat: float
    calibration_result: CalibrationResult
    pac_result: CalibrationResult
    oof_scales: Dict[str, float]
    delta_cut: float
    r_cut: float


def calibrate_mcnf_localization(
    model: MCNFLocalizationModel,
    cal_feats: Sequence[MCNFPredecisionFeatures],
    cal_witness_ys: Sequence[Optional[np.ndarray]],
    cal_witness_verified: Sequence[bool],
    variant: str = "agg_lr",
    delta_cut: float = 0.05,
    beta_cal: float = 0.05,
    r_cut: float = 0.01,
) -> MCNFCalibratedSpec:
    """Theorem 1 split-conformal & PAC calibration preserving +inf for unverified witnesses."""
    scores: List[float] = []
    for f_i, y_i, ok_i in zip(cal_feats, cal_witness_ys, cal_witness_verified):
        if (not ok_i) or (y_i is None):
            scores.append(float("inf"))
            continue
        pred_i = model.predict(f_i)
        comps_i = compute_mcnf_score_components(y_i, pred_i, f_i)
        scores.append(evaluate_mcnf_variant_score(comps_i, model.oof_scales, variant=variant))

    cal_res = calibrate_split_conformal(scores, delta_cut=delta_cut)
    pac_res = calibrate_pac_binomial(scores, delta_cut=delta_cut, beta_cal=beta_cal)
    return MCNFCalibratedSpec(
        variant=variant,
        q_hat=float(cal_res.q_hat),
        calibration_result=cal_res,
        pac_result=pac_res,
        oof_scales=dict(model.oof_scales),
        delta_cut=float(delta_cut),
        r_cut=float(r_cut),
    )


def chernoff_lr_log2_cardinality_bound(p_arc: np.ndarray, tau: float) -> float:
    """Conservative numerical Theorem 2(b) Chernoff upper bound on log2(|R_LR(C; tau)|).

    For any lambda >= 0:
      |R_LR(C; tau)| <= exp(lambda * tau) * prod_e (1 + exp(-lambda * w_e)),
    where w_e = |log(p_e / (1 - p_e))|. Handles exact tau=0 limit (ties w_e == 0)
    and searches lambda in [0, 100] (always valid conservative upper bound <= E).
    """
    p = np.clip(np.asarray(p_arc, dtype=np.float64).ravel(), PROB_CLAMP, 1.0 - PROB_CLAMP)
    E = int(p.size)
    if not math.isfinite(float(tau)):
        return float(E)
    tau_f = max(0.0, float(tau))
    w = np.abs(np.log(p / (1.0 - p)))
    if tau_f <= 0.0:
        # Exact limit as lambda -> +inf: only coordinates with w_e == 0 can take both values
        return float(np.sum(w <= 1e-15))

    def _obj(lam: float) -> float:
        lw = lam * w
        term = np.log1p(np.exp(-np.minimum(lw, 500.0)))
        return float(lam * tau_f + np.sum(term))

    # Coarse log-grid + bounded refinement to avoid missing steep saddlepoints
    grid = np.concatenate(([0.0], np.geomspace(1e-3, 100.0, 25)))
    vals = [_obj(float(g)) for g in grid]
    best_idx = int(np.argmin(vals))
    lo = float(grid[max(0, best_idx - 1)])
    hi = float(grid[min(len(grid) - 1, best_idx + 1)])
    res = minimize_scalar(_obj, bounds=(lo, hi), method="bounded")
    best_nat = min(float(E) * math.log(2.0), float(res.fun), min(vals), _obj(1.0), _obj(0.0))
    return float(best_nat / math.log(2.0))


@dataclass
class MCNFExportedCuts:
    variant: str
    q_hat: float
    is_full_domain: bool
    bin_lb: np.ndarray                                             # (E,)
    bin_ub: np.ndarray                                             # (E,)
    extra_aggregate_rows: List[Tuple[np.ndarray, float, float]]
    extra_weighted_rows: List[Tuple[np.ndarray, np.ndarray, float, float]]
    n_fixed_binaries: int
    n_fixed_by_coord: int
    n_fixed_by_lr: int
    q_lr_eff: Optional[float]
    q_lr_padded: Optional[float]
    chernoff_log2_card_bound: float


def export_mcnf_cuts(
    pred: MCNFPrediction,
    feats: MCNFPredecisionFeatures,
    spec: MCNFCalibratedSpec,
    use_pac_quantile: bool = False,
) -> MCNFExportedCuts:
    """Translate calibrated conformal quantile into exact solver bounds & linear inequalities."""
    p = np.clip(np.asarray(pred.p_arc, dtype=np.float64).ravel(), PROB_CLAMP, 1.0 - PROB_CLAMP)
    E = int(p.size)
    y_hat = (p >= 0.5).astype(np.float64)
    w_lr = np.abs(np.log(p / (1.0 - p)))

    q_val = float(spec.pac_result.q_hat if use_pac_quantile else spec.q_hat)
    bin_lb = np.zeros(E, dtype=np.float64)
    bin_ub = np.ones(E, dtype=np.float64)
    agg_rows: List[Tuple[np.ndarray, float, float]] = []
    wt_rows: List[Tuple[np.ndarray, np.ndarray, float, float]] = []

    if not math.isfinite(q_val):
        return MCNFExportedCuts(
            variant=spec.variant,
            q_hat=q_val,
            is_full_domain=True,
            bin_lb=bin_lb,
            bin_ub=bin_ub,
            extra_aggregate_rows=[],
            extra_weighted_rows=[],
            n_fixed_binaries=0,
            n_fixed_by_coord=0,
            n_fixed_by_lr=0,
            q_lr_eff=None,
            q_lr_padded=None,
            chernoff_log2_card_bound=float(E),
        )

    var = spec.variant
    sc = spec.oof_scales
    n_fix_coord = 0
    n_fix_lr = 0
    q_lr_eff: Optional[float] = None
    q_lr_padded: Optional[float] = None

    # 1. Coordinate-wise binary fixing with monotone nearest-value closure B_e(C) U N_e(p_e)
    if var in ("coord_only", "coord_lr", "agg_only", "agg_lr"):
        q_ind = q_val if var == "coord_only" else q_val * max(float(sc["s_ind"]), 1e-3)
        if q_ind < 1.0:
            for e in range(E):
                raw_allowed = [b for b in (0, 1) if abs(float(b) - float(p[e])) <= q_ind + EPS_FP]
                nearest = _nearest_binary_set(float(p[e]), (0, 1))
                allowed = sorted(set(raw_allowed) | set(nearest))
                bin_lb[e] = float(min(allowed))
                bin_ub[e] = float(max(allowed))
                if len(allowed) == 1:
                    n_fix_coord += 1

    # 2. Single-row Conformal Log-Odds Local-Branching Cut (Theorem 2(b))
    # Uses one unified padded effective threshold tau_eff = q_lr + EPS_FP identically in:
    #   (a) exported linear row, (b) implied coordinate fixing w_e > tau_eff, and (c) Chernoff upper bound.
    if var in ("lr_only", "coord_lr", "agg_lr", "lr_tot"):
        q_lr = q_val if var == "lr_only" else q_val * max(float(sc["s_lr"]), 1e-3)
        q_lr_eff = float(q_lr)
        q_lr_padded = float(q_lr + EPS_FP)
        # Exact linear form: sum_e log((1 - p_e) / p_e) * y_e <= tau_eff - sum_{e: y_hat_e=1} w_e
        coeffs = np.log((1.0 - p) / p)
        rhs = float(q_lr_padded - float(np.sum(w_lr[y_hat >= 0.5])))
        wt_rows.append((np.arange(E, dtype=np.int32), coeffs, float("-inf"), rhs))
        # Propagate exact implied coordinate fixings where w_e > tau_eff
        for e in range(E):
            if w_lr[e] > q_lr_padded:
                v_fix = float(y_hat[e])
                if bin_lb[e] == 0.0 and bin_ub[e] == 1.0:
                    n_fix_lr += 1
                bin_lb[e] = v_fix
                bin_ub[e] = v_fix

    # 3. Optional unweighted Hamming local-branching cut (ablation baseline)
    if var == "ham_only":
        k_ham = int(math.floor(q_val + EPS_FP))
        if k_ham < E:
            coeffs = np.where(y_hat >= 0.5, -1.0, 1.0)
            rhs = float(k_ham - int(np.sum(y_hat >= 0.5)))
            wt_rows.append((np.arange(E, dtype=np.int32), coeffs, float("-inf"), rhs))

    # 4. Integer-closed total-arc & node-degree aggregate cuts (monotone nearest-int union hull)
    if var in ("agg_only", "agg_lr", "lr_tot"):
        q_tot = q_val * max(float(sc["s_tot"]), 1e-3)
        raw_lo = int(math.ceil(pred.mu_total - q_tot - EPS_FP))
        raw_hi = int(math.floor(pred.mu_total + q_tot + EPS_FP))
        n_lo, n_hi = _nearest_int_interval(pred.mu_total, E)
        lo_t, hi_t = _union_int_interval(max(0, raw_lo), min(E, raw_hi), n_lo, n_hi)
        if lo_t > 0 or hi_t < E:
            agg_rows.append((np.arange(E, dtype=np.int32), float(lo_t), float(hi_t)))

    if var in ("agg_only", "agg_lr"):
        q_deg = q_val * max(float(sc["s_deg"]), 1e-3)
        for v, arr in enumerate(feats.out_arcs):
            deg_cap = int(arr.size)
            if deg_cap <= 1:
                continue
            mu_v = float(pred.mu_out_deg[v])
            raw_lo = int(math.ceil(mu_v - q_deg - EPS_FP))
            raw_hi = int(math.floor(mu_v + q_deg + EPS_FP))
            n_lo, n_hi = _nearest_int_interval(mu_v, deg_cap)
            lo_v, hi_v = _union_int_interval(max(0, raw_lo), min(deg_cap, raw_hi), n_lo, n_hi)
            if lo_v > 0 or hi_v < deg_cap:
                agg_rows.append((arr.astype(np.int32), float(lo_v), float(hi_v)))
        for v, arr in enumerate(feats.in_arcs):
            deg_cap = int(arr.size)
            if deg_cap <= 1:
                continue
            mu_v = float(pred.mu_in_deg[v])
            raw_lo = int(math.ceil(mu_v - q_deg - EPS_FP))
            raw_hi = int(math.floor(mu_v + q_deg + EPS_FP))
            n_lo, n_hi = _nearest_int_interval(mu_v, deg_cap)
            lo_v, hi_v = _union_int_interval(max(0, raw_lo), min(deg_cap, raw_hi), n_lo, n_hi)
            if lo_v > 0 or hi_v < deg_cap:
                agg_rows.append((arr.astype(np.int32), float(lo_v), float(hi_v)))

    n_fixed_total = int(np.sum(bin_lb == bin_ub))
    card_bound = (
        chernoff_lr_log2_cardinality_bound(p, q_lr_padded)
        if q_lr_padded is not None
        else float(E - n_fixed_total)
    )
    # Tight upper bound is min of coordinate-free bits and selected-lambda Chernoff bound on padded set
    card_bound = min(card_bound, float(E - n_fixed_total))

    return MCNFExportedCuts(
        variant=var,
        q_hat=q_val,
        is_full_domain=(n_fixed_total == 0 and len(agg_rows) == 0 and len(wt_rows) == 0),
        bin_lb=bin_lb,
        bin_ub=bin_ub,
        extra_aggregate_rows=agg_rows,
        extra_weighted_rows=wt_rows,
        n_fixed_binaries=n_fixed_total,
        n_fixed_by_coord=n_fix_coord,
        n_fixed_by_lr=n_fix_lr,
        q_lr_eff=q_lr_eff,
        q_lr_padded=q_lr_padded,
        chernoff_log2_card_bound=float(card_bound),
    )


def cuts_contain_binary(cuts: MCNFExportedCuts, y_bin: np.ndarray, tol: float = 1e-6) -> bool:
    """Verify whether binary vector y lies strictly inside the exported localization domain R(C)."""
    yb = np.round(np.asarray(y_bin, dtype=np.float64).ravel())
    if np.any(yb < cuts.bin_lb - tol) or np.any(yb > cuts.bin_ub + tol):
        return False
    for arr, r_lo, r_hi in cuts.extra_aggregate_rows:
        s = float(np.sum(yb[arr]))
        if s < r_lo - tol or s > r_hi + tol:
            return False
    for col_arr, coef_arr, r_lo, r_hi in cuts.extra_weighted_rows:
        s = float(np.dot(coef_arr, yb[col_arr]))
        if s < r_lo - tol or s > r_hi + tol:
            return False
    return True


# =============================================================================
# 4. Theorem 2(b) — Optimality-Set Conformal Localization (OptSet-Loc)
# =============================================================================

# Strictly nested thresholds ordered MOST aggressive -> LEAST aggressive (last = full domain)
OPTSET_GAMMA_GRID: Tuple[float, ...] = (
    0.4, 0.7, 1.0, 1.3, 1.6, 1.9, 2.2, 2.5, 2.9, 3.3, 3.8, 4.4, 5.0, 5.8, 6.8, float("inf")
)
OPTSET_LP_THETA_GRID: Tuple[float, ...] = (
    0.20, 0.15, 0.10, 0.05, 0.02, 0.01, 1e-4, -1.0
)


@dataclass
class MCNFEnsembleModel:
    """Multi-seed pooled MCNF arc probability predictor (eliminates single-seed tail variance)."""

    models: List[MCNFLocalizationModel]
    include_backbone_prior: bool
    oof_arc_accuracy_mean: float

    def predict_p_arc(self, feats: MCNFPredecisionFeatures) -> np.ndarray:
        ps = [np.clip(m.predict(feats).p_arc, PROB_CLAMP, 1.0 - PROB_CLAMP) for m in self.models]
        logits = np.mean([np.log(p / (1.0 - p)) for p in ps], axis=0)
        p = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        return np.clip(p, PROB_CLAMP, 1.0 - PROB_CLAMP)


def train_mcnf_ensemble(
    trn_feats: Sequence[MCNFPredecisionFeatures],
    trn_ys: Sequence[np.ndarray],
    seeds: Sequence[int] = (101, 138, 175),
    include_backbone_prior: bool = True,
    hidden: int = 64,
    epochs: int = 160,
) -> MCNFEnsembleModel:
    """Train a frozen multi-seed ensemble strictly on the training fold."""
    models = [
        train_mcnf_localization_model(
            trn_feats,
            trn_ys,
            seed=int(sd),
            hidden=hidden,
            epochs=epochs,
            include_backbone_prior=include_backbone_prior,
        )
        for sd in seeds
    ]
    mean_acc = float(np.mean([m.oof_diagnostics["oof_arc_accuracy"] for m in models]))
    return MCNFEnsembleModel(
        models=models,
        include_backbone_prior=bool(include_backbone_prior),
        oof_arc_accuracy_mean=mean_acc,
    )


@dataclass(frozen=True)
class OptSetCalibrationSpec:
    """Calibrated threshold for a nested Optimality-Set Conformal Localization family."""

    family_kind: str            # 'optset_gamma', 'witness_gamma', or 'optset_lp_theta'
    threshold_value: float      # gamma_hat (inf = full domain) or theta_hat (-1.0 = full domain)
    grid_index: Optional[int]
    calibration_result: CalibrationResult
    delta_cut: float
    r_cut: float
    n_cal_full_domain_fallback: int


def export_optset_gamma_cuts(p_arc: np.ndarray, gamma: float) -> Tuple[np.ndarray, np.ndarray, int]:
    """Export nested log-odds confidence fixing R_gamma(C) = {y : y_e = y_hat_e whenever w_e >= gamma - EPS_FP}.

    Strictly nested: gamma_1 <= gamma_2 => R_{gamma_1}(C) subseteq R_{gamma_2}(C); R_inf(C) = {0,1}^E.
    """
    p = np.clip(np.asarray(p_arc, dtype=np.float64).ravel(), PROB_CLAMP, 1.0 - PROB_CLAMP)
    E = int(p.size)
    if not math.isfinite(float(gamma)):
        return np.zeros(E, dtype=np.float64), np.ones(E, dtype=np.float64), 0
    w = np.abs(np.log(p / (1.0 - p)))
    y_hat = (p >= 0.5).astype(np.float64)
    fix_mask = w >= float(gamma) - EPS_FP
    lb = np.where(fix_mask, y_hat, 0.0)
    ub = np.where(fix_mask, y_hat, 1.0)
    return lb, ub, int(np.sum(fix_mask))


def export_optset_lp_cuts(y_lp: np.ndarray, theta: float) -> Tuple[np.ndarray, np.ndarray, int]:
    """Export nested zero-archive LP-threshold fixing R_theta^{LP}(C) = {y : y_e = 0 whenever y_e^{LP} <= theta}."""
    yl = np.clip(np.asarray(y_lp, dtype=np.float64).ravel(), 0.0, 1.0)
    E = int(yl.size)
    lb = np.zeros(E, dtype=np.float64)
    if float(theta) < 0.0:
        return lb, np.ones(E, dtype=np.float64), 0
    ub = np.where(yl <= float(theta), 0.0, 1.0)
    return lb, ub, int(np.sum(ub == 0.0))


def check_restricted_feasible_rcut_detailed(
    inst: MCNFInstance,
    lb: np.ndarray,
    ub: np.ndarray,
    l_ref: float,
    r_cut: float = 0.01,
    cal_solve_cap: float = 10.0,
) -> Dict[str, Any]:
    """Strictly conservative feasibility check returning exact probe status & bounds.

    Returns dict with:
      - feasible: True ONLY if a feasible integer solution y in [lb, ub] is explicitly found
        satisfying the EXACT inequality f(y) <= (1 + r_cut) * L_ref (ZERO outward slack!).
      - probe_status: 'found' | 'proven_excluded' | 'unresolved' | 'invalid_lref'
      - u_best, l_best, wall_sec.
    """
    import highspy

    t0 = time.monotonic()
    deadline = t0 + float(cal_solve_cap)
    if not (math.isfinite(float(l_ref)) and float(l_ref) > 1e-9):
        return {"feasible": False, "probe_status": "invalid_lref", "u_best": None, "l_best": None, "wall_sec": 0.0}
    if deadline - time.monotonic() <= 1e-4:
        return {"feasible": False, "probe_status": "unresolved", "u_best": None, "l_best": None, "wall_sec": float(time.monotonic() - t0)}
    thresh = (1.0 + float(r_cut)) * float(l_ref)
    h, _ = build_mcnf_highs(inst, lp_relaxation=False, bin_lb_ub=(lb, ub))
    h.setOptionValue("mip_rel_gap", 1e-4)
    hit = [False]
    proven_excl = [False]
    u_cb = [float("inf")]
    l_cb = [float("-inf")]

    def _cb(cb_type, message, data_out, data_in, user_data):
        if time.monotonic() > deadline + 1e-12:
            data_in.user_interrupt = 1
            return
        try:
            u = float(data_out.mip_primal_bound)
            l = float(data_out.mip_dual_bound)
        except Exception:
            return
        if math.isfinite(u) and u < u_cb[0]:
            u_cb[0] = u
        if math.isfinite(l) and l > l_cb[0]:
            l_cb[0] = l
        if math.isfinite(u) and u <= thresh:
            hit[0] = True
            data_in.user_interrupt = 1
        elif math.isfinite(l) and l > thresh + 1e-5:
            proven_excl[0] = True
            data_in.user_interrupt = 1

    if deadline - time.monotonic() <= 1e-4:
        return {"feasible": False, "probe_status": "unresolved", "u_best": None, "l_best": None, "wall_sec": float(time.monotonic() - t0)}

    h.setCallback(_cb, None)
    h.startCallback(highspy.cb.HighsCallbackType.kCallbackMipImprovingSolution)
    h.startCallback(highspy.cb.HighsCallbackType.kCallbackMipInterrupt)
    ran = False
    try:
        rem = deadline - time.monotonic()
        if rem > 1e-4:
            h.setOptionValue("time_limit", float(rem))
            h.run()
            ran = True
    finally:
        try:
            h.stopCallback(highspy.cb.HighsCallbackType.kCallbackMipImprovingSolution)
            h.stopCallback(highspy.cb.HighsCallbackType.kCallbackMipInterrupt)
        except Exception:
            pass
    wall = time.monotonic() - t0
    if not ran:
        return {"feasible": False, "probe_status": "unresolved", "u_best": None, "l_best": None, "wall_sec": float(wall)}
    info = h.getInfo()
    u_fin = float(info.objective_function_value) if getattr(info, "primal_solution_status", 0) == 2 else float("inf")
    l_fin = float(info.mip_dual_bound) if math.isfinite(float(info.mip_dual_bound)) else float("-inf")
    u_best = min(u_cb[0], u_fin)
    l_best = max(l_cb[0], l_fin)
    feasible = bool(hit[0] or (math.isfinite(u_fin) and u_fin <= thresh))
    if feasible:
        pstat = "found"
    elif proven_excl[0] or (math.isfinite(l_best) and l_best > thresh + 1e-5) or h.getModelStatus() == highspy.HighsModelStatus.kInfeasible:
        pstat = "proven_excluded"
    else:
        pstat = "unresolved"
    return {
        "feasible": feasible,
        "probe_status": pstat,
        "u_best": float(u_best) if math.isfinite(u_best) else None,
        "l_best": float(l_best) if math.isfinite(l_best) else None,
        "wall_sec": float(wall),
    }


def check_restricted_feasible_rcut(
    inst: MCNFInstance,
    lb: np.ndarray,
    ub: np.ndarray,
    l_ref: float,
    r_cut: float = 0.01,
    cal_solve_cap: float = 10.0,
) -> bool:
    """Boolean wrapper around `check_restricted_feasible_rcut_detailed`."""
    return bool(
        check_restricted_feasible_rcut_detailed(
            inst, lb, ub, l_ref, r_cut=r_cut, cal_solve_cap=cal_solve_cap
        )["feasible"]
    )


def witness_min_valid_gamma(
    p_arc: np.ndarray,
    y_ref: Optional[np.ndarray],
    verified_1pct: bool,
) -> float:
    """Exact single-witness nonconformity threshold: smallest gamma > max_{y_e != y_hat_e} w_e (+inf if unverified)."""
    if (not verified_1pct) or (y_ref is None):
        return float("inf")
    p = np.clip(np.asarray(p_arc, dtype=np.float64).ravel(), PROB_CLAMP, 1.0 - PROB_CLAMP)
    y = np.round(np.asarray(y_ref, dtype=np.float64).ravel())
    y_hat = (p >= 0.5).astype(np.float64)
    w = np.abs(np.log(p / (1.0 - p)))
    wrong = w[y != y_hat]
    if wrong.size == 0:
        return 0.0
    return float(np.max(wrong)) + 2.0 * EPS_FP


def compute_optset_cal_detailed_for_gamma(
    inst: MCNFInstance,
    p_arc: np.ndarray,
    l_ref: float,
    y_ref: Optional[np.ndarray] = None,
    verified_1pct: bool = False,
    gamma_grid: Sequence[float] = OPTSET_GAMMA_GRID,
    r_cut: float = 0.01,
    cal_solve_cap: float = 10.0,
) -> Tuple[int, Dict[str, Any]]:
    """Compute conservative upper bound index bar_m_i >= m*(C_i) via min(OptSet, Witness) + full audit trace."""
    t0 = time.monotonic()
    n_grid = len(gamma_grid)
    w_gamma = witness_min_valid_gamma(p_arc, y_ref, verified_1pct)
    idx_wit = n_grid - 1
    if math.isfinite(w_gamma):
        for m, g_val in enumerate(gamma_grid):
            if (not math.isfinite(g_val)) or (g_val - EPS_FP > w_gamma):
                idx_wit = m
                break

    lo, hi = 0, idx_wit - 1
    best = idx_wit
    probe_log: List[Dict[str, Any]] = []
    while lo <= hi:
        mid = (lo + hi) // 2
        lb, ub, n_fix = export_optset_gamma_cuts(p_arc, float(gamma_grid[mid]))
        pres = check_restricted_feasible_rcut_detailed(inst, lb, ub, l_ref, r_cut=r_cut, cal_solve_cap=cal_solve_cap)
        probe_log.append({"grid_idx": int(mid), "n_fix": int(n_fix), **pres})
        if pres["feasible"]:
            best = mid
            hi = mid - 1
        else:
            lo = mid + 1
    return int(best), {
        "best_idx": int(best),
        "idx_wit": int(idx_wit),
        "wall_sec": float(time.monotonic() - t0),
        "n_probes": len(probe_log),
        "probes": probe_log,
    }


def compute_optset_cal_index_for_gamma(
    inst: MCNFInstance,
    p_arc: np.ndarray,
    l_ref: float,
    y_ref: Optional[np.ndarray] = None,
    verified_1pct: bool = False,
    gamma_grid: Sequence[float] = OPTSET_GAMMA_GRID,
    r_cut: float = 0.01,
    cal_solve_cap: float = 10.0,
) -> int:
    idx, _ = compute_optset_cal_detailed_for_gamma(
        inst, p_arc, l_ref, y_ref=y_ref, verified_1pct=verified_1pct,
        gamma_grid=gamma_grid, r_cut=r_cut, cal_solve_cap=cal_solve_cap,
    )
    return idx


def compute_optset_cal_detailed_for_lp_theta(
    inst: MCNFInstance,
    y_lp: np.ndarray,
    l_ref: float,
    y_ref: Optional[np.ndarray] = None,
    verified_1pct: bool = False,
    theta_grid: Sequence[float] = OPTSET_LP_THETA_GRID,
    r_cut: float = 0.01,
    cal_solve_cap: float = 10.0,
) -> Tuple[int, Dict[str, Any]]:
    """Compute conservative upper bound index for nested LP-Thresh with symmetric verified-witness fallback (V2-P1-4)."""
    t0 = time.monotonic()
    n_grid = len(theta_grid)
    # 1. Symmetric verified-witness fallback: smallest grid index m where y_ref in R_m^{LP}
    idx_wit = n_grid - 1
    if verified_1pct and y_ref is not None:
        yb = np.round(np.asarray(y_ref, dtype=np.float64).ravel())
        for m, th in enumerate(theta_grid):
            lb, ub, _ = export_optset_lp_cuts(y_lp, float(th))
            if np.all(yb >= lb - 1e-6) and np.all(yb <= ub + 1e-6):
                idx_wit = m
                break

    # 2. Binary search strictly below idx_wit (identical oracle symmetry as learned OptSet!)
    lo, hi = 0, idx_wit - 1
    best = idx_wit
    probe_log: List[Dict[str, Any]] = []
    while lo <= hi:
        mid = (lo + hi) // 2
        lb, ub, n_fix = export_optset_lp_cuts(y_lp, float(theta_grid[mid]))
        pres = check_restricted_feasible_rcut_detailed(inst, lb, ub, l_ref, r_cut=r_cut, cal_solve_cap=cal_solve_cap)
        probe_log.append({"grid_idx": int(mid), "n_fix": int(n_fix), **pres})
        if pres["feasible"]:
            best = mid
            hi = mid - 1
        else:
            lo = mid + 1
    return int(best), {
        "best_idx": int(best),
        "idx_wit": int(idx_wit),
        "wall_sec": float(time.monotonic() - t0),
        "n_probes": len(probe_log),
        "probes": probe_log,
    }


def compute_optset_cal_index_for_lp_theta(
    inst: MCNFInstance,
    y_lp: np.ndarray,
    l_ref: float,
    y_ref: Optional[np.ndarray] = None,
    verified_1pct: bool = False,
    theta_grid: Sequence[float] = OPTSET_LP_THETA_GRID,
    r_cut: float = 0.01,
    cal_solve_cap: float = 10.0,
) -> int:
    idx, _ = compute_optset_cal_detailed_for_lp_theta(
        inst, y_lp, l_ref, y_ref=y_ref, verified_1pct=verified_1pct,
        theta_grid=theta_grid, r_cut=r_cut, cal_solve_cap=cal_solve_cap,
    )
    return idx


def calibrate_optset_from_indices(
    cal_indices: Sequence[int],
    grid: Sequence[float],
    family_kind: str,
    delta_cut: float = 0.05,
    r_cut: float = 0.01,
) -> OptSetCalibrationSpec:
    """Split-conformal quantile over conservative nested-grid indices (exact rank k = ceil((n+1)(1-delta)))."""
    n_grid = len(grid)
    cal_res = calibrate_split_conformal([float(i) for i in cal_indices], delta_cut=delta_cut)
    idx_hat = n_grid - 1 if (not math.isfinite(cal_res.q_hat)) else min(n_grid - 1, max(0, int(round(cal_res.q_hat))))
    return OptSetCalibrationSpec(
        family_kind=str(family_kind),
        threshold_value=float(grid[idx_hat]),
        grid_index=int(idx_hat),
        calibration_result=cal_res,
        delta_cut=float(delta_cut),
        r_cut=float(r_cut),
        n_cal_full_domain_fallback=int(sum(1 for i in cal_indices if int(i) >= n_grid - 1)),
    )


def calibrate_witness_gamma_ensemble(
    model: MCNFEnsembleModel,
    cal_feats: Sequence[MCNFPredecisionFeatures],
    cal_ys: Sequence[Optional[np.ndarray]],
    cal_verified: Sequence[bool],
    delta_cut: float = 0.05,
    r_cut: float = 0.01,
) -> OptSetCalibrationSpec:
    """Exact matched single-witness split-conformal calibration for MCNFEnsembleModel (Score-A control)."""
    scores = [
        witness_min_valid_gamma(model.predict_p_arc(f), y, ok)
        for f, y, ok in zip(cal_feats, cal_ys, cal_verified)
    ]
    cal_res = calibrate_split_conformal(scores, delta_cut=delta_cut)
    return OptSetCalibrationSpec(
        family_kind="witness_gamma",
        threshold_value=float(cal_res.q_hat),
        grid_index=None,
        calibration_result=cal_res,
        delta_cut=float(delta_cut),
        r_cut=float(r_cut),
        n_cal_full_domain_fallback=int(sum(1 for s in scores if not math.isfinite(s))),
    )

