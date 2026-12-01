"""Canonical Study 2 audit, quality classification, LP heuristics, warm starts, and inference.

Closes GPT-6 Pro P0-3, P1-1, P1-2, P1-3, P1-4 cleanly in one audited library module:
  - GOOD / BAD / AMBIGUOUS reference-uncertainty classification (0 < L_ref <= z* <= U_ref).
  - Unambiguous primary endpoint Y_primary = tau if (tau <= B and GOOD) else B, alongside
    optimistic Y_opt (penalizing definite BAD only) and raw claim time Y_raw.
  - Immutable CertificateReceipt evaluation (never substitutes post-stop u_final or erases errors).
  - Zero-archive LP heuristics (threshold fixing + exact dual reduced-cost fixing) under a shared
    absolute monotonic deadline.
  - Metered warm-start builders (3-NN retrieval, LP rounding, localization-predictor binary proposal)
    all respecting the single absolute deadline.
  - Target-level paired t-tests (df = N_ID - 1 = 47) with exact percentage margins, target-level
    bootstrap sensitivity, one global 4-hypothesis Holm adjustment (study-wide FWER = 0.05),
    and per-archive + target-cluster Clopper-Pearson safety reporting.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from src.baselines.conformal_early_stopping import CertificateReceipt
from src.benchmarks.optionc_loose_lp_families import (
    MCNFInstance,
    build_mcnf_highs,
    mcnf_context_vector,
    solve_lp_value,
    solve_lp_with_duals,
)

BUDGET_GRID: Tuple[float, ...] = (3.0, 5.0, 10.0, 15.0, 20.0, 30.0)


# =============================================================================
# 1. Reference-Uncertainty Quality Classification & Atomic Receipt Snapshots
# =============================================================================

def classify_delivery_quality(
    u_deliv: float,
    u_ref: float,
    l_ref: float,
    r_target: float = 0.02,
) -> Tuple[str, float, float]:
    """Classify delivered objective u_deliv against reference bracket 0 < L_ref <= z* <= U_ref.

    Returns (label, g_under, g_over) where:
      - g_under = max(0, u_deliv / U_ref - 1) <= true relative gap (u_deliv - z*) / z*
      - g_over  = u_deliv / L_ref - 1         >= true relative gap (u_deliv - z*) / z*
      - GOOD:      g_over  <= r_target  (guaranteed <= r_target vs true z*)
      - BAD:       g_under >  r_target  (guaranteed >  r_target vs true z*)
      - AMBIGUOUS: g_under <= r_target < g_over
    """
    u_d = float(u_deliv)
    u_r = float(u_ref)
    l_r = float(l_ref)
    if not (math.isfinite(u_d) and math.isfinite(u_r) and u_r > 1e-9 and math.isfinite(l_r) and l_r > 1e-9):
        return "BAD", float("inf"), float("inf")
    g_under = max(0.0, u_d / u_r - 1.0)
    g_over = u_d / l_r - 1.0
    if g_over <= float(r_target) + 1e-9:
        return "GOOD", float(g_under), float(g_over)
    if g_under > float(r_target) + 1e-9:
        return "BAD", float(g_under), float(g_over)
    return "AMBIGUOUS", float(g_under), float(g_over)


def evaluate_arm_trace_atomic(
    inc_events: Sequence[Tuple[float, float]],
    bd_events: Sequence[Tuple[float, float, int]],
    u_ref: float,
    l_ref: float,
    r_target: float = 0.02,
    cert_gap_tol: float = 0.02,
    is_restricted_cert: bool = False,
    cert_type_restricted: str = "restricted_conformal",
    primary_receipt_override: Optional[Dict[str, Any]] = None,
    all_receipts_override: Optional[Sequence[Dict[str, Any]]] = None,
    causal_ood_trigger_t: Optional[float] = None,
    fallback_full_bd_events: Optional[Sequence[Tuple[float, float, int]]] = None,
    budget_sec: float = 30.0,
) -> Dict[str, Any]:
    """Evaluate strictly causal, immutable-receipt atomic snapshots and Y_primary / Y_opt / Y_raw.

    Strictly guarantees:
      - No event > budget_sec can influence any metric (R5-1).
      - Immutable primary receipt: later incumbent improvements never overwrite an earlier receipt.
      - Any earlier false certificate is permanently flagged (`any_false_cert_bad`,
        `any_false_cert_bad_or_ambig`) even if a later certificate arrives.
      - Discovery times reported for BOTH conservative L_ref and optimistic U_ref.
    """
    inc = [(float(t), float(u)) for t, u in inc_events if float(t) <= float(budget_sec) + 1e-9]
    bds = [(float(t), float(l), int(n)) for t, l, n in bd_events if float(t) <= float(budget_sec) + 1e-9]
    fb_bds = [(float(t), float(l), int(n)) for t, l, n in (fallback_full_bd_events or []) if float(t) <= float(budget_sec) + 1e-9]

    def _at(ev_u: Sequence[Tuple[float, float]], ev_l: Sequence[Tuple[float, float, int]], b: float) -> Tuple[float, float]:
        ub = float("inf")
        for ts, uv in ev_u:
            if ts <= b + 1e-9:
                ub = min(ub, uv)
        lb = float("-inf")
        for ts, lv, _ in ev_l:
            if ts <= b + 1e-9:
                lb = max(lb, lv)
        return ub, lb

    t_disc_lref = float("inf")
    t_disc_uref = float("inf")
    for ts, uv in sorted(inc, key=lambda x: x[0]):
        if math.isfinite(l_ref) and l_ref > 1e-9 and (uv - l_ref) / l_ref <= r_target + 1e-9:
            t_disc_lref = min(t_disc_lref, float(ts))
        if math.isfinite(u_ref) and u_ref > 1e-9 and (uv - u_ref) / u_ref <= r_target + 1e-9:
            t_disc_uref = min(t_disc_uref, float(ts))

    receipts: List[Dict[str, Any]] = []
    if all_receipts_override is not None:
        receipts = [
            dict(r) for r in all_receipts_override
            if float(r["decision_time_sec"]) <= float(budget_sec) + 1e-9
        ]
    elif primary_receipt_override is not None:
        if float(primary_receipt_override["decision_time_sec"]) <= float(budget_sec) + 1e-9:
            receipts = [dict(primary_receipt_override)]
    else:
        all_t = sorted(set([t for t, _ in inc] + [t for t, _, _ in bds] + [t for t, _, _ in fb_bds]))
        for ts in all_t:
            if ts > float(budget_sec) + 1e-9:
                break
            uc, _ = _at(inc, bds, ts)
            # Check deterministic full-domain bound first (always globally valid)
            full_pool = fb_bds if fb_bds else ([] if is_restricted_cert else bds)
            _, lc_full = _at(inc, full_pool, ts)
            if math.isfinite(uc) and uc > 1e-9 and math.isfinite(lc_full) and lc_full > 1e-9:
                if (uc - lc_full) / lc_full <= r_target + 1e-9:
                    receipts.append(
                        CertificateReceipt(
                            decision_time_sec=float(ts),
                            incumbent_u=float(uc),
                            bound_l=float(lc_full),
                            bound_scope="full_domain",
                            cert_type="deterministic_global",
                            pred_gap=None,
                        ).to_dict()
                    )
                    break
            # Check restricted bound only if causal OOD guard has NOT triggered at or before `ts`
            if is_restricted_cert and (causal_ood_trigger_t is None or ts < float(causal_ood_trigger_t) - 1e-9):
                _, lc_r = _at(inc, bds, ts)
                if math.isfinite(uc) and uc > 1e-9 and math.isfinite(lc_r) and lc_r > 1e-9:
                    if (uc - lc_r) / uc <= float(cert_gap_tol) + 1e-9:
                        receipts.append(
                            CertificateReceipt(
                                decision_time_sec=float(ts),
                                incumbent_u=float(uc),
                                bound_l=float(lc_r),
                                bound_scope="restricted_domain",
                                cert_type=str(cert_type_restricted),
                                pred_gap=None,
                            ).to_dict()
                        )
                        break

    primary_rcpt = receipts[0] if receipts else None
    t_cert = float(primary_rcpt["decision_time_sec"]) if primary_rcpt is not None else float("inf")
    u_at_cert = float(primary_rcpt["incumbent_u"]) if primary_rcpt is not None else float("inf")

    if primary_rcpt is not None:
        p_label, p_g_under, p_g_over = classify_delivery_quality(u_at_cert, u_ref, l_ref, r_target=r_target)
    else:
        p_label, p_g_under, p_g_over = "UNCERTIFIED", float("inf"), float("inf")

    # Track whether ANY issued receipt was BAD or AMBIGUOUS (later improvements never erase earlier error)
    any_bad = False
    any_bad_or_ambig = False
    for r in receipts:
        lbl, _, _ = classify_delivery_quality(float(r["incumbent_u"]), u_ref, l_ref, r_target=r_target)
        if lbl == "BAD":
            any_bad = True
            any_bad_or_ambig = True
        elif lbl == "AMBIGUOUS":
            any_bad_or_ambig = True

    snaps: Dict[str, Any] = {}
    for b in BUDGET_GRID:
        cert_by_b = bool(primary_rcpt is not None and t_cert <= float(b) + 1e-9)
        if cert_by_b:
            u_eval = float(u_at_cert)
            lb = float(primary_rcpt["bound_l"])
            lbl_b, g_under_b, g_over_b = p_label, p_g_under, p_g_over
        else:
            ub, lb = _at(inc, bds, float(b))
            u_eval = float(ub)
            lbl_b, g_under_b, g_over_b = classify_delivery_quality(u_eval, u_ref, l_ref, r_target=r_target)

        snaps[f"B{int(b)}"] = {
            "u": float(u_eval),
            "l": float(lb),
            "gap_under_uref": float(g_under_b),
            "gap_over_lref": float(g_over_b),
            "quality_label": lbl_b if cert_by_b else ("PRIMAL_" + lbl_b),
            "certified": cert_by_b,
            "delivered_good": bool(cert_by_b and lbl_b == "GOOD"),
            "delivered_not_bad": bool(cert_by_b and lbl_b in ("GOOD", "AMBIGUOUS")),
            "false_cert_bad": bool(cert_by_b and lbl_b == "BAD"),
            "false_cert_ambig": bool(cert_by_b and lbl_b == "AMBIGUOUS"),
            "false_cert_bad_or_ambig": bool(cert_by_b and lbl_b in ("BAD", "AMBIGUOUS")),
            "primal_good_lref": bool(g_over_b <= r_target + 1e-9),
            "primal_not_bad_uref": bool(g_under_b <= r_target + 1e-9),
        }

    # Frozen canonical endpoints at B = budget_sec (30s):
    #   - y_primary: tau if (tau <= B and GOOD) else B   [CONSERVATIVE PRIMARY ENDPOINT]
    #   - y_opt:     tau if (tau <= B and NOT BAD) else B [OPTIMISTIC SENSITIVITY ENDPOINT]
    #   - y_raw:     min(tau, B)                          [RAW CLAIM TIME]
    cert_in_b = bool(primary_rcpt is not None and t_cert <= float(budget_sec) + 1e-9)
    y_raw = min(float(t_cert), float(budget_sec))
    y_primary = float(t_cert) if (cert_in_b and p_label == "GOOD") else float(budget_sec)
    y_opt = float(t_cert) if (cert_in_b and p_label in ("GOOD", "AMBIGUOUS")) else float(budget_sec)

    return {
        "t_disc_lref": float(t_disc_lref),
        "t_disc_uref": float(t_disc_uref),
        "t_cert": float(t_cert),
        "y_primary": float(y_primary),
        "y_opt": float(y_opt),
        "y_raw": float(y_raw),
        "primary_quality_label": p_label,
        "primary_receipt": primary_rcpt,
        "receipts": receipts,
        "any_false_cert_bad": bool(any_bad),
        "any_false_cert_bad_or_ambig": bool(any_bad_or_ambig),
        "snapshots": snaps,
    }


# =============================================================================
# 2. Metered Zero-Archive LP Heuristics & Warm-Start Builders (Shared Deadline)
# =============================================================================

def _complete_binary_lp(
    inst: MCNFInstance,
    y_bin: np.ndarray,
    deadline_monotonic: Optional[float] = None,
) -> Tuple[Optional[np.ndarray], float]:
    """Solve metered fixed-y continuous LP recourse completion within residual deadline."""
    rem = 60.0 if deadline_monotonic is None else float(deadline_monotonic) - time.monotonic()
    if rem <= 1e-4:
        return None, float("inf")
    h, _ = build_mcnf_highs(inst, lp_relaxation=True, fixed_y=y_bin)
    obj, x_sol = solve_lp_value(h, time_limit=rem)
    if math.isfinite(obj) and x_sol.size == inst.n_arcs + inst.n_arcs * inst.n_comm + inst.n_comm:
        return x_sol, float(obj)
    return None, float("inf")


def compute_lp_threshold_bounds(
    inst: MCNFInstance,
    theta: float,
    deadline_monotonic: Optional[float] = None,
) -> Tuple[Optional[Tuple[np.ndarray, np.ndarray]], float, int]:
    """Zero-archive LP-threshold heuristic: fix y_e = 0 whenever y_e^{LP} <= theta."""
    t0 = time.monotonic()
    rem = 60.0 if deadline_monotonic is None else float(deadline_monotonic) - t0
    if rem <= 1e-4:
        return None, 0.0, 0
    h_lp, _ = build_mcnf_highs(inst, lp_relaxation=True)
    z_lp, x_lp = solve_lp_value(h_lp, time_limit=rem)
    wall = time.monotonic() - t0
    if not math.isfinite(z_lp) or x_lp.size < inst.n_arcs:
        return None, wall, 0
    y_lp = np.clip(x_lp[: inst.n_arcs], 0.0, 1.0)
    lb = np.zeros(inst.n_arcs, dtype=np.float64)
    ub = np.where(y_lp <= float(theta), 0.0, 1.0)
    return (lb, ub), wall, int(np.sum(ub == 0.0))


def compute_lp_reduced_cost_bounds(
    inst: MCNFInstance,
    deadline_monotonic: Optional[float] = None,
    round_thresh: float = 0.25,
) -> Tuple[Optional[Tuple[np.ndarray, np.ndarray]], Optional[np.ndarray], float, float, int]:
    """Exact deterministic LP dual reduced-cost fixing using a metered LP-rounded incumbent.

    Under optimal LP solution (z_LP, x_LP, col_dual) and valid feasible incumbent U_inc:
      - If y_e^{LP} <= 1e-7 and bar_c_e > 0 and z_LP + bar_c_e > U_inc + tol -> y_e = 0.
      - If y_e^{LP} >= 1 - 1e-7 and bar_c_e < 0 and z_LP - bar_c_e > U_inc + tol -> y_e = 1.
    Returns ((lb, ub), best_ws_col, best_ws_u, wall_sec, n_fixed).
    """
    t0 = time.monotonic()
    rem = 60.0 if deadline_monotonic is None else float(deadline_monotonic) - t0
    if rem <= 1e-4:
        return None, None, float("inf"), 0.0, 0
    h_lp, _ = build_mcnf_highs(inst, lp_relaxation=True)
    z_lp, x_lp, col_dual, is_opt = solve_lp_with_duals(h_lp, time_limit=rem)
    if (not is_opt) or (not math.isfinite(z_lp)) or x_lp.size < inst.n_arcs or col_dual.size < inst.n_arcs:
        return None, None, float("inf"), time.monotonic() - t0, 0

    y_lp = np.clip(x_lp[: inst.n_arcs], 0.0, 1.0)
    rc = col_dual[: inst.n_arcs]
    # Metered LP-rounded incumbent(s) to tighten U_inc
    best_u = float("inf")
    best_col: Optional[np.ndarray] = None
    for thr in (float(round_thresh), 0.5, 0.05):
        if deadline_monotonic is not None and time.monotonic() >= float(deadline_monotonic) - 1e-4:
            break
        y_cand = (y_lp >= thr).astype(np.float64)
        col_c, u_c = _complete_binary_lp(inst, y_cand, deadline_monotonic=deadline_monotonic)
        if col_c is not None and u_c < best_u:
            best_u = u_c
            best_col = col_c

    lb = np.zeros(inst.n_arcs, dtype=np.float64)
    ub = np.ones(inst.n_arcs, dtype=np.float64)
    n_fix = 0
    if math.isfinite(best_u):
        tol = 1e-4 * max(1.0, abs(z_lp))
        for e in range(inst.n_arcs):
            if y_lp[e] <= 1e-6 and rc[e] > 0.0 and z_lp + rc[e] > best_u + tol:
                ub[e] = 0.0
                n_fix += 1
            elif y_lp[e] >= 1.0 - 1e-6 and rc[e] < 0.0 and z_lp - rc[e] > best_u + tol:
                lb[e] = 1.0
                n_fix += 1
    return (lb, ub), best_col, float(best_u), float(time.monotonic() - t0), int(n_fix)


def warm_start_nn3(
    inst: MCNFInstance,
    pool_ctx_z: np.ndarray,
    ctx_mu: np.ndarray,
    ctx_sd: np.ndarray,
    pool_ys: Sequence[np.ndarray],
    k_nn: int = 3,
    exclude_idx: Optional[int] = None,
    deadline_monotonic: Optional[float] = None,
) -> Tuple[Optional[np.ndarray], float, float]:
    """Metered k-NN context retrieval + fixed-y LP completion under shared deadline."""
    t0 = time.monotonic()
    ctx = (mcnf_context_vector(inst) - ctx_mu) / ctx_sd
    dists = np.linalg.norm(pool_ctx_z - ctx[None, :], axis=1)
    if exclude_idx is not None and 0 <= exclude_idx < dists.size:
        dists[exclude_idx] = float("inf")
    nn_idx = np.argsort(dists)[: int(k_nn)]
    best_u = float("inf")
    best_col: Optional[np.ndarray] = None
    for j in nn_idx.tolist():
        if deadline_monotonic is not None and time.monotonic() >= float(deadline_monotonic) - 1e-4:
            break
        col_c, u_c = _complete_binary_lp(inst, pool_ys[j], deadline_monotonic=deadline_monotonic)
        if col_c is not None and u_c < best_u:
            best_u = u_c
            best_col = col_c
    return best_col, float(best_u), float(time.monotonic() - t0)


def warm_start_lp_round(
    inst: MCNFInstance,
    y_lp: np.ndarray,
    thresholds: Sequence[float] = (0.5, 0.25, 0.10),
    deadline_monotonic: Optional[float] = None,
) -> Tuple[Optional[np.ndarray], float, float]:
    """Metered LP-rounding warm start (evaluates fixed threshold grid via fixed-y LP completion)."""
    t0 = time.monotonic()
    best_u = float("inf")
    best_col: Optional[np.ndarray] = None
    seen = set()
    for thr in thresholds:
        if deadline_monotonic is not None and time.monotonic() >= float(deadline_monotonic) - 1e-4:
            break
        y_cand = (y_lp >= float(thr)).astype(np.float64)
        key = y_cand.tobytes()
        if key in seen:
            continue
        seen.add(key)
        col_c, u_c = _complete_binary_lp(inst, y_cand, deadline_monotonic=deadline_monotonic)
        if col_c is not None and u_c < best_u:
            best_u = u_c
            best_col = col_c
    return best_col, float(best_u), float(time.monotonic() - t0)


def warm_start_loc_pred(
    inst: MCNFInstance,
    p_arc: np.ndarray,
    thresholds: Sequence[float] = (0.5, 0.35, 0.65),
    deadline_monotonic: Optional[float] = None,
) -> Tuple[Optional[np.ndarray], float, float]:
    """Metered same-predictor binary proposal warm start (evaluates rounded p_arc via fixed-y LP)."""
    t0 = time.monotonic()
    best_u = float("inf")
    best_col: Optional[np.ndarray] = None
    seen = set()
    for thr in thresholds:
        if deadline_monotonic is not None and time.monotonic() >= float(deadline_monotonic) - 1e-4:
            break
        y_cand = (p_arc >= float(thr)).astype(np.float64)
        key = y_cand.tobytes()
        if key in seen:
            continue
        seen.add(key)
        col_c, u_c = _complete_binary_lp(inst, y_cand, deadline_monotonic=deadline_monotonic)
        if col_c is not None and u_c < best_u:
            best_u = u_c
            best_col = col_c
    return best_col, float(best_u), float(time.monotonic() - t0)


# =============================================================================
# 3. Statistical Protocol Helpers (Paired t df=47, Bootstrap, Global Holm, CP)
# =============================================================================

def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Exact two-sided (1 - alpha) Clopper-Pearson confidence interval for Bin(n, p)."""
    if n <= 0:
        return 0.0, 1.0
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def paired_target_margin_test(
    target_vals_a: Sequence[float],
    target_vals_b: Sequence[float],
    rel_margin: float = 0.0,
    n_boot: int = 10000,
    boot_seed: int = 20261201,
) -> Dict[str, Any]:
    """One-sided target-level paired t-test (df = n - 1) + target-level bootstrap sensitivity.

    Tests H_0: E[(1 - rel_margin) * Y_b - Y_a] <= 0  vs  H_1: E[(1 - rel_margin) * Y_b - Y_a] > 0.
    Positive difference favors arm A (lower time than (1 - rel_margin) * B).
    """
    a = np.asarray(target_vals_a, dtype=np.float64)
    b = np.asarray(target_vals_b, dtype=np.float64)
    n = int(a.size)
    if n != int(b.size) or n < 2:
        raise ValueError(f"Invalid paired sample sizes: {a.size} vs {b.size}")
    d_raw = b - a
    d_margin = (1.0 - float(rel_margin)) * b - a
    mean_d = float(np.mean(d_margin))
    sd_d = float(np.std(d_margin, ddof=1))
    se_d = sd_d / math.sqrt(float(n))
    df = n - 1
    if se_d <= 1e-12:
        t_stat = float("inf") if mean_d > 0.0 else (float("-inf") if mean_d < 0.0 else 0.0)
        p_one = 0.0 if mean_d > 0.0 else 1.0
    else:
        t_stat = mean_d / se_d
        p_one = float(stats.t.sf(t_stat, df=df))

    # Prespecified target-level percentile/pivotal bootstrap sensitivity (n_boot resamples)
    rng = np.random.default_rng(int(boot_seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = np.mean(d_margin[idx], axis=1)
    boot_p_one = float((1 + np.sum(boot_means <= 0.0)) / (int(n_boot) + 1))
    boot_ci_95 = [float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))]

    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    rel_red = (mean_b - mean_a) / mean_b if mean_b > 1e-9 else 0.0
    return {
        "n_targets": n,
        "df": df,
        "rel_margin": float(rel_margin),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_saving_sec": float(np.mean(d_raw)),
        "rel_reduction_pct": float(100.0 * rel_red),
        "margin_diff_mean": mean_d,
        "margin_diff_se": se_d,
        "t_stat": float(t_stat),
        "p_one_sided_t": float(p_one),
        "p_one_sided_boot": float(boot_p_one),
        "boot_margin_diff_ci95": boot_ci_95,
    }


def holm_step_down(p_values: Dict[str, float], alpha: float = 0.05) -> Dict[str, Dict[str, Any]]:
    """Global Holm-Bonferroni step-down procedure across a named family of hypotheses."""
    names = list(p_values.keys())
    m = len(names)
    order = sorted(names, key=lambda k: float(p_values[k]))
    adj: Dict[str, float] = {}
    running_max = 0.0
    for rank, name in enumerate(order):
        p_adj = min(1.0, max(running_max, (m - rank) * float(p_values[name])))
        running_max = p_adj
        adj[name] = float(p_adj)
    return {
        name: {
            "raw_p": float(p_values[name]),
            "holm_adj_p": float(adj[name]),
            "reject_at_alpha": bool(adj[name] <= float(alpha)),
        }
        for name in names
    }
