"""Five Strictly Fair Paired Multi-Epoch Control Arms & Causal State-Machine Replay (`SR-SWO`).

Strict Causal `k -> k+1` Operational Timeline (Zero Lookahead):
  - At the START of epoch `k in 1..K`, `x^{(k)}` is deployed (`x^{(1)} = x^{(0)} = x_init_deployed()`,
    `c_upfront = 0`); for `k >= 2`, physical switching cost `c_sw = 18.0` is billed at epoch `k`
    iff `x^{(k)} != x^{(k-1)}`.
  - DURING epoch `k`, `x^{(k)}` executes on environment `P_k` and yields free live operational
    telemetry `omega_k^{live}` (`n_obs = 48` scenarios from `_LIVE_TELEMETRY_NS`).
  - At the END of epoch `k`, ONLY for `k in 1..(K-1)` (no post-horizon re-optimization at `k = K`),
    the arm's online detector inspects `omega_k^{live}`. If triggered with remaining simulator
    budget, the arm runs the shared `Certified-SAAS-SCBO` repair engine on `P_k` (`_SIM_EVAL_NS`)
    and sets `x^{(k+1)}` for epoch `k + 1` via the shared switching-aware hysteresis gate.

Equal-Engine & Equal-Cap Parity Across Arms:
  1. `Static-Incumbent`: Retains `x^{(0)}` for all 24 epochs (`0` sim cost, `0` switches).
  2. `Periodic-Certified-Reopt`: Causal checkpoints `epochs = (3, 7, 11, 15, 19, 23)`, equal `6 * R` slice.
  3. `Covariate-Drift-Certified-Reopt`: `TwoSampleCovariateDriftDetector` (`p < 0.01`), `18 * R` cap.
  4. `Naive-PValue-Certified-Reopt`: `NaiveFixedSampleZDetector` (`z = 1.645`), `18 * R` cap.
  5. `SR-SWO`: `MixtureSRBettingEDetector` (`ARL_0 >= 6000`), identical `18 * R` cap.
"""

from __future__ import annotations

import hashlib
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.benchmarks.nonstationary_ops_benchmarks import (
    ARM_STREAM_CODES,
    DEFAULT_B_SIM,
    DEFAULT_C_SW,
    DEFAULT_R_EVAL,
    NonStationaryOpsBenchmark,
    sobol_cheap_feasible_points,
    sobol_unit_points,
)
from src.models.betting_edetector import (
    DEFAULT_KS_ALPHA,
    NAIVE_Z_CRIT_95,
    SR_DEFAULT_ARL_THRESHOLD,
    MixtureSRBettingEDetector,
    NaiveFixedSampleZDetector,
    SAASMatern52GP,
    TwoSampleCovariateDriftDetector,
    berger_iut_cert_c,
    hurwitz_alpha_spending_delta,
    sample_gp_joint,
)

C3_ARMS: Tuple[str, ...] = (
    "Static-Incumbent",
    "Periodic-Certified-Reopt",
    "Covariate-Drift-Certified-Reopt",
    "Naive-PValue-Certified-Reopt",
    "SR-SWO",
)

PERIODIC_CHECKPOINT_EPOCHS: Tuple[int, ...] = (3, 7, 11, 15, 19, 23)
DEFAULT_ALPHA_CERT: float = 0.05
DEFAULT_ARL_THRESHOLD: float = SR_DEFAULT_ARL_THRESHOLD
DEFAULT_N_CAND_EP: int = 512
GP_EPISODE_MAX_ITER: int = 30


def compute_array_sha256(arr: np.ndarray) -> str:
    """Exact SHA-256 hex digest of contiguous float64 bytes."""
    contig = np.ascontiguousarray(arr, dtype=np.float64)
    return hashlib.sha256(contig.tobytes()).hexdigest()


def sample_mean_and_mean_var(samples: np.ndarray) -> Tuple[float, float]:
    """Return `(mean, sample_variance_of_mean)` with `ddof=1` and variance floor `1e-10`."""
    arr = np.asarray(samples, dtype=np.float64).ravel()
    r = len(arr)
    if r == 0:
        raise ValueError("Cannot compute moments of empty sample")
    mu = float(np.mean(arr))
    if r == 1:
        return mu, 1.0
    s2 = float(np.var(arr, ddof=1))
    return mu, max(s2 / float(r), 1e-10)


def _make_acq_rng(seed: int, arm_code: int, epoch_k: int, step_idx: int) -> np.random.Generator:
    ss = np.random.SeedSequence(
        [
            915_246_813,
            int(seed) & 0xFFFFFFFF,
            int(arm_code) & 0xFFFFFFFF,
            int(epoch_k) & 0xFFFFFFFF,
            int(step_idx) & 0xFFFFFFFF,
        ]
    )
    return np.random.Generator(np.random.PCG64(ss))


def episode_budget_for_arm(
    arm_name: str,
    rem_budget: int,
    B_sim: int = DEFAULT_B_SIM,
    R_eval: int = DEFAULT_R_EVAL,
) -> int:
    """Deterministic per-trigger simulation budget allocation (identical `18*R` across all 3 adaptive arms)."""
    rem = int(rem_budget)
    r_f = int(R_eval)
    b_tot = int(B_sim)
    if rem < r_f:
        return 0
    if arm_name == "Static-Incumbent":
        return 0
    if arm_name == "Periodic-Certified-Reopt":
        cap = max(r_f, b_tot // len(PERIODIC_CHECKPOINT_EPOCHS))  # 6 * R
    elif arm_name in (
        "Covariate-Drift-Certified-Reopt",
        "Naive-PValue-Certified-Reopt",
        "SR-SWO",
    ):
        cap = 18 * r_f  # Identical 18 * R = 18,432 cap across all 3 adaptive-trigger arms
    else:
        raise ValueError(f"Unknown arm_name={arm_name!r}")
    usable = min(rem, cap)
    return (usable // r_f) * r_f


def _concentrated_cheap_boundary_points(
    benchmark: NonStationaryOpsBenchmark,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Domain-agnostic sparse/concentrated `[0, 1]^d` points radially projected via `eval_cheap_batch`."""
    if n <= 0:
        return np.empty((0, benchmark.dim), dtype=np.float64)
    d = benchmark.dim
    sob_seed = int(rng.integers(0, 2 ** 31 - 1))
    U = sobol_unit_points(d, int(n), sob_seed)
    ops = np.power(U[:, : d - 2], 2.2)
    eta_u = 0.15 + 0.70 * U[:, d - 2 :]

    lo = np.zeros(n, dtype=np.float64)
    hi = np.full(n, 3.2, dtype=np.float64)
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        cand = np.hstack([np.clip(ops * mid[:, None], 0.0, 1.0), eta_u])
        feas = benchmark.eval_cheap_batch(cand)[:, 0] <= -0.05
        lo = np.where(feas, mid, lo)
        hi = np.where(feas, hi, mid)
    out = np.hstack([np.clip(ops * lo[:, None], 0.0, 1.0), eta_u])
    bad = benchmark.eval_cheap_batch(out)[:, 0] > 0.0
    if np.any(bad):
        out[bad, : d - 2] *= 0.90
    return out


def _generate_episode_candidate_pool(
    benchmark: NonStationaryOpsBenchmark,
    anchor: np.ndarray,
    tr_length: float,
    n_cand: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Build cheap-feasible candidate pool mixing local TR around `anchor` + global/boundary exploration."""
    d = benchmark.dim
    n_tot = int(n_cand)
    n_tr = max(1, int(0.45 * n_tot))
    n_conc = max(1, int(0.32 * n_tot))
    n_glob = max(1, n_tot - n_tr - n_conc)

    lb = np.clip(anchor - 0.5 * tr_length, 0.0, 1.0)
    ub = np.clip(anchor + 0.5 * tr_length, 0.0, 1.0)
    prob_pert = min(16.0 / float(d), 1.0)
    tr_list: List[np.ndarray] = []
    n_acc = 0
    for _ in range(5):
        b_sz = max(256, 2 * n_tr)
        U = sobol_unit_points(d, b_sz, int(rng.integers(0, 2 ** 31 - 1)))
        pert = lb[None, :] + (ub - lb)[None, :] * U
        mask = rng.random((b_sz, d)) < prob_pert
        empty = ~np.any(mask, axis=1)
        if np.any(empty):
            mask[empty, rng.integers(0, d, size=int(np.sum(empty)))] = True
        cands = np.repeat(anchor[None, :], b_sz, axis=0)
        cands[mask] = pert[mask]
        ok = cands[benchmark.eval_cheap_batch(cands)[:, 0] <= 0.0]
        if len(ok) > 0:
            tr_list.append(ok)
            n_acc += len(ok)
        if n_acc >= n_tr:
            break
    if n_acc >= n_tr:
        X_tr = np.vstack(tr_list)[:n_tr]
    else:
        need = n_tr - n_acc
        pad = sobol_cheap_feasible_points(benchmark, need, seed=int(rng.integers(0, 2 ** 31 - 1)))
        X_tr = np.vstack(tr_list + [pad])[:n_tr] if tr_list else pad

    X_conc = _concentrated_cheap_boundary_points(benchmark, n_conc, rng)
    X_glob = sobol_cheap_feasible_points(benchmark, n_glob, seed=int(rng.integers(0, 2 ** 31 - 1)))

    pool = np.vstack([X_tr, X_conc, X_glob])[:n_tot].copy()
    assert np.all(benchmark.eval_cheap_batch(pool)[:, 0] <= 1e-12)
    return pool


def _analytical_cert_margins(
    g_var_ep: np.ndarray,
    R_eval: int,
    next_slot_idx: int,
    alpha_cert: float,
) -> Tuple[float, float]:
    """Interior acquisition safety margin scaled to `delta_{next_slot_idx}(alpha_cert)`."""
    delta_ref = hurwitz_alpha_spending_delta(max(1, int(next_slot_idx)), alpha_cert)
    scen_sd = np.sqrt(np.maximum(np.asarray(g_var_ep, dtype=np.float64) * float(R_eval), 0.0))
    med_sd = np.median(scen_sd, axis=0)
    scale = 1.45 * math.sqrt(max(0.0, -2.0 * math.log(delta_ref)) / float(R_eval))
    return (max(0.055, float(med_sd[0] * scale)), max(0.055, float(med_sd[1] * scale)))


def _switching_gate_decision(
    X_ep: np.ndarray,
    f_ep: np.ndarray,
    g_ep: np.ndarray,
    cert_c_ep: Sequence[bool],
    c_sw: float,
) -> Tuple[np.ndarray, bool, str, Optional[int]]:
    """Shared causal switching-aware deployment rule selecting `x^{(k+1)}` across all re-opt arms."""
    x_cur = X_ep[0].copy()
    f_cur = float(f_ep[0])
    g_cur = g_ep[0]
    inc_verified_safe = bool(cert_c_ep[0] and np.max(g_cur) <= 0.0)

    cert_indices = [
        idx
        for idx in range(1, len(X_ep))
        if bool(cert_c_ep[idx]) and not np.array_equal(X_ep[idx], x_cur)
    ]
    if not cert_indices:
        return x_cur, False, "no_certified_candidate", None

    best_idx = max(cert_indices, key=lambda idx: float(f_ep[idx]))
    f_best = float(f_ep[best_idx])

    if not inc_verified_safe:
        return X_ep[best_idx].copy(), True, "feasibility_repair", int(best_idx)
    if f_best - f_cur > float(c_sw):
        return X_ep[best_idx].copy(), True, "value_upgrade", int(best_idx)
    return x_cur, False, "hysteresis_hold", int(best_idx)


def _run_certified_saas_scbo_episode(
    benchmark: NonStationaryOpsBenchmark,
    *,
    arm_name: str,
    seed: int,
    epoch_k: int,
    x_cur: np.ndarray,
    n_slots: int,
    start_sim_slot_idx: int,
    alpha_cert: float,
    c_sw: float,
    n_cand: int = DEFAULT_N_CAND_EP,
) -> Tuple[np.ndarray, bool, str, int, List[Dict[str, Any]], np.ndarray]:
    """Execute one shared `Certified-SAAS-SCBO` episode at end of `epoch_k` to select `x^{(k+1)}`."""
    if n_slots < 1:
        raise ValueError(f"n_slots must be >= 1, got {n_slots}")
    arm_code = ARM_STREAM_CODES[arm_name]
    r_eval = benchmark.R_eval

    X_ep_list: List[np.ndarray] = []
    f_mean_list: List[float] = []
    f_var_list: List[float] = []
    g_mean_list: List[List[float]] = []
    g_var_list: List[List[float]] = []
    cert_list: List[bool] = []
    slot_records: List[Dict[str, Any]] = []
    sim_slot = int(start_sim_slot_idx)

    def eval_and_record(cand_x: np.ndarray, role: str) -> None:
        nonlocal sim_slot
        sim_slot += 1
        xv = np.asarray(cand_x, dtype=np.float64).ravel().copy()
        F_s, G_s, gc_s = benchmark.evaluate_sim_slot(
            xv,
            seed=seed,
            arm_name=arm_name,
            epoch_k=epoch_k,
            sim_slot_idx=sim_slot,
            n_reps=r_eval,
        )
        if gc_s > 1e-12:
            raise RuntimeError(f"Cheap-infeasible candidate evaluated in {arm_name}: g_cheap={gc_s}")
        fm, fv = sample_mean_and_mean_var(F_s)
        gm0, gv0 = sample_mean_and_mean_var(G_s[:, 0])
        gm1, gv1 = sample_mean_and_mean_var(G_s[:, 1])
        delta_s = hurwitz_alpha_spending_delta(sim_slot, alpha_cert)
        c_pass, max_logs = berger_iut_cert_c(G_s, benchmark.tight_G_bounds(xv), gc_s, delta_s)

        X_ep_list.append(xv)
        f_mean_list.append(fm)
        f_var_list.append(fv)
        g_mean_list.append([gm0, gm1])
        g_var_list.append([gv0, gv1])
        cert_list.append(bool(c_pass))
        slot_records.append(
            {
                "sim_slot_idx": int(sim_slot),
                "epoch_k": int(epoch_k),
                "role": role,
                "n_reps": int(r_eval),
                "delta_slot": float(delta_s),
                "f_hat": float(fm),
                "f_var_hat": float(fv),
                "g_hat": [float(gm0), float(gm1)],
                "g_var_hat": [float(gv0), float(gv1)],
                "g_cheap": float(gc_s),
                "cert_c_pass": bool(c_pass),
                "cert_c_max_log_M": [float(max_logs[0]), float(max_logs[1])],
            }
        )

    # Slot 0: Always audit current operating policy x^{(k)} on fresh R_eval stream from P_k
    eval_and_record(x_cur, "incumbent_audit")

    n_rem = n_slots - 1
    if n_rem > 0:
        n_seed = min(n_rem, max(3, n_slots // 3))
        init_rng = _make_acq_rng(seed, arm_code, epoch_k, 0)
        n_tr_init = 1
        n_conc_init = max(1, (2 * (n_seed - 1) + 1) // 3)
        n_sob_init = max(0, n_seed - n_tr_init - n_conc_init)
        X_init_tr = _generate_episode_candidate_pool(
            benchmark, x_cur, 0.40, max(16, 4 * n_tr_init), init_rng
        )[:n_tr_init]
        X_init_conc = _concentrated_cheap_boundary_points(benchmark, n_conc_init, init_rng)
        parts = [X_init_tr, X_init_conc]
        if n_sob_init > 0:
            parts.append(
                sobol_cheap_feasible_points(
                    benchmark, n_sob_init, seed=int(init_rng.integers(0, 2 ** 31 - 1))
                )
            )
        X_seed = np.vstack(parts)[:n_seed]
        for s_i in range(n_seed):
            eval_and_record(X_seed[s_i], "episode_init")

        tr_len = 0.45
        for bo_step in range(n_rem - n_seed):
            X_arr = np.vstack(X_ep_list)
            fm_arr = np.asarray(f_mean_list, dtype=np.float64)
            fv_arr = np.asarray(f_var_list, dtype=np.float64)
            gm_arr = np.asarray(g_mean_list, dtype=np.float64)
            gv_arr = np.asarray(g_var_list, dtype=np.float64)

            m0, m1 = _analytical_cert_margins(gv_arr, r_eval, sim_slot + 1, alpha_cert)
            thr0, thr1 = -abs(m0), -abs(m1)

            cert_arr = np.asarray(cert_list, dtype=bool)
            cert_new = cert_arr.copy()
            cert_new[0] = False
            if np.any(cert_new):
                c_idx = np.where(cert_new)[0]
                anchor = X_arr[int(c_idx[int(np.argmax(fm_arr[c_idx]))])]
            else:
                margin_deficit = np.maximum(gm_arr[:, 0] - thr0, 0.0) + np.maximum(gm_arr[:, 1] - thr1, 0.0)
                if np.any(margin_deficit <= 0.0):
                    d_idx = np.where(margin_deficit <= 0.0)[0]
                    anchor = X_arr[int(d_idx[int(np.argmax(fm_arr[d_idx]))])]
                else:
                    anchor = X_arr[int(np.argmin(margin_deficit + 0.25 * np.maximum(gm_arr[:, 1] - thr1, 0.0)))]

            step_rng = _make_acq_rng(seed, arm_code, epoch_k, bo_step + 1)
            X_pool = _generate_episode_candidate_pool(benchmark, anchor, tr_len, n_cand, step_rng)

            gp_f = SAASMatern52GP(max_iter=GP_EPISODE_MAX_ITER).fit(X_arr, fm_arr, obs_vars=fv_arr)
            gp_g0 = SAASMatern52GP(max_iter=GP_EPISODE_MAX_ITER).fit(
                X_arr, gm_arr[:, 0], obs_vars=gv_arr[:, 0]
            )
            gp_g1 = SAASMatern52GP(max_iter=GP_EPISODE_MAX_ITER).fit(
                X_arr, gm_arr[:, 1], obs_vars=gv_arr[:, 1]
            )

            f_draw = sample_gp_joint(gp_f, X_pool, step_rng, n_samples=1)[0]
            g0_draw = sample_gp_joint(gp_g0, X_pool, step_rng, n_samples=1)[0]
            g1_draw = sample_gp_joint(gp_g1, X_pool, step_rng, n_samples=1)[0]

            min_dist = np.min(np.linalg.norm(X_pool[:, None, :] - X_arr[None, :, :], axis=2), axis=1)
            novel = min_dist > 1e-7
            feas_cand = (g0_draw <= thr0) & (g1_draw <= thr1) & novel
            if np.any(feas_cand):
                idx_ok = np.where(feas_cand)[0]
                if np.any(cert_new):
                    pick = int(idx_ok[int(np.argmax(f_draw[idx_ok]))])
                else:
                    # Before first certified repair is secured, blend profit with interior safety slack
                    safety_bonus = -18.0 * np.maximum(g0_draw[idx_ok], g1_draw[idx_ok])
                    pick = int(idx_ok[int(np.argmax(f_draw[idx_ok] + safety_bonus))])
            else:
                viol_cand = np.maximum(g0_draw - thr0, 0.0) + 1.5 * np.maximum(g1_draw - thr1, 0.0)
                viol_cand = np.where(novel, viol_cand, float("inf"))
                pick = int(np.argmin(viol_cand))

            prev_best = float(np.max(fm_arr[cert_new])) if np.any(cert_new) else None
            eval_and_record(X_pool[pick], "saas_scbo_step")
            if cert_list[-1] and (prev_best is None or f_mean_list[-1] > prev_best + 0.2):
                tr_len = min(0.75, tr_len * 1.15)
            else:
                tr_len = max(0.20, tr_len * 0.90)

    X_ep_all = np.vstack(X_ep_list)
    f_ep_all = np.asarray(f_mean_list, dtype=np.float64)
    g_ep_all = np.asarray(g_mean_list, dtype=np.float64)
    x_next, switched_for_next, reason, _ = _switching_gate_decision(
        X_ep_all, f_ep_all, g_ep_all, cert_list, c_sw
    )
    return x_next, switched_for_next, reason, sim_slot, slot_records, X_ep_all


def _make_arm_detector(
    arm_name: str,
    benchmark: NonStationaryOpsBenchmark,
    x_init: np.ndarray,
    arl_threshold: float,
) -> Any:
    if arm_name in ("Static-Incumbent", "Periodic-Certified-Reopt"):
        return None
    if arm_name == "Covariate-Drift-Certified-Reopt":
        return TwoSampleCovariateDriftDetector(benchmark.n_covariates, alpha_ks=DEFAULT_KS_ALPHA)
    if arm_name == "Naive-PValue-Certified-Reopt":
        return NaiveFixedSampleZDetector(z_crit=NAIVE_Z_CRIT_95)
    if arm_name == "SR-SWO":
        return MixtureSRBettingEDetector(
            benchmark.tight_G_bounds(x_init), arl_threshold=float(arl_threshold)
        )
    raise ValueError(f"Unknown arm_name={arm_name!r}")


def _check_detector_epoch(
    arm_name: str,
    detector: Any,
    epoch_k: int,
    live_obs: Dict[str, Any],
) -> Tuple[bool, float]:
    """Return `(triggered, primary_detector_stat)` at the end of `epoch_k` (`k < K`)."""
    if arm_name == "Static-Incumbent":
        return False, 0.0
    if arm_name == "Periodic-Certified-Reopt":
        trig = int(epoch_k) in PERIODIC_CHECKPOINT_EPOCHS
        return trig, 1.0 if trig else 0.0
    if arm_name == "Covariate-Drift-Certified-Reopt":
        info = detector.update_epoch(live_obs["covariates"])
        return bool(info["triggered"]), float(info["bonferroni_p"])
    if arm_name == "Naive-PValue-Certified-Reopt":
        info = detector.update_epoch(live_obs["G_live"])
        return bool(info["triggered"]), float(info["max_one_sided_lcb"])
    if arm_name == "SR-SWO":
        info = detector.update_epoch(live_obs["G_live"])
        stat = float(info["sr_stat_epoch_max"])
        return bool(info["triggered"]), (1e120 if math.isinf(stat) else stat)
    raise ValueError(f"Unknown arm_name={arm_name!r}")


def _post_episode_detector_update(
    arm_name: str,
    detector: Any,
    benchmark: NonStationaryOpsBenchmark,
    x_next: np.ndarray,
    switched_for_next: bool,
) -> None:
    if arm_name == "SR-SWO":
        detector.reset_for_policy(benchmark.tight_G_bounds(x_next))
    elif arm_name == "Covariate-Drift-Certified-Reopt" and switched_for_next:
        detector.reset_for_policy()


def score_campaign_on_ground_truth(
    benchmark: NonStationaryOpsBenchmark,
    deployed_policies: np.ndarray,
    epoch_records: Sequence[Dict[str, Any]],
    slot_records: Sequence[Dict[str, Any]],
    X_sim_obs: np.ndarray,
    *,
    c_sw: float = DEFAULT_C_SW,
) -> Dict[str, Any]:
    """Score strictly causal 24-epoch deployed trajectory `(x^{(1)}, ..., x^{(K)})` on `R_test = 20,000`.

    Causal Delay Convention (`first_breach_detection_delay_epochs`):
      `delay = 0` means the detector triggers at the end of the onset epoch `k = k_onset`
      (`k_onset = 13` in `DriftA`, `k_onset = 6` in `DriftB`) so the certified repair deploys
      at the start of `k_onset + 1` (the earliest causally possible recovery epoch). If an arm
      never triggers across `k_onset .. K - 1`, `delay = K - k_onset`.
    """
    K = benchmark.n_epochs
    if deployed_policies.shape != (K, benchmark.dim) or len(epoch_records) != K:
        raise ValueError("Invalid deployed_policies or epoch_records length")

    x0 = benchmark.x_init_deployed()
    if not np.array_equal(deployed_policies[0], x0):
        raise ValueError("Causal violation: epoch 1 policy x^{(1)} must equal x_init_deployed()")

    cum_safe_net = 0.0
    cum_raw_safe = 0.0
    cum_f_unpenalized = 0.0
    n_feas_epochs = 0
    n_switches = 0
    n_triggers = 0
    n_episodes = 0
    n_false_cert_switches = 0

    is_drift_a = benchmark.drift_profile == "DriftA_IrrelevantShift_Then_AbruptBreach"
    safe_prefix_end = 12 if is_drift_a else 5
    first_breach_onset = 13 if is_drift_a else 6

    pre_breach_triggers = 0
    pre_breach_switches = 0
    irrel_shift_triggers = 0
    irrel_shift_switches = 0
    first_breach_delay: Optional[int] = None

    epoch_gt_list: List[Dict[str, Any]] = []

    for k in range(1, K + 1):
        rec = epoch_records[k - 1]
        xk = deployed_policies[k - 1]
        reg = benchmark.regime_at_epoch(k)
        gt_k = benchmark.evaluate_ground_truth(xk, reg)

        switched_into = False if k == 1 else (not np.array_equal(xk, deployed_policies[k - 2]))
        if switched_into != bool(rec["switched_into_epoch"]):
            raise ValueError(f"Epoch {k} switched_into_epoch flag mismatch")

        trig = bool(rec["triggered"])
        ep_ran = bool(rec["episode_ran"])
        sw_next = bool(rec["switched_for_next_epoch"])

        if k == K:
            if trig or ep_ran or sw_next:
                raise ValueError("Causal violation: terminal epoch K cannot trigger post-horizon re-opt")
        else:
            actual_sw_next = not np.array_equal(deployed_policies[k], xk)
            if actual_sw_next != sw_next:
                raise ValueError(f"Epoch {k} switched_for_next_epoch mismatch against x^{{({k + 1})}}")

        sw_cost = float(c_sw) if switched_into else 0.0
        net_u = float(gt_k["safe_utility"]) - sw_cost

        cum_safe_net += net_u
        cum_raw_safe += float(gt_k["safe_utility"])
        cum_f_unpenalized += float(gt_k["f_true"])
        if gt_k["is_truly_feasible"]:
            n_feas_epochs += 1
        if switched_into:
            n_switches += 1
        if trig:
            n_triggers += 1
        if ep_ran:
            n_episodes += 1

        # Theorem 3(2): Any repair x^{(k+1)} != x^{(k)} certified at end of epoch k must be truly feasible under P_k
        if sw_next and k < K:
            gt_repair_pk = benchmark.evaluate_ground_truth(deployed_policies[k], reg)
            if not gt_repair_pk["is_truly_feasible"]:
                n_false_cert_switches += 1

        if k <= safe_prefix_end:
            if trig:
                pre_breach_triggers += 1
            if sw_next:
                pre_breach_switches += 1

        if reg in ("Regime1_IrrelevantShift", "Regime1B_IrrelevantShiftPost2A") and gt_k["is_truly_feasible"]:
            if trig:
                irrel_shift_triggers += 1
            if sw_next:
                irrel_shift_switches += 1

        if k >= first_breach_onset and first_breach_delay is None and trig:
            first_breach_delay = int(k - first_breach_onset)

        epoch_gt_list.append(
            {
                "epoch_k": int(k),
                "regime": reg,
                "switched_into_epoch": switched_into,
                "triggered": trig,
                "episode_ran": ep_ran,
                "switched_for_next_epoch": sw_next,
                "f_true": float(gt_k["f_true"]),
                "is_truly_feasible": bool(gt_k["is_truly_feasible"]),
                "max_true_violation": float(gt_k["max_true_violation"]),
                "safe_utility": float(gt_k["safe_utility"]),
                "net_safe_utility": float(net_u),
            }
        )

    if first_breach_delay is None:
        first_breach_delay = int(K - first_breach_onset)

    n_cert_cands = 0
    n_false_cert_cands = 0
    for idx, srec in enumerate(slot_records):
        if bool(srec["cert_c_pass"]):
            n_cert_cands += 1
            reg_s = benchmark.regime_at_epoch(int(srec["epoch_k"]))
            gt_s = benchmark.evaluate_ground_truth(X_sim_obs[idx], reg_s)
            if not gt_s["is_truly_feasible"]:
                n_false_cert_cands += 1

    return {
        "cum_safe_net_utility": float(cum_safe_net),
        "mean_epoch_safe_net_utility": float(cum_safe_net / float(K)),
        "cum_raw_safe_utility_no_sw": float(cum_raw_safe),
        "cum_f_true_unpenalized": float(cum_f_unpenalized),
        "total_switching_cost": float(n_switches * float(c_sw)),
        "n_switches": int(n_switches),
        "n_triggers": int(n_triggers),
        "n_episodes_run": int(n_episodes),
        "epoch_feasibility_rate": float(n_feas_epochs / float(K)),
        "n_feasible_epochs": int(n_feas_epochs),
        "pre_breach_false_alarm_triggers": int(pre_breach_triggers),
        "pre_breach_false_alarm_switches": int(pre_breach_switches),
        "irrelevant_shift_false_triggers": int(irrel_shift_triggers),
        "irrelevant_shift_false_switches": int(irrel_shift_switches),
        "first_breach_detection_delay_epochs": int(first_breach_delay),
        "n_certified_switches": int(n_switches),
        "n_false_certified_switches": int(n_false_cert_switches),
        "any_post_repair_false_certification": bool(n_false_cert_switches > 0),
        "n_certified_candidates": int(n_cert_cands),
        "n_false_certified_candidates": int(n_false_cert_cands),
        "any_candidate_false_certification": bool(n_false_cert_cands > 0),
        "epoch_trajectory": epoch_gt_list,
    }


def run_c3_arm(
    arm_name: str,
    benchmark: NonStationaryOpsBenchmark,
    seed: int,
    *,
    B_sim: int = DEFAULT_B_SIM,
    c_sw: float = DEFAULT_C_SW,
    alpha_cert: float = DEFAULT_ALPHA_CERT,
    arl_threshold: float = DEFAULT_ARL_THRESHOLD,
    n_cand: int = DEFAULT_N_CAND_EP,
) -> Dict[str, Any]:
    """Execute one strictly causal multi-epoch control arm over `K = 24` epochs."""
    if arm_name not in C3_ARMS:
        raise ValueError(f"Unknown arm_name={arm_name!r}; expected one of {C3_ARMS}")
    t0 = time.perf_counter()

    x_init = benchmark.x_init_deployed().copy()
    if benchmark.eval_cheap(x_init) > 0.0:
        raise ValueError("x_init_deployed must satisfy g_cheap <= 0")
    x_init_sha = compute_array_sha256(x_init)

    K = benchmark.n_epochs
    x_cur = x_init.copy()
    rem_budget = int(B_sim)
    sim_slot_idx = 0
    detector = _make_arm_detector(arm_name, benchmark, x_cur, arl_threshold)

    deployed_list: List[np.ndarray] = []
    epoch_records: List[Dict[str, Any]] = []
    all_slot_records: List[Dict[str, Any]] = []
    X_sim_chunks: List[np.ndarray] = []

    for k in range(1, K + 1):
        # 1. START of epoch k: commit operating policy x^{(k)} BEFORE observing epoch k telemetry
        x_deployed_k = x_cur.copy()
        switched_into = False if k == 1 else (not np.array_equal(x_deployed_k, deployed_list[-1]))
        deployed_list.append(x_deployed_k)

        # 2. DURING epoch k: observe free live operational scenarios under x^{(k)}
        live_obs = benchmark.observe_live_epoch(x_deployed_k, seed=int(seed), epoch_k=k)

        # 3. END of epoch k: only if k < K, inspect detector & optionally re-optimize for epoch k + 1
        if k == K:
            epoch_records.append(
                {
                    "epoch_k": int(k),
                    "regime": live_obs["regime"],
                    "switched_into_epoch": bool(switched_into),
                    "triggered": False,
                    "detector_stat": 0.0,
                    "episode_ran": False,
                    "n_ep_slots": 0,
                    "slot_start": 0,
                    "slot_end": 0,
                    "switched_for_next_epoch": False,
                    "switch_reason": "horizon_end",
                    "rem_budget_after": int(rem_budget),
                }
            )
            continue

        triggered, det_stat = _check_detector_epoch(arm_name, detector, k, live_obs)
        ep_budget = (
            episode_budget_for_arm(arm_name, rem_budget, B_sim=B_sim, R_eval=benchmark.R_eval)
            if triggered
            else 0
        )
        n_slots = ep_budget // benchmark.R_eval

        if triggered and n_slots >= 1:
            slot_start = sim_slot_idx + 1
            x_next, switched_for_next, reason, sim_slot_idx, ep_slots, X_ep = _run_certified_saas_scbo_episode(
                benchmark,
                arm_name=arm_name,
                seed=int(seed),
                epoch_k=k,
                x_cur=x_deployed_k,
                n_slots=n_slots,
                start_sim_slot_idx=sim_slot_idx,
                alpha_cert=alpha_cert,
                c_sw=c_sw,
                n_cand=n_cand,
            )
            rem_budget -= n_slots * benchmark.R_eval
            all_slot_records.extend(ep_slots)
            X_sim_chunks.append(X_ep)
            _post_episode_detector_update(arm_name, detector, benchmark, x_next, switched_for_next)
            x_cur = x_next.copy()
            epoch_records.append(
                {
                    "epoch_k": int(k),
                    "regime": live_obs["regime"],
                    "switched_into_epoch": bool(switched_into),
                    "triggered": True,
                    "detector_stat": float(det_stat),
                    "episode_ran": True,
                    "n_ep_slots": int(n_slots),
                    "slot_start": int(slot_start),
                    "slot_end": int(sim_slot_idx),
                    "switched_for_next_epoch": bool(switched_for_next),
                    "switch_reason": reason,
                    "rem_budget_after": int(rem_budget),
                }
            )
        else:
            epoch_records.append(
                {
                    "epoch_k": int(k),
                    "regime": live_obs["regime"],
                    "switched_into_epoch": bool(switched_into),
                    "triggered": bool(triggered),
                    "detector_stat": float(det_stat),
                    "episode_ran": False,
                    "n_ep_slots": 0,
                    "slot_start": 0,
                    "slot_end": 0,
                    "switched_for_next_epoch": False,
                    "switch_reason": "budget_exhausted" if triggered else "no_trigger",
                    "rem_budget_after": int(rem_budget),
                }
            )

    deployed_arr = np.vstack(deployed_list)
    X_sim_obs = np.vstack(X_sim_chunks) if X_sim_chunks else np.empty((0, benchmark.dim), dtype=np.float64)
    total_reps_used = int(B_sim) - int(rem_budget)
    assert total_reps_used == len(X_sim_obs) * benchmark.R_eval

    gt_summary = score_campaign_on_ground_truth(
        benchmark, deployed_arr, epoch_records, all_slot_records, X_sim_obs, c_sw=c_sw
    )
    wall_sec = float(time.perf_counter() - t0)

    return {
        "arm": arm_name,
        "B_sim": int(B_sim),
        "R_eval": int(benchmark.R_eval),
        "c_sw": float(c_sw),
        "alpha_cert": float(alpha_cert),
        "arl_threshold": float(arl_threshold),
        "x_init_sha256": x_init_sha,
        "total_sim_reps_used": int(total_reps_used),
        "n_sim_slots_used": int(len(X_sim_obs)),
        "wall_sec": wall_sec,
        **gt_summary,
        "raw_receipt": {
            "X_sim_obs": X_sim_obs.tolist(),
            "deployed_policies": deployed_arr.tolist(),
            "epoch_records": epoch_records,
            "slot_records": all_slot_records,
            "total_sim_reps_used": int(total_reps_used),
        },
    }


def replay_c3_arm(
    arm_name: str,
    benchmark: NonStationaryOpsBenchmark,
    seed: int,
    X_sim_obs: np.ndarray,
    *,
    B_sim: int = DEFAULT_B_SIM,
    c_sw: float = DEFAULT_C_SW,
    alpha_cert: float = DEFAULT_ALPHA_CERT,
    arl_threshold: float = DEFAULT_ARL_THRESHOLD,
) -> Dict[str, Any]:
    """Fail-closed causal state-machine replay from `X_sim_obs` proposals alone."""
    if arm_name not in C3_ARMS:
        raise ValueError(f"Unknown arm_name={arm_name!r}")
    X_arr = np.asarray(X_sim_obs, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[1] != benchmark.dim:
        raise ValueError(f"Invalid X_sim_obs shape={X_arr.shape}")
    if len(X_arr) > 0 and np.any((X_arr < 0.0) | (X_arr > 1.0)):
        raise ValueError("X_sim_obs contains point outside [0, 1]^d")
    if len(X_arr) * benchmark.R_eval > int(B_sim):
        raise ValueError(f"X_sim_obs exceeds B_sim={B_sim}")

    K = benchmark.n_epochs
    x_cur = benchmark.x_init_deployed().copy()
    rem_budget = int(B_sim)
    sim_slot_idx = 0
    cursor = 0
    r_eval = benchmark.R_eval
    detector = _make_arm_detector(arm_name, benchmark, x_cur, arl_threshold)

    deployed_list: List[np.ndarray] = []
    epoch_records: List[Dict[str, Any]] = []
    slot_records: List[Dict[str, Any]] = []

    for k in range(1, K + 1):
        x_deployed_k = x_cur.copy()
        switched_into = False if k == 1 else (not np.array_equal(x_deployed_k, deployed_list[-1]))
        deployed_list.append(x_deployed_k)

        live_obs = benchmark.observe_live_epoch(x_deployed_k, seed=int(seed), epoch_k=k)
        if k == K:
            epoch_records.append(
                {
                    "epoch_k": int(k),
                    "regime": live_obs["regime"],
                    "switched_into_epoch": bool(switched_into),
                    "triggered": False,
                    "detector_stat": 0.0,
                    "episode_ran": False,
                    "n_ep_slots": 0,
                    "slot_start": 0,
                    "slot_end": 0,
                    "switched_for_next_epoch": False,
                    "switch_reason": "horizon_end",
                    "rem_budget_after": int(rem_budget),
                }
            )
            continue

        triggered, det_stat = _check_detector_epoch(arm_name, detector, k, live_obs)
        ep_budget = (
            episode_budget_for_arm(arm_name, rem_budget, B_sim=B_sim, R_eval=r_eval)
            if triggered
            else 0
        )
        n_slots = ep_budget // r_eval

        if triggered and n_slots >= 1:
            if cursor + n_slots > len(X_arr):
                raise ValueError(
                    f"Replay ran out of X_sim_obs rows at epoch {k}: need {cursor + n_slots}, have {len(X_arr)}"
                )
            X_ep = X_arr[cursor : cursor + n_slots]
            cursor += n_slots
            if not np.allclose(X_ep[0], x_deployed_k, atol=0.0, rtol=0.0):
                raise ValueError(f"Epoch {k} slot 0 does not match operating policy x^{{({k})}}")

            slot_start = sim_slot_idx + 1
            f_ep_list: List[float] = []
            g_ep_list: List[List[float]] = []
            cert_ep_list: List[bool] = []

            for m_i in range(n_slots):
                sim_slot_idx += 1
                xv = X_ep[m_i]
                F_s, G_s, gc_s = benchmark.evaluate_sim_slot(
                    xv,
                    seed=int(seed),
                    arm_name=arm_name,
                    epoch_k=k,
                    sim_slot_idx=sim_slot_idx,
                    n_reps=r_eval,
                )
                if gc_s > 1e-12:
                    raise ValueError(f"Epoch {k} evaluated cheap-infeasible point: g_cheap={gc_s}")
                fm, fv = sample_mean_and_mean_var(F_s)
                gm0, gv0 = sample_mean_and_mean_var(G_s[:, 0])
                gm1, gv1 = sample_mean_and_mean_var(G_s[:, 1])
                delta_s = hurwitz_alpha_spending_delta(sim_slot_idx, alpha_cert)
                c_pass, max_logs = berger_iut_cert_c(G_s, benchmark.tight_G_bounds(xv), gc_s, delta_s)

                role = "incumbent_audit" if m_i == 0 else (
                    "episode_init" if m_i <= min(n_slots - 1, max(3, n_slots // 3)) else "saas_scbo_step"
                )
                f_ep_list.append(fm)
                g_ep_list.append([gm0, gm1])
                cert_ep_list.append(bool(c_pass))
                slot_records.append(
                    {
                        "sim_slot_idx": int(sim_slot_idx),
                        "epoch_k": int(k),
                        "role": role,
                        "n_reps": int(r_eval),
                        "delta_slot": float(delta_s),
                        "f_hat": float(fm),
                        "f_var_hat": float(fv),
                        "g_hat": [float(gm0), float(gm1)],
                        "g_var_hat": [float(gv0), float(gv1)],
                        "g_cheap": float(gc_s),
                        "cert_c_pass": bool(c_pass),
                        "cert_c_max_log_M": [float(max_logs[0]), float(max_logs[1])],
                    }
                )

            x_next, switched_for_next, reason, _ = _switching_gate_decision(
                X_ep,
                np.asarray(f_ep_list, dtype=np.float64),
                np.asarray(g_ep_list, dtype=np.float64),
                cert_ep_list,
                c_sw,
            )
            rem_budget -= n_slots * r_eval
            _post_episode_detector_update(arm_name, detector, benchmark, x_next, switched_for_next)
            x_cur = x_next.copy()
            epoch_records.append(
                {
                    "epoch_k": int(k),
                    "regime": live_obs["regime"],
                    "switched_into_epoch": bool(switched_into),
                    "triggered": True,
                    "detector_stat": float(det_stat),
                    "episode_ran": True,
                    "n_ep_slots": int(n_slots),
                    "slot_start": int(slot_start),
                    "slot_end": int(sim_slot_idx),
                    "switched_for_next_epoch": bool(switched_for_next),
                    "switch_reason": reason,
                    "rem_budget_after": int(rem_budget),
                }
            )
        else:
            epoch_records.append(
                {
                    "epoch_k": int(k),
                    "regime": live_obs["regime"],
                    "switched_into_epoch": bool(switched_into),
                    "triggered": bool(triggered),
                    "detector_stat": float(det_stat),
                    "episode_ran": False,
                    "n_ep_slots": 0,
                    "slot_start": 0,
                    "slot_end": 0,
                    "switched_for_next_epoch": False,
                    "switch_reason": "budget_exhausted" if triggered else "no_trigger",
                    "rem_budget_after": int(rem_budget),
                }
            )

    if cursor != len(X_arr):
        raise ValueError(f"Unconsumed X_sim_obs rows in replay: consumed {cursor} != {len(X_arr)}")

    deployed_arr = np.vstack(deployed_list)
    total_reps_used = int(B_sim) - int(rem_budget)
    gt_summary = score_campaign_on_ground_truth(
        benchmark, deployed_arr, epoch_records, slot_records, X_arr, c_sw=c_sw
    )
    return {
        "deployed_policies": deployed_arr,
        "epoch_records": epoch_records,
        "slot_records": slot_records,
        "total_sim_reps_used": int(total_reps_used),
        "n_sim_slots_used": int(len(X_arr)),
        "gt_summary": gt_summary,
    }
