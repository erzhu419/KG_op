"""Cluster Shard Worker, Zero-Resolve Backfiller & Aggregator for BMP Track A Pilots/Sweeps.

Implements GPT-6 Pro §2.2–2.3 & Round-2 Review §3.2–3.5, §5.2 specifications:
- Enforces `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` before numerical imports.
- Runs each individual instance in an isolated single-threaded child process inside the shard so
  `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss` records exact per-instance `peak_rss_mb`.
- Run-ID governance: stores immutable `run_id`, `suite`, `manifest_hash`, `source_commit`, code
  SHA-256s, and full `spec_params` in every compact/raw JSON; strictly verifies all governance
  fields before skipping any existing `inst_XX.json` AND inside `aggregate`.
- Direct scalar first-hit trajectory timestamps (never overwritten by repeated vector hashes):
  `T_first_incumbent`, `T_gap_2pct`, `T_cert_2pct`, `T_K_2pct`, `H_2pct_U_ref`,
  `T_gap_1pct`, `T_cert_1pct`, `T_K_1pct`, `H_1pct_U_ref`, `T_gap_1e_4`,
  plus `root_bound_gap_to_final_incumbent`.
- Per-facility expansion ratio `r_i = e_i / e_bar_i` across opened facilities `{i : y_i = 1}`:
  `R_E`, `f_low` (`r_i <= 0.05`), `f_int` (`0.05 < r_i < 0.95`), `f_high` (`r_i >= 0.95`),
  exact-tolerance boundary fractions (`f_zero_1e6`, `f_strict_interior_1e6`, `f_full_1e6`),
  and quantiles of `r_i`.
- GPT-6 Pro §5.2 LP Verification (`lp_verify_sec`) vs Fixed-`y*` LP Completion (`lp_completion_sec`)
  timing and objective-match diagnostic on each solved instance's optimal `y*`.
- Zero-resolve backfill (`backfill-pilot48`) reconstructing exact discovery & per-facility metrics
  from the 48 saved cluster raw JSONs without re-solving a single MILP.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import highspy
import numpy as np
import scipy

from src.benchmarks.track_a_pilot_generator import (
    EXP_SWEEP_BASE_SEED,
    EXP_SWEEP_CAP_RATIO,
    EXP_SWEEP_GAMMA,
    EXP_SWEEP_LAMBDA_E_LEVELS,
    EXP_SWEEP_LAMBDA_F,
    EXP_SWEEP_XI,
    GAMMA_LEVELS,
    LAMBDA_F_LEVELS,
    PILOT_BASE_SEED,
    XI_LEVELS,
    TrackAPilotInstance,
    build_exp_sweep_18_manifest,
    build_extensive_form_milp,
    build_pilot_48_manifest,
    check_first_stage_residuals,
    compute_manifest_hash,
    format_cell_id,
    format_exp_sweep_cell_id,
    generate_track_a_pilot_instance,
    get_highspy_version,
    solve_fixed_y_completion_lp,
    solve_fixed_ye_recourse_lp,
    verify_exp_sweep_18_pairing,
    verify_pairwise_non_dominance,
)

ALLOWED_CLUSTER_NODES = {"node001", "node002", "node003", "node004", "node005", "node006"}
MAX_WORKERS_PER_NODE = 16
PROVENANCE_REL_PATH = Path("experiments") / ".bmp_code_provenance.json"
PROTECTED_PILOT48_SUMMARY_NAME = "phase1a_tracka_pilot_48_summary.json"


def json_safe_float(val: float) -> Any:
    """Serialize float to RFC-8259 JSON while explicitly preserving +inf/-inf as strings."""
    f = float(val)
    if math.isnan(f):
        raise ValueError("Refusing to serialize NaN in pilot record")
    if math.isinf(f):
        return "+inf" if f > 0 else "-inf"
    return round(f, 8)


def parse_safe_float(val: Any) -> float:
    """Parse float or '+inf'/'-inf' string back into Python float."""
    if val == "+inf":
        return math.inf
    if val == "-inf":
        return -math.inf
    return float(val)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_source_commit(explicit_commit: Optional[str] = None) -> str:
    """Resolve source git commit from explicit flag, env var, synced provenance file, or local git."""
    if explicit_commit and explicit_commit.strip() and explicit_commit.strip() != "auto":
        return explicit_commit.strip()
    env_c = os.environ.get("BMP_SOURCE_COMMIT", "").strip()
    if env_c:
        return env_c
    prov_file = REPO_ROOT / PROVENANCE_REL_PATH
    if prov_file.exists():
        try:
            prov = json.loads(prov_file.read_text(encoding="utf-8"))
            sc = str(prov.get("source_commit", "")).strip()
            if sc:
                return sc
        except Exception:
            pass
    try:
        proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


def build_suite_manifest(suite: str, base_seed: Optional[int] = None) -> List[Dict[str, Any]]:
    """Return canonical manifest for `pilot48` or `exp_sweep_18`."""
    if suite == "pilot48":
        eff_seed = PILOT_BASE_SEED if base_seed is None else int(base_seed)
        return build_pilot_48_manifest(base_seed=eff_seed)
    if suite == "exp_sweep_18":
        eff_seed = EXP_SWEEP_BASE_SEED if base_seed is None else int(base_seed)
        return build_exp_sweep_18_manifest(base_seed=eff_seed)
    raise ValueError(f"Unsupported suite={suite!r}; expected 'pilot48' or 'exp_sweep_18'")


def build_expected_governance(
    suite: str,
    run_id: str,
    manifest_hash: str,
    source_commit: str,
    spec: Dict[str, Any],
    time_limit: float,
    mip_rel_gap: float,
) -> Dict[str, Any]:
    """Construct immutable governance metadata expected on an instance record."""
    gen_file = REPO_ROOT / "src" / "benchmarks" / "track_a_pilot_generator.py"
    run_file = Path(__file__).resolve()
    return {
        "run_id": str(run_id),
        "suite": str(suite),
        "manifest_hash": str(manifest_hash),
        "source_commit": str(source_commit),
        "generator_sha256": _file_sha256(gen_file),
        "runner_sha256": _file_sha256(run_file),
        "spec_params": {
            "instance_index": int(spec["instance_index"]),
            "cell_index": int(spec["cell_index"]),
            "replicate_index": int(spec["replicate_index"]),
            "instance_id": str(spec["instance_id"]),
            "cell_id": str(spec["cell_id"]),
            "gamma": float(spec["gamma"]),
            "lambda_F": float(spec["lambda_F"]),
            "xi": float(spec["xi"]),
            "expansion_cap_ratio": float(spec.get("expansion_cap_ratio", 0.20)),
            "lambda_E": float(spec.get("lambda_E", 1.0)),
            "seed": int(spec["seed"]),
            "n_fac": int(spec["n_fac"]),
            "n_cust": int(spec["n_cust"]),
            "n_scen": int(spec["n_scen"]),
            "n_regions": int(spec["n_regions"]),
            "time_limit": float(time_limit),
            "mip_rel_gap": float(mip_rel_gap),
        },
    }


def verify_record_governance(record: Dict[str, Any], expected: Dict[str, Any], context_label: str) -> None:
    """Strictly verify that a saved compact/raw JSON matches immutable run governance & parameters."""
    gov = record.get("run_governance")
    if not isinstance(gov, dict):
        raise RuntimeError(f"[{context_label}] Missing run_governance block in saved record")
    for key in ("run_id", "suite", "manifest_hash", "source_commit"):
        if gov.get(key) != expected.get(key):
            raise RuntimeError(
                f"[{context_label}] Governance mismatch on {key}: "
                f"saved={gov.get(key)!r} != expected={expected.get(key)!r}"
            )
    saved_params = gov.get("spec_params")
    exp_params = expected["spec_params"]
    if not isinstance(saved_params, dict):
        raise RuntimeError(f"[{context_label}] Missing spec_params in run_governance")
    for k, exp_v in exp_params.items():
        if k not in saved_params:
            raise RuntimeError(f"[{context_label}] Missing spec_params[{k!r}] in saved record")
        sv = saved_params[k]
        if isinstance(exp_v, float):
            if abs(float(sv) - exp_v) > 1e-12:
                raise RuntimeError(
                    f"[{context_label}] Parameter mismatch on {k}: saved={sv} != expected={exp_v}"
                )
        elif sv != exp_v:
            raise RuntimeError(
                f"[{context_label}] Parameter mismatch on {k}: saved={sv!r} != expected={exp_v!r}"
            )


def _hash_first_stage(x_first: np.ndarray, n_fac: int) -> str:
    arr = np.asarray(x_first, dtype=np.float64).ravel().copy()
    arr[:n_fac] = np.round(arr[:n_fac])
    arr[n_fac:] = np.round(arr[n_fac:], decimals=7)
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]


def _parse_root_bound_from_highs_log(log_text: str) -> Optional[float]:
    """Fallback/cross-check parser extracting best node-0 dual bound from HiGHS MIP table."""
    best_root_db: Optional[float] = None
    in_table = False
    for raw_ln in log_text.splitlines():
        ln = raw_ln.strip()
        if ln.startswith("Src") and "BestBound" in ln and "BestSol" in ln:
            in_table = True
            continue
        if not in_table or not ln:
            continue
        parts = ln.split()
        offset = 1 if (len(parts) >= 8 and not parts[0].lstrip("-").isdigit()) else 0
        if len(parts) < offset + 6:
            continue
        try:
            proc_nodes = int(parts[offset])
            bound_val = float(parts[offset + 4])
        except ValueError:
            continue
        if proc_nodes == 0 and math.isfinite(bound_val) and abs(bound_val) < 1e19:
            best_root_db = bound_val if best_root_db is None else max(best_root_db, bound_val)
    return best_root_db


def compute_facility_expansion_metrics(
    y_bin: np.ndarray,
    u_cont: np.ndarray,
    max_expansion: np.ndarray,
) -> Dict[str, Any]:
    """Compute aggregate `R_E` and per-facility expansion ratio `r_i = e_i / e_bar_i` across `{i : y_i = 1}`."""
    n_fac = int(y_bin.size)
    open_mask = np.asarray(y_bin, dtype=np.float64) > 0.5
    open_count = int(np.sum(open_mask))
    open_frac = float(open_count) / float(n_fac)

    u_pos = np.maximum(0.0, np.asarray(u_cont, dtype=np.float64))
    e_bar = np.asarray(max_expansion, dtype=np.float64)
    open_exp_cap = float(np.sum(e_bar[open_mask]))
    r_agg_open = float(np.sum(u_pos[open_mask])) / open_exp_cap if open_exp_cap > 1e-12 else 0.0
    r_agg_total = float(np.sum(u_pos)) / max(float(np.sum(e_bar)), 1e-12)

    if open_count == 0:
        return {
            "open_facility_count": 0,
            "open_facility_fraction": 0.0,
            "R_E": 0.0,
            "expansion_utilization": 0.0,
            "expansion_utilization_total_cap": json_safe_float(r_agg_total),
            "f_low": 0.0,
            "f_int": 0.0,
            "f_high": 0.0,
            "f_zero_1e6": 0.0,
            "f_strict_interior_1e6": 0.0,
            "f_full_1e6": 0.0,
            "r_open_quantiles": {
                "min": 0.0,
                "q10": 0.0,
                "q25": 0.0,
                "median": 0.0,
                "q75": 0.0,
                "q90": 0.0,
                "max": 0.0,
                "mean": 0.0,
            },
            "r_open_values": [],
        }

    # Exact per-opened-facility ratio r_i = e_i / e_bar_i (clipped only at [0, 1] for tiny 1e-10 LP slack)
    r_open_raw = u_pos[open_mask] / np.maximum(e_bar[open_mask], 1e-15)
    r_open = np.clip(r_open_raw, 0.0, 1.0)

    f_low = float(np.mean(r_open <= 0.05))
    f_int = float(np.mean((r_open > 0.05) & (r_open < 0.95)))
    f_high = float(np.mean(r_open >= 0.95))

    f_zero_1e6 = float(np.mean(r_open <= 1e-6))
    f_strict_1e6 = float(np.mean((r_open > 1e-6) & (r_open < 1.0 - 1e-6)))
    f_full_1e6 = float(np.mean(r_open >= 1.0 - 1e-6))

    q_dict = {
        "min": json_safe_float(float(np.min(r_open))),
        "q10": json_safe_float(float(np.quantile(r_open, 0.10))),
        "q25": json_safe_float(float(np.quantile(r_open, 0.25))),
        "median": json_safe_float(float(np.median(r_open))),
        "q75": json_safe_float(float(np.quantile(r_open, 0.75))),
        "q90": json_safe_float(float(np.quantile(r_open, 0.90))),
        "max": json_safe_float(float(np.max(r_open))),
        "mean": json_safe_float(float(np.mean(r_open))),
    }
    return {
        "open_facility_count": open_count,
        "open_facility_fraction": json_safe_float(open_frac),
        "R_E": json_safe_float(r_agg_open),
        "expansion_utilization": json_safe_float(r_agg_open),
        "expansion_utilization_total_cap": json_safe_float(r_agg_total),
        "f_low": json_safe_float(f_low),
        "f_int": json_safe_float(f_int),
        "f_high": json_safe_float(f_high),
        "f_zero_1e6": json_safe_float(f_zero_1e6),
        "f_strict_interior_1e6": json_safe_float(f_strict_1e6),
        "f_full_1e6": json_safe_float(f_full_1e6),
        "r_open_quantiles": q_dict,
        "r_open_values": [round(float(v), 8) for v in r_open.tolist()],
    }


def _first_hit_from_events(events: List[Tuple[float, float]], threshold: float) -> float:
    """Return earliest timestamp `t` in monotone `(t, primal_val)` events where `primal_val <= threshold`."""
    if not math.isfinite(threshold):
        return math.inf
    for t_val, u_val in events:
        if math.isfinite(t_val) and math.isfinite(u_val) and u_val <= threshold + 1e-12:
            return float(t_val)
    return math.inf


def solve_single_pilot_instance(
    spec: Dict[str, Any],
    time_limit: float = 60.0,
    mip_rel_gap: float = 1e-4,
    governance: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run cold full-domain HiGHS + §5.2 LP diagnostics on one 24/48/32 instance."""
    inst: TrackAPilotInstance = generate_track_a_pilot_instance(
        instance_id=spec["instance_id"],
        gamma=float(spec["gamma"]),
        lambda_F=float(spec["lambda_F"]),
        xi=float(spec["xi"]),
        seed=int(spec["seed"]),
        n_fac=int(spec["n_fac"]),
        n_cust=int(spec["n_cust"]),
        n_scen=int(spec["n_scen"]),
        n_regions=int(spec["n_regions"]),
        cell_id=spec["cell_id"],
        expansion_cap_ratio=float(spec.get("expansion_cap_ratio", 0.20)),
        lambda_E=float(spec.get("lambda_E", 1.0)),
    )
    pair_audit = verify_pairwise_non_dominance(inst)

    log_fd, log_path = tempfile.mkstemp(prefix=f"highs_{inst.instance_id}_", suffix=".log")
    os.close(log_fd)

    # Ring buffer of last 32 unique first-stage incumbents (preserving first_seen_wall_sec on repeat hash)
    improving_pool: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
    unique_improving_seen: set[str] = set()
    improving_raw_count = 0
    interrupt_raw_count = 0

    # Un-truncated append-only scalar incumbent improvement log (never overwritten by vector hash collisions!)
    primal_bound_events: List[Tuple[float, float]] = []
    best_primal_so_far = math.inf
    best_dual_so_far = -math.inf

    t_first_incumbent = math.inf
    t_gap_2pct = math.inf
    t_cert_2pct = math.inf
    t_gap_1pct = math.inf
    t_cert_1pct = math.inf
    t_gap_1e_4 = math.inf

    root_dual_bound = math.inf
    saw_branch_node = False

    gap_curve: List[Dict[str, float]] = []
    last_recorded_gap = math.inf

    try:
        t0 = time.perf_counter()
        h, _, dims = build_extensive_form_milp(
            instance=inst,
            time_limit=time_limit,
            mip_rel_gap=mip_rel_gap,
            random_seed=int(inst.seed),
            log_path=log_path,
        )
        if (dims["n_cols"], dims["n_rows"]) != (38448, 2328):
            raise AssertionError(f"Unexpected extensive-form dimensions: {dims}")
        _, threads_val = h.getOptionValue("threads")
        if int(threads_val) != 1:
            raise AssertionError(f"Expected HiGHS threads=1, got {threads_val}")

        cb_imp_type = highspy.cb.HighsCallbackType.kCallbackMipImprovingSolution
        cb_int_type = highspy.cb.HighsCallbackType.kCallbackMipInterrupt

        def _update_trajectory(
            wall_elap: float, primal_b: float, dual_b: float, nodes: int
        ) -> None:
            nonlocal best_primal_so_far, best_dual_so_far
            nonlocal t_first_incumbent, t_gap_2pct, t_cert_2pct, t_gap_1pct, t_cert_1pct, t_gap_1e_4
            nonlocal root_dual_bound, saw_branch_node, last_recorded_gap

            u_ok = math.isfinite(primal_b) and abs(primal_b) < 1e19
            l_ok = math.isfinite(dual_b) and abs(dual_b) < 1e19

            if nodes >= 1:
                saw_branch_node = True

            if not saw_branch_node and nodes == 0 and l_ok and dual_b > 0.0:
                root_dual_bound = (
                    dual_b if not math.isfinite(root_dual_bound) else max(root_dual_bound, dual_b)
                )

            if u_ok:
                if not math.isfinite(t_first_incumbent):
                    t_first_incumbent = wall_elap
                if primal_b < best_primal_so_far - 1e-12:
                    best_primal_so_far = primal_b
                    primal_bound_events.append((wall_elap, primal_b))

            if l_ok and dual_b > best_dual_so_far:
                best_dual_so_far = dual_b

            eff_u = best_primal_so_far
            eff_l = best_dual_so_far
            if math.isfinite(eff_u) and math.isfinite(eff_l) and eff_l > -1e19:
                rel_gap = max(0.0, (eff_u - eff_l) / max(abs(eff_u), 1e-9))
                if rel_gap <= 0.02 and not math.isfinite(t_gap_2pct):
                    t_gap_2pct = wall_elap
                if eff_l > 0.0 and eff_u <= 1.02 * eff_l + 1e-12 and not math.isfinite(t_cert_2pct):
                    t_cert_2pct = wall_elap
                if rel_gap <= 0.01 and not math.isfinite(t_gap_1pct):
                    t_gap_1pct = wall_elap
                if eff_l > 0.0 and eff_u <= 1.01 * eff_l + 1e-12 and not math.isfinite(t_cert_1pct):
                    t_cert_1pct = wall_elap
                if rel_gap <= 1e-4 and not math.isfinite(t_gap_1e_4):
                    t_gap_1e_4 = wall_elap

                should_log_pt = (
                    len(gap_curve) == 0
                    or (last_recorded_gap - rel_gap) >= 0.0025
                    or (rel_gap <= 0.02 < last_recorded_gap)
                    or (rel_gap <= 0.01 < last_recorded_gap)
                    or (rel_gap <= 1e-4 < last_recorded_gap)
                )
                if should_log_pt and len(gap_curve) < 64:
                    gap_curve.append(
                        {
                            "wall_sec": round(wall_elap, 6),
                            "primal_bound": round(eff_u, 6),
                            "dual_bound": round(eff_l, 6),
                            "rel_gap": round(rel_gap, 8),
                            "nodes": int(nodes),
                        }
                    )
                    last_recorded_gap = rel_gap

        def _highs_cb(cb_type: Any, message: str, data_out: Any, data_in: Any, user_data: Any) -> None:
            nonlocal improving_raw_count, interrupt_raw_count
            wall_elap = time.perf_counter() - t0
            primal_b = float(getattr(data_out, "mip_primal_bound", math.inf))
            dual_b = float(getattr(data_out, "mip_dual_bound", -math.inf))
            nodes = int(max(0, getattr(data_out, "mip_node_count", 0)))

            if cb_type == cb_imp_type:
                improving_raw_count += 1
                sol_vec = getattr(data_out, "mip_solution", None)
                if sol_vec is not None and len(sol_vec) >= 2 * inst.n_fac:
                    x_first = np.asarray(sol_vec[: 2 * inst.n_fac], dtype=np.float64).copy()
                    x_first[: inst.n_fac] = np.round(x_first[: inst.n_fac])
                    h_key = _hash_first_stage(x_first, inst.n_fac)
                    unique_improving_seen.add(h_key)
                    if h_key in improving_pool:
                        prev = improving_pool[h_key]
                        first_t = float(prev["first_seen_wall_sec"])
                        best_obj = min(float(prev["objective"]), primal_b)
                        best_x = x_first.tolist() if primal_b <= float(prev["objective"]) else prev["x_first"]
                        improving_pool.move_to_end(h_key)
                        improving_pool[h_key] = {
                            "first_stage_hash": h_key,
                            "objective": best_obj,
                            "first_seen_wall_sec": first_t,
                            "wall_sec": first_t,
                            "latest_wall_sec": wall_elap,
                            "nodes": nodes,
                            "x_first": best_x,
                        }
                    else:
                        improving_pool[h_key] = {
                            "first_stage_hash": h_key,
                            "objective": primal_b,
                            "first_seen_wall_sec": wall_elap,
                            "wall_sec": wall_elap,
                            "latest_wall_sec": wall_elap,
                            "nodes": nodes,
                            "x_first": x_first.tolist(),
                        }
                    while len(improving_pool) > 32:
                        improving_pool.popitem(last=False)
                _update_trajectory(wall_elap, primal_b, dual_b, nodes)
            elif cb_type == cb_int_type:
                interrupt_raw_count += 1
                _update_trajectory(wall_elap, primal_b, dual_b, nodes)

        st_set = h.setCallback(_highs_cb, None)
        st_imp = h.startCallback(cb_imp_type)
        st_int = h.startCallback(cb_int_type)
        callback_registered_ok = bool(
            st_set == highspy.HighsStatus.kOk
            and st_imp == highspy.HighsStatus.kOk
            and st_int == highspy.HighsStatus.kOk
        )

        t_run0 = time.perf_counter()
        run_st = h.run()
        solver_run_wall_sec = time.perf_counter() - t_run0
        solve_wall_sec = time.perf_counter() - t0

        model_status = h.getModelStatus()
        info = h.getInfo()
        sol_out = h.getSolution()

        h.setOptionValue("log_file", "")
        with open(log_path, "r", encoding="utf-8", errors="replace") as lf:
            log_text = lf.read()
    finally:
        if os.path.exists(log_path):
            try:
                os.remove(log_path)
            except OSError:
                pass

    if model_status == highspy.HighsModelStatus.kOptimal:
        status_str = "optimal"
    elif model_status == highspy.HighsModelStatus.kTimeLimit:
        status_str = "time_limit"
    elif model_status == highspy.HighsModelStatus.kInfeasible:
        status_str = "infeasible"
    else:
        status_str = "unknown" if run_st == highspy.HighsStatus.kOk else "solver_error"

    mip_nodes = int(max(0, getattr(info, "mip_node_count", 0)))
    simplex_iters = int(max(0, getattr(info, "simplex_iteration_count", 0)))

    log_root_db = _parse_root_bound_from_highs_log(log_text)
    if log_root_db is not None:
        root_dual_bound = (
            log_root_db if not math.isfinite(root_dual_bound) else max(root_dual_bound, log_root_db)
        )

    has_primal = bool(
        sol_out.value_valid
        and len(sol_out.col_value) >= 2 * inst.n_fac
        and status_str != "infeasible"
    )

    if has_primal:
        full_col = np.asarray(sol_out.col_value, dtype=np.float64)
        primal_x = full_col[: 2 * inst.n_fac].copy()
        primal_val = float(info.objective_function_value)
        dual_bd = float(info.mip_dual_bound)
        calc_gap = (
            max(0.0, (primal_val - dual_bd) / max(abs(primal_val), 1e-9))
            if (math.isfinite(primal_val) and math.isfinite(dual_bd) and abs(dual_bd) < 1e19)
            else math.inf
        )
        raw_gap = float(info.mip_gap)
        mip_gap = raw_gap if (math.isfinite(raw_gap) and raw_gap >= 0.0) else calc_gap

        if not math.isfinite(root_dual_bound) and mip_nodes == 0 and math.isfinite(dual_bd):
            root_dual_bound = dual_bd
        if not math.isfinite(t_first_incumbent) and math.isfinite(primal_val):
            t_first_incumbent = solve_wall_sec
        if math.isfinite(primal_val) and (
            len(primal_bound_events) == 0 or primal_val < best_primal_so_far - 1e-12
        ):
            best_primal_so_far = min(best_primal_so_far, primal_val)
            primal_bound_events.append((solve_wall_sec, primal_val))

        eff_final_gap = min(mip_gap, calc_gap)
        if eff_final_gap <= 0.02 and not math.isfinite(t_gap_2pct):
            t_gap_2pct = solve_wall_sec
        if math.isfinite(dual_bd) and dual_bd > 0.0 and primal_val <= 1.02 * dual_bd + 1e-12 and not math.isfinite(t_cert_2pct):
            t_cert_2pct = solve_wall_sec
        if eff_final_gap <= 0.01 and not math.isfinite(t_gap_1pct):
            t_gap_1pct = solve_wall_sec
        if math.isfinite(dual_bd) and dual_bd > 0.0 and primal_val <= 1.01 * dual_bd + 1e-12 and not math.isfinite(t_cert_1pct):
            t_cert_1pct = solve_wall_sec
        if (eff_final_gap <= 1e-4 or status_str == "optimal") and not math.isfinite(t_gap_1e_4):
            t_gap_1e_4 = solve_wall_sec

        # Post-pass exact discovery milestones against final reference bounds (L_ref, U_ref)
        l_ref = dual_bd if (math.isfinite(dual_bd) and dual_bd > 0.0 and abs(dual_bd) < 1e19) else math.nan
        u_ref = primal_val
        t_k_2pct = _first_hit_from_events(primal_bound_events, 1.02 * l_ref) if math.isfinite(l_ref) else math.inf
        h_2pct_u_ref = _first_hit_from_events(primal_bound_events, 1.02 * u_ref)
        t_k_1pct = _first_hit_from_events(primal_bound_events, 1.01 * l_ref) if math.isfinite(l_ref) else math.inf
        h_1pct_u_ref = _first_hit_from_events(primal_bound_events, 1.01 * u_ref)

        f_res_1, i_res_1 = check_first_stage_residuals(inst, primal_x)
        h_infeas = (
            float(info.max_primal_infeasibility)
            if math.isfinite(float(info.max_primal_infeasibility))
            else math.inf
        )
        h_int = (
            float(info.max_integrality_violation)
            if math.isfinite(float(info.max_integrality_violation))
            else math.inf
        )
        feas_res = max(f_res_1, max(0.0, h_infeas)) if math.isfinite(h_infeas) else math.inf
        int_res = max(i_res_1, max(0.0, h_int)) if math.isfinite(h_int) else math.inf

        x_final_clean = primal_x.copy()
        x_final_clean[: inst.n_fac] = np.round(x_final_clean[: inst.n_fac])
        final_key = _hash_first_stage(x_final_clean, inst.n_fac)
        unique_improving_seen.add(final_key)
        if final_key not in improving_pool:
            improving_pool[final_key] = {
                "first_stage_hash": final_key,
                "objective": primal_val,
                "first_seen_wall_sec": solve_wall_sec,
                "wall_sec": solve_wall_sec,
                "latest_wall_sec": solve_wall_sec,
                "nodes": mip_nodes,
                "x_first": x_final_clean.tolist(),
                "final_incumbent_retained": True,
            }

        y_bin = np.round(primal_x[: inst.n_fac])
        u_cont = np.maximum(0.0, primal_x[inst.n_fac :])
        exp_metrics = compute_facility_expansion_metrics(y_bin, u_cont, inst.max_expansion)

        pair_open_sums = [
            int(y_bin[2 * p] > 0.5) + int(y_bin[2 * p + 1] > 0.5)
            for p in range(inst.n_fac // 2)
        ]
        pairs_open_0 = sum(1 for c in pair_open_sums if c == 0)
        pairs_open_1 = sum(1 for c in pair_open_sums if c == 1)
        pairs_open_2 = sum(1 for c in pair_open_sums if c == 2)

        d_first = 2 * inst.n_fac
        n_scen_block = inst.n_fac * inst.n_cust + inst.n_cust
        exp_unmet = 0.0
        for s in range(inst.n_scen):
            slack_start = d_first + s * n_scen_block + inst.n_fac * inst.n_cust
            v_s = np.maximum(0.0, full_col[slack_start : slack_start + inst.n_cust])
            exp_unmet += float(inst.scenario_probs[s]) * float(np.sum(v_s))
        exp_unmet_frac = exp_unmet / max(inst.expected_total_demand, 1e-12)

        # GPT-6 Pro §5.2 Diagnostic: (i) Fixed-(y*, e*) LP verification vs (ii) Fixed-y* joint LP completion
        ver_lp = solve_fixed_ye_recourse_lp(inst, y_bin, u_cont)
        comp_lp = solve_fixed_y_completion_lp(inst, y_bin)
        if not (ver_lp["status_ok"] and comp_lp["status_ok"]):
            raise RuntimeError(
                f"§5.2 LP diagnostic failed on {inst.instance_id}: ver={ver_lp['status_ok']}, comp={comp_lp['status_ok']}"
            )
        lp_verify_obj = float(ver_lp["objective"])
        lp_comp_obj = float(comp_lp["objective"])
        lp_verify_sec = float(ver_lp["wall_sec"])
        lp_comp_sec = float(comp_lp["wall_sec"])
        lp_comp_solver_sec = float(comp_lp["solver_run_sec"])
        lp_ver_rel_diff = abs(lp_verify_obj - primal_val) / max(abs(primal_val), 1.0)
        lp_comp_rel_diff = abs(lp_comp_obj - primal_val) / max(abs(primal_val), 1.0)
        # Verify objective consistency: fixed-(y*,e*) LP matches MILP incumbent, and LP completion <= verify + tol
        if lp_ver_rel_diff > 1e-4:
            raise AssertionError(
                f"LP verify objective mismatch on {inst.instance_id}: lp={lp_verify_obj} vs milp={primal_val}"
            )
        if lp_comp_obj > lp_verify_obj + 1e-4:
            raise AssertionError(
                f"LP completion worse than fixed-(y*,e*) verify on {inst.instance_id}: "
                f"comp={lp_comp_obj} > ver={lp_verify_obj}"
            )
        e_comp_arr = np.asarray(comp_lp["e_completed"], dtype=np.float64)
        e_linf_diff = float(np.max(np.abs(e_comp_arr - np.minimum(u_cont, inst.max_expansion * y_bin))))
        comp_exp_metrics = compute_facility_expansion_metrics(y_bin, e_comp_arr, inst.max_expansion)
        lp_diag = {
            "lp_verify_sec": json_safe_float(lp_verify_sec),
            "lp_verify_solver_only_sec": json_safe_float(float(ver_lp["solver_run_sec"])),
            "lp_completion_sec": json_safe_float(lp_comp_sec),
            "lp_completion_solver_only_sec": json_safe_float(lp_comp_solver_sec),
            "lp_completion_to_verify_ratio": json_safe_float(lp_comp_sec / max(lp_verify_sec, 1e-9)),
            "lp_verify_objective": json_safe_float(lp_verify_obj),
            "lp_completion_objective": json_safe_float(lp_comp_obj),
            "lp_verify_rel_diff_vs_milp": json_safe_float(lp_ver_rel_diff),
            "lp_completion_rel_diff_vs_milp": json_safe_float(lp_comp_rel_diff),
            "lp_completion_obj_gain_over_verify": json_safe_float(lp_verify_obj - lp_comp_obj),
            "lp_completion_e_linf_diff": json_safe_float(e_linf_diff),
            "lp_completion_f_int": comp_exp_metrics["f_int"],
            "lp_completion_R_E": comp_exp_metrics["R_E"],
        }
    else:
        primal_x = None
        primal_val = math.inf
        dual_bd = math.inf if status_str == "infeasible" else float(getattr(info, "mip_dual_bound", -math.inf))
        mip_gap = math.inf
        t_k_2pct = math.inf
        h_2pct_u_ref = math.inf
        t_k_1pct = math.inf
        h_1pct_u_ref = math.inf
        feas_res = math.inf
        int_res = math.inf
        exp_metrics = {
            "open_facility_count": None,
            "open_facility_fraction": "+inf",
            "R_E": "+inf",
            "expansion_utilization": "+inf",
            "expansion_utilization_total_cap": "+inf",
            "f_low": "+inf",
            "f_int": "+inf",
            "f_high": "+inf",
            "f_zero_1e6": "+inf",
            "f_strict_interior_1e6": "+inf",
            "f_full_1e6": "+inf",
            "r_open_quantiles": {},
            "r_open_values": [],
        }
        pairs_open_0 = 0
        pairs_open_1 = 0
        pairs_open_2 = 0
        exp_unmet = math.inf
        exp_unmet_frac = math.inf
        lp_diag = {
            "lp_verify_sec": "+inf",
            "lp_verify_solver_only_sec": "+inf",
            "lp_completion_sec": "+inf",
            "lp_completion_solver_only_sec": "+inf",
            "lp_completion_to_verify_ratio": "+inf",
            "lp_verify_objective": "+inf",
            "lp_completion_objective": "+inf",
            "lp_verify_rel_diff_vs_milp": "+inf",
            "lp_completion_rel_diff_vs_milp": "+inf",
            "lp_completion_obj_gain_over_verify": "+inf",
            "lp_completion_e_linf_diff": "+inf",
            "lp_completion_f_int": "+inf",
            "lp_completion_R_E": "+inf",
        }

    if math.isfinite(primal_val) and math.isfinite(root_dual_bound) and abs(root_dual_bound) < 1e19:
        root_bound_gap_to_final = max(0.0, (primal_val - root_dual_bound) / max(abs(primal_val), 1e-9))
    else:
        root_bound_gap_to_final = math.inf

    ru_kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    peak_rss_mb = ru_kb / (1024.0 * 1024.0) if sys.platform == "darwin" else ru_kb / 1024.0
    hostname = socket.gethostname().split(".")[0]

    compact: Dict[str, Any] = {
        "instance_index": int(spec["instance_index"]),
        "cell_index": int(spec["cell_index"]),
        "replicate_index": int(spec["replicate_index"]),
        "pair_group_id": spec.get("pair_group_id"),
        "instance_id": inst.instance_id,
        "cell_id": inst.cell_id,
        "node": hostname,
        "gamma": float(inst.gamma_target),
        "gamma_realized": float(inst.gamma_realized),
        "gamma_abs_error": float(abs(inst.gamma_realized - inst.gamma_target)),
        "lambda_F": float(inst.lambda_F),
        "xi": float(inst.xi),
        "expansion_cap_ratio": float(inst.expansion_cap_ratio),
        "lambda_E": float(inst.lambda_E),
        "seed": int(inst.seed),
        "instance_hash": inst.instance_hash,
        "scenario_hash": inst.scenario_hash,
        "status": status_str,
        "solved_within_60s": bool(status_str == "optimal" and parse_safe_float(mip_gap) <= mip_rel_gap + 1e-7),
        "primal_value": json_safe_float(primal_val),
        "dual_bound": json_safe_float(dual_bd),
        "mip_gap": json_safe_float(mip_gap),
        "root_dual_bound": json_safe_float(root_dual_bound),
        "root_bound_gap_to_final_incumbent": json_safe_float(root_bound_gap_to_final),
        "feasibility_residual": json_safe_float(feas_res),
        "integrality_residual": json_safe_float(int_res),
        "solve_wall_sec": json_safe_float(solve_wall_sec),
        "solver_run_wall_sec": json_safe_float(solver_run_wall_sec),
        "T_first_incumbent": json_safe_float(t_first_incumbent),
        "T_K_2pct": json_safe_float(t_k_2pct),
        "H_2pct_U_ref": json_safe_float(h_2pct_u_ref),
        "T_cert_2pct": json_safe_float(t_cert_2pct),
        "T_gap_2pct": json_safe_float(t_gap_2pct),
        "T_K_1pct": json_safe_float(t_k_1pct),
        "H_1pct_U_ref": json_safe_float(h_1pct_u_ref),
        "T_cert_1pct": json_safe_float(t_cert_1pct),
        "T_gap_1pct": json_safe_float(t_gap_1pct),
        "T_gap_1e_4": json_safe_float(t_gap_1e_4),
        "mip_node_count": int(mip_nodes),
        "simplex_iteration_count": int(simplex_iters),
        "peak_rss_mb": json_safe_float(peak_rss_mb),
        "open_facility_count": exp_metrics["open_facility_count"],
        "open_facility_fraction": exp_metrics["open_facility_fraction"],
        "R_E": exp_metrics["R_E"],
        "expansion_utilization": exp_metrics["expansion_utilization"],
        "expansion_utilization_total_cap": exp_metrics["expansion_utilization_total_cap"],
        "f_low": exp_metrics["f_low"],
        "f_int": exp_metrics["f_int"],
        "f_high": exp_metrics["f_high"],
        "f_zero_1e6": exp_metrics["f_zero_1e6"],
        "f_strict_interior_1e6": exp_metrics["f_strict_interior_1e6"],
        "f_full_1e6": exp_metrics["f_full_1e6"],
        "r_open_quantiles": exp_metrics["r_open_quantiles"],
        "pairs_open_0_1_2": [int(pairs_open_0), int(pairs_open_1), int(pairs_open_2)],
        "expected_unmet_demand": json_safe_float(exp_unmet),
        "expected_unmet_fraction": json_safe_float(exp_unmet_frac),
        **lp_diag,
        "callback_registered_ok": bool(callback_registered_ok),
        "improving_incumbent_pool_size": int(len(improving_pool)),
        "improving_unique_total_count": int(len(unique_improving_seen)),
        "improving_callback_raw_count": int(improving_raw_count),
        "primal_improvement_event_count": int(len(primal_bound_events)),
        "interrupt_callback_count": int(interrupt_raw_count),
        "pairwise_non_dominance_ok": bool(
            pair_audit["non_duplicate_ok"] and pair_audit["non_dominated_ok"]
        ),
        "threads": 1,
        "time_limit": float(time_limit),
        "mip_rel_gap_target": float(mip_rel_gap),
    }
    if governance is not None:
        compact["run_governance"] = governance

    raw_artifact: Dict[str, Any] = {
        **compact,
        "r_open_values": exp_metrics["r_open_values"],
        "primal_bound_events": [
            {"wall_sec": json_safe_float(t_ev), "primal_bound": json_safe_float(u_ev)}
            for t_ev, u_ev in primal_bound_events
        ],
        "gap_time_curve": gap_curve,
        "improving_incumbent_pool": [
            {
                "first_stage_hash": item["first_stage_hash"],
                "objective": json_safe_float(item["objective"]),
                "first_seen_wall_sec": json_safe_float(item["first_seen_wall_sec"]),
                "wall_sec": json_safe_float(item["wall_sec"]),
                "latest_wall_sec": json_safe_float(item["latest_wall_sec"]),
                "nodes": int(item["nodes"]),
                "x_first": [round(float(v), 8) for v in item["x_first"]],
            }
            for item in improving_pool.values()
        ],
        "final_primal_first_stage": (
            [round(float(v), 8) for v in primal_x.tolist()] if primal_x is not None else None
        ),
    }
    return compact, raw_artifact


def cmd_single(args: argparse.Namespace) -> int:
    manifest = build_suite_manifest(suite=args.suite, base_seed=args.base_seed)
    manifest_hash = compute_manifest_hash(manifest)
    source_commit = resolve_source_commit(args.source_commit)

    idx = int(args.instance_index)
    if idx < 0 or idx >= len(manifest):
        raise ValueError(f"instance_index={idx} out of [0, {len(manifest)})")
    spec = manifest[idx]
    governance = build_expected_governance(
        suite=args.suite,
        run_id=args.run_id,
        manifest_hash=manifest_hash,
        source_commit=source_commit,
        spec=spec,
        time_limit=float(args.time_limit),
        mip_rel_gap=float(args.mip_rel_gap),
    )

    compact_out = Path(args.compact_out)
    raw_out = Path(args.raw_out)
    compact_out.parent.mkdir(parents=True, exist_ok=True)
    raw_out.parent.mkdir(parents=True, exist_ok=True)

    compact, raw_artifact = solve_single_pilot_instance(
        spec=spec,
        time_limit=float(args.time_limit),
        mip_rel_gap=float(args.mip_rel_gap),
        governance=governance,
    )

    tmp_raw = raw_out.with_suffix(".json.tmp")
    tmp_raw.write_text(json.dumps(raw_artifact, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp_raw.replace(raw_out)

    tmp_comp = compact_out.with_suffix(".json.tmp")
    tmp_comp.write_text(json.dumps(compact, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp_comp.replace(compact_out)

    print(
        json.dumps(
            {
                "run_id": args.run_id,
                "suite": args.suite,
                "instance_index": idx,
                "instance_id": compact["instance_id"],
                "node": compact["node"],
                "status": compact["status"],
                "solve_wall_sec": compact["solve_wall_sec"],
                "T_K_2pct": compact["T_K_2pct"],
                "T_cert_2pct": compact["T_cert_2pct"],
                "T_gap_2pct": compact["T_gap_2pct"],
                "f_int": compact["f_int"],
                "lp_verify_sec": compact["lp_verify_sec"],
                "lp_completion_sec": compact["lp_completion_sec"],
                "nodes": compact["mip_node_count"],
                "peak_rss_mb": compact["peak_rss_mb"],
            }
        ),
        flush=True,
    )
    return 0


def cmd_shard(args: argparse.Namespace) -> int:
    node = socket.gethostname().split(".")[0]
    if not args.allow_non_cluster_smoke and node not in ALLOWED_CLUSTER_NODES:
        raise RuntimeError(
            f"Track A cluster shards MUST run on node001-node006, got {node}"
        )

    manifest = build_suite_manifest(suite=args.suite, base_seed=args.base_seed)
    manifest_hash = compute_manifest_hash(manifest)
    source_commit = resolve_source_commit(args.source_commit)

    start = int(args.start)
    end = int(args.end)
    if not (0 <= start < end <= len(manifest)):
        raise ValueError(f"Invalid shard range [{start}, {end}) for {len(manifest)} items")

    eff_workers = max(1, min(int(args.workers), MAX_WORKERS_PER_NODE, end - start))
    work_dir = Path(args.work_dir).resolve()
    compact_dir = work_dir / "compact_instances"
    raw_dir = work_dir / "raw_instances"
    shards_dir = work_dir / "shards"
    logs_dir = work_dir / "instance_logs"
    for d in (compact_dir, raw_dir, shards_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    t_shard0 = time.monotonic()
    completed_indices: List[int] = []
    skipped_existing: List[int] = []
    failures: List[Dict[str, Any]] = []
    total_shard_items = end - start

    pending: List[int] = []
    for idx in range(start, end):
        comp_file = compact_dir / f"inst_{idx:02d}.json"
        raw_file = raw_dir / f"inst_{idx:02d}.json"
        if comp_file.exists() or raw_file.exists():
            if not (comp_file.exists() and raw_file.exists()):
                raise RuntimeError(
                    f"Partial existing instance state at inst_{idx:02d} in {work_dir}; refusing unsafe skip"
                )
            exp_gov = build_expected_governance(
                suite=args.suite,
                run_id=args.run_id,
                manifest_hash=manifest_hash,
                source_commit=source_commit,
                spec=manifest[idx],
                time_limit=float(args.time_limit),
                mip_rel_gap=float(args.mip_rel_gap),
            )
            comp_rec = json.loads(comp_file.read_text(encoding="utf-8"))
            raw_rec = json.loads(raw_file.read_text(encoding="utf-8"))
            verify_record_governance(comp_rec, exp_gov, f"resume-check compact inst_{idx:02d}")
            verify_record_governance(raw_rec, exp_gov, f"resume-check raw inst_{idx:02d}")
            skipped_existing.append(idx)
            completed_indices.append(idx)
        else:
            pending.append(idx)

    print(
        "SCHEDULEURM_PROGRESS "
        + json.dumps(
            {
                "current": len(completed_indices),
                "total": total_shard_items,
                "unit": "instance",
                "elapsed_seconds": round(time.monotonic() - t_shard0, 3),
            }
        ),
        flush=True,
    )

    child_env = os.environ.copy()
    child_env["OMP_NUM_THREADS"] = "1"
    child_env["MKL_NUM_THREADS"] = "1"
    child_env["OPENBLAS_NUM_THREADS"] = "1"
    child_env["PYTHONPATH"] = str(REPO_ROOT)
    child_env["BMP_SOURCE_COMMIT"] = source_commit

    def _run_one(idx: int) -> Tuple[int, int, str]:
        comp_file = compact_dir / f"inst_{idx:02d}.json"
        raw_file = raw_dir / f"inst_{idx:02d}.json"
        log_file = logs_dir / f"inst_{idx:02d}.log"
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "single",
            "--suite",
            str(args.suite),
            "--run-id",
            str(args.run_id),
            "--source-commit",
            str(source_commit),
            "--instance-index",
            str(idx),
            "--compact-out",
            str(comp_file),
            "--raw-out",
            str(raw_file),
            "--time-limit",
            str(args.time_limit),
            "--mip-rel-gap",
            str(args.mip_rel_gap),
        ]
        if args.base_seed is not None:
            cmd.extend(["--base-seed", str(args.base_seed)])
        proc = subprocess.run(cmd, env=child_env, text=True, capture_output=True)
        log_file.write_text(
            f"CMD: {' '.join(cmd)}\nRC: {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}\n",
            encoding="utf-8",
        )
        return idx, proc.returncode, (proc.stderr or proc.stdout)[-500:]

    if pending:
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            futs = {pool.submit(_run_one, idx): idx for idx in pending}
            for fut in as_completed(futs):
                idx, rc, tail = fut.result()
                if rc == 0 and (compact_dir / f"inst_{idx:02d}.json").exists():
                    completed_indices.append(idx)
                    print(
                        f"[shard {start}:{end} on {node} | {args.run_id}] completed inst_{idx:02d}",
                        flush=True,
                    )
                    print(
                        "SCHEDULEURM_PROGRESS "
                        + json.dumps(
                            {
                                "current": len(completed_indices),
                                "total": total_shard_items,
                                "unit": "instance",
                                "elapsed_seconds": round(time.monotonic() - t_shard0, 3),
                            }
                        ),
                        flush=True,
                    )
                else:
                    failures.append({"instance_index": idx, "returncode": rc, "tail": tail})
                    print(
                        f"[shard {start}:{end} on {node} | {args.run_id}] FAILED inst_{idx:02d} rc={rc}: {tail}",
                        file=sys.stderr,
                        flush=True,
                    )

    shard_rec = {
        "status": "complete" if not failures else "failed",
        "run_id": args.run_id,
        "suite": args.suite,
        "manifest_hash": manifest_hash,
        "source_commit": source_commit,
        "node": node,
        "start": start,
        "end": end,
        "requested_workers": int(args.workers),
        "effective_workers": eff_workers,
        "completed_indices": sorted(completed_indices),
        "skipped_existing_indices": sorted(skipped_existing),
        "failures": failures,
        "shard_wall_sec": json_safe_float(time.monotonic() - t_shard0),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    shard_out = shards_dir / f"shard_{start:02d}_{end:02d}.json"
    shard_out.write_text(json.dumps(shard_rec, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(shard_rec), flush=True)
    return 0 if not failures else 1


def _quantiles_with_inf(values: List[float], cap_for_unreached: Optional[float] = None) -> Dict[str, Any]:
    """Compute exact min/q25/median/q75/IQR/max/mean preserving +inf order statistics."""
    arr = sorted(float(v) for v in values)
    n = len(arr)
    if n == 0:
        return {}

    def _ord_stat(p: float) -> float:
        pos = p * (n - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if math.isinf(arr[lo]) or math.isinf(arr[hi]):
            return math.inf
        w = pos - lo
        return arr[lo] * (1.0 - w) + arr[hi] * w

    q25 = _ord_stat(0.25)
    med = _ord_stat(0.50)
    q75 = _ord_stat(0.75)
    iqr = (q75 - q25) if (math.isfinite(q25) and math.isfinite(q75)) else math.inf
    finite_vals = [v for v in arr if math.isfinite(v)]
    out: Dict[str, Any] = {
        "min": json_safe_float(arr[0]),
        "q25": json_safe_float(q25),
        "median": json_safe_float(med),
        "q75": json_safe_float(q75),
        "iqr": json_safe_float(iqr),
        "max": json_safe_float(arr[-1]),
        "finite_count": len(finite_vals),
        "total_count": n,
        "mean_finite": json_safe_float(float(np.mean(finite_vals))) if finite_vals else "+inf",
    }
    if cap_for_unreached is not None:
        capped = [min(v, cap_for_unreached) if math.isfinite(v) else cap_for_unreached for v in arr]
        out["capped_mean_60s"] = json_safe_float(float(np.mean(capped)))
    return out


def _summarize_cell_records(cid: str, c_recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute complete Round-2 §3.2–3.5 & §5.2 cell statistics over a cell's replicate records."""
    r0 = c_recs[0]
    wall_vals = [parse_safe_float(r["solve_wall_sec"]) for r in c_recs]
    t_first_vals = [parse_safe_float(r["T_first_incumbent"]) for r in c_recs]
    t_k_2_vals = [parse_safe_float(r["T_K_2pct"]) for r in c_recs]
    h_2_u_vals = [parse_safe_float(r["H_2pct_U_ref"]) for r in c_recs]
    t_cert_2_vals = [parse_safe_float(r["T_cert_2pct"]) for r in c_recs]
    t_gap_2_vals = [parse_safe_float(r["T_gap_2pct"]) for r in c_recs]
    t_k_1_vals = [parse_safe_float(r["T_K_1pct"]) for r in c_recs]
    h_1_u_vals = [parse_safe_float(r["H_1pct_U_ref"]) for r in c_recs]
    t_cert_1_vals = [parse_safe_float(r["T_cert_1pct"]) for r in c_recs]
    t_gap_1_vals = [parse_safe_float(r["T_gap_1pct"]) for r in c_recs]
    t_1e4_vals = [parse_safe_float(r["T_gap_1e_4"]) for r in c_recs]

    node_vals = [float(r["mip_node_count"]) for r in c_recs]
    iter_vals = [float(r["simplex_iteration_count"]) for r in c_recs]
    rgap_vals = [parse_safe_float(r["root_bound_gap_to_final_incumbent"]) for r in c_recs]
    fgap_vals = [parse_safe_float(r["mip_gap"]) for r in c_recs]
    rss_vals = [parse_safe_float(r["peak_rss_mb"]) for r in c_recs]

    open_vals = [parse_safe_float(r["open_facility_fraction"]) for r in c_recs]
    re_vals = [parse_safe_float(r["R_E"]) for r in c_recs]
    flow_vals = [parse_safe_float(r["f_low"]) for r in c_recs]
    fint_vals = [parse_safe_float(r["f_int"]) for r in c_recs]
    fhigh_vals = [parse_safe_float(r["f_high"]) for r in c_recs]
    fzero_vals = [parse_safe_float(r["f_zero_1e6"]) for r in c_recs]
    fstrict_vals = [parse_safe_float(r["f_strict_interior_1e6"]) for r in c_recs]
    ffull_vals = [parse_safe_float(r["f_full_1e6"]) for r in c_recs]
    unmet_vals = [parse_safe_float(r["expected_unmet_fraction"]) for r in c_recs]
    pool_vals = [float(r["improving_incumbent_pool_size"]) for r in c_recs]

    lp_ver_vals = [parse_safe_float(r["lp_verify_sec"]) for r in c_recs]
    lp_comp_vals = [parse_safe_float(r["lp_completion_sec"]) for r in c_recs]
    lp_comp_sol_vals = [parse_safe_float(r["lp_completion_solver_only_sec"]) for r in c_recs]
    lp_ratio_vals = [parse_safe_float(r["lp_completion_to_verify_ratio"]) for r in c_recs]
    lp_fint_vals = [parse_safe_float(r["lp_completion_f_int"]) for r in c_recs]

    solved_60s = sum(1 for r in c_recs if bool(r["solved_within_60s"]))
    f_int_ge_0p20_count = sum(1 for v in fint_vals if math.isfinite(v) and v >= 0.20)
    f_int_gt_0_count = sum(1 for v in fint_vals if math.isfinite(v) and v > 0.0)

    med_wall = parse_safe_float(_quantiles_with_inf(wall_vals)["median"])
    med_open = parse_safe_float(_quantiles_with_inf(open_vals)["median"])
    med_tk2 = parse_safe_float(_quantiles_with_inf(t_k_2_vals)["median"])

    # GPT-6 Pro Round-2 §3.5 ordered evaluation criteria
    sec3_5 = {
        "c1_controllable_cost_median_5_30s_and_ge5_closed": bool(
            5.0 <= med_wall <= 30.0 and solved_60s >= 5
        ),
        "c2_open_fraction_median_in_0p60_to_0p85": bool(
            math.isfinite(med_open) and 0.60 <= med_open <= 0.85
        ),
        "c3_continuous_interior_ge4of6_f_int_ge_0p20": bool(f_int_ge_0p20_count >= 4),
        "f_int_ge_0p20_count": int(f_int_ge_0p20_count),
        "f_int_positive_count": int(f_int_gt_0_count),
        "c5_discovery_window_median_T_K_2pct_ge_3s": bool(
            math.isfinite(med_tk2) and med_tk2 >= 3.0
        ),
    }

    return {
        "cell_id": cid,
        "gamma": float(r0["gamma"]),
        "lambda_F": float(r0["lambda_F"]),
        "xi": float(r0["xi"]),
        "expansion_cap_ratio": float(r0.get("expansion_cap_ratio", 0.20)),
        "lambda_E": float(r0.get("lambda_E", 1.0)),
        "n_instances": len(c_recs),
        "solved_within_60s_count": int(solved_60s),
        "callback_registered_ok_count": sum(1 for r in c_recs if bool(r["callback_registered_ok"])),
        "max_gamma_abs_error": json_safe_float(max(float(r["gamma_abs_error"]) for r in c_recs)),
        "all_pairwise_non_dominated": all(bool(r["pairwise_non_dominance_ok"]) for r in c_recs),
        "solve_wall_sec": _quantiles_with_inf(wall_vals, cap_for_unreached=60.0),
        "T_first_incumbent": _quantiles_with_inf(t_first_vals, cap_for_unreached=60.0),
        "T_K_2pct": _quantiles_with_inf(t_k_2_vals, cap_for_unreached=60.0),
        "H_2pct_U_ref": _quantiles_with_inf(h_2_u_vals, cap_for_unreached=60.0),
        "T_cert_2pct": _quantiles_with_inf(t_cert_2_vals, cap_for_unreached=60.0),
        "T_gap_2pct": _quantiles_with_inf(t_gap_2_vals, cap_for_unreached=60.0),
        "T_K_1pct": _quantiles_with_inf(t_k_1_vals, cap_for_unreached=60.0),
        "H_1pct_U_ref": _quantiles_with_inf(h_1_u_vals, cap_for_unreached=60.0),
        "T_cert_1pct": _quantiles_with_inf(t_cert_1_vals, cap_for_unreached=60.0),
        "T_gap_1pct": _quantiles_with_inf(t_gap_1_vals, cap_for_unreached=60.0),
        "T_gap_1e_4": _quantiles_with_inf(t_1e4_vals, cap_for_unreached=60.0),
        "mip_node_count": _quantiles_with_inf(node_vals),
        "simplex_iteration_count": _quantiles_with_inf(iter_vals),
        "root_bound_gap_to_final_incumbent": _quantiles_with_inf(rgap_vals),
        "final_mip_gap": _quantiles_with_inf(fgap_vals),
        "peak_rss_mb": _quantiles_with_inf(rss_vals),
        "open_facility_fraction": _quantiles_with_inf(open_vals),
        "R_E": _quantiles_with_inf(re_vals),
        "f_low": _quantiles_with_inf(flow_vals),
        "f_int": _quantiles_with_inf(fint_vals),
        "f_high": _quantiles_with_inf(fhigh_vals),
        "f_zero_1e6": _quantiles_with_inf(fzero_vals),
        "f_strict_interior_1e6": _quantiles_with_inf(fstrict_vals),
        "f_full_1e6": _quantiles_with_inf(ffull_vals),
        "expected_unmet_fraction": _quantiles_with_inf(unmet_vals),
        "improving_incumbent_pool_size": _quantiles_with_inf(pool_vals),
        "lp_verify_sec": _quantiles_with_inf(lp_ver_vals),
        "lp_completion_sec": _quantiles_with_inf(lp_comp_vals),
        "lp_completion_solver_only_sec": _quantiles_with_inf(lp_comp_sol_vals),
        "lp_completion_to_verify_ratio": _quantiles_with_inf(lp_ratio_vals),
        "lp_completion_f_int": _quantiles_with_inf(lp_fint_vals),
        "gpt6pro_sec3_5_evaluation": sec3_5,
    }


def cmd_aggregate(args: argparse.Namespace) -> int:
    out_path = Path(args.summary_out).resolve()
    if out_path.name == PROTECTED_PILOT48_SUMMARY_NAME:
        raise RuntimeError(
            f"Refusing to overwrite protected frozen artifact {PROTECTED_PILOT48_SUMMARY_NAME}!"
        )

    work_dir = Path(args.work_dir).resolve()
    compact_dir = work_dir / "compact_instances"
    shards_dir = work_dir / "shards"
    manifest = build_suite_manifest(suite=args.suite, base_seed=args.base_seed)
    manifest_hash = compute_manifest_hash(manifest)
    source_commit = resolve_source_commit(args.source_commit)

    records: List[Dict[str, Any]] = []
    missing: List[int] = []
    for spec in manifest:
        idx = int(spec["instance_index"])
        p = compact_dir / f"inst_{idx:02d}.json"
        if not p.exists():
            missing.append(idx)
            continue
        rec = json.loads(p.read_text(encoding="utf-8"))
        exp_gov = build_expected_governance(
            suite=args.suite,
            run_id=args.run_id,
            manifest_hash=manifest_hash,
            source_commit=source_commit,
            spec=spec,
            time_limit=float(args.time_limit),
            mip_rel_gap=float(args.mip_rel_gap),
        )
        verify_record_governance(rec, exp_gov, f"aggregate inst_{idx:02d}")
        records.append(rec)

    if missing:
        raise RuntimeError(f"Cannot aggregate incomplete run {args.run_id}: missing {len(missing)} instances: {missing}")

    shard_records = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(shards_dir.glob("shard_*.json"))
    ]

    ordered_cell_ids: List[str] = []
    for spec in manifest:
        if spec["cell_id"] not in ordered_cell_ids:
            ordered_cell_ids.append(spec["cell_id"])

    cell_summaries: List[Dict[str, Any]] = []
    for cid in ordered_cell_ids:
        c_recs = [r for r in records if r["cell_id"] == cid]
        cell_summaries.append(_summarize_cell_records(cid, c_recs))

    pairing_verification: Optional[Dict[str, Any]] = None
    paired_seed_trajectories: Optional[List[Dict[str, Any]]] = None
    if args.suite == "exp_sweep_18":
        pairing_verification = verify_exp_sweep_18_pairing(manifest)
        paired_seed_trajectories = []
        for rep in range(6):
            rep_recs = sorted(
                [r for r in records if int(r["replicate_index"]) == rep],
                key=lambda x: float(x["lambda_E"]),
            )
            scen_hashes = {r["scenario_hash"] for r in rep_recs}
            inst_hashes = {r["instance_hash"] for r in rep_recs}
            if len(scen_hashes) != 1 or len(inst_hashes) != 3:
                raise AssertionError(
                    f"Saved record hash pairing violated on rep={rep}: scen={scen_hashes}, inst={inst_hashes}"
                )
            paired_seed_trajectories.append(
                {
                    "replicate_index": rep,
                    "seed": int(rep_recs[0]["seed"]),
                    "scenario_hash": rep_recs[0]["scenario_hash"],
                    "by_lambda_E": [
                        {
                            "lambda_E": float(r["lambda_E"]),
                            "instance_id": r["instance_id"],
                            "instance_hash": r["instance_hash"],
                            "status": r["status"],
                            "solve_wall_sec": r["solve_wall_sec"],
                            "T_K_2pct": r["T_K_2pct"],
                            "H_2pct_U_ref": r["H_2pct_U_ref"],
                            "T_cert_2pct": r["T_cert_2pct"],
                            "T_gap_2pct": r["T_gap_2pct"],
                            "open_facility_fraction": r["open_facility_fraction"],
                            "R_E": r["R_E"],
                            "f_low": r["f_low"],
                            "f_int": r["f_int"],
                            "f_high": r["f_high"],
                            "f_zero_1e6": r["f_zero_1e6"],
                            "f_strict_interior_1e6": r["f_strict_interior_1e6"],
                            "f_full_1e6": r["f_full_1e6"],
                            "lp_verify_sec": r["lp_verify_sec"],
                            "lp_completion_sec": r["lp_completion_sec"],
                        }
                        for r in rep_recs
                    ],
                }
            )

    all_rss = [parse_safe_float(r["peak_rss_mb"]) for r in records]
    all_wall = [parse_safe_float(r["solve_wall_sec"]) for r in records]
    all_lp_ver = [parse_safe_float(r["lp_verify_sec"]) for r in records]
    all_lp_comp = [parse_safe_float(r["lp_completion_sec"]) for r in records]
    nodes_used = sorted({str(r["node"]) for r in records})

    summary_doc: Dict[str, Any] = {
        "schema_version": f"bmp_phase1a_{args.suite}_v2.0",
        "run_id": args.run_id,
        "suite": args.suite,
        "manifest_hash": manifest_hash,
        "source_commit": source_commit,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "specification_ref": "GPT-6 Pro Round-2 Review 2026-11-29 §3.2-3.5 & §5.2",
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "highspy": get_highspy_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "threads": {
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
                "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
                "highs_threads": 1,
                "vram_mb": 0,
            },
            "cluster_nodes_executed": nodes_used,
            "remote_work_dir": str(work_dir),
        },
        "problem_dimensions": {
            "n_fac": 24,
            "n_cust": 48,
            "n_scen": 32,
            "n_regions": 6,
            "first_stage_binary_vars": 24,
            "first_stage_continuous_vars": 24,
            "extensive_form_cols": 38448,
            "extensive_form_rows": 2328,
            "lp_completion_cols": 38424,
            "lp_completion_rows": 2304,
            "time_limit_sec": float(args.time_limit),
            "mip_rel_gap_target": float(args.mip_rel_gap),
        },
        "global_totals": {
            "total_instances": len(records),
            "completed_instances": len(records),
            "all_outcomes_preserved": True,
            "solved_within_60s_total": sum(1 for r in records if bool(r["solved_within_60s"])),
            "callback_registered_ok_total": sum(
                1 for r in records if bool(r["callback_registered_ok"])
            ),
            "all_gamma_error_lt_1e_9": all(float(r["gamma_abs_error"]) < 1e-9 for r in records),
            "all_pairwise_non_dominated": all(
                bool(r["pairwise_non_dominance_ok"]) for r in records
            ),
            "total_solver_core_sec": json_safe_float(float(np.sum(all_wall))),
            "total_solver_core_hours": json_safe_float(float(np.sum(all_wall)) / 3600.0),
            "peak_rss_mb_across_run": _quantiles_with_inf(all_rss),
            "lp_verify_sec_across_run": _quantiles_with_inf(all_lp_ver),
            "lp_completion_sec_across_run": _quantiles_with_inf(all_lp_comp),
        },
        "pairing_verification": pairing_verification,
        "cells": cell_summaries,
        "paired_seed_trajectories": paired_seed_trajectories,
        "shards": shard_records,
        "instances_compact": records,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "aggregated",
                "run_id": args.run_id,
                "suite": args.suite,
                "manifest_hash": manifest_hash,
                "source_commit": source_commit,
                "summary_out": str(out_path),
                "bytes": out_path.stat().st_size,
                "instances": len(records),
                "nodes_used": nodes_used,
            }
        ),
        flush=True,
    )
    return 0


def _reconstruct_single_pilot48_raw(raw: Dict[str, Any], inst: TrackAPilotInstance) -> Dict[str, Any]:
    """Zero-resolve reconstruction of exact discovery & per-facility metrics from a saved Pilot-48 raw JSON."""
    if raw["instance_hash"] != inst.instance_hash or raw["scenario_hash"] != inst.scenario_hash:
        raise AssertionError(
            f"Hash mismatch on {inst.instance_id}: raw=({raw['instance_hash']}, {raw['scenario_hash']}) "
            f"!= gen=({inst.instance_hash}, {inst.scenario_hash})"
        )

    u_ref = parse_safe_float(raw["primal_value"])
    l_ref = parse_safe_float(raw["dual_bound"])
    solve_wall = parse_safe_float(raw["solve_wall_sec"])
    raw_t_gap_2 = parse_safe_float(raw["T_2pct"])
    raw_t_gap_1 = parse_safe_float(raw["T_1pct"])

    pool_items = raw.get("improving_incumbent_pool", [])
    gap_curve = raw.get("gap_time_curve", [])

    # Collect all recorded timestamped observations (t, u_obs, l_obs)
    obs: List[Tuple[float, float, float]] = []
    for item in pool_items:
        t_i = parse_safe_float(item["wall_sec"])
        u_i = parse_safe_float(item["objective"])
        obs.append((t_i, u_i, -math.inf))

    for pt in gap_curve:
        t_g = float(pt["wall_sec"])
        # Restore full 8-decimal timestamp when gap_time_curve point corresponds to exact T_2pct/T_1pct
        if math.isfinite(raw_t_gap_2) and abs(t_g - raw_t_gap_2) <= 2e-6:
            t_g = raw_t_gap_2
        elif math.isfinite(raw_t_gap_1) and abs(t_g - raw_t_gap_1) <= 2e-6:
            t_g = raw_t_gap_1
        for item in pool_items:
            t_p = parse_safe_float(item["wall_sec"])
            if abs(t_g - t_p) <= 2e-6:
                t_g = t_p
                break
        obs.append((t_g, float(pt["primal_bound"]), float(pt["dual_bound"])))

    if math.isfinite(solve_wall):
        obs.append((solve_wall, u_ref, l_ref))

    obs.sort(key=lambda x: x[0])

    # Build monotone envelopes (U_t non-increasing, L_t non-decreasing) across all recorded events
    envelopes: List[Tuple[float, float, float]] = []
    cur_u = math.inf
    cur_l = -math.inf
    for idx_o, (t_o, u_o, l_o) in enumerate(obs):
        if math.isfinite(u_o):
            cur_u = min(cur_u, u_o)
        if math.isfinite(l_o):
            cur_l = max(cur_l, l_o)
        # Merge simultaneous timestamps (within 1e-9s) so simultaneous (U_t, L_t) updates pair cleanly
        if envelopes and abs(envelopes[-1][0] - t_o) <= 1e-9:
            envelopes[-1] = (envelopes[-1][0], cur_u, cur_l)
        else:
            envelopes.append((t_o, cur_u, cur_l))

    primal_events = [(t_e, u_e) for (t_e, u_e, _) in envelopes if math.isfinite(u_e)]
    t_k_2pct = _first_hit_from_events(primal_events, 1.02 * l_ref)
    h_2pct_u_ref = _first_hit_from_events(primal_events, 1.02 * u_ref)
    t_k_1pct = _first_hit_from_events(primal_events, 1.01 * l_ref)
    h_1pct_u_ref = _first_hit_from_events(primal_events, 1.01 * u_ref)

    t_cert_2pct = math.inf
    t_cert_1pct = math.inf
    for t_e, u_e, l_e in envelopes:
        if math.isfinite(u_e) and math.isfinite(l_e) and l_e > 0.0:
            if u_e <= 1.02 * l_e + 1e-9 and not math.isfinite(t_cert_2pct):
                t_cert_2pct = max(t_e, raw_t_gap_2) if math.isfinite(raw_t_gap_2) else t_e
            if u_e <= 1.01 * l_e + 1e-9 and not math.isfinite(t_cert_1pct):
                t_cert_1pct = max(t_e, raw_t_gap_1) if math.isfinite(raw_t_gap_1) else t_e

    # Verify mathematical ordering: H((1+r)U_ref) <= T_K_r <= T_cert_r and T_gap_r <= T_cert_r
    if h_2pct_u_ref > t_k_2pct + 1e-7:
        raise AssertionError(f"Ordering H_2pct_U_ref <= T_K_2pct violated on {inst.instance_id}")
    if t_k_2pct > t_cert_2pct + 1e-5:
        raise AssertionError(f"Ordering T_K_2pct <= T_cert_2pct violated on {inst.instance_id}")
    if raw_t_gap_2 > t_cert_2pct + 1e-5:
        raise AssertionError(f"Ordering T_gap_2pct <= T_cert_2pct violated on {inst.instance_id}")

    x_final = np.asarray(raw["final_primal_first_stage"], dtype=np.float64)
    y_bin = np.round(x_final[: inst.n_fac])
    u_cont = np.maximum(0.0, x_final[inst.n_fac :])
    exp_metrics = compute_facility_expansion_metrics(y_bin, u_cont, inst.max_expansion)

    imp_raw_cnt = int(raw["improving_callback_raw_count"])
    imp_uniq_cnt = int(raw["improving_unique_total_count"])
    pool_sz = int(raw["improving_incumbent_pool_size"])

    return {
        "instance_index": int(raw["instance_index"]),
        "cell_index": int(raw["cell_index"]),
        "replicate_index": int(raw["replicate_index"]),
        "instance_id": raw["instance_id"],
        "cell_id": raw["cell_id"],
        "seed": int(raw["seed"]),
        "instance_hash": raw["instance_hash"],
        "scenario_hash": raw["scenario_hash"],
        "status": raw["status"],
        "solve_wall_sec": raw["solve_wall_sec"],
        "primal_value": raw["primal_value"],
        "dual_bound": raw["dual_bound"],
        "mip_gap": raw["mip_gap"],
        "mip_node_count": int(raw["mip_node_count"]),
        "root_dual_bound": raw["root_dual_bound"],
        "root_bound_gap_to_final_incumbent": raw["root_gap"],
        "T_first_incumbent": raw["T_first_incumbent"],
        "H_2pct_U_ref": json_safe_float(h_2pct_u_ref),
        "T_K_2pct": json_safe_float(t_k_2pct),
        "T_cert_2pct": json_safe_float(t_cert_2pct),
        "T_gap_2pct": json_safe_float(raw_t_gap_2),
        "H_1pct_U_ref": json_safe_float(h_1pct_u_ref),
        "T_K_1pct": json_safe_float(t_k_1pct),
        "T_cert_1pct": json_safe_float(t_cert_1pct),
        "T_gap_1pct": json_safe_float(raw_t_gap_1),
        "T_gap_1e_4": raw["T_gap_1e_4"],
        "open_facility_count": exp_metrics["open_facility_count"],
        "open_facility_fraction": exp_metrics["open_facility_fraction"],
        "R_E": exp_metrics["R_E"],
        "f_low": exp_metrics["f_low"],
        "f_int": exp_metrics["f_int"],
        "f_high": exp_metrics["f_high"],
        "f_zero_1e6": exp_metrics["f_zero_1e6"],
        "f_strict_interior_1e6": exp_metrics["f_strict_interior_1e6"],
        "f_full_1e6": exp_metrics["f_full_1e6"],
        "r_open_quantiles": exp_metrics["r_open_quantiles"],
        "expected_unmet_fraction": raw["expected_unmet_fraction"],
        "improving_incumbent_pool_size": pool_sz,
        "improving_unique_total_count": imp_uniq_cnt,
        "improving_callback_raw_count": imp_raw_cnt,
        "pool_truncated_at_32": bool(imp_uniq_cnt > 32),
        "repeat_hash_callback_occurred": bool(imp_raw_cnt > imp_uniq_cnt),
    }


def cmd_backfill_pilot48(args: argparse.Namespace) -> int:
    """Task 1: Reconstruct exact discovery & per-facility metrics from saved Pilot-48 raw JSONs (ZERO re-solving)."""
    out_path = Path(args.backfill_out).resolve()
    if out_path.name == PROTECTED_PILOT48_SUMMARY_NAME:
        raise RuntimeError(f"Refusing to overwrite {PROTECTED_PILOT48_SUMMARY_NAME}!")

    work_dir = Path(args.work_dir).resolve()
    raw_dir = work_dir / "raw_instances"
    manifest = build_pilot_48_manifest(base_seed=args.base_seed)

    backfilled_records: List[Dict[str, Any]] = []
    for spec in manifest:
        idx = int(spec["instance_index"])
        raw_path = raw_dir / f"inst_{idx:02d}.json"
        if not raw_path.exists():
            raise FileNotFoundError(f"Missing Pilot-48 raw file: {raw_path}")
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        inst = generate_track_a_pilot_instance(
            instance_id=spec["instance_id"],
            gamma=float(spec["gamma"]),
            lambda_F=float(spec["lambda_F"]),
            xi=float(spec["xi"]),
            seed=int(spec["seed"]),
            n_fac=int(spec["n_fac"]),
            n_cust=int(spec["n_cust"]),
            n_scen=int(spec["n_scen"]),
            n_regions=int(spec["n_regions"]),
            cell_id=spec["cell_id"],
        )
        backfilled_records.append(_reconstruct_single_pilot48_raw(raw, inst))

    cell_summaries: List[Dict[str, Any]] = []
    for gamma in GAMMA_LEVELS:
        for lambda_F in LAMBDA_F_LEVELS:
            for xi in XI_LEVELS:
                cid = format_cell_id(gamma, lambda_F, xi)
                c_recs = [r for r in backfilled_records if r["cell_id"] == cid]
                if len(c_recs) != 6:
                    raise AssertionError(f"Expected 6 records in {cid}, got {len(c_recs)}")

                fint_vals = [parse_safe_float(r["f_int"]) for r in c_recs]
                cell_summaries.append(
                    {
                        "cell_id": cid,
                        "gamma": float(gamma),
                        "lambda_F": float(lambda_F),
                        "xi": float(xi),
                        "n_instances": 6,
                        "pool_truncated_count": sum(1 for r in c_recs if r["pool_truncated_at_32"]),
                        "repeat_hash_callback_count": sum(
                            1 for r in c_recs if r["repeat_hash_callback_occurred"]
                        ),
                        "f_int_ge_0p20_count": sum(1 for v in fint_vals if v >= 0.20),
                        "f_int_positive_count": sum(1 for v in fint_vals if v > 0.0),
                        "solve_wall_sec": _quantiles_with_inf(
                            [parse_safe_float(r["solve_wall_sec"]) for r in c_recs], 60.0
                        ),
                        "T_first_incumbent": _quantiles_with_inf(
                            [parse_safe_float(r["T_first_incumbent"]) for r in c_recs], 60.0
                        ),
                        "H_2pct_U_ref": _quantiles_with_inf(
                            [parse_safe_float(r["H_2pct_U_ref"]) for r in c_recs], 60.0
                        ),
                        "T_K_2pct": _quantiles_with_inf(
                            [parse_safe_float(r["T_K_2pct"]) for r in c_recs], 60.0
                        ),
                        "T_cert_2pct": _quantiles_with_inf(
                            [parse_safe_float(r["T_cert_2pct"]) for r in c_recs], 60.0
                        ),
                        "T_gap_2pct": _quantiles_with_inf(
                            [parse_safe_float(r["T_gap_2pct"]) for r in c_recs], 60.0
                        ),
                        "H_1pct_U_ref": _quantiles_with_inf(
                            [parse_safe_float(r["H_1pct_U_ref"]) for r in c_recs], 60.0
                        ),
                        "T_K_1pct": _quantiles_with_inf(
                            [parse_safe_float(r["T_K_1pct"]) for r in c_recs], 60.0
                        ),
                        "T_cert_1pct": _quantiles_with_inf(
                            [parse_safe_float(r["T_cert_1pct"]) for r in c_recs], 60.0
                        ),
                        "T_gap_1pct": _quantiles_with_inf(
                            [parse_safe_float(r["T_gap_1pct"]) for r in c_recs], 60.0
                        ),
                        "root_bound_gap_to_final_incumbent": _quantiles_with_inf(
                            [parse_safe_float(r["root_bound_gap_to_final_incumbent"]) for r in c_recs]
                        ),
                        "open_facility_fraction": _quantiles_with_inf(
                            [parse_safe_float(r["open_facility_fraction"]) for r in c_recs]
                        ),
                        "R_E": _quantiles_with_inf([parse_safe_float(r["R_E"]) for r in c_recs]),
                        "f_low": _quantiles_with_inf([parse_safe_float(r["f_low"]) for r in c_recs]),
                        "f_int": _quantiles_with_inf(fint_vals),
                        "f_high": _quantiles_with_inf([parse_safe_float(r["f_high"]) for r in c_recs]),
                        "f_zero_1e6": _quantiles_with_inf(
                            [parse_safe_float(r["f_zero_1e6"]) for r in c_recs]
                        ),
                        "f_strict_interior_1e6": _quantiles_with_inf(
                            [parse_safe_float(r["f_strict_interior_1e6"]) for r in c_recs]
                        ),
                        "f_full_1e6": _quantiles_with_inf(
                            [parse_safe_float(r["f_full_1e6"]) for r in c_recs]
                        ),
                    }
                )

    primary_cell_ids = ("g1p35_lF2p5_xi0p03", "g1p35_lF2p5_xi0p12")
    primary_12 = [r for r in backfilled_records if r["cell_id"] in primary_cell_ids]

    doc = {
        "schema_version": "bmp_phase1a_tracka_pilot_48_backfill_v1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": resolve_source_commit(args.source_commit),
        "specification_ref": "GPT-6 Pro Round-2 Review 2026-11-29 §3.2-3.3",
        "source_raw_dir": str(raw_dir),
        "zero_resolves_executed": True,
        "global_audit": {
            "total_instances_backfilled": len(backfilled_records),
            "all_48_instance_and_scenario_hashes_verified": True,
            "pool_truncated_at_32_count": sum(1 for r in backfilled_records if r["pool_truncated_at_32"]),
            "max_pool_size_across_48": max(r["improving_incumbent_pool_size"] for r in backfilled_records),
            "repeat_hash_callback_count_across_48": sum(
                1 for r in backfilled_records if r["repeat_hash_callback_occurred"]
            ),
            "repeat_hash_callback_count_primary_12": sum(
                1 for r in primary_12 if r["repeat_hash_callback_occurred"]
            ),
            "metric_definitions": {
                "T_gap_r": "inf {t : (U_t - L_t) / |U_t| <= r} (solver relative primal-dual gap milestone, formerly named T_2pct/T_1pct)",
                "T_cert_r": "inf {t : U_t <= (1 + r) * L_t} (online certification time under project multiplicative quality rule)",
                "T_K_r": "inf {t : U_t <= (1 + r) * L_ref} (ex-post discovery time into certified reference quality set K_r using final full-domain dual_bound L_ref)",
                "H_r_U_ref": "inf {t : U_t <= (1 + r) * U_ref} (lower endpoint of true-optimum discovery bracket [H((1+r)U_ref), T_K_r])",
                "root_bound_gap_to_final_incumbent": "(U_ref - L_root) / |U_ref| (renamed from root_gap; initial_lp_dual_bound in v1 was pre-presolve 0.0 and is excluded)",
                "r_i": "e_i / e_bar_i across opened facilities {i : y_i = 1}",
            },
        },
        "primary_cells_summary": [c for c in cell_summaries if c["cell_id"] in primary_cell_ids],
        "primary_cells_12_instances": primary_12,
        "all_8_cells_summary": cell_summaries,
        "all_48_instances_backfill": backfilled_records,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "backfilled",
                "backfill_out": str(out_path),
                "bytes": out_path.stat().st_size,
                "instances": len(backfilled_records),
                "primary_12_repeat_hash_count": doc["global_audit"]["repeat_hash_callback_count_primary_12"],
            }
        ),
        flush=True,
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)

    s_single = sub.add_parser("single", help="Run a single pilot/sweep instance in isolated process")
    s_single.add_argument("--suite", choices=["pilot48", "exp_sweep_18"], default="pilot48")
    s_single.add_argument("--run-id", type=str, required=True)
    s_single.add_argument("--source-commit", type=str, default="auto")
    s_single.add_argument("--instance-index", type=int, required=True)
    s_single.add_argument("--compact-out", type=str, required=True)
    s_single.add_argument("--raw-out", type=str, required=True)
    s_single.add_argument("--time-limit", type=float, default=60.0)
    s_single.add_argument("--mip-rel-gap", type=float, default=1e-4)
    s_single.add_argument("--base-seed", type=int, default=None)

    s_shard = sub.add_parser("shard", help="Run a scheduler shard [start, end) on a cluster node")
    s_shard.add_argument("--suite", choices=["pilot48", "exp_sweep_18"], default="pilot48")
    s_shard.add_argument("--run-id", type=str, required=True)
    s_shard.add_argument("--source-commit", type=str, default="auto")
    s_shard.add_argument("--start", type=int, required=True)
    s_shard.add_argument("--end", type=int, required=True)
    s_shard.add_argument("--workers", type=int, required=True)
    s_shard.add_argument("--work-dir", type=str, required=True)
    s_shard.add_argument("--time-limit", type=float, default=60.0)
    s_shard.add_argument("--mip-rel-gap", type=float, default=1e-4)
    s_shard.add_argument("--base-seed", type=int, default=None)
    s_shard.add_argument("--allow-non-cluster-smoke", action="store_true")

    s_agg = sub.add_parser("aggregate", help="Aggregate compact records with strict run_id verification")
    s_agg.add_argument("--suite", choices=["pilot48", "exp_sweep_18"], default="pilot48")
    s_agg.add_argument("--run-id", type=str, required=True)
    s_agg.add_argument("--source-commit", type=str, default="auto")
    s_agg.add_argument("--work-dir", type=str, required=True)
    s_agg.add_argument("--summary-out", type=str, required=True)
    s_agg.add_argument("--time-limit", type=float, default=60.0)
    s_agg.add_argument("--mip-rel-gap", type=float, default=1e-4)
    s_agg.add_argument("--base-seed", type=int, default=None)

    s_bf = sub.add_parser(
        "backfill-pilot48",
        help="Zero-resolve backfill of discovery & per-facility metrics from Pilot-48 raw JSONs",
    )
    s_bf.add_argument("--work-dir", type=str, required=True)
    s_bf.add_argument("--backfill-out", type=str, required=True)
    s_bf.add_argument("--base-seed", type=int, default=PILOT_BASE_SEED)
    s_bf.add_argument("--source-commit", type=str, default="auto")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.action == "single":
        return cmd_single(args)
    if args.action == "shard":
        return cmd_shard(args)
    if args.action == "aggregate":
        return cmd_aggregate(args)
    if args.action == "backfill-pilot48":
        return cmd_backfill_pilot48(args)
    raise ValueError(f"Unknown action: {args.action}")


if __name__ == "__main__":
    raise SystemExit(main())
