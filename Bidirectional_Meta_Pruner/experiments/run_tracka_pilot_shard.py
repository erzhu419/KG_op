"""Cluster Shard Worker & Aggregator for the 48-Instance Track A Native Hardness Pilot.

Executes cold full-domain HiGHS 1.16.0 (`threads=1`, `time_limit=60.0`, `mip_rel_gap=1e-4`,
`random_seed=seed`, `vram=0`) across the 2^3 = 8 factorial cells x 6 independent instances
(GPT-6 Pro §2.2–2.3) on `node001–node006` via `scheduleurm`.

Key instrumentation:
- Enforces `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` before numerical imports.
- Runs each individual instance in an isolated single-threaded child process inside the shard so
  `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss` records exact per-instance `peak_rss_mb`.
- Registers HiGHS 1.16.0 `kCallbackMipImprovingSolution` + `kCallbackMipInterrupt` callbacks:
  - Verifies callback registration status (`callback_registered_ok`),
  - Captures unique improving first-stage incumbents capped at the last 32 unique improving
    incumbents + force-retained final incumbent (`improving_incumbent_pool_size`),
  - Records exact gap-time trajectory (`T_first_incumbent`, `T_2pct`, `T_1pct`, `T_gap_1e_4`,
    `root_dual_bound`, `root_gap`).
- Preserves non-finite residuals and unattained times as `"+inf"` (never `0.0` or `NaN`).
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
    GAMMA_LEVELS,
    LAMBDA_F_LEVELS,
    PILOT_BASE_SEED,
    XI_LEVELS,
    TrackAPilotInstance,
    build_extensive_form_milp,
    build_pilot_48_manifest,
    check_first_stage_residuals,
    format_cell_id,
    generate_track_a_pilot_instance,
    get_highspy_version,
    verify_pairwise_non_dominance,
)

ALLOWED_CLUSTER_NODES = {"node001", "node002", "node003", "node004", "node005", "node006"}
MAX_WORKERS_PER_NODE = 16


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
        # Typical HiGHS progress line:
        # <Src> <Proc.> <InQueue> <Leaves> <Expl.> <BestBound> <BestSol> <Gap> ...
        # Or without single-char Src when space-prefixed: <Proc.> <InQueue> ...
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


def solve_single_pilot_instance(
    spec: Dict[str, Any],
    time_limit: float = 60.0,
    mip_rel_gap: float = 1e-4,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run cold full-domain HiGHS on one 24/48/32 pilot instance and return (compact, raw)."""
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
    )
    pair_audit = verify_pairwise_non_dominance(inst)

    log_fd, log_path = tempfile.mkstemp(prefix=f"highs_{inst.instance_id}_", suffix=".log")
    os.close(log_fd)

    # Callback tracking structures
    # OrderedDict keyed by first-stage hash -> {hash, objective, wall_sec, x_first}
    improving_pool: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
    unique_improving_seen: set[str] = set()
    improving_raw_count = 0
    interrupt_raw_count = 0

    t_first_incumbent = math.inf
    t_2pct = math.inf
    t_1pct = math.inf
    t_gap_1e_4 = math.inf
    initial_lp_dual_bound = math.inf
    root_dual_bound = math.inf
    root_incumbent_bound = math.inf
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
            nonlocal t_first_incumbent, t_2pct, t_1pct, t_gap_1e_4
            nonlocal initial_lp_dual_bound, root_dual_bound, root_incumbent_bound
            nonlocal saw_branch_node, last_recorded_gap

            u_ok = math.isfinite(primal_b) and abs(primal_b) < 1e19
            l_ok = math.isfinite(dual_b) and abs(dual_b) < 1e19

            if nodes >= 1:
                saw_branch_node = True

            if not saw_branch_node and nodes == 0:
                if l_ok:
                    if not math.isfinite(initial_lp_dual_bound):
                        initial_lp_dual_bound = dual_b
                    root_dual_bound = (
                        dual_b if not math.isfinite(root_dual_bound) else max(root_dual_bound, dual_b)
                    )
                if u_ok:
                    root_incumbent_bound = min(root_incumbent_bound, primal_b)

            if u_ok and not math.isfinite(t_first_incumbent):
                t_first_incumbent = wall_elap

            if u_ok and l_ok:
                rel_gap = max(0.0, (primal_b - dual_b) / max(abs(primal_b), 1e-9))
                if rel_gap <= 0.02 and not math.isfinite(t_2pct):
                    t_2pct = wall_elap
                if rel_gap <= 0.01 and not math.isfinite(t_1pct):
                    t_1pct = wall_elap
                if rel_gap <= 1e-4 and not math.isfinite(t_gap_1e_4):
                    t_gap_1e_4 = wall_elap

                should_log_pt = (
                    len(gap_curve) == 0
                    or (last_recorded_gap - rel_gap) >= 0.0025
                    or (rel_gap <= 0.02 < last_recorded_gap)
                    or (rel_gap <= 0.01 < last_recorded_gap)
                    or (rel_gap <= 1e-4 < last_recorded_gap)
                )
                if should_log_pt and len(gap_curve) < 48:
                    gap_curve.append(
                        {
                            "wall_sec": round(wall_elap, 6),
                            "primal_bound": round(primal_b, 6),
                            "dual_bound": round(dual_b, 6),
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
                        improving_pool.move_to_end(h_key)
                    improving_pool[h_key] = {
                        "first_stage_hash": h_key,
                        "objective": primal_b,
                        "wall_sec": wall_elap,
                        "nodes": nodes,
                        "x_first": x_first.tolist(),
                    }
                    # Cap ring buffer at last 32 unique improving incumbents (GPT-6 Pro §3.4)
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

    # Cross-check root dual bound with HiGHS log table if needed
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

        # Finalize trajectory milestones at solve end (handles presolve / final node closure)
        if not math.isfinite(root_dual_bound) and mip_nodes == 0 and math.isfinite(dual_bd):
            root_dual_bound = dual_bd
        if not math.isfinite(t_first_incumbent) and math.isfinite(primal_val):
            t_first_incumbent = solve_wall_sec
        eff_final_gap = min(mip_gap, calc_gap)
        if eff_final_gap <= 0.02 and not math.isfinite(t_2pct):
            t_2pct = solve_wall_sec
        if eff_final_gap <= 0.01 and not math.isfinite(t_1pct):
            t_1pct = solve_wall_sec
        if (eff_final_gap <= 1e-4 or status_str == "optimal") and not math.isfinite(t_gap_1e_4):
            t_gap_1e_4 = solve_wall_sec

        # Preserve non-finite HiGHS residual metrics as +inf, NEVER 0.0!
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

        # Force-retain final incumbent in pool (capped at last 32 improving + final incumbent)
        x_final_clean = primal_x.copy()
        x_final_clean[: inst.n_fac] = np.round(x_final_clean[: inst.n_fac])
        final_key = _hash_first_stage(x_final_clean, inst.n_fac)
        unique_improving_seen.add(final_key)
        if final_key not in improving_pool:
            improving_pool[final_key] = {
                "first_stage_hash": final_key,
                "objective": primal_val,
                "wall_sec": solve_wall_sec,
                "nodes": mip_nodes,
                "x_first": x_final_clean.tolist(),
                "final_incumbent_retained": True,
            }

        # Structural solution diagnostics
        y_bin = np.round(primal_x[: inst.n_fac])
        u_cont = np.maximum(0.0, primal_x[inst.n_fac :])
        open_count = int(np.sum(y_bin > 0.5))
        open_frac = float(open_count) / float(inst.n_fac)
        open_exp_cap = float(np.sum(inst.max_expansion * (y_bin > 0.5)))
        exp_util_open = float(np.sum(u_cont)) / open_exp_cap if open_exp_cap > 1e-12 else 0.0
        exp_util_total = float(np.sum(u_cont)) / max(float(np.sum(inst.max_expansion)), 1e-12)

        # Count how many near-substitute pairs open 0, 1, or 2 facilities
        pair_open_sums = [
            int(y_bin[2 * p] > 0.5) + int(y_bin[2 * p + 1] > 0.5)
            for p in range(inst.n_fac // 2)
        ]
        pairs_open_0 = sum(1 for c in pair_open_sums if c == 0)
        pairs_open_1 = sum(1 for c in pair_open_sums if c == 1)
        pairs_open_2 = sum(1 for c in pair_open_sums if c == 2)

        # Exact expected unmet demand from extensive-form slack columns v_{j,s}
        d_first = 2 * inst.n_fac
        n_scen_block = inst.n_fac * inst.n_cust + inst.n_cust
        exp_unmet = 0.0
        for s in range(inst.n_scen):
            slack_start = d_first + s * n_scen_block + inst.n_fac * inst.n_cust
            v_s = np.maximum(0.0, full_col[slack_start : slack_start + inst.n_cust])
            exp_unmet += float(inst.scenario_probs[s]) * float(np.sum(v_s))
        exp_unmet_frac = exp_unmet / max(inst.expected_total_demand, 1e-12)
    else:
        primal_x = None
        primal_val = math.inf
        dual_bd = math.inf if status_str == "infeasible" else float(getattr(info, "mip_dual_bound", -math.inf))
        mip_gap = math.inf
        feas_res = math.inf
        int_res = math.inf
        open_count = 0
        open_frac = math.inf
        exp_util_open = math.inf
        exp_util_total = math.inf
        pairs_open_0 = 0
        pairs_open_1 = 0
        pairs_open_2 = 0
        exp_unmet = math.inf
        exp_unmet_frac = math.inf

    if math.isfinite(primal_val) and math.isfinite(root_dual_bound) and abs(root_dual_bound) < 1e19:
        root_gap = max(0.0, (primal_val - root_dual_bound) / max(abs(primal_val), 1e-9))
    else:
        root_gap = math.inf

    # On Linux, ru_maxrss is in KiB -> divide by 1024.0 for MiB
    ru_kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    peak_rss_mb = ru_kb / (1024.0 * 1024.0) if sys.platform == "darwin" else ru_kb / 1024.0
    hostname = socket.gethostname().split(".")[0]

    compact: Dict[str, Any] = {
        "instance_index": int(spec["instance_index"]),
        "cell_index": int(spec["cell_index"]),
        "replicate_index": int(spec["replicate_index"]),
        "instance_id": inst.instance_id,
        "cell_id": inst.cell_id,
        "node": hostname,
        "gamma": float(inst.gamma_target),
        "gamma_realized": float(inst.gamma_realized),
        "gamma_abs_error": float(abs(inst.gamma_realized - inst.gamma_target)),
        "lambda_F": float(inst.lambda_F),
        "xi": float(inst.xi),
        "seed": int(inst.seed),
        "instance_hash": inst.instance_hash,
        "scenario_hash": inst.scenario_hash,
        "status": status_str,
        "solved_within_60s": bool(status_str == "optimal" and parse_safe_float(mip_gap) <= mip_rel_gap + 1e-7),
        "primal_value": json_safe_float(primal_val),
        "dual_bound": json_safe_float(dual_bd),
        "mip_gap": json_safe_float(mip_gap),
        "initial_lp_dual_bound": json_safe_float(initial_lp_dual_bound),
        "root_dual_bound": json_safe_float(root_dual_bound),
        "root_gap": json_safe_float(root_gap),
        "feasibility_residual": json_safe_float(feas_res),
        "integrality_residual": json_safe_float(int_res),
        "solve_wall_sec": json_safe_float(solve_wall_sec),
        "solver_run_wall_sec": json_safe_float(solver_run_wall_sec),
        "T_first_incumbent": json_safe_float(t_first_incumbent),
        "T_2pct": json_safe_float(t_2pct),
        "T_1pct": json_safe_float(t_1pct),
        "T_gap_1e_4": json_safe_float(t_gap_1e_4),
        "mip_node_count": int(mip_nodes),
        "simplex_iteration_count": int(simplex_iters),
        "peak_rss_mb": json_safe_float(peak_rss_mb),
        "open_facility_count": int(open_count) if has_primal else None,
        "open_facility_fraction": json_safe_float(open_frac),
        "expansion_utilization": json_safe_float(exp_util_open),
        "expansion_utilization_total_cap": json_safe_float(exp_util_total),
        "pairs_open_0_1_2": [int(pairs_open_0), int(pairs_open_1), int(pairs_open_2)],
        "expected_unmet_demand": json_safe_float(exp_unmet),
        "expected_unmet_fraction": json_safe_float(exp_unmet_frac),
        "callback_registered_ok": bool(callback_registered_ok),
        "improving_incumbent_pool_size": int(len(improving_pool)),
        "improving_unique_total_count": int(len(unique_improving_seen)),
        "improving_callback_raw_count": int(improving_raw_count),
        "interrupt_callback_count": int(interrupt_raw_count),
        "pairwise_non_dominance_ok": bool(
            pair_audit["non_duplicate_ok"] and pair_audit["non_dominated_ok"]
        ),
        "threads": 1,
        "time_limit": float(time_limit),
        "mip_rel_gap_target": float(mip_rel_gap),
    }

    raw_artifact: Dict[str, Any] = {
        **compact,
        "gap_time_curve": gap_curve,
        "improving_incumbent_pool": [
            {
                "first_stage_hash": item["first_stage_hash"],
                "objective": json_safe_float(item["objective"]),
                "wall_sec": json_safe_float(item["wall_sec"]),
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
    manifest = build_pilot_48_manifest(base_seed=args.base_seed)
    idx = int(args.instance_index)
    if idx < 0 or idx >= len(manifest):
        raise ValueError(f"instance_index={idx} out of [0, {len(manifest)})")
    spec = manifest[idx]

    compact_out = Path(args.compact_out)
    raw_out = Path(args.raw_out)
    compact_out.parent.mkdir(parents=True, exist_ok=True)
    raw_out.parent.mkdir(parents=True, exist_ok=True)

    compact, raw_artifact = solve_single_pilot_instance(
        spec=spec,
        time_limit=float(args.time_limit),
        mip_rel_gap=float(args.mip_rel_gap),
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
                "instance_index": idx,
                "instance_id": compact["instance_id"],
                "node": compact["node"],
                "status": compact["status"],
                "solve_wall_sec": compact["solve_wall_sec"],
                "T_2pct": compact["T_2pct"],
                "nodes": compact["mip_node_count"],
                "peak_rss_mb": compact["peak_rss_mb"],
                "pool_size": compact["improving_incumbent_pool_size"],
            }
        ),
        flush=True,
    )
    return 0


def cmd_shard(args: argparse.Namespace) -> int:
    node = socket.gethostname().split(".")[0]
    if not args.allow_non_cluster_smoke and node not in ALLOWED_CLUSTER_NODES:
        raise RuntimeError(
            f"Track A 48-instance pilot shards MUST run on node001-node006, got {node}"
        )

    manifest = build_pilot_48_manifest(base_seed=args.base_seed)
    start = int(args.start)
    end = int(args.end)
    if not (0 <= start < end <= len(manifest)):
        raise ValueError(f"Invalid shard range [{start}, {end}) for {len(manifest)} items")

    # Enforce GPT-6 Pro §2.6 conservative cap: <= 16 single-threaded workers per node
    eff_workers = max(1, min(int(args.workers), MAX_WORKERS_PER_NODE, end - start))
    work_dir = Path(args.work_dir).resolve()
    compact_dir = work_dir / "compact_instances"
    raw_dir = work_dir / "raw_instances"
    shards_dir = work_dir / "shards"
    logs_dir = work_dir / "instance_logs"
    for d in (compact_dir, raw_dir, shards_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    t_shard0 = time.perf_counter()
    completed_indices: List[int] = []
    skipped_existing: List[int] = []
    failures: List[Dict[str, Any]] = []

    pending: List[int] = []
    for idx in range(start, end):
        comp_file = compact_dir / f"inst_{idx:02d}.json"
        if comp_file.exists():
            # Preserve completed scientific work (AGENTS.md)
            skipped_existing.append(idx)
            completed_indices.append(idx)
        else:
            pending.append(idx)

    child_env = os.environ.copy()
    child_env["OMP_NUM_THREADS"] = "1"
    child_env["MKL_NUM_THREADS"] = "1"
    child_env["OPENBLAS_NUM_THREADS"] = "1"
    child_env["PYTHONPATH"] = str(REPO_ROOT)

    def _run_one(idx: int) -> Tuple[int, int, str]:
        comp_file = compact_dir / f"inst_{idx:02d}.json"
        raw_file = raw_dir / f"inst_{idx:02d}.json"
        log_file = logs_dir / f"inst_{idx:02d}.log"
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "single",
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
            "--base-seed",
            str(args.base_seed),
        ]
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
                    print(f"[shard {start}:{end} on {node}] completed inst_{idx:02d}", flush=True)
                else:
                    failures.append({"instance_index": idx, "returncode": rc, "tail": tail})
                    print(
                        f"[shard {start}:{end} on {node}] FAILED inst_{idx:02d} rc={rc}: {tail}",
                        file=sys.stderr,
                        flush=True,
                    )

    shard_rec = {
        "status": "complete" if not failures else "failed",
        "node": node,
        "start": start,
        "end": end,
        "requested_workers": int(args.workers),
        "effective_workers": eff_workers,
        "completed_indices": sorted(completed_indices),
        "skipped_existing_indices": sorted(skipped_existing),
        "failures": failures,
        "shard_wall_sec": json_safe_float(time.perf_counter() - t_shard0),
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
        # Linear interpolation on finite endpoints; +inf if upper index is +inf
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


def cmd_aggregate(args: argparse.Namespace) -> int:
    work_dir = Path(args.work_dir).resolve()
    compact_dir = work_dir / "compact_instances"
    shards_dir = work_dir / "shards"
    manifest = build_pilot_48_manifest(base_seed=args.base_seed)

    records: List[Dict[str, Any]] = []
    missing: List[int] = []
    for spec in manifest:
        idx = int(spec["instance_index"])
        p = compact_dir / f"inst_{idx:02d}.json"
        if not p.exists():
            missing.append(idx)
            continue
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec["instance_id"] != spec["instance_id"]:
            raise AssertionError(f"Manifest mismatch at {idx}: {rec['instance_id']} != {spec['instance_id']}")
        records.append(rec)

    if missing:
        raise RuntimeError(f"Cannot aggregate incomplete pilot: missing {len(missing)} instances: {missing}")

    shard_records = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(shards_dir.glob("shard_*.json"))
    ]

    # Group by 8 factorial cells in canonical order
    cell_summaries: List[Dict[str, Any]] = []
    recommended_cells: List[Dict[str, Any]] = []

    for gamma in GAMMA_LEVELS:
        for lambda_F in LAMBDA_F_LEVELS:
            for xi in XI_LEVELS:
                cid = format_cell_id(gamma, lambda_F, xi)
                c_recs = [r for r in records if r["cell_id"] == cid]
                if len(c_recs) != 6:
                    raise AssertionError(f"Expected 6 records for {cid}, got {len(c_recs)}")

                wall_vals = [parse_safe_float(r["solve_wall_sec"]) for r in c_recs]
                t_first_vals = [parse_safe_float(r["T_first_incumbent"]) for r in c_recs]
                t_2pct_vals = [parse_safe_float(r["T_2pct"]) for r in c_recs]
                t_1pct_vals = [parse_safe_float(r["T_1pct"]) for r in c_recs]
                t_1e4_vals = [parse_safe_float(r["T_gap_1e_4"]) for r in c_recs]
                node_vals = [float(r["mip_node_count"]) for r in c_recs]
                iter_vals = [float(r["simplex_iteration_count"]) for r in c_recs]
                rgap_vals = [parse_safe_float(r["root_gap"]) for r in c_recs]
                fgap_vals = [parse_safe_float(r["mip_gap"]) for r in c_recs]
                rss_vals = [parse_safe_float(r["peak_rss_mb"]) for r in c_recs]
                open_vals = [parse_safe_float(r["open_facility_fraction"]) for r in c_recs]
                exp_vals = [parse_safe_float(r["expansion_utilization"]) for r in c_recs]
                unmet_vals = [parse_safe_float(r["expected_unmet_fraction"]) for r in c_recs]
                pool_vals = [float(r["improving_incumbent_pool_size"]) for r in c_recs]

                solved_60s = sum(1 for r in c_recs if bool(r["solved_within_60s"]))
                reached_2pct = sum(1 for v in t_2pct_vals if math.isfinite(v))
                reached_1pct = sum(1 for v in t_1pct_vals if math.isfinite(v))
                cb_ok_count = sum(1 for r in c_recs if bool(r["callback_registered_ok"]))

                med_wall = float(np.median(wall_vals))
                med_t2 = parse_safe_float(_quantiles_with_inf(t_2pct_vals)["median"])
                med_open = float(np.median([v for v in open_vals if math.isfinite(v)]))
                med_exp = float(np.median([v for v in exp_vals if math.isfinite(v)]))

                # Evaluate GPT-6 Pro §2.3 family selection target criteria:
                # 1) Cold solve median in [5.0, 30.0] s
                # 2) Majority (>= 4/6) solved to 1e-4 gap within 60 s
                # 3) Measurable search time to 2% near-optimal solution (median T_2pct > 0.2 s)
                # 4) Non-degenerate facility opening (0.20 <= median open_frac <= 0.85) & nontrivial trade-off
                crit_median_5_30s = 5.0 <= med_wall <= 30.0
                crit_majority_closed = solved_60s >= 4
                crit_measurable_t2pct = math.isfinite(med_t2) and med_t2 > 0.20
                crit_non_degenerate_open = 0.20 <= med_open <= 0.85

                # Score closeness to GPT-6 Pro §2.3 sweet spot for transparent ranking
                hits_all_four = bool(
                    crit_median_5_30s
                    and crit_majority_closed
                    and crit_measurable_t2pct
                    and crit_non_degenerate_open
                )

                cell_entry = {
                    "cell_id": cid,
                    "gamma": float(gamma),
                    "lambda_F": float(lambda_F),
                    "xi": float(xi),
                    "n_instances": len(c_recs),
                    "solved_within_60s_count": solved_60s,
                    "reached_2pct_within_60s_count": reached_2pct,
                    "reached_1pct_within_60s_count": reached_1pct,
                    "callback_registered_ok_count": cb_ok_count,
                    "max_gamma_abs_error": json_safe_float(
                        max(float(r["gamma_abs_error"]) for r in c_recs)
                    ),
                    "all_pairwise_non_dominated": all(
                        bool(r["pairwise_non_dominance_ok"]) for r in c_recs
                    ),
                    "solve_wall_sec": _quantiles_with_inf(wall_vals, cap_for_unreached=60.0),
                    "T_first_incumbent": _quantiles_with_inf(t_first_incumbent_vals := t_first_vals, cap_for_unreached=60.0),
                    "T_2pct": _quantiles_with_inf(t_2pct_vals, cap_for_unreached=60.0),
                    "T_1pct": _quantiles_with_inf(t_1pct_vals, cap_for_unreached=60.0),
                    "T_gap_1e_4": _quantiles_with_inf(t_1e4_vals, cap_for_unreached=60.0),
                    "mip_node_count": _quantiles_with_inf(node_vals),
                    "simplex_iteration_count": _quantiles_with_inf(iter_vals),
                    "root_gap": _quantiles_with_inf(rgap_vals),
                    "final_mip_gap": _quantiles_with_inf(fgap_vals),
                    "peak_rss_mb": _quantiles_with_inf(rss_vals),
                    "open_facility_fraction": _quantiles_with_inf(open_vals),
                    "expansion_utilization": _quantiles_with_inf(exp_vals),
                    "expected_unmet_fraction": _quantiles_with_inf(unmet_vals),
                    "improving_incumbent_pool_size": _quantiles_with_inf(pool_vals),
                    "gpt6pro_sec2_3_criteria": {
                        "median_solve_in_5_to_30s": crit_median_5_30s,
                        "majority_closed_within_60s": crit_majority_closed,
                        "measurable_T_2pct_gt_0p2s": crit_measurable_t2pct,
                        "non_degenerate_open_fraction": crit_non_degenerate_open,
                        "all_criteria_met": hits_all_four,
                    },
                }
                cell_summaries.append(cell_entry)
                if hits_all_four:
                    recommended_cells.append(
                        {
                            "cell_id": cid,
                            "gamma": float(gamma),
                            "lambda_F": float(lambda_F),
                            "xi": float(xi),
                            "median_solve_wall_sec": json_safe_float(med_wall),
                            "median_T_2pct_sec": json_safe_float(med_t2),
                            "solved_within_60s_count": solved_60s,
                            "median_open_fraction": json_safe_float(med_open),
                            "median_expansion_utilization": json_safe_float(med_exp),
                        }
                    )

    all_rss = [parse_safe_float(r["peak_rss_mb"]) for r in records]
    all_wall = [parse_safe_float(r["solve_wall_sec"]) for r in records]
    nodes_used = sorted({str(r["node"]) for r in records})

    summary_doc: Dict[str, Any] = {
        "schema_version": "bmp_phase1a_tracka_pilot_48_v1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "specification_ref": "GPT-6 Pro Review 2026-11-29 §2.2-2.3 & §2.6",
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
            "time_limit_sec": 60.0,
            "mip_rel_gap_target": 1e-4,
        },
        "global_totals": {
            "total_instances": len(records),
            "completed_instances": len(records),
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
            "peak_rss_mb_across_48": _quantiles_with_inf(all_rss),
        },
        "gpt6pro_sec2_3_matching_cells": recommended_cells,
        "cells": cell_summaries,
        "shards": shard_records,
        "instances_compact": records,
    }

    out_path = Path(args.summary_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary_doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "aggregated",
                "summary_out": str(out_path),
                "bytes": out_path.stat().st_size,
                "instances": len(records),
                "nodes_used": nodes_used,
                "matching_cells": [c["cell_id"] for c in recommended_cells],
            }
        ),
        flush=True,
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)

    s_single = sub.add_parser("single", help="Run a single pilot instance in isolated process")
    s_single.add_argument("--instance-index", type=int, required=True)
    s_single.add_argument("--compact-out", type=str, required=True)
    s_single.add_argument("--raw-out", type=str, required=True)
    s_single.add_argument("--time-limit", type=float, default=60.0)
    s_single.add_argument("--mip-rel-gap", type=float, default=1e-4)
    s_single.add_argument("--base-seed", type=int, default=PILOT_BASE_SEED)

    s_shard = sub.add_parser("shard", help="Run a scheduler shard [start, end) on a cluster node")
    s_shard.add_argument("--start", type=int, required=True)
    s_shard.add_argument("--end", type=int, required=True)
    s_shard.add_argument("--workers", type=int, required=True)
    s_shard.add_argument("--work-dir", type=str, required=True)
    s_shard.add_argument("--time-limit", type=float, default=60.0)
    s_shard.add_argument("--mip-rel-gap", type=float, default=1e-4)
    s_shard.add_argument("--base-seed", type=int, default=PILOT_BASE_SEED)
    s_shard.add_argument("--allow-non-cluster-smoke", action="store_true")

    s_agg = sub.add_parser("aggregate", help="Aggregate all 48 compact records into summary JSON")
    s_agg.add_argument("--work-dir", type=str, required=True)
    s_agg.add_argument("--summary-out", type=str, required=True)
    s_agg.add_argument("--base-seed", type=int, default=PILOT_BASE_SEED)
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
    raise ValueError(f"Unknown action: {args.action}")


if __name__ == "__main__":
    raise SystemExit(main())
