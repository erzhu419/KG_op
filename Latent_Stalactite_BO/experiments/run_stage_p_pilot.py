"""Frozen 80-Shard Stage P Cluster Runner & Authoritative Raw-Receipt Aggregator (Phase 0v2, Option B(i)).

Executes 20 fresh paired confirmation-pilot seeds (20..39) x 4 cells x 7 arms = 560 arm runs
on `node001-node006` via `scheduleurm` (`vram=0`, single-threaded).

Authoritative fail-closed `aggregate_stage_p(...)`:
  - Validates exact 80/80 cell-seed membership, unique seeds 20..39, exact 7 arms, finite values,
    and manifest `code_sha256` & `spec_sha256` (plus live repo digest verification).
  - Independently RECONSTRUCTS from raw receipts (`f_hi`, `G_hi`, `purchase_events`,
    `preq_step_receipts`): cost-integrated feasible utility A, terminal penalized score & feasibility,
    cost-to-first-feasibility, Student-t5 log-densities, PrequentialExpertWeights trajectories,
    exact uninterrupted Theorem B regret <= log(1/Pi_0), and HF15 S15 + commit consistency!
  - Rejects ANY missing, extra, nonfinite, inconsistent, or forged cached summary -> `INVALID_COHORT`.
  - Runs exact paired percentile bootstrap (`100,000` resamples, `PCG64(20261205)`, shared resample
    index matrix, linear quantiles 0.025/0.975) and evaluates all 5 conjunctive promotion gates for
    sole primary candidate `PreqBank-Adaptive100to600`.
"""

from __future__ import annotations

import os

for _ek in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_ek] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import uuid

import numpy as np
import torch

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from experiments.dispatch_phase0_cluster import validate_run_id
from src.benchmarks import build_benchmark
from src.models.prequential_bank import PrequentialExpertWeights, student_t_log_predictive_density
from src.optimizers.arms import _sobol_sample
from src.optimizers.stage_p_arms import (
    AMBIENT_BANK_EXPERTS,
    AMBIENT_BANK_NULL_INDICES,
    AMBIENT_BANK_PRIORS,
    FULL_BANK_EXPERTS,
    FULL_BANK_NULL_INDICES,
    FULL_BANK_PRIORS,
    HF15_CHECKPOINT,
    HF15_COMMIT_THRESHOLD,
    N_CAND_DEFAULT,
    N_INIT_DEFAULT,
    NULL_FAMILY_EXPERTS,
    NULL_FAMILY_NULL_INDICES,
    NULL_FAMILY_PRIORS,
    PREQ_BURN_IN,
    PREQ_DF,
    STAGE_P_ARMS,
    STAGE_P_CELL_SPECS,
    compute_cost_integrated_utility,
    compute_hf15_s15_from_receipts,
    get_cell_spec,
    run_stage_p_arm,
)

P3_ROOT = Path(__file__).resolve().parents[1]
STAGE_P_SPEC_REL = "docs/02_stage_p_contract.md"
STAGE_P_SCHEMA_VERSION: int = 1
STAGE_P_SEEDS: Tuple[int, ...] = tuple(range(20, 40))
STAGE_P_CELLS: Tuple[Tuple[str, str], ...] = (
    ("RotatedRing50D", "R1_Aligned"),
    ("RotatedRing50D", "R3_Garbage"),
    ("StochNet60D_MF", "R1_LowRep4"),
    ("StochNet60D_MF", "R3_MismatchedDist"),
)
BOOTSTRAP_N_RESAMPLES: int = 100_000
BOOTSTRAP_SEED: int = 20261205

STAGE_P_CODE_FILES: Tuple[str, ...] = (
    "src/__init__.py",
    "src/benchmarks/__init__.py",
    "src/benchmarks/base.py",
    "src/benchmarks/nonpoly_50d.py",
    "src/benchmarks/rover_56d_mf.py",
    "src/benchmarks/stochnet_60d_mf.py",
    "src/models/__init__.py",
    "src/models/gp_core.py",
    "src/models/l15_stalactite.py",
    "src/models/prequential_bank.py",
    "src/optimizers/__init__.py",
    "src/optimizers/arms.py",
    "src/optimizers/stage_p_arms.py",
    "experiments/run_stage_p_pilot.py",
    "experiments/dispatch_stage_p_cluster.py",
    "experiments/dispatch_phase0_cluster.py",
    "experiments/run_phase0_kill_gate.py",
)


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_strict_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _find_nonfinite_recursive(obj: Any, path: str = "$") -> List[str]:
    bad: List[str] = []
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return bad
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"Non-finite float at {path}: {obj!r}")
        return bad
    if isinstance(obj, int):
        return bad
    if isinstance(obj, list):
        for idx, item in enumerate(obj):
            bad.extend(_find_nonfinite_recursive(item, f"{path}[{idx}]"))
            if len(bad) >= 10:
                break
        return bad
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_find_nonfinite_recursive(v, f"{path}.{k}"))
            if len(bad) >= 10:
                break
        return bad
    return bad


def _load_strict_json_object(path: Path) -> Dict[str, Any]:
    """Load JSON strictly as an object, rejecting duplicate keys, non-dict roots, and NaN/Inf anywhere."""
    def _no_dup_pairs(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key: {k!r}")
            out[k] = v
        return out

    def _reject_constant(const: str) -> Any:
        raise ValueError(f"Non-finite JSON constant: {const!r}")

    text = path.read_text(encoding="utf-8")
    obj = json.loads(text, object_pairs_hook=_no_dup_pairs, parse_constant=_reject_constant)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected top-level JSON object, got {type(obj).__name__}")
    nonfin = _find_nonfinite_recursive(obj)
    if nonfin:
        raise ValueError(f"Non-finite values in JSON: {nonfin[:3]}")
    return obj


def _write_json_exclusive(out_p: Path, payload_text: str) -> None:
    """Atomically write JSON to `out_p` without ever overwriting an existing file."""
    if out_p.exists():
        raise FileExistsError(f"Refusing to overwrite existing output file: {out_p}")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.parent / f".{out_p.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(payload_text)
            fh.flush()
            os.fsync(fh.fileno())
        os.link(tmp, out_p)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def build_stage_p_jobs_payload(seeds: Sequence[int] = STAGE_P_SEEDS) -> str:
    items = [{"domain": d, "regime": r, "seed": int(s)} for d, r in STAGE_P_CELLS for s in seeds]
    return "\n".join(json.dumps(it) for it in items) + "\n"


def compute_stage_p_jobs_digest(jobs_payload: str) -> str:
    return hashlib.sha256(jobs_payload.encode("utf-8")).hexdigest()


def compute_stage_p_code_digest(repo_root: Path = P3_ROOT) -> str:
    h = hashlib.sha256()
    for rel in sorted(STAGE_P_CODE_FILES):
        fp = repo_root / rel
        if not fp.exists():
            raise FileNotFoundError(f"Missing Stage P code file for digest: {fp}")
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(fp.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def compute_stage_p_spec_digest(repo_root: Path = P3_ROOT) -> str:
    fp = repo_root / STAGE_P_SPEC_REL
    if not fp.exists():
        raise FileNotFoundError(f"Missing Stage P spec file: {fp}")
    return hashlib.sha256(fp.read_bytes()).hexdigest()


def build_stage_p_manifest(
    run_id: str,
    repo_root: Path = P3_ROOT,
    seeds: Sequence[int] = STAGE_P_SEEDS,
) -> Dict[str, Any]:
    rid = validate_run_id(run_id)
    jobs_payload = build_stage_p_jobs_payload(seeds)
    return {
        "manifest_schema_version": STAGE_P_SCHEMA_VERSION,
        "run_id": rid,
        "code_sha256": compute_stage_p_code_digest(repo_root),
        "spec_sha256": compute_stage_p_spec_digest(repo_root),
        "jobs_sha256": compute_stage_p_jobs_digest(jobs_payload),
        "seeds": [int(s) for s in seeds],
        "cells": [deepcopy(STAGE_P_CELL_SPECS[c]) for c in STAGE_P_CELLS],
        "arms": list(STAGE_P_ARMS),
        "n_init": int(N_INIT_DEFAULT),
        "n_cand": int(N_CAND_DEFAULT),
        "preq_burn_in": int(PREQ_BURN_IN),
        "preq_df": float(PREQ_DF),
        "hf15_checkpoint": int(HF15_CHECKPOINT),
        "hf15_commit_threshold": float(HF15_COMMIT_THRESHOLD),
        "bootstrap_n_resamples": int(BOOTSTRAP_N_RESAMPLES),
        "bootstrap_seed": int(BOOTSTRAP_SEED),
        "expected_total_shards": len(STAGE_P_CELLS) * len(seeds),
    }


def _matches_frozen_value(value: Any, expected: Any) -> bool:
    """Compare JSON contract values exactly, distinguishing booleans from numbers."""
    if isinstance(expected, dict):
        return (
            isinstance(value, dict) and value.keys() == expected.keys()
            and all(_matches_frozen_value(value[k], v) for k, v in expected.items())
        )
    if isinstance(expected, list):
        return (
            isinstance(value, list) and len(value) == len(expected)
            and all(_matches_frozen_value(v, e) for v, e in zip(value, expected))
        )
    if isinstance(expected, float):
        return type(value) in (float, int) and value == expected
    return type(value) is type(expected) and value == expected


def validate_stage_p_manifest(manifest: Any, repo_root: Path = P3_ROOT) -> List[str]:
    """Compare the manifest to the frozen contract and live snapshot on workers and at collection."""
    if not isinstance(manifest, dict):
        return ["Manifest must be a JSON object"]
    try:
        # Rebuild the approved fields and all three digests from the local snapshot.
        expected = build_stage_p_manifest(manifest.get("run_id"), repo_root=repo_root)
    except (ValueError, OSError) as exc:
        return [str(exc)]

    violations = []
    seeds = manifest.get("seeds")
    if not (
        isinstance(seeds, list) and len(seeds) == len(STAGE_P_SEEDS)
        and all(_is_strict_int(seed) for seed in seeds) and set(seeds) == set(STAGE_P_SEEDS)
    ):
        violations.append("Manifest seeds must be the exact unique integers 20..39")

    cells = manifest.get("cells")
    seen = set()
    if isinstance(cells, list) and len(cells) == len(STAGE_P_CELLS):
        for cell in cells:
            if not isinstance(cell, dict):
                break
            domain, regime = cell.get("domain"), cell.get("regime")
            if not isinstance(domain, str) or not isinstance(regime, str):
                break
            key = (domain, regime)
            if key not in STAGE_P_CELL_SPECS or not _matches_frozen_value(cell, STAGE_P_CELL_SPECS[key]):
                break
            seen.add(key)
    if seen != set(STAGE_P_CELLS):
        violations.append("Manifest cells must match the four unique frozen cell specifications")

    for field, value in expected.items():
        if field not in ("seeds", "cells") and not _matches_frozen_value(manifest.get(field), value):
            violations.append(f"Manifest {field} mismatch")
    return violations


def run_stage_p_shard(
    domain: str,
    regime: str,
    seed: int,
    *,
    run_id: str,
    code_sha256: str,
    spec_sha256: str,
    jobs_sha256: str,
    n_init: int = N_INIT_DEFAULT,
    n_cand: int = N_CAND_DEFAULT,
) -> Dict[str, Any]:
    """Run all 7 paired Stage P arms for one `(domain, regime, seed)` cell-seed shard."""
    t0 = time.perf_counter()
    spec = get_cell_spec(domain, regime)
    arms_out: Dict[str, Any] = {}
    for arm_name in STAGE_P_ARMS:
        bench = build_benchmark(domain, regime, seed)
        arms_out[arm_name] = run_stage_p_arm(
            arm_name,
            bench,
            seed,
            n_init=n_init,
            n_cand=n_cand,
        )
    return {
        "schema_version": STAGE_P_SCHEMA_VERSION,
        "run_id": str(run_id),
        "domain": domain,
        "regime": regime,
        "seed": int(seed),
        "code_sha256": str(code_sha256),
        "spec_sha256": str(spec_sha256),
        "jobs_sha256": str(jobs_sha256),
        "cell_spec": spec,
        "wall_sec_shard": float(time.perf_counter() - t0),
        "arms": arms_out,
    }


def _receipt_numeric_array(value: Any) -> np.ndarray:
    """Read JSON numbers without letting NumPy coerce booleans or numeric strings."""
    if not isinstance(value, list):
        raise ValueError("expected a JSON array of numbers")
    arr = np.asarray(value, dtype=object)
    if not all(type(v) in (int, float) for v in arr.flat):
        raise ValueError("expected a JSON array of numbers")
    return arr.astype(np.float64)


def _matches_numeric_array(value: Any, expected: Any, *, atol: float, rtol: float = 0.0) -> bool:
    """Check JSON shape and finite numeric entries before comparing, without broadcasting."""
    try:
        arr = _receipt_numeric_array(value)
    except (ValueError, TypeError, OverflowError):
        return False
    return arr.shape == np.shape(expected) and bool(np.allclose(arr, expected, atol=atol, rtol=rtol))


def _reconstruct_and_verify_arm_receipt(
    arm_name: str,
    arm_obj: Any,
    spec: Dict[str, Any],
    *,
    seed: int,
    n_init: int,
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Reconstruct ALL endpoints, HF15 S15, and Theorem B purely from raw receipts; return (verified_rec, errors)."""
    errs: List[str] = []
    if not isinstance(arm_obj, dict):
        return None, [f"{arm_name}: arm receipt must be a JSON object, got {type(arm_obj).__name__}"]
    if arm_obj.get("arm_name") != arm_name:
        errs.append(f"arm_name mismatch: expected {arm_name!r}, got {arm_obj.get('arm_name')!r}")
    if arm_obj.get("domain") != spec["domain"] or arm_obj.get("regime") != spec["regime"]:
        errs.append(f"{arm_name}: domain/regime mismatch in arm receipt")
    if not _is_strict_int(arm_obj.get("seed")) or int(arm_obj["seed"]) != int(seed):
        errs.append(f"{arm_name}: seed mismatch in arm receipt: {arm_obj.get('seed')!r} != {seed}")
    if arm_obj.get("corridor_gradients") is not False:
        errs.append(f"{arm_name}: corridor_gradients must be False")
    if not _matches_frozen_value(arm_obj.get("expensive_con_indices"), spec["expensive_con_indices"]):
        errs.append(f"{arm_name}: expensive_con_indices mismatch")
    if not _is_strict_int(arm_obj.get("budget_B")) or int(arm_obj["budget_B"]) != int(spec["budget_B"]):
        errs.append(f"{arm_name}: budget_B mismatch")
    if not _is_strict_int(arm_obj.get("cost_ratio")) or int(arm_obj["cost_ratio"]) != int(spec["cost_ratio"]):
        errs.append(f"{arm_name}: cost_ratio mismatch")
    if not _is_strict_finite_num(arm_obj.get("f_ref")) or not math.isclose(float(arm_obj["f_ref"]), float(spec["f_ref"]), rel_tol=0.0, abs_tol=1e-12):
        errs.append(f"{arm_name}: f_ref mismatch")
    if not _is_strict_finite_num(arm_obj.get("f_good")) or not math.isclose(float(arm_obj["f_good"]), float(spec["f_good"]), rel_tol=0.0, abs_tol=1e-12):
        errs.append(f"{arm_name}: f_good mismatch")
    if not isinstance(arm_obj.get("has_cheap_g3"), bool) or bool(arm_obj["has_cheap_g3"]) != bool(spec["has_cheap_g3"]):
        errs.append(f"{arm_name}: has_cheap_g3 mismatch")
    if not _is_strict_int(arm_obj.get("n_init")) or int(arm_obj["n_init"]) != int(n_init):
        errs.append(f"{arm_name}: n_init mismatch")
    if not _is_strict_int(arm_obj.get("n_cand")) or int(arm_obj["n_cand"]) != int(N_CAND_DEFAULT):
        errs.append(f"{arm_name}: n_cand mismatch")

    uses_source = arm_name not in ("SAAS-MAP-SCBO", "PreqBank-NullFamily0")
    has_prefix100 = arm_name in ("PreqBank-Fixed100", "PreqBank-Adaptive100to600")
    for key, required in (
        ("lowfi_x_sha", uses_source), ("lowfi_g_exp_sha", uses_source),
        ("lowfi_x_sha_prefix100", has_prefix100), ("lowfi_g_exp_sha_prefix100", has_prefix100),
    ):
        digest = arm_obj.get(key)
        if required:
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]+", digest):
                errs.append(f"{arm_name}: {key} must be a non-empty hex digest")
        elif key not in arm_obj or digest is not None:
            errs.append(f"{arm_name}: {key} must be null")

    raw = arm_obj.get("raw_receipt")
    if not isinstance(raw, dict):
        return None, errs + [f"{arm_name}: missing raw_receipt"]

    try:
        f_hi = _receipt_numeric_array(raw["f_hi"])
        G_hi = _receipt_numeric_array(raw["G_hi"])
        X_hi = _receipt_numeric_array(raw["X_hi"])
        pe_raw = raw["purchase_events"]
        if not isinstance(pe_raw, list):
            return None, errs + [f"{arm_name}: purchase_events must be a list"]
        purchase_events = list(pe_raw)
    except Exception as exc:
        return None, errs + [f"{arm_name}: unreadable raw_receipt arrays: {exc}"]

    exp_dim = 60 if spec["domain"] == "StochNet60D_MF" else 50
    if f_hi.ndim != 1 or G_hi.ndim != 2 or X_hi.ndim != 2:
        errs.append(f"{arm_name}: invalid raw array dimensions")
    elif len(f_hi) != len(G_hi) or len(f_hi) != len(X_hi) or G_hi.shape[1] != 4 or X_hi.shape[1] != exp_dim:
        errs.append(f"{arm_name}: shape mismatch f_hi={f_hi.shape}, G_hi={G_hi.shape}, X_hi={X_hi.shape}")
    elif len(f_hi) < int(n_init):
        errs.append(f"{arm_name}: len(f_hi)={len(f_hi)} < n_init={n_init}")
    if not (np.all(np.isfinite(f_hi)) and np.all(np.isfinite(G_hi)) and np.all(np.isfinite(X_hi))):
        errs.append(f"{arm_name}: non-finite values in raw X_hi/f_hi/G_hi")
    if errs:
        return None, errs

    if np.any(X_hi < -1e-12) or np.any(X_hi > 1.0 + 1e-12):
        errs.append(f"{arm_name}: X_hi contains out-of-domain points outside [0, 1]^d")

    # Verify frozen scrambled Sobol initial design X_init bit-for-bit
    expected_X_init = _sobol_sample(exp_dim, int(n_init), int(seed) * 23 + 2)
    if not np.array_equal(X_hi[: int(n_init)], expected_X_init):
        errs.append(f"{arm_name}: X_hi[:{n_init}] does not match frozen Sobol initial design for seed={seed}")

    B = int(spec["budget_B"])
    r = int(spec["cost_ratio"])
    f_ref = float(spec["f_ref"])
    f_good = float(spec["f_good"])
    exp_cons = list(spec["expensive_con_indices"])
    m_exp = len(exp_cons)

    # Validate strict contiguous purchase_events schema, start/end bounds, and exact cost_added = n_low / r
    cursor = 0
    prev_ah = -1
    parsed_ev_tuples: List[Tuple[int, int, int, int]] = []
    canonical_purchase_events: List[Dict[str, Any]] = []
    for idx_ev, ev in enumerate(purchase_events):
        if not isinstance(ev, dict):
            errs.append(f"{arm_name}: purchase_event[{idx_ev}] must be an object")
            continue
        ah = ev.get("after_hf_call")
        si = ev.get("start_idx")
        ei = ev.get("end_idx")
        nl = ev.get("n_low")
        ca = ev.get("cost_added")
        if not (_is_strict_int(ah) and _is_strict_int(si) and _is_strict_int(ei) and _is_strict_int(nl) and _is_strict_finite_num(ca)):
            errs.append(f"{arm_name}: malformed types in purchase_event[{idx_ev}]={ev!r}")
            continue
        ah_i, si_i, ei_i, nl_i, ca_f = int(ah), int(si), int(ei), int(nl), float(ca)
        if ah_i < 0 or ah_i <= prev_ah:
            errs.append(f"{arm_name}: non-increasing/negative after_hf_call in purchase_event[{idx_ev}]={ev!r}")
        if si_i != cursor or ei_i <= si_i or nl_i != (ei_i - si_i) or ei_i > 600:
            errs.append(f"{arm_name}: invalid contiguous purchase prefix bounds in purchase_event[{idx_ev}]={ev!r} (cursor={cursor})")
        expected_ca = float(nl_i) / float(r)
        if ca_f != expected_ca:
            errs.append(f"{arm_name}: purchase_event cost_added={ca_f} != n_low/r={expected_ca}")
        cursor = ei_i
        prev_ah = ah_i
        parsed_ev_tuples.append((ah_i, si_i, ei_i, nl_i))
        canonical_purchase_events.append({
            "after_hf_call": ah_i, "start_idx": si_i, "end_idx": ei_i,
            "n_low": nl_i, "cost_added": expected_ca,
        })

    if errs:
        return None, errs

    try:
        recon_u = compute_cost_integrated_utility(
            f_hi, G_hi, canonical_purchase_events, budget_B=float(B), f_ref=f_ref, f_good=f_good
        )
    except Exception as exc:
        return None, errs + [f"{arm_name}: utility reconstruction failed: {exc}"]

    # Reconcile against cached utility_summary (reject forged cached summaries!)
    cached_u = arm_obj.get("utility_summary")
    if not isinstance(cached_u, dict):
        errs.append(f"{arm_name}: missing utility_summary")
    else:
        for fk in ("A", "terminal_utility", "terminal_penalized_score", "cost_to_first_feas_censored", "total_cost_spent", "total_low_cost"):
            cv = cached_u.get(fk)
            if not _is_strict_finite_num(cv) or not math.isclose(float(cv), float(recon_u[fk]), abs_tol=1e-9, rel_tol=0.0):
                errs.append(f"{arm_name}: cached utility_summary[{fk}]={cv} != reconstructed {recon_u[fk]}")
        for ik in ("total_high_calls", "total_low_calls"):
            iv = cached_u.get(ik)
            if not _is_strict_int(iv) or int(iv) != int(recon_u[ik]):
                errs.append(f"{arm_name}: cached utility_summary[{ik}]={iv} != reconstructed {recon_u[ik]}")
        if not isinstance(cached_u.get("terminal_feasible"), bool) or bool(cached_u.get("terminal_feasible")) != bool(recon_u["terminal_feasible"]):
            errs.append(f"{arm_name}: cached terminal_feasible mismatch")
        best = cached_u.get("terminal_best_feas")
        if recon_u["terminal_best_feas"] is None:
            if "terminal_best_feas" not in cached_u or best is not None:
                errs.append(f"{arm_name}: cached terminal_best_feas must be null for an infeasible run")
        elif not _is_strict_finite_num(best) or not math.isclose(best, recon_u["terminal_best_feas"], abs_tol=1e-9, rel_tol=0.0):
            errs.append(f"{arm_name}: cached terminal_best_feas mismatch")
        c_steps = cached_u.get("cost_after_hf_step")
        if not _matches_numeric_array(c_steps, recon_u["cost_after_hf_step"], atol=1e-9):
            errs.append(f"{arm_name}: cached cost_after_hf_step mismatch")

    # Timing receipts (wall_sec_total, wall_sec_lowfi_fit, wall_sec_by_hf_step)
    n_hi = int(recon_u["total_high_calls"])
    n_lo = int(recon_u["total_low_calls"])
    wall_t = arm_obj.get("wall_sec_total")
    wall_lf = arm_obj.get("wall_sec_lowfi_fit")
    wall_by_hf_raw = arm_obj.get("wall_sec_by_hf_step")
    if not _is_strict_finite_num(wall_t) or float(wall_t) < 0.0:
        errs.append(f"{arm_name}: invalid wall_sec_total={wall_t!r}")
    if not _is_strict_finite_num(wall_lf) or float(wall_lf) < 0.0:
        errs.append(f"{arm_name}: invalid wall_sec_lowfi_fit={wall_lf!r}")
    elif _is_strict_finite_num(wall_t) and float(wall_lf) > float(wall_t) + 1e-6:
        errs.append(f"{arm_name}: wall_sec_lowfi_fit={wall_lf} > wall_sec_total={wall_t}")
    wall_by_hf: List[float] = []
    if not isinstance(wall_by_hf_raw, list) or len(wall_by_hf_raw) != n_hi or not all(_is_strict_finite_num(x) and float(x) >= 0.0 for x in wall_by_hf_raw):
        errs.append(f"{arm_name}: wall_sec_by_hf_step must be a list of {n_hi} non-negative finite floats")
    else:
        wall_by_hf = [float(x) for x in wall_by_hf_raw]
        for idx_w in range(1, len(wall_by_hf)):
            if wall_by_hf[idx_w] + 1e-9 < wall_by_hf[idx_w - 1]:
                errs.append(f"{arm_name}: non-monotonic wall_sec_by_hf_step at idx {idx_w}")
                break
        if _is_strict_finite_num(wall_t) and wall_by_hf[-1] > float(wall_t) + 1e-6:
            errs.append(f"{arm_name}: final wall_sec_by_hf_step={wall_by_hf[-1]} > wall_sec_total={wall_t}")

    # Arm-specific budget & exact purchase-event tuple checks
    if arm_name in ("SAAS-MAP-SCBO", "PreqBank-NullFamily0"):
        if n_lo != 0 or parsed_ev_tuples != [] or n_hi != B:
            errs.append(f"{arm_name}: expected (n_lo=0, events=[], n_hi={B}), got (n_lo={n_lo}, events={parsed_ev_tuples}, n_hi={n_hi})")
    elif arm_name in ("Layer0-Gated-CK-SAASobj", "PreqBank-Fixed600", "PreqBank-AmbientOnly600"):
        exp_hi = int(math.floor(B - 600.0 / r))
        if n_lo != 600 or parsed_ev_tuples != [(0, 0, 600, 600)] or n_hi != exp_hi:
            errs.append(f"{arm_name}: expected (n_lo=600@0..600, n_hi={exp_hi}), got (n_lo={n_lo}, n_hi={n_hi}, ev={parsed_ev_tuples})")
    elif arm_name == "PreqBank-Fixed100":
        exp_hi = int(math.floor(B - 100.0 / r))
        if n_lo != 100 or parsed_ev_tuples != [(0, 0, 100, 100)] or n_hi != exp_hi:
            errs.append(f"{arm_name}: expected (n_lo=100@0..100, n_hi={exp_hi}), got (n_lo={n_lo}, n_hi={n_hi}, ev={parsed_ev_tuples})")

    # Reconstruct Student-t5 prequential weights, exact uninterrupted Theorem B, and HF15 S15 for bank arms
    recon_s15: Optional[float] = None
    recon_committed: Optional[bool] = None
    recon_thm_b_ok: bool = True
    recon_max_regret: float = 0.0
    recon_final_non_null: Optional[List[float]] = None

    if arm_name != "PreqBank-Adaptive100to600" and arm_obj.get("hf15_purchase_record") is not None:
        errs.append(f"{arm_name}: unexpected hf15_purchase_record")
    if not arm_name.startswith("PreqBank-"):
        if arm_obj.get("theorem_b_summary") is not None:
            errs.append(f"{arm_name}: unexpected theorem_b_summary")
        for key in ("preq_expert_names", "preq_null_indices", "preq_priors", "preq_step_receipts"):
            if raw.get(key) != []:
                errs.append(f"{arm_name}: {key} must be an empty list on a non-bank arm")

    if arm_name.startswith("PreqBank-"):
        if arm_name == "PreqBank-NullFamily0":
            exp_experts, exp_priors, exp_null_idx = NULL_FAMILY_EXPERTS, NULL_FAMILY_PRIORS, NULL_FAMILY_NULL_INDICES
        elif arm_name == "PreqBank-AmbientOnly600":
            exp_experts, exp_priors, exp_null_idx = AMBIENT_BANK_EXPERTS, AMBIENT_BANK_PRIORS, AMBIENT_BANK_NULL_INDICES
        else:
            exp_experts, exp_priors, exp_null_idx = FULL_BANK_EXPERTS, FULL_BANK_PRIORS, FULL_BANK_NULL_INDICES

        if raw.get("preq_expert_names") != list(exp_experts):
            errs.append(f"{arm_name}: preq_expert_names mismatch")
        null_indices = raw.get("preq_null_indices")
        if null_indices != list(exp_null_idx) or not all(_is_strict_int(i) for i in null_indices):
            errs.append(f"{arm_name}: preq_null_indices mismatch")
        raw_pr = raw.get("preq_priors")
        if not _matches_numeric_array(raw_pr, exp_priors, atol=0.0):
            errs.append(f"{arm_name}: preq_priors mismatch")
        steps = raw.get("preq_step_receipts")
        if not isinstance(steps, list) or len(steps) != (n_hi - PREQ_BURN_IN):
            errs.append(f"{arm_name}: expected {n_hi - PREQ_BURN_IN} preq_step_receipts, got {len(steps) if isinstance(steps, list) else 'None'}")
        elif not errs:
            k_exp = len(exp_experts)
            trackers = [
                PrequentialExpertWeights(exp_experts, prior_weights=exp_priors, null_indices=exp_null_idx)
                for _ in range(m_exp)
            ]
            reconstructed_steps: List[Dict[str, Any]] = []
            prev_obs_ts = wall_by_hf[PREQ_BURN_IN - 1]
            for idx_s, row in enumerate(steps):
                t_exp = PREQ_BURN_IN + idx_s
                if not isinstance(row, dict):
                    errs.append(f"{arm_name}: preq_step_receipts[{idx_s}] must be an object")
                    break
                if (
                    not _is_strict_int(row.get("t"))
                    or int(row["t"]) != t_exp
                    or not _is_strict_int(row.get("hf_call_1based"))
                    or int(row["hf_call_1based"]) != (t_exp + 1)
                ):
                    errs.append(f"{arm_name}: preq step index mismatch at pos {idx_s}: {row.get('t')}")
                    break
                if not _is_strict_int(row.get("n_train_hf")) or int(row["n_train_hf"]) != t_exp:
                    errs.append(f"{arm_name}: preq n_train_hf mismatch at t={t_exp}: {row.get('n_train_hf')!r}")
                    break
                pv_raw = row.get("prefix_version")
                if not _is_strict_int(pv_raw):
                    errs.append(f"{arm_name}: non-int prefix_version at t={t_exp}")
                    break
                expected_mv = f"prefix_{int(pv_raw)}__hf_{t_exp}"
                if row.get("model_version") != expected_mv:
                    errs.append(f"{arm_name}: model_version={row.get('model_version')!r} != {expected_mv!r} at t={t_exp}")
                    break
                if row.get("pred_before_obs") is not True:
                    errs.append(f"{arm_name}: pred_before_obs must be True at t={t_exp}")
                    break
                p_ts = row.get("pred_ts_monotonic")
                o_ts = row.get("obs_ts_monotonic")
                if not (_is_strict_finite_num(p_ts) and _is_strict_finite_num(o_ts)):
                    errs.append(f"{arm_name}: missing/invalid pred_ts_monotonic or obs_ts_monotonic at t={t_exp}")
                    break
                p_ts_f, o_ts_f = float(p_ts), float(o_ts)
                if p_ts_f < 0.0 or p_ts_f < prev_obs_ts - 1e-9 or o_ts_f < p_ts_f:
                    errs.append(f"{arm_name}: non-causal timing at t={t_exp}: pred={p_ts_f}, obs={o_ts_f}, prev_obs={prev_obs_ts}")
                    break
                if o_ts_f != wall_by_hf[t_exp]:
                    errs.append(f"{arm_name}: obs_ts_monotonic={o_ts_f} != wall_sec_by_hf_step[{t_exp}]={wall_by_hf[t_exp]}")
                    break
                prev_obs_ts = o_ts_f

                try:
                    mu_mat = _receipt_numeric_array(row["mu"])
                    var_mat = _receipt_numeric_array(row["var_obs"])
                    lp_mat = _receipt_numeric_array(row["lp_t5"])
                    wb_mat = _receipt_numeric_array(row["weights_before"])
                    wa_mat = _receipt_numeric_array(row["weights_after"])
                except Exception as exc:
                    errs.append(f"{arm_name}: unreadable preq arrays at t={t_exp}: {exc}")
                    break
                if (
                    mu_mat.shape != (m_exp, k_exp)
                    or var_mat.shape != (m_exp, k_exp)
                    or lp_mat.shape != (m_exp, k_exp)
                    or wb_mat.shape != (m_exp, k_exp)
                    or wa_mat.shape != (m_exp, k_exp)
                ):
                    errs.append(f"{arm_name}: preq receipt shape mismatch at t={t_exp}")
                    break
                if not (
                    np.all(np.isfinite(mu_mat))
                    and np.all(np.isfinite(var_mat))
                    and np.all(var_mat > 0.0)
                    and np.all(np.isfinite(lp_mat))
                    and np.all(np.isfinite(wb_mat))
                    and np.all(np.isfinite(wa_mat))
                ):
                    errs.append(f"{arm_name}: non-finite or non-positive preq arrays at t={t_exp}")
                    break
                step_lp_re: List[List[float]] = []
                for j_pos, orig_j in enumerate(exp_cons):
                    if not np.allclose(wb_mat[j_pos], trackers[j_pos].weights, atol=1e-9, rtol=1e-9):
                        errs.append(f"{arm_name}: forged/drifted weights_before at t={t_exp}, c{orig_j}")
                    lp_re = student_t_log_predictive_density(
                        np.full(k_exp, float(G_hi[t_exp, orig_j]), dtype=np.float64),
                        mu_mat[j_pos],
                        var_mat[j_pos],
                        df=PREQ_DF,
                    )
                    if not np.allclose(lp_re, lp_mat[j_pos], atol=1e-10, rtol=1e-10):
                        errs.append(f"{arm_name}: forged/mismatched lp_t5 at t={t_exp}, c{orig_j}")
                    w_after_re, _ = trackers[j_pos].update(lp_re)
                    if not np.allclose(wa_mat[j_pos], w_after_re, atol=1e-9, rtol=1e-9):
                        errs.append(f"{arm_name}: forged/drifted weights_after at t={t_exp}, c{orig_j}")
                    step_lp_re.append(lp_re.tolist())
                reconstructed_steps.append({"t": int(t_exp), "lp_t5": step_lp_re})

            if not errs:
                bound_nm = float(math.log(1.0 / trackers[0].null_prior_mass))
                regrets = [float((-tr_j.cum_mixture_loglik) - (-tr_j.cum_null_mixture_loglik)) for tr_j in trackers]
                recon_max_regret = float(max(regrets))
                recon_thm_b_ok = all(reg <= bound_nm + 1e-9 for reg in regrets)
                recon_final_non_null = [float(tr_j.non_null_mass) for tr_j in trackers]
                if not recon_thm_b_ok:
                    errs.append(f"{arm_name}: reconstructed Theorem B FAILED: max_regret={recon_max_regret} > bound={bound_nm}")
                cached_tb = arm_obj.get("theorem_b_summary")
                if not isinstance(cached_tb, dict):
                    errs.append(f"{arm_name}: missing theorem_b_summary")
                else:
                    if cached_tb.get("expert_names") != list(exp_experts):
                        errs.append(f"{arm_name}: cached theorem_b_summary expert_names mismatch")
                    tb_indices = cached_tb.get("null_indices")
                    if tb_indices != list(exp_null_idx) or not all(_is_strict_int(i) for i in tb_indices):
                        errs.append(f"{arm_name}: cached theorem_b_summary null_indices mismatch")
                    if not _matches_numeric_array(cached_tb.get("priors"), exp_priors, atol=0.0):
                        errs.append(f"{arm_name}: cached theorem_b_summary priors mismatch")
                    if cached_tb.get("all_hold") is not recon_thm_b_ok:
                        errs.append(f"{arm_name}: cached theorem_b_summary all_hold mismatch")
                    for field, expected, atol in (
                        ("null_prior_mass", trackers[0].null_prior_mass, 1e-15),
                        ("per_con_bound_null_mix", bound_nm, 1e-15),
                        ("sum_bound_null_mix", m_exp * bound_nm, 1e-15),
                        ("sum_regret_vs_null_mix", sum(regrets), 1e-9),
                    ):
                        value = cached_tb.get(field)
                        if not _is_strict_finite_num(value) or not math.isclose(value, expected, abs_tol=atol, rel_tol=0.0):
                            errs.append(f"{arm_name}: cached theorem_b_summary {field} mismatch")
                    for field, expected in (
                        ("per_con_regret_vs_null_mix", regrets),
                        ("final_weights", [tr.weights for tr in trackers]),
                        ("final_non_null_mass", recon_final_non_null),
                    ):
                        if not _matches_numeric_array(cached_tb.get(field), expected, atol=1e-9):
                            errs.append(f"{arm_name}: cached theorem_b_summary {field} mismatch")

                # Verify non-adaptive bank prefix_version chronology
                if arm_name != "PreqBank-Adaptive100to600":
                    exp_const_pv = 0 if arm_name == "PreqBank-NullFamily0" else (100 if arm_name == "PreqBank-Fixed100" else 600)
                    for row in steps:
                        if int(row.get("prefix_version", -1)) != exp_const_pv:
                            errs.append(f"{arm_name}: prefix_version={row.get('prefix_version')} != {exp_const_pv} at t={row['t']}")
                            break

                # Verify Adaptive HF15 S15 STRICTLY from freshly recomputed `lp_re` (NEVER cached `lp_t5`!)
                if arm_name == "PreqBank-Adaptive100to600":
                    recon_s15, recon_per_con_dll = compute_hf15_s15_from_receipts(reconstructed_steps, exp_experts, m_exp)
                    submitted_s15, _ = compute_hf15_s15_from_receipts(steps, exp_experts, m_exp)
                    recon_committed = bool(recon_s15 >= HF15_COMMIT_THRESHOLD)
                    if bool(submitted_s15 >= HF15_COMMIT_THRESHOLD) != recon_committed:
                        errs.append(
                            f"{arm_name}: submitted lp_t5 S15={submitted_s15:.12f} disagrees with freshly "
                            f"recomputed S15={recon_s15:.12f} across commit threshold {HF15_COMMIT_THRESHOLD}"
                        )
                    cached_hf15 = arm_obj.get("hf15_purchase_record")
                    if not isinstance(cached_hf15, dict):
                        errs.append(f"{arm_name}: missing hf15_purchase_record")
                    else:
                        checkpoint = cached_hf15.get("checkpoint_hf_call")
                        if not _is_strict_int(checkpoint) or checkpoint != HF15_CHECKPOINT:
                            errs.append(f"{arm_name}: cached checkpoint_hf_call mismatch")
                        threshold = cached_hf15.get("threshold")
                        if not _is_strict_finite_num(threshold) or not math.isclose(threshold, HF15_COMMIT_THRESHOLD, rel_tol=0.0, abs_tol=1e-15):
                            errs.append(f"{arm_name}: cached threshold mismatch")
                        if not _matches_numeric_array(cached_hf15.get("per_con_dll"), recon_per_con_dll, atol=1e-10, rtol=1e-10):
                            errs.append(f"{arm_name}: cached per_con_dll mismatch")
                        c_s15 = cached_hf15.get("S15")
                        if not _is_strict_finite_num(c_s15) or not math.isclose(float(c_s15), recon_s15, abs_tol=1e-10, rel_tol=1e-10):
                            errs.append(f"{arm_name}: cached S15={c_s15} != freshly reconstructed {recon_s15}")
                        elif bool(float(c_s15) >= HF15_COMMIT_THRESHOLD) != recon_committed:
                            errs.append(f"{arm_name}: cached S15={c_s15} flips threshold vs freshly reconstructed {recon_s15}")
                        if not isinstance(cached_hf15.get("committed"), bool) or bool(cached_hf15.get("committed")) != recon_committed:
                            errs.append(f"{arm_name}: cached committed != reconstructed {recon_committed}")
                        if cached_hf15.get("post_commit_reset") is not False:
                            errs.append(f"{arm_name}: post_commit_reset must be False")
                    if recon_committed:
                        exp_hi = int(math.floor(B - 600.0 / r))
                        if n_lo != 600 or parsed_ev_tuples != [(0, 0, 100, 100), (HF15_CHECKPOINT, 100, 600, 500)] or n_hi != exp_hi:
                            errs.append(
                                f"{arm_name}: committed run expected (n_lo=600, events=[(0,0,100,100),(15,100,600,500)], n_hi={exp_hi}), "
                                f"got (n_lo={n_lo}, events={parsed_ev_tuples}, n_hi={n_hi})"
                            )
                        for row in steps:
                            t_r = int(row["t"])
                            exp_pv = 100 if t_r < HF15_CHECKPOINT else 600
                            if int(row.get("prefix_version", -1)) != exp_pv:
                                errs.append(f"{arm_name}: committed prefix_version mismatch at t={t_r}: expected {exp_pv}, got {row.get('prefix_version')}")
                                break
                    else:
                        exp_hi = int(math.floor(B - 100.0 / r))
                        if n_lo != 100 or parsed_ev_tuples != [(0, 0, 100, 100)] or n_hi != exp_hi:
                            errs.append(
                                f"{arm_name}: stopped run expected (n_lo=100, events=[(0,0,100,100)], n_hi={exp_hi}), "
                                f"got (n_lo={n_lo}, events={parsed_ev_tuples}, n_hi={n_hi})"
                            )
                        for row in steps:
                            if int(row.get("prefix_version", -1)) != 100:
                                errs.append(f"{arm_name}: stopped prefix_version must be 100 at t={row['t']}")
                                break

    if errs:
        return None, errs
    return {
        "arm_name": arm_name,
        "A": float(recon_u["A"]),
        "terminal_utility": float(recon_u["terminal_utility"]),
        "terminal_feasible": bool(recon_u["terminal_feasible"]),
        "terminal_best_feas": recon_u["terminal_best_feas"],
        "terminal_penalized_score": float(recon_u["terminal_penalized_score"]),
        "cost_to_first_feas_censored": float(recon_u["cost_to_first_feas_censored"]),
        "total_high_calls": int(recon_u["total_high_calls"]),
        "total_low_calls": int(recon_u["total_low_calls"]),
        "total_low_cost": float(recon_u["total_low_cost"]),
        "total_cost_spent": float(recon_u["total_cost_spent"]),
        "wall_sec_total": float(wall_t),
        "wall_sec_lowfi_fit": float(wall_lf),
        "wall_sec_by_hf_step": wall_by_hf,
        "hf15_S15": recon_s15,
        "hf15_committed": recon_committed,
        "theorem_b_ok": bool(recon_thm_b_ok),
        "theorem_b_max_regret": float(recon_max_regret),
        "final_non_null_mass": recon_final_non_null,
    }, []


def _verify_shard_cross_arm_invariants(
    arms_dict: Dict[str, Any],
    seed_arm_map: Dict[str, Dict[str, Any]],
    *,
    n_init: int,
) -> List[str]:
    """Verify paired cross-arm invariants within a shard: common initial observations & Adaptive==Fixed100 parity."""
    errs: List[str] = []
    ref_raw = arms_dict["SAAS-MAP-SCBO"]["raw_receipt"]
    X0_ref = np.asarray(ref_raw["X_hi"], dtype=np.float64)[:n_init]
    f0_ref = np.asarray(ref_raw["f_hi"], dtype=np.float64)[:n_init]
    G0_ref = np.asarray(ref_raw["G_hi"], dtype=np.float64)[:n_init]

    for arm_name in STAGE_P_ARMS:
        raw = arms_dict[arm_name]["raw_receipt"]
        X_a = np.asarray(raw["X_hi"], dtype=np.float64)
        f_a = np.asarray(raw["f_hi"], dtype=np.float64)
        G_a = np.asarray(raw["G_hi"], dtype=np.float64)
        if not np.array_equal(X_a[:n_init], X0_ref):
            errs.append(f"cross-arm X_init mismatch between SAAS-MAP-SCBO and {arm_name}")
        if not np.array_equal(f_a[:n_init], f0_ref):
            errs.append(f"cross-arm initial f_hi[:{n_init}] mismatch between SAAS-MAP-SCBO and {arm_name}")
        if not np.array_equal(G_a[:n_init], G0_ref):
            errs.append(f"cross-arm initial G_hi[:{n_init}] mismatch between SAAS-MAP-SCBO and {arm_name}")
        if not np.array_equal(G_a[:n_init] <= 0.0, G0_ref <= 0.0):
            errs.append(f"cross-arm initial feasibility mismatch between SAAS-MAP-SCBO and {arm_name}")

    # Exact paired Adaptive == Fixed100 equality through HF15 (all runs) and full run (stopped runs)!
    ad_obj = arms_dict["PreqBank-Adaptive100to600"]
    fx_obj = arms_dict["PreqBank-Fixed100"]
    ad_raw = ad_obj["raw_receipt"]
    fx_raw = fx_obj["raw_receipt"]
    ad_X = np.asarray(ad_raw["X_hi"], dtype=np.float64)
    fx_X = np.asarray(fx_raw["X_hi"], dtype=np.float64)
    ad_f = np.asarray(ad_raw["f_hi"], dtype=np.float64)
    fx_f = np.asarray(fx_raw["f_hi"], dtype=np.float64)
    ad_G = np.asarray(ad_raw["G_hi"], dtype=np.float64)
    fx_G = np.asarray(fx_raw["G_hi"], dtype=np.float64)
    ad_steps = ad_raw["preq_step_receipts"]
    fx_steps = fx_raw["preq_step_receipts"]

    if ad_obj.get("lowfi_x_sha_prefix100") != fx_obj.get("lowfi_x_sha_prefix100"):
        errs.append("Adaptive vs Fixed100 lowfi_x_sha_prefix100 mismatch")
    if ad_obj.get("lowfi_g_exp_sha_prefix100") != fx_obj.get("lowfi_g_exp_sha_prefix100"):
        errs.append("Adaptive vs Fixed100 lowfi_g_exp_sha_prefix100 mismatch")

    adaptive = seed_arm_map["PreqBank-Adaptive100to600"]
    fixed = seed_arm_map["PreqBank-Fixed100"]

    # All 600-prefix arms (and committed Adaptive) MUST share identical paid-prefix600 source digests!
    fx600_obj = arms_dict["PreqBank-Fixed600"]
    prefix600_arms = ["Layer0-Gated-CK-SAASobj", "PreqBank-AmbientOnly600"]
    if adaptive["hf15_committed"]:
        prefix600_arms.append("PreqBank-Adaptive100to600")
    for arm600 in prefix600_arms:
        a600 = arms_dict[arm600]
        if a600.get("lowfi_x_sha") != fx600_obj.get("lowfi_x_sha") or a600.get("lowfi_g_exp_sha") != fx600_obj.get("lowfi_g_exp_sha"):
            errs.append(f"{arm600} vs PreqBank-Fixed600 prefix600 lowfi digest mismatch")

    if adaptive["hf15_committed"]:
        paired_hf = slice(HF15_CHECKPOINT)
        paired_steps = HF15_CHECKPOINT - PREQ_BURN_IN
    else:
        paired_hf = slice(None)
        paired_steps = len(ad_steps)
        if ad_obj.get("lowfi_x_sha") != fx_obj.get("lowfi_x_sha") or ad_obj.get("lowfi_g_exp_sha") != fx_obj.get("lowfi_g_exp_sha"):
            errs.append("Stopped Adaptive vs Fixed100 lowfi digest mismatch")
        for endpoint in ("A", "terminal_penalized_score"):
            if adaptive[endpoint] != fixed[endpoint]:
                errs.append(f"Stopped Adaptive vs Fixed100 reconstructed {endpoint} mismatch")
        if len(ad_steps) != len(fx_steps):
            errs.append("Stopped Adaptive vs Fixed100 preq_step_receipts length mismatch")

    for key, ad_values, fx_values in (("X_hi", ad_X, fx_X), ("f_hi", ad_f, fx_f), ("G_hi", ad_G, fx_G)):
        if not np.array_equal(ad_values[paired_hf], fx_values[paired_hf]):
            errs.append(f"Adaptive vs Fixed100 paired {key} mismatch")
    if not np.array_equal(ad_G[paired_hf] <= 0.0, fx_G[paired_hf] <= 0.0):
        errs.append("Adaptive vs Fixed100 paired feasibility mismatch")
    for idx_s, (ad_step, fx_step) in enumerate(zip(ad_steps[:paired_steps], fx_steps[:paired_steps])):
        for key in ("mu", "var_obs", "lp_t5", "weights_before", "weights_after"):
            if not np.array_equal(
                np.asarray(ad_step[key], dtype=np.float64),
                np.asarray(fx_step[key], dtype=np.float64),
            ):
                errs.append(f"Adaptive vs Fixed100 {key} mismatch at step idx {idx_s}")
                break

    return errs


def _paired_bootstrap_ci(
    diffs: np.ndarray,
    boot_indices: np.ndarray,
) -> Dict[str, float]:
    """Exact paired percentile bootstrap using shared resample index matrix (method='linear', 0.025/0.975)."""
    arr = np.asarray(diffs, dtype=np.float64).ravel()
    if len(arr) == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Invalid non-finite or empty diff array for bootstrap")
    with np.errstate(over="ignore", invalid="ignore"):
        boot_means = np.mean(arr[boot_indices], axis=1)
        q_lo, q_hi = np.quantile(boot_means, [0.025, 0.975], method="linear")
        mean_v = float(np.mean(arr))
        med_v = float(np.median(arr))
        std_v = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return {
        "mean": mean_v,
        "median": med_v,
        "std": std_v,
        "ci95_low": float(q_lo),
        "ci95_high": float(q_hi),
        "n_pos": int(np.sum(arr > 0.0)),
        "n_zero": int(np.sum(arr == 0.0)),
        "n_neg": int(np.sum(arr < 0.0)),
        "n": int(len(arr)),
    }


def _inspect_stage_p_shards(
    shards_dir: Path, manifest: Dict[str, Any]
) -> Tuple[Dict[Tuple[str, str], Dict[int, Dict[str, Dict[str, Any]]]], int, List[str]]:
    violations: List[str] = []
    exp_run_id = manifest["run_id"]
    exp_code_sha = manifest["code_sha256"]
    exp_spec_sha = manifest["spec_sha256"]
    exp_jobs_sha = manifest["jobs_sha256"]
    # 2. Load & strictly validate all 80 shards (every *.json file in shards_dir!)
    files = sorted(shards_dir.glob("*.json"))
    expected_keys = {(d, r, int(s)) for (d, r) in STAGE_P_CELLS for s in STAGE_P_SEEDS}
    seen_keys: set[Tuple[str, str, int]] = set()
    verified_rows: Dict[Tuple[str, str], Dict[int, Dict[str, Dict[str, Any]]]] = {c: {} for c in STAGE_P_CELLS}

    for fp in files:
        try:
            obj = _load_strict_json_object(fp)
        except Exception as exc:
            violations.append(f"Malformed/corrupt shard JSON {fp.name}: {exc}")
            continue
        if not _is_strict_int(obj.get("schema_version")) or int(obj["schema_version"]) != STAGE_P_SCHEMA_VERSION:
            violations.append(f"{fp.name}: schema_version={obj.get('schema_version')} != {STAGE_P_SCHEMA_VERSION}")
            continue
        if obj.get("run_id") != exp_run_id:
            violations.append(f"{fp.name}: run_id={obj.get('run_id')!r} != manifest {exp_run_id!r}")
            continue
        dom, reg = obj.get("domain"), obj.get("regime")
        seed = obj.get("seed")
        if not isinstance(dom, str) or not isinstance(reg, str) or not _is_strict_int(seed):
            violations.append(f"{fp.name}: invalid domain/regime/seed ({dom!r}, {reg!r}, {seed!r})")
            continue
        k = (dom, reg, int(seed))
        if k not in expected_keys:
            violations.append(f"{fp.name}: unexpected shard key {k!r}")
            continue
        if k in seen_keys:
            violations.append(f"{fp.name}: duplicate shard key {k!r}")
            continue
        seen_keys.add(k)
        if obj.get("code_sha256") != exp_code_sha or obj.get("spec_sha256") != exp_spec_sha or obj.get("jobs_sha256") != exp_jobs_sha:
            violations.append(f"{fp.name}: code/spec/jobs SHA mismatch vs manifest")
            continue
        if not _is_strict_finite_num(obj.get("wall_sec_shard")) or float(obj["wall_sec_shard"]) < 0.0:
            violations.append(f"{fp.name}: invalid wall_sec_shard={obj.get('wall_sec_shard')!r}")
            continue
        spec = STAGE_P_CELL_SPECS[(dom, reg)]
        if not _matches_frozen_value(obj.get("cell_spec"), spec):
            violations.append(f"{fp.name}: cell_spec mismatch")
            continue
        arms_dict = obj.get("arms")
        if not isinstance(arms_dict, dict) or set(arms_dict.keys()) != set(STAGE_P_ARMS):
            violations.append(f"{fp.name}: missing/extra arms")
            continue

        seed_arm_map: Dict[str, Dict[str, Any]] = {}
        shard_ok = True
        for arm_name in STAGE_P_ARMS:
            v_rec, arm_errs = _reconstruct_and_verify_arm_receipt(
                arm_name,
                arms_dict[arm_name],
                spec,
                seed=int(seed),
                n_init=int(manifest["n_init"]),
            )
            if arm_errs or v_rec is None:
                violations.extend([f"{fp.name}::{e}" for e in arm_errs])
                shard_ok = False
            else:
                seed_arm_map[arm_name] = v_rec
        if shard_ok:
            cross_errs = _verify_shard_cross_arm_invariants(
                arms_dict, seed_arm_map, n_init=int(manifest["n_init"])
            )
            if cross_errs:
                violations.extend([f"{fp.name}::{e}" for e in cross_errs])
                shard_ok = False
        if shard_ok:
            verified_rows[(dom, reg)][int(seed)] = seed_arm_map

    missing = sorted(expected_keys - seen_keys)
    if missing:
        violations.append(f"Missing {len(missing)}/{len(expected_keys)} shards (first 5: {missing[:5]})")

    return verified_rows, len(seen_keys), violations


def aggregate_stage_p(
    shards_dir: Path,
    approved_manifest_path: Path,
    *,
    verify_live_digests: bool = True,
    repo_root: Path = P3_ROOT,
    n_bootstrap: int = BOOTSTRAP_N_RESAMPLES,
) -> Dict[str, Any]:
    """Fail-closed authoritative Stage P aggregator reconstructing all metrics purely from raw receipts."""
    if not verify_live_digests:
        return {
            "verdict": "INVALID_COHORT",
            "cohort_complete": False,
            "violations": ["Production aggregation forbids verify_live_digests=False"],
        }
    if not _is_strict_int(n_bootstrap) or int(n_bootstrap) != BOOTSTRAP_N_RESAMPLES:
        return {
            "verdict": "INVALID_COHORT",
            "cohort_complete": False,
            "violations": [
                f"Production aggregation requires exact frozen n_bootstrap={BOOTSTRAP_N_RESAMPLES}, got {n_bootstrap!r}"
            ],
        }
    if not approved_manifest_path.exists():
        return {"verdict": "INVALID_COHORT", "cohort_complete": False, "violations": [f"Missing manifest: {approved_manifest_path}"]}
    if not shards_dir.exists() or not shards_dir.is_dir():
        return {"verdict": "INVALID_COHORT", "cohort_complete": False, "violations": [f"Missing shards_dir: {shards_dir}"]}

    # Untrusted manifest and receipt data must produce a cohort verdict on any inspection failure.
    try:
        manifest = _load_strict_json_object(approved_manifest_path)
        violations = validate_stage_p_manifest(manifest, repo_root)
        if violations:
            return {"verdict": "INVALID_COHORT", "cohort_complete": False, "violations": violations}
        verified_rows, n_shards_loaded, violations = _inspect_stage_p_shards(shards_dir, manifest)
    except Exception as exc:
        return {
            "verdict": "INVALID_COHORT",
            "cohort_complete": False,
            "violations": [f"Malformed Stage P input ({type(exc).__name__}): {exc}"],
        }

    if violations:
        return {
            "verdict": "INVALID_COHORT",
            "cohort_complete": False,
            "n_shards_loaded": n_shards_loaded,
            "expected_total_shards": manifest["expected_total_shards"],
            "violations": violations[:50],
            "total_violations": len(violations),
        }

    # 3. Exact paired percentile bootstrap (PCG64(20261205), shared index matrix across all arms/contrasts!)
    n_seeds = len(STAGE_P_SEEDS)
    boot_rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    boot_idx = boot_rng.integers(0, n_seeds, size=(int(BOOTSTRAP_N_RESAMPLES), n_seeds))

    cells_summary: Dict[str, Any] = {}
    all_theorem_b_ok = True

    for cell in STAGE_P_CELLS:
        dom, reg = cell
        cell_key = f"{dom}/{reg}"
        spec = STAGE_P_CELL_SPECS[cell]
        ordered_seeds = list(STAGE_P_SEEDS)
        per_arm_summary: Dict[str, Any] = {}
        arm_arrays: Dict[str, Dict[str, np.ndarray]] = {}

        for arm_name in STAGE_P_ARMS:
            recs = [verified_rows[cell][s][arm_name] for s in ordered_seeds]
            A_vec = np.array([r["A"] for r in recs], dtype=np.float64)
            pen_vec = np.array([r["terminal_penalized_score"] for r in recs], dtype=np.float64)
            feas_vec = np.array([1.0 if r["terminal_feasible"] else 0.0 for r in recs], dtype=np.float64)
            cfirst_vec = np.array([r["cost_to_first_feas_censored"] for r in recs], dtype=np.float64)
            low_vec = np.array([float(r["total_low_calls"]) for r in recs], dtype=np.float64)
            low_cost_vec = np.array([float(r["total_low_cost"]) for r in recs], dtype=np.float64)
            wall_vec = np.array([r["wall_sec_total"] for r in recs], dtype=np.float64)
            wall_lf_vec = np.array([r["wall_sec_lowfi_fit"] for r in recs], dtype=np.float64)
            min_hi_len = min(len(r["wall_sec_by_hf_step"]) for r in recs)
            prefix_wall_mat = np.array([r["wall_sec_by_hf_step"][:min_hi_len] for r in recs], dtype=np.float64)
            if not all(r["theorem_b_ok"] for r in recs):
                all_theorem_b_ok = False
            arm_arrays[arm_name] = {
                "A": A_vec,
                "pen": pen_vec,
                "feas": feas_vec,
                "cfirst": cfirst_vec,
                "low": low_vec,
            }
            with np.errstate(over="ignore", invalid="ignore"):
                entry: Dict[str, Any] = {
                    "A_mean": float(np.mean(A_vec)),
                    "A_std": float(np.std(A_vec, ddof=1)),
                    "A_median": float(np.median(A_vec)),
                    "terminal_penalized_mean": float(np.mean(pen_vec)),
                    "terminal_feasible_rate": float(np.mean(feas_vec)),
                    "terminal_feasible_count": int(np.sum(feas_vec)),
                    "cost_to_first_feas_mean": float(np.mean(cfirst_vec)),
                    "mean_low_calls": float(np.mean(low_vec)),
                    "mean_low_cost": float(np.mean(low_cost_vec)),
                    "mean_high_calls": float(np.mean([r["total_high_calls"] for r in recs])),
                    "wall_sec_mean": float(np.mean(wall_vec)),
                    "wall_sec_lowfi_fit_mean": float(np.mean(wall_lf_vec)),
                    "prefix_wall_sec_hf15_mean": float(np.mean(prefix_wall_mat[:, HF15_CHECKPOINT - 1])) if min_hi_len >= HF15_CHECKPOINT else float(np.mean(prefix_wall_mat[:, -1])),
                    "prefix_wall_sec_by_hf_step_mean": np.mean(prefix_wall_mat, axis=0).tolist(),
                    "theorem_b_all_hold": all(r["theorem_b_ok"] for r in recs),
                    "theorem_b_max_regret": float(max(r["theorem_b_max_regret"] for r in recs)),
                }
            if arm_name == "PreqBank-Adaptive100to600":
                entry["commit_rate"] = float(np.mean([1.0 if r["hf15_committed"] else 0.0 for r in recs]))
                entry["commit_count"] = int(sum(1 for r in recs if r["hf15_committed"]))
                entry["hf15_S15_per_seed"] = [float(r["hf15_S15"]) for r in recs]
                entry["hf15_committed_per_seed"] = [bool(r["hf15_committed"]) for r in recs]
            per_arm_summary[arm_name] = entry

        # Paired contrasts (Adaptive vs every baseline, plus secondary Fixed600 vs AmbientOnly600)
        prim = "PreqBank-Adaptive100to600"
        contrasts_A: Dict[str, Any] = {}
        contrasts_term_pen: Dict[str, Any] = {}
        feas_discordance: Dict[str, Any] = {}
        for ctrl in ("SAAS-MAP-SCBO", "PreqBank-NullFamily0", "Layer0-Gated-CK-SAASobj", "PreqBank-Fixed100", "PreqBank-Fixed600", "PreqBank-AmbientOnly600"):
            contrasts_A[f"{prim}_minus_{ctrl}"] = _paired_bootstrap_ci(
                arm_arrays[prim]["A"] - arm_arrays[ctrl]["A"], boot_idx
            )
            # Terminal penalized score (lower is better -> baseline - adaptive > 0 means adaptive is better!)
            contrasts_term_pen[f"{ctrl}_minus_{prim}"] = _paired_bootstrap_ci(
                arm_arrays[ctrl]["pen"] - arm_arrays[prim]["pen"], boot_idx
            )
            p_f = arm_arrays[prim]["feas"] > 0.5
            c_f = arm_arrays[ctrl]["feas"] > 0.5
            feas_discordance[f"{prim}_vs_{ctrl}"] = {
                "both_feas": int(np.sum(p_f & c_f)),
                "only_adaptive_feas": int(np.sum(p_f & (~c_f))),
                "only_control_feas": int(np.sum((~p_f) & c_f)),
                "neither_feas": int(np.sum((~p_f) & (~c_f))),
            }
        # Secondary matched bank-composition contrast (cannot rescue primary candidate)
        contrasts_A["SECONDARY_Fixed600_minus_AmbientOnly600"] = _paired_bootstrap_ci(
            arm_arrays["PreqBank-Fixed600"]["A"] - arm_arrays["PreqBank-AmbientOnly600"]["A"], boot_idx
        )

        cells_summary[cell_key] = {
            "cell_spec": spec,
            "n_seeds": n_seeds,
            "seeds": ordered_seeds,
            "arms": per_arm_summary,
            "paired_contrasts_A": contrasts_A,
            "paired_contrasts_terminal_pen_gain": contrasts_term_pen,
            "feasibility_discordance": feas_discordance,
        }

    # 4. Evaluate Exact 5 Conjunctive Promotion Gates (Sole Primary Candidate: PreqBank-Adaptive100to600)
    sn_r1 = cells_summary["StochNet60D_MF/R1_LowRep4"]
    sn_r3 = cells_summary["StochNet60D_MF/R3_MismatchedDist"]
    rg_r3 = cells_summary["RotatedRing50D/R3_Garbage"]

    # Gate 1: Operational gain on StochNet R1 vs SAAS, NullFamily0, Layer0-SAASobj
    g1_checks = {}
    for ctrl in ("SAAS-MAP-SCBO", "PreqBank-NullFamily0", "Layer0-Gated-CK-SAASobj"):
        st = sn_r1["paired_contrasts_A"][f"PreqBank-Adaptive100to600_minus_{ctrl}"]
        g1_checks[ctrl] = bool(st["mean"] >= 0.02 and st["ci95_low"] > 0.0)
    gate_operational = all(g1_checks.values())

    # Gate 2: R3 non-inferiority on BOTH R3 cells vs BOTH SAAS and NullFamily0 (LCB > -0.03)
    g2_checks = {}
    for ck, csum in (("RotatedRing50D/R3_Garbage", rg_r3), ("StochNet60D_MF/R3_MismatchedDist", sn_r3)):
        for ctrl in ("SAAS-MAP-SCBO", "PreqBank-NullFamily0"):
            st = csum["paired_contrasts_A"][f"PreqBank-Adaptive100to600_minus_{ctrl}"]
            g2_checks[f"{ck}__vs_{ctrl}"] = bool(st["ci95_low"] > -0.03)
    gate_r3_ni = all(g2_checks.values())

    # Gate 3: Value of buying more on StochNet R1 (vs Fixed100 LCB > 0, vs Fixed600 LCB > -0.02)
    st_vs100 = sn_r1["paired_contrasts_A"]["PreqBank-Adaptive100to600_minus_PreqBank-Fixed100"]
    st_vs600 = sn_r1["paired_contrasts_A"]["PreqBank-Adaptive100to600_minus_PreqBank-Fixed600"]
    g3_checks = {
        "vs_Fixed100_lcb_gt_0": bool(st_vs100["ci95_low"] > 0.0),
        "vs_Fixed600_lcb_gt_neg002": bool(st_vs600["ci95_low"] > -0.02),
    }
    gate_purchase_useful = all(g3_checks.values())

    # Gate 4: Rejected-source expenditure on EACH R3 cell (vs Fixed100 LCB > -0.02 AND mean_low <= 150)
    g4_checks = {}
    for ck, csum in (("RotatedRing50D/R3_Garbage", rg_r3), ("StochNet60D_MF/R3_MismatchedDist", sn_r3)):
        st_100 = csum["paired_contrasts_A"]["PreqBank-Adaptive100to600_minus_PreqBank-Fixed100"]
        ml = float(csum["arms"]["PreqBank-Adaptive100to600"]["mean_low_calls"])
        g4_checks[f"{ck}__vs_Fixed100_lcb_gt_neg002"] = bool(st_100["ci95_low"] > -0.02)
        g4_checks[f"{ck}__mean_low_le_150"] = bool(ml <= 150.0)
    gate_purchase_r3 = all(g4_checks.values())

    # Gate 5: Terminal penalized-objective safeguard on StochNet R1 and BOTH R3 cells vs SAAS & NullFamily0
    g5_checks = {}
    for ck, csum, margin in (
        ("StochNet60D_MF/R1_LowRep4", sn_r1, 5.0),
        ("StochNet60D_MF/R3_MismatchedDist", sn_r3, 5.0),
        ("RotatedRing50D/R3_Garbage", rg_r3, 0.45),
    ):
        for ctrl in ("SAAS-MAP-SCBO", "PreqBank-NullFamily0"):
            st = csum["paired_contrasts_terminal_pen_gain"][f"{ctrl}_minus_PreqBank-Adaptive100to600"]
            g5_checks[f"{ck}__vs_{ctrl}"] = bool(st["ci95_low"] > -margin)
    gate_terminal = all(g5_checks.values())

    all_gates_pass = bool(
        all_theorem_b_ok
        and gate_operational
        and gate_r3_ni
        and gate_purchase_useful
        and gate_purchase_r3
        and gate_terminal
    )
    verdict = "STAGE_P_PASS_PROMOTE_PHASE1" if all_gates_pass else "STAGE_P_KILL_OR_INCONCLUSIVE"

    summary_out = {
        "schema_version": STAGE_P_SCHEMA_VERSION,
        "run_id": manifest["run_id"],
        "verdict": verdict,
        "cohort_complete": True,
        "n_shards_loaded": n_shards_loaded,
        "expected_total_shards": manifest["expected_total_shards"],
        "all_theorem_b_inequalities_hold": all_theorem_b_ok,
        "manifest_code_sha256": manifest["code_sha256"],
        "manifest_spec_sha256": manifest["spec_sha256"],
        "manifest_jobs_sha256": manifest["jobs_sha256"],
        "bootstrap": {
            "n_resamples": int(BOOTSTRAP_N_RESAMPLES),
            "seed": int(BOOTSTRAP_SEED),
            "quantiles": [0.025, 0.975],
            "method": "linear",
        },
        "promotion_gates": {
            "primary_candidate": "PreqBank-Adaptive100to600",
            "G1_operational_stochnet_r1": {"pass": gate_operational, "checks": g1_checks},
            "G2_R3_noninferiority": {"pass": gate_r3_ni, "checks": g2_checks},
            "G3_purchase_useful_stochnet_r1": {"pass": gate_purchase_useful, "checks": g3_checks},
            "G4_purchase_R3_expenditure": {"pass": gate_purchase_r3, "checks": g4_checks},
            "G5_terminal_penalized_safeguard": {"pass": gate_terminal, "checks": g5_checks},
        },
        "cells": cells_summary,
    }
    nonfin_out = _find_nonfinite_recursive(summary_out)
    if nonfin_out:
        return {
            "verdict": "INVALID_COHORT",
            "cohort_complete": False,
            "n_shards_loaded": n_shards_loaded,
            "expected_total_shards": manifest["expected_total_shards"],
            "violations": [f"Non-finite aggregate summary: {e}" for e in nonfin_out[:20]],
            "total_violations": len(nonfin_out),
        }
    return summary_out


def _exec_shard(payload: Tuple[str, str, int, str, str, str, str, str]) -> str:
    dom, reg, seed, out_dir_s, run_id, code_sha, spec_sha, jobs_sha = payload
    out_dir = Path(out_dir_s)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"stage_p__{dom}__{reg}__s{seed:02d}.json"
    if out_p.exists():
        raise FileExistsError(f"Refusing to overwrite already-completed shard: {out_p}")
    res = run_stage_p_shard(
        dom,
        reg,
        seed,
        run_id=run_id,
        code_sha256=code_sha,
        spec_sha256=spec_sha,
        jobs_sha256=jobs_sha,
    )
    _write_json_exclusive(out_p, json.dumps(res, allow_nan=False))
    ad = res["arms"]["PreqBank-Adaptive100to600"]["utility_summary"]
    cm = res["arms"]["PreqBank-Adaptive100to600"]["hf15_purchase_record"]["committed"]
    return (
        f"[STAGE-P DONE] {dom}/{reg}/s{seed:02d} wall={res['wall_sec_shard']:.1f}s "
        f"Adapt(A={ad['A']:.3f},commit={cm},nlo={ad['total_low_calls']})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper 3 Phase 0v2 Stage P 80-Shard Pilot Runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rng = sub.add_parser("run-range")
    p_rng.add_argument("--jobs-file", required=True)
    p_rng.add_argument("--manifest", required=True)
    p_rng.add_argument("--start", type=int, required=True)
    p_rng.add_argument("--end", type=int, required=True)
    p_rng.add_argument("--workers", type=int, default=1)
    p_rng.add_argument("--out-dir", required=True)

    p_agg = sub.add_parser("aggregate")
    p_agg.add_argument("--shards-dir", required=True)
    p_agg.add_argument("--manifest", required=True)
    p_agg.add_argument("--out-json", required=True)

    args = parser.parse_args()
    if args.cmd == "run-range":
        manifest_path = Path(args.manifest)
        manifest = _load_strict_json_object(manifest_path)
        violations = validate_stage_p_manifest(manifest, P3_ROOT)
        # The dispatcher seals the manifest in the exclusively claimed run directory.
        if manifest.get("run_id") != manifest_path.resolve().parent.name:
            violations.append("Manifest run_id differs from the staged run directory")
        if violations:
            raise RuntimeError(f"Worker manifest verification failed: {', '.join(violations)}")
        run_id = manifest["run_id"]
        code_sha = manifest["code_sha256"]
        spec_sha = manifest["spec_sha256"]
        jobs_sha = manifest["jobs_sha256"]
        jobs_bytes = Path(args.jobs_file).read_bytes()
        if hashlib.sha256(jobs_bytes).hexdigest() != jobs_sha:
            raise RuntimeError("Worker jobs file digest differs from the approved manifest")

        lines = jobs_bytes.splitlines()
        items = [json.loads(ln) for ln in lines[args.start : args.end]]
        payloads = [
            (it["domain"], it["regime"], int(it["seed"]), args.out_dir, run_id, code_sha, spec_sha, jobs_sha)
            for it in items
        ]
        n_w = max(1, min(int(args.workers), len(payloads)))
        done = 0
        if n_w == 1:
            for p in payloads:
                msg = _exec_shard(p)
                done += 1
                print(f"SCHEDULEURM_PROGRESS {done}/{len(payloads)} {msg}", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=n_w) as pool:
                for msg in pool.map(_exec_shard, payloads):
                    done += 1
                    print(f"SCHEDULEURM_PROGRESS {done}/{len(payloads)} {msg}", flush=True)
    else:
        out_p = Path(args.out_json)
        if out_p.exists():
            raise FileExistsError(f"Refusing repeat collection over existing summary: {out_p}")
        agg = aggregate_stage_p(
            Path(args.shards_dir),
            Path(args.manifest),
            verify_live_digests=True,
            n_bootstrap=BOOTSTRAP_N_RESAMPLES,
        )
        txt = json.dumps(agg, indent=2, allow_nan=False)
        _write_json_exclusive(out_p, txt)
        sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16]
        print(
            f"[STAGE-P AGGREGATED] verdict={agg['verdict']} complete={agg.get('cohort_complete')} "
            f"shards={agg.get('n_shards_loaded')}/{agg.get('expected_total_shards')} "
            f"theorem_b_ok={agg.get('all_theorem_b_inequalities_hold')} sha={sha} -> {out_p}",
            flush=True,
        )


if __name__ == "__main__":
    main()
