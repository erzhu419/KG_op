"""60-Shard Qualification Probe Runner & Fail-Closed Raw-Receipt Aggregator (`Safe-CB-FNSCBO`).

Qualification matrix:
  10 paired dev seeds (0..9) x 2 domains (`SupplyNet60D`, `TrafficGrid64D`)
  x 3 regimes (`R1_ExactGraph`, `R2_HiddenSpillover`, `R3_ScrambledGraph`)
  = 60 shards (240 arm runs), budget B=50, n_init=15, t_warm=10, n_cand=384.
"""

from __future__ import annotations

import os

for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_env_k] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
import errno
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import uuid

import numpy as np

from src.benchmarks.network_benchmarks import C2_CELLS, NetworkSimulationBenchmark, build_c2_benchmark
from src.models.causal_blanket_gp import (
    BANK_EXPERT_NAMES,
    BANK_PRIOR_WEIGHTS,
    PrequentialExpertWeights,
    student_t_log_predictive_density,
)
from src.optimizers.fnbo_arms import (
    C2_ARMS,
    DEFAULT_BUDGET_B,
    DEFAULT_N_CAND,
    DEFAULT_N_INIT,
    DEFAULT_T_WARM,
    compute_array_sha256,
    compute_trajectory_metrics,
    generate_paired_cheap_feasible_init,
    run_c2_arm,
)

C2_ROOT = Path(__file__).resolve().parents[1]
C2_SCHEMA_VERSION: int = 1
C2_QUAL_SEEDS: Tuple[int, ...] = tuple(range(10))
BOOTSTRAP_N_RESAMPLES: int = 100_000
BOOTSTRAP_SEED: int = 20261205

RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{1,63}")

C2_CODE_FILES: Tuple[str, ...] = (
    "__init__.py",
    "src/__init__.py",
    "src/benchmarks/__init__.py",
    "src/benchmarks/network_benchmarks.py",
    "src/models/__init__.py",
    "src/models/causal_blanket_gp.py",
    "src/optimizers/__init__.py",
    "src/optimizers/fnbo_arms.py",
    "experiments/__init__.py",
    "experiments/run_c2_qual_probe.py",
    "experiments/dispatch_c2_cluster.py",
)
C2_CODE_EXCLUDED_DIRS = frozenset({"__pycache__", ".pytest_cache", "results"})

C2_QUAL_SPEC_CONTRACT: Dict[str, Any] = {
    "schema_version": C2_SCHEMA_VERSION,
    "candidate": "Safe-CB-FNSCBO",
    "cells": [{"domain": d, "regime": r} for d, r in C2_CELLS],
    "seeds": list(C2_QUAL_SEEDS),
    "arms": list(C2_ARMS),
    "budget_B": DEFAULT_BUDGET_B,
    "n_init": DEFAULT_N_INIT,
    "t_warm": DEFAULT_T_WARM,
    "n_cand": DEFAULT_N_CAND,
    "bank_experts": list(BANK_EXPERT_NAMES),
    "bank_priors": list(BANK_PRIOR_WEIGHTS),
    "student_t_df": 5.0,
    "bootstrap_n_resamples": BOOTSTRAP_N_RESAMPLES,
    "bootstrap_seed": BOOTSTRAP_SEED,
    "pass_bar": {
        "R1_mean_delta_A_min": 0.08,
        "R1_lcb95_gt": 0.0,
        "R2_lcb95_gt": 0.0,
        "R3_vs_SAAS_lcb95_gt": -0.02,
        "R3_vs_Naive_lcb95_gt": 0.0,
    },
}


def validate_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or RUN_ID_RE.fullmatch(run_id) is None or ".." in run_id:
        raise ValueError(f"Invalid run_id={run_id!r}; must strictly match {RUN_ID_RE.pattern}")
    return run_id


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_strict_finite_num(val: Any) -> bool:
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except OverflowError:
        return False


def _strict_float_array(raw: Any, expected_shape: Tuple[int, ...], name: str) -> np.ndarray:
    """Validate JSON structure and scalar types before NumPy can coerce them."""
    def check(value: Any, shape: Tuple[int, ...], path: str) -> None:
        if shape:
            if not isinstance(value, list) or len(value) != shape[0]:
                raise ValueError(f"{path}: expected an array of length {shape[0]}")
            for idx, item in enumerate(value):
                check(item, shape[1:], f"{path}[{idx}]")
        elif not _is_strict_finite_num(value):
            raise ValueError(f"{path}: expected a real finite JSON number")

    check(raw, expected_shape, name)
    arr = np.asarray(raw, dtype=np.float64)
    if arr.shape != expected_shape or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: expected a finite float array of shape {expected_shape}")
    return arr


def _matches_absolute(actual: np.ndarray, expected: np.ndarray, tol: float) -> bool:
    with np.errstate(over="ignore", invalid="ignore"):
        return bool(np.all(np.abs(actual - expected) < tol))


def _find_nonfinite_recursive(obj: Any, path: str = "$") -> List[str]:
    bad: List[str] = []
    if isinstance(obj, bool) or obj is None or isinstance(obj, str) or isinstance(obj, int):
        return bad
    if isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(f"Non-finite float at {path}: {obj!r}")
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
    def _no_dup(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key: {k!r}")
            out[k] = v
        return out

    def _reject_const(c: str) -> Any:
        raise ValueError(f"Non-finite JSON constant: {c!r}")

    obj = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_no_dup, parse_constant=_reject_const)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(obj).__name__}")
    bad = _find_nonfinite_recursive(obj)
    if bad:
        raise ValueError(f"Non-finite values in {path}: {bad[:3]}")
    return obj


def _write_json_exclusive(out_p: Path, payload_text: str) -> None:
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.parent / f".{out_p.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    fh = tmp.open("x", encoding="utf-8")
    try:
        with fh:
            fh.write(payload_text)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.link(tmp, out_p)
        except OSError as exc:
            if exc.errno not in (errno.EXDEV, errno.EPERM):
                raise
            fd = os.open(out_p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(payload_text)
                    fh.flush()
                    os.fsync(fh.fileno())
            except OSError:
                out_p.unlink(missing_ok=True)
                raise
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def is_c2_code_path(rel: str) -> bool:
    path = Path(rel)
    return rel.endswith(".py") and not C2_CODE_EXCLUDED_DIRS.intersection(path.parts[:-1])


def _update_code_digest(h: Any, rel: str, content: bytes) -> None:
    h.update(os.fsencode(rel))
    h.update(b"\0")
    h.update(content)
    h.update(b"\0")


def compute_code_sha256(repo_root: Path = C2_ROOT) -> str:
    def fail_on_walk_error(exc: OSError) -> None:
        raise exc

    code_paths = set()
    for root, dirs, files in os.walk(repo_root, onerror=fail_on_walk_error):
        dirs[:] = [d for d in dirs if d not in C2_CODE_EXCLUDED_DIRS]
        for name in files:
            rel = (Path(root) / name).relative_to(repo_root).as_posix()
            if is_c2_code_path(rel):
                code_paths.add(rel)
    missing = sorted(set(C2_CODE_FILES) - code_paths)
    if missing:
        raise FileNotFoundError(f"Missing Candidate 2 code files for digest: {missing}")
    h = hashlib.sha256()
    for rel in sorted(code_paths):
        _update_code_digest(h, rel, (repo_root / rel).read_bytes())
    return h.hexdigest()


def compute_spec_sha256(repo_root: Path = C2_ROOT) -> str:
    h = hashlib.sha256()
    canonical = json.dumps(C2_QUAL_SPEC_CONTRACT, sort_keys=True, separators=(",", ":"), allow_nan=False)
    h.update(b"C2_QUAL_SPEC_CONTRACT\0")
    h.update(canonical.encode("utf-8"))
    h.update(b"\0")
    docs_dir = repo_root / "docs"
    if docs_dir.exists() and docs_dir.is_dir():
        for md in sorted(docs_dir.glob("*.md"), key=lambda p: p.name):
            rel = f"docs/{md.name}"
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(md.read_bytes())
            h.update(b"\0")
    return h.hexdigest()


def build_c2_jobs_payload(seeds: Sequence[int] = C2_QUAL_SEEDS) -> str:
    items = [{"domain": dom, "regime": reg, "seed": int(s)} for dom, reg in C2_CELLS for s in seeds]
    return "\n".join(json.dumps(it) for it in items) + "\n"


def compute_jobs_sha256(jobs_payload: str) -> str:
    return hashlib.sha256(jobs_payload.encode("utf-8")).hexdigest()


def build_c2_manifest(
    run_id: str,
    repo_root: Path = C2_ROOT,
    seeds: Sequence[int] = C2_QUAL_SEEDS,
    budget_B: int = DEFAULT_BUDGET_B,
    n_init: int = DEFAULT_N_INIT,
    t_warm: int = DEFAULT_T_WARM,
    n_cand: int = DEFAULT_N_CAND,
) -> Dict[str, Any]:
    clean_id = validate_run_id(run_id)
    jobs_payload = build_c2_jobs_payload(seeds)
    return {
        "schema_version": C2_SCHEMA_VERSION,
        "run_id": clean_id,
        "code_sha256": compute_code_sha256(repo_root),
        "spec_sha256": compute_spec_sha256(repo_root),
        "jobs_sha256": compute_jobs_sha256(jobs_payload),
        "cells": [{"domain": d, "regime": r} for d, r in C2_CELLS],
        "seeds": [int(s) for s in seeds],
        "arms": list(C2_ARMS),
        "budget_B": int(budget_B),
        "n_init": int(n_init),
        "t_warm": int(t_warm),
        "n_cand": int(n_cand),
        "expected_total_shards": len(C2_CELLS) * len(seeds),
        "bootstrap_n_resamples": BOOTSTRAP_N_RESAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
    }


def run_c2_shard(
    domain: str,
    regime: str,
    seed: int,
    *,
    run_id: str = "local_dev",
    code_sha256: Optional[str] = None,
    spec_sha256: Optional[str] = None,
    jobs_sha256: Optional[str] = None,
    budget_B: int = DEFAULT_BUDGET_B,
    n_init: int = DEFAULT_N_INIT,
    t_warm: int = DEFAULT_T_WARM,
    n_cand: int = DEFAULT_N_CAND,
    repo_root: Path = C2_ROOT,
) -> Dict[str, Any]:
    """Run all 4 paired arms on one `(domain, regime, seed)` shard and verify paired initial parity."""
    t0 = time.perf_counter()
    c_sha = code_sha256 if code_sha256 is not None else compute_code_sha256(repo_root)
    s_sha = spec_sha256 if spec_sha256 is not None else compute_spec_sha256(repo_root)
    j_sha = jobs_sha256 if jobs_sha256 is not None else compute_jobs_sha256(build_c2_jobs_payload())

    bench_ref = build_c2_benchmark(domain, regime)
    X_init_ref = generate_paired_cheap_feasible_init(bench_ref, n_init, seed)
    expected_x_sha = compute_array_sha256(X_init_ref)

    arms_out: Dict[str, Any] = {}
    for arm_name in C2_ARMS:
        bench = build_c2_benchmark(domain, regime)
        res = run_c2_arm(
            arm_name,
            bench,
            seed,
            budget_B=budget_B,
            n_init=n_init,
            t_warm=t_warm,
            n_cand=n_cand,
        )
        if res["x_init_sha256"] != expected_x_sha:
            raise RuntimeError(f"Paired x_init_sha256 mismatch in {arm_name}")
        X_a = np.asarray(res["raw_receipt"]["X_obs"], dtype=np.float64)
        if not np.array_equal(X_a[:n_init], X_init_ref):
            raise RuntimeError(f"Paired X_init array mismatch in {arm_name}")
        arms_out[arm_name] = res

    return {
        "schema_version": C2_SCHEMA_VERSION,
        "run_id": validate_run_id(run_id),
        "domain": domain,
        "regime": regime,
        "seed": int(seed),
        "budget_B": int(budget_B),
        "n_init": int(n_init),
        "t_warm": int(t_warm),
        "n_cand": int(n_cand),
        "x_init_sha256": expected_x_sha,
        "code_sha256": c_sha,
        "spec_sha256": s_sha,
        "jobs_sha256": j_sha,
        "f_ref_low": float(bench_ref.f_ref_low),
        "f_ref_high": float(bench_ref.f_ref_high),
        "wall_sec_shard": float(time.perf_counter() - t0),
        "arms": arms_out,
    }


def _verify_arm_receipt(
    a_obj: Any,
    arm_name: str,
    bench: NetworkSimulationBenchmark,
    B: int,
    n0: int,
    tw: int,
    expected_X_init: np.ndarray,
    expected_x_sha: str,
) -> Tuple[Dict[str, Any], Tuple[np.ndarray, ...]]:
    if not isinstance(a_obj, dict):
        raise ValueError("receipt is not a JSON object")
    if a_obj.get("x_init_sha256") != expected_x_sha:
        raise ValueError("arm x_init_sha256 mismatch")
    raw = a_obj.get("raw_receipt")
    if not isinstance(raw, dict):
        raise ValueError("missing raw_receipt")
    X_obs = _strict_float_array(raw.get("X_obs"), (B, bench.dim), "X_obs")
    f_obs = _strict_float_array(raw.get("f_obs"), (B,), "f_obs")
    ge_obs = _strict_float_array(raw.get("g_exp_obs"), (B, 3), "g_exp_obs")
    gc_obs = _strict_float_array(raw.get("g_cheap_obs"), (B, 1), "g_cheap_obs")
    Y_obs = _strict_float_array(raw.get("Y_obs"), (B, bench.n_nodes), "Y_obs")

    if np.any((X_obs < 0.0) | (X_obs > 1.0)):
        raise ValueError("X_obs is outside [0, 1]")
    if not np.array_equal(X_obs[:n0], expected_X_init):
        raise ValueError(f"X_obs[:{n0}] failed exact paired X_init check")
    f_sim, ge_sim, gc_sim, Y_sim = bench.evaluate_batch(X_obs)
    for name, obs, sim in (
        ("Y_obs", Y_obs, Y_sim),
        ("f_obs", f_obs, f_sim),
        ("g_exp_obs", ge_obs, ge_sim),
        ("g_cheap_obs", gc_obs, gc_sim),
    ):
        if not _matches_absolute(obs, sim, 1e-12):
            raise ValueError(f"{name} mismatch against deterministic simulator (requires error < 1e-12)")
    if not (np.all(gc_obs <= 1e-12) and np.all(gc_sim <= 1e-12)):
        raise ValueError("g_cheap_obs/replayed g_cheap violates cheap feasibility")
    f_phi, ge_phi = bench.eval_phi_batch(X_obs, Y_obs)
    if not (_matches_absolute(f_obs, f_phi, 1e-12) and _matches_absolute(ge_obs, ge_phi, 1e-12)):
        raise ValueError("raw trajectory violates Phi(X_obs, Y_obs) consistency (requires error < 1e-12)")

    recon_m = compute_trajectory_metrics(
        f_sim, ge_sim, gc_sim, f_ref_low=bench.f_ref_low, f_ref_high=bench.f_ref_high
    )
    for mk in ("A", "final_feas_utility", "feasible_rate"):
        cached = a_obj.get(mk)
        if not _is_strict_finite_num(cached) or not math.isclose(
            float(cached), float(recon_m[mk]), rel_tol=0.0, abs_tol=1e-9
        ):
            raise ValueError(f"cached {mk}={cached!r} != reconstructed {recon_m[mk]}")

    thm_b_ok: Optional[bool] = None
    final_w: Optional[List[List[float]]] = None
    min_slack: Optional[float] = None
    if arm_name == "Safe-CB-FNSCBO":
        steps = raw.get("preq_step_receipts")
        if not isinstance(steps, list) or len(steps) != (B - tw):
            raise ValueError(f"expected {B - tw} preq_step_receipts")
        shape = (bench.n_nodes, 3)
        trackers = [PrequentialExpertWeights(BANK_EXPERT_NAMES, BANK_PRIOR_WEIGHTS) for _ in range(bench.n_nodes)]
        for exp_step, st in enumerate(steps, start=tw):
            if not isinstance(st, dict):
                raise ValueError(f"preq step {exp_step}: expected a JSON object")
            step_idx = st.get("step_idx")
            n_train = st.get("n_train")
            if (
                not _is_strict_int(step_idx) or step_idx != exp_step
                or not _is_strict_int(n_train) or n_train != step_idx
            ):
                raise ValueError(f"causal index mismatch at preq step {exp_step}: step_idx={step_idx!r}, n_train={n_train!r}")
            mu_m, va_m, lp_m, wb_m, wa_m = (
                _strict_float_array(st.get(name), shape, f"preq step {exp_step} {name}")
                for name in ("mu", "var_obs", "lp_t5", "weights_before", "weights_after")
            )
            if not np.all(va_m > 0.0):
                raise ValueError(f"var_obs must be strictly positive at preq step {exp_step}")
            for v, tracker in enumerate(trackers):
                if not _matches_absolute(wb_m[v], tracker.weights, 1e-10):
                    raise ValueError(f"weights_before drift at step {exp_step} node {v}")
                lp_re = student_t_log_predictive_density(
                    np.full(3, Y_sim[exp_step, v], dtype=np.float64), mu_m[v], va_m[v], df=5.0
                )
                if not _matches_absolute(lp_re, lp_m[v], 1e-10):
                    raise ValueError(f"lp_t5 mismatch at step {exp_step} node {v}")
                wa_re, _ = tracker.update(lp_re)
                if not _matches_absolute(wa_m[v], wa_re, 1e-10):
                    raise ValueError(f"weights_after drift at step {exp_step} node {v}")
        slacks = np.vstack([tracker.theorem_b_slacks() for tracker in trackers])
        min_slack = float(np.min(slacks))
        thm_b_ok = bool(min_slack >= -1e-10)
        cached_slacks = _strict_float_array(a_obj.get("theorem_b_slack"), shape, "theorem_b_slack")
        if not _matches_absolute(cached_slacks, slacks, 1e-10):
            raise ValueError("cached theorem_b_slack mismatch")
        if a_obj.get("theorem_b_hold_all_nodes") is not thm_b_ok:
            raise ValueError(f"cached theorem_b_hold_all_nodes mismatch (min_slack={min_slack})")
        if not thm_b_ok:
            raise ValueError(f"Theorem B failed (min_slack={min_slack})")
        final_w_arr = np.vstack([tracker.weights for tracker in trackers])
        cached_w = _strict_float_array(a_obj.get("per_node_final_weights"), shape, "per_node_final_weights")
        if not _matches_absolute(cached_w, final_w_arr, 1e-10):
            raise ValueError("cached per_node_final_weights mismatch")
        final_w = final_w_arr.tolist()

    wall_sec = a_obj.get("wall_sec", 0.0)
    if not _is_strict_finite_num(wall_sec):
        raise ValueError("expected finite wall_sec")
    verified = {
        "A": float(recon_m["A"]),
        "final_feas_utility": float(recon_m["final_feas_utility"]),
        "feasible_rate": float(recon_m["feasible_rate"]),
        "ever_feasible": bool(recon_m["ever_feasible"]),
        "first_feas_eval_censored": int(recon_m["first_feas_eval_censored"]),
        "wall_sec": float(wall_sec),
        "theorem_b_ok": thm_b_ok,
        "theorem_b_min_slack": min_slack,
        "per_node_final_weights": final_w,
    }
    return verified, (f_obs[:n0], ge_obs[:n0], gc_obs[:n0], Y_obs[:n0])


def _reconstruct_and_verify_shard(
    shard_obj: Dict[str, Any],
    manifest: Dict[str, Any],
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Fail-closed verifier reconstructing utility, paired X_init, and Theorem B purely from raw arrays."""
    errs: List[str] = []
    if not _is_strict_int(shard_obj.get("schema_version")) or shard_obj["schema_version"] != C2_SCHEMA_VERSION:
        return None, [f"Invalid schema_version={shard_obj.get('schema_version')!r}"]
    if shard_obj.get("run_id") != manifest["run_id"]:
        errs.append(f"run_id mismatch: {shard_obj.get('run_id')!r} != {manifest['run_id']!r}")
    for sha_k in ("code_sha256", "spec_sha256", "jobs_sha256"):
        if shard_obj.get(sha_k) != manifest[sha_k]:
            errs.append(f"{sha_k} mismatch: {shard_obj.get(sha_k)!r} != {manifest[sha_k]!r}")

    dom = shard_obj.get("domain")
    reg = shard_obj.get("regime")
    seed = shard_obj.get("seed")
    if not isinstance(dom, str) or not isinstance(reg, str) or (dom, reg) not in C2_CELLS or not _is_strict_int(seed):
        return None, errs + [f"Invalid shard key ({dom!r}, {reg!r}, {seed!r})"]

    B = int(manifest["budget_B"])
    n0 = int(manifest["n_init"])
    tw = int(manifest["t_warm"])
    nc = int(manifest["n_cand"])
    for k_i, exp_i in (("budget_B", B), ("n_init", n0), ("t_warm", tw), ("n_cand", nc)):
        if not _is_strict_int(shard_obj.get(k_i)) or int(shard_obj[k_i]) != exp_i:
            errs.append(f"Shard {k_i}={shard_obj.get(k_i)!r} != {exp_i}")

    bench = build_c2_benchmark(dom, reg)
    expected_X_init = generate_paired_cheap_feasible_init(bench, n0, int(seed))
    expected_x_sha = compute_array_sha256(expected_X_init)
    if shard_obj.get("x_init_sha256") != expected_x_sha:
        errs.append(f"Shard x_init_sha256={shard_obj.get('x_init_sha256')!r} != expected {expected_x_sha!r}")

    arms_dict = shard_obj.get("arms")
    if not isinstance(arms_dict, dict) or set(arms_dict.keys()) != set(C2_ARMS):
        return None, errs + ["Missing or unexpected arms in shard"]
    if errs:
        return None, errs

    init_ref: Optional[Tuple[np.ndarray, ...]] = None
    verified_arms: Dict[str, Any] = {}

    for arm_name in C2_ARMS:
        try:
            verified, init_obs = _verify_arm_receipt(
                arms_dict[arm_name], arm_name, bench, B, n0, tw, expected_X_init, expected_x_sha
            )
        except ValueError as exc:
            errs.append(f"{arm_name}: {exc}")
            continue
        if init_ref is None:
            init_ref = init_obs
        elif not all(np.array_equal(actual, ref) for actual, ref in zip(init_obs, init_ref)):
            errs.append(f"{arm_name}: initial observations diverged across paired arms")
            continue
        verified_arms[arm_name] = verified

    wall_sec = shard_obj.get("wall_sec_shard", 0.0)
    if not _is_strict_finite_num(wall_sec):
        errs.append("expected finite wall_sec_shard")
    if errs:
        return None, errs
    return {
        "domain": dom,
        "regime": reg,
        "seed": int(seed),
        "wall_sec_shard": float(wall_sec),
        "arms": verified_arms,
    }, []


def _paired_bootstrap_ci(diffs: np.ndarray, boot_idx: np.ndarray) -> Dict[str, Any]:
    arr = np.asarray(diffs, dtype=np.float64).ravel()
    with np.errstate(over="ignore", invalid="ignore"):
        boot_means = np.mean(arr[boot_idx], axis=1)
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


def aggregate_c2_qual_probe(
    shards_dir: Path,
    manifest_path: Path,
    *,
    repo_root: Path = C2_ROOT,
    verify_live_digests: bool = True,
    allow_custom_cohort: bool = False,
) -> Dict[str, Any]:
    """Check the frozen qualification contract, or a non-qualifying test cohort if opted in."""
    if not manifest_path.exists():
        return {"verdict": "INVALID_COHORT", "cohort_complete": False, "violations": [f"Missing manifest: {manifest_path}"]}
    if not shards_dir.exists() or not shards_dir.is_dir():
        return {"verdict": "INVALID_COHORT", "cohort_complete": False, "violations": [f"Missing shards_dir: {shards_dir}"]}

    try:
        manifest = _load_strict_json_object(manifest_path)
    except Exception as exc:
        return {"verdict": "INVALID_COHORT", "cohort_complete": False, "violations": [f"Invalid manifest JSON: {exc}"]}

    violations: List[str] = []
    if not _is_strict_int(manifest.get("schema_version")) or manifest["schema_version"] != C2_SCHEMA_VERSION:
        violations.append(f"Invalid manifest schema_version: {manifest.get('schema_version')!r}")
    try:
        validate_run_id(manifest.get("run_id"))
    except ValueError as exc:
        violations.append(str(exc))
    if manifest.get("cells") != C2_QUAL_SPEC_CONTRACT["cells"]:
        violations.append("Manifest cells must match the canonical C2_CELLS (no invalid or duplicate cells)")
    if manifest.get("arms") != list(C2_ARMS):
        violations.append("Manifest arms must match the canonical C2_ARMS")

    seeds_expected = manifest.get("seeds")
    if not isinstance(seeds_expected, list) or not seeds_expected or not all(
        _is_strict_int(seed) and seed >= 0 for seed in seeds_expected
    ):
        violations.append("Manifest seeds must be a nonempty list of nonnegative integers")
        seeds_expected = []
    else:
        if len(set(seeds_expected)) != len(seeds_expected):
            violations.append("Manifest contains duplicate seeds")
        canonical_jobs_sha = compute_jobs_sha256(build_c2_jobs_payload(seeds_expected))
        if manifest.get("jobs_sha256") != canonical_jobs_sha:
            violations.append(f"Manifest jobs_sha256={manifest.get('jobs_sha256')!r} != canonical {canonical_jobs_sha}")
    if not allow_custom_cohort and seeds_expected != list(C2_QUAL_SEEDS):
        violations.append(f"Manifest seeds must match frozen qualification seeds {list(C2_QUAL_SEEDS)}")

    for field, default in (
        ("budget_B", DEFAULT_BUDGET_B), ("n_init", DEFAULT_N_INIT),
        ("t_warm", DEFAULT_T_WARM), ("n_cand", DEFAULT_N_CAND),
    ):
        value = manifest.get(field)
        if not _is_strict_int(value) or value <= 0:
            violations.append(f"Manifest {field} must be a positive integer, got {value!r}")
        elif not allow_custom_cohort and value != default:
            violations.append(f"Manifest {field}={value} != frozen qualification {default}")
    if allow_custom_cohort and all(_is_strict_int(manifest.get(k)) for k in ("budget_B", "n_init", "t_warm")):
        if not (3 <= manifest["t_warm"] < manifest["n_init"] <= manifest["budget_B"]):
            violations.append("Manifest requires 3 <= t_warm < n_init <= budget_B")

    expected_count = len(C2_CELLS) * len(seeds_expected) if allow_custom_cohort else 60
    count = manifest.get("expected_total_shards")
    if not _is_strict_int(count) or count != expected_count:
        violations.append(f"Manifest expected_total_shards={count!r} != required {expected_count}")

    for field, digest_fn in (("code_sha256", compute_code_sha256), ("spec_sha256", compute_spec_sha256)):
        value = manifest.get(field)
        if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
            violations.append(f"Invalid manifest {field}={value!r}")
        elif verify_live_digests:
            try:
                live = digest_fn(repo_root)
            except OSError as exc:
                violations.append(f"Cannot verify live {field}: {exc}")
            else:
                if value != live:
                    violations.append(f"Manifest {field}={value} != live {live}")
    if violations:
        return {"verdict": "INVALID_COHORT", "cohort_complete": False, "violations": violations}

    expected_keys = {(d, r, s) for d, r in C2_CELLS for s in seeds_expected}

    seen_keys: set[Tuple[str, str, int]] = set()
    by_cell: Dict[Tuple[str, str], Dict[int, Dict[str, Any]]] = {c: {} for c in C2_CELLS}

    for fp in sorted(shards_dir.glob("*.json")):
        try:
            sh = _load_strict_json_object(fp)
        except Exception as exc:
            violations.append(f"{fp.name}: corrupt JSON ({exc})")
            continue
        v_sh, sh_errs = _reconstruct_and_verify_shard(sh, manifest)
        if sh_errs or v_sh is None:
            violations.extend([f"{fp.name}: {e}" for e in sh_errs])
            continue
        key = (v_sh["domain"], v_sh["regime"], int(v_sh["seed"]))
        if key not in expected_keys:
            violations.append(f"{fp.name}: unexpected shard key {key}")
            continue
        if key in seen_keys:
            violations.append(f"{fp.name}: duplicate shard key {key}")
            continue
        seen_keys.add(key)
        by_cell[(v_sh["domain"], v_sh["regime"])][int(v_sh["seed"])] = v_sh

    missing = sorted(expected_keys - seen_keys)
    if missing:
        violations.append(f"Missing {len(missing)}/{len(expected_keys)} shards (first 5: {missing[:5]})")

    if violations:
        return {
            "verdict": "INVALID_COHORT",
            "cohort_complete": False,
            "n_shards_loaded": len(seen_keys),
            "expected_total_shards": len(expected_keys),
            "violations": violations[:50],
            "total_violations": len(violations),
        }

    n_seeds = len(seeds_expected)
    boot_rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    boot_idx = boot_rng.integers(0, n_seeds, size=(BOOTSTRAP_N_RESAMPLES, n_seeds))

    cells_summary: Dict[str, Any] = {}
    all_theorem_b_ok = True

    for dom, reg in C2_CELLS:
        cell_key = f"{dom}/{reg}"
        bench = build_c2_benchmark(dom, reg)
        spec = bench.graph_spec
        arm_arrays: Dict[str, Dict[str, np.ndarray]] = {}
        arms_summary: Dict[str, Any] = {}

        for arm_name in C2_ARMS:
            recs = [by_cell[(dom, reg)][s]["arms"][arm_name] for s in seeds_expected]
            A_v = np.array([r["A"] for r in recs], dtype=np.float64)
            fu_v = np.array([r["final_feas_utility"] for r in recs], dtype=np.float64)
            fr_v = np.array([r["feasible_rate"] for r in recs], dtype=np.float64)
            ef_v = np.array([1.0 if r["ever_feasible"] else 0.0 for r in recs], dtype=np.float64)
            ff_v = np.array([float(r["first_feas_eval_censored"]) for r in recs], dtype=np.float64)
            ws_v = np.array([r["wall_sec"] for r in recs], dtype=np.float64)
            arm_arrays[arm_name] = {"A": A_v, "final_u": fu_v}

            entry: Dict[str, Any] = {
                "A_mean": float(np.mean(A_v)),
                "A_std": float(np.std(A_v, ddof=1)) if n_seeds > 1 else 0.0,
                "A_median": float(np.median(A_v)),
                "final_feas_utility_mean": float(np.mean(fu_v)),
                "feasible_rate_mean": float(np.mean(fr_v)),
                "ever_feasible_rate": float(np.mean(ef_v)),
                "first_feas_eval_censored_mean": float(np.mean(ff_v)),
                "wall_sec_mean": float(np.mean(ws_v)),
            }
            if arm_name == "Safe-CB-FNSCBO":
                tb_ok = all(bool(r["theorem_b_ok"]) for r in recs)
                if not tb_ok:
                    all_theorem_b_ok = False
                w_stack = np.array([r["per_node_final_weights"] for r in recs], dtype=np.float64)  # (S, M, 3)
                w_mean = np.mean(w_stack, axis=0)
                entry["theorem_b_hold_all_seeds"] = tb_ok
                entry["theorem_b_min_slack"] = float(min(r["theorem_b_min_slack"] for r in recs))
                entry["mean_per_node_final_weights"] = w_mean.tolist()
                if spec.clean_nodes:
                    entry["clean_nodes_local_weight_mean"] = float(np.mean(w_mean[list(spec.clean_nodes), 0]))
                if spec.expanded_spillover_nodes:
                    entry["expanded_spillover_weight_mean"] = float(np.mean(w_mean[list(spec.expanded_spillover_nodes), 1]))
                if spec.ambient_spillover_nodes:
                    entry["ambient_spillover_weight_mean"] = float(np.mean(w_mean[list(spec.ambient_spillover_nodes), 2]))
            arms_summary[arm_name] = entry

        prim = "Safe-CB-FNSCBO"
        contrasts_A: Dict[str, Any] = {}
        contrasts_final: Dict[str, Any] = {}
        for ctrl in ("SAAS-MAP-SCBO", "Composite-Global-SAAS", "Naive-FN-SCBO"):
            contrasts_A[f"{prim}_minus_{ctrl}"] = _paired_bootstrap_ci(
                arm_arrays[prim]["A"] - arm_arrays[ctrl]["A"], boot_idx
            )
            contrasts_final[f"{prim}_minus_{ctrl}"] = _paired_bootstrap_ci(
                arm_arrays[prim]["final_u"] - arm_arrays[ctrl]["final_u"], boot_idx
            )
        contrasts_A["Composite-Global-SAAS_minus_SAAS-MAP-SCBO"] = _paired_bootstrap_ci(
            arm_arrays["Composite-Global-SAAS"]["A"] - arm_arrays["SAAS-MAP-SCBO"]["A"], boot_idx
        )
        cells_summary[cell_key] = {
            "domain": dom,
            "regime": reg,
            "n_seeds": n_seeds,
            "arms": arms_summary,
            "paired_contrasts_A": contrasts_A,
            "paired_contrasts_final_feas_utility": contrasts_final,
        }

    # Evaluate exact ROADMAP.md Qualification Pass Bar
    r1_checks: Dict[str, bool] = {}
    r2_checks: Dict[str, bool] = {}
    r3_checks: Dict[str, bool] = {}
    for dom in ("SupplyNet60D", "TrafficGrid64D"):
        c_r1 = cells_summary[f"{dom}/R1_ExactGraph"]["paired_contrasts_A"]
        for ctrl in ("SAAS-MAP-SCBO", "Composite-Global-SAAS"):
            st = c_r1[f"Safe-CB-FNSCBO_minus_{ctrl}"]
            r1_checks[f"{dom}__vs_{ctrl}"] = bool(st["mean"] >= 0.08 and st["ci95_low"] > 0.0)

        c_r2 = cells_summary[f"{dom}/R2_HiddenSpillover"]["paired_contrasts_A"]
        for ctrl in ("Naive-FN-SCBO", "SAAS-MAP-SCBO"):
            st = c_r2[f"Safe-CB-FNSCBO_minus_{ctrl}"]
            r2_checks[f"{dom}__vs_{ctrl}"] = bool(st["ci95_low"] > 0.0)

        c_r3 = cells_summary[f"{dom}/R3_ScrambledGraph"]["paired_contrasts_A"]
        st_saas = c_r3["Safe-CB-FNSCBO_minus_SAAS-MAP-SCBO"]
        st_naive = c_r3["Safe-CB-FNSCBO_minus_Naive-FN-SCBO"]
        r3_checks[f"{dom}__vs_SAAS_noninferior"] = bool(st_saas["ci95_low"] > -0.02)
        r3_checks[f"{dom}__vs_Naive_crush"] = bool(st_naive["ci95_low"] > 0.0)

    pass_r1 = all(r1_checks.values())
    pass_r2 = all(r2_checks.values())
    pass_r3 = all(r3_checks.values())
    all_pass = bool(all_theorem_b_ok and pass_r1 and pass_r2 and pass_r3)
    if allow_custom_cohort:
        verdict = "TEST_COHORT_NON_QUALIFYING"
    else:
        verdict = "C2_QUAL_PASS_PROMOTE_FULL_PAPER" if all_pass else "C2_QUAL_FAIL_ADVANCE_CANDIDATE_1"

    return {
        "schema_version": C2_SCHEMA_VERSION,
        "run_id": manifest["run_id"],
        "verdict": verdict,
        "cohort_complete": True,
        "n_shards_loaded": len(seen_keys),
        "expected_total_shards": len(expected_keys),
        "all_theorem_b_hold_all_nodes": all_theorem_b_ok,
        "code_sha256": manifest["code_sha256"],
        "spec_sha256": manifest["spec_sha256"],
        "jobs_sha256": manifest["jobs_sha256"],
        "qualification_gates": {
            "R1_exact_graph_dominance": {"pass": pass_r1, "checks": r1_checks},
            "R2_hidden_spillover_shield": {"pass": pass_r2, "checks": r2_checks},
            "R3_scrambled_noninferiority": {"pass": pass_r3, "checks": r3_checks},
            "Theorem_B_pathwise_all_nodes": {"pass": all_theorem_b_ok},
        },
        "cells": cells_summary,
    }


def _exec_shard_worker(payload: Tuple[str, str, int, str, str, str, str, str, int, int, int, int]) -> str:
    dom, reg, seed, out_dir_s, run_id, c_sha, s_sha, j_sha, B, n0, tw, nc = payload
    out_p = Path(out_dir_s) / f"c2_qual__{dom}__{reg}__s{seed:02d}.json"
    if out_p.exists():
        raise FileExistsError(f"Refusing to overwrite completed shard: {out_p}")
    sh = run_c2_shard(
        dom,
        reg,
        seed,
        run_id=run_id,
        code_sha256=c_sha,
        spec_sha256=s_sha,
        jobs_sha256=j_sha,
        budget_B=B,
        n_init=n0,
        t_warm=tw,
        n_cand=nc,
    )
    _write_json_exclusive(out_p, json.dumps(sh, allow_nan=False))
    a_safe = sh["arms"]["Safe-CB-FNSCBO"]["A"]
    a_saas = sh["arms"]["SAAS-MAP-SCBO"]["A"]
    a_comp = sh["arms"]["Composite-Global-SAAS"]["A"]
    a_naiv = sh["arms"]["Naive-FN-SCBO"]["A"]
    return (
        f"[C2-SHARD DONE] {dom}/{reg}/s{seed:02d} wall={sh['wall_sec_shard']:.1f}s "
        f"A(Safe={a_safe:.3f}, Comp={a_comp:.3f}, SAAS={a_saas:.3f}, Naive={a_naiv:.3f})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Candidate 2 (`Safe-CB-FNSCBO`) Qualification Probe")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sh = sub.add_parser("run-shard")
    p_sh.add_argument("--domain", required=True, choices=["SupplyNet60D", "TrafficGrid64D"])
    p_sh.add_argument("--regime", required=True, choices=["R1_ExactGraph", "R2_HiddenSpillover", "R3_ScrambledGraph"])
    p_sh.add_argument("--seed", type=int, required=True)
    p_sh.add_argument("--out-json", required=True)
    p_sh.add_argument("--run-id", default="local_smoke")
    p_sh.add_argument("--budget-B", type=int, default=DEFAULT_BUDGET_B)
    p_sh.add_argument("--n-init", type=int, default=DEFAULT_N_INIT)
    p_sh.add_argument("--t-warm", type=int, default=DEFAULT_T_WARM)
    p_sh.add_argument("--n-cand", type=int, default=DEFAULT_N_CAND)

    p_rg = sub.add_parser("run-range")
    p_rg.add_argument("--jobs-file", required=True)
    p_rg.add_argument("--manifest", required=True)
    p_rg.add_argument("--start", type=int, required=True)
    p_rg.add_argument("--end", type=int, required=True)
    p_rg.add_argument("--workers", type=int, default=1)
    p_rg.add_argument("--out-dir", required=True)

    p_ag = sub.add_parser("aggregate")
    p_ag.add_argument("--shards-dir", required=True)
    p_ag.add_argument("--manifest", required=True)
    p_ag.add_argument("--out-json", required=True)

    args = parser.parse_args()
    if args.cmd == "run-shard":
        sh = run_c2_shard(
            args.domain,
            args.regime,
            args.seed,
            run_id=args.run_id,
            budget_B=args.budget_B,
            n_init=args.n_init,
            t_warm=args.t_warm,
            n_cand=args.n_cand,
        )
        _write_json_exclusive(Path(args.out_json), json.dumps(sh, indent=2, allow_nan=False))
        print(f"[SHARD WRITTEN] {args.out_json} wall={sh['wall_sec_shard']:.2f}s", flush=True)

    elif args.cmd == "run-range":
        manifest = _load_strict_json_object(Path(args.manifest))
        if manifest.get("code_sha256") != compute_code_sha256(C2_ROOT):
            raise RuntimeError("Worker code_sha256 mismatch against manifest")
        if manifest.get("spec_sha256") != compute_spec_sha256(C2_ROOT):
            raise RuntimeError("Worker spec_sha256 mismatch against manifest")
        jobs_bytes = Path(args.jobs_file).read_bytes()
        if compute_jobs_sha256(jobs_bytes.decode("utf-8")) != manifest.get("jobs_sha256"):
            raise RuntimeError("Worker jobs.jsonl digest mismatch against manifest")
        items = [json.loads(ln) for ln in jobs_bytes.decode("utf-8").splitlines()[args.start : args.end]]
        payloads = [
            (
                it["domain"],
                it["regime"],
                int(it["seed"]),
                args.out_dir,
                manifest["run_id"],
                manifest["code_sha256"],
                manifest["spec_sha256"],
                manifest["jobs_sha256"],
                int(manifest["budget_B"]),
                int(manifest["n_init"]),
                int(manifest["t_warm"]),
                int(manifest["n_cand"]),
            )
            for it in items
        ]
        n_w = max(1, min(int(args.workers), len(payloads)))
        done = 0
        if n_w == 1:
            for p in payloads:
                msg = _exec_shard_worker(p)
                done += 1
                print(f"SCHEDULEURM_PROGRESS {done}/{len(payloads)} {msg}", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=n_w) as pool:
                for msg in pool.map(_exec_shard_worker, payloads):
                    done += 1
                    print(f"SCHEDULEURM_PROGRESS {done}/{len(payloads)} {msg}", flush=True)

    else:
        agg = aggregate_c2_qual_probe(Path(args.shards_dir), Path(args.manifest), verify_live_digests=True)
        if agg["verdict"] == "INVALID_COHORT":
            for violation in agg["violations"]:
                print(f"[C2 INVALID_COHORT] {violation}", file=sys.stderr)
            sys.exit(2)
        txt = json.dumps(agg, indent=2, allow_nan=False) + "\n"
        _write_json_exclusive(Path(args.out_json), txt)
        print(f"[C2 AGGREGATED] verdict={agg['verdict']} shards={agg.get('n_shards_loaded')} -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
