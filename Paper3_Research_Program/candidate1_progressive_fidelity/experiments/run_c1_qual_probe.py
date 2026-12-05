"""60-Shard Qualification Probe Runner & Fail-Closed Raw-Receipt Aggregator (`ECPF-SCBO`).

Qualification matrix:
  15 paired dev seeds (0..14) x 2 domains (`MultiEchelonInventory30D`, `StochasticServiceNetwork28D`)
  x 2 regimes (`RegimeA_HeteroscedasticRiskTight`, `RegimeB_RareDisruptionTight`)
  = 60 shards (300 arm runs across 5 fair paired arms), equal total replication budget
  C_tot = 40,960 (40 x R, R = 1,024), held-out ground-truth oracle R_test = 10,000, n_init = 12, n_cand = 384.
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

from src.benchmarks.stochastic_ops_benchmarks import (
    ALL_DOMAINS,
    ALL_REGIMES,
    C1_CELLS,
    DEFAULT_FULL_R,
    DEFAULT_R_TEST,
    StochasticOpsBenchmark,
    build_c1_benchmark,
    evaluate_reference_sanity_gate,
)
from src.optimizers.ecpf_arms import (
    C1_ARMS,
    CHECKPOINT_FRACTIONS,
    DEFAULT_ALPHA_FEAS,
    DEFAULT_ALPHA_PRUNE,
    DEFAULT_C_TOT,
    DEFAULT_N_CAND,
    DEFAULT_N_INIT,
    PROGRESSIVE_RUNGS,
    compute_array_sha256,
    evaluate_incumbent_trajectory_on_ground_truth,
    generate_paired_cheap_feasible_init,
    replay_c1_arm,
    run_c1_arm,
)

C1_ROOT = Path(__file__).resolve().parents[1]
C1_SCHEMA_VERSION: int = 1
C1_QUAL_SEEDS: Tuple[int, ...] = tuple(range(15))
BOOTSTRAP_N_RESAMPLES: int = 100_000
BOOTSTRAP_SEED: int = 20261205

RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{1,63}")

C1_CODE_FILES: Tuple[str, ...] = (
    "__init__.py",
    "src/__init__.py",
    "src/benchmarks/__init__.py",
    "src/benchmarks/stochastic_ops_benchmarks.py",
    "src/models/__init__.py",
    "src/models/betting_cs_and_hetgp.py",
    "src/optimizers/__init__.py",
    "src/optimizers/ecpf_arms.py",
    "experiments/__init__.py",
    "experiments/run_c1_qual_probe.py",
    "experiments/dispatch_c1_cluster.py",
)
C1_CODE_EXCLUDED_DIRS = frozenset({"__pycache__", ".pytest_cache", "results"})

C1_QUAL_SPEC_CONTRACT: Dict[str, Any] = {
    "schema_version": C1_SCHEMA_VERSION,
    "candidate": "ECPF-SCBO",
    "cells": [{"domain": d, "regime": r} for d, r in C1_CELLS],
    "seeds": list(C1_QUAL_SEEDS),
    "arms": list(C1_ARMS),
    "C_tot": DEFAULT_C_TOT,
    "full_R": DEFAULT_FULL_R,
    "R_test": DEFAULT_R_TEST,
    "n_init": DEFAULT_N_INIT,
    "n_cand": DEFAULT_N_CAND,
    "progressive_rungs": list(PROGRESSIVE_RUNGS),
    "checkpoint_fractions": list(CHECKPOINT_FRACTIONS),
    "alpha_feas": DEFAULT_ALPHA_FEAS,
    "alpha_prune": DEFAULT_ALPHA_PRUNE,
    "bootstrap_n_resamples": BOOTSTRAP_N_RESAMPLES,
    "bootstrap_seed": BOOTSTRAP_SEED,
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
        os.link(tmp, out_p)
    finally:
        tmp.unlink(missing_ok=True)


def is_c1_code_path(rel: str) -> bool:
    path = Path(rel)
    return rel.endswith(".py") and not C1_CODE_EXCLUDED_DIRS.intersection(path.parts[:-1])


def _update_code_digest(h: Any, rel: str, content: bytes) -> None:
    h.update(os.fsencode(rel))
    h.update(b"\0")
    h.update(content)
    h.update(b"\0")


def compute_code_sha256(repo_root: Path = C1_ROOT) -> str:
    def fail_on_walk_error(exc: OSError) -> None:
        raise exc

    code_paths = set()
    for root, dirs, files in os.walk(repo_root, onerror=fail_on_walk_error):
        dirs[:] = [d for d in dirs if d not in C1_CODE_EXCLUDED_DIRS]
        for name in files:
            rel = (Path(root) / name).relative_to(repo_root).as_posix()
            if is_c1_code_path(rel):
                code_paths.add(rel)
    missing = sorted(set(C1_CODE_FILES) - code_paths)
    if missing:
        raise FileNotFoundError(f"Missing Candidate 1 code files for digest: {missing}")
    h = hashlib.sha256()
    for rel in sorted(code_paths):
        _update_code_digest(h, rel, (repo_root / rel).read_bytes())
    return h.hexdigest()


def compute_spec_sha256(repo_root: Path = C1_ROOT) -> str:
    h = hashlib.sha256()
    canonical = json.dumps(C1_QUAL_SPEC_CONTRACT, sort_keys=True, separators=(",", ":"), allow_nan=False)
    h.update(b"C1_QUAL_SPEC_CONTRACT\0")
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


def build_c1_jobs_payload(seeds: Sequence[int] = C1_QUAL_SEEDS) -> str:
    items = [{"domain": dom, "regime": reg, "seed": int(s)} for dom, reg in C1_CELLS for s in seeds]
    return "\n".join(json.dumps(it) for it in items) + "\n"


def compute_jobs_sha256(jobs_payload: str) -> str:
    return hashlib.sha256(jobs_payload.encode("utf-8")).hexdigest()


def build_c1_manifest(
    run_id: str,
    repo_root: Path = C1_ROOT,
    seeds: Sequence[int] = C1_QUAL_SEEDS,
    C_tot: int = DEFAULT_C_TOT,
    full_R: int = DEFAULT_FULL_R,
    R_test: int = DEFAULT_R_TEST,
    n_init: int = DEFAULT_N_INIT,
    n_cand: int = DEFAULT_N_CAND,
    alpha_feas: float = DEFAULT_ALPHA_FEAS,
    alpha_prune: float = DEFAULT_ALPHA_PRUNE,
) -> Dict[str, Any]:
    clean_id = validate_run_id(run_id)
    jobs_payload = build_c1_jobs_payload(seeds)
    return {
        "schema_version": C1_SCHEMA_VERSION,
        "run_id": clean_id,
        "code_sha256": compute_code_sha256(repo_root),
        "spec_sha256": compute_spec_sha256(repo_root),
        "jobs_sha256": compute_jobs_sha256(jobs_payload),
        "cells": [{"domain": d, "regime": r} for d, r in C1_CELLS],
        "seeds": [int(s) for s in seeds],
        "arms": list(C1_ARMS),
        "C_tot": int(C_tot),
        "full_R": int(full_R),
        "R_test": int(R_test),
        "n_init": int(n_init),
        "n_cand": int(n_cand),
        "alpha_feas": float(alpha_feas),
        "alpha_prune": float(alpha_prune),
        "expected_total_shards": len(C1_CELLS) * len(seeds),
        "bootstrap_n_resamples": BOOTSTRAP_N_RESAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
    }


def run_c1_shard(
    domain: str,
    regime: str,
    seed: int,
    *,
    run_id: str = "local_dev",
    code_sha256: Optional[str] = None,
    spec_sha256: Optional[str] = None,
    jobs_sha256: Optional[str] = None,
    C_tot: int = DEFAULT_C_TOT,
    full_R: int = DEFAULT_FULL_R,
    R_test: int = DEFAULT_R_TEST,
    n_init: int = DEFAULT_N_INIT,
    n_cand: int = DEFAULT_N_CAND,
    alpha_feas: float = DEFAULT_ALPHA_FEAS,
    alpha_prune: float = DEFAULT_ALPHA_PRUNE,
    repo_root: Path = C1_ROOT,
) -> Dict[str, Any]:
    """Execute all 5 paired arms on one `(domain, regime, seed)` shard."""
    t0 = time.perf_counter()
    c_sha = code_sha256 if code_sha256 is not None else compute_code_sha256(repo_root)
    s_sha = spec_sha256 if spec_sha256 is not None else compute_spec_sha256(repo_root)
    j_sha = jobs_sha256 if jobs_sha256 is not None else compute_jobs_sha256(build_c1_jobs_payload())

    bench_ref = build_c1_benchmark(domain, regime, full_R=full_R, R_test=R_test)
    X_init_ref = generate_paired_cheap_feasible_init(bench_ref, n_init, seed)
    expected_x_sha = compute_array_sha256(X_init_ref)

    arms_out: Dict[str, Any] = {}
    for arm_name in C1_ARMS:
        bench = build_c1_benchmark(domain, regime, full_R=full_R, R_test=R_test)
        res = run_c1_arm(
            arm_name,
            bench,
            seed,
            C_tot=C_tot,
            n_init=n_init,
            n_cand=n_cand,
            alpha_feas=alpha_feas,
            alpha_prune=alpha_prune,
        )
        if res["x_init_sha256"] != expected_x_sha:
            raise RuntimeError(f"Paired x_init_sha256 mismatch in {arm_name}")
        X_a = np.asarray(res["raw_receipt"]["X_obs"], dtype=np.float64)
        if not np.array_equal(X_a[:n_init], X_init_ref):
            raise RuntimeError(f"Paired X_init array mismatch in {arm_name}")
        arms_out[arm_name] = res

    return {
        "schema_version": C1_SCHEMA_VERSION,
        "run_id": validate_run_id(run_id),
        "domain": domain,
        "regime": regime,
        "seed": int(seed),
        "C_tot": int(C_tot),
        "full_R": int(full_R),
        "R_test": int(R_test),
        "n_init": int(n_init),
        "n_cand": int(n_cand),
        "alpha_feas": float(alpha_feas),
        "alpha_prune": float(alpha_prune),
        "x_init_sha256": expected_x_sha,
        "code_sha256": c_sha,
        "spec_sha256": s_sha,
        "jobs_sha256": j_sha,
        "wall_sec_shard": float(time.perf_counter() - t0),
        "arms": arms_out,
    }


def _require_replay_match(got: Any, expected: Any, field: str, *, atol: float = 0.0) -> None:
    """Compare a receipt with generated JSON without implicit scalar coercions."""
    if isinstance(expected, dict):
        if not isinstance(got, dict) or got.keys() != expected.keys():
            raise ValueError(f"{field}: missing or unexpected fields")
        for k, v in expected.items():
            _require_replay_match(got[k], v, f"{field}.{k}", atol=atol)
        return
    if isinstance(expected, list):
        if not isinstance(got, list) or len(got) != len(expected):
            raise ValueError(f"{field}: expected a list of length {len(expected)}")
        for i, (a, b) in enumerate(zip(got, expected)):
            _require_replay_match(a, b, f"{field}[{i}]", atol=atol)
        return
    if isinstance(expected, bool) or expected is None:
        matches = got is expected
    elif isinstance(expected, int):
        matches = _is_strict_int(got) and got == expected
    elif isinstance(expected, float):
        matches = _is_strict_finite_num(got) and abs(float(got) - expected) <= atol
    else:
        matches = isinstance(got, str) and got == expected
    if not matches:
        raise ValueError(f"{field}: {got!r} != replayed {expected!r}")


def _verify_arm_receipt(
    a_obj: Any,
    arm_name: str,
    bench: StochasticOpsBenchmark,
    seed: int,
    C_tot: int,
    n_init: int,
    expected_X_init: np.ndarray,
    expected_x_sha: str,
    *,
    alpha_feas: float,
    alpha_prune: float,
    n_cand: int,
) -> Dict[str, Any]:
    """Replay arm decisions from proposals, then score only reconstructed events."""
    if not isinstance(a_obj, dict):
        raise ValueError("receipt is not a JSON object")
    if a_obj.get("x_init_sha256") != expected_x_sha:
        raise ValueError("arm x_init_sha256 mismatch")
    for k_a, exp_a in (("alpha_feas", alpha_feas), ("alpha_prune", alpha_prune)):
        if k_a in a_obj:
            _require_replay_match(a_obj.get(k_a), exp_a, f"arm.{k_a}", atol=1e-15)
    raw = a_obj.get("raw_receipt")
    if not isinstance(raw, dict):
        raise ValueError("missing raw_receipt")

    cand_recs = raw.get("candidate_records")
    if not isinstance(cand_recs, list) or len(cand_recs) < n_init:
        raise ValueError(f"expected >= {n_init} candidate_records")
    n_obs = len(cand_recs)

    X_obs = _strict_float_array(raw.get("X_obs"), (n_obs, bench.dim), "X_obs")
    if np.any((X_obs < 0.0) | (X_obs > 1.0)):
        raise ValueError("X_obs outside [0, 1]^d")
    if not np.array_equal(X_obs[:n_init], expected_X_init):
        raise ValueError(f"X_obs[:{n_init}] failed exact paired X_init check")
    for label, holder in (("raw_receipt", raw), ("arm", a_obj)):
        _require_replay_match(holder.get("total_replications_used"), C_tot, f"{label}.total_replications_used")

    # These are the only inputs to the evaluation state machine. Receipt
    # decisions, charged reps, pairing indices and finalist ranks cannot steer it.
    replayed, events = replay_c1_arm(
        arm_name, bench, seed, expected_X_init, X_obs,
        C_tot=C_tot, alpha_feas=alpha_feas, alpha_prune=alpha_prune, n_cand=n_cand,
    )
    cum_reps = replayed["total_replications_used"]
    if cum_reps != C_tot:
        raise ValueError(f"replay did not consume the full budget: {cum_reps} != {C_tot}")
    if np.any(np.asarray(replayed["g_cheap_obs"]) > 1e-12):
        raise ValueError("X_obs contains a cheap-constraint violation")
    for key, shape, atol in (
        ("f_mean_obs", (n_obs,), 1e-11),
        ("f_var_obs", (n_obs,), 1e-11),
        ("g_exp_mean_obs", (n_obs, 2), 1e-11),
        ("g_exp_var_obs", (n_obs, 2), 1e-11),
        ("g_cheap_obs", (n_obs, 1), 1e-12),
    ):
        got = _strict_float_array(raw.get(key), shape, key)
        if not np.allclose(got, replayed[key], atol=atol, rtol=0.0):
            raise ValueError(f"{key}: replayed sample moments mismatch")
    for key, atol in (("candidate_records", 0.0), ("verify_records", 1e-11), ("incumbent_events", 1e-12)):
        _require_replay_match(raw.get(key), replayed[key], key, atol=atol)

    recon_gt = evaluate_incumbent_trajectory_on_ground_truth(bench, events, C_tot)
    for k_num in (
        "final_f_true",
        "final_true_feas_obj",
        "final_feas_margin_over_floor",
        "anytime_true_feas_auc",
        "anytime_feas_margin_auc",
        "final_max_true_violation",
    ):
        cached = a_obj.get(k_num)
        if not _is_strict_finite_num(cached) or abs(float(cached) - float(recon_gt[k_num])) > 1e-9:
            raise ValueError(f"cached {k_num}={cached!r} != replayed {recon_gt[k_num]}")
    for k_bool in (
        "true_feasible_at_end",
        "claimed_certified_at_end",
        "false_certification_violation",
        "any_false_certification_in_trajectory",
    ):
        if a_obj.get(k_bool) is not recon_gt[k_bool]:
            raise ValueError(f"cached {k_bool} mismatch against R_test replay")

    _require_replay_match(a_obj.get("checkpoints"), recon_gt["checkpoints"], "checkpoints", atol=1e-9)

    wall_sec = a_obj.get("wall_sec", 0.0)
    if not _is_strict_finite_num(wall_sec) or float(wall_sec) < 0.0:
        raise ValueError("expected nonnegative finite wall_sec")

    return {
        "final_f_true": float(recon_gt["final_f_true"]),
        "final_true_feas_obj": float(recon_gt["final_true_feas_obj"]),
        "final_feas_margin_over_floor": float(recon_gt["final_feas_margin_over_floor"]),
        "anytime_true_feas_auc": float(recon_gt["anytime_true_feas_auc"]),
        "anytime_feas_margin_auc": float(recon_gt["anytime_feas_margin_auc"]),
        "final_max_true_violation": float(recon_gt["final_max_true_violation"]),
        "true_feasible_at_end": bool(recon_gt["true_feasible_at_end"]),
        "claimed_certified_at_end": bool(recon_gt["claimed_certified_at_end"]),
        "false_certification_violation": bool(recon_gt["false_certification_violation"]),
        "any_false_certification_in_trajectory": bool(recon_gt["any_false_certification_in_trajectory"]),
        "total_replications_used": int(cum_reps),
        "n_candidates_screened": int(n_obs),
        "mean_reps_per_candidate": float(cum_reps / max(1, n_obs)),
        "wall_sec": float(wall_sec),
        "checkpoints": recon_gt["checkpoints"],
    }


def _reconstruct_and_verify_shard(
    shard_obj: Dict[str, Any],
    manifest: Dict[str, Any],
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    errs: List[str] = []
    if not _is_strict_int(shard_obj.get("schema_version")) or shard_obj["schema_version"] != C1_SCHEMA_VERSION:
        return None, [f"Invalid schema_version={shard_obj.get('schema_version')!r}"]
    if shard_obj.get("run_id") != manifest["run_id"]:
        errs.append(f"run_id mismatch: {shard_obj.get('run_id')!r} != {manifest['run_id']!r}")
    for sha_k in ("code_sha256", "spec_sha256", "jobs_sha256"):
        if shard_obj.get(sha_k) != manifest[sha_k]:
            errs.append(f"{sha_k} mismatch: {shard_obj.get(sha_k)!r} != {manifest[sha_k]!r}")

    dom = shard_obj.get("domain")
    reg = shard_obj.get("regime")
    seed = shard_obj.get("seed")
    if not isinstance(dom, str) or not isinstance(reg, str) or (dom, reg) not in C1_CELLS or not _is_strict_int(seed):
        return None, errs + [f"Invalid shard key ({dom!r}, {reg!r}, {seed!r})"]
    if seed not in manifest["seeds"]:
        return None, errs + [f"Unexpected shard seed {seed}"]

    C_tot = int(manifest["C_tot"])
    full_R = int(manifest["full_R"])
    R_test = int(manifest["R_test"])
    n0 = int(manifest["n_init"])
    nc = int(manifest["n_cand"])
    for k_i, exp_i in (("C_tot", C_tot), ("full_R", full_R), ("R_test", R_test), ("n_init", n0), ("n_cand", nc)):
        if not _is_strict_int(shard_obj.get(k_i)) or int(shard_obj[k_i]) != exp_i:
            errs.append(f"Shard {k_i}={shard_obj.get(k_i)!r} != {exp_i}")

    alpha_feas = float(manifest["alpha_feas"])
    alpha_prune = float(manifest["alpha_prune"])
    for key, expected in (("alpha_feas", alpha_feas), ("alpha_prune", alpha_prune)):
        try:
            _require_replay_match(shard_obj.get(key), expected, f"Shard {key}", atol=1e-15)
        except ValueError as exc:
            errs.append(str(exc))
    if errs:
        return None, errs

    bench = build_c1_benchmark(dom, reg, full_R=full_R, R_test=R_test)
    expected_X_init = generate_paired_cheap_feasible_init(bench, n0, int(seed))
    expected_x_sha = compute_array_sha256(expected_X_init)
    if shard_obj.get("x_init_sha256") != expected_x_sha:
        errs.append(f"Shard x_init_sha256={shard_obj.get('x_init_sha256')!r} != expected {expected_x_sha!r}")

    arms_dict = shard_obj.get("arms")
    if not isinstance(arms_dict, dict) or set(arms_dict.keys()) != set(C1_ARMS):
        return None, errs + ["Missing or unexpected arms in shard"]
    if errs:
        return None, errs

    verified_arms: Dict[str, Any] = {}
    for arm_name in C1_ARMS:
        try:
            verified_arms[arm_name] = _verify_arm_receipt(
                arms_dict[arm_name], arm_name, bench, int(seed), C_tot, n0, expected_X_init, expected_x_sha,
                alpha_feas=alpha_feas, alpha_prune=alpha_prune, n_cand=nc,
            )
        except ValueError as exc:
            errs.append(f"{arm_name}: {exc}")

    wall_sec = shard_obj.get("wall_sec_shard", 0.0)
    if not _is_strict_finite_num(wall_sec) or float(wall_sec) < 0.0:
        errs.append("expected finite nonnegative wall_sec_shard")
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


def aggregate_c1_qual_probe(
    shards_dir: Path,
    manifest_path: Path,
    *,
    repo_root: Path = C1_ROOT,
    verify_live_digests: bool = True,
    allow_custom_cohort: bool = False,
) -> Dict[str, Any]:
    """Verify frozen Candidate 1 qualification contract, replay all receipts, and score pass gates."""
    if not manifest_path.exists():
        return {"verdict": "INVALID_COHORT", "cohort_complete": False, "violations": [f"Missing manifest: {manifest_path}"]}
    if not shards_dir.exists() or not shards_dir.is_dir():
        return {"verdict": "INVALID_COHORT", "cohort_complete": False, "violations": [f"Missing shards_dir: {shards_dir}"]}

    try:
        manifest = _load_strict_json_object(manifest_path)
    except Exception as exc:
        return {"verdict": "INVALID_COHORT", "cohort_complete": False, "violations": [f"Invalid manifest JSON: {exc}"]}

    violations: List[str] = []
    if not _is_strict_int(manifest.get("schema_version")) or manifest["schema_version"] != C1_SCHEMA_VERSION:
        violations.append(f"Invalid manifest schema_version: {manifest.get('schema_version')!r}")
    try:
        validate_run_id(manifest.get("run_id"))
    except ValueError as exc:
        violations.append(str(exc))
    if manifest.get("cells") != C1_QUAL_SPEC_CONTRACT["cells"]:
        violations.append("Manifest cells must match canonical C1_CELLS")
    if manifest.get("arms") != list(C1_ARMS):
        violations.append("Manifest arms must match canonical C1_ARMS")

    seeds_expected = manifest.get("seeds")
    if not isinstance(seeds_expected, list) or not seeds_expected or not all(
        _is_strict_int(s) and s >= 0 for s in seeds_expected
    ):
        violations.append("Manifest seeds must be a nonempty list of nonnegative integers")
        seeds_expected = []
    else:
        if len(set(seeds_expected)) != len(seeds_expected):
            violations.append("Manifest contains duplicate seeds")
        canonical_jobs_sha = compute_jobs_sha256(build_c1_jobs_payload(seeds_expected))
        if manifest.get("jobs_sha256") != canonical_jobs_sha:
            violations.append(f"Manifest jobs_sha256={manifest.get('jobs_sha256')!r} != canonical {canonical_jobs_sha}")
    if not allow_custom_cohort and seeds_expected != list(C1_QUAL_SEEDS):
        violations.append(f"Manifest seeds must match frozen qualification seeds {list(C1_QUAL_SEEDS)}")

    for field, default in (
        ("C_tot", DEFAULT_C_TOT),
        ("full_R", DEFAULT_FULL_R),
        ("R_test", DEFAULT_R_TEST),
        ("n_init", DEFAULT_N_INIT),
        ("n_cand", DEFAULT_N_CAND),
    ):
        val = manifest.get(field)
        if not _is_strict_int(val) or val <= 0:
            violations.append(f"Manifest {field} must be a positive integer, got {val!r}")
        elif not allow_custom_cohort and val != default:
            violations.append(f"Manifest {field}={val} != frozen qualification {default}")

    for f_alpha, def_a in (("alpha_feas", DEFAULT_ALPHA_FEAS), ("alpha_prune", DEFAULT_ALPHA_PRUNE)):
        v_a = manifest.get(f_alpha)
        if not _is_strict_finite_num(v_a) or not (0.0 < float(v_a) < 1.0):
            violations.append(f"Manifest {f_alpha}={v_a!r} invalid")
        elif not allow_custom_cohort and abs(float(v_a) - def_a) > 1e-12:
            violations.append(f"Manifest {f_alpha}={v_a} != frozen {def_a}")

    expected_count = len(C1_CELLS) * len(seeds_expected) if allow_custom_cohort else 60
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

    expected_keys = {(d, r, s) for d, r in C1_CELLS for s in seeds_expected}
    seen_keys: set[Tuple[str, str, int]] = set()
    by_cell: Dict[Tuple[str, str], Dict[int, Dict[str, Any]]] = {c: {} for c in C1_CELLS}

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
    boot_idx_cell = boot_rng.integers(0, n_seeds, size=(BOOTSTRAP_N_RESAMPLES, n_seeds))
    n_dom_pairs = len(ALL_REGIMES) * n_seeds

    def balanced_domain_ci(contrast: np.ndarray) -> Dict[str, Any]:
        # Rows are in regime-major order, with the same seed order in each row.
        seed_block_means = contrast.reshape(len(ALL_REGIMES), n_seeds).mean(axis=0)
        return _paired_bootstrap_ci(seed_block_means, boot_idx_cell)

    cells_summary: Dict[str, Any] = {}
    cell_arm_arrays: Dict[Tuple[str, str], Dict[str, Dict[str, np.ndarray]]] = {}
    cell_refs: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for dom, reg in C1_CELLS:
        cell_key = f"{dom}/{reg}"
        bench = build_c1_benchmark(dom, reg, full_R=int(manifest["full_R"]), R_test=int(manifest["R_test"]))
        sanity = evaluate_reference_sanity_gate(bench, n_sobol_probe=256, seed=BOOTSTRAP_SEED)
        cell_refs[(dom, reg)] = sanity

        arm_arrays: Dict[str, Dict[str, np.ndarray]] = {}
        arms_summary: Dict[str, Any] = {}
        for arm_name in C1_ARMS:
            recs = [by_cell[(dom, reg)][s]["arms"][arm_name] for s in seeds_expected]
            f_feas = np.array([r["final_true_feas_obj"] for r in recs], dtype=np.float64)
            f_marg = np.array([r["final_feas_margin_over_floor"] for r in recs], dtype=np.float64)
            auc_v = np.array([r["anytime_true_feas_auc"] for r in recs], dtype=np.float64)
            auc_m = np.array([r["anytime_feas_margin_auc"] for r in recs], dtype=np.float64)
            f_unpenalized = np.array([r["final_f_true"] for r in recs], dtype=np.float64)
            t_feas = np.array([1.0 if r["true_feasible_at_end"] else 0.0 for r in recs], dtype=np.float64)
            c_end = np.array([1.0 if r["claimed_certified_at_end"] else 0.0 for r in recs], dtype=np.float64)
            f_cert = np.array([1.0 if r["false_certification_violation"] else 0.0 for r in recs], dtype=np.float64)
            any_fc = np.array([1.0 if r["any_false_certification_in_trajectory"] else 0.0 for r in recs], dtype=np.float64)
            n_scr = np.array([float(r["n_candidates_screened"]) for r in recs], dtype=np.float64)
            m_rep = np.array([r["mean_reps_per_candidate"] for r in recs], dtype=np.float64)
            w_sec = np.array([r["wall_sec"] for r in recs], dtype=np.float64)

            arm_arrays[arm_name] = {
                "final_true_feas_obj": f_feas,
                "final_feas_margin_over_floor": f_marg,
                "anytime_true_feas_auc": auc_v,
                "anytime_feas_margin_auc": auc_m,
                "false_cert": f_cert,
                "any_false_cert": any_fc,
                "true_feas": t_feas,
            }
            arms_summary[arm_name] = {
                "final_true_feas_obj_mean": float(np.mean(f_feas)),
                "final_true_feas_obj_std": float(np.std(f_feas, ddof=1)) if n_seeds > 1 else 0.0,
                "final_true_feas_obj_median": float(np.median(f_feas)),
                "final_feas_margin_over_floor_mean": float(np.mean(f_marg)),
                "anytime_true_feas_auc_mean": float(np.mean(auc_v)),
                "anytime_true_feas_auc_std": float(np.std(auc_v, ddof=1)) if n_seeds > 1 else 0.0,
                "anytime_feas_margin_auc_mean": float(np.mean(auc_m)),
                "final_f_true_unpenalized_mean": float(np.mean(f_unpenalized)),
                "true_feasible_at_end_rate": float(np.mean(t_feas)),
                "claimed_certified_at_end_rate": float(np.mean(c_end)),
                "false_certification_rate": float(np.mean(f_cert)),
                "any_trajectory_false_certification_rate": float(np.mean(any_fc)),
                "n_candidates_screened_mean": float(np.mean(n_scr)),
                "mean_reps_per_candidate_mean": float(np.mean(m_rep)),
                "wall_sec_mean": float(np.mean(w_sec)),
            }

        cell_arm_arrays[(dom, reg)] = arm_arrays
        prim = "ECPF-SCBO"
        contrasts_final: Dict[str, Any] = {}
        contrasts_auc: Dict[str, Any] = {}
        for ctrl in (
            "Full-R-SAAS-SCBO",
            "Certified-Full-R-SAAS-SCBO",
            "Certified-Fixed-Low-r-Verify",
            "Uncertified-Progressive-SCBO",
        ):
            contrasts_final[f"{prim}_minus_{ctrl}"] = _paired_bootstrap_ci(
                arm_arrays[prim]["final_true_feas_obj"] - arm_arrays[ctrl]["final_true_feas_obj"], boot_idx_cell
            )
            contrasts_auc[f"{prim}_minus_{ctrl}"] = _paired_bootstrap_ci(
                arm_arrays[prim]["anytime_true_feas_auc"] - arm_arrays[ctrl]["anytime_true_feas_auc"], boot_idx_cell
            )
        mid_val = float(sanity["references"]["midpoint_0p5"]["true_feas_obj"])
        nom_val = float(sanity["references"]["nominal_policy"]["true_feas_obj"])
        contrasts_final[f"{prim}_minus_midpoint_0p5"] = _paired_bootstrap_ci(
            arm_arrays[prim]["final_true_feas_obj"] - mid_val, boot_idx_cell
        )
        contrasts_final[f"{prim}_minus_nominal_policy"] = _paired_bootstrap_ci(
            arm_arrays[prim]["final_true_feas_obj"] - nom_val, boot_idx_cell
        )

        cells_summary[cell_key] = {
            "domain": dom,
            "regime": reg,
            "n_seeds": n_seeds,
            "reference_sanity": sanity,
            "arms": arms_summary,
            "paired_contrasts_final_true_feas_obj": contrasts_final,
            "paired_contrasts_anytime_true_feas_auc": contrasts_auc,
        }

    # Domain-pooled summaries (30 paired runs per domain across Regime A + Regime B) & Hard Gates
    domains_summary: Dict[str, Any] = {}
    gate1_checks: Dict[str, bool] = {}
    gate2_checks: Dict[str, bool] = {}
    gate3_checks: Dict[str, bool] = {}
    gate4_checks: Dict[str, bool] = {}

    alpha_f = float(manifest["alpha_feas"])
    all_ecpf_fc: List[np.ndarray] = []
    all_ecpf_any_fc: List[np.ndarray] = []

    for dom in ALL_DOMAINS:
        prim = "ECPF-SCBO"
        dom_contrasts_final: Dict[str, Any] = {}
        dom_contrasts_auc: Dict[str, Any] = {}
        ecpf_f = np.concatenate([cell_arm_arrays[(dom, r)][prim]["final_true_feas_obj"] for r in ALL_REGIMES])
        ecpf_m = np.concatenate([cell_arm_arrays[(dom, r)][prim]["final_feas_margin_over_floor"] for r in ALL_REGIMES])
        ecpf_a = np.concatenate([cell_arm_arrays[(dom, r)][prim]["anytime_true_feas_auc"] for r in ALL_REGIMES])
        ecpf_fc = np.concatenate([cell_arm_arrays[(dom, r)][prim]["false_cert"] for r in ALL_REGIMES])
        all_ecpf_fc.append(ecpf_fc)
        ecpf_any_fc = np.concatenate([cell_arm_arrays[(dom, r)][prim]["any_false_cert"] for r in ALL_REGIMES])
        all_ecpf_any_fc.append(ecpf_any_fc)
        ecpf_any_fc_mean = float(np.mean(ecpf_any_fc))

        for ctrl in (
            "Full-R-SAAS-SCBO",
            "Certified-Full-R-SAAS-SCBO",
            "Certified-Fixed-Low-r-Verify",
            "Uncertified-Progressive-SCBO",
        ):
            ctrl_f = np.concatenate([cell_arm_arrays[(dom, r)][ctrl]["final_true_feas_obj"] for r in ALL_REGIMES])
            ctrl_a = np.concatenate([cell_arm_arrays[(dom, r)][ctrl]["anytime_true_feas_auc"] for r in ALL_REGIMES])
            dom_contrasts_final[f"{prim}_minus_{ctrl}"] = balanced_domain_ci(ecpf_f - ctrl_f)
            dom_contrasts_auc[f"{prim}_minus_{ctrl}"] = balanced_domain_ci(ecpf_a - ctrl_a)

        mid_vec = np.concatenate(
            [
                np.full(n_seeds, float(cell_refs[(dom, r)]["references"]["midpoint_0p5"]["true_feas_obj"]))
                for r in ALL_REGIMES
            ]
        )
        nom_vec = np.concatenate(
            [
                np.full(n_seeds, float(cell_refs[(dom, r)]["references"]["nominal_policy"]["true_feas_obj"]))
                for r in ALL_REGIMES
            ]
        )
        dom_contrasts_final[f"{prim}_minus_midpoint_0p5"] = balanced_domain_ci(ecpf_f - mid_vec)
        dom_contrasts_final[f"{prim}_minus_nominal_policy"] = balanced_domain_ci(ecpf_f - nom_vec)

        # Gates 1 and 2 require significant AUC improvement and terminal non-inferiority.
        def wins_auc_and_not_worse_at_end(control: str) -> bool:
            key = f"{prim}_minus_{control}"
            return bool(dom_contrasts_auc[key]["ci95_low"] > 0.0 and dom_contrasts_final[key]["mean"] >= 0.0)

        gate1_checks[f"{dom}__beat_Certified_Full_R"] = wins_auc_and_not_worse_at_end("Certified-Full-R-SAAS-SCBO")
        gate1_checks[f"{dom}__beat_Full_R_empirical"] = wins_auc_and_not_worse_at_end("Full-R-SAAS-SCBO")

        fix_any_fc_mean = float(
            np.mean(np.concatenate([cell_arm_arrays[(dom, r)]["Certified-Fixed-Low-r-Verify"]["any_false_cert"] for r in ALL_REGIMES]))
        )
        fix_feas_mean = float(
            np.mean(np.concatenate([cell_arm_arrays[(dom, r)]["Certified-Fixed-Low-r-Verify"]["true_feas"] for r in ALL_REGIMES]))
        )
        ecpf_feas_mean = float(
            np.mean(np.concatenate([cell_arm_arrays[(dom, r)][prim]["true_feas"] for r in ALL_REGIMES]))
        )
        gate2_checks[f"{dom}__win_auc_lcb_gt_0_and_terminal_noninferior"] = wins_auc_and_not_worse_at_end(
            "Certified-Fixed-Low-r-Verify"
        )
        gate2_checks[f"{dom}__safer_or_equal_feasibility"] = bool(
            ecpf_any_fc_mean <= fix_any_fc_mean + 1e-12 and ecpf_feas_mean >= fix_feas_mean
        )

        # Gate 3: Safety is assessed over all certification claims, not only the terminal one.
        unc_any_fc_mean = float(
            np.mean(np.concatenate([cell_arm_arrays[(dom, r)]["Uncertified-Progressive-SCBO"]["any_false_cert"] for r in ALL_REGIMES]))
        )
        gate3_checks[f"{dom}__ecpf_trajectory_false_cert_le_alpha"] = bool(ecpf_any_fc_mean <= alpha_f + 1e-12)
        gate3_checks[f"{dom}__uncertified_strictly_violates_safety"] = bool(
            unc_any_fc_mean > alpha_f and ecpf_any_fc_mean < unc_any_fc_mean
        )

        for ref_name in ("midpoint_0p5", "nominal_policy"):
            gate4_checks[f"{dom}__beat_{ref_name}"] = bool(
                dom_contrasts_final[f"{prim}_minus_{ref_name}"]["ci95_low"] > 0.0
            )

        domains_summary[dom] = {
            "n_paired_runs": n_dom_pairs,
            "bootstrap_scheme": "seed_block_paired_balanced_regimes",
            "ecpf_final_true_feas_obj_mean": float(np.mean(ecpf_f)),
            "ecpf_final_feas_margin_over_floor_mean": float(np.mean(ecpf_m)),
            "ecpf_anytime_true_feas_auc_mean": float(np.mean(ecpf_a)),
            "ecpf_false_certification_rate": float(np.mean(ecpf_fc)),
            "ecpf_trajectory_false_certification_rate": ecpf_any_fc_mean,
            "ecpf_true_feasible_rate": ecpf_feas_mean,
            "paired_contrasts_final_true_feas_obj": dom_contrasts_final,
            "paired_contrasts_anytime_true_feas_auc": dom_contrasts_auc,
        }

    overall_ecpf_fc = float(np.mean(np.concatenate(all_ecpf_fc)))
    overall_ecpf_any_fc = float(np.mean(np.concatenate(all_ecpf_any_fc)))
    gate3_checks["overall__ecpf_trajectory_false_cert_le_alpha"] = bool(overall_ecpf_any_fc <= alpha_f + 1e-12)

    # Gate 4 also holds in every individual domain/regime cell.
    for dom, reg in C1_CELLS:
        cell_key = f"{dom}/{reg}"
        contrasts = cells_summary[cell_key]["paired_contrasts_final_true_feas_obj"]
        for ref_name in ("midpoint_0p5", "nominal_policy"):
            gate4_checks[f"{cell_key}__beat_{ref_name}"] = bool(
                contrasts[f"ECPF-SCBO_minus_{ref_name}"]["ci95_low"] > 0.0
            )

    p_g1 = all(gate1_checks.values())
    p_g2 = all(gate2_checks.values())
    p_g3 = all(gate3_checks.values())
    p_g4 = all(gate4_checks.values())
    all_pass = bool(p_g1 and p_g2 and p_g3 and p_g4)

    if allow_custom_cohort:
        verdict = "TEST_COHORT_NON_QUALIFYING"
    else:
        verdict = "C1_QUAL_PASS_PROMOTE_FULL_PAPER" if all_pass else "C1_QUAL_FAIL_ADVANCE_CANDIDATE_3"

    return {
        "schema_version": C1_SCHEMA_VERSION,
        "run_id": manifest["run_id"],
        "verdict": verdict,
        "cohort_complete": True,
        "n_shards_loaded": len(seen_keys),
        "expected_total_shards": len(expected_keys),
        "overall_ecpf_false_certification_rate": overall_ecpf_fc,
        "overall_ecpf_trajectory_false_certification_rate": overall_ecpf_any_fc,
        "code_sha256": manifest["code_sha256"],
        "spec_sha256": manifest["spec_sha256"],
        "jobs_sha256": manifest["jobs_sha256"],
        "qualification_gates": {
            "Gate1_beat_Full_R_and_Certified_Full_R": {"pass": p_g1, "checks": gate1_checks},
            "Gate2_beat_Certified_Fixed_Low_r_Verify": {"pass": p_g2, "checks": gate2_checks},
            "Gate3_beat_Uncertified_Progressive_and_safety": {"pass": p_g3, "checks": gate3_checks},
            "Gate4_midpoint_and_nominal_sanity": {"pass": p_g4, "checks": gate4_checks},
        },
        "domains": domains_summary,
        "cells": cells_summary,
    }


def _exec_shard_worker(
    payload: Tuple[str, str, int, str, str, str, str, str, int, int, int, int, int, float, float]
) -> str:
    dom, reg, seed, out_dir_s, run_id, c_sha, s_sha, j_sha, C_tot, full_R, R_test, n0, nc, af, ap = payload
    out_p = Path(out_dir_s) / f"c1_qual__{dom}__{reg}__s{seed:02d}.json"
    if out_p.exists():
        raise FileExistsError(f"Refusing to overwrite completed shard: {out_p}")
    sh = run_c1_shard(
        dom,
        reg,
        seed,
        run_id=run_id,
        code_sha256=c_sha,
        spec_sha256=s_sha,
        jobs_sha256=j_sha,
        C_tot=C_tot,
        full_R=full_R,
        R_test=R_test,
        n_init=n0,
        n_cand=nc,
        alpha_feas=af,
        alpha_prune=ap,
    )
    _write_json_exclusive(out_p, json.dumps(sh, allow_nan=False))
    f_ecpf = sh["arms"]["ECPF-SCBO"]["final_true_feas_obj"]
    f_cfull = sh["arms"]["Certified-Full-R-SAAS-SCBO"]["final_true_feas_obj"]
    f_cfix = sh["arms"]["Certified-Fixed-Low-r-Verify"]["final_true_feas_obj"]
    f_full = sh["arms"]["Full-R-SAAS-SCBO"]["final_true_feas_obj"]
    f_unc = sh["arms"]["Uncertified-Progressive-SCBO"]["final_true_feas_obj"]
    return (
        f"[C1-SHARD DONE] {dom}/{reg}/s{seed:02d} wall={sh['wall_sec_shard']:.1f}s "
        f"f_true_feas(ECPF={f_ecpf:.2f}, CertFix={f_cfix:.2f}, CertFull={f_cfull:.2f}, Full={f_full:.2f}, Unc={f_unc:.2f})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Candidate 1 (`ECPF-SCBO`) Qualification Probe")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sh = sub.add_parser("run-shard")
    p_sh.add_argument("--domain", required=True, choices=list(ALL_DOMAINS))
    p_sh.add_argument("--regime", required=True, choices=list(ALL_REGIMES))
    p_sh.add_argument("--seed", type=int, required=True)
    p_sh.add_argument("--out-json", required=True)
    p_sh.add_argument("--run-id", default="local_smoke")
    p_sh.add_argument("--C-tot", type=int, default=DEFAULT_C_TOT)
    p_sh.add_argument("--full-R", type=int, default=DEFAULT_FULL_R)
    p_sh.add_argument("--R-test", type=int, default=DEFAULT_R_TEST)
    p_sh.add_argument("--n-init", type=int, default=DEFAULT_N_INIT)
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
        sh = run_c1_shard(
            args.domain,
            args.regime,
            args.seed,
            run_id=args.run_id,
            C_tot=args.C_tot,
            full_R=args.full_R,
            R_test=args.R_test,
            n_init=args.n_init,
            n_cand=args.n_cand,
        )
        _write_json_exclusive(Path(args.out_json), json.dumps(sh, indent=2, allow_nan=False))
        print(f"[SHARD WRITTEN] {args.out_json} wall={sh['wall_sec_shard']:.2f}s", flush=True)

    elif args.cmd == "run-range":
        manifest = _load_strict_json_object(Path(args.manifest))
        if manifest.get("code_sha256") != compute_code_sha256(C1_ROOT):
            raise RuntimeError("Worker code_sha256 mismatch against manifest")
        if manifest.get("spec_sha256") != compute_spec_sha256(C1_ROOT):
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
                int(manifest["C_tot"]),
                int(manifest["full_R"]),
                int(manifest["R_test"]),
                int(manifest["n_init"]),
                int(manifest["n_cand"]),
                float(manifest["alpha_feas"]),
                float(manifest["alpha_prune"]),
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
        agg = aggregate_c1_qual_probe(Path(args.shards_dir), Path(args.manifest), verify_live_digests=True)
        if agg["verdict"] == "INVALID_COHORT":
            for violation in agg["violations"]:
                print(f"[C1 INVALID_COHORT] {violation}", file=sys.stderr)
            sys.exit(2)
        txt = json.dumps(agg, indent=2, allow_nan=False) + "\n"
        _write_json_exclusive(Path(args.out_json), txt)
        print(f"[C1 AGGREGATED] verdict={agg['verdict']} shards={agg.get('n_shards_loaded')} -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
