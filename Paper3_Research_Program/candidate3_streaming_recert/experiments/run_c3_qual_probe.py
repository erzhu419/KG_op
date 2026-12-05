"""60-Shard Qualification Probe Runner & Fail-Closed Receipt-Replay Aggregator (`SR-SWO`).

Qualification matrix:
  15 paired dev seeds (`0..14`) x 2 domains (`MultiEchelonInventory30D_Drift`,
  `StochasticServiceNetwork28D_Drift`) x 2 drift profiles
  (`DriftA_IrrelevantShift_Then_AbruptBreach`, `DriftB_TwoStage_MultiRegime_Shocks`)
  = 60 shards (300 arm runs across 5 fair paired arms), `K = 24` epochs, `n_obs = 48`
  live scenarios/epoch, `B_sim = 36,864` (`36 * 1,024`), `c_sw = 18.0`, `R_test = 20,000`,
  and `R_pop = 200,000` simultaneous familywise 99.9% Hoeffding regime-separation verification.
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

from src.benchmarks.nonstationary_ops_benchmarks import (
    ALL_DOMAINS,
    ALL_DRIFT_PROFILES,
    C3_CELLS,
    DEFAULT_B_SIM,
    DEFAULT_C_SW,
    DEFAULT_K_EPOCHS,
    DEFAULT_N_OBS_LIVE,
    DEFAULT_R_EVAL,
    DEFAULT_R_POP,
    DEFAULT_R_TEST,
    NonStationaryOpsBenchmark,
    build_c3_benchmark,
    evaluate_static_references_across_epochs,
    verify_c3_population_regime_separation,
)
from src.optimizers.sr_swo_arms import (
    C3_ARMS,
    DEFAULT_ALPHA_CERT,
    DEFAULT_ARL_THRESHOLD,
    DEFAULT_N_CAND_EP,
    PERIODIC_CHECKPOINT_EPOCHS,
    compute_array_sha256,
    replay_c3_arm,
    run_c3_arm,
)

C3_ROOT = Path(__file__).resolve().parents[1]
C3_SCHEMA_VERSION: int = 1
C3_QUAL_PASS_VERDICT = "C3_QUAL_PASS_PROMOTE_FULL_PAPER"
C3_QUAL_FAIL_VERDICT = "C3_QUAL_FAIL_EXHAUSTED_CANDIDATES"
C3_QUAL_SEEDS: Tuple[int, ...] = tuple(range(15))
BOOTSTRAP_N_RESAMPLES: int = 100_000
BOOTSTRAP_SEED: int = 20261206

RUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{1,63}")

C3_CODE_FILES: Tuple[str, ...] = (
    "src/__init__.py",
    "src/benchmarks/__init__.py",
    "src/benchmarks/nonstationary_ops_benchmarks.py",
    "src/models/__init__.py",
    "src/models/betting_edetector.py",
    "src/optimizers/__init__.py",
    "src/optimizers/sr_swo_arms.py",
    "experiments/__init__.py",
    "experiments/run_c3_qual_probe.py",
    "experiments/dispatch_c3_cluster.py",
)
C3_CODE_EXCLUDED_DIRS = frozenset({"__pycache__", ".pytest_cache", "results"})

C3_QUAL_SPEC_CONTRACT: Dict[str, Any] = {
    "schema_version": C3_SCHEMA_VERSION,
    "candidate": "SR-SWO",
    "cells": [{"domain": d, "drift_profile": p} for d, p in C3_CELLS],
    "seeds": list(C3_QUAL_SEEDS),
    "arms": list(C3_ARMS),
    "n_epochs": DEFAULT_K_EPOCHS,
    "n_obs_live": DEFAULT_N_OBS_LIVE,
    "B_sim": DEFAULT_B_SIM,
    "R_eval": DEFAULT_R_EVAL,
    "R_test": DEFAULT_R_TEST,
    "R_pop": DEFAULT_R_POP,
    "c_sw": DEFAULT_C_SW,
    "alpha_cert": DEFAULT_ALPHA_CERT,
    "arl_threshold": DEFAULT_ARL_THRESHOLD,
    "n_cand": DEFAULT_N_CAND_EP,
    "periodic_checkpoint_epochs": list(PERIODIC_CHECKPOINT_EPOCHS),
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
    """Validate nested JSON numeric array before NumPy coercion."""
    def check(value: Any, shape: Tuple[int, ...], path: str) -> None:
        if shape:
            if not isinstance(value, list) or len(value) != shape[0]:
                raise ValueError(f"{path}: expected list of length {shape[0]}")
            for idx, item in enumerate(value):
                check(item, shape[1:], f"{path}[{idx}]")
        elif not _is_strict_finite_num(value):
            raise ValueError(f"{path}: expected finite JSON number")

    check(raw, expected_shape, name)
    if expected_shape[0] == 0:
        return np.empty(expected_shape, dtype=np.float64)
    arr = np.asarray(raw, dtype=np.float64)
    if arr.shape != expected_shape or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: expected finite array of shape {expected_shape}")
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


def _load_strict_json_object(source: Path | bytes) -> Dict[str, Any]:
    def _no_dup(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key: {k!r}")
            out[k] = v
        return out

    def _reject_const(c: str) -> Any:
        raise ValueError(f"Non-finite JSON constant: {c!r}")

    payload = source.decode("utf-8") if isinstance(source, bytes) else source.read_text(encoding="utf-8")
    obj = json.loads(payload, object_pairs_hook=_no_dup, parse_constant=_reject_const)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object, got {type(obj).__name__}")
    bad = _find_nonfinite_recursive(obj)
    if bad:
        raise ValueError(f"Non-finite values: {bad[:3]}")
    return obj


def _write_json_exclusive(out_p: Path, payload_text: str) -> None:
    """Exclusive atomic hard-link publication with zero non-atomic fallback."""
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


def is_c3_code_path(rel: str) -> bool:
    path = Path(rel)
    return rel.endswith(".py") and not C3_CODE_EXCLUDED_DIRS.intersection(path.parts[:-1])


def _update_code_digest(h: Any, rel: str, content: bytes) -> None:
    h.update(os.fsencode(rel))
    h.update(b"\0")
    h.update(content)
    h.update(b"\0")


def compute_code_sha256(repo_root: Path = C3_ROOT) -> str:
    def fail_on_walk_error(exc: OSError) -> None:
        raise exc

    code_paths = set()
    for root, dirs, files in os.walk(repo_root, onerror=fail_on_walk_error):
        dirs[:] = [d for d in dirs if d not in C3_CODE_EXCLUDED_DIRS]
        for name in files:
            rel = (Path(root) / name).relative_to(repo_root).as_posix()
            if is_c3_code_path(rel):
                code_paths.add(rel)
    missing = sorted(set(C3_CODE_FILES) - code_paths)
    if missing:
        raise FileNotFoundError(f"Missing Candidate 3 code files for digest: {missing}")
    h = hashlib.sha256()
    for rel in sorted(code_paths):
        _update_code_digest(h, rel, (repo_root / rel).read_bytes())
    return h.hexdigest()


def compute_spec_sha256(repo_root: Path = C3_ROOT) -> str:
    h = hashlib.sha256()
    canonical = json.dumps(C3_QUAL_SPEC_CONTRACT, sort_keys=True, separators=(",", ":"), allow_nan=False)
    h.update(b"C3_QUAL_SPEC_CONTRACT\0")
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


def build_c3_jobs_payload(seeds: Sequence[int] = C3_QUAL_SEEDS) -> str:
    items = [
        {"domain": dom, "drift_profile": prof, "seed": int(s)}
        for dom, prof in C3_CELLS
        for s in seeds
    ]
    return "\n".join(json.dumps(it) for it in items) + "\n"


def compute_jobs_sha256(jobs_payload: str) -> str:
    return hashlib.sha256(jobs_payload.encode("utf-8")).hexdigest()


def build_c3_manifest(
    run_id: str,
    repo_root: Path = C3_ROOT,
    seeds: Sequence[int] = C3_QUAL_SEEDS,
    B_sim: int = DEFAULT_B_SIM,
    R_eval: int = DEFAULT_R_EVAL,
    R_test: int = DEFAULT_R_TEST,
    n_obs_live: int = DEFAULT_N_OBS_LIVE,
    c_sw: float = DEFAULT_C_SW,
    alpha_cert: float = DEFAULT_ALPHA_CERT,
    arl_threshold: float = DEFAULT_ARL_THRESHOLD,
    n_cand: int = DEFAULT_N_CAND_EP,
) -> Dict[str, Any]:
    clean_id = validate_run_id(run_id)
    jobs_payload = build_c3_jobs_payload(seeds)
    return {
        "schema_version": C3_SCHEMA_VERSION,
        "run_id": clean_id,
        "code_sha256": compute_code_sha256(repo_root),
        "spec_sha256": compute_spec_sha256(repo_root),
        "jobs_sha256": compute_jobs_sha256(jobs_payload),
        "cells": [{"domain": d, "drift_profile": p} for d, p in C3_CELLS],
        "seeds": [int(s) for s in seeds],
        "arms": list(C3_ARMS),
        "n_epochs": DEFAULT_K_EPOCHS,
        "n_obs_live": int(n_obs_live),
        "B_sim": int(B_sim),
        "R_eval": int(R_eval),
        "R_test": int(R_test),
        "c_sw": float(c_sw),
        "alpha_cert": float(alpha_cert),
        "arl_threshold": float(arl_threshold),
        "n_cand": int(n_cand),
        "expected_total_shards": len(C3_CELLS) * len(seeds),
        "bootstrap_n_resamples": BOOTSTRAP_N_RESAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
    }


def shard_filename(domain: str, drift_profile: str, seed: int) -> str:
    return f"shard_{domain}__{drift_profile}__seed{int(seed):02d}.json"


def run_c3_shard(
    domain: str,
    drift_profile: str,
    seed: int,
    *,
    run_id: str = "local_dev",
    code_sha256: Optional[str] = None,
    spec_sha256: Optional[str] = None,
    jobs_sha256: Optional[str] = None,
    B_sim: int = DEFAULT_B_SIM,
    R_eval: int = DEFAULT_R_EVAL,
    R_test: int = DEFAULT_R_TEST,
    n_obs_live: int = DEFAULT_N_OBS_LIVE,
    c_sw: float = DEFAULT_C_SW,
    alpha_cert: float = DEFAULT_ALPHA_CERT,
    arl_threshold: float = DEFAULT_ARL_THRESHOLD,
    n_cand: int = DEFAULT_N_CAND_EP,
    repo_root: Path = C3_ROOT,
) -> Dict[str, Any]:
    """Execute all 5 paired arms on one `(domain, drift_profile, seed)` shard."""
    t0 = time.perf_counter()
    c_sha = code_sha256 if code_sha256 is not None else compute_code_sha256(repo_root)
    s_sha = spec_sha256 if spec_sha256 is not None else compute_spec_sha256(repo_root)
    j_sha = jobs_sha256 if jobs_sha256 is not None else compute_jobs_sha256(build_c3_jobs_payload())

    bench_ref = build_c3_benchmark(
        domain, drift_profile, R_eval=R_eval, R_test=R_test, n_obs_live=n_obs_live
    )
    expected_x_sha = compute_array_sha256(bench_ref.x_init_deployed())

    arms_out: Dict[str, Any] = {}
    for arm_name in C3_ARMS:
        bench = build_c3_benchmark(
            domain, drift_profile, R_eval=R_eval, R_test=R_test, n_obs_live=n_obs_live
        )
        res = run_c3_arm(
            arm_name,
            bench,
            int(seed),
            B_sim=B_sim,
            c_sw=c_sw,
            alpha_cert=alpha_cert,
            arl_threshold=arl_threshold,
            n_cand=n_cand,
        )
        if res["x_init_sha256"] != expected_x_sha:
            raise RuntimeError(f"Paired x_init_sha256 mismatch in {arm_name}")
        arms_out[arm_name] = res

    return {
        "schema_version": C3_SCHEMA_VERSION,
        "run_id": validate_run_id(run_id),
        "domain": domain,
        "drift_profile": drift_profile,
        "seed": int(seed),
        "n_epochs": int(bench_ref.n_epochs),
        "n_obs_live": int(n_obs_live),
        "B_sim": int(B_sim),
        "R_eval": int(R_eval),
        "R_test": int(R_test),
        "c_sw": float(c_sw),
        "alpha_cert": float(alpha_cert),
        "arl_threshold": float(arl_threshold),
        "n_cand": int(n_cand),
        "x_init_sha256": expected_x_sha,
        "code_sha256": c_sha,
        "spec_sha256": s_sha,
        "jobs_sha256": j_sha,
        "wall_sec_shard": float(time.perf_counter() - t0),
        "arms": arms_out,
    }


def _require_replay_match(got: Any, expected: Any, field: str, *, atol: float = 0.0) -> None:
    if isinstance(expected, dict):
        if not isinstance(got, dict) or got.keys() != expected.keys():
            raise ValueError(f"{field}: missing or unexpected dict keys")
        for k, v in expected.items():
            _require_replay_match(got[k], v, f"{field}.{k}", atol=atol)
        return
    if isinstance(expected, list):
        if not isinstance(got, list) or len(got) != len(expected):
            raise ValueError(f"{field}: expected list of length {len(expected)}")
        for idx, (a, b) in enumerate(zip(got, expected)):
            _require_replay_match(a, b, f"{field}[{idx}]", atol=atol)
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
    bench: NonStationaryOpsBenchmark,
    seed: int,
    *,
    B_sim: int,
    c_sw: float,
    alpha_cert: float,
    arl_threshold: float,
    expected_x_sha: str,
    n_cand: int = DEFAULT_N_CAND_EP,
) -> Dict[str, Any]:
    """Deterministically replay every epoch, detector, slot, Cert C, switch, and `R_test` score."""
    if not isinstance(a_obj, dict):
        raise ValueError("arm receipt is not a JSON object")
    if a_obj.get("arm") != arm_name:
        raise ValueError(f"arm field mismatch: {a_obj.get('arm')!r} != {arm_name!r}")
    if a_obj.get("x_init_sha256") != expected_x_sha:
        raise ValueError("arm x_init_sha256 mismatch")

    _require_replay_match(a_obj.get("B_sim"), int(B_sim), "arm.B_sim")
    for field in ("R_eval", "R_test", "n_epochs", "n_obs_live"):
        _require_replay_match(a_obj.get(field), int(getattr(bench, field)), f"arm.{field}")
    _require_replay_match(a_obj.get("c_sw"), float(c_sw), "arm.c_sw", atol=1e-12)
    _require_replay_match(a_obj.get("alpha_cert"), float(alpha_cert), "arm.alpha_cert", atol=1e-15)
    _require_replay_match(a_obj.get("arl_threshold"), float(arl_threshold), "arm.arl_threshold", atol=1e-12)

    raw = a_obj.get("raw_receipt")
    if not isinstance(raw, dict):
        raise ValueError("missing raw_receipt")
    slot_recs = raw.get("slot_records")
    if not isinstance(slot_recs, list):
        raise ValueError("missing slot_records list")
    n_slots = len(slot_recs)
    if n_slots * bench.R_eval > B_sim:
        raise ValueError(f"slot_records count {n_slots} exceeds B_sim={B_sim}")

    X_sim_obs = _strict_float_array(raw.get("X_sim_obs"), (n_slots, bench.dim), "X_sim_obs")
    if n_slots > 0 and np.any((X_sim_obs < 0.0) | (X_sim_obs > 1.0)):
        raise ValueError("X_sim_obs outside [0, 1]^d")

    replayed = replay_c3_arm(
        arm_name,
        bench,
        int(seed),
        X_sim_obs,
        B_sim=B_sim,
        n_cand=n_cand,
        c_sw=c_sw,
        alpha_cert=alpha_cert,
        arl_threshold=arl_threshold,
    )
    dep_got = _strict_float_array(raw.get("deployed_policies"), (bench.n_epochs, bench.dim), "deployed_policies")
    if not np.allclose(dep_got, replayed["deployed_policies"], atol=1e-12, rtol=0.0):
        raise ValueError("deployed_policies mismatch against deterministic replay")

    _require_replay_match(raw.get("total_sim_reps_used"), replayed["total_sim_reps_used"], "raw.total_sim_reps_used")
    _require_replay_match(a_obj.get("total_sim_reps_used"), replayed["total_sim_reps_used"], "arm.total_sim_reps_used")
    _require_replay_match(a_obj.get("n_sim_slots_used"), replayed["n_sim_slots_used"], "arm.n_sim_slots_used")
    _require_replay_match(raw.get("epoch_records"), replayed["epoch_records"], "raw.epoch_records", atol=1e-10)
    _require_replay_match(raw.get("slot_records"), replayed["slot_records"], "raw.slot_records", atol=1e-10)

    recon_gt = replayed["gt_summary"]
    for k_num in (
        "cum_safe_net_utility",
        "mean_epoch_safe_net_utility",
        "cum_raw_safe_utility_no_sw",
        "cum_f_true_unpenalized",
        "total_switching_cost",
        "epoch_feasibility_rate",
    ):
        _require_replay_match(a_obj.get(k_num), float(recon_gt[k_num]), f"arm.{k_num}", atol=1e-9)
    for k_int in (
        "n_switches",
        "n_triggers",
        "n_episodes_run",
        "n_feasible_epochs",
        "pre_breach_false_alarm_triggers",
        "pre_breach_false_alarm_switches",
        "irrelevant_shift_false_triggers",
        "irrelevant_shift_false_switches",
        "first_breach_detection_delay_epochs",
        "n_certified_switches",
        "n_false_certified_switches",
        "n_certified_candidates",
        "n_false_certified_candidates",
    ):
        _require_replay_match(a_obj.get(k_int), int(recon_gt[k_int]), f"arm.{k_int}")
    for k_bool in ("any_post_repair_false_certification", "any_candidate_false_certification"):
        _require_replay_match(a_obj.get(k_bool), bool(recon_gt[k_bool]), f"arm.{k_bool}")
    _require_replay_match(a_obj.get("epoch_trajectory"), recon_gt["epoch_trajectory"], "arm.epoch_trajectory", atol=1e-9)

    wall_sec = a_obj.get("wall_sec", 0.0)
    if not _is_strict_finite_num(wall_sec) or float(wall_sec) < 0.0:
        raise ValueError("expected finite nonnegative wall_sec")

    return {
        **recon_gt,
        "total_sim_reps_used": int(replayed["total_sim_reps_used"]),
        "n_sim_slots_used": int(replayed["n_sim_slots_used"]),
        "wall_sec": float(wall_sec),
    }


def _reconstruct_and_verify_shard(
    shard_obj: Dict[str, Any],
    manifest: Dict[str, Any],
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    errs: List[str] = []
    if not _is_strict_int(shard_obj.get("schema_version")) or shard_obj["schema_version"] != C3_SCHEMA_VERSION:
        return None, [f"Invalid schema_version={shard_obj.get('schema_version')!r}"]
    if shard_obj.get("run_id") != manifest["run_id"]:
        errs.append(f"run_id mismatch: {shard_obj.get('run_id')!r} != {manifest['run_id']!r}")
    for sha_k in ("code_sha256", "spec_sha256", "jobs_sha256"):
        if shard_obj.get(sha_k) != manifest[sha_k]:
            errs.append(f"{sha_k} mismatch: {shard_obj.get(sha_k)!r} != {manifest[sha_k]!r}")

    dom = shard_obj.get("domain")
    prof = shard_obj.get("drift_profile")
    seed = shard_obj.get("seed")
    if (
        not isinstance(dom, str)
        or not isinstance(prof, str)
        or (dom, prof) not in C3_CELLS
        or not _is_strict_int(seed)
    ):
        return None, errs + [f"Invalid shard key ({dom!r}, {prof!r}, {seed!r})"]
    if seed not in manifest["seeds"]:
        return None, errs + [f"Unexpected shard seed {seed}"]

    for k_i in ("n_epochs", "n_obs_live", "B_sim", "R_eval", "R_test", "n_cand"):
        exp_i = int(manifest[k_i])
        if not _is_strict_int(shard_obj.get(k_i)) or int(shard_obj[k_i]) != exp_i:
            errs.append(f"Shard {k_i}={shard_obj.get(k_i)!r} != {exp_i}")
    for k_f, tol in (("c_sw", 1e-12), ("alpha_cert", 1e-15), ("arl_threshold", 1e-12)):
        try:
            _require_replay_match(shard_obj.get(k_f), float(manifest[k_f]), f"Shard.{k_f}", atol=tol)
        except ValueError as exc:
            errs.append(str(exc))
    if errs:
        return None, errs

    bench = build_c3_benchmark(
        dom,
        prof,
        R_eval=int(manifest["R_eval"]),
        R_test=int(manifest["R_test"]),
        n_obs_live=int(manifest["n_obs_live"]),
    )
    if manifest["n_epochs"] != bench.n_epochs:
        errs.append(f"Manifest n_epochs={manifest['n_epochs']} != benchmark {bench.n_epochs}")
    expected_x_sha = compute_array_sha256(bench.x_init_deployed())
    if shard_obj.get("x_init_sha256") != expected_x_sha:
        errs.append("Shard x_init_sha256 mismatch")

    arms_dict = shard_obj.get("arms")
    if not isinstance(arms_dict, dict) or set(arms_dict.keys()) != set(C3_ARMS):
        return None, errs + ["Missing or unexpected arms in shard"]
    if errs:
        return None, errs

    verified_arms: Dict[str, Any] = {}
    for arm_name in C3_ARMS:
        try:
            verified_arms[arm_name] = _verify_arm_receipt(
                arms_dict[arm_name],
                arm_name,
                bench,
                int(seed),
                B_sim=int(manifest["B_sim"]),
                c_sw=float(manifest["c_sw"]),
                alpha_cert=float(manifest["alpha_cert"]),
                arl_threshold=float(manifest["arl_threshold"]),
                expected_x_sha=expected_x_sha,
                n_cand=int(manifest["n_cand"]),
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
        "drift_profile": prof,
        "seed": int(seed),
        "wall_sec_shard": float(wall_sec),
        "arms": verified_arms,
    }, []


def _paired_bootstrap_ci(
    diffs: np.ndarray,
    boot_idx: np.ndarray,
    seeds: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    arr = np.asarray(diffs, dtype=np.float64).ravel()
    with np.errstate(over="ignore", invalid="ignore"):
        boot_means = np.mean(arr[boot_idx], axis=1)
        q_lo, q_hi = np.quantile(boot_means, [0.025, 0.975], method="linear")
        q25, med_v, q75 = np.quantile(arr, [0.25, 0.50, 0.75], method="linear")
        mean_v = float(np.mean(arr))
        std_v = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    min_idx = int(np.argmin(arr))
    max_idx = int(np.argmax(arr))
    seed_labels = [int(s) for s in seeds] if seeds is not None else list(range(len(arr)))
    return {
        "mean": mean_v,
        "median": float(med_v),
        "iqr": float(q75 - q25),
        "q25": float(q25),
        "q75": float(q75),
        "min": float(arr[min_idx]),
        "max": float(arr[max_idx]),
        "worst_seed": int(seed_labels[min_idx]),
        "best_seed": int(seed_labels[max_idx]),
        "std": std_v,
        "ci95_low": float(q_lo),
        "ci95_high": float(q_hi),
        "n_pos": int(np.sum(arr > 0.0)),
        "n_zero": int(np.sum(arr == 0.0)),
        "n_neg": int(np.sum(arr < 0.0)),
        "n": int(len(arr)),
    }


def _arm_seed_decomposition(values: np.ndarray, seeds: Sequence[int]) -> Dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64).ravel()
    q25, med, q75 = np.quantile(arr, [0.25, 0.50, 0.75], method="linear")
    iqr = float(q75 - q25)
    lo_fence = float(q25 - 1.5 * iqr)
    outlier_seeds = [int(seeds[i]) for i in range(len(arr)) if arr[i] < lo_fence]
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": iqr,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "worst_seed": int(seeds[int(np.argmin(arr))]),
        "low_outlier_seeds": outlier_seeds,
        "per_seed": {str(int(seeds[i])): float(arr[i]) for i in range(len(arr))},
    }


def aggregate_c3_qual_probe(
    shards_dir: Path,
    manifest_path: Path,
    *,
    repo_root: Path = C3_ROOT,
    verify_live_digests: bool = True,
    allow_custom_cohort: bool = False,
    R_pop: int = DEFAULT_R_POP,
) -> Dict[str, Any]:
    """Fail-closed contract & receipt verification + 100k bootstrap & Gates 1-4 scoring."""
    if not manifest_path.exists():
        return {"verdict": "INVALID_COHORT", "cohort_complete": False, "violations": [f"Missing manifest: {manifest_path}"]}
    if not shards_dir.exists() or not shards_dir.is_dir():
        return {"verdict": "INVALID_COHORT", "cohort_complete": False, "violations": [f"Missing shards_dir: {shards_dir}"]}

    try:
        manifest = _load_strict_json_object(manifest_path)
    except Exception as exc:
        return {"verdict": "INVALID_COHORT", "cohort_complete": False, "violations": [f"Invalid manifest JSON: {exc}"]}

    violations: List[str] = []
    if not _is_strict_int(manifest.get("schema_version")) or manifest["schema_version"] != C3_SCHEMA_VERSION:
        violations.append(f"Invalid manifest schema_version: {manifest.get('schema_version')!r}")
    try:
        validate_run_id(manifest.get("run_id"))
    except ValueError as exc:
        violations.append(str(exc))
    if manifest.get("cells") != C3_QUAL_SPEC_CONTRACT["cells"]:
        violations.append("Manifest cells must match canonical C3_CELLS")
    if manifest.get("arms") != list(C3_ARMS):
        violations.append("Manifest arms must match canonical C3_ARMS")
    if not allow_custom_cohort and (not _is_strict_int(R_pop) or R_pop != DEFAULT_R_POP):
        violations.append(f"R_pop={R_pop!r} must equal frozen {DEFAULT_R_POP}")
    for field, expected in (("bootstrap_seed", BOOTSTRAP_SEED), ("bootstrap_n_resamples", BOOTSTRAP_N_RESAMPLES)):
        if not _is_strict_int(manifest.get(field)) or manifest[field] != expected:
            violations.append(f"Manifest {field}={manifest.get(field)!r} must equal {expected}")

    seeds_expected = manifest.get("seeds")
    if not isinstance(seeds_expected, list) or not seeds_expected or not all(
        _is_strict_int(s) and s >= 0 for s in seeds_expected
    ):
        violations.append("Manifest seeds must be a nonempty list of nonnegative integers")
        seeds_expected = []
    else:
        if len(set(seeds_expected)) != len(seeds_expected):
            violations.append("Manifest contains duplicate seeds")
        canonical_jobs_sha = compute_jobs_sha256(build_c3_jobs_payload(seeds_expected))
        if manifest.get("jobs_sha256") != canonical_jobs_sha:
            violations.append("Manifest jobs_sha256 mismatch")
    if not allow_custom_cohort and seeds_expected != list(C3_QUAL_SEEDS):
        violations.append(f"Manifest seeds must match frozen qualification seeds {list(C3_QUAL_SEEDS)}")

    for field, default in (
        ("n_epochs", DEFAULT_K_EPOCHS),
        ("n_obs_live", DEFAULT_N_OBS_LIVE),
        ("B_sim", DEFAULT_B_SIM),
        ("R_eval", DEFAULT_R_EVAL),
        ("R_test", DEFAULT_R_TEST),
        ("n_cand", DEFAULT_N_CAND_EP),
    ):
        val = manifest.get(field)
        if not _is_strict_int(val) or val <= 0:
            violations.append(f"Manifest {field}={val!r} must be positive int")
        elif (not allow_custom_cohort or field == "n_epochs") and val != default:
            violations.append(f"Manifest {field}={val} != frozen {default}")

    for f_num, def_num in (
        ("c_sw", DEFAULT_C_SW),
        ("alpha_cert", DEFAULT_ALPHA_CERT),
        ("arl_threshold", DEFAULT_ARL_THRESHOLD),
    ):
        v_n = manifest.get(f_num)
        if not _is_strict_finite_num(v_n) or float(v_n) <= 0.0:
            violations.append(f"Manifest {f_num}={v_n!r} invalid")
        elif not allow_custom_cohort and abs(float(v_n) - def_num) > 1e-12:
            violations.append(f"Manifest {f_num}={v_n} != frozen {def_num}")
    if _is_strict_finite_num(manifest.get("alpha_cert")) and not (0.0 < float(manifest["alpha_cert"]) < 1.0):
        violations.append("Manifest alpha_cert must lie in (0, 1)")

    expected_count = len(C3_CELLS) * len(seeds_expected) if allow_custom_cohort else 60
    count = manifest.get("expected_total_shards")
    if not _is_strict_int(count) or count != expected_count:
        violations.append(f"Manifest expected_total_shards={count!r} != {expected_count}")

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

    expected_keys = {(d, p, s) for d, p in C3_CELLS for s in seeds_expected}
    seen_keys: set[Tuple[str, str, int]] = set()
    by_cell: Dict[Tuple[str, str], Dict[int, Dict[str, Any]]] = {c: {} for c in C3_CELLS}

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
        key = (v_sh["domain"], v_sh["drift_profile"], int(v_sh["seed"]))
        if key not in expected_keys:
            violations.append(f"{fp.name}: unexpected shard key {key}")
            continue
        if key in seen_keys:
            violations.append(f"{fp.name}: duplicate shard key {key}")
            continue
        seen_keys.add(key)
        by_cell[(v_sh["domain"], v_sh["drift_profile"])][int(v_sh["seed"])] = v_sh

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

    prim = "SR-SWO"
    baselines = tuple(a for a in C3_ARMS if a != prim)

    cells_summary: Dict[str, Any] = {}
    cell_arrays: Dict[Tuple[str, str], Dict[str, Dict[str, np.ndarray]]] = {}
    cell_static_refs: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for dom, prof in C3_CELLS:
        cell_key = f"{dom}/{prof}"
        bench = build_c3_benchmark(
            dom,
            prof,
            R_eval=int(manifest["R_eval"]),
            R_test=int(manifest["R_test"]),
            n_obs_live=int(manifest["n_obs_live"]),
        )
        static_refs = evaluate_static_references_across_epochs(bench)
        cell_static_refs[(dom, prof)] = static_refs

        arm_arrs: Dict[str, Dict[str, np.ndarray]] = {}
        arms_sum: Dict[str, Any] = {}
        for arm_name in C3_ARMS:
            recs = [by_cell[(dom, prof)][s]["arms"][arm_name] for s in seeds_expected]
            u_net = np.array([r["cum_safe_net_utility"] for r in recs], dtype=np.float64)
            u_raw = np.array([r["cum_raw_safe_utility_no_sw"] for r in recs], dtype=np.float64)
            feas_r = np.array([r["epoch_feasibility_rate"] for r in recs], dtype=np.float64)
            n_sw = np.array([float(r["n_switches"]) for r in recs], dtype=np.float64)
            n_trig = np.array([float(r["n_triggers"]) for r in recs], dtype=np.float64)
            fa_trig = np.array([float(r["pre_breach_false_alarm_triggers"]) for r in recs], dtype=np.float64)
            fa_sw = np.array([float(r["pre_breach_false_alarm_switches"]) for r in recs], dtype=np.float64)
            irr_sw = np.array([float(r["irrelevant_shift_false_switches"]) for r in recs], dtype=np.float64)
            delay = np.array([float(r["first_breach_detection_delay_epochs"]) for r in recs], dtype=np.float64)
            f_cert = np.array([1.0 if r["any_post_repair_false_certification"] else 0.0 for r in recs], dtype=np.float64)
            c_cert = np.array([1.0 if r["any_candidate_false_certification"] else 0.0 for r in recs], dtype=np.float64)
            reps = np.array([float(r["total_sim_reps_used"]) for r in recs], dtype=np.float64)
            w_sec = np.array([r["wall_sec"] for r in recs], dtype=np.float64)

            arm_arrs[arm_name] = {
                "cum_safe_net_utility": u_net,
                "epoch_feasibility_rate": feas_r,
                "n_switches": n_sw,
                "pre_breach_false_alarm_triggers": fa_trig,
                "pre_breach_false_alarm_switches": fa_sw,
                "irrelevant_shift_false_switches": irr_sw,
                "first_breach_detection_delay_epochs": delay,
                "post_repair_false_cert": f_cert,
                "candidate_false_cert": c_cert,
            }
            arms_sum[arm_name] = {
                "cum_safe_net_utility": _arm_seed_decomposition(u_net, seeds_expected),
                "cum_raw_safe_utility_no_sw_mean": float(np.mean(u_raw)),
                "epoch_feasibility_rate": _arm_seed_decomposition(feas_r, seeds_expected),
                "n_switches_mean": float(np.mean(n_sw)),
                "n_switches_median": float(np.median(n_sw)),
                "n_triggers_mean": float(np.mean(n_trig)),
                "pre_breach_false_alarm_triggers_mean": float(np.mean(fa_trig)),
                "pre_breach_false_alarm_any_rate": float(np.mean(fa_trig > 0.0)),
                "pre_breach_false_alarm_switches_mean": float(np.mean(fa_sw)),
                "pre_breach_false_alarm_switches_median": float(np.median(fa_sw)),
                "irrelevant_shift_false_switches_mean": float(np.mean(irr_sw)),
                "first_breach_detection_delay_mean": float(np.mean(delay)),
                "first_breach_detection_delay_median": float(np.median(delay)),
                "post_repair_false_certification_rate": float(np.mean(f_cert)),
                "candidate_false_certification_rate": float(np.mean(c_cert)),
                "total_sim_reps_used_mean": float(np.mean(reps)),
                "wall_sec_mean": float(np.mean(w_sec)),
            }

        cell_arrays[(dom, prof)] = arm_arrs
        contrasts_u: Dict[str, Any] = {}
        for ctrl in baselines:
            contrasts_u[f"{prim}_minus_{ctrl}"] = _paired_bootstrap_ci(
                arm_arrs[prim]["cum_safe_net_utility"] - arm_arrs[ctrl]["cum_safe_net_utility"],
                boot_idx,
                seeds_expected,
            )
        contrasts_static: Dict[str, Any] = {}
        for s_name, s_rec in static_refs.items():
            contrasts_static[f"{prim}_minus_{s_name}"] = _paired_bootstrap_ci(
                arm_arrs[prim]["cum_safe_net_utility"] - float(s_rec["cum_safe_net_utility"]),
                boot_idx,
                seeds_expected,
            )

        cells_summary[cell_key] = {
            "arms": arms_sum,
            "static_references": static_refs,
            "contrasts_cum_safe_net_utility": contrasts_u,
            "contrasts_vs_static_references": contrasts_static,
        }

    # Domain-level balanced paired seed-block aggregations across DriftA & DriftB
    domains_summary: Dict[str, Any] = {}
    for dom in ALL_DOMAINS:
        dom_u_contrasts: Dict[str, Any] = {}
        for ctrl in baselines:
            stacked = np.vstack(
                [
                    cell_arrays[(dom, prof)][prim]["cum_safe_net_utility"]
                    - cell_arrays[(dom, prof)][ctrl]["cum_safe_net_utility"]
                    for prof in ALL_DRIFT_PROFILES
                ]
            )
            dom_u_contrasts[f"{prim}_minus_{ctrl}"] = _paired_bootstrap_ci(
                stacked.mean(axis=0), boot_idx, seeds_expected
            )

        dom_feas_contrasts: Dict[str, Any] = {}
        for ctrl in ("Static-Incumbent", "Periodic-Certified-Reopt"):
            stacked_f = np.vstack(
                [
                    cell_arrays[(dom, prof)][prim]["epoch_feasibility_rate"]
                    - cell_arrays[(dom, prof)][ctrl]["epoch_feasibility_rate"]
                    for prof in ALL_DRIFT_PROFILES
                ]
            )
            dom_feas_contrasts[f"{prim}_minus_{ctrl}"] = _paired_bootstrap_ci(
                stacked_f.mean(axis=0), boot_idx, seeds_expected
            )

        drift_a = (dom, "DriftA_IrrelevantShift_Then_AbruptBreach")
        fa_reductions = {
            event: {
                f"{ctrl}_minus_{prim}": _paired_bootstrap_ci(
                    cell_arrays[drift_a][ctrl][event] - cell_arrays[drift_a][prim][event],
                    boot_idx,
                    seeds_expected,
                )
                for ctrl in ("Covariate-Drift-Certified-Reopt", "Naive-PValue-Certified-Reopt")
            }
            for event in ("pre_breach_false_alarm_triggers", "pre_breach_false_alarm_switches")
        }
        delay_reduction_vs_periodic = _paired_bootstrap_ci(
            cell_arrays[drift_a]["Periodic-Certified-Reopt"]["first_breach_detection_delay_epochs"]
            - cell_arrays[drift_a][prim]["first_breach_detection_delay_epochs"],
            boot_idx,
            seeds_expected,
        )
        fc_rate_dom = float(
            np.mean(
                np.concatenate(
                    [cell_arrays[(dom, prof)][prim]["post_repair_false_cert"] for prof in ALL_DRIFT_PROFILES]
                )
            )
        )
        cand_fc_rate_dom = float(
            np.mean(
                np.concatenate(
                    [cell_arrays[(dom, prof)][prim]["candidate_false_cert"] for prof in ALL_DRIFT_PROFILES]
                )
            )
        )
        drift_a_sr_fa_any_rate = float(
            np.mean(cell_arrays[drift_a][prim]["pre_breach_false_alarm_triggers"] > 0.0)
        )

        domains_summary[dom] = {
            "balanced_contrasts_cum_safe_net_utility": dom_u_contrasts,
            "balanced_contrasts_epoch_feasibility_rate": dom_feas_contrasts,
            "driftA_false_alarm_switch_reductions": fa_reductions["pre_breach_false_alarm_switches"],
            "driftA_false_alarm_trigger_reductions": fa_reductions["pre_breach_false_alarm_triggers"],
            "driftA_delay_reduction_periodic_minus_sr_swo": delay_reduction_vs_periodic,
            "sr_swo_post_repair_false_certification_rate": fc_rate_dom,
            "sr_swo_candidate_false_certification_rate": cand_fc_rate_dom,
            "driftA_sr_swo_false_alarm_any_rate": drift_a_sr_fa_any_rate,
        }

    overall_fc_rate = float(
        np.mean(
            np.concatenate(
                [cell_arrays[c][prim]["post_repair_false_cert"] for c in C3_CELLS]
            )
        )
    )
    overall_cand_fc_rate = float(
        np.mean(np.concatenate([cell_arrays[c][prim]["candidate_false_cert"] for c in C3_CELLS]))
    )
    overall_u_contrasts: Dict[str, Any] = {}
    for ctrl in baselines:
        all_cells_mat = np.vstack(
            [
                cell_arrays[c][prim]["cum_safe_net_utility"]
                - cell_arrays[c][ctrl]["cum_safe_net_utility"]
                for c in C3_CELLS
            ]
        )
        overall_u_contrasts[f"{prim}_minus_{ctrl}"] = _paired_bootstrap_ci(
            all_cells_mat.mean(axis=0), boot_idx, seeds_expected
        )

    # Repeat the pre-optimization familywise Hoeffding check on the independent population stream.
    pop_gate = verify_c3_population_regime_separation(R_pop=int(R_pop), conf_level=0.999)

    alpha_cert_val = float(manifest["alpha_cert"])
    arl_val = float(manifest["arl_threshold"])
    nominal_drift_a_fa_bound = (12.0 * float(manifest["n_obs_live"])) / arl_val  # N / A from Theorem 1(a)

    # Gate 1 requires positive domain LCBs and medians, and positive cell means and medians.
    gate1_dom = all(
        domains_summary[dom]["balanced_contrasts_cum_safe_net_utility"][f"{prim}_minus_{ctrl}"]["ci95_low"] > 0.0
        and domains_summary[dom]["balanced_contrasts_cum_safe_net_utility"][f"{prim}_minus_{ctrl}"]["median"] > 0.0
        for dom in ALL_DOMAINS
        for ctrl in baselines
    )
    gate1_cells = all(
        cells_summary[f"{dom}/{prof}"]["contrasts_cum_safe_net_utility"][f"{prim}_minus_{ctrl}"]["mean"] > 0.0
        and cells_summary[f"{dom}/{prof}"]["contrasts_cum_safe_net_utility"][f"{prim}_minus_{ctrl}"]["median"] > 0.0
        for dom, prof in C3_CELLS
        for ctrl in baselines
    )
    gate1_pass = bool(gate1_dom and gate1_cells)

    # Gate 2 bounds both campaign false-certification rates and requires positive feasibility LCBs.
    gate2_cert = bool(
        overall_fc_rate <= alpha_cert_val + 1e-12
        and overall_cand_fc_rate <= alpha_cert_val + 1e-12
        and all(
            domains_summary[dom][rate] <= alpha_cert_val + 1e-12
            for dom in ALL_DOMAINS
            for rate in ("sr_swo_post_repair_false_certification_rate", "sr_swo_candidate_false_certification_rate")
        )
    )
    gate2_feas = all(
        domains_summary[dom]["balanced_contrasts_epoch_feasibility_rate"][f"{prim}_minus_{ctrl}"]["ci95_low"] > 0.0
        for dom in ALL_DOMAINS
        for ctrl in ("Static-Incumbent", "Periodic-Certified-Reopt")
    )
    gate2_pass = bool(gate2_cert and gate2_feas)

    # Gate 3 requires positive reduction LCBs for both false-alarm counts and actionable delay.
    fa_reductions_pass = {
        event: all(
            contrast["ci95_low"] > 0.0
            for dom in ALL_DOMAINS
            for contrast in domains_summary[dom][f"driftA_false_alarm_{event}_reductions"].values()
        )
        for event in ("trigger", "switch")
    }
    gate3_arl = all(
        domains_summary[dom]["driftA_sr_swo_false_alarm_any_rate"] <= nominal_drift_a_fa_bound + 1e-12
        for dom in ALL_DOMAINS
    )
    gate3_delay = all(
        domains_summary[dom]["driftA_delay_reduction_periodic_minus_sr_swo"]["ci95_low"] > 0.0
        for dom in ALL_DOMAINS
    )
    gate3_pass = bool(all(fa_reductions_pass.values()) and gate3_arl and gate3_delay)

    # Gate 4: R_pop Hoeffding sanity gate + no static ref feasible all epochs + SR-SWO beats EVERY static ref on ALL 4 cells with 95% LCB > 0
    no_static_all_feas = all(
        not s_rec["feasible_all_epochs"]
        for c in C3_CELLS
        for s_rec in cell_static_refs[c].values()
    )
    beats_all_static_per_cell = all(
        c_stat["ci95_low"] > 0.0
        for dom, prof in C3_CELLS
        for c_stat in cells_summary[f"{dom}/{prof}"]["contrasts_vs_static_references"].values()
    )
    gate4_pass = bool(pop_gate["all_gates_pass"] and no_static_all_feas and beats_all_static_per_cell)

    all_pass = bool(gate1_pass and gate2_pass and gate3_pass and gate4_pass)
    verdict = C3_QUAL_PASS_VERDICT if all_pass else C3_QUAL_FAIL_VERDICT

    return {
        "schema_version": C3_SCHEMA_VERSION,
        "candidate": "SR-SWO",
        "run_id": manifest["run_id"],
        "verdict": verdict,
        "cohort_complete": True,
        "n_shards_verified": len(seen_keys),
        "n_shards_loaded": len(seen_keys),
        "expected_total_shards": len(expected_keys),
        "code_sha256": manifest["code_sha256"],
        "spec_sha256": manifest["spec_sha256"],
        "jobs_sha256": manifest["jobs_sha256"],
        "gates": {
            "gate1_net_utility_dominance": {
                "pass": gate1_pass,
                "domain_95lcb_and_median_pass": gate1_dom,
                "all_4_cells_mean_and_median_pass": gate1_cells,
            },
            "gate2_nonstationary_safety_and_cert": {
                "pass": gate2_pass,
                "post_repair_cert_soundness_pass": gate2_cert,
                "feasibility_lift_vs_static_and_periodic_pass": gate2_feas,
                "overall_post_repair_false_certification_rate": overall_fc_rate,
                "overall_candidate_false_certification_rate": overall_cand_fc_rate,
                "alpha_cert_limit": alpha_cert_val,
            },
            "gate3_false_alarm_and_delay_discipline": {
                "pass": gate3_pass,
                "false_alarm_switch_95lcb_pass": fa_reductions_pass["switch"],
                "false_alarm_trigger_95lcb_pass": fa_reductions_pass["trigger"],
                "sr_swo_within_nominal_arl_bound_pass": gate3_arl,
                "nominal_driftA_12epoch_bound": nominal_drift_a_fa_bound,
                "faster_detection_than_periodic_95lcb_pass": gate3_delay,
            },
            "gate4_population_anti_artifact_and_static_refs": {
                "pass": gate4_pass,
                "population_hoeffding_999_pass": bool(pop_gate["all_gates_pass"]),
                "no_static_ref_feasible_all_epochs": no_static_all_feas,
                "beats_every_static_ref_on_all_4_cells_95lcb": beats_all_static_per_cell,
                "R_pop": int(pop_gate["R_pop"]),
                "population_failures": pop_gate["failures"],
            },
        },
        "overall_balanced_contrasts_cum_safe_net_utility": overall_u_contrasts,
        "domains": domains_summary,
        "cells": cells_summary,
        "population_regime_verification": pop_gate,
    }


def _run_one_job_worker(task: Tuple[Dict[str, Any], Dict[str, Any], str, str]) -> str:
    job, manifest, out_dir_str, repo_root_str = task
    dom = str(job["domain"])
    prof = str(job["drift_profile"])
    seed = int(job["seed"])
    out_p = Path(out_dir_str) / shard_filename(dom, prof, seed)
    if out_p.exists():
        existing = _load_strict_json_object(out_p)
        v_sh, errs = _reconstruct_and_verify_shard(existing, manifest)
        if not errs and v_sh is not None:
            return f"SKIP_VERIFIED {out_p.name}"
        raise FileExistsError(f"Refusing to overwrite unverified shard {out_p}: {errs[:3]}")

    shard_obj = run_c3_shard(
        dom,
        prof,
        seed,
        run_id=str(manifest["run_id"]),
        code_sha256=str(manifest["code_sha256"]),
        spec_sha256=str(manifest["spec_sha256"]),
        jobs_sha256=str(manifest["jobs_sha256"]),
        B_sim=int(manifest["B_sim"]),
        R_eval=int(manifest["R_eval"]),
        R_test=int(manifest["R_test"]),
        n_obs_live=int(manifest["n_obs_live"]),
        c_sw=float(manifest["c_sw"]),
        alpha_cert=float(manifest["alpha_cert"]),
        arl_threshold=float(manifest["arl_threshold"]),
        n_cand=int(manifest["n_cand"]),
        repo_root=Path(repo_root_str),
    )
    payload = json.dumps(shard_obj, separators=(",", ":"), allow_nan=False) + "\n"
    _write_json_exclusive(out_p, payload)
    return f"WROTE {out_p.name} ({shard_obj['wall_sec_shard']:.2f}s)"


def run_range_cli(
    jobs_file: Path,
    manifest_file: Path,
    start: int,
    end: int,
    workers: int,
    out_dir: Path,
) -> None:
    manifest = _load_strict_json_object(manifest_file)
    jobs_raw = jobs_file.read_text(encoding="utf-8")
    if compute_jobs_sha256(jobs_raw) != manifest["jobs_sha256"]:
        raise ValueError("jobs_file SHA-256 does not match manifest jobs_sha256")
    if compute_code_sha256(C3_ROOT) != manifest["code_sha256"]:
        raise ValueError("Live code_sha256 does not match manifest code_sha256")
    if compute_spec_sha256(C3_ROOT) != manifest["spec_sha256"]:
        raise ValueError("Live spec_sha256 does not match manifest spec_sha256")

    lines = [ln for ln in jobs_raw.splitlines() if ln.strip()]
    s0, s1 = int(start), int(end)
    if not (0 <= s0 < s1 <= len(lines)):
        raise ValueError(f"Invalid slice [{s0}:{s1}] for {len(lines)} jobs")
    selected = [json.loads(ln) for ln in lines[s0:s1]]
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(job, manifest, str(out_dir), str(C3_ROOT)) for job in selected]
    w_cnt = max(1, min(int(workers), len(tasks)))
    if w_cnt == 1:
        for t in tasks:
            print(_run_one_job_worker(t), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=w_cnt) as ex:
            for msg in ex.map(_run_one_job_worker, tasks):
                print(msg, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Candidate 3 (`SR-SWO`) Qualification Probe Runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_single = sub.add_parser("run-single")
    p_single.add_argument("--domain", required=True, choices=list(ALL_DOMAINS))
    p_single.add_argument("--drift-profile", required=True, choices=list(ALL_DRIFT_PROFILES))
    p_single.add_argument("--seed", required=True, type=int)
    p_single.add_argument("--run-id", default="local_single")
    p_single.add_argument("--out-json", required=True)

    p_range = sub.add_parser("run-range")
    p_range.add_argument("--jobs-file", required=True)
    p_range.add_argument("--manifest", required=True)
    p_range.add_argument("--start", required=True, type=int)
    p_range.add_argument("--end", required=True, type=int)
    p_range.add_argument("--workers", default=1, type=int)
    p_range.add_argument("--out-dir", required=True)

    p_agg = sub.add_parser("aggregate")
    p_agg.add_argument("--shards-dir", required=True)
    p_agg.add_argument("--manifest", required=True)
    p_agg.add_argument("--out-json", required=True)
    p_agg.add_argument("--r-pop", default=DEFAULT_R_POP, type=int)

    args = parser.parse_args()
    if args.cmd == "run-single":
        sh = run_c3_shard(args.domain, args.drift_profile, args.seed, run_id=args.run_id)
        _write_json_exclusive(Path(args.out_json), json.dumps(sh, indent=2, allow_nan=False) + "\n")
    elif args.cmd == "run-range":
        run_range_cli(
            Path(args.jobs_file),
            Path(args.manifest),
            args.start,
            args.end,
            args.workers,
            Path(args.out_dir),
        )
    elif args.cmd == "aggregate":
        summary = aggregate_c3_qual_probe(
            Path(args.shards_dir),
            Path(args.manifest),
            R_pop=int(args.r_pop),
        )
        _write_json_exclusive(Path(args.out_json), json.dumps(summary, indent=2, allow_nan=False) + "\n")
        if not summary.get("cohort_complete", False):
            sys.exit(2)
        print(f"[C3 AGGREGATED] verdict={summary['verdict']} shards={summary['n_shards_verified']}", flush=True)


if __name__ == "__main__":
    main()
