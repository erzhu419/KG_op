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
import hashlib
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import uuid

import numpy as np

from src.benchmarks.network_benchmarks import C2_CELLS, build_c2_benchmark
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
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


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
    if out_p.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {out_p}")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_p.parent / f".{out_p.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(payload_text)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.link(tmp, out_p)
        except OSError:
            if out_p.exists():
                raise FileExistsError(f"Refusing to overwrite existing file: {out_p}")
            os.replace(tmp, out_p)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def compute_code_sha256(repo_root: Path = C2_ROOT) -> str:
    h = hashlib.sha256()
    for rel in sorted(C2_CODE_FILES):
        fp = repo_root / rel
        if not fp.exists():
            raise FileNotFoundError(f"Missing Candidate 2 code file for digest: {fp}")
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(fp.read_bytes())
        h.update(b"\0")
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


def _reconstruct_and_verify_shard(
    shard_obj: Dict[str, Any],
    manifest: Dict[str, Any],
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Fail-closed verifier reconstructing utility, paired X_init, and Theorem B purely from raw arrays."""
    errs: List[str] = []
    if shard_obj.get("schema_version") != C2_SCHEMA_VERSION:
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

    f0_ref: Optional[np.ndarray] = None
    ge0_ref: Optional[np.ndarray] = None
    gc0_ref: Optional[np.ndarray] = None
    Y0_ref: Optional[np.ndarray] = None
    verified_arms: Dict[str, Any] = {}

    for arm_name in C2_ARMS:
        a_obj = arms_dict[arm_name]
        if not isinstance(a_obj, dict):
            errs.append(f"{arm_name}: receipt is not a JSON object")
            continue
        if a_obj.get("x_init_sha256") != expected_x_sha:
            errs.append(f"{arm_name}: arm x_init_sha256 mismatch")
        raw = a_obj.get("raw_receipt")
        if not isinstance(raw, dict):
            errs.append(f"{arm_name}: missing raw_receipt")
            continue
        X_obs = np.asarray(raw["X_obs"], dtype=np.float64)
        f_obs = np.asarray(raw["f_obs"], dtype=np.float64)
        ge_obs = np.asarray(raw["g_exp_obs"], dtype=np.float64)
        gc_obs = np.asarray(raw["g_cheap_obs"], dtype=np.float64)
        Y_obs = np.asarray(raw["Y_obs"], dtype=np.float64)

        if X_obs.shape != (B, bench.dim) or f_obs.shape != (B,) or ge_obs.shape != (B, 3) or gc_obs.shape != (B, 1) or Y_obs.shape != (B, bench.n_nodes):
            errs.append(f"{arm_name}: invalid raw_receipt array shapes")
            continue
        if not np.array_equal(X_obs[:n0], expected_X_init):
            errs.append(f"{arm_name}: X_obs[:{n0}] failed exact paired X_init check")
            continue
        if f0_ref is None:
            f0_ref, ge0_ref, gc0_ref, Y0_ref = f_obs[:n0], ge_obs[:n0], gc_obs[:n0], Y_obs[:n0]
        else:
            if not (
                np.array_equal(f_obs[:n0], f0_ref)
                and np.array_equal(ge_obs[:n0], ge0_ref)
                and np.array_equal(gc_obs[:n0], gc0_ref)
                and np.array_equal(Y_obs[:n0], Y0_ref)
            ):
                errs.append(f"{arm_name}: initial observations diverged across paired arms")
                continue

        # Verify Phi algebraic consistency on all B points
        f_phi, ge_phi = bench.eval_phi_batch(X_obs, Y_obs)
        if float(np.max(np.abs(f_obs - f_phi))) > 1e-10 or float(np.max(np.abs(ge_obs - ge_phi))) > 1e-10:
            errs.append(f"{arm_name}: raw trajectory violates Phi(X_obs, Y_obs) consistency")

        recon_m = compute_trajectory_metrics(
            f_obs, ge_obs, gc_obs, f_ref_low=bench.f_ref_low, f_ref_high=bench.f_ref_high
        )
        for mk in ("A", "final_feas_utility", "feasible_rate"):
            if not _is_strict_finite_num(a_obj.get(mk)) or not math.isclose(float(a_obj[mk]), float(recon_m[mk]), abs_tol=1e-9):
                errs.append(f"{arm_name}: cached {mk}={a_obj.get(mk)} != reconstructed {recon_m[mk]}")

        thm_b_ok: Optional[bool] = None
        final_w: Optional[List[List[float]]] = None
        min_slack: Optional[float] = None
        if arm_name == "Safe-CB-FNSCBO":
            steps = raw.get("preq_step_receipts")
            if not isinstance(steps, list) or len(steps) != (B - tw):
                errs.append(f"{arm_name}: expected {B - tw} preq_step_receipts")
                continue
            trackers = [PrequentialExpertWeights(BANK_EXPERT_NAMES, BANK_PRIOR_WEIGHTS) for _ in range(bench.n_nodes)]
            for idx_s, st in enumerate(steps):
                exp_step = tw + idx_s
                if st.get("step_idx") != exp_step or st.get("n_train") != exp_step:
                    errs.append(f"{arm_name}: causal index mismatch at preq step {idx_s}")
                    break
                mu_m = np.asarray(st["mu"], dtype=np.float64)
                va_m = np.asarray(st["var_obs"], dtype=np.float64)
                lp_m = np.asarray(st["lp_t5"], dtype=np.float64)
                wb_m = np.asarray(st["weights_before"], dtype=np.float64)
                wa_m = np.asarray(st["weights_after"], dtype=np.float64)
                for v in range(bench.n_nodes):
                    if not np.allclose(wb_m[v], trackers[v].weights, atol=1e-9):
                        errs.append(f"{arm_name}: weights_before drift at step {exp_step} node {v}")
                    lp_re = student_t_log_predictive_density(
                        np.full(3, float(Y_obs[exp_step, v]), dtype=np.float64), mu_m[v], va_m[v], df=5.0
                    )
                    if not np.allclose(lp_re, lp_m[v], atol=1e-10):
                        errs.append(f"{arm_name}: lp_t5 mismatch at step {exp_step} node {v}")
                    wa_re, _ = trackers[v].update(lp_re)
                    if not np.allclose(wa_m[v], wa_re, atol=1e-9):
                        errs.append(f"{arm_name}: weights_after drift at step {exp_step} node {v}")
            slacks = np.vstack([tr_v.theorem_b_slacks() for tr_v in trackers])
            min_slack = float(np.min(slacks))
            thm_b_ok = bool(min_slack >= -1e-9)
            if not thm_b_ok or a_obj.get("theorem_b_hold_all_nodes") is not True:
                errs.append(f"{arm_name}: Theorem B failed (min_slack={min_slack})")
            final_w = [tr_v.weights.tolist() for tr_v in trackers]
            if not np.allclose(np.asarray(a_obj.get("per_node_final_weights"), dtype=np.float64), np.asarray(final_w), atol=1e-9):
                errs.append(f"{arm_name}: cached per_node_final_weights mismatch")

        verified_arms[arm_name] = {
            "A": float(recon_m["A"]),
            "final_feas_utility": float(recon_m["final_feas_utility"]),
            "feasible_rate": float(recon_m["feasible_rate"]),
            "ever_feasible": bool(recon_m["ever_feasible"]),
            "first_feas_eval_censored": int(recon_m["first_feas_eval_censored"]),
            "wall_sec": float(a_obj.get("wall_sec", 0.0)),
            "theorem_b_ok": thm_b_ok,
            "theorem_b_min_slack": min_slack,
            "per_node_final_weights": final_w,
        }

    if errs:
        return None, errs
    return {
        "domain": dom,
        "regime": reg,
        "seed": int(seed),
        "wall_sec_shard": float(shard_obj.get("wall_sec_shard", 0.0)),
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
) -> Dict[str, Any]:
    """Fail-closed aggregator checking completeness, provenance, Theorem B, and ROADMAP pass bar."""
    if not manifest_path.exists():
        return {"verdict": "INVALID_COHORT", "cohort_complete": False, "violations": [f"Missing manifest: {manifest_path}"]}
    if not shards_dir.exists() or not shards_dir.is_dir():
        return {"verdict": "INVALID_COHORT", "cohort_complete": False, "violations": [f"Missing shards_dir: {shards_dir}"]}

    try:
        manifest = _load_strict_json_object(manifest_path)
    except Exception as exc:
        return {"verdict": "INVALID_COHORT", "cohort_complete": False, "violations": [f"Invalid manifest JSON: {exc}"]}

    violations: List[str] = []
    if verify_live_digests:
        live_code = compute_code_sha256(repo_root)
        live_spec = compute_spec_sha256(repo_root)
        if manifest.get("code_sha256") != live_code:
            violations.append(f"Manifest code_sha256={manifest.get('code_sha256')} != live {live_code}")
        if manifest.get("spec_sha256") != live_spec:
            violations.append(f"Manifest spec_sha256={manifest.get('spec_sha256')} != live {live_spec}")

    seeds_expected = [int(s) for s in manifest.get("seeds", [])]
    if not seeds_expected:
        violations.append("Manifest seeds list is empty")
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
        txt = json.dumps(agg, indent=2, allow_nan=False) + "\n"
        _write_json_exclusive(Path(args.out_json), txt)
        print(f"[C2 AGGREGATED] verdict={agg['verdict']} shards={agg.get('n_shards_loaded')} -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
