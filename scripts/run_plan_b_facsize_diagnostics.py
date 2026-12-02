#!/usr/bin/env python3
"""Plan B Experiment B2: FACSIZE-Ext Attribution & Stall Forensics (`v2_or_plan_b_facsize_diagnostics_v1`).

Preserves sealed `SC-OLH-KG/v2_or` (`fe8df9098424907147128161afda75d752cc0a8ab47e4357251f05da6206462b`)
and all previously completed scientific cohorts untouched, executing a strict two-stage barrier
diagnostic campaign across the exact 24 paired `FACSIZE-Ext` target networks x 2 streams = 48 cells:
  - `stage1` (`truth_used = False`, 48 independent stream items):
      Verifies `_facsize_fingerprint(prob)` against `v2_or_rev13_exact_pairing_v1` on every stream and
      evaluates 5 arms under identical `(N0=8, N=60, r=2)` search and `(112, 128, 140)` 3-slot exact
      binomial certification (`alpha = delta = 0.05`):
        1. `Tightened-MarginalKG-p50`: Warm-prior Marginal KG with `alpha_prime = 0.014939950187245945`
           (exact 50% pass-power median at `(K0=112, k*=1)`) inside `score_chance_feasibility_kg`.
        2. `SingleSlotKG-Trace`: Exact warm-prior `Single-slot KG` (`gate_power_vkg`) with non-invasive
           step-by-step telemetry (steps `0..59`), verified against archived `v2_or_rev10_or_complete_v1`.
        3. `CascadeKG-Trace`: Exact warm-prior `Cascade KG` (`eligible_cascade_kg`) with matching
           step-by-step telemetry (steps `0..59`), verified against archived `v2_or_rev10_or_complete_v1`.
        4. `SingleSlotKG-ColdTarget`: Archive-free cold-DCT target-only `Single-slot KG` matching
           `CA-TS`'s initialization, target-only GP, and local-DCT proposal pool + step telemetry.
        5. `CascadeKG-ColdTarget`: Archive-free cold-DCT target-only `Cascade KG` matching
           `CA-TS`'s initialization, target-only GP, and local-DCT proposal pool + step telemetry.
  - `stage2` (`truth_used = True`, strictly after `stage1` barrier, 48 items):
      Audits all 5 arms on exact `aud_seed = 970_000 + 997 * t_idx` (`2,000` draws matching `rev10`/`rev13`)
      and checks deployed outcomes and certification against `rev10` for both warm trace arms.
  - `reduce`:
      Computes task-paired (`n=24, df=23`) contrasts, 95% CIs, two-sided p-values, W/L/T, `Ref-400`
      gain ratios (using exact `rev10` anchor / `Ref-400`), and aggregated step-level stall/fallback
      telemetry across all 48 streams.
ColdTarget matches CA-TS's initialization, model, proposal, and seed configuration.
CA-TS draws two Cholesky vectors per online step from the search RNG, so the realized
online random streams differ.
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True

# Force single-threaded BLAS/OpenMP before importing NumPy/SciPy per AGENTS.md
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import csv
import fcntl
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import pickle
import socket
import tempfile
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
from scipy.stats import binom, t as student_t, wilcoxon

REPO_ROOT = Path(__file__).resolve().parents[1]
SC_ROOT = REPO_ROOT / "SC-OLH-KG"
if str(SC_ROOT) not in sys.path:
    sys.path.insert(0, str(SC_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_rev10_or_complete_study import SimOptFacilitySizingBenchmark
from v2_or.acquisition import verification_kg as kg
from v2_or.contracts import clopper_pearson_interval
from v2_or.dispatch.campaign_runner import compute_v2_or_code_sha256
from v2_or.verification.gated_verifier_v2 import exact_binomial_critical_k, posterior_binomial_gate_power

SEALED_V2_OR_SHA256 = "fe8df9098424907147128161afda75d752cc0a8ab47e4357251f05da6206462b"
FROZEN_GIT_HEAD_V2_OR_SHA256 = "278f6f6669ae44feccf35a6a12a815e1bd976f8c5cf80b614b500de4237e09e3"
ART_ROOT = SC_ROOT / "paper_artifacts"
OUT_ROOT = ART_ROOT / "v2_or_plan_b_facsize_diagnostics_v1"
REV10_DIR = ART_ROOT / "v2_or_rev10_or_complete_v1"
REV13_DIR = ART_ROOT / "v2_or_rev13_exact_pairing_v1"

ALPHA = 0.05
DELTA = 0.05
ALPHA_PRIME_P50 = 0.014939950187245945

PLAN_B_ARMS = (
    "Tightened-MarginalKG-p50",
    "SingleSlotKG-Trace",
    "CascadeKG-Trace",
    "SingleSlotKG-ColdTarget",
    "CascadeKG-ColdTarget",
)
_CASCADE_ARMS = ("CascadeKG-Trace", "CascadeKG-ColdTarget")
_TRACE_FLAGS = ("small_score_le_1e14", "actual_tiebreak_fallback")
_INNOVATION_FIELDS = ("posterior_obj_innovation_linf", "posterior_con_innovation_linf")

REV10_REF_ARMS = (
    "GP-FTA-ECKG",
    "GP-FTA-SingleSlotKG",
    "GP-FTA-FeasibleKG",
    "PublicPsi-TargetGP-TS",
)


def _enforce_single_thread_env() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


def _verify_sealed_v2_or_sha() -> str:
    sha = compute_v2_or_code_sha256()
    if sha != SEALED_V2_OR_SHA256:
        raise RuntimeError(f"SC-OLH-KG/v2_or SHA={sha}, expected sealed SHA={SEALED_V2_OR_SHA256}")
    return sha


def _output_path(path: Path) -> Path:
    if OUT_ROOT.is_symlink():
        raise ValueError(f"Plan B FACSIZE output root cannot be a symlink: {OUT_ROOT}")
    root = OUT_ROOT.resolve()
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Output path {resolved} must be under {root}")
    return resolved


def _stab_float(val: float) -> float:
    v = float(val)
    return 0.0 if abs(v) == 0.0 else float(f"{v:.12g}")


def _stabilize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _stabilize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_stabilize(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return _stab_float(float(obj))
    return obj


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path = _output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    host = socket.gethostname().split(".")[0]
    tmp = _output_path(path.with_suffix(path.suffix + f".{host}.{os.getpid()}.{time.time_ns()}.tmp"))
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _facsize_fingerprint(prob: SimOptFacilitySizingBenchmark) -> str:
    """Exact 24-hex network/anchor parameter fingerprint matching `run_rev13_exact_pairing_study.py`."""
    h = hashlib.sha256()
    for arr in (
        np.asarray([prob.n_fac], dtype=np.int64),
        np.round(prob.installation_costs, 10),
        np.round(prob.mean_vec_pub, 10),
        np.round(prob.mean_vec_true, 10),
        np.round(prob.cov, 10),
        np.round(prob.domain_heuristic_anchor(), 10),
    ):
        h.update(arr.tobytes())
    return h.hexdigest()[:24]


def build_roster() -> list[dict[str, Any]]:
    """Build deterministic 48-stream roster (24 FACSIZE-Ext target networks x 2 streams)."""
    src_seeds = {910_000 + 521 * s_idx for s_idx in range(6)}
    fac_n_facs = (18, 24)
    cells: list[dict[str, Any]] = []
    idx = 0
    for t_idx in range(24):
        n_fac = fac_n_facs[t_idx % 2]
        task_seed = 950_000 + 521 * t_idx
        if task_seed in src_seeds:
            raise ValueError(f"Target seed {task_seed} overlaps source archive seeds!")
        task_id = f"simopt_facsize1_{t_idx:02d}_d{n_fac}"
        aud_seed = 970_000 + 997 * t_idx
        for rep_seed in (2046112001, 2046112002):
            cell_seed = rep_seed + 10_007 * t_idx
            cells.append({
                "idx": idx,
                "job_id": f"s1_facb2_t{t_idx:02d}_r{rep_seed}",
                "s2_job_id": f"s2_facaudb2_t{t_idx:02d}_r{rep_seed}",
                "rev13_s1_job_id": f"s1_fac13_t{t_idx:02d}_r{rep_seed}",
                "rev10_s1_job_id": f"r10_s1_facsize__t{t_idx:02d}__r{rep_seed}",
                "target_idx": int(t_idx),
                "n_fac": int(n_fac),
                "task_seed": int(task_seed),
                "task_id": task_id,
                "rep_seed": int(rep_seed),
                "cell_seed": int(cell_seed),
                "audit_seed": int(aud_seed),
            })
            idx += 1
    assert len(cells) == 48
    return cells


@lru_cache(maxsize=2)
def _load_facsize_prior(rev10_dir_str: str) -> Any:
    prior_path = Path(rev10_dir_str) / "facsize_prior_default.pkl"
    with prior_path.open("rb") as fh:
        return pickle.load(fh)


@lru_cache(maxsize=2)
def _load_rev13_fingerprints(rev13_dir_str: str) -> dict[tuple[int, int], dict[str, Any]]:
    rev13_dir = Path(rev13_dir_str)
    comp = _read_json(rev13_dir / "rev13_exact_pairing_compact_inputs.json")
    out: dict[tuple[int, int], dict[str, Any]] = {}
    for it in comp["facsize_paired_items"]:
        key = (int(it["target_idx"]), int(it["rep_seed"]))
        out[key] = it
    if len(out) != 48:
        raise RuntimeError(f"Expected 48 rev13 FACSIZE items, found {len(out)}")
    return out


@lru_cache(maxsize=2)
def _load_rev10_facsize_map(rev10_dir_str: str) -> dict[tuple[int, int], dict[str, Any]]:
    rev10_dir = Path(rev10_dir_str)
    comp = _read_json(rev10_dir / "rev10_complete_compact_inputs.json")
    out: dict[tuple[int, int], dict[str, Any]] = {}
    for it in comp["facsize_items"]:
        key = (int(it["target_idx"]), int(it["rep_seed"]))
        out[key] = it
    if len(out) != 48:
        raise RuntimeError(f"Expected 48 rev10 FACSIZE items, found {len(out)}")
    return out


def verify_stream_fingerprint(
    prob: SimOptFacilitySizingBenchmark,
    cell: dict[str, Any],
    rev13_dir: Path = REV13_DIR,
) -> str:
    """Verify `_facsize_fingerprint(prob)` against `v2_or_rev13_exact_pairing_v1`."""
    fp = _facsize_fingerprint(prob)
    key = (int(cell["target_idx"]), int(cell["rep_seed"]))
    comp_map = _load_rev13_fingerprints(str(rev13_dir))
    comp_item = comp_map[key]
    if fp != comp_item["task_fingerprint"]:
        raise AssertionError(
            f"Fingerprint mismatch vs rev13 compact input at {key}: got {fp}, expected {comp_item['task_fingerprint']}"
        )
    if prob.task_id != comp_item["task_id"] or int(cell["cell_seed"]) != int(comp_item["cell_seed"]):
        raise AssertionError(f"Task/seed metadata mismatch vs rev13 at {key}")

    # When executing on the cluster where stage1 item JSONs are resident on disk, verify directly too
    s1_item_path = rev13_dir / "stages" / "stage1" / "items" / f"{cell['rev13_s1_job_id']}.json"
    if s1_item_path.is_file():
        s1_doc = _read_json(s1_item_path)
        if fp != s1_doc["task_fingerprint"]:
            raise AssertionError(
                f"Fingerprint mismatch vs {s1_item_path}: got {fp}, expected {s1_doc['task_fingerprint']}"
            )
    return fp


def _make_problem(cell: dict[str, Any]) -> SimOptFacilitySizingBenchmark:
    prob = SimOptFacilitySizingBenchmark(
        task_id=cell["task_id"],
        n_fac=int(cell["n_fac"]),
        seed=int(cell["task_seed"]),
        shift_scale=1.25,
    )
    prob.search_calls = 0
    prob.verification_calls = 0
    prob.audit_calls = 0
    return prob


def _record_step_telemetry(
    *,
    step_idx: int,
    raw_max_score: float,
    chosen_idx: int,
    pred: Any,
    problem: SimOptFacilitySizingBenchmark,
    model: Any,
    cands: list[np.ndarray],
    is_cascade: bool,
    batch_reps: int,
    cascade_diag: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Read-only per-step telemetry computation (zero RNG calls, zero state mutation)."""
    x_sq = problem.domain_heuristic_anchor()
    obs_recs = model.unique_records
    n_eval = len(obs_recs)
    xq = np.asarray(cands[chosen_idx], dtype=float)
    l2_sq = float(np.linalg.norm(xq - x_sq))
    is_rev = bool(model._policy_key(xq) in model._records_by_key)

    av_ucb = np.maximum(pred.ucb_aleatoric_var_con, 1e-8)
    a0_pool = posterior_binomial_gate_power(
        pred.mean_con,
        pred.std_con,
        av_ucb,
        n_samples=112,
        alpha=float(problem.alpha),
        delta_slot=0.025,
        r_perp_con=pred.r_perp_con,
    )
    a0_eval = a0_pool[: min(n_eval, len(a0_pool))]
    small_score = bool(raw_max_score <= 1e-14)
    eta_f = float(getattr(model, "sure_lambda_obj_", 0.0))
    eta_g = float(getattr(model, "sure_lambda_con_", 0.0))
    is_rel = bool(getattr(model, "is_source_released_", False))

    rec: dict[str, Any] = {
        "step": int(step_idx),
        "chosen_idx": int(chosen_idx),
        "max_score": float(raw_max_score),
        "small_score_le_1e14": small_score,
        "actual_tiebreak_fallback": is_cascade and small_score,
        "query_l2_from_sq": l2_sq,
        "query_is_sq": bool(l2_sq <= 1e-12),
        "is_revisit": is_rev,
        "selected_a0": float(a0_pool[chosen_idx]),
        "max_pool_a0": float(np.max(a0_pool)),
        "p50_pool_a0": float(np.median(a0_pool)),
        "p75_pool_a0": float(np.quantile(a0_pool, 0.75)),
        "p90_pool_a0": float(np.quantile(a0_pool, 0.90)),
        "num_pool_ge_055": int(np.sum(a0_pool >= 0.55)),
        "num_eval_ge_055": int(np.sum(a0_eval >= 0.55)) if a0_eval.size > 0 else 0,
        "max_eval_a0": float(np.max(a0_eval)) if a0_eval.size > 0 else 0.0,
        "n_unique_eval": int(n_eval),
        "is_source_released": is_rel,
        "eta_f": eta_f,
        "eta_g": eta_g,
        "mean_obj_min_pool": float(np.min(pred.mean_obj)),
        "mean_obj_sq": float(pred.mean_obj[0]),
    }
    # A unit standardized query observation shifts each posterior mean by this coefficient.
    for head in ("obj", "con"):
        cov_row = getattr(pred, f"cov_{head}")[chosen_idx]
        noise = float(getattr(pred, f"aleatoric_var_{head}")[chosen_idx])
        denom = math.sqrt(max(float(cov_row[chosen_idx]) + max(noise, 1e-10) / batch_reps, 1e-10))
        rec[f"posterior_{head}_innovation_linf"] = float(np.max(np.abs(cov_row))) / denom
    if is_cascade:
        rec["v_max"] = float(raw_max_score)
        if cascade_diag is not None:
            rec["chosen_voi_total"] = float(cascade_diag["chosen_voi_total"])
            rec["chosen_voi_refine"] = float(cascade_diag["chosen_voi_refine"])
            rec["chosen_voi_admit"] = float(cascade_diag["chosen_voi_admit"])
            rec["disagreed_with_single_slot"] = bool(cascade_diag["disagreed_with_single_slot"])
            rec["disagreed_with_feasible_kg"] = bool(cascade_diag["disagreed_with_feasible_kg"])
    return rec


def _summarize_step_trace(
    step_trace: list[dict[str, Any]],
    *,
    is_cascade: bool,
    primary_l2_from_sq: float,
    deployed_l2_from_sq: float | None,
) -> dict[str, Any]:
    n_steps = len(step_trace)
    if n_steps != 60:
        raise AssertionError(f"Expected 60 online steps in trace, got {n_steps}")

    rev_steps = sum(1 for s in step_trace if s["is_revisit"])
    sq_steps = sum(1 for s in step_trace if s["query_is_sq"])
    rel_steps = sum(1 for s in step_trace if s["is_source_released"])
    ge055_steps = [s["step"] for s in step_trace if s["num_eval_ge_055"] > 0]

    out: dict[str, Any] = {
        "n_steps": n_steps,
        "revisit_steps": int(rev_steps),
        "sq_query_steps": int(sq_steps),
        "mean_max_score": float(np.mean([s["max_score"] for s in step_trace])),
        "median_max_score": float(np.median([s["max_score"] for s in step_trace])),
        "mean_query_l2_from_sq": float(np.mean([s["query_l2_from_sq"] for s in step_trace])),
        "max_query_l2_from_sq": float(np.max([s["query_l2_from_sq"] for s in step_trace])),
        "primary_l2_from_sq": float(primary_l2_from_sq),
        "deployed_l2_from_sq": None if deployed_l2_from_sq is None else float(deployed_l2_from_sq),
        "mean_selected_a0": float(np.mean([s["selected_a0"] for s in step_trace])),
        "mean_max_pool_a0": float(np.mean([s["max_pool_a0"] for s in step_trace])),
        "step0_max_pool_a0": float(step_trace[0]["max_pool_a0"]),
        "step0_p50_pool_a0": float(step_trace[0]["p50_pool_a0"]),
        "step0_p75_pool_a0": float(step_trace[0]["p75_pool_a0"]),
        "step0_p90_pool_a0": float(step_trace[0]["p90_pool_a0"]),
        "step59_max_pool_a0": float(step_trace[59]["max_pool_a0"]),
        "step59_p50_pool_a0": float(step_trace[59]["p50_pool_a0"]),
        "step59_p75_pool_a0": float(step_trace[59]["p75_pool_a0"]),
        "step59_p90_pool_a0": float(step_trace[59]["p90_pool_a0"]),
        "step0_num_eval_ge_055": int(step_trace[0]["num_eval_ge_055"]),
        "step59_num_eval_ge_055": int(step_trace[59]["num_eval_ge_055"]),
        "mean_num_eval_ge_055": float(np.mean([s["num_eval_ge_055"] for s in step_trace])),
        "first_step_eval_ge_055": int(ge055_steps[0]) if ge055_steps else None,
        "source_released_steps": int(rel_steps),
        "step0_source_released": bool(step_trace[0]["is_source_released"]),
        "step59_source_released": bool(step_trace[59]["is_source_released"]),
        "mean_eta_f": float(np.mean([s["eta_f"] for s in step_trace])),
        "mean_eta_g": float(np.mean([s["eta_g"] for s in step_trace])),
        "step59_eta_f": float(step_trace[59]["eta_f"]),
        "step59_eta_g": float(step_trace[59]["eta_g"]),
        "mean_pool_obj_saving_vs_sq": float(
            np.mean([s["mean_obj_sq"] - s["mean_obj_min_pool"] for s in step_trace])
        ),
    }
    for flag in _TRACE_FLAGS:
        count = sum(s[flag] for s in step_trace)
        out[f"{flag}_steps"] = count
        out[f"{flag}_rate"] = count / n_steps
        for start, period in ((0, "early20"), (20, "mid20"), (40, "late20")):
            out[f"{flag}_{period}"] = sum(s[flag] for s in step_trace[start:start + 20])
    for key in _INNOVATION_FIELDS:
        out[f"mean_{key}"] = float(np.mean([s[key] for s in step_trace]))
    if is_cascade:
        out["mean_voi_total"] = float(np.mean([s["chosen_voi_total"] for s in step_trace]))
        out["mean_voi_refine"] = float(np.mean([s["chosen_voi_refine"] for s in step_trace]))
        out["mean_voi_admit"] = float(np.mean([s["chosen_voi_admit"] for s in step_trace]))
        out["disagreed_with_single_slot_steps"] = int(
            sum(1 for s in step_trace if s["disagreed_with_single_slot"])
        )
    return out


def run_traced_arm(
    problem: SimOptFacilitySizingBenchmark,
    prior: Any | None,
    *,
    arm_name: str,
    seed: int,
) -> dict[str, Any]:
    """Execute one Plan B FACSIZE-Ext arm with strictly non-invasive step telemetry."""
    orig_gen_pool = kg.generate_dynamic_candidate_pool
    orig_vkg = kg.score_gate_power_vkg
    orig_eckg = kg.score_eligible_cascade_kg
    orig_cf_kg = kg.score_chance_feasibility_kg

    ctx: dict[str, Any] = {}
    step_trace: list[dict[str, Any]] = []

    def _spy_gen_pool(prob_arg, model_arg, prior_arg, rng_arg, **kwargs):
        cands, exps = orig_gen_pool(prob_arg, model_arg, prior_arg, rng_arg, **kwargs)
        ctx["problem"] = prob_arg
        ctx["model"] = model_arg
        ctx["cands"] = cands
        ctx["exps"] = exps
        return cands, exps

    if arm_name == "Tightened-MarginalKG-p50":
        use_warm = True
        acq_type = "chance_feasibility_kg"
        is_cascade = False

        def _spy_cf_kg(pred, *, alpha=0.05, **kwargs):
            scores = orig_cf_kg(pred, alpha=ALPHA_PRIME_P50, **kwargs)
            max_sc = float(np.max(scores)) if scores.size else 0.0
            chosen_idx = int(np.argmax(scores))
            step_trace.append(
                _record_step_telemetry(
                    step_idx=len(step_trace),
                    raw_max_score=max_sc,
                    chosen_idx=chosen_idx,
                    pred=pred,
                    problem=ctx["problem"],
                    model=ctx["model"],
                    cands=ctx["cands"],
                    is_cascade=False,
                    batch_reps=kwargs["batch_reps"],
                )
            )
            return scores

        patches = [
            patch.object(kg, "generate_dynamic_candidate_pool", _spy_gen_pool),
            patch.object(kg, "score_chance_feasibility_kg", _spy_cf_kg),
        ]
    elif arm_name in ("SingleSlotKG-Trace", "SingleSlotKG-ColdTarget"):
        use_warm = arm_name == "SingleSlotKG-Trace"
        acq_type = "gate_power_vkg"
        is_cascade = False

        def _spy_vkg(pred, **kwargs):
            scores = orig_vkg(pred, **kwargs)
            max_sc = float(np.max(scores)) if scores.size else 0.0
            chosen_idx = int(np.argmax(scores))
            step_trace.append(
                _record_step_telemetry(
                    step_idx=len(step_trace),
                    raw_max_score=max_sc,
                    chosen_idx=chosen_idx,
                    pred=pred,
                    problem=ctx["problem"],
                    model=ctx["model"],
                    cands=ctx["cands"],
                    is_cascade=False,
                    batch_reps=kwargs["batch_reps"],
                )
            )
            return scores

        patches = [
            patch.object(kg, "generate_dynamic_candidate_pool", _spy_gen_pool),
            patch.object(kg, "score_gate_power_vkg", _spy_vkg),
        ]
    elif arm_name in ("CascadeKG-Trace", "CascadeKG-ColdTarget"):
        use_warm = arm_name == "CascadeKG-Trace"
        acq_type = "eligible_cascade_kg"
        is_cascade = True

        def _spy_eckg(pred, model_arg, cands_arg, exps_arg, **kwargs):
            out = orig_eckg(pred, model_arg, cands_arg, exps_arg, **kwargs)
            if kwargs.get("return_diagnostics", False):
                voi_total, step_diag = out
                v_max = float(np.max(voi_total)) if voi_total.size else 0.0
                chosen_idx = int(step_diag["chosen_query"])
                step_trace.append(
                    _record_step_telemetry(
                        step_idx=len(step_trace),
                        raw_max_score=v_max,
                        chosen_idx=chosen_idx,
                        pred=pred,
                        problem=ctx["problem"],
                        model=model_arg,
                        cands=list(cands_arg),
                        is_cascade=True,
                        batch_reps=kwargs["batch_reps"],
                        cascade_diag=step_diag,
                    )
                )
            return out

        patches = [
            patch.object(kg, "generate_dynamic_candidate_pool", _spy_gen_pool),
            patch.object(kg, "score_eligible_cascade_kg", _spy_eckg),
        ]
    else:
        raise ValueError(f"Unknown Plan B arm: {arm_name!r}")

    with patches[0], patches[1]:
        res = kg.run_tls_olh_kg(
            problem,
            prior if use_warm else None,
            n_online_steps=60,
            n0_init=8,
            batch_reps=2,
            seed=int(seed),
            model_mode="tempered_sure_release" if use_warm else "target_only",
            acquisition_type=acq_type,
            nomination_mode="cascade_bellman_3slot",
            init_mode="balanced_warmstart" if use_warm else "cold_dct",
            use_source_basis=use_warm,
            use_source_coef_prior=use_warm,
            use_source_hvd_prior=use_warm,
            proposal_mode="adaptive_release" if use_warm else "local_dct_only",
            pool_size=160,
            method_label=arm_name,
            gate_mode="auto",
        )

    if problem.search_calls != 136 or problem.audit_calls != 0:
        raise AssertionError(
            f"Unexpected call metering for {arm_name}: search={problem.search_calls}, audit={problem.audit_calls}"
        )

    rcpt = res.receipt
    x_sq = problem.domain_heuristic_anchor()
    prim_arr = np.asarray(rcpt.primary_policy, dtype=float)
    prim_l2 = float(np.linalg.norm(prim_arr - x_sq))
    dep_l2 = (
        None
        if (not res.certified or res.deployed_policy is None)
        else float(np.linalg.norm(np.asarray(res.deployed_policy, dtype=float) - x_sq))
    )
    mech = res.mechanism_receipt or {}

    return {
        "method_name": arm_name,
        "task_id": res.task_id,
        "seed": int(res.seed),
        "search_calls_used": int(res.search_calls_used),
        "verification_calls_used": int(res.verification_calls_used),
        "total_target_calls": int(res.total_target_calls),
        "wall_time_sec": float(res.wall_time_sec),
        "decision_state": str(rcpt.decision_state),
        "certified": bool(res.certified),
        "selected_slot": None if rcpt.selected_slot is None else int(rcpt.selected_slot),
        "selected_role": str(res.selected_role),
        "shortlist_roles": list(rcpt.shortlist_roles),
        "primary_policy": [float(v) for v in rcpt.primary_policy],
        "deployed_policy": None if res.deployed_policy is None else [float(v) for v in res.deployed_policy],
        "shortlist_policies": [[float(v) for v in sp] for sp in rcpt.shortlist_policies],
        "slot_certificates": [asdict(c) for c in rcpt.certificates],
        "n_unique_policies_evaluated": int(res.n_unique_policies_evaluated),
        "n_replication_queries": int(res.n_replication_queries),
        "posterior_beta_con": float(res.posterior_beta_con),
        "final_sure_lambda_obj": float(mech.get("final_sure_lambda_obj", 0.0)),
        "final_sure_lambda_con": float(mech.get("final_sure_lambda_con", 0.0)),
        "final_source_released": bool(mech.get("final_source_released", False)),
        "trace_summary": _summarize_step_trace(
            step_trace,
            is_cascade=is_cascade,
            primary_l2_from_sq=prim_l2,
            deployed_l2_from_sq=dep_l2,
        ),
        "step_trace": step_trace,
    }


def _verify_against_rev10_stage1(
    run_doc: dict[str, Any],
    *,
    rev10_arm_name: str,
    cell: dict[str, Any],
    rev10_dir: Path,
) -> None:
    """Verify archived rev10 certification, call counts, and available deployed vectors."""
    key = (int(cell["target_idx"]), int(cell["rep_seed"]))
    r10_comp_item = _load_rev10_facsize_map(str(rev10_dir))[key]
    r10_ref = r10_comp_item["audited_runs"][rev10_arm_name]

    for int_key in (
        "search_calls_used",
        "verification_calls_used",
        "total_target_calls",
        "n_unique_policies_evaluated",
        "n_replication_queries",
    ):
        if int(run_doc[int_key]) != int(r10_ref[int_key]):
            raise AssertionError(
                f"{run_doc['method_name']} mismatch vs rev10 {rev10_arm_name} on {int_key} at {key}: "
                f"got {run_doc[int_key]}, expected {r10_ref[int_key]}"
            )
    if bool(run_doc["certified"]) != bool(r10_ref["certified"]):
        raise AssertionError(f"Certification mismatch vs rev10 {rev10_arm_name} at {key}")
    if str(run_doc["selected_role"]) != str(r10_ref["selected_role"]):
        raise AssertionError(f"Selected role mismatch vs rev10 {rev10_arm_name} at {key}")

    # Rev10 stage1 receipts archive deployed policy vectors.
    r10_s1_path = rev10_dir / "stages" / "stage1" / "items" / f"{cell['rev10_s1_job_id']}.json"
    if r10_s1_path.is_file():
        r10_s1 = _read_json(r10_s1_path)["runs"][rev10_arm_name]
        if r10_s1.get("deployed_policy") is None:
            if run_doc["deployed_policy"] is not None:
                raise AssertionError(f"Expected None deployed_policy at {key}")
        else:
            if run_doc["deployed_policy"] is None or not np.allclose(
                np.asarray(run_doc["deployed_policy"], dtype=float),
                np.asarray(r10_s1["deployed_policy"], dtype=float),
                rtol=1e-10,
                atol=1e-10,
            ):
                raise AssertionError(f"Deployed policy vector mismatch vs {r10_s1_path} at {key}")


def stage_item_path(out_dir: Path, stage: str, cell: dict[str, Any]) -> Path:
    jid = cell["job_id"] if stage == "stage1" else cell["s2_job_id"]
    return _output_path(out_dir / "stages" / stage / "items" / f"{jid}.json")


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(_output_path(path).read_bytes()).hexdigest()


def _require_values(doc: dict[str, Any], expected: dict[str, Any], label: str) -> None:
    for key, value in expected.items():
        if key not in doc or type(doc[key]) is not type(value) or doc[key] != value:
            raise RuntimeError(f"{label}: invalid {key}, expected {value!r}")


def _require_schema(doc: Any, schema: dict[str, Any], label: str) -> None:
    if not isinstance(doc, dict):
        raise RuntimeError(f"{label}: expected a JSON object")
    for key, expected in schema.items():
        value = doc.get(key)
        allowed = expected if isinstance(expected, tuple) else (expected,)
        if key not in doc or type(value) not in allowed:
            raise RuntimeError(f"{label}: invalid or missing {key}")
        if isinstance(value, float) and not math.isfinite(value):
            raise RuntimeError(f"{label}: non-finite {key}")


_CERTIFIED_SAFETY_CLASSES = frozenset({"confidently_safe", "boundary_ambiguous", "confidently_unsafe"})


def _expected_safety_audit_class(viol_prob: float, n_eval: int = 2000) -> str:
    k_viol = int(round(float(viol_prob) * float(n_eval)))
    if not (0 <= k_viol <= n_eval) or not math.isclose(k_viol / float(n_eval), float(viol_prob), rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError(f"Audit violation probability {viol_prob!r} is not a valid count/{n_eval} ratio")
    ci_lo, ci_hi = clopper_pearson_interval(k_viol, n_eval, conf=0.95)
    if ci_hi <= ALPHA:
        return "confidently_safe"
    if ci_lo > ALPHA:
        return "confidently_unsafe"
    return "boundary_ambiguous"


_NUMBER = (int, float)
_RUN_SCHEMA = {
    "certified": bool,
    "decision_state": str,
    "selected_slot": (int, type(None)),
    "selected_role": str,
    "shortlist_roles": list,
    "trace_summary": dict,
    "search_calls_used": int,
    "verification_calls_used": int,
    "total_target_calls": int,
    "wall_time_sec": _NUMBER,
    "n_unique_policies_evaluated": int,
    "n_replication_queries": int,
}
_TRACE_SUMMARY_SCHEMA = {
    "n_steps": int,
    "primary_l2_from_sq": _NUMBER,
    "deployed_l2_from_sq": (int, float, type(None)),
    "first_step_eval_ge_055": (int, type(None)),
    **dict.fromkeys(("step0_source_released", "step59_source_released"), bool),
    **dict.fromkeys((
        "revisit_steps", "sq_query_steps", "source_released_steps", "step0_num_eval_ge_055",
        "step59_num_eval_ge_055", *(f"{flag}_steps" for flag in _TRACE_FLAGS),
        *(f"{flag}_{period}" for flag in _TRACE_FLAGS for period in ("early20", "mid20", "late20")),
    ), int),
    **dict.fromkeys((
        "mean_max_score", "median_max_score", "max_query_l2_from_sq", "mean_query_l2_from_sq",
        "mean_selected_a0", "mean_max_pool_a0", "mean_num_eval_ge_055",
        "mean_eta_f", "mean_eta_g", "step59_eta_f", "step59_eta_g", "mean_pool_obj_saving_vs_sq",
        *(f"step{step}_{kind}_pool_a0" for step in (0, 59) for kind in ("max", "p50", "p75", "p90")),
        *(f"{flag}_rate" for flag in _TRACE_FLAGS),
        *(f"mean_{field}" for field in _INNOVATION_FIELDS),
    ), _NUMBER),
}
_STEP_SCHEMA = {
    "step": int,
    "chosen_idx": int,
    "num_pool_ge_055": int,
    "num_eval_ge_055": int,
    "n_unique_eval": int,
    **dict.fromkeys(("is_revisit", "query_is_sq", "is_source_released", *_TRACE_FLAGS), bool),
    **dict.fromkeys((
        "max_score", "query_l2_from_sq", "selected_a0", "max_pool_a0", "p50_pool_a0",
        "p75_pool_a0", "p90_pool_a0", "max_eval_a0", "eta_f", "eta_g", "mean_obj_min_pool", "mean_obj_sq",
        *_INNOVATION_FIELDS,
    ), _NUMBER),
}
_CASCADE_STEP_SCHEMA = {
    **dict.fromkeys(("v_max", "chosen_voi_total", "chosen_voi_refine", "chosen_voi_admit"), _NUMBER),
    **dict.fromkeys(("disagreed_with_single_slot", "disagreed_with_feasible_kg"), bool),
}
_CERTIFICATE_SCHEMA = {
    "certified": bool,
    "critical_k": int,
    "observed_violations": int,
    **dict.fromkeys(("delta_allocated", "p_value_or_margin", "observed_violation_rate",
                     "sample_mean_obj", "sample_mean_con"), _NUMBER),
}


def _validate_run(run: dict[str, Any], cell: dict[str, Any], arm: str, *, stage: str, label: str) -> None:
    _require_schema(run, _RUN_SCHEMA, label)
    _require_values(run, {"method_name": arm, "search_calls_used": 136}, label)
    if run["total_target_calls"] != run["search_calls_used"] + run["verification_calls_used"]:
        raise RuntimeError(f"{label}: inconsistent call counts")
    certified = run["certified"]
    selected = run["selected_slot"]
    if (certified and selected not in (0, 1, 2)) or (not certified and selected is not None):
        raise RuntimeError(f"{label}: inconsistent selected slot and certification")
    _require_values(run, {"decision_state": "certified_deployment" if certified else "abstention"}, label)
    summary = run["trace_summary"]
    _require_schema(summary, _TRACE_SUMMARY_SCHEMA, label)
    _require_values(summary, {"n_steps": 60}, label)
    if arm in _CASCADE_ARMS:
        _require_schema(summary, {
            **dict.fromkeys(("mean_voi_total", "mean_voi_refine", "mean_voi_admit"), _NUMBER),
            "disagreed_with_single_slot_steps": int,
        }, label)
    if stage == "stage2":
        _require_schema(run, {
            **dict.fromkeys(("anchor_obj", "anchor_viol", "sq_loss", "operating_viol",
                             "primary_mc_obj", "primary_mc_viol"), _NUMBER),
            "deployed_viol": (int, float, type(None)),
            "safety_audit_class": str,
            "audit_exceed_05": bool,
        }, label)
        for prob_key in ("anchor_viol", "operating_viol", "primary_mc_viol"):
            if not (0.0 <= float(run[prob_key]) <= 1.0):
                raise RuntimeError(f"{label}: out-of-range probability {prob_key}={run[prob_key]}")
        if certified:
            if run["deployed_viol"] is None or not (0.0 <= float(run["deployed_viol"]) <= 1.0):
                raise RuntimeError(f"{label}: certified audit missing valid deployed_viol")
            if not math.isclose(float(run["operating_viol"]), float(run["deployed_viol"]), rel_tol=0.0, abs_tol=1e-12):
                raise RuntimeError(f"{label}: certified operating_viol differs from deployed_viol")
            if run["audit_exceed_05"] is not (float(run["deployed_viol"]) > 0.05):
                raise RuntimeError(f"{label}: certified audit_exceed_05 disagrees with deployed_viol > 0.05")
            exp_cls = _expected_safety_audit_class(float(run["deployed_viol"]))
            if run["safety_audit_class"] not in _CERTIFIED_SAFETY_CLASSES or run["safety_audit_class"] != exp_cls:
                raise RuntimeError(
                    f"{label}: certified audit has invalid safety_audit_class={run['safety_audit_class']!r}, expected {exp_cls!r}"
                )
        else:
            if run["deployed_viol"] is not None:
                raise RuntimeError(f"{label}: abstained audit must have deployed_viol=None")
            if not math.isclose(float(run["sq_loss"]), float(run["anchor_obj"]), rel_tol=0.0, abs_tol=1e-12):
                raise RuntimeError(f"{label}: abstained sq_loss must equal anchor_obj")
            if not math.isclose(float(run["operating_viol"]), float(run["anchor_viol"]), rel_tol=0.0, abs_tol=1e-12):
                raise RuntimeError(f"{label}: abstained operating_viol must equal anchor_viol")
            if run["audit_exceed_05"] is not False:
                raise RuntimeError(f"{label}: abstained audit must have audit_exceed_05=False")
            if run["safety_audit_class"] != "abstained_not_deployed":
                raise RuntimeError(f"{label}: abstained audit must have safety_audit_class='abstained_not_deployed'")
        return
    _require_values(run, {"task_id": cell["task_id"], "seed": cell["cell_seed"]}, label)
    _require_schema(run, {
        "primary_policy": list, "deployed_policy": (list, type(None)), "shortlist_policies": list,
        "slot_certificates": list, "step_trace": list,
    }, label)
    deployed = run["deployed_policy"]
    policies = [run["primary_policy"], *run["shortlist_policies"]]
    if deployed is not None:
        policies.append(deployed)
    for policy in policies:
        if (
            not isinstance(policy, list)
            or len(policy) != cell["n_fac"]
            or any(type(value) not in _NUMBER or not 0.0 <= value <= 1.0 for value in policy)
        ):
            raise RuntimeError(f"{label}: invalid policy vector")
    if (
        run["certified"] != (deployed is not None)
        or not 1 <= len(run["shortlist_policies"]) == len(run["shortlist_roles"]) <= 3
        or not all(isinstance(role, str) for role in run["shortlist_roles"])
        or not 1 <= len(run["slot_certificates"]) <= len(run["shortlist_roles"])
        or run["primary_policy"] != run["shortlist_policies"][0]
    ):
        raise RuntimeError(f"{label}: invalid terminal receipt")
    roles = run["shortlist_roles"]
    n_slots = len(roles)
    if n_slots == 1:
        expected_deltas = (DELTA,)
    elif n_slots == 2:
        expected_deltas = (0.625 * DELTA, 0.375 * DELTA)
    else:
        expected_deltas = (0.50 * DELTA, 0.30 * DELTA, 0.20 * DELTA)
    certificates = run["slot_certificates"]
    for idx, cert in enumerate(certificates):
        _require_schema(cert, _CERTIFICATE_SCHEMA, label)
        exp_budget = (112, 128, 140)[idx]
        exp_delta = expected_deltas[idx]
        exp_k = int(exact_binomial_critical_k(exp_budget, ALPHA, exp_delta))
        _require_values(cert, {
            "slot_index": idx, "role": roles[idx], "method": "exact_binomial",
            "n_samples": exp_budget, "critical_k": exp_k,
        }, label)
        if not math.isclose(float(cert["delta_allocated"]), exp_delta, rel_tol=0.0, abs_tol=1e-12):
            raise RuntimeError(f"{label}: unexpected delta_allocated for slot {idx}")
        if not 0 <= cert["observed_violations"] <= cert["n_samples"]:
            raise RuntimeError(f"{label}: invalid violation count for slot {idx}")
        if not math.isclose(
            float(cert["observed_violation_rate"]),
            float(cert["observed_violations"]) / float(cert["n_samples"]),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise RuntimeError(f"{label}: observed_violation_rate disagrees with count for slot {idx}")
        if bool(cert["certified"]) != (int(cert["observed_violations"]) <= int(cert["critical_k"])):
            raise RuntimeError(f"{label}: certificate pass flag disagrees with exact binomial critical_k for slot {idx}")

    # Replay the exact guard and sequential stopping path from gated_verifier_v2.py:527-554.
    has_incumbent_guard = n_slots >= 2 and roles[1] in {
        "empirical_feasible_incumbent",
        "safe_initial_incumbent",
    }
    if has_incumbent_guard:
        if len(certificates) < 2:
            raise RuntimeError(f"{label}: incumbent-guarded shortlist must test both slots 0 and 1")
        c0, c1 = certificates[0], certificates[1]
        if c0["certified"] and c1["certified"]:
            expected_n_certs = 2
            expected_selected = 0 if float(c0["sample_mean_obj"]) <= float(c1["sample_mean_obj"]) else 1
        elif c0["certified"]:
            expected_n_certs = 2
            expected_selected = 0
        elif c1["certified"]:
            expected_n_certs = 2
            expected_selected = 1
        else:
            expected_selected = None
            expected_n_certs = n_slots
            for idx in range(2, n_slots):
                if idx >= len(certificates):
                    raise RuntimeError(f"{label}: incomplete guarded verification cascade at slot {idx}")
                if certificates[idx]["certified"]:
                    expected_selected = idx
                    expected_n_certs = idx + 1
                    break
    else:
        expected_selected = None
        expected_n_certs = n_slots
        for idx in range(n_slots):
            if idx >= len(certificates):
                raise RuntimeError(f"{label}: incomplete unguarded verification cascade at slot {idx}")
            if certificates[idx]["certified"]:
                expected_selected = idx
                expected_n_certs = idx + 1
                break

    if len(certificates) != expected_n_certs:
        raise RuntimeError(
            f"{label}: verification cascade tested {len(certificates)} slots, expected {expected_n_certs}"
        )
    expected_certified = expected_selected is not None
    if run["certified"] != expected_certified or selected != expected_selected:
        raise RuntimeError(
            f"{label}: terminal decision (certified={run['certified']}, slot={selected}) "
            f"disagrees with verifier cascade (certified={expected_certified}, slot={expected_selected})"
        )
    if run["verification_calls_used"] != sum(cert["n_samples"] for cert in certificates):
        raise RuntimeError(f"{label}: verification fees differ from certificates")
    if deployed is not None:
        if (
            selected >= len(certificates)
            or not certificates[selected]["certified"]
            or run["selected_role"] != certificates[selected]["role"]
            or deployed != run["shortlist_policies"][selected]
        ):
            raise RuntimeError(f"{label}: deployment differs from its selected certificate")
    elif run["selected_role"] != "abstained_uncertified" or any(cert["certified"] for cert in certificates):
        raise RuntimeError(f"{label}: abstention differs from its slot certificates")
    trace = run["step_trace"]
    if len(trace) != 60:
        raise RuntimeError(f"{label}: expected 60 telemetry steps")
    for idx, step in enumerate(trace):
        _require_schema(step, _STEP_SCHEMA, label)
        small_score = step["max_score"] <= 1e-14
        _require_values(step, {
            "step": idx, "small_score_le_1e14": small_score,
            "actual_tiebreak_fallback": arm in _CASCADE_ARMS and small_score,
        }, label)
        if arm in _CASCADE_ARMS:
            _require_schema(step, _CASCADE_STEP_SCHEMA, label)
            if step["v_max"] != step["max_score"]:
                raise RuntimeError(f"{label}: Cascade score differs from v_max")
    for flag in _TRACE_FLAGS:
        _require_values(summary, {f"{flag}_steps": sum(step[flag] for step in trace)}, label)


def _expected_item_values(cell: dict[str, Any], fp: str, code_sha: str, *, stage: str) -> dict[str, Any]:
    return {
        **{key: cell[key] for key in ("idx", "target_idx", "n_fac", "task_id", "task_seed",
                                      "rep_seed", "cell_seed")},
        "job_id": cell["job_id" if stage == "stage1" else "s2_job_id"],
        "task_fingerprint": fp,
        "execution_code_sha256": code_sha,
        "truth_used": stage == "stage2",
    }


def _read_receipt_with_sha(path: Path) -> tuple[dict[str, Any], str]:
    try:
        raw = _output_path(path).read_bytes()
        doc = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Cannot read receipt {path}") from exc
    _require_schema(doc, {}, str(path))
    return doc, hashlib.sha256(raw).hexdigest()


def _read_receipt(path: Path) -> dict[str, Any]:
    return _read_receipt_with_sha(path)[0]


def _read_valid_stage_item_with_sha(
    path: Path,
    stage: str,
    cell: dict[str, Any],
    fp: str,
    code_sha: str,
    *,
    expected_s1_sha: str | None = None,
) -> tuple[dict[str, Any], str]:
    doc, sha = _read_receipt_with_sha(path)
    label = str(path)
    _require_values(doc, _expected_item_values(cell, fp, code_sha, stage=stage), label)
    runs_key = "runs" if stage == "stage1" else "audited_runs"
    _require_schema(doc, {runs_key: dict, "wall_seconds": _NUMBER}, label)
    if set(doc[runs_key]) != set(PLAN_B_ARMS):
        raise RuntimeError(f"{label}: expected all five Plan B arms")
    if stage == "stage2":
        expected_s2: dict[str, Any] = {
            "s1_job_id": cell["job_id"], "audit_seed": cell["audit_seed"],
            "deployed_outcome_and_cert_parity": True,
        }
        if expected_s1_sha is not None:
            expected_s2["stage1_receipt_sha256"] = expected_s1_sha
        _require_values(doc, expected_s2, label)
        _require_schema(doc, {
            "stage1_receipt_sha256": str,
            "audit_calls_used": int, **dict.fromkeys(("anchor_obj", "anchor_viol", "ref400_obj"), _NUMBER),
        }, label)
        if not (2000 <= int(doc["audit_calls_used"]) <= 2000 * (1 + 2 * len(PLAN_B_ARMS)) and int(doc["audit_calls_used"]) % 2000 == 0):
            raise RuntimeError(f"{label}: invalid audit_calls_used={doc['audit_calls_used']}")
        if not (0.0 <= float(doc["anchor_viol"]) <= 1.0):
            raise RuntimeError(f"{label}: out-of-range anchor_viol={doc['anchor_viol']}")
    for arm, run in doc[runs_key].items():
        _validate_run(run, cell, arm, stage=stage, label=f"{label} [{arm}]")
        if stage == "stage2":
            if (
                not math.isclose(float(run["anchor_obj"]), float(doc["anchor_obj"]), rel_tol=0.0, abs_tol=1e-12)
                or not math.isclose(float(run["anchor_viol"]), float(doc["anchor_viol"]), rel_tol=0.0, abs_tol=1e-12)
            ):
                raise RuntimeError(f"{label} [{arm}]: arm anchor metrics disagree with top-level receipt")
    return doc, sha


def _read_valid_stage_item(
    path: Path,
    stage: str,
    cell: dict[str, Any],
    fp: str,
    code_sha: str,
    *,
    expected_s1_sha: str | None = None,
) -> dict[str, Any]:
    return _read_valid_stage_item_with_sha(
        path, stage, cell, fp, code_sha, expected_s1_sha=expected_s1_sha,
    )[0]


def _expected_fingerprint(cell: dict[str, Any], rev13_dir: Path) -> str:
    return _load_rev13_fingerprints(str(rev13_dir))[(cell["target_idx"], cell["rep_seed"])]["task_fingerprint"]


def _validate_full_stage_with_shas(
    out_dir: Path,
    stage: str,
    rev13_dir: Path,
    code_sha: str,
    *,
    s1_shas: list[str] | None = None,
) -> list[tuple[dict[str, Any], str]]:
    cells = build_roster()
    paths = [stage_item_path(out_dir, stage, cell) for cell in cells]
    missing = [cell["idx"] for cell, path in zip(cells, paths) if not path.is_file()]
    if missing:
        raise RuntimeError(f"{stage} barrier incomplete: {len(missing)}/48 items missing (first={missing[0]})")
    items_dir = _output_path(out_dir / "stages" / stage / "items")
    if {path.name for path in items_dir.glob("*.json")} != {path.name for path in paths}:
        raise RuntimeError(f"{stage} barrier expected exactly 48 roster receipts in {items_dir}")
    out_items: list[tuple[dict[str, Any], str]] = []
    for idx, (cell, path) in enumerate(zip(cells, paths)):
        if stage == "stage2":
            exp_sha = s1_shas[idx] if s1_shas is not None else _file_sha256(stage_item_path(out_dir, "stage1", cell))
        else:
            exp_sha = None
        out_items.append(
            _read_valid_stage_item_with_sha(
                path, stage, cell, _expected_fingerprint(cell, rev13_dir), code_sha, expected_s1_sha=exp_sha,
            )
        )
    return out_items


def _validate_full_stage(
    out_dir: Path, stage: str, rev13_dir: Path, code_sha: str,
) -> list[dict[str, Any]]:
    return [doc for doc, _ in _validate_full_stage_with_shas(out_dir, stage, rev13_dir, code_sha)]


def _check_roster_cell(cell: dict[str, Any]) -> None:
    idx = cell.get("idx")
    if type(idx) is not int or not 0 <= idx < 48:
        raise ValueError(f"FACSIZE cell is outside the expected 48-stream roster: {cell}")
    _require_values(cell, build_roster()[idx], "FACSIZE roster cell")


def _validate_stage2_source(
    s1_doc: dict[str, Any],
    s2_doc: dict[str, Any],
    *,
    expected_s1_sha: str | None = None,
    cell: dict[str, Any] | None = None,
) -> None:
    if expected_s1_sha is not None:
        _require_values(s2_doc, {"stage1_receipt_sha256": expected_s1_sha}, f"{s2_doc['job_id']} vs stage1")
    use_cell = build_roster()[int(s1_doc["idx"])] if cell is None else cell
    x_anc = _make_problem(use_cell).domain_heuristic_anchor()
    anc_obj = float(s2_doc["anchor_obj"])
    anc_viol = float(s2_doc["anchor_viol"])
    expected_audit_calls = 2000
    seen_policy_metrics: list[tuple[np.ndarray, float, float]] = [(x_anc, anc_obj, anc_viol)]
    for arm in PLAN_B_ARMS:
        source = s1_doc["runs"][arm]
        aud = s2_doc["audited_runs"][arm]
        arm_label = f"{s2_doc['job_id']} [{arm}] vs stage1"
        _require_values(
            aud, {key: source[key] for key in _RUN_SCHEMA},
            arm_label,
        )
        x_prim = np.asarray(source["primary_policy"], dtype=float)
        prim_obj = float(aud["primary_mc_obj"])
        prim_viol = float(aud["primary_mc_viol"])
        if np.allclose(x_prim, x_anc, atol=1e-10, rtol=0.0):
            eff_prim = x_anc
            if not (math.isclose(prim_obj, anc_obj, rel_tol=0.0, abs_tol=1e-12) and math.isclose(prim_viol, anc_viol, rel_tol=0.0, abs_tol=1e-12)):
                raise RuntimeError(f"{arm_label}: primary equals anchor but primary audit metrics disagree with anchor")
        else:
            eff_prim = x_prim
            expected_audit_calls += 2000
        for prev_x, prev_obj, prev_viol in seen_policy_metrics:
            if np.array_equal(eff_prim, prev_x):
                if not (math.isclose(prim_obj, prev_obj, rel_tol=0.0, abs_tol=1e-12) and math.isclose(prim_viol, prev_viol, rel_tol=0.0, abs_tol=1e-12)):
                    raise RuntimeError(f"{arm_label}: primary audit metrics disagree with identical audited policy")
        seen_policy_metrics.append((eff_prim, prim_obj, prim_viol))

        if source["certified"] and source["deployed_policy"] is not None:
            x_dep = np.asarray(source["deployed_policy"], dtype=float)
            dep_obj = float(aud["sq_loss"])
            dep_viol = float(aud["deployed_viol"])
            if np.allclose(x_dep, x_prim, atol=1e-10, rtol=0.0):
                eff_dep = eff_prim
                if not (math.isclose(dep_obj, prim_obj, rel_tol=0.0, abs_tol=1e-12) and math.isclose(dep_viol, prim_viol, rel_tol=0.0, abs_tol=1e-12)):
                    raise RuntimeError(f"{arm_label}: deployed equals primary but audit metrics disagree")
            elif np.allclose(x_dep, x_anc, atol=1e-10, rtol=0.0):
                eff_dep = x_anc
                if not (math.isclose(dep_obj, anc_obj, rel_tol=0.0, abs_tol=1e-12) and math.isclose(dep_viol, anc_viol, rel_tol=0.0, abs_tol=1e-12)):
                    raise RuntimeError(f"{arm_label}: deployed equals anchor but audit metrics disagree")
            else:
                eff_dep = x_dep
                expected_audit_calls += 2000
            for prev_x, prev_obj, prev_viol in seen_policy_metrics:
                if np.array_equal(eff_dep, prev_x):
                    if not (math.isclose(dep_obj, prev_obj, rel_tol=0.0, abs_tol=1e-12) and math.isclose(dep_viol, prev_viol, rel_tol=0.0, abs_tol=1e-12)):
                        raise RuntimeError(f"{arm_label}: deployed audit metrics disagree with identical audited policy")
            seen_policy_metrics.append((eff_dep, dep_obj, dep_viol))

    if int(s2_doc["audit_calls_used"]) != expected_audit_calls:
        raise RuntimeError(
            f"{s2_doc['job_id']} vs stage1: audit_calls_used={s2_doc['audit_calls_used']} disagrees with "
            f"policy-reuse expected count {expected_audit_calls}"
        )


def execute_stage1_cell(
    cell: dict[str, Any],
    out_dir: Path = OUT_ROOT,
    rev10_dir: Path = REV10_DIR,
    rev13_dir: Path = REV13_DIR,
) -> dict[str, Any]:
    """Execute Stage 1 (`truth_used = False`) for one paired FACSIZE-Ext stream."""
    _enforce_single_thread_env()
    out_dir = _output_path(out_dir)
    code_sha = _verify_sealed_v2_or_sha()
    _check_roster_cell(cell)
    partial_dir = _output_path(out_dir / "stages" / "stage1" / "partials" / cell["job_id"])
    lock_path = _output_path(partial_dir / "write.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh, fcntl.LOCK_EX)
        return _complete_stage1_cell(cell, out_dir, rev10_dir, rev13_dir, code_sha, partial_dir)


def _complete_stage1_cell(
    cell: dict[str, Any], out_dir: Path, rev10_dir: Path, rev13_dir: Path, code_sha: str, partial_dir: Path,
) -> dict[str, Any]:
    item_path = stage_item_path(out_dir, "stage1", cell)
    if item_path.is_file():
        _read_valid_stage_item(item_path, "stage1", cell, _expected_fingerprint(cell, rev13_dir), code_sha)
        return {"idx": cell["idx"], "job_id": cell["job_id"], "status": "cached"}

    t0 = time.monotonic()
    p_check = _make_problem(cell)
    fp = verify_stream_fingerprint(p_check, cell, rev13_dir=rev13_dir)
    provenance = _expected_item_values(cell, fp, code_sha, stage="stage1")

    runs_out: dict[str, Any] = {}
    for arm_name in PLAN_B_ARMS:
        partial_path = _output_path(partial_dir / f"{arm_name}.json")
        expected = {**provenance, "arm": arm_name}
        label = str(partial_path)
        if partial_path.is_file():
            partial = _read_receipt(partial_path)
            _require_values(partial, expected, label)
            _require_schema(partial, {"run": dict}, label)
            run = partial["run"]
            _validate_run(run, cell, arm_name, stage="stage1", label=label)
        else:
            run = run_traced_arm(
                _make_problem(cell),
                _load_facsize_prior(str(rev10_dir)),
                arm_name=arm_name,
                seed=cell["cell_seed"],
            )
            _validate_run(run, cell, arm_name, stage="stage1", label=label)
            _write_json(partial_path, {**expected, "run": run})
        runs_out[arm_name] = run

    _verify_against_rev10_stage1(
        runs_out["SingleSlotKG-Trace"],
        rev10_arm_name="GP-FTA-SingleSlotKG",
        cell=cell,
        rev10_dir=rev10_dir,
    )
    _verify_against_rev10_stage1(
        runs_out["CascadeKG-Trace"],
        rev10_arm_name="GP-FTA-ECKG",
        cell=cell,
        rev10_dir=rev10_dir,
    )

    _write_json(item_path, {
        **provenance,
        "wall_seconds": float(time.monotonic() - t0),
        "runs": runs_out,
    })
    return {"idx": cell["idx"], "job_id": cell["job_id"], "status": "ok"}


def execute_stage2_item(
    cell: dict[str, Any],
    out_dir: Path = OUT_ROOT,
    rev10_dir: Path = REV10_DIR,
    rev13_dir: Path = REV13_DIR,
) -> dict[str, Any]:
    """Execute Stage 2 (`truth_used = True`, post-barrier) audit on exact `aud_seed`."""
    _enforce_single_thread_env()
    out_dir = _output_path(out_dir)
    code_sha = _verify_sealed_v2_or_sha()
    _check_roster_cell(cell)
    s1_doc, s1_sha = _validate_full_stage_with_shas(out_dir, "stage1", rev13_dir, code_sha)[cell["idx"]]
    item_path = stage_item_path(out_dir, "stage2", cell)
    if item_path.is_file():
        s2_doc = _read_valid_stage_item(
            item_path, "stage2", cell, s1_doc["task_fingerprint"], code_sha, expected_s1_sha=s1_sha,
        )
        _validate_stage2_source(s1_doc, s2_doc, expected_s1_sha=s1_sha)
        return {"idx": cell["idx"], "job_id": cell["s2_job_id"], "status": "cached"}

    t0 = time.monotonic()
    prob = _make_problem(cell)
    fp = verify_stream_fingerprint(prob, cell, rev13_dir=rev13_dir)
    if fp != s1_doc["task_fingerprint"]:
        raise AssertionError(f"Stage 1 vs Stage 2 fingerprint mismatch on {cell['job_id']}")

    aud_seed = int(cell["audit_seed"])
    x_anc = prob.domain_heuristic_anchor()
    anc_aud = prob.audit_ground_truth(x_anc, n_eval=2000, seed=aud_seed, split="audit")
    anc_obj = float(anc_aud["mc_objective_mean"])
    anc_viol = float(anc_aud["mc_violation_prob"])

    key = (int(cell["target_idx"]), int(cell["rep_seed"]))
    r10_item = _load_rev10_facsize_map(str(rev10_dir))[key]
    r10_eckg = r10_item["audited_runs"]["GP-FTA-ECKG"]
    r10_sskg = r10_item["audited_runs"]["GP-FTA-SingleSlotKG"]
    if abs(anc_obj - float(r10_eckg["anchor_obj"])) > 1e-9 or abs(anc_viol - float(r10_eckg["anchor_viol"])) > 1e-9:
        raise AssertionError(f"Anchor audit mismatch vs rev10 at {key}")

    audited_runs: dict[str, Any] = {}
    for arm_name in PLAN_B_ARMS:
        rd = s1_doc["runs"][arm_name]
        cert = bool(rd["certified"])
        x_prim = np.asarray(rd["primary_policy"], dtype=float)
        prim_aud = (
            dict(anc_aud)
            if np.allclose(x_prim, x_anc, atol=1e-10, rtol=0.0)
            else prob.audit_ground_truth(x_prim, n_eval=2000, seed=aud_seed, split="audit")
        )
        if cert and rd["deployed_policy"] is not None:
            x_dep = np.asarray(rd["deployed_policy"], dtype=float)
            if np.allclose(x_dep, x_prim, atol=1e-10, rtol=0.0):
                dep_aud = dict(prim_aud)
            elif np.allclose(x_dep, x_anc, atol=1e-10, rtol=0.0):
                dep_aud = dict(anc_aud)
            else:
                dep_aud = prob.audit_ground_truth(x_dep, n_eval=2000, seed=aud_seed, split="audit")
            sq_loss = float(dep_aud["mc_objective_mean"])
            dep_viol = float(dep_aud["mc_violation_prob"])
            op_viol = dep_viol
            safety_class = str(dep_aud["safety_audit_class"])
            exceed_05 = bool(dep_viol > 0.05)
        else:
            sq_loss = anc_obj
            dep_viol = None
            op_viol = anc_viol
            safety_class = "abstained_not_deployed"
            exceed_05 = False

        audited_runs[arm_name] = {
            "method_name": arm_name,
            "certified": cert,
            "decision_state": rd["decision_state"],
            "selected_slot": rd["selected_slot"],
            "selected_role": rd["selected_role"],
            "shortlist_roles": rd["shortlist_roles"],
            "search_calls_used": int(rd["search_calls_used"]),
            "verification_calls_used": int(rd["verification_calls_used"]),
            "total_target_calls": int(rd["total_target_calls"]),
            "wall_time_sec": float(rd["wall_time_sec"]),
            "n_unique_policies_evaluated": int(rd["n_unique_policies_evaluated"]),
            "n_replication_queries": int(rd["n_replication_queries"]),
            "anchor_obj": anc_obj,
            "anchor_viol": anc_viol,
            "sq_loss": sq_loss,
            "operating_viol": op_viol,
            "deployed_viol": dep_viol,
            "primary_mc_obj": float(prim_aud["mc_objective_mean"]),
            "primary_mc_viol": float(prim_aud["mc_violation_prob"]),
            "safety_audit_class": safety_class,
            "audit_exceed_05": exceed_05,
            "trace_summary": rd["trace_summary"],
        }

    # Check deployed objective and operating risk against the rev10 audit aggregates.
    for tr_arm, r10_ref in (
        ("SingleSlotKG-Trace", r10_sskg),
        ("CascadeKG-Trace", r10_eckg),
    ):
        if abs(audited_runs[tr_arm]["sq_loss"] - float(r10_ref["sq_loss"])) > 1e-9:
            raise AssertionError(
                f"{tr_arm} sq_loss mismatch vs rev10 at {key}: "
                f"got {audited_runs[tr_arm]['sq_loss']}, expected {r10_ref['sq_loss']}"
            )
        if abs(audited_runs[tr_arm]["operating_viol"] - float(r10_ref["operating_viol"])) > 1e-9:
            raise AssertionError(
                f"{tr_arm} operating_viol mismatch vs rev10 at {key}: "
                f"got {audited_runs[tr_arm]['operating_viol']}, expected {r10_ref['operating_viol']}"
            )

    if _file_sha256(stage_item_path(out_dir, "stage1", cell)) != s1_sha:
        raise RuntimeError(f"Stage 1 receipt changed during Stage 2 audit on {cell['job_id']}")

    _write_json(item_path, {
        "idx": int(cell["idx"]),
        "job_id": cell["s2_job_id"],
        "s1_job_id": cell["job_id"],
        "stage1_receipt_sha256": s1_sha,
        "target_idx": int(cell["target_idx"]),
        "n_fac": int(cell["n_fac"]),
        "task_seed": int(cell["task_seed"]),
        "task_id": cell["task_id"],
        "task_fingerprint": fp,
        "rep_seed": int(cell["rep_seed"]),
        "cell_seed": int(cell["cell_seed"]),
        "audit_seed": aud_seed,
        "anchor_obj": anc_obj,
        "anchor_viol": anc_viol,
        "ref400_obj": float(r10_item["ref400_obj"]),
        "audit_calls_used": int(prob.audit_calls),
        "deployed_outcome_and_cert_parity": True,
        "execution_code_sha256": code_sha,
        "truth_used": True,
        "wall_seconds": float(time.monotonic() - t0),
        "audited_runs": audited_runs,
    })
    return {"idx": cell["idx"], "job_id": cell["s2_job_id"], "status": "ok"}


execute_stage2_cell = execute_stage2_item


def _paired_stats(diffs: np.ndarray) -> dict[str, Any]:
    d = np.asarray(diffs, dtype=float)
    n = int(d.size)
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se_d = sd_d / math.sqrt(max(n, 1))
    scale = float(np.max(np.abs(d))) if n > 0 else 0.0
    is_const = (n <= 1) or (scale == 0.0) or (float(np.ptp(d)) <= 1e-12 * scale)
    if not is_const and se_d > 0.0:
        t_stat = mean_d / se_d
        p_t = float(2.0 * student_t.sf(abs(t_stat), df=n - 1))
        t_crit = float(student_t.ppf(0.975, df=n - 1))
    else:
        p_t = 0.0 if scale > 0.0 and abs(mean_d) > 0.0 else 1.0
        t_crit = 0.0
    nz = d[np.abs(d) > 1e-12]
    if nz.size >= 5:
        try:
            p_w = float(wilcoxon(nz).pvalue)
        except Exception:
            p_w = 1.0
    else:
        p_w = 1.0
    wins = int(np.sum(d > 1e-12))
    losses = int(np.sum(d < -1e-12))
    ties = int(n - wins - losses)
    return {
        "n_tasks": n,
        "df": n - 1,
        "mean_diff": _stab_float(mean_d),
        "se_diff": _stab_float(se_d),
        "ci95_lo": _stab_float(mean_d - t_crit * se_d),
        "ci95_hi": _stab_float(mean_d + t_crit * se_d),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "wlt": f"{wins}/{losses}/{ties}",
        "p_two_sided": _stab_float(p_t),
        "p_wilcoxon": _stab_float(p_w),
    }


def _holm_adjust(p_vals: list[float]) -> list[float]:
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.empty(m, dtype=float)
    run_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_vals[idx]) * float(m - rank))
        run_max = max(run_max, val)
        adj[idx] = run_max
    return [_stab_float(float(v)) for v in adj]


def reduce_all(
    out_dir: Path = OUT_ROOT,
    rev10_dir: Path = REV10_DIR,
    rev13_dir: Path = REV13_DIR,
) -> dict[str, Any]:
    """Verify full stage1+stage2 completion and build deterministic compact inputs, CSVs, and summary."""
    _enforce_single_thread_env()
    out_dir = _output_path(out_dir)
    code_sha = _verify_sealed_v2_or_sha()
    cells = build_roster()

    s1_items = _validate_full_stage_with_shas(out_dir, "stage1", rev13_dir, code_sha)
    s1_docs = [doc for doc, _ in s1_items]
    s1_shas = [sha for _, sha in s1_items]
    s2_items = _validate_full_stage_with_shas(out_dir, "stage2", rev13_dir, code_sha, s1_shas=s1_shas)
    s2_docs = [doc for doc, _ in s2_items]
    for s1_doc, s1_sha, s2_doc in zip(s1_docs, s1_shas, s2_docs):
        _validate_stage2_source(s1_doc, s2_doc, expected_s1_sha=s1_sha)

    rev10_ro = _read_json(rev10_dir / "rev10_complete_readout.json")
    r10_fac = rev10_ro["simopt_facsize1_external_benchmark"]
    fac_anc_mean = float(r10_fac["anchor_mean_obj"])
    fac_ref400_mean = float(r10_fac["ref400_mean_obj"])
    fac_gap = max(fac_anc_mean - fac_ref400_mean, 1e-8)
    r10_map = _load_rev10_facsize_map(str(rev10_dir))
    r13_map = _load_rev13_fingerprints(str(rev13_dir))

    # 1. Per-run CSV ledger (48 streams x 5 Plan B arms = 240 rows)
    ledger_rows: list[dict[str, Any]] = []
    for c, s2 in zip(cells, s2_docs):
        for arm_name in PLAN_B_ARMS:
            r = s2["audited_runs"][arm_name]
            ts = r["trace_summary"]
            ledger_rows.append({
                "idx": c["idx"],
                "target_task_idx": c["target_idx"],
                "task_id": c["task_id"],
                "n_fac": c["n_fac"],
                "task_seed": c["task_seed"],
                "task_fingerprint": s2["task_fingerprint"],
                "rep_seed": c["rep_seed"],
                "cell_seed": c["cell_seed"],
                "audit_seed": c["audit_seed"],
                "method_name": arm_name,
                "certified": r["certified"],
                "selected_slot": "" if r["selected_slot"] is None else r["selected_slot"],
                "selected_role": r["selected_role"],
                "search_calls_used": r["search_calls_used"],
                "verification_calls_used": r["verification_calls_used"],
                "total_target_calls": r["total_target_calls"],
                "wall_time_sec": f"{r['wall_time_sec']:.6f}",
                "n_unique_policies_evaluated": r["n_unique_policies_evaluated"],
                "n_replication_queries": r["n_replication_queries"],
                "anchor_obj": f"{r['anchor_obj']:.8f}",
                "ref400_obj": f"{s2['ref400_obj']:.8f}",
                "status_quo_loss": f"{r['sq_loss']:.8f}",
                "operating_viol_prob": f"{r['operating_viol']:.6f}",
                "primary_mc_obj": f"{r['primary_mc_obj']:.8f}",
                "primary_mc_viol_prob": f"{r['primary_mc_viol']:.6f}",
                "audit_exceed_05": r["audit_exceed_05"],
                **{f"{flag}_steps": ts[f"{flag}_steps"] for flag in _TRACE_FLAGS},
                **{f"mean_{field}": ts[f"mean_{field}"] for field in _INNOVATION_FIELDS},
                "revisit_steps": ts["revisit_steps"],
                "sq_query_steps": ts["sq_query_steps"],
                "mean_query_l2_from_sq": f"{ts['mean_query_l2_from_sq']:.6f}",
                "primary_l2_from_sq": f"{ts['primary_l2_from_sq']:.6f}",
                "mean_selected_a0": f"{ts['mean_selected_a0']:.6f}",
                "step59_max_pool_a0": f"{ts['step59_max_pool_a0']:.6f}",
                "step59_num_eval_ge_055": ts["step59_num_eval_ge_055"],
                "source_released_steps": ts["source_released_steps"],
                "step59_eta_f": f"{ts['step59_eta_f']:.6f}",
                "step59_eta_g": f"{ts['step59_eta_g']:.6f}",
            })

    ledger_csv_path = _output_path(out_dir / "per_run_ledger.csv")
    ledger_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with ledger_csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(ledger_rows[0].keys()))
        w.writeheader()
        w.writerows(ledger_rows)

    # 2. Step-level aggregated trajectory CSV across all 48 streams (5 arms x 60 steps = 300 rows)
    step_rows: list[dict[str, Any]] = []
    step_curves_by_arm: dict[str, list[dict[str, Any]]] = {}
    for arm_name in PLAN_B_ARMS:
        arm_curve: list[dict[str, Any]] = []
        for st_i in range(60):
            pts = [s1["runs"][arm_name]["step_trace"][st_i] for s1 in s1_docs]
            row_s = {
                "method_name": arm_name,
                "step": st_i,
                **{f"{flag}_rate": float(np.mean([p[flag] for p in pts])) for flag in _TRACE_FLAGS},
                **{
                    f"mean_{field}": float(np.mean([p[field] for p in pts]))
                    for field in _INNOVATION_FIELDS
                },
                "revisit_rate": float(np.mean([p["is_revisit"] for p in pts])),
                "sq_query_rate": float(np.mean([p["query_is_sq"] for p in pts])),
                "mean_max_score": float(np.mean([p["max_score"] for p in pts])),
                "median_max_score": float(np.median([p["max_score"] for p in pts])),
                "mean_query_l2_from_sq": float(np.mean([p["query_l2_from_sq"] for p in pts])),
                "mean_selected_a0": float(np.mean([p["selected_a0"] for p in pts])),
                "mean_max_pool_a0": float(np.mean([p["max_pool_a0"] for p in pts])),
                "mean_p50_pool_a0": float(np.mean([p["p50_pool_a0"] for p in pts])),
                "mean_p75_pool_a0": float(np.mean([p["p75_pool_a0"] for p in pts])),
                "mean_p90_pool_a0": float(np.mean([p["p90_pool_a0"] for p in pts])),
                "mean_num_eval_ge_055": float(np.mean([p["num_eval_ge_055"] for p in pts])),
                "frac_runs_with_eval_ge_055": float(np.mean([p["num_eval_ge_055"] > 0 for p in pts])),
                "source_released_rate": float(np.mean([p["is_source_released"] for p in pts])),
                "mean_eta_f": float(np.mean([p["eta_f"] for p in pts])),
                "mean_eta_g": float(np.mean([p["eta_g"] for p in pts])),
                "mean_obj_min_pool": float(np.mean([p["mean_obj_min_pool"] for p in pts])),
                "mean_obj_sq": float(np.mean([p["mean_obj_sq"] for p in pts])),
            }
            arm_curve.append(row_s)
            step_rows.append(row_s)
        step_curves_by_arm[arm_name] = arm_curve

    step_csv_path = _output_path(out_dir / "step_telemetry_by_arm.csv")
    with step_csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(step_rows[0].keys()))
        w.writeheader()
        w.writerows(_stabilize(step_rows))

    # 3. Task-level (n=24, df=23) arm summaries & contrasts
    s2_by_key = {(int(d["target_idx"]), int(d["rep_seed"])): d for d in s2_docs}
    anc_task_vec = np.array(
        [float(s2_by_key[(ti, 2046112001)]["anchor_obj"]) for ti in range(24)], dtype=float
    )
    fac_anchor_sd = max(float(np.std(anc_task_vec, ddof=1)), 1e-8)

    task_vecs: dict[str, np.ndarray] = {}
    arms_summary: dict[str, Any] = {}

    for arm_name in PLAN_B_ARMS:
        t_vec = np.array([
            float(np.mean([
                _stab_float(s2_by_key[(t_i, rs)]["audited_runs"][arm_name]["sq_loss"])
                for rs in (2046112001, 2046112002)
            ]))
            for t_i in range(24)
        ], dtype=float)
        task_vecs[arm_name] = t_vec
        all_r = [s2_by_key[(t_i, rs)]["audited_runs"][arm_name] for t_i in range(24) for rs in (2046112001, 2046112002)]
        ml = float(np.mean(t_vec))
        slot_counts = {"0": 0, "1": 0, "2": 0, "abstained": 0}
        role_counts: dict[str, int] = {}
        for r in all_r:
            role_counts[r["selected_role"]] = role_counts.get(r["selected_role"], 0) + 1
            if r["certified"] and r["selected_slot"] is not None:
                slot_counts[str(int(r["selected_slot"]))] += 1
            else:
                slot_counts["abstained"] += 1
        arms_summary[arm_name] = {
            "mean_sq_loss": ml,
            "se_sq_loss": float(np.std(t_vec, ddof=1) / math.sqrt(t_vec.size)),
            "ref400_ratio_pct": 100.0 * (fac_anc_mean - ml) / fac_gap,
            "cert_count": int(sum(1 for r in all_r if r["certified"])),
            "n_runs": len(all_r),
            "selected_slot_counts": slot_counts,
            "selected_role_counts": role_counts,
            "mean_total_calls": float(np.mean([r["total_target_calls"] for r in all_r])),
            "mean_verif_calls": float(np.mean([r["verification_calls_used"] for r in all_r])),
            "mean_wall_sec": float(np.mean([r["wall_time_sec"] for r in all_r])),
            "mean_unique_policies": float(np.mean([r["n_unique_policies_evaluated"] for r in all_r])),
            "mean_replication_queries": float(np.mean([r["n_replication_queries"] for r in all_r])),
            "mean_op_viol": float(np.mean([r["operating_viol"] for r in all_r])),
            "audit_exceed_count": int(sum(1 for r in all_r if r["certified"] and r["audit_exceed_05"])),
            "primary_feasible_count": int(sum(1 for r in all_r if r["primary_mc_viol"] <= 0.05)),
            "mean_primary_mc_obj": float(np.mean([r["primary_mc_obj"] for r in all_r])),
            "mean_primary_mc_viol": float(np.mean([r["primary_mc_viol"] for r in all_r])),
        }

    # Include sealed reference arms from rev10 / rev13 for unified paired contrasts
    for ref_arm in REV10_REF_ARMS:
        t_vec = np.array([
            float(np.mean([
                _stab_float(r10_map[(t_i, rs)]["audited_runs"][ref_arm]["sq_loss"])
                for rs in (2046112001, 2046112002)
            ]))
            for t_i in range(24)
        ], dtype=float)
        task_vecs[ref_arm] = t_vec
        all_r = [r10_map[(t_i, rs)]["audited_runs"][ref_arm] for t_i in range(24) for rs in (2046112001, 2046112002)]
        ml = float(np.mean(t_vec))
        arms_summary[ref_arm] = {
            "source": "sealed_v2_or_rev10_or_complete_v1",
            "mean_sq_loss": ml,
            "se_sq_loss": float(np.std(t_vec, ddof=1) / math.sqrt(t_vec.size)),
            "ref400_ratio_pct": 100.0 * (fac_anc_mean - ml) / fac_gap,
            "cert_count": int(sum(1 for r in all_r if r["certified"])),
            "n_runs": len(all_r),
            "mean_total_calls": float(np.mean([r["total_target_calls"] for r in all_r])),
            "mean_verif_calls": float(np.mean([r["verification_calls_used"] for r in all_r])),
            "mean_wall_sec": float(np.mean([r["wall_time_sec"] for r in all_r])),
            "mean_op_viol": float(np.mean([r["operating_viol"] for r in all_r])),
            "audit_exceed_count": int(sum(1 for r in all_r if r["certified"] and r["audit_exceed_05"])),
        }

    t_vec_lite = np.array([
        float(np.mean([
            _stab_float(r13_map[(t_i, rs)]["audited_runs"]["GP-FTA-Lite"]["sq_loss"])
            for rs in (2046112001, 2046112002)
        ]))
        for t_i in range(24)
    ], dtype=float)
    task_vecs["GP-FTA-Lite"] = t_vec_lite

    # Compare paired deployed-loss vectors for the traced arms and rev10 reference arms.
    if not np.allclose(task_vecs["CascadeKG-Trace"], task_vecs["GP-FTA-ECKG"], rtol=0.0, atol=1e-10):
        raise AssertionError("CascadeKG-Trace task vector differs from rev10 GP-FTA-ECKG!")
    if not np.allclose(task_vecs["SingleSlotKG-Trace"], task_vecs["GP-FTA-SingleSlotKG"], rtol=0.0, atol=1e-10):
        raise AssertionError("SingleSlotKG-Trace task vector differs from rev10 GP-FTA-SingleSlotKG!")

    def _contrast_pair(arm_a: str, arm_b: str) -> dict[str, Any]:
        diff_native = task_vecs[arm_a] - task_vecs[arm_b]
        return {
            "definition": f"{arm_a} minus {arm_b} (positive favors {arm_b})",
            "native": _paired_stats(diff_native),
            "anchor_sd": _paired_stats(diff_native / fac_anchor_sd),
        }

    contrasts_vs_cascade = {
        arm: _contrast_pair(arm, "CascadeKG-Trace")
        for arm in (
            "Tightened-MarginalKG-p50",
            "SingleSlotKG-Trace",
            "SingleSlotKG-ColdTarget",
            "CascadeKG-ColdTarget",
            "GP-FTA-FeasibleKG",
            "PublicPsi-TargetGP-TS",
            "GP-FTA-Lite",
        )
    }
    plan_b_4new = [
        "Tightened-MarginalKG-p50",
        "SingleSlotKG-Trace",
        "SingleSlotKG-ColdTarget",
        "CascadeKG-ColdTarget",
    ]
    for arm, hp in zip(plan_b_4new, _holm_adjust([contrasts_vs_cascade[a]["native"]["p_two_sided"] for a in plan_b_4new])):
        contrasts_vs_cascade[arm]["native"]["p_holm_4planb"] = hp
        contrasts_vs_cascade[arm]["anchor_sd"]["p_holm_4planb"] = hp

    factorial_and_mechanism_contrasts = {
        "marginal_minus_tightened_p50": _contrast_pair("GP-FTA-FeasibleKG", "Tightened-MarginalKG-p50"),
        "tightened_p50_minus_singleslot_warm": _contrast_pair("Tightened-MarginalKG-p50", "SingleSlotKG-Trace"),
        "warm_singleslot_minus_warm_cascade": _contrast_pair("SingleSlotKG-Trace", "CascadeKG-Trace"),
        "cold_singleslot_minus_cold_cascade": _contrast_pair("SingleSlotKG-ColdTarget", "CascadeKG-ColdTarget"),
        "cold_singleslot_minus_ca_ts": _contrast_pair("SingleSlotKG-ColdTarget", "PublicPsi-TargetGP-TS"),
        "cold_cascade_minus_ca_ts": _contrast_pair("CascadeKG-ColdTarget", "PublicPsi-TargetGP-TS"),
        "warm_minus_cold_singleslot": _contrast_pair("SingleSlotKG-Trace", "SingleSlotKG-ColdTarget"),
        "warm_minus_cold_cascade": _contrast_pair("CascadeKG-Trace", "CascadeKG-ColdTarget"),
        "warm_minus_cold_multislot_interaction": {
            "definition": "(SingleSlotKG-Trace - CascadeKG-Trace) minus (SingleSlotKG-ColdTarget - CascadeKG-ColdTarget)",
            "native": _paired_stats(
                (task_vecs["SingleSlotKG-Trace"] - task_vecs["CascadeKG-Trace"])
                - (task_vecs["SingleSlotKG-ColdTarget"] - task_vecs["CascadeKG-ColdTarget"])
            ),
        },
    }

    # 4. Aggregated stall / fallback telemetry across all 48 runs per arm
    stall_telemetry: dict[str, Any] = {}
    for arm_name in PLAN_B_ARMS:
        ts_list = [s2["audited_runs"][arm_name]["trace_summary"] for s2 in s2_docs]
        rev_arr = np.array([t["revisit_steps"] for t in ts_list], dtype=float)
        sq_arr = np.array([t["sq_query_steps"] for t in ts_list], dtype=float)
        l2_arr = np.array([t["mean_query_l2_from_sq"] for t in ts_list], dtype=float)
        pl2_arr = np.array([t["primary_l2_from_sq"] for t in ts_list], dtype=float)
        dl2_vals = [t["deployed_l2_from_sq"] for t in ts_list if t["deployed_l2_from_sq"] is not None]
        first_ge = [t["first_step_eval_ge_055"] for t in ts_list if t["first_step_eval_ge_055"] is not None]

        entry: dict[str, Any] = {
            "n_runs": len(ts_list),
            "mean_revisit_steps_of_60": float(np.mean(rev_arr)),
            "median_revisit_steps_of_60": float(np.median(rev_arr)),
            "mean_sq_query_steps_of_60": float(np.mean(sq_arr)),
            "median_sq_query_steps_of_60": float(np.median(sq_arr)),
            "mean_query_l2_from_sq": float(np.mean(l2_arr)),
            "mean_primary_l2_from_sq": float(np.mean(pl2_arr)),
            "mean_deployed_l2_from_sq": float(np.mean(dl2_vals)) if dl2_vals else None,
            "mean_selected_a0": float(np.mean([t["mean_selected_a0"] for t in ts_list])),
            "mean_max_pool_a0": float(np.mean([t["mean_max_pool_a0"] for t in ts_list])),
            "step0_pool_a0_quantiles_mean": {
                "p50": float(np.mean([t["step0_p50_pool_a0"] for t in ts_list])),
                "p75": float(np.mean([t["step0_p75_pool_a0"] for t in ts_list])),
                "p90": float(np.mean([t["step0_p90_pool_a0"] for t in ts_list])),
                "max": float(np.mean([t["step0_max_pool_a0"] for t in ts_list])),
            },
            "step59_pool_a0_quantiles_mean": {
                "p50": float(np.mean([t["step59_p50_pool_a0"] for t in ts_list])),
                "p75": float(np.mean([t["step59_p75_pool_a0"] for t in ts_list])),
                "p90": float(np.mean([t["step59_p90_pool_a0"] for t in ts_list])),
                "max": float(np.mean([t["step59_max_pool_a0"] for t in ts_list])),
            },
            "step0_mean_num_eval_ge_055": float(np.mean([t["step0_num_eval_ge_055"] for t in ts_list])),
            "step59_mean_num_eval_ge_055": float(np.mean([t["step59_num_eval_ge_055"] for t in ts_list])),
            "runs_reaching_eval_ge_055": len(first_ge),
            "mean_first_step_eval_ge_055": float(np.mean(first_ge)) if first_ge else None,
            "mean_source_released_steps_of_60": float(np.mean([t["source_released_steps"] for t in ts_list])),
            "step0_source_released_runs": int(sum(1 for t in ts_list if t["step0_source_released"])),
            "step59_source_released_runs": int(sum(1 for t in ts_list if t["step59_source_released"])),
            "mean_eta_f": float(np.mean([t["mean_eta_f"] for t in ts_list])),
            "mean_eta_g": float(np.mean([t["mean_eta_g"] for t in ts_list])),
            "step59_mean_eta_f": float(np.mean([t["step59_eta_f"] for t in ts_list])),
            "step59_mean_eta_g": float(np.mean([t["step59_eta_g"] for t in ts_list])),
            "mean_pool_obj_saving_vs_sq": float(np.mean([t["mean_pool_obj_saving_vs_sq"] for t in ts_list])),
        }
        for flag in _TRACE_FLAGS:
            counts = np.array([t[f"{flag}_steps"] for t in ts_list], dtype=float)
            entry[flag] = {
                "mean_steps_of_60": float(np.mean(counts)),
                "median_steps_of_60": float(np.median(counts)),
                "q25_steps": float(np.quantile(counts, 0.25)),
                "q75_steps": float(np.quantile(counts, 0.75)),
                "fraction": float(np.mean(counts) / 60.0),
                "runs_with_ge_30_steps": int(np.sum(counts >= 30)),
                "runs_with_all_60_steps": int(np.sum(counts == 60)),
                **{
                    f"mean_{period}": float(np.mean([t[f"{flag}_{period}"] for t in ts_list]))
                    for period in ("early20", "mid20", "late20")
                },
            }
        for field in _INNOVATION_FIELDS:
            entry[f"mean_{field}"] = float(np.mean([t[f"mean_{field}"] for t in ts_list]))
        if arm_name in _CASCADE_ARMS:
            entry["mean_voi_total"] = float(np.mean([t["mean_voi_total"] for t in ts_list]))
            entry["mean_voi_refine"] = float(np.mean([t["mean_voi_refine"] for t in ts_list]))
            entry["mean_voi_admit"] = float(np.mean([t["mean_voi_admit"] for t in ts_list]))
            entry["mean_disagreed_with_single_slot_steps"] = float(
                np.mean([t["disagreed_with_single_slot_steps"] for t in ts_list])
            )
        stall_telemetry[arm_name] = entry

    compact_payload = _stabilize({
        "execution_code_sha256": code_sha,
        "alpha_prime_p50": ALPHA_PRIME_P50,
        "slot0_pass_power_at_alpha_prime_p50": float(binom.cdf(1, 112, ALPHA_PRIME_P50)),
        "items": s2_docs,
        "step_curves_by_arm": step_curves_by_arm,
    })
    _write_json(out_dir / "plan_b_facsize_compact_inputs.json", compact_payload)

    total_search_calls = sum(
        int(s2["audited_runs"][a]["search_calls_used"]) for s2 in s2_docs for a in PLAN_B_ARMS
    )
    total_verif_calls = sum(
        int(s2["audited_runs"][a]["verification_calls_used"]) for s2 in s2_docs for a in PLAN_B_ARMS
    )
    total_audit_calls = sum(int(s2["audit_calls_used"]) for s2 in s2_docs)

    summary = _stabilize({
        "protocol_id": "PROTOCOL_PLAN_B_FACSIZE_DIAGNOSTICS_V1",
        "execution_code_sha256": code_sha,
        "pairing_verified_48_of_48": True,
        "deployed_outcome_and_cert_parity": {
            "reference": "v2_or_rev10_or_complete_v1",
            "streams_verified": sum(item["deployed_outcome_and_cert_parity"] for item in s2_docs),
        },
        "source_target_seed_overlap_count": 0,
        "anchor_mean_obj": fac_anc_mean,
        "anchor_task_sd": fac_anchor_sd,
        "ref400_mean_obj": fac_ref400_mean,
        "alpha_prime_p50": ALPHA_PRIME_P50,
        "slot0_pass_power_at_alpha_prime_p50": float(binom.cdf(1, 112, ALPHA_PRIME_P50)),
        "ledger_csv_sha256": hashlib.sha256(ledger_csv_path.read_bytes()).hexdigest(),
        "step_telemetry_csv_sha256": hashlib.sha256(step_csv_path.read_bytes()).hexdigest(),
        "fees": {
            "search_calls": total_search_calls,
            "verification_calls": total_verif_calls,
            "audit_calls": total_audit_calls,
        },
        "arms": arms_summary,
        "contrasts_vs_cascade_kg": contrasts_vs_cascade,
        "factorial_and_mechanism_contrasts": factorial_and_mechanism_contrasts,
        "stall_and_fallback_telemetry": stall_telemetry,
    })
    _write_json(out_dir / "summary.json", summary)
    return summary


def _run_cell_entry(arg: tuple[str, dict[str, Any], str, str, str]) -> dict[str, Any]:
    stage, cell, out_str, r10_str, r13_str = arg
    _enforce_single_thread_env()
    if stage == "stage1":
        return execute_stage1_cell(cell, out_dir=Path(out_str), rev10_dir=Path(r10_str), rev13_dir=Path(r13_str))
    if stage == "stage2":
        return execute_stage2_item(cell, out_dir=Path(out_str), rev10_dir=Path(r10_str), rev13_dir=Path(r13_str))
    raise ValueError(f"Unknown stage {stage!r}")


def selftest() -> None:
    """Deterministic fingerprints and synthetic single-process wiring checks."""
    from unittest import TestCase

    _enforce_single_thread_env()
    code_sha = compute_v2_or_code_sha256()
    if code_sha not in (SEALED_V2_OR_SHA256, FROZEN_GIT_HEAD_V2_OR_SHA256):
        raise RuntimeError(f"Unexpected v2_or SHA for selftest: {code_sha}")
    if code_sha == FROZEN_GIT_HEAD_V2_OR_SHA256:
        print(f"selftest: allowing local worktree v2_or SHA {code_sha}")
    assert abs(float(binom.cdf(1, 112, ALPHA_PRIME_P50)) - 0.50) < 1e-9

    checks = TestCase()
    cells = build_roster()
    c0 = cells[0]
    for cell in cells:
        prob = _make_problem(cell)
        verify_stream_fingerprint(prob, cell)
        assert prob.search_calls == prob.verification_calls == prob.audit_calls == 0

    with patch.dict(globals(), {"compute_v2_or_code_sha256": lambda: FROZEN_GIT_HEAD_V2_OR_SHA256}):
        for cli_args in (["describe", "--stage", "stage1"], ["run", "stage1"]):
            with patch.object(sys, "argv", ["run_plan_b_facsize_diagnostics.py", *cli_args]):
                with checks.assertRaisesRegex(RuntimeError, "expected sealed SHA"):
                    main()

    cov = np.array([[0.0, 0.0], [0.0, 0.25]])
    pred = SimpleNamespace(
        mean_obj=np.array([2.0, 1.8]),
        mean_con=np.array([-1.0, -0.5]),
        std_con=np.sqrt(np.diag(cov)),
        ucb_aleatoric_var_con=np.ones(2),
        r_perp_con=np.zeros(2),
        cov_obj=cov,
        cov_con=2.0 * cov,
        aleatoric_var_obj=np.full(2, 0.5),
        aleatoric_var_con=np.full(2, 1.0),
    )
    model = SimpleNamespace(unique_records=(), _policy_key=tuple, _records_by_key={})
    cascade_diag = {
        "chosen_voi_total": 0.0, "chosen_voi_refine": 0.0, "chosen_voi_admit": 0.0,
        "disagreed_with_single_slot": False, "disagreed_with_feasible_kg": False,
    }

    def step(prob, idx, chosen, score, cascade):
        anchor = prob.domain_heuristic_anchor()
        return _record_step_telemetry(
            step_idx=idx, raw_max_score=score, chosen_idx=chosen, pred=pred, problem=prob,
            model=model, cands=[anchor, 0.5 * anchor], is_cascade=cascade, batch_reps=2,
            cascade_diag=cascade_diag if cascade else None,
        )

    prob = _make_problem(c0)
    small_non_cascade = step(prob, 0, 1, 1e-14, False)
    small_cascade = step(prob, 0, 1, 1e-14, True)
    assert small_non_cascade["small_score_le_1e14"] and not small_non_cascade["actual_tiebreak_fallback"]
    assert small_cascade["small_score_le_1e14"] and small_cascade["actual_tiebreak_fallback"]
    assert math.isclose(small_cascade["posterior_obj_innovation_linf"], 0.25 / math.sqrt(0.5))
    assert math.isclose(small_cascade["posterior_con_innovation_linf"], 0.5)
    above_threshold = step(prob, 0, 0, 2e-14, True)
    assert not above_threshold["small_score_le_1e14"] and not above_threshold["actual_tiebreak_fallback"]
    assert all(above_threshold[field] == 0.0 for field in _INNOVATION_FIELDS)

    def synthetic_arm(prob, prior, *, arm_name, seed):
        is_cascade = arm_name in _CASCADE_ARMS
        trace = [step(prob, idx, 1, 1e-14, is_cascade) for idx in range(60)]
        anchor = prob.domain_heuristic_anchor().tolist()
        return {
            "method_name": arm_name, "task_id": prob.task_id, "seed": seed,
            "search_calls_used": 136, "verification_calls_used": 112, "total_target_calls": 248,
            "wall_time_sec": 0.0, "n_unique_policies_evaluated": 8, "n_replication_queries": 60,
            "decision_state": "abstention", "certified": False, "selected_slot": None,
            "selected_role": "abstained_uncertified", "shortlist_roles": ["primary"],
            "primary_policy": anchor, "deployed_policy": None, "shortlist_policies": [anchor],
            "slot_certificates": [{
                "slot_index": 0, "role": "primary", "method": "exact_binomial", "certified": False,
                "n_samples": 112, "critical_k": 1, "delta_allocated": 0.05,
                "observed_violations": 11, "p_value_or_margin": 0.9,
                "observed_violation_rate": 11 / 112, "sample_mean_obj": 2.0, "sample_mean_con": -0.5,
            }],
            "step_trace": trace,
            "trace_summary": _summarize_step_trace(
                trace, is_cascade=is_cascade, primary_l2_from_sq=0.0, deployed_l2_from_sq=None,
            ),
        }

    def fail_on_second_arm(prob, prior, *, arm_name, seed):
        if arm_name == PLAN_B_ARMS[1]:
            raise RuntimeError("injected failure after first arm")
        return synthetic_arm(prob, prior, arm_name=arm_name, seed=seed)

    test_sha = SEALED_V2_OR_SHA256
    with tempfile.TemporaryDirectory(prefix="plan_b_b2_selftest_") as tmp_s:
        tmp_dir = Path(tmp_s)
        out = tmp_dir / "out"
        outside = tmp_dir / "outside"
        out.mkdir()
        outside.mkdir()
        escape = out / "escape"
        escape.symlink_to(outside, target_is_directory=True)
        with patch.dict(globals(), {
            "OUT_ROOT": out,
            "compute_v2_or_code_sha256": lambda: test_sha,
            "_load_facsize_prior": lambda _: None,
            "_verify_against_rev10_stage1": lambda *args, **kwargs: None,
        }):
            for invalid in (outside, escape):
                argv = ["run_plan_b_facsize_diagnostics.py", "describe", "--stage", "stage1",
                        "--out-dir", str(invalid)]
                with patch.object(sys, "argv", argv), checks.assertRaisesRegex(ValueError, "must be under"):
                    main()
            assert not (outside / "stages").exists()

            partial_path = out / "stages" / "stage1" / "partials" / c0["job_id"] / f"{PLAN_B_ARMS[0]}.json"
            s1_path = stage_item_path(out, "stage1", c0)
            with patch.dict(globals(), {"run_traced_arm": fail_on_second_arm}):
                with checks.assertRaisesRegex(RuntimeError, "injected failure"):
                    execute_stage1_cell(c0, out)
            partial = _read_receipt(partial_path)
            assert partial["run"]["verification_calls_used"] == 112
            assert not s1_path.exists()

            def record_pending_arm(prob, prior, *, arm_name, seed):
                resumed_arms.append(arm_name)
                return synthetic_arm(prob, prior, arm_name=arm_name, seed=seed)

            resumed_arms = []
            with patch.dict(globals(), {"run_traced_arm": record_pending_arm}):
                _write_json(partial_path, {**partial, "execution_code_sha256": "corrupt"})
                with checks.assertRaisesRegex(RuntimeError, "execution_code_sha256"):
                    execute_stage1_cell(c0, out)
                _write_json(partial_path, partial)
                assert execute_stage1_cell(c0, out)["status"] == "ok"
                assert execute_stage1_cell(c0, out)["status"] == "cached"
            assert resumed_arms == list(PLAN_B_ARMS[1:])
            s1_doc = _read_receipt(s1_path)
            assert s1_doc["runs"][PLAN_B_ARMS[0]] == partial["run"]
            assert sum(run["total_target_calls"] for run in s1_doc["runs"].values()) == 5 * 248

            _write_json(s1_path, {**s1_doc, "job_id": "wrong job"})
            with checks.assertRaisesRegex(RuntimeError, "job_id"):
                execute_stage1_cell(c0, out)
            _write_json(s1_path, s1_doc)
            with checks.assertRaisesRegex(RuntimeError, "47/48 items missing"):
                execute_stage2_item(c0, out)

            # Fill the roster with synthetic receipts and verify that a different cell's corruption blocks audit.
            for cell in cells[1:]:
                fixture = _make_problem(cell)
                fp = _expected_fingerprint(cell, REV13_DIR)
                runs = {
                    arm: {
                        **s1_doc["runs"][arm], "task_id": cell["task_id"], "seed": cell["cell_seed"],
                        "primary_policy": fixture.domain_heuristic_anchor().tolist(),
                        "shortlist_policies": [fixture.domain_heuristic_anchor().tolist()],
                    }
                    for arm in PLAN_B_ARMS
                }
                _write_json(stage_item_path(out, "stage1", cell), {
                    **_expected_item_values(cell, fp, test_sha, stage="stage1"),
                    "wall_seconds": 0.0, "runs": runs,
                })
            last_path = stage_item_path(out, "stage1", cells[-1])
            last = _read_receipt(last_path)
            _write_json(last_path, {**last, "truth_used": True})
            with checks.assertRaisesRegex(RuntimeError, "truth_used"):
                execute_stage2_item(c0, out)
            _write_json(last_path, last)

            # The validated full barrier allows the worker to proceed to the audit.
            def reached_audit(*args, **kwargs):
                raise RuntimeError("synthetic audit entry reached")

            with patch.object(SimOptFacilitySizingBenchmark, "audit_ground_truth", reached_audit):
                with checks.assertRaisesRegex(RuntimeError, "synthetic audit entry reached"):
                    execute_stage2_item(c0, out)
            _write_json(stage_item_path(out, "stage2", c0), {"idx": 47})
            with checks.assertRaisesRegex(RuntimeError, "invalid idx"):
                execute_stage2_item(c0, out)

            # Zero-SE paired stats edge cases + scale-invariant nonconstant test (21 zeros + 3x1e-14).
            assert _paired_stats(np.full(24, 0.25))["p_two_sided"] == 0.0
            assert _paired_stats(np.full(24, -0.10))["p_two_sided"] == 0.0
            assert _paired_stats(np.zeros(24))["p_two_sided"] == 1.0
            small_nc = np.array([0.0] * 21 + [1e-14] * 3, dtype=float)
            ps1 = _paired_stats(small_nc)
            ps10 = _paired_stats(10.0 * small_nc)
            exp_p_nc = float(2.0 * student_t.sf(math.sqrt(3.0 * 23.0 / 21.0), df=23))
            assert math.isclose(ps1["p_two_sided"], exp_p_nc, rel_tol=1e-11, abs_tol=1e-12)
            assert math.isclose(ps1["p_two_sided"], ps10["p_two_sided"], rel_tol=1e-11, abs_tol=1e-12)
            assert ps1["ci95_lo"] < 0.0 < ps1["ci95_hi"] and ps10["ci95_lo"] < 0.0 < ps10["ci95_hi"]

            # Verifier guard & sequential stopping path checks (gated_verifier_v2.py:527-554).
            p0 = prob.domain_heuristic_anchor().tolist()
            p1 = (0.5 * prob.domain_heuristic_anchor()).tolist()
            p2 = (0.25 * prob.domain_heuristic_anchor()).tolist()
            base_g = dict(s1_doc["runs"][PLAN_B_ARMS[0]])
            base_g.update({
                "shortlist_roles": ["posterior_primary", "empirical_feasible_incumbent", "conservative_fallback"],
                "primary_policy": p0,
                "shortlist_policies": [p0, p1, p2],
            })
            c0_fail = {
                "slot_index": 0, "role": "posterior_primary", "method": "exact_binomial", "certified": False,
                "n_samples": 112, "critical_k": 1, "delta_allocated": 0.025,
                "observed_violations": 8, "p_value_or_margin": 0.9,
                "observed_violation_rate": 8 / 112, "sample_mean_obj": 2.0, "sample_mean_con": 0.1,
            }
            c0_pass = {
                **c0_fail, "certified": True, "observed_violations": 1,
                "observed_violation_rate": 1 / 112, "sample_mean_obj": 2.1, "sample_mean_con": -0.2,
            }
            c1_pass_better = {
                "slot_index": 1, "role": "empirical_feasible_incumbent", "method": "exact_binomial", "certified": True,
                "n_samples": 128, "critical_k": 1, "delta_allocated": 0.015,
                "observed_violations": 0, "p_value_or_margin": 0.001,
                "observed_violation_rate": 0.0, "sample_mean_obj": 1.9, "sample_mean_con": -0.3,
            }
            c1_pass_tie = {**c1_pass_better, "sample_mean_obj": 2.1}
            c1_fail = {
                **c1_pass_better, "certified": False, "observed_violations": 5, "observed_violation_rate": 5 / 128,
            }
            c2_pass = {
                "slot_index": 2, "role": "conservative_fallback", "method": "exact_binomial", "certified": True,
                "n_samples": 140, "critical_k": 1, "delta_allocated": 0.010,
                "observed_violations": 1, "p_value_or_margin": 0.006,
                "observed_violation_rate": 1 / 140, "sample_mean_obj": 2.5, "sample_mean_con": -0.4,
            }
            # Counterexample 1: guarded 3-slot fails slot 0 (8/112) and stops early after 112 calls -> rejected!
            bad_early_stop = {
                **base_g, "verification_calls_used": 112, "total_target_calls": 248,
                "certified": False, "decision_state": "abstention", "selected_slot": None,
                "selected_role": "abstained_uncertified", "deployed_policy": None,
                "slot_certificates": [c0_fail],
            }
            with checks.assertRaisesRegex(RuntimeError, "must test both slots 0 and 1"):
                _validate_run(bad_early_stop, c0, PLAN_B_ARMS[0], stage="stage1", label="guard_early")
            # Guarded dual-pass must pick lower sample_mean_obj (slot 1 here), breaking ties to slot 0.
            bad_dual = {
                **base_g, "verification_calls_used": 240, "total_target_calls": 376,
                "certified": True, "decision_state": "certified_deployment", "selected_slot": 0,
                "selected_role": "posterior_primary", "deployed_policy": p0,
                "slot_certificates": [c0_pass, c1_pass_better],
            }
            with checks.assertRaisesRegex(RuntimeError, "disagrees with verifier cascade"):
                _validate_run(bad_dual, c0, PLAN_B_ARMS[0], stage="stage1", label="guard_dual")
            ok_dual_tie = {
                **bad_dual, "slot_certificates": [c0_pass, c1_pass_tie],
            }
            _validate_run(ok_dual_tie, c0, PLAN_B_ARMS[0], stage="stage1", label="guard_dual_tie")
            # Guarded slots 0 & 1 both fail -> must test slot 2; stopping at 2 slots rejected, testing slot 2 accepted.
            bad_missing_s2 = {
                **base_g, "verification_calls_used": 240, "total_target_calls": 376,
                "certified": False, "decision_state": "abstention", "selected_slot": None,
                "selected_role": "abstained_uncertified", "deployed_policy": None,
                "slot_certificates": [c0_fail, c1_fail],
            }
            with checks.assertRaisesRegex(RuntimeError, "incomplete guarded verification cascade"):
                _validate_run(bad_missing_s2, c0, PLAN_B_ARMS[0], stage="stage1", label="guard_missing_s2")
            ok_slot2 = {
                **base_g, "verification_calls_used": 380, "total_target_calls": 516,
                "certified": True, "decision_state": "certified_deployment", "selected_slot": 2,
                "selected_role": "conservative_fallback", "deployed_policy": p2,
                "slot_certificates": [c0_fail, c1_fail, c2_pass],
            }
            _validate_run(ok_slot2, c0, PLAN_B_ARMS[0], stage="stage1", label="guard_slot2_pass")
            # Unguarded 2-slot shortlist stopping late after slot 0 passed -> rejected!
            bad_unguarded_extra = {
                **base_g,
                "shortlist_roles": ["posterior_primary", "conservative_fallback"],
                "shortlist_policies": [p0, p1],
                "verification_calls_used": 240, "total_target_calls": 376,
                "certified": True, "decision_state": "certified_deployment", "selected_slot": 0,
                "selected_role": "posterior_primary", "deployed_policy": p0,
                "slot_certificates": [
                    {**c0_pass, "delta_allocated": 0.625 * DELTA},
                    {**c1_pass_better, "role": "conservative_fallback", "delta_allocated": 0.375 * DELTA},
                ],
            }
            with checks.assertRaisesRegex(RuntimeError, "tested 2 slots, expected 1"):
                _validate_run(bad_unguarded_extra, c0, PLAN_B_ARMS[0], stage="stage1", label="unguard_extra")

            # Counterexample 2: Stage 2 binds full Stage 1 receipt SHA-256 (mutating a cold arm policy invalidates cache & full check).
            s1_sha_c0 = _file_sha256(s1_path)
            s2_valid_c0 = {
                **_expected_item_values(c0, s1_doc["task_fingerprint"], test_sha, stage="stage2"),
                "s1_job_id": c0["job_id"], "stage1_receipt_sha256": s1_sha_c0,
                "audit_seed": c0["audit_seed"], "anchor_obj": 2.8, "anchor_viol": 0.02, "ref400_obj": 2.4,
                "audit_calls_used": 2000, "deployed_outcome_and_cert_parity": True, "wall_seconds": 0.1,
                "audited_runs": {
                    arm: {
                        **{k: s1_doc["runs"][arm][k] for k in _RUN_SCHEMA},
                        "method_name": arm, "anchor_obj": 2.8, "anchor_viol": 0.02, "sq_loss": 2.8,
                        "operating_viol": 0.02, "deployed_viol": None, "primary_mc_obj": 2.8,
                        "primary_mc_viol": 0.02, "safety_audit_class": "abstained_not_deployed",
                        "audit_exceed_05": False,
                    }
                    for arm in PLAN_B_ARMS
                },
            }
            _write_json(stage_item_path(out, "stage2", c0), s2_valid_c0)
            assert execute_stage2_item(c0, out)["status"] == "cached"
            # Mutate cold arm's nominated primary_policy in Stage 1 without changing summary/selected_slot -> rejected!
            s1_mut = json.loads(json.dumps(s1_doc))
            cold_arm = "CascadeKG-ColdTarget"
            s1_mut["runs"][cold_arm]["primary_policy"] = p1
            s1_mut["runs"][cold_arm]["shortlist_policies"] = [p1]
            _write_json(s1_path, s1_mut)
            with checks.assertRaisesRegex(RuntimeError, "stage1_receipt_sha256"):
                execute_stage2_item(c0, out)
            with checks.assertRaisesRegex(RuntimeError, "stage1_receipt_sha256"):
                _validate_stage2_source(s1_mut, s2_valid_c0, expected_s1_sha=_file_sha256(s1_path))
            _write_json(s1_path, s1_doc)
            assert execute_stage2_item(c0, out)["status"] == "cached"

            # Stage 2 audit outcome semantics, policy-reuse fees/metrics, and sealed safety_audit_class checks.
            s2_bad_calls = json.loads(json.dumps(s2_valid_c0))
            s2_bad_calls["audit_calls_used"] = -2000
            _write_json(stage_item_path(out, "stage2", c0), s2_bad_calls)
            with checks.assertRaisesRegex(RuntimeError, "invalid audit_calls_used"):
                execute_stage2_item(c0, out)
            # Counterexample: all 5 primaries equal anchor & all abstain -> expected 2000 calls, so 22000 rejected!
            s2_inflated_calls = json.loads(json.dumps(s2_valid_c0))
            s2_inflated_calls["audit_calls_used"] = 22000
            _write_json(stage_item_path(out, "stage2", c0), s2_inflated_calls)
            with checks.assertRaisesRegex(RuntimeError, "policy-reuse expected count 2000"):
                execute_stage2_item(c0, out)
            # Counterexample: primary equals anchor, changing primary_mc_viol from 0.02 to 0.90 rejected!
            s2_bad_reuse = json.loads(json.dumps(s2_valid_c0))
            s2_bad_reuse["audited_runs"][PLAN_B_ARMS[0]]["primary_mc_viol"] = 0.90
            _write_json(stage_item_path(out, "stage2", c0), s2_bad_reuse)
            with checks.assertRaisesRegex(RuntimeError, "primary equals anchor"):
                execute_stage2_item(c0, out)
            # Counterexample: certified arm with invented safety_audit_class rejected!
            bad_cert_run = {
                **s2_valid_c0["audited_runs"][PLAN_B_ARMS[0]],
                "certified": True, "decision_state": "certified_deployment", "selected_slot": 0,
                "deployed_viol": 0.01, "operating_viol": 0.01, "audit_exceed_05": False,
                "safety_audit_class": "invented_safe_class",
            }
            with checks.assertRaisesRegex(RuntimeError, "invalid safety_audit_class"):
                _validate_run(bad_cert_run, c0, PLAN_B_ARMS[0], stage="stage2", label="invented_cls")
            s2_bad_abstain = json.loads(json.dumps(s2_valid_c0))
            s2_bad_abstain["audited_runs"][PLAN_B_ARMS[0]]["operating_viol"] = 1.9
            _write_json(stage_item_path(out, "stage2", c0), s2_bad_abstain)
            with checks.assertRaisesRegex(RuntimeError, "out-of-range probability"):
                execute_stage2_item(c0, out)
            s2_bad_flag = json.loads(json.dumps(s2_valid_c0))
            s2_bad_flag["audited_runs"][PLAN_B_ARMS[0]]["audit_exceed_05"] = True
            _write_json(stage_item_path(out, "stage2", c0), s2_bad_flag)
            with checks.assertRaisesRegex(RuntimeError, "audit_exceed_05=False"):
                execute_stage2_item(c0, out)

            # TOCTOU: replacing Stage 1 mid-audit must NOT write or cache a Stage 2 receipt under replacement hash.
            stage_item_path(out, "stage2", c0).unlink()
            r10_c0 = _load_rev10_facsize_map(str(REV10_DIR))[(int(c0["target_idx"]), int(c0["rep_seed"]))]
            r10_ref0 = r10_c0["audited_runs"]["GP-FTA-ECKG"]

            def _swap_s1_during_audit(self_p, x, n_eval=2000, seed=0, split="audit"):
                self_p.audit_calls += int(n_eval)
                _write_json(s1_path, s1_mut)
                return {
                    "mc_objective_mean": float(r10_ref0["anchor_obj"]),
                    "mc_violation_prob": float(r10_ref0["anchor_viol"]),
                    "safety_audit_class": _expected_safety_audit_class(float(r10_ref0["anchor_viol"])),
                    "n_audit_samples": int(n_eval),
                }

            mock_r10_item = {
                "ref400_obj": 2.4,
                "audited_runs": {
                    "GP-FTA-ECKG": {"anchor_obj": float(r10_ref0["anchor_obj"]), "anchor_viol": float(r10_ref0["anchor_viol"]),
                                    "sq_loss": float(r10_ref0["anchor_obj"]), "operating_viol": float(r10_ref0["anchor_viol"])},
                    "GP-FTA-SingleSlotKG": {"anchor_obj": float(r10_ref0["anchor_obj"]), "anchor_viol": float(r10_ref0["anchor_viol"]),
                                            "sq_loss": float(r10_ref0["anchor_obj"]), "operating_viol": float(r10_ref0["anchor_viol"])},
                },
            }
            with (
                patch.dict(globals(), {"_load_rev10_facsize_map": lambda _: {(int(c0["target_idx"]), int(c0["rep_seed"])): mock_r10_item}}),
                patch.object(SimOptFacilitySizingBenchmark, "audit_ground_truth", _swap_s1_during_audit),
            ):
                with checks.assertRaisesRegex(RuntimeError, "Stage 1 receipt changed during Stage 2 audit"):
                    execute_stage2_item(c0, out)
            assert not stage_item_path(out, "stage2", c0).exists()
            _write_json(s1_path, s1_doc)

    print(json.dumps({
        "selftest": "PASSED",
        "v2_or_sha256": code_sha,
        "paired_fingerprints_verified": len(cells),
        "stage1_arms_resumed": len(resumed_arms),
        "incomplete_and_corrupt_stage1_rejected": True,
        "verifier_cascade_guard_and_stopping_checked": True,
        "stage2_full_stage1_sha_linkage_checked": True,
        "stage2_audit_semantics_and_toctou_checked": True,
        "zero_se_paired_stats_checked": True,
        "output_escape_rejected": True,
        "unsealed_production_sha_rejected": True,
        "small_scores_fallbacks_and_innovation_checked": True,
    }))


def main() -> None:
    _enforce_single_thread_env()
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("selftest")

    p_desc = sub.add_parser("describe")
    p_desc.add_argument("--stage", choices=("stage1", "stage2"), required=True)
    p_desc.add_argument("--out-dir", type=Path, default=OUT_ROOT)

    p_run = sub.add_parser("run")
    p_run.add_argument("stage", choices=("stage1", "stage2", "reduce"))
    p_run.add_argument("--start", type=int, default=0)
    p_run.add_argument("--end", type=int, default=48)
    p_run.add_argument("--workers", type=int, default=1)
    p_run.add_argument("--out-dir", type=Path, default=OUT_ROOT)

    args = parser.parse_args()

    if args.cmd == "selftest":
        selftest()
        return

    cells = build_roster()
    out_dir = _output_path(args.out_dir)
    code_sha = _verify_sealed_v2_or_sha()

    if args.cmd == "describe":
        desc_path = _output_path(out_dir / "stages" / args.stage / "jobs.json")
        desc = {
            "stage": args.stage,
            "execution_code_sha256": code_sha,
            "truth_used": args.stage == "stage2",
            "n_jobs": len(cells),
            "jobs": cells,
        }
        _write_json(desc_path, desc)
        print(json.dumps({"stage": args.stage, "n_jobs": len(cells), "path": str(desc_path)}))
        return

    if args.stage == "reduce":
        summary = reduce_all(out_dir=out_dir, rev10_dir=REV10_DIR, rev13_dir=REV13_DIR)
        print(
            json.dumps({
                "reduced": True,
                "arms_mean_sq_loss": {a: summary["arms"][a]["mean_sq_loss"] for a in PLAN_B_ARMS},
            })
        )
        return

    desc_path = _output_path(out_dir / "stages" / args.stage / "jobs.json")
    if not desc_path.is_file():
        _write_json(
            desc_path,
            {
                "stage": args.stage,
                "execution_code_sha256": code_sha,
                "truth_used": args.stage == "stage2",
                "n_jobs": len(cells),
                "jobs": cells,
            },
        )

    start_i = max(0, int(args.start))
    end_i = min(len(cells), int(args.end))
    work_items = [
        (args.stage, cells[i], str(out_dir), str(REV10_DIR), str(REV13_DIR))
        for i in range(start_i, end_i)
    ]
    n_workers = max(1, min(int(args.workers), len(work_items))) if work_items else 1
    if n_workers == 1:
        for item in work_items:
            print(json.dumps(_run_cell_entry(item)), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_run_cell_entry, it) for it in work_items]
            for fut in as_completed(futs):
                print(json.dumps(fut.result()), flush=True)

    if args.stage == "stage2" and all(stage_item_path(out_dir, "stage2", c).is_file() for c in cells):
        lock_path = _output_path(out_dir / "stages" / "reduce.lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh, fcntl.LOCK_EX)
            if not _output_path(out_dir / "summary.json").is_file():
                reduce_all(out_dir=out_dir, rev10_dir=REV10_DIR, rev13_dir=REV13_DIR)


if __name__ == "__main__":
    main()
