"""Phase 1A Track C Feasibility Micro-Gate Runner & Governance Aggregator.

Executes the GPT-6 Pro Round-3 §6.1 & §6.3 Track C Constrained Rover Trajectory
Feasibility Micro-Gate (`<= 2.0 core-hours` hard cap on `node001..node006`):
- Native 56D explicit-endpoint B-spline rover trajectory (`free_dim = 56`,
  `total_control_points = 30`, zero equality manifold).
- Stage 1 (`stage1-shard` / `stage1-single`): Solves `M_src = 40` fresh source tasks
  (`20 trn / 20 cal`) via frozen pure black-box multi-start search (`reference_quality_set`,
  `global_optimum_availability = not_available`), plus 8 post-hoc target reference audits
  strictly isolated from Stage 2 and Stage 3.
- Stage 2 (`stage2-fit-cal`): Fits context-conditioned `(R(C), Q(.|C))` (`L1`, `L2A`, `L2N`
  with 5-fold train-only CV primary selection), `Unconditional-Gen` (matched capacity ignoring
  `phi(C)`), and exact 4-step train-time `Shuffled-Context-NegCtrl` (deranged train pairing ->
  refit -> re-calibrate on true `cal` -> test on true targets).
- Stage 3 (`stage3-shard` / `stage3-single`): Evaluates ALL 7 mandatory arms (`200` joint
  `(obj, con)` queries per task, randomized arm execution order, CRN-paired initial 20 queries
  between `Contextual-Static-RQ` and `Contextual-Dynamic-RQ`, plus clean `L1` vs `L2N` vs `L2A`
  generator comparison) on the 8 fresh dev target tasks.
- Stage 4 (`aggregate`): Verifies immutable `run_governance`, builds the 7-arm micro-gate table
  at 50 / 100 / 200 queries, paired causal attributions, CPU/core-hour ledger, and explicit
  micro-gate pass/fail verdict in strict RFC-8259 JSON (`allow_nan=False`, zero NaNs).
"""

from __future__ import annotations

import os

# Enforce single-threaded CPU execution BEFORE importing numpy/scipy/torch
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
import pickle
import resource
import socket
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

torch.set_num_threads(1)

from src.benchmarks.track_c_rover import (
    FREE_DECISION_DIM,
    TOTAL_CONTROL_POINTS,
    RoverFamilyConfig,
    RoverReferenceRecord,
    RoverSearchRunResult,
    RoverStalactiteBundle,
    _draw_sobol_box,
    build_rover_structured_context,
    decision_from_control_points,
    evaluate_bspline_trajectory,
    fit_and_calibrate_rover_stalactite,
    make_blackbox_rover_oracle,
    mask_context_unconditional,
    repair_rover_candidate,
    run_nearest_context_repair_rover,
    run_scbo_rover,
    run_sobol_random_rover,
    sample_rover_task,
    solve_rover_reference_blackbox,
)
from src.core.config import collect_runtime_metadata, hash_array, hash_dict, make_rng
from src.core.interfaces import (
    CostBreakdown,
    CutDomain,
    MetricAvailability,
    ProtectedReferenceRule,
    StalagmiteModel,
    StructuredContext,
)
from src.stalactite.explicit_cuts import FullDomainCut, MixedBoxCutDomain, estimate_region_mass
from src.stalagmite.l1_parametric_law import L1ParametricLaw
from src.stalagmite.l2_analytic_gmm import L2AnalyticGMM
from src.stalagmite.l2_neural_cfm import L2NeuralCFM

PROVENANCE_REL_PATH = Path("experiments") / ".bmp_trackc_provenance.json"
MAX_WORKERS_PER_NODE = 16
HARD_BUDGET_CAP_CORE_HOURS = 2.0
INFEASIBLE_CAPPED_OBJECTIVE = 6.0  # Pre-registered penalty for infeasible runs in capped mean

REQUIRED_7_ARMS: Tuple[str, ...] = (
    "Sobol-Random",
    "Nearest-Context-Repair",
    "Unconditional-Gen",
    "SCBO",
    "Contextual-Static-RQ",
    "Contextual-Dynamic-RQ",
    "Shuffled-Context-NegCtrl",
)


# ---------------------------------------------------------------------------
# Strict RFC-8259 JSON & Governance Helpers
# ---------------------------------------------------------------------------

def json_safe_float(val: float) -> Any:
    f = float(val)
    if math.isnan(f):
        raise ValueError("Refusing to serialize NaN in Track C record")
    if math.isinf(f):
        return "+inf" if f > 0 else "-inf"
    if f == 0.0:
        return 0.0
    return round(f, 8)


def parse_safe_float(val: Any) -> float:
    if val == "+inf":
        return math.inf
    if val == "-inf":
        return -math.inf
    return float(val)


def sanitize_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return json_safe_float(float(obj))
    if isinstance(obj, np.ndarray):
        return [sanitize_json(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    raise TypeError(f"Cannot serialize object of type {type(obj).__name__} to strict JSON")


def write_json_atomic(path: Path, payload: Any) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_json(payload)
    text = json.dumps(clean, indent=2, allow_nan=False) + "\n"
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return path.stat().st_size


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _code_hashes() -> Dict[str, str]:
    return {
        "track_c_rover_sha256": _file_sha256(REPO_ROOT / "src" / "benchmarks" / "track_c_rover.py"),
        "runner_sha256": _file_sha256(Path(__file__).resolve()),
        "calibration_sha256": _file_sha256(REPO_ROOT / "src" / "stalactite" / "calibration.py"),
        "l1_sha256": _file_sha256(REPO_ROOT / "src" / "stalagmite" / "l1_parametric_law.py"),
        "l2n_sha256": _file_sha256(REPO_ROOT / "src" / "stalagmite" / "l2_neural_cfm.py"),
    }


def resolve_source_commit(explicit_commit: Optional[str] = None) -> str:
    if explicit_commit and explicit_commit.strip() and explicit_commit.strip() != "auto":
        return explicit_commit.strip()
    env_c = os.environ.get("BMP_SOURCE_COMMIT", "").strip()
    if env_c:
        return env_c
    for rel in (PROVENANCE_REL_PATH, Path("experiments") / ".bmp_code_provenance.json"):
        pf = REPO_ROOT / rel
        if pf.exists():
            try:
                prov = json.loads(pf.read_text(encoding="utf-8"))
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


def _deterministic_seed(*parts: Any) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 63) - 1)


def _peak_rss_mb() -> float:
    ru_kb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return ru_kb / (1024.0 * 1024.0) if sys.platform == "darwin" else ru_kb / 1024.0


def _cost_to_dict(cb: CostBreakdown) -> Dict[str, Any]:
    return {
        "oracle_calls": int(cb.oracle_calls),
        "verification_samples": int(cb.verification_samples),
        "wall_sec": json_safe_float(cb.wall_sec),
        "generation_sec": json_safe_float(cb.generation_sec),
        "projection_sec": json_safe_float(cb.projection_sec),
        "repair_sec": json_safe_float(cb.repair_sec),
        "subsolve_sec": json_safe_float(cb.subsolve_sec),
        "verification_sec": json_safe_float(cb.verification_sec),
        "offline_archive_sec": json_safe_float(cb.offline_archive_sec),
        "offline_fit_sec": json_safe_float(cb.offline_fit_sec),
        "offline_witness_sec": json_safe_float(cb.offline_witness_sec),
        "failed_retries": int(cb.failed_retries),
    }


def _make_governance(
    run_id: str,
    source_commit: str,
    manifest_hash: str,
    stage: str,
    smoke: bool,
) -> Dict[str, Any]:
    return {
        "run_id": str(run_id),
        "source_commit": str(source_commit),
        "manifest_hash": str(manifest_hash),
        "stage": str(stage),
        "smoke": bool(smoke),
        "hostname": socket.gethostname().split(".")[0],
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "peak_rss_mb": json_safe_float(_peak_rss_mb()),
        "code_hashes": _code_hashes(),
        "runtime": collect_runtime_metadata({"torch_num_threads": int(torch.get_num_threads())}),
    }


def _governance_matches(rec: Dict[str, Any], run_id: str, manifest_hash: str, smoke: bool) -> bool:
    gov = rec.get("run_governance")
    if not isinstance(gov, dict):
        return False
    return (
        gov.get("run_id") == str(run_id)
        and gov.get("manifest_hash") == str(manifest_hash)
        and bool(gov.get("smoke")) == bool(smoke)
        and bool(gov.get("runtime", {}).get("is_single_thread_compliant", False))
    )


# ---------------------------------------------------------------------------
# Track C Micro-Gate Manifest (40 Source = 20 trn + 20 cal, 8 Dev Targets)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrackCManifestEntry:
    global_idx: int
    role: str  # "train" | "cal" | "dev_target"
    role_idx: int
    instance_id: str
    task_seed: int
    ref_seed: int


def build_trackc_microgate_manifest(smoke: bool = False) -> Tuple[List[TrackCManifestEntry], str]:
    """Build deterministic Track C manifest (`40 src + 8 dev_target` or `8 src + 2 target` smoke)."""
    if smoke:
        n_trn, n_cal, n_tgt = 4, 4, 2
        seed_tag = "trackc_microgate_smoke_v1"
    else:
        n_trn, n_cal, n_tgt = 20, 20, 8
        seed_tag = "trackc_microgate_full_v1"

    entries: List[TrackCManifestEntry] = []
    g_idx = 0
    for role, count in (("train", n_trn), ("cal", n_cal), ("dev_target", n_tgt)):
        for r_idx in range(count):
            inst_id = f"rover_{role}_{r_idx:03d}"
            t_seed = _deterministic_seed(seed_tag, "task_spec", role, r_idx)
            r_seed = _deterministic_seed(seed_tag, "ref_solve", role, r_idx)
            entries.append(
                TrackCManifestEntry(
                    global_idx=g_idx,
                    role=role,
                    role_idx=r_idx,
                    instance_id=inst_id,
                    task_seed=t_seed,
                    ref_seed=r_seed,
                )
            )
            g_idx += 1

    m_hash = hash_dict(
        {
            "family": RoverFamilyConfig().family_id,
            "free_dim": FREE_DECISION_DIM,
            "total_control_points": TOTAL_CONTROL_POINTS,
            "entries": [
                {
                    "global_idx": e.global_idx,
                    "role": e.role,
                    "role_idx": e.role_idx,
                    "instance_id": e.instance_id,
                    "task_seed": e.task_seed,
                    "ref_seed": e.ref_seed,
                }
                for e in entries
            ],
        }
    )
    return entries, m_hash


# ---------------------------------------------------------------------------
# Subcommand 0: `<5s` 1-Task Local Timing & Structural Probe
# ---------------------------------------------------------------------------

def cmd_timing_probe(args: argparse.Namespace) -> int:
    """Run deterministic 1-task timing probe (`<5s`) and project Stage 1+2+3 core-hours."""
    t_all = time.perf_counter()
    spec = sample_rover_task("rover_timing_probe_000", seed=20261129)
    ctx = build_rover_structured_context(spec)
    assert ctx.dim == FREE_DECISION_DIM == 56
    assert ctx.metadata["total_control_points"] == TOTAL_CONTROL_POINTS == 30

    # Check straight-line chord infeasibility & endpoint exactness
    s_lin = np.linspace(0.0, 1.0, TOTAL_CONTROL_POINTS)[:, None]
    chord_pts = (1.0 - s_lin) * spec.start_xy[None, :] + s_lin * spec.goal_xy[None, :]
    x_chord = decision_from_control_points(chord_pts)
    traj_chord, _ = evaluate_bspline_trajectory(x_chord, spec.start_xy, spec.goal_xy)
    endpoint_err = float(
        max(
            np.linalg.norm(traj_chord[0] - spec.start_xy),
            np.linalg.norm(traj_chord[-1] - spec.goal_xy),
        )
    )
    chord_obj, chord_con = make_blackbox_rover_oracle(spec, max_calls=1).evaluate(x_chord)

    t0 = time.perf_counter()
    sob_res = run_sobol_random_rover(
        ctx,
        make_blackbox_rover_oracle(spec, max_calls=200).evaluate,
        total_budget=200,
        seed=101,
    )
    sob_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    scbo_res = run_scbo_rover(
        ctx,
        make_blackbox_rover_oracle(spec, max_calls=200).evaluate,
        arm_name="SCBO",
        total_budget=200,
        seed=202,
    )
    scbo_sec = time.perf_counter() - t1

    probe_wall_sec = time.perf_counter() - t_all

    # Conservative Stage 1 + Stage 2 + Stage 3 single-core CPU-hour projection:
    # Stage 1: 48 items x (~3.5 * scbo_sec)
    # Stage 2: fit L1/L2A/L2N + 5-fold CV + shuffled/uncond (~15s total)
    # Stage 3: 8 targets x (~7 SCBO-equivalent arms x 1.25x safety margin)
    est_stage1_sec = 48.0 * (3.6 * scbo_sec)
    est_stage2_sec = 25.0
    est_stage3_sec = 8.0 * (8.5 * scbo_sec + 2.0 * sob_sec)
    est_total_core_hours = (est_stage1_sec + est_stage2_sec + est_stage3_sec) / 3600.0

    report = {
        "action": "timing-probe",
        "free_dim": FREE_DECISION_DIM,
        "total_control_points": TOTAL_CONTROL_POINTS,
        "endpoint_exact_error": endpoint_err,
        "straight_chord_obj": chord_obj,
        "straight_chord_con": chord_con,
        "sobol_200_sec": sob_sec,
        "sobol_200_feasible": sob_res.feasible_at_200,
        "scbo_200_sec": scbo_sec,
        "scbo_200_feasible": scbo_res.feasible_at_200,
        "scbo_200_best_obj": scbo_res.best_feas_obj_at_200,
        "probe_total_wall_sec": probe_wall_sec,
        "projected_stage1_cpu_sec": est_stage1_sec,
        "projected_stage2_cpu_sec": est_stage2_sec,
        "projected_stage3_cpu_sec": est_stage3_sec,
        "projected_total_core_hours": est_total_core_hours,
        "within_2_core_hour_cap": bool(est_total_core_hours <= HARD_BUDGET_CAP_CORE_HOURS),
        "threads_compliant": int(torch.get_num_threads()) == 1,
    }
    print(json.dumps(sanitize_json(report), indent=2, allow_nan=False), flush=True)
    if est_total_core_hours > HARD_BUDGET_CAP_CORE_HOURS:
        raise RuntimeError(
            f"Projected core-hours {est_total_core_hours:.4f} exceeds 2.0 core-hours cap!"
        )
    return 0


# ---------------------------------------------------------------------------
# Stage 1: Pure Black-Box Multi-Start Reference Archive (`stage1-shard`/`single`)
# ---------------------------------------------------------------------------

def cmd_stage1_single(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    entries, manifest_hash = build_trackc_microgate_manifest(smoke=bool(args.smoke))
    idx = int(args.idx)
    entry = entries[idx]
    out_file = Path(args.work_dir) / "stage1_raw" / f"inst_{idx:03d}.json"
    src_commit = resolve_source_commit(args.source_commit)

    if out_file.exists():
        try:
            existing = json.loads(out_file.read_text(encoding="utf-8"))
            if _governance_matches(existing, args.run_id, manifest_hash, bool(args.smoke)):
                return 0
        except Exception:
            pass

    cfg = RoverFamilyConfig()
    spec = sample_rover_task(entry.instance_id, seed=entry.task_seed, config=cfg)
    ctx = build_rover_structured_context(spec)
    ref_budget = 80 if args.smoke else int(args.ref_budget)
    oracle = make_blackbox_rover_oracle(spec, max_calls=ref_budget)

    ref_rec = solve_rover_reference_blackbox(
        ctx,
        oracle.evaluate,
        ref_budget=ref_budget,
        rel_tol=float(args.ref_rel_tol),
        seed=entry.ref_seed,
    )

    # Post-hoc geometric audit summary (trajectory waypoints & straight-chord violation)
    traj_best, _ = evaluate_bspline_trajectory(ref_rec.best_solution, spec.start_xy, spec.goal_xy)
    s_lin = np.linspace(0.0, 1.0, TOTAL_CONTROL_POINTS)[:, None]
    chord_pts = (1.0 - s_lin) * spec.start_xy[None, :] + s_lin * spec.goal_xy[None, :]
    x_chord = decision_from_control_points(chord_pts)
    _, chord_con = make_blackbox_rover_oracle(spec, max_calls=1).evaluate(x_chord)

    actual_wall_sec = time.perf_counter() - t0
    payload = {
        "run_governance": _make_governance(
            args.run_id, src_commit, manifest_hash, "stage1", bool(args.smoke)
        ),
        "manifest_entry": {
            "global_idx": entry.global_idx,
            "role": entry.role,
            "role_idx": entry.role_idx,
            "instance_id": entry.instance_id,
            "task_seed": entry.task_seed,
            "ref_seed": entry.ref_seed,
        },
        "context_metadata": dict(ctx.metadata),
        "reference_record": {
            "instance_id": ref_rec.instance_id,
            "instance_hash": ref_rec.instance_hash,
            "global_optimum_availability": ref_rec.global_optimum_availability,
            "reference_set_availability": ref_rec.reference_set_availability,
            "oracle_budget": ref_rec.oracle_budget,
            "oracle_calls_used": oracle.oracle_calls,
            "wall_sec": ref_rec.wall_sec,
            "feasible_found": ref_rec.feasible_found,
            "best_objective": ref_rec.best_objective,
            "best_constraint": ref_rec.best_constraint,
            "best_solution": ref_rec.best_solution,
            "reference_quality_rel_tol": ref_rec.reference_quality_rel_tol,
            "n_witnesses_in_K_ref": len(ref_rec.reference_witness_pool),
            "reference_witness_pool": ref_rec.reference_witness_pool,
            "reference_witness_objectives": ref_rec.reference_witness_objectives,
        },
        "corridor_audit": {
            "audit_corridor_mode": spec._audit_corridor_mode,
            "straight_chord_con": chord_con,
            "straight_chord_feasible": bool(chord_con <= 0.0),
            "quarter_xy": traj_best[len(traj_best) // 4],
            "mid_xy": traj_best[len(traj_best) // 2],
            "three_quarter_xy": traj_best[(3 * len(traj_best)) // 4],
        },
        "actual_worker_wall_sec": actual_wall_sec,
    }
    write_json_atomic(out_file, payload)
    return 0


def _run_child_indices(
    subcommand: str,
    indices: Sequence[int],
    workers: int,
    extra_cli: Sequence[str],
) -> None:
    eff_w = max(1, min(int(workers), MAX_WORKERS_PER_NODE, max(1, len(indices))))

    def _invoke(idx: int) -> Tuple[int, int, str]:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            subcommand,
            "--idx",
            str(idx),
            *extra_cli,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        return idx, proc.returncode, (proc.stderr or proc.stdout)[-1200:]

    failures: List[str] = []
    with ThreadPoolExecutor(max_workers=eff_w) as pool:
        futs = [pool.submit(_invoke, i) for i in indices]
        for fut in as_completed(futs):
            idx, rc, tail = fut.result()
            if rc != 0:
                failures.append(f"idx={idx} rc={rc}: {tail}")
    if failures:
        raise RuntimeError(f"{subcommand} failures ({len(failures)}): " + " | ".join(failures[:3]))


def cmd_stage1_shard(args: argparse.Namespace) -> int:
    entries, _ = build_trackc_microgate_manifest(smoke=bool(args.smoke))
    start = max(0, int(args.start))
    end = min(len(entries), int(args.end))
    indices = list(range(start, end))
    if not indices:
        return 0
    src_commit = resolve_source_commit(args.source_commit)
    extra = [
        "--run-id",
        str(args.run_id),
        "--source-commit",
        src_commit,
        "--work-dir",
        str(args.work_dir),
        "--ref-budget",
        str(args.ref_budget),
        "--ref-rel-tol",
        str(args.ref_rel_tol),
    ]
    if args.smoke:
        extra.append("--smoke")
    _run_child_indices("stage1-single", indices, int(args.workers), extra)
    print(
        json.dumps(
            {
                "stage": "stage1-shard",
                "range": [start, end],
                "completed_items": len(indices),
            }
        ),
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Stage 2: Train-Only Model Fitting, Conformal Calibration & Shuffled NegCtrl
# ---------------------------------------------------------------------------

def _make_stalagmite_model(kind: str, smoke: bool = False) -> StalagmiteModel:
    k = kind.strip().upper()
    if k == "L1":
        return L1ParametricLaw(
            max_rank=4 if smoke else 8,
            ridge_alpha=8.0,
            min_std=0.04,
            online_shrinkage=0.55,
            temperature=0.85,
        )
    if k == "L2A":
        return L2AnalyticGMM(
            n_components=2 if smoke else 4,
            cov_reg=2e-3,
            eig_floor=1e-3,
            max_ctx_dim=6 if smoke else 8,
            em_iters=15 if smoke else 35,
            use_langevin=False,
            online_shrinkage=0.50,
            temperature=0.85,
        )
    if k == "L2N":
        return L2NeuralCFM(
            space_mode="latent_r",
            latent_r=4 if smoke else 8,
            hidden_dim=32 if smoke else 64,
            n_epochs=25 if smoke else 160,
            lr=3e-3,
            ode_solver="heun",
            ode_steps=6 if smoke else 16,
            online_shrinkage=0.55,
            temperature=0.85,
        )
    raise ValueError(f"Unknown Stalagmite model kind={kind!r}")


def _load_stage1_ref(path: Path, run_id: str, manifest_hash: str, smoke: bool) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing Stage-1 record: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not _governance_matches(data, run_id, manifest_hash, smoke):
        raise RuntimeError(f"Governance mismatch in Stage-1 record: {path}")
    return data


def _reconstruct_ref_record(rec_dict: Dict[str, Any]) -> RoverReferenceRecord:
    return RoverReferenceRecord(
        instance_id=str(rec_dict["instance_id"]),
        instance_hash=str(rec_dict["instance_hash"]),
        global_optimum_availability=str(rec_dict["global_optimum_availability"]),
        reference_set_availability=str(rec_dict["reference_set_availability"]),
        oracle_budget=int(rec_dict["oracle_budget"]),
        wall_sec=parse_safe_float(rec_dict["wall_sec"]),
        feasible_found=bool(rec_dict["feasible_found"]),
        best_objective=parse_safe_float(rec_dict["best_objective"]),
        best_constraint=parse_safe_float(rec_dict["best_constraint"]),
        best_solution=np.asarray(rec_dict["best_solution"], dtype=np.float64),
        reference_quality_rel_tol=parse_safe_float(rec_dict["reference_quality_rel_tol"]),
        reference_witness_pool=[
            np.asarray(w, dtype=np.float64) for w in rec_dict["reference_witness_pool"]
        ],
        reference_witness_objectives=[
            parse_safe_float(v) for v in rec_dict["reference_witness_objectives"]
        ],
    )


def _select_primary_generator_on_train_cv(
    train_contexts: Sequence[StructuredContext],
    train_solutions: Sequence[np.ndarray],
    *,
    seed: int,
    smoke: bool,
) -> Tuple[str, Dict[str, float], float]:
    """5-fold cross-validation strictly on `train` fold comparing `L1` vs `L2N`."""
    t0 = time.perf_counter()
    n = len(train_contexts)
    k_folds = min(4 if smoke else 5, n)
    idx = np.arange(n)
    mse_by_kind: Dict[str, List[float]] = {"L1": [], "L2N": []}

    for fold in range(k_folds):
        val_mask = (idx % k_folds) == fold
        trn_idx = np.flatnonzero(~val_mask)
        val_idx = np.flatnonzero(val_mask)
        sub_ctx = [train_contexts[int(i)] for i in trn_idx]
        sub_sol = [train_solutions[int(i)] for i in trn_idx]

        for kind in ("L1", "L2N"):
            f_rng = make_rng(_deterministic_seed("train_cv", kind, fold, seed))
            model = _make_stalagmite_model(kind, smoke=smoke)
            model.fit(sub_ctx, sub_sol, rng=f_rng)
            for vi in val_idx:
                s_rng = make_rng(_deterministic_seed("train_cv_eval", kind, fold, int(vi), seed))
                draws = model.sample(train_contexts[int(vi)], 24, s_rng, mode="base").samples
                pred_mean = np.mean(draws, axis=0)
                mse_by_kind[kind].append(
                    float(np.mean((pred_mean - train_solutions[int(vi)]) ** 2))
                )

    mean_mses = {k: float(np.mean(v)) for k, v in mse_by_kind.items()}
    chosen = "L1" if mean_mses["L1"] <= mean_mses["L2N"] else "L2N"
    cv_sec = time.perf_counter() - t0
    return chosen, mean_mses, cv_sec


def cmd_stage2_fit_cal(args: argparse.Namespace) -> int:
    t_stage2 = time.perf_counter()
    smoke = bool(args.smoke)
    entries, manifest_hash = build_trackc_microgate_manifest(smoke=smoke)
    src_commit = resolve_source_commit(args.source_commit)
    work_dir = Path(args.work_dir)
    cal_json_path = work_dir / "stage2_models" / "trackc_stage2_cal.json"
    bundle_pkl_path = work_dir / "stage2_models" / "trackc_stage2_bundle.pkl"

    if cal_json_path.exists() and bundle_pkl_path.exists():
        try:
            existing = json.loads(cal_json_path.read_text(encoding="utf-8"))
            if _governance_matches(existing, args.run_id, manifest_hash, smoke):
                return 0
        except Exception:
            pass

    cfg = RoverFamilyConfig()
    trn_entries = [e for e in entries if e.role == "train"]
    cal_entries = [e for e in entries if e.role == "cal"]
    # Strictly NEVER open dev_target Stage-1 files in Stage 2!
    assert all(e.role in ("train", "cal") for e in [*trn_entries, *cal_entries])

    trn_contexts: List[StructuredContext] = []
    trn_solutions: List[np.ndarray] = []
    trn_archive_sec = 0.0
    n_feas_trn = 0

    for e in trn_entries:
        raw = _load_stage1_ref(
            work_dir / "stage1_raw" / f"inst_{e.global_idx:03d}.json",
            args.run_id,
            manifest_hash,
            smoke,
        )
        ref = _reconstruct_ref_record(raw["reference_record"])
        spec = sample_rover_task(e.instance_id, seed=e.task_seed, config=cfg)
        trn_contexts.append(build_rover_structured_context(spec))
        trn_solutions.append(ref.best_solution.copy())
        trn_archive_sec += ref.wall_sec
        if ref.feasible_found:
            n_feas_trn += 1

    cal_contexts: List[StructuredContext] = []
    cal_refs: List[RoverReferenceRecord] = []
    cal_archive_sec = 0.0
    for e in cal_entries:
        raw = _load_stage1_ref(
            work_dir / "stage1_raw" / f"inst_{e.global_idx:03d}.json",
            args.run_id,
            manifest_hash,
            smoke,
        )
        ref = _reconstruct_ref_record(raw["reference_record"])
        spec = sample_rover_task(e.instance_id, seed=e.task_seed, config=cfg)
        cal_contexts.append(build_rover_structured_context(spec))
        cal_refs.append(ref)
        cal_archive_sec += ref.wall_sec

    eff_delta_cut = (
        float(args.delta_cut)
        if args.delta_cut is not None
        else (0.25 if smoke else 0.05)
    )

    # 1. Pre-registered train-only 5-fold CV for primary Q(.|C) selection (`L1` vs `L2N`)
    cv_seed = _deterministic_seed(args.run_id, "stage2_cv")
    primary_kind, cv_mses, cv_sec = _select_primary_generator_on_train_cv(
        trn_contexts, trn_solutions, seed=cv_seed, smoke=smoke
    )

    # 2. Fit all 3 contextual Stalagmite models (`L1`, `L2A`, `L2N`) strictly on `train`
    models_ctx: Dict[str, StalagmiteModel] = {}
    fit_secs_ctx: Dict[str, float] = {}
    for kind in ("L1", "L2A", "L2N"):
        m = _make_stalagmite_model(kind, smoke=smoke)
        cb = m.fit(
            trn_contexts,
            trn_solutions,
            rng=make_rng(_deterministic_seed(args.run_id, "fit_ctx", kind)),
        )
        models_ctx[kind] = m
        fit_secs_ctx[kind] = float(cb.offline_fit_sec)

    # 3. Fit & split-conformal calibrate True Contextual Stalactite `R(C)`
    stalactite_true, _ = fit_and_calibrate_rover_stalactite(
        trn_contexts,
        trn_solutions,
        cal_contexts,
        cal_refs,
        delta_cut=eff_delta_cut,
        shuffle_train_pairing=False,
    )

    # 4. Fit `Unconditional-Gen` (exact same model class & capacity as `primary_kind`)
    uncond_trn_contexts = [mask_context_unconditional(c) for c in trn_contexts]
    model_uncond = _make_stalagmite_model(primary_kind, smoke=smoke)
    cb_uncond = model_uncond.fit(
        uncond_trn_contexts,
        trn_solutions,
        rng=make_rng(_deterministic_seed(args.run_id, "fit_uncond", primary_kind)),
    )

    # 5. Exact 4-Step Train-Time `Shuffled-Context-NegCtrl`:
    #    (1) Derange `(context_i, solution_{pi(i)})` on train & refit Stalactite + Q_shuf;
    #    (2) Re-calibrate on frozen bad model using TRUE unshuffled `(cal_contexts, cal_refs)`.
    shuf_seed = _deterministic_seed(args.run_id, "shuffled_neg_ctrl_derangement")
    stalactite_shuf, shuf_solutions = fit_and_calibrate_rover_stalactite(
        trn_contexts,
        trn_solutions,
        cal_contexts,
        cal_refs,
        delta_cut=eff_delta_cut,
        shuffle_train_pairing=True,
        shuffle_seed=shuf_seed,
    )
    model_shuf = _make_stalagmite_model(primary_kind, smoke=smoke)
    cb_shuf = model_shuf.fit(
        trn_contexts,
        shuf_solutions,
        rng=make_rng(_deterministic_seed(args.run_id, "fit_shuf", primary_kind)),
    )

    actual_stage2_wall_sec = time.perf_counter() - t_stage2
    bundle_pkl_path.parent.mkdir(parents=True, exist_ok=True)
    bundle_obj = {
        "run_id": str(args.run_id),
        "manifest_hash": manifest_hash,
        "smoke": smoke,
        "delta_cut": eff_delta_cut,
        "primary_gen_kind": primary_kind,
        "train_cv_mses": cv_mses,
        "train_cv_sec": cv_sec,
        "train_contexts": trn_contexts,
        "train_solutions": trn_solutions,
        "trn_archive_sec": trn_archive_sec,
        "cal_archive_sec": cal_archive_sec,
        "models_ctx": models_ctx,
        "fit_secs_ctx": fit_secs_ctx,
        "stalactite_true": stalactite_true,
        "model_uncond": model_uncond,
        "uncond_fit_sec": float(cb_uncond.offline_fit_sec),
        "stalactite_shuf": stalactite_shuf,
        "model_shuf": model_shuf,
        "shuf_fit_sec": float(cb_shuf.offline_fit_sec),
        "actual_stage2_wall_sec": actual_stage2_wall_sec,
    }
    with bundle_pkl_path.open("wb") as fh:
        pickle.dump(bundle_obj, fh, protocol=pickle.HIGHEST_PROTOCOL)

    cal_summary = {
        "run_governance": _make_governance(
            args.run_id, src_commit, manifest_hash, "stage2", smoke
        ),
        "n_train": len(trn_contexts),
        "n_feasible_train": n_feas_trn,
        "n_cal": len(cal_contexts),
        "delta_cut": eff_delta_cut,
        "primary_gen_kind": primary_kind,
        "train_5fold_cv_mses": cv_mses,
        "train_cv_sec": cv_sec,
        "fit_secs_ctx": fit_secs_ctx,
        "uncond_fit_sec": float(cb_uncond.offline_fit_sec),
        "shuf_fit_sec": float(cb_shuf.offline_fit_sec),
        "stalactite_true": {
            "q_hat": stalactite_true.calibration.q_hat,
            "order_statistic_k": stalactite_true.calibration.order_statistic_k,
            "n_cal": stalactite_true.calibration.n_cal,
            "n_finite": stalactite_true.calibration.n_finite,
            "n_infinite": stalactite_true.calibration.n_infinite,
            "validity_kind": stalactite_true.calibration.validity_kind.value,
            "is_full_domain_fallback": stalactite_true.calibration.is_full_domain_fallback,
            "cal_scores": stalactite_true.cal_scores,
            "offline_fit_sec": stalactite_true.offline_fit_sec,
            "offline_witness_sec": stalactite_true.offline_witness_sec,
        },
        "stalactite_shuffled_neg_ctrl": {
            "q_hat": stalactite_shuf.calibration.q_hat,
            "order_statistic_k": stalactite_shuf.calibration.order_statistic_k,
            "n_cal": stalactite_shuf.calibration.n_cal,
            "n_finite": stalactite_shuf.calibration.n_finite,
            "n_infinite": stalactite_shuf.calibration.n_infinite,
            "validity_kind": stalactite_shuf.calibration.validity_kind.value,
            "is_full_domain_fallback": stalactite_shuf.calibration.is_full_domain_fallback,
            "cal_scores": stalactite_shuf.cal_scores,
            "permutation_used": stalactite_shuf.permutation_used,
            "zero_fixed_points": bool(
                stalactite_shuf.permutation_used is not None
                and all(i != p for i, p in enumerate(stalactite_shuf.permutation_used))
            ),
            "offline_fit_sec": stalactite_shuf.offline_fit_sec,
            "offline_witness_sec": stalactite_shuf.offline_witness_sec,
        },
        "trn_archive_sec": trn_archive_sec,
        "cal_archive_sec": cal_archive_sec,
        "actual_worker_wall_sec": actual_stage2_wall_sec,
    }
    write_json_atomic(cal_json_path, cal_summary)
    print(
        json.dumps(
            {
                "stage": "stage2-fit-cal",
                "primary_gen_kind": primary_kind,
                "q_hat_true": json_safe_float(stalactite_true.calibration.q_hat),
                "q_hat_shuffled": json_safe_float(stalactite_shuf.calibration.q_hat),
                "wall_sec": round(actual_stage2_wall_sec, 4),
            }
        ),
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Stage 3: 7-Arm Target Evaluation (`stage3-shard` / `stage3-single`)
# ---------------------------------------------------------------------------

def _build_shared_crn_initial_candidates(
    context: StructuredContext,
    cut_domain: CutDomain,
    generator: StalagmiteModel,
    n_init: int,
    seed: int,
) -> Tuple[np.ndarray, float, float]:
    """Pre-generate shared initial design `(n_init, 56)` for Static vs Dynamic RQ pairing (P1-1)."""
    rng = make_rng(seed)
    n_gen = max(1, int(round(0.70 * n_init)))
    n_glob = n_init - n_gen
    sr = generator.sample(context, n_gen, rng, cut_domain=cut_domain, mode="project")
    gen_sec = sr.wall_sec
    proj_sec = float(sr.metadata.get("projection_sec", 0.0))
    if n_glob > 0:
        t_g = time.perf_counter()
        glob = _draw_sobol_box(n_glob, context.bounds[0], context.bounds[1], rng)
        gen_sec += time.perf_counter() - t_g
        init_mat = np.vstack([sr.samples, glob])
    else:
        init_mat = sr.samples.copy()
    return init_mat, gen_sec, proj_sec


def _search_result_to_dict(res: RoverSearchRunResult) -> Dict[str, Any]:
    return {
        "arm_name": res.arm_name,
        "instance_id": res.instance_id,
        "oracle_calls": res.oracle_calls,
        "feasible_at_50": res.feasible_at_50,
        "feasible_at_100": res.feasible_at_100,
        "feasible_at_200": res.feasible_at_200,
        "best_feas_obj_at_50": res.best_feas_obj_at_50,
        "best_feas_obj_at_100": res.best_feas_obj_at_100,
        "best_feas_obj_at_200": res.best_feas_obj_at_200,
        "min_con_at_50": res.min_con_at_50,
        "min_con_at_100": res.min_con_at_100,
        "min_con_at_200": res.min_con_at_200,
        "first_feasible_query": res.first_feasible_query,
        "best_objective": res.best_objective,
        "best_constraint": res.best_constraint,
        "best_solution": res.best_solution,
        "costs": _cost_to_dict(res.costs),
        "online_update_count": res.online_update_count,
        "expansion_count": res.expansion_count,
        "post_update_proposal_shift": res.post_update_proposal_shift,
        "post_update_queries_generated": res.post_update_queries_generated,
        "initial_20_hash": res.initial_20_hash,
        "metadata": res.metadata,
    }


def cmd_stage3_single(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    smoke = bool(args.smoke)
    entries, manifest_hash = build_trackc_microgate_manifest(smoke=smoke)
    tgt_entries = [e for e in entries if e.role == "dev_target"]
    t_idx = int(args.idx)
    entry = tgt_entries[t_idx]
    src_commit = resolve_source_commit(args.source_commit)

    work_dir = Path(args.work_dir)
    out_file = work_dir / "stage3_raw" / f"target_{t_idx:03d}.json"
    if out_file.exists():
        try:
            existing = json.loads(out_file.read_text(encoding="utf-8"))
            if _governance_matches(existing, args.run_id, manifest_hash, smoke):
                return 0
        except Exception:
            pass

    bundle_path = work_dir / "stage2_models" / "trackc_stage2_bundle.pkl"
    with bundle_path.open("rb") as fh:
        bundle = pickle.load(fh)
    if bundle["manifest_hash"] != manifest_hash or bool(bundle["smoke"]) != smoke:
        raise RuntimeError("Stage-2 bundle manifest/smoke mismatch in stage3-single")

    cfg = RoverFamilyConfig()
    spec = sample_rover_task(entry.instance_id, seed=entry.task_seed, config=cfg)
    ctx = build_rover_structured_context(spec)
    masked_ctx = mask_context_unconditional(ctx)

    budget = 28 if smoke else int(args.query_budget)
    n_init = min(8 if smoke else 20, budget)
    n_cand = 96 if smoke else 256

    primary_kind: str = str(bundle["primary_gen_kind"])
    alt_kind: str = "L2N" if primary_kind == "L1" else "L1"
    stalactite_true: RoverStalactiteBundle = bundle["stalactite_true"]
    stalactite_shuf: RoverStalactiteBundle = bundle["stalactite_shuf"]
    trn_contexts: List[StructuredContext] = bundle["train_contexts"]
    trn_solutions: List[np.ndarray] = bundle["train_solutions"]
    trn_archive_sec = float(bundle["trn_archive_sec"])
    total_src_archive_sec = float(bundle["trn_archive_sec"] + bundle["cal_archive_sec"])
    cv_sec = float(bundle["train_cv_sec"])

    r0_true = stalactite_true.build_cut_domain(ctx)
    r0_shuf = stalactite_shuf.build_cut_domain(ctx)

    # Fixed-N unbiased region mass diagnostic (estimate_region_mass)
    n_mass = 64 if smoke else 256
    mass_diag: Dict[str, Any] = {}
    for kind in ("L1", "L2A", "L2N"):
        m_gen: StalagmiteModel = bundle["models_ctx"][kind]
        m_rng = make_rng(_deterministic_seed(args.run_id, "mass_diag", entry.instance_id, kind))
        mass_res = estimate_region_mass(
            lambda k, r, _m=m_gen: _m.sample(ctx, k, r, mode="base").samples,
            r0_true,
            n_samples=n_mass,
            rng=m_rng,
        )
        mass_diag[kind] = mass_res

    # Pre-generate CRN initial candidates for (Static-RQ, Dynamic-RQ) per generator kind
    crn_inits: Dict[str, Tuple[np.ndarray, float, float]] = {}
    for kind in ("L1", "L2A", "L2N"):
        crn_seed = _deterministic_seed(args.run_id, "crn_init20", entry.instance_id, kind)
        crn_inits[kind] = _build_shared_crn_initial_candidates(
            ctx, r0_true, bundle["models_ctx"][kind], n_init=n_init, seed=crn_seed
        )

    def _make_arm_oracle() -> Callable[[np.ndarray], Tuple[float, float]]:
        return make_blackbox_rover_oracle(spec, max_calls=budget).evaluate

    # Define callable thunks for ALL 7 mandatory arms + secondary generator comparison arms,
    # then execute them in randomized order on this target task!
    primary_rq_fit_sec = (
        stalactite_true.offline_fit_sec
        + float(bundle["fit_secs_ctx"][primary_kind])
        + cv_sec
    )
    alt_rq_fit_sec = stalactite_true.offline_fit_sec + float(bundle["fit_secs_ctx"][alt_kind])
    l2a_rq_fit_sec = stalactite_true.offline_fit_sec + float(bundle["fit_secs_ctx"]["L2A"])
    shuf_rq_fit_sec = (
        stalactite_shuf.offline_fit_sec + float(bundle["shuf_fit_sec"]) + cv_sec
    )

    arm_jobs: Dict[str, Callable[[], RoverSearchRunResult]] = {
        "Sobol-Random": lambda: run_sobol_random_rover(
            ctx,
            _make_arm_oracle(),
            total_budget=budget,
            seed=_deterministic_seed(args.run_id, entry.instance_id, "Sobol-Random"),
        ),
        "Nearest-Context-Repair": lambda: run_nearest_context_repair_rover(
            ctx,
            _make_arm_oracle(),
            trn_contexts,
            trn_solutions,
            total_budget=budget,
            seed=_deterministic_seed(args.run_id, entry.instance_id, "Nearest-Context-Repair"),
            offline_archive_sec=trn_archive_sec,
        ),
        "Unconditional-Gen": lambda: run_scbo_rover(
            ctx,
            _make_arm_oracle(),
            arm_name="Unconditional-Gen",
            total_budget=budget,
            n_init=n_init,
            n_cand=n_cand,
            seed=_deterministic_seed(args.run_id, entry.instance_id, "Unconditional-Gen"),
            generator=copy.deepcopy(bundle["model_uncond"]),
            generator_context=masked_ctx,
            initial_cut_domain=None,
            dynamic_bidirectional=False,
            offline_fit_sec=float(bundle["uncond_fit_sec"]) + cv_sec,
            offline_archive_sec=trn_archive_sec,
        ),
        "SCBO": lambda: run_scbo_rover(
            ctx,
            _make_arm_oracle(),
            arm_name="SCBO",
            total_budget=budget,
            n_init=n_init,
            n_cand=n_cand,
            seed=_deterministic_seed(args.run_id, entry.instance_id, "SCBO"),
        ),
        "Contextual-Static-RQ": lambda: _attach_crn_cost(
            run_scbo_rover(
                ctx,
                _make_arm_oracle(),
                arm_name="Contextual-Static-RQ",
                total_budget=budget,
                n_init=n_init,
                n_cand=n_cand,
                seed=_deterministic_seed(args.run_id, entry.instance_id, f"RQ_pair_{primary_kind}"),
                generator=copy.deepcopy(bundle["models_ctx"][primary_kind]),
                initial_cut_domain=r0_true,
                initial_q_hat=stalactite_true.calibration.q_hat,
                shared_initial_candidates=crn_inits[primary_kind][0],
                dynamic_bidirectional=False,
                offline_fit_sec=primary_rq_fit_sec,
                offline_witness_sec=stalactite_true.offline_witness_sec,
                offline_archive_sec=total_src_archive_sec,
            ),
            crn_inits[primary_kind][1],
            crn_inits[primary_kind][2],
        ),
        "Contextual-Dynamic-RQ": lambda: _attach_crn_cost(
            run_scbo_rover(
                ctx,
                _make_arm_oracle(),
                arm_name="Contextual-Dynamic-RQ",
                total_budget=budget,
                n_init=n_init,
                n_cand=n_cand,
                seed=_deterministic_seed(args.run_id, entry.instance_id, f"RQ_pair_{primary_kind}"),
                generator=copy.deepcopy(bundle["models_ctx"][primary_kind]),
                initial_cut_domain=r0_true,
                initial_q_hat=stalactite_true.calibration.q_hat,
                shared_initial_candidates=crn_inits[primary_kind][0],
                dynamic_bidirectional=True,
                offline_fit_sec=primary_rq_fit_sec,
                offline_witness_sec=stalactite_true.offline_witness_sec,
                offline_archive_sec=total_src_archive_sec,
            ),
            crn_inits[primary_kind][1],
            crn_inits[primary_kind][2],
        ),
        "Shuffled-Context-NegCtrl": lambda: run_scbo_rover(
            ctx,
            _make_arm_oracle(),
            arm_name="Shuffled-Context-NegCtrl",
            total_budget=budget,
            n_init=n_init,
            n_cand=n_cand,
            seed=_deterministic_seed(args.run_id, entry.instance_id, "Shuffled-Context-NegCtrl"),
            generator=copy.deepcopy(bundle["model_shuf"]),
            initial_cut_domain=r0_shuf,
            initial_q_hat=stalactite_shuf.calibration.q_hat,
            dynamic_bidirectional=False,
            offline_fit_sec=shuf_rq_fit_sec,
            offline_witness_sec=stalactite_shuf.offline_witness_sec,
            offline_archive_sec=total_src_archive_sec,
        ),
        f"Alt-Static-RQ-{alt_kind}": lambda: _attach_crn_cost(
            run_scbo_rover(
                ctx,
                _make_arm_oracle(),
                arm_name=f"Alt-Static-RQ-{alt_kind}",
                total_budget=budget,
                n_init=n_init,
                n_cand=n_cand,
                seed=_deterministic_seed(args.run_id, entry.instance_id, f"RQ_pair_{alt_kind}"),
                generator=copy.deepcopy(bundle["models_ctx"][alt_kind]),
                initial_cut_domain=r0_true,
                initial_q_hat=stalactite_true.calibration.q_hat,
                shared_initial_candidates=crn_inits[alt_kind][0],
                dynamic_bidirectional=False,
                offline_fit_sec=alt_rq_fit_sec,
                offline_witness_sec=stalactite_true.offline_witness_sec,
                offline_archive_sec=total_src_archive_sec,
            ),
            crn_inits[alt_kind][1],
            crn_inits[alt_kind][2],
        ),
        f"Alt-Dynamic-RQ-{alt_kind}": lambda: _attach_crn_cost(
            run_scbo_rover(
                ctx,
                _make_arm_oracle(),
                arm_name=f"Alt-Dynamic-RQ-{alt_kind}",
                total_budget=budget,
                n_init=n_init,
                n_cand=n_cand,
                seed=_deterministic_seed(args.run_id, entry.instance_id, f"RQ_pair_{alt_kind}"),
                generator=copy.deepcopy(bundle["models_ctx"][alt_kind]),
                initial_cut_domain=r0_true,
                initial_q_hat=stalactite_true.calibration.q_hat,
                shared_initial_candidates=crn_inits[alt_kind][0],
                dynamic_bidirectional=True,
                offline_fit_sec=alt_rq_fit_sec,
                offline_witness_sec=stalactite_true.offline_witness_sec,
                offline_archive_sec=total_src_archive_sec,
            ),
            crn_inits[alt_kind][1],
            crn_inits[alt_kind][2],
        ),
        "Alt-Static-RQ-L2A": lambda: _attach_crn_cost(
            run_scbo_rover(
                ctx,
                _make_arm_oracle(),
                arm_name="Alt-Static-RQ-L2A",
                total_budget=budget,
                n_init=n_init,
                n_cand=n_cand,
                seed=_deterministic_seed(args.run_id, entry.instance_id, "RQ_pair_L2A"),
                generator=copy.deepcopy(bundle["models_ctx"]["L2A"]),
                initial_cut_domain=r0_true,
                initial_q_hat=stalactite_true.calibration.q_hat,
                shared_initial_candidates=crn_inits["L2A"][0],
                dynamic_bidirectional=False,
                offline_fit_sec=l2a_rq_fit_sec,
                offline_witness_sec=stalactite_true.offline_witness_sec,
                offline_archive_sec=total_src_archive_sec,
            ),
            crn_inits["L2A"][1],
            crn_inits["L2A"][2],
        ),
    }

    order_rng = make_rng(_deterministic_seed(args.run_id, "arm_exec_order", entry.instance_id))
    arm_names_all = list(arm_jobs.keys())
    perm_order = order_rng.permutation(len(arm_names_all))
    exec_order = [arm_names_all[int(i)] for i in perm_order]

    arm_outputs: Dict[str, Dict[str, Any]] = {}
    for arm_key in exec_order:
        res_arm = arm_jobs[arm_key]()
        arm_outputs[arm_key] = _search_result_to_dict(res_arm)

    # Verify CRN initial-20 parity between Contextual-Static-RQ and Contextual-Dynamic-RQ
    if (
        arm_outputs["Contextual-Static-RQ"]["initial_20_hash"]
        != arm_outputs["Contextual-Dynamic-RQ"]["initial_20_hash"]
    ):
        raise RuntimeError("P1-1 CRN initial_20_hash mismatch between Static-RQ and Dynamic-RQ!")

    true_geom = r0_true.log_volume_and_fixing()
    shuf_geom = r0_shuf.log_volume_and_fixing()
    true_width_mean = (
        float(np.mean(r0_true.ub_cut - r0_true.lb_cut))
        if isinstance(r0_true, MixedBoxCutDomain)
        else 1.0
    )
    shuf_width_mean = (
        float(np.mean(r0_shuf.ub_cut - r0_shuf.lb_cut))
        if isinstance(r0_shuf, MixedBoxCutDomain)
        else 1.0
    )

    actual_wall_sec = time.perf_counter() - t0
    payload = {
        "run_governance": _make_governance(
            args.run_id, src_commit, manifest_hash, "stage3", smoke
        ),
        "target_idx": t_idx,
        "instance_id": entry.instance_id,
        "instance_hash": ctx.instance_hash,
        "primary_gen_kind": primary_kind,
        "alt_gen_kind": alt_kind,
        "query_budget": budget,
        "arm_execution_order": exec_order,
        "stalactite_geometry": {
            "true_contextual": {
                **true_geom,
                "mean_box_width": true_width_mean,
            },
            "shuffled_neg_ctrl": {
                **shuf_geom,
                "mean_box_width": shuf_width_mean,
            },
            "fixed_n_region_mass": mass_diag,
        },
        "arms": arm_outputs,
        "actual_worker_wall_sec": actual_wall_sec,
    }
    write_json_atomic(out_file, payload)
    return 0


def _attach_crn_cost(
    res: RoverSearchRunResult, crn_gen_sec: float, crn_proj_sec: float
) -> RoverSearchRunResult:
    """Add pre-generated CRN initial-design generation/projection time to arm cost ledger."""
    res.costs.generation_sec += float(crn_gen_sec)
    res.costs.projection_sec += float(crn_proj_sec)
    res.costs.wall_sec += float(crn_gen_sec)
    return res


def cmd_stage3_shard(args: argparse.Namespace) -> int:
    smoke = bool(args.smoke)
    entries, _ = build_trackc_microgate_manifest(smoke=smoke)
    tgt_entries = [e for e in entries if e.role == "dev_target"]
    start = max(0, int(args.start))
    end = min(len(tgt_entries), int(args.end))
    indices = list(range(start, end))
    if not indices:
        return 0
    src_commit = resolve_source_commit(args.source_commit)
    extra = [
        "--run-id",
        str(args.run_id),
        "--source-commit",
        src_commit,
        "--work-dir",
        str(args.work_dir),
        "--query-budget",
        str(args.query_budget),
    ]
    if smoke:
        extra.append("--smoke")
    _run_child_indices("stage3-single", indices, int(args.workers), extra)
    print(
        json.dumps(
            {
                "stage": "stage3-shard",
                "range": [start, end],
                "completed_targets": len(indices),
            }
        ),
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Stage 4: Governance-Verified Aggregation & Micro-Gate Verdict (`aggregate`)
# ---------------------------------------------------------------------------

def _summarize_arm_across_targets(
    arm_key: str,
    target_records: Sequence[Dict[str, Any]],
    target_ref_objs: Sequence[float],
    ref_rel_tol: float,
) -> Dict[str, Any]:
    n_t = len(target_records)
    f50 = [bool(r["arms"][arm_key]["feasible_at_50"]) for r in target_records]
    f100 = [bool(r["arms"][arm_key]["feasible_at_100"]) for r in target_records]
    f200 = [bool(r["arms"][arm_key]["feasible_at_200"]) for r in target_records]

    o50 = [parse_safe_float(r["arms"][arm_key]["best_feas_obj_at_50"]) for r in target_records]
    o100 = [parse_safe_float(r["arms"][arm_key]["best_feas_obj_at_100"]) for r in target_records]
    o200 = [parse_safe_float(r["arms"][arm_key]["best_feas_obj_at_200"]) for r in target_records]

    c50 = [parse_safe_float(r["arms"][arm_key]["min_con_at_50"]) for r in target_records]
    c100 = [parse_safe_float(r["arms"][arm_key]["min_con_at_100"]) for r in target_records]
    c200 = [parse_safe_float(r["arms"][arm_key]["min_con_at_200"]) for r in target_records]

    def _capped(vals: Sequence[float]) -> np.ndarray:
        return np.array(
            [v if math.isfinite(v) else INFEASIBLE_CAPPED_OBJECTIVE for v in vals],
            dtype=np.float64,
        )

    def _cond_stats(vals: Sequence[float]) -> Tuple[float, float]:
        fin = [v for v in vals if math.isfinite(v)]
        if not fin:
            return math.inf, math.inf
        return float(np.mean(fin)), float(np.median(fin))

    cap50, cap100, cap200 = _capped(o50), _capped(o100), _capped(o200)
    cond50_mean, cond50_med = _cond_stats(o50)
    cond100_mean, cond100_med = _cond_stats(o100)
    cond200_mean, cond200_med = _cond_stats(o200)

    # Post-hoc reference-quality hit rate (within (1 + ref_rel_tol) of post-hoc reference best)
    hit50 = [
        math.isfinite(o50[i])
        and math.isfinite(target_ref_objs[i])
        and o50[i] <= (1.0 + ref_rel_tol) * target_ref_objs[i] + 1e-9
        for i in range(n_t)
    ]
    hit200 = [
        math.isfinite(o200[i])
        and math.isfinite(target_ref_objs[i])
        and o200[i] <= (1.0 + ref_rel_tol) * target_ref_objs[i] + 1e-9
        for i in range(n_t)
    ]

    walls = [parse_safe_float(r["arms"][arm_key]["costs"]["wall_sec"]) for r in target_records]
    gen_secs = [parse_safe_float(r["arms"][arm_key]["costs"]["generation_sec"]) for r in target_records]
    sub_secs = [parse_safe_float(r["arms"][arm_key]["costs"]["subsolve_sec"]) for r in target_records]
    ver_secs = [parse_safe_float(r["arms"][arm_key]["costs"]["verification_sec"]) for r in target_records]
    fit_sec = parse_safe_float(target_records[0]["arms"][arm_key]["costs"]["offline_fit_sec"])
    wit_sec = parse_safe_float(target_records[0]["arms"][arm_key]["costs"]["offline_witness_sec"])
    arc_sec = parse_safe_float(target_records[0]["arms"][arm_key]["costs"]["offline_archive_sec"])

    upd_counts = [int(r["arms"][arm_key]["online_update_count"]) for r in target_records]
    exp_counts = [int(r["arms"][arm_key]["expansion_count"]) for r in target_records]
    prop_shifts = [
        parse_safe_float(r["arms"][arm_key]["post_update_proposal_shift"])
        for r in target_records
    ]
    post_q_gen = [
        int(r["arms"][arm_key]["post_update_queries_generated"])
        for r in target_records
    ]
    first_feas = [r["arms"][arm_key]["first_feasible_query"] for r in target_records]
    capped_first_feas = [
        int(q) if q is not None else int(target_records[0]["query_budget"])
        for q in first_feas
    ]

    return {
        "n_targets": n_t,
        "feasible_count_50": int(sum(f50)),
        "feasible_rate_50": float(np.mean(f50)),
        "feasible_count_100": int(sum(f100)),
        "feasible_rate_100": float(np.mean(f100)),
        "feasible_count_200": int(sum(f200)),
        "feasible_rate_200": float(np.mean(f200)),
        "capped_obj_mean_50": float(np.mean(cap50)),
        "capped_obj_median_50": float(np.median(cap50)),
        "capped_obj_mean_100": float(np.mean(cap100)),
        "capped_obj_median_100": float(np.median(cap100)),
        "capped_obj_mean_200": float(np.mean(cap200)),
        "capped_obj_median_200": float(np.median(cap200)),
        "feasible_only_obj_mean_50": cond50_mean,
        "feasible_only_obj_median_50": cond50_med,
        "feasible_only_obj_mean_100": cond100_mean,
        "feasible_only_obj_median_100": cond100_med,
        "feasible_only_obj_mean_200": cond200_mean,
        "feasible_only_obj_median_200": cond200_med,
        "min_con_mean_50": float(np.mean(c50)),
        "min_con_mean_100": float(np.mean(c100)),
        "min_con_mean_200": float(np.mean(c200)),
        "ref_quality_hit_rate_50": float(np.mean(hit50)),
        "ref_quality_hit_rate_200": float(np.mean(hit200)),
        "capped_first_feasible_query_mean": float(np.mean(capped_first_feas)),
        "online_wall_sec_mean": float(np.mean(walls)),
        "online_wall_sec_sum": float(np.sum(walls)),
        "generation_sec_mean": float(np.mean(gen_secs)),
        "subsolve_sec_mean": float(np.mean(sub_secs)),
        "oracle_eval_sec_mean": float(np.mean(ver_secs)),
        "offline_fit_sec": fit_sec,
        "offline_witness_sec": wit_sec,
        "offline_archive_sec": arc_sec,
        "online_update_count_mean": float(np.mean(upd_counts)),
        "expansion_count_mean": float(np.mean(exp_counts)),
        "expansion_tasks_count": int(sum(1 for e in exp_counts if e > 0)),
        "post_update_proposal_shift_mean": float(np.mean(prop_shifts)),
        "post_update_queries_generated_mean": float(np.mean(post_q_gen)),
        "per_target_capped_obj_200": cap200.tolist(),
        "per_target_feasible_200": f200,
    }


def _paired_comparison(
    arm_a: str,
    arm_b: str,
    arm_summaries: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    cap_a = np.asarray(arm_summaries[arm_a]["per_target_capped_obj_200"], dtype=np.float64)
    cap_b = np.asarray(arm_summaries[arm_b]["per_target_capped_obj_200"], dtype=np.float64)
    diffs = cap_b - cap_a  # positive => arm_a has LOWER (better) capped objective than arm_b
    feas_a = np.asarray(arm_summaries[arm_a]["per_target_feasible_200"], dtype=np.float64)
    feas_b = np.asarray(arm_summaries[arm_b]["per_target_feasible_200"], dtype=np.float64)
    return {
        "comparison": f"{arm_a} vs {arm_b}",
        "feasible_rate_200_diff": float(np.mean(feas_a - feas_b)),
        "feasible_rate_50_diff": float(
            arm_summaries[arm_a]["feasible_rate_50"] - arm_summaries[arm_b]["feasible_rate_50"]
        ),
        "capped_obj_200_improvement_mean": float(np.mean(diffs)),
        "capped_obj_200_improvement_median": float(np.median(diffs)),
        "capped_obj_50_improvement_mean": float(
            arm_summaries[arm_b]["capped_obj_mean_50"]
            - arm_summaries[arm_a]["capped_obj_mean_50"]
        ),
        "wins_ties_losses_at_200": [
            int(np.sum(diffs > 1e-6)),
            int(np.sum(np.abs(diffs) <= 1e-6)),
            int(np.sum(diffs < -1e-6)),
        ],
    }


def cmd_aggregate(args: argparse.Namespace) -> int:
    smoke = bool(args.smoke)
    entries, manifest_hash = build_trackc_microgate_manifest(smoke=smoke)
    src_commit = resolve_source_commit(args.source_commit)
    work_dir = Path(args.work_dir)

    # 1. Load & verify ALL Stage-1 files
    stage1_records: List[Dict[str, Any]] = []
    for e in entries:
        rec = _load_stage1_ref(
            work_dir / "stage1_raw" / f"inst_{e.global_idx:03d}.json",
            args.run_id,
            manifest_hash,
            smoke,
        )
        stage1_records.append(rec)

    # 2. Load & verify Stage-2 calibration file + bundle
    cal_json_path = work_dir / "stage2_models" / "trackc_stage2_cal.json"
    cal_rec = _load_stage1_ref(cal_json_path, args.run_id, manifest_hash, smoke)
    with (work_dir / "stage2_models" / "trackc_stage2_bundle.pkl").open("rb") as fh:
        bundle = pickle.load(fh)

    # 3. Load & verify ALL Stage-3 target files
    tgt_entries = [e for e in entries if e.role == "dev_target"]
    stage3_records: List[Dict[str, Any]] = []
    for t_idx in range(len(tgt_entries)):
        t_rec = _load_stage1_ref(
            work_dir / "stage3_raw" / f"target_{t_idx:03d}.json",
            args.run_id,
            manifest_hash,
            smoke,
        )
        stage3_records.append(t_rec)

    # Post-hoc target reference audit (strictly post-hoc: never seen by Stage 2 or Stage 3!)
    cfg = RoverFamilyConfig()
    stalactite_true: RoverStalactiteBundle = bundle["stalactite_true"]
    stalactite_shuf: RoverStalactiteBundle = bundle["stalactite_shuf"]

    target_ref_objs: List[float] = []
    true_retains_any: List[bool] = []
    true_retains_best: List[bool] = []
    shuf_retains_any: List[bool] = []
    per_target_digest: List[Dict[str, Any]] = []

    for t_idx, e in enumerate(tgt_entries):
        s1_t = stage1_records[e.global_idx]
        ref_t = _reconstruct_ref_record(s1_t["reference_record"])
        target_ref_objs.append(ref_t.best_objective)

        spec_t = sample_rover_task(e.instance_id, seed=e.task_seed, config=cfg)
        ctx_t = build_rover_structured_context(spec_t)
        dom_true = stalactite_true.build_cut_domain(ctx_t)
        dom_shuf = stalactite_shuf.build_cut_domain(ctx_t)

        if ref_t.feasible_found and len(ref_t.reference_witness_pool) > 0:
            true_retains_any.append(any(dom_true.contains(w) for w in ref_t.reference_witness_pool))
            true_retains_best.append(bool(dom_true.contains(ref_t.best_solution)))
            shuf_retains_any.append(any(dom_shuf.contains(w) for w in ref_t.reference_witness_pool))
        else:
            true_retains_any.append(False)
            true_retains_best.append(False)
            shuf_retains_any.append(False)

        s3_t = stage3_records[t_idx]
        per_target_digest.append(
            {
                "target_idx": t_idx,
                "instance_id": e.instance_id,
                "audit_corridor_mode": s1_t["corridor_audit"]["audit_corridor_mode"],
                "straight_chord_con": s1_t["corridor_audit"]["straight_chord_con"],
                "ref_best_obj": ref_t.best_objective,
                "ref_witness_count": len(ref_t.reference_witness_pool),
                "true_R0_retains_K_ref": true_retains_any[-1],
                "true_R0_mean_width": s3_t["stalactite_geometry"]["true_contextual"]["mean_box_width"],
                "shuf_R0_mean_width": s3_t["stalactite_geometry"]["shuffled_neg_ctrl"]["mean_box_width"],
                "crn_init20_identical": bool(
                    s3_t["arms"]["Contextual-Static-RQ"]["initial_20_hash"]
                    == s3_t["arms"]["Contextual-Dynamic-RQ"]["initial_20_hash"]
                ),
                "arms_at_200": {
                    ak: {
                        "feas_50": s3_t["arms"][ak]["feasible_at_50"],
                        "feas_100": s3_t["arms"][ak]["feasible_at_100"],
                        "feas_200": s3_t["arms"][ak]["feasible_at_200"],
                        "obj_50": s3_t["arms"][ak]["best_feas_obj_at_50"],
                        "obj_100": s3_t["arms"][ak]["best_feas_obj_at_100"],
                        "obj_200": s3_t["arms"][ak]["best_feas_obj_at_200"],
                        "wall_sec": s3_t["arms"][ak]["costs"]["wall_sec"],
                        "upd_cnt": s3_t["arms"][ak]["online_update_count"],
                        "exp_cnt": s3_t["arms"][ak]["expansion_count"],
                        "prop_shift": s3_t["arms"][ak]["post_update_proposal_shift"],
                    }
                    for ak in REQUIRED_7_ARMS
                },
            }
        )

    # Corridor diversity across all 48 tasks
    all_sols = np.stack(
        [np.asarray(r["reference_record"]["best_solution"], dtype=np.float64) for r in stage1_records],
        axis=0,
    )
    all_mids = np.stack(
        [np.asarray(r["corridor_audit"]["mid_xy"], dtype=np.float64) for r in stage1_records],
        axis=0,
    )
    pairwise_sol_l2: List[float] = []
    pairwise_mid_l2: List[float] = []
    for i in range(len(all_sols)):
        for j in range(i + 1, len(all_sols)):
            pairwise_sol_l2.append(float(np.linalg.norm(all_sols[i] - all_sols[j])))
            pairwise_mid_l2.append(float(np.linalg.norm(all_mids[i] - all_mids[j])))
    straight_chord_feas_rate = float(
        np.mean([bool(r["corridor_audit"]["straight_chord_feasible"]) for r in stage1_records])
    )
    corridor_counts: Dict[str, int] = {}
    for r in stage1_records:
        cm = str(r["corridor_audit"]["audit_corridor_mode"])
        corridor_counts[cm] = corridor_counts.get(cm, 0) + 1

    # Summarize all 7 required arms + generator comparison arms
    ref_rel_tol = float(args.ref_rel_tol)
    all_arm_keys = list(stage3_records[0]["arms"].keys())
    arm_summaries = {
        ak: _summarize_arm_across_targets(ak, stage3_records, target_ref_objs, ref_rel_tol)
        for ak in all_arm_keys
    }

    primary_kind = str(cal_rec["primary_gen_kind"])
    alt_kind = "L2N" if primary_kind == "L1" else "L1"
    generator_comparison = {
        "selected_primary_on_train_5fold_cv": primary_kind,
        "train_5fold_cv_mses": cal_rec["train_5fold_cv_mses"],
        "L1_Static_RQ": (
            arm_summaries["Contextual-Static-RQ"]
            if primary_kind == "L1"
            else arm_summaries["Alt-Static-RQ-L1"]
        ),
        "L1_Dynamic_RQ": (
            arm_summaries["Contextual-Dynamic-RQ"]
            if primary_kind == "L1"
            else arm_summaries["Alt-Dynamic-RQ-L1"]
        ),
        "L2N_Static_RQ": (
            arm_summaries["Contextual-Static-RQ"]
            if primary_kind == "L2N"
            else arm_summaries["Alt-Static-RQ-L2N"]
        ),
        "L2N_Dynamic_RQ": (
            arm_summaries["Contextual-Dynamic-RQ"]
            if primary_kind == "L2N"
            else arm_summaries["Alt-Dynamic-RQ-L2N"]
        ),
        "L2A_Static_RQ": arm_summaries["Alt-Static-RQ-L2A"],
    }
    # Strip verbose per-target lists inside nested generator_comparison copy
    for gk in ("L1_Static_RQ", "L1_Dynamic_RQ", "L2N_Static_RQ", "L2N_Dynamic_RQ", "L2A_Static_RQ"):
        generator_comparison[gk] = {
            k: v
            for k, v in generator_comparison[gk].items()
            if not k.startswith("per_target_")
        }

    paired_head_to_head = {
        "dynamic_vs_static_RQ": _paired_comparison(
            "Contextual-Dynamic-RQ", "Contextual-Static-RQ", arm_summaries
        ),
        "dynamic_vs_shuffled_neg_ctrl": _paired_comparison(
            "Contextual-Dynamic-RQ", "Shuffled-Context-NegCtrl", arm_summaries
        ),
        "static_vs_shuffled_neg_ctrl": _paired_comparison(
            "Contextual-Static-RQ", "Shuffled-Context-NegCtrl", arm_summaries
        ),
        "dynamic_vs_unconditional": _paired_comparison(
            "Contextual-Dynamic-RQ", "Unconditional-Gen", arm_summaries
        ),
        "static_vs_unconditional": _paired_comparison(
            "Contextual-Static-RQ", "Unconditional-Gen", arm_summaries
        ),
        "dynamic_vs_SCBO": _paired_comparison(
            "Contextual-Dynamic-RQ", "SCBO", arm_summaries
        ),
        "dynamic_vs_nearest_context": _paired_comparison(
            "Contextual-Dynamic-RQ", "Nearest-Context-Repair", arm_summaries
        ),
    }

    # Complete cluster CPU & Core-Hour Ledger
    stage1_wall_sum = float(
        sum(parse_safe_float(r["actual_worker_wall_sec"]) for r in stage1_records)
    )
    stage1_src_only_wall_sum = float(
        sum(
            parse_safe_float(r["actual_worker_wall_sec"])
            for e, r in zip(entries, stage1_records)
            if e.role in ("train", "cal")
        )
    )
    stage2_wall_sum = parse_safe_float(cal_rec["actual_worker_wall_sec"])
    stage3_wall_sum = float(
        sum(parse_safe_float(r["actual_worker_wall_sec"]) for r in stage3_records)
    )
    total_cpu_sec = stage1_wall_sum + stage2_wall_sum + stage3_wall_sum
    total_core_hours = total_cpu_sec / 3600.0

    # Break-even N_BE vs pure target-only SCBO at 200-query equal budget
    # Note: At fixed 200-query budget, primary gain is quality/feasibility discovery rather than
    # early stopping wall-clock; compute honest N_BE marking "Not dom." whenever online CPU >= SCBO.
    scbo_online_sec = arm_summaries["SCBO"]["online_wall_sec_mean"]
    dyn_online_sec = arm_summaries["Contextual-Dynamic-RQ"]["online_wall_sec_mean"]
    dyn_qual_dom_scbo = (
        arm_summaries["Contextual-Dynamic-RQ"]["feasible_rate_200"]
        >= arm_summaries["SCBO"]["feasible_rate_200"]
        and arm_summaries["Contextual-Dynamic-RQ"]["capped_obj_mean_200"]
        <= arm_summaries["SCBO"]["capped_obj_mean_200"]
    )
    online_time_saved = scbo_online_sec - dyn_online_sec
    offline_fit_plus_wit = (
        arm_summaries["Contextual-Dynamic-RQ"]["offline_fit_sec"]
        + arm_summaries["Contextual-Dynamic-RQ"]["offline_witness_sec"]
    )
    offline_full_with_archive = (
        offline_fit_plus_wit + arm_summaries["Contextual-Dynamic-RQ"]["offline_archive_sec"]
    )
    n_be_archive_exists: Any = (
        int(math.ceil(offline_fit_plus_wit / online_time_saved))
        if (dyn_qual_dom_scbo and online_time_saved > 1e-6)
        else "Not dom."
    )
    n_be_from_scratch: Any = (
        int(math.ceil(offline_full_with_archive / online_time_saved))
        if (dyn_qual_dom_scbo and online_time_saved > 1e-6)
        else "Not dom."
    )

    # Micro-Gate Pass/Fail Criteria Evaluation (GPT-6 Pro §6.3)
    sobol_not_trivial_win = arm_summaries["Sobol-Random"]["ref_quality_hit_rate_200"] < 1.0
    scbo_not_100pct_win_early = arm_summaries["SCBO"]["ref_quality_hit_rate_50"] < 1.0
    scbo_not_100pct_fail = arm_summaries["SCBO"]["feasible_rate_200"] > 0.0
    non_trivial_difficulty_ok = bool(
        sobol_not_trivial_win and scbo_not_100pct_win_early and scbo_not_100pct_fail
    )

    context_moves_optima_ok = bool(
        float(np.mean(pairwise_mid_l2)) >= 0.15 and straight_chord_feas_rate <= 0.15
    )

    best_ctx_arm = (
        "Contextual-Dynamic-RQ"
        if arm_summaries["Contextual-Dynamic-RQ"]["capped_obj_mean_200"]
        <= arm_summaries["Contextual-Static-RQ"]["capped_obj_mean_200"]
        else "Contextual-Static-RQ"
    )
    ctx_beats_shuffled_ok = bool(
        (
            arm_summaries[best_ctx_arm]["feasible_rate_200"]
            >= arm_summaries["Shuffled-Context-NegCtrl"]["feasible_rate_200"]
        )
        and (
            arm_summaries[best_ctx_arm]["capped_obj_mean_200"]
            < arm_summaries["Shuffled-Context-NegCtrl"]["capped_obj_mean_200"] - 0.02
            or arm_summaries[best_ctx_arm]["capped_obj_mean_50"]
            < arm_summaries["Shuffled-Context-NegCtrl"]["capped_obj_mean_50"] - 0.05
        )
    )
    ctx_beats_uncond_ok = bool(
        (
            arm_summaries[best_ctx_arm]["feasible_rate_200"]
            >= arm_summaries["Unconditional-Gen"]["feasible_rate_200"]
        )
        and (
            arm_summaries[best_ctx_arm]["capped_obj_mean_200"]
            < arm_summaries["Unconditional-Gen"]["capped_obj_mean_200"] - 0.02
            or arm_summaries[best_ctx_arm]["capped_obj_mean_50"]
            < arm_summaries["Unconditional-Gen"]["capped_obj_mean_50"] - 0.05
        )
    )
    dynamic_causality_ok = bool(
        all(d["crn_init20_identical"] for d in per_target_digest)
        and arm_summaries["Contextual-Dynamic-RQ"]["online_update_count_mean"] >= 1.0
        and arm_summaries["Contextual-Dynamic-RQ"]["post_update_queries_generated_mean"] >= 1.0
        and arm_summaries["Contextual-Dynamic-RQ"]["post_update_proposal_shift_mean"] > 1e-5
    )
    budget_ok = bool(total_core_hours <= HARD_BUDGET_CAP_CORE_HOURS)

    micro_gate_passed = bool(
        non_trivial_difficulty_ok
        and context_moves_optima_ok
        and ctx_beats_shuffled_ok
        and ctx_beats_uncond_ok
        and dynamic_causality_ok
        and budget_ok
    )

    # Clean 7-arm table without internal arrays
    seven_arm_table = {
        ak: {
            k: v
            for k, v in arm_summaries[ak].items()
            if not k.startswith("per_target_")
        }
        for ak in REQUIRED_7_ARMS
    }

    summary_payload = {
        "benchmark_spec": {
            "track": "Track_C_Constrained_Rover_Trajectory",
            "family_id": cfg.family_id,
            "modelled_on": "Eriksson & Poloczek (2021) SCBO 60D B-spline Rover with explicit fixed endpoints",
            "total_control_points": TOTAL_CONTROL_POINTS,
            "total_spline_coordinates": TOTAL_CONTROL_POINTS * 2,
            "free_dim": FREE_DECISION_DIM,
            "decision_domain": "[0, 1]^56",
            "fixed_endpoints_explicit_parameterization": True,
            "has_zero_measure_equality_manifold": False,
            "pure_blackbox_joint_oracle": True,
            "gradients_exposed": False,
            "global_optimum_availability": MetricAvailability.NOT_AVAILABLE.value,
            "reference_set_availability": MetricAvailability.REFERENCE_QUALITY_SET.value,
            "pure_blackbox_repair": "identical [0, 1]^56 box clip across all 7 arms",
            "m_src_total": len([e for e in entries if e.role in ("train", "cal")]),
            "m_train": len([e for e in entries if e.role == "train"]),
            "m_cal": len([e for e in entries if e.role == "cal"]),
            "n_dev_targets": len(tgt_entries),
            "query_budget_per_target": int(stage3_records[0]["query_budget"]),
            "infeasible_capped_objective_penalty": INFEASIBLE_CAPPED_OBJECTIVE,
        },
        "governance_audit": {
            "run_id": str(args.run_id),
            "source_commit": src_commit,
            "manifest_hash": manifest_hash,
            "smoke": smoke,
            "all_stage1_verified": len(stage1_records) == len(entries),
            "stage2_verified": True,
            "all_stage3_verified": len(stage3_records) == len(tgt_entries),
            "crn_initial_20_paired_exact": all(d["crn_init20_identical"] for d in per_target_digest),
            "shuffled_neg_ctrl_zero_fixed_points": bool(
                cal_rec["stalactite_shuffled_neg_ctrl"]["zero_fixed_points"]
            ),
            "all_governance_ok": True,
            "aggregated_utc": datetime.now(timezone.utc).isoformat(),
            "code_hashes": _code_hashes(),
        },
        "compute_cost_ledger": {
            "stage1_unit_count": len(stage1_records),
            "stage1_source_only_wall_sec": stage1_src_only_wall_sec_val(stage1_src_only_wall_sum),
            "stage1_total_worker_wall_sec": stage1_wall_sum,
            "stage2_unit_count": 1,
            "stage2_total_worker_wall_sec": stage2_wall_sum,
            "stage3_unit_count": len(stage3_records),
            "stage3_total_worker_wall_sec": stage3_wall_sum,
            "total_cluster_cpu_sec": total_cpu_sec,
            "total_cluster_core_hours": total_core_hours,
            "hard_cap_core_hours": HARD_BUDGET_CAP_CORE_HOURS,
            "within_hard_cap": budget_ok,
            "equal_query_budget_break_even_vs_SCBO": {
                "quality_dominates_SCBO": dyn_qual_dom_scbo,
                "online_wall_sec_saved_per_task": online_time_saved,
                "N_BE_archive_naturally_exists": n_be_archive_exists,
                "N_BE_archive_generated_from_scratch": n_be_from_scratch,
            },
        },
        "corridor_and_retention_diagnostics": {
            "corridor_mode_counts_48": corridor_counts,
            "straight_chord_feasible_rate_48": straight_chord_feas_rate,
            "pairwise_best_solution_l2_mean": float(np.mean(pairwise_sol_l2)),
            "pairwise_midpoint_xy_l2_mean": float(np.mean(pairwise_mid_l2)),
            "cal_true_q_hat": cal_rec["stalactite_true"]["q_hat"],
            "cal_true_validity_kind": cal_rec["stalactite_true"]["validity_kind"],
            "cal_shuffled_q_hat": cal_rec["stalactite_shuffled_neg_ctrl"]["q_hat"],
            "cal_shuffled_validity_kind": cal_rec["stalactite_shuffled_neg_ctrl"]["validity_kind"],
            "target_posthoc_true_R0_retention_rate": float(np.mean(true_retains_any)),
            "target_posthoc_true_R0_best_in_R_rate": float(np.mean(true_retains_best)),
            "target_posthoc_shuffled_R0_retention_rate": float(np.mean(shuf_retains_any)),
            "target_true_R0_mean_box_width": float(
                np.mean([d["true_R0_mean_width"] for d in per_target_digest])
            ),
            "target_shuffled_R0_mean_box_width": float(
                np.mean([d["shuf_R0_mean_width"] for d in per_target_digest])
            ),
        },
        "seven_arm_micro_gate_table": seven_arm_table,
        "paired_head_to_head": paired_head_to_head,
        "generator_family_comparison": generator_comparison,
        "micro_gate_verdict": {
            "overall_verdict": "PASS" if micro_gate_passed else "FAIL",
            "best_contextual_arm": best_ctx_arm,
            "primary_generator_selected_on_train_cv": primary_kind,
            "criteria": {
                "1_non_trivial_difficulty_sobol_scbo": {
                    "passed": non_trivial_difficulty_ok,
                    "sobol_feasible_rate_200": arm_summaries["Sobol-Random"]["feasible_rate_200"],
                    "sobol_ref_hit_rate_200": arm_summaries["Sobol-Random"]["ref_quality_hit_rate_200"],
                    "scbo_feasible_rate_50": arm_summaries["SCBO"]["feasible_rate_50"],
                    "scbo_feasible_rate_200": arm_summaries["SCBO"]["feasible_rate_200"],
                    "scbo_ref_hit_rate_50": arm_summaries["SCBO"]["ref_quality_hit_rate_50"],
                },
                "2_context_genuinely_moves_optimal_corridors": {
                    "passed": context_moves_optima_ok,
                    "straight_chord_feasible_rate": straight_chord_feas_rate,
                    "pairwise_midpoint_xy_l2_mean": float(np.mean(pairwise_mid_l2)),
                },
                "3_contextual_beats_train_shuffled_neg_ctrl": {
                    "passed": ctx_beats_shuffled_ok,
                    "contextual_capped_obj_50": arm_summaries[best_ctx_arm]["capped_obj_mean_50"],
                    "shuffled_capped_obj_50": arm_summaries["Shuffled-Context-NegCtrl"]["capped_obj_mean_50"],
                    "contextual_capped_obj_200": arm_summaries[best_ctx_arm]["capped_obj_mean_200"],
                    "shuffled_capped_obj_200": arm_summaries["Shuffled-Context-NegCtrl"]["capped_obj_mean_200"],
                },
                "4_contextual_beats_unconditional_gen": {
                    "passed": ctx_beats_uncond_ok,
                    "contextual_capped_obj_50": arm_summaries[best_ctx_arm]["capped_obj_mean_50"],
                    "unconditional_capped_obj_50": arm_summaries["Unconditional-Gen"]["capped_obj_mean_50"],
                    "contextual_capped_obj_200": arm_summaries[best_ctx_arm]["capped_obj_mean_200"],
                    "unconditional_capped_obj_200": arm_summaries["Unconditional-Gen"]["capped_obj_mean_200"],
                },
                "5_genuine_dynamic_bidirectional_causality": {
                    "passed": dynamic_causality_ok,
                    "crn_initial_20_identical_all_targets": all(
                        d["crn_init20_identical"] for d in per_target_digest
                    ),
                    "online_update_count_mean": arm_summaries["Contextual-Dynamic-RQ"]["online_update_count_mean"],
                    "expansion_count_mean": arm_summaries["Contextual-Dynamic-RQ"]["expansion_count_mean"],
                    "post_update_proposal_shift_mean": arm_summaries["Contextual-Dynamic-RQ"]["post_update_proposal_shift_mean"],
                    "post_update_queries_generated_mean": arm_summaries["Contextual-Dynamic-RQ"]["post_update_queries_generated_mean"],
                },
                "6_cluster_budget_within_2_core_hours": {
                    "passed": budget_ok,
                    "total_cluster_core_hours": total_core_hours,
                    "hard_cap_core_hours": HARD_BUDGET_CAP_CORE_HOURS,
                },
            },
        },
        "per_target_digest": per_target_digest,
    }

    summary_out = Path(args.summary_out)
    n_bytes = write_json_atomic(summary_out, summary_payload)
    sha = _file_sha256(summary_out)
    print(
        json.dumps(
            {
                "stage": "aggregate",
                "overall_verdict": summary_payload["micro_gate_verdict"]["overall_verdict"],
                "summary_out": str(summary_out),
                "bytes": n_bytes,
                "sha256": sha,
                "total_cluster_core_hours": round(total_core_hours, 6),
            }
        ),
        flush=True,
    )
    return 0


def stage1_src_only_wall_sec_val(v: float) -> float:
    return float(v)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def _add_common_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--run-id", default="round4_trackc_rover_v1")
    p.add_argument("--source-commit", default="auto")
    p.add_argument("--work-dir", default="/tmp/bmp_trackc_work")
    p.add_argument("--smoke", action="store_true")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="subcommand", required=True)

    sub.add_parser("timing-probe", help="Run <5s 1-task local timing & structural probe")

    p_s1_single = sub.add_parser("stage1-single")
    _add_common_flags(p_s1_single)
    p_s1_single.add_argument("--idx", type=int, required=True)
    p_s1_single.add_argument("--ref-budget", type=int, default=800)
    p_s1_single.add_argument("--ref-rel-tol", type=float, default=0.05)

    p_s1_shard = sub.add_parser("stage1-shard")
    _add_common_flags(p_s1_shard)
    p_s1_shard.add_argument("--start", type=int, default=0)
    p_s1_shard.add_argument("--end", type=int, default=48)
    p_s1_shard.add_argument("--workers", type=int, default=1)
    p_s1_shard.add_argument("--ref-budget", type=int, default=800)
    p_s1_shard.add_argument("--ref-rel-tol", type=float, default=0.05)

    p_s2 = sub.add_parser("stage2-fit-cal")
    _add_common_flags(p_s2)
    p_s2.add_argument("--delta-cut", type=float, default=None)

    p_s3_single = sub.add_parser("stage3-single")
    _add_common_flags(p_s3_single)
    p_s3_single.add_argument("--idx", type=int, required=True)
    p_s3_single.add_argument("--query-budget", type=int, default=200)

    p_s3_shard = sub.add_parser("stage3-shard")
    _add_common_flags(p_s3_shard)
    p_s3_shard.add_argument("--start", type=int, default=0)
    p_s3_shard.add_argument("--end", type=int, default=8)
    p_s3_shard.add_argument("--workers", type=int, default=1)
    p_s3_shard.add_argument("--query-budget", type=int, default=200)

    p_agg = sub.add_parser("aggregate")
    _add_common_flags(p_agg)
    p_agg.add_argument("--ref-rel-tol", type=float, default=0.05)
    p_agg.add_argument(
        "--summary-out",
        default=str(REPO_ROOT / "experiments" / "phase1a_trackc_gate_summary.json"),
    )

    args = parser.parse_args()
    if args.subcommand == "timing-probe":
        return cmd_timing_probe(args)
    if args.subcommand == "stage1-single":
        return cmd_stage1_single(args)
    if args.subcommand == "stage1-shard":
        return cmd_stage1_shard(args)
    if args.subcommand == "stage2-fit-cal":
        return cmd_stage2_fit_cal(args)
    if args.subcommand == "stage3-single":
        return cmd_stage3_single(args)
    if args.subcommand == "stage3-shard":
        return cmd_stage3_shard(args)
    if args.subcommand == "aggregate":
        return cmd_aggregate(args)
    raise ValueError(args.subcommand)


if __name__ == "__main__":
    raise SystemExit(main())
