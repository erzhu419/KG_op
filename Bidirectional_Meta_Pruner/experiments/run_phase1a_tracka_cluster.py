"""Audit-grade Phase 1A Track A Cluster Execution & Aggregation Suite (v1.2.2).

Implements the complete 4-stage pipeline for Phase 1A Track A (`24/48/32` 2-stage
stochastic CFLP with continuous LP recourse):
- Stage 1 (`stage1-shard` / `stage1-single`): Cold full-domain HiGHS reference solves
  over the 218-instance Phase 1A manifest (or 22-instance `--smoke` cohort) in isolated
  single-threaded child processes (`peak_rss_mb` via `ru_maxrss`).
- Stage 2 (`stage2-fit-cal` / `stage2-single`): Strict training-fold-only fitting of
  `L1ParametricLaw` (equivariant item+global, `encode_fn=None`), `L2AnalyticGMM`
  (`encode_fn=None`), and `L2NeuralCFM` (`space_mode="latent_r"`, CPU single-thread,
  `encode_fn=None`), training-fold-only OOF `(a_b, a_c)` scale freezing, and calibration
  via `run_witness_calibration_suite` (Pool-only, Quantile-Adaptive Hybrid, Uniform Hybrid).
- Stage 3 (`stage3-shard` / `stage3-single`): Isolated per-unit evaluation across all 144
  target units (`ID_primary` 16x{8,20,50,120}, `OOD_demand_1p25x` 16x{8,20,50,120},
  `ID_mixed` 16x{50}; or 10 units in `--smoke`) covering Arms A–H:
  A. Stalactite geometry, set retention (`cold_opt_in_R`, `any_pool_K2pct_in_R`), & fixed-N `rho_hat`
  B. Paired CRN `Gen-Only-{L1, L2A, L2N}` (`K=16`)
  C. Metered GPT-6 Pro §5.2 `Gen-Only-LPComp-{L1, L2A, L2N}` (`subsolve_sec`, NEVER `verification_sec`)
  D. `Target-Only` (Stage-1 cold reference)
  E. `Static-Prior` (nearest training context canonical transfer + warm-started MILP)
  F. `Cut-Only-{Pool, AdaptiveHybrid, UniformHybrid, EB}` (`is_restricted_domain=True` + fallback)
  G. `FullDom-WarmStart-{L1, L2A, L2N}` & `FullDom-WarmStart-LPComp-L1` (full end-to-end billing)
  H. `Bi-Pruner-{L1, L2A, L2N}` (+ `-Pool` & `-UniformHybrid` on `ID_primary M=120` for $N_{\mathrm{BE}}^W$)
- Stage 4 (`aggregate`): Verifies full `run_governance` on all Stage-1/2/3 files on NFS and
  writes a compact (`< 500 KB`) RFC-8259 JSON summary with cell-by-arm tables, paired
  attributions, full-cost $N_{\mathrm{BE}}$, and marginal witness break-even $N_{\mathrm{BE}}^W$.
"""

from __future__ import annotations

import os

# Enforce single-threaded CPU execution BEFORE importing numpy/scipy/torch/highspy
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

torch.set_num_threads(1)

from src.benchmarks.track_a_2sp_cflp import (
    TrackACFLPInstance,
    build_structured_context,
    check_first_stage_residuals,
    decode_solution,
    encode_solution,
    repair_candidate,
    verify_first_stage_lp_recourse,
)
from src.benchmarks.track_a_phase1a_adapter import (
    PHASE1A_MIXED_M_SRC,
    PHASE1A_M_SRC_GRID,
    SharedCRNProposalStream,
    build_phase1a_tracka_manifest,
    exact_vector_hash,
    first_hit_from_events,
    freeze_joint_score_scales_on_train_fold,
    instantiate_phase1a_instance,
    run_witness_calibration_suite,
    solve_fixed_y_lp_completion,
    solve_milp_with_discovery,
)
from src.benchmarks.track_a_pilot_generator import compute_manifest_hash
from src.core.config import collect_runtime_metadata, make_rng
from src.core.interfaces import (
    CostBreakdown,
    CutDomain,
    SamplingSemantics,
    StructuredContext,
    TruthRecord,
    ValidityKind,
    VerificationDecision,
)
from src.stalactite.calibration import (
    compute_combined_stat_quality_gap,
    decompose_mixed_score,
    required_eps_r_for_stat_quality,
)
from src.stalactite.explicit_cuts import (
    FullDomainCut,
    MixedBoxCutDomain,
    compute_domain_signature,
    compute_domain_signature_hash,
    estimate_region_mass,
)
from src.stalactite.monotone_relaxation import MonotoneRegionTracker
from src.stalagmite.l1_parametric_law import (
    L1ParametricLaw,
    extract_invariant_context_features,
)
from src.stalagmite.l2_analytic_gmm import L2AnalyticGMM
from src.stalagmite.l2_neural_cfm import L2NeuralCFM

ALLOWED_CLUSTER_NODES = {"node001", "node002", "node003", "node004", "node005", "node006"}
MAX_WORKERS_PER_NODE = 16
PROVENANCE_REL_PATH = Path("experiments") / ".bmp_code_provenance.json"
DEFAULT_K_SAMPLES = 16
SMOKE_PRIMARY_M_GRID: Tuple[int, ...] = (4, 8)
SMOKE_MIXED_M_SRC: int = 8


# ---------------------------------------------------------------------------
# RFC-8259 JSON Serialization & Governance Helpers
# ---------------------------------------------------------------------------

def json_safe_float(val: float) -> Any:
    """Serialize float to RFC-8259 JSON with explicit '+inf'/'-inf' strings and zero NaNs."""
    f = float(val)
    if math.isnan(f):
        raise ValueError("Refusing to serialize NaN in Phase 1A Track A record")
    if math.isinf(f):
        return "+inf" if f > 0 else "-inf"
    if f == 0.0:
        return 0.0
    return round(f, 8)


def parse_safe_float(val: Any) -> float:
    """Parse float or '+inf'/'-inf' string back to Python float."""
    if val == "+inf":
        return math.inf
    if val == "-inf":
        return -math.inf
    return float(val)


def sanitize_json(obj: Any) -> Any:
    """Recursively convert Python/NumPy objects to strict RFC-8259 JSON primitives."""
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


def write_json_atomic(path: Path, payload: Any, *, compact: bool = False) -> int:
    """Atomically write strict RFC-8259 JSON (`allow_nan=False`) and return byte size."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_json(payload)
    if compact:
        text = json.dumps(clean, separators=(",", ":"), allow_nan=False) + "\n"
    else:
        text = json.dumps(clean, indent=2, allow_nan=False) + "\n"
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return path.stat().st_size


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _code_hashes() -> Dict[str, str]:
    return {
        "adapter_sha256": _file_sha256(REPO_ROOT / "src" / "benchmarks" / "track_a_phase1a_adapter.py"),
        "cflp_sha256": _file_sha256(REPO_ROOT / "src" / "benchmarks" / "track_a_2sp_cflp.py"),
        "generator_sha256": _file_sha256(REPO_ROOT / "src" / "benchmarks" / "track_a_pilot_generator.py"),
        "runner_sha256": _file_sha256(Path(__file__).resolve()),
    }


def resolve_source_commit(explicit_commit: Optional[str] = None) -> str:
    """Resolve source git commit from CLI flag, env var, synced provenance, or local git."""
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


def _truth_record_to_dict(rec: TruthRecord) -> Dict[str, Any]:
    return {
        "instance_hash": str(rec.instance_hash),
        "scenario_hash": str(rec.scenario_hash),
        "solver_name": str(rec.solver_name),
        "solver_version": str(rec.solver_version),
        "status": str(rec.status),
        "primal_value": json_safe_float(rec.primal_value),
        "dual_bound": json_safe_float(rec.dual_bound),
        "mip_gap": json_safe_float(rec.mip_gap),
        "feasibility_residual": json_safe_float(rec.feasibility_residual),
        "integrality_residual": json_safe_float(rec.integrality_residual),
        "optimality_tolerance": json_safe_float(rec.optimality_tolerance),
        "verification_cost": json_safe_float(rec.verification_cost),
        "primal_solution": (
            [round(float(v), 10) for v in rec.primal_solution.tolist()]
            if rec.primal_solution is not None
            else None
        ),
        "warmstart_attempted": bool(rec.warmstart_attempted),
        "warmstart_accepted": rec.warmstart_accepted,
        "warmstart_improved": rec.warmstart_improved,
        "is_restricted_domain": bool(rec.is_restricted_domain),
    }


def _truth_record_from_dict(d: Dict[str, Any]) -> TruthRecord:
    sol = d.get("primal_solution")
    return TruthRecord(
        instance_hash=str(d["instance_hash"]),
        scenario_hash=str(d["scenario_hash"]),
        solver_name=str(d["solver_name"]),
        solver_version=str(d["solver_version"]),
        status=str(d["status"]),
        primal_value=parse_safe_float(d["primal_value"]),
        dual_bound=parse_safe_float(d["dual_bound"]),
        mip_gap=parse_safe_float(d["mip_gap"]),
        feasibility_residual=parse_safe_float(d["feasibility_residual"]),
        integrality_residual=parse_safe_float(d["integrality_residual"]),
        optimality_tolerance=parse_safe_float(d["optimality_tolerance"]),
        verification_cost=parse_safe_float(d["verification_cost"]),
        primal_solution=np.asarray(sol, dtype=np.float64) if sol is not None else None,
        warmstart_attempted=bool(d.get("warmstart_attempted", False)),
        warmstart_accepted=d.get("warmstart_accepted"),
        warmstart_improved=d.get("warmstart_improved"),
        is_restricted_domain=bool(d.get("is_restricted_domain", False)),
    )


# ---------------------------------------------------------------------------
# Manifest, Stage-2 Configs, and Stage-3 Target Unit Builders
# ---------------------------------------------------------------------------

def effective_delta_cut(delta_cut: Optional[float], smoke: bool) -> float:
    if delta_cut is not None:
        return float(delta_cut)
    # In smoke mode M_cal=2 (M_src=4) -> +inf fallback while M_cal=4 (M_src=8) -> finite q_hat!
    return 0.25 if smoke else 0.05


def build_manifest(smoke: bool = False) -> List[Dict[str, Any]]:
    if smoke:
        return build_phase1a_tracka_manifest(
            n_primary_train=4,
            n_primary_cal=4,
            n_primary_targets=2,
            n_mixed_train=4,
            n_mixed_cal=4,
            n_mixed_targets=2,
            n_fac=6,
            n_cust=12,
            n_scen=4,
            n_regions=3,
        )
    return build_phase1a_tracka_manifest()


def build_stage2_configs(smoke: bool = False) -> List[Dict[str, Any]]:
    primary_grid = SMOKE_PRIMARY_M_GRID if smoke else PHASE1A_M_SRC_GRID
    mixed_m = SMOKE_MIXED_M_SRC if smoke else PHASE1A_MIXED_M_SRC
    configs: List[Dict[str, Any]] = []
    idx = 0
    for m_src in primary_grid:
        configs.append(
            {
                "config_idx": idx,
                "family_id": "F_primary",
                "train_role": "primary_train",
                "cal_role": "primary_cal",
                "M_src": int(m_src),
                "M_trn": int(m_src // 2),
                "M_cal": int(m_src // 2),
                "config_key": f"F_primary_M{int(m_src)}",
            }
        )
        idx += 1
    configs.append(
        {
            "config_idx": idx,
            "family_id": "F_mixed",
            "train_role": "mixed_train",
            "cal_role": "mixed_cal",
            "M_src": int(mixed_m),
            "M_trn": int(mixed_m // 2),
            "M_cal": int(mixed_m // 2),
            "config_key": f"F_mixed_M{int(mixed_m)}",
        }
    )
    return configs


def build_stage3_units(manifest: List[Dict[str, Any]], smoke: bool = False) -> List[Dict[str, Any]]:
    """Build ordered Stage-3 evaluation units (`144` in full mode, `10` in `--smoke`)."""
    by_role: Dict[str, List[Dict[str, Any]]] = {}
    for row in manifest:
        by_role.setdefault(str(row["role"]), []).append(row)
    for rows in by_role.values():
        rows.sort(key=lambda r: int(r["role_index"]))

    primary_grid = SMOKE_PRIMARY_M_GRID if smoke else PHASE1A_M_SRC_GRID
    mixed_m = SMOKE_MIXED_M_SRC if smoke else PHASE1A_MIXED_M_SRC

    units: List[Dict[str, Any]] = []
    u_idx = 0
    for slice_id, role_name, fam_id, m_grid in (
        ("ID_primary", "primary_id", "F_primary", primary_grid),
        ("OOD_demand_1p25x", "primary_ood_1p25x", "F_primary", primary_grid),
        ("ID_mixed", "mixed_id", "F_mixed", (mixed_m,)),
    ):
        for m_src in m_grid:
            for spec in by_role[role_name]:
                units.append(
                    {
                        "unit_index": u_idx,
                        "slice_id": slice_id,
                        "family_id": fam_id,
                        "M_src": int(m_src),
                        "M_trn": int(m_src // 2),
                        "M_cal": int(m_src // 2),
                        "cell_key": f"{slice_id}_M{int(m_src)}",
                        "config_key": f"{fam_id}_M{int(m_src)}",
                        "stage1_index": int(spec["stage1_index"]),
                        "instance_id": str(spec["instance_id"]),
                        "role": str(spec["role"]),
                        "role_index": int(spec["role_index"]),
                        "seed": int(spec["seed"]),
                    }
                )
                u_idx += 1
    return units


def build_governance(
    *,
    stage: str,
    run_id: str,
    manifest_hash: str,
    source_commit: str,
    smoke: bool,
    spec_params: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "run_id": str(run_id),
        "suite": "phase1a_tracka_smoke" if smoke else "phase1a_tracka",
        "stage": str(stage),
        "smoke": bool(smoke),
        "manifest_hash": str(manifest_hash),
        "source_commit": str(source_commit),
        **_code_hashes(),
        "spec_params": sanitize_json(spec_params),
    }


def verify_governance(record: Dict[str, Any], expected: Dict[str, Any], label: str) -> None:
    gov = record.get("run_governance")
    if not isinstance(gov, dict):
        raise RuntimeError(f"[{label}] Missing run_governance block")
    for key in (
        "run_id",
        "suite",
        "stage",
        "smoke",
        "manifest_hash",
        "source_commit",
        "adapter_sha256",
        "cflp_sha256",
        "generator_sha256",
        "runner_sha256",
    ):
        if gov.get(key) != expected.get(key):
            raise RuntimeError(
                f"[{label}] Governance mismatch on {key}: saved={gov.get(key)!r} != expected={expected.get(key)!r}"
            )
    saved_sp = gov.get("spec_params")
    exp_sp = expected.get("spec_params")
    if not isinstance(saved_sp, dict) or not isinstance(exp_sp, dict):
        raise RuntimeError(f"[{label}] Missing spec_params in run_governance")
    for k, exp_v in exp_sp.items():
        if k not in saved_sp:
            raise RuntimeError(f"[{label}] Missing spec_params[{k!r}]")
        sv = saved_sp[k]
        if isinstance(exp_v, float):
            if abs(parse_safe_float(sv) - exp_v) > 1e-12:
                raise RuntimeError(f"[{label}] spec_params[{k!r}] mismatch: {sv} != {exp_v}")
        elif sv != exp_v:
            raise RuntimeError(f"[{label}] spec_params[{k!r}] mismatch: {sv!r} != {exp_v!r}")


# ---------------------------------------------------------------------------
# Stage 1: Cold Reference MILP Solves
# ---------------------------------------------------------------------------

def _stage1_spec_params(spec: Dict[str, Any], time_limit: float, mip_rel_gap: float) -> Dict[str, Any]:
    return {
        **spec,
        "time_limit": float(time_limit),
        "mip_rel_gap": float(mip_rel_gap),
    }


def cmd_stage1_single(args: argparse.Namespace) -> int:
    manifest = build_manifest(smoke=args.smoke)
    manifest_hash = compute_manifest_hash(manifest)
    source_commit = resolve_source_commit(args.source_commit)

    idx = int(args.stage1_index)
    if not (0 <= idx < len(manifest)):
        raise ValueError(f"stage1_index={idx} out of [0, {len(manifest)})")
    spec = manifest[idx]
    gov = build_governance(
        stage="stage1",
        run_id=args.run_id,
        manifest_hash=manifest_hash,
        source_commit=source_commit,
        smoke=args.smoke,
        spec_params=_stage1_spec_params(spec, float(args.time_limit), float(args.mip_rel_gap)),
    )

    inst = instantiate_phase1a_instance(spec)
    record, tel = solve_milp_with_discovery(
        inst,
        time_limit=float(args.time_limit),
        mip_rel_gap=float(args.mip_rel_gap),
        random_seed=int(spec["seed"]),
        warmstart_x=None,
        cut_constraints=None,
        is_restricted_domain=False,
    )

    l_ref = float(record.dual_bound)
    u_ref = float(record.primal_value)
    events = tel["incumbent_events"]
    build_s = float(tel["build_sec"])
    raw_t_k_2pct = (
        first_hit_from_events(events, 1.02 * l_ref)
        if (math.isfinite(l_ref) and l_ref > 0.0)
        else math.inf
    )
    raw_h_2pct_u_ref = (
        first_hit_from_events(events, 1.02 * u_ref)
        if math.isfinite(u_ref)
        else math.inf
    )
    raw_t_k_1pct = (
        first_hit_from_events(events, 1.01 * l_ref)
        if (math.isfinite(l_ref) and l_ref > 0.0)
        else math.inf
    )
    raw_h_1pct_u_ref = (
        first_hit_from_events(events, 1.01 * u_ref)
        if math.isfinite(u_ref)
        else math.inf
    )
    # Consistent end-to-end wall-clock timestamps from t=0 (including model build_sec)
    t_k_2pct = build_s + raw_t_k_2pct if math.isfinite(raw_t_k_2pct) else math.inf
    h_2pct_u_ref = build_s + raw_h_2pct_u_ref if math.isfinite(raw_h_2pct_u_ref) else math.inf
    t_k_1pct = build_s + raw_t_k_1pct if math.isfinite(raw_t_k_1pct) else math.inf
    h_1pct_u_ref = build_s + raw_h_1pct_u_ref if math.isfinite(raw_h_1pct_u_ref) else math.inf
    t_gap_2pct_e2e = build_s + float(tel["T_gap_2pct"]) if math.isfinite(tel["T_gap_2pct"]) else math.inf
    t_cert_2pct_e2e = build_s + float(tel["T_cert_2pct"]) if math.isfinite(tel["T_cert_2pct"]) else math.inf
    t_gap_1pct_e2e = build_s + float(tel["T_gap_1pct"]) if math.isfinite(tel["T_gap_1pct"]) else math.inf
    t_cert_1pct_e2e = build_s + float(tel["T_cert_1pct"]) if math.isfinite(tel["T_cert_1pct"]) else math.inf
    t_first_e2e = build_s + float(tel["T_first_incumbent"]) if math.isfinite(tel["T_first_incumbent"]) else math.inf

    payload = {
        "stage1_index": idx,
        "instance_id": str(spec["instance_id"]),
        "role": str(spec["role"]),
        "family_id": str(spec["family_id"]),
        "node": socket.gethostname().split(".")[0],
        "spec": spec,
        "run_governance": gov,
        "truth_record": _truth_record_to_dict(record),
        "incumbent_events": [
            [json_safe_float(float(pair[0])), json_safe_float(float(pair[1]))]
            for pair in events
        ],
        "incumbent_pool": [
            [round(float(v), 10) for v in np.asarray(vec, dtype=np.float64).ravel().tolist()]
            for vec in tel["incumbent_pool"]
        ],
        "build_sec": json_safe_float(tel["build_sec"]),
        "solver_run_sec": json_safe_float(tel["solver_run_sec"]),
        "total_wall_sec": json_safe_float(tel["total_wall_sec"]),
        "T_first_incumbent": json_safe_float(t_first_e2e),
        "T_gap_2pct": json_safe_float(t_gap_2pct_e2e),
        "T_cert_2pct": json_safe_float(t_cert_2pct_e2e),
        "T_K_2pct": json_safe_float(t_k_2pct),
        "H_2pct_U_ref": json_safe_float(h_2pct_u_ref),
        "solver_T_K_2pct": json_safe_float(raw_t_k_2pct),
        "T_gap_1pct": json_safe_float(t_gap_1pct_e2e),
        "T_cert_1pct": json_safe_float(t_cert_1pct_e2e),
        "T_K_1pct": json_safe_float(t_k_1pct),
        "H_1pct_U_ref": json_safe_float(h_1pct_u_ref),
        "root_dual_bound": json_safe_float(tel["root_dual_bound"]),
        "root_bound_gap_to_final_incumbent": json_safe_float(
            tel["root_bound_gap_to_final_incumbent"]
        ),
        "mip_node_count": int(tel["mip_node_count"]),
        "callback_registered_ok": bool(tel["callback_registered_ok"]),
        "callback_error_count": int(tel["callback_error_count"]),
        "expansion_summary": tel["expansion_summary"],
        "peak_rss_mb": json_safe_float(_peak_rss_mb()),
        "runtime_metadata": collect_runtime_metadata(),
    }

    out_path = Path(args.out_path)
    write_json_atomic(out_path, payload)
    print(
        json.dumps(
            {
                "stage": "stage1-single",
                "stage1_index": idx,
                "instance_id": spec["instance_id"],
                "status": record.status,
                "total_wall_sec": payload["total_wall_sec"],
                "T_K_2pct": payload["T_K_2pct"],
                "mip_node_count": payload["mip_node_count"],
                "peak_rss_mb": payload["peak_rss_mb"],
            }
        ),
        flush=True,
    )
    return 0


def cmd_stage1_shard(args: argparse.Namespace) -> int:
    node = socket.gethostname().split(".")[0]
    if not (args.smoke or args.allow_non_cluster_smoke) and node not in ALLOWED_CLUSTER_NODES:
        raise RuntimeError(
            f"Phase 1A Track A cluster shards MUST run on node001-node006, got {node}"
        )

    manifest = build_manifest(smoke=args.smoke)
    manifest_hash = compute_manifest_hash(manifest)
    source_commit = resolve_source_commit(args.source_commit)

    start = int(args.start)
    end = len(manifest) if int(args.end) < 0 else int(args.end)
    if not (0 <= start < end <= len(manifest)):
        raise ValueError(f"Invalid stage1 shard range [{start}, {end}) for {len(manifest)} items")

    eff_workers = max(1, min(int(args.workers), MAX_WORKERS_PER_NODE, end - start))
    work_dir = Path(args.work_dir).resolve()
    raw_dir = work_dir / "stage1_raw"
    logs_dir = work_dir / "stage1_logs"
    shards_dir = work_dir / "shards"
    for d in (raw_dir, logs_dir, shards_dir):
        d.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    completed: List[int] = []
    skipped: List[int] = []
    failures: List[Dict[str, Any]] = []
    pending: List[int] = []
    total_items = end - start

    for idx in range(start, end):
        out_file = raw_dir / f"inst_{idx:03d}.json"
        if out_file.exists():
            exp_gov = build_governance(
                stage="stage1",
                run_id=args.run_id,
                manifest_hash=manifest_hash,
                source_commit=source_commit,
                smoke=args.smoke,
                spec_params=_stage1_spec_params(
                    manifest[idx], float(args.time_limit), float(args.mip_rel_gap)
                ),
            )
            saved = json.loads(out_file.read_text(encoding="utf-8"))
            verify_governance(saved, exp_gov, f"stage1-resume inst_{idx:03d}")
            skipped.append(idx)
            completed.append(idx)
        else:
            pending.append(idx)

    print(
        "SCHEDULEURM_PROGRESS "
        + json.dumps(
            {
                "current": len(completed),
                "total": total_items,
                "unit": "stage1_instance",
                "elapsed_seconds": round(time.monotonic() - t0, 3),
            }
        ),
        flush=True,
    )

    child_env = os.environ.copy()
    child_env["OMP_NUM_THREADS"] = "1"
    child_env["MKL_NUM_THREADS"] = "1"
    child_env["OPENBLAS_NUM_THREADS"] = "1"
    child_env["NUMEXPR_NUM_THREADS"] = "1"
    child_env["CUDA_VISIBLE_DEVICES"] = ""
    child_env["PYTHONPATH"] = str(REPO_ROOT)
    child_env["BMP_SOURCE_COMMIT"] = source_commit

    def _run_one(idx: int) -> Tuple[int, int, str]:
        out_file = raw_dir / f"inst_{idx:03d}.json"
        log_file = logs_dir / f"inst_{idx:03d}.log"
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "stage1-single",
            "--run-id",
            str(args.run_id),
            "--source-commit",
            str(source_commit),
            "--stage1-index",
            str(idx),
            "--out-path",
            str(out_file),
            "--time-limit",
            str(args.time_limit),
            "--mip-rel-gap",
            str(args.mip_rel_gap),
        ]
        if args.smoke:
            cmd.append("--smoke")
        proc = subprocess.run(cmd, env=child_env, text=True, capture_output=True)
        log_file.write_text(
            f"CMD: {' '.join(cmd)}\nRC: {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}\n",
            encoding="utf-8",
        )
        return idx, proc.returncode, (proc.stderr or proc.stdout)[-800:]

    if pending:
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            futs = {pool.submit(_run_one, idx): idx for idx in pending}
            for fut in as_completed(futs):
                idx, rc, tail = fut.result()
                if rc == 0 and (raw_dir / f"inst_{idx:03d}.json").exists():
                    completed.append(idx)
                    print(
                        "SCHEDULEURM_PROGRESS "
                        + json.dumps(
                            {
                                "current": len(completed),
                                "total": total_items,
                                "unit": "stage1_instance",
                                "elapsed_seconds": round(time.monotonic() - t0, 3),
                            }
                        ),
                        flush=True,
                    )
                else:
                    failures.append({"stage1_index": idx, "returncode": rc, "tail": tail})
                    print(
                        f"[stage1 {start}:{end} on {node}] FAILED inst_{idx:03d} rc={rc}: {tail}",
                        file=sys.stderr,
                        flush=True,
                    )

    receipt = {
        "stage": "stage1-shard",
        "status": "complete" if not failures else "failed",
        "run_id": args.run_id,
        "manifest_hash": manifest_hash,
        "source_commit": source_commit,
        "node": node,
        "start": start,
        "end": end,
        "effective_workers": eff_workers,
        "completed_count": len(completed),
        "skipped_existing_count": len(skipped),
        "failures": failures,
        "shard_wall_sec": json_safe_float(time.monotonic() - t0),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json_atomic(shards_dir / f"stage1_shard_{start:03d}_{end:03d}.json", receipt)
    print(json.dumps(receipt), flush=True)
    return 0 if not failures else 1


# ---------------------------------------------------------------------------
# Stage 2: Strict Training-Fold Model Fitting + OOF Scales + Witness Calibration
# ---------------------------------------------------------------------------

def _stage2_spec_params(
    cfg: Dict[str, Any],
    *,
    time_limit: float,
    mip_rel_gap: float,
    delta_cut: float,
    beta_cal: float,
    short_mip_time_limit: float,
    uniform_batch_budget_sec: float,
    adaptive_batch_budget_sec: float,
) -> Dict[str, Any]:
    return {
        "config_idx": int(cfg["config_idx"]),
        "family_id": str(cfg["family_id"]),
        "M_src": int(cfg["M_src"]),
        "M_trn": int(cfg["M_trn"]),
        "M_cal": int(cfg["M_cal"]),
        "stage1_time_limit": float(time_limit),
        "stage1_mip_rel_gap": float(mip_rel_gap),
        "relative_gap_r": 0.02,
        "delta_cut": float(delta_cut),
        "beta_cal": float(beta_cal),
        "short_mip_time_limit": float(short_mip_time_limit),
        "uniform_batch_budget_sec": float(uniform_batch_budget_sec),
        "adaptive_batch_budget_sec": float(adaptive_batch_budget_sec),
    }


def _load_verified_stage1_record(
    work_dir: Path,
    spec: Dict[str, Any],
    *,
    run_id: str,
    manifest_hash: str,
    source_commit: str,
    smoke: bool,
    time_limit: float,
    mip_rel_gap: float,
) -> Dict[str, Any]:
    idx = int(spec["stage1_index"])
    path = work_dir / "stage1_raw" / f"inst_{idx:03d}.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing required Stage-1 file: {path}")
    rec = json.loads(path.read_text(encoding="utf-8"))
    exp_gov = build_governance(
        stage="stage1",
        run_id=run_id,
        manifest_hash=manifest_hash,
        source_commit=source_commit,
        smoke=smoke,
        spec_params=_stage1_spec_params(spec, time_limit, mip_rel_gap),
    )
    verify_governance(rec, exp_gov, f"load-stage1 inst_{idx:03d}")
    return rec


def cmd_stage2_single(args: argparse.Namespace) -> int:
    torch.set_num_threads(1)
    manifest = build_manifest(smoke=args.smoke)
    manifest_hash = compute_manifest_hash(manifest)
    source_commit = resolve_source_commit(args.source_commit)
    configs = build_stage2_configs(smoke=args.smoke)

    cfg_idx = int(args.config_idx)
    if not (0 <= cfg_idx < len(configs)):
        raise ValueError(f"config_idx={cfg_idx} out of [0, {len(configs)})")
    cfg = configs[cfg_idx]
    eff_delta = effective_delta_cut(args.delta_cut, args.smoke)

    work_dir = Path(args.work_dir).resolve()
    models_dir = work_dir / "stage2_models"
    models_dir.mkdir(parents=True, exist_ok=True)

    gov = build_governance(
        stage="stage2",
        run_id=args.run_id,
        manifest_hash=manifest_hash,
        source_commit=source_commit,
        smoke=args.smoke,
        spec_params=_stage2_spec_params(
            cfg,
            time_limit=float(args.time_limit),
            mip_rel_gap=float(args.mip_rel_gap),
            delta_cut=eff_delta,
            beta_cal=float(args.beta_cal),
            short_mip_time_limit=float(args.short_mip_time_limit),
            uniform_batch_budget_sec=float(args.uniform_batch_budget_sec),
            adaptive_batch_budget_sec=float(args.adaptive_batch_budget_sec),
        ),
    )

    by_role: Dict[str, List[Dict[str, Any]]] = {}
    for row in manifest:
        by_role.setdefault(str(row["role"]), []).append(row)
    for rows in by_role.values():
        rows.sort(key=lambda r: int(r["role_index"]))

    train_specs = by_role[cfg["train_role"]][: cfg["M_trn"]]
    cal_specs = by_role[cfg["cal_role"]][: cfg["M_cal"]]
    if len(train_specs) != cfg["M_trn"] or len(cal_specs) != cfg["M_cal"]:
        raise RuntimeError(
            f"Insufficient manifest specs for {cfg['config_key']}: "
            f"got train={len(train_specs)}, cal={len(cal_specs)}"
        )

    # Load verified Stage-1 records for train[:M_trn] and cal[:M_cal]
    train_ctxs: List[StructuredContext] = []
    train_sols: List[np.ndarray] = []
    train_archive_sec = 0.0
    train_instance_ids: List[str] = []
    for sp in train_specs:
        s1 = _load_verified_stage1_record(
            work_dir,
            sp,
            run_id=args.run_id,
            manifest_hash=manifest_hash,
            source_commit=source_commit,
            smoke=args.smoke,
            time_limit=float(args.time_limit),
            mip_rel_gap=float(args.mip_rel_gap),
        )
        tr = _truth_record_from_dict(s1["truth_record"])
        if tr.primal_solution is None:
            raise RuntimeError(
                f"Training instance {sp['instance_id']} has no primal solution in Stage-1!"
            )
        inst = instantiate_phase1a_instance(sp)
        train_ctxs.append(build_structured_context(inst))
        train_sols.append(tr.primal_solution.copy())
        train_archive_sec += parse_safe_float(s1["total_wall_sec"])
        train_instance_ids.append(str(sp["instance_id"]))

    cal_insts: List[TrackACFLPInstance] = []
    cal_ctxs: List[StructuredContext] = []
    cal_truths: List[TruthRecord] = []
    cal_pools: List[List[np.ndarray]] = []
    cal_archive_sec = 0.0
    cal_instance_ids: List[str] = []
    for sp in cal_specs:
        s1 = _load_verified_stage1_record(
            work_dir,
            sp,
            run_id=args.run_id,
            manifest_hash=manifest_hash,
            source_commit=source_commit,
            smoke=args.smoke,
            time_limit=float(args.time_limit),
            mip_rel_gap=float(args.mip_rel_gap),
        )
        tr = _truth_record_from_dict(s1["truth_record"])
        inst = instantiate_phase1a_instance(sp)
        cal_insts.append(inst)
        cal_ctxs.append(build_structured_context(inst))
        cal_truths.append(tr)
        cal_pools.append([np.asarray(v, dtype=np.float64) for v in s1["incumbent_pool"]])
        cal_archive_sec += parse_safe_float(s1["total_wall_sec"])
        cal_instance_ids.append(str(sp["instance_id"]))

    # Fit L1, L2A, L2N strictly on train[:M_trn] ONLY (encode_fn=None)
    rng_l1 = make_rng(_deterministic_seed("stage2_fit_l1", cfg["config_key"], args.smoke))
    rng_l2a = make_rng(_deterministic_seed("stage2_fit_l2a", cfg["config_key"], args.smoke))
    rng_l2n = make_rng(_deterministic_seed("stage2_fit_l2n", cfg["config_key"], args.smoke))

    l1 = L1ParametricLaw(max_rank=8, ridge_alpha=1.0, min_std=0.03)
    l1_fit_cost = l1.fit(train_ctxs, train_sols, encode_fn=None, rng=rng_l1)
    if not l1._equivariant_item_mode:
        raise AssertionError("Expected L1ParametricLaw to use equivariant item+global mode!")

    l2a = L2AnalyticGMM(n_components=3, cov_reg=1e-3, eig_floor=1e-4, use_langevin=False)
    l2a_fit_cost = l2a.fit(train_ctxs, train_sols, encode_fn=None, rng=rng_l2a)

    l2n_epochs = 20 if args.smoke else 120
    l2n_steps = 6 if args.smoke else 16
    l2n = L2NeuralCFM(
        space_mode="latent_r",
        latent_r=6,
        hidden_dim=64,
        n_epochs=l2n_epochs,
        ode_solver="heun",
        ode_steps=l2n_steps,
    )
    l2n_fit_cost = l2n.fit(train_ctxs, train_sols, encode_fn=None, rng=rng_l2n)

    # Freeze (a_b, a_c) strictly on train[:M_trn] via OOF CV
    scale_info = freeze_joint_score_scales_on_train_fold(
        train_ctxs,
        train_sols,
        ridge_alpha=1.0,
        max_rank=8,
        min_std=0.03,
    )
    a_b = float(scale_info["a_b"])
    a_c = float(scale_info["a_c"])
    oof_scale_sec = float(scale_info["wall_sec"])

    # Precompute Static-Prior training archive features strictly on train[:M_trn]
    t_sp0 = time.perf_counter()
    train_phi_raw = np.stack([extract_invariant_context_features(c) for c in train_ctxs], axis=0)
    train_phi_mean = np.mean(train_phi_raw, axis=0)
    train_phi_std = np.maximum(np.std(train_phi_raw, axis=0), 1e-6)
    train_phi_norm = (train_phi_raw - train_phi_mean) / train_phi_std
    train_z_canon = [encode_solution(c, x) for c, x in zip(train_ctxs, train_sols)]
    static_prior_index_sec = time.perf_counter() - t_sp0

    # Witness calibration strictly on cal[:M_cal]
    cal_score_specs: List[Dict[str, Any]] = []
    t_pred_cal0 = time.perf_counter()
    for ctx in cal_ctxs:
        st = l1.predict_marginal_stats(ctx)
        cal_score_specs.append(
            {
                "bin_pred": st["bin_prob"],
                "cont_pred": st["cont_mean"],
                "cont_scale": st["cont_std"],
                "a_b": a_b,
                "a_c": a_c,
            }
        )
    cal_score_pred_sec = time.perf_counter() - t_pred_cal0

    cal_suite = run_witness_calibration_suite(
        cal_insts,
        cal_truths,
        cal_pools,
        cal_score_specs,
        relative_gap_r=0.02,
        delta_cut=eff_delta,
        beta_cal=float(args.beta_cal),
        short_mip_time_limit=float(args.short_mip_time_limit),
        uniform_batch_budget_sec=float(args.uniform_batch_budget_sec),
        adaptive_batch_budget_sec=float(args.adaptive_batch_budget_sec),
    )

    l1_fit_sec = float(l1_fit_cost.offline_fit_sec)
    l2a_fit_sec = float(l2a_fit_cost.offline_fit_sec)
    l2n_fit_sec = float(l2n_fit_cost.offline_fit_sec)

    offline_costs = {
        "offline_archive_train_sec": train_archive_sec,
        "offline_archive_cal_sec": cal_archive_sec,
        "offline_archive_total_sec": train_archive_sec + cal_archive_sec,
        "l1_fit_sec": l1_fit_sec,
        "l2a_fit_sec": l2a_fit_sec,
        "l2n_fit_sec": l2n_fit_sec,
        "oof_scale_sec": oof_scale_sec,
        "static_prior_index_sec": static_prior_index_sec,
        "cal_score_pred_sec": cal_score_pred_sec,
        "offline_fit_sec_total_with_oof": l1_fit_sec + l2a_fit_sec + l2n_fit_sec + oof_scale_sec,
        "offline_fit_sec_stalactite": l1_fit_sec + oof_scale_sec + cal_score_pred_sec,
        "offline_fit_sec_by_arm_family": {
            "Static-Prior": static_prior_index_sec,
            "Gen-Only-L1": l1_fit_sec,
            "Gen-Only-L2A": l2a_fit_sec,
            "Gen-Only-L2N": l2n_fit_sec,
            "FullDom-WarmStart-L1": l1_fit_sec,
            "FullDom-WarmStart-L2A": l2a_fit_sec,
            "FullDom-WarmStart-L2N": l2n_fit_sec,
            "Cut-Only": l1_fit_sec + oof_scale_sec + cal_score_pred_sec,
            "Bi-Pruner-L1": l1_fit_sec + oof_scale_sec + cal_score_pred_sec,
            "Bi-Pruner-L2A": l1_fit_sec + l2a_fit_sec + oof_scale_sec + cal_score_pred_sec,
            "Bi-Pruner-L2N": l1_fit_sec + l2n_fit_sec + oof_scale_sec + cal_score_pred_sec,
        },
        "witness_sec_by_mode": {
            "pool_only": float(cal_suite["pool_only"]["total_witness_sec"]),
            "quantile_adaptive_hybrid": float(
                cal_suite["quantile_adaptive_hybrid"]["total_witness_sec"]
            ),
            "uniform_hybrid": float(cal_suite["uniform_hybrid"]["total_witness_sec"]),
        },
        "extra_short_mip_sec_by_mode": {
            "pool_only": 0.0,
            "quantile_adaptive_hybrid": float(
                cal_suite["quantile_adaptive_hybrid"]["extra_short_mip_sec"]
            ),
            "uniform_hybrid": float(cal_suite["uniform_hybrid"]["extra_short_mip_sec"]),
        },
    }

    model_summary = {
        "L1": {
            "equivariant_item_mode": bool(l1._equivariant_item_mode),
            "effective_rank": int(l1.effective_rank),
            "latent_dim": int(l1.latent_dim),
        },
        "L2A": {
            "effective_components": int(l2a.effective_components),
            "cov_reg": float(l2a.cov_reg),
            "eig_floor": float(l2a.eig_floor),
            "use_langevin": bool(l2a.use_langevin),
        },
        "L2N": {
            "space_mode": str(l2n.space_mode),
            "flow_dim": int(l2n.flow_dim),
            "raw_dim": int(l2n.raw_dim),
            "n_epochs": int(l2n.n_epochs),
            "ode_solver": str(l2n.ode_solver),
            "ode_steps": int(l2n.ode_steps),
            "torch_num_threads": int(torch.get_num_threads()),
        },
    }

    bundle = {
        "config": cfg,
        "run_governance": gov,
        "models": {"L1": l1, "L2A": l2a, "L2N": l2n},
        "a_b": a_b,
        "a_c": a_c,
        "scale_info": scale_info,
        "cal_suite": cal_suite,
        "offline_costs": offline_costs,
        "static_prior_archive": {
            "train_instance_ids": train_instance_ids,
            "train_phi_mean": train_phi_mean,
            "train_phi_std": train_phi_std,
            "train_phi_norm": train_phi_norm,
            "train_z_canon": train_z_canon,
        },
        "train_instance_ids": train_instance_ids,
        "cal_instance_ids": cal_instance_ids,
    }

    pkl_path = models_dir / f"{cfg['family_id']}_M{cfg['M_src']}.pkl"
    tmp_pkl = pkl_path.with_name(pkl_path.name + f".tmp.{os.getpid()}")
    with open(tmp_pkl, "wb") as fh:
        pickle.dump(bundle, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_pkl.replace(pkl_path)

    cal_json_payload = {
        "config": cfg,
        "node": socket.gethostname().split(".")[0],
        "run_governance": gov,
        "a_b": json_safe_float(a_b),
        "a_c": json_safe_float(a_c),
        "scale_info": scale_info,
        "model_summary": model_summary,
        "offline_costs": offline_costs,
        "cal_suite": cal_suite,
        "train_instance_ids": train_instance_ids,
        "cal_instance_ids": cal_instance_ids,
        "peak_rss_mb": json_safe_float(_peak_rss_mb()),
        "pkl_bytes": int(pkl_path.stat().st_size),
    }
    cal_json_path = models_dir / f"{cfg['family_id']}_M{cfg['M_src']}_cal.json"
    write_json_atomic(cal_json_path, cal_json_payload)

    print(
        json.dumps(
            {
                "stage": "stage2-single",
                "config_key": cfg["config_key"],
                "a_b": round(a_b, 5),
                "a_c": round(a_c, 5),
                "q_pool": cal_suite["pool_only"]["split_conformal"]["q_hat"],
                "q_adapt": cal_suite["quantile_adaptive_hybrid"]["split_conformal"]["q_hat"],
                "q_unif": cal_suite["uniform_hybrid"]["split_conformal"]["q_hat"],
                "offline_fit_sec_total_with_oof": round(
                    offline_costs["offline_fit_sec_total_with_oof"], 4
                ),
                "peak_rss_mb": cal_json_payload["peak_rss_mb"],
            }
        ),
        flush=True,
    )
    return 0


def cmd_stage2_fit_cal(args: argparse.Namespace) -> int:
    node = socket.gethostname().split(".")[0]
    if not (args.smoke or args.allow_non_cluster_smoke) and node not in ALLOWED_CLUSTER_NODES:
        raise RuntimeError(
            f"Phase 1A Track A Stage-2 jobs MUST run on node001-node006, got {node}"
        )

    manifest = build_manifest(smoke=args.smoke)
    manifest_hash = compute_manifest_hash(manifest)
    source_commit = resolve_source_commit(args.source_commit)
    configs = build_stage2_configs(smoke=args.smoke)
    eff_delta = effective_delta_cut(args.delta_cut, args.smoke)

    if args.start is not None or args.end is not None:
        start = 0 if args.start is None else int(args.start)
        end = len(configs) if (args.end is None or int(args.end) < 0) else int(args.end)
        if not (0 <= start < end <= len(configs)):
            raise ValueError(f"Invalid stage2 range [{start}, {end}) for {len(configs)} configs")
        target_indices = list(range(start, end))
    elif str(args.config_idx).strip().lower() == "all":
        target_indices = list(range(len(configs)))
    else:
        ci = int(args.config_idx)
        if not (0 <= ci < len(configs)):
            raise ValueError(f"config_idx={ci} out of [0, {len(configs)})")
        target_indices = [ci]

    work_dir = Path(args.work_dir).resolve()
    models_dir = work_dir / "stage2_models"
    logs_dir = work_dir / "stage2_logs"
    shards_dir = work_dir / "shards"
    for d in (models_dir, logs_dir, shards_dir):
        d.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    completed: List[int] = []
    skipped: List[int] = []
    pending: List[int] = []
    failures: List[Dict[str, Any]] = []

    for ci in target_indices:
        cfg = configs[ci]
        pkl_p = models_dir / f"{cfg['family_id']}_M{cfg['M_src']}.pkl"
        cal_p = models_dir / f"{cfg['family_id']}_M{cfg['M_src']}_cal.json"
        if pkl_p.exists() or cal_p.exists():
            if not (pkl_p.exists() and cal_p.exists()):
                raise RuntimeError(f"Partial Stage-2 files for {cfg['config_key']}")
            exp_gov = build_governance(
                stage="stage2",
                run_id=args.run_id,
                manifest_hash=manifest_hash,
                source_commit=source_commit,
                smoke=args.smoke,
                spec_params=_stage2_spec_params(
                    cfg,
                    time_limit=float(args.time_limit),
                    mip_rel_gap=float(args.mip_rel_gap),
                    delta_cut=eff_delta,
                    beta_cal=float(args.beta_cal),
                    short_mip_time_limit=float(args.short_mip_time_limit),
                    uniform_batch_budget_sec=float(args.uniform_batch_budget_sec),
                    adaptive_batch_budget_sec=float(args.adaptive_batch_budget_sec),
                ),
            )
            saved_cal = json.loads(cal_p.read_text(encoding="utf-8"))
            verify_governance(saved_cal, exp_gov, f"stage2-resume {cfg['config_key']}")
            skipped.append(ci)
            completed.append(ci)
        else:
            pending.append(ci)

    eff_workers = max(1, min(int(args.workers), MAX_WORKERS_PER_NODE, max(1, len(pending))))
    child_env = os.environ.copy()
    child_env["OMP_NUM_THREADS"] = "1"
    child_env["MKL_NUM_THREADS"] = "1"
    child_env["OPENBLAS_NUM_THREADS"] = "1"
    child_env["NUMEXPR_NUM_THREADS"] = "1"
    child_env["CUDA_VISIBLE_DEVICES"] = ""
    child_env["PYTHONPATH"] = str(REPO_ROOT)
    child_env["BMP_SOURCE_COMMIT"] = source_commit

    def _run_cfg(ci: int) -> Tuple[int, int, str]:
        cfg = configs[ci]
        log_file = logs_dir / f"cfg_{ci:02d}_{cfg['config_key']}.log"
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "stage2-single",
            "--run-id",
            str(args.run_id),
            "--source-commit",
            str(source_commit),
            "--config-idx",
            str(ci),
            "--work-dir",
            str(work_dir),
            "--time-limit",
            str(args.time_limit),
            "--mip-rel-gap",
            str(args.mip_rel_gap),
            "--delta-cut",
            str(eff_delta),
            "--beta-cal",
            str(args.beta_cal),
            "--short-mip-time-limit",
            str(args.short_mip_time_limit),
            "--uniform-batch-budget-sec",
            str(args.uniform_batch_budget_sec),
            "--adaptive-batch-budget-sec",
            str(args.adaptive_batch_budget_sec),
        ]
        if args.smoke:
            cmd.append("--smoke")
        proc = subprocess.run(cmd, env=child_env, text=True, capture_output=True)
        log_file.write_text(
            f"CMD: {' '.join(cmd)}\nRC: {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}\n",
            encoding="utf-8",
        )
        return ci, proc.returncode, (proc.stderr or proc.stdout)[-800:]

    if pending:
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            futs = {pool.submit(_run_cfg, ci): ci for ci in pending}
            for fut in as_completed(futs):
                ci, rc, tail = fut.result()
                cfg = configs[ci]
                cal_p = models_dir / f"{cfg['family_id']}_M{cfg['M_src']}_cal.json"
                if rc == 0 and cal_p.exists():
                    completed.append(ci)
                    print(
                        "SCHEDULEURM_PROGRESS "
                        + json.dumps(
                            {
                                "current": len(completed),
                                "total": len(target_indices),
                                "unit": "stage2_config",
                                "elapsed_seconds": round(time.monotonic() - t0, 3),
                            }
                        ),
                        flush=True,
                    )
                else:
                    failures.append({"config_idx": ci, "returncode": rc, "tail": tail})
                    print(
                        f"[stage2 on {node}] FAILED cfg {ci} ({cfg['config_key']}) rc={rc}: {tail}",
                        file=sys.stderr,
                        flush=True,
                    )

    receipt = {
        "stage": "stage2-fit-cal",
        "status": "complete" if not failures else "failed",
        "run_id": args.run_id,
        "manifest_hash": manifest_hash,
        "source_commit": source_commit,
        "node": node,
        "target_indices": target_indices,
        "completed_indices": sorted(completed),
        "skipped_existing_indices": sorted(skipped),
        "failures": failures,
        "wall_sec": json_safe_float(time.monotonic() - t0),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    tag = f"{min(target_indices):02d}_{max(target_indices) + 1:02d}"
    write_json_atomic(shards_dir / f"stage2_shard_{tag}.json", receipt)
    print(json.dumps(receipt), flush=True)
    return 0 if not failures else 1


# ---------------------------------------------------------------------------
# Stage 3: Full Arm Matrix A–H Evaluation Per Target Unit
# ---------------------------------------------------------------------------

def _stage3_spec_params(
    unit: Dict[str, Any],
    *,
    time_limit: float,
    mip_rel_gap: float,
    delta_cut: float,
    beta_cal: float,
    k_samples: int,
) -> Dict[str, Any]:
    return {
        **unit,
        "time_limit": float(time_limit),
        "mip_rel_gap": float(mip_rel_gap),
        "delta_cut": float(delta_cut),
        "beta_cal": float(beta_cal),
        "k_samples": int(k_samples),
    }


def _rel_gap_to_l_ref(obj: float, l_ref: float) -> float:
    if not (math.isfinite(obj) and math.isfinite(l_ref) and l_ref > 0.0):
        return math.inf
    return max(0.0, (obj - l_ref) / l_ref)


def _check_any_pool_k2pct_in_r(
    inst: TrackACFLPInstance,
    cut_domain: CutDomain,
    cold_truth: TruthRecord,
    cold_pool: List[np.ndarray],
    l_ref: float,
    pool_obj_cache: Dict[bytes, float],
) -> bool:
    """Ex-post audit checking whether any verified K_2pct point in Stage-1 pool lies in R(C)."""
    if not (math.isfinite(l_ref) and l_ref > 0.0):
        return False
    thresh = 1.02 * l_ref + 1e-9
    if (
        cold_truth.primal_solution is not None
        and math.isfinite(cold_truth.primal_value)
        and cold_truth.primal_value <= thresh
        and cut_domain.contains(cold_truth.primal_solution, tol=1e-6)
    ):
        return True
    for x in cold_pool:
        arr = np.asarray(x, dtype=np.float64).ravel()
        if not cut_domain.contains(arr, tol=1e-6):
            continue
        key = np.ascontiguousarray(np.where(arr == 0.0, 0.0, arr), dtype=np.float64).tobytes()
        if key not in pool_obj_cache:
            ver = verify_first_stage_lp_recourse(inst, arr)
            pool_obj_cache[key] = (
                float(ver.objective_interval[1])
                if ver.decision == VerificationDecision.VERIFIED_FEASIBLE
                else math.inf
            )
        if pool_obj_cache[key] <= thresh:
            return True
    return False


def _restricted_incumbent_gap(
    rec: TruthRecord, cut_domain: CutDomain
) -> Tuple[Optional[float], Optional[str], bool]:
    """Bind restricted_gap strictly to an in-domain solver incumbent (P1-5)."""
    if rec.primal_solution is None or not math.isfinite(float(rec.primal_value)):
        return None, None, False
    sol = np.asarray(rec.primal_solution, dtype=np.float64).ravel()
    in_r = bool(cut_domain.contains(sol, tol=1e-6))
    s_hash = exact_vector_hash(sol)
    if not in_r or not math.isfinite(float(rec.dual_bound)):
        return None, s_hash, in_r
    p_val = float(rec.primal_value)
    d_val = float(rec.dual_bound)
    gap = max(0.0, (p_val - d_val) / max(abs(p_val), 1e-12))
    return gap, s_hash, True


def _run_cut_only_arm(
    *,
    inst: TrackACFLPInstance,
    cut_domain: CutDomain,
    q_hat: float,
    validity_kind: str,
    cold_s1: Dict[str, Any],
    cold_truth: TruthRecord,
    l_ref: float,
    time_limit: float,
    mip_rel_gap: float,
    seed: int,
) -> Dict[str, Any]:
    arm_limit = float(time_limit)
    t_arm0 = time.perf_counter()
    deadline_mono = t_arm0 + arm_limit
    k2_thresh = 1.02 * l_ref if (math.isfinite(l_ref) and l_ref > 0.0) else math.inf
    tracker = MonotoneRegionTracker(initial_domain=cut_domain, initial_q_hat=q_hat)
    fell_back_init = bool(getattr(cut_domain, "fell_back_to_full_domain", False))
    is_finite_cut = math.isfinite(q_hat) and not fell_back_init
    dom_sig_hash = compute_domain_signature_hash(cut_domain)

    if not is_finite_cut:
        tracker.fallback_to_full_domain(reason="infinite_calibrated_q_hat")
        cold_primal = parse_safe_float(cold_s1["truth_record"]["primal_value"])
        cold_tk2 = parse_safe_float(cold_s1["T_K_2pct"])
        k2_ret = bool(math.isfinite(cold_primal) and math.isfinite(k2_thresh) and cold_primal <= k2_thresh + 1e-9)
        ret_hash = exact_vector_hash(cold_truth.primal_solution)
        return {
            "validity_kind": validity_kind,
            "q_hat": json_safe_float(q_hat),
            "domain_signature_hash": dom_sig_hash,
            "arm_time_limit_sec": json_safe_float(arm_limit),
            "remaining_budget_before_milp_sec": json_safe_float(arm_limit),
            "remaining_budget_before_fallback_sec": None,
            "restricted_solve_attempted": False,
            "fell_back_to_full_domain": True,
            "fallback_reason": "infinite_calibrated_q_hat",
            "reused_target_only_without_duplicate_solve": True,
            "is_restricted_domain": False,
            "status": str(cold_s1["truth_record"]["status"]),
            "primal_value": cold_s1["truth_record"]["primal_value"],
            "solver_primal_value": cold_s1["truth_record"]["primal_value"],
            "returned_subject_hash": ret_hash,
            "returned_in_R": bool(
                cold_truth.primal_solution is not None
                and tracker.current_domain.contains(cold_truth.primal_solution, tol=1e-6)
            ),
            "returned_source": "target_only_full_domain_reuse",
            "dual_bound": cold_s1["truth_record"]["dual_bound"],
            "restricted_dual_bound": None,
            "restricted_gap": None,
            "rel_gap_to_L_ref": json_safe_float(_rel_gap_to_l_ref(cold_primal, l_ref)),
            "K_2pct_retained": k2_ret,
            "K_2pct_retained_in_R": k2_ret,
            "hit_K_2pct": bool(math.isfinite(cold_tk2)),
            "total_wall_sec": cold_s1["total_wall_sec"],
            "solver_run_sec": cold_s1["solver_run_sec"],
            "T_K_2pct": cold_s1["T_K_2pct"],
            "T_cert_2pct": cold_s1["T_cert_2pct"],
            "T_gap_2pct": cold_s1["T_gap_2pct"],
            "mip_node_count": int(cold_s1["mip_node_count"]),
            "monotone_expansion_count": int(tracker.expansion_count),
            "extra_delta_cut_spent": json_safe_float(tracker.extra_delta_cut_spent),
            "cost_breakdown": _cost_to_dict(
                CostBreakdown(
                    oracle_calls=1,
                    wall_sec=parse_safe_float(cold_s1["total_wall_sec"]),
                    subsolve_sec=parse_safe_float(cold_s1["total_wall_sec"]),
                )
            ),
        }

    # Active finite cut -> solve restricted MILP under ONE unified arm-level deadline (P1-5 / P1-C)
    rest_rec, rest_tel = solve_milp_with_discovery(
        inst,
        time_limit=arm_limit,
        mip_rel_gap=mip_rel_gap,
        random_seed=seed,
        warmstart_x=None,
        cut_constraints=tracker.current_domain,
        is_restricted_domain=True,
        deadline_monotonic=deadline_mono,
    )
    assert rest_rec.is_restricted_domain is True
    rest_wall = float(rest_tel["total_wall_sec"])
    rest_gap, rest_sol_hash, rest_sol_in_r = _restricted_incumbent_gap(rest_rec, tracker.current_domain)

    needs_fallback = bool(
        rest_rec.status == "infeasible"
        or rest_rec.primal_solution is None
        or not math.isfinite(rest_rec.primal_value)
    )
    if needs_fallback:
        tracker.fallback_to_full_domain(reason=f"restricted_milp_{rest_rec.status}")
        rem_fb = max(0.0, arm_limit - rest_wall)
        if rem_fb <= 1e-3:
            return {
                "validity_kind": validity_kind,
                "q_hat": json_safe_float(q_hat),
                "domain_signature_hash": dom_sig_hash,
                "arm_time_limit_sec": json_safe_float(arm_limit),
                "remaining_budget_before_milp_sec": json_safe_float(arm_limit),
                "remaining_budget_before_fallback_sec": json_safe_float(rem_fb),
                "restricted_solve_attempted": True,
                "restricted_attempt_status": str(rest_rec.status),
                "restricted_attempt_wall_sec": json_safe_float(rest_wall),
                "restricted_attempt_is_restricted_domain": True,
                "fell_back_to_full_domain": True,
                "fallback_reason": f"restricted_milp_{rest_rec.status}_fallback_skipped_no_budget",
                "reused_target_only_without_duplicate_solve": False,
                "is_restricted_domain": False,
                "status": "time_limit",
                "primal_value": "+inf",
                "solver_primal_value": "+inf",
                "returned_subject_hash": None,
                "returned_in_R": False,
                "returned_source": "none_budget_exhausted",
                "dual_bound": "-inf",
                "restricted_dual_bound": json_safe_float(rest_rec.dual_bound),
                "restricted_gap": None,
                "rel_gap_to_L_ref": "+inf",
                "K_2pct_retained": False,
                "K_2pct_retained_in_R": False,
                "hit_K_2pct": False,
                "total_wall_sec": json_safe_float(rest_wall),
                "solver_run_sec": json_safe_float(rest_tel["solver_run_sec"]),
                "T_K_2pct": "+inf",
                "T_cert_2pct": "+inf",
                "T_gap_2pct": "+inf",
                "mip_node_count": int(rest_tel["mip_node_count"]),
                "monotone_expansion_count": int(tracker.expansion_count),
                "extra_delta_cut_spent": json_safe_float(tracker.extra_delta_cut_spent),
                "cost_breakdown": _cost_to_dict(
                    CostBreakdown(
                        oracle_calls=1,
                        wall_sec=rest_wall,
                        subsolve_sec=rest_wall,
                        failed_retries=1,
                    )
                ),
            }

        fb_rec, fb_tel = solve_milp_with_discovery(
            inst,
            time_limit=rem_fb,
            mip_rel_gap=mip_rel_gap,
            random_seed=seed,
            warmstart_x=None,
            cut_constraints=None,
            is_restricted_domain=False,
            deadline_monotonic=deadline_mono,
        )
        assert fb_rec.is_restricted_domain is False
        total_wall = rest_wall + float(fb_tel["total_wall_sec"])
        fb_tk2 = first_hit_from_events(fb_tel["incumbent_events"], k2_thresh)
        end_tk2 = (
            rest_wall + float(fb_tel["build_sec"]) + fb_tk2
            if math.isfinite(fb_tk2)
            else math.inf
        )
        final_p = float(fb_rec.primal_value)
        k2_final = bool(math.isfinite(final_p) and math.isfinite(k2_thresh) and final_p <= k2_thresh + 1e-9)
        fb_hash = exact_vector_hash(fb_rec.primal_solution)
        return {
            "validity_kind": validity_kind,
            "q_hat": json_safe_float(q_hat),
            "domain_signature_hash": dom_sig_hash,
            "arm_time_limit_sec": json_safe_float(arm_limit),
            "remaining_budget_before_milp_sec": json_safe_float(arm_limit),
            "remaining_budget_before_fallback_sec": json_safe_float(rem_fb),
            "restricted_solve_attempted": True,
            "restricted_attempt_status": str(rest_rec.status),
            "restricted_attempt_wall_sec": json_safe_float(rest_wall),
            "restricted_attempt_is_restricted_domain": True,
            "fell_back_to_full_domain": True,
            "fallback_reason": f"restricted_milp_{rest_rec.status}",
            "reused_target_only_without_duplicate_solve": False,
            "is_restricted_domain": False,
            "status": str(fb_rec.status),
            "primal_value": json_safe_float(final_p),
            "solver_primal_value": json_safe_float(final_p),
            "returned_subject_hash": fb_hash,
            "returned_in_R": bool(
                fb_rec.primal_solution is not None
                and cut_domain.contains(fb_rec.primal_solution, tol=1e-6)
            ),
            "returned_source": "fallback_full_solver_incumbent" if fb_hash is not None else "none",
            "dual_bound": json_safe_float(fb_rec.dual_bound),
            "restricted_dual_bound": json_safe_float(rest_rec.dual_bound),
            "restricted_gap": None,
            "rel_gap_to_L_ref": json_safe_float(_rel_gap_to_l_ref(final_p, l_ref)),
            "K_2pct_retained": k2_final,
            "K_2pct_retained_in_R": False,
            "hit_K_2pct": bool(math.isfinite(end_tk2)),
            "total_wall_sec": json_safe_float(total_wall),
            "solver_run_sec": json_safe_float(
                float(rest_tel["solver_run_sec"]) + float(fb_tel["solver_run_sec"])
            ),
            "T_K_2pct": json_safe_float(end_tk2),
            "T_cert_2pct": json_safe_float(
                rest_wall + float(fb_tel["build_sec"]) + float(fb_tel["T_cert_2pct"])
                if math.isfinite(fb_tel["T_cert_2pct"])
                else math.inf
            ),
            "T_gap_2pct": json_safe_float(
                rest_wall + float(fb_tel["build_sec"]) + float(fb_tel["T_gap_2pct"])
                if math.isfinite(fb_tel["T_gap_2pct"])
                else math.inf
            ),
            "mip_node_count": int(rest_tel["mip_node_count"]) + int(fb_tel["mip_node_count"]),
            "monotone_expansion_count": int(tracker.expansion_count),
            "extra_delta_cut_spent": json_safe_float(tracker.extra_delta_cut_spent),
            "cost_breakdown": _cost_to_dict(
                CostBreakdown(
                    oracle_calls=2,
                    wall_sec=total_wall,
                    subsolve_sec=total_wall,
                    failed_retries=1,
                )
            ),
        }

    raw_rest_tk2 = first_hit_from_events(rest_tel["incumbent_events"], k2_thresh)
    rest_tk2 = (
        float(rest_tel["build_sec"]) + raw_rest_tk2
        if math.isfinite(raw_rest_tk2)
        else math.inf
    )
    final_p = float(rest_rec.primal_value)
    k2_ret = bool(math.isfinite(final_p) and math.isfinite(k2_thresh) and final_p <= k2_thresh + 1e-9)
    return {
        "validity_kind": validity_kind,
        "q_hat": json_safe_float(q_hat),
        "domain_signature_hash": dom_sig_hash,
        "arm_time_limit_sec": json_safe_float(arm_limit),
        "remaining_budget_before_milp_sec": json_safe_float(arm_limit),
        "remaining_budget_before_fallback_sec": None,
        "restricted_solve_attempted": True,
        "restricted_attempt_status": str(rest_rec.status),
        "restricted_attempt_wall_sec": json_safe_float(rest_wall),
        "restricted_attempt_is_restricted_domain": True,
        "fell_back_to_full_domain": False,
        "fallback_reason": None,
        "reused_target_only_without_duplicate_solve": False,
        "is_restricted_domain": True,
        "status": str(rest_rec.status),
        "primal_value": json_safe_float(final_p),
        "solver_primal_value": json_safe_float(final_p),
        "returned_subject_hash": rest_sol_hash,
        "returned_in_R": rest_sol_in_r,
        "returned_source": "restricted_solver_incumbent",
        "dual_bound": None,  # Restricted solve NEVER claims a global dual bound!
        "restricted_dual_bound": json_safe_float(rest_rec.dual_bound),
        "restricted_gap": json_safe_float(rest_gap) if rest_gap is not None else None,
        "rel_gap_to_L_ref": json_safe_float(_rel_gap_to_l_ref(final_p, l_ref)),
        "K_2pct_retained": k2_ret,
        "K_2pct_retained_in_R": bool(k2_ret and rest_sol_in_r),
        "hit_K_2pct": bool(math.isfinite(rest_tk2)),
        "total_wall_sec": json_safe_float(rest_wall),
        "solver_run_sec": json_safe_float(rest_tel["solver_run_sec"]),
        "T_K_2pct": json_safe_float(rest_tk2),
        "T_cert_2pct": "+inf",  # Global certification is unavailable on a restricted domain!
        "T_gap_2pct": json_safe_float(
            float(rest_tel["build_sec"]) + float(rest_tel["T_gap_2pct"])
            if math.isfinite(rest_tel["T_gap_2pct"])
            else math.inf
        ),
        "mip_node_count": int(rest_tel["mip_node_count"]),
        "monotone_expansion_count": int(tracker.expansion_count),
        "extra_delta_cut_spent": json_safe_float(tracker.extra_delta_cut_spent),
        "cost_breakdown": _cost_to_dict(
            CostBreakdown(
                oracle_calls=1,
                wall_sec=rest_wall,
                subsolve_sec=rest_wall,
            )
        ),
    }


def _run_fulldom_warmstart_arm(
    *,
    inst: TrackACFLPInstance,
    warmstart_x: Optional[np.ndarray],
    pre_solve_ledger: CostBreakdown,
    pre_solve_total_sec: float,
    pre_solve_t_k_2pct: float,
    pre_solve_best_obj: float,
    cold_truth: TruthRecord,
    cold_nodes: int,
    l_ref: float,
    time_limit: float,
    mip_rel_gap: float,
    seed: int,
    proposal_ids: Optional[List[str]] = None,
    raw_candidate_hashes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    arm_limit = float(time_limit)
    rem_milp = max(0.0, arm_limit - float(pre_solve_total_sec))
    k2_thresh = 1.02 * l_ref if (math.isfinite(l_ref) and l_ref > 0.0) else math.inf

    if rem_milp <= 1e-3:
        e2e_ledger = CostBreakdown()
        e2e_ledger.add(pre_solve_ledger)
        e2e_ledger.wall_sec = float(pre_solve_total_sec)
        ret_hash = exact_vector_hash(warmstart_x) if math.isfinite(pre_solve_best_obj) else None
        return {
            "validity_kind": ValidityKind.DETERMINISTIC.value,
            "is_restricted_domain": False,
            "arm_time_limit_sec": json_safe_float(arm_limit),
            "remaining_budget_before_milp_sec": json_safe_float(rem_milp),
            "status": "time_limit",
            "primal_value": json_safe_float(pre_solve_best_obj),
            "solver_primal_value": "+inf",
            "pre_solve_best_obj": json_safe_float(pre_solve_best_obj),
            "returned_subject_hash": ret_hash,
            "returned_in_R": True,
            "returned_source": "pre_solve_in_R" if ret_hash is not None else "none",
            "dual_bound": "-inf",
            "rel_gap_to_L_ref": json_safe_float(_rel_gap_to_l_ref(pre_solve_best_obj, l_ref)),
            "hit_K_2pct": bool(math.isfinite(pre_solve_t_k_2pct)),
            "K_2pct_hit_phase": "pre_solve" if math.isfinite(pre_solve_t_k_2pct) else "unreached",
            "pre_solve_sec": json_safe_float(pre_solve_total_sec),
            "build_sec": 0.0,
            "warmstart_prep_sec": 0.0,
            "solver_run_sec": 0.0,
            "total_wall_sec": json_safe_float(pre_solve_total_sec),
            "pre_solve_T_K_2pct": json_safe_float(pre_solve_t_k_2pct),
            "solver_T_K_2pct": "+inf",
            "T_K_2pct": json_safe_float(pre_solve_t_k_2pct),
            "T_cert_2pct": "+inf",
            "T_gap_2pct": "+inf",
            "mip_node_count": 0,
            "warmstart_attempted": False,
            "api_call_ok": None,
            "candidate_feasible": None,
            "warmstart_accepted": None,
            "warmstart_improved": None,
            "proposal_ids": list(proposal_ids) if proposal_ids is not None else None,
            "raw_candidate_hashes": list(raw_candidate_hashes) if raw_candidate_hashes is not None else None,
            "cost_breakdown": _cost_to_dict(e2e_ledger),
        }

    rec, tel = solve_milp_with_discovery(
        inst,
        time_limit=rem_milp,
        mip_rel_gap=mip_rel_gap,
        random_seed=seed,
        warmstart_x=warmstart_x,
        cut_constraints=None,
        is_restricted_domain=False,
        baseline_cold_record=cold_truth,
        baseline_cold_nodes=cold_nodes,
        deadline_monotonic=time.perf_counter() + rem_milp,
    )
    assert rec.is_restricted_domain is False

    solver_tk2 = first_hit_from_events(tel["incumbent_events"], k2_thresh)
    milp_pre_run_sec = float(tel["build_sec"]) + float(tel["warmstart_prep_sec"])
    if math.isfinite(pre_solve_t_k_2pct):
        end_tk2 = pre_solve_t_k_2pct
        hit_phase = "pre_solve"
    elif math.isfinite(solver_tk2):
        end_tk2 = pre_solve_total_sec + milp_pre_run_sec + solver_tk2
        hit_phase = "milp_solver"
    else:
        end_tk2 = math.inf
        hit_phase = "unreached"

    total_wall = pre_solve_total_sec + float(tel["total_wall_sec"])
    e2e_ledger = CostBreakdown()
    e2e_ledger.add(pre_solve_ledger)
    e2e_ledger.oracle_calls += 1
    e2e_ledger.subsolve_sec += float(tel["total_wall_sec"])
    e2e_ledger.wall_sec = total_wall

    solver_p = float(rec.primal_value)
    pre_p = float(pre_solve_best_obj)
    if solver_p <= pre_p:
        final_p = solver_p
        ret_x = rec.primal_solution
        ret_src = "full_solver_incumbent" if ret_x is not None else "none"
    else:
        final_p = pre_p
        ret_x = warmstart_x
        ret_src = "pre_solve_in_R" if ret_x is not None else "none"

    return {
        "validity_kind": ValidityKind.DETERMINISTIC.value,
        "is_restricted_domain": False,
        "arm_time_limit_sec": json_safe_float(arm_limit),
        "remaining_budget_before_milp_sec": json_safe_float(rem_milp),
        "status": str(rec.status),
        "primal_value": json_safe_float(final_p),
        "solver_primal_value": json_safe_float(solver_p),
        "pre_solve_best_obj": json_safe_float(pre_p),
        "returned_subject_hash": exact_vector_hash(ret_x),
        "returned_in_R": bool(ret_x is not None),
        "returned_source": ret_src,
        "dual_bound": json_safe_float(rec.dual_bound),
        "rel_gap_to_L_ref": json_safe_float(_rel_gap_to_l_ref(final_p, l_ref)),
        "hit_K_2pct": bool(math.isfinite(end_tk2)),
        "K_2pct_hit_phase": hit_phase,
        "pre_solve_sec": json_safe_float(pre_solve_total_sec),
        "build_sec": json_safe_float(tel["build_sec"]),
        "warmstart_prep_sec": json_safe_float(tel["warmstart_prep_sec"]),
        "solver_run_sec": json_safe_float(tel["solver_run_sec"]),
        "total_wall_sec": json_safe_float(total_wall),
        "pre_solve_T_K_2pct": json_safe_float(pre_solve_t_k_2pct),
        "solver_T_K_2pct": json_safe_float(solver_tk2),
        "T_K_2pct": json_safe_float(end_tk2),
        "T_cert_2pct": json_safe_float(
            pre_solve_total_sec + milp_pre_run_sec + float(tel["T_cert_2pct"])
            if math.isfinite(tel["T_cert_2pct"])
            else math.inf
        ),
        "T_gap_2pct": json_safe_float(
            pre_solve_total_sec + milp_pre_run_sec + float(tel["T_gap_2pct"])
            if math.isfinite(tel["T_gap_2pct"])
            else math.inf
        ),
        "mip_node_count": int(tel["mip_node_count"]),
        "warmstart_attempted": bool(rec.warmstart_attempted),
        "api_call_ok": tel["api_call_ok"],
        "candidate_feasible": tel["candidate_feasible"],
        "warmstart_accepted": rec.warmstart_accepted,
        "warmstart_improved": rec.warmstart_improved,
        "proposal_ids": list(proposal_ids) if proposal_ids is not None else None,
        "raw_candidate_hashes": list(raw_candidate_hashes) if raw_candidate_hashes is not None else None,
        "cost_breakdown": _cost_to_dict(e2e_ledger),
    }


def _run_bi_pruner_arm(
    *,
    inst: TrackACFLPInstance,
    ctx: StructuredContext,
    model_obj: Any,
    cut_domain: CutDomain,
    q_hat: float,
    validity_kind: str,
    k_samples: int,
    rng: np.random.Generator,
    cold_truth: TruthRecord,
    cold_nodes: int,
    l_ref: float,
    time_limit: float,
    mip_rel_gap: float,
    seed: int,
    proposal_stream: Optional[SharedCRNProposalStream] = None,
) -> Dict[str, Any]:
    """Static localization + conditional generation + warm-started restricted MILP (P1-1, P1-4, P1-5)."""
    arm_limit = float(time_limit)
    t_arm0 = time.perf_counter()
    deadline_mono = t_arm0 + arm_limit
    k2_thresh = 1.02 * l_ref if (math.isfinite(l_ref) and l_ref > 0.0) else math.inf
    k5_thresh = 1.05 * l_ref if (math.isfinite(l_ref) and l_ref > 0.0) else math.inf
    dom_sig_hash = compute_domain_signature_hash(cut_domain)

    tracker = MonotoneRegionTracker(initial_domain=cut_domain, initial_q_hat=q_hat)
    fell_back_init = bool(getattr(cut_domain, "fell_back_to_full_domain", False))
    is_cut_active = math.isfinite(q_hat) and not fell_back_init
    if not is_cut_active:
        tracker.fallback_to_full_domain(reason="infinite_calibrated_q_hat")

    active_domain: CutDomain = tracker.current_domain
    if proposal_stream is not None:
        sr = proposal_stream.consume_rejection(
            cut_domain=active_domain,
            n=k_samples,
            batch_size=64,
            repair_fn=repair_candidate,
        )
    else:
        sr = model_obj.sample(
            ctx,
            n=k_samples,
            rng=rng,
            cut_domain=active_domain,
            mode="rejection",
            repair_fn=repair_candidate,
        )

    sr_proj_sec = float(sr.metadata.get("projection_sec", 0.0))
    sr_rep_sec = float(sr.metadata.get("repair_sec", 0.0))
    sr_gen_sec = max(0.0, float(sr.wall_sec) - sr_proj_sec - sr_rep_sec)
    ledger = CostBreakdown(
        wall_sec=float(sr.wall_sec),
        generation_sec=sr_gen_sec,
        projection_sec=sr_proj_sec,
        repair_sec=sr_rep_sec,
    )
    elapsed_cum = float(sr.wall_sec)

    best_in_dom_x: Optional[np.ndarray] = None
    best_in_dom_obj = math.inf
    best_any_x: Optional[np.ndarray] = None
    best_any_obj = math.inf
    pre_solve_tk2 = math.inf
    n_feas = 0
    n_in_r = 0
    n_k5 = 0
    n_k2 = 0
    n_coupling_repairs = 0

    for row in sr.samples:
        cand = np.asarray(row, dtype=np.float64).ravel()
        f_res, i_res = check_first_stage_residuals(inst, cand)
        if f_res > 1e-6 or i_res > 1e-6:
            rep = repair_candidate(ctx, cand, budget=0.0)
            ledger.repair_sec += float(rep.wall_sec)
            ledger.wall_sec += float(rep.wall_sec)
            elapsed_cum += float(rep.wall_sec)
            cand = rep.solution
            n_coupling_repairs += 1

        ver = verify_first_stage_lp_recourse(inst, cand)
        ledger.add(ver.cost_ledger)
        elapsed_cum += float(ver.cost_ledger.wall_sec)

        in_dom = bool(active_domain.contains(cand, tol=1e-6))
        if ver.decision == VerificationDecision.VERIFIED_FEASIBLE:
            obj = float(ver.objective_interval[1])
            n_feas += 1
            if in_dom:
                n_in_r += 1
                if obj < best_in_dom_obj:
                    best_in_dom_obj = obj
                    best_in_dom_x = cand.copy()
            if obj < best_any_obj:
                best_any_obj = obj
                best_any_x = cand.copy()
            if math.isfinite(k5_thresh) and obj <= k5_thresh + 1e-9:
                n_k5 += 1
            if math.isfinite(k2_thresh) and obj <= k2_thresh + 1e-9:
                n_k2 += 1
                if not math.isfinite(pre_solve_tk2):
                    pre_solve_tk2 = elapsed_cum

    pre_solve_total_sec = float(ledger.wall_sec)
    # P1-4: Static localization + conditional generation; NO no-op update_online/reset_online!

    all_raw_in_dom = bool(
        sr.metadata.get(
            "all_in_domain",
            all(active_domain.contains(r, tol=1e-6) for r in sr.samples),
        )
    )
    rejection_exhausted = bool(sr.metadata.get("rejection_exhausted", False))
    n_failed_proj = int(sr.metadata.get("n_failed_projections", 0))
    eff_cost_per_sample = float(
        sr.metadata.get(
            "effective_cost_per_returned_sample",
            float(sr.wall_sec) / float(max(1, int(sr.samples.shape[0]))),
        )
    )
    eff_semantics = (
        SamplingSemantics.REPAIRED_PUSHFORWARD.value
        if (n_coupling_repairs > 0 and sr.sampling_semantics == SamplingSemantics.EXACT_CONDITIONAL_REJECTION)
        else sr.sampling_semantics.value
    )
    prop_ids = sr.metadata.get("proposal_ids")
    raw_hashes = sr.metadata.get("raw_candidate_hashes")

    common_meta: Dict[str, Any] = {
        "validity_kind": validity_kind,
        "q_hat": json_safe_float(q_hat),
        "domain_signature_hash": dom_sig_hash,
        "arm_execution_regime": "static_localization_plus_conditional_generation",
        "online_feedback_active": False,
        "online_update_count": 0,
        "arm_time_limit_sec": json_safe_float(arm_limit),
        "raw_sampling_semantics": sr.sampling_semantics.value,
        "sampling_semantics": eff_semantics,
        "accepted_ratio": (
            json_safe_float(sr.accepted_ratio) if sr.accepted_ratio is not None else None
        ),
        "haldane_rho_hat": (
            json_safe_float(sr.metadata["haldane_rho_hat"])
            if sr.metadata.get("haldane_rho_hat") is not None
            else None
        ),
        "rejection_exhausted": rejection_exhausted,
        "n_failed_projections": n_failed_proj,
        "all_in_domain": all_raw_in_dom,
        "n_coupling_repairs": int(n_coupling_repairs),
        "effective_cost_per_returned_sample": json_safe_float(eff_cost_per_sample),
        "sample_feasible_rate": json_safe_float(n_feas / float(k_samples)),
        "sample_in_R_rate": json_safe_float(n_in_r / float(k_samples)),
        "sample_in_K_0p05_rate": json_safe_float(n_k5 / float(k_samples)),
        "sample_in_K_0p02_rate": json_safe_float(n_k2 / float(k_samples)),
        "proposal_ids": list(prop_ids) if prop_ids is not None else None,
        "raw_candidate_hashes": list(raw_hashes) if raw_hashes is not None else None,
    }

    # Unified arm-level remaining budget for MILP (P1-5)
    rem_milp = max(0.0, arm_limit - pre_solve_total_sec)

    # Helper to bind returned primal subject honestly
    def _select_returned(
        solver_x: Optional[np.ndarray],
        solver_val: float,
        solver_label: str,
        dom_for_in_r: CutDomain,
    ) -> Tuple[float, Optional[str], bool, str]:
        cands: List[Tuple[float, Optional[np.ndarray], str]] = []
        if solver_x is not None and math.isfinite(solver_val):
            cands.append((solver_val, solver_x, solver_label))
        if best_in_dom_x is not None and math.isfinite(best_in_dom_obj):
            cands.append((best_in_dom_obj, best_in_dom_x, "pre_solve_in_R"))
        if best_any_x is not None and math.isfinite(best_any_obj):
            any_in_r = bool(dom_for_in_r.contains(best_any_x, tol=1e-6))
            cands.append(
                (best_any_obj, best_any_x, "pre_solve_in_R" if any_in_r else "pre_solve_out_of_R")
            )
        if not cands:
            return math.inf, None, False, "none"
        best_val, best_vec, best_src = min(cands, key=lambda t: t[0])
        in_r_flag = bool(best_vec is not None and dom_for_in_r.contains(best_vec, tol=1e-6))
        return best_val, exact_vector_hash(best_vec), in_r_flag, best_src

    if is_cut_active:
        if rem_milp <= 1e-3:
            final_p, ret_h, ret_in_r, ret_src = _select_returned(None, math.inf, "none", active_domain)
            k2_final = bool(math.isfinite(final_p) and math.isfinite(k2_thresh) and final_p <= k2_thresh + 1e-9)
            k2_in_r = bool(math.isfinite(best_in_dom_obj) and math.isfinite(k2_thresh) and best_in_dom_obj <= k2_thresh + 1e-9)
            return {
                **common_meta,
                "is_cut_active": True,
                "remaining_budget_before_milp_sec": json_safe_float(rem_milp),
                "remaining_budget_before_fallback_sec": None,
                "fell_back_to_full_domain": False,
                "fallback_reason": "time_limit_exhausted_pre_solve",
                "is_restricted_domain": True,
                "restricted_attempt_is_restricted_domain": False,
                "restricted_attempt_status": "skipped_no_budget",
                "restricted_attempt_wall_sec": 0.0,
                "status": "time_limit",
                "primal_value": json_safe_float(final_p),
                "solver_primal_value": "+inf",
                "pre_solve_best_obj": json_safe_float(best_any_obj),
                "returned_subject_hash": ret_h,
                "returned_in_R": ret_in_r,
                "returned_source": ret_src,
                "solver_subject_hash": None,
                "solver_in_R": False,
                "dual_bound": None,
                "restricted_dual_bound": "-inf",
                "restricted_gap": None,
                "rel_gap_to_L_ref": json_safe_float(_rel_gap_to_l_ref(final_p, l_ref)),
                "K_2pct_retained": k2_final,
                "K_2pct_retained_in_R": k2_in_r,
                "hit_K_2pct": bool(math.isfinite(pre_solve_tk2)),
                "K_2pct_hit_phase": "pre_solve" if math.isfinite(pre_solve_tk2) else "unreached",
                "pre_solve_sec": json_safe_float(pre_solve_total_sec),
                "solver_run_sec": 0.0,
                "total_wall_sec": json_safe_float(pre_solve_total_sec),
                "pre_solve_T_K_2pct": json_safe_float(pre_solve_tk2),
                "T_K_2pct": json_safe_float(pre_solve_tk2),
                "mip_node_count": 0,
                "warmstart_attempted": False,
                "warmstart_accepted": None,
                "warmstart_improved": None,
                "monotone_expansion_count": int(tracker.expansion_count),
                "extra_delta_cut_spent": json_safe_float(tracker.extra_delta_cut_spent),
                "cost_breakdown": _cost_to_dict(ledger),
            }

        rest_rec, rest_tel = solve_milp_with_discovery(
            inst,
            time_limit=rem_milp,
            mip_rel_gap=mip_rel_gap,
            random_seed=seed,
            warmstart_x=best_in_dom_x,
            cut_constraints=active_domain,
            is_restricted_domain=True,
            deadline_monotonic=deadline_mono,
        )
        assert rest_rec.is_restricted_domain is True
        rest_wall = float(rest_tel["total_wall_sec"])
        rest_gap, rest_sol_hash, rest_sol_in_r = _restricted_incumbent_gap(rest_rec, active_domain)

        needs_fallback = bool(
            rest_rec.status == "infeasible"
            or rest_rec.primal_solution is None
            or not math.isfinite(rest_rec.primal_value)
        )
        if needs_fallback:
            tracker.fallback_to_full_domain(reason=f"restricted_milp_{rest_rec.status}")
            rem_fb = max(0.0, arm_limit - (pre_solve_total_sec + rest_wall))
            if rem_fb <= 1e-3:
                total_wall = pre_solve_total_sec + rest_wall
                ledger.oracle_calls += 1
                ledger.subsolve_sec += rest_wall
                ledger.failed_retries += 1
                ledger.wall_sec = total_wall
                final_p, ret_h, ret_in_r, ret_src = _select_returned(None, math.inf, "none", active_domain)
                k2_final = bool(math.isfinite(final_p) and math.isfinite(k2_thresh) and final_p <= k2_thresh + 1e-9)
                return {
                    **common_meta,
                    "is_cut_active": True,
                    "remaining_budget_before_milp_sec": json_safe_float(rem_milp),
                    "remaining_budget_before_fallback_sec": json_safe_float(rem_fb),
                    "fell_back_to_full_domain": True,
                    "fallback_reason": f"restricted_milp_{rest_rec.status}_fallback_skipped_no_budget",
                    "is_restricted_domain": False,
                    "restricted_attempt_is_restricted_domain": True,
                    "restricted_attempt_status": str(rest_rec.status),
                    "restricted_attempt_wall_sec": json_safe_float(rest_wall),
                    "status": "time_limit",
                    "primal_value": json_safe_float(final_p),
                    "solver_primal_value": "+inf",
                    "pre_solve_best_obj": json_safe_float(best_any_obj),
                    "returned_subject_hash": ret_h,
                    "returned_in_R": ret_in_r,
                    "returned_source": ret_src,
                    "solver_subject_hash": None,
                    "solver_in_R": False,
                    "dual_bound": "-inf",
                    "restricted_dual_bound": json_safe_float(rest_rec.dual_bound),
                    "restricted_gap": None,
                    "rel_gap_to_L_ref": json_safe_float(_rel_gap_to_l_ref(final_p, l_ref)),
                    "K_2pct_retained": k2_final,
                    "K_2pct_retained_in_R": False,
                    "hit_K_2pct": bool(math.isfinite(pre_solve_tk2)),
                    "K_2pct_hit_phase": "pre_solve" if math.isfinite(pre_solve_tk2) else "unreached",
                    "pre_solve_sec": json_safe_float(pre_solve_total_sec),
                    "solver_run_sec": json_safe_float(rest_tel["solver_run_sec"]),
                    "total_wall_sec": json_safe_float(total_wall),
                    "pre_solve_T_K_2pct": json_safe_float(pre_solve_tk2),
                    "T_K_2pct": json_safe_float(pre_solve_tk2),
                    "mip_node_count": int(rest_tel["mip_node_count"]),
                    "warmstart_attempted": bool(rest_rec.warmstart_attempted),
                    "warmstart_accepted": rest_rec.warmstart_accepted,
                    "warmstart_improved": rest_rec.warmstart_improved,
                    "monotone_expansion_count": int(tracker.expansion_count),
                    "extra_delta_cut_spent": json_safe_float(tracker.extra_delta_cut_spent),
                    "cost_breakdown": _cost_to_dict(ledger),
                }

            fb_rec, fb_tel = solve_milp_with_discovery(
                inst,
                time_limit=rem_fb,
                mip_rel_gap=mip_rel_gap,
                random_seed=seed,
                warmstart_x=best_any_x,
                cut_constraints=None,
                is_restricted_domain=False,
                baseline_cold_record=cold_truth,
                baseline_cold_nodes=cold_nodes,
                deadline_monotonic=deadline_mono,
            )
            assert fb_rec.is_restricted_domain is False

            total_wall = pre_solve_total_sec + rest_wall + float(fb_tel["total_wall_sec"])
            ledger.oracle_calls += 2
            ledger.subsolve_sec += rest_wall + float(fb_tel["total_wall_sec"])
            ledger.failed_retries += 1
            ledger.wall_sec = total_wall

            fb_tk2 = first_hit_from_events(fb_tel["incumbent_events"], k2_thresh)
            if math.isfinite(pre_solve_tk2):
                end_tk2 = pre_solve_tk2
                hit_phase = "pre_solve"
            elif math.isfinite(fb_tk2):
                end_tk2 = (
                    pre_solve_total_sec
                    + rest_wall
                    + float(fb_tel["build_sec"])
                    + float(fb_tel["warmstart_prep_sec"])
                    + fb_tk2
                )
                hit_phase = "fallback_milp"
            else:
                end_tk2 = math.inf
                hit_phase = "unreached"

            final_p, ret_h, ret_in_r, ret_src = _select_returned(
                fb_rec.primal_solution,
                float(fb_rec.primal_value),
                "fallback_full_solver_incumbent",
                active_domain,
            )
            k2_final = bool(
                math.isfinite(final_p) and math.isfinite(k2_thresh) and final_p <= k2_thresh + 1e-9
            )
            return {
                **common_meta,
                "is_cut_active": True,
                "remaining_budget_before_milp_sec": json_safe_float(rem_milp),
                "remaining_budget_before_fallback_sec": json_safe_float(rem_fb),
                "fell_back_to_full_domain": True,
                "fallback_reason": f"restricted_milp_{rest_rec.status}",
                "is_restricted_domain": False,
                "restricted_attempt_is_restricted_domain": True,
                "restricted_attempt_status": str(rest_rec.status),
                "restricted_attempt_wall_sec": json_safe_float(rest_wall),
                "status": str(fb_rec.status),
                "primal_value": json_safe_float(final_p),
                "solver_primal_value": json_safe_float(fb_rec.primal_value),
                "pre_solve_best_obj": json_safe_float(best_any_obj),
                "returned_subject_hash": ret_h,
                "returned_in_R": ret_in_r,
                "returned_source": ret_src,
                "solver_subject_hash": exact_vector_hash(fb_rec.primal_solution),
                "solver_in_R": bool(
                    fb_rec.primal_solution is not None
                    and active_domain.contains(fb_rec.primal_solution, tol=1e-6)
                ),
                "dual_bound": json_safe_float(fb_rec.dual_bound),
                "restricted_dual_bound": json_safe_float(rest_rec.dual_bound),
                "restricted_gap": None,
                "rel_gap_to_L_ref": json_safe_float(_rel_gap_to_l_ref(final_p, l_ref)),
                "K_2pct_retained": k2_final,
                "K_2pct_retained_in_R": False,
                "hit_K_2pct": bool(math.isfinite(end_tk2)),
                "K_2pct_hit_phase": hit_phase,
                "pre_solve_sec": json_safe_float(pre_solve_total_sec),
                "solver_run_sec": json_safe_float(
                    float(rest_tel["solver_run_sec"]) + float(fb_tel["solver_run_sec"])
                ),
                "total_wall_sec": json_safe_float(total_wall),
                "pre_solve_T_K_2pct": json_safe_float(pre_solve_tk2),
                "T_K_2pct": json_safe_float(end_tk2),
                "mip_node_count": int(rest_tel["mip_node_count"]) + int(fb_tel["mip_node_count"]),
                "warmstart_attempted": bool(fb_rec.warmstart_attempted),
                "warmstart_accepted": fb_rec.warmstart_accepted,
                "warmstart_improved": fb_rec.warmstart_improved,
                "monotone_expansion_count": int(tracker.expansion_count),
                "extra_delta_cut_spent": json_safe_float(tracker.extra_delta_cut_spent),
                "cost_breakdown": _cost_to_dict(ledger),
            }

        # Restricted MILP succeeded inside R(C)
        total_wall = pre_solve_total_sec + rest_wall
        ledger.oracle_calls += 1
        ledger.subsolve_sec += rest_wall
        ledger.wall_sec = total_wall

        rest_tk2 = first_hit_from_events(rest_tel["incumbent_events"], k2_thresh)
        if math.isfinite(pre_solve_tk2):
            end_tk2 = pre_solve_tk2
            hit_phase = "pre_solve"
        elif math.isfinite(rest_tk2):
            end_tk2 = (
                pre_solve_total_sec
                + float(rest_tel["build_sec"])
                + float(rest_tel["warmstart_prep_sec"])
                + rest_tk2
            )
            hit_phase = "restricted_milp"
        else:
            end_tk2 = math.inf
            hit_phase = "unreached"

        final_p, ret_h, ret_in_r, ret_src = _select_returned(
            rest_rec.primal_solution,
            float(rest_rec.primal_value),
            "restricted_solver_incumbent",
            active_domain,
        )
        k2_ret_r = bool(
            rest_sol_in_r
            and math.isfinite(float(rest_rec.primal_value))
            and math.isfinite(k2_thresh)
            and float(rest_rec.primal_value) <= k2_thresh + 1e-9
        )
        k2_final = bool(
            math.isfinite(final_p) and math.isfinite(k2_thresh) and final_p <= k2_thresh + 1e-9
        )
        return {
            **common_meta,
            "is_cut_active": True,
            "remaining_budget_before_milp_sec": json_safe_float(rem_milp),
            "remaining_budget_before_fallback_sec": None,
            "fell_back_to_full_domain": False,
            "fallback_reason": None,
            "is_restricted_domain": True,
            "restricted_attempt_is_restricted_domain": True,
            "restricted_attempt_status": str(rest_rec.status),
            "restricted_attempt_wall_sec": json_safe_float(rest_wall),
            "status": str(rest_rec.status),
            "primal_value": json_safe_float(final_p),
            "solver_primal_value": json_safe_float(rest_rec.primal_value),
            "pre_solve_best_obj": json_safe_float(best_any_obj),
            "returned_subject_hash": ret_h,
            "returned_in_R": ret_in_r,
            "returned_source": ret_src,
            "solver_subject_hash": rest_sol_hash,
            "solver_in_R": rest_sol_in_r,
            "dual_bound": None,  # Restricted MILP NEVER reports a global dual bound!
            "restricted_dual_bound": json_safe_float(rest_rec.dual_bound),
            "restricted_gap": json_safe_float(rest_gap) if rest_gap is not None else None,
            "rel_gap_to_L_ref": json_safe_float(_rel_gap_to_l_ref(final_p, l_ref)),
            "K_2pct_retained": k2_final,
            "K_2pct_retained_in_R": k2_ret_r,
            "hit_K_2pct": bool(math.isfinite(end_tk2)),
            "K_2pct_hit_phase": hit_phase,
            "pre_solve_sec": json_safe_float(pre_solve_total_sec),
            "solver_run_sec": json_safe_float(rest_tel["solver_run_sec"]),
            "total_wall_sec": json_safe_float(total_wall),
            "pre_solve_T_K_2pct": json_safe_float(pre_solve_tk2),
            "T_K_2pct": json_safe_float(end_tk2),
            "mip_node_count": int(rest_tel["mip_node_count"]),
            "warmstart_attempted": bool(rest_rec.warmstart_attempted),
            "warmstart_accepted": rest_rec.warmstart_accepted,
            "warmstart_improved": rest_rec.warmstart_improved,
            "monotone_expansion_count": int(tracker.expansion_count),
            "extra_delta_cut_spent": json_safe_float(tracker.extra_delta_cut_spent),
            "cost_breakdown": _cost_to_dict(ledger),
        }

    # q_hat == +inf -> monotonically fell back to FullDomainCut; run full-domain MILP on remaining budget
    if rem_milp <= 1e-3:
        final_p, ret_h, ret_in_r, ret_src = _select_returned(None, math.inf, "none", active_domain)
        k2_final = bool(math.isfinite(final_p) and math.isfinite(k2_thresh) and final_p <= k2_thresh + 1e-9)
        return {
            **common_meta,
            "is_cut_active": False,
            "remaining_budget_before_milp_sec": json_safe_float(rem_milp),
            "remaining_budget_before_fallback_sec": None,
            "fell_back_to_full_domain": True,
            "fallback_reason": "infinite_calibrated_q_hat_no_remaining_budget",
            "is_restricted_domain": False,
            "restricted_attempt_is_restricted_domain": False,
            "restricted_attempt_status": "skipped_inf_q_hat",
            "restricted_attempt_wall_sec": 0.0,
            "status": "time_limit",
            "primal_value": json_safe_float(final_p),
            "solver_primal_value": "+inf",
            "pre_solve_best_obj": json_safe_float(best_any_obj),
            "returned_subject_hash": ret_h,
            "returned_in_R": ret_in_r,
            "returned_source": ret_src,
            "solver_subject_hash": None,
            "solver_in_R": False,
            "dual_bound": "-inf",
            "restricted_dual_bound": None,
            "restricted_gap": None,
            "rel_gap_to_L_ref": json_safe_float(_rel_gap_to_l_ref(final_p, l_ref)),
            "K_2pct_retained": k2_final,
            "K_2pct_retained_in_R": k2_final,
            "hit_K_2pct": bool(math.isfinite(pre_solve_tk2)),
            "K_2pct_hit_phase": "pre_solve" if math.isfinite(pre_solve_tk2) else "unreached",
            "pre_solve_sec": json_safe_float(pre_solve_total_sec),
            "solver_run_sec": 0.0,
            "total_wall_sec": json_safe_float(pre_solve_total_sec),
            "pre_solve_T_K_2pct": json_safe_float(pre_solve_tk2),
            "T_K_2pct": json_safe_float(pre_solve_tk2),
            "mip_node_count": 0,
            "warmstart_attempted": False,
            "warmstart_accepted": None,
            "warmstart_improved": None,
            "monotone_expansion_count": int(tracker.expansion_count),
            "extra_delta_cut_spent": json_safe_float(tracker.extra_delta_cut_spent),
            "cost_breakdown": _cost_to_dict(ledger),
        }

    fb_rec, fb_tel = solve_milp_with_discovery(
        inst,
        time_limit=rem_milp,
        mip_rel_gap=mip_rel_gap,
        random_seed=seed,
        warmstart_x=best_any_x,
        cut_constraints=None,
        is_restricted_domain=False,
        baseline_cold_record=cold_truth,
        baseline_cold_nodes=cold_nodes,
        deadline_monotonic=deadline_mono,
    )
    assert fb_rec.is_restricted_domain is False
    total_wall = pre_solve_total_sec + float(fb_tel["total_wall_sec"])
    ledger.oracle_calls += 1
    ledger.subsolve_sec += float(fb_tel["total_wall_sec"])
    ledger.wall_sec = total_wall

    fb_tk2 = first_hit_from_events(fb_tel["incumbent_events"], k2_thresh)
    if math.isfinite(pre_solve_tk2):
        end_tk2 = pre_solve_tk2
        hit_phase = "pre_solve"
    elif math.isfinite(fb_tk2):
        end_tk2 = (
            pre_solve_total_sec
            + float(fb_tel["build_sec"])
            + float(fb_tel["warmstart_prep_sec"])
            + fb_tk2
        )
        hit_phase = "full_domain_milp"
    else:
        end_tk2 = math.inf
        hit_phase = "unreached"

    final_p, ret_h, ret_in_r, ret_src = _select_returned(
        fb_rec.primal_solution,
        float(fb_rec.primal_value),
        "full_domain_solver_incumbent",
        active_domain,
    )
    k2_final = bool(
        math.isfinite(final_p) and math.isfinite(k2_thresh) and final_p <= k2_thresh + 1e-9
    )
    return {
        **common_meta,
        "is_cut_active": False,
        "remaining_budget_before_milp_sec": json_safe_float(rem_milp),
        "remaining_budget_before_fallback_sec": None,
        "fell_back_to_full_domain": True,
        "fallback_reason": "infinite_calibrated_q_hat",
        "is_restricted_domain": False,
        "restricted_attempt_is_restricted_domain": False,
        "restricted_attempt_status": "skipped_inf_q_hat",
        "restricted_attempt_wall_sec": 0.0,
        "status": str(fb_rec.status),
        "primal_value": json_safe_float(final_p),
        "solver_primal_value": json_safe_float(fb_rec.primal_value),
        "pre_solve_best_obj": json_safe_float(best_any_obj),
        "returned_subject_hash": ret_h,
        "returned_in_R": ret_in_r,
        "returned_source": ret_src,
        "solver_subject_hash": exact_vector_hash(fb_rec.primal_solution),
        "solver_in_R": bool(fb_rec.primal_solution is not None),
        "dual_bound": json_safe_float(fb_rec.dual_bound),
        "restricted_dual_bound": None,
        "restricted_gap": None,
        "rel_gap_to_L_ref": json_safe_float(_rel_gap_to_l_ref(final_p, l_ref)),
        "K_2pct_retained": k2_final,
        "K_2pct_retained_in_R": k2_final,
        "hit_K_2pct": bool(math.isfinite(end_tk2)),
        "K_2pct_hit_phase": hit_phase,
        "pre_solve_sec": json_safe_float(pre_solve_total_sec),
        "solver_run_sec": json_safe_float(fb_tel["solver_run_sec"]),
        "total_wall_sec": json_safe_float(total_wall),
        "pre_solve_T_K_2pct": json_safe_float(pre_solve_tk2),
        "T_K_2pct": json_safe_float(end_tk2),
        "mip_node_count": int(fb_tel["mip_node_count"]),
        "warmstart_attempted": bool(fb_rec.warmstart_attempted),
        "warmstart_accepted": fb_rec.warmstart_accepted,
        "warmstart_improved": fb_rec.warmstart_improved,
        "monotone_expansion_count": int(tracker.expansion_count),
        "extra_delta_cut_spent": json_safe_float(tracker.extra_delta_cut_spent),
        "cost_breakdown": _cost_to_dict(ledger),
    }


def cmd_stage3_single(args: argparse.Namespace) -> int:
    torch.set_num_threads(1)
    manifest = build_manifest(smoke=args.smoke)
    manifest_hash = compute_manifest_hash(manifest)
    source_commit = resolve_source_commit(args.source_commit)
    configs = build_stage2_configs(smoke=args.smoke)
    units = build_stage3_units(manifest, smoke=args.smoke)

    unit_idx = int(args.unit_index)
    if not (0 <= unit_idx < len(units)):
        raise ValueError(f"unit_index={unit_idx} out of [0, {len(units)})")
    unit = units[unit_idx]
    eff_delta = effective_delta_cut(args.delta_cut, args.smoke)
    k_samples = int(args.k_samples)

    work_dir = Path(args.work_dir).resolve()
    spec = manifest[unit["stage1_index"]]

    # Verify Stage-1 cold target record
    cold_s1 = _load_verified_stage1_record(
        work_dir,
        spec,
        run_id=args.run_id,
        manifest_hash=manifest_hash,
        source_commit=source_commit,
        smoke=args.smoke,
        time_limit=float(args.time_limit),
        mip_rel_gap=float(args.mip_rel_gap),
    )
    cold_truth = _truth_record_from_dict(cold_s1["truth_record"])
    cold_nodes = int(cold_s1["mip_node_count"])
    cold_pool = [np.asarray(v, dtype=np.float64) for v in cold_s1["incumbent_pool"]]
    # EX-POST reference truth ONLY (NEVER leaked to any algorithm!)
    l_ref = float(cold_truth.dual_bound)
    u_ref = float(cold_truth.primal_value)
    k2_thresh = 1.02 * l_ref if (math.isfinite(l_ref) and l_ref > 0.0) else math.inf
    k5_thresh = 1.05 * l_ref if (math.isfinite(l_ref) and l_ref > 0.0) else math.inf

    # Load & verify Stage-2 frozen bundle
    cfg = next(c for c in configs if c["config_key"] == unit["config_key"])
    cal_json_path = work_dir / "stage2_models" / f"{cfg['family_id']}_M{cfg['M_src']}_cal.json"
    pkl_path = work_dir / "stage2_models" / f"{cfg['family_id']}_M{cfg['M_src']}.pkl"
    if not (cal_json_path.exists() and pkl_path.exists()):
        raise FileNotFoundError(f"Missing Stage-2 bundle for {cfg['config_key']}")
    cal_meta = json.loads(cal_json_path.read_text(encoding="utf-8"))
    exp_s2_gov = build_governance(
        stage="stage2",
        run_id=args.run_id,
        manifest_hash=manifest_hash,
        source_commit=source_commit,
        smoke=args.smoke,
        spec_params=_stage2_spec_params(
            cfg,
            time_limit=float(args.time_limit),
            mip_rel_gap=float(args.mip_rel_gap),
            delta_cut=eff_delta,
            beta_cal=float(args.beta_cal),
            short_mip_time_limit=float(args.short_mip_time_limit),
            uniform_batch_budget_sec=float(args.uniform_batch_budget_sec),
            adaptive_batch_budget_sec=float(args.adaptive_batch_budget_sec),
        ),
    )
    verify_governance(cal_meta, exp_s2_gov, f"stage3-load-stage2 {cfg['config_key']}")
    with open(pkl_path, "rb") as fh:
        bundle = pickle.load(fh)
    verify_governance(bundle, exp_s2_gov, f"stage3-load-pkl {cfg['config_key']}")

    l1: L1ParametricLaw = bundle["models"]["L1"]
    l2a: L2AnalyticGMM = bundle["models"]["L2A"]
    l2n: L2NeuralCFM = bundle["models"]["L2N"]
    models_map: Dict[str, Any] = {"L1": l1, "L2A": l2a, "L2N": l2n}
    a_b = float(bundle["a_b"])
    a_c = float(bundle["a_c"])
    cal_suite = bundle["cal_suite"]
    sp_archive = bundle["static_prior_archive"]

    inst = instantiate_phase1a_instance(spec)
    ctx = build_structured_context(inst)
    l1_stats = l1.predict_marginal_stats(ctx)

    slice_id = str(unit["slice_id"])
    m_src = int(unit["M_src"])
    m_cal = int(unit["M_cal"])
    seed = int(spec["seed"])
    t_unit0 = time.perf_counter()

    # ------------------------------------------------------------------
    # A. Stalactite Geometry, Set Retention & Fixed-N rho_hat
    # ------------------------------------------------------------------
    cut_modes_spec: List[Tuple[str, float, str]] = [
        (
            "pool_only",
            parse_safe_float(cal_suite["pool_only"]["split_conformal"]["q_hat"]),
            ValidityKind.FINITE_SAMPLE.value,
        ),
        (
            "quantile_adaptive_hybrid",
            parse_safe_float(cal_suite["quantile_adaptive_hybrid"]["split_conformal"]["q_hat"]),
            ValidityKind.FINITE_SAMPLE.value,
        ),
        (
            "uniform_hybrid",
            parse_safe_float(cal_suite["uniform_hybrid"]["split_conformal"]["q_hat"]),
            ValidityKind.FINITE_SAMPLE.value,
        ),
    ]
    if m_cal < 20 and cal_suite["quantile_adaptive_hybrid"].get("eb_small_m") is not None:
        cut_modes_spec.append(
            (
                "eb_small_m",
                parse_safe_float(cal_suite["quantile_adaptive_hybrid"]["eb_small_m"]["q_hat"]),
                ValidityKind.MODEL_BASED.value,
            )
        )

    n_mass = 64 if args.smoke else (1024 if m_src == 120 else 256)
    cut_domains: Dict[str, MixedBoxCutDomain] = {}
    cut_q_hats: Dict[str, float] = {}
    cut_validities: Dict[str, str] = {}
    stalactite_audit: Dict[str, Any] = {}
    pool_obj_cache: Dict[bytes, float] = {}

    def _make_base_draw_fn(model_obj: Any) -> Callable[[int, np.random.Generator], np.ndarray]:
        def _draw(n_s: int, r: np.random.Generator) -> np.ndarray:
            return model_obj.sample(ctx, n=n_s, rng=r, cut_domain=None, mode="base").samples

        return _draw

    c_idx = ctx.cont_indices
    for cm_name, q_val, v_kind in cut_modes_spec:
        cd = MixedBoxCutDomain(
            context=ctx,
            q_hat=q_val,
            q_prob_bin=l1_stats["bin_prob"],
            mu_cont=l1_stats["cont_mean"],
            sigma_cont=l1_stats["cont_std"],
            a_b=a_b,
            a_c=a_c,
            empty_binary_fallback="monotone_nearest_union",
        )
        cut_domains[cm_name] = cd
        cut_q_hats[cm_name] = q_val
        cut_validities[cm_name] = v_kind

        vf = cd.log_volume_and_fixing()
        ctx_span = np.maximum(cd.ctx_ub[c_idx] - cd.ctx_lb[c_idx], 1e-12)
        cut_span = np.maximum(cd.ub_cut[c_idx] - cd.lb_cut[c_idx], 0.0)
        cont_width_ratio_mean = float(np.mean(cut_span / ctx_span)) if c_idx.size > 0 else 1.0
        touch_lb = cd.lb_cut[c_idx] <= cd.ctx_lb[c_idx] + 1e-9
        touch_ub = cd.ub_cut[c_idx] >= cd.ctx_ub[c_idx] - 1e-9
        cont_boundary_touch_fraction = (
            float(np.mean(touch_lb | touch_ub)) if c_idx.size > 0 else 0.0
        )

        cold_opt_in_r = (
            bool(cd.contains(cold_truth.primal_solution, tol=1e-6))
            if cold_truth.primal_solution is not None
            else False
        )
        any_pool_k2_in_r = _check_any_pool_k2pct_in_r(
            inst, cd, cold_truth, cold_pool, l_ref, pool_obj_cache
        )

        active_finite = math.isfinite(q_val) and not cd.fell_back_to_full_domain
        rho_by_model: Dict[str, Any] = {}
        for mk, mobj in models_map.items():
            if active_finite:
                rng_m = make_rng(
                    _deterministic_seed("rho_mass", seed, slice_id, m_src, cm_name, mk)
                )
                rm = estimate_region_mass(_make_base_draw_fn(mobj), cd, n_samples=n_mass, rng=rng_m)
                rho_by_model[mk] = {
                    "active_finite_cut": True,
                    "rho_hat": json_safe_float(rm["rho_hat"]),
                    "n_samples": int(rm["n_samples"]),
                    "accepted_n": int(rm["accepted_n"]),
                }
            else:
                rho_by_model[mk] = {
                    "active_finite_cut": False,
                    "rho_hat": 1.0,
                    "n_samples": 0,
                    "accepted_n": 0,
                }

        stalactite_audit[cm_name] = {
            "validity_kind": v_kind,
            "q_hat": json_safe_float(q_val),
            "q_b": json_safe_float(cd.q_b),
            "q_c": json_safe_float(cd.q_c),
            "domain_signature_hash": compute_domain_signature_hash(cd),
            "active_finite_cut": bool(active_finite),
            "binary_fixing_fraction": json_safe_float(vf["binary_fixing_fraction"]),
            "n_fixed_binaries": int(round(vf["n_fixed_binaries"])),
            "n_empty_binaries": int(round(vf["n_empty_binaries"])),
            "log_volume_ratio": json_safe_float(vf["log_volume_ratio"]),
            "volume_ratio": json_safe_float(vf["volume_ratio"]),
            "cont_width_ratio_mean": json_safe_float(cont_width_ratio_mean),
            "cont_boundary_touch_fraction": json_safe_float(cont_boundary_touch_fraction),
            "cold_opt_in_R": cold_opt_in_r,
            "any_pool_K2pct_in_R": any_pool_k2_in_r,
            "fixed_n_rho_hat": rho_by_model,
        }

    # Audit cut domain for Gen-Only stage-2 in_R hit rate
    audit_cut_domain = cut_domains["quantile_adaptive_hybrid"]
    arms: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # B. True Shared CRN Proposal Streams + Gen-Only-{L1, L2A, L2N} (P1-1)
    # ------------------------------------------------------------------
    proposal_streams: Dict[str, SharedCRNProposalStream] = {
        mk: SharedCRNProposalStream(
            mobj,
            ctx,
            target_id=str(unit["instance_id"]),
            model_id=mk,
            replicate=0,
        )
        for mk, mobj in models_map.items()
    }
    gen_cache: Dict[str, Dict[str, Any]] = {}
    for mk, mobj in models_map.items():
        sr = proposal_streams[mk].consume_base(n=k_samples, batch_size=k_samples)

        ledger = CostBreakdown(wall_sec=float(sr.wall_sec), generation_sec=float(sr.wall_sec))
        elapsed_cum = float(sr.wall_sec)
        repaired_ys: List[np.ndarray] = []
        repair_secs: List[float] = []
        best_x: Optional[np.ndarray] = None
        best_obj = math.inf
        t_k_2pct = math.inf
        n_feas = 0
        n_in_r = 0
        n_k5 = 0
        n_k2 = 0

        for row in sr.samples:
            rep = repair_candidate(ctx, row, budget=1.0)
            ledger.repair_sec += float(rep.wall_sec)
            ledger.wall_sec += float(rep.wall_sec)
            elapsed_cum += float(rep.wall_sec)
            repair_secs.append(float(rep.wall_sec))
            repaired_ys.append(np.round(rep.solution[: inst.n_fac]).copy())

            ver = verify_first_stage_lp_recourse(inst, rep.solution)
            ledger.add(ver.cost_ledger)
            elapsed_cum += float(ver.cost_ledger.wall_sec)

            if ver.decision == VerificationDecision.VERIFIED_FEASIBLE:
                n_feas += 1
                obj = float(ver.objective_interval[1])
                if obj < best_obj:
                    best_obj = obj
                    best_x = rep.solution.copy()
                if audit_cut_domain.contains(rep.solution, tol=1e-6):
                    n_in_r += 1
                if math.isfinite(k5_thresh) and obj <= k5_thresh + 1e-9:
                    n_k5 += 1
                if math.isfinite(k2_thresh) and obj <= k2_thresh + 1e-9:
                    n_k2 += 1
                    if not math.isfinite(t_k_2pct):
                        t_k_2pct = elapsed_cum

        eff_cost = float(
            sr.metadata.get(
                "effective_cost_per_returned_sample",
                float(sr.wall_sec) / float(max(1, k_samples)),
            )
        )
        prop_ids = list(sr.metadata.get("proposal_ids", []))
        raw_hashes = list(sr.metadata.get("raw_candidate_hashes", []))
        gen_cache[mk] = {
            "best_x": best_x,
            "best_obj": best_obj,
            "T_K_2pct": t_k_2pct,
            "total_wall_sec": float(ledger.wall_sec),
            "generation_sec": float(sr.wall_sec),
            "repair_secs": repair_secs,
            "repaired_ys": repaired_ys,
            "proposal_ids": prop_ids,
            "raw_candidate_hashes": raw_hashes,
            "ledger": ledger,
        }
        arms[f"Gen-Only-{mk}"] = {
            "validity_kind": ValidityKind.DETERMINISTIC.value,
            "is_restricted_domain": False,
            "raw_sampling_semantics": sr.sampling_semantics.value,
            "sampling_semantics": SamplingSemantics.REPAIRED_PUSHFORWARD.value,
            "effective_cost_per_returned_sample": json_safe_float(eff_cost),
            "end_to_end_cost_per_sample": json_safe_float(float(ledger.wall_sec) / float(k_samples)),
            "k_samples": k_samples,
            "proposal_ids": prop_ids,
            "raw_candidate_hashes": raw_hashes,
            "feasible_rate": json_safe_float(n_feas / float(k_samples)),
            "in_R_rate": json_safe_float(n_in_r / float(k_samples)),
            "in_K_0p05_rate": json_safe_float(n_k5 / float(k_samples)),
            "in_K_0p02_rate": json_safe_float(n_k2 / float(k_samples)),
            "hit_K_2pct": bool(math.isfinite(t_k_2pct)),
            "best_obj": json_safe_float(best_obj),
            "primal_value": json_safe_float(best_obj),
            "returned_subject_hash": exact_vector_hash(best_x),
            "rel_gap_to_L_ref": json_safe_float(_rel_gap_to_l_ref(best_obj, l_ref)),
            "T_K_2pct": json_safe_float(t_k_2pct),
            "total_wall_sec": json_safe_float(ledger.wall_sec),
            "cost_breakdown": _cost_to_dict(ledger),
        }

    # ------------------------------------------------------------------
    # C. GPT-6 Pro §5.2 Gen-Only-LPComp-{L1, L2A, L2N}
    # ------------------------------------------------------------------
    run_lpcomp = (
        (slice_id in ("ID_primary", "ID_mixed"))
        if args.smoke
        else (
            (slice_id == "ID_primary" and m_src in (20, 50, 120))
            or (slice_id == "ID_mixed" and m_src == 50)
        )
    )
    lpcomp_cache: Dict[str, Dict[str, Any]] = {}
    if run_lpcomp:
        arm_tl_lp = float(args.time_limit)
        for mk in ("L1", "L2A", "L2N"):
            t_lp_arm0 = time.perf_counter()
            gc = gen_cache[mk]
            gen_sec_acc = float(gc["generation_sec"])
            rem_start_lp = max(0.0, arm_tl_lp - gen_sec_acc)
            lp_deadline_mono = t_lp_arm0 + rem_start_lp
            ledger_lp = CostBreakdown(
                wall_sec=gen_sec_acc,
                generation_sec=gen_sec_acc,
            )
            elapsed_cum = gen_sec_acc
            y_cache: Dict[bytes, Dict[str, Any]] = {}
            best_x_lp: Optional[np.ndarray] = None
            best_obj_lp = math.inf
            t_k2_lp = math.inf
            n_k5_lp = 0
            n_k2_lp = 0

            for y_k, r_sec in zip(gc["repaired_ys"], gc["repair_secs"]):
                rem_lp = min(arm_tl_lp - elapsed_cum, lp_deadline_mono - time.perf_counter())
                if rem_lp <= 0.005:
                    break
                ledger_lp.repair_sec += r_sec
                ledger_lp.wall_sec += r_sec
                elapsed_cum += r_sec

                y_key = np.round(y_k).astype(np.int8).tobytes()
                if y_key not in y_cache:
                    rem_lp = min(arm_tl_lp - elapsed_cum, lp_deadline_mono - time.perf_counter())
                    if rem_lp <= 0.005:
                        break
                    comp = solve_fixed_y_lp_completion(
                        inst,
                        y_k,
                        time_limit=rem_lp,
                        deadline_monotonic=lp_deadline_mono,
                    )
                    c_led: CostBreakdown = comp["cost_ledger"]
                    if c_led.verification_sec != 0.0:
                        raise AssertionError(
                            "§5.2 billing invariant violated: LPComp billed verification_sec!"
                        )
                    ledger_lp.add(c_led)
                    elapsed_cum += float(comp["wall_sec"])
                    y_cache[y_key] = comp
                else:
                    comp = y_cache[y_key]

                if (
                    comp["status_ok"]
                    and comp["solution"] is not None
                    and elapsed_cum <= arm_tl_lp + 1e-9
                ):
                    obj_lp = float(comp["objective"])
                    if obj_lp < best_obj_lp:
                        best_obj_lp = obj_lp
                        best_x_lp = np.asarray(comp["solution"], dtype=np.float64).copy()
                    if math.isfinite(k5_thresh) and obj_lp <= k5_thresh + 1e-9:
                        n_k5_lp += 1
                    if math.isfinite(k2_thresh) and obj_lp <= k2_thresh + 1e-9:
                        n_k2_lp += 1
                        if not math.isfinite(t_k2_lp):
                            t_k2_lp = elapsed_cum

            obs_wall_lp = time.perf_counter() - t_lp_arm0
            gen_best = float(gc["best_obj"])
            obj_improv = (
                (gen_best - best_obj_lp)
                if (math.isfinite(gen_best) and math.isfinite(best_obj_lp))
                else 0.0
            )
            lpcomp_cache[mk] = {
                "best_x": best_x_lp,
                "best_obj": best_obj_lp,
                "T_K_2pct": t_k2_lp,
                "total_wall_sec": float(ledger_lp.wall_sec),
                "observed_wall_sec": float(obs_wall_lp),
                "accounted_standalone_sec": float(ledger_lp.wall_sec),
                "ledger": ledger_lp,
            }
            arms[f"Gen-Only-LPComp-{mk}"] = {
                "validity_kind": ValidityKind.DETERMINISTIC.value,
                "is_restricted_domain": False,
                "sampling_semantics": SamplingSemantics.REPAIRED_PUSHFORWARD.value,
                "k_samples": k_samples,
                "n_unique_y": int(len(y_cache)),
                "best_obj": json_safe_float(best_obj_lp),
                "primal_value": json_safe_float(best_obj_lp),
                "rel_gap_to_L_ref": json_safe_float(_rel_gap_to_l_ref(best_obj_lp, l_ref)),
                "in_K_0p05_rate": json_safe_float(n_k5_lp / float(k_samples)),
                "in_K_0p02_rate": json_safe_float(n_k2_lp / float(k_samples)),
                "hit_K_2pct": bool(math.isfinite(t_k2_lp)),
                "T_K_2pct": json_safe_float(t_k2_lp),
                "lpcomp_subsolve_sec": json_safe_float(ledger_lp.subsolve_sec),
                "verification_sec": json_safe_float(ledger_lp.verification_sec),
                "total_wall_sec": json_safe_float(ledger_lp.wall_sec),
                "observed_wall_sec": json_safe_float(obs_wall_lp),
                "accounted_standalone_sec": json_safe_float(ledger_lp.wall_sec),
                "obj_improvement_vs_gen_only": json_safe_float(obj_improv),
                "rel_obj_improvement_vs_gen_only": json_safe_float(
                    obj_improv / max(abs(gen_best), 1e-12) if math.isfinite(gen_best) else 0.0
                ),
                "cost_breakdown": _cost_to_dict(ledger_lp),
            }

    # ------------------------------------------------------------------
    # D. Target-Only (Copy Stage-1 cold record — zero duplicate solve!)
    # ------------------------------------------------------------------
    cold_tk2 = parse_safe_float(cold_s1["T_K_2pct"])
    arms["Target-Only"] = {
        "validity_kind": ValidityKind.DETERMINISTIC.value,
        "is_restricted_domain": False,
        "status": str(cold_truth.status),
        "primal_value": json_safe_float(u_ref),
        "dual_bound": json_safe_float(l_ref),
        "mip_gap": json_safe_float(cold_truth.mip_gap),
        "rel_gap_to_L_ref": json_safe_float(_rel_gap_to_l_ref(u_ref, l_ref)),
        "hit_K_2pct": bool(math.isfinite(cold_tk2)),
        "total_wall_sec": cold_s1["total_wall_sec"],
        "solver_run_sec": cold_s1["solver_run_sec"],
        "T_first_incumbent": cold_s1["T_first_incumbent"],
        "T_K_2pct": cold_s1["T_K_2pct"],
        "H_2pct_U_ref": cold_s1["H_2pct_U_ref"],
        "T_cert_2pct": cold_s1["T_cert_2pct"],
        "T_gap_2pct": cold_s1["T_gap_2pct"],
        "mip_node_count": cold_nodes,
        "root_bound_gap_to_final_incumbent": cold_s1["root_bound_gap_to_final_incumbent"],
        "cost_breakdown": _cost_to_dict(
            CostBreakdown(
                oracle_calls=1,
                wall_sec=parse_safe_float(cold_s1["total_wall_sec"]),
                subsolve_sec=parse_safe_float(cold_s1["total_wall_sec"]),
            )
        ),
    }

    # ------------------------------------------------------------------
    # E. Static-Prior (Nearest standardized training context -> canonical transfer -> warmstart)
    # ------------------------------------------------------------------
    run_static_prior = (
        True
        if args.smoke
        else (
            (slice_id == "ID_primary" and m_src in (20, 120))
            or (slice_id == "OOD_demand_1p25x" and m_src == 120)
            or (slice_id == "ID_mixed" and m_src == 50)
        )
    )
    if run_static_prior:
        t_ret0 = time.perf_counter()
        phi_tgt = extract_invariant_context_features(ctx)
        phi_tgt_norm = (phi_tgt - sp_archive["train_phi_mean"]) / sp_archive["train_phi_std"]
        dists = np.linalg.norm(sp_archive["train_phi_norm"] - phi_tgt_norm[None, :], axis=1)
        nn_idx = int(np.argmin(dists))
        z_nn = sp_archive["train_z_canon"][nn_idx]
        x_nn_raw = decode_solution(ctx, z_nn, rng=make_rng(0))
        retrieval_sec = time.perf_counter() - t_ret0

        rep_nn = repair_candidate(ctx, x_nn_raw, budget=1.0)
        ver_nn = verify_first_stage_lp_recourse(inst, rep_nn.solution)
        pre_led_sp = CostBreakdown(
            wall_sec=retrieval_sec + float(rep_nn.wall_sec),
            generation_sec=retrieval_sec,
            repair_sec=float(rep_nn.wall_sec),
        )
        pre_led_sp.add(ver_nn.cost_ledger)
        pre_sec_sp = float(pre_led_sp.wall_sec)
        pre_obj_sp = (
            float(ver_nn.objective_interval[1])
            if ver_nn.decision == VerificationDecision.VERIFIED_FEASIBLE
            else math.inf
        )
        pre_tk2_sp = (
            pre_sec_sp
            if (math.isfinite(pre_obj_sp) and math.isfinite(k2_thresh) and pre_obj_sp <= k2_thresh + 1e-9)
            else math.inf
        )
        sp_arm = _run_fulldom_warmstart_arm(
            inst=inst,
            warmstart_x=rep_nn.solution,
            pre_solve_ledger=pre_led_sp,
            pre_solve_total_sec=pre_sec_sp,
            pre_solve_t_k_2pct=pre_tk2_sp,
            pre_solve_best_obj=pre_obj_sp,
            cold_truth=cold_truth,
            cold_nodes=cold_nodes,
            l_ref=l_ref,
            time_limit=float(args.time_limit),
            mip_rel_gap=float(args.mip_rel_gap),
            seed=seed,
        )
        sp_arm["nearest_train_instance_id"] = str(sp_archive["train_instance_ids"][nn_idx])
        sp_arm["nearest_train_l2_dist"] = json_safe_float(float(dists[nn_idx]))
        sp_arm["retrieval_sec"] = json_safe_float(retrieval_sec)
        arms["Static-Prior"] = sp_arm

    # ------------------------------------------------------------------
    # F. Cut-Only-{Pool, AdaptiveHybrid, UniformHybrid, EB}
    # ------------------------------------------------------------------
    arms["Cut-Only-Pool"] = _run_cut_only_arm(
        inst=inst,
        cut_domain=cut_domains["pool_only"],
        q_hat=cut_q_hats["pool_only"],
        validity_kind=cut_validities["pool_only"],
        cold_s1=cold_s1,
        cold_truth=cold_truth,
        l_ref=l_ref,
        time_limit=float(args.time_limit),
        mip_rel_gap=float(args.mip_rel_gap),
        seed=seed,
    )
    arms["Cut-Only-AdaptiveHybrid"] = _run_cut_only_arm(
        inst=inst,
        cut_domain=cut_domains["quantile_adaptive_hybrid"],
        q_hat=cut_q_hats["quantile_adaptive_hybrid"],
        validity_kind=cut_validities["quantile_adaptive_hybrid"],
        cold_s1=cold_s1,
        cold_truth=cold_truth,
        l_ref=l_ref,
        time_limit=float(args.time_limit),
        mip_rel_gap=float(args.mip_rel_gap),
        seed=seed,
    )
    run_unif_cut = (
        (slice_id == "ID_primary" and m_src == SMOKE_PRIMARY_M_GRID[-1])
        if args.smoke
        else (slice_id == "ID_primary" and m_src == 120)
    )
    if run_unif_cut:
        arms["Cut-Only-UniformHybrid"] = _run_cut_only_arm(
            inst=inst,
            cut_domain=cut_domains["uniform_hybrid"],
            q_hat=cut_q_hats["uniform_hybrid"],
            validity_kind=cut_validities["uniform_hybrid"],
            cold_s1=cold_s1,
            cold_truth=cold_truth,
            l_ref=l_ref,
            time_limit=float(args.time_limit),
            mip_rel_gap=float(args.mip_rel_gap),
            seed=seed,
        )
    if "eb_small_m" in cut_domains:
        arms["Cut-Only-EB"] = _run_cut_only_arm(
            inst=inst,
            cut_domain=cut_domains["eb_small_m"],
            q_hat=cut_q_hats["eb_small_m"],
            validity_kind=ValidityKind.MODEL_BASED.value,
            cold_s1=cold_s1,
            cold_truth=cold_truth,
            l_ref=l_ref,
            time_limit=float(args.time_limit),
            mip_rel_gap=float(args.mip_rel_gap),
            seed=seed,
        )

    # ------------------------------------------------------------------
    # G. FullDom-WarmStart-{L1, L2A, L2N} + FullDom-WarmStart-LPComp-L1
    # ------------------------------------------------------------------
    run_fulldom_ws = (
        True
        if args.smoke
        else (
            (slice_id == "ID_primary" and m_src in (20, 120))
            or (slice_id == "OOD_demand_1p25x" and m_src == 120)
            or (slice_id == "ID_mixed" and m_src == 50)
        )
    )
    if run_fulldom_ws:
        for mk in ("L1", "L2A", "L2N"):
            gc = gen_cache[mk]
            arms[f"FullDom-WarmStart-{mk}"] = _run_fulldom_warmstart_arm(
                inst=inst,
                warmstart_x=gc["best_x"],
                pre_solve_ledger=gc["ledger"],
                pre_solve_total_sec=gc["total_wall_sec"],
                pre_solve_t_k_2pct=gc["T_K_2pct"],
                pre_solve_best_obj=gc["best_obj"],
                cold_truth=cold_truth,
                cold_nodes=cold_nodes,
                l_ref=l_ref,
                time_limit=float(args.time_limit),
                mip_rel_gap=float(args.mip_rel_gap),
                seed=seed,
                proposal_ids=gc["proposal_ids"],
                raw_candidate_hashes=gc["raw_candidate_hashes"],
            )

    run_fulldom_lpcomp_l1 = (
        (
            (slice_id == "ID_primary" and m_src == SMOKE_PRIMARY_M_GRID[-1])
            or (slice_id == "ID_mixed" and m_src == SMOKE_MIXED_M_SRC)
        )
        if args.smoke
        else (
            (slice_id == "ID_primary" and m_src == 120)
            or (slice_id == "ID_mixed" and m_src == 50)
        )
    )
    if run_fulldom_lpcomp_l1 and "L1" in lpcomp_cache:
        lc = lpcomp_cache["L1"]
        arms["FullDom-WarmStart-LPComp-L1"] = _run_fulldom_warmstart_arm(
            inst=inst,
            warmstart_x=lc["best_x"],
            pre_solve_ledger=lc["ledger"],
            pre_solve_total_sec=lc["total_wall_sec"],
            pre_solve_t_k_2pct=lc["T_K_2pct"],
            pre_solve_best_obj=lc["best_obj"],
            cold_truth=cold_truth,
            cold_nodes=cold_nodes,
            l_ref=l_ref,
            time_limit=float(args.time_limit),
            mip_rel_gap=float(args.mip_rel_gap),
            seed=seed,
            proposal_ids=gen_cache["L1"]["proposal_ids"],
            raw_candidate_hashes=gen_cache["L1"]["raw_candidate_hashes"],
        )

    # ------------------------------------------------------------------
    # H. Bi-Pruner-{L1, L2A, L2N} (+ -Pool & -UniformHybrid for N_BE^W)
    # ------------------------------------------------------------------
    run_bi_pruner = (
        True
        if args.smoke
        else (
            (slice_id == "ID_primary" and m_src in (20, 50, 120))
            or (slice_id == "OOD_demand_1p25x" and m_src in (50, 120))
            or (slice_id == "ID_mixed" and m_src == 50)
        )
    )
    if run_bi_pruner:
        for mk, mobj in models_map.items():
            rng_bp = make_rng(_deterministic_seed("gen_only_crn", seed, mk))
            arms[f"Bi-Pruner-{mk}"] = _run_bi_pruner_arm(
                inst=inst,
                ctx=ctx,
                model_obj=mobj,
                cut_domain=cut_domains["quantile_adaptive_hybrid"],
                q_hat=cut_q_hats["quantile_adaptive_hybrid"],
                validity_kind=cut_validities["quantile_adaptive_hybrid"],
                k_samples=k_samples,
                rng=rng_bp,
                cold_truth=cold_truth,
                cold_nodes=cold_nodes,
                l_ref=l_ref,
                time_limit=float(args.time_limit),
                mip_rel_gap=float(args.mip_rel_gap),
                seed=seed,
                proposal_stream=proposal_streams[mk],
            )

    run_witness_be_arms = (
        (slice_id == "ID_primary" and m_src == SMOKE_PRIMARY_M_GRID[-1])
        if args.smoke
        else (slice_id == "ID_primary" and m_src == 120)
    )
    if run_witness_be_arms:
        for mk, mobj in models_map.items():
            rng_bpp = make_rng(_deterministic_seed("gen_only_crn", seed, mk))
            arms[f"Bi-Pruner-{mk}-Pool"] = _run_bi_pruner_arm(
                inst=inst,
                ctx=ctx,
                model_obj=mobj,
                cut_domain=cut_domains["pool_only"],
                q_hat=cut_q_hats["pool_only"],
                validity_kind=cut_validities["pool_only"],
                k_samples=k_samples,
                rng=rng_bpp,
                cold_truth=cold_truth,
                cold_nodes=cold_nodes,
                l_ref=l_ref,
                time_limit=float(args.time_limit),
                mip_rel_gap=float(args.mip_rel_gap),
                seed=seed,
                proposal_stream=proposal_streams[mk],
            )
        rng_bpu = make_rng(_deterministic_seed("gen_only_crn", seed, "L1"))
        arms["Bi-Pruner-L1-UniformHybrid"] = _run_bi_pruner_arm(
            inst=inst,
            ctx=ctx,
            model_obj=l1,
            cut_domain=cut_domains["uniform_hybrid"],
            q_hat=cut_q_hats["uniform_hybrid"],
            validity_kind=cut_validities["uniform_hybrid"],
            k_samples=k_samples,
            rng=rng_bpu,
            cold_truth=cold_truth,
            cold_nodes=cold_nodes,
            l_ref=l_ref,
            time_limit=float(args.time_limit),
            mip_rel_gap=float(args.mip_rel_gap),
            seed=seed,
            proposal_stream=proposal_streams["L1"],
        )

    gov = build_governance(
        stage="stage3",
        run_id=args.run_id,
        manifest_hash=manifest_hash,
        source_commit=source_commit,
        smoke=args.smoke,
        spec_params=_stage3_spec_params(
            unit,
            time_limit=float(args.time_limit),
            mip_rel_gap=float(args.mip_rel_gap),
            delta_cut=eff_delta,
            beta_cal=float(args.beta_cal),
            k_samples=k_samples,
        ),
    )

    payload = {
        "unit": unit,
        "node": socket.gethostname().split(".")[0],
        "run_governance": gov,
        "ex_post_reference": {
            "L_ref": json_safe_float(l_ref),
            "U_ref": json_safe_float(u_ref),
            "K_2pct_threshold": json_safe_float(k2_thresh),
            "K_5pct_threshold": json_safe_float(k5_thresh),
        },
        "stalactite_audit": stalactite_audit,
        "arms": arms,
        "unit_wall_sec": json_safe_float(time.perf_counter() - t_unit0),
        "peak_rss_mb": json_safe_float(_peak_rss_mb()),
    }
    write_json_atomic(Path(args.out_path), payload)

    print(
        json.dumps(
            {
                "stage": "stage3-single",
                "unit_index": unit_idx,
                "cell_key": unit["cell_key"],
                "instance_id": unit["instance_id"],
                "n_arms": len(arms),
                "unit_wall_sec": payload["unit_wall_sec"],
                "peak_rss_mb": payload["peak_rss_mb"],
            }
        ),
        flush=True,
    )
    return 0


def cmd_stage3_shard(args: argparse.Namespace) -> int:
    node = socket.gethostname().split(".")[0]
    if not (args.smoke or args.allow_non_cluster_smoke) and node not in ALLOWED_CLUSTER_NODES:
        raise RuntimeError(
            f"Phase 1A Track A Stage-3 shards MUST run on node001-node006, got {node}"
        )

    manifest = build_manifest(smoke=args.smoke)
    manifest_hash = compute_manifest_hash(manifest)
    source_commit = resolve_source_commit(args.source_commit)
    units = build_stage3_units(manifest, smoke=args.smoke)
    eff_delta = effective_delta_cut(args.delta_cut, args.smoke)

    start = int(args.start)
    end = len(units) if int(args.end) < 0 else int(args.end)
    if not (0 <= start < end <= len(units)):
        raise ValueError(f"Invalid stage3 shard range [{start}, {end}) for {len(units)} units")

    eff_workers = max(1, min(int(args.workers), MAX_WORKERS_PER_NODE, end - start))
    work_dir = Path(args.work_dir).resolve()
    raw_dir = work_dir / "stage3_raw"
    logs_dir = work_dir / "stage3_logs"
    shards_dir = work_dir / "shards"
    for d in (raw_dir, logs_dir, shards_dir):
        d.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    completed: List[int] = []
    skipped: List[int] = []
    pending: List[int] = []
    failures: List[Dict[str, Any]] = []
    total_items = end - start

    for idx in range(start, end):
        out_file = raw_dir / f"unit_{idx:03d}.json"
        if out_file.exists():
            exp_gov = build_governance(
                stage="stage3",
                run_id=args.run_id,
                manifest_hash=manifest_hash,
                source_commit=source_commit,
                smoke=args.smoke,
                spec_params=_stage3_spec_params(
                    units[idx],
                    time_limit=float(args.time_limit),
                    mip_rel_gap=float(args.mip_rel_gap),
                    delta_cut=eff_delta,
                    beta_cal=float(args.beta_cal),
                    k_samples=int(args.k_samples),
                ),
            )
            saved = json.loads(out_file.read_text(encoding="utf-8"))
            verify_governance(saved, exp_gov, f"stage3-resume unit_{idx:03d}")
            skipped.append(idx)
            completed.append(idx)
        else:
            pending.append(idx)

    print(
        "SCHEDULEURM_PROGRESS "
        + json.dumps(
            {
                "current": len(completed),
                "total": total_items,
                "unit": "stage3_unit",
                "elapsed_seconds": round(time.monotonic() - t0, 3),
            }
        ),
        flush=True,
    )

    child_env = os.environ.copy()
    child_env["OMP_NUM_THREADS"] = "1"
    child_env["MKL_NUM_THREADS"] = "1"
    child_env["OPENBLAS_NUM_THREADS"] = "1"
    child_env["NUMEXPR_NUM_THREADS"] = "1"
    child_env["CUDA_VISIBLE_DEVICES"] = ""
    child_env["PYTHONPATH"] = str(REPO_ROOT)
    child_env["BMP_SOURCE_COMMIT"] = source_commit

    def _run_one(idx: int) -> Tuple[int, int, str]:
        out_file = raw_dir / f"unit_{idx:03d}.json"
        log_file = logs_dir / f"unit_{idx:03d}.log"
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "stage3-single",
            "--run-id",
            str(args.run_id),
            "--source-commit",
            str(source_commit),
            "--unit-index",
            str(idx),
            "--work-dir",
            str(work_dir),
            "--out-path",
            str(out_file),
            "--time-limit",
            str(args.time_limit),
            "--mip-rel-gap",
            str(args.mip_rel_gap),
            "--delta-cut",
            str(eff_delta),
            "--beta-cal",
            str(args.beta_cal),
            "--short-mip-time-limit",
            str(args.short_mip_time_limit),
            "--uniform-batch-budget-sec",
            str(args.uniform_batch_budget_sec),
            "--adaptive-batch-budget-sec",
            str(args.adaptive_batch_budget_sec),
            "--k-samples",
            str(args.k_samples),
        ]
        if args.smoke:
            cmd.append("--smoke")
        proc = subprocess.run(cmd, env=child_env, text=True, capture_output=True)
        log_file.write_text(
            f"CMD: {' '.join(cmd)}\nRC: {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}\n",
            encoding="utf-8",
        )
        return idx, proc.returncode, (proc.stderr or proc.stdout)[-800:]

    if pending:
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            futs = {pool.submit(_run_one, idx): idx for idx in pending}
            for fut in as_completed(futs):
                idx, rc, tail = fut.result()
                if rc == 0 and (raw_dir / f"unit_{idx:03d}.json").exists():
                    completed.append(idx)
                    print(
                        "SCHEDULEURM_PROGRESS "
                        + json.dumps(
                            {
                                "current": len(completed),
                                "total": total_items,
                                "unit": "stage3_unit",
                                "elapsed_seconds": round(time.monotonic() - t0, 3),
                            }
                        ),
                        flush=True,
                    )
                else:
                    failures.append({"unit_index": idx, "returncode": rc, "tail": tail})
                    print(
                        f"[stage3 {start}:{end} on {node}] FAILED unit_{idx:03d} rc={rc}: {tail}",
                        file=sys.stderr,
                        flush=True,
                    )

    receipt = {
        "stage": "stage3-shard",
        "status": "complete" if not failures else "failed",
        "run_id": args.run_id,
        "manifest_hash": manifest_hash,
        "source_commit": source_commit,
        "node": node,
        "start": start,
        "end": end,
        "effective_workers": eff_workers,
        "completed_count": len(completed),
        "skipped_existing_count": len(skipped),
        "failures": failures,
        "shard_wall_sec": json_safe_float(time.monotonic() - t0),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json_atomic(shards_dir / f"stage3_shard_{start:03d}_{end:03d}.json", receipt)
    print(json.dumps(receipt), flush=True)
    return 0 if not failures else 1


# ---------------------------------------------------------------------------
# Stage 4: Governance-Verified Aggregation & Break-Even Analysis
# ---------------------------------------------------------------------------

def _stats_with_inf(values: Sequence[float], cap_for_unreached: Optional[float] = None) -> Dict[str, Any]:
    arr = sorted(float(v) for v in values)
    n = len(arr)
    if n == 0:
        return {"count": 0}

    def _ord(p: float) -> float:
        pos = p * (n - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if math.isinf(arr[lo]) or math.isinf(arr[hi]):
            return math.inf
        w = pos - lo
        return arr[lo] * (1.0 - w) + arr[hi] * w

    q25 = _ord(0.25)
    med = _ord(0.50)
    q75 = _ord(0.75)
    iqr = (q75 - q25) if (math.isfinite(q25) and math.isfinite(q75)) else math.inf
    fin = [v for v in arr if math.isfinite(v)]
    out: Dict[str, Any] = {
        "n_fin": len(fin),
        "median": json_safe_float(med),
        "mean": json_safe_float(float(np.mean(fin))) if len(fin) == n else "+inf",
        "q25": json_safe_float(q25),
        "q75": json_safe_float(q75),
        "iqr": json_safe_float(iqr),
    }
    if len(fin) < n:
        out["mean_finite"] = json_safe_float(float(np.mean(fin))) if fin else "+inf"
    if cap_for_unreached is not None:
        capped = [min(v, cap_for_unreached) if math.isfinite(v) else cap_for_unreached for v in arr]
        out["mean_capped"] = json_safe_float(float(np.mean(capped)))
    return out


def _compute_breakeven(
    *,
    c_off: float,
    online_savings: float,
    quality_dominates: bool,
    quality_reason: str = "ok",
) -> Dict[str, Any]:
    if not quality_dominates:
        return {
            "N_BE": "Not dom.",
            "N_BE_exact": "Not dom.",
            "reason": quality_reason,
            "offline_cost_sec": json_safe_float(c_off),
            "online_savings_sec": json_safe_float(online_savings),
            "quality_dominates": False,
        }
    if not math.isfinite(online_savings) or online_savings <= 1e-12:
        return {
            "N_BE": "Not dom.",
            "N_BE_exact": "Not dom.",
            "reason": "non_positive_online_savings",
            "offline_cost_sec": json_safe_float(c_off),
            "online_savings_sec": json_safe_float(online_savings),
            "quality_dominates": True,
        }
    if c_off <= 0.0:
        return {
            "N_BE": 0,
            "N_BE_exact": 0.0,
            "reason": "zero_marginal_offline_cost",
            "offline_cost_sec": json_safe_float(c_off),
            "online_savings_sec": json_safe_float(online_savings),
            "quality_dominates": True,
        }
    exact = c_off / online_savings
    return {
        "N_BE": int(math.ceil(exact)),
        "N_BE_exact": json_safe_float(exact),
        "reason": "dominates",
        "offline_cost_sec": json_safe_float(c_off),
        "online_savings_sec": json_safe_float(online_savings),
        "quality_dominates": True,
    }


def compute_guarded_witness_breakeven(
    *,
    delta_c_w: float,
    raw_online_savings: float,
    quality_dominates: bool,
    quality_reason: str,
    refined_domain_signatures: Sequence[str],
    pool_domain_signatures: Sequence[str],
) -> Dict[str, Any]:
    """Compute P1-2 domain_signature-guarded marginal witness break-even N_BE^W.

    Whenever refined and Pool export identical domain_signature on every target (same
    generator/stream/solver), emits N_BE=None ('+inf') with reason='equivalent_localization'
    and preserves raw wall-clock difference strictly as a noise diagnostic.
    """
    same_len = len(refined_domain_signatures) == len(pool_domain_signatures)
    n_tot = max(len(refined_domain_signatures), len(pool_domain_signatures))
    n_ident = (
        sum(1 for a, b in zip(refined_domain_signatures, pool_domain_signatures) if a == b)
        if same_len
        else 0
    )
    equivalent = bool(same_len and n_tot > 0 and n_ident == n_tot)
    if equivalent:
        return {
            "N_BE": None,
            "N_BE_exact": "+inf",
            "reason": "equivalent_localization",
            "equivalent_localization": True,
            "n_targets_identical_domain_signature": int(n_ident),
            "n_targets_total": int(n_tot),
            "offline_cost_sec": json_safe_float(delta_c_w),
            "raw_online_savings_noise_diagnostic_sec": json_safe_float(raw_online_savings),
            "quality_dominates": bool(quality_dominates),
        }
    be = _compute_breakeven(
        c_off=delta_c_w,
        online_savings=raw_online_savings,
        quality_dominates=quality_dominates,
        quality_reason=quality_reason,
    )
    return {
        **be,
        "equivalent_localization": False,
        "n_targets_identical_domain_signature": int(n_ident),
        "n_targets_total": int(n_tot),
    }


def evaluate_run_certificate_delivery(
    arm_rec: Dict[str, Any],
    *,
    time_limit: float,
    r_cut: float = 0.01,
    r_target: float = 0.02,
    expected_domain_signature: Optional[str] = None,
    global_cert_rel_tol: float = 0.02,
    opt_mip_rel_gap: Optional[float] = None,
) -> Dict[str, Any]:
    """Verify per-run actual certificate delivery (GPT-6 Pro §2 P1-B).

    NEVER trusts configured `mip_rel_gap` or offline K_0.02 hit rate!
    Verifies actual finite compatible (U, L), domain/subject identity, actual bound relation,
    and certificate timestamp <= tau (censoring undelivered runs at tau).
    Allows `status="time_limit"` runs that ALREADY crossed the required bound relation at
    `t_cert <= tau` to count as delivered.
    """
    tau = float(time_limit)
    status = str(arm_rec.get("status", "")).strip().lower()
    is_restricted = bool(arm_rec.get("is_restricted_domain", False))
    bound_scope = str(
        arm_rec.get("bound_scope") or ("restricted_epoch" if is_restricted else "global")
    )
    if bound_scope == "restricted_epoch":
        is_restricted = True

    total_wall = parse_safe_float(arm_rec.get("total_wall_sec", "+inf"))
    obs_wall = parse_safe_float(arm_rec.get("observed_wall_sec", total_wall))

    def _first_present(keys: Sequence[str]) -> Tuple[bool, float]:
        for k in keys:
            if k in arm_rec and arm_rec[k] is not None:
                return True, parse_safe_float(arm_rec[k])
        return False, math.inf

    if is_restricted:
        has_u_key, u_val = _first_present(
            ("achieved_primal_U", "U_R", "solver_primal_value", "primal_value")
        )
        has_l_key, l_val = _first_present(
            ("achieved_dual_L", "L_R", "restricted_dual_bound")
        )
    else:
        has_u_key, u_val = _first_present(
            ("achieved_primal_U", "solver_primal_value", "primal_value")
        )
        has_l_key, l_val = _first_present(("achieved_dual_L", "dual_bound"))
    bounds_present = bool(has_u_key or has_l_key)

    has_valid_bounds = bool(
        has_u_key
        and has_l_key
        and math.isfinite(u_val)
        and math.isfinite(l_val)
        and abs(u_val) < 1e18
        and abs(l_val) < 1e18
        and l_val >= 0.0
        and u_val >= 0.0
        and (u_val + 1e-6 * max(1.0, abs(u_val)) >= l_val)
    )
    if has_valid_bounds:
        computed_gap = (
            0.0
            if (u_val <= 0.0 and l_val <= 0.0)
            else max(0.0, (u_val - l_val) / max(abs(u_val), 1e-12))
        )
        rec_gap = parse_safe_float(arm_rec.get("actual_gap", "+inf"))
        actual_gap = max(computed_gap, rec_gap) if math.isfinite(rec_gap) else computed_gap
    else:
        actual_gap = math.inf

    # Domain & subject match checks
    domain_subject_ok = True
    domain_mismatch_reason: Optional[str] = None
    if status == "infeasible":
        domain_subject_ok = False
        domain_mismatch_reason = "infeasible_status"
    if expected_domain_signature is not None:
        run_sig = arm_rec.get("domain_signature_hash")
        if run_sig is None or str(run_sig) != str(expected_domain_signature):
            domain_subject_ok = False
            domain_mismatch_reason = "domain_signature_mismatch"
    if is_restricted:
        if arm_rec.get("solver_in_R") is False:
            domain_subject_ok = False
            domain_mismatch_reason = "solver_incumbent_outside_R"
        elif arm_rec.get("returned_in_R") is False and arm_rec.get("solver_in_R") is not True:
            domain_subject_ok = False
            domain_mismatch_reason = "returned_subject_outside_R"
        if "solver_subject_hash" in arm_rec and arm_rec["solver_subject_hash"] is None:
            domain_subject_ok = False
            domain_mismatch_reason = "missing_solver_subject_hash"
    if arm_rec.get("domain_subject_ok") is False:
        domain_subject_ok = False
        domain_mismatch_reason = domain_mismatch_reason or "domain_subject_check_failed"
    for res_key in ("feasibility_residual", "integrality_residual"):
        if res_key in arm_rec and arm_rec[res_key] is not None:
            rv = parse_safe_float(arm_rec[res_key])
            if not math.isfinite(rv) or rv > 1e-6:
                domain_subject_ok = False
                domain_mismatch_reason = f"{res_key}_exceeds_tol"

    # 1) Statistical quality certificate evaluation
    rc_f = float(r_cut)
    rt_f = float(r_target)
    if is_restricted:
        stat_spec_ok = bool(math.isfinite(rc_f) and math.isfinite(rt_f) and rc_f >= 0.0 and rt_f >= rc_f)
        stat_ratio = float((1.0 + rt_f) / (1.0 + rc_f)) if stat_spec_ok else -1.0
        stat_gap_threshold = float(1.0 - (1.0 + rc_f) / (1.0 + rt_f)) if stat_spec_ok else -1.0
    else:
        stat_spec_ok = bool(math.isfinite(rt_f) and rt_f >= 0.0)
        stat_ratio = float(1.0 + rt_f) if stat_spec_ok else -1.0
        stat_gap_threshold = float(1.0 - 1.0 / (1.0 + rt_f)) if stat_spec_ok else -1.0

    final_bounds_meet_stat = bool(
        stat_spec_ok
        and has_valid_bounds
        and (u_val <= stat_ratio * l_val + 1e-9)
        and (actual_gap <= stat_gap_threshold + 1e-9)
    )
    t_cross_stat = parse_safe_float(arm_rec.get("t_cert_stat_target", "+inf"))
    if (not math.isfinite(t_cross_stat)) and (not is_restricted) and abs(rt_f - 0.02) <= 1e-12:
        t_cross_stat = parse_safe_float(
            arm_rec.get("t_cert_global_2pct", arm_rec.get("T_cert_2pct", "+inf"))
        )

    explicit_stat_denied = arm_rec.get("delivered_stat_within_deadline") is False
    if explicit_stat_denied:
        delivered_stat = False
        t_cert_stat = math.inf
        stat_cert_time_kind = "undelivered_censored"
        stat_reason = "post_deadline_censored"
    elif not domain_subject_ok:
        delivered_stat = False
        t_cert_stat = math.inf
        stat_cert_time_kind = "undelivered_censored"
        stat_reason = domain_mismatch_reason or "domain_or_subject_mismatch"
    elif not has_valid_bounds:
        delivered_stat = False
        t_cert_stat = math.inf
        stat_cert_time_kind = "undelivered_censored"
        stat_reason = "missing_or_invalid_bounds"
    elif not final_bounds_meet_stat:
        delivered_stat = False
        t_cert_stat = math.inf
        stat_cert_time_kind = "undelivered_censored"
        stat_reason = "actual_gap_exceeds_stat_threshold"
    elif math.isfinite(t_cross_stat):
        if t_cross_stat <= tau + 1e-9:
            delivered_stat = True
            t_cert_stat = float(t_cross_stat)
            stat_cert_time_kind = "exact_crossing"
            stat_reason = "ok"
        else:
            delivered_stat = False
            t_cert_stat = math.inf
            stat_cert_time_kind = "undelivered_censored"
            stat_reason = "certificate_after_deadline"
    elif math.isfinite(total_wall) and total_wall <= tau + 1e-9:
        delivered_stat = True
        t_cert_stat = float(total_wall)
        stat_cert_time_kind = "final_termination_upper_bound"
        stat_reason = "ok"
    else:
        delivered_stat = False
        t_cert_stat = math.inf
        stat_cert_time_kind = "undelivered_censored"
        stat_reason = "certificate_after_deadline"

    t_cert_stat_censored = min(t_cert_stat, tau) if delivered_stat else tau

    # 2) Global 2% certificate & global optimality evaluation
    explicit_g2_denied = arm_rec.get("delivered_global_2pct_within_deadline") is False
    if is_restricted or bound_scope != "global":
        delivered_global_2pct = False
        t_cert_global_2pct = math.inf
        global_cert_time_kind = "not_applicable_restricted"
        global_reason = "restricted_domain_no_global_dual"
        delivered_global_opt = False
        t_cert_global_opt_censored = tau
    else:
        t_cross_g2 = parse_safe_float(
            arm_rec.get("t_cert_global_2pct", arm_rec.get("T_cert_2pct", "+inf"))
        )
        if explicit_g2_denied:
            delivered_global_2pct = False
            t_cert_global_2pct = math.inf
            global_cert_time_kind = "undelivered_censored"
            global_reason = "post_deadline_censored"
        elif bounds_present:
            g2_gap_tol = float(global_cert_rel_tol) / (1.0 + float(global_cert_rel_tol))
            final_meets_g2 = bool(
                has_valid_bounds
                and (u_val <= (1.0 + float(global_cert_rel_tol)) * l_val + 1e-9)
                and (actual_gap <= g2_gap_tol + 1e-9)
            )
            if not domain_subject_ok:
                delivered_global_2pct = False
                t_cert_global_2pct = math.inf
                global_cert_time_kind = "undelivered_censored"
                global_reason = domain_mismatch_reason or "domain_or_subject_mismatch"
            elif not has_valid_bounds:
                delivered_global_2pct = False
                t_cert_global_2pct = math.inf
                global_cert_time_kind = "undelivered_censored"
                global_reason = "missing_or_invalid_global_bounds"
            elif not final_meets_g2:
                delivered_global_2pct = False
                t_cert_global_2pct = math.inf
                global_cert_time_kind = "undelivered_censored"
                global_reason = "actual_global_gap_exceeds_2pct"
            elif math.isfinite(t_cross_g2):
                if t_cross_g2 <= tau + 1e-9:
                    delivered_global_2pct = True
                    t_cert_global_2pct = float(t_cross_g2)
                    global_cert_time_kind = "exact_crossing"
                    global_reason = "ok"
                else:
                    delivered_global_2pct = False
                    t_cert_global_2pct = math.inf
                    global_cert_time_kind = "undelivered_censored"
                    global_reason = "global_certificate_after_deadline"
            elif math.isfinite(total_wall) and total_wall <= tau + 1e-9:
                delivered_global_2pct = True
                t_cert_global_2pct = float(total_wall)
                global_cert_time_kind = "final_termination_upper_bound"
                global_reason = "ok"
            else:
                delivered_global_2pct = False
                t_cert_global_2pct = math.inf
                global_cert_time_kind = "undelivered_censored"
                global_reason = "global_certificate_after_deadline"
        else:
            # P1-B strict contract: NEVER credit global certificate delivery without explicit valid (U, L) bounds!
            delivered_global_2pct = False
            t_cert_global_2pct = math.inf
            global_cert_time_kind = "undelivered_censored"
            global_reason = "missing_explicit_global_bounds"

        # Global optimality delivery (at opt_mip_rel_gap if specified)
        if bounds_present:
            opt_gap_ok = (
                bool(has_valid_bounds and actual_gap <= float(opt_mip_rel_gap) + 1e-9)
                if opt_mip_rel_gap is not None
                else bool(status == "optimal" and has_valid_bounds)
            )
            delivered_global_opt = bool(
                domain_subject_ok
                and (not explicit_g2_denied)
                and opt_gap_ok
                and math.isfinite(total_wall)
                and total_wall <= tau + 1e-9
            )
        else:
            delivered_global_opt = False
        t_cert_global_opt_censored = min(total_wall, tau) if delivered_global_opt else tau

    t_cert_global_2pct_censored = min(t_cert_global_2pct, tau) if delivered_global_2pct else tau

    return {
        "bound_scope": bound_scope,
        "is_restricted_domain": is_restricted,
        "has_valid_bounds": has_valid_bounds,
        "achieved_primal_U": u_val if has_u_key else math.inf,
        "achieved_dual_L": l_val if has_l_key else -math.inf,
        "actual_gap": actual_gap,
        "domain_subject_ok": domain_subject_ok,
        "stat_gap_threshold": stat_gap_threshold,
        "delivered_stat": delivered_stat,
        "t_cert_stat": t_cert_stat,
        "t_cert_stat_censored": t_cert_stat_censored,
        "stat_cert_time_kind": stat_cert_time_kind,
        "stat_reason": stat_reason,
        "delivered_global_2pct": delivered_global_2pct,
        "t_cert_global_2pct": t_cert_global_2pct,
        "t_cert_global_2pct_censored": t_cert_global_2pct_censored,
        "global_cert_time_kind": global_cert_time_kind,
        "global_reason": global_reason,
        "delivered_global_opt": delivered_global_opt,
        "t_cert_global_opt_censored": t_cert_global_opt_censored,
        "observed_wall_sec": obs_wall,
    }


EXCHANGEABLE_ID_SLICE_IDS = frozenset({"ID", "ID_primary", "ID_mixed"})


def resolve_is_exchangeable_id(
    slice_id: str, is_exchangeable_id: Optional[bool] = None
) -> bool:
    """Explicit ID/OOD exchangeability validity contract (Round-6 R5-3).

    Only explicitly declared confirmatory ID slices (`ID`, `ID_primary`, `ID_mixed`) are
    eligible to be `True`. `Spatial_OOD`, `OOD_demand_1p25x`, and ANY unknown slice default
    strictly to `False` and CANNOT be promoted to `True` even via an explicit override.
    Demoting an ID slice via `is_exchangeable_id=False` remains permitted (conservative).
    """
    is_declared_id = str(slice_id) in EXCHANGEABLE_ID_SLICE_IDS
    if is_exchangeable_id is None:
        return is_declared_id
    flag = bool(is_exchangeable_id)
    if flag and not is_declared_id:
        raise ValueError(
            f"Refusing to promote non-declared-ID slice {slice_id!r} to is_exchangeable_id=True; "
            f"only {sorted(EXCHANGEABLE_ID_SLICE_IDS)} may carry exchangeable ID validity."
        )
    return flag


def compute_service_separated_breakeven_for_cell(
    *,
    cell_key: str,
    slice_id: str,
    recs: Sequence[Dict[str, Any]],
    arms_cell: Dict[str, Any],
    s2_rec: Dict[str, Any],
    time_limit: float,
    mip_rel_gap: float,
    delta_cut: float,
    r_cut: float = 0.02,
    r_target: Optional[float] = None,
    is_exchangeable_id: Optional[bool] = None,
) -> Dict[str, Any]:
    """Compute P1-3 & Round-5 P1-B service-separated break-even: N_BE_K, N_BE_R, N_BE_global, N_BE_stat_quality."""
    _ = cell_key
    r_total = (
        float(r_target)
        if r_target is not None
        else compute_combined_stat_quality_gap(r_cut, mip_rel_gap)
    )
    eff_r_target = float(r_total)
    stat_gap_req = required_eps_r_for_stat_quality(eff_r_target, r_cut)
    exchangeability_holds = resolve_is_exchangeable_id(
        slice_id, is_exchangeable_id=is_exchangeable_id
    )

    to_sum = arms_cell["Target-Only"]
    to_evals = [
        evaluate_run_certificate_delivery(
            r["arms"]["Target-Only"],
            time_limit=time_limit,
            r_cut=r_cut,
            r_target=eff_r_target,
            opt_mip_rel_gap=mip_rel_gap,
        )
        for r in recs
    ]
    to_tk2_capped = [
        min(parse_safe_float(r["arms"]["Target-Only"]["T_K_2pct"]), time_limit)
        if math.isfinite(parse_safe_float(r["arms"]["Target-Only"]["T_K_2pct"]))
        else time_limit
        for r in recs
    ]
    to_tcert2_capped = [ev["t_cert_global_2pct_censored"] for ev in to_evals]
    to_opt_censored = [ev["t_cert_global_opt_censored"] for ev in to_evals]
    to_hit_rate = parse_safe_float(to_sum["hit_K_2pct_rate"])
    to_cert2_rate = sum(1 for ev in to_evals if ev["delivered_global_2pct"]) / float(max(1, len(recs)))
    to_opt_rate = sum(1 for ev in to_evals if ev["delivered_global_opt"]) / float(max(1, len(recs)))

    has_cut_adapt = "Cut-Only-AdaptiveHybrid" in arms_cell
    cut_adapt_walls = (
        [parse_safe_float(r["arms"]["Cut-Only-AdaptiveHybrid"]["total_wall_sec"]) for r in recs]
        if has_cut_adapt
        else []
    )
    cut_adapt_sigs = (
        [r["arms"]["Cut-Only-AdaptiveHybrid"].get("domain_signature_hash") for r in recs]
        if has_cut_adapt
        else []
    )
    cut_adapt_hit = (
        parse_safe_float(arms_cell["Cut-Only-AdaptiveHybrid"]["hit_K_2pct_rate"])
        if has_cut_adapt
        else 0.0
    )
    cut_adapt_ret_r = (
        parse_safe_float(arms_cell["Cut-Only-AdaptiveHybrid"].get("K_2pct_retained_in_R_rate", cut_adapt_hit))
        if has_cut_adapt
        else 0.0
    )
    cut_adapt_c_full, cut_adapt_c_excl = (
        _arm_offline_costs("Cut-Only-AdaptiveHybrid", s2_rec) if has_cut_adapt else (0.0, 0.0)
    )

    arm_names = sorted(arms_cell.keys())
    out_by_arm: Dict[str, Any] = {}
    for aname in arm_names:
        if aname == "Target-Only":
            continue
        a_sum = arms_cell[aname]
        c_off_full, c_off_excl = _arm_offline_costs(aname, s2_rec)
        a_walls = [parse_safe_float(r["arms"][aname]["total_wall_sec"]) for r in recs]
        a_tk2_capped = [
            min(parse_safe_float(r["arms"][aname]["T_K_2pct"]), time_limit)
            if math.isfinite(parse_safe_float(r["arms"][aname]["T_K_2pct"]))
            else time_limit
            for r in recs
        ]
        a_hit_rate = parse_safe_float(a_sum["hit_K_2pct_rate"])
        is_rest_rate = parse_safe_float(a_sum["is_restricted_domain_rate"])
        is_gen_only = aname.startswith("Gen-Only-")

        # 1) N_BE_K: same K_0.02 discovery service (capped-mean Y(tau) vs Cold, hit-rate non-inferiority)
        mean_tk2_sav = float(np.mean([t - a for t, a in zip(to_tk2_capped, a_tk2_capped)]))
        k_qual_ok = bool(a_hit_rate >= to_hit_rate - 1e-9)
        k_reason = "ok" if k_qual_ok else "hit_K_2pct_rate_below_cold"
        n_be_k = {
            "service": "K_0.02_discovery",
            "comparator": "Target-Only",
            "hit_K_2pct_rate": a_sum["hit_K_2pct_rate"],
            "comparator_hit_K_2pct_rate": to_sum["hit_K_2pct_rate"],
            "full_archive": _compute_breakeven(
                c_off=c_off_full,
                online_savings=mean_tk2_sav,
                quality_dominates=k_qual_ok,
                quality_reason=k_reason,
            ),
            "excl_archive": _compute_breakeven(
                c_off=c_off_excl,
                online_savings=mean_tk2_sav,
                quality_dominates=k_qual_ok,
                quality_reason=k_reason,
            ),
        }

        # 2) N_BE_R: same restricted-domain solve service (P1-B: MUST require per-target identical domain_signature!)
        if is_gen_only or is_rest_rate == 0.0:
            n_be_r: Dict[str, Any] = {
                "service": "restricted_domain_solve",
                "service_applicable": False,
                "N_BE": None,
                "reason": (
                    "no_milp_solve_service"
                    if is_gen_only
                    else "arm_ran_full_domain_not_restricted_service"
                ),
            }
        elif aname == "Cut-Only-AdaptiveHybrid" or not has_cut_adapt:
            n_be_r = {
                "service": "restricted_domain_solve",
                "service_applicable": True,
                "comparator": "self_baseline_Cut-Only-AdaptiveHybrid",
                "N_BE": None,
                "reason": "restricted_service_baseline_arm",
            }
        else:
            a_sigs = [r["arms"][aname].get("domain_signature_hash") for r in recs]
            n_same_sig = sum(
                1
                for sa, sc in zip(a_sigs, cut_adapt_sigs)
                if sa is not None and sc is not None and str(sa) == str(sc)
            )
            all_same_domain = bool(len(recs) > 0 and n_same_sig == len(recs))
            if not all_same_domain:
                n_be_r = {
                    "service": "restricted_domain_solve",
                    "service_applicable": False,
                    "comparator": "Cut-Only-AdaptiveHybrid",
                    "N_BE": None,
                    "reason": "different_restricted_domains_not_same_R_service",
                    "n_targets_identical_domain_signature": int(n_same_sig),
                    "n_targets_total": int(len(recs)),
                }
            else:
                delta_c_r = max(0.0, c_off_excl - cut_adapt_c_excl)
                r_evals_a = [
                    evaluate_run_certificate_delivery(
                        r["arms"][aname],
                        time_limit=time_limit,
                        r_cut=r_cut,
                        r_target=eff_r_target,
                        expected_domain_signature=r["arms"][aname].get("domain_signature_hash"),
                    )
                    for r in recs
                ]
                r_evals_c = [
                    evaluate_run_certificate_delivery(
                        r["arms"]["Cut-Only-AdaptiveHybrid"],
                        time_limit=time_limit,
                        r_cut=r_cut,
                        r_target=eff_r_target,
                        expected_domain_signature=r["arms"]["Cut-Only-AdaptiveHybrid"].get("domain_signature_hash"),
                    )
                    for r in recs
                ]
                r_deliv_a = sum(1 for e in r_evals_a if e["delivered_stat"]) / float(max(1, len(r_evals_a)))
                r_deliv_c = sum(1 for e in r_evals_c if e["delivered_stat"]) / float(max(1, len(r_evals_c)))
                r_sav = float(
                    np.mean(
                        [
                            ec["t_cert_stat_censored"] - ea["t_cert_stat_censored"]
                            for ea, ec in zip(r_evals_a, r_evals_c)
                        ]
                    )
                )
                a_ret_r = parse_safe_float(a_sum.get("K_2pct_retained_in_R_rate", a_hit_rate))
                r_qual_ok = bool(
                    r_deliv_a > 0.0
                    and r_deliv_a >= r_deliv_c - 1e-9
                    and a_hit_rate >= cut_adapt_hit - 1e-9
                    and a_ret_r >= cut_adapt_ret_r - 1e-9
                )
                r_qual_reason = (
                    "ok"
                    if r_qual_ok
                    else (
                        "restricted_certificate_not_delivered"
                        if r_deliv_a <= 0.0 or r_deliv_a < r_deliv_c - 1e-9
                        else "restricted_quality_below_cut_only"
                    )
                )
                n_be_r = {
                    "service": "restricted_domain_solve",
                    "service_applicable": True,
                    "comparator": "Cut-Only-AdaptiveHybrid",
                    "n_targets_identical_domain_signature": int(n_same_sig),
                    "n_targets_total": int(len(recs)),
                    "restricted_delivery_rate": json_safe_float(r_deliv_a),
                    "comparator_restricted_delivery_rate": json_safe_float(r_deliv_c),
                    "marginal_offline_cost_sec": json_safe_float(delta_c_r),
                    "marginal_over_cut_only": _compute_breakeven(
                        c_off=delta_c_r,
                        online_savings=r_sav,
                        quality_dominates=r_qual_ok,
                        quality_reason=r_qual_reason,
                    ),
                }

        # Per-run certificate delivery audit (P1-B: NEVER trust configured mip_rel_gap!)
        a_evals = [
            evaluate_run_certificate_delivery(
                r["arms"][aname],
                time_limit=time_limit,
                r_cut=r_cut,
                r_target=eff_r_target,
                opt_mip_rel_gap=mip_rel_gap,
            )
            for r in recs
        ]

        # 3) N_BE_global: same global certificate service (P1-B: actual delivered global cert + censoring!)
        has_global_cert = (not is_gen_only) and (is_rest_rate <= 1e-12)
        if not has_global_cert:
            n_be_global: Dict[str, Any] = {
                "service": "global_dual_certificate",
                "service_applicable": False,
                "N_BE": None,
                "reason": (
                    "no_global_dual_certificate_gen_only"
                    if is_gen_only
                    else "no_global_dual_certificate_restricted_domain"
                ),
            }
        else:
            a_tcert2_capped = [ev["t_cert_global_2pct_censored"] for ev in a_evals]
            a_opt_censored = [ev["t_cert_global_opt_censored"] for ev in a_evals]
            a_cert2_rate = sum(1 for ev in a_evals if ev["delivered_global_2pct"]) / float(
                max(1, len(recs))
            )
            a_opt_rate = sum(1 for ev in a_evals if ev["delivered_global_opt"]) / float(
                max(1, len(recs))
            )
            mean_opt_sav = float(np.mean([t - a for t, a in zip(to_opt_censored, a_opt_censored)]))
            mean_cert2_sav = float(np.mean([t - a for t, a in zip(to_tcert2_capped, a_tcert2_capped)]))
            g_qual_ok = bool(a_opt_rate > 0.0 and a_opt_rate >= to_opt_rate - 1e-9)
            g_reason = (
                "ok"
                if g_qual_ok
                else (
                    "no_global_opt_certificate_delivered"
                    if a_opt_rate <= 0.0
                    else "global_opt_delivery_rate_below_cold"
                )
            )
            cert2_qual_ok = bool(a_cert2_rate > 0.0 and a_cert2_rate >= to_cert2_rate - 1e-9)
            cert2_reason = (
                "ok"
                if cert2_qual_ok
                else (
                    "no_global_cert_2pct_delivered"
                    if a_cert2_rate <= 0.0
                    else "global_cert_2pct_rate_below_cold"
                )
            )
            n_be_global = {
                "service": "global_dual_certificate",
                "service_applicable": True,
                "comparator": "Target-Only",
                "global_cert_2pct_delivery_rate": json_safe_float(a_cert2_rate),
                "comparator_global_cert_2pct_delivery_rate": json_safe_float(to_cert2_rate),
                "global_opt_delivery_rate": json_safe_float(a_opt_rate),
                "comparator_global_opt_delivery_rate": json_safe_float(to_opt_rate),
                "global_opt_wall_full_archive": _compute_breakeven(
                    c_off=c_off_full,
                    online_savings=mean_opt_sav,
                    quality_dominates=g_qual_ok,
                    quality_reason=g_reason,
                ),
                "global_opt_wall_excl_archive": _compute_breakeven(
                    c_off=c_off_excl,
                    online_savings=mean_opt_sav,
                    quality_dominates=g_qual_ok,
                    quality_reason=g_reason,
                ),
                "global_cert_2pct_full_archive": _compute_breakeven(
                    c_off=c_off_full,
                    online_savings=mean_cert2_sav,
                    quality_dominates=cert2_qual_ok,
                    quality_reason=cert2_reason,
                ),
            }

        # 4) N_BE_stat_quality: combined statistical global quality gap (P1-B: per-run actual delivery gate!)
        if is_gen_only:
            n_be_stat: Dict[str, Any] = {
                "service": "statistical_global_quality_combined",
                "service_applicable": False,
                "N_BE": None,
                "reason": "no_restricted_solver_certificate",
            }
        else:
            a_stat_times_censored = [ev["t_cert_stat_censored"] for ev in a_evals]
            stat_delivery_rate = sum(1 for ev in a_evals if ev["delivered_stat"]) / float(
                max(1, len(recs))
            )
            sav_vs_cold_cert2 = float(
                np.mean([t - a for t, a in zip(to_tcert2_capped, a_stat_times_censored)])
            )
            sav_vs_cold_opt = float(
                np.mean([t - a for t, a in zip(to_opt_censored, a_stat_times_censored)])
            )
            ret_rate = parse_safe_float(a_sum.get("K_2pct_retained_rate", a_hit_rate))
            val_kind = a_sum.get("validity_kind")
            if not exchangeability_holds:
                stat_qual_ok = False
                stat_reason = "ood_no_exchangeability_coverage_claim"
            elif val_kind == ValidityKind.MODEL_BASED.value or val_kind not in (
                ValidityKind.FINITE_SAMPLE.value,
                ValidityKind.DETERMINISTIC.value,
            ):
                stat_qual_ok = False
                stat_reason = "model_based_not_finite_sample"
            elif stat_delivery_rate <= 0.0:
                stat_qual_ok = False
                stat_reason = "stat_quality_certificate_not_delivered"
            elif stat_delivery_rate < to_cert2_rate - 1e-9:
                stat_qual_ok = False
                stat_reason = "stat_quality_delivery_rate_below_cold"
            elif ret_rate < 1.0 - float(delta_cut) - 1e-9:
                stat_qual_ok = False
                stat_reason = "empirical_retention_below_1_minus_delta_cut"
            else:
                stat_qual_ok = True
                stat_reason = "ok"

            n_be_stat = {
                "service": "statistical_global_quality_combined",
                "service_applicable": exchangeability_holds,
                "r_cut": json_safe_float(r_cut),
                "eps_R": json_safe_float(stat_gap_req),
                "configured_mip_rel_gap": json_safe_float(mip_rel_gap),
                "r_total": json_safe_float(r_total),
                "r_target": json_safe_float(eff_r_target),
                "delta_cut": json_safe_float(delta_cut),
                "validity_kind": val_kind,
                "is_exchangeable_id": exchangeability_holds,
                "exchangeability_holds": exchangeability_holds,
                "stat_delivery_rate": json_safe_float(stat_delivery_rate),
                "comparator_global_cert_2pct_delivery_rate": json_safe_float(to_cert2_rate),
                "per_run_delivery": [
                    {
                        "delivered_stat": bool(ev["delivered_stat"]),
                        "actual_gap": json_safe_float(ev["actual_gap"]),
                        "t_cert_stat": json_safe_float(ev["t_cert_stat"]),
                        "t_cert_stat_censored": json_safe_float(ev["t_cert_stat_censored"]),
                        "stat_cert_time_kind": ev["stat_cert_time_kind"],
                        "reason": ev["stat_reason"],
                    }
                    for ev in a_evals
                ],
                "vs_cold_T_cert_2pct_full_archive": _compute_breakeven(
                    c_off=c_off_full,
                    online_savings=sav_vs_cold_cert2,
                    quality_dominates=stat_qual_ok,
                    quality_reason=stat_reason,
                ),
                "vs_cold_T_cert_2pct_excl_archive": _compute_breakeven(
                    c_off=c_off_excl,
                    online_savings=sav_vs_cold_cert2,
                    quality_dominates=stat_qual_ok,
                    quality_reason=stat_reason,
                ),
                "vs_cold_full_wall_full_archive_reference_only": _compute_breakeven(
                    c_off=c_off_full,
                    online_savings=sav_vs_cold_opt,
                    quality_dominates=stat_qual_ok,
                    quality_reason=stat_reason,
                ),
            }

        out_by_arm[aname] = {
            "validity_kind": a_sum["validity_kind"],
            "N_BE_K": n_be_k,
            "N_BE_R": n_be_r,
            "N_BE_global": n_be_global,
            "N_BE_stat_quality": n_be_stat,
        }

    return out_by_arm


def _arm_offline_costs(arm_name: str, s2_rec: Dict[str, Any]) -> Tuple[float, float]:
    """Return (offline_cost_full_with_archive, offline_cost_fit_plus_witness) for `arm_name`."""
    oc = s2_rec["offline_costs"]
    arch = parse_safe_float(oc["offline_archive_total_sec"])
    fit_map = oc["offline_fit_sec_by_arm_family"]
    wit_map = oc["witness_sec_by_mode"]

    if arm_name == "Target-Only":
        return 0.0, 0.0
    if arm_name == "Static-Prior":
        f = parse_safe_float(fit_map["Static-Prior"])
        return parse_safe_float(oc["offline_archive_train_sec"]) + f, f
    if arm_name.startswith("Gen-Only-LPComp-"):
        mk = arm_name.split("-")[-1]
        f = parse_safe_float(fit_map[f"Gen-Only-{mk}"])
        return parse_safe_float(oc["offline_archive_train_sec"]) + f, f
    if arm_name.startswith("Gen-Only-"):
        mk = arm_name.split("-")[-1]
        f = parse_safe_float(fit_map[f"Gen-Only-{mk}"])
        return parse_safe_float(oc["offline_archive_train_sec"]) + f, f
    if arm_name.startswith("FullDom-WarmStart-LPComp-"):
        mk = arm_name.split("-")[-1]
        f = parse_safe_float(fit_map[f"FullDom-WarmStart-{mk}"])
        return parse_safe_float(oc["offline_archive_train_sec"]) + f, f
    if arm_name.startswith("FullDom-WarmStart-"):
        mk = arm_name.split("-")[-1]
        f = parse_safe_float(fit_map[f"FullDom-WarmStart-{mk}"])
        return parse_safe_float(oc["offline_archive_train_sec"]) + f, f
    if arm_name.startswith("Cut-Only-"):
        mode_tag = arm_name.replace("Cut-Only-", "")
        w_key = {
            "Pool": "pool_only",
            "AdaptiveHybrid": "quantile_adaptive_hybrid",
            "UniformHybrid": "uniform_hybrid",
            "EB": "quantile_adaptive_hybrid",
        }[mode_tag]
        f = parse_safe_float(fit_map["Cut-Only"])
        w = parse_safe_float(wit_map[w_key])
        return arch + f + w, f + w
    if arm_name.startswith("Bi-Pruner-"):
        parts = arm_name.split("-")
        mk = parts[2]  # L1 / L2A / L2N
        w_key = "quantile_adaptive_hybrid"
        if arm_name.endswith("-Pool"):
            w_key = "pool_only"
        elif arm_name.endswith("-UniformHybrid"):
            w_key = "uniform_hybrid"
        f = parse_safe_float(fit_map[f"Bi-Pruner-{mk}"])
        w = parse_safe_float(wit_map[w_key])
        return arch + f + w, f + w
    return arch, 0.0


def cmd_aggregate(args: argparse.Namespace) -> int:
    manifest = build_manifest(smoke=args.smoke)
    manifest_hash = compute_manifest_hash(manifest)
    source_commit = resolve_source_commit(args.source_commit)
    configs = build_stage2_configs(smoke=args.smoke)
    units = build_stage3_units(manifest, smoke=args.smoke)
    eff_delta = effective_delta_cut(args.delta_cut, args.smoke)
    time_limit = float(args.time_limit)
    mip_rel_gap = float(args.mip_rel_gap)
    work_dir = Path(args.work_dir).resolve()

    # 1) Load & strictly verify ALL Stage-1 records
    stage1_records: List[Dict[str, Any]] = []
    for sp in manifest:
        rec = _load_verified_stage1_record(
            work_dir,
            sp,
            run_id=args.run_id,
            manifest_hash=manifest_hash,
            source_commit=source_commit,
            smoke=args.smoke,
            time_limit=time_limit,
            mip_rel_gap=mip_rel_gap,
        )
        stage1_records.append(rec)

    # 2) Load & strictly verify ALL Stage-2 calibration JSONs
    stage2_records: Dict[str, Dict[str, Any]] = {}
    for cfg in configs:
        cal_p = work_dir / "stage2_models" / f"{cfg['family_id']}_M{cfg['M_src']}_cal.json"
        if not cal_p.exists():
            raise FileNotFoundError(f"Missing Stage-2 calibration JSON: {cal_p}")
        s2 = json.loads(cal_p.read_text(encoding="utf-8"))
        exp_s2 = build_governance(
            stage="stage2",
            run_id=args.run_id,
            manifest_hash=manifest_hash,
            source_commit=source_commit,
            smoke=args.smoke,
            spec_params=_stage2_spec_params(
                cfg,
                time_limit=time_limit,
                mip_rel_gap=mip_rel_gap,
                delta_cut=eff_delta,
                beta_cal=float(args.beta_cal),
                short_mip_time_limit=float(args.short_mip_time_limit),
                uniform_batch_budget_sec=float(args.uniform_batch_budget_sec),
                adaptive_batch_budget_sec=float(args.adaptive_batch_budget_sec),
            ),
        )
        verify_governance(s2, exp_s2, f"aggregate-stage2 {cfg['config_key']}")
        stage2_records[cfg["config_key"]] = s2

    # 3) Load & strictly verify ALL Stage-3 unit JSONs
    stage3_records: List[Dict[str, Any]] = []
    for u in units:
        u_path = work_dir / "stage3_raw" / f"unit_{u['unit_index']:03d}.json"
        if not u_path.exists():
            raise FileNotFoundError(f"Missing Stage-3 unit JSON: {u_path}")
        s3 = json.loads(u_path.read_text(encoding="utf-8"))
        exp_s3 = build_governance(
            stage="stage3",
            run_id=args.run_id,
            manifest_hash=manifest_hash,
            source_commit=source_commit,
            smoke=args.smoke,
            spec_params=_stage3_spec_params(
                u,
                time_limit=time_limit,
                mip_rel_gap=mip_rel_gap,
                delta_cut=eff_delta,
                beta_cal=float(args.beta_cal),
                k_samples=int(args.k_samples),
            ),
        )
        verify_governance(s3, exp_s3, f"aggregate-stage3 unit_{u['unit_index']:03d}")
        stage3_records.append(s3)

    # Summarize Stage 1 by role
    s1_by_role: Dict[str, List[Dict[str, Any]]] = {}
    for rec in stage1_records:
        s1_by_role.setdefault(str(rec["role"]), []).append(rec)
    stage1_summary: Dict[str, Any] = {}
    for role, rows in s1_by_role.items():
        exp_rows = [r["expansion_summary"] for r in rows if r.get("expansion_summary")]
        stage1_summary[role] = {
            "count": len(rows),
            "optimal_rate": json_safe_float(
                sum(1 for r in rows if r["truth_record"]["status"] == "optimal") / float(len(rows))
            ),
            "total_wall_sec": _stats_with_inf([parse_safe_float(r["total_wall_sec"]) for r in rows]),
            "T_K_2pct": _stats_with_inf(
                [parse_safe_float(r["T_K_2pct"]) for r in rows], cap_for_unreached=time_limit
            ),
            "T_cert_2pct": _stats_with_inf(
                [parse_safe_float(r["T_cert_2pct"]) for r in rows], cap_for_unreached=time_limit
            ),
            "T_gap_2pct": _stats_with_inf(
                [parse_safe_float(r["T_gap_2pct"]) for r in rows], cap_for_unreached=time_limit
            ),
            "mip_node_count": _stats_with_inf([float(r["mip_node_count"]) for r in rows]),
            "peak_rss_mb": _stats_with_inf([parse_safe_float(r["peak_rss_mb"]) for r in rows]),
            "R_E": _stats_with_inf([parse_safe_float(e["R_E"]) for e in exp_rows]),
            "f_int": _stats_with_inf([parse_safe_float(e["f_int"]) for e in exp_rows]),
            "open_facility_fraction": _stats_with_inf(
                [parse_safe_float(e["open_facility_fraction"]) for e in exp_rows]
            ),
        }

    # Summarize Stage 2
    stage2_summary: Dict[str, Any] = {}
    for ck, s2 in stage2_records.items():
        cs = s2["cal_suite"]
        stage2_summary[ck] = {
            "config": s2["config"],
            "a_b": s2["a_b"],
            "a_c": s2["a_c"],
            "model_summary": s2["model_summary"],
            "offline_costs": s2["offline_costs"],
            "calibration": {
                mode_k: {
                    "q_hat": cs[mode_k]["split_conformal"]["q_hat"],
                    "order_statistic_k": cs[mode_k]["split_conformal"]["order_statistic_k"],
                    "n_cal": cs[mode_k]["n_cal"],
                    "n_unknown": cs[mode_k]["n_unknown"],
                    "total_witness_sec": cs[mode_k]["total_witness_sec"],
                    "extra_short_mip_sec": cs[mode_k].get("extra_short_mip_sec", 0.0),
                    "n_short_mip_run": cs[mode_k].get("n_short_mip_run", 0),
                    "n_short_mip_improved": cs[mode_k].get("n_short_mip_improved", 0),
                    "pac_q_hat": cs[mode_k]["pac_binomial"]["q_hat"],
                    "eb_q_hat": (
                        cs[mode_k]["eb_small_m"]["q_hat"]
                        if cs[mode_k].get("eb_small_m") is not None
                        else None
                    ),
                }
                for mode_k in ("pool_only", "quantile_adaptive_hybrid", "uniform_hybrid")
            },
        }

    # Group Stage 3 by cell_key
    s3_by_cell: Dict[str, List[Dict[str, Any]]] = {}
    for rec in stage3_records:
        s3_by_cell.setdefault(str(rec["unit"]["cell_key"]), []).append(rec)

    cell_summaries: Dict[str, Any] = {}
    lpcomp_paired_summary: Dict[str, Any] = {}
    attribution_summary: Dict[str, Any] = {}
    breakeven_full: Dict[str, Any] = {}
    breakeven_witness: Dict[str, Any] = {}

    for cell_key, recs in s3_by_cell.items():
        recs.sort(key=lambda r: int(r["unit"]["role_index"]))
        cfg_key = str(recs[0]["unit"]["config_key"])
        s2_rec = stage2_records[cfg_key]

        # A) Stalactite geometry & fixed-N rho_hat
        cut_modes_present = sorted(
            {cm for r in recs for cm in r["stalactite_audit"].keys()}
        )
        stalactite_cell: Dict[str, Any] = {}
        for cm in cut_modes_present:
            cm_rows = [r["stalactite_audit"][cm] for r in recs if cm in r["stalactite_audit"]]
            rho_summary: Dict[str, Any] = {}
            for mk in ("L1", "L2A", "L2N"):
                rho_vals = [parse_safe_float(x["fixed_n_rho_hat"][mk]["rho_hat"]) for x in cm_rows]
                n_samp_set = sorted({int(x["fixed_n_rho_hat"][mk]["n_samples"]) for x in cm_rows})
                rho_summary[mk] = {
                    **_stats_with_inf(rho_vals),
                    "n_samples_values": n_samp_set,
                }
            stalactite_cell[cm] = {
                "validity_kind": cm_rows[0]["validity_kind"],
                "q_hat": cm_rows[0]["q_hat"],
                "active_finite_cut_rate": json_safe_float(
                    sum(1 for x in cm_rows if x["active_finite_cut"]) / float(len(cm_rows))
                ),
                "binary_fixing_fraction": _stats_with_inf(
                    [parse_safe_float(x["binary_fixing_fraction"]) for x in cm_rows]
                ),
                "n_fixed_binaries": _stats_with_inf(
                    [float(x["n_fixed_binaries"]) for x in cm_rows]
                ),
                "n_empty_binaries_total": int(sum(int(x["n_empty_binaries"]) for x in cm_rows)),
                "log_volume_ratio": _stats_with_inf(
                    [parse_safe_float(x["log_volume_ratio"]) for x in cm_rows]
                ),
                "cont_width_ratio_mean": _stats_with_inf(
                    [parse_safe_float(x["cont_width_ratio_mean"]) for x in cm_rows]
                ),
                "cont_boundary_touch_fraction": _stats_with_inf(
                    [parse_safe_float(x["cont_boundary_touch_fraction"]) for x in cm_rows]
                ),
                "cold_opt_in_R_rate": json_safe_float(
                    sum(1 for x in cm_rows if x["cold_opt_in_R"]) / float(len(cm_rows))
                ),
                "any_pool_K2pct_in_R_rate": json_safe_float(
                    sum(1 for x in cm_rows if x["any_pool_K2pct_in_R"]) / float(len(cm_rows))
                ),
                "fixed_n_rho_hat": rho_summary,
            }

        # Arms summary
        arm_names = sorted({a for r in recs for a in r["arms"].keys()})
        arms_cell: Dict[str, Any] = {}
        for aname in arm_names:
            arows = [r["arms"][aname] for r in recs if aname in r["arms"]]
            n_a = len(arows)
            walls = [parse_safe_float(a["total_wall_sec"]) for a in arows]
            tk2s = [parse_safe_float(a["T_K_2pct"]) for a in arows]
            rgaps = [parse_safe_float(a["rel_gap_to_L_ref"]) for a in arows]
            hit_k2 = sum(1 for a in arows if a.get("hit_K_2pct"))

            asum: Dict[str, Any] = {
                "count": n_a,
                "validity_kind": arows[0].get("validity_kind", "unknown"),
                "total_wall_sec": _stats_with_inf(walls),
                "T_K_2pct": _stats_with_inf(tk2s, cap_for_unreached=time_limit),
                "hit_K_2pct_rate": json_safe_float(hit_k2 / float(n_a)),
                "rel_gap_to_L_ref": _stats_with_inf(rgaps),
                "is_restricted_domain_rate": json_safe_float(
                    sum(1 for a in arows if a.get("is_restricted_domain")) / float(n_a)
                ),
            }
            if "K_2pct_retained" in arows[0]:
                asum["K_2pct_retained_rate"] = json_safe_float(
                    sum(1 for a in arows if a.get("K_2pct_retained")) / float(n_a)
                )
            if "K_2pct_retained_in_R" in arows[0]:
                asum["K_2pct_retained_in_R_rate"] = json_safe_float(
                    sum(1 for a in arows if a.get("K_2pct_retained_in_R")) / float(n_a)
                )
            if "fell_back_to_full_domain" in arows[0]:
                asum["fell_back_to_full_domain_rate"] = json_safe_float(
                    sum(1 for a in arows if a.get("fell_back_to_full_domain")) / float(n_a)
                )
            if "mip_node_count" in arows[0]:
                asum["mip_node_count"] = _stats_with_inf(
                    [float(a["mip_node_count"]) for a in arows]
                )
            if "warmstart_accepted" in arows[0]:
                ws_att = [a for a in arows if a.get("warmstart_attempted")]
                asum["warmstart_attempted_rate"] = json_safe_float(len(ws_att) / float(n_a))
                asum["warmstart_accepted_rate"] = (
                    json_safe_float(
                        sum(1 for a in ws_att if a.get("warmstart_accepted")) / float(len(ws_att))
                    )
                    if ws_att
                    else 0.0
                )
                asum["warmstart_improved_rate"] = (
                    json_safe_float(
                        sum(1 for a in ws_att if a.get("warmstart_improved")) / float(len(ws_att))
                    )
                    if ws_att
                    else 0.0
                )
            if aname.startswith("Gen-Only-") and not aname.startswith("Gen-Only-LPComp-"):
                asum["feasible_rate"] = _stats_with_inf(
                    [parse_safe_float(a["feasible_rate"]) for a in arows]
                )
                asum["in_R_rate"] = _stats_with_inf(
                    [parse_safe_float(a["in_R_rate"]) for a in arows]
                )
                asum["in_K_0p05_rate"] = _stats_with_inf(
                    [parse_safe_float(a["in_K_0p05_rate"]) for a in arows]
                )
                asum["in_K_0p02_rate"] = _stats_with_inf(
                    [parse_safe_float(a["in_K_0p02_rate"]) for a in arows]
                )
                asum["effective_cost_per_returned_sample"] = _stats_with_inf(
                    [parse_safe_float(a["effective_cost_per_returned_sample"]) for a in arows]
                )
            if aname.startswith("Gen-Only-LPComp-"):
                asum["n_unique_y"] = _stats_with_inf([float(a["n_unique_y"]) for a in arows])
                asum["lpcomp_subsolve_sec"] = _stats_with_inf(
                    [parse_safe_float(a["lpcomp_subsolve_sec"]) for a in arows]
                )
                asum["verification_sec_max"] = json_safe_float(
                    max(parse_safe_float(a["verification_sec"]) for a in arows)
                )
                asum["obj_improvement_vs_gen_only"] = _stats_with_inf(
                    [parse_safe_float(a["obj_improvement_vs_gen_only"]) for a in arows]
                )
            if aname.startswith("Bi-Pruner-"):
                acc_vals = [
                    parse_safe_float(a["accepted_ratio"])
                    for a in arows
                    if a.get("accepted_ratio") is not None
                ]
                asum["accepted_ratio"] = _stats_with_inf(acc_vals) if acc_vals else {"count": 0}
                asum["rejection_exhausted_rate"] = json_safe_float(
                    sum(1 for a in arows if a.get("rejection_exhausted")) / float(n_a)
                )
                asum["n_failed_projections_total"] = int(
                    sum(int(a.get("n_failed_projections", 0)) for a in arows)
                )
                asum["all_in_domain_rate"] = json_safe_float(
                    sum(1 for a in arows if a.get("all_in_domain")) / float(n_a)
                )
                asum["effective_cost_per_returned_sample"] = _stats_with_inf(
                    [parse_safe_float(a["effective_cost_per_returned_sample"]) for a in arows]
                )
                sem_counts: Dict[str, int] = {}
                for a in arows:
                    sv = str(a.get("sampling_semantics", "unknown"))
                    sem_counts[sv] = sem_counts.get(sv, 0) + 1
                asum["sampling_semantics_counts"] = sem_counts
                asum["arm_execution_regime"] = arows[0].get(
                    "arm_execution_regime",
                    "static_localization_plus_conditional_generation",
                )
                asum["online_feedback_active"] = bool(
                    any(a.get("online_feedback_active", False) for a in arows)
                )
                if all("online_update_diagnostics" in a for a in arows):
                    asum["online_effective_n_median"] = _stats_with_inf(
                        [
                            parse_safe_float(a["online_update_diagnostics"]["effective_n"])
                            for a in arows
                        ]
                    )["median"]
                    asum["online_collapse_warning_rate"] = json_safe_float(
                        sum(
                            1
                            for a in arows
                            if parse_safe_float(a["online_update_diagnostics"]["collapse_warning"]) > 0.5
                        )
                        / float(n_a)
                    )
            arms_cell[aname] = asum

        cell_summaries[cell_key] = {
            "slice_id": recs[0]["unit"]["slice_id"],
            "family_id": recs[0]["unit"]["family_id"],
            "M_src": int(recs[0]["unit"]["M_src"]),
            "config_key": cfg_key,
            "n_targets": len(recs),
            "stalactite_geometry_and_retention": stalactite_cell,
            "arms": arms_cell,
        }

        # Paired LPComp vs Gen-Only comparison
        for mk in ("L1", "L2A", "L2N"):
            g_name = f"Gen-Only-{mk}"
            l_name = f"Gen-Only-LPComp-{mk}"
            if g_name in arms_cell and l_name in arms_cell:
                obj_diffs = [
                    parse_safe_float(r["arms"][l_name]["obj_improvement_vs_gen_only"])
                    for r in recs
                ]
                wall_diffs = [
                    parse_safe_float(r["arms"][l_name]["total_wall_sec"])
                    - parse_safe_float(r["arms"][g_name]["total_wall_sec"])
                    for r in recs
                ]
                lpcomp_paired_summary.setdefault(cell_key, {})[mk] = {
                    "n_paired": len(recs),
                    "obj_improvement_vs_gen_only": _stats_with_inf(obj_diffs),
                    "gen_only_hit_K_2pct_rate": arms_cell[g_name]["hit_K_2pct_rate"],
                    "lpcomp_hit_K_2pct_rate": arms_cell[l_name]["hit_K_2pct_rate"],
                    "hit_K_2pct_gain": json_safe_float(
                        parse_safe_float(arms_cell[l_name]["hit_K_2pct_rate"])
                        - parse_safe_float(arms_cell[g_name]["hit_K_2pct_rate"])
                    ),
                    "wall_sec_delta_lpcomp_minus_gen_only": _stats_with_inf(wall_diffs),
                    "lpcomp_subsolve_sec_median": arms_cell[l_name]["lpcomp_subsolve_sec"]["median"],
                    "lpcomp_verification_sec_max": arms_cell[l_name]["verification_sec_max"],
                }

        # Attribution & Service-Separated Break-Even (P1-3)
        to_sum = arms_cell["Target-Only"]
        to_walls = [parse_safe_float(r["arms"]["Target-Only"]["total_wall_sec"]) for r in recs]
        to_tk2_capped = [
            min(parse_safe_float(r["arms"]["Target-Only"]["T_K_2pct"]), time_limit)
            if math.isfinite(parse_safe_float(r["arms"]["Target-Only"]["T_K_2pct"]))
            else time_limit
            for r in recs
        ]

        cell_attr: Dict[str, Any] = {}
        for aname in arm_names:
            if aname == "Target-Only":
                continue
            a_sum = arms_cell[aname]
            a_walls = [parse_safe_float(r["arms"][aname]["total_wall_sec"]) for r in recs]
            a_tk2_capped = [
                min(parse_safe_float(r["arms"][aname]["T_K_2pct"]), time_limit)
                if math.isfinite(parse_safe_float(r["arms"][aname]["T_K_2pct"]))
                else time_limit
                for r in recs
            ]
            wall_savings_vec = [t - a for t, a in zip(to_walls, a_walls)]
            tk2_savings_vec = [t - a for t, a in zip(to_tk2_capped, a_tk2_capped)]
            cell_attr[aname] = {
                "validity_kind": a_sum["validity_kind"],
                "paired_wall_savings_sec": _stats_with_inf(wall_savings_vec),
                "paired_T_K_2pct_capped_savings_sec": _stats_with_inf(tk2_savings_vec),
                "wall_speedup_mean_ratio": json_safe_float(
                    float(np.mean(to_walls)) / max(float(np.mean(a_walls)), 1e-9)
                ),
                "hit_K_2pct_rate": a_sum["hit_K_2pct_rate"],
                "rel_gap_to_L_ref_median": a_sum["rel_gap_to_L_ref"]["median"],
                "K_2pct_retained_rate": a_sum.get("K_2pct_retained_rate"),
            }
        attribution_summary[cell_key] = cell_attr
        breakeven_full[cell_key] = compute_service_separated_breakeven_for_cell(
            cell_key=cell_key,
            slice_id=str(recs[0]["unit"]["slice_id"]),
            recs=recs,
            arms_cell=arms_cell,
            s2_rec=s2_rec,
            time_limit=time_limit,
            mip_rel_gap=mip_rel_gap,
            delta_cut=eff_delta,
        )

        # P1-2 domain_signature-guarded Marginal Witness Break-Even N_BE^W
        extra_wit = s2_rec["offline_costs"]["extra_short_mip_sec_by_mode"]
        witness_pairs: List[Tuple[str, str, str, str]] = [
            ("Bi-Pruner-L1", "Bi-Pruner-L1-Pool", "quantile_adaptive_hybrid", "Bi-Pruner-L1_Adapt_vs_Pool"),
            ("Bi-Pruner-L2A", "Bi-Pruner-L2A-Pool", "quantile_adaptive_hybrid", "Bi-Pruner-L2A_Adapt_vs_Pool"),
            ("Bi-Pruner-L2N", "Bi-Pruner-L2N-Pool", "quantile_adaptive_hybrid", "Bi-Pruner-L2N_Adapt_vs_Pool"),
            ("Bi-Pruner-L1-UniformHybrid", "Bi-Pruner-L1-Pool", "uniform_hybrid", "Bi-Pruner-L1_Unif_vs_Pool"),
            ("Cut-Only-AdaptiveHybrid", "Cut-Only-Pool", "quantile_adaptive_hybrid", "Cut-Only_Adapt_vs_Pool"),
            ("Cut-Only-UniformHybrid", "Cut-Only-Pool", "uniform_hybrid", "Cut-Only_Unif_vs_Pool"),
        ]
        for ref_arm, pool_arm, wit_mode, pair_label in witness_pairs:
            if ref_arm not in arms_cell or pool_arm not in arms_cell:
                continue
            delta_c_w = parse_safe_float(extra_wit[wit_mode])
            ref_walls = [parse_safe_float(r["arms"][ref_arm]["total_wall_sec"]) for r in recs]
            pool_walls = [parse_safe_float(r["arms"][pool_arm]["total_wall_sec"]) for r in recs]
            delta_on_wall = float(np.mean([p - q for p, q in zip(pool_walls, ref_walls)]))

            ref_tk2 = [
                min(parse_safe_float(r["arms"][ref_arm]["T_K_2pct"]), time_limit)
                if math.isfinite(parse_safe_float(r["arms"][ref_arm]["T_K_2pct"]))
                else time_limit
                for r in recs
            ]
            pool_tk2 = [
                min(parse_safe_float(r["arms"][pool_arm]["T_K_2pct"]), time_limit)
                if math.isfinite(parse_safe_float(r["arms"][pool_arm]["T_K_2pct"]))
                else time_limit
                for r in recs
            ]
            delta_on_tk2 = float(np.mean([p - q for p, q in zip(pool_tk2, ref_tk2)]))

            ref_hit = parse_safe_float(arms_cell[ref_arm]["hit_K_2pct_rate"])
            pool_hit = parse_safe_float(arms_cell[pool_arm]["hit_K_2pct_rate"])
            ref_ret = parse_safe_float(arms_cell[ref_arm].get("K_2pct_retained_rate", ref_hit))
            pool_ret = parse_safe_float(arms_cell[pool_arm].get("K_2pct_retained_rate", pool_hit))
            q_dom_w = bool(ref_hit >= pool_hit - 1e-9 and ref_ret >= pool_ret - 1e-9)
            q_reason_w = "ok" if q_dom_w else "refined_witness_failed_to_dominate_pool_quality"

            ref_sigs = [
                str(
                    r["arms"][ref_arm].get("domain_signature_hash")
                    or r["stalactite_audit"].get(wit_mode, {}).get("domain_signature_hash", "")
                )
                for r in recs
            ]
            pool_sigs = [
                str(
                    r["arms"][pool_arm].get("domain_signature_hash")
                    or r["stalactite_audit"].get("pool_only", {}).get("domain_signature_hash", "")
                )
                for r in recs
            ]

            breakeven_witness.setdefault(cell_key, {})[pair_label] = {
                "refined_arm": ref_arm,
                "pool_arm": pool_arm,
                "witness_mode": wit_mode,
                "delta_offline_witness_sec": json_safe_float(delta_c_w),
                "wall_sec": compute_guarded_witness_breakeven(
                    delta_c_w=delta_c_w,
                    raw_online_savings=delta_on_wall,
                    quality_dominates=q_dom_w,
                    quality_reason=q_reason_w,
                    refined_domain_signatures=ref_sigs,
                    pool_domain_signatures=pool_sigs,
                ),
                "T_K_2pct": compute_guarded_witness_breakeven(
                    delta_c_w=delta_c_w,
                    raw_online_savings=delta_on_tk2,
                    quality_dominates=q_dom_w,
                    quality_reason=q_reason_w,
                    refined_domain_signatures=ref_sigs,
                    pool_domain_signatures=pool_sigs,
                ),
            }

    summary = {
        "governance_audit": {
            "run_id": args.run_id,
            "suite": "phase1a_tracka_smoke" if args.smoke else "phase1a_tracka",
            "smoke": bool(args.smoke),
            "manifest_hash": manifest_hash,
            "source_commit": source_commit,
            "delta_cut": eff_delta,
            "beta_cal": float(args.beta_cal),
            "time_limit": time_limit,
            "mip_rel_gap": mip_rel_gap,
            "k_samples": int(args.k_samples),
            "n_stage1_verified": len(stage1_records),
            "n_stage2_verified": len(stage2_records),
            "n_stage3_verified": len(stage3_records),
            "all_governance_ok": True,
            **_code_hashes(),
            "aggregated_utc": datetime.now(timezone.utc).isoformat(),
        },
        "stage1_summary": stage1_summary,
        "stage2_summary": stage2_summary,
        "stage3_cell_by_arm": cell_summaries,
        "paired_comparisons": {
            "lpcomp_vs_gen_only": lpcomp_paired_summary,
            "attribution_vs_target_only": attribution_summary,
        },
        "breakeven_analysis": {
            "service_separated_N_BE_vs_target_only": breakeven_full,
            "marginal_witness_N_BE_W": breakeven_witness,
        },
    }

    summary_out = (
        Path(args.summary_out).resolve()
        if args.summary_out
        else (work_dir / "phase1a_tracka_summary.json")
    )
    n_bytes = write_json_atomic(summary_out, summary, compact=True)
    if n_bytes >= 1024 * 1024:
        raise RuntimeError(
            f"Summary JSON exceeded 1 MB compact limit ({n_bytes} bytes): {summary_out}"
        )

    print(
        json.dumps(
            {
                "stage": "aggregate",
                "status": "complete",
                "run_id": args.run_id,
                "summary_out": str(summary_out),
                "summary_bytes": n_bytes,
                "n_stage1_verified": len(stage1_records),
                "n_stage2_verified": len(stage2_records),
                "n_stage3_verified": len(stage3_records),
                "n_cells": len(cell_summaries),
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# Zero-Resolve Derived Re-Aggregation of Immutable phase1a_tracka_v1 Receipts
# ---------------------------------------------------------------------------

EXPECTED_V1_RAW_SUMMARY_SHA256 = (
    "40c0009c38355d9c07c885bf7817d4fe31b3071ad6cd379ab0510a72710f6dc3"
)


def cmd_derived_reaggregate(args: argparse.Namespace) -> int:
    """Zero-resolve derived re-aggregation of existing immutable phase1a_tracka_v1 NFS receipts.

    Performs ZERO MILP solves and ZERO LP solves. Reads immutable receipts strictly read-only
    and writes compact `phase1a_tracka_summary_derived_v1p1.json` containing:
      (a) Immutable raw summary SHA-256 + domain_signature-guarded N_BE_W + service-separated N_BE
      (b) Compact per-target tables for ID_mixed_M50, ID_primary_M120, OOD_demand_1p25x_M120
      (c) Exact actual execution unit ledger proving exact core-hours across Stage 1/2/3
      (d) Critical calibration coordinate diagnostics on F_primary_M120 & F_mixed_M50 (GPT-6 Pro §4.1)
    """
    source_dir = Path(args.source_work_dir).resolve()
    raw_summary_path = source_dir / "phase1a_tracka_summary.json"
    if not raw_summary_path.exists():
        raise FileNotFoundError(f"Missing immutable raw summary: {raw_summary_path}")

    raw_summary_sha256 = _file_sha256(raw_summary_path)
    if args.expected_raw_sha256 and raw_summary_sha256 != args.expected_raw_sha256:
        raise RuntimeError(
            f"Raw summary SHA-256 mismatch: got {raw_summary_sha256}, expected {args.expected_raw_sha256}"
        )
    raw_summary = json.loads(raw_summary_path.read_text(encoding="utf-8"))
    orig_gov = raw_summary["governance_audit"]
    smoke = bool(orig_gov.get("smoke", False))
    time_limit = float(orig_gov.get("time_limit", 60.0))
    mip_rel_gap = float(orig_gov.get("mip_rel_gap", 1e-4))
    eff_delta = float(orig_gov.get("delta_cut", 0.05))

    manifest = build_manifest(smoke=smoke)
    manifest_hash = compute_manifest_hash(manifest)
    if manifest_hash != orig_gov["manifest_hash"]:
        raise RuntimeError(
            f"Manifest hash mismatch vs immutable v1 summary: {manifest_hash} != {orig_gov['manifest_hash']}"
        )
    configs = build_stage2_configs(smoke=smoke)
    units = build_stage3_units(manifest, smoke=smoke)

    # 1) Load all Stage-1 raw JSONs strictly read-only
    stage1_by_idx: Dict[int, Dict[str, Any]] = {}
    stage1_by_id: Dict[str, Dict[str, Any]] = {}
    s1_worker_wall_sum = 0.0
    for sp in manifest:
        idx = int(sp["stage1_index"])
        p = source_dir / "stage1_raw" / f"inst_{idx:03d}.json"
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec["run_governance"]["run_id"] != orig_gov["run_id"]:
            raise RuntimeError(f"Stage-1 run_id mismatch on inst_{idx:03d}")
        stage1_by_idx[idx] = rec
        stage1_by_id[str(sp["instance_id"])] = rec
        s1_worker_wall_sum += parse_safe_float(rec["total_wall_sec"])

    # 2) Load all Stage-2 _cal.json + .pkl strictly read-only
    stage2_cal: Dict[str, Dict[str, Any]] = {}
    stage2_bundles: Dict[str, Dict[str, Any]] = {}
    for cfg in configs:
        ck = cfg["config_key"]
        cal_p = source_dir / "stage2_models" / f"{cfg['family_id']}_M{cfg['M_src']}_cal.json"
        pkl_p = source_dir / "stage2_models" / f"{cfg['family_id']}_M{cfg['M_src']}.pkl"
        stage2_cal[ck] = json.loads(cal_p.read_text(encoding="utf-8"))
        with open(pkl_p, "rb") as fh:
            stage2_bundles[ck] = pickle.load(fh)

    # 3) Load all Stage-3 raw JSONs strictly read-only
    stage3_records: List[Dict[str, Any]] = []
    s3_worker_wall_sum = 0.0
    for u in units:
        u_idx = int(u["unit_index"])
        u_path = source_dir / "stage3_raw" / f"unit_{u_idx:03d}.json"
        rec = json.loads(u_path.read_text(encoding="utf-8"))
        if rec["run_governance"]["run_id"] != orig_gov["run_id"]:
            raise RuntimeError(f"Stage-3 run_id mismatch on unit_{u_idx:03d}")
        stage3_records.append(rec)
        s3_worker_wall_sum += parse_safe_float(rec["unit_wall_sec"])

    # 4) Load shard receipts strictly read-only for exact actual execution unit ledger
    shards_dir = source_dir / "shards"
    s1_shards = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(shards_dir.glob("stage1_shard_*.json"))]
    s2_shards = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(shards_dir.glob("stage2_shard_*.json"))]
    s3_shards = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(shards_dir.glob("stage3_shard_*.json"))]

    s2_worker_wall_sum = float(sum(parse_safe_float(sh["wall_sec"]) for sh in s2_shards))
    s1_shard_wall_sum = float(sum(parse_safe_float(sh["shard_wall_sec"]) for sh in s1_shards))
    s3_shard_wall_sum = float(sum(parse_safe_float(sh["shard_wall_sec"]) for sh in s3_shards))

    # Cross-check internal Stage-2 measured cost components
    s2_component_wall_sum = 0.0
    for ck, cal_rec in stage2_cal.items():
        oc = cal_rec["offline_costs"]
        # Stage-2 executes fit(L1+L2A+L2N+OOF) + static_prior_index + cal_score_pred +
        # pool_only + short_mip_cache (shared between adaptive and uniform -> uniform total covers union)
        s2_component_wall_sum += (
            parse_safe_float(oc["offline_fit_sec_total_with_oof"])
            + parse_safe_float(oc["static_prior_index_sec"])
            + parse_safe_float(oc["cal_score_pred_sec"])
            + parse_safe_float(oc["witness_sec_by_mode"]["uniform_hybrid"])
        )

    total_worker_wall_sec = s1_worker_wall_sum + s2_worker_wall_sum + s3_worker_wall_sum
    actual_execution_unit_ledger = {
        "zero_re_solves": True,
        "stages": [
            {
                "stage": "stage1_cold_reference_milps",
                "unit_count": len(stage1_by_idx),
                "sum_actual_worker_wall_sec": json_safe_float(s1_worker_wall_sum),
                "core_hours": json_safe_float(s1_worker_wall_sum / 3600.0),
                "n_shards": len(s1_shards),
                "sum_shard_wall_sec": json_safe_float(s1_shard_wall_sum),
            },
            {
                "stage": "stage2_model_fit_and_witness_calibration",
                "unit_count": len(stage2_cal),
                "sum_actual_worker_wall_sec": json_safe_float(s2_worker_wall_sum),
                "core_hours": json_safe_float(s2_worker_wall_sum / 3600.0),
                "n_shards": len(s2_shards),
                "sum_internal_component_sec": json_safe_float(s2_component_wall_sum),
            },
            {
                "stage": "stage3_target_arm_evaluations",
                "unit_count": len(stage3_records),
                "sum_actual_worker_wall_sec": json_safe_float(s3_worker_wall_sum),
                "core_hours": json_safe_float(s3_worker_wall_sum / 3600.0),
                "n_shards": len(s3_shards),
                "sum_shard_wall_sec": json_safe_float(s3_shard_wall_sum),
            },
        ],
        "total_units": len(stage1_by_idx) + len(stage2_cal) + len(stage3_records),
        "total_actual_worker_wall_sec": json_safe_float(total_worker_wall_sec),
        "total_core_hours": json_safe_float(total_worker_wall_sec / 3600.0),
        "note": (
            "Exact sum of isolated single-threaded worker wall-clock durations from Stage-1 "
            "(218 inst JSONs), Stage-2 (5 single-config shard JSONs), and Stage-3 (144 unit JSONs). "
            "Campaign reused Stage-1 cold references and shared Short-MIP cache."
        ),
    }

    # 5) Reconstruct EXACT float64 domain_signatures for all 144 Stage-3 units (ZERO solver calls!)
    manifest_by_idx = {int(sp["stage1_index"]): sp for sp in manifest}
    inst_ctx_cache: Dict[int, Tuple[TrackACFLPInstance, StructuredContext]] = {}
    unit_domain_sigs: Dict[int, Dict[str, str]] = {}
    unit_domain_n_fixed: Dict[int, Dict[str, int]] = {}

    for rec in stage3_records:
        u = rec["unit"]
        u_idx = int(u["unit_index"])
        s1_idx = int(u["stage1_index"])
        ck = str(u["config_key"])
        if s1_idx not in inst_ctx_cache:
            inst = instantiate_phase1a_instance(manifest_by_idx[s1_idx])
            inst_ctx_cache[s1_idx] = (inst, build_structured_context(inst))
        _, ctx = inst_ctx_cache[s1_idx]

        bundle = stage2_bundles[ck]
        l1_model: L1ParametricLaw = bundle["models"]["L1"]
        l1_st = l1_model.predict_marginal_stats(ctx)
        a_b_exact = float(bundle["a_b"])
        a_c_exact = float(bundle["a_c"])
        cs_exact = bundle["cal_suite"]

        sigs_u: Dict[str, str] = {}
        nfix_u: Dict[str, int] = {}
        for mode_k in ("pool_only", "quantile_adaptive_hybrid", "uniform_hybrid"):
            q_exact = parse_safe_float(cs_exact[mode_k]["split_conformal"]["q_hat"])
            cd = MixedBoxCutDomain(
                context=ctx,
                q_hat=q_exact,
                q_prob_bin=l1_st["bin_prob"],
                mu_cont=l1_st["cont_mean"],
                sigma_cont=l1_st["cont_std"],
                a_b=a_b_exact,
                a_c=a_c_exact,
                empty_binary_fallback="monotone_nearest_union",
            )
            sigs_u[mode_k] = compute_domain_signature_hash(cd)
            nfix_u[mode_k] = int(round(cd.log_volume_and_fixing()["n_fixed_binaries"]))
        unit_domain_sigs[u_idx] = sigs_u
        unit_domain_n_fixed[u_idx] = nfix_u

    # 6) Recompute (a) domain_signature-guarded N_BE_W & service-separated N_BE across ALL cells
    s3_by_cell: Dict[str, List[Dict[str, Any]]] = {}
    for rec in stage3_records:
        s3_by_cell.setdefault(str(rec["unit"]["cell_key"]), []).append(rec)

    service_separated_be: Dict[str, Any] = {}
    guarded_witness_be: Dict[str, Any] = {}
    domain_equiv_audit: Dict[str, Any] = {}

    for cell_key, recs in sorted(s3_by_cell.items()):
        recs.sort(key=lambda r: int(r["unit"]["role_index"]))
        cfg_key = str(recs[0]["unit"]["config_key"])
        s2_rec = stage2_cal[cfg_key]
        arms_cell = raw_summary["stage3_cell_by_arm"][cell_key]["arms"]

        service_separated_be[cell_key] = compute_service_separated_breakeven_for_cell(
            cell_key=cell_key,
            slice_id=str(recs[0]["unit"]["slice_id"]),
            recs=recs,
            arms_cell=arms_cell,
            s2_rec=s2_rec,
            time_limit=time_limit,
            mip_rel_gap=mip_rel_gap,
            delta_cut=eff_delta,
        )

        # Domain equivalence audit between pool_only and refined modes
        pool_sigs_cell = [unit_domain_sigs[int(r["unit"]["unit_index"])]["pool_only"] for r in recs]
        adapt_sigs_cell = [
            unit_domain_sigs[int(r["unit"]["unit_index"])]["quantile_adaptive_hybrid"] for r in recs
        ]
        unif_sigs_cell = [
            unit_domain_sigs[int(r["unit"]["unit_index"])]["uniform_hybrid"] for r in recs
        ]
        domain_equiv_audit[cell_key] = {
            "n_targets": len(recs),
            "adapt_vs_pool_identical_count": sum(a == b for a, b in zip(adapt_sigs_cell, pool_sigs_cell)),
            "unif_vs_pool_identical_count": sum(a == b for a, b in zip(unif_sigs_cell, pool_sigs_cell)),
            "adapt_vs_pool_all_equivalent": all(a == b for a, b in zip(adapt_sigs_cell, pool_sigs_cell)),
            "unif_vs_pool_all_equivalent": all(a == b for a, b in zip(unif_sigs_cell, pool_sigs_cell)),
        }

        extra_wit = s2_rec["offline_costs"]["extra_short_mip_sec_by_mode"]
        witness_pairs: List[Tuple[str, str, str, str]] = [
            ("Bi-Pruner-L1", "Bi-Pruner-L1-Pool", "quantile_adaptive_hybrid", "Bi-Pruner-L1_Adapt_vs_Pool"),
            ("Bi-Pruner-L2A", "Bi-Pruner-L2A-Pool", "quantile_adaptive_hybrid", "Bi-Pruner-L2A_Adapt_vs_Pool"),
            ("Bi-Pruner-L2N", "Bi-Pruner-L2N-Pool", "quantile_adaptive_hybrid", "Bi-Pruner-L2N_Adapt_vs_Pool"),
            ("Bi-Pruner-L1-UniformHybrid", "Bi-Pruner-L1-Pool", "uniform_hybrid", "Bi-Pruner-L1_Unif_vs_Pool"),
            ("Cut-Only-AdaptiveHybrid", "Cut-Only-Pool", "quantile_adaptive_hybrid", "Cut-Only_Adapt_vs_Pool"),
            ("Cut-Only-UniformHybrid", "Cut-Only-Pool", "uniform_hybrid", "Cut-Only_Unif_vs_Pool"),
        ]
        for ref_arm, pool_arm, wit_mode, pair_label in witness_pairs:
            if ref_arm not in arms_cell or pool_arm not in arms_cell:
                continue
            delta_c_w = parse_safe_float(extra_wit[wit_mode])
            ref_walls = [parse_safe_float(r["arms"][ref_arm]["total_wall_sec"]) for r in recs]
            pool_walls = [parse_safe_float(r["arms"][pool_arm]["total_wall_sec"]) for r in recs]
            delta_on_wall = float(np.mean([p - q for p, q in zip(pool_walls, ref_walls)]))

            ref_tk2 = [
                min(parse_safe_float(r["arms"][ref_arm]["T_K_2pct"]), time_limit)
                if math.isfinite(parse_safe_float(r["arms"][ref_arm]["T_K_2pct"]))
                else time_limit
                for r in recs
            ]
            pool_tk2 = [
                min(parse_safe_float(r["arms"][pool_arm]["T_K_2pct"]), time_limit)
                if math.isfinite(parse_safe_float(r["arms"][pool_arm]["T_K_2pct"]))
                else time_limit
                for r in recs
            ]
            delta_on_tk2 = float(np.mean([p - q for p, q in zip(pool_tk2, ref_tk2)]))

            ref_hit = parse_safe_float(arms_cell[ref_arm]["hit_K_2pct_rate"])
            pool_hit = parse_safe_float(arms_cell[pool_arm]["hit_K_2pct_rate"])
            ref_ret = parse_safe_float(arms_cell[ref_arm].get("K_2pct_retained_rate", ref_hit))
            pool_ret = parse_safe_float(arms_cell[pool_arm].get("K_2pct_retained_rate", pool_hit))
            q_dom_w = bool(ref_hit >= pool_hit - 1e-9 and ref_ret >= pool_ret - 1e-9)
            q_reason_w = "ok" if q_dom_w else "refined_witness_failed_to_dominate_pool_quality"

            ref_sigs = adapt_sigs_cell if wit_mode == "quantile_adaptive_hybrid" else unif_sigs_cell
            guarded_witness_be.setdefault(cell_key, {})[pair_label] = {
                "refined_arm": ref_arm,
                "pool_arm": pool_arm,
                "witness_mode": wit_mode,
                "delta_offline_witness_sec": json_safe_float(delta_c_w),
                "wall_sec": compute_guarded_witness_breakeven(
                    delta_c_w=delta_c_w,
                    raw_online_savings=delta_on_wall,
                    quality_dominates=q_dom_w,
                    quality_reason=q_reason_w,
                    refined_domain_signatures=ref_sigs,
                    pool_domain_signatures=pool_sigs_cell,
                ),
                "T_K_2pct": compute_guarded_witness_breakeven(
                    delta_c_w=delta_c_w,
                    raw_online_savings=delta_on_tk2,
                    quality_dominates=q_dom_w,
                    quality_reason=q_reason_w,
                    refined_domain_signatures=ref_sigs,
                    pool_domain_signatures=pool_sigs_cell,
                ),
            }

    # 7) (b) Compact per-target tables for ID_mixed_M50, ID_primary_M120, OOD_demand_1p25x_M120
    per_target_cells = ("ID_mixed_M50", "ID_primary_M120", "OOD_demand_1p25x_M120")
    per_target_tables: Dict[str, Any] = {}
    for ckey in per_target_cells:
        if ckey not in s3_by_cell:
            continue
        recs = sorted(s3_by_cell[ckey], key=lambda r: int(r["unit"]["role_index"]))
        rows_out: List[Dict[str, Any]] = []
        for r in recs:
            u = r["unit"]
            u_idx = int(u["unit_index"])
            a_to = r["arms"]["Target-Only"]
            a_pool = r["arms"]["Cut-Only-Pool"]
            a_adapt = r["arms"]["Cut-Only-AdaptiveHybrid"]
            st_pool = r["stalactite_audit"]["pool_only"]
            st_adapt = r["stalactite_audit"]["quantile_adaptive_hybrid"]
            c_nodes = int(a_to["mip_node_count"])
            p_nodes = int(a_pool["mip_node_count"])
            ad_nodes = int(a_adapt["mip_node_count"])
            p_fix = int(st_pool["n_fixed_binaries"])
            ad_fix = int(st_adapt["n_fixed_binaries"])
            sig_p = unit_domain_sigs[u_idx]["pool_only"]
            sig_a = unit_domain_sigs[u_idx]["quantile_adaptive_hybrid"]

            row_entry: Dict[str, Any] = {
                "target_id": str(u["instance_id"]),
                "role_index": int(u["role_index"]),
                "seed": int(u["seed"]),
                "cold_nodes": c_nodes,
                "pool_nodes": p_nodes,
                "adaptive_nodes": ad_nodes,
                "node_delta_pool_minus_adapt": p_nodes - ad_nodes,
                "node_delta_cold_minus_adapt": c_nodes - ad_nodes,
                "pool_n_fixed_binaries": p_fix,
                "adaptive_n_fixed_binaries": ad_fix,
                "extra_fixed_binary_count": ad_fix - p_fix,
                "domain_signature_differs_pool_vs_adapt": bool(sig_p != sig_a),
                "cold_T_K_2pct": a_to["T_K_2pct"],
                "cold_T_cert_2pct": a_to.get("T_cert_2pct"),
                "cold_wall_sec": a_to["total_wall_sec"],
                "pool_T_K_2pct": a_pool["T_K_2pct"],
                "pool_wall_sec": a_pool["total_wall_sec"],
                "adaptive_T_K_2pct": a_adapt["T_K_2pct"],
                "adaptive_wall_sec": a_adapt["total_wall_sec"],
                "pool_cold_opt_in_R": bool(st_pool["cold_opt_in_R"]),
                "pool_any_K2pct_in_R": bool(st_pool["any_pool_K2pct_in_R"]),
                "adaptive_cold_opt_in_R": bool(st_adapt["cold_opt_in_R"]),
                "adaptive_any_K2pct_in_R": bool(st_adapt["any_pool_K2pct_in_R"]),
                "pool_K2pct_retained_in_R": bool(a_pool.get("K_2pct_retained_in_R", False)),
                "adaptive_K2pct_retained_in_R": bool(a_adapt.get("K_2pct_retained_in_R", False)),
            }
            if "Bi-Pruner-L2N" in r["arms"]:
                row_entry["bi_l2n_T_K_2pct"] = r["arms"]["Bi-Pruner-L2N"]["T_K_2pct"]
                row_entry["bi_l2n_wall_sec"] = r["arms"]["Bi-Pruner-L2N"]["total_wall_sec"]
                row_entry["bi_l2n_nodes"] = int(r["arms"]["Bi-Pruner-L2N"]["mip_node_count"])
            if "FullDom-WarmStart-L2N" in r["arms"]:
                row_entry["fulldom_l2n_T_K_2pct"] = r["arms"]["FullDom-WarmStart-L2N"]["T_K_2pct"]
                row_entry["fulldom_l2n_wall_sec"] = r["arms"]["FullDom-WarmStart-L2N"]["total_wall_sec"]
            if "Gen-Only-LPComp-L2N" in r["arms"]:
                row_entry["lpcomp_l2n_T_K_2pct"] = r["arms"]["Gen-Only-LPComp-L2N"]["T_K_2pct"]
                row_entry["lpcomp_l2n_wall_sec"] = r["arms"]["Gen-Only-LPComp-L2N"]["total_wall_sec"]
            rows_out.append(row_entry)

        nonzero_pool_to_adapt = [
            {
                "target_id": row["target_id"],
                "node_delta_pool_minus_adapt": row["node_delta_pool_minus_adapt"],
                "extra_fixed_binary_count": row["extra_fixed_binary_count"],
                "pool_nodes": row["pool_nodes"],
                "adaptive_nodes": row["adaptive_nodes"],
            }
            for row in rows_out
            if row["node_delta_pool_minus_adapt"] != 0
        ]
        sum_cold = sum(r["cold_nodes"] for r in rows_out)
        sum_pool = sum(r["pool_nodes"] for r in rows_out)
        sum_adapt = sum(r["adaptive_nodes"] for r in rows_out)
        per_target_tables[ckey] = {
            "n_targets": len(rows_out),
            "checksum": {
                "sum_cold_nodes": sum_cold,
                "sum_pool_nodes": sum_pool,
                "sum_adaptive_nodes": sum_adapt,
                "mean_cold_nodes": json_safe_float(sum_cold / float(max(1, len(rows_out)))),
                "mean_pool_nodes": json_safe_float(sum_pool / float(max(1, len(rows_out)))),
                "mean_adaptive_nodes": json_safe_float(sum_adapt / float(max(1, len(rows_out)))),
                "total_node_reduction_pool_to_adapt": sum_pool - sum_adapt,
                "total_node_reduction_cold_to_adapt": sum_cold - sum_adapt,
                "n_targets_extra_fixed_binary": sum(
                    1 for r in rows_out if r["extra_fixed_binary_count"] > 0
                ),
                "total_extra_fixed_binaries": sum(r["extra_fixed_binary_count"] for r in rows_out),
                "nonzero_pool_to_adapt_node_deltas": nonzero_pool_to_adapt,
            },
            "targets": rows_out,
        }

    # 8) (d) Critical calibration coordinate diagnostics on F_primary_M120 & F_mixed_M50 (GPT-6 Pro §4.1)
    cal_diag_targets = ("F_primary_M120", "F_mixed_M50")
    critical_cal_diagnostics: Dict[str, Any] = {}
    spec_by_id = {str(sp["instance_id"]): sp for sp in manifest}

    for ck in cal_diag_targets:
        if ck not in stage2_bundles:
            continue
        bundle = stage2_bundles[ck]
        l1_model: L1ParametricLaw = bundle["models"]["L1"]
        a_b_val = float(bundle["a_b"])
        a_c_val = float(bundle["a_c"])
        cs = bundle["cal_suite"]
        cal_ids: List[str] = list(bundle["cal_instance_ids"])
        pool_scores = [parse_safe_float(s) for s in cs["pool_only"]["scores"]]
        adapt_scores = [parse_safe_float(s) for s in cs["quantile_adaptive_hybrid"]["scores"]]
        k_rank = cs["pool_only"]["split_conformal"]["order_statistic_k"]
        q_pool = parse_safe_float(cs["pool_only"]["split_conformal"]["q_hat"])
        q_adapt = parse_safe_float(cs["quantile_adaptive_hybrid"]["split_conformal"]["q_hat"])

        per_task_full: List[Dict[str, Any]] = []
        for ti, cid in enumerate(cal_ids):
            sp = spec_by_id[cid]
            inst = instantiate_phase1a_instance(sp)
            ctx = build_structured_context(inst)
            st = l1_model.predict_marginal_stats(ctx)
            s1_rec = stage1_by_id[cid]
            tr_dict = s1_rec["truth_record"]
            cand_vecs: List[np.ndarray] = []
            if tr_dict.get("primal_solution") is not None:
                cand_vecs.append(np.asarray(tr_dict["primal_solution"], dtype=np.float64))
            for pv in s1_rec.get("incumbent_pool", []):
                cand_vecs.append(np.asarray(pv, dtype=np.float64))

            target_sc = pool_scores[ti]
            best_match: Optional[Tuple[float, np.ndarray, Dict[str, Any]]] = None
            for cv in cand_vecs:
                dec = decompose_mixed_score(
                    ctx,
                    cv,
                    q_prob_bin=st["bin_prob"],
                    mu_cont=st["cont_mean"],
                    sigma_cont=st["cont_std"],
                    a_b=a_b_val,
                    a_c=a_c_val,
                )
                err = abs(dec["joint_score"] - target_sc) if math.isfinite(target_sc) else 0.0
                if best_match is None or err < best_match[0]:
                    best_match = (err, cv, dec)

            assert best_match is not None
            match_err, w_vec, dec = best_match
            n_fac = inst.n_fac
            wy = np.round(w_vec[:n_fac]).astype(int)
            we = w_vec[n_fac:]
            ctrl_loc = int(dec["controlling_local_index"])
            e_bar_ctrl = float(inst.max_expansion[ctrl_loc])
            e_ctrl_val = float(we[ctrl_loc])
            y_ctrl_val = int(wy[ctrl_loc])
            per_task_full.append(
                {
                    "task_index": ti,
                    "instance_id": cid,
                    "pool_score": json_safe_float(pool_scores[ti]),
                    "adaptive_score": json_safe_float(adapt_scores[ti]),
                    "binary_score": json_safe_float(dec["binary_score"]),
                    "continuous_score": json_safe_float(dec["continuous_score"]),
                    "raw_binary_score": json_safe_float(dec["raw_binary_score"]),
                    "raw_continuous_score": json_safe_float(dec["raw_continuous_score"]),
                    "controlling_block": str(dec["controlling_block"]),
                    "controlling_coordinate": str(dec["controlling_coordinate"]),
                    "controlling_facility_idx": ctrl_loc,
                    "controlling_y_val": y_ctrl_val,
                    "controlling_p_hat": json_safe_float(float(st["bin_prob"][ctrl_loc])),
                    "controlling_e_val": json_safe_float(e_ctrl_val),
                    "controlling_e_bar": json_safe_float(e_bar_ctrl),
                    "controlling_mu_e": json_safe_float(float(st["cont_mean"][ctrl_loc])),
                    "controlling_sigma_e": json_safe_float(float(st["cont_std"][ctrl_loc])),
                    "controlling_e_at_zero": bool(e_ctrl_val <= 1e-6),
                    "controlling_e_at_full_e_bar": bool(e_ctrl_val >= e_bar_ctrl - 1e-6),
                    "witness_match_abs_err": json_safe_float(match_err),
                    "_witness_y": wy.tolist(),
                    "_witness_e": [round(float(v), 6) for v in we.tolist()],
                }
            )

        # Rank tasks in ascending order of pool_score (matching np.argsort mergesort!)
        order = np.argsort(np.asarray(pool_scores, dtype=np.float64), kind="mergesort").tolist()
        rank_of: Dict[int, int] = {ti: rank + 1 for rank, ti in enumerate(order)}
        for row in per_task_full:
            row["pool_rank_1based"] = int(rank_of[row["task_index"]])

        ranked_rows = [per_task_full[ti] for ti in order]
        n_cont_ctrl = sum(1 for r in ranked_rows if r["controlling_block"] == "continuous")
        n_bin_ctrl = sum(1 for r in ranked_rows if r["controlling_block"] == "binary")
        tail_start = max(0, (int(k_rank) - 3) if k_rank is not None else max(0, len(ranked_rows) - 5))
        tail_with_witnesses = [
            {
                **{k: v for k, v in r.items() if not k.startswith("_")},
                "witness_y": r["_witness_y"],
                "witness_e": r["_witness_e"],
            }
            for r in ranked_rows[tail_start:]
        ]
        k_row = (
            {
                **{k: v for k, v in ranked_rows[int(k_rank) - 1].items() if not k.startswith("_")},
                "witness_y": ranked_rows[int(k_rank) - 1]["_witness_y"],
                "witness_e": ranked_rows[int(k_rank) - 1]["_witness_e"],
            }
            if (k_rank is not None and 1 <= int(k_rank) <= len(ranked_rows))
            else None
        )
        cont_rows = [r for r in ranked_rows if r["controlling_block"] == "continuous"]
        critical_cal_diagnostics[ck] = {
            "n_cal": len(ranked_rows),
            "order_statistic_k": k_rank,
            "a_b": json_safe_float(a_b_val),
            "a_c": json_safe_float(a_c_val),
            "q_hat_pool": json_safe_float(q_pool),
            "q_hat_adaptive": json_safe_float(q_adapt),
            "a_b_times_q_hat_pool": json_safe_float(a_b_val * q_pool) if math.isfinite(q_pool) else "+inf",
            "a_b_times_q_hat_adaptive": json_safe_float(a_b_val * q_adapt) if math.isfinite(q_adapt) else "+inf",
            "continuous_block_drove_a_b_q_hat_gt_1": bool(
                math.isfinite(q_pool)
                and (a_b_val * q_pool > 1.0)
                and k_row is not None
                and k_row["controlling_block"] == "continuous"
            ),
            "n_tasks_controlled_by_continuous": int(n_cont_ctrl),
            "n_tasks_controlled_by_binary": int(n_bin_ctrl),
            "continuous_controlled_at_zero_count": sum(
                1 for r in cont_rows if r["controlling_e_at_zero"]
            ),
            "continuous_controlled_at_full_e_bar_count": sum(
                1 for r in cont_rows if r["controlling_e_at_full_e_bar"]
            ),
            "adaptive_refinement_trace": cs["quantile_adaptive_hybrid"].get("refinement_trace", []),
            "critical_rank_k_task": k_row,
            "top_tail_critical_tasks": tail_with_witnesses,
            "all_cal_tasks_compact": [
                {
                    "task_index": r["task_index"],
                    "instance_id": r["instance_id"],
                    "pool_rank_1based": r["pool_rank_1based"],
                    "pool_score": r["pool_score"],
                    "adaptive_score": r["adaptive_score"],
                    "binary_score": r["binary_score"],
                    "continuous_score": r["continuous_score"],
                    "controlling_block": r["controlling_block"],
                    "controlling_coordinate": r["controlling_coordinate"],
                    "controlling_y_val": r["controlling_y_val"],
                    "controlling_e_at_zero": r["controlling_e_at_zero"],
                    "controlling_e_at_full_e_bar": r["controlling_e_at_full_e_bar"],
                    "witness_match_abs_err": r["witness_match_abs_err"],
                }
                for r in ranked_rows
            ],
        }

    derived_payload = {
        "derived_provenance": {
            "schema_version": "phase1a_tracka_summary_derived_v1p1",
            "zero_re_solves": True,
            "source_work_dir": str(source_dir),
            "source_raw_summary_sha256": raw_summary_sha256,
            "original_run_id": str(orig_gov["run_id"]),
            "original_run_commit": str(orig_gov["source_commit"]),
            "original_manifest_hash": str(orig_gov["manifest_hash"]),
            "aggregation_commit": resolve_source_commit(args.source_commit),
            **_code_hashes(),
            "derived_utc": datetime.now(timezone.utc).isoformat(),
            "fixes_applied": [
                "P1-2_domain_signature_guard_for_N_BE_W",
                "P1-3_service_separated_N_BE_K_R_global_stat_quality",
                "GPT6Pro_sec3_3_per_target_node_reduction_table",
                "GPT6Pro_sec3_5_exact_execution_unit_core_hour_ledger",
                "GPT6Pro_sec4_1_critical_calibration_coordinate_diagnostics",
            ],
        },
        "domain_signature_equivalence_audit": domain_equiv_audit,
        "breakeven_analysis_v1p1": {
            "marginal_witness_N_BE_W_guarded": guarded_witness_be,
            "service_separated_N_BE_vs_target_only": service_separated_be,
        },
        "per_target_tables": per_target_tables,
        "actual_execution_unit_ledger": actual_execution_unit_ledger,
        "critical_calibration_coordinate_diagnostics": critical_cal_diagnostics,
    }

    out_path = Path(args.summary_out).resolve()
    n_bytes = write_json_atomic(out_path, derived_payload, compact=True)
    if n_bytes >= 1024 * 1024:
        raise RuntimeError(f"Derived v1p1 JSON exceeded 1 MB limit ({n_bytes} bytes): {out_path}")
    out_sha = _file_sha256(out_path)
    print(
        json.dumps(
            {
                "stage": "derived-reaggregate",
                "status": "complete",
                "zero_re_solves": True,
                "source_raw_summary_sha256": raw_summary_sha256,
                "summary_out": str(out_path),
                "summary_bytes": n_bytes,
                "summary_sha256": out_sha,
                "total_core_hours": actual_execution_unit_ledger["total_core_hours"],
                "id_mixed_m50_node_reduction_pool_to_adapt": (
                    per_target_tables["ID_mixed_M50"]["checksum"]["total_node_reduction_pool_to_adapt"]
                    if "ID_mixed_M50" in per_target_tables
                    else None
                ),
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--run-id", default="phase1a_tracka_v1")
    p.add_argument("--source-commit", default="auto")
    p.add_argument("--time-limit", type=float, default=60.0)
    p.add_argument("--mip-rel-gap", type=float, default=1e-4)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--allow-non-cluster-smoke", action="store_true")


def _add_cal_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--delta-cut", type=float, default=None)
    p.add_argument("--beta-cal", type=float, default=0.05)
    p.add_argument("--short-mip-time-limit", type=float, default=2.0)
    p.add_argument("--uniform-batch-budget-sec", type=float, default=180.0)
    p.add_argument("--adaptive-batch-budget-sec", type=float, default=60.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p1s = sub.add_parser("stage1-single", help="Run a single isolated Stage-1 cold MILP solve")
    _add_common_args(p1s)
    p1s.add_argument("--stage1-index", type=int, required=True)
    p1s.add_argument("--out-path", required=True)

    p1 = sub.add_parser("stage1-shard", help="Run a Stage-1 shard of isolated child solves")
    _add_common_args(p1)
    p1.add_argument("--work-dir", required=True)
    p1.add_argument("--start", type=int, default=0)
    p1.add_argument("--end", type=int, default=-1)
    p1.add_argument("--workers", type=int, default=1)

    p2s = sub.add_parser("stage2-single", help="Fit & calibrate one Stage-2 config in isolation")
    _add_common_args(p2s)
    _add_cal_args(p2s)
    p2s.add_argument("--work-dir", required=True)
    p2s.add_argument("--config-idx", type=int, required=True)

    p2 = sub.add_parser("stage2-fit-cal", help="Fit & calibrate Stage-2 configs (single or range/all)")
    _add_common_args(p2)
    _add_cal_args(p2)
    p2.add_argument("--work-dir", required=True)
    p2.add_argument("--config-idx", default="all")
    p2.add_argument("--start", type=int, default=None)
    p2.add_argument("--end", type=int, default=None)
    p2.add_argument("--workers", type=int, default=1)

    p3s = sub.add_parser("stage3-single", help="Evaluate all arms A-H for one Stage-3 target unit")
    _add_common_args(p3s)
    _add_cal_args(p3s)
    p3s.add_argument("--work-dir", required=True)
    p3s.add_argument("--unit-index", type=int, required=True)
    p3s.add_argument("--out-path", required=True)
    p3s.add_argument("--k-samples", type=int, default=DEFAULT_K_SAMPLES)

    p3 = sub.add_parser("stage3-shard", help="Run a Stage-3 shard of isolated target units")
    _add_common_args(p3)
    _add_cal_args(p3)
    p3.add_argument("--work-dir", required=True)
    p3.add_argument("--start", type=int, default=0)
    p3.add_argument("--end", type=int, default=-1)
    p3.add_argument("--workers", type=int, default=1)
    p3.add_argument("--k-samples", type=int, default=DEFAULT_K_SAMPLES)

    pa = sub.add_parser("aggregate", help="Verify all Stage-1/2/3 governance & build compact summary")
    _add_common_args(pa)
    _add_cal_args(pa)
    pa.add_argument("--work-dir", required=True)
    pa.add_argument("--summary-out", default=None)
    pa.add_argument("--k-samples", type=int, default=DEFAULT_K_SAMPLES)

    pd = sub.add_parser(
        "derived-reaggregate",
        help="Zero-resolve derived v1p1 re-aggregation of immutable phase1a_tracka_v1 receipts",
    )
    pd.add_argument("--source-work-dir", required=True)
    pd.add_argument("--summary-out", required=True)
    pd.add_argument("--source-commit", default="auto")
    pd.add_argument("--expected-raw-sha256", default=EXPECTED_V1_RAW_SUMMARY_SHA256)

    args = parser.parse_args()
    if args.subcommand == "stage1-single":
        return cmd_stage1_single(args)
    if args.subcommand == "stage1-shard":
        return cmd_stage1_shard(args)
    if args.subcommand == "stage2-single":
        return cmd_stage2_single(args)
    if args.subcommand == "stage2-fit-cal":
        return cmd_stage2_fit_cal(args)
    if args.subcommand == "stage3-single":
        return cmd_stage3_single(args)
    if args.subcommand == "stage3-shard":
        return cmd_stage3_shard(args)
    if args.subcommand == "aggregate":
        return cmd_aggregate(args)
    if args.subcommand == "derived-reaggregate":
        return cmd_derived_reaggregate(args)
    raise ValueError(args.subcommand)


if __name__ == "__main__":
    raise SystemExit(main())
