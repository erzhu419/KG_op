"""Bounded Round-4 Track A J / Y / YA Cluster Trial Runner (<= 3.0 core-hours, GPT-6 Pro §4.4).

Isolates:
  - J  : Existing joint (y, e) MixedBoxCutDomain (baseline reference)
  - Y  : Frozen L1 predictor, binary-only BinaryAggregateCutDomain (NO continuous e-box!)
  - YA : Frozen L1 predictor, single-witness jointly-calibrated BinaryAggregateCutDomain
         S_YA = max{S_ind/s_ind, S_pair/s_P, S_total/s_T} with public greedy-NN pairs P(C)

Protocol (GPT-6 Pro §4.4 & P1-1..P1-5):
  - Reuses EXISTING frozen train-only L1 predictor and frozen L2N generator from immutable
    `phase1a_tracka_v1` (ZERO retraining, ZERO classifier swap, ZERO discrete CFM retraining).
  - Freezes YA OOF scales (s_ind, s_P, s_T) strictly on the SAME existing train tasks.
  - Fresh disjoint seeds:
      F_primary : 60 NEW cal (20286000..59) + 8 NEW dev (20287000..07)
      F_mixed   : 25 NEW cal (20296000..24) + 8 NEW dev (20297000..07)
  - Native 24/48/32 dimensions; Stage-1 reference cap 60s; Stage-3 6 arms under ONE unified
    30s arm deadline, K=16, true shared CRN proposal stream (L2N y-marginal + metered
    Fixed-y LP completion), randomized arm execution order INCLUDING Online-Cold per target:
      1. Online-Cold
      2. J-Cut-Only
      3. Y-Cut-Only
      4. YA-Cut-Only
      5. FullDom-Qy-LPComp
      6. YA-Qy-LPComp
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

from experiments.run_phase1a_tracka_cluster import (
    ALLOWED_CLUSTER_NODES,
    MAX_WORKERS_PER_NODE,
    _cost_to_dict,
    _deterministic_seed,
    _file_sha256,
    _peak_rss_mb,
    _rel_gap_to_l_ref,
    _restricted_incumbent_gap,
    _stats_with_inf,
    _truth_record_from_dict,
    _truth_record_to_dict,
    json_safe_float,
    parse_safe_float,
    resolve_source_commit,
    sanitize_json,
    write_json_atomic,
)
from src.benchmarks.track_a_2sp_cflp import (
    TrackACFLPInstance,
    build_structured_context,
    verify_first_stage_lp_recourse,
)
from src.benchmarks.track_a_phase1a_adapter import (
    SharedCRNProposalStream,
    build_phase1a_tracka_manifest,
    build_ya_trial_manifest,
    exact_vector_hash,
    first_hit_from_events,
    freeze_binary_aggregate_scales_on_train_fold,
    freeze_joint_score_scales_on_train_fold,
    instantiate_phase1a_instance,
    run_binary_aggregate_witness_calibration_suite,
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
from src.stalactite.calibration import derive_public_facility_pairs
from src.stalactite.explicit_cuts import (
    BinaryAggregateCutDomain,
    FullDomainCut,
    MixedBoxCutDomain,
    compute_domain_signature_hash,
    estimate_region_mass,
)
from src.stalactite.monotone_relaxation import MonotoneRegionTracker
from src.stalagmite.l1_parametric_law import L1ParametricLaw
from src.stalagmite.l2_neural_cfm import L2NeuralCFM

HARD_CORE_HOUR_CAP: float = 3.0
DEFAULT_SOURCE_V1_DIR = "/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster/phase1a_tracka_v1"
ARM_NAMES: Tuple[str, ...] = (
    "Online-Cold",
    "J-Cut-Only",
    "Y-Cut-Only",
    "YA-Cut-Only",
    "FullDom-Qy-LPComp",
    "YA-Qy-LPComp",
)


def _ya_code_hashes() -> Dict[str, str]:
    return {
        "calibration_sha256": _file_sha256(REPO_ROOT / "src" / "stalactite" / "calibration.py"),
        "explicit_cuts_sha256": _file_sha256(REPO_ROOT / "src" / "stalactite" / "explicit_cuts.py"),
        "adapter_sha256": _file_sha256(REPO_ROOT / "src" / "benchmarks" / "track_a_phase1a_adapter.py"),
        "ya_runner_sha256": _file_sha256(Path(__file__).resolve()),
    }


def effective_delta_cut(delta_cut: Optional[float], smoke: bool) -> float:
    if delta_cut is not None:
        return float(delta_cut)
    return 0.20 if smoke else 0.05


def build_manifest(smoke: bool = False) -> List[Dict[str, Any]]:
    if smoke:
        return build_ya_trial_manifest(
            n_primary_cal=5,
            n_primary_dev=2,
            n_mixed_cal=5,
            n_mixed_dev=2,
            n_fac=6,
            n_cust=12,
            n_scen=4,
            n_regions=3,
        )
    return build_ya_trial_manifest(
        n_primary_cal=60,
        n_primary_dev=8,
        n_mixed_cal=25,
        n_mixed_dev=8,
        n_fac=24,
        n_cust=48,
        n_scen=32,
        n_regions=6,
    )


def build_stage2_families() -> List[Dict[str, Any]]:
    return [
        {
            "family_idx": 0,
            "family_id": "F_primary",
            "cal_role": "ya_primary_cal",
            "dev_role": "ya_primary_dev",
            "v1_train_role": "primary_train",
            "v1_config_key": "F_primary_M120",
            "v1_m_trn": 60,
        },
        {
            "family_idx": 1,
            "family_id": "F_mixed",
            "cal_role": "ya_mixed_cal",
            "dev_role": "ya_mixed_dev",
            "v1_train_role": "mixed_train",
            "v1_config_key": "F_mixed_M50",
            "v1_m_trn": 25,
        },
    ]


def build_stage3_units(manifest: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_role: Dict[str, List[Dict[str, Any]]] = {}
    for row in manifest:
        by_role.setdefault(str(row["role"]), []).append(row)
    for rows in by_role.values():
        rows.sort(key=lambda r: int(r["role_index"]))

    units: List[Dict[str, Any]] = []
    u_idx = 0
    for fam in build_stage2_families():
        for sp in by_role[fam["dev_role"]]:
            units.append(
                {
                    "unit_index": u_idx,
                    "family_idx": int(fam["family_idx"]),
                    "family_id": str(fam["family_id"]),
                    "stage1_index": int(sp["stage1_index"]),
                    "instance_id": str(sp["instance_id"]),
                    "role": str(sp["role"]),
                    "role_index": int(sp["role_index"]),
                    "seed": int(sp["seed"]),
                }
            )
            u_idx += 1
    return units


def build_ya_governance(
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
        "suite": "round4_tracka_ya_smoke" if smoke else "round4_tracka_ya",
        "stage": str(stage),
        "smoke": bool(smoke),
        "manifest_hash": str(manifest_hash),
        "source_commit": str(source_commit),
        **_ya_code_hashes(),
        "spec_params": sanitize_json(spec_params),
    }


def verify_ya_governance(record: Dict[str, Any], expected: Dict[str, Any], label: str) -> None:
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
        "calibration_sha256",
        "explicit_cuts_sha256",
        "adapter_sha256",
        "ya_runner_sha256",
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
# Stage 1: Fresh Disjoint Reference MILP Solves (60s cap)
# ---------------------------------------------------------------------------

def _stage1_spec_params(spec: Dict[str, Any], ref_time_limit: float, mip_rel_gap: float) -> Dict[str, Any]:
    return {
        **spec,
        "ref_time_limit": float(ref_time_limit),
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
    gov = build_ya_governance(
        stage="stage1",
        run_id=args.run_id,
        manifest_hash=manifest_hash,
        source_commit=source_commit,
        smoke=args.smoke,
        spec_params=_stage1_spec_params(spec, float(args.ref_time_limit), float(args.mip_rel_gap)),
    )

    inst = instantiate_phase1a_instance(spec)
    record, tel = solve_milp_with_discovery(
        inst,
        time_limit=float(args.ref_time_limit),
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
    raw_tk2 = first_hit_from_events(events, 1.02 * l_ref) if (math.isfinite(l_ref) and l_ref > 0.0) else math.inf
    t_k_2pct = build_s + raw_tk2 if math.isfinite(raw_tk2) else math.inf
    t_cert_2pct = build_s + float(tel["T_cert_2pct"]) if math.isfinite(tel["T_cert_2pct"]) else math.inf
    t_gap_2pct = build_s + float(tel["T_gap_2pct"]) if math.isfinite(tel["T_gap_2pct"]) else math.inf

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
        "T_K_2pct": json_safe_float(t_k_2pct),
        "T_cert_2pct": json_safe_float(t_cert_2pct),
        "T_gap_2pct": json_safe_float(t_gap_2pct),
        "mip_node_count": int(tel["mip_node_count"]),
        "expansion_summary": tel["expansion_summary"],
        "peak_rss_mb": json_safe_float(_peak_rss_mb()),
        "runtime_metadata": collect_runtime_metadata(),
    }

    write_json_atomic(Path(args.out_path), payload)
    print(
        json.dumps(
            {
                "stage": "ya-stage1-single",
                "stage1_index": idx,
                "instance_id": spec["instance_id"],
                "status": record.status,
                "total_wall_sec": payload["total_wall_sec"],
                "mip_node_count": payload["mip_node_count"],
            }
        ),
        flush=True,
    )
    return 0


def cmd_stage1_shard(args: argparse.Namespace) -> int:
    node = socket.gethostname().split(".")[0]
    if not (args.smoke or args.allow_non_cluster_smoke) and node not in ALLOWED_CLUSTER_NODES:
        raise RuntimeError(f"YA trial Stage-1 shards MUST run on node001-node006, got {node}")

    manifest = build_manifest(smoke=args.smoke)
    manifest_hash = compute_manifest_hash(manifest)
    source_commit = resolve_source_commit(args.source_commit)

    start = int(args.start)
    end = len(manifest) if int(args.end) < 0 else int(args.end)
    if not (0 <= start < end <= len(manifest)):
        raise ValueError(f"Invalid stage1 range [{start}, {end}) for {len(manifest)} items")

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
    pending: List[int] = []
    failures: List[Dict[str, Any]] = []
    total_items = end - start

    for idx in range(start, end):
        out_file = raw_dir / f"inst_{idx:03d}.json"
        if out_file.exists():
            exp_gov = build_ya_governance(
                stage="stage1",
                run_id=args.run_id,
                manifest_hash=manifest_hash,
                source_commit=source_commit,
                smoke=args.smoke,
                spec_params=_stage1_spec_params(
                    manifest[idx], float(args.ref_time_limit), float(args.mip_rel_gap)
                ),
            )
            verify_ya_governance(json.loads(out_file.read_text(encoding="utf-8")), exp_gov, f"s1-resume inst_{idx:03d}")
            skipped.append(idx)
            completed.append(idx)
        else:
            pending.append(idx)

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
            "--ref-time-limit",
            str(args.ref_time_limit),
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
                                "unit": "ya_stage1_instance",
                                "elapsed_seconds": round(time.monotonic() - t0, 3),
                            }
                        ),
                        flush=True,
                    )
                else:
                    failures.append({"stage1_index": idx, "returncode": rc, "tail": tail})

    receipt = {
        "stage": "ya-stage1-shard",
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
# Stage 2: Load Frozen v1 Predictors/L2N + Freeze YA Train OOF Scales + Calibrate J/Y/YA
# ---------------------------------------------------------------------------

def _stage2_spec_params(
    fam: Dict[str, Any],
    *,
    ref_time_limit: float,
    mip_rel_gap: float,
    delta_cut: float,
    beta_cal: float,
    short_mip_time_limit: float,
    adaptive_batch_budget_sec: float,
) -> Dict[str, Any]:
    return {
        "family_idx": int(fam["family_idx"]),
        "family_id": str(fam["family_id"]),
        "v1_config_key": str(fam["v1_config_key"]),
        "ref_time_limit": float(ref_time_limit),
        "mip_rel_gap": float(mip_rel_gap),
        "relative_gap_r": 0.02,
        "delta_cut": float(delta_cut),
        "beta_cal": float(beta_cal),
        "short_mip_time_limit": float(short_mip_time_limit),
        "adaptive_batch_budget_sec": float(adaptive_batch_budget_sec),
    }


def _load_verified_ya_stage1(
    work_dir: Path,
    spec: Dict[str, Any],
    *,
    run_id: str,
    manifest_hash: str,
    source_commit: str,
    smoke: bool,
    ref_time_limit: float,
    mip_rel_gap: float,
) -> Dict[str, Any]:
    idx = int(spec["stage1_index"])
    path = work_dir / "stage1_raw" / f"inst_{idx:03d}.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing YA Stage-1 file: {path}")
    rec = json.loads(path.read_text(encoding="utf-8"))
    exp_gov = build_ya_governance(
        stage="stage1",
        run_id=run_id,
        manifest_hash=manifest_hash,
        source_commit=source_commit,
        smoke=smoke,
        spec_params=_stage1_spec_params(spec, ref_time_limit, mip_rel_gap),
    )
    verify_ya_governance(rec, exp_gov, f"load-ya-s1 inst_{idx:03d}")
    return rec


def cmd_stage2_single(args: argparse.Namespace) -> int:
    torch.set_num_threads(1)
    t_s2_0 = time.perf_counter()
    manifest = build_manifest(smoke=args.smoke)
    manifest_hash = compute_manifest_hash(manifest)
    source_commit = resolve_source_commit(args.source_commit)
    families = build_stage2_families()

    f_idx = int(args.family_idx)
    if not (0 <= f_idx < len(families)):
        raise ValueError(f"family_idx={f_idx} out of [0, {len(families)})")
    fam = families[f_idx]
    eff_delta = effective_delta_cut(args.delta_cut, args.smoke)

    work_dir = Path(args.work_dir).resolve()
    cal_dir = work_dir / "stage2_cal"
    cal_dir.mkdir(parents=True, exist_ok=True)

    gov = build_ya_governance(
        stage="stage2",
        run_id=args.run_id,
        manifest_hash=manifest_hash,
        source_commit=source_commit,
        smoke=args.smoke,
        spec_params=_stage2_spec_params(
            fam,
            ref_time_limit=float(args.ref_time_limit),
            mip_rel_gap=float(args.mip_rel_gap),
            delta_cut=eff_delta,
            beta_cal=float(args.beta_cal),
            short_mip_time_limit=float(args.short_mip_time_limit),
            adaptive_batch_budget_sec=float(args.adaptive_batch_budget_sec),
        ),
    )

    # 1) Load frozen L1 & L2N + train fold (either from immutable phase1a_tracka_v1 or tiny local smoke train)
    if args.smoke:
        # Self-contained tiny 6/12/4 smoke train fold (strictly disjoint seeds 20289000.. / 20299000..)
        sm_base = 20289000 if fam["family_id"] == "F_primary" else 20299000
        exp_cap = 0.20 if fam["family_id"] == "F_primary" else 0.40
        lam_e = 1.0 if fam["family_id"] == "F_primary" else 2.5
        trn_insts: List[TrackACFLPInstance] = []
        trn_ctxs: List[StructuredContext] = []
        trn_sols: List[np.ndarray] = []
        for k in range(4):
            sp_tr = {
                "instance_id": f"smoke_trn_{fam['family_id']}_{k:02d}",
                "seed": sm_base + k,
                "gamma": 1.35,
                "lambda_F": 2.5,
                "xi": 0.03,
                "expansion_cap_ratio": exp_cap,
                "lambda_E": lam_e,
                "demand_multiplier": 1.0,
                "n_fac": 6,
                "n_cust": 12,
                "n_scen": 4,
                "n_regions": 3,
            }
            inst_tr = instantiate_phase1a_instance(sp_tr)
            rec_tr, _ = solve_milp_with_discovery(
                inst_tr, time_limit=10.0, mip_rel_gap=1e-4, random_seed=sp_tr["seed"]
            )
            assert rec_tr.primal_solution is not None
            trn_insts.append(inst_tr)
            trn_ctxs.append(build_structured_context(inst_tr))
            trn_sols.append(rec_tr.primal_solution.copy())

        l1 = L1ParametricLaw(max_rank=4, ridge_alpha=1.0, min_std=0.03)
        l1.fit(trn_ctxs, trn_sols, encode_fn=None, rng=make_rng(101 + f_idx))
        l2n = L2NeuralCFM(
            space_mode="latent_r", latent_r=4, hidden_dim=32, n_epochs=20, ode_solver="heun", ode_steps=6
        )
        l2n.fit(trn_ctxs, trn_sols, encode_fn=None, rng=make_rng(201 + f_idx))
        j_scales = freeze_joint_score_scales_on_train_fold(trn_ctxs, trn_sols, max_rank=4)
        a_b = float(j_scales["a_b"])
        a_c = float(j_scales["a_c"])
        ya_scales = freeze_binary_aggregate_scales_on_train_fold(
            trn_insts, trn_ctxs, trn_sols, max_rank=4
        )
        source_pkl_sha256 = "smoke_in_memory"
        source_pkl_path_str = "smoke_in_memory"
    else:
        source_v1_dir = Path(args.source_v1_dir).resolve()
        pkl_path = source_v1_dir / "stage2_models" / f"{fam['v1_config_key']}.pkl"
        if not pkl_path.exists():
            raise FileNotFoundError(f"Missing frozen v1 Stage-2 pickle: {pkl_path}")
        source_pkl_sha256 = _file_sha256(pkl_path)
        source_pkl_path_str = str(pkl_path)
        with open(pkl_path, "rb") as fh:
            v1_bundle = pickle.load(fh)

        l1 = v1_bundle["models"]["L1"]
        l2n = v1_bundle["models"]["L2N"]
        a_b = float(v1_bundle["a_b"])
        a_c = float(v1_bundle["a_c"])

        # Reconstruct exact frozen training set from immutable v1 stage1_raw (ZERO re-solves!)
        v1_manifest = build_phase1a_tracka_manifest()
        v1_train_specs = sorted(
            [m for m in v1_manifest if m["role"] == fam["v1_train_role"]],
            key=lambda r: int(r["role_index"]),
        )[: int(fam["v1_m_trn"])]
        expected_ids = list(v1_bundle["train_instance_ids"])
        if [str(s["instance_id"]) for s in v1_train_specs] != expected_ids:
            raise RuntimeError(f"Train instance IDs mismatch vs frozen v1 bundle for {fam['family_id']}")

        trn_insts = []
        trn_ctxs = []
        trn_sols = []
        for sp_tr in v1_train_specs:
            s1_p = source_v1_dir / "stage1_raw" / f"inst_{int(sp_tr['stage1_index']):03d}.json"
            s1_rec = json.loads(s1_p.read_text(encoding="utf-8"))
            tr_obj = _truth_record_from_dict(s1_rec["truth_record"])
            if tr_obj.primal_solution is None:
                raise RuntimeError(f"Missing primal solution in v1 train record {sp_tr['instance_id']}")
            inst_tr = instantiate_phase1a_instance(sp_tr)
            trn_insts.append(inst_tr)
            trn_ctxs.append(build_structured_context(inst_tr))
            trn_sols.append(tr_obj.primal_solution.copy())

        ya_scales = freeze_binary_aggregate_scales_on_train_fold(
            trn_insts,
            trn_ctxs,
            trn_sols,
            ridge_alpha=1.0,
            max_rank=8,
            min_std=0.03,
            tail_quantile=0.90,
        )

    s_ind = float(ya_scales["s_ind"])
    s_pair = float(ya_scales["s_pair"])
    s_total = float(ya_scales["s_total"])

    # 2) Load fresh disjoint calibration instances from THIS trial's Stage-1
    cal_specs = sorted(
        [m for m in manifest if m["role"] == fam["cal_role"]],
        key=lambda r: int(r["role_index"]),
    )
    cal_insts: List[TrackACFLPInstance] = []
    cal_ctxs: List[StructuredContext] = []
    cal_truths: List[TruthRecord] = []
    cal_pools: List[List[np.ndarray]] = []
    cal_ids: List[str] = []
    cal_archive_sec = 0.0
    for sp in cal_specs:
        s1 = _load_verified_ya_stage1(
            work_dir,
            sp,
            run_id=args.run_id,
            manifest_hash=manifest_hash,
            source_commit=source_commit,
            smoke=args.smoke,
            ref_time_limit=float(args.ref_time_limit),
            mip_rel_gap=float(args.mip_rel_gap),
        )
        inst = instantiate_phase1a_instance(sp)
        cal_insts.append(inst)
        cal_ctxs.append(build_structured_context(inst))
        cal_truths.append(_truth_record_from_dict(s1["truth_record"]))
        cal_pools.append([np.asarray(v, dtype=np.float64) for v in s1["incumbent_pool"]])
        cal_ids.append(str(sp["instance_id"]))
        cal_archive_sec += parse_safe_float(s1["total_wall_sec"])

    # 3) Build score specs for J, Y, YA using IDENTICAL frozen L1 predictor
    t_pred0 = time.perf_counter()
    specs_J: List[Dict[str, Any]] = []
    specs_Y: List[Dict[str, Any]] = []
    specs_YA: List[Dict[str, Any]] = []
    for inst, ctx in zip(cal_insts, cal_ctxs):
        st = l1.predict_marginal_stats(ctx)
        pairs_i = derive_public_facility_pairs(facility_coords=inst.facility_coords)
        specs_J.append(
            {
                "bin_pred": st["bin_prob"],
                "cont_pred": st["cont_mean"],
                "cont_scale": st["cont_std"],
                "a_b": a_b,
                "a_c": a_c,
            }
        )
        specs_Y.append(
            {
                "bin_pred": st["bin_prob"],
                "pairs": (),
                "include_total": False,
                "s_ind": 1.0,
                "s_pair": 1.0,
                "s_total": 1.0,
            }
        )
        specs_YA.append(
            {
                "bin_pred": st["bin_prob"],
                "pairs": pairs_i,
                "include_total": True,
                "s_ind": s_ind,
                "s_pair": s_pair,
                "s_total": s_total,
            }
        )
    cal_pred_sec = time.perf_counter() - t_pred0

    # 4) Calibrate J, Y, YA on the EXACT same fresh calibration set (Pool-only + Quantile-Adaptive Hybrid)
    cal_J = run_witness_calibration_suite(
        cal_insts,
        cal_truths,
        cal_pools,
        specs_J,
        relative_gap_r=0.02,
        delta_cut=eff_delta,
        beta_cal=float(args.beta_cal),
        short_mip_time_limit=float(args.short_mip_time_limit),
        uniform_batch_budget_sec=0.0,  # Bounded trial: Pool + Quantile-Adaptive Hybrid only
        adaptive_batch_budget_sec=float(args.adaptive_batch_budget_sec),
    )
    cal_Y = run_binary_aggregate_witness_calibration_suite(
        cal_insts,
        cal_truths,
        cal_pools,
        specs_Y,
        relative_gap_r=0.02,
        delta_cut=eff_delta,
        beta_cal=float(args.beta_cal),
        short_mip_time_limit=float(args.short_mip_time_limit),
        adaptive_batch_budget_sec=float(args.adaptive_batch_budget_sec),
        run_uniform=False,
    )
    cal_YA = run_binary_aggregate_witness_calibration_suite(
        cal_insts,
        cal_truths,
        cal_pools,
        specs_YA,
        relative_gap_r=0.02,
        delta_cut=eff_delta,
        beta_cal=float(args.beta_cal),
        short_mip_time_limit=float(args.short_mip_time_limit),
        adaptive_batch_budget_sec=float(args.adaptive_batch_budget_sec),
        run_uniform=False,
    )

    stage2_wall_sec = time.perf_counter() - t_s2_0

    bundle = {
        "family": fam,
        "run_governance": gov,
        "source_v1_pkl_path": source_pkl_path_str,
        "source_v1_pkl_sha256": source_pkl_sha256,
        "models": {"L1": l1, "L2N": l2n},
        "J_scales": {"a_b": a_b, "a_c": a_c},
        "YA_scales": ya_scales,
        "cal_suites": {"J": cal_J, "Y": cal_Y, "YA": cal_YA},
        "cal_instance_ids": cal_ids,
        "cal_archive_sec": cal_archive_sec,
        "cal_pred_sec": cal_pred_sec,
        "stage2_wall_sec": stage2_wall_sec,
    }

    pkl_out = cal_dir / f"{fam['family_id']}_bundle.pkl"
    tmp_pkl = pkl_out.with_name(pkl_out.name + f".tmp.{os.getpid()}")
    with open(tmp_pkl, "wb") as fh:
        pickle.dump(bundle, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_pkl.replace(pkl_out)

    cal_json = {
        "family": fam,
        "node": socket.gethostname().split(".")[0],
        "run_governance": gov,
        "source_v1_pkl_path": source_pkl_path_str,
        "source_v1_pkl_sha256": source_pkl_sha256,
        "J_scales": {"a_b": json_safe_float(a_b), "a_c": json_safe_float(a_c)},
        "YA_scales": ya_scales,
        "cal_instance_ids": cal_ids,
        "cal_archive_sec": json_safe_float(cal_archive_sec),
        "cal_pred_sec": json_safe_float(cal_pred_sec),
        "stage2_wall_sec": json_safe_float(stage2_wall_sec),
        "cal_suites": {"J": cal_J, "Y": cal_Y, "YA": cal_YA},
        "peak_rss_mb": json_safe_float(_peak_rss_mb()),
    }
    write_json_atomic(cal_dir / f"{fam['family_id']}_cal.json", cal_json)

    print(
        json.dumps(
            {
                "stage": "ya-stage2-single",
                "family_id": fam["family_id"],
                "q_J": cal_J["quantile_adaptive_hybrid"]["split_conformal"]["q_hat"],
                "q_Y": cal_Y["quantile_adaptive_hybrid"]["split_conformal"]["q_hat"],
                "q_YA": cal_YA["quantile_adaptive_hybrid"]["split_conformal"]["q_hat"],
                "s_ind": round(s_ind, 5),
                "s_pair": round(s_pair, 5),
                "s_total": round(s_total, 5),
                "stage2_wall_sec": round(stage2_wall_sec, 4),
            }
        ),
        flush=True,
    )
    return 0


def cmd_stage2_cal(args: argparse.Namespace) -> int:
    node = socket.gethostname().split(".")[0]
    if not (args.smoke or args.allow_non_cluster_smoke) and node not in ALLOWED_CLUSTER_NODES:
        raise RuntimeError(f"YA trial Stage-2 MUST run on node001-node006, got {node}")

    families = build_stage2_families()
    start = int(args.start)
    end = len(families) if int(args.end) < 0 else int(args.end)
    if not (0 <= start < end <= len(families)):
        raise ValueError(f"Invalid stage2 range [{start}, {end}) for {len(families)} families")

    manifest = build_manifest(smoke=args.smoke)
    manifest_hash = compute_manifest_hash(manifest)
    source_commit = resolve_source_commit(args.source_commit)
    eff_delta = effective_delta_cut(args.delta_cut, args.smoke)

    work_dir = Path(args.work_dir).resolve()
    logs_dir = work_dir / "stage2_logs"
    shards_dir = work_dir / "shards"
    for d in (logs_dir, shards_dir):
        d.mkdir(parents=True, exist_ok=True)

    child_env = os.environ.copy()
    child_env["OMP_NUM_THREADS"] = "1"
    child_env["MKL_NUM_THREADS"] = "1"
    child_env["OPENBLAS_NUM_THREADS"] = "1"
    child_env["NUMEXPR_NUM_THREADS"] = "1"
    child_env["CUDA_VISIBLE_DEVICES"] = ""
    child_env["PYTHONPATH"] = str(REPO_ROOT)
    child_env["BMP_SOURCE_COMMIT"] = source_commit

    t0 = time.monotonic()
    completed: List[int] = []
    failures: List[Dict[str, Any]] = []
    eff_workers = max(1, min(int(args.workers), MAX_WORKERS_PER_NODE, end - start))

    def _run_fam(fi: int) -> Tuple[int, int, str]:
        fam = families[fi]
        log_file = logs_dir / f"fam_{fi:02d}_{fam['family_id']}.log"
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "stage2-single",
            "--run-id",
            str(args.run_id),
            "--source-commit",
            str(source_commit),
            "--work-dir",
            str(work_dir),
            "--source-v1-dir",
            str(args.source_v1_dir),
            "--family-idx",
            str(fi),
            "--ref-time-limit",
            str(args.ref_time_limit),
            "--mip-rel-gap",
            str(args.mip_rel_gap),
            "--delta-cut",
            str(eff_delta),
            "--beta-cal",
            str(args.beta_cal),
            "--short-mip-time-limit",
            str(args.short_mip_time_limit),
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
        return fi, proc.returncode, (proc.stderr or proc.stdout)[-800:]

    with ThreadPoolExecutor(max_workers=eff_workers) as pool:
        futs = {pool.submit(_run_fam, fi): fi for fi in range(start, end)}
        for fut in as_completed(futs):
            fi, rc, tail = fut.result()
            if rc == 0:
                completed.append(fi)
            else:
                failures.append({"family_idx": fi, "returncode": rc, "tail": tail})

    receipt = {
        "stage": "ya-stage2-cal",
        "status": "complete" if not failures else "failed",
        "run_id": args.run_id,
        "manifest_hash": manifest_hash,
        "source_commit": source_commit,
        "node": node,
        "start": start,
        "end": end,
        "completed": sorted(completed),
        "failures": failures,
        "wall_sec": json_safe_float(time.monotonic() - t0),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json_atomic(shards_dir / f"stage2_shard_{start:02d}_{end:02d}.json", receipt)
    print(json.dumps(receipt), flush=True)
    return 0 if not failures else 1


# ---------------------------------------------------------------------------
# Stage 3: 6-Arm Randomized Block Evaluation (Unified 30s Arm Deadline)
# ---------------------------------------------------------------------------

def _stage3_spec_params(
    unit: Dict[str, Any],
    *,
    ref_time_limit: float,
    arm_time_limit: float,
    mip_rel_gap: float,
    delta_cut: float,
    beta_cal: float,
    k_samples: int,
) -> Dict[str, Any]:
    return {
        **unit,
        "ref_time_limit": float(ref_time_limit),
        "arm_time_limit": float(arm_time_limit),
        "mip_rel_gap": float(mip_rel_gap),
        "delta_cut": float(delta_cut),
        "beta_cal": float(beta_cal),
        "k_samples": int(k_samples),
    }


def _check_any_pool_k2pct_in_r(
    inst: TrackACFLPInstance,
    cut_domain: CutDomain,
    cold_truth: TruthRecord,
    cold_pool: List[np.ndarray],
    l_ref: float,
    pool_obj_cache: Dict[bytes, float],
) -> bool:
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


def _arm_rel_time(mono_ts: Optional[float], t_arm0: float, arm_limit: float) -> float:
    if mono_ts is None or not math.isfinite(float(mono_ts)):
        return math.inf
    rel = float(mono_ts) - float(t_arm0)
    return rel if (0.0 <= rel <= float(arm_limit) + 1e-9) else math.inf


def _censor_arm_time(t_val: float, arm_limit: float) -> float:
    return float(t_val) if (math.isfinite(t_val) and t_val <= float(arm_limit) + 1e-9) else math.inf


def _run_online_cold_arm(
    *,
    inst: TrackACFLPInstance,
    l_ref: float,
    arm_time_limit: float,
    mip_rel_gap: float,
    seed: int,
    r_cut: float = 0.01,
    r_target: float = 0.02,
) -> Dict[str, Any]:
    """Fresh online cold full-domain HiGHS MILP inside the randomized target block (P1-B/P1-C)."""
    t_arm0 = time.perf_counter()
    deadline_mono = t_arm0 + float(arm_time_limit)
    k2_thresh = 1.02 * l_ref if (math.isfinite(l_ref) and l_ref > 0.0) else math.inf
    rec, tel = solve_milp_with_discovery(
        inst,
        time_limit=arm_time_limit,
        mip_rel_gap=mip_rel_gap,
        random_seed=seed,
        warmstart_x=None,
        cut_constraints=None,
        is_restricted_domain=False,
        r_cut=r_cut,
        r_target=r_target,
        region_epoch=0,
        deadline_monotonic=deadline_mono,
    )
    assert rec.is_restricted_domain is False
    raw_tk2 = first_hit_from_events(tel["incumbent_events"], k2_thresh)
    tk2 = _censor_arm_time(
        float(tel["build_sec"]) + raw_tk2 if math.isfinite(raw_tk2) else math.inf,
        arm_time_limit,
    )
    t_cert_g2 = _arm_rel_time(tel.get("t_cert_global_2pct_monotonic"), t_arm0, arm_time_limit)
    t_cert_stat = _arm_rel_time(tel.get("t_cert_stat_target_monotonic"), t_arm0, arm_time_limit)
    delivered_g2 = bool(tel.get("delivered_global_2pct_within_deadline") and math.isfinite(t_cert_g2))
    delivered_stat = bool(tel.get("delivered_stat_within_deadline") and math.isfinite(t_cert_stat))
    p_val = float(rec.primal_value)
    obs_wall = time.perf_counter() - t_arm0
    return {
        "arm_role": "online_cold_baseline",
        "validity_kind": ValidityKind.DETERMINISTIC.value,
        "arm_time_limit_sec": json_safe_float(arm_time_limit),
        "is_restricted_domain": False,
        "bound_scope": str(tel["bound_scope"]),
        "region_epoch": int(tel["region_epoch"]),
        "status": str(rec.status),
        "primal_value": json_safe_float(p_val),
        "solver_primal_value": json_safe_float(p_val),
        "achieved_primal_U": json_safe_float(tel["achieved_primal_U"]),
        "achieved_dual_L": json_safe_float(tel["achieved_dual_L"]),
        "actual_gap": json_safe_float(tel["actual_gap"]),
        "returned_subject_hash": exact_vector_hash(rec.primal_solution),
        "returned_in_R": bool(rec.primal_solution is not None),
        "returned_source": "online_cold_solver_incumbent" if rec.primal_solution is not None else "none",
        "dual_bound": json_safe_float(rec.dual_bound),
        "restricted_dual_bound": None,
        "restricted_gap": None,
        "rel_gap_to_L_ref": json_safe_float(_rel_gap_to_l_ref(p_val, l_ref)),
        "hit_K_2pct": bool(math.isfinite(tk2)),
        "T_K_2pct": json_safe_float(tk2),
        "T_cert_2pct": json_safe_float(t_cert_g2),
        "t_cert_global_2pct": json_safe_float(t_cert_g2),
        "t_cert_stat_target": json_safe_float(t_cert_stat),
        "delivered_global_2pct_within_deadline": delivered_g2,
        "delivered_stat_within_deadline": delivered_stat,
        "total_wall_sec": json_safe_float(obs_wall),
        "observed_wall_sec": json_safe_float(obs_wall),
        "accounted_standalone_sec": json_safe_float(obs_wall),
        "solver_run_sec": json_safe_float(tel["solver_run_sec"]),
        "mip_node_count": int(tel["mip_node_count"]),
        "cost_breakdown": _cost_to_dict(
            CostBreakdown(
                oracle_calls=1,
                wall_sec=obs_wall,
                subsolve_sec=obs_wall,
            )
        ),
    }


def _run_fresh_cut_only_arm(
    *,
    inst: TrackACFLPInstance,
    cut_domain: CutDomain,
    q_hat: float,
    geometry_tag: str,
    l_ref: float,
    arm_time_limit: float,
    mip_rel_gap: float,
    seed: int,
    r_cut: float = 0.01,
    r_target: float = 0.02,
) -> Dict[str, Any]:
    """Run fresh Cut-Only MILP under unified arm_time_limit with single deadline_monotonic (P1-B/P1-C)."""
    t_arm0 = time.perf_counter()
    deadline_mono = t_arm0 + float(arm_time_limit)
    k2_thresh = 1.02 * l_ref if (math.isfinite(l_ref) and l_ref > 0.0) else math.inf
    dom_sig = compute_domain_signature_hash(cut_domain)
    tracker = MonotoneRegionTracker(initial_domain=cut_domain, initial_q_hat=q_hat)
    fell_back_init = bool(getattr(cut_domain, "fell_back_to_full_domain", False))
    is_active = math.isfinite(q_hat) and not fell_back_init

    if not is_active:
        tracker.fallback_to_full_domain(reason="infinite_calibrated_q_hat")
        rec, tel = solve_milp_with_discovery(
            inst,
            time_limit=arm_time_limit,
            mip_rel_gap=mip_rel_gap,
            random_seed=seed,
            warmstart_x=None,
            cut_constraints=None,
            is_restricted_domain=False,
            r_cut=r_cut,
            r_target=r_target,
            region_epoch=0,
            deadline_monotonic=deadline_mono,
        )
        raw_tk2 = first_hit_from_events(tel["incumbent_events"], k2_thresh)
        tk2 = _censor_arm_time(
            float(tel["build_sec"]) + raw_tk2 if math.isfinite(raw_tk2) else math.inf,
            arm_time_limit,
        )
        t_cert_g2 = _arm_rel_time(tel.get("t_cert_global_2pct_monotonic"), t_arm0, arm_time_limit)
        t_cert_stat = _arm_rel_time(tel.get("t_cert_stat_target_monotonic"), t_arm0, arm_time_limit)
        delivered_g2 = bool(tel.get("delivered_global_2pct_within_deadline") and math.isfinite(t_cert_g2))
        delivered_stat = bool(tel.get("delivered_stat_within_deadline") and math.isfinite(t_cert_stat))
        p_val = float(rec.primal_value)
        k2_ret = bool(math.isfinite(p_val) and math.isfinite(k2_thresh) and p_val <= k2_thresh + 1e-9)
        obs_wall = time.perf_counter() - t_arm0
        return {
            "geometry_tag": geometry_tag,
            "validity_kind": ValidityKind.FINITE_SAMPLE.value,
            "q_hat": json_safe_float(q_hat),
            "domain_signature_hash": dom_sig,
            "arm_time_limit_sec": json_safe_float(arm_time_limit),
            "remaining_budget_before_fallback_sec": None,
            "fell_back_to_full_domain": True,
            "fallback_reason": "infinite_calibrated_q_hat",
            "is_restricted_domain": False,
            "bound_scope": str(tel["bound_scope"]),
            "region_epoch": int(tel["region_epoch"]),
            "status": str(rec.status),
            "primal_value": json_safe_float(p_val),
            "solver_primal_value": json_safe_float(p_val),
            "achieved_primal_U": json_safe_float(tel["achieved_primal_U"]),
            "achieved_dual_L": json_safe_float(tel["achieved_dual_L"]),
            "actual_gap": json_safe_float(tel["actual_gap"]),
            "returned_subject_hash": exact_vector_hash(rec.primal_solution),
            "returned_in_R": bool(rec.primal_solution is not None),
            "returned_source": "full_domain_solver_incumbent" if rec.primal_solution is not None else "none",
            "dual_bound": json_safe_float(rec.dual_bound),
            "restricted_dual_bound": None,
            "restricted_gap": None,
            "rel_gap_to_L_ref": json_safe_float(_rel_gap_to_l_ref(p_val, l_ref)),
            "K_2pct_retained": k2_ret,
            "K_2pct_retained_in_R": k2_ret,
            "hit_K_2pct": bool(math.isfinite(tk2)),
            "T_K_2pct": json_safe_float(tk2),
            "T_cert_2pct": json_safe_float(t_cert_g2),
            "t_cert_global_2pct": json_safe_float(t_cert_g2),
            "t_cert_stat_target": json_safe_float(t_cert_stat),
            "delivered_global_2pct_within_deadline": delivered_g2,
            "delivered_stat_within_deadline": delivered_stat,
            "total_wall_sec": json_safe_float(obs_wall),
            "observed_wall_sec": json_safe_float(obs_wall),
            "accounted_standalone_sec": json_safe_float(obs_wall),
            "solver_run_sec": json_safe_float(tel["solver_run_sec"]),
            "mip_node_count": int(tel["mip_node_count"]),
            "cost_breakdown": _cost_to_dict(
                CostBreakdown(
                    oracle_calls=1,
                    wall_sec=obs_wall,
                    subsolve_sec=obs_wall,
                )
            ),
        }

    rest_rec, rest_tel = solve_milp_with_discovery(
        inst,
        time_limit=arm_time_limit,
        mip_rel_gap=mip_rel_gap,
        random_seed=seed,
        warmstart_x=None,
        cut_constraints=tracker.current_domain,
        is_restricted_domain=True,
        r_cut=r_cut,
        r_target=r_target,
        region_epoch=0,
        deadline_monotonic=deadline_mono,
    )
    assert rest_rec.is_restricted_domain is True
    rest_wall = float(rest_tel["total_wall_sec"])
    rest_gap, rest_hash, rest_in_r = _restricted_incumbent_gap(rest_rec, tracker.current_domain)

    needs_fb = bool(
        rest_rec.status == "infeasible"
        or rest_rec.primal_solution is None
        or not math.isfinite(rest_rec.primal_value)
    )
    if needs_fb:
        tracker.fallback_to_full_domain(reason=f"restricted_milp_{rest_rec.status}")
        rem_fb = max(0.0, deadline_mono - time.perf_counter())
        if rem_fb <= 0.005:
            obs_wall = time.perf_counter() - t_arm0
            return {
                "geometry_tag": geometry_tag,
                "validity_kind": ValidityKind.FINITE_SAMPLE.value,
                "q_hat": json_safe_float(q_hat),
                "domain_signature_hash": dom_sig,
                "arm_time_limit_sec": json_safe_float(arm_time_limit),
                "remaining_budget_before_fallback_sec": json_safe_float(rem_fb),
                "fell_back_to_full_domain": True,
                "fallback_reason": f"restricted_milp_{rest_rec.status}_fallback_skipped_no_budget",
                "is_restricted_domain": False,
                "bound_scope": "global",
                "region_epoch": 1,
                "status": "time_limit",
                "primal_value": "+inf",
                "solver_primal_value": "+inf",
                "achieved_primal_U": "+inf",
                "achieved_dual_L": "-inf",
                "actual_gap": "+inf",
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
                "T_K_2pct": "+inf",
                "T_cert_2pct": "+inf",
                "t_cert_global_2pct": "+inf",
                "t_cert_stat_target": "+inf",
                "delivered_global_2pct_within_deadline": False,
                "delivered_stat_within_deadline": False,
                "total_wall_sec": json_safe_float(obs_wall),
                "observed_wall_sec": json_safe_float(obs_wall),
                "accounted_standalone_sec": json_safe_float(obs_wall),
                "solver_run_sec": json_safe_float(rest_tel["solver_run_sec"]),
                "mip_node_count": int(rest_tel["mip_node_count"]),
                "cost_breakdown": _cost_to_dict(
                    CostBreakdown(oracle_calls=1, wall_sec=obs_wall, subsolve_sec=obs_wall, failed_retries=1)
                ),
            }

        t_fb_start_rel = time.perf_counter() - t_arm0
        fb_rec, fb_tel = solve_milp_with_discovery(
            inst,
            time_limit=rem_fb,
            mip_rel_gap=mip_rel_gap,
            random_seed=seed,
            warmstart_x=None,
            cut_constraints=None,
            is_restricted_domain=False,
            r_cut=r_cut,
            r_target=r_target,
            region_epoch=1,
            deadline_monotonic=deadline_mono,
        )
        obs_wall = time.perf_counter() - t_arm0
        fb_tk2 = first_hit_from_events(fb_tel["incumbent_events"], k2_thresh)
        end_tk2 = _censor_arm_time(
            t_fb_start_rel + float(fb_tel["build_sec"]) + fb_tk2 if math.isfinite(fb_tk2) else math.inf,
            arm_time_limit,
        )
        t_cert_g2 = _arm_rel_time(fb_tel.get("t_cert_global_2pct_monotonic"), t_arm0, arm_time_limit)
        t_cert_stat = _arm_rel_time(fb_tel.get("t_cert_stat_target_monotonic"), t_arm0, arm_time_limit)
        delivered_g2 = bool(fb_tel.get("delivered_global_2pct_within_deadline") and math.isfinite(t_cert_g2))
        delivered_stat = bool(fb_tel.get("delivered_stat_within_deadline") and math.isfinite(t_cert_stat))
        final_p = float(fb_rec.primal_value)
        k2_final = bool(math.isfinite(final_p) and math.isfinite(k2_thresh) and final_p <= k2_thresh + 1e-9)
        return {
            "geometry_tag": geometry_tag,
            "validity_kind": ValidityKind.FINITE_SAMPLE.value,
            "q_hat": json_safe_float(q_hat),
            "domain_signature_hash": dom_sig,
            "arm_time_limit_sec": json_safe_float(arm_time_limit),
            "remaining_budget_before_fallback_sec": json_safe_float(rem_fb),
            "fell_back_to_full_domain": True,
            "fallback_reason": f"restricted_milp_{rest_rec.status}",
            "is_restricted_domain": False,
            "bound_scope": str(fb_tel["bound_scope"]),
            "region_epoch": int(fb_tel["region_epoch"]),
            "status": str(fb_rec.status),
            "primal_value": json_safe_float(final_p),
            "solver_primal_value": json_safe_float(final_p),
            "achieved_primal_U": json_safe_float(fb_tel["achieved_primal_U"]),
            "achieved_dual_L": json_safe_float(fb_tel["achieved_dual_L"]),
            "actual_gap": json_safe_float(fb_tel["actual_gap"]),
            "returned_subject_hash": exact_vector_hash(fb_rec.primal_solution),
            "returned_in_R": bool(
                fb_rec.primal_solution is not None and cut_domain.contains(fb_rec.primal_solution, tol=1e-6)
            ),
            "returned_source": "fallback_full_solver_incumbent" if fb_rec.primal_solution is not None else "none",
            "dual_bound": json_safe_float(fb_rec.dual_bound),
            "restricted_dual_bound": json_safe_float(rest_rec.dual_bound),
            "restricted_gap": None,
            "rel_gap_to_L_ref": json_safe_float(_rel_gap_to_l_ref(final_p, l_ref)),
            "K_2pct_retained": k2_final,
            "K_2pct_retained_in_R": False,
            "hit_K_2pct": bool(math.isfinite(end_tk2)),
            "T_K_2pct": json_safe_float(end_tk2),
            "T_cert_2pct": json_safe_float(t_cert_g2),
            "t_cert_global_2pct": json_safe_float(t_cert_g2),
            "t_cert_stat_target": json_safe_float(t_cert_stat),
            "delivered_global_2pct_within_deadline": delivered_g2,
            "delivered_stat_within_deadline": delivered_stat,
            "total_wall_sec": json_safe_float(obs_wall),
            "observed_wall_sec": json_safe_float(obs_wall),
            "accounted_standalone_sec": json_safe_float(obs_wall),
            "solver_run_sec": json_safe_float(
                float(rest_tel["solver_run_sec"]) + float(fb_tel["solver_run_sec"])
            ),
            "mip_node_count": int(rest_tel["mip_node_count"]) + int(fb_tel["mip_node_count"]),
            "cost_breakdown": _cost_to_dict(
                CostBreakdown(oracle_calls=2, wall_sec=obs_wall, subsolve_sec=obs_wall, failed_retries=1)
            ),
        }

    raw_tk2 = first_hit_from_events(rest_tel["incumbent_events"], k2_thresh)
    tk2 = _censor_arm_time(
        float(rest_tel["build_sec"]) + raw_tk2 if math.isfinite(raw_tk2) else math.inf,
        arm_time_limit,
    )
    t_cert_stat = _arm_rel_time(rest_tel.get("t_cert_stat_target_monotonic"), t_arm0, arm_time_limit)
    delivered_stat = bool(
        rest_in_r and rest_tel.get("delivered_stat_within_deadline") and math.isfinite(t_cert_stat)
    )
    final_p = float(rest_rec.primal_value)
    k2_ret = bool(math.isfinite(final_p) and math.isfinite(k2_thresh) and final_p <= k2_thresh + 1e-9)
    obs_wall = time.perf_counter() - t_arm0
    return {
        "geometry_tag": geometry_tag,
        "validity_kind": ValidityKind.FINITE_SAMPLE.value,
        "q_hat": json_safe_float(q_hat),
        "domain_signature_hash": dom_sig,
        "arm_time_limit_sec": json_safe_float(arm_time_limit),
        "remaining_budget_before_fallback_sec": None,
        "fell_back_to_full_domain": False,
        "fallback_reason": None,
        "is_restricted_domain": True,
        "bound_scope": str(rest_tel["bound_scope"]),
        "region_epoch": int(rest_tel["region_epoch"]),
        "status": str(rest_rec.status),
        "primal_value": json_safe_float(final_p),
        "solver_primal_value": json_safe_float(final_p),
        "achieved_primal_U": json_safe_float(rest_tel["achieved_primal_U"]),
        "achieved_dual_L": json_safe_float(rest_tel["achieved_dual_L"]),
        "actual_gap": json_safe_float(rest_tel["actual_gap"]),
        "returned_subject_hash": rest_hash,
        "returned_in_R": rest_in_r,
        "returned_source": "restricted_solver_incumbent",
        "solver_subject_hash": rest_hash,
        "solver_in_R": rest_in_r,
        "dual_bound": None,
        "restricted_dual_bound": json_safe_float(rest_rec.dual_bound),
        "restricted_gap": json_safe_float(rest_gap) if rest_gap is not None else None,
        "rel_gap_to_L_ref": json_safe_float(_rel_gap_to_l_ref(final_p, l_ref)),
        "K_2pct_retained": k2_ret,
        "K_2pct_retained_in_R": bool(k2_ret and rest_in_r),
        "hit_K_2pct": bool(math.isfinite(tk2)),
        "T_K_2pct": json_safe_float(tk2),
        "T_cert_2pct": "+inf",
        "t_cert_global_2pct": "+inf",
        "t_cert_stat_target": json_safe_float(t_cert_stat),
        "delivered_global_2pct_within_deadline": False,
        "delivered_stat_within_deadline": delivered_stat,
        "total_wall_sec": json_safe_float(obs_wall),
        "observed_wall_sec": json_safe_float(obs_wall),
        "accounted_standalone_sec": json_safe_float(obs_wall),
        "solver_run_sec": json_safe_float(rest_tel["solver_run_sec"]),
        "mip_node_count": int(rest_tel["mip_node_count"]),
        "cost_breakdown": _cost_to_dict(
            CostBreakdown(oracle_calls=1, wall_sec=obs_wall, subsolve_sec=obs_wall)
        ),
    }


def _run_qy_lpcomp_arm(
    *,
    inst: TrackACFLPInstance,
    proposal_stream: SharedCRNProposalStream,
    cut_domain: Optional[BinaryAggregateCutDomain],
    q_hat: Optional[float],
    k_samples: int,
    l_ref: float,
    arm_time_limit: float,
    mip_rel_gap: float,
    seed: int,
    r_cut: float = 0.01,
    r_target: float = 0.02,
) -> Dict[str, Any]:
    """Run FullDom-Qy-LPComp (cut_domain=None) or YA-Qy-LPComp (cut_domain=dom_YA).

    Consumes frozen L2N y-marginal from the shared CRN proposal stream (discarding L2N's e),
    applies metered Fixed-y LP Completion (subsolve_sec, NEVER verification_sec), and runs
    HiGHS MILP under ONE unified arm-start deadline_monotonic = t_arm0 + arm_time_limit (P1-C),
    explicitly separating `observed_wall_sec` vs `accounted_standalone_sec`!
    """
    t_arm0 = time.perf_counter()
    deadline_mono = t_arm0 + float(arm_time_limit)
    n_fac = inst.n_fac
    k2_thresh = 1.02 * l_ref if (math.isfinite(l_ref) and l_ref > 0.0) else math.inf

    is_restricted_arm = cut_domain is not None
    t_gen0 = time.perf_counter()
    if is_restricted_arm:
        assert cut_domain is not None and q_hat is not None
        dom_sig = compute_domain_signature_hash(cut_domain)
        tracker = MonotoneRegionTracker(initial_domain=cut_domain, initial_q_hat=q_hat)
        is_cut_active = math.isfinite(q_hat) and not cut_domain.fell_back_to_full_domain
        if not is_cut_active:
            tracker.fallback_to_full_domain(reason="infinite_calibrated_q_hat")
        active_dom: CutDomain = tracker.current_domain
        if is_cut_active:
            sr = proposal_stream.consume_rejection(
                cut_domain=cut_domain,
                n=k_samples,
                batch_size=64,
                accept_fn=lambda row: cut_domain.contains_binary(
                    np.round(np.clip(row[:n_fac], 0.0, 1.0)), tol=1e-6
                ),
                repair_fn=None,
                deadline_monotonic=deadline_mono,
            )
        else:
            sr = proposal_stream.consume_base(
                n=k_samples, batch_size=k_samples, deadline_monotonic=deadline_mono
            )
    else:
        dom_sig = None
        tracker = None
        is_cut_active = False
        active_dom = FullDomainCut(proposal_stream.context)
        sr = proposal_stream.consume_base(
            n=k_samples, batch_size=k_samples, deadline_monotonic=deadline_mono
        )
    obs_gen_sec = time.perf_counter() - t_gen0

    accounted_gen_sec = float(sr.wall_sec)
    sr_proj_sec = float(sr.metadata.get("projection_sec", 0.0))
    sr_rep_sec = float(sr.metadata.get("repair_sec", 0.0))
    sr_gen_sec = max(0.0, accounted_gen_sec - sr_proj_sec - sr_rep_sec)
    ledger = CostBreakdown(
        wall_sec=obs_gen_sec,
        generation_sec=sr_gen_sec,
        projection_sec=sr_proj_sec,
        repair_sec=sr_rep_sec,
    )

    # Extract y-marginal ONLY (discard L2N's continuous e!) and run metered Fixed-y LP Completion
    y_cache: Dict[bytes, Dict[str, Any]] = {}
    best_in_r_x: Optional[np.ndarray] = None
    best_in_r_obj = math.inf
    best_any_x: Optional[np.ndarray] = None
    best_any_obj = math.inf
    pre_solve_tk2 = math.inf
    n_lp_ok = 0
    n_in_r = 0
    n_k2 = 0

    for row in sr.samples:
        rem_lp = deadline_mono - time.perf_counter()
        if rem_lp <= 0.005:
            break
        y_cand = np.round(np.clip(np.asarray(row[:n_fac], dtype=np.float64), 0.0, 1.0))
        y_key = y_cand.astype(np.int8).tobytes()
        if y_key not in y_cache:
            comp = solve_fixed_y_lp_completion(
                inst, y_cand, time_limit=rem_lp, deadline_monotonic=deadline_mono
            )
            c_led: CostBreakdown = comp["cost_ledger"]
            if c_led.verification_sec != 0.0:
                raise AssertionError("LPComp billed verification_sec instead of subsolve_sec!")
            ledger.add(c_led)
            y_cache[y_key] = comp
        else:
            comp = y_cache[y_key]

        t_now_obs = time.perf_counter() - t_arm0
        if (
            comp["status_ok"]
            and comp["solution"] is not None
            and comp.get("completed_within_deadline", True)
            and t_now_obs <= float(arm_time_limit) + 1e-9
        ):
            n_lp_ok += 1
            sol_x = np.asarray(comp["solution"], dtype=np.float64)
            obj_val = float(comp["objective"])
            in_dom = bool(active_dom.contains(sol_x, tol=1e-6))
            if in_dom:
                n_in_r += 1
                if obj_val < best_in_r_obj:
                    best_in_r_obj = obj_val
                    best_in_r_x = sol_x.copy()
            if obj_val < best_any_obj:
                best_any_obj = obj_val
                best_any_x = sol_x.copy()
            if math.isfinite(k2_thresh) and obj_val <= k2_thresh + 1e-9:
                n_k2 += 1
                if not math.isfinite(pre_solve_tk2):
                    pre_solve_tk2 = t_now_obs

    pre_solve_obs_sec = time.perf_counter() - t_arm0
    rem_milp = max(0.0, deadline_mono - time.perf_counter())
    prop_ids = list(sr.metadata.get("proposal_ids", []))
    raw_hashes = list(sr.metadata.get("raw_candidate_hashes", []))

    def _finalize_clocks() -> Tuple[float, float]:
        obs_w = time.perf_counter() - t_arm0
        acc_w = obs_w + max(0.0, accounted_gen_sec - obs_gen_sec)
        return obs_w, acc_w

    base_meta: Dict[str, Any] = {
        "validity_kind": (
            ValidityKind.FINITE_SAMPLE.value if is_restricted_arm else ValidityKind.DETERMINISTIC.value
        ),
        "q_hat": json_safe_float(q_hat) if q_hat is not None else None,
        "domain_signature_hash": dom_sig,
        "arm_execution_regime": (
            "static_localization_plus_conditional_qy_lpcomp"
            if is_restricted_arm
            else "full_domain_qy_lpcomp"
        ),
        "online_feedback_active": False,
        "online_update_count": 0,
        "arm_time_limit_sec": json_safe_float(arm_time_limit),
        "remaining_budget_before_milp_sec": json_safe_float(rem_milp),
        "observed_generation_sec": json_safe_float(obs_gen_sec),
        "accounted_generation_sec": json_safe_float(accounted_gen_sec),
        "k_samples": int(k_samples),
        "n_unique_y": int(len(y_cache)),
        "n_lpcomp_ok": int(n_lp_ok),
        "sample_in_R_rate": json_safe_float(n_in_r / float(max(1, k_samples))),
        "sample_in_K_0p02_rate": json_safe_float(n_k2 / float(max(1, k_samples))),
        "y_sampling_semantics": sr.sampling_semantics.value,
        "sampling_semantics": SamplingSemantics.REPAIRED_PUSHFORWARD.value,
        "accepted_ratio": (
            json_safe_float(sr.accepted_ratio) if sr.accepted_ratio is not None else None
        ),
        "rejection_exhausted": bool(sr.metadata.get("rejection_exhausted", False)),
        "lpcomp_subsolve_sec": json_safe_float(ledger.subsolve_sec),
        "pre_solve_verification_sec": json_safe_float(ledger.verification_sec),
        "pre_solve_sec": json_safe_float(pre_solve_obs_sec),
        "pre_solve_T_K_2pct": json_safe_float(pre_solve_tk2),
        "pre_solve_best_obj": json_safe_float(best_any_obj),
        "proposal_ids": prop_ids,
        "raw_candidate_hashes": raw_hashes,
    }

    def _pick_ret(
        s_x: Optional[np.ndarray], s_val: float, s_lbl: str, dom_chk: CutDomain
    ) -> Tuple[float, Optional[str], bool, str]:
        cands: List[Tuple[float, Optional[np.ndarray], str]] = []
        if s_x is not None and math.isfinite(s_val):
            cands.append((s_val, s_x, s_lbl))
        if best_in_r_x is not None and math.isfinite(best_in_r_obj):
            cands.append((best_in_r_obj, best_in_r_x, "pre_solve_in_R"))
        if best_any_x is not None and math.isfinite(best_any_obj):
            any_in = bool(dom_chk.contains(best_any_x, tol=1e-6))
            cands.append((best_any_obj, best_any_x, "pre_solve_in_R" if any_in else "pre_solve_out_of_R"))
        if not cands:
            return math.inf, None, False, "none"
        bv, bvec, bsrc = min(cands, key=lambda t: t[0])
        return bv, exact_vector_hash(bvec), bool(bvec is not None and dom_chk.contains(bvec, tol=1e-6)), bsrc

    # Restricted MILP branch (YA-Qy-LPComp when cut active)
    if is_cut_active:
        assert cut_domain is not None and tracker is not None
        if rem_milp <= 0.005:
            fp, rh, rin, rsrc = _pick_ret(None, math.inf, "none", active_dom)
            obs_wall, acc_wall = _finalize_clocks()
            ledger.wall_sec = obs_wall
            return {
                **base_meta,
                "is_cut_active": True,
                "is_restricted_domain": True,
                "bound_scope": "restricted_epoch",
                "region_epoch": 0,
                "fell_back_to_full_domain": False,
                "fallback_reason": "time_limit_exhausted_pre_solve",
                "remaining_budget_before_fallback_sec": None,
                "status": "time_limit",
                "primal_value": json_safe_float(fp),
                "solver_primal_value": "+inf",
                "achieved_primal_U": "+inf",
                "achieved_dual_L": "-inf",
                "actual_gap": "+inf",
                "returned_subject_hash": rh,
                "returned_in_R": rin,
                "returned_source": rsrc,
                "solver_subject_hash": None,
                "solver_in_R": False,
                "dual_bound": None,
                "restricted_dual_bound": "-inf",
                "restricted_gap": None,
                "rel_gap_to_L_ref": json_safe_float(_rel_gap_to_l_ref(fp, l_ref)),
                "K_2pct_retained": bool(math.isfinite(fp) and math.isfinite(k2_thresh) and fp <= k2_thresh + 1e-9),
                "K_2pct_retained_in_R": bool(
                    math.isfinite(best_in_r_obj) and math.isfinite(k2_thresh) and best_in_r_obj <= k2_thresh + 1e-9
                ),
                "hit_K_2pct": bool(math.isfinite(pre_solve_tk2)),
                "K_2pct_hit_phase": "pre_solve" if math.isfinite(pre_solve_tk2) else "unreached",
                "T_K_2pct": json_safe_float(pre_solve_tk2),
                "T_cert_2pct": "+inf",
                "t_cert_global_2pct": "+inf",
                "t_cert_stat_target": "+inf",
                "delivered_global_2pct_within_deadline": False,
                "delivered_stat_within_deadline": False,
                "total_wall_sec": json_safe_float(obs_wall),
                "observed_wall_sec": json_safe_float(obs_wall),
                "accounted_standalone_sec": json_safe_float(acc_wall),
                "solver_run_sec": 0.0,
                "mip_node_count": 0,
                "warmstart_attempted": False,
                "warmstart_accepted": None,
                "cost_breakdown": _cost_to_dict(ledger),
            }

        t_rest_start_rel = time.perf_counter() - t_arm0
        rest_rec, rest_tel = solve_milp_with_discovery(
            inst,
            time_limit=rem_milp,
            mip_rel_gap=mip_rel_gap,
            random_seed=seed,
            warmstart_x=best_in_r_x,
            cut_constraints=active_dom,
            is_restricted_domain=True,
            r_cut=r_cut,
            r_target=r_target,
            region_epoch=0,
            deadline_monotonic=deadline_mono,
        )
        assert rest_rec.is_restricted_domain is True
        rest_wall = float(rest_tel["total_wall_sec"])
        rest_gap, rest_sh, rest_in_r = _restricted_incumbent_gap(rest_rec, active_dom)

        needs_fb = bool(
            rest_rec.status == "infeasible"
            or rest_rec.primal_solution is None
            or not math.isfinite(rest_rec.primal_value)
        )
        if needs_fb:
            tracker.fallback_to_full_domain(reason=f"restricted_milp_{rest_rec.status}")
            rem_fb = max(0.0, deadline_mono - time.perf_counter())
            if rem_fb <= 0.005:
                obs_wall, acc_wall = _finalize_clocks()
                ledger.oracle_calls += 1
                ledger.subsolve_sec += rest_wall
                ledger.failed_retries += 1
                ledger.wall_sec = obs_wall
                fp, rh, rin, rsrc = _pick_ret(None, math.inf, "none", active_dom)
                return {
                    **base_meta,
                    "is_cut_active": True,
                    "is_restricted_domain": False,
                    "bound_scope": "global",
                    "region_epoch": 1,
                    "fell_back_to_full_domain": True,
                    "fallback_reason": f"restricted_milp_{rest_rec.status}_fallback_skipped_no_budget",
                    "remaining_budget_before_fallback_sec": json_safe_float(rem_fb),
                    "status": "time_limit",
                    "primal_value": json_safe_float(fp),
                    "solver_primal_value": "+inf",
                    "achieved_primal_U": "+inf",
                    "achieved_dual_L": "-inf",
                    "actual_gap": "+inf",
                    "returned_subject_hash": rh,
                    "returned_in_R": rin,
                    "returned_source": rsrc,
                    "solver_subject_hash": None,
                    "solver_in_R": False,
                    "dual_bound": "-inf",
                    "restricted_dual_bound": json_safe_float(rest_rec.dual_bound),
                    "restricted_gap": None,
                    "rel_gap_to_L_ref": json_safe_float(_rel_gap_to_l_ref(fp, l_ref)),
                    "K_2pct_retained": bool(math.isfinite(fp) and math.isfinite(k2_thresh) and fp <= k2_thresh + 1e-9),
                    "K_2pct_retained_in_R": False,
                    "hit_K_2pct": bool(math.isfinite(pre_solve_tk2)),
                    "K_2pct_hit_phase": "pre_solve" if math.isfinite(pre_solve_tk2) else "unreached",
                    "T_K_2pct": json_safe_float(pre_solve_tk2),
                    "T_cert_2pct": "+inf",
                    "t_cert_global_2pct": "+inf",
                    "t_cert_stat_target": "+inf",
                    "delivered_global_2pct_within_deadline": False,
                    "delivered_stat_within_deadline": False,
                    "total_wall_sec": json_safe_float(obs_wall),
                    "observed_wall_sec": json_safe_float(obs_wall),
                    "accounted_standalone_sec": json_safe_float(acc_wall),
                    "solver_run_sec": json_safe_float(rest_tel["solver_run_sec"]),
                    "mip_node_count": int(rest_tel["mip_node_count"]),
                    "warmstart_attempted": bool(rest_rec.warmstart_attempted),
                    "warmstart_accepted": rest_rec.warmstart_accepted,
                    "cost_breakdown": _cost_to_dict(ledger),
                }

            t_fb_start_rel = time.perf_counter() - t_arm0
            fb_rec, fb_tel = solve_milp_with_discovery(
                inst,
                time_limit=rem_fb,
                mip_rel_gap=mip_rel_gap,
                random_seed=seed,
                warmstart_x=best_any_x,
                cut_constraints=None,
                is_restricted_domain=False,
                r_cut=r_cut,
                r_target=r_target,
                region_epoch=1,
                deadline_monotonic=deadline_mono,
            )
            obs_wall, acc_wall = _finalize_clocks()
            ledger.oracle_calls += 2
            ledger.subsolve_sec += rest_wall + float(fb_tel["total_wall_sec"])
            ledger.failed_retries += 1
            ledger.wall_sec = obs_wall
            fb_tk2 = first_hit_from_events(fb_tel["incumbent_events"], k2_thresh)
            if math.isfinite(pre_solve_tk2):
                end_tk2 = pre_solve_tk2
                hit_phase = "pre_solve"
            elif math.isfinite(fb_tk2):
                end_tk2 = _censor_arm_time(
                    t_fb_start_rel
                    + float(fb_tel["build_sec"])
                    + float(fb_tel["warmstart_prep_sec"])
                    + fb_tk2,
                    arm_time_limit,
                )
                hit_phase = "fallback_milp" if math.isfinite(end_tk2) else "unreached"
            else:
                end_tk2 = math.inf
                hit_phase = "unreached"
            t_cert_g2 = _arm_rel_time(fb_tel.get("t_cert_global_2pct_monotonic"), t_arm0, arm_time_limit)
            t_cert_stat = _arm_rel_time(fb_tel.get("t_cert_stat_target_monotonic"), t_arm0, arm_time_limit)
            delivered_g2 = bool(fb_tel.get("delivered_global_2pct_within_deadline") and math.isfinite(t_cert_g2))
            delivered_stat = bool(fb_tel.get("delivered_stat_within_deadline") and math.isfinite(t_cert_stat))
            fp, rh, rin, rsrc = _pick_ret(
                fb_rec.primal_solution, float(fb_rec.primal_value), "fallback_full_solver_incumbent", active_dom
            )
            return {
                **base_meta,
                "is_cut_active": True,
                "is_restricted_domain": False,
                "bound_scope": str(fb_tel["bound_scope"]),
                "region_epoch": int(fb_tel["region_epoch"]),
                "fell_back_to_full_domain": True,
                "fallback_reason": f"restricted_milp_{rest_rec.status}",
                "remaining_budget_before_fallback_sec": json_safe_float(rem_fb),
                "status": str(fb_rec.status),
                "primal_value": json_safe_float(fp),
                "solver_primal_value": json_safe_float(fb_rec.primal_value),
                "achieved_primal_U": json_safe_float(fb_tel["achieved_primal_U"]),
                "achieved_dual_L": json_safe_float(fb_tel["achieved_dual_L"]),
                "actual_gap": json_safe_float(fb_tel["actual_gap"]),
                "returned_subject_hash": rh,
                "returned_in_R": rin,
                "returned_source": rsrc,
                "dual_bound": json_safe_float(fb_rec.dual_bound),
                "restricted_dual_bound": json_safe_float(rest_rec.dual_bound),
                "restricted_gap": None,
                "rel_gap_to_L_ref": json_safe_float(_rel_gap_to_l_ref(fp, l_ref)),
                "K_2pct_retained": bool(math.isfinite(fp) and math.isfinite(k2_thresh) and fp <= k2_thresh + 1e-9),
                "K_2pct_retained_in_R": False,
                "hit_K_2pct": bool(math.isfinite(end_tk2)),
                "K_2pct_hit_phase": hit_phase,
                "T_K_2pct": json_safe_float(end_tk2),
                "T_cert_2pct": json_safe_float(t_cert_g2),
                "t_cert_global_2pct": json_safe_float(t_cert_g2),
                "t_cert_stat_target": json_safe_float(t_cert_stat),
                "delivered_global_2pct_within_deadline": delivered_g2,
                "delivered_stat_within_deadline": delivered_stat,
                "total_wall_sec": json_safe_float(obs_wall),
                "observed_wall_sec": json_safe_float(obs_wall),
                "accounted_standalone_sec": json_safe_float(acc_wall),
                "solver_run_sec": json_safe_float(
                    float(rest_tel["solver_run_sec"]) + float(fb_tel["solver_run_sec"])
                ),
                "mip_node_count": int(rest_tel["mip_node_count"]) + int(fb_tel["mip_node_count"]),
                "warmstart_attempted": bool(fb_rec.warmstart_attempted),
                "warmstart_accepted": fb_rec.warmstart_accepted,
                "cost_breakdown": _cost_to_dict(ledger),
            }

        # Restricted MILP succeeded inside YA
        obs_wall, acc_wall = _finalize_clocks()
        ledger.oracle_calls += 1
        ledger.subsolve_sec += rest_wall
        ledger.wall_sec = obs_wall
        rest_tk2 = first_hit_from_events(rest_tel["incumbent_events"], k2_thresh)
        if math.isfinite(pre_solve_tk2):
            end_tk2 = pre_solve_tk2
            hit_phase = "pre_solve"
        elif math.isfinite(rest_tk2):
            end_tk2 = _censor_arm_time(
                t_rest_start_rel
                + float(rest_tel["build_sec"])
                + float(rest_tel["warmstart_prep_sec"])
                + rest_tk2,
                arm_time_limit,
            )
            hit_phase = "restricted_milp" if math.isfinite(end_tk2) else "unreached"
        else:
            end_tk2 = math.inf
            hit_phase = "unreached"
        t_cert_stat = _arm_rel_time(rest_tel.get("t_cert_stat_target_monotonic"), t_arm0, arm_time_limit)
        delivered_stat = bool(
            rest_in_r and rest_tel.get("delivered_stat_within_deadline") and math.isfinite(t_cert_stat)
        )
        fp, rh, rin, rsrc = _pick_ret(
            rest_rec.primal_solution, float(rest_rec.primal_value), "restricted_solver_incumbent", active_dom
        )
        return {
            **base_meta,
            "is_cut_active": True,
            "is_restricted_domain": True,
            "bound_scope": str(rest_tel["bound_scope"]),
            "region_epoch": int(rest_tel["region_epoch"]),
            "fell_back_to_full_domain": False,
            "fallback_reason": None,
            "remaining_budget_before_fallback_sec": None,
            "status": str(rest_rec.status),
            "primal_value": json_safe_float(fp),
            "solver_primal_value": json_safe_float(rest_rec.primal_value),
            "achieved_primal_U": json_safe_float(rest_tel["achieved_primal_U"]),
            "achieved_dual_L": json_safe_float(rest_tel["achieved_dual_L"]),
            "actual_gap": json_safe_float(rest_tel["actual_gap"]),
            "returned_subject_hash": rh,
            "returned_in_R": rin,
            "returned_source": rsrc,
            "solver_subject_hash": rest_sh,
            "solver_in_R": rest_in_r,
            "dual_bound": None,
            "restricted_dual_bound": json_safe_float(rest_rec.dual_bound),
            "restricted_gap": json_safe_float(rest_gap) if rest_gap is not None else None,
            "rel_gap_to_L_ref": json_safe_float(_rel_gap_to_l_ref(fp, l_ref)),
            "K_2pct_retained": bool(math.isfinite(fp) and math.isfinite(k2_thresh) and fp <= k2_thresh + 1e-9),
            "K_2pct_retained_in_R": bool(
                rest_in_r
                and math.isfinite(float(rest_rec.primal_value))
                and math.isfinite(k2_thresh)
                and float(rest_rec.primal_value) <= k2_thresh + 1e-9
            ),
            "hit_K_2pct": bool(math.isfinite(end_tk2)),
            "K_2pct_hit_phase": hit_phase,
            "T_K_2pct": json_safe_float(end_tk2),
            "T_cert_2pct": "+inf",
            "t_cert_global_2pct": "+inf",
            "t_cert_stat_target": json_safe_float(t_cert_stat),
            "delivered_global_2pct_within_deadline": False,
            "delivered_stat_within_deadline": delivered_stat,
            "total_wall_sec": json_safe_float(obs_wall),
            "observed_wall_sec": json_safe_float(obs_wall),
            "accounted_standalone_sec": json_safe_float(acc_wall),
            "solver_run_sec": json_safe_float(rest_tel["solver_run_sec"]),
            "mip_node_count": int(rest_tel["mip_node_count"]),
            "warmstart_attempted": bool(rest_rec.warmstart_attempted),
            "warmstart_accepted": rest_rec.warmstart_accepted,
            "cost_breakdown": _cost_to_dict(ledger),
        }

    # Full-domain MILP branch (FullDom-Qy-LPComp or YA with q_hat == +inf)
    if rem_milp <= 0.005:
        fp, rh, rin, rsrc = _pick_ret(None, math.inf, "none", active_dom)
        obs_wall, acc_wall = _finalize_clocks()
        ledger.wall_sec = obs_wall
        return {
            **base_meta,
            "is_cut_active": False,
            "is_restricted_domain": False,
            "bound_scope": "global",
            "region_epoch": 0,
            "fell_back_to_full_domain": bool(is_restricted_arm),
            "fallback_reason": "time_limit_exhausted_pre_solve",
            "remaining_budget_before_fallback_sec": None,
            "status": "time_limit",
            "primal_value": json_safe_float(fp),
            "solver_primal_value": "+inf",
            "achieved_primal_U": "+inf",
            "achieved_dual_L": "-inf",
            "actual_gap": "+inf",
            "returned_subject_hash": rh,
            "returned_in_R": rin,
            "returned_source": rsrc,
            "dual_bound": "-inf",
            "restricted_dual_bound": None,
            "restricted_gap": None,
            "rel_gap_to_L_ref": json_safe_float(_rel_gap_to_l_ref(fp, l_ref)),
            "K_2pct_retained": bool(math.isfinite(fp) and math.isfinite(k2_thresh) and fp <= k2_thresh + 1e-9),
            "K_2pct_retained_in_R": bool(math.isfinite(fp) and math.isfinite(k2_thresh) and fp <= k2_thresh + 1e-9),
            "hit_K_2pct": bool(math.isfinite(pre_solve_tk2)),
            "K_2pct_hit_phase": "pre_solve" if math.isfinite(pre_solve_tk2) else "unreached",
            "T_K_2pct": json_safe_float(pre_solve_tk2),
            "T_cert_2pct": "+inf",
            "t_cert_global_2pct": "+inf",
            "t_cert_stat_target": "+inf",
            "delivered_global_2pct_within_deadline": False,
            "delivered_stat_within_deadline": False,
            "total_wall_sec": json_safe_float(obs_wall),
            "observed_wall_sec": json_safe_float(obs_wall),
            "accounted_standalone_sec": json_safe_float(acc_wall),
            "solver_run_sec": 0.0,
            "mip_node_count": 0,
            "warmstart_attempted": False,
            "warmstart_accepted": None,
            "cost_breakdown": _cost_to_dict(ledger),
        }

    t_full_start_rel = time.perf_counter() - t_arm0
    rec, tel = solve_milp_with_discovery(
        inst,
        time_limit=rem_milp,
        mip_rel_gap=mip_rel_gap,
        random_seed=seed,
        warmstart_x=best_any_x,
        cut_constraints=None,
        is_restricted_domain=False,
        r_cut=r_cut,
        r_target=r_target,
        region_epoch=0,
        deadline_monotonic=deadline_mono,
    )
    assert rec.is_restricted_domain is False
    obs_wall, acc_wall = _finalize_clocks()
    ledger.oracle_calls += 1
    ledger.subsolve_sec += float(tel["total_wall_sec"])
    ledger.wall_sec = obs_wall
    s_tk2 = first_hit_from_events(tel["incumbent_events"], k2_thresh)
    milp_pre = float(tel["build_sec"]) + float(tel["warmstart_prep_sec"])
    if math.isfinite(pre_solve_tk2):
        end_tk2 = pre_solve_tk2
        hit_phase = "pre_solve"
    elif math.isfinite(s_tk2):
        end_tk2 = _censor_arm_time(t_full_start_rel + milp_pre + s_tk2, arm_time_limit)
        hit_phase = "full_domain_milp" if math.isfinite(end_tk2) else "unreached"
    else:
        end_tk2 = math.inf
        hit_phase = "unreached"
    t_cert_g2 = _arm_rel_time(tel.get("t_cert_global_2pct_monotonic"), t_arm0, arm_time_limit)
    t_cert_stat = _arm_rel_time(tel.get("t_cert_stat_target_monotonic"), t_arm0, arm_time_limit)
    delivered_g2 = bool(tel.get("delivered_global_2pct_within_deadline") and math.isfinite(t_cert_g2))
    delivered_stat = bool(tel.get("delivered_stat_within_deadline") and math.isfinite(t_cert_stat))
    fp, rh, rin, rsrc = _pick_ret(
        rec.primal_solution, float(rec.primal_value), "full_domain_solver_incumbent", active_dom
    )
    return {
        **base_meta,
        "is_cut_active": False,
        "is_restricted_domain": False,
        "bound_scope": str(tel["bound_scope"]),
        "region_epoch": int(tel["region_epoch"]),
        "fell_back_to_full_domain": bool(is_restricted_arm),
        "fallback_reason": "infinite_calibrated_q_hat" if is_restricted_arm else None,
        "remaining_budget_before_fallback_sec": None,
        "status": str(rec.status),
        "primal_value": json_safe_float(fp),
        "solver_primal_value": json_safe_float(rec.primal_value),
        "achieved_primal_U": json_safe_float(tel["achieved_primal_U"]),
        "achieved_dual_L": json_safe_float(tel["achieved_dual_L"]),
        "actual_gap": json_safe_float(tel["actual_gap"]),
        "returned_subject_hash": rh,
        "returned_in_R": rin,
        "returned_source": rsrc,
        "dual_bound": json_safe_float(rec.dual_bound),
        "restricted_dual_bound": None,
        "restricted_gap": None,
        "rel_gap_to_L_ref": json_safe_float(_rel_gap_to_l_ref(fp, l_ref)),
        "K_2pct_retained": bool(math.isfinite(fp) and math.isfinite(k2_thresh) and fp <= k2_thresh + 1e-9),
        "K_2pct_retained_in_R": bool(math.isfinite(fp) and math.isfinite(k2_thresh) and fp <= k2_thresh + 1e-9),
        "hit_K_2pct": bool(math.isfinite(end_tk2)),
        "K_2pct_hit_phase": hit_phase,
        "T_K_2pct": json_safe_float(end_tk2),
        "T_cert_2pct": json_safe_float(t_cert_g2),
        "t_cert_global_2pct": json_safe_float(t_cert_g2),
        "t_cert_stat_target": json_safe_float(t_cert_stat),
        "delivered_global_2pct_within_deadline": delivered_g2,
        "delivered_stat_within_deadline": delivered_stat,
        "total_wall_sec": json_safe_float(obs_wall),
        "observed_wall_sec": json_safe_float(obs_wall),
        "accounted_standalone_sec": json_safe_float(acc_wall),
        "solver_run_sec": json_safe_float(tel["solver_run_sec"]),
        "mip_node_count": int(tel["mip_node_count"]),
        "warmstart_attempted": bool(rec.warmstart_attempted),
        "warmstart_accepted": rec.warmstart_accepted,
        "cost_breakdown": _cost_to_dict(ledger),
    }


def cmd_stage3_single(args: argparse.Namespace) -> int:
    torch.set_num_threads(1)
    t_u0 = time.perf_counter()
    manifest = build_manifest(smoke=args.smoke)
    manifest_hash = compute_manifest_hash(manifest)
    source_commit = resolve_source_commit(args.source_commit)
    families = build_stage2_families()
    units = build_stage3_units(manifest)

    u_idx = int(args.unit_index)
    if not (0 <= u_idx < len(units)):
        raise ValueError(f"unit_index={u_idx} out of [0, {len(units)})")
    unit = units[u_idx]
    fam = families[int(unit["family_idx"])]
    eff_delta = effective_delta_cut(args.delta_cut, args.smoke)
    k_samples = int(args.k_samples)
    work_dir = Path(args.work_dir).resolve()
    spec = manifest[int(unit["stage1_index"])]

    # Load ex-post Stage-1 reference (NEVER leaked to any arm!)
    ref_s1 = _load_verified_ya_stage1(
        work_dir,
        spec,
        run_id=args.run_id,
        manifest_hash=manifest_hash,
        source_commit=source_commit,
        smoke=args.smoke,
        ref_time_limit=float(args.ref_time_limit),
        mip_rel_gap=float(args.mip_rel_gap),
    )
    ref_truth = _truth_record_from_dict(ref_s1["truth_record"])
    ref_pool = [np.asarray(v, dtype=np.float64) for v in ref_s1["incumbent_pool"]]
    l_ref = float(ref_truth.dual_bound)
    u_ref = float(ref_truth.primal_value)

    # Load verified Stage-2 bundle
    cal_dir = work_dir / "stage2_cal"
    pkl_path = cal_dir / f"{fam['family_id']}_bundle.pkl"
    with open(pkl_path, "rb") as fh:
        bundle = pickle.load(fh)
    exp_s2_gov = build_ya_governance(
        stage="stage2",
        run_id=args.run_id,
        manifest_hash=manifest_hash,
        source_commit=source_commit,
        smoke=args.smoke,
        spec_params=_stage2_spec_params(
            fam,
            ref_time_limit=float(args.ref_time_limit),
            mip_rel_gap=float(args.mip_rel_gap),
            delta_cut=eff_delta,
            beta_cal=float(args.beta_cal),
            short_mip_time_limit=float(args.short_mip_time_limit),
            adaptive_batch_budget_sec=float(args.adaptive_batch_budget_sec),
        ),
    )
    verify_ya_governance(bundle, exp_s2_gov, f"ya-s3-load-s2 {fam['family_id']}")

    l1: L1ParametricLaw = bundle["models"]["L1"]
    l2n: L2NeuralCFM = bundle["models"]["L2N"]
    a_b = float(bundle["J_scales"]["a_b"])
    a_c = float(bundle["J_scales"]["a_c"])
    s_ind = float(bundle["YA_scales"]["s_ind"])
    s_pair = float(bundle["YA_scales"]["s_pair"])
    s_total = float(bundle["YA_scales"]["s_total"])

    q_J = parse_safe_float(bundle["cal_suites"]["J"]["quantile_adaptive_hybrid"]["split_conformal"]["q_hat"])
    q_Y = parse_safe_float(bundle["cal_suites"]["Y"]["quantile_adaptive_hybrid"]["split_conformal"]["q_hat"])
    q_YA = parse_safe_float(bundle["cal_suites"]["YA"]["quantile_adaptive_hybrid"]["split_conformal"]["q_hat"])

    inst = instantiate_phase1a_instance(spec)
    ctx = build_structured_context(inst)
    st = l1.predict_marginal_stats(ctx)
    pairs_t = derive_public_facility_pairs(facility_coords=inst.facility_coords)

    dom_full = FullDomainCut(ctx)
    full_sig = compute_domain_signature_hash(dom_full)

    dom_J = MixedBoxCutDomain(
        context=ctx,
        q_hat=q_J,
        q_prob_bin=st["bin_prob"],
        mu_cont=st["cont_mean"],
        sigma_cont=st["cont_std"],
        a_b=a_b,
        a_c=a_c,
        empty_binary_fallback="monotone_nearest_union",
    )
    dom_Y = BinaryAggregateCutDomain(
        context=ctx,
        q_hat=q_Y,
        q_prob_bin=st["bin_prob"],
        pairs=(),
        include_total=False,
        s_ind=1.0,
        s_pair=1.0,
        s_total=1.0,
        empty_binary_fallback="monotone_nearest_union",
    )
    dom_YA = BinaryAggregateCutDomain(
        context=ctx,
        q_hat=q_YA,
        q_prob_bin=st["bin_prob"],
        pairs=pairs_t,
        include_total=True,
        s_ind=s_ind,
        s_pair=s_pair,
        s_total=s_total,
        empty_binary_fallback="monotone_nearest_union",
    )

    # Geometry & retention audit across J, Y, YA
    pool_obj_cache: Dict[bytes, float] = {}
    n_mass = 64 if args.smoke else 256
    c_idx = ctx.cont_indices
    n_fac = inst.n_fac

    def _draw_l2n_base(n_s: int, r: np.random.Generator) -> np.ndarray:
        return l2n.sample(ctx, n=n_s, rng=r, cut_domain=None, mode="base").samples

    geometry_audit: Dict[str, Any] = {}
    for g_name, dom_obj, q_val in (("J", dom_J, q_J), ("Y", dom_Y, q_Y), ("YA", dom_YA, q_YA)):
        sig = compute_domain_signature_hash(dom_obj)
        vf = dom_obj.log_volume_and_fixing()
        cold_in_r = bool(
            ref_truth.primal_solution is not None
            and dom_obj.contains(ref_truth.primal_solution, tol=1e-6)
        )
        any_k2_in_r = _check_any_pool_k2pct_in_r(
            inst, dom_obj, ref_truth, ref_pool, l_ref, pool_obj_cache
        )
        if isinstance(dom_obj, MixedBoxCutDomain):
            ctx_span = np.maximum(dom_obj.ctx_ub[c_idx] - dom_obj.ctx_lb[c_idx], 1e-12)
            cut_span = np.maximum(dom_obj.ub_cut[c_idx] - dom_obj.lb_cut[c_idx], 0.0)
            cont_w_ratio = float(np.mean(cut_span / ctx_span))
            n_fixed_b = int(round(vf["n_fixed_binaries"]))
            bin_comb_ret = float(2.0 ** (-n_fixed_b))
            bin_comb_log2_red = float(n_fixed_b)
            n_agg_rows = 0
            n_p_ge1 = 0
            n_p_eq1 = 0
            n_p_le1 = 0
            tot_bounds = [0, n_fac]
        else:
            cont_w_ratio = 1.0
            bin_comb_ret = float(vf["binary_combinatorial_retention_ratio"])
            bin_comb_log2_red = float(vf["binary_combinatorial_log2_reduction"])
            n_agg_rows = int(round(vf["n_aggregate_rows"]))
            n_p_ge1 = int(round(vf["n_pair_at_least_one"]))
            n_p_eq1 = int(round(vf["n_pair_exact_one"]))
            n_p_le1 = int(round(vf["n_pair_at_most_one"]))
            tot_bounds = [int(round(vf["total_cardinality_lb"])), int(round(vf["total_cardinality_ub"]))]

        # Fixed-N region mass under frozen L2N (y-marginal for Y/YA, full (y,e) for J)
        rng_m = make_rng(_deterministic_seed("ya_rho_mass", spec["seed"], g_name))
        if isinstance(dom_obj, BinaryAggregateCutDomain):
            draws = _draw_l2n_base(n_mass, rng_m)
            acc = sum(
                1
                for row in draws
                if dom_obj.contains_binary(np.round(np.clip(row[:n_fac], 0.0, 1.0)), tol=1e-6)
            )
            rho_val = float(acc) / float(n_mass)
        else:
            rho_val = float(estimate_region_mass(_draw_l2n_base, dom_obj, n_mass, rng_m)["rho_hat"])

        geometry_audit[g_name] = {
            "q_hat": json_safe_float(q_val),
            "domain_signature_hash": sig,
            "domain_differs_from_full_domain": bool(sig != full_sig),
            "n_fixed_binaries": int(round(vf["n_fixed_binaries"])),
            "binary_fixing_fraction": json_safe_float(vf["binary_fixing_fraction"]),
            "n_aggregate_rows": n_agg_rows,
            "n_pair_at_least_one": n_p_ge1,
            "n_pair_exact_one": n_p_eq1,
            "n_pair_at_most_one": n_p_le1,
            "total_cardinality_bounds": tot_bounds,
            "binary_combinatorial_retention_ratio": json_safe_float(bin_comb_ret),
            "binary_combinatorial_pruned_fraction": json_safe_float(1.0 - bin_comb_ret),
            "binary_combinatorial_log2_reduction": json_safe_float(bin_comb_log2_red),
            "cont_width_ratio_mean": json_safe_float(cont_w_ratio),
            "cold_opt_in_R": cold_in_r,
            "any_pool_K2pct_in_R": any_k2_in_r,
            "fixed_n_l2n_rho_hat": json_safe_float(rho_val),
            "n_mass_samples": int(n_mass),
        }

    # Shared CRN proposal stream from frozen L2N for FullDom-Qy-LPComp & YA-Qy-LPComp (P1-1!)
    shared_stream = SharedCRNProposalStream(
        l2n,
        ctx,
        target_id=str(unit["instance_id"]),
        model_id="L2N_Qy",
        replicate=0,
    )

    # Randomized arm execution order INCLUDING Online-Cold per target block (GPT-6 Pro §4.4)
    rng_order = make_rng(_deterministic_seed("ya_arm_order", unit["instance_id"], spec["seed"]))
    arm_order = list(ARM_NAMES)
    rng_order.shuffle(arm_order)

    seed = int(spec["seed"])
    arm_tl = float(args.arm_time_limit)
    mip_gap = float(args.mip_rel_gap)
    arms: Dict[str, Any] = {}

    for pos, arm_name in enumerate(arm_order):
        if arm_name == "Online-Cold":
            res = _run_online_cold_arm(
                inst=inst, l_ref=l_ref, arm_time_limit=arm_tl, mip_rel_gap=mip_gap, seed=seed
            )
        elif arm_name == "J-Cut-Only":
            res = _run_fresh_cut_only_arm(
                inst=inst, cut_domain=dom_J, q_hat=q_J, geometry_tag="J",
                l_ref=l_ref, arm_time_limit=arm_tl, mip_rel_gap=mip_gap, seed=seed
            )
        elif arm_name == "Y-Cut-Only":
            res = _run_fresh_cut_only_arm(
                inst=inst, cut_domain=dom_Y, q_hat=q_Y, geometry_tag="Y",
                l_ref=l_ref, arm_time_limit=arm_tl, mip_rel_gap=mip_gap, seed=seed
            )
        elif arm_name == "YA-Cut-Only":
            res = _run_fresh_cut_only_arm(
                inst=inst, cut_domain=dom_YA, q_hat=q_YA, geometry_tag="YA",
                l_ref=l_ref, arm_time_limit=arm_tl, mip_rel_gap=mip_gap, seed=seed
            )
        elif arm_name == "FullDom-Qy-LPComp":
            res = _run_qy_lpcomp_arm(
                inst=inst, proposal_stream=shared_stream, cut_domain=None, q_hat=None,
                k_samples=k_samples, l_ref=l_ref, arm_time_limit=arm_tl, mip_rel_gap=mip_gap, seed=seed
            )
        elif arm_name == "YA-Qy-LPComp":
            res = _run_qy_lpcomp_arm(
                inst=inst, proposal_stream=shared_stream, cut_domain=dom_YA, q_hat=q_YA,
                k_samples=k_samples, l_ref=l_ref, arm_time_limit=arm_tl, mip_rel_gap=mip_gap, seed=seed
            )
        else:
            raise ValueError(f"Unknown arm {arm_name}")
        res["execution_position"] = int(pos)
        arms[arm_name] = res

    gov = build_ya_governance(
        stage="stage3",
        run_id=args.run_id,
        manifest_hash=manifest_hash,
        source_commit=source_commit,
        smoke=args.smoke,
        spec_params=_stage3_spec_params(
            unit,
            ref_time_limit=float(args.ref_time_limit),
            arm_time_limit=arm_tl,
            mip_rel_gap=mip_gap,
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
            "ref_status": str(ref_truth.status),
            "ref_wall_sec": ref_s1["total_wall_sec"],
            "ref_mip_node_count": int(ref_s1["mip_node_count"]),
        },
        "public_facility_pairs": [list(p) for p in pairs_t],
        "geometry_audit": geometry_audit,
        "arm_execution_order": arm_order,
        "arms": arms,
        "unit_wall_sec": json_safe_float(time.perf_counter() - t_u0),
        "peak_rss_mb": json_safe_float(_peak_rss_mb()),
    }
    write_json_atomic(Path(args.out_path), payload)
    print(
        json.dumps(
            {
                "stage": "ya-stage3-single",
                "unit_index": u_idx,
                "family_id": unit["family_id"],
                "instance_id": unit["instance_id"],
                "arm_order": arm_order,
                "unit_wall_sec": payload["unit_wall_sec"],
            }
        ),
        flush=True,
    )
    return 0


def cmd_stage3_shard(args: argparse.Namespace) -> int:
    node = socket.gethostname().split(".")[0]
    if not (args.smoke or args.allow_non_cluster_smoke) and node not in ALLOWED_CLUSTER_NODES:
        raise RuntimeError(f"YA trial Stage-3 shards MUST run on node001-node006, got {node}")

    manifest = build_manifest(smoke=args.smoke)
    manifest_hash = compute_manifest_hash(manifest)
    source_commit = resolve_source_commit(args.source_commit)
    units = build_stage3_units(manifest)
    eff_delta = effective_delta_cut(args.delta_cut, args.smoke)

    start = int(args.start)
    end = len(units) if int(args.end) < 0 else int(args.end)
    if not (0 <= start < end <= len(units)):
        raise ValueError(f"Invalid stage3 range [{start}, {end}) for {len(units)} units")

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
            exp_gov = build_ya_governance(
                stage="stage3",
                run_id=args.run_id,
                manifest_hash=manifest_hash,
                source_commit=source_commit,
                smoke=args.smoke,
                spec_params=_stage3_spec_params(
                    units[idx],
                    ref_time_limit=float(args.ref_time_limit),
                    arm_time_limit=float(args.arm_time_limit),
                    mip_rel_gap=float(args.mip_rel_gap),
                    delta_cut=eff_delta,
                    beta_cal=float(args.beta_cal),
                    k_samples=int(args.k_samples),
                ),
            )
            verify_ya_governance(json.loads(out_file.read_text(encoding="utf-8")), exp_gov, f"s3-resume unit_{idx:03d}")
            skipped.append(idx)
            completed.append(idx)
        else:
            pending.append(idx)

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
            "--work-dir",
            str(work_dir),
            "--unit-index",
            str(idx),
            "--out-path",
            str(out_file),
            "--ref-time-limit",
            str(args.ref_time_limit),
            "--arm-time-limit",
            str(args.arm_time_limit),
            "--mip-rel-gap",
            str(args.mip_rel_gap),
            "--delta-cut",
            str(eff_delta),
            "--beta-cal",
            str(args.beta_cal),
            "--short-mip-time-limit",
            str(args.short_mip_time_limit),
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
                                "unit": "ya_stage3_unit",
                                "elapsed_seconds": round(time.monotonic() - t0, 3),
                            }
                        ),
                        flush=True,
                    )
                else:
                    failures.append({"unit_index": idx, "returncode": rc, "tail": tail})

    receipt = {
        "stage": "ya-stage3-shard",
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
# Stage 4: Governance-Verified Aggregation, Paired Stats & <= 3.0 Core-Hour Audit
# ---------------------------------------------------------------------------

def cmd_aggregate(args: argparse.Namespace) -> int:
    manifest = build_manifest(smoke=args.smoke)
    manifest_hash = compute_manifest_hash(manifest)
    source_commit = resolve_source_commit(args.source_commit)
    families = build_stage2_families()
    units = build_stage3_units(manifest)
    eff_delta = effective_delta_cut(args.delta_cut, args.smoke)
    arm_tl = float(args.arm_time_limit)
    ref_tl = float(args.ref_time_limit)
    mip_gap = float(args.mip_rel_gap)
    work_dir = Path(args.work_dir).resolve()

    # 1) Verify all Stage-1 records
    s1_recs: List[Dict[str, Any]] = []
    s1_wall_sum = 0.0
    for sp in manifest:
        rec = _load_verified_ya_stage1(
            work_dir,
            sp,
            run_id=args.run_id,
            manifest_hash=manifest_hash,
            source_commit=source_commit,
            smoke=args.smoke,
            ref_time_limit=ref_tl,
            mip_rel_gap=mip_gap,
        )
        s1_recs.append(rec)
        s1_wall_sum += parse_safe_float(rec["total_wall_sec"])

    # 2) Verify all Stage-2 cal JSONs
    s2_by_fam: Dict[str, Dict[str, Any]] = {}
    s2_wall_sum = 0.0
    for fam in families:
        p = work_dir / "stage2_cal" / f"{fam['family_id']}_cal.json"
        rec = json.loads(p.read_text(encoding="utf-8"))
        exp_gov = build_ya_governance(
            stage="stage2",
            run_id=args.run_id,
            manifest_hash=manifest_hash,
            source_commit=source_commit,
            smoke=args.smoke,
            spec_params=_stage2_spec_params(
                fam,
                ref_time_limit=ref_tl,
                mip_rel_gap=mip_gap,
                delta_cut=eff_delta,
                beta_cal=float(args.beta_cal),
                short_mip_time_limit=float(args.short_mip_time_limit),
                adaptive_batch_budget_sec=float(args.adaptive_batch_budget_sec),
            ),
        )
        verify_ya_governance(rec, exp_gov, f"ya-agg-s2 {fam['family_id']}")
        s2_by_fam[fam["family_id"]] = rec
        s2_wall_sum += parse_safe_float(rec["stage2_wall_sec"])

    # 3) Verify all Stage-3 records
    s3_recs: List[Dict[str, Any]] = []
    s3_wall_sum = 0.0
    for u in units:
        p = work_dir / "stage3_raw" / f"unit_{int(u['unit_index']):03d}.json"
        rec = json.loads(p.read_text(encoding="utf-8"))
        exp_gov = build_ya_governance(
            stage="stage3",
            run_id=args.run_id,
            manifest_hash=manifest_hash,
            source_commit=source_commit,
            smoke=args.smoke,
            spec_params=_stage3_spec_params(
                u,
                ref_time_limit=ref_tl,
                arm_time_limit=arm_tl,
                mip_rel_gap=mip_gap,
                delta_cut=eff_delta,
                beta_cal=float(args.beta_cal),
                k_samples=int(args.k_samples),
            ),
        )
        verify_ya_governance(rec, exp_gov, f"ya-agg-s3 unit_{int(u['unit_index']):03d}")
        s3_recs.append(rec)
        s3_wall_sum += parse_safe_float(rec["unit_wall_sec"])

    total_wall_sec = s1_wall_sum + s2_wall_sum + s3_wall_sum
    total_core_hours = total_wall_sec / 3600.0
    compute_ledger = {
        "hard_core_hour_cap": HARD_CORE_HOUR_CAP,
        "within_core_hour_cap": bool(total_core_hours <= HARD_CORE_HOUR_CAP),
        "stages": [
            {
                "stage": "stage1_fresh_reference_milps",
                "unit_count": len(s1_recs),
                "sum_actual_worker_wall_sec": json_safe_float(s1_wall_sum),
                "core_hours": json_safe_float(s1_wall_sum / 3600.0),
            },
            {
                "stage": "stage2_ya_oof_and_J_Y_YA_calibration",
                "unit_count": len(s2_by_fam),
                "sum_actual_worker_wall_sec": json_safe_float(s2_wall_sum),
                "core_hours": json_safe_float(s2_wall_sum / 3600.0),
            },
            {
                "stage": "stage3_6arm_randomized_dev_eval",
                "unit_count": len(s3_recs),
                "sum_actual_worker_wall_sec": json_safe_float(s3_wall_sum),
                "core_hours": json_safe_float(s3_wall_sum / 3600.0),
            },
        ],
        "total_actual_worker_wall_sec": json_safe_float(total_wall_sec),
        "total_core_hours": json_safe_float(total_core_hours),
    }

    # Summarize per family
    family_summaries: Dict[str, Any] = {}
    for fam in families:
        fid = fam["family_id"]
        s2 = s2_by_fam[fid]
        f_recs = sorted(
            [r for r in s3_recs if r["unit"]["family_id"] == fid],
            key=lambda r: int(r["unit"]["role_index"]),
        )
        n_t = len(f_recs)

        cal_sum: Dict[str, Any] = {}
        for g in ("J", "Y", "YA"):
            cs_g = s2["cal_suites"][g]
            cal_sum[g] = {
                "pool_only": {
                    "q_hat": cs_g["pool_only"]["split_conformal"]["q_hat"],
                    "order_statistic_k": cs_g["pool_only"]["split_conformal"]["order_statistic_k"],
                    "n_cal": cs_g["pool_only"]["n_cal"],
                    "n_unknown": cs_g["pool_only"]["n_unknown"],
                    "total_witness_sec": cs_g["pool_only"]["total_witness_sec"],
                },
                "quantile_adaptive_hybrid": {
                    "q_hat": cs_g["quantile_adaptive_hybrid"]["split_conformal"]["q_hat"],
                    "order_statistic_k": cs_g["quantile_adaptive_hybrid"]["split_conformal"]["order_statistic_k"],
                    "n_cal": cs_g["quantile_adaptive_hybrid"]["n_cal"],
                    "n_unknown": cs_g["quantile_adaptive_hybrid"]["n_unknown"],
                    "n_short_mip_run": cs_g["quantile_adaptive_hybrid"]["n_short_mip_run"],
                    "n_short_mip_improved": cs_g["quantile_adaptive_hybrid"]["n_short_mip_improved"],
                    "total_witness_sec": cs_g["quantile_adaptive_hybrid"]["total_witness_sec"],
                    "extra_short_mip_sec": cs_g["quantile_adaptive_hybrid"]["extra_short_mip_sec"],
                },
            }

        geom_sum: Dict[str, Any] = {}
        for g in ("J", "Y", "YA"):
            grows = [r["geometry_audit"][g] for r in f_recs]
            geom_sum[g] = {
                "q_hat": grows[0]["q_hat"],
                "domain_differs_from_full_rate": json_safe_float(
                    sum(1 for x in grows if x["domain_differs_from_full_domain"]) / float(n_t)
                ),
                "n_fixed_binaries": _stats_with_inf([float(x["n_fixed_binaries"]) for x in grows]),
                "binary_fixing_fraction": _stats_with_inf(
                    [parse_safe_float(x["binary_fixing_fraction"]) for x in grows]
                ),
                "n_aggregate_rows": _stats_with_inf([float(x["n_aggregate_rows"]) for x in grows]),
                "n_pair_at_least_one": _stats_with_inf([float(x["n_pair_at_least_one"]) for x in grows]),
                "n_pair_exact_one": _stats_with_inf([float(x["n_pair_exact_one"]) for x in grows]),
                "n_pair_at_most_one": _stats_with_inf([float(x["n_pair_at_most_one"]) for x in grows]),
                "binary_combinatorial_pruned_fraction": _stats_with_inf(
                    [parse_safe_float(x["binary_combinatorial_pruned_fraction"]) for x in grows]
                ),
                "binary_combinatorial_log2_reduction": _stats_with_inf(
                    [parse_safe_float(x["binary_combinatorial_log2_reduction"]) for x in grows]
                ),
                "cont_width_ratio_mean": _stats_with_inf(
                    [parse_safe_float(x["cont_width_ratio_mean"]) for x in grows]
                ),
                "cold_opt_in_R_rate": json_safe_float(
                    sum(1 for x in grows if x["cold_opt_in_R"]) / float(n_t)
                ),
                "any_pool_K2pct_in_R_rate": json_safe_float(
                    sum(1 for x in grows if x["any_pool_K2pct_in_R"]) / float(n_t)
                ),
                "fixed_n_l2n_rho_hat": _stats_with_inf(
                    [parse_safe_float(x["fixed_n_l2n_rho_hat"]) for x in grows]
                ),
            }

        arms_sum: Dict[str, Any] = {}
        for aname in ARM_NAMES:
            arows = [r["arms"][aname] for r in f_recs]
            walls = [parse_safe_float(a["total_wall_sec"]) for a in arows]
            tk2s = [parse_safe_float(a["T_K_2pct"]) for a in arows]
            rgaps = [parse_safe_float(a["rel_gap_to_L_ref"]) for a in arows]
            nodes = [float(a["mip_node_count"]) for a in arows]
            entry: Dict[str, Any] = {
                "count": n_t,
                "validity_kind": arows[0]["validity_kind"],
                "total_wall_sec": _stats_with_inf(walls),
                "T_K_2pct": _stats_with_inf(tk2s, cap_for_unreached=arm_tl),
                "hit_K_2pct_rate": json_safe_float(sum(1 for a in arows if a["hit_K_2pct"]) / float(n_t)),
                "rel_gap_to_L_ref": _stats_with_inf(rgaps),
                "mip_node_count": _stats_with_inf(nodes),
                "is_restricted_domain_rate": json_safe_float(
                    sum(1 for a in arows if a["is_restricted_domain"]) / float(n_t)
                ),
                "returned_in_R_rate": json_safe_float(
                    sum(1 for a in arows if a.get("returned_in_R")) / float(n_t)
                ),
            }
            if "K_2pct_retained_in_R" in arows[0]:
                entry["K_2pct_retained_in_R_rate"] = json_safe_float(
                    sum(1 for a in arows if a.get("K_2pct_retained_in_R")) / float(n_t)
                )
            if "fell_back_to_full_domain" in arows[0]:
                entry["fell_back_to_full_domain_rate"] = json_safe_float(
                    sum(1 for a in arows if a.get("fell_back_to_full_domain")) / float(n_t)
                )
            if "warmstart_accepted" in arows[0]:
                ws_att = [a for a in arows if a.get("warmstart_attempted")]
                entry["warmstart_accepted_rate"] = (
                    json_safe_float(sum(1 for a in ws_att if a.get("warmstart_accepted")) / float(len(ws_att)))
                    if ws_att
                    else 0.0
                )
                entry["lpcomp_subsolve_sec"] = _stats_with_inf(
                    [parse_safe_float(a["lpcomp_subsolve_sec"]) for a in arows]
                )
                entry["pre_solve_verification_sec_max"] = json_safe_float(
                    max(parse_safe_float(a["pre_solve_verification_sec"]) for a in arows)
                )
            arms_sum[aname] = entry

        # Paired comparisons
        paired_pairs = [
            ("Y-Cut-Only", "J-Cut-Only", "Y_vs_J_cut_only"),
            ("YA-Cut-Only", "Y-Cut-Only", "YA_vs_Y_cut_only"),
            ("YA-Cut-Only", "J-Cut-Only", "YA_vs_J_cut_only"),
            ("YA-Cut-Only", "Online-Cold", "YA_cut_only_vs_Online_Cold"),
            ("FullDom-Qy-LPComp", "Online-Cold", "FullDom_Qy_LPComp_vs_Online_Cold"),
            ("YA-Qy-LPComp", "FullDom-Qy-LPComp", "YA_Qy_LPComp_vs_FullDom_Qy_LPComp"),
            ("YA-Qy-LPComp", "YA-Cut-Only", "YA_Qy_LPComp_vs_YA_cut_only"),
            ("YA-Qy-LPComp", "Online-Cold", "YA_Qy_LPComp_vs_Online_Cold"),
        ]
        paired_out: Dict[str, Any] = {}
        for new_a, base_a, lbl in paired_pairs:
            base_w = [parse_safe_float(r["arms"][base_a]["total_wall_sec"]) for r in f_recs]
            new_w = [parse_safe_float(r["arms"][new_a]["total_wall_sec"]) for r in f_recs]
            base_y = [
                min(parse_safe_float(r["arms"][base_a]["T_K_2pct"]), arm_tl)
                if math.isfinite(parse_safe_float(r["arms"][base_a]["T_K_2pct"]))
                else arm_tl
                for r in f_recs
            ]
            new_y = [
                min(parse_safe_float(r["arms"][new_a]["T_K_2pct"]), arm_tl)
                if math.isfinite(parse_safe_float(r["arms"][new_a]["T_K_2pct"]))
                else arm_tl
                for r in f_recs
            ]
            base_n = [float(r["arms"][base_a]["mip_node_count"]) for r in f_recs]
            new_n = [float(r["arms"][new_a]["mip_node_count"]) for r in f_recs]
            mean_base_w = float(np.mean(base_w))
            mean_new_w = float(np.mean(new_w))
            mean_base_y = float(np.mean(base_y))
            mean_new_y = float(np.mean(new_y))
            paired_out[lbl] = {
                "new_arm": new_a,
                "base_arm": base_a,
                "n_paired": n_t,
                "paired_wall_savings_sec": _stats_with_inf([b - n for b, n in zip(base_w, new_w)]),
                "paired_wall_rel_improvement_pct": json_safe_float(
                    100.0 * (mean_base_w - mean_new_w) / max(mean_base_w, 1e-9)
                ),
                "paired_T_K_2pct_capped_savings_sec": _stats_with_inf([b - n for b, n in zip(base_y, new_y)]),
                "paired_T_K_2pct_capped_rel_improvement_pct": json_safe_float(
                    100.0 * (mean_base_y - mean_new_y) / max(mean_base_y, 1e-9)
                ),
                "paired_node_reduction": _stats_with_inf([b - n for b, n in zip(base_n, new_n)]),
                "mean_base_nodes": json_safe_float(float(np.mean(base_n))),
                "mean_new_nodes": json_safe_float(float(np.mean(new_n))),
                "node_rel_reduction_pct": json_safe_float(
                    100.0 * (float(np.mean(base_n)) - float(np.mean(new_n))) / max(float(np.mean(base_n)), 1e-9)
                ),
            }

        # Compact per-target rows
        per_target = []
        for r in f_recs:
            row_t: Dict[str, Any] = {
                "target_id": r["unit"]["instance_id"],
                "seed": int(r["unit"]["seed"]),
                "arm_execution_order": r["arm_execution_order"],
                "YA_n_fixed": int(r["geometry_audit"]["YA"]["n_fixed_binaries"]),
                "YA_n_agg_rows": int(r["geometry_audit"]["YA"]["n_aggregate_rows"]),
                "YA_comb_pruned_frac": r["geometry_audit"]["YA"]["binary_combinatorial_pruned_fraction"],
                "Y_n_fixed": int(r["geometry_audit"]["Y"]["n_fixed_binaries"]),
                "J_n_fixed": int(r["geometry_audit"]["J"]["n_fixed_binaries"]),
                "YA_cold_opt_in_R": bool(r["geometry_audit"]["YA"]["cold_opt_in_R"]),
                "YA_any_pool_K2pct_in_R": bool(r["geometry_audit"]["YA"]["any_pool_K2pct_in_R"]),
            }
            for an in ARM_NAMES:
                tag = an.replace("-", "_")
                row_t[f"{tag}_wall"] = r["arms"][an]["total_wall_sec"]
                row_t[f"{tag}_TK2"] = r["arms"][an]["T_K_2pct"]
                row_t[f"{tag}_nodes"] = int(r["arms"][an]["mip_node_count"])
            per_target.append(row_t)

        family_summaries[fid] = {
            "source_v1_pkl_sha256": s2["source_v1_pkl_sha256"],
            "J_scales": s2["J_scales"],
            "YA_scales": s2["YA_scales"],
            "calibration": cal_sum,
            "geometry_and_retention": geom_sum,
            "arms": arms_sum,
            "paired_comparisons": paired_out,
            "per_target_table": per_target,
        }

    # GPT-6 Pro §4.4 development gate screening summary
    p_sum = family_summaries["F_primary"]
    m_sum = family_summaries["F_mixed"]
    dev_gate = {
        "within_3p0_core_hours_cap": bool(total_core_hours <= HARD_CORE_HOUR_CAP),
        "primary_YA_changes_combinatorial_domain": bool(
            parse_safe_float(p_sum["geometry_and_retention"]["YA"]["domain_differs_from_full_rate"]) > 0.0
        ),
        "mixed_YA_changes_combinatorial_domain": bool(
            parse_safe_float(m_sum["geometry_and_retention"]["YA"]["domain_differs_from_full_rate"]) > 0.0
        ),
        "primary_YA_Qy_vs_FullDom_Qy_wall_improv_pct": p_sum["paired_comparisons"][
            "YA_Qy_LPComp_vs_FullDom_Qy_LPComp"
        ]["paired_wall_rel_improvement_pct"],
        "primary_YA_Qy_vs_FullDom_Qy_TK2_improv_pct": p_sum["paired_comparisons"][
            "YA_Qy_LPComp_vs_FullDom_Qy_LPComp"
        ]["paired_T_K_2pct_capped_rel_improvement_pct"],
        "primary_YA_cut_vs_Cold_wall_improv_pct": p_sum["paired_comparisons"][
            "YA_cut_only_vs_Online_Cold"
        ]["paired_wall_rel_improvement_pct"],
        "mixed_YA_Qy_vs_FullDom_Qy_wall_improv_pct": m_sum["paired_comparisons"][
            "YA_Qy_LPComp_vs_FullDom_Qy_LPComp"
        ]["paired_wall_rel_improvement_pct"],
        "mixed_YA_cut_vs_Cold_wall_improv_pct": m_sum["paired_comparisons"][
            "YA_cut_only_vs_Online_Cold"
        ]["paired_wall_rel_improvement_pct"],
        "note": "Screening gate on n=8 dev targets per family (not a significance proof); per GPT-6 Pro §4.4.",
    }

    summary = {
        "governance_audit": {
            "run_id": args.run_id,
            "suite": "round4_tracka_ya_smoke" if args.smoke else "round4_tracka_ya",
            "smoke": bool(args.smoke),
            "manifest_hash": manifest_hash,
            "source_commit": source_commit,
            "delta_cut": eff_delta,
            "beta_cal": float(args.beta_cal),
            "ref_time_limit": ref_tl,
            "arm_time_limit": arm_tl,
            "mip_rel_gap": mip_gap,
            "k_samples": int(args.k_samples),
            "n_stage1_verified": len(s1_recs),
            "n_stage2_verified": len(s2_by_fam),
            "n_stage3_verified": len(s3_recs),
            "all_governance_ok": True,
            **_ya_code_hashes(),
            "aggregated_utc": datetime.now(timezone.utc).isoformat(),
        },
        "compute_ledger": compute_ledger,
        "families": family_summaries,
        "gpt6pro_sec4_4_dev_gate": dev_gate,
    }

    out_path = (
        Path(args.summary_out).resolve()
        if args.summary_out
        else (work_dir / "phase1a_tracka_ya_trial_summary.json")
    )
    n_bytes = write_json_atomic(out_path, summary, compact=True)
    if n_bytes >= 1024 * 1024:
        raise RuntimeError(f"YA trial summary exceeded 1 MB limit ({n_bytes} bytes): {out_path}")

    print(
        json.dumps(
            {
                "stage": "ya-aggregate",
                "status": "complete",
                "summary_out": str(out_path),
                "summary_bytes": n_bytes,
                "summary_sha256": _file_sha256(out_path),
                "total_core_hours": compute_ledger["total_core_hours"],
                "within_core_hour_cap": compute_ledger["within_core_hour_cap"],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--run-id", default="round4_tracka_ya_v1")
    p.add_argument("--source-commit", default="auto")
    p.add_argument("--ref-time-limit", type=float, default=60.0)
    p.add_argument("--arm-time-limit", type=float, default=30.0)
    p.add_argument("--mip-rel-gap", type=float, default=1e-4)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--allow-non-cluster-smoke", action="store_true")


def _add_cal(p: argparse.ArgumentParser) -> None:
    p.add_argument("--delta-cut", type=float, default=None)
    p.add_argument("--beta-cal", type=float, default=0.05)
    p.add_argument("--short-mip-time-limit", type=float, default=2.0)
    p.add_argument("--adaptive-batch-budget-sec", type=float, default=40.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p1s = sub.add_parser("stage1-single")
    _add_common(p1s)
    p1s.add_argument("--stage1-index", type=int, required=True)
    p1s.add_argument("--out-path", required=True)

    p1 = sub.add_parser("stage1-shard")
    _add_common(p1)
    p1.add_argument("--work-dir", required=True)
    p1.add_argument("--start", type=int, default=0)
    p1.add_argument("--end", type=int, default=-1)
    p1.add_argument("--workers", type=int, default=1)

    p2s = sub.add_parser("stage2-single")
    _add_common(p2s)
    _add_cal(p2s)
    p2s.add_argument("--work-dir", required=True)
    p2s.add_argument("--source-v1-dir", default=DEFAULT_SOURCE_V1_DIR)
    p2s.add_argument("--family-idx", type=int, required=True)

    p2 = sub.add_parser("stage2-cal")
    _add_common(p2)
    _add_cal(p2)
    p2.add_argument("--work-dir", required=True)
    p2.add_argument("--source-v1-dir", default=DEFAULT_SOURCE_V1_DIR)
    p2.add_argument("--start", type=int, default=0)
    p2.add_argument("--end", type=int, default=-1)
    p2.add_argument("--workers", type=int, default=1)

    p3s = sub.add_parser("stage3-single")
    _add_common(p3s)
    _add_cal(p3s)
    p3s.add_argument("--work-dir", required=True)
    p3s.add_argument("--unit-index", type=int, required=True)
    p3s.add_argument("--out-path", required=True)
    p3s.add_argument("--k-samples", type=int, default=16)

    p3 = sub.add_parser("stage3-shard")
    _add_common(p3)
    _add_cal(p3)
    p3.add_argument("--work-dir", required=True)
    p3.add_argument("--start", type=int, default=0)
    p3.add_argument("--end", type=int, default=-1)
    p3.add_argument("--workers", type=int, default=1)
    p3.add_argument("--k-samples", type=int, default=16)

    pa = sub.add_parser("aggregate")
    _add_common(pa)
    _add_cal(pa)
    pa.add_argument("--work-dir", required=True)
    pa.add_argument("--summary-out", default=None)
    pa.add_argument("--k-samples", type=int, default=16)

    args = parser.parse_args()
    if args.subcommand == "stage1-single":
        return cmd_stage1_single(args)
    if args.subcommand == "stage1-shard":
        return cmd_stage1_shard(args)
    if args.subcommand == "stage2-single":
        return cmd_stage2_single(args)
    if args.subcommand == "stage2-cal":
        return cmd_stage2_cal(args)
    if args.subcommand == "stage3-single":
        return cmd_stage3_single(args)
    if args.subcommand == "stage3-shard":
        return cmd_stage3_shard(args)
    if args.subcommand == "aggregate":
        return cmd_aggregate(args)
    raise ValueError(args.subcommand)


if __name__ == "__main__":
    raise SystemExit(main())
