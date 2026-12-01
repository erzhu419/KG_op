#!/usr/bin/env python3
"""Option C Study 2 — Preregistered Confirmation Runner v2.1 (GPT-6 Pro & Codex Hardened).

Closes EVERY pre-launch requirement (P0-1..P0-3, P1-1..P1-6, V2-P0-1..2, V2-P1-1..5):
  - Immutable canonical 3-archive manifest (3 x 120 sources = 0..359; 72 targets = 360..431;
    432 unique seeds/family, zero overlap with dev band 30000000..39999999). Tier-B filters
    archive IDs {0,1} without ever renumbering targets, and every reference load asserts exact
    family, manifest_schema, seed, instance_id, role, and item_index identity (V2-P0-1).
  - Degenerate zero-variance interaction handling + finite [0, 1] component p-value validation
    before BOTH IUT aggregation and Holm step-down (V2-P0-2).
  - Pre-target cohort lock (`stage1-sources` -> Stage 2A/1B/2B/2C/2D -> `check-budget-gate`
    -> `stage1-targets` -> `stage3-eval`) using exact shard-wave paid-allocation reservation
    <= 60.0 paid core-hours, bound gate JSON enforcement, and append-only nanosecond receipts
    in `finally:` blocks (V2-P1-1, V2-P1-3).
  - Symmetric verified-witness fallback (`min(probe, witness)`) for BOTH learned OptSet and
    training-free calibrated `OptSet-LPThresh`, with isolated Stage-2C service-cost and probe-status
    audit trails (V2-P1-4).
  - Strict RFC-8259 JSON encoding (`allow_nan=False`), exact zero-slack 1% witness verification,
    and complete balanced target/archive/arm grid validation before analysis (V2-P1-3, V2-P1-5).
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
from pathlib import Path
import pickle
import socket
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import uuid

import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.benchmarks.optionc_loose_lp_families import (
    MCNFInstance,
    build_mcnf_highs,
    generate_mcnf_instance,
    generate_mmcn_instance,
    mcnf_context_vector,
    solve_lp_value,
)
from src.stalactite.calibration import required_eps_r_for_stat_quality
from src.stalactite.mcnf_localization import (
    OPTSET_GAMMA_GRID,
    OPTSET_LP_THETA_GRID,
    calibrate_optset_from_indices,
    calibrate_witness_gamma_ensemble,
    compute_optset_cal_detailed_for_gamma,
    compute_optset_cal_detailed_for_lp_theta,
    export_optset_gamma_cuts,
    export_optset_lp_cuts,
    extract_mcnf_predecision_features,
    train_mcnf_ensemble,
)
from src.baselines.conformal_early_stopping import (
    calibrate_clarke_stellato_from_monitored_runs,
    fit_clarke_stellato_predictor,
    lb_rel_gap_to_highs_gap,
    record_mcnf_solver_trace,
    run_clarke_stellato_online,
)
from src.baselines.study2_audit import (
    BUDGET_GRID,
    clopper_pearson_ci,
    compute_lp_threshold_bounds,
    evaluate_arm_trace_atomic,
    holm_step_down,
    iut_max_p,
    paired_target_margin_test,
    validate_p_value,
    warm_start_loc_pred,
    warm_start_nn3,
)

MANIFEST_SCHEMA = "optionc_study2_canonical_v2"
R_CUT = 0.01
R_TARGET = 0.02
DELTA_CUT = 0.05
EPS_R_TARGET = required_eps_r_for_stat_quality(R_TARGET, R_CUT)  # 1/102
HIGHS_DET_2PCT_GAP = lb_rel_gap_to_highs_gap(R_TARGET, margin=1e-6)
HARD_CAP_PAID_CORE_HOURS = 60.0
PREREG_STAGE1_TARGETS_TIME_LIMIT = 150.0
PREREG_STAGE3_TIME_LIMIT = 30.0

N_ARCHIVES = 3
N_TRN = 60
N_CAL = 60
N_SOURCES_PER_FAMILY = N_ARCHIVES * (N_TRN + N_CAL)  # 360
N_ID = 48
N_OOD_A = 12
N_OOD_B = 12
N_TARGETS_PER_FAMILY = N_ID + N_OOD_A + N_OOD_B  # 72

FAMILY_SPECS: Dict[str, Dict[str, Any]] = {
    "mcnf_b": {
        "family_id": "MCNF_B_15n_60e_26k_fr12_ct2p4",
        "profile": "Profile_II_LooseLP_HighBinaryUncertainty",
        "src_seed_base": 41000000,
        "tgt_seed_base": 41100000,
        "ood_a": "demand_shift",
        "ood_b": "cost_shift",
        "params": {"n_nodes": 15, "n_arcs": 60, "n_comm": 26, "fixed_ratio": 12.0, "cap_tightness": 2.4},
    },
    "mmcn_p1": {
        "family_id": "MMCN_P1_5h_13s_38dir_fr9p5",
        "profile": "Profile_III_LooseLP_ConsolidationBackbone",
        "src_seed_base": 42000000,
        "tgt_seed_base": 42100000,
        "ood_a": "corridor_surge",
        "ood_b": "cost_shift",
        "params": {"n_hubs": 5, "n_spokes": 13, "n_direct_express": 38, "n_comm": 38, "fixed_ratio": 9.5, "cap_tightness": 2.25},
    },
}

ALL_ARMS: Tuple[str, ...] = (
    "Cold-Start",
    "Nearest-Context",
    "LP-Thresh-1e-4",
    "OptSet-LPThresh",
    "CS-Cold",
    "CS-WarmLocPred",
    "Witness-Coord-EB",
    "OptSet-Coord-Equiv",
    "OptSet-Coord-EB",
    "OptSet-Coord-EB+B0",
)


def build_confirmation_manifest(family: str, n_archives: int = N_ARCHIVES) -> Dict[str, Any]:
    if family not in FAMILY_SPECS:
        raise ValueError(f"Unknown family={family!r}; expected {list(FAMILY_SPECS)}")
    if int(n_archives) != N_ARCHIVES:
        raise ValueError(
            f"Canonical confirmation manifest is immutable at n_archives={N_ARCHIVES} (got {n_archives}). "
            "Filter eval_blocks by archive_id < authorized_archives without renumbering targets."
        )
    cfg = FAMILY_SPECS[family]
    src_base = int(cfg["src_seed_base"])
    tgt_base = int(cfg["tgt_seed_base"])

    ref_items: List[Dict[str, Any]] = []
    trn_items: List[Dict[str, Any]] = []
    cal_items: List[Dict[str, Any]] = []
    idx = 0
    seen_seeds = set()
    explicit_seeds: Dict[str, List[int]] = {}

    for a in range(int(n_archives)):
        trn_sd_list = []
        for k in range(N_TRN):
            sd = src_base + a * 1000 + k
            assert sd not in seen_seeds
            seen_seeds.add(sd)
            trn_sd_list.append(sd)
            rec = {
                "item_index": idx,
                "role": "archive",
                "archive_id": a,
                "split": "trn",
                "ood_mode": None,
                "local_idx": k,
                "seed": sd,
                "instance_id": f"{family}_a{a}_trn_{k:03d}",
            }
            ref_items.append(rec)
            trn_items.append(rec)
            idx += 1
        explicit_seeds[f"archive_{a}_trn"] = trn_sd_list

        cal_sd_list = []
        for k in range(N_CAL):
            sd = src_base + a * 1000 + 200 + k
            assert sd not in seen_seeds
            seen_seeds.add(sd)
            cal_sd_list.append(sd)
            rec = {
                "item_index": idx,
                "role": "archive",
                "archive_id": a,
                "split": "cal",
                "ood_mode": None,
                "local_idx": k,
                "seed": sd,
                "instance_id": f"{family}_a{a}_cal_{k:03d}",
            }
            ref_items.append(rec)
            cal_items.append(rec)
            idx += 1
        explicit_seeds[f"archive_{a}_cal"] = cal_sd_list

    target_items: List[Dict[str, Any]] = []
    for split, ood_mode, cnt, off in (
        ("test_id", None, N_ID, 0),
        (f"test_ood_{cfg['ood_a']}", cfg["ood_a"], N_OOD_A, 100),
        (f"test_ood_{cfg['ood_b']}", cfg["ood_b"], N_OOD_B, 200),
    ):
        t_sd_list = []
        for k in range(cnt):
            sd = tgt_base + off + k
            assert sd not in seen_seeds
            seen_seeds.add(sd)
            t_sd_list.append(sd)
            rec = {
                "item_index": idx,
                "role": "target",
                "archive_id": None,
                "split": split,
                "ood_mode": ood_mode,
                "local_idx": k,
                "seed": sd,
                "instance_id": f"{family}_{split}_{k:03d}",
            }
            ref_items.append(rec)
            target_items.append(rec)
            idx += 1
        explicit_seeds[split] = t_sd_list

    # Strict disjointness assertion vs all dev/probe bands (30000000..39999999)
    for sd in seen_seeds:
        assert not (30000000 <= sd < 40000000), f"Seed {sd} overlaps dev band!"

    eval_blocks: List[Dict[str, Any]] = []
    b_idx = 0
    for a in range(int(n_archives)):
        for t_rec in target_items:
            eval_blocks.append(
                {
                    "block_index": b_idx,
                    "archive_id": a,
                    "target_item": t_rec,
                }
            )
            b_idx += 1

    return {
        "manifest_schema": MANIFEST_SCHEMA,
        "family": family,
        "spec": cfg,
        "n_archives": int(N_ARCHIVES),
        "n_arms": len(ALL_ARMS),
        "arms": list(ALL_ARMS),
        "n_ref_items": len(ref_items),
        "n_source_items": len(trn_items) + len(cal_items),
        "n_trn_items": len(trn_items),
        "n_cal_items": len(cal_items),
        "n_target_items": len(target_items),
        "n_eval_blocks": len(eval_blocks),
        "n_unique_seeds": len(seen_seeds),
        "explicit_seeds": explicit_seeds,
        "ref_items": ref_items,
        "source_items": ref_items[:N_SOURCES_PER_FAMILY],
        "trn_items": trn_items,
        "cal_items": cal_items,
        "target_items": target_items,
        "eval_blocks": eval_blocks,
    }


def make_inst(family: str, item: Dict[str, Any]) -> MCNFInstance:
    cfg = FAMILY_SPECS[family]["params"]
    if family == "mcnf_b":
        return generate_mcnf_instance(
            seed=int(item["seed"]),
            n_nodes=cfg["n_nodes"],
            n_arcs=cfg["n_arcs"],
            n_comm=cfg["n_comm"],
            fixed_ratio=cfg["fixed_ratio"],
            cap_tightness=cfg["cap_tightness"],
            instance_id=str(item["instance_id"]),
            ood_mode=item["ood_mode"],
        )
    return generate_mmcn_instance(
        seed=int(item["seed"]),
        n_hubs=cfg["n_hubs"],
        n_spokes=cfg["n_spokes"],
        n_direct_express=cfg["n_direct_express"],
        n_comm=cfg["n_comm"],
        fixed_ratio=cfg["fixed_ratio"],
        cap_tightness=cfg["cap_tightness"],
        instance_id=str(item["instance_id"]),
        ood_mode=item["ood_mode"],
    )


CANONICAL_CODE_FILES: Tuple[str, ...] = (
    "src/core/interfaces.py",
    "src/stalactite/calibration.py",
    "src/stalactite/explicit_cuts.py",
    "src/benchmarks/optionc_loose_lp_families.py",
    "src/stalactite/mcnf_localization.py",
    "src/baselines/conformal_early_stopping.py",
    "src/baselines/study2_audit.py",
    "experiments/run_optionc_study2_confirmation.py",
)


def _get_git_commit() -> str:
    """Return known 40-hex git commit SHA from .git or cluster-synced .synced_git_commit (never fails open)."""
    sha = ""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            sha = res.stdout.strip()
    except Exception:
        sha = ""
    if not sha:
        sync_file = REPO_ROOT / ".synced_git_commit"
        if sync_file.exists():
            sha = sync_file.read_text(encoding="utf-8").strip()
    if len(sha) != 40 or any(c not in "0123456789abcdefABCDEF" for c in sha):
        raise RuntimeError(f"Unable to determine valid 40-hex git commit identity (got {sha!r}); failing closed.")
    return sha.lower()


def _get_code_sha256() -> str:
    """Deterministic SHA-256 digest of the canonical confirmation code files."""
    h = hashlib.sha256()
    for rel in CANONICAL_CODE_FILES:
        p = REPO_ROOT / rel
        if not p.exists():
            raise RuntimeError(f"Missing canonical code file for digest: {p}")
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def _canonical_study_ledger_paths(work_dir_mmcn: Path, work_dir_mcnf: Path) -> Tuple[Path, Path]:
    """Single canonical ledger + exclusive lock path for a bound (mmcn, mcnf) study pair, independent of gate filename."""
    anchor = work_dir_mmcn.resolve()
    pair_tag = hashlib.sha256(f"{work_dir_mmcn.resolve()}|{work_dir_mcnf.resolve()}".encode("utf-8")).hexdigest()[:12]
    return (
        anchor / f".study2_budget_ledger_{pair_tag}.jsonl",
        anchor / f".study2_budget_ledger_{pair_tag}.lock",
    )


def _sanitize_diag_infs(obj: Any) -> Any:
    """Convert diagnostic +/-inf to None for strict RFC-8259 JSON; strictly reject any NaN."""
    if isinstance(obj, float):
        if math.isnan(obj):
            raise ValueError("Refusing to serialize NaN into strict confirmation JSON.")
        if math.isinf(obj):
            return None
        return obj
    if isinstance(obj, (np.floating,)):
        fv = float(obj)
        if math.isnan(fv):
            raise ValueError("Refusing to serialize NaN into strict confirmation JSON.")
        if math.isinf(fv):
            return None
        return fv
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_diag_infs(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_diag_infs(v) for v in obj]
    return obj


def _dumps_strict_json(obj: Any, indent: Optional[int] = 2) -> str:
    """Serialize strictly RFC-8259 JSON (`allow_nan=False`), forbidding NaN/Infinity tokens."""
    return json.dumps(obj, indent=indent, allow_nan=False)


def _assert_reference_identity(ref: Dict[str, Any], expected_family: str, expected_item: Dict[str, Any]) -> None:
    """V2-P0-1: Reject foreign, mis-indexed, cross-family, or wrong-role reference pickles before execution."""
    if not isinstance(ref, dict) or "item" not in ref:
        raise AssertionError("Malformed reference pickle missing 'item' metadata.")
    ref_fam = ref.get("family")
    if ref_fam != expected_family:
        raise AssertionError(f"Foreign family in reference record: got {ref_fam!r}, expected {expected_family!r}")
    ref_schema = ref.get("manifest_schema")
    if ref_schema != MANIFEST_SCHEMA:
        raise AssertionError(f"Manifest schema mismatch in reference record: got {ref_schema!r}, expected {MANIFEST_SCHEMA!r}")
    r_it = ref["item"]
    if int(r_it["seed"]) != int(expected_item["seed"]):
        raise AssertionError(f"Reference seed mismatch: got {r_it['seed']}, expected {expected_item['seed']}")
    if str(r_it["instance_id"]) != str(expected_item["instance_id"]):
        raise AssertionError(f"Reference instance_id mismatch: got {r_it['instance_id']!r}, expected {expected_item['instance_id']!r}")
    if str(r_it["role"]) != str(expected_item["role"]):
        raise AssertionError(f"Reference role mismatch: got {r_it['role']!r}, expected {expected_item['role']!r}")
    if int(r_it["item_index"]) != int(expected_item["item_index"]):
        raise AssertionError(f"Reference item_index mismatch: got {r_it['item_index']}, expected {expected_item['item_index']}")


def _fsync_dir(dir_path: Path) -> None:
    """Fsync a directory descriptor after atomic rename or file creation for POSIX crash durability."""
    fd = os.open(str(dir_path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_receipt(work_dir: Path, stem: str, rec: Dict[str, Any]) -> None:
    """Append-only fsync-durable strict-JSON receipt writer using nanosecond timestamp."""
    rdir = work_dir / "receipts"
    rdir.mkdir(parents=True, exist_ok=True)
    clean_stem = stem[:-5] if stem.endswith(".json") else stem
    target = rdir / f"{clean_stem}_{time.time_ns()}.json"
    tmp = rdir / f".{target.name}.tmp"
    payload = _dumps_strict_json(rec, indent=2)
    with tmp.open("w", encoding="utf-8") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, target)
    _fsync_dir(rdir)


# =============================================================================
# Stage 1 (Pre-Target Sources: 0..359) & Stage 1 Targets (Post-Gate: 360..431)
# =============================================================================

def _stage1_one(family: str, item: Dict[str, Any], time_limit: float) -> Dict[str, Any]:
    t0 = time.monotonic()
    deadline = t0 + float(time_limit)
    inst = make_inst(family, item)
    feats = extract_mcnf_predecision_features(inst, deadline_monotonic=deadline)
    ctx = mcnf_context_vector(inst)
    tr = record_mcnf_solver_trace(inst, time_limit=time_limit, mip_rel_gap=1e-4, dt=0.25, arm_start_monotonic=t0)
    u_ref = float(tr.u_final)
    l_ref = float(tr.l_final)
    # Exact conservative witness verification (zero outward slack!)
    verified_1pct = bool(
        tr.y_final is not None
        and math.isfinite(u_ref)
        and math.isfinite(l_ref)
        and l_ref > 1e-9
        and u_ref <= (1.0 + R_CUT) * l_ref
    )
    return {
        "manifest_schema": MANIFEST_SCHEMA,
        "family": family,
        "item": item,
        "feats": feats,
        "ctx_vec": ctx,
        "cold_trace": tr,
        "u_ref": u_ref,
        "l_ref": l_ref,
        "verified_1pct": verified_1pct,
        "pure_lp_gap": (u_ref - feats.z_lp) / u_ref if (math.isfinite(u_ref) and u_ref > 0) else float("inf"),
        "root_cut_gap": (u_ref - tr.root_bound) / u_ref if (math.isfinite(u_ref) and u_ref > 0 and math.isfinite(tr.root_bound)) else float("inf"),
        "item_wall_sec": float(time.monotonic() - t0),
    }


def _run_stage1_items(
    family: str,
    work_dir: Path,
    items: List[Dict[str, Any]],
    expected_role: str,
    stage_name: str,
    receipt_prefix: str,
    workers: int,
    shard_id: str,
    time_limit: float,
    admission_id: Optional[str] = None,
) -> None:
    for it in items:
        assert str(it["role"]) == expected_role, f"{stage_name} received item with role={it['role']!r}, expected {expected_role!r}"
    (work_dir / "stage1").mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    eff_w = max(1, min(int(workers), len(items)))
    sum_w = 0.0
    n_done = 0
    status = "ok"
    try:
        with ProcessPoolExecutor(max_workers=eff_w) as ex:
            futs = {ex.submit(_stage1_one, family, it, time_limit): it for it in items}
            for fut in as_completed(futs):
                it = futs[fut]
                res = fut.result()
                sum_w += res["item_wall_sec"]
                n_done += 1
                with (work_dir / "stage1" / f"item_{it['item_index']:04d}.pkl").open("wb") as f:
                    pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
    except BaseException:
        status = "failed"
        raise
    finally:
        wall = time.monotonic() - t0
        _write_receipt(
            work_dir,
            f"{receipt_prefix}_{shard_id}",
            {
                "stage": stage_name,
                "status": status,
                "admission_id": admission_id,
                "canonical_ids": [int(it["item_index"]) for it in items] if status == "ok" else [],
                "family": family,
                "shard_id": shard_id,
                "node": socket.gethostname(),
                "n_items_planned": len(items),
                "n_items": n_done,
                "eff_workers": eff_w,
                "time_limit_sec": float(time_limit),
                "wall_sec": wall,
                "sum_item_wall_sec": sum_w,
                "core_hours_eff_workers_wall": eff_w * wall / 3600.0,
                "core_hours_item_wall_sum": sum_w / 3600.0,
                "completed_utc": datetime.now(timezone.utc).isoformat(),
            },
        )


def run_stage1_sources(
    family: str,
    work_dir: Path,
    start_idx: int,
    end_idx: int,
    workers: int,
    shard_id: str,
    time_limit: float,
    admission_id: Optional[str] = None,
) -> None:
    """Pre-gate Stage 1: solve ONLY canonical archive source items (0..359)."""
    mf = build_confirmation_manifest(family)
    items = mf["source_items"][start_idx:end_idx]
    _run_stage1_items(
        family, work_dir, items, "archive", "stage1_sources", "s1s", workers, shard_id, time_limit, admission_id=admission_id
    )


def run_stage1_targets(
    family: str,
    work_dir: Path,
    start_idx: int,
    end_idx: int,
    workers: int,
    shard_id: str,
    time_limit: float,
    admission_id: Optional[str] = None,
) -> None:
    """Post-gate Stage 1: solve ONLY canonical confirmation target items (360..431) after cohort lock."""
    mf = build_confirmation_manifest(family)
    items = mf["target_items"][start_idx:end_idx]
    _run_stage1_items(
        family, work_dir, items, "target", "stage1_targets", "s1t", workers, shard_id, time_limit, admission_id=admission_id
    )


# =============================================================================
# Stage 2A: Train Frozen 3-Seed Equivariant & EB Ensembles Strictly on trn
# =============================================================================

def _train_loc_archive(family: str, work_dir: Path, archive_id: int) -> Dict[str, Any]:
    t0 = time.monotonic()
    mf = build_confirmation_manifest(family)
    trn_items = [it for it in mf["trn_items"] if it["archive_id"] == archive_id]
    cal_items = [it for it in mf["cal_items"] if it["archive_id"] == archive_id]
    trn_recs = []
    for it in trn_items:
        rec = pickle.load((work_dir / "stage1" / f"item_{it['item_index']:04d}.pkl").open("rb"))
        _assert_reference_identity(rec, family, it)
        trn_recs.append(rec)
    cal_recs = []
    for it in cal_items:
        rec = pickle.load((work_dir / "stage1" / f"item_{it['item_index']:04d}.pkl").open("rb"))
        _assert_reference_identity(rec, family, it)
        cal_recs.append(rec)

    # Guard against missing y_final on training fold (Codex wiring fix)
    valid_trn = [r for r in trn_recs if r["cold_trace"].y_final is not None]
    if len(valid_trn) < 5:
        raise RuntimeError(f"Archive {archive_id} has only {len(valid_trn)} valid training witnesses (< 5).")
    trn_feats = [r["feats"] for r in valid_trn]
    trn_ys = [r["cold_trace"].y_final for r in valid_trn]
    cal_feats = [r["feats"] for r in cal_recs]
    cal_ys = [r["cold_trace"].y_final for r in cal_recs]
    cal_ver = [bool(r["verified_1pct"]) for r in cal_recs]

    seed_base = 1000 * (archive_id + 1) + (100 if family == "mcnf_b" else 500)
    ens_equiv = train_mcnf_ensemble(trn_feats, trn_ys, seeds=(seed_base + 1, seed_base + 38, seed_base + 75), include_backbone_prior=False)
    ens_eb = train_mcnf_ensemble(trn_feats, trn_ys, seeds=(seed_base + 11, seed_base + 48, seed_base + 85), include_backbone_prior=True)
    spec_witness_eb = calibrate_witness_gamma_ensemble(ens_eb, cal_feats, cal_ys, cal_ver, delta_cut=DELTA_CUT, r_cut=R_CUT)

    # Strictly training-only 3-NN retrieval index (aligned with valid_trn)
    trn_ctx_raw = np.vstack([r["ctx_vec"] for r in valid_trn])
    trn_ctx_mu = np.mean(trn_ctx_raw, axis=0)
    trn_ctx_sd = np.maximum(np.std(trn_ctx_raw, axis=0), 1e-6)
    trn_ctx_z = (trn_ctx_raw - trn_ctx_mu) / trn_ctx_sd

    pre_bundle = {
        "family": family,
        "archive_id": archive_id,
        "ens_equiv": ens_equiv,
        "ens_eb": ens_eb,
        "spec_witness_eb": spec_witness_eb,
        "trn_ctx_z": trn_ctx_z,
        "trn_ctx_mu": trn_ctx_mu,
        "trn_ctx_sd": trn_ctx_sd,
        "trn_ys": trn_ys,
    }
    (work_dir / "stage2").mkdir(parents=True, exist_ok=True)
    with (work_dir / "stage2" / f"archive_{archive_id}_loc.pkl").open("wb") as f:
        pickle.dump(pre_bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    wall = time.monotonic() - t0
    return {
        "archive_id": archive_id,
        "wall_sec": wall,
        "equiv_oof_acc": ens_equiv.oof_arc_accuracy_mean,
        "eb_oof_acc": ens_eb.oof_arc_accuracy_mean,
        "gamma_witness_eb": spec_witness_eb.threshold_value,
        "n_cal_verified_1pct": int(sum(cal_ver)),
    }


def run_stage2a_train_loc(family: str, work_dir: Path, workers: int = 3, admission_id: Optional[str] = None) -> None:
    t0 = time.monotonic()
    eff_w = min(N_ARCHIVES, int(workers))
    diags: List[Dict[str, Any]] = []
    status = "ok"
    try:
        with ProcessPoolExecutor(max_workers=eff_w) as ex:
            diags = list(ex.map(_train_loc_archive, [family] * N_ARCHIVES, [work_dir] * N_ARCHIVES, list(range(N_ARCHIVES))))
    except BaseException:
        status = "failed"
        raise
    finally:
        wall = time.monotonic() - t0
        _write_receipt(
            work_dir,
            f"s2a_{family}",
            {
                "stage": "stage2a_train_loc",
                "status": status,
                "admission_id": admission_id,
                "canonical_ids": [int(d["archive_id"]) for d in diags] if status == "ok" else [],
                "family": family,
                "shard_id": f"s2a_{family}",
                "node": socket.gethostname(),
                "n_items": len(diags),
                "eff_workers": eff_w,
                "wall_sec": wall,
                "sum_item_wall_sec": sum(d["wall_sec"] for d in diags),
                "core_hours_eff_workers_wall": eff_w * wall / 3600.0,
                "core_hours_item_wall_sum": sum(d["wall_sec"] for d in diags) / 3600.0,
                "completed_utc": datetime.now(timezone.utc).isoformat(),
            },
        )
    print(_dumps_strict_json(_sanitize_diag_infs(diags), indent=2), flush=True)


# =============================================================================
# Stage 1B: Training-ONLY WarmLocPred Traces (180 / family, 90s cap)
# =============================================================================

def _stage1b_one(family: str, work_dir: Path, item: Dict[str, Any], time_limit: float) -> Dict[str, Any]:
    t0 = time.monotonic()
    a_id = int(item["archive_id"])
    pre_b = pickle.load((work_dir / "stage2" / f"archive_{a_id}_loc.pkl").open("rb"))
    inst = make_inst(family, item)
    arm_t0 = time.monotonic()
    deadline = arm_t0 + float(time_limit)
    ws_col, ws_u, ws_wall = None, float("inf"), 0.0
    try:
        feats = extract_mcnf_predecision_features(inst, deadline_monotonic=deadline)
        p_arc = pre_b["ens_eb"].predict_p_arc(feats)
        ws_col, ws_u, ws_w = warm_start_loc_pred(inst, p_arc, deadline_monotonic=deadline)
        ws_wall = feats.total_wall_sec + ws_w
    except TimeoutError:
        ws_wall = time.monotonic() - arm_t0
    tr = record_mcnf_solver_trace(
        inst,
        time_limit=time_limit,
        mip_rel_gap=1e-4,
        warm_start_col_value=ws_col,
        warm_start_overhead_sec=ws_wall,
        dt=0.25,
        arm_start_monotonic=arm_t0,
        initial_incumbent_u=ws_u if math.isfinite(ws_u) else None,
    )
    return {
        "manifest_schema": MANIFEST_SCHEMA,
        "family": family,
        "item": item,
        "warm_trace": tr,
        "ws_u": ws_u,
        "item_wall_sec": float(time.monotonic() - t0),
    }


def run_stage1b_trn_warm(
    family: str,
    work_dir: Path,
    start_idx: int,
    end_idx: int,
    workers: int,
    shard_id: str,
    time_limit: float,
    admission_id: Optional[str] = None,
) -> None:
    mf = build_confirmation_manifest(family)
    items = mf["trn_items"][start_idx:end_idx]
    (work_dir / "stage1b").mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    eff_w = max(1, min(int(workers), len(items)))
    sum_w = 0.0
    n_done = 0
    status = "ok"
    try:
        with ProcessPoolExecutor(max_workers=eff_w) as ex:
            futs = {ex.submit(_stage1b_one, family, work_dir, it, time_limit): it for it in items}
            for fut in as_completed(futs):
                it = futs[fut]
                res = fut.result()
                sum_w += res["item_wall_sec"]
                n_done += 1
                with (work_dir / "stage1b" / f"trn_{it['item_index']:04d}.pkl").open("wb") as f:
                    pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
    except BaseException:
        status = "failed"
        raise
    finally:
        wall = time.monotonic() - t0
        _write_receipt(
            work_dir,
            f"s1b_{shard_id}",
            {
                "stage": "stage1b_trn_warm",
                "status": status,
                "admission_id": admission_id,
                "canonical_ids": [int(it["item_index"]) for it in items] if status == "ok" else [],
                "family": family,
                "shard_id": shard_id,
                "node": socket.gethostname(),
                "n_items_planned": len(items),
                "n_items": n_done,
                "eff_workers": eff_w,
                "wall_sec": wall,
                "sum_item_wall_sec": sum_w,
                "core_hours_eff_workers_wall": eff_w * wall / 3600.0,
                "core_hours_item_wall_sum": sum_w / 3600.0,
                "completed_utc": datetime.now(timezone.utc).isoformat(),
            },
        )


# =============================================================================
# Stage 2B: Fit Uncalibrated Frozen CS LSTMs Strictly on trn
# =============================================================================

def _fit_cs_lstm_archive(family: str, work_dir: Path, archive_id: int) -> Dict[str, Any]:
    t0 = time.monotonic()
    mf = build_confirmation_manifest(family)
    trn_items = [it for it in mf["trn_items"] if it["archive_id"] == archive_id]
    trn_recs = []
    for it in trn_items:
        rec = pickle.load((work_dir / "stage1" / f"item_{it['item_index']:04d}.pkl").open("rb"))
        _assert_reference_identity(rec, family, it)
        trn_recs.append(rec)
    trn_warm_recs = []
    for it in trn_items:
        wrec = pickle.load((work_dir / "stage1b" / f"trn_{it['item_index']:04d}.pkl").open("rb"))
        _assert_reference_identity(wrec, family, it)
        trn_warm_recs.append(wrec)

    trn_z_lp = [float(r["feats"].z_lp) for r in trn_recs]
    trn_u_ref = [float(r["u_ref"]) for r in trn_recs]
    trn_gctx = [r["feats"].global_features for r in trn_recs]
    sd = 2000 * (archive_id + 1) + (17 if family == "mcnf_b" else 93)

    cs_cold_base = fit_clarke_stellato_predictor(
        [r["cold_trace"] for r in trn_recs], trn_z_lp, trn_u_ref, trn_gctx, epsilon=R_TARGET, alpha=DELTA_CUT, seed=sd
    )
    cs_warm_base = fit_clarke_stellato_predictor(
        [r["warm_trace"] for r in trn_warm_recs], trn_z_lp, trn_u_ref, trn_gctx, epsilon=R_TARGET, alpha=DELTA_CUT, seed=sd + 1
    )
    with (work_dir / "stage2" / f"archive_{archive_id}_cs_base.pkl").open("wb") as f:
        pickle.dump({"cs_cold_base": cs_cold_base, "cs_warm_base": cs_warm_base}, f, protocol=pickle.HIGHEST_PROTOCOL)
    wall = time.monotonic() - t0
    return {"archive_id": archive_id, "wall_sec": wall, "cold_loss": cs_cold_base.train_loss_final, "warm_loss": cs_warm_base.train_loss_final}


def run_stage2b_fit_lstm(family: str, work_dir: Path, workers: int = 3, admission_id: Optional[str] = None) -> None:
    t0 = time.monotonic()
    eff_w = min(N_ARCHIVES, int(workers))
    diags: List[Dict[str, Any]] = []
    status = "ok"
    try:
        with ProcessPoolExecutor(max_workers=eff_w) as ex:
            diags = list(ex.map(_fit_cs_lstm_archive, [family] * N_ARCHIVES, [work_dir] * N_ARCHIVES, list(range(N_ARCHIVES))))
    except BaseException:
        status = "failed"
        raise
    finally:
        wall = time.monotonic() - t0
        _write_receipt(
            work_dir,
            f"s2b_{family}",
            {
                "stage": "stage2b_fit_lstm",
                "status": status,
                "admission_id": admission_id,
                "canonical_ids": [int(d["archive_id"]) for d in diags] if status == "ok" else [],
                "family": family,
                "shard_id": f"s2b_{family}",
                "node": socket.gethostname(),
                "n_items": len(diags),
                "eff_workers": eff_w,
                "wall_sec": wall,
                "sum_item_wall_sec": sum(d["wall_sec"] for d in diags),
                "core_hours_eff_workers_wall": eff_w * wall / 3600.0,
                "core_hours_item_wall_sum": sum(d["wall_sec"] for d in diags) / 3600.0,
                "completed_utc": datetime.now(timezone.utc).isoformat(),
            },
        )
    print(_dumps_strict_json(_sanitize_diag_infs(diags), indent=2), flush=True)


# =============================================================================
# Stage 2C: Parallel P0-2 Monitored CS Calibration + OptSet Calibration (180 cal / family)
# =============================================================================

def _cal_one_item(family: str, work_dir: Path, item: Dict[str, Any], cs_cal_cap: float = 120.0, optset_cap: float = 10.0) -> Dict[str, Any]:
    t0 = time.monotonic()
    a_id = int(item["archive_id"])
    ref = pickle.load((work_dir / "stage1" / f"item_{item['item_index']:04d}.pkl").open("rb"))
    _assert_reference_identity(ref, family, item)
    pre_b = pickle.load((work_dir / "stage2" / f"archive_{a_id}_loc.pkl").open("rb"))
    cs_b = pickle.load((work_dir / "stage2" / f"archive_{a_id}_cs_base.pkl").open("rb"))
    inst = make_inst(family, item)
    l_ref = float(ref["l_ref"])
    y_ref = ref["cold_trace"].y_final
    ver_1pct = bool(ref["verified_1pct"])

    # 1. P0-2 Live Monitored CS-Cold Calibration (shared StreamingCSController; common-prefix contract)
    arm_t0 = time.monotonic()
    try:
        feats_c = extract_mcnf_predecision_features(inst, deadline_monotonic=arm_t0 + cs_cal_cap)
        cs_cold_run = run_clarke_stellato_online(
            inst,
            cs_model=cs_b["cs_cold_base"],
            z_lp=feats_c.z_lp,
            context_summary=feats_c.global_features,
            budget_sec=cs_cal_cap,
            arm_start_monotonic=arm_t0,
            enable_statistical_stop=False,
            cal_stop_l_ref=l_ref,
        )
    except TimeoutError:
        cs_cold_run = {"monitored_eval_trace": [], "total_wall_sec": float(time.monotonic() - arm_t0)}

    # 2. P0-2 Live Monitored CS-WarmLocPred Calibration (same frozen 3-seed EB predictor warm start)
    arm_t0_w = time.monotonic()
    dl_w = arm_t0_w + cs_cal_cap
    try:
        feats_w = extract_mcnf_predecision_features(inst, deadline_monotonic=dl_w)
        p_eb_w = pre_b["ens_eb"].predict_p_arc(feats_w)
        ws_col, ws_u, ws_wall = warm_start_loc_pred(inst, p_eb_w, deadline_monotonic=dl_w)
        cs_warm_run = run_clarke_stellato_online(
            inst,
            cs_model=cs_b["cs_warm_base"],
            z_lp=feats_w.z_lp,
            context_summary=feats_w.global_features,
            budget_sec=cs_cal_cap,
            warm_start_col_value=ws_col,
            warm_start_overhead_sec=ws_wall,
            arm_start_monotonic=arm_t0_w,
            initial_incumbent_u=ws_u,
            enable_statistical_stop=False,
            cal_stop_l_ref=l_ref,
        )
    except TimeoutError:
        cs_warm_run = {"monitored_eval_trace": [], "total_wall_sec": float(time.monotonic() - arm_t0_w)}

    # 3. Theorem 2(b) OptSet-Loc Conservative Calibration with SYMMETRIC verified-witness fallback (V2-P1-4)
    p_eq = pre_b["ens_equiv"].predict_p_arc(ref["feats"])
    p_eb = pre_b["ens_eb"].predict_p_arc(ref["feats"])
    idx_equiv, diag_equiv = compute_optset_cal_detailed_for_gamma(
        inst, p_eq, l_ref=l_ref, y_ref=y_ref, verified_1pct=ver_1pct, r_cut=R_CUT, cal_solve_cap=optset_cap
    )
    idx_eb, diag_eb = compute_optset_cal_detailed_for_gamma(
        inst, p_eb, l_ref=l_ref, y_ref=y_ref, verified_1pct=ver_1pct, r_cut=R_CUT, cal_solve_cap=optset_cap
    )
    idx_lp, diag_lp = compute_optset_cal_detailed_for_lp_theta(
        inst, ref["feats"].y_lp, l_ref=l_ref, y_ref=y_ref, verified_1pct=ver_1pct, r_cut=R_CUT, cal_solve_cap=optset_cap
    )

    return {
        "manifest_schema": MANIFEST_SCHEMA,
        "family": family,
        "item": item,
        "l_ref": l_ref,
        "cs_cold_trace": cs_cold_run["monitored_eval_trace"],
        "cs_cold_wall": float(cs_cold_run["total_wall_sec"]),
        "cs_warm_trace": cs_warm_run["monitored_eval_trace"],
        "cs_warm_wall": float(cs_warm_run["total_wall_sec"]),
        "idx_equiv": int(idx_equiv),
        "idx_eb": int(idx_eb),
        "idx_lp": int(idx_lp),
        "optset_equiv_wall": float(diag_equiv["wall_sec"]),
        "optset_eb_wall": float(diag_eb["wall_sec"]),
        "optset_lp_wall": float(diag_lp["wall_sec"]),
        "optset_equiv_diag": diag_equiv,
        "optset_eb_diag": diag_eb,
        "optset_lp_diag": diag_lp,
        "item_wall_sec": float(time.monotonic() - t0),
    }


def _summarize_optset_probe_diags(cal_recs: List[Dict[str, Any]], diag_key: str, idx_key: str, n_grid: int) -> Dict[str, Any]:
    counts = {"found": 0, "proven_excluded": 0, "unresolved": 0, "invalid_lref": 0}
    n_probes_total = 0
    n_witness_as_best = 0
    n_probe_improved_over_wit = 0
    n_full_fallback = 0
    wall_sum = 0.0
    for r in cal_recs:
        d = r[diag_key]
        wall_sum += float(d["wall_sec"])
        n_probes_total += int(d["n_probes"])
        if int(r[idx_key]) >= n_grid - 1:
            n_full_fallback += 1
        if int(d["best_idx"]) == int(d["idx_wit"]):
            n_witness_as_best += 1
        elif int(d["best_idx"]) < int(d["idx_wit"]):
            n_probe_improved_over_wit += 1
        for pr in d["probes"]:
            st = str(pr.get("probe_status", "unresolved"))
            counts[st] = counts.get(st, 0) + 1
    return {
        "n_cal": len(cal_recs),
        "total_wall_sec": float(wall_sum),
        "n_probes_total": int(n_probes_total),
        "n_full_domain_fallback": int(n_full_fallback),
        "n_witness_as_best": int(n_witness_as_best),
        "n_probe_improved_over_witness": int(n_probe_improved_over_wit),
        "probe_status_counts": counts,
    }


def run_stage2c_cal_all(
    family: str,
    work_dir: Path,
    start_idx: int,
    end_idx: int,
    workers: int,
    shard_id: str,
    cs_cal_cap: float = 120.0,
    admission_id: Optional[str] = None,
) -> None:
    mf = build_confirmation_manifest(family)
    items = mf["cal_items"][start_idx:end_idx]
    (work_dir / "stage2c").mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    eff_w = max(1, min(int(workers), len(items)))
    sum_w = 0.0
    n_done = 0
    status = "ok"
    try:
        with ProcessPoolExecutor(max_workers=eff_w) as ex:
            futs = {ex.submit(_cal_one_item, family, work_dir, it, cs_cal_cap): it for it in items}
            for fut in as_completed(futs):
                it = futs[fut]
                res = fut.result()
                sum_w += res["item_wall_sec"]
                n_done += 1
                with (work_dir / "stage2c" / f"cal_{it['item_index']:04d}.pkl").open("wb") as f:
                    pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
    except BaseException:
        status = "failed"
        raise
    finally:
        wall = time.monotonic() - t0
        _write_receipt(
            work_dir,
            f"s2c_{shard_id}",
            {
                "stage": "stage2c_cal_all",
                "status": status,
                "admission_id": admission_id,
                "canonical_ids": [int(it["item_index"]) for it in items] if status == "ok" else [],
                "family": family,
                "shard_id": shard_id,
                "node": socket.gethostname(),
                "n_items_planned": len(items),
                "n_items": n_done,
                "eff_workers": eff_w,
                "wall_sec": wall,
                "sum_item_wall_sec": sum_w,
                "core_hours_eff_workers_wall": eff_w * wall / 3600.0,
                "core_hours_item_wall_sum": sum_w / 3600.0,
                "completed_utc": datetime.now(timezone.utc).isoformat(),
            },
        )


def run_stage2d_finalize(family: str, work_dir: Path, admission_id: Optional[str] = None) -> None:
    t0 = time.monotonic()
    mf = build_confirmation_manifest(family)
    diags: List[Dict[str, Any]] = []
    status = "ok"
    try:
        for a in range(N_ARCHIVES):
            pre_b = pickle.load((work_dir / "stage2" / f"archive_{a}_loc.pkl").open("rb"))
            cs_b = pickle.load((work_dir / "stage2" / f"archive_{a}_cs_base.pkl").open("rb"))
            cal_items = [it for it in mf["cal_items"] if it["archive_id"] == a]
            cal_recs = []
            for it in cal_items:
                crec = pickle.load((work_dir / "stage2c" / f"cal_{it['item_index']:04d}.pkl").open("rb"))
                _assert_reference_identity(crec, family, it)
                cal_recs.append(crec)
            cal_l_ref = [float(r["l_ref"]) for r in cal_recs]

            cs_cold = calibrate_clarke_stellato_from_monitored_runs(
                cs_b["cs_cold_base"], [{"monitored_eval_trace": r["cs_cold_trace"]} for r in cal_recs], cal_l_ref, alpha=DELTA_CUT
            )
            cs_warm = calibrate_clarke_stellato_from_monitored_runs(
                cs_b["cs_warm_base"], [{"monitored_eval_trace": r["cs_warm_trace"]} for r in cal_recs], cal_l_ref, alpha=DELTA_CUT
            )
            spec_optset_equiv = calibrate_optset_from_indices([r["idx_equiv"] for r in cal_recs], OPTSET_GAMMA_GRID, "optset_gamma", delta_cut=DELTA_CUT, r_cut=R_CUT)
            spec_optset_eb = calibrate_optset_from_indices([r["idx_eb"] for r in cal_recs], OPTSET_GAMMA_GRID, "optset_gamma", delta_cut=DELTA_CUT, r_cut=R_CUT)
            spec_optset_lp = calibrate_optset_from_indices([r["idx_lp"] for r in cal_recs], OPTSET_LP_THETA_GRID, "optset_lp_theta", delta_cut=DELTA_CUT, r_cut=R_CUT)

            bundle = {
                **pre_b,
                "cs_cold": cs_cold,
                "cs_warm": cs_warm,
                "spec_optset_equiv": spec_optset_equiv,
                "spec_optset_eb": spec_optset_eb,
                "spec_optset_lp": spec_optset_lp,
            }
            with (work_dir / "stage2" / f"archive_{a}_bundle.pkl").open("wb") as f:
                pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)

            def _enc_thresh(val: float) -> Tuple[Optional[float], bool]:
                fv = float(val)
                return (fv, False) if math.isfinite(fv) else (None, True)

            g_wit_val, g_wit_inf = _enc_thresh(pre_b["spec_witness_eb"].threshold_value)
            g_eq_val, g_eq_inf = _enc_thresh(spec_optset_equiv.threshold_value)
            g_eb_val, g_eb_inf = _enc_thresh(spec_optset_eb.threshold_value)
            th_lp = float(spec_optset_lp.threshold_value)

            diag = {
                "archive_id": a,
                "equiv_oof_acc": float(pre_b["ens_equiv"].oof_arc_accuracy_mean),
                "eb_oof_acc": float(pre_b["ens_eb"].oof_arc_accuracy_mean),
                "gamma_witness_eb": g_wit_val,
                "gamma_witness_eb_is_full_domain": g_wit_inf,
                "gamma_optset_equiv": g_eq_val,
                "gamma_optset_equiv_is_full_domain": g_eq_inf,
                "gamma_optset_eb": g_eb_val,
                "gamma_optset_eb_is_full_domain": g_eb_inf,
                "theta_optset_lp": th_lp,
                "theta_optset_lp_is_full_domain": bool(th_lp < 0.0),
                "n_cal_lp_full_fallback": int(spec_optset_lp.n_cal_full_domain_fallback),
                "cs_cold_kappa": float(cs_cold.kappa),
                "cs_cold_n_zero": int(sum(1 for z in cs_cold.cal_z_values if z <= 0.0)),
                "cs_warm_kappa": float(cs_warm.kappa),
                "cs_warm_n_zero": int(sum(1 for z in cs_warm.cal_z_values if z <= 0.0)),
                "cal_service_wall_sec": {
                    "cs_cold": float(sum(r["cs_cold_wall"] for r in cal_recs)),
                    "cs_warm": float(sum(r["cs_warm_wall"] for r in cal_recs)),
                    "optset_equiv": float(sum(r["optset_equiv_wall"] for r in cal_recs)),
                    "optset_eb": float(sum(r["optset_eb_wall"] for r in cal_recs)),
                    "optset_lp": float(sum(r["optset_lp_wall"] for r in cal_recs)),
                },
                "optset_probe_audit": {
                    "equiv": _summarize_optset_probe_diags(cal_recs, "optset_equiv_diag", "idx_equiv", len(OPTSET_GAMMA_GRID)),
                    "eb": _summarize_optset_probe_diags(cal_recs, "optset_eb_diag", "idx_eb", len(OPTSET_GAMMA_GRID)),
                    "lp": _summarize_optset_probe_diags(cal_recs, "optset_lp_diag", "idx_lp", len(OPTSET_LP_THETA_GRID)),
                },
            }
            (work_dir / "stage2" / f"archive_{a}_diag.json").write_text(_dumps_strict_json(diag, indent=2), encoding="utf-8")
            diags.append(diag)
    except BaseException:
        status = "failed"
        raise
    finally:
        wall = time.monotonic() - t0
        _write_receipt(
            work_dir,
            f"s2d_{family}",
            {
                "stage": "stage2d_finalize",
                "status": status,
                "admission_id": admission_id,
                "canonical_ids": [int(d["archive_id"]) for d in diags] if status == "ok" else [],
                "family": family,
                "shard_id": f"s2d_{family}",
                "node": socket.gethostname(),
                "n_items": len(diags),
                "eff_workers": 1,
                "wall_sec": wall,
                "sum_item_wall_sec": wall,
                "core_hours_eff_workers_wall": wall / 3600.0,
                "core_hours_item_wall_sum": wall / 3600.0,
                "completed_utc": datetime.now(timezone.utc).isoformat(),
            },
        )
    print(_dumps_strict_json(diags, indent=2), flush=True)


# =============================================================================
# V2-P1-1 / V2-P1-3 Pre-Target Cohort Lock & Exact Shard-Wave Paid Reservation
# =============================================================================

REQUIRED_PRE_GATE_STAGES: Tuple[str, ...] = (
    "stage1_sources",
    "stage2a_train_loc",
    "stage1b_trn_warm",
    "stage2b_fit_lstm",
    "stage2c_cal_all",
    "stage2d_finalize",
)

# Protocol v2.1.1 (pre-target addendum, targets_untouched=True): empirical process overhead on node001-node006
# was <0.001h; tighten non-scientific startup/unit padding while retaining 100% worst-case timeout reservation
# (152s/target, 302s/10-arm block) and preserving HARD_CAP_PAID_CORE_HOURS = 60.0h unchanged.
POST_GATE_UNIT_HEADROOM_SEC = 2.0
POST_GATE_S1T_STARTUP_H_PER_FAM = 0.02
POST_GATE_S3_STARTUP_H_PER_FAM = 0.05
# Minimum Tier-B confirmation reserve (6.12h stage1-targets + 24.26h stage3-eval at W=36) = 30.38h
PRE_GATE_MIN_CONFIRMATION_RESERVE_H = 30.38
PRE_GATE_BUDGET_CEILING_H = HARD_CAP_PAID_CORE_HOURS - PRE_GATE_MIN_CONFIRMATION_RESERVE_H  # 29.62 h


def _expected_pre_gate_canonical_ids(family: str) -> Dict[str, set]:
    """Exact required canonical item/archive IDs per pre-gate stage."""
    mf = build_confirmation_manifest(family, n_archives=N_ARCHIVES)
    return {
        "stage1_sources": {int(it["item_index"]) for it in mf["source_items"]},
        "stage2a_train_loc": set(range(N_ARCHIVES)),
        "stage1b_trn_warm": {int(it["item_index"]) for it in mf["trn_items"]},
        "stage2b_fit_lstm": set(range(N_ARCHIVES)),
        "stage2c_cal_all": {int(it["item_index"]) for it in mf["cal_items"]},
        "stage2d_finalize": set(range(N_ARCHIVES)),
    }


def _compute_pre_gate_reserve_h(stage: str, n_items: int, workers: int, time_limit: float = 0.0) -> float:
    """Conservative shard-wave paid core-hour reservation for a pre-gate attempt."""
    if n_items <= 0 or int(workers) <= 0:
        raise ValueError(f"Invalid pre-gate shard parameters: n_items={n_items}, workers={workers}")
    eff_w = max(1, min(int(workers), int(n_items)))
    waves = int(math.ceil(int(n_items) / eff_w))
    if stage == "stage1_sources":
        return float(eff_w * waves * (float(time_limit) + 5.0) / 3600.0 + 0.15 * (n_items / float(N_SOURCES_PER_FAMILY)))
    if stage == "stage1b_trn_warm":
        return float(eff_w * waves * (float(time_limit) + 5.0) / 3600.0 + 0.10 * (n_items / float(N_ARCHIVES * N_TRN)))
    if stage == "stage2c_cal_all":
        # Conservative per-item cap: cs_cold (tl) + cs_warm (tl) + 3 OptSet binary searches (<= 110s) + 5s overhead
        return float(eff_w * waves * (2.0 * float(time_limit) + 115.0) / 3600.0 + 0.15 * (n_items / float(N_ARCHIVES * N_CAL)))
    if stage in ("stage2a_train_loc", "stage2b_fit_lstm"):
        return 0.50
    if stage == "stage2d_finalize":
        return 0.10
    raise ValueError(f"Unknown pre-gate stage={stage!r}")


def _load_study_receipts(work_dir_mmcn: Path, work_dir_mcnf: Path) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, Any]], float]:
    """Load all durable paid receipts across both study work directories."""
    by_fam: Dict[str, List[Dict[str, Any]]] = {"mmcn_p1": [], "mcnf_b": []}
    by_aid: Dict[str, Dict[str, Any]] = {}
    total_paid = 0.0
    for fam, wd in (("mmcn_p1", work_dir_mmcn), ("mcnf_b", work_dir_mcnf)):
        rdir = wd / "receipts"
        if rdir.exists():
            for rp in sorted(rdir.glob("*.json")):
                rec = json.loads(rp.read_text(encoding="utf-8"))
                by_fam[fam].append(rec)
                ch = float(rec.get("core_hours_eff_workers_wall", 0.0))
                if (not math.isfinite(ch)) or ch < 0.0:
                    raise RuntimeError(f"Invalid paid core-hours in receipt {rp}: {ch!r}")
                total_paid += ch
                aid = rec.get("admission_id")
                if aid:
                    by_aid[str(aid)] = rec
    return by_fam, by_aid, float(total_paid)


def _replay_study_ledger(ledger_path: Path) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Replay canonical study ledger -> (active_admissions, settled_ok_admissions, settled_failed_admissions)."""
    active: Dict[str, Dict[str, Any]] = {}
    ok_list: List[Dict[str, Any]] = []
    fail_list: List[Dict[str, Any]] = []
    if ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ev = json.loads(line)
            aid = str(ev["admission_id"])
            if ev.get("event") == "admit":
                active[aid] = ev
            elif ev.get("event") == "settle":
                prev = active.pop(aid, None)
                if prev is not None:
                    merged = {**prev, "settle_event": ev}
                    if ev.get("outcome") == "ok":
                        ok_list.append(merged)
                    else:
                        fail_list.append(merged)
    return active, ok_list, fail_list


def admit_pre_gate_attempt(
    work_dir_mmcn: Path,
    work_dir_mcnf: Path,
    family: str,
    stage: str,
    canonical_ids: Sequence[int],
    workers: int,
    reserved_ch: float,
    budget_ceiling_h: float = PRE_GATE_BUDGET_CEILING_H,
) -> str:
    """Durable pre-gate admission recorded BEFORE any source/training/calibration compute starts (V2-P1-1)."""
    if family not in FAMILY_SPECS:
        raise ValueError(f"Unknown family={family!r}")
    if stage not in REQUIRED_PRE_GATE_STAGES:
        raise ValueError(f"Unknown pre-gate stage={stage!r}")
    cids = sorted({int(x) for x in canonical_ids})
    if len(cids) == 0 or len(cids) != len(list(canonical_ids)):
        raise ValueError(f"Pre-gate canonical_ids must be non-empty and unique for {stage}.")
    allowed = _expected_pre_gate_canonical_ids(family)[stage]
    if not set(cids).issubset(allowed):
        raise ValueError(f"Non-canonical IDs requested for {family}/{stage}: {sorted(set(cids) - allowed)[:10]}")
    if (not math.isfinite(float(reserved_ch))) or float(reserved_ch) < 0.0:
        raise ValueError(f"Invalid pre-gate reservation: {reserved_ch!r}")

    cur_commit = _get_git_commit()
    cur_code_sha = _get_code_sha256()
    work_dir_mmcn.mkdir(parents=True, exist_ok=True)
    work_dir_mcnf.mkdir(parents=True, exist_ok=True)
    ledger_path, lock_path = _canonical_study_ledger_paths(work_dir_mmcn, work_dir_mcnf)
    admission_id = f"pre_{family}_{stage}_{uuid.uuid4().hex[:10]}"

    with lock_path.open("a+", encoding="utf-8") as lk:
        fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
        try:
            _, receipts_by_aid, settled_paid_h = _load_study_receipts(work_dir_mmcn, work_dir_mcnf)
            active, ok_list, fail_list = _replay_study_ledger(ledger_path)

            # Fail closed if ANY settled ledger entry is missing its durable receipt on disk!
            missing_rcpts = [str(ev["admission_id"]) for ev in (ok_list + fail_list) if str(ev["admission_id"]) not in receipts_by_aid]
            if missing_rcpts:
                raise RuntimeError(
                    f"Pre-gate {family}/{stage} REFUSED: missing durable paid receipt(s) for settled admission(s): {missing_rcpts[:6]}."
                )

            # Reject pre-gate admissions if ANY post-gate confirmation attempt (active, ok, OR failed) has ever occurred!
            for prev in list(active.values()) + ok_list + fail_list:
                if prev.get("phase") == "post_gate":
                    raise RuntimeError("Pre-gate admission REFUSED: post-gate confirmation execution has already begun.")
            # Reject overlapping canonical_ids against active or already-succeeded attempts for same (family, stage)
            req_set = set(cids)
            for prev in list(active.values()) + ok_list:
                if prev.get("phase") == "pre_gate" and prev.get("family") == family and prev.get("stage") == stage:
                    prev_ids = set(int(x) for x in prev.get("canonical_ids", []))
                    if req_set & prev_ids:
                        raise RuntimeError(
                            f"Pre-gate {family}/{stage} REFUSED: canonical IDs overlap existing active/completed "
                            f"admission {prev['admission_id']} (overlap={sorted(req_set & prev_ids)[:8]})."
                        )

            active_reserved_h = float(sum(float(e["reserved_ch"]) for e in active.values()))
            projected_h = settled_paid_h + active_reserved_h + float(reserved_ch)
            eff_cap = min(float(budget_ceiling_h), HARD_CAP_PAID_CORE_HOURS)
            if projected_h > eff_cap + 1e-9:
                raise RuntimeError(
                    f"Pre-gate {family}/{stage} REFUSED by pre-gate ceiling ({eff_cap:.2f}h): "
                    f"settled={settled_paid_h:.3f}h + active_reserved={active_reserved_h:.3f}h "
                    f"+ shard_reserve={reserved_ch:.3f}h = {projected_h:.3f}h."
                )

            admit_rec = {
                "event": "admit",
                "phase": "pre_gate",
                "admission_id": admission_id,
                "family": family,
                "stage": stage,
                "canonical_ids": cids,
                "workers": int(workers),
                "reserved_ch": float(reserved_ch),
                "settled_paid_at_admit_h": float(settled_paid_h),
                "git_commit": cur_commit,
                "code_sha256": cur_code_sha,
                "utc": datetime.now(timezone.utc).isoformat(),
            }
            with ledger_path.open("a", encoding="utf-8") as lf:
                lf.write(_dumps_strict_json(admit_rec, indent=None) + "\n")
                lf.flush()
                os.fsync(lf.fileno())
            _fsync_dir(ledger_path.parent)
        finally:
            fcntl.flock(lk.fileno(), fcntl.LOCK_UN)
    return admission_id


def settle_pre_gate_attempt(
    work_dir_mmcn: Path,
    work_dir_mcnf: Path,
    work_dir: Path,
    admission_id: str,
    outcome: str,
) -> bool:
    """Fail-closed pre-gate settlement: requires matching durable receipt with exact canonical_ids for 'ok'."""
    ledger_path, lock_path = _canonical_study_ledger_paths(work_dir_mmcn, work_dir_mcnf)
    with lock_path.open("a+", encoding="utf-8") as lk:
        fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
        try:
            active, _, _ = _replay_study_ledger(ledger_path)
            admit_rec = active.get(str(admission_id))
            if admit_rec is None:
                return False

            matched_receipt: Optional[Dict[str, Any]] = None
            rdir = work_dir / "receipts"
            if rdir.exists():
                for rp in rdir.glob("*.json"):
                    try:
                        rec = json.loads(rp.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    if rec.get("admission_id") == admission_id:
                        ch = rec.get("core_hours_eff_workers_wall")
                        if ch is not None and math.isfinite(float(ch)) and float(ch) >= 0.0:
                            matched_receipt = rec
                            break
            if matched_receipt is None:
                return False

            expected_cids = set(int(x) for x in admit_rec.get("canonical_ids", []))
            receipt_cids = set(int(x) for x in matched_receipt.get("canonical_ids", []))
            full_coverage = bool(receipt_cids == expected_cids and len(expected_cids) > 0)
            final_outcome = (
                "ok"
                if (str(outcome) == "ok" and matched_receipt.get("status") == "ok" and full_coverage)
                else "failed"
            )
            rec = {
                "event": "settle",
                "phase": "pre_gate",
                "admission_id": str(admission_id),
                "outcome": final_outcome,
                "paid_core_hours_receipt": float(matched_receipt["core_hours_eff_workers_wall"]),
                "utc": datetime.now(timezone.utc).isoformat(),
            }
            with ledger_path.open("a", encoding="utf-8") as lf:
                lf.write(_dumps_strict_json(rec, indent=None) + "\n")
                lf.flush()
                os.fsync(lf.fileno())
            _fsync_dir(ledger_path.parent)
            return True
        finally:
            fcntl.flock(lk.fileno(), fcntl.LOCK_UN)


def reconcile_admission(
    work_dir_mmcn: Path,
    work_dir_mcnf: Path,
    family: str,
    admission_id: str,
    paid_core_hours: float,
    note: str = "reconciled_interrupted",
) -> Dict[str, Any]:
    """Reconcile an interrupted/unresolved admission by recording its durable paid charge and settling as failed."""
    if family not in FAMILY_SPECS:
        raise ValueError(f"Unknown family={family!r}")
    if (not math.isfinite(float(paid_core_hours))) or float(paid_core_hours) < 0.0:
        raise ValueError(f"Invalid reconciled paid_core_hours={paid_core_hours!r}")
    work_dir = work_dir_mmcn if family == "mmcn_p1" else work_dir_mcnf
    ledger_path, lock_path = _canonical_study_ledger_paths(work_dir_mmcn, work_dir_mcnf)

    with lock_path.open("a+", encoding="utf-8") as lk:
        fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
        try:
            active, _, _ = _replay_study_ledger(ledger_path)
            admit_rec = active.get(str(admission_id))
            if admit_rec is None:
                raise RuntimeError(f"Cannot reconcile admission_id={admission_id!r}: not found in active unresolved admissions.")
            if admit_rec.get("family") != family:
                raise RuntimeError(
                    f"Reconciliation family mismatch for {admission_id!r}: got {family!r}, ledger has {admit_rec.get('family')!r}."
                )
            rcpt = {
                "stage": str(admit_rec["stage"]),
                "status": "failed",
                "reconciled": True,
                "reconciliation_note": str(note),
                "admission_id": str(admission_id),
                "canonical_ids": [],
                "family": family,
                "shard_id": f"reconciled_{admission_id}",
                "node": socket.gethostname(),
                "n_items": 0,
                "eff_workers": int(admit_rec.get("workers", 1)),
                "wall_sec": float(paid_core_hours) * 3600.0 / max(1, int(admit_rec.get("workers", 1))),
                "sum_item_wall_sec": 0.0,
                "core_hours_eff_workers_wall": float(paid_core_hours),
                "core_hours_item_wall_sum": 0.0,
                "completed_utc": datetime.now(timezone.utc).isoformat(),
            }
            _write_receipt(work_dir, f"reconciled_{admission_id}", rcpt)
            settle_rec = {
                "event": "settle",
                "phase": str(admit_rec.get("phase", "pre_gate")),
                "admission_id": str(admission_id),
                "outcome": "failed",
                "reconciled": True,
                "paid_core_hours_receipt": float(paid_core_hours),
                "utc": datetime.now(timezone.utc).isoformat(),
            }
            with ledger_path.open("a", encoding="utf-8") as lf:
                lf.write(_dumps_strict_json(settle_rec, indent=None) + "\n")
                lf.flush()
                os.fsync(lf.fileno())
            _fsync_dir(ledger_path.parent)
        finally:
            fcntl.flock(lk.fileno(), fcntl.LOCK_UN)
    return settle_rec


def check_budget_gate(
    work_dir_mmcn: Path,
    work_dir_mcnf: Path,
    out_json: Optional[Path] = None,
    workers_s1t: int = 36,
    workers_s3: int = 36,
    s1t_time_limit: float = 150.0,
    s3_time_limit: float = 30.0,
) -> Dict[str, Any]:
    """Pre-target cohort lock: audit ALL paid pre-gate hours, unresolved admissions & canonical receipt coverage.

    Refuses authorization unless:
      1. Canonical study ledger exists with ZERO unresolved active admissions;
      2. Every settled ledger admission has a durable receipt on disk (preserving all failure/retry charges);
      3. Settled 'ok' admissions + matching 'ok' receipts cover 100% of canonical item/archive IDs for all
         6 pre-gate stages across BOTH families (never trusting artifact counts or aggregate n_items alone);
      4. ZERO confirmation targets (360..431) have been solved yet;
      5. Remaining paid budget covers exact shard-wave worst-case reservation for BOTH Stage 1 Targets AND Stage 3.
    """
    if int(workers_s1t) <= 0 or int(workers_s3) <= 0:
        raise ValueError(f"Planned workers must be positive: s1t={workers_s1t}, s3={workers_s3}")
    if abs(float(s1t_time_limit) - PREREG_STAGE1_TARGETS_TIME_LIMIT) > 1e-6:
        raise ValueError(
            f"s1t_time_limit={s1t_time_limit} must match preregistered {PREREG_STAGE1_TARGETS_TIME_LIMIT}s."
        )
    if abs(float(s3_time_limit) - PREREG_STAGE3_TIME_LIMIT) > 1e-6:
        raise ValueError(
            f"s3_time_limit={s3_time_limit} must match preregistered {PREREG_STAGE3_TIME_LIMIT}s."
        )
    git_commit = _get_git_commit()
    code_sha256 = _get_code_sha256()
    ledger_path, lock_path = _canonical_study_ledger_paths(work_dir_mmcn, work_dir_mcnf)

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_ctx = lock_path.open("a+", encoding="utf-8")
    fcntl.flock(lock_ctx.fileno(), fcntl.LOCK_EX)
    try:
        receipts_by_fam, receipts_by_aid, c_paid_pre = _load_study_receipts(work_dir_mmcn, work_dir_mcnf)
        all_receipts = receipts_by_fam["mmcn_p1"] + receipts_by_fam["mcnf_b"]
        c_item_pre = float(sum(r.get("core_hours_item_wall_sum", 0.0) for r in all_receipts))

        ledger_exists = ledger_path.exists()
        active_admissions, settled_ok, settled_fail = _replay_study_ledger(ledger_path) if ledger_exists else ({}, [], [])
        unresolved_ids = sorted(active_admissions.keys())

        # Verify every settled admission has its durable paid receipt still present on disk
        missing_settled_receipts = [
            str(ev["admission_id"])
            for ev in (settled_ok + settled_fail)
            if str(ev["admission_id"]) not in receipts_by_aid
        ]

        completeness: Dict[str, Any] = {}
        all_complete = True
        all_coverage_ok = True
        all_targets_untouched = True

        for fam, wd in (("mmcn_p1", work_dir_mmcn), ("mcnf_b", work_dir_mcnf)):
            s1_dir = wd / "stage1"
            n_s1_src = sum(1 for i in range(N_SOURCES_PER_FAMILY) if (s1_dir / f"item_{i:04d}.pkl").exists()) if s1_dir.exists() else 0
            n_s1_tgt = sum(
                1 for i in range(N_SOURCES_PER_FAMILY, N_SOURCES_PER_FAMILY + N_TARGETS_PER_FAMILY)
                if (s1_dir / f"item_{i:04d}.pkl").exists()
            ) if s1_dir.exists() else 0
            n_s1b = len(list((wd / "stage1b").glob("trn_*.pkl"))) if (wd / "stage1b").exists() else 0
            n_s2c = len(list((wd / "stage2c").glob("cal_*.pkl"))) if (wd / "stage2c").exists() else 0
            n_bun = len(list((wd / "stage2").glob("archive_*_bundle.pkl"))) if (wd / "stage2").exists() else 0
            n_diag = len(list((wd / "stage2").glob("archive_*_diag.json"))) if (wd / "stage2").exists() else 0

            fam_receipts = receipts_by_fam[fam]
            has_tgt_receipt = any(r.get("stage") in ("stage1_targets", "stage3_eval") for r in fam_receipts)
            targets_untouched = bool(n_s1_tgt == 0 and (not has_tgt_receipt))
            if not targets_untouched:
                all_targets_untouched = False

            # V2-P1-1: Canonical receipt coverage strictly via settled 'ok' ledger entries backed by matching 'ok' receipts!
            expected_ids_map = _expected_pre_gate_canonical_ids(fam)
            covered_ids_map: Dict[str, set] = {st: set() for st in REQUIRED_PRE_GATE_STAGES}
            for ev in settled_ok:
                if ev.get("phase") == "pre_gate" and ev.get("family") == fam:
                    st = str(ev.get("stage"))
                    aid = str(ev["admission_id"])
                    rcpt = receipts_by_aid.get(aid)
                    if st in covered_ids_map and rcpt is not None and rcpt.get("status") == "ok":
                        ev_cids = set(int(x) for x in ev.get("canonical_ids", []))
                        rc_cids = set(int(x) for x in rcpt.get("canonical_ids", []))
                        if ev_cids == rc_cids:
                            covered_ids_map[st].update(ev_cids)

            stage_coverage: Dict[str, Any] = {}
            missing_cov_stages: List[str] = []
            for st in REQUIRED_PRE_GATE_STAGES:
                exp_s = expected_ids_map[st]
                cov_s = covered_ids_map[st]
                missing_ids = sorted(exp_s - cov_s)
                stage_coverage[st] = {
                    "expected": len(exp_s),
                    "covered_settled_ok": len(cov_s),
                    "missing_count": len(missing_ids),
                    "missing_sample": missing_ids[:8],
                }
                if len(missing_ids) > 0:
                    missing_cov_stages.append(st)
                    all_coverage_ok = False

            ok_fam = bool(
                n_s1_src == N_SOURCES_PER_FAMILY
                and n_s1b == N_ARCHIVES * N_TRN
                and n_s2c == N_ARCHIVES * N_CAL
                and n_bun == N_ARCHIVES
                and n_diag == N_ARCHIVES
                and len(missing_cov_stages) == 0
            )
            if not ok_fam:
                all_complete = False
            completeness[fam] = {
                "stage1_sources": n_s1_src,
                "stage1_targets_preexisting": n_s1_tgt,
                "targets_untouched": targets_untouched,
                "stage1b": n_s1b,
                "stage2c": n_s2c,
                "bundles": n_bun,
                "archive_diags": n_diag,
                "stage_canonical_coverage": stage_coverage,
                "missing_coverage_stages": missing_cov_stages,
                "n_receipts": len(fam_receipts),
                "complete": ok_fam,
            }

        rem = HARD_CAP_PAID_CORE_HOURS - c_paid_pre

        # Exact shard-wave worst-case paid reservation formula: W * ceil(N / W) * T_max / 3600 + C_startup
        w_s1t = int(workers_s1t)
        w_s3 = int(workers_s3)
        waves_s1t = int(math.ceil(N_TARGETS_PER_FAMILY / w_s1t))
        t_s1t_max = float(s1t_time_limit) + POST_GATE_UNIT_HEADROOM_SEC
        c_startup_s1t_fam = POST_GATE_S1T_STARTUP_H_PER_FAM
        res_s1t_combined = 2.0 * (w_s1t * waves_s1t * t_s1t_max / 3600.0 + c_startup_s1t_fam)

        t_blk_max = float(len(ALL_ARMS)) * float(s3_time_limit) + POST_GATE_UNIT_HEADROOM_SEC
        c_startup_s3_fam = POST_GATE_S3_STARTUP_H_PER_FAM
        waves_s3_3arch = int(math.ceil((3 * N_TARGETS_PER_FAMILY) / w_s3))
        waves_s3_2arch = int(math.ceil((2 * N_TARGETS_PER_FAMILY) / w_s3))
        res_s3_3arch = 2.0 * (w_s3 * waves_s3_3arch * t_blk_max / 3600.0 + c_startup_s3_fam)
        res_s3_2arch = 2.0 * (w_s3 * waves_s3_2arch * t_blk_max / 3600.0 + c_startup_s3_fam)

        total_res_3arch = res_s1t_combined + res_s3_3arch
        total_res_2arch = res_s1t_combined + res_s3_2arch

        if len(unresolved_ids) > 0:
            decision = "ABORT_UNRESOLVED_PRE_GATE_ADMISSIONS"
            authorized_archives = 0
            reserved_s3 = 0.0
            reserved_total = 0.0
            max_waves_s3 = 0
        elif (not ledger_exists) or len(all_receipts) == 0 or len(missing_settled_receipts) > 0:
            decision = "ABORT_MISSING_PRE_GATE_LEDGER_OR_RECEIPTS"
            authorized_archives = 0
            reserved_s3 = 0.0
            reserved_total = 0.0
            max_waves_s3 = 0
        elif not all_coverage_ok:
            decision = "ABORT_INCOMPLETE_PRE_GATE_COVERAGE"
            authorized_archives = 0
            reserved_s3 = 0.0
            reserved_total = 0.0
            max_waves_s3 = 0
        elif not all_complete:
            decision = "ABORT_INCOMPLETE_PRE_GATE_ARTIFACTS"
            authorized_archives = 0
            reserved_s3 = 0.0
            reserved_total = 0.0
            max_waves_s3 = 0
        elif not all_targets_untouched:
            decision = "ABORT_CONFIRMATION_TARGETS_ALREADY_TOUCHED"
            authorized_archives = 0
            reserved_s3 = 0.0
            reserved_total = 0.0
            max_waves_s3 = 0
        elif rem >= total_res_3arch:
            decision = "AUTHORIZED_FULL_3_ARCHIVES"
            authorized_archives = 3
            reserved_s3 = res_s3_3arch
            reserved_total = total_res_3arch
            max_waves_s3 = waves_s3_3arch
        elif rem >= total_res_2arch:
            decision = "AUTHORIZED_BALANCED_TIER_B_2_ARCHIVES"
            authorized_archives = 2
            reserved_s3 = res_s3_2arch
            reserved_total = total_res_2arch
            max_waves_s3 = waves_s3_2arch
        else:
            decision = "ABORT_INSUFFICIENT_BUDGET_FOR_BALANCED_COHORT"
            authorized_archives = 0
            reserved_s3 = 0.0
            reserved_total = 0.0
            max_waves_s3 = 0

        report = {
            "gate_schema": "optionc_study2_pretarget_gate_v2p1",
            "protocol_addendum": "v2.1.1_operational_buffer_calibration",
            "gate_id": uuid.uuid4().hex,
            "manifest_schema": MANIFEST_SCHEMA,
            "git_commit": git_commit,
            "code_sha256": code_sha256,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "work_dir_mmcn": str(work_dir_mmcn.resolve()),
            "work_dir_mcnf": str(work_dir_mcnf.resolve()),
            "work_dir_by_family": {
                "mmcn_p1": str(work_dir_mmcn.resolve()),
                "mcnf_b": str(work_dir_mcnf.resolve()),
            },
            "budget_ledger_path": str(ledger_path),
            "budget_lock_path": str(lock_path),
            "arms": list(ALL_ARMS),
            "hard_cap_paid_core_hours": HARD_CAP_PAID_CORE_HOURS,
            "pre_gate_ledger_audit": {
                "ledger_exists": ledger_exists,
                "n_settled_ok": len(settled_ok),
                "n_settled_failed": len(settled_fail),
                "unresolved_admission_ids": unresolved_ids,
                "missing_settled_receipts": missing_settled_receipts,
            },
            "pre_gate_completeness": completeness,
            "targets_untouched_before_lock": all_targets_untouched,
            "pre_gate_paid_allocated_core_hours": c_paid_pre,
            "pre_gate_item_wall_core_hours": c_item_pre,
            "remaining_paid_core_hours": rem,
            "stage1_targets_authorized": bool(authorized_archives > 0),
            "stage1_targets_time_limit": float(s1t_time_limit),
            "stage1_targets_planned_workers_per_family": w_s1t,
            "stage1_targets_max_waves_per_family": waves_s1t if authorized_archives > 0 else 0,
            "reserved_stage1_targets_combined_h": res_s1t_combined,
            "stage3_time_limit": float(s3_time_limit),
            "stage3_planned_workers_per_family": w_s3,
            "stage3_max_waves_per_family": max_waves_s3,
            "reserved_stage3_3arch_combined_h": res_s3_3arch,
            "reserved_stage3_2arch_combined_h": res_s3_2arch,
            "reserved_total_post_gate_3arch_h": total_res_3arch,
            "reserved_total_post_gate_2arch_h": total_res_2arch,
            "decision": decision,
            "authorized_archives_per_family": authorized_archives,
            "reserved_stage3_authorized_h": reserved_s3,
            "reserved_total_post_gate_authorized_h": reserved_total,
            "n_pre_gate_receipts": len(all_receipts),
        }
        if out_json is not None:
            out_json.parent.mkdir(parents=True, exist_ok=True)
            tmp_out = out_json.parent / f".{out_json.name}.tmp"
            with tmp_out.open("w", encoding="utf-8") as gf:
                gf.write(_dumps_strict_json(report, indent=2))
                gf.flush()
                os.fsync(gf.fileno())
            os.replace(tmp_out, out_json)
            _fsync_dir(out_json.parent)
    finally:
        try:
            fcntl.flock(lock_ctx.fileno(), fcntl.LOCK_UN)
        finally:
            lock_ctx.close()
    print(_dumps_strict_json(report, indent=2), flush=True)
    return report


# =============================================================================
# Stage 3: Strict R5-1 Atomic 10-Arm Evaluation Across Reserved Blocks
# =============================================================================

def _eval_block(
    family: str,
    work_dir: Path,
    block: Dict[str, Any],
    bundles: Dict[int, Dict[str, Any]],
    budget_sec: float = 30.0,
    gate_id: Optional[str] = None,
) -> Dict[str, Any]:
    t_blk0 = time.monotonic()
    a_id = int(block["archive_id"])
    t_item = block["target_item"]
    bundle = bundles[a_id]
    ref = pickle.load((work_dir / "stage1" / f"item_{t_item['item_index']:04d}.pkl").open("rb"))
    # V2-P0-1: Strict reference identity validation BEFORE executing ANY arm!
    _assert_reference_identity(ref, family, t_item)
    assert str(t_item["role"]) == "target", f"Expected target item in Stage 3, got role={t_item['role']!r}"
    inst = make_inst(family, t_item)
    u_ref, l_ref = float(ref["u_ref"]), float(ref["l_ref"])
    y_ref = ref["cold_trace"].y_final

    rng = np.random.default_rng(int(t_item["seed"]) * 13 + a_id * 1009 + 777)
    arm_order = rng.permutation(list(ALL_ARMS)).tolist()
    arm_results: Dict[str, Any] = {}

    for arm in arm_order:
        arm_t0 = time.monotonic()
        deadline = arm_t0 + float(budget_sec)

        if arm == "Cold-Start":
            tr = record_mcnf_solver_trace(inst, time_limit=budget_sec, mip_rel_gap=HIGHS_DET_2PCT_GAP, dt=0.25, arm_start_monotonic=arm_t0)
            m = evaluate_arm_trace_atomic(tr.incumbent_events, tr.bound_events, u_ref, l_ref, R_TARGET, R_TARGET, False, budget_sec=budget_sec)
            m["overhead_sec"] = 0.0
            m["wall_sec"] = tr.wall_sec
            arm_results[arm] = m

        elif arm == "Nearest-Context":
            ws_col, ws_u, ws_wall = warm_start_nn3(
                inst, bundle["trn_ctx_z"], bundle["trn_ctx_mu"], bundle["trn_ctx_sd"], bundle["trn_ys"],
                k_nn=3, deadline_monotonic=deadline,
            )
            tr = record_mcnf_solver_trace(
                inst, time_limit=budget_sec, mip_rel_gap=HIGHS_DET_2PCT_GAP,
                warm_start_col_value=ws_col, warm_start_overhead_sec=ws_wall,
                dt=0.25, arm_start_monotonic=arm_t0, initial_incumbent_u=ws_u,
            )
            m = evaluate_arm_trace_atomic(tr.incumbent_events, tr.bound_events, u_ref, l_ref, R_TARGET, R_TARGET, False, budget_sec=budget_sec)
            m["overhead_sec"] = ws_wall
            m["wall_sec"] = tr.wall_sec
            arm_results[arm] = m

        elif arm == "LP-Thresh-1e-4":
            bnds, ov, n_fix = compute_lp_threshold_bounds(inst, theta=1e-4, deadline_monotonic=deadline)
            if bnds is None:
                m = evaluate_arm_trace_atomic([], [], u_ref, l_ref, R_TARGET, EPS_R_TARGET, True, "uncalibrated_lp_claim", budget_sec=budget_sec)
                m["overhead_sec"] = ov
                m["wall_sec"] = time.monotonic() - arm_t0
                m["n_fixed_binaries"] = 0
                m["witness_retained"] = False
            else:
                tr = record_mcnf_solver_trace(
                    inst, time_limit=budget_sec, mip_rel_gap=EPS_R_TARGET - 1e-6,
                    bin_lb_ub=bnds, dt=0.25, arm_start_monotonic=arm_t0,
                )
                m = evaluate_arm_trace_atomic(
                    tr.incumbent_events, tr.bound_events, u_ref, l_ref, R_TARGET, EPS_R_TARGET,
                    True, "uncalibrated_lp_claim", budget_sec=budget_sec,
                )
                m["overhead_sec"] = ov
                m["wall_sec"] = tr.wall_sec
                m["n_fixed_binaries"] = int(n_fix)
                m["witness_retained"] = bool(y_ref is not None and np.all(np.round(y_ref) <= bnds[1] + 1e-6))
            arm_results[arm] = m

        elif arm == "OptSet-LPThresh":
            th = float(bundle["spec_optset_lp"].threshold_value)
            if th < 0.0:
                # Calibrated abstention -> full-domain deterministic 2%
                tr = record_mcnf_solver_trace(inst, time_limit=budget_sec, mip_rel_gap=HIGHS_DET_2PCT_GAP, dt=0.25, arm_start_monotonic=arm_t0)
                m = evaluate_arm_trace_atomic(tr.incumbent_events, tr.bound_events, u_ref, l_ref, R_TARGET, R_TARGET, False, budget_sec=budget_sec)
                m["overhead_sec"] = 0.0
                m["wall_sec"] = tr.wall_sec
                m["n_fixed_binaries"] = 0
                m["witness_retained"] = True
            else:
                bnds, ov, n_fix = compute_lp_threshold_bounds(inst, theta=th, deadline_monotonic=deadline)
                if bnds is None:
                    m = evaluate_arm_trace_atomic([], [], u_ref, l_ref, R_TARGET, EPS_R_TARGET, True, "restricted_conformal", budget_sec=budget_sec)
                    m["overhead_sec"] = ov
                    m["wall_sec"] = time.monotonic() - arm_t0
                    m["n_fixed_binaries"] = 0
                    m["witness_retained"] = False
                else:
                    tr = record_mcnf_solver_trace(
                        inst, time_limit=budget_sec, mip_rel_gap=EPS_R_TARGET - 1e-6,
                        bin_lb_ub=bnds, dt=0.25, arm_start_monotonic=arm_t0,
                    )
                    m = evaluate_arm_trace_atomic(
                        tr.incumbent_events, tr.bound_events, u_ref, l_ref, R_TARGET, EPS_R_TARGET,
                        True, "restricted_conformal", budget_sec=budget_sec,
                    )
                    m["overhead_sec"] = ov
                    m["wall_sec"] = tr.wall_sec
                    m["n_fixed_binaries"] = int(n_fix)
                    m["witness_retained"] = bool(y_ref is not None and np.all(np.round(y_ref) <= bnds[1] + 1e-6))
            arm_results[arm] = m

        elif arm in ("CS-Cold", "CS-WarmLocPred"):
            try:
                feats = extract_mcnf_predecision_features(inst, deadline_monotonic=deadline)
            except TimeoutError:
                m = evaluate_arm_trace_atomic([], [], u_ref, l_ref, R_TARGET, R_TARGET, False, budget_sec=budget_sec)
                m["overhead_sec"] = time.monotonic() - arm_t0
                m["wall_sec"] = m["overhead_sec"]
                m["stop_reason"] = "budget_exhausted_before_solve"
                arm_results[arm] = m
                continue
            ws_col, ws_u, ws_wall = None, None, 0.0
            if arm == "CS-Cold":
                cs_m = bundle["cs_cold"]
            else:
                p_eb = bundle["ens_eb"].predict_p_arc(feats)
                ws_col, ws_u, ws_wall = warm_start_loc_pred(inst, p_eb, deadline_monotonic=deadline)
                cs_m = bundle["cs_warm"]

            res_cs = run_clarke_stellato_online(
                inst,
                cs_model=cs_m,
                z_lp=feats.z_lp,
                context_summary=feats.global_features,
                budget_sec=budget_sec,
                warm_start_col_value=ws_col,
                warm_start_overhead_sec=ws_wall,
                arm_start_monotonic=arm_t0,
                initial_incumbent_u=ws_u,
                enable_statistical_stop=True,
            )
            m = evaluate_arm_trace_atomic(
                res_cs["incumbent_events"], res_cs["bound_events"], u_ref, l_ref, R_TARGET, R_TARGET, False,
                primary_receipt_override=res_cs["primary_receipt"],
                all_receipts_override=res_cs["receipts"],
                budget_sec=budget_sec,
            )
            m["stop_reason"] = res_cs["stop_reason"]
            m["overhead_sec"] = feats.total_wall_sec + ws_wall + res_cs["lstm_overhead_sec"]
            m["wall_sec"] = res_cs["total_wall_sec"]
            arm_results[arm] = m

        elif arm in ("Witness-Coord-EB", "OptSet-Coord-Equiv", "OptSet-Coord-EB"):
            if arm == "Witness-Coord-EB":
                ens, gamma = bundle["ens_eb"], float(bundle["spec_witness_eb"].threshold_value)
            elif arm == "OptSet-Coord-Equiv":
                ens, gamma = bundle["ens_equiv"], float(bundle["spec_optset_equiv"].threshold_value)
            else:
                ens, gamma = bundle["ens_eb"], float(bundle["spec_optset_eb"].threshold_value)

            if not math.isfinite(gamma):
                # Calibrated full-domain abstention -> zero-overhead deterministic global 2%
                tr = record_mcnf_solver_trace(inst, time_limit=budget_sec, mip_rel_gap=HIGHS_DET_2PCT_GAP, dt=0.25, arm_start_monotonic=arm_t0)
                m = evaluate_arm_trace_atomic(tr.incumbent_events, tr.bound_events, u_ref, l_ref, R_TARGET, R_TARGET, False, budget_sec=budget_sec)
                m["overhead_sec"] = 0.0
                m["wall_sec"] = tr.wall_sec
                m["n_fixed_binaries"] = 0
                m["witness_retained"] = True
                arm_results[arm] = m
                continue

            try:
                feats = extract_mcnf_predecision_features(inst, deadline_monotonic=deadline)
            except TimeoutError:
                m = evaluate_arm_trace_atomic([], [], u_ref, l_ref, R_TARGET, EPS_R_TARGET, True, "restricted_conformal", budget_sec=budget_sec)
                m["overhead_sec"] = time.monotonic() - arm_t0
                m["wall_sec"] = m["overhead_sec"]
                m["n_fixed_binaries"] = 0
                m["witness_retained"] = False
                arm_results[arm] = m
                continue

            p_arc = ens.predict_p_arc(feats)
            lb, ub, n_fix = export_optset_gamma_cuts(p_arc, gamma)
            ov = time.monotonic() - arm_t0
            is_full = n_fix == 0
            tr = record_mcnf_solver_trace(
                inst,
                time_limit=budget_sec,
                mip_rel_gap=HIGHS_DET_2PCT_GAP if is_full else (EPS_R_TARGET - 1e-6),
                bin_lb_ub=(lb, ub),
                dt=0.25,
                arm_start_monotonic=arm_t0,
            )
            m = evaluate_arm_trace_atomic(
                tr.incumbent_events, tr.bound_events, u_ref, l_ref, R_TARGET,
                R_TARGET if is_full else EPS_R_TARGET,
                is_restricted_cert=(not is_full),
                cert_type_restricted="restricted_conformal",
                budget_sec=budget_sec,
            )
            m["overhead_sec"] = ov
            m["wall_sec"] = tr.wall_sec
            m["n_fixed_binaries"] = int(n_fix)
            m["witness_retained"] = bool(y_ref is not None and np.all(np.round(y_ref) >= lb - 1e-6) and np.all(np.round(y_ref) <= ub + 1e-6))
            # Zero unreserved post-arm LP solves in Stage 3 (Codex P1-1 closure)
            arm_results[arm] = m

        elif arm == "OptSet-Coord-EB+B0":
            b0_lim = 5.0
            tr_b0 = record_mcnf_solver_trace(inst, time_limit=b0_lim, mip_rel_gap=HIGHS_DET_2PCT_GAP, dt=0.25, arm_start_monotonic=arm_t0)
            u_b0, l_b0 = tr_b0.u_final, tr_b0.l_final
            det_done = bool(math.isfinite(u_b0) and math.isfinite(l_b0) and l_b0 > 1e-9 and (u_b0 - l_b0) / l_b0 <= R_TARGET + 1e-9)
            gamma = float(bundle["spec_optset_eb"].threshold_value)
            if det_done:
                m = evaluate_arm_trace_atomic(tr_b0.incumbent_events, tr_b0.bound_events, u_ref, l_ref, R_TARGET, R_TARGET, False, budget_sec=budget_sec)
                m["overhead_sec"] = 0.0
                m["wall_sec"] = tr_b0.wall_sec
                m["ood_triggered"] = False
            elif not math.isfinite(gamma):
                # Full-domain continuation inside arm_t0 + 30.0s
                tr_cont = record_mcnf_solver_trace(inst, time_limit=budget_sec, mip_rel_gap=HIGHS_DET_2PCT_GAP, dt=0.25, arm_start_monotonic=arm_t0, initial_incumbent_u=u_b0)
                inc_m = list(tr_b0.incumbent_events) + list(tr_cont.incumbent_events)
                bd_m = list(tr_b0.bound_events) + list(tr_cont.bound_events)
                m = evaluate_arm_trace_atomic(inc_m, bd_m, u_ref, l_ref, R_TARGET, R_TARGET, False, budget_sec=budget_sec)
                m["overhead_sec"] = 0.0
                m["wall_sec"] = tr_cont.wall_sec
                m["ood_triggered"] = False
            else:
                t_pre = time.monotonic()
                try:
                    feats = extract_mcnf_predecision_features(inst, deadline_monotonic=deadline)
                    p_arc = bundle["ens_eb"].predict_p_arc(feats)
                    lb, ub, n_fix = export_optset_gamma_cuts(p_arc, gamma)
                    ov_loc = time.monotonic() - t_pre
                    tr_loc = record_mcnf_solver_trace(
                        inst, time_limit=budget_sec, mip_rel_gap=EPS_R_TARGET - 1e-6,
                        bin_lb_ub=(lb, ub), dt=0.25, arm_start_monotonic=arm_t0,
                    )
                    # Causal forward-only OOD trigger: earliest in-budget t with L_R(t) > U_full(B0) + 1e-6
                    ood_trig_t: Optional[float] = None
                    if math.isfinite(u_b0):
                        for ts, lv, _ in sorted(tr_loc.bound_events, key=lambda x: x[0]):
                            if ts <= budget_sec + 1e-9 and lv > u_b0 + 1e-6:
                                ood_trig_t = float(ts)
                                break
                    inc_m = list(tr_b0.incumbent_events) + list(tr_loc.incumbent_events)
                    m = evaluate_arm_trace_atomic(
                        inc_m, tr_loc.bound_events, u_ref, l_ref, R_TARGET, EPS_R_TARGET, True, "restricted_conformal",
                        causal_ood_trigger_t=ood_trig_t, fallback_full_bd_events=tr_b0.bound_events, budget_sec=budget_sec,
                    )
                    m["overhead_sec"] = ov_loc
                    m["wall_sec"] = tr_loc.wall_sec
                    m["ood_triggered"] = ood_trig_t is not None
                except TimeoutError:
                    m = evaluate_arm_trace_atomic(tr_b0.incumbent_events, tr_b0.bound_events, u_ref, l_ref, R_TARGET, R_TARGET, False, budget_sec=budget_sec)
                    m["overhead_sec"] = time.monotonic() - t_pre
                    m["wall_sec"] = time.monotonic() - arm_t0
                    m["ood_triggered"] = False
            arm_results[arm] = m

    return {
        "manifest_schema": MANIFEST_SCHEMA,
        "gate_id": gate_id,
        "family": family,
        "block_index": block["block_index"],
        "archive_id": a_id,
        "item": t_item,
        "u_ref": u_ref,
        "l_ref": l_ref,
        "pure_lp_gap_pct": 100.0 * ref["pure_lp_gap"],
        "root_cut_gap_pct": 100.0 * ref["root_cut_gap"],
        "arm_order": arm_order,
        "arms": arm_results,
        "block_wall_sec": float(time.monotonic() - t_blk0),
    }


def run_stage3_eval(
    family: str,
    work_dir: Path,
    start_idx: int,
    end_idx: int,
    workers: int,
    shard_id: str,
    budget_sec: float,
    n_archives: int = N_ARCHIVES,
    admission_id: Optional[str] = None,
    gate_id: Optional[str] = None,
) -> None:
    # ALWAYS build canonical N_ARCHIVES=3 manifest so target item_index (360..431) never shifts under Tier-B! (V2-P0-1)
    mf = build_confirmation_manifest(family, n_archives=N_ARCHIVES)
    eligible_blocks = [b for b in mf["eval_blocks"] if int(b["archive_id"]) < int(n_archives)]
    blocks = eligible_blocks[start_idx:end_idx]
    bundles = {a: pickle.load((work_dir / "stage2" / f"archive_{a}_bundle.pkl").open("rb")) for a in range(int(n_archives))}
    (work_dir / "stage3").mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    eff_w = max(1, min(int(workers), len(blocks)))
    sum_w = 0.0
    n_done = 0
    status = "ok"
    try:
        with ProcessPoolExecutor(max_workers=eff_w) as ex:
            futs = {ex.submit(_eval_block, family, work_dir, blk, bundles, budget_sec, gate_id): blk for blk in blocks}
            for fut in as_completed(futs):
                blk = futs[fut]
                res = fut.result()
                sum_w += res["block_wall_sec"]
                n_done += 1
                (work_dir / "stage3" / f"block_{blk['block_index']:04d}.json").write_text(
                    _dumps_strict_json(_sanitize_diag_infs(res), indent=None), encoding="utf-8"
                )
    except BaseException:
        status = "failed"
        raise
    finally:
        wall = time.monotonic() - t0
        _write_receipt(
            work_dir,
            f"s3_{shard_id}",
            {
                "stage": "stage3_eval",
                "status": status,
                "admission_id": admission_id,
                "family": family,
                "shard_id": shard_id,
                "node": socket.gethostname(),
                "n_archives_authorized": int(n_archives),
                "n_items_planned": len(blocks),
                "n_items": n_done,
                "eff_workers": eff_w,
                "time_limit_sec": float(budget_sec),
                "wall_sec": wall,
                "sum_item_wall_sec": sum_w,
                "core_hours_eff_workers_wall": eff_w * wall / 3600.0,
                "core_hours_item_wall_sum": sum_w / 3600.0,
                "completed_utc": datetime.now(timezone.utc).isoformat(),
            },
        )


# =============================================================================
# Stage 4: Zero-Recompute Aggregation + Global 4-Hypothesis Holm (FWER = 0.05)
# =============================================================================

def _target_averaged_vectors(evals_split: List[Dict[str, Any]], arm: str, metric: str, n_archives_expected: Optional[int] = None) -> Tuple[List[int], np.ndarray]:
    """Average metric per target over realized outer archives (returns sorted target IDs and vector)."""
    by_t: Dict[int, List[float]] = {}
    for e in evals_split:
        tid = int(e["item"]["item_index"])
        raw_v = e["arms"][arm][metric]
        if metric in ("t_disc_lref", "t_disc_uref"):
            v = 30.0 if (raw_v is None) else min(float(raw_v), 30.0)
        else:
            if raw_v is None or (not math.isfinite(float(raw_v))):
                raise ValueError(f"Non-finite primary metric {metric!r} for arm={arm!r}, target={tid}: {raw_v!r}")
            v = float(raw_v)
        by_t.setdefault(tid, []).append(v)
    tids = sorted(by_t.keys())
    if n_archives_expected is not None:
        for t in tids:
            if len(by_t[t]) != int(n_archives_expected):
                raise RuntimeError(
                    f"Unbalanced archive count for target={t}, arm={arm!r}: got {len(by_t[t])}, expected {n_archives_expected}."
                )
    return tids, np.array([float(np.mean(by_t[t])) for t in tids], dtype=np.float64)


def _theorem4_capped_floor_integral(t_disc_vals: Sequence[float], alpha: float = 0.05, B: float = 30.0) -> float:
    """Empirical Theorem 4 risk-adjusted capped discovery floor: int_0^B [P(T_disc > t) - alpha]_+ dt."""
    arr = np.clip(np.asarray(t_disc_vals, dtype=np.float64), 0.0, float(B))
    grid = np.linspace(0.0, float(B), 3001)
    surv = np.mean(arr[:, None] > grid[None, :], axis=0)
    integrand = np.maximum(0.0, surv - float(alpha))
    return float(np.trapz(integrand, grid))


def aggregate_family(
    family: str,
    work_dir: Path,
    out_json: Path,
    n_archives: int = N_ARCHIVES,
    gate_json: Optional[Path] = None,
) -> Dict[str, Any]:
    if int(n_archives) not in (2, 3):
        raise ValueError(f"Invalid n_archives={n_archives}; preregistered balanced cohorts require 2 or 3 archives.")
    cur_commit = _get_git_commit()
    cur_code_sha = _get_code_sha256()
    bound_gate_id: Optional[str] = None
    if gate_json is not None:
        gate = json.loads(gate_json.read_text(encoding="utf-8"))
        if gate.get("manifest_schema") != MANIFEST_SCHEMA:
            raise RuntimeError(f"Gate manifest_schema mismatch in aggregate: {gate.get('manifest_schema')!r}")
        if int(gate.get("authorized_archives_per_family", 0)) != int(n_archives):
            raise RuntimeError(
                f"Aggregate n_archives={n_archives} does not match locked gate tier {gate.get('authorized_archives_per_family')}."
            )
        exp_wd = (gate.get("work_dir_by_family") or {}).get(family)
        if not exp_wd or str(work_dir.resolve()) != str(exp_wd):
            raise RuntimeError(f"Aggregate work_dir {work_dir.resolve()} does not match gate binding {exp_wd!r}.")
        if gate.get("git_commit") != cur_commit or gate.get("code_sha256") != cur_code_sha:
            raise RuntimeError("Aggregate code/commit identity does not match gate receipt.")
        if not gate.get("gate_id"):
            raise RuntimeError("Gate receipt missing required gate_id.")
        bound_gate_id = str(gate["gate_id"])

    mf = build_confirmation_manifest(family, n_archives=N_ARCHIVES)
    expected_blocks = [b for b in mf["eval_blocks"] if int(b["archive_id"]) < int(n_archives)]
    expected_by_bidx = {int(b["block_index"]): b for b in expected_blocks}
    expected_seed_by_tid = {int(t["item_index"]): int(t["seed"]) for t in mf["target_items"]}

    s2_diags = [json.loads((work_dir / "stage2" / f"archive_{a}_diag.json").read_text(encoding="utf-8")) for a in range(int(n_archives))]
    evals = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((work_dir / "stage3").glob("block_*.json"))]

    # V2-P1-3: Exact canonical block_index -> (archive_id, target_item, seed, instance_id, split) verification!
    # Never silently filter out extraneous archive blocks or accept missing family/manifest_schema!
    seen_bidx = set()
    for e in evals:
        if e.get("family") != family:
            raise RuntimeError(f"Foreign or missing family in Stage-3 block: got {e.get('family')!r}, expected {family!r}")
        if e.get("manifest_schema") != MANIFEST_SCHEMA:
            raise RuntimeError(
                f"Foreign or missing manifest_schema in Stage-3 block: got {e.get('manifest_schema')!r}, expected {MANIFEST_SCHEMA!r}"
            )
        if bound_gate_id is not None and e.get("gate_id") != bound_gate_id:
            raise RuntimeError(
                f"Stage-3 block gate_id mismatch: block={e.get('gate_id')!r}, expected bound gate_id={bound_gate_id!r}."
            )
        b_id = int(e["block_index"])
        if b_id not in expected_by_bidx:
            raise RuntimeError(
                f"Unexpected or out-of-tier block_index={b_id} (archive_id={e.get('archive_id')}) for n_archives={n_archives}."
            )
        if b_id in seen_bidx:
            raise RuntimeError(f"Duplicate block_index={b_id} detected in {work_dir / 'stage3'}.")
        exp_b = expected_by_bidx[b_id]
        exp_t = exp_b["target_item"]
        if int(e["archive_id"]) != int(exp_b["archive_id"]):
            raise RuntimeError(f"Swapped archive_id in block {b_id}: got {e['archive_id']}, expected {exp_b['archive_id']}")
        it = e["item"]
        if (
            int(it["item_index"]) != int(exp_t["item_index"])
            or int(it["seed"]) != int(exp_t["seed"])
            or str(it["instance_id"]) != str(exp_t["instance_id"])
            or str(it["role"]) != "target"
            or str(it["split"]) != str(exp_t["split"])
        ):
            raise RuntimeError(f"Target identity mismatch in block {b_id}: got {it!r}, expected {exp_t!r}")
        if set(e["arms"].keys()) != set(ALL_ARMS):
            raise RuntimeError(f"Incomplete arm set in block {b_id}: got {sorted(e['arms'].keys())}, expected {list(ALL_ARMS)}")
        seen_bidx.add(b_id)

    if seen_bidx != set(expected_by_bidx.keys()) or len(evals) != len(expected_blocks):
        missing = sorted(set(expected_by_bidx.keys()) - seen_bidx)[:10]
        raise RuntimeError(
            f"Incomplete Stage-3 block matrix for {family}: loaded {len(evals)}/{len(expected_blocks)}, "
            f"missing block_index sample={missing}"
        )

    receipts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((work_dir / "receipts").glob("*.json"))]

    cfg = FAMILY_SPECS[family]
    splits = (
        ("test_id", N_ID),
        (f"test_ood_{cfg['ood_a']}", N_OOD_A),
        (f"test_ood_{cfg['ood_b']}", N_OOD_B),
    )
    by_split: Dict[str, Any] = {}
    for sp, exp_n_t in splits:
        sub = [e for e in evals if e["item"]["split"] == sp]
        if len(sub) != exp_n_t * int(n_archives):
            raise RuntimeError(f"Split {sp!r} unbalanced: got {len(sub)} blocks, expected {exp_n_t * int(n_archives)}")
        arm_table: Dict[str, Any] = {}
        for arm in ALL_ARMS:
            recs = [e["arms"][arm] for e in sub]
            # Per-archive Clopper-Pearson safety (NEVER pool reused targets as independent!)
            per_arch_safety = []
            for a in range(int(n_archives)):
                sub_a = [e["arms"][arm]["snapshots"]["B30"] for e in sub if int(e["archive_id"]) == a]
                na = len(sub_a)
                if na != exp_n_t:
                    raise RuntimeError(f"Archive {a} split {sp} has {na} targets, expected {exp_n_t}")
                nb = int(sum(1 for s in sub_a if s["false_cert_bad"]))
                nam = int(sum(1 for s in sub_a if s["false_cert_ambig"]))
                cp_b = clopper_pearson_ci(nb, na)
                cp_ba = clopper_pearson_ci(nb + nam, na)
                per_arch_safety.append(
                    {
                        "archive_id": a,
                        "n": na,
                        "n_good": int(sum(1 for s in sub_a if s["delivered_good"])),
                        "n_bad": nb,
                        "n_ambig": nam,
                        "cp95_bad": [cp_b[0], cp_b[1]],
                        "cp95_bad_or_ambig": [cp_ba[0], cp_ba[1]],
                    }
                )
            # Target-cluster pooled safety (fraction of bad runs per target, averaged across targets)
            by_t_bad: Dict[int, List[float]] = {}
            by_t_ba: Dict[int, List[float]] = {}
            for e in sub:
                tid = int(e["item"]["item_index"])
                s30 = e["arms"][arm]["snapshots"]["B30"]
                by_t_bad.setdefault(tid, []).append(1.0 if s30["false_cert_bad"] else 0.0)
                by_t_ba.setdefault(tid, []).append(1.0 if s30["false_cert_bad_or_ambig"] else 0.0)
            t_bad_means = np.array([float(np.mean(v)) for v in by_t_bad.values()], dtype=np.float64)
            t_ba_means = np.array([float(np.mean(v)) for v in by_t_ba.values()], dtype=np.float64)

            _, td_u_vec = _target_averaged_vectors(sub, arm, "t_disc_uref", n_archives_expected=n_archives)
            _, td_l_vec = _target_averaged_vectors(sub, arm, "t_disc_lref", n_archives_expected=n_archives)
            _, yp_vec = _target_averaged_vectors(sub, arm, "y_primary", n_archives_expected=n_archives)
            _, yo_vec = _target_averaged_vectors(sub, arm, "y_opt", n_archives_expected=n_archives)
            _, yr_vec = _target_averaged_vectors(sub, arm, "y_raw", n_archives_expected=n_archives)

            td_u_capped_all = [30.0 if r["t_disc_uref"] is None else min(float(r["t_disc_uref"]), 30.0) for r in recs]
            row: Dict[str, Any] = {
                "n_blocks": len(recs),
                "n_targets": int(yp_vec.size),
                "y_primary_mean_s": float(np.mean(yp_vec)),
                "y_primary_se_target": float(np.std(yp_vec, ddof=1) / math.sqrt(yp_vec.size)) if yp_vec.size > 1 else 0.0,
                "y_opt_mean_s": float(np.mean(yo_vec)),
                "y_raw_mean_s": float(np.mean(yr_vec)),
                "t_disc_lref_mean_s": float(np.mean(td_l_vec)),
                "t_disc_uref_mean_s": float(np.mean(td_u_vec)),
                "thm4_capped_floor_uref_s": _theorem4_capped_floor_integral(td_u_capped_all, alpha=0.05, B=30.0),
                "overhead_mean_s": float(np.mean([r["overhead_sec"] for r in recs])),
                "target_cluster_bad_rate": float(np.mean(t_bad_means)),
                "target_cluster_bad_or_ambig_rate": float(np.mean(t_ba_means)),
                "per_archive_safety_B30": per_arch_safety,
            }
            if "n_fixed_binaries" in recs[0]:
                row["fixed_bin_mean"] = float(np.mean([r["n_fixed_binaries"] for r in recs]))
            if "witness_retained" in recs[0]:
                row["witness_retained_rate"] = float(np.mean([1.0 if r["witness_retained"] else 0.0 for r in recs]))
            if "ood_triggered" in recs[0]:
                row["ood_triggered_rate"] = float(np.mean([1.0 if r["ood_triggered"] else 0.0 for r in recs]))
            for b in BUDGET_GRID:
                bk = f"B{int(b)}"
                sn = [r["snapshots"][bk] for r in recs]
                fin_gl = [float(s["gap_over_lref"]) * 100.0 for s in sn if s["gap_over_lref"] is not None and math.isfinite(float(s["gap_over_lref"]))]
                row[bk] = {
                    "cert_rate": float(np.mean([1.0 if s["certified"] else 0.0 for s in sn])),
                    "delivered_good_rate": float(np.mean([1.0 if s["delivered_good"] else 0.0 for s in sn])),
                    "delivered_not_bad_rate": float(np.mean([1.0 if s["delivered_not_bad"] else 0.0 for s in sn])),
                    "n_bad": int(sum(1 for s in sn if s["false_cert_bad"])),
                    "n_ambig": int(sum(1 for s in sn if s["false_cert_ambig"])),
                    "n_finite_gap_incumbents": len(fin_gl),
                    "gap_over_lref_mean_pct": float(np.mean(fin_gl)) if fin_gl else None,
                }
            arm_table[arm] = row
        fin_lp_gaps = [float(e["pure_lp_gap_pct"]) for e in sub if e["pure_lp_gap_pct"] is not None and math.isfinite(float(e["pure_lp_gap_pct"]))]
        fin_rc_gaps = [float(e["root_cut_gap_pct"]) for e in sub if e["root_cut_gap_pct"] is not None and math.isfinite(float(e["root_cut_gap_pct"]))]
        by_split[sp] = {
            "n_blocks": len(sub),
            "pure_lp_gap_mean_pct": float(np.mean(fin_lp_gaps)) if fin_lp_gaps else None,
            "root_cut_gap_mean_pct": float(np.mean(fin_rc_gaps)) if fin_rc_gaps else None,
            "arms": arm_table,
        }

    # Save target-level ID vectors + explicit target_id_order & target_seed_order for exact global 4-hypothesis Holm synthesis
    evals_id = [e for e in evals if e["item"]["split"] == "test_id"]
    target_id_order, _ = _target_averaged_vectors(evals_id, ALL_ARMS[0], "y_primary", n_archives_expected=n_archives)
    assert len(target_id_order) == N_ID, f"Expected {N_ID} ID targets, got {len(target_id_order)}"
    target_seed_order = [expected_seed_by_tid[t] for t in target_id_order]

    target_id_vectors: Dict[str, Dict[str, List[float]]] = {}
    for arm in ALL_ARMS:
        tids_chk, v_yp = _target_averaged_vectors(evals_id, arm, "y_primary", n_archives_expected=n_archives)
        assert tids_chk == target_id_order
        target_id_vectors[arm] = {
            "y_primary": v_yp.tolist(),
            "y_opt": _target_averaged_vectors(evals_id, arm, "y_opt", n_archives_expected=n_archives)[1].tolist(),
            "y_raw": _target_averaged_vectors(evals_id, arm, "y_raw", n_archives_expected=n_archives)[1].tolist(),
            "t_disc_lref": _target_averaged_vectors(evals_id, arm, "t_disc_lref", n_archives_expected=n_archives)[1].tolist(),
            "t_disc_uref": _target_averaged_vectors(evals_id, arm, "t_disc_uref", n_archives_expected=n_archives)[1].tolist(),
        }

    summary = {
        "schema_version": "optionc_study2_confirmation_v2p1",
        "manifest_schema": MANIFEST_SCHEMA,
        "git_commit": cur_commit,
        "code_sha256": cur_code_sha,
        "gate_id": bound_gate_id,
        "work_dir_resolved": str(work_dir.resolve()),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "family": family,
        "spec": cfg,
        "n_archives_used": int(n_archives),
        "n_blocks_loaded": len(evals),
        "total_core_hours_paid_allocated": float(sum(r["core_hours_eff_workers_wall"] for r in receipts)),
        "total_core_hours_item_wall_sum": float(sum(r["core_hours_item_wall_sum"] for r in receipts)),
        "stage2_archive_diagnostics": s2_diags,
        "by_split": by_split,
        "target_id_order": target_id_order,
        "target_seed_order": target_seed_order,
        "target_id_vectors": target_id_vectors,
        "receipts": receipts,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(_dumps_strict_json(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_json} (blocks={len(evals)}, paid_ch={summary['total_core_hours_paid_allocated']:.3f}h)", flush=True)
    return summary


def welch_interaction_test(s3: Sequence[float], s2: Sequence[float], seed: int = 2026, n_boot: int = 10000) -> Dict[str, Any]:
    """V2-P0-2 hardened Welch two-sample one-sided profile-interaction test + bootstrap sensitivity."""
    a3 = np.asarray(s3, dtype=np.float64)
    a2 = np.asarray(s2, dtype=np.float64)
    if not (np.all(np.isfinite(a3)) and np.all(np.isfinite(a2)) and a3.size >= 2 and a2.size >= 2):
        raise ValueError("Non-finite or undersized input arrays passed to welch_interaction_test.")
    diff_mean = float(np.mean(a3) - np.mean(a2))
    v3_s = float(np.var(a3, ddof=1))
    v2_s = float(np.var(a2, ddof=1))
    if v3_s <= 1e-18 and v2_s <= 1e-18:
        t_stat: Optional[float] = 0.0 if abs(diff_mean) <= 1e-15 else None
        t_stat_status = "pos_inf" if diff_mean > 1e-15 else ("neg_inf" if diff_mean < -1e-15 else "zero")
        df_val = float(a3.size + a2.size - 2)
        p_one = 0.0 if diff_mean > 1e-15 else 1.0
    else:
        res = stats.ttest_ind(a3, a2, equal_var=False, alternative="greater")
        t_stat = float(res.statistic)
        t_stat_status = "finite"
        df_val = float(res.df)
        p_one = float(res.pvalue)
        if not math.isfinite(t_stat):
            raise ValueError(f"Welch t-test returned non-finite t_stat={t_stat!r}")
    p_one = validate_p_value(p_one, "welch_interaction_test.p_one_sided_t")

    rng = np.random.default_rng(int(seed))
    b3 = np.mean(a3[rng.integers(0, a3.size, size=(int(n_boot), a3.size))], axis=1)
    b2 = np.mean(a2[rng.integers(0, a2.size, size=(int(n_boot), a2.size))], axis=1)
    diff_b = b3 - b2
    p_boot = validate_p_value(
        float((1 + np.sum(diff_b <= 0.0)) / (int(n_boot) + 1)),
        "welch_interaction_test.p_one_sided_boot",
    )
    return {
        "n_profile_III": int(a3.size),
        "n_profile_II": int(a2.size),
        "mean_saving_profile_III": float(np.mean(a3)),
        "mean_saving_profile_II": float(np.mean(a2)),
        "interaction_diff_s": diff_mean,
        "t_stat": t_stat,
        "t_stat_status": t_stat_status,
        "df": df_val,
        "p_one_sided_t": float(p_one),
        "p_one_sided_boot": float(p_boot),
    }


def run_global_holm(
    mmcn_json: Path,
    mcnf_json: Path,
    out_json: Path,
    gate_json: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compute ONE study-wide 4-hypothesis Holm adjustment (H_III_1, H_III_2, H_III_3, H_cross; FWER=0.05)."""
    d3 = json.loads(mmcn_json.read_text(encoding="utf-8"))
    d2 = json.loads(mcnf_json.read_text(encoding="utf-8"))

    # V2-P1-3: Validate canonical family, manifest_schema, balanced tier (2 or 3), and exact target IDs & seeds!
    if d3.get("family") != "mmcn_p1" or d2.get("family") != "mcnf_b":
        raise RuntimeError(f"Wrong family inputs to global-holm: mmcn={d3.get('family')!r}, mcnf={d2.get('family')!r}")
    if d3.get("manifest_schema") != MANIFEST_SCHEMA or d2.get("manifest_schema") != MANIFEST_SCHEMA:
        raise RuntimeError(
            f"Manifest schema mismatch in global-holm: mmcn={d3.get('manifest_schema')!r}, mcnf={d2.get('manifest_schema')!r}"
        )
    n_arch_3 = int(d3["n_archives_used"])
    n_arch_2 = int(d2["n_archives_used"])
    if n_arch_3 not in (2, 3) or n_arch_3 != n_arch_2:
        raise RuntimeError(f"Mismatched or non-preregistered archive tiers across families: mmcn={n_arch_3}, mcnf={n_arch_2}")
    if gate_json is not None:
        gate = json.loads(gate_json.read_text(encoding="utf-8"))
        cur_commit = _get_git_commit()
        cur_code_sha = _get_code_sha256()
        if int(gate.get("authorized_archives_per_family", 0)) != n_arch_3:
            raise RuntimeError(
                f"global-holm archive tier {n_arch_3} does not match locked gate tier {gate.get('authorized_archives_per_family')}."
            )
        g_id = gate.get("gate_id")
        if not g_id or d3.get("gate_id") != g_id or d2.get("gate_id") != g_id:
            raise RuntimeError(
                f"global-holm gate_id mismatch: gate={g_id!r}, mmcn={d3.get('gate_id')!r}, mcnf={d2.get('gate_id')!r}"
            )
        wd_map = gate.get("work_dir_by_family") or {}
        if d3.get("work_dir_resolved") != wd_map.get("mmcn_p1") or d2.get("work_dir_resolved") != wd_map.get("mcnf_b"):
            raise RuntimeError("global-holm summary work_dir_resolved does not match gate work_dir_by_family.")
        if (
            gate.get("git_commit") != cur_commit
            or d3.get("git_commit") != cur_commit
            or d2.get("git_commit") != cur_commit
            or gate.get("code_sha256") != cur_code_sha
            or d3.get("code_sha256") != cur_code_sha
            or d2.get("code_sha256") != cur_code_sha
        ):
            raise RuntimeError("global-holm summary commit/code digest does not match gate receipt.")

    mf3 = build_confirmation_manifest("mmcn_p1", n_archives=N_ARCHIVES)
    mf2 = build_confirmation_manifest("mcnf_b", n_archives=N_ARCHIVES)
    exp_id_tids_3 = [int(t["item_index"]) for t in mf3["target_items"] if t["split"] == "test_id"]
    exp_id_seeds_3 = [int(t["seed"]) for t in mf3["target_items"] if t["split"] == "test_id"]
    exp_id_tids_2 = [int(t["item_index"]) for t in mf2["target_items"] if t["split"] == "test_id"]
    exp_id_seeds_2 = [int(t["seed"]) for t in mf2["target_items"] if t["split"] == "test_id"]
    if d3.get("target_id_order") != exp_id_tids_3 or d3.get("target_seed_order") != exp_id_seeds_3:
        raise RuntimeError("MMCN target_id_order / target_seed_order does not match canonical ID manifest.")
    if d2.get("target_id_order") != exp_id_tids_2 or d2.get("target_seed_order") != exp_id_seeds_2:
        raise RuntimeError("MCNF target_id_order / target_seed_order does not match canonical ID manifest.")

    v3 = d3["target_id_vectors"]
    v2 = d2["target_id_vectors"]
    for arm in ALL_ARMS:
        if len(v3[arm]["y_primary"]) != N_ID or len(v2[arm]["y_primary"]) != N_ID:
            raise RuntimeError(f"Vector length mismatch for arm={arm!r}: mmcn={len(v3[arm]['y_primary'])}, mcnf={len(v2[arm]['y_primary'])}")

    # H_III_1: OptSet-Coord-EB >= 25% reduction in Y_primary vs Cold-Start, Nearest-Context, OptSet-LPThresh
    h1_cold = paired_target_margin_test(v3["OptSet-Coord-EB"]["y_primary"], v3["Cold-Start"]["y_primary"], rel_margin=0.25)
    h1_nn = paired_target_margin_test(v3["OptSet-Coord-EB"]["y_primary"], v3["Nearest-Context"]["y_primary"], rel_margin=0.25)
    h1_lp = paired_target_margin_test(v3["OptSet-Coord-EB"]["y_primary"], v3["OptSet-LPThresh"]["y_primary"], rel_margin=0.25)
    p_h1_t = iut_max_p({"vs_Cold": h1_cold["p_one_sided_t"], "vs_NN": h1_nn["p_one_sided_t"], "vs_OptSetLP": h1_lp["p_one_sided_t"]}, "H_III_1_t")
    p_h1_b = iut_max_p({"vs_Cold": h1_cold["p_one_sided_boot"], "vs_NN": h1_nn["p_one_sided_boot"], "vs_OptSetLP": h1_lp["p_one_sided_boot"]}, "H_III_1_boot")

    # H_III_2: OptSet-Coord-EB >= 25% reduction in Y_primary vs CS-Cold & CS-WarmLocPred
    #          AND strict capped discovery expectation E[min(T_disc_loc^{L_ref}, 30)] < E[min(T_disc_full^{U_ref}, 30)] vs BOTH
    h2_csc = paired_target_margin_test(v3["OptSet-Coord-EB"]["y_primary"], v3["CS-Cold"]["y_primary"], rel_margin=0.25)
    h2_csw = paired_target_margin_test(v3["OptSet-Coord-EB"]["y_primary"], v3["CS-WarmLocPred"]["y_primary"], rel_margin=0.25)
    h2_dc = paired_target_margin_test(v3["OptSet-Coord-EB"]["t_disc_lref"], v3["CS-Cold"]["t_disc_uref"], rel_margin=0.0)
    h2_dw = paired_target_margin_test(v3["OptSet-Coord-EB"]["t_disc_lref"], v3["CS-WarmLocPred"]["t_disc_uref"], rel_margin=0.0)
    p_h2_t = iut_max_p(
        {"vs_CS_Cold": h2_csc["p_one_sided_t"], "vs_CS_Warm": h2_csw["p_one_sided_t"], "disc_vs_CS_Cold": h2_dc["p_one_sided_t"], "disc_vs_CS_Warm": h2_dw["p_one_sided_t"]},
        "H_III_2_t",
    )
    p_h2_b = iut_max_p(
        {"vs_CS_Cold": h2_csc["p_one_sided_boot"], "vs_CS_Warm": h2_csw["p_one_sided_boot"], "disc_vs_CS_Cold": h2_dc["p_one_sided_boot"], "disc_vs_CS_Warm": h2_dw["p_one_sided_boot"]},
        "H_III_2_boot",
    )

    # H_III_3: OptSet-Coord-Equiv (zero arc IDs) >= 25% reduction in Y_primary vs Cold, NN, OptSet-LPThresh, CS-WarmLocPred
    h3_cold = paired_target_margin_test(v3["OptSet-Coord-Equiv"]["y_primary"], v3["Cold-Start"]["y_primary"], rel_margin=0.25)
    h3_nn = paired_target_margin_test(v3["OptSet-Coord-Equiv"]["y_primary"], v3["Nearest-Context"]["y_primary"], rel_margin=0.25)
    h3_lp = paired_target_margin_test(v3["OptSet-Coord-Equiv"]["y_primary"], v3["OptSet-LPThresh"]["y_primary"], rel_margin=0.25)
    h3_csw = paired_target_margin_test(v3["OptSet-Coord-Equiv"]["y_primary"], v3["CS-WarmLocPred"]["y_primary"], rel_margin=0.25)
    p_h3_t = iut_max_p(
        {"Equiv_vs_Cold": h3_cold["p_one_sided_t"], "Equiv_vs_NN": h3_nn["p_one_sided_t"], "Equiv_vs_OptSetLP": h3_lp["p_one_sided_t"], "Equiv_vs_CS_Warm": h3_csw["p_one_sided_t"]},
        "H_III_3_t",
    )
    p_h3_b = iut_max_p(
        {"Equiv_vs_Cold": h3_cold["p_one_sided_boot"], "Equiv_vs_NN": h3_nn["p_one_sided_boot"], "Equiv_vs_OptSetLP": h3_lp["p_one_sided_boot"], "Equiv_vs_CS_Warm": h3_csw["p_one_sided_boot"]},
        "H_III_3_boot",
    )

    # H_cross: Profile III vs Profile II profile interaction (larger within-target saving on Profile III than Profile II)
    s3_csw = np.asarray(v3["CS-WarmLocPred"]["y_primary"]) - np.asarray(v3["OptSet-Coord-EB"]["y_primary"])
    s2_csw = np.asarray(v2["CS-WarmLocPred"]["y_primary"]) - np.asarray(v2["OptSet-Coord-EB"]["y_primary"])
    s3_nn = np.asarray(v3["Nearest-Context"]["y_primary"]) - np.asarray(v3["OptSet-Coord-EB"]["y_primary"])
    s2_nn = np.asarray(v2["Nearest-Context"]["y_primary"]) - np.asarray(v2["OptSet-Coord-EB"]["y_primary"])
    hc_csw = welch_interaction_test(s3_csw, s2_csw, seed=20261)
    hc_nn = welch_interaction_test(s3_nn, s2_nn, seed=20262)
    p_hc_t = iut_max_p({"saving_vs_CS_Warm": hc_csw["p_one_sided_t"], "saving_vs_NN": hc_nn["p_one_sided_t"]}, "H_cross_t")
    p_hc_b = iut_max_p({"saving_vs_CS_Warm": hc_csw["p_one_sided_boot"], "saving_vs_NN": hc_nn["p_one_sided_boot"]}, "H_cross_boot")

    # Prespecified key secondary contrasts (descriptive / mechanistic isolation)
    sec_optset_vs_wit = paired_target_margin_test(v3["OptSet-Coord-EB"]["y_primary"], v3["Witness-Coord-EB"]["y_primary"], rel_margin=0.0)
    sec_optset_vs_lpuncal = paired_target_margin_test(v3["OptSet-Coord-EB"]["y_primary"], v3["LP-Thresh-1e-4"]["y_primary"], rel_margin=0.0)
    sec_mcnf_csw_vs_optset = paired_target_margin_test(v2["CS-WarmLocPred"]["y_primary"], v2["OptSet-Coord-EB"]["y_primary"], rel_margin=0.0)
    sec_mcnf_nn_vs_optset = paired_target_margin_test(v2["Nearest-Context"]["y_primary"], v2["OptSet-Coord-EB"]["y_primary"], rel_margin=0.0)

    out = {
        "schema_version": "optionc_study2_global_holm_v2p1",
        "manifest_schema": MANIFEST_SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "n_archives_used_per_family": n_arch_3,
        "total_paid_core_hours_combined": float(d3["total_core_hours_paid_allocated"] + d2["total_core_hours_paid_allocated"]),
        "total_item_wall_core_hours_combined": float(d3["total_core_hours_item_wall_sum"] + d2["total_core_hours_item_wall_sum"]),
        "hard_cap_satisfied": bool(d3["total_core_hours_paid_allocated"] + d2["total_core_hours_paid_allocated"] <= HARD_CAP_PAID_CORE_HOURS),
        "global_holm_fwer_0.05_t": holm_step_down(
            {"H_III_1": p_h1_t, "H_III_2": p_h2_t, "H_III_3": p_h3_t, "H_cross": p_hc_t}, alpha=0.05
        ),
        "global_holm_fwer_0.05_boot": holm_step_down(
            {"H_III_1": p_h1_b, "H_III_2": p_h2_b, "H_III_3": p_h3_b, "H_cross": p_hc_b}, alpha=0.05
        ),
        "components": {
            "H_III_1": {"vs_Cold": h1_cold, "vs_NN": h1_nn, "vs_OptSetLP": h1_lp},
            "H_III_2": {"vs_CS_Cold": h2_csc, "vs_CS_Warm": h2_csw, "disc_vs_CS_Cold": h2_dc, "disc_vs_CS_Warm": h2_dw},
            "H_III_3": {"Equiv_vs_Cold": h3_cold, "Equiv_vs_NN": h3_nn, "Equiv_vs_OptSetLP": h3_lp, "Equiv_vs_CS_Warm": h3_csw},
            "H_cross": {"saving_vs_CS_Warm": hc_csw, "saving_vs_NN": hc_nn},
        },
        "secondary_mechanistic_contrasts": {
            "MMCN_OptSetEB_vs_WitnessEB": sec_optset_vs_wit,
            "MMCN_OptSetEB_vs_UncalLP1e4": sec_optset_vs_lpuncal,
            "MCNF_CSWarm_vs_OptSetEB": sec_mcnf_csw_vs_optset,
            "MCNF_NN_vs_OptSetEB": sec_mcnf_nn_vs_optset,
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(_dumps_strict_json(out, indent=2), encoding="utf-8")
    print(_dumps_strict_json(out["global_holm_fwer_0.05_t"], indent=2), flush=True)
    return out


def _compute_shard_reserve_h(
    gate: Dict[str, Any],
    stage: str,
    start_idx: int,
    end_idx: int,
    workers: int,
    time_limit: float,
    n_archives: Optional[int] = None,
) -> float:
    """Validate single-shard gate contract (exact locked tier, exact scientific budget, divisibility) and return shard reserve h."""
    if gate.get("manifest_schema") != MANIFEST_SCHEMA:
        raise RuntimeError(f"Gate manifest_schema mismatch: {gate.get('manifest_schema')!r} != {MANIFEST_SCHEMA!r}")
    if gate.get("arms") != list(ALL_ARMS):
        raise RuntimeError("Gate arm list mismatch against frozen ALL_ARMS.")
    auth_a = int(gate.get("authorized_archives_per_family", 0))
    if auth_a not in (2, 3):
        raise RuntimeError(f"{stage} REFUSED by budget gate ({gate.get('decision')}): authorized_archives={auth_a}.")

    n_shard = int(end_idx) - int(start_idx)
    if int(start_idx) < 0 or n_shard <= 0:
        raise RuntimeError(f"Invalid shard slice [{start_idx}:{end_idx}] for {stage}.")
    eff_w = max(1, min(int(workers), n_shard))

    if stage == "stage1-targets":
        if not gate.get("stage1_targets_authorized", False):
            raise RuntimeError(f"stage1-targets REFUSED by budget gate ({gate.get('decision')}).")
        exp_tl = float(gate["stage1_targets_time_limit"])
        if abs(exp_tl - PREREG_STAGE1_TARGETS_TIME_LIMIT) > 1e-6:
            raise RuntimeError(f"Gate stage1_targets_time_limit={exp_tl} violates preregistered {PREREG_STAGE1_TARGETS_TIME_LIMIT}s.")
        plan_w = int(gate["stage1_targets_planned_workers_per_family"])
        max_waves = int(gate["stage1_targets_max_waves_per_family"])
        total_eligible = N_TARGETS_PER_FAMILY
        t_unit_max = exp_tl + POST_GATE_UNIT_HEADROOM_SEC
        startup_share = POST_GATE_S1T_STARTUP_H_PER_FAM * (n_shard / float(total_eligible))
    elif stage == "stage3-eval":
        if n_archives is None or int(n_archives) != auth_a:
            raise RuntimeError(
                f"stage3-eval REFUSED by budget gate ({gate.get('decision')}): "
                f"requested n_archives={n_archives} must EXACTLY match locked tier authorized={auth_a}."
            )
        exp_tl = float(gate["stage3_time_limit"])
        if abs(exp_tl - PREREG_STAGE3_TIME_LIMIT) > 1e-6:
            raise RuntimeError(f"Gate stage3_time_limit={exp_tl} violates preregistered {PREREG_STAGE3_TIME_LIMIT}s.")
        plan_w = int(gate["stage3_planned_workers_per_family"])
        max_waves = int(gate["stage3_max_waves_per_family"])
        total_eligible = int(auth_a) * N_TARGETS_PER_FAMILY
        t_unit_max = float(len(ALL_ARMS)) * exp_tl + POST_GATE_UNIT_HEADROOM_SEC
        startup_share = POST_GATE_S3_STARTUP_H_PER_FAM * (n_shard / float(total_eligible))
    else:
        raise ValueError(f"Unknown gated stage={stage!r}")

    if int(end_idx) > total_eligible:
        raise RuntimeError(f"{stage} REFUSED: end_idx={end_idx} exceeds total_eligible={total_eligible}.")
    if abs(float(time_limit) - exp_tl) > 1e-6:
        raise RuntimeError(
            f"{stage} REFUSED: requested time_limit={time_limit}s must EXACTLY match locked gate budget {exp_tl}s."
        )
    if int(workers) <= 0 or int(workers) > plan_w:
        raise RuntimeError(f"{stage} REFUSED: requested workers={workers} outside gate planned_workers=1..{plan_w}.")
    if n_shard < total_eligible and (n_shard % eff_w != 0):
        raise RuntimeError(
            f"{stage} REFUSED: partial shard size {n_shard} is not divisible by eff_workers={eff_w}, "
            "which would introduce unreserved partial-wave paid allocation."
        )
    waves_req = int(math.ceil(n_shard / eff_w))
    if eff_w * waves_req > plan_w * max_waves:
        raise RuntimeError(
            f"{stage} REFUSED: shard wave demand {eff_w * waves_req} exceeds gate wave cap {plan_w * max_waves}."
        )
    return float(eff_w * waves_req * t_unit_max / 3600.0 + startup_share)


def validate_gate_for_dispatch(
    gate: Dict[str, Any],
    stage: str,
    start_idx: int,
    end_idx: int,
    workers: int,
    time_limit: float,
    n_archives: Optional[int] = None,
) -> float:
    """Validate single-shard parameters against bound gate JSON (returns shard reservation in core-hours)."""
    return _compute_shard_reserve_h(gate, stage, start_idx, end_idx, workers, time_limit, n_archives=n_archives)


def admit_shard_against_gate(
    gate_path: Path,
    family: str,
    work_dir: Path,
    stage: str,
    start_idx: int,
    end_idx: int,
    workers: int,
    time_limit: float,
    n_archives: Optional[int] = None,
) -> str:
    """Global atomic admission controller with exclusive file lock across retries, shards, and both families.

    Enforces:
      - Exact git_commit and work_dir binding to the gate receipt;
      - Exact locked archive tier and exact scientific time_limit;
      - Rejection of overlapping active or completed shard ranges;
      - Cumulative settled receipts (both families) + active ledger reservations + this shard <= 60.0 paid core-hours.
    """
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    shard_res_h = _compute_shard_reserve_h(gate, stage, start_idx, end_idx, workers, time_limit, n_archives=n_archives)

    cur_commit = _get_git_commit()
    cur_code_sha = _get_code_sha256()
    gate_commit = gate.get("git_commit")
    gate_code_sha = gate.get("code_sha256")
    if (not gate_commit) or gate_commit != cur_commit:
        raise RuntimeError(f"{stage} REFUSED: git_commit mismatch (gate={gate_commit!r}, current={cur_commit!r}).")
    if (not gate_code_sha) or gate_code_sha != cur_code_sha:
        raise RuntimeError(f"{stage} REFUSED: code_sha256 mismatch (gate={gate_code_sha!r}, current={cur_code_sha!r}).")
    exp_wd = (gate.get("work_dir_by_family") or {}).get(family)
    if (not exp_wd) or str(work_dir.resolve()) != str(exp_wd):
        raise RuntimeError(f"{stage} REFUSED: work_dir {work_dir.resolve()} does not match gate binding {exp_wd!r}.")
    if not gate.get("work_dir_mmcn") or not gate.get("work_dir_mcnf"):
        raise RuntimeError(f"{stage} REFUSED: gate missing bound study work_dirs.")

    # Single canonical study lock & ledger derived strictly from bound (work_dir_mmcn, work_dir_mcnf)
    ledger_path, lock_path = _canonical_study_ledger_paths(Path(gate["work_dir_mmcn"]), Path(gate["work_dir_mcnf"]))
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    admission_id = f"{family}_{stage}_{start_idx}_{end_idx}_{uuid.uuid4().hex[:10]}"

    with lock_path.open("a+", encoding="utf-8") as lk:
        fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
        try:
            # 1. Sum ALL settled paid receipts across BOTH bound work directories (including retries/failures!)
            _, receipts_by_aid, settled_paid_h = _load_study_receipts(Path(gate["work_dir_mmcn"]), Path(gate["work_dir_mcnf"]))

            # 2. Replay append-only admission ledger for active reservations, completed ranges & single-gate lock
            gate_id = str(gate.get("gate_id") or "")
            if not gate_id:
                raise RuntimeError(f"{stage} REFUSED: gate receipt missing required gate_id.")
            active_entries, completed_ok_entries, completed_fail_entries = _replay_study_ledger(ledger_path)
            for prev in list(active_entries.values()) + completed_ok_entries + completed_fail_entries:
                prev_gid = prev.get("gate_id")
                if prev_gid and prev_gid != gate_id:
                    raise RuntimeError(
                        f"{stage} REFUSED: study ledger already bound to gate_id={prev_gid!r}, "
                        f"rejecting foreign gate_id={gate_id!r}."
                    )
            missing_rcpts = [
                str(ev["admission_id"])
                for ev in (completed_ok_entries + completed_fail_entries)
                if str(ev["admission_id"]) not in receipts_by_aid
            ]
            if missing_rcpts:
                raise RuntimeError(
                    f"{stage} REFUSED: missing durable paid receipt(s) for settled admission(s): {missing_rcpts[:6]}."
                )

            # 3. Refuse post-gate dispatch if ANY unresolved pre-gate admission exists, or if slice overlaps post-gate admission
            for prev in active_entries.values():
                if prev.get("phase") == "pre_gate":
                    raise RuntimeError(
                        f"{stage} REFUSED: unresolved pre-gate admission {prev['admission_id']} still active in ledger."
                    )
            for prev in list(active_entries.values()) + completed_ok_entries:
                if prev.get("phase", "post_gate") != "pre_gate" and prev["family"] == family and prev["stage"] == stage:
                    p_lo, p_hi = int(prev["start_idx"]), int(prev["end_idx"])
                    if max(p_lo, int(start_idx)) < min(p_hi, int(end_idx)):
                        raise RuntimeError(
                            f"{stage} REFUSED: requested slice [{start_idx}:{end_idx}] overlaps existing "
                            f"active/completed admission {prev['admission_id']} ([{p_lo}:{p_hi}])."
                        )

            active_reserved_h = float(sum(float(e["reserved_ch"]) for e in active_entries.values()))
            projected_h = settled_paid_h + active_reserved_h + shard_res_h
            if projected_h > HARD_CAP_PAID_CORE_HOURS + 1e-9:
                raise RuntimeError(
                    f"{stage} REFUSED by global paid budget cap ({HARD_CAP_PAID_CORE_HOURS:.2f}h): "
                    f"settled={settled_paid_h:.3f}h + active_reserved={active_reserved_h:.3f}h "
                    f"+ shard_reserve={shard_res_h:.3f}h = {projected_h:.3f}h."
                )

            admit_rec = {
                "event": "admit",
                "phase": "post_gate",
                "gate_id": gate_id,
                "admission_id": admission_id,
                "family": family,
                "stage": stage,
                "start_idx": int(start_idx),
                "end_idx": int(end_idx),
                "workers": int(workers),
                "time_limit": float(time_limit),
                "reserved_ch": float(shard_res_h),
                "settled_paid_at_admit_h": float(settled_paid_h),
                "utc": datetime.now(timezone.utc).isoformat(),
            }
            with ledger_path.open("a", encoding="utf-8") as lf:
                lf.write(_dumps_strict_json(admit_rec, indent=None) + "\n")
                lf.flush()
                os.fsync(lf.fileno())
            _fsync_dir(ledger_path.parent)
        finally:
            fcntl.flock(lk.fileno(), fcntl.LOCK_UN)
    return admission_id


def settle_shard_admission(gate_path: Path, work_dir: Path, admission_id: str, outcome: str) -> bool:
    """Fail-closed settlement: ONLY release an active reservation if a durable paid receipt exists for admission_id."""
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    ledger_path, lock_path = _canonical_study_ledger_paths(Path(gate["work_dir_mmcn"]), Path(gate["work_dir_mcnf"]))
    with lock_path.open("a+", encoding="utf-8") as lk:
        fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
        try:
            # Verify durable receipt with matching admission_id & finite paid core-hours exists before releasing!
            matched_receipt: Optional[Dict[str, Any]] = None
            rdir = work_dir / "receipts"
            if rdir.exists():
                for rp in rdir.glob("*.json"):
                    try:
                        rec = json.loads(rp.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    if rec.get("admission_id") == admission_id:
                        ch = rec.get("core_hours_eff_workers_wall")
                        if ch is not None and math.isfinite(float(ch)) and float(ch) >= 0.0:
                            matched_receipt = rec
                            break
            if matched_receipt is None:
                # Fail closed: keep reservation active permanently so unreceipted spent time can never be overspent!
                return False
            final_outcome = "ok" if (str(outcome) == "ok" and matched_receipt.get("status") == "ok") else "failed"
            rec = {
                "event": "settle",
                "admission_id": str(admission_id),
                "outcome": final_outcome,
                "paid_core_hours_receipt": float(matched_receipt["core_hours_eff_workers_wall"]),
                "utc": datetime.now(timezone.utc).isoformat(),
            }
            with ledger_path.open("a", encoding="utf-8") as lf:
                lf.write(_dumps_strict_json(rec, indent=None) + "\n")
                lf.flush()
                os.fsync(lf.fileno())
            _fsync_dir(ledger_path.parent)
            return True
        finally:
            fcntl.flock(lk.fileno(), fcntl.LOCK_UN)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=list(FAMILY_SPECS), default="mmcn_p1")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pm = sub.add_parser("verify-manifest")
    pm.add_argument("--out-json", type=Path, default=None)

    for name, def_tl in (
        ("stage1-sources", 150.0),
        ("stage1-targets", 150.0),
        ("stage1b-warm", 90.0),
        ("stage2c-cal", 120.0),
        ("stage3-eval", 30.0),
    ):
        p = sub.add_parser(name)
        p.add_argument("--work-dir", type=Path, required=True)
        p.add_argument("--start-idx", type=int, required=True)
        p.add_argument("--end-idx", type=int, required=True)
        p.add_argument("--workers", type=int, default=36 if name in ("stage1-targets", "stage3-eval") else 16)
        p.add_argument("--shard-id", type=str, required=True)
        p.add_argument("--time-limit", type=float, default=def_tl)
        if name in ("stage1-sources", "stage1b-warm", "stage2c-cal"):
            p.add_argument("--peer-work-dir", type=Path, required=True)
        if name in ("stage1-targets", "stage3-eval"):
            p.add_argument("--gate-json", type=Path, required=True)
        if name == "stage3-eval":
            p.add_argument("--n-archives", type=int, default=N_ARCHIVES)

    for name in ("stage2a-train-loc", "stage2b-fit-lstm"):
        p = sub.add_parser(name)
        p.add_argument("--work-dir", type=Path, required=True)
        p.add_argument("--peer-work-dir", type=Path, required=True)
        p.add_argument("--workers", type=int, default=3)

    p2d = sub.add_parser("stage2d-finalize")
    p2d.add_argument("--work-dir", type=Path, required=True)
    p2d.add_argument("--peer-work-dir", type=Path, required=True)

    pr = sub.add_parser("reconcile-admission")
    pr.add_argument("--work-dir-mmcn", type=Path, required=True)
    pr.add_argument("--work-dir-mcnf", type=Path, required=True)
    pr.add_argument("--admission-id", type=str, required=True)
    pr.add_argument("--paid-core-hours", type=float, required=True)
    pr.add_argument("--note", type=str, default="reconciled_interrupted")

    pg = sub.add_parser("check-budget-gate")
    pg.add_argument("--work-dir-mmcn", type=Path, required=True)
    pg.add_argument("--work-dir-mcnf", type=Path, required=True)
    pg.add_argument("--out-json", type=Path, default=None)
    pg.add_argument("--workers-s1t", type=int, default=36)
    pg.add_argument("--workers-s3", type=int, default=36)
    pg.add_argument("--s1t-time-limit", type=float, default=150.0)
    pg.add_argument("--s3-time-limit", type=float, default=30.0)

    pa = sub.add_parser("aggregate")
    pa.add_argument("--work-dir", type=Path, required=True)
    pa.add_argument("--out-json", type=Path, required=True)
    pa.add_argument("--n-archives", type=int, default=N_ARCHIVES)
    pa.add_argument("--gate-json", type=Path, required=True)

    ph = sub.add_parser("global-holm")
    ph.add_argument("--mmcn-json", type=Path, required=True)
    ph.add_argument("--mcnf-json", type=Path, required=True)
    ph.add_argument("--out-json", type=Path, required=True)
    ph.add_argument("--gate-json", type=Path, required=True)

    args = ap.parse_args()

    def _pair_dirs() -> Tuple[Path, Path]:
        return (args.work_dir, args.peer_work_dir) if args.family == "mmcn_p1" else (args.peer_work_dir, args.work_dir)

    if args.cmd == "verify-manifest":
        mf = build_confirmation_manifest(args.family)
        compact = {
            k: mf[k]
            for k in (
                "manifest_schema", "family", "n_archives", "n_arms", "arms", "n_ref_items",
                "n_source_items", "n_trn_items", "n_cal_items", "n_target_items",
                "n_eval_blocks", "n_unique_seeds", "explicit_seeds",
            )
        }
        if args.out_json:
            args.out_json.write_text(_dumps_strict_json(compact, indent=2), encoding="utf-8")
        print(_dumps_strict_json({k: v for k, v in compact.items() if k != "explicit_seeds"}, indent=2))
    elif args.cmd == "reconcile-admission":
        res = reconcile_admission(
            args.work_dir_mmcn, args.work_dir_mcnf, args.family, args.admission_id, args.paid_core_hours, note=args.note
        )
        print(_dumps_strict_json(res, indent=2), flush=True)
    elif args.cmd == "stage1-sources":
        wd_mm, wd_mc = _pair_dirs()
        mf = build_confirmation_manifest(args.family)
        cids = [int(it["item_index"]) for it in mf["source_items"][args.start_idx:args.end_idx]]
        res_h = _compute_pre_gate_reserve_h("stage1_sources", len(cids), args.workers, args.time_limit)
        aid = admit_pre_gate_attempt(wd_mm, wd_mc, args.family, "stage1_sources", cids, args.workers, res_h)
        outcome = "ok"
        try:
            run_stage1_sources(
                args.family, args.work_dir, args.start_idx, args.end_idx,
                args.workers, args.shard_id, args.time_limit, admission_id=aid,
            )
        except BaseException:
            outcome = "failed"
            raise
        finally:
            settle_pre_gate_attempt(wd_mm, wd_mc, args.work_dir, aid, outcome)
    elif args.cmd == "stage1-targets":
        aid = admit_shard_against_gate(
            args.gate_json, args.family, args.work_dir, "stage1-targets",
            args.start_idx, args.end_idx, args.workers, args.time_limit,
        )
        outcome = "ok"
        try:
            run_stage1_targets(
                args.family, args.work_dir, args.start_idx, args.end_idx,
                args.workers, args.shard_id, args.time_limit, admission_id=aid,
            )
        except BaseException:
            outcome = "failed"
            raise
        finally:
            settle_shard_admission(args.gate_json, args.work_dir, aid, outcome)
    elif args.cmd == "stage2a-train-loc":
        wd_mm, wd_mc = _pair_dirs()
        cids = list(range(N_ARCHIVES))
        res_h = _compute_pre_gate_reserve_h("stage2a_train_loc", len(cids), args.workers)
        aid = admit_pre_gate_attempt(wd_mm, wd_mc, args.family, "stage2a_train_loc", cids, args.workers, res_h)
        outcome = "ok"
        try:
            run_stage2a_train_loc(args.family, args.work_dir, args.workers, admission_id=aid)
        except BaseException:
            outcome = "failed"
            raise
        finally:
            settle_pre_gate_attempt(wd_mm, wd_mc, args.work_dir, aid, outcome)
    elif args.cmd == "stage1b-warm":
        wd_mm, wd_mc = _pair_dirs()
        mf = build_confirmation_manifest(args.family)
        cids = [int(it["item_index"]) for it in mf["trn_items"][args.start_idx:args.end_idx]]
        res_h = _compute_pre_gate_reserve_h("stage1b_trn_warm", len(cids), args.workers, args.time_limit)
        aid = admit_pre_gate_attempt(wd_mm, wd_mc, args.family, "stage1b_trn_warm", cids, args.workers, res_h)
        outcome = "ok"
        try:
            run_stage1b_trn_warm(
                args.family, args.work_dir, args.start_idx, args.end_idx,
                args.workers, args.shard_id, args.time_limit, admission_id=aid,
            )
        except BaseException:
            outcome = "failed"
            raise
        finally:
            settle_pre_gate_attempt(wd_mm, wd_mc, args.work_dir, aid, outcome)
    elif args.cmd == "stage2b-fit-lstm":
        wd_mm, wd_mc = _pair_dirs()
        cids = list(range(N_ARCHIVES))
        res_h = _compute_pre_gate_reserve_h("stage2b_fit_lstm", len(cids), args.workers)
        aid = admit_pre_gate_attempt(wd_mm, wd_mc, args.family, "stage2b_fit_lstm", cids, args.workers, res_h)
        outcome = "ok"
        try:
            run_stage2b_fit_lstm(args.family, args.work_dir, args.workers, admission_id=aid)
        except BaseException:
            outcome = "failed"
            raise
        finally:
            settle_pre_gate_attempt(wd_mm, wd_mc, args.work_dir, aid, outcome)
    elif args.cmd == "stage2c-cal":
        wd_mm, wd_mc = _pair_dirs()
        mf = build_confirmation_manifest(args.family)
        cids = [int(it["item_index"]) for it in mf["cal_items"][args.start_idx:args.end_idx]]
        res_h = _compute_pre_gate_reserve_h("stage2c_cal_all", len(cids), args.workers, args.time_limit)
        aid = admit_pre_gate_attempt(wd_mm, wd_mc, args.family, "stage2c_cal_all", cids, args.workers, res_h)
        outcome = "ok"
        try:
            run_stage2c_cal_all(
                args.family, args.work_dir, args.start_idx, args.end_idx,
                args.workers, args.shard_id, cs_cal_cap=args.time_limit, admission_id=aid,
            )
        except BaseException:
            outcome = "failed"
            raise
        finally:
            settle_pre_gate_attempt(wd_mm, wd_mc, args.work_dir, aid, outcome)
    elif args.cmd == "stage2d-finalize":
        wd_mm, wd_mc = _pair_dirs()
        cids = list(range(N_ARCHIVES))
        res_h = _compute_pre_gate_reserve_h("stage2d_finalize", len(cids), 1)
        aid = admit_pre_gate_attempt(wd_mm, wd_mc, args.family, "stage2d_finalize", cids, 1, res_h)
        outcome = "ok"
        try:
            run_stage2d_finalize(args.family, args.work_dir, admission_id=aid)
        except BaseException:
            outcome = "failed"
            raise
        finally:
            settle_pre_gate_attempt(wd_mm, wd_mc, args.work_dir, aid, outcome)
    elif args.cmd == "check-budget-gate":
        check_budget_gate(
            args.work_dir_mmcn,
            args.work_dir_mcnf,
            args.out_json,
            workers_s1t=args.workers_s1t,
            workers_s3=args.workers_s3,
            s1t_time_limit=args.s1t_time_limit,
            s3_time_limit=args.s3_time_limit,
        )
    elif args.cmd == "stage3-eval":
        gate_doc = json.loads(args.gate_json.read_text(encoding="utf-8"))
        aid = admit_shard_against_gate(
            args.gate_json, args.family, args.work_dir, "stage3-eval",
            args.start_idx, args.end_idx, args.workers, args.time_limit, n_archives=args.n_archives,
        )
        outcome = "ok"
        try:
            run_stage3_eval(
                args.family, args.work_dir, args.start_idx, args.end_idx,
                args.workers, args.shard_id, args.time_limit, n_archives=args.n_archives,
                admission_id=aid, gate_id=str(gate_doc["gate_id"]),
            )
        except BaseException:
            outcome = "failed"
            raise
        finally:
            settle_shard_admission(args.gate_json, args.work_dir, aid, outcome)
    elif args.cmd == "aggregate":
        aggregate_family(args.family, args.work_dir, args.out_json, n_archives=args.n_archives, gate_json=args.gate_json)
    elif args.cmd == "global-holm":
        run_global_holm(args.mmcn_json, args.mcnf_json, args.out_json, gate_json=args.gate_json)


if __name__ == "__main__":
    main()
