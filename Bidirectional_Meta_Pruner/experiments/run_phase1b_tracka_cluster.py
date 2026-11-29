"""Auditable Phase 1B Track A 10-Arm Confirmation Runner, Explicit ID/OOD Exchangeability
Contract, Frozen Welch-Satterthwaite Primary Holm Test, Zero-Compute 11,520-Key Dry-Run
Enumerator, and Launch Binding Receipt Writer (Round-6 R5-3 / GPT-6 Pro §§3.1–3.4, §7).

Protocol & Governance Contracts:
1. Historic Immutable Manifest Verification:
   - Loads `experiments/phase1b_tracka_frozen_manifest.json` READ-ONLY (NEVER modifies it!).
   - Verifies exact file SHA-256 (`c4967481...`) and canonical `manifest_content_sha256`
     (`3099742f...`), plus 1,104 pairwise-distinct fresh seeds (`960` archive + `144` ID base)
     with `0` overlap against Pilot-48, Sweep-18, Phase 1A v1, Round 4 YA, and local smoke seeds.
2. Explicit 10-Arm Dispatch Table (with strict programmatic `Q120` isolation & independent streams):
   1. `Online-Cold`
   2. `FullDom-Q60-LPComp`
   3. `FullDom-Q120-LPComp` (loads `q120_only.pkl` EXCLUSIVELY!)
   4. `NearestContext-LPComp` (loads `nn120_archive.pkl` EXCLUSIVELY — equal 120-task archive!)
   5. `Rstar-Cut-Only` (`YA-Cut-Only`, `BinaryAggregateCutDomain(YA, monotone_nearest_union)`)
   6. `Monolithic-Static-RstarQ` (`Monolithic-Static-YA-Q60`, `24s` learn + protected `6s B_0`)
   7. `EpochMatched-Static-RstarQ` (`EpochMatched-Static-YA-Q60`, `0-4/4-12/12-24s` + `6s B_0`)
   8. `Dynamic-RstarQ` (`Dynamic-YA-Q60`, frozen scorer + online `Q_t` + monotone `q_t` + `RegionBoundLedger` + `6s B_0`)
   9. `CutGen-Portfolio` (`CutGen-Portfolio-YA-Q60`, `12s Cut + 12s Gen+LPComp` + `6s B_0`)
   10. `Y-Cut-Only-Baseline` (`BinaryAggregateCutDomain(Y, monotone_nearest_union)`)
   - Every generative arm instantiates its OWN independent `ExogenousInnovationGeneratorStream`
     keyed by shared exogenous innovation seeds (ZERO cross-arm unbilled proposal cache reuse).
   - Stage-2 saves separate `bundle_60_60.pkl` (strictly `train[:60] + cal[:60]`), `q120_only.pkl`
     (`all_120` `L2NeuralCFM` ONLY), and `nn120_archive.pkl` (`all_120` retrieval index ONLY).
   - Stage-3 enforces strict per-arm loader isolation: `bundle_60_60.pkl` NEVER contains `Q120`,
     and `q120_only.pkl` is loaded ONLY when executing `FullDom-Q120-LPComp`.
3. Explicit `is_exchangeable_id` Validity Contract:
   - Only `slice_kind in ("ID", "ID_primary", "ID_mixed")` defaults to `is_exchangeable_id = True`.
   - `"Spatial_OOD"`, `"OOD_demand_1p25x"`, and any unknown slice strictly evaluate to `False`.
   - Spatial OOD marks ID conformal `T_{stat,2%}` and `N_BE_stat` as `"not_applicable"` while
     continuing to report `T_K_2pct`, feasibility, `B_0` protection, and `T_global_2pct`,
     always with frozen `r_cut = 0.01`, `r_target = 0.02`.
4. `budget_contract_failed` Gate:
   - Preserves any failure record and full observed wall cost, sets `valid_30s_service_result = False`
     (NEVER silently drops or reruns), and fails aggregation health gates if violated.
5. Exact Frozen Primary Hypothesis Test (GPT-6 Pro §3.4 — Slash Choice Removed):
   - Exact one-sided Welch-Satterthwaite paired studentized t-test ONLY for primary p-values
     (`D_{fi}^{(b)}`, `Delta_b`, `v_f = s_f^2 / (4 n_f)`, `T_b`, `nu`, `p_b = 1 - F_{t_nu}(T_b)`),
     IUT (`p_1, p_2, p_3`), Holm step-down at `alpha = 0.05`, plus `>= 10%` pooled capped-mean
     practical threshold. Stratified target-level bootstrap is strictly secondary robustness CI ONLY.
6. Staged Cluster CLI + Zero-Compute 11,520-Key Dry-Run + Local 6-Fac 10-Arm `--smoke`:
   - `stage1-archive-shard`, `stage1-target-ref-shard`, `stage2-fit-cal`, `stage3-eval-shard`,
     `aggregate`, `--write-launch-binding` (`write-launch-binding`), and `--smoke` (`smoke`).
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
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from scipy import stats as scipy_stats
import torch

torch.set_num_threads(1)

from experiments.phase1b_tracka_manifest_spec import (
    PHASE1B_HARD_CORE_HOUR_CAP,
    PHASE1B_REF_TIME_LIMIT_SEC,
    verify_phase1b_manifest_disjointness,
)
from experiments.run_phase1a_tracka_cluster import (
    ALLOWED_CLUSTER_NODES,
    EXCHANGEABLE_ID_SLICE_IDS,
    MAX_WORKERS_PER_NODE,
    _cost_to_dict,
    _deterministic_seed,
    _file_sha256,
    _peak_rss_mb,
    _truth_record_from_dict,
    _truth_record_to_dict,
    json_safe_float,
    parse_safe_float,
    resolve_is_exchangeable_id,
    resolve_source_commit,
    sanitize_json,
    write_json_atomic,
)
from experiments.run_round5_y_yp_ya_screen import calibrate_common_pool_y_yp_ya
from src.benchmarks.track_a_2sp_cflp import (
    TrackACFLPInstance,
    build_structured_context,
    check_first_stage_residuals,
)
from src.benchmarks.track_a_phase1a_adapter import (
    exact_vector_hash,
    freeze_binary_aggregate_scales_on_train_fold,
    instantiate_phase1a_instance,
    solve_fixed_y_lp_completion,
    solve_milp_with_discovery,
)
from src.core.config import collect_runtime_metadata, make_rng
from src.core.interfaces import CostBreakdown, StructuredContext, TruthRecord, ValidityKind
from src.rendezvous.tracka_dynamic_protocol import (
    FROZEN_EPOCH_LP_QUOTAS,
    FROZEN_EPOCH_UNFILTERED_PROBES,
    FROZEN_EPOCH_WINDOWS,
    FROZEN_MIP_REL_GAP,
    FROZEN_R_CUT,
    FROZEN_R_TARGET,
    LEARNING_CAP_SEC,
    PROTECTED_B0_SEC,
    SPATIAL_OOD_N_REGIONS,
    TOTAL_HORIZON_SEC,
    DynamicProtocolConfig,
    ExogenousInnovationGeneratorStream,
    FrozenScorerSpec,
    _censor_rel_time,
    _clone_generator_for_arm,
    _det_seed,
    _domain_is_effectively_full,
    _is_available_within_deadline,
    _merge_incumbent_events,
    _mono_to_arm_rel,
    apply_spatial_redistribution_ood,
    compute_generator_state_hash,
    evaluate_ex_post_discovery,
    run_cut_gen_portfolio_arm,
    run_dynamic_rq_arm,
    run_epoch_matched_static_rq_arm,
    run_monolithic_static_rq_arm,
    run_nearest_context_lpcomp_arm,
    select_spatial_ood_region,
)
from src.stalactite.explicit_cuts import FullDomainCut, compute_domain_signature_hash
from src.stalactite.monotone_relaxation import MonotoneRegionTracker
from src.stalagmite.l1_parametric_law import L1ParametricLaw
from src.stalagmite.l2_neural_cfm import L2NeuralCFM

# ---------------------------------------------------------------------------
# Frozen Historic Manifest Constants & Core Tracked Modules (Round-6 R5-3)
# ---------------------------------------------------------------------------

HISTORIC_MANIFEST_PATH: Path = REPO_ROOT / "experiments" / "phase1b_tracka_frozen_manifest.json"
DEFAULT_LAUNCH_BINDING_PATH: Path = REPO_ROOT / "experiments" / "phase1b_tracka_launch_binding.json"
DEFAULT_WORK_DIR: str = "/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster/phase1b_tracka_v1"

EXPECTED_HISTORIC_MANIFEST_FILE_SHA256: str = (
    "c49674814f8ad2e92b50853395a8c69ca39b4f9da96a24ea83158d44514348f5"
)
EXPECTED_HISTORIC_MANIFEST_CONTENT_SHA256: str = (
    "3099742f03a57b91e173b2ccaf549b50599cfe582874fc1cf15227c229723b7b"
)
LAUNCH_BINDING_MAX_BYTES: int = 100_000

PHASE1B_CORE_MODULE_REL_PATHS: Tuple[str, ...] = (
    "src/stalactite/explicit_cuts.py",
    "src/stalactite/calibration.py",
    "src/stalactite/monotone_relaxation.py",
    "src/benchmarks/track_a_2sp_cflp.py",
    "src/benchmarks/track_a_phase1a_adapter.py",
    "src/rendezvous/tracka_dynamic_protocol.py",
    "experiments/run_phase1b_tracka_cluster.py",
    "experiments/dispatch_phase1b_tracka.py",
    "src/stalagmite/l1_parametric_law.py",
    "src/stalagmite/l2_neural_cfm.py",
    "experiments/phase1b_tracka_manifest_spec.py",
    "experiments/run_phase1a_tracka_cluster.py",
)

# Canonical manifest arm IDs (exact match to phase1b_tracka_frozen_manifest.json)
CANONICAL_ARM_ORDER: Tuple[str, ...] = (
    "Online-Cold",
    "FullDom-Q60-LPComp",
    "FullDom-Q120-LPComp",
    "NearestContext-LPComp",
    "Rstar-Cut-Only",
    "Monolithic-Static-RstarQ",
    "EpochMatched-Static-RstarQ",
    "Dynamic-RstarQ",
    "CutGen-Portfolio",
    "Y-Cut-Only-Baseline",
)

# Concrete YA-resolved labels <-> canonical manifest arm IDs
ARM_RESOLVED_YA_LABELS: Dict[str, str] = {
    "Online-Cold": "Online-Cold",
    "FullDom-Q60-LPComp": "FullDom-Q60-LPComp",
    "FullDom-Q120-LPComp": "FullDom-Q120-LPComp",
    "NearestContext-LPComp": "NearestContext-LPComp",
    "Rstar-Cut-Only": "YA-Cut-Only",
    "Monolithic-Static-RstarQ": "Monolithic-Static-YA-Q60",
    "EpochMatched-Static-RstarQ": "EpochMatched-Static-YA-Q60",
    "Dynamic-RstarQ": "Dynamic-YA-Q60",
    "CutGen-Portfolio": "CutGen-Portfolio-YA-Q60",
    "Y-Cut-Only-Baseline": "Y-Cut-Only-Baseline",
}

ARM_ALIAS_TO_CANONICAL: Dict[str, str] = {
    **{cid: cid for cid in CANONICAL_ARM_ORDER},
    **{alias: cid for cid, alias in ARM_RESOLVED_YA_LABELS.items()},
}

PHASE1B_SLICE_KINDS: Tuple[str, ...] = ("ID", "Spatial_OOD")
ARM_ORDER_SEED_SALT: str = "bmp_p1b_arm_order_v1"
PRIMARY_HOLM_ALPHA: float = 0.05
PRIMARY_PRACTICAL_REL_THRESHOLD: float = 0.10


def resolve_canonical_arm_id(arm_name: str) -> str:
    """Resolve either a manifest arm_id or concrete YA label to the canonical manifest arm_id."""
    key = str(arm_name)
    if key not in ARM_ALIAS_TO_CANONICAL:
        raise KeyError(
            f"Unknown Phase 1B arm {arm_name!r}; expected one of {sorted(ARM_ALIAS_TO_CANONICAL)}"
        )
    return ARM_ALIAS_TO_CANONICAL[key]


def _reject_rfc8259_const(const: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant encountered: {const!r}")


def _strict_load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_rfc8259_const)


# ---------------------------------------------------------------------------
# 1. Immutable Historic Manifest Verification (NEVER modifies 5A JSON!)
# ---------------------------------------------------------------------------


def load_and_verify_historic_manifest(
    manifest_path: Path = HISTORIC_MANIFEST_PATH,
) -> Dict[str, Any]:
    """Load `phase1b_tracka_frozen_manifest.json` READ-ONLY and verify every cryptographic invariant.

    Checks:
    - Strict RFC-8259 JSON parsing (zero NaN / Infinity tokens)
    - Exact file SHA-256 == `c49674814f8ad2e92b50853395a8c69ca39b4f9da96a24ea83158d44514348f5`
    - Recomputed canonical `manifest_content_sha256` == `3099742f03a57b91e173b2ccaf549b50599cfe582874fc1cf15227c229723b7b`
    - 1,104 unique fresh seeds (`960` archive + `144` ID base), `144` paired Spatial OOD targets,
      `0` overlap against Pilot-48, Sweep-18, Phase 1A v1, Round 4 YA, and local smoke seeds
    - Locked `R_star = "YA"` and `10` active arms matching `CANONICAL_ARM_ORDER`
    """
    mpath = Path(manifest_path).resolve()
    if not mpath.exists():
        raise FileNotFoundError(f"Historic Phase 1B manifest not found: {mpath}")

    file_bytes = mpath.read_bytes()
    file_sha256 = hashlib.sha256(file_bytes).hexdigest()
    if file_sha256 != EXPECTED_HISTORIC_MANIFEST_FILE_SHA256:
        raise AssertionError(
            f"Historic manifest file SHA-256 mismatch! got={file_sha256}, "
            f"expected={EXPECTED_HISTORIC_MANIFEST_FILE_SHA256}"
        )

    manifest = json.loads(file_bytes.decode("utf-8"), parse_constant=_reject_rfc8259_const)
    body = {k: v for k, v in manifest.items() if k != "provenance"}
    canonical_body = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    recomputed_content_sha256 = hashlib.sha256(canonical_body.encode("utf-8")).hexdigest()
    stored_content_sha256 = str(manifest.get("provenance", {}).get("manifest_content_sha256", ""))

    if stored_content_sha256 != EXPECTED_HISTORIC_MANIFEST_CONTENT_SHA256:
        raise AssertionError(
            f"Stored manifest_content_sha256 mismatch! got={stored_content_sha256}, "
            f"expected={EXPECTED_HISTORIC_MANIFEST_CONTENT_SHA256}"
        )
    if recomputed_content_sha256 != EXPECTED_HISTORIC_MANIFEST_CONTENT_SHA256:
        raise AssertionError(
            f"Recomputed manifest_content_sha256 mismatch! got={recomputed_content_sha256}, "
            f"expected={EXPECTED_HISTORIC_MANIFEST_CONTENT_SHA256}"
        )

    disjoint_audit = verify_phase1b_manifest_disjointness(manifest)
    if not disjoint_audit["all_disjoint_ok"]:
        raise AssertionError(f"Manifest seed disjointness check failed: {disjoint_audit}")
    if disjoint_audit["n_unique_fresh_seeds"] != 1104:
        raise AssertionError(
            f"Expected 1104 unique fresh seeds, got {disjoint_audit['n_unique_fresh_seeds']}"
        )
    if disjoint_audit["n_archive_seeds"] != 960 or disjoint_audit["n_id_targets"] != 144:
        raise AssertionError(f"Unexpected seed counts: {disjoint_audit}")

    r_star = str(manifest.get("r_star_lock", {}).get("r_star_geometry", ""))
    if r_star != "YA":
        raise AssertionError(f"Expected locked R_star == 'YA', got {r_star!r}")

    active_arms = [
        str(a["arm_id"]) for a in manifest.get("arms_spec", []) if a.get("active_in_schedule", True)
    ]
    if tuple(active_arms) != CANONICAL_ARM_ORDER:
        raise AssertionError(
            f"Manifest active arm order mismatch: got={active_arms}, expected={list(CANONICAL_ARM_ORDER)}"
        )

    return {
        "manifest": manifest,
        "manifest_path": str(mpath),
        "manifest_file_bytes": len(file_bytes),
        "manifest_file_sha256": file_sha256,
        "manifest_content_sha256": recomputed_content_sha256,
        "disjointness_audit": disjoint_audit,
        "r_star_geometry": r_star,
        "active_arm_ids": active_arms,
    }


def build_smoke_manifest() -> Dict[str, Any]:
    """Build a compact 6-facility 10-arm smoke manifest mirroring the full Phase 1B schema.

    Uses dedicated high-range smoke seeds (`20399000..`) completely disjoint from all real cohorts.
    `2` regimes × `1` archive (`4` train + `4` cal) × `2` base targets × `2` slices × `10` arms
    = `40` arm-runs in `4` target blocks so a full 10-arm end-to-end pipeline runs locally in seconds.
    """
    regimes_out: Dict[str, Any] = {}
    for r_idx, (rid, prefix, exp_cap, lam_e, base_seed) in enumerate(
        (
            ("F_primary", "p1b_smk_prim", 0.20, 1.0, 20399000),
            ("F_mixed", "p1b_smk_mix", 0.40, 2.5, 20399500),
        )
    ):
        train_items = [[f"{prefix}_a0_trn_{k:02d}", base_seed + k] for k in range(4)]
        cal_items = [[f"{prefix}_a0_cal_{k:02d}", base_seed + 100 + k] for k in range(4)]
        id_targets = []
        ood_targets = []
        for t_idx in range(2):
            tid = f"{prefix}_id_{t_idx:03d}"
            tseed = base_seed + 200 + t_idx
            g = select_spatial_ood_region(tid, n_regions=3)
            id_targets.append([tid, tseed])
            ood_targets.append([f"{prefix}_ood_{t_idx:03d}", tid, tseed, int(g)])
        regimes_out[rid] = {
            "regime_id": rid,
            "description": f"Smoke 6-facility {rid}",
            "instance_params": {
                "n_fac": 6,
                "n_cust": 12,
                "n_scen": 4,
                "n_regions": 3,
                "gamma": 1.35,
                "lambda_F": 2.5,
                "xi": 0.03,
                "expansion_cap_ratio": float(exp_cap),
                "lambda_E": float(lam_e),
            },
            "n_outer_archives": 1,
            "m_src_per_archive": 8,
            "n_id_targets": 2,
            "n_ood_targets": 2,
            "archives": [
                {
                    "archive_index": 0,
                    "archive_id": f"{rid}_arch_0",
                    "m_src": 8,
                    "n_train": 4,
                    "n_cal": 4,
                    "train_items": train_items,
                    "cal_items": cal_items,
                }
            ],
            "id_targets": id_targets,
            "ood_targets": ood_targets,
        }

    # Reuse exact 10-arm spec from frozen manifest
    from experiments.phase1b_tracka_manifest_spec import build_phase1b_arms_spec

    arms_spec = build_phase1b_arms_spec("YA")
    body = {
        "manifest_version": "phase1b_tracka_smoke_v1",
        "r_star_lock": {"r_star_geometry": "YA", "lock_status": "smoke_locked_YA"},
        "arms_spec": arms_spec,
        "n_arms_max": 10,
        "n_arms_active": 10,
        "regimes": regimes_out,
    }
    csha = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    return {
        "provenance": {"manifest_content_sha256": csha, "smoke": True},
        **body,
    }


# ---------------------------------------------------------------------------
# 2. Zero-Compute 11,520-Key Dry-Run Enumerator & Deterministic Arm Ordering
# ---------------------------------------------------------------------------


def randomized_arm_order_for_block(
    *,
    manifest_content_sha256: str,
    regime_id: str,
    archive_id: str,
    target_id: str,
    slice_kind: str,
    arm_ids: Sequence[str] = CANONICAL_ARM_ORDER,
) -> Tuple[int, List[str]]:
    """Deterministically randomize execution order of ALL 10 arms INCLUDING Online-Cold per block."""
    arms_list = [str(a) for a in arm_ids]
    key_str = (
        f"{ARM_ORDER_SEED_SALT}|{manifest_content_sha256}|"
        f"{regime_id}|{archive_id}|{target_id}|{slice_kind}"
    )
    digest = hashlib.sha256(key_str.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(arms_list)).tolist()
    ordered = [arms_list[i] for i in perm]
    return seed, ordered


def arm_run_key(
    regime_id: str,
    archive_id: str,
    target_id: str,
    slice_kind: str,
    arm_id: str,
) -> str:
    return f"{regime_id}|{archive_id}|{target_id}|{slice_kind}|{arm_id}"


def arm_run_rel_output_path(
    regime_id: str,
    archive_id: str,
    target_id: str,
    slice_kind: str,
    arm_id: str,
) -> str:
    return f"stage3_arm_runs/{regime_id}/{archive_id}/{slice_kind}/{target_id}/{arm_id}.json"


def target_block_rel_receipt_path(
    regime_id: str,
    archive_id: str,
    target_id: str,
    slice_kind: str,
) -> str:
    return f"stage3_blocks/{regime_id}/{archive_id}/{slice_kind}/{target_id}/block_receipt.json"


def enumerate_phase1b_execution_plan(
    manifest: Dict[str, Any],
    *,
    expect_full_confirmation: bool = True,
) -> Dict[str, Any]:
    """Zero-compute enumerator for ALL Stage-1, Stage-2, and Stage-3 (11,520) Phase 1B items.

    Verifies:
    - Exact `2 × 4 × 72 × 2 × 10 = 11,520` unique arm-run keys (when `expect_full_confirmation=True`)
    - Exact `1,152` target blocks with deterministic SHA-256 randomized 10-arm execution orders
      INCLUDING `Online-Cold`
    - Exact `11,520` unique non-colliding output paths (`0` duplicates, `0` missing, `0` collisions)
    - Exact `960` Stage-1 archive items, `288` Stage-1 target ref items (`144` ID + `144` OOD),
      and `8` Stage-2 archive fit/cal items
    """
    m_content_sha = str(manifest.get("provenance", {}).get("manifest_content_sha256", ""))
    if not m_content_sha:
        raise ValueError("Manifest missing provenance.manifest_content_sha256")

    active_arms = [
        str(a["arm_id"]) for a in manifest.get("arms_spec", []) if a.get("active_in_schedule", True)
    ]
    if tuple(active_arms) != CANONICAL_ARM_ORDER:
        raise AssertionError(
            f"Expected canonical 10 arms {list(CANONICAL_ARM_ORDER)}, got {active_arms}"
        )

    regimes = manifest["regimes"]
    regime_ids = [rid for rid in ("F_primary", "F_mixed") if rid in regimes]
    if len(regime_ids) != len(regimes):
        raise AssertionError(f"Unexpected regime keys: {sorted(regimes.keys())}")

    stage1_archive_items: List[Dict[str, Any]] = []
    stage1_target_ref_items: List[Dict[str, Any]] = []
    stage2_archive_items: List[Dict[str, Any]] = []
    target_blocks: List[Dict[str, Any]] = []
    arm_run_entries: List[Dict[str, Any]] = []

    s1_arch_idx = 0
    s1_tgt_idx = 0
    s2_idx = 0
    block_idx = 0
    online_cold_pos_hist: Dict[str, int] = {str(p): 0 for p in range(len(active_arms))}

    for rid in regime_ids:
        rdata = regimes[rid]
        ip = dict(rdata["instance_params"])

        # Stage-1 archive items & Stage-2 archive items
        for arch in rdata["archives"]:
            aid = str(arch["archive_id"])
            train_rows = []
            for local_k, (iid, seed) in enumerate(arch["train_items"]):
                rel_p = f"stage1_archive/{rid}/{aid}/train/{iid}.json"
                row = {
                    "item_index": s1_arch_idx,
                    "regime_id": rid,
                    "archive_id": aid,
                    "archive_index": int(arch["archive_index"]),
                    "split": "train",
                    "local_index": int(local_k),
                    "instance_id": str(iid),
                    "seed": int(seed),
                    "instance_params": ip,
                    "rel_output_path": rel_p,
                }
                stage1_archive_items.append(row)
                train_rows.append(row)
                s1_arch_idx += 1

            cal_rows = []
            for local_k, (iid, seed) in enumerate(arch["cal_items"]):
                rel_p = f"stage1_archive/{rid}/{aid}/cal/{iid}.json"
                row = {
                    "item_index": s1_arch_idx,
                    "regime_id": rid,
                    "archive_id": aid,
                    "archive_index": int(arch["archive_index"]),
                    "split": "cal",
                    "local_index": int(local_k),
                    "instance_id": str(iid),
                    "seed": int(seed),
                    "instance_params": ip,
                    "rel_output_path": rel_p,
                }
                stage1_archive_items.append(row)
                cal_rows.append(row)
                s1_arch_idx += 1

            stage2_archive_items.append(
                {
                    "stage2_index": s2_idx,
                    "regime_id": rid,
                    "archive_id": aid,
                    "archive_index": int(arch["archive_index"]),
                    "n_train": len(train_rows),
                    "n_cal": len(cal_rows),
                    "train_items": train_rows,
                    "cal_items": cal_rows,
                    "instance_params": ip,
                    "rel_model_dir": f"stage2_models/{aid}",
                    "rel_bundle_60_60_path": f"stage2_models/{aid}/bundle_60_60.pkl",
                    "rel_q120_only_path": f"stage2_models/{aid}/q120_only.pkl",
                    "rel_nn120_archive_path": f"stage2_models/{aid}/nn120_archive.pkl",
                    "rel_receipt_path": f"stage2_models/{aid}/stage2_receipt.json",
                }
            )
            s2_idx += 1

        # Stage-1 target reference items (ID + paired Spatial_OOD)
        id_target_specs: List[Dict[str, Any]] = []
        for t_idx, (tid, seed) in enumerate(rdata["id_targets"]):
            trow = {
                "target_ref_index": s1_tgt_idx,
                "regime_id": rid,
                "base_target_index": int(t_idx),
                "target_id": str(tid),
                "paired_id_target_id": str(tid),
                "slice_kind": "ID",
                "is_exchangeable_id": resolve_is_exchangeable_id("ID"),
                "seed": int(seed),
                "ood_region_g": None,
                "instance_params": ip,
                "rel_output_path": f"stage1_target_refs/{rid}/ID/{tid}.json",
            }
            stage1_target_ref_items.append(trow)
            id_target_specs.append(trow)
            s1_tgt_idx += 1

        ood_target_specs: List[Dict[str, Any]] = []
        for t_idx, (ood_tid, pair_id, base_seed, ood_g) in enumerate(rdata["ood_targets"]):
            trow = {
                "target_ref_index": s1_tgt_idx,
                "regime_id": rid,
                "base_target_index": int(t_idx),
                "target_id": str(ood_tid),
                "paired_id_target_id": str(pair_id),
                "slice_kind": "Spatial_OOD",
                "is_exchangeable_id": resolve_is_exchangeable_id("Spatial_OOD"),
                "seed": int(base_seed),
                "ood_region_g": int(ood_g),
                "instance_params": ip,
                "rel_output_path": f"stage1_target_refs/{rid}/Spatial_OOD/{ood_tid}.json",
            }
            stage1_target_ref_items.append(trow)
            ood_target_specs.append(trow)
            s1_tgt_idx += 1

        # Stage-3 target blocks & 10-arm execution keys:
        # regime x archive x base_target x slice_kind (ID, Spatial_OOD) x 10 arms
        for arch in rdata["archives"]:
            aid = str(arch["archive_id"])
            for slice_specs in (id_target_specs, ood_target_specs):
                for tspec in slice_specs:
                    tid = str(tspec["target_id"])
                    sk = str(tspec["slice_kind"])
                    bseed, ordered_arms = randomized_arm_order_for_block(
                        manifest_content_sha256=m_content_sha,
                        regime_id=rid,
                        archive_id=aid,
                        target_id=tid,
                        slice_kind=sk,
                        arm_ids=active_arms,
                    )
                    if "Online-Cold" not in ordered_arms or len(ordered_arms) != 10:
                        raise AssertionError(
                            f"Invalid arm order for block {rid}/{aid}/{sk}/{tid}: {ordered_arms}"
                        )
                    cold_pos = ordered_arms.index("Online-Cold")
                    online_cold_pos_hist[str(cold_pos)] += 1

                    block_entry = {
                        "block_index": block_idx,
                        "regime_id": rid,
                        "archive_id": aid,
                        "archive_index": int(arch["archive_index"]),
                        "base_target_index": int(tspec["base_target_index"]),
                        "target_id": tid,
                        "paired_id_target_id": str(tspec["paired_id_target_id"]),
                        "slice_kind": sk,
                        "is_exchangeable_id": bool(tspec["is_exchangeable_id"]),
                        "seed": int(tspec["seed"]),
                        "ood_region_g": tspec["ood_region_g"],
                        "target_ref_rel_path": str(tspec["rel_output_path"]),
                        "instance_params": ip,
                        "order_seed": int(bseed),
                        "arm_order": ordered_arms,
                        "online_cold_position": int(cold_pos),
                        "rel_block_receipt_path": target_block_rel_receipt_path(rid, aid, tid, sk),
                    }
                    target_blocks.append(block_entry)

                    for pos_idx, aid_arm in enumerate(ordered_arms):
                        k_str = arm_run_key(rid, aid, tid, sk, aid_arm)
                        out_p = arm_run_rel_output_path(rid, aid, tid, sk, aid_arm)
                        arm_run_entries.append(
                            {
                                "key": k_str,
                                "block_index": block_idx,
                                "execution_position": int(pos_idx),
                                "regime_id": rid,
                                "archive_id": aid,
                                "target_id": tid,
                                "paired_id_target_id": str(tspec["paired_id_target_id"]),
                                "slice_kind": sk,
                                "is_exchangeable_id": bool(tspec["is_exchangeable_id"]),
                                "arm_id": aid_arm,
                                "resolved_ya_label": ARM_RESOLVED_YA_LABELS[aid_arm],
                                "rel_output_path": out_p,
                            }
                        )
                    block_idx += 1

    # Strict zero-collision, zero-duplicate, zero-missing assertions!
    keys = [e["key"] for e in arm_run_entries]
    paths = [e["rel_output_path"] for e in arm_run_entries]
    block_paths = [b["rel_block_receipt_path"] for b in target_blocks]
    s1_arch_paths = [x["rel_output_path"] for x in stage1_archive_items]
    s1_tgt_paths = [x["rel_output_path"] for x in stage1_target_ref_items]

    n_unique_keys = len(set(keys))
    n_unique_paths = len(set(paths))
    n_dup_keys = len(keys) - n_unique_keys
    n_path_collisions = len(paths) - n_unique_paths

    if n_dup_keys != 0:
        raise AssertionError(f"Duplicate arm-run keys detected: {n_dup_keys}")
    if n_path_collisions != 0:
        raise AssertionError(f"Output path collisions detected: {n_path_collisions}")
    if len(set(block_paths)) != len(block_paths):
        raise AssertionError("Duplicate Stage-3 block receipt paths detected!")
    if len(set(s1_arch_paths)) != len(s1_arch_paths):
        raise AssertionError("Duplicate Stage-1 archive output paths detected!")
    if len(set(s1_tgt_paths)) != len(s1_tgt_paths):
        raise AssertionError("Duplicate Stage-1 target ref output paths detected!")

    expected_total = len(target_blocks) * len(active_arms)
    n_missing = max(0, expected_total - len(arm_run_entries))
    if n_missing != 0:
        raise AssertionError(f"Missing arm-run keys: {n_missing}")

    if expect_full_confirmation:
        if len(stage1_archive_items) != 960:
            raise AssertionError(f"Expected 960 Stage-1 archive items, got {len(stage1_archive_items)}")
        if len(stage1_target_ref_items) != 288:
            raise AssertionError(f"Expected 288 Stage-1 target refs, got {len(stage1_target_ref_items)}")
        if len(stage2_archive_items) != 8:
            raise AssertionError(f"Expected 8 Stage-2 archives, got {len(stage2_archive_items)}")
        if len(target_blocks) != 1152:
            raise AssertionError(f"Expected 1,152 target blocks, got {len(target_blocks)}")
        if len(arm_run_entries) != 11520 or n_unique_keys != 11520 or n_unique_paths != 11520:
            raise AssertionError(
                f"Expected exact 11,520 unique keys & paths, got keys={n_unique_keys}, paths={n_unique_paths}"
            )
        if any(v == 0 for v in online_cold_pos_hist.values()):
            raise AssertionError(
                f"Online-Cold was not randomized across all 10 positions: {online_cold_pos_hist}"
            )

    # Canonical SHA-256 digests over all enumerated keys and the full execution plan
    canonical_keys_payload = "\n".join(sorted(keys)).encode("utf-8")
    canonical_keys_sha256 = hashlib.sha256(canonical_keys_payload).hexdigest()

    canonical_plan_lines = [
        f"{e['block_index']:04d}|{e['execution_position']}|{e['key']}|{e['rel_output_path']}"
        for e in arm_run_entries
    ]
    canonical_plan_sha256 = hashlib.sha256("\n".join(canonical_plan_lines).encode("utf-8")).hexdigest()

    return {
        "manifest_content_sha256": m_content_sha,
        "stage1_archive_items": stage1_archive_items,
        "stage1_target_ref_items": stage1_target_ref_items,
        "stage2_archive_items": stage2_archive_items,
        "target_blocks": target_blocks,
        "arm_run_entries": arm_run_entries,
        "summary": {
            "n_regimes": len(regime_ids),
            "n_archives_total": len(stage2_archive_items),
            "n_stage1_archive_items": len(stage1_archive_items),
            "n_stage1_target_ref_items": len(stage1_target_ref_items),
            "n_stage2_archive_items": len(stage2_archive_items),
            "n_target_blocks": len(target_blocks),
            "n_arms_active": len(active_arms),
            "n_arm_run_keys_total": len(arm_run_entries),
            "n_unique_arm_run_keys": n_unique_keys,
            "n_unique_output_paths": n_unique_paths,
            "n_duplicate_keys": n_dup_keys,
            "n_missing_keys": n_missing,
            "n_path_collisions": n_path_collisions,
            "key_schema": "regime_id|archive_id|target_id|slice_kind|arm_id",
            "output_path_schema": "stage3_arm_runs/{regime_id}/{archive_id}/{slice_kind}/{target_id}/{arm_id}.json",
            "canonical_11520_keys_sha256": canonical_keys_sha256,
            "canonical_11520_plan_sha256": canonical_plan_sha256,
            "online_cold_randomized_in_all_blocks": True,
            "online_cold_position_histogram": online_cold_pos_hist,
        },
    }


# ---------------------------------------------------------------------------
# 3. Instance Construction & Stage-2 Strictly Isolated Artifact Loaders
# ---------------------------------------------------------------------------


def instantiate_phase1b_instance(
    *,
    instance_id: str,
    seed: int,
    instance_params: Mapping[str, Any],
    slice_kind: str = "ID",
    paired_id_target_id: Optional[str] = None,
    expected_ood_region_g: Optional[int] = None,
) -> TrackACFLPInstance:
    """Instantiate an exact Track A Phase 1B ID/archive or Spatial-OOD instance."""
    sp = {
        "instance_id": str(paired_id_target_id if slice_kind == "Spatial_OOD" and paired_id_target_id else instance_id),
        "seed": int(seed),
        "gamma": float(instance_params["gamma"]),
        "lambda_F": float(instance_params["lambda_F"]),
        "xi": float(instance_params["xi"]),
        "expansion_cap_ratio": float(instance_params["expansion_cap_ratio"]),
        "lambda_E": float(instance_params["lambda_E"]),
        "demand_multiplier": 1.0,
        "n_fac": int(instance_params["n_fac"]),
        "n_cust": int(instance_params["n_cust"]),
        "n_scen": int(instance_params["n_scen"]),
        "n_regions": int(instance_params["n_regions"]),
    }
    base_inst = instantiate_phase1a_instance(sp)
    if str(slice_kind) == "Spatial_OOD":
        src_tid = str(paired_id_target_id or instance_id)
        ood_inst = apply_spatial_redistribution_ood(
            base_inst,
            target_id=src_tid,
            n_regions=int(instance_params["n_regions"]),
            override_instance_id=str(instance_id),
        )
        if expected_ood_region_g is not None:
            got_g = int(ood_inst.metadata["ood_region_g"])
            if got_g != int(expected_ood_region_g):
                raise AssertionError(
                    f"Spatial OOD region mismatch on {instance_id}: got {got_g} != expected {expected_ood_region_g}"
                )
        return ood_inst
    return base_inst


def load_stage2_artifact_for_arm(
    work_dir: Path,
    archive_id: str,
    arm_id: str,
) -> Tuple[str, Optional[str], Dict[str, Any]]:
    """Enforce programmatic Q120 & archive-subset isolation when loading Stage-2 artifacts.

    - `Online-Cold` -> loads NOTHING (`"none"`).
    - `FullDom-Q120-LPComp` -> loads ONLY `q120_only.pkl` (STRICTLY isolated!).
    - `NearestContext-LPComp` -> loads ONLY `nn120_archive.pkl` (STRICTLY isolated!).
    - All 7 `60/60` arms -> load ONLY `bundle_60_60.pkl` and assert ZERO `Q120` leakage!
    """
    canon_arm = resolve_canonical_arm_id(arm_id)
    model_dir = Path(work_dir) / "stage2_models" / str(archive_id)

    if canon_arm == "Online-Cold":
        return "none", None, {}

    if canon_arm == "FullDom-Q120-LPComp":
        p = model_dir / "q120_only.pkl"
        if not p.exists():
            raise FileNotFoundError(f"Missing isolated Q120 artifact: {p}")
        sha = _file_sha256(p)
        with p.open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, dict) or obj.get("artifact_kind") != "q120_only":
            raise RuntimeError(f"Invalid q120_only.pkl artifact kind at {p}")
        if "q120_model" not in obj or obj.get("isolated_from_bundle_60_60") is not True:
            raise RuntimeError(f"Broken Q120 isolation metadata in {p}")
        return "q120_only.pkl", sha, obj

    if canon_arm == "NearestContext-LPComp":
        p = model_dir / "nn120_archive.pkl"
        if not p.exists():
            raise FileNotFoundError(f"Missing isolated NN120 archive artifact: {p}")
        sha = _file_sha256(p)
        with p.open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, dict) or obj.get("artifact_kind") != "nn120_archive":
            raise RuntimeError(f"Invalid nn120_archive.pkl artifact kind at {p}")
        if "q120_model" in obj or "l1_model" in obj:
            raise RuntimeError(f"Unexpected neural/scorer payload in {p}")
        return "nn120_archive.pkl", sha, obj

    # Strictly 60/60 calibrated & matched-train arms: load ONLY bundle_60_60.pkl!
    p = model_dir / "bundle_60_60.pkl"
    if not p.exists():
        raise FileNotFoundError(f"Missing 60/60 bundle artifact: {p}")
    sha = _file_sha256(p)
    with p.open("rb") as fh:
        obj = pickle.load(fh)
    if not isinstance(obj, dict) or obj.get("artifact_kind") != "bundle_60_60":
        raise RuntimeError(f"Invalid bundle_60_60.pkl artifact kind at {p}")
    if obj.get("contains_q120") is not False or "q120_model" in obj:
        raise RuntimeError(f"Q120 LEAKAGE DETECTED in {p} when loading arm {canon_arm}!")
    return "bundle_60_60.pkl", sha, obj


# ---------------------------------------------------------------------------
# 4. Individual Arm Implementations & Explicit 10-Arm Dispatch Table
# ---------------------------------------------------------------------------


def _protocol_config(smoke: bool) -> DynamicProtocolConfig:
    if smoke:
        return DynamicProtocolConfig(
            total_horizon_sec=4.5,
            learning_cap_sec=3.5,
            b0_budget_sec=1.0,
            epoch_windows=((0.0, 1.0), (1.0, 2.2), (2.2, 3.5)),
            epoch_lp_quotas=(4, 4, 4),
            epoch_unfiltered_probes=(2, 2, 2),
            max_rejection_draws_per_epoch=24,
            r_cut=FROZEN_R_CUT,
            r_target=FROZEN_R_TARGET,
            mip_rel_gap=FROZEN_MIP_REL_GAP,
            portfolio_cut_budget_sec=1.5,
            portfolio_gen_budget_sec=2.0,
            portfolio_gen_lp_quota=4,
            nn_lp_quota=4,
            teardown_buffer_sec=0.25,
        )
    return DynamicProtocolConfig()


def _run_arm_online_cold(
    *,
    inst: TrackACFLPInstance,
    ctx: StructuredContext,
    target_id: str,
    archive_id: str,
    base_seed: int,
    config: DynamicProtocolConfig,
) -> Dict[str, Any]:
    """Arm 1: Online-Cold — full-domain single-threaded HiGHS under unified 30s deadline."""
    _ = ctx
    torch.set_num_threads(1)
    t_arm0 = time.perf_counter()
    arm_deadline = t_arm0 + float(config.total_horizon_sec)
    seed = _det_seed("bmp_p1b_online_cold", inst.instance_id, archive_id, base_seed)

    rec, tel = solve_milp_with_discovery(
        inst,
        time_limit=float(config.total_horizon_sec),
        mip_rel_gap=float(config.mip_rel_gap),
        random_seed=seed,
        warmstart_x=None,
        cut_constraints=None,
        is_restricted_domain=False,
        r_cut=0.0,
        r_target=float(config.r_target),
        region_epoch=0,
        deadline_monotonic=arm_deadline,
    )
    obs_wall = time.perf_counter() - t_arm0
    primal_t_avail = tel.get("primal_t_available_monotonic")
    primal_ok = bool(
        rec.primal_solution is not None
        and math.isfinite(float(rec.primal_value))
        and tel.get("domain_subject_ok", False)
        and tel.get("primal_within_deadline", False)
        and _is_available_within_deadline(primal_t_avail, arm_deadline)
    )
    j_out = float(rec.primal_value) if primal_ok else math.inf
    sol_out = rec.primal_solution.copy() if (primal_ok and rec.primal_solution is not None) else None

    pre = float(tel["build_sec"]) + float(tel["warmstart_prep_sec"])
    events_rel: List[Tuple[float, float]] = []
    for ev_t, ev_u in tel.get("incumbent_events", []):
        rt = _censor_rel_time(pre + float(ev_t), config.total_horizon_sec)
        if math.isfinite(rt) and math.isfinite(float(ev_u)):
            events_rel.append((rt, float(ev_u)))

    t_g2 = _mono_to_arm_rel(
        tel.get("t_cert_global_2pct_monotonic"), t_arm0, arm_deadline, config.total_horizon_sec
    )
    delivered_g2 = bool(
        tel.get("delivered_global_2pct_within_deadline")
        and math.isfinite(t_g2)
        and primal_ok
        and _is_available_within_deadline(tel.get("dual_t_available_monotonic"), arm_deadline)
    )
    ledger = CostBreakdown(oracle_calls=1, subsolve_sec=float(tel["observed_wall_sec"]), wall_sec=obs_wall)
    full_sig = compute_domain_signature_hash(FullDomainCut(ctx))
    out_t_rel = _mono_to_arm_rel(primal_t_avail, t_arm0, arm_deadline, config.total_horizon_sec)

    return {
        "arm_name": "Online-Cold",
        "dynamic_enabled": False,
        "online_feedback_active": False,
        "target_id": str(target_id),
        "archive_id": str(archive_id),
        "domain_signature_hash": full_sig,
        "milp_status": str(rec.status),
        "total_milp_nodes": int(tel["mip_node_count"]),
        "observed_wall_sec": float(obs_wall),
        "total_horizon_sec": float(config.total_horizon_sec),
        "budget_contract_failed": False,
        "budget_contract_failure_reason": None,
        "valid_30s_service_result": True,
        "b0_reservation_ok": None,
        "b0_pathwise_protected": None,
        "J_out": j_out,
        "final_primal_value": j_out,
        "final_primal_solution": sol_out,
        "output_solution": sol_out,
        "output_solution_hash": exact_vector_hash(sol_out),
        "output_t_available_monotonic": primal_t_avail,
        "output_t_available_rel_sec": out_t_rel,
        "achieved_primal_U": float(tel["achieved_primal_U"]),
        "achieved_dual_L": float(tel["achieved_dual_L"]),
        "actual_gap": float(tel["actual_gap"]),
        "bound_scope": "global",
        "stat_cert_epoch": 0 if delivered_g2 else None,
        "stat_cert_bound_scope": "global" if delivered_g2 else None,
        "T_stat_2pct": float(t_g2),
        "delivered_stat_2pct": delivered_g2,
        "T_global_2pct": float(t_g2),
        "delivered_global_2pct": delivered_g2,
        "early_stop_stat_wall_sec": float(t_g2 if delivered_g2 else obs_wall),
        "incumbent_events": _merge_incumbent_events(events_rel),
        "cost_ledger": ledger,
    }


def _run_arm_fulldom_lpcomp(
    *,
    arm_id: str,
    inst: TrackACFLPInstance,
    ctx: StructuredContext,
    base_generator: Any,
    generator_source_subset: str,
    target_id: str,
    archive_id: str,
    base_seed: int,
    config: DynamicProtocolConfig,
    lp_quota: int = 16,
) -> Dict[str, Any]:
    """Arms 2 & 3: FullDom-{Q60,Q120}-LPComp with independent ExogenousInnovationGeneratorStream."""
    torch.set_num_threads(1)
    t_arm0 = time.perf_counter()
    arm_deadline = t_arm0 + float(config.total_horizon_sec)
    full_sig = compute_domain_signature_hash(FullDomainCut(ctx))

    # Strict independent generator clone & stream per arm (ZERO cross-arm cache reuse!)
    gen_model = _clone_generator_for_arm(base_generator, ctx.instance_id)
    stream = ExogenousInnovationGeneratorStream(
        gen_model, ctx, target_id=target_id, archive_id=archive_id
    )

    ledger = CostBreakdown()
    proposal_log: List[Dict[str, Any]] = []
    all_incumbent_events: List[Tuple[float, float]] = []

    best_x: Optional[np.ndarray] = None
    best_obj = math.inf
    best_t_avail: Optional[float] = None
    lp_done = 0

    # Match exogenous innovation coordinates across epochs up to lp_quota
    innov_slots: List[Tuple[int, int]] = []
    for ep_idx, ep_q in enumerate(config.epoch_lp_quotas):
        for p_idx in range(int(ep_q)):
            innov_slots.append((int(ep_idx), int(p_idx)))
            if len(innov_slots) >= int(lp_quota):
                break
        if len(innov_slots) >= int(lp_quota):
            break
    while len(innov_slots) < int(lp_quota):
        innov_slots.append((0, len(innov_slots)))

    for ep_idx, p_idx in innov_slots:
        if time.perf_counter() >= arm_deadline - 0.01:
            break
        prop = stream.draw_proposal(
            epoch=ep_idx,
            proposal_idx=p_idx,
            region_epoch=0,
            domain_signature=full_sig,
        )
        ledger.generation_sec += float(prop["gen_sec"])
        lp_res = solve_fixed_y_lp_completion(inst, prop["y_bin"], deadline_monotonic=arm_deadline)
        ledger.add(lp_res["cost_ledger"])
        lp_done += 1

        lp_t_avail = lp_res.get("t_available_monotonic")
        lp_ok = bool(
            lp_res["status_ok"]
            and lp_res["solution"] is not None
            and _is_available_within_deadline(lp_t_avail, arm_deadline)
        )
        lp_obj = float(lp_res["objective"]) if lp_ok else math.inf
        if lp_ok and lp_res["solution"] is not None:
            sol_x = np.asarray(lp_res["solution"], dtype=np.float64).ravel()
            rt = _mono_to_arm_rel(lp_t_avail, t_arm0, arm_deadline, config.total_horizon_sec)
            if math.isfinite(rt):
                all_incumbent_events.append((rt, lp_obj))
            if lp_obj < best_obj - 1e-9:
                best_obj = lp_obj
                best_x = sol_x.copy()
                best_t_avail = float(lp_t_avail)  # type: ignore[arg-type]

        proposal_log.append(
            {
                "innovation_id": prop["innovation_id"],
                "generator_state_hash": prop["generator_state_hash"],
                "proposal_id": prop["proposal_id"],
                "raw_candidate_hash": prop["raw_candidate_hash"],
                "y_candidate_hash": prop["y_candidate_hash"],
                "region_epoch": 0,
                "domain_signature": full_sig,
                "lp_completed": True,
                "lp_status_ok": lp_ok,
                "objective": lp_obj if math.isfinite(lp_obj) else None,
            }
        )

    rem_milp = arm_deadline - time.perf_counter()
    milp_status = "deadline_exhausted_before_solve"
    milp_nodes = 0
    achieved_u = best_obj
    achieved_l = -math.inf
    actual_gap = math.inf
    t_g2 = math.inf
    delivered_g2 = False
    ws_accepted: Optional[bool] = None

    if rem_milp > 0.01:
        t_m0_rel = time.perf_counter() - t_arm0
        m_rec, m_tel = solve_milp_with_discovery(
            inst,
            time_limit=float(rem_milp),
            mip_rel_gap=float(config.mip_rel_gap),
            random_seed=_det_seed("bmp_p1b_fulldom_lpcomp", arm_id, inst.instance_id, archive_id, base_seed),
            warmstart_x=best_x,
            cut_constraints=None,
            is_restricted_domain=False,
            r_cut=0.0,
            r_target=float(config.r_target),
            region_epoch=0,
            deadline_monotonic=arm_deadline,
        )
        milp_status = str(m_rec.status)
        milp_nodes = int(m_tel["mip_node_count"])
        ws_accepted = m_tel.get("warmstart_accepted")
        ledger.oracle_calls += 1
        ledger.subsolve_sec += float(m_tel["observed_wall_sec"])

        m_pre = float(m_tel["build_sec"]) + float(m_tel["warmstart_prep_sec"])
        for ev_t, ev_u in m_tel.get("incumbent_events", []):
            rt = _censor_rel_time(t_m0_rel + m_pre + float(ev_t), config.total_horizon_sec)
            if math.isfinite(rt) and math.isfinite(float(ev_u)):
                all_incumbent_events.append((rt, float(ev_u)))

        m_p_avail = m_tel.get("primal_t_available_monotonic")
        m_d_avail = m_tel.get("dual_t_available_monotonic")
        if (
            m_rec.primal_solution is not None
            and math.isfinite(float(m_rec.primal_value))
            and m_tel.get("domain_subject_ok", False)
            and m_tel.get("primal_within_deadline", False)
            and _is_available_within_deadline(m_p_avail, arm_deadline)
            and float(m_rec.primal_value) < best_obj - 1e-9
        ):
            best_obj = float(m_rec.primal_value)
            best_x = m_rec.primal_solution.copy()
            best_t_avail = float(m_p_avail)  # type: ignore[arg-type]

        if _is_available_within_deadline(m_d_avail, arm_deadline):
            achieved_l = float(m_tel["achieved_dual_L"])
        achieved_u = best_obj
        if math.isfinite(achieved_u) and math.isfinite(achieved_l) and abs(achieved_l) < 1e18:
            actual_gap = max(0.0, (achieved_u - achieved_l) / max(abs(achieved_u), 1e-12))

        t_g2 = _mono_to_arm_rel(
            m_tel.get("t_cert_global_2pct_monotonic"), t_arm0, arm_deadline, config.total_horizon_sec
        )
        delivered_g2 = bool(
            m_tel.get("delivered_global_2pct_within_deadline")
            and math.isfinite(t_g2)
            and _is_available_within_deadline(m_d_avail, arm_deadline)
            and _is_available_within_deadline(m_p_avail, arm_deadline)
        )

    obs_wall = time.perf_counter() - t_arm0
    ledger.wall_sec = obs_wall
    out_t_rel = _mono_to_arm_rel(best_t_avail, t_arm0, arm_deadline, config.total_horizon_sec)
    return {
        "arm_name": str(arm_id),
        "dynamic_enabled": False,
        "online_feedback_active": False,
        "generator_source_subset": str(generator_source_subset),
        "generator_state_hash": stream.current_state_hash(),
        "independent_proposal_stream": True,
        "target_id": str(target_id),
        "archive_id": str(archive_id),
        "domain_signature_hash": full_sig,
        "total_lp_completed": int(lp_done),
        "proposal_provenance": proposal_log,
        "milp_status": milp_status,
        "milp_warmstart_accepted": ws_accepted,
        "total_milp_nodes": int(milp_nodes),
        "observed_wall_sec": float(obs_wall),
        "total_horizon_sec": float(config.total_horizon_sec),
        "budget_contract_failed": False,
        "budget_contract_failure_reason": None,
        "valid_30s_service_result": True,
        "b0_reservation_ok": None,
        "b0_pathwise_protected": None,
        "J_out": best_obj,
        "final_primal_value": best_obj,
        "final_primal_solution": best_x,
        "output_solution": best_x,
        "output_solution_hash": exact_vector_hash(best_x),
        "output_t_available_monotonic": best_t_avail,
        "output_t_available_rel_sec": out_t_rel,
        "achieved_primal_U": achieved_u,
        "achieved_dual_L": achieved_l,
        "actual_gap": actual_gap,
        "bound_scope": "global",
        "stat_cert_epoch": 0 if delivered_g2 else None,
        "stat_cert_bound_scope": "global" if delivered_g2 else None,
        "T_stat_2pct": float(t_g2),
        "delivered_stat_2pct": delivered_g2,
        "T_global_2pct": float(t_g2),
        "delivered_global_2pct": delivered_g2,
        "early_stop_stat_wall_sec": float(t_g2 if delivered_g2 else obs_wall),
        "incumbent_events": _merge_incumbent_events(all_incumbent_events),
        "cost_ledger": ledger,
    }


def _run_arm_cut_only(
    *,
    arm_id: str,
    inst: TrackACFLPInstance,
    ctx: StructuredContext,
    scorer: FrozenScorerSpec,
    target_id: str,
    archive_id: str,
    base_seed: int,
    config: DynamicProtocolConfig,
) -> Dict[str, Any]:
    """Arms 5 & 10: Frozen BinaryAggregateCutDomain (YA or Y, monotone_nearest_union) Cut-Only."""
    torch.set_num_threads(1)
    scorer_fp_before = scorer.fingerprint()
    t_arm0 = time.perf_counter()
    arm_deadline = t_arm0 + float(config.total_horizon_sec)

    dom_0 = scorer.build_domain(ctx, q_hat=scorer.q_0)
    tracker = MonotoneRegionTracker(initial_domain=dom_0, initial_q_hat=scorer.q_0)
    dom_0_sig = compute_domain_signature_hash(dom_0)
    dom_0_full = _domain_is_effectively_full(dom_0, ctx)
    if dom_0_full:
        tracker.fallback_to_full_domain(reason="initial_domain_effectively_full")
    vf = dom_0.log_volume_and_fixing()

    ledger = CostBreakdown()
    all_events: List[Tuple[float, float]] = []
    total_nodes = 0
    fell_back_infeasible = False

    seed_rest = _det_seed(
        "bmp_p1b_cut_only", scorer.geometry_tag, inst.instance_id, archive_id, base_seed
    )
    rem = arm_deadline - time.perf_counter()
    m_rec, m_tel = solve_milp_with_discovery(
        inst,
        time_limit=max(0.01, float(rem)),
        mip_rel_gap=float(config.mip_rel_gap),
        random_seed=seed_rest,
        warmstart_x=None,
        cut_constraints=None if dom_0_full else dom_0,
        is_restricted_domain=not dom_0_full,
        r_cut=0.0 if dom_0_full else float(config.r_cut),
        r_target=float(config.r_target),
        region_epoch=0,
        deadline_monotonic=arm_deadline,
    )
    total_nodes += int(m_tel["mip_node_count"])
    ledger.oracle_calls += 1
    ledger.subsolve_sec += float(m_tel["observed_wall_sec"])

    m_pre = float(m_tel["build_sec"]) + float(m_tel["warmstart_prep_sec"])
    for ev_t, ev_u in m_tel.get("incumbent_events", []):
        rt = _censor_rel_time(m_pre + float(ev_t), config.total_horizon_sec)
        if math.isfinite(rt) and math.isfinite(float(ev_u)):
            all_events.append((rt, float(ev_u)))

    final_rec = m_rec
    final_tel = m_tel
    final_is_full = dom_0_full
    t_stat = _mono_to_arm_rel(
        m_tel.get("t_cert_stat_target_monotonic"), t_arm0, arm_deadline, config.total_horizon_sec
    )
    delivered_stat = bool(
        m_tel.get("delivered_stat_within_deadline")
        and math.isfinite(t_stat)
        and _is_available_within_deadline(m_tel.get("primal_t_available_monotonic"), arm_deadline)
        and _is_available_within_deadline(m_tel.get("dual_t_available_monotonic"), arm_deadline)
    )
    t_g2 = _mono_to_arm_rel(
        m_tel.get("t_cert_global_2pct_monotonic"), t_arm0, arm_deadline, config.total_horizon_sec
    )
    delivered_g2 = bool(
        dom_0_full
        and m_tel.get("delivered_global_2pct_within_deadline")
        and math.isfinite(t_g2)
        and _is_available_within_deadline(m_tel.get("primal_t_available_monotonic"), arm_deadline)
        and _is_available_within_deadline(m_tel.get("dual_t_available_monotonic"), arm_deadline)
    )

    # Monotone fallback to full domain if restricted solve proved infeasible within deadline
    if (not dom_0_full) and str(m_rec.status) == "infeasible":
        fell_back_infeasible = True
        tracker.fallback_to_full_domain(reason="restricted_milp_infeasible")
        rem_fb = arm_deadline - time.perf_counter()
        if rem_fb > 0.01:
            t_fb0_rel = time.perf_counter() - t_arm0
            fb_rec, fb_tel = solve_milp_with_discovery(
                inst,
                time_limit=float(rem_fb),
                mip_rel_gap=float(config.mip_rel_gap),
                random_seed=_det_seed("bmp_p1b_cut_fb", scorer.geometry_tag, inst.instance_id, archive_id, base_seed),
                warmstart_x=None,
                cut_constraints=None,
                is_restricted_domain=False,
                r_cut=0.0,
                r_target=float(config.r_target),
                region_epoch=1,
                deadline_monotonic=arm_deadline,
            )
            total_nodes += int(fb_tel["mip_node_count"])
            ledger.oracle_calls += 1
            ledger.subsolve_sec += float(fb_tel["observed_wall_sec"])
            fb_pre = float(fb_tel["build_sec"]) + float(fb_tel["warmstart_prep_sec"])
            for ev_t, ev_u in fb_tel.get("incumbent_events", []):
                rt = _censor_rel_time(t_fb0_rel + fb_pre + float(ev_t), config.total_horizon_sec)
                if math.isfinite(rt) and math.isfinite(float(ev_u)):
                    all_events.append((rt, float(ev_u)))
            final_rec = fb_rec
            final_tel = fb_tel
            final_is_full = True
            t_g2 = _mono_to_arm_rel(
                fb_tel.get("t_cert_global_2pct_monotonic"),
                t_arm0,
                arm_deadline,
                config.total_horizon_sec,
            )
            delivered_g2 = bool(
                fb_tel.get("delivered_global_2pct_within_deadline")
                and math.isfinite(t_g2)
                and _is_available_within_deadline(fb_tel.get("primal_t_available_monotonic"), arm_deadline)
                and _is_available_within_deadline(fb_tel.get("dual_t_available_monotonic"), arm_deadline)
            )
            if delivered_g2 and (not delivered_stat):
                t_stat = t_g2
                delivered_stat = True

    p_avail = final_tel.get("primal_t_available_monotonic")
    primal_ok = bool(
        final_rec.primal_solution is not None
        and math.isfinite(float(final_rec.primal_value))
        and final_tel.get("domain_subject_ok", False)
        and final_tel.get("primal_within_deadline", False)
        and _is_available_within_deadline(p_avail, arm_deadline)
    )
    j_out = float(final_rec.primal_value) if primal_ok else math.inf
    sol_out = (
        final_rec.primal_solution.copy()
        if (primal_ok and final_rec.primal_solution is not None)
        else None
    )

    obs_wall = time.perf_counter() - t_arm0
    ledger.wall_sec = obs_wall
    scorer_fp_after = scorer.fingerprint()
    if scorer_fp_before != scorer_fp_after:
        raise RuntimeError("Frozen scorer mutated during cut-only execution!")
    final_dom_sig = (
        compute_domain_signature_hash(FullDomainCut(ctx)) if final_is_full else dom_0_sig
    )
    final_scope = "global" if final_is_full else "restricted_epoch"
    stat_ep = (1 if fell_back_infeasible else 0) if delivered_stat else None
    out_t_rel = _mono_to_arm_rel(p_avail, t_arm0, arm_deadline, config.total_horizon_sec)

    return {
        "arm_name": str(arm_id),
        "dynamic_enabled": False,
        "online_feedback_active": False,
        "geometry_tag": scorer.geometry_tag,
        "target_id": str(target_id),
        "archive_id": str(archive_id),
        "scorer_fingerprint": scorer_fp_after,
        "scorer_immutable_ok": True,
        "initial_q_hat": float(scorer.q_0) if math.isfinite(scorer.q_0) else "+inf",
        "initial_domain_signature_hash": dom_0_sig,
        "domain_signature_hash": final_dom_sig,
        "initial_is_full_domain": bool(dom_0_full),
        "fell_back_infeasible": bool(fell_back_infeasible),
        "n_fixed_binaries": int(round(vf["n_fixed_binaries"])),
        "n_aggregate_rows": int(round(vf["n_aggregate_rows"])),
        "binary_combinatorial_pruned_fraction": float(vf["binary_combinatorial_pruned_fraction"]),
        "milp_status": str(final_rec.status),
        "total_milp_nodes": int(total_nodes),
        "observed_wall_sec": float(obs_wall),
        "total_horizon_sec": float(config.total_horizon_sec),
        "budget_contract_failed": False,
        "budget_contract_failure_reason": None,
        "valid_30s_service_result": True,
        "b0_reservation_ok": None,
        "b0_pathwise_protected": None,
        "J_out": j_out,
        "final_primal_value": j_out,
        "final_primal_solution": sol_out,
        "output_solution": sol_out,
        "output_solution_hash": exact_vector_hash(sol_out),
        "output_t_available_monotonic": p_avail,
        "output_t_available_rel_sec": out_t_rel,
        "achieved_primal_U": float(final_tel["achieved_primal_U"]),
        "achieved_dual_L": float(final_tel["achieved_dual_L"]),
        "actual_gap": float(final_tel["actual_gap"]),
        "bound_scope": final_scope,
        "stat_cert_epoch": stat_ep,
        "stat_cert_bound_scope": final_scope if delivered_stat else None,
        "T_stat_2pct": float(t_stat),
        "delivered_stat_2pct": delivered_stat,
        "T_global_2pct": float(t_g2),
        "delivered_global_2pct": delivered_g2,
        "early_stop_stat_wall_sec": float(t_stat if delivered_stat else obs_wall),
        "incumbent_events": _merge_incumbent_events(all_events),
        "cost_ledger": ledger,
    }


def build_phase1b_arm_dispatch_table() -> Dict[str, Dict[str, Any]]:
    """Explicit auditable 10-arm dispatch table mapping manifest arm IDs -> finalized R5-1/R5-2 callables."""
    table: Dict[str, Dict[str, Any]] = {
        "Online-Cold": {
            "arm_index": 1,
            "manifest_arm_id": "Online-Cold",
            "resolved_ya_label": "Online-Cold",
            "archive_subset": "none",
            "stage2_artifact_loaded": "none",
            "executor_module": "experiments.run_phase1b_tracka_cluster",
            "executor_callable_name": "_run_arm_online_cold",
            "underlying_solver_callable": "src.benchmarks.track_a_phase1a_adapter.solve_milp_with_discovery",
            "callable": _run_arm_online_cold,
            "uses_cut_region": False,
            "cut_geometry": None,
            "uses_generator": False,
            "independent_proposal_stream_per_arm": False,
            "q120_strictly_isolated": True,
            "online_feedback_active": False,
            "horizon_sec": TOTAL_HORIZON_SEC,
            "learning_cap_sec": TOTAL_HORIZON_SEC,
            "b0_protected_sec": 0.0,
            "r_cut": FROZEN_R_CUT,
            "r_target": FROZEN_R_TARGET,
            "validity_kind": ValidityKind.DETERMINISTIC.value,
        },
        "FullDom-Q60-LPComp": {
            "arm_index": 2,
            "manifest_arm_id": "FullDom-Q60-LPComp",
            "resolved_ya_label": "FullDom-Q60-LPComp",
            "archive_subset": "train_60_only",
            "stage2_artifact_loaded": "bundle_60_60.pkl",
            "executor_module": "experiments.run_phase1b_tracka_cluster",
            "executor_callable_name": "_run_arm_fulldom_lpcomp",
            "underlying_solver_callable": (
                "ExogenousInnovationGeneratorStream(Q_60) + solve_fixed_y_lp_completion + solve_milp_with_discovery"
            ),
            "callable": _run_arm_fulldom_lpcomp,
            "uses_cut_region": False,
            "cut_geometry": None,
            "uses_generator": True,
            "independent_proposal_stream_per_arm": True,
            "q120_strictly_isolated": True,
            "online_feedback_active": False,
            "horizon_sec": TOTAL_HORIZON_SEC,
            "learning_cap_sec": TOTAL_HORIZON_SEC,
            "b0_protected_sec": 0.0,
            "r_cut": FROZEN_R_CUT,
            "r_target": FROZEN_R_TARGET,
            "validity_kind": ValidityKind.DETERMINISTIC.value,
        },
        "FullDom-Q120-LPComp": {
            "arm_index": 3,
            "manifest_arm_id": "FullDom-Q120-LPComp",
            "resolved_ya_label": "FullDom-Q120-LPComp",
            "archive_subset": "all_120_source_isolated",
            "stage2_artifact_loaded": "q120_only.pkl",
            "executor_module": "experiments.run_phase1b_tracka_cluster",
            "executor_callable_name": "_run_arm_fulldom_lpcomp",
            "underlying_solver_callable": (
                "ExogenousInnovationGeneratorStream(Q_120) + solve_fixed_y_lp_completion + solve_milp_with_discovery"
            ),
            "callable": _run_arm_fulldom_lpcomp,
            "uses_cut_region": False,
            "cut_geometry": None,
            "uses_generator": True,
            "independent_proposal_stream_per_arm": True,
            "q120_strictly_isolated": True,
            "online_feedback_active": False,
            "horizon_sec": TOTAL_HORIZON_SEC,
            "learning_cap_sec": TOTAL_HORIZON_SEC,
            "b0_protected_sec": 0.0,
            "r_cut": FROZEN_R_CUT,
            "r_target": FROZEN_R_TARGET,
            "validity_kind": ValidityKind.DETERMINISTIC.value,
        },
        "NearestContext-LPComp": {
            "arm_index": 4,
            "manifest_arm_id": "NearestContext-LPComp",
            "resolved_ya_label": "NearestContext-LPComp",
            "archive_subset": "all_120_source_isolated",
            "stage2_artifact_loaded": "nn120_archive.pkl",
            "executor_module": "src.rendezvous.tracka_dynamic_protocol",
            "executor_callable_name": "run_nearest_context_lpcomp_arm",
            "underlying_solver_callable": "src.rendezvous.tracka_dynamic_protocol.run_nearest_context_lpcomp_arm",
            "callable": run_nearest_context_lpcomp_arm,
            "uses_cut_region": False,
            "cut_geometry": None,
            "uses_generator": False,
            "independent_proposal_stream_per_arm": False,
            "q120_strictly_isolated": True,
            "online_feedback_active": False,
            "horizon_sec": TOTAL_HORIZON_SEC,
            "learning_cap_sec": TOTAL_HORIZON_SEC,
            "b0_protected_sec": 0.0,
            "r_cut": FROZEN_R_CUT,
            "r_target": FROZEN_R_TARGET,
            "validity_kind": ValidityKind.DETERMINISTIC.value,
        },
        "Rstar-Cut-Only": {
            "arm_index": 5,
            "manifest_arm_id": "Rstar-Cut-Only",
            "resolved_ya_label": "YA-Cut-Only",
            "archive_subset": "train_60_plus_cal_60",
            "stage2_artifact_loaded": "bundle_60_60.pkl",
            "executor_module": "experiments.run_phase1b_tracka_cluster",
            "executor_callable_name": "_run_arm_cut_only",
            "underlying_solver_callable": (
                "BinaryAggregateCutDomain(YA, monotone_nearest_union) + solve_milp_with_discovery(r_cut=0.01, r_target=0.02)"
            ),
            "callable": _run_arm_cut_only,
            "uses_cut_region": True,
            "cut_geometry": "YA",
            "uses_generator": False,
            "independent_proposal_stream_per_arm": False,
            "q120_strictly_isolated": True,
            "online_feedback_active": False,
            "horizon_sec": TOTAL_HORIZON_SEC,
            "learning_cap_sec": TOTAL_HORIZON_SEC,
            "b0_protected_sec": 0.0,
            "r_cut": FROZEN_R_CUT,
            "r_target": FROZEN_R_TARGET,
            "validity_kind": ValidityKind.FINITE_SAMPLE.value,
        },
        "Monolithic-Static-RstarQ": {
            "arm_index": 6,
            "manifest_arm_id": "Monolithic-Static-RstarQ",
            "resolved_ya_label": "Monolithic-Static-YA-Q60",
            "archive_subset": "train_60_plus_cal_60",
            "stage2_artifact_loaded": "bundle_60_60.pkl",
            "executor_module": "src.rendezvous.tracka_dynamic_protocol",
            "executor_callable_name": "run_monolithic_static_rq_arm",
            "underlying_solver_callable": "src.rendezvous.tracka_dynamic_protocol.run_monolithic_static_rq_arm",
            "callable": run_monolithic_static_rq_arm,
            "uses_cut_region": True,
            "cut_geometry": "YA",
            "uses_generator": True,
            "independent_proposal_stream_per_arm": True,
            "q120_strictly_isolated": True,
            "online_feedback_active": False,
            "horizon_sec": TOTAL_HORIZON_SEC,
            "learning_cap_sec": LEARNING_CAP_SEC,
            "b0_protected_sec": PROTECTED_B0_SEC,
            "r_cut": FROZEN_R_CUT,
            "r_target": FROZEN_R_TARGET,
            "validity_kind": ValidityKind.FINITE_SAMPLE.value,
        },
        "EpochMatched-Static-RstarQ": {
            "arm_index": 7,
            "manifest_arm_id": "EpochMatched-Static-RstarQ",
            "resolved_ya_label": "EpochMatched-Static-YA-Q60",
            "archive_subset": "train_60_plus_cal_60",
            "stage2_artifact_loaded": "bundle_60_60.pkl",
            "executor_module": "src.rendezvous.tracka_dynamic_protocol",
            "executor_callable_name": "run_epoch_matched_static_rq_arm",
            "underlying_solver_callable": "src.rendezvous.tracka_dynamic_protocol.run_epoch_matched_static_rq_arm",
            "callable": run_epoch_matched_static_rq_arm,
            "uses_cut_region": True,
            "cut_geometry": "YA",
            "uses_generator": True,
            "independent_proposal_stream_per_arm": True,
            "q120_strictly_isolated": True,
            "online_feedback_active": False,
            "horizon_sec": TOTAL_HORIZON_SEC,
            "learning_cap_sec": LEARNING_CAP_SEC,
            "b0_protected_sec": PROTECTED_B0_SEC,
            "r_cut": FROZEN_R_CUT,
            "r_target": FROZEN_R_TARGET,
            "validity_kind": ValidityKind.FINITE_SAMPLE.value,
        },
        "Dynamic-RstarQ": {
            "arm_index": 8,
            "manifest_arm_id": "Dynamic-RstarQ",
            "resolved_ya_label": "Dynamic-YA-Q60",
            "archive_subset": "train_60_plus_cal_60",
            "stage2_artifact_loaded": "bundle_60_60.pkl",
            "executor_module": "src.rendezvous.tracka_dynamic_protocol",
            "executor_callable_name": "run_dynamic_rq_arm",
            "underlying_solver_callable": "src.rendezvous.tracka_dynamic_protocol.run_dynamic_rq_arm",
            "callable": run_dynamic_rq_arm,
            "uses_cut_region": True,
            "cut_geometry": "YA",
            "uses_generator": True,
            "independent_proposal_stream_per_arm": True,
            "q120_strictly_isolated": True,
            "online_feedback_active": True,
            "horizon_sec": TOTAL_HORIZON_SEC,
            "learning_cap_sec": LEARNING_CAP_SEC,
            "b0_protected_sec": PROTECTED_B0_SEC,
            "r_cut": FROZEN_R_CUT,
            "r_target": FROZEN_R_TARGET,
            "validity_kind": ValidityKind.FINITE_SAMPLE.value,
        },
        "CutGen-Portfolio": {
            "arm_index": 9,
            "manifest_arm_id": "CutGen-Portfolio",
            "resolved_ya_label": "CutGen-Portfolio-YA-Q60",
            "archive_subset": "train_60_plus_cal_60",
            "stage2_artifact_loaded": "bundle_60_60.pkl",
            "executor_module": "src.rendezvous.tracka_dynamic_protocol",
            "executor_callable_name": "run_cut_gen_portfolio_arm",
            "underlying_solver_callable": "src.rendezvous.tracka_dynamic_protocol.run_cut_gen_portfolio_arm",
            "callable": run_cut_gen_portfolio_arm,
            "uses_cut_region": True,
            "cut_geometry": "YA",
            "uses_generator": True,
            "independent_proposal_stream_per_arm": True,
            "q120_strictly_isolated": True,
            "online_feedback_active": False,
            "horizon_sec": TOTAL_HORIZON_SEC,
            "learning_cap_sec": LEARNING_CAP_SEC,
            "b0_protected_sec": PROTECTED_B0_SEC,
            "r_cut": FROZEN_R_CUT,
            "r_target": FROZEN_R_TARGET,
            "validity_kind": ValidityKind.FINITE_SAMPLE.value,
        },
        "Y-Cut-Only-Baseline": {
            "arm_index": 10,
            "manifest_arm_id": "Y-Cut-Only-Baseline",
            "resolved_ya_label": "Y-Cut-Only-Baseline",
            "archive_subset": "train_60_plus_cal_60",
            "stage2_artifact_loaded": "bundle_60_60.pkl",
            "executor_module": "experiments.run_phase1b_tracka_cluster",
            "executor_callable_name": "_run_arm_cut_only",
            "underlying_solver_callable": (
                "BinaryAggregateCutDomain(Y, monotone_nearest_union) + solve_milp_with_discovery(r_cut=0.01, r_target=0.02)"
            ),
            "callable": _run_arm_cut_only,
            "uses_cut_region": True,
            "cut_geometry": "Y",
            "uses_generator": False,
            "independent_proposal_stream_per_arm": False,
            "q120_strictly_isolated": True,
            "online_feedback_active": False,
            "horizon_sec": TOTAL_HORIZON_SEC,
            "learning_cap_sec": TOTAL_HORIZON_SEC,
            "b0_protected_sec": 0.0,
            "r_cut": FROZEN_R_CUT,
            "r_target": FROZEN_R_TARGET,
            "validity_kind": ValidityKind.FINITE_SAMPLE.value,
        },
    }
    for cid in CANONICAL_ARM_ORDER:
        if not callable(table[cid]["callable"]):
            raise AssertionError(f"Arm {cid} callable is not callable!")
    return table


PHASE1B_ARM_DISPATCH_TABLE: Dict[str, Dict[str, Any]] = build_phase1b_arm_dispatch_table()


def execute_single_phase1b_arm(
    *,
    arm_id: str,
    inst: TrackACFLPInstance,
    ctx: StructuredContext,
    work_dir: Path,
    regime_id: str,
    archive_id: str,
    target_id: str,
    paired_id_target_id: str,
    slice_kind: str,
    base_seed: int,
    l_ref: float,
    config: DynamicProtocolConfig,
    execution_position: int,
    block_arm_order: Sequence[str],
    is_exchangeable_id: Optional[bool] = None,
) -> Dict[str, Any]:
    """Dispatch ONE Phase 1B arm with strict Q120 isolation, budget_contract_failed gate,
    explicit `is_exchangeable_id` validity contract, and ex-post `T_K_2pct` audit."""
    canon_arm = resolve_canonical_arm_id(arm_id)
    spec = PHASE1B_ARM_DISPATCH_TABLE[canon_arm]
    eff_exch = resolve_is_exchangeable_id(slice_kind, is_exchangeable_id=is_exchangeable_id)

    art_kind, art_sha, art_obj = load_stage2_artifact_for_arm(work_dir, archive_id, canon_arm)

    if canon_arm == "Online-Cold":
        raw = _run_arm_online_cold(
            inst=inst,
            ctx=ctx,
            target_id=target_id,
            archive_id=archive_id,
            base_seed=base_seed,
            config=config,
        )
    elif canon_arm == "FullDom-Q60-LPComp":
        raw = _run_arm_fulldom_lpcomp(
            arm_id=canon_arm,
            inst=inst,
            ctx=ctx,
            base_generator=art_obj["q60_model"],
            generator_source_subset="train_60_only",
            target_id=target_id,
            archive_id=archive_id,
            base_seed=base_seed,
            config=config,
            lp_quota=int(config.portfolio_gen_lp_quota),
        )
    elif canon_arm == "FullDom-Q120-LPComp":
        raw = _run_arm_fulldom_lpcomp(
            arm_id=canon_arm,
            inst=inst,
            ctx=ctx,
            base_generator=art_obj["q120_model"],
            generator_source_subset="all_120_source_isolated",
            target_id=target_id,
            archive_id=archive_id,
            base_seed=base_seed,
            config=config,
            lp_quota=int(config.portfolio_gen_lp_quota),
        )
    elif canon_arm == "NearestContext-LPComp":
        raw = run_nearest_context_lpcomp_arm(
            inst=inst,
            ctx=ctx,
            archive_contexts=art_obj["archive_contexts"],
            archive_solutions=art_obj["archive_solutions"],
            target_id=target_id,
            archive_id=archive_id,
            base_seed=base_seed,
            config=config,
        )
    else:
        # 60/60 calibrated structured arms (YA or Y)
        geom = str(spec["cut_geometry"])
        scales = art_obj["scales"]
        q_hat = parse_safe_float(art_obj["calibration"]["geometries"][geom]["split_conformal"]["q_hat"])
        scorer = FrozenScorerSpec.from_l1_and_geometry(
            geometry_tag=geom,
            inst=inst,
            ctx=ctx,
            l1_model=art_obj["l1_model"],
            q_0=q_hat,
            s_ind=float(scales["s_ind"]),
            s_pair=float(scales["s_pair"]),
            s_total=float(scales["s_total"]),
            r_cut=float(config.r_cut),
            r_target=float(config.r_target),
        )
        if canon_arm in ("Rstar-Cut-Only", "Y-Cut-Only-Baseline"):
            raw = _run_arm_cut_only(
                arm_id=canon_arm,
                inst=inst,
                ctx=ctx,
                scorer=scorer,
                target_id=target_id,
                archive_id=archive_id,
                base_seed=base_seed,
                config=config,
            )
        elif canon_arm == "Monolithic-Static-RstarQ":
            raw = run_monolithic_static_rq_arm(
                inst=inst,
                ctx=ctx,
                scorer=scorer,
                base_generator=art_obj["q60_model"],
                target_id=target_id,
                archive_id=archive_id,
                base_seed=base_seed,
                config=config,
            )
        elif canon_arm == "EpochMatched-Static-RstarQ":
            raw = run_epoch_matched_static_rq_arm(
                inst=inst,
                ctx=ctx,
                scorer=scorer,
                base_generator=art_obj["q60_model"],
                target_id=target_id,
                archive_id=archive_id,
                base_seed=base_seed,
                config=config,
            )
        elif canon_arm == "Dynamic-RstarQ":
            raw = run_dynamic_rq_arm(
                inst=inst,
                ctx=ctx,
                scorer=scorer,
                base_generator=art_obj["q60_model"],
                target_id=target_id,
                archive_id=archive_id,
                base_seed=base_seed,
                config=config,
            )
        elif canon_arm == "CutGen-Portfolio":
            raw = run_cut_gen_portfolio_arm(
                inst=inst,
                ctx=ctx,
                scorer=scorer,
                base_generator=art_obj["q60_model"],
                target_id=target_id,
                archive_id=archive_id,
                base_seed=base_seed,
                config=config,
            )
        else:
            raise AssertionError(f"Unhandled canonical arm {canon_arm}")

    # Enforce budget_contract_failed gate (NEVER drop/rerun; mark valid_30s_service_result = False!)
    budget_failed = bool(raw.get("budget_contract_failed", False))
    budget_fail_reason = raw.get("budget_contract_failure_reason")
    valid_30s = bool(raw.get("valid_30s_service_result", True)) and (not budget_failed)
    if budget_failed:
        valid_30s = False

    # Ex-post discovery audit strictly AFTER arm termination (NEVER passed online!)
    ex_post = evaluate_ex_post_discovery(
        raw,
        l_ref=l_ref,
        horizon_sec=float(config.total_horizon_sec),
        rel_tol=float(config.r_target),
    )

    out_sol = raw.get("output_solution")
    orig_feasible = False
    if out_sol is not None:
        f_r, i_r = check_first_stage_residuals(inst, np.asarray(out_sol, dtype=np.float64).ravel())
        orig_feasible = bool(f_r <= 1e-6 and i_r <= 1e-6)

    raw_t_stat = parse_safe_float(raw.get("T_stat_2pct", math.inf))
    raw_deliv_stat = bool(raw.get("delivered_stat_2pct", False)) and valid_30s
    raw_t_g2 = parse_safe_float(raw.get("T_global_2pct", math.inf))
    raw_deliv_g2 = bool(raw.get("delivered_global_2pct", False)) and valid_30s

    if budget_failed:
        raw_t_stat = math.inf
        raw_deliv_stat = False
        raw_t_g2 = math.inf
        raw_deliv_g2 = False

    # Explicit ID/OOD exchangeability validity contract (GPT-6 Pro §3.3)
    if eff_exch:
        t_stat_reported: Any = json_safe_float(raw_t_stat)
        t_stat_capped_30: Any = json_safe_float(
            min(raw_t_stat, float(config.total_horizon_sec))
            if (raw_deliv_stat and math.isfinite(raw_t_stat))
            else float(config.total_horizon_sec)
        )
        deliv_stat_reported: Optional[bool] = raw_deliv_stat
        n_be_stat_status = "applicable"
    else:
        t_stat_reported = "not_applicable"
        t_stat_capped_30 = "not_applicable"
        deliv_stat_reported = None
        n_be_stat_status = "not_applicable"

    obs_wall = float(raw.get("observed_wall_sec", 0.0))
    early_stop_wall = (
        float(raw_t_stat)
        if (eff_exch and raw_deliv_stat and math.isfinite(raw_t_stat))
        else float(raw_t_g2 if (raw_deliv_g2 and math.isfinite(raw_t_g2)) else obs_wall)
    )

    cost_obj = raw.get("cost_ledger")
    cost_dict = _cost_to_dict(cost_obj) if isinstance(cost_obj, CostBreakdown) else None
    execution_audit = _build_compact_execution_audit(
        raw,
        canon_arm=canon_arm,
        ctx=ctx,
        budget_failed=budget_failed,
    )

    k_str = arm_run_key(regime_id, archive_id, target_id, slice_kind, canon_arm)
    return sanitize_json(
        {
            "arm_run_key": k_str,
            "regime_id": str(regime_id),
            "archive_id": str(archive_id),
            "target_id": str(target_id),
            "paired_id_target_id": str(paired_id_target_id),
            "slice_kind": str(slice_kind),
            "is_exchangeable_id": bool(eff_exch),
            "arm_id": canon_arm,
            "resolved_ya_label": ARM_RESOLVED_YA_LABELS[canon_arm],
            "execution_position_in_block": int(execution_position),
            "block_arm_order": list(block_arm_order),
            "loaded_stage2_artifact_kind": art_kind,
            "loaded_stage2_artifact_sha256": art_sha,
            "validity_kind": str(spec["validity_kind"]),
            "r_cut": float(config.r_cut),
            "r_target": float(config.r_target),
            "horizon_sec": float(config.total_horizon_sec),
            "b0_protected_sec": float(spec["b0_protected_sec"]),
            "budget_contract_failed": bool(budget_failed),
            "budget_contract_failure_reason": budget_fail_reason,
            "valid_30s_service_result": bool(valid_30s),
            "b0_reservation_ok": raw.get("b0_reservation_ok"),
            "b0_pathwise_protected": raw.get("b0_pathwise_protected"),
            "b0_start_rel_sec": raw.get("b0_start_rel_sec"),
            "b0_deadline_rel_sec": raw.get("b0_deadline_rel_sec"),
            "learning_wall_sec": raw.get("learning_wall_sec"),
            "observed_wall_sec": json_safe_float(obs_wall),
            "early_stop_stat_wall_sec": json_safe_float(early_stop_wall),
            "id_conformal_stat_quality_applicable": bool(eff_exch),
            "N_BE_stat_status": n_be_stat_status,
            "T_stat_2pct": t_stat_reported,
            "Y_stat_capped_30s": t_stat_capped_30,
            "delivered_stat_2pct": deliv_stat_reported,
            "T_global_2pct": json_safe_float(raw_t_g2),
            "delivered_global_2pct": bool(raw_deliv_g2),
            "T_K_2pct": json_safe_float(ex_post["T_K_2pct"]),
            "hit_K_2pct": bool(ex_post["hit_K_2pct"]),
            "rel_gap_to_L_ref": json_safe_float(ex_post["rel_gap_to_L_ref"]),
            "original_model_feasible": bool(orig_feasible),
            "J_out": json_safe_float(parse_safe_float(raw.get("J_out", math.inf))),
            "J_b0_actual": (
                json_safe_float(parse_safe_float(raw["J_b0_actual"]))
                if "J_b0_actual" in raw
                else None
            ),
            "output_solution_hash": raw.get("output_solution_hash"),
            "output_source": raw.get("output_source"),
            "total_milp_nodes": int(raw.get("total_milp_nodes", 0)),
            "total_lp_completed": int(raw.get("total_lp_completed", 0)),
            "monotone_expansion_count": int(raw.get("monotone_expansion_count", 0)),
            "stat_cert_before_first_update": raw.get("stat_cert_before_first_update"),
            "generator_state_hash_mutated_after_ep0": raw.get("generator_state_hash_mutated_after_ep0"),
            "scorer_immutable_ok": raw.get("scorer_immutable_ok"),
            "binary_combinatorial_pruned_fraction": raw.get("binary_combinatorial_pruned_fraction"),
            "n_proposal_provenance_rows": len(raw.get("proposal_provenance", [])),
            "cost_breakdown": cost_dict,
            "execution_audit": execution_audit,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        }
    )


def _compact_epoch_summaries(raw_summaries: Any) -> Optional[List[Dict[str, Any]]]:
    """Project `epoch_summaries` into compact, strictly JSON-serializable audit dicts (R6-P1-1).

    Preserves all scalar/list epoch metrics emitted by `tracka_dynamic_protocol.py` including
    `milp_primal_U`, `milp_dual_L`, `milp_actual_gap`, `milp_bound_scope`, `domain_signature`,
    `q_hat`, `is_full_domain`, `generator_state_hash`, `milp_status`, `milp_nodes`, and timings.
    """
    if not isinstance(raw_summaries, list):
        return None
    keep_keys = (
        "epoch",
        "window_sec",
        "region_epoch",
        "domain_signature_hash",
        "domain_signature",
        "q_hat",
        "is_full_domain",
        "generator_state_hash",
        "update_performed",
        "update_sec",
        "lp_completed",
        "probes_completed",
        "in_region_lp_completed",
        "proposal_rejection_rate",
        "n_out_of_region_probes",
        "milp_status",
        "milp_wall_sec",
        "milp_nodes",
        "milp_bound_scope",
        "milp_primal_U",
        "milp_dual_L",
        "milp_actual_gap",
        "milp_warmstart_accepted",
        "achieved_primal_U",
        "achieved_dual_L",
        "actual_gap",
        "bound_scope",
        "t_cert_stat_rel_sec",
        "best_in_region_obj_start",
        "best_in_region_obj_end",
        "epoch_wall_sec",
    )
    out: List[Dict[str, Any]] = []
    for item in raw_summaries:
        if not isinstance(item, Mapping):
            continue
        row: Dict[str, Any] = {}
        for k in keep_keys:
            if k in item:
                v = item[k]
                if isinstance(v, float):
                    row[k] = json_safe_float(v)
                else:
                    row[k] = sanitize_json(v)
        # Normalize alias `domain_signature` -> `domain_signature_hash`
        if "domain_signature_hash" not in row and "domain_signature" in row:
            row["domain_signature_hash"] = row["domain_signature"]
        out.append(row)
    return out


def _select_earliest_cert_by_key(
    bound_ledger_audit: Any,
    cert_list_key: str,
) -> Optional[Dict[str, Any]]:
    """Return earliest certificate dict strictly from `bound_ledger_audit[cert_list_key]` (no cross-conflation)."""
    if not isinstance(bound_ledger_audit, Mapping):
        return None
    certs = bound_ledger_audit.get(cert_list_key)
    if isinstance(certs, list) and certs:
        valid = [c for c in certs if isinstance(c, Mapping)]
        if valid:
            return dict(
                min(
                    valid,
                    key=lambda c: parse_safe_float(c.get("t_cert_rel_sec", math.inf)),
                )
            )
    return None


def _build_compact_execution_audit(
    raw: Mapping[str, Any],
    *,
    canon_arm: str,
    ctx: StructuredContext,
    budget_failed: bool,
) -> Dict[str, Any]:
    """Build compact, strictly JSON-serializable post-hoc certificate & execution audit (R6-P1-1).

    Preserves all already-computed certificate evidence (`bound_ledger_audit`, compact
    `epoch_summaries` incl. `milp_primal_U`/`milp_dual_L`/`milp_actual_gap`/`milp_bound_scope`,
    `domain_signature_hash`, `achieved_primal_U`, `achieved_dual_L`, `actual_gap`, `bound_scope`,
    separated statistical vs global certificate provenance, `output_t_available_rel_sec`, and
    `incumbent_events`) without serializing live Python objects or conflating global-only certs
    into statistical certificate provenance.
    """
    bla_raw = raw.get("bound_ledger_audit")
    bla = sanitize_json(dict(bla_raw)) if isinstance(bla_raw, Mapping) else None
    ep_summaries = _compact_epoch_summaries(raw.get("epoch_summaries"))
    earliest_stat_cert = _select_earliest_cert_by_key(bla, "historical_stat_certificates")
    earliest_global_cert = _select_earliest_cert_by_key(bla, "global_certificates")
    primary_evidence_cert = earliest_stat_cert if earliest_stat_cert is not None else earliest_global_cert
    last_ep = ep_summaries[-1] if ep_summaries else None

    # 1. Domain signature hash (raw -> certifying record -> last epoch summary -> recorded_bounds -> full domain)
    dom_sig = raw.get("domain_signature_hash")
    if dom_sig is None and primary_evidence_cert is not None:
        dom_sig = primary_evidence_cert.get("domain_signature_hash")
    if dom_sig is None and ep_summaries:
        for es in reversed(ep_summaries):
            if es.get("domain_signature_hash"):
                dom_sig = es["domain_signature_hash"]
                break
    if dom_sig is None and isinstance(bla, Mapping):
        rbs = bla.get("recorded_bounds")
        if isinstance(rbs, list) and rbs:
            dom_sig = rbs[-1].get("domain_signature_hash")
    if dom_sig is None and canon_arm in (
        "Online-Cold",
        "FullDom-Q60-LPComp",
        "FullDom-Q120-LPComp",
        "NearestContext-LPComp",
    ):
        dom_sig = compute_domain_signature_hash(FullDomainCut(ctx))

    # 2. Primal U, Dual L, actual gap & bound scope
    if "achieved_primal_U" in raw and raw["achieved_primal_U"] is not None:
        u_val = parse_safe_float(raw["achieved_primal_U"])
    elif primary_evidence_cert is not None and primary_evidence_cert.get("achieved_primal_U") is not None:
        u_val = parse_safe_float(primary_evidence_cert["achieved_primal_U"])
    elif last_ep is not None and last_ep.get("milp_primal_U") is not None:
        u_val = parse_safe_float(last_ep["milp_primal_U"])
    else:
        u_val = parse_safe_float(raw.get("J_out", math.inf))

    if "achieved_dual_L" in raw and raw["achieved_dual_L"] is not None:
        l_val = parse_safe_float(raw["achieved_dual_L"])
    elif primary_evidence_cert is not None and primary_evidence_cert.get("achieved_dual_L") is not None:
        l_val = parse_safe_float(primary_evidence_cert["achieved_dual_L"])
    elif last_ep is not None and last_ep.get("milp_dual_L") is not None:
        l_val = parse_safe_float(last_ep["milp_dual_L"])
    else:
        l_val = -math.inf
        if isinstance(bla, Mapping):
            rbs = bla.get("recorded_bounds")
            if isinstance(rbs, list):
                active_ls = [
                    parse_safe_float(b.get("dual_bound", -math.inf))
                    for b in rbs
                    if isinstance(b, Mapping) and b.get("is_active", True)
                ]
                finite_ls = [x for x in active_ls if math.isfinite(x) and abs(x) < 1e18]
                if finite_ls:
                    l_val = max(finite_ls)

    if "actual_gap" in raw and raw["actual_gap"] is not None:
        gap_val = parse_safe_float(raw["actual_gap"])
    elif math.isfinite(u_val) and math.isfinite(l_val) and abs(l_val) < 1e18:
        gap_val = max(0.0, (u_val - l_val) / max(abs(u_val), 1e-12))
    elif last_ep is not None and last_ep.get("milp_actual_gap") is not None:
        gap_val = parse_safe_float(last_ep["milp_actual_gap"])
    else:
        gap_val = math.inf

    bound_scope = raw.get("bound_scope")
    if bound_scope is None and primary_evidence_cert is not None:
        bound_scope = primary_evidence_cert.get("bound_scope")
    if bound_scope is None and last_ep is not None:
        bound_scope = last_ep.get("milp_bound_scope")
    if bound_scope is None and isinstance(bla, Mapping):
        rbs = bla.get("recorded_bounds")
        if isinstance(rbs, list) and rbs:
            bound_scope = rbs[-1].get("bound_scope")
    if bound_scope is None and canon_arm in (
        "Online-Cold",
        "FullDom-Q60-LPComp",
        "FullDom-Q120-LPComp",
        "NearestContext-LPComp",
    ):
        bound_scope = "global"

    # 3. Separated Statistical vs Global certificate provenance (ZERO cross-conflation!)
    raw_deliv_stat = bool(raw.get("delivered_stat_2pct", False)) and (not budget_failed)
    raw_deliv_g2 = bool(raw.get("delivered_global_2pct", False)) and (not budget_failed)

    if budget_failed:
        stat_cert_epoch = None
        stat_cert_bound_scope = None
        stat_cert_t_rel = math.inf
        global_cert_epoch = None
        global_cert_bound_scope = None
        global_cert_t_rel = math.inf
    else:
        # Statistical certificate provenance strictly from `historical_stat_certificates` or delivered stat arm fields
        if earliest_stat_cert is not None:
            stat_cert_epoch = raw.get("stat_cert_epoch", earliest_stat_cert.get("region_epoch"))
            stat_cert_bound_scope = raw.get(
                "stat_cert_bound_scope", earliest_stat_cert.get("bound_scope")
            )
            stat_cert_t_rel = parse_safe_float(earliest_stat_cert.get("t_cert_rel_sec", math.inf))
        elif raw_deliv_stat:
            stat_cert_epoch = raw.get("stat_cert_epoch")
            stat_cert_bound_scope = raw.get("stat_cert_bound_scope")
            stat_cert_t_rel = parse_safe_float(raw.get("T_stat_2pct", math.inf))
        else:
            stat_cert_epoch = None
            stat_cert_bound_scope = None
            stat_cert_t_rel = math.inf

        # Global certificate provenance strictly from `global_certificates` or delivered global arm fields
        if earliest_global_cert is not None:
            global_cert_epoch = earliest_global_cert.get("region_epoch")
            global_cert_bound_scope = earliest_global_cert.get("bound_scope", "global")
            global_cert_t_rel = parse_safe_float(earliest_global_cert.get("t_cert_rel_sec", math.inf))
        elif raw_deliv_g2:
            global_cert_epoch = raw.get("stat_cert_epoch", 0)
            global_cert_bound_scope = "global"
            global_cert_t_rel = parse_safe_float(raw.get("T_global_2pct", math.inf))
        else:
            global_cert_epoch = None
            global_cert_bound_scope = None
            global_cert_t_rel = math.inf

    # 4. Output availability time & incumbent timeline events
    out_t_raw = raw.get("output_t_available_rel_sec")
    out_t_rel = json_safe_float(parse_safe_float(out_t_raw)) if out_t_raw is not None else None
    raw_events = raw.get("incumbent_events", [])
    clean_events: List[List[Any]] = []
    if isinstance(raw_events, list):
        for pair in raw_events:
            if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                clean_events.append(
                    [
                        json_safe_float(parse_safe_float(pair[0])),
                        json_safe_float(parse_safe_float(pair[1])),
                    ]
                )

    return sanitize_json(
        {
            "domain_signature_hash": dom_sig,
            "achieved_primal_U": json_safe_float(u_val),
            "achieved_dual_L": json_safe_float(l_val),
            "actual_gap": json_safe_float(gap_val),
            "bound_scope": bound_scope,
            "stat_cert_epoch": int(stat_cert_epoch) if stat_cert_epoch is not None else None,
            "stat_cert_bound_scope": stat_cert_bound_scope,
            "stat_cert_t_rel_sec": json_safe_float(stat_cert_t_rel),
            "global_cert_epoch": int(global_cert_epoch) if global_cert_epoch is not None else None,
            "global_cert_bound_scope": global_cert_bound_scope,
            "global_cert_t_rel_sec": json_safe_float(global_cert_t_rel),
            "output_t_available_rel_sec": out_t_rel,
            "incumbent_events": clean_events,
            "bound_ledger_audit": bla,
            "epoch_summaries": ep_summaries,
            "cert_revoked_by_budget_contract_failure": bool(budget_failed),
        }
    )


# ---------------------------------------------------------------------------
# 5. Exact Frozen Primary Hypothesis Test: Welch-Satterthwaite + IUT + Holm
#    (GPT-6 Pro Round-5 §3.4 — Slash Choice Removed!)
# ---------------------------------------------------------------------------


def _welch_satterthwaite_one_sided_contrast(
    d_primary: np.ndarray,
    d_mixed: np.ndarray,
    y_base_primary: np.ndarray,
    y_base_mixed: np.ndarray,
    y_dyn_primary: np.ndarray,
    y_dyn_mixed: np.ndarray,
    *,
    practical_rel_threshold: float = PRIMARY_PRACTICAL_REL_THRESHOLD,
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 20261129,
) -> Dict[str, Any]:
    """Exact one-sided Welch-Satterthwaite paired studentized test for one comparator arm b vs D.

    Exact GPT-6 Pro §3.4 formulas:
      - `D_{fi}^{(b)} = (1/A) sum_{a=1}^A (Y_{b,fia} - Y_{D,fia})`
      - `Delta_hat_b = 0.5 * (mean(D_P) + mean(D_M))`
      - `v_f = s_f^2 / (4 * n_f)` where `s_f^2 = var(D_f, ddof=1)`
      - `T_b = Delta_hat_b / sqrt(v_P + v_M)`
      - `nu = (v_P + v_M)^2 / (v_P^2 / (n_P - 1) + v_M^2 / (n_M - 1))`
      - `p_b = 1 - F_{t_nu}(T_b) = scipy.stats.t.sf(T_b, df=nu)`

    Stratified target-level bootstrap 95% CI is computed strictly as a secondary robustness CI
    and NEVER used to produce primary p-values.
    """
    dp = np.asarray(d_primary, dtype=np.float64).ravel()
    dm = np.asarray(d_mixed, dtype=np.float64).ravel()
    n_p = int(dp.size)
    n_m = int(dm.size)
    if n_p < 2 or n_m < 2:
        raise ValueError(f"Need at least 2 base targets per regime, got n_P={n_p}, n_M={n_m}")
    if not (np.all(np.isfinite(dp)) and np.all(np.isfinite(dm))):
        raise ValueError("Non-finite contrast values passed to Welch-Satterthwaite test!")

    mean_p = float(np.mean(dp))
    mean_m = float(np.mean(dm))
    s2_p = float(np.var(dp, ddof=1))
    s2_m = float(np.var(dm, ddof=1))
    v_p = s2_p / (4.0 * float(n_p))
    v_m = s2_m / (4.0 * float(n_m))
    v_tot = v_p + v_m
    delta_hat = 0.5 * (mean_p + mean_m)

    if v_tot <= 0.0:
        se = 0.0
        nu = float((n_p - 1) + (n_m - 1))
        if delta_hat > 0.0:
            t_stat = math.inf
            p_val = 0.0
        elif delta_hat < 0.0:
            t_stat = -math.inf
            p_val = 1.0
        else:
            t_stat = 0.0
            p_val = 0.5
    else:
        se = math.sqrt(v_tot)
        t_stat = delta_hat / se
        denom_nu = (v_p * v_p) / float(n_p - 1) + (v_m * v_m) / float(n_m - 1)
        nu = (v_tot * v_tot) / denom_nu
        p_val = float(scipy_stats.t.sf(t_stat, df=nu))

    # Practical relative improvement on pooled equal-weighted capped mean
    pooled_base = 0.5 * (float(np.mean(y_base_primary)) + float(np.mean(y_base_mixed)))
    pooled_dyn = 0.5 * (float(np.mean(y_dyn_primary)) + float(np.mean(y_dyn_mixed)))
    rel_imp = (pooled_base - pooled_dyn) / pooled_base if pooled_base > 1e-12 else 0.0
    practical_met = bool(rel_imp >= float(practical_rel_threshold) - 1e-12)

    # Secondary robustness CI ONLY: stratified target-level bootstrap (keeping 4-archive vector intact)
    boot_ci: Optional[Dict[str, Any]] = None
    if int(n_bootstrap) > 0:
        rng = np.random.default_rng(int(bootstrap_seed))
        idx_p = rng.integers(0, n_p, size=(int(n_bootstrap), n_p))
        idx_m = rng.integers(0, n_m, size=(int(n_bootstrap), n_m))
        boot_deltas = 0.5 * (np.mean(dp[idx_p], axis=1) + np.mean(dm[idx_m], axis=1))
        lo, hi = np.quantile(boot_deltas, [0.025, 0.975]).tolist()
        boot_ci = {
            "method": "stratified_target_level_bootstrap_95pct_percentile_ci",
            "used_for_primary_p_value": False,
            "n_bootstrap": int(n_bootstrap),
            "seed": int(bootstrap_seed),
            "ci95_low": float(lo),
            "ci95_high": float(hi),
        }

    return {
        "n_primary_targets": n_p,
        "n_mixed_targets": n_m,
        "mean_D_primary": mean_p,
        "mean_D_mixed": mean_m,
        "s2_primary": s2_p,
        "s2_mixed": s2_m,
        "v_primary": v_p,
        "v_mixed": v_m,
        "delta_hat": delta_hat,
        "se_welch_satterthwaite": se,
        "T_stat": t_stat,
        "df_nu": nu,
        "p_value_one_sided": p_val,
        "pooled_capped_mean_comparator": pooled_base,
        "pooled_capped_mean_dynamic": pooled_dyn,
        "pooled_rel_improvement": rel_imp,
        "practical_10pct_threshold_met": practical_met,
        "secondary_robustness_bootstrap_ci_only": boot_ci,
    }


def compute_phase1b_primary_holm_tests(
    id_capped_y_by_regime: Mapping[str, Mapping[str, Any]],
    *,
    cap_sec: float = TOTAL_HORIZON_SEC,
    alpha: float = PRIMARY_HOLM_ALPHA,
    practical_rel_threshold: float = PRIMARY_PRACTICAL_REL_THRESHOLD,
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 20261129,
) -> Dict[str, Any]:
    """Compute exact frozen Phase 1B primary hypothesis tests (Welch-Satterthwaite + IUT + Holm).

    Args:
        id_capped_y_by_regime:
            Mapping `{"F_primary": {arm_name: array(n_P, n_arch)}, "F_mixed": {arm_name: array(n_M, n_arch)}}`.
            Values can be raw `T_{stat,2%}` (finite or `inf`) or already capped at `cap_sec`;
            this function strictly applies `Y = min(T_{stat,2%}, cap_sec)` elementwise.
            Accepts either canonical manifest arm IDs (`Dynamic-RstarQ`, `Rstar-Cut-Only`, ...)
            or concrete YA aliases (`Dynamic-YA-Q60`, `YA-Cut-Only`, ...).
    """
    for rid in ("F_primary", "F_mixed"):
        if rid not in id_capped_y_by_regime:
            raise ValueError(f"Missing required regime {rid!r} in id_capped_y_by_regime")

    def _normalize_regime(raw_map: Mapping[str, Any]) -> Dict[str, np.ndarray]:
        norm: Dict[str, np.ndarray] = {}
        for k, vals in raw_map.items():
            cid = resolve_canonical_arm_id(k)
            arr = np.asarray(vals, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[:, None]
            if arr.ndim != 2:
                raise ValueError(f"Arm {k!r} matrix must be 2D (n_targets, n_archives), got {arr.shape}")
            if np.any(np.isnan(arr)):
                raise ValueError(f"NaN encountered in primary endpoint array for arm {k!r}")
            capped = np.where(np.isfinite(arr), np.minimum(np.maximum(arr, 0.0), float(cap_sec)), float(cap_sec))
            norm[cid] = capped
        return norm

    reg_p = _normalize_regime(id_capped_y_by_regime["F_primary"])
    reg_m = _normalize_regime(id_capped_y_by_regime["F_mixed"])

    dyn_arm = "Dynamic-RstarQ"
    required_comparators = (
        "FullDom-Q120-LPComp",
        "NearestContext-LPComp",
        "Rstar-Cut-Only",
        "Monolithic-Static-RstarQ",
        "EpochMatched-Static-RstarQ",
        "CutGen-Portfolio",
    )
    for req in (dyn_arm,) + required_comparators:
        if req not in reg_p or req not in reg_m:
            raise ValueError(f"Missing required arm {req!r} across F_primary / F_mixed")

    y_dyn_p = reg_p[dyn_arm]
    y_dyn_m = reg_m[dyn_arm]
    y_dyn_p_avg = np.mean(y_dyn_p, axis=1)
    y_dyn_m_avg = np.mean(y_dyn_m, axis=1)

    pairwise_tests: Dict[str, Dict[str, Any]] = {}
    for c_idx, comp_arm in enumerate(required_comparators):
        y_b_p = reg_p[comp_arm]
        y_b_m = reg_m[comp_arm]
        if y_b_p.shape != y_dyn_p.shape or y_b_m.shape != y_dyn_m.shape:
            raise ValueError(
                f"Shape mismatch for comparator {comp_arm}: "
                f"P={y_b_p.shape} vs {y_dyn_p.shape}, M={y_b_m.shape} vs {y_dyn_m.shape}"
            )
        # D_{fi}^{(b)} = (1/A) sum_{a=1}^A (Y_{b,fia} - Y_{D,fia})
        d_p = np.mean(y_b_p - y_dyn_p, axis=1)
        d_m = np.mean(y_b_m - y_dyn_m, axis=1)
        pairwise_tests[comp_arm] = _welch_satterthwaite_one_sided_contrast(
            d_p,
            d_m,
            np.mean(y_b_p, axis=1),
            np.mean(y_b_m, axis=1),
            y_dyn_p_avg,
            y_dyn_m_avg,
            practical_rel_threshold=practical_rel_threshold,
            n_bootstrap=n_bootstrap,
            bootstrap_seed=int(bootstrap_seed) + 1009 * c_idx,
        )

    # Frozen IUT definitions (GPT-6 Pro §3.4)
    family_specs = (
        ("H1", ("FullDom-Q120-LPComp", "NearestContext-LPComp"), "intersection_union"),
        ("H2", ("Rstar-Cut-Only",), "single"),
        ("H3", ("Monolithic-Static-RstarQ", "EpochMatched-Static-RstarQ", "CutGen-Portfolio"), "intersection_union"),
    )
    raw_families: List[Dict[str, Any]] = []
    for hid, comps, rule in family_specs:
        comp_ps = {c: float(pairwise_tests[c]["p_value_one_sided"]) for c in comps}
        iut_p = max(comp_ps.values())
        min_rel_imp = min(float(pairwise_tests[c]["pooled_rel_improvement"]) for c in comps)
        pract_ok = all(bool(pairwise_tests[c]["practical_10pct_threshold_met"]) for c in comps)
        raw_families.append(
            {
                "hypothesis_id": hid,
                "dynamic_arm": dyn_arm,
                "comparator_arms": list(comps),
                "combination_rule": rule,
                "component_p_values": comp_ps,
                "iut_p_value": iut_p,
                "min_comparator_rel_improvement": min_rel_imp,
                "practical_10pct_threshold_met": pract_ok,
            }
        )

    # Exact Holm step-down on (p_1, p_2, p_3) at alpha = 0.05
    m_hyp = len(raw_families)
    order = sorted(range(m_hyp), key=lambda idx: (raw_families[idx]["iut_p_value"], idx))
    adj_p = [0.0] * m_hyp
    running_max = 0.0
    step_thresholds: Dict[str, float] = {}
    for rank, orig_idx in enumerate(order):
        mult = m_hyp - rank
        p_raw = float(raw_families[orig_idx]["iut_p_value"])
        running_max = min(1.0, max(running_max, mult * p_raw))
        adj_p[orig_idx] = running_max
        step_thresholds[raw_families[orig_idx]["hypothesis_id"]] = float(alpha) / float(mult)

    # Step-down rejection (equivalent to adj_p <= alpha)
    rejected = [False] * m_hyp
    still_rejecting = True
    for rank, orig_idx in enumerate(order):
        thr = float(alpha) / float(m_hyp - rank)
        if still_rejecting and float(raw_families[orig_idx]["iut_p_value"]) <= thr + 1e-15:
            rejected[orig_idx] = True
        else:
            still_rejecting = False

    holm_results: Dict[str, Dict[str, Any]] = {}
    for idx, fam in enumerate(raw_families):
        hid = fam["hypothesis_id"]
        sig_holm = bool(rejected[idx])
        confirmed = bool(sig_holm and fam["practical_10pct_threshold_met"])
        holm_results[hid] = {
            **fam,
            "holm_step_threshold": step_thresholds[hid],
            "holm_adjusted_p_value": float(adj_p[idx]),
            "statistically_significant_holm": sig_holm,
            "confirmed_stat_and_practical": confirmed,
        }

    return {
        "primary_test_method": "exact_one_sided_welch_satterthwaite_paired_studentized_t",
        "slash_choice_removed": True,
        "bootstrap_used_for_primary_p_value": False,
        "cap_sec": float(cap_sec),
        "fwer_alpha": float(alpha),
        "practical_rel_threshold": float(practical_rel_threshold),
        "n_primary_targets": int(y_dyn_p.shape[0]),
        "n_mixed_targets": int(y_dyn_m.shape[0]),
        "n_archives_per_regime": int(y_dyn_p.shape[1]),
        "pairwise_welch_satterthwaite": pairwise_tests,
        "holm_family_results": holm_results,
        "all_three_hypotheses_confirmed": all(
            holm_results[h]["confirmed_stat_and_practical"] for h in ("H1", "H2", "H3")
        ),
    }


# ---------------------------------------------------------------------------
# 6. Staged Cluster Execution Commands (Stage 1A, Stage 1B, Stage 2, Stage 3, Aggregate)
# ---------------------------------------------------------------------------


def _ensure_cluster_or_smoke(smoke: bool, allow_non_cluster_smoke: bool) -> str:
    node = socket.gethostname().split(".")[0]
    if (not smoke) and (not allow_non_cluster_smoke) and (node not in ALLOWED_CLUSTER_NODES):
        raise RuntimeError(
            f"Refusing non-smoke scientific run on non-cluster host {node!r}; "
            f"allowed pool={sorted(ALLOWED_CLUSTER_NODES)} (use --smoke --allow-non-cluster-smoke locally)."
        )
    return node


def _load_manifest_for_mode(smoke: bool) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    if smoke:
        return build_smoke_manifest(), None
    info = load_and_verify_historic_manifest()
    return info["manifest"], info


def _run_stage1_item(
    *,
    item: Dict[str, Any],
    work_dir: Path,
    time_limit: float,
    mip_rel_gap: float,
    run_id: str,
    manifest_content_sha256: str,
) -> Dict[str, Any]:
    out_path = work_dir / str(item["rel_output_path"])
    if out_path.exists():
        return _strict_load_json(out_path)

    t0 = time.perf_counter()
    sk = str(item.get("slice_kind", "ID"))
    inst = instantiate_phase1b_instance(
        instance_id=str(item["instance_id"] if "instance_id" in item else item["target_id"]),
        seed=int(item["seed"]),
        instance_params=item["instance_params"],
        slice_kind=sk,
        paired_id_target_id=item.get("paired_id_target_id"),
        expected_ood_region_g=item.get("ood_region_g"),
    )
    deadline = time.perf_counter() + float(time_limit)
    rec, tel = solve_milp_with_discovery(
        inst,
        time_limit=float(time_limit),
        mip_rel_gap=float(mip_rel_gap),
        random_seed=int(item["seed"]),
        warmstart_x=None,
        cut_constraints=None,
        is_restricted_domain=False,
        r_cut=0.0,
        r_target=FROZEN_R_TARGET,
        region_epoch=0,
        deadline_monotonic=deadline,
    )
    wall = time.perf_counter() - t0
    payload = sanitize_json(
        {
            "run_id": str(run_id),
            "manifest_content_sha256": str(manifest_content_sha256),
            "item": item,
            "truth_record": _truth_record_to_dict(rec),
            "incumbent_pool": [x.tolist() for x in tel.get("incumbent_pool", [])],
            "achieved_primal_U": json_safe_float(tel["achieved_primal_U"]),
            "achieved_dual_L": json_safe_float(tel["achieved_dual_L"]),
            "actual_gap": json_safe_float(tel["actual_gap"]),
            "mip_node_count": int(tel["mip_node_count"]),
            "observed_wall_sec": json_safe_float(wall),
            "solver_run_sec": json_safe_float(tel["solver_run_sec"]),
            "peak_rss_mb": json_safe_float(_peak_rss_mb()),
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    write_json_atomic(out_path, payload)
    return payload


FAILURE_LATCH_FILENAME = "budget_contract_failure_latch.json"
SHARD_BILLING_ACCOUNTING_BASIS = "max(worker_busy_core_sec, allocated_workers_x_shard_wall_sec)"


def failure_latch_path(work_dir: Path) -> Path:
    """Canonical run-scoped persistent budget-contract failure latch path inside `work_dir`."""
    return Path(work_dir).resolve() / "shard_receipts" / FAILURE_LATCH_FILENAME


def record_budget_contract_failure_latch(
    work_dir: Path,
    *,
    stage: str,
    source_id: str,
    n_budget_contract_failed: int,
    failed_keys: Sequence[str] = (),
    reason: Optional[str] = None,
) -> Dict[str, Any]:
    """Atomically record a run-scoped budget-contract failure latch under an exclusive flock (R6-P1-2)."""
    n_bf = int(n_budget_contract_failed)
    if n_bf <= 0 and not failed_keys:
        raise ValueError("record_budget_contract_failure_latch requires positive failure evidence")
    lpath = failure_latch_path(work_dir)
    lpath.parent.mkdir(parents=True, exist_ok=True)
    lock_path = lpath.with_suffix(lpath.suffix + ".lock")
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            if lpath.exists():
                cur = _strict_load_json(lpath)
            else:
                cur = {
                    "latch_tripped": False,
                    "total_budget_contract_failures": 0,
                    "failed_keys": [],
                    "events": [],
                }
            seen_keys = list(cur.get("failed_keys", []))
            for k in failed_keys:
                ks = str(k)
                if ks not in seen_keys:
                    seen_keys.append(ks)
            events = list(cur.get("events", []))
            events.append(
                {
                    "stage": str(stage),
                    "source_id": str(source_id),
                    "n_budget_contract_failed": max(n_bf, len(failed_keys)),
                    "failed_keys": [str(k) for k in failed_keys],
                    "reason": reason,
                    "recorded_utc": datetime.now(timezone.utc).isoformat(),
                }
            )
            eff_total = max(
                int(cur.get("total_budget_contract_failures", 0)) + n_bf,
                len(seen_keys),
                1,
            )
            payload = sanitize_json(
                {
                    "latch_tripped": True,
                    "total_budget_contract_failures": int(eff_total),
                    "n_budget_contract_failed": int(eff_total),
                    "failed_keys": seen_keys,
                    "events": events,
                    "updated_utc": datetime.now(timezone.utc).isoformat(),
                }
            )
            write_json_atomic(lpath, payload)
            return payload
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


class _Stage3BlockExecutionError(RuntimeError):
    """Raised when a Stage-3 block fails mid-execution, preserving its persisted failure receipt."""

    def __init__(self, message: str, block_receipt: Dict[str, Any]) -> None:
        super().__init__(message)
        self.block_receipt = block_receipt


def cmd_stage1_archive_shard(args: argparse.Namespace) -> int:
    node = _ensure_cluster_or_smoke(bool(args.smoke), bool(args.allow_non_cluster_smoke))
    manifest, _ = _load_manifest_for_mode(bool(args.smoke))
    plan = enumerate_phase1b_execution_plan(manifest, expect_full_confirmation=not args.smoke)
    items = plan["stage1_archive_items"]
    start = max(0, int(args.start))
    end = min(len(items), int(args.end) if args.end is not None else len(items))
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    tl = 5.0 if args.smoke else float(args.time_limit)

    t0_mono = time.monotonic()
    t0_perf = time.perf_counter()
    eff_workers = max(1, min(int(args.workers), MAX_WORKERS_PER_NODE))
    completed_wall_sum = 0.0
    failed_wall_sum = 0.0
    failures: List[Dict[str, Any]] = []

    def _work(idx: int) -> Tuple[int, float, bool, Optional[str]]:
        t_item0 = time.perf_counter()
        try:
            res = _run_stage1_item(
                item=items[idx],
                work_dir=work_dir,
                time_limit=tl,
                mip_rel_gap=FROZEN_MIP_REL_GAP,
                run_id=str(args.run_id),
                manifest_content_sha256=plan["manifest_content_sha256"],
            )
            elapsed = max(0.0, time.perf_counter() - t_item0)
            wsec = max(parse_safe_float(res["observed_wall_sec"]), elapsed)
            return idx, wsec, False, None
        except Exception as exc:
            elapsed = max(0.0, time.perf_counter() - t_item0)
            return idx, elapsed, True, repr(exc)

    with ThreadPoolExecutor(max_workers=eff_workers) as pool:
        futs = [pool.submit(_work, idx) for idx in range(start, end)]
        for fut in as_completed(futs):
            idx, wsec, is_failed, err = fut.result()
            if is_failed:
                failed_wall_sum += wsec
                failures.append({"item_index": idx, "elapsed_wall_sec": wsec, "error": err})
            else:
                completed_wall_sum += wsec

    total_worker_wall_sec = completed_wall_sum + failed_wall_sum
    shard_wall_sec = max(0.0, time.monotonic() - t0_mono, time.perf_counter() - t0_perf)
    billable_core_sec = max(total_worker_wall_sec, float(eff_workers) * shard_wall_sec)
    receipt = sanitize_json(
        {
            "stage": "stage1-archive-shard",
            "status": "complete" if not failures else "failed",
            "node": node,
            "start": start,
            "end": end,
            "eff_workers": eff_workers,
            "n_items": end - start,
            "n_failures": len(failures),
            "n_budget_contract_failed": 0,
            "failures": failures,
            "completed_item_wall_sec": completed_wall_sum,
            "failed_item_wall_sec": failed_wall_sum,
            "sum_item_wall_sec": total_worker_wall_sec,
            "sum_item_core_hours": total_worker_wall_sec / 3600.0,
            "shard_wall_sec": shard_wall_sec,
            "billable_core_sec": billable_core_sec,
            "billable_core_hours": billable_core_sec / 3600.0,
            "accounting_basis": SHARD_BILLING_ACCOUNTING_BASIS,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    write_json_atomic(
        work_dir / "shard_receipts" / f"stage1_archive_{start:04d}_{end:04d}.json", receipt
    )
    print(json.dumps(receipt), flush=True)
    return 0 if not failures else 1


def cmd_stage1_target_ref_shard(args: argparse.Namespace) -> int:
    node = _ensure_cluster_or_smoke(bool(args.smoke), bool(args.allow_non_cluster_smoke))
    manifest, _ = _load_manifest_for_mode(bool(args.smoke))
    plan = enumerate_phase1b_execution_plan(manifest, expect_full_confirmation=not args.smoke)
    items = plan["stage1_target_ref_items"]
    start = max(0, int(args.start))
    end = min(len(items), int(args.end) if args.end is not None else len(items))
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    tl = 5.0 if args.smoke else float(args.time_limit)

    t0_mono = time.monotonic()
    t0_perf = time.perf_counter()
    eff_workers = max(1, min(int(args.workers), MAX_WORKERS_PER_NODE))
    completed_wall_sum = 0.0
    failed_wall_sum = 0.0
    failures: List[Dict[str, Any]] = []

    def _work(idx: int) -> Tuple[int, float, bool, Optional[str]]:
        t_item0 = time.perf_counter()
        try:
            res = _run_stage1_item(
                item=items[idx],
                work_dir=work_dir,
                time_limit=tl,
                mip_rel_gap=FROZEN_MIP_REL_GAP,
                run_id=str(args.run_id),
                manifest_content_sha256=plan["manifest_content_sha256"],
            )
            elapsed = max(0.0, time.perf_counter() - t_item0)
            wsec = max(parse_safe_float(res["observed_wall_sec"]), elapsed)
            return idx, wsec, False, None
        except Exception as exc:
            elapsed = max(0.0, time.perf_counter() - t_item0)
            return idx, elapsed, True, repr(exc)

    with ThreadPoolExecutor(max_workers=eff_workers) as pool:
        futs = [pool.submit(_work, idx) for idx in range(start, end)]
        for fut in as_completed(futs):
            idx, wsec, is_failed, err = fut.result()
            if is_failed:
                failed_wall_sum += wsec
                failures.append({"target_ref_index": idx, "elapsed_wall_sec": wsec, "error": err})
            else:
                completed_wall_sum += wsec

    total_worker_wall_sec = completed_wall_sum + failed_wall_sum
    shard_wall_sec = max(0.0, time.monotonic() - t0_mono, time.perf_counter() - t0_perf)
    billable_core_sec = max(total_worker_wall_sec, float(eff_workers) * shard_wall_sec)
    receipt = sanitize_json(
        {
            "stage": "stage1-target-ref-shard",
            "status": "complete" if not failures else "failed",
            "node": node,
            "start": start,
            "end": end,
            "eff_workers": eff_workers,
            "n_items": end - start,
            "n_failures": len(failures),
            "n_budget_contract_failed": 0,
            "failures": failures,
            "completed_item_wall_sec": completed_wall_sum,
            "failed_item_wall_sec": failed_wall_sum,
            "sum_item_wall_sec": total_worker_wall_sec,
            "sum_item_core_hours": total_worker_wall_sec / 3600.0,
            "shard_wall_sec": shard_wall_sec,
            "billable_core_sec": billable_core_sec,
            "billable_core_hours": billable_core_sec / 3600.0,
            "accounting_basis": SHARD_BILLING_ACCOUNTING_BASIS,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    write_json_atomic(
        work_dir / "shard_receipts" / f"stage1_target_ref_{start:04d}_{end:04d}.json", receipt
    )
    print(json.dumps(receipt), flush=True)
    return 0 if not failures else 1


def _fit_and_save_one_archive_stage2(
    *,
    arch_item: Dict[str, Any],
    work_dir: Path,
    smoke: bool,
    run_id: str,
    manifest_content_sha256: str,
) -> Dict[str, Any]:
    """Fit 60/60 calibrated bundle AND strictly isolated Q120 & NN120 artifacts for one archive."""
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    aid = str(arch_item["archive_id"])
    rid = str(arch_item["regime_id"])
    model_dir = work_dir / str(arch_item["rel_model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)

    train_insts: List[TrackACFLPInstance] = []
    train_ctxs: List[StructuredContext] = []
    train_sols: List[np.ndarray] = []
    train_ids: List[str] = []
    train_seeds: List[int] = []
    train_archive_sec = 0.0

    for row in arch_item["train_items"]:
        s1 = _strict_load_json(work_dir / str(row["rel_output_path"]))
        tr = _truth_record_from_dict(s1["truth_record"])
        if tr.primal_solution is None:
            raise RuntimeError(f"Archive train task {row['instance_id']} lacks primal solution!")
        inst = instantiate_phase1b_instance(
            instance_id=str(row["instance_id"]),
            seed=int(row["seed"]),
            instance_params=row["instance_params"],
            slice_kind="ID",
        )
        train_insts.append(inst)
        train_ctxs.append(build_structured_context(inst))
        train_sols.append(tr.primal_solution.copy())
        train_ids.append(str(row["instance_id"]))
        train_seeds.append(int(row["seed"]))
        train_archive_sec += parse_safe_float(s1["observed_wall_sec"])

    cal_insts: List[TrackACFLPInstance] = []
    cal_ctxs: List[StructuredContext] = []
    cal_sols: List[np.ndarray] = []
    cal_truths: List[TruthRecord] = []
    cal_pools: List[List[np.ndarray]] = []
    cal_ids: List[str] = []
    cal_seeds: List[int] = []
    cal_archive_sec = 0.0

    for row in arch_item["cal_items"]:
        s1 = _strict_load_json(work_dir / str(row["rel_output_path"]))
        tr = _truth_record_from_dict(s1["truth_record"])
        inst = instantiate_phase1b_instance(
            instance_id=str(row["instance_id"]),
            seed=int(row["seed"]),
            instance_params=row["instance_params"],
            slice_kind="ID",
        )
        cal_insts.append(inst)
        cal_ctxs.append(build_structured_context(inst))
        cal_truths.append(tr)
        if tr.primal_solution is not None:
            cal_sols.append(tr.primal_solution.copy())
        cal_pools.append([np.asarray(v, dtype=np.float64) for v in s1.get("incumbent_pool", [])])
        cal_ids.append(str(row["instance_id"]))
        cal_seeds.append(int(row["seed"]))
        cal_archive_sec += parse_safe_float(s1["observed_wall_sec"])

    if not set(train_ids).isdisjoint(set(cal_ids)) or not set(train_seeds).isdisjoint(set(cal_seeds)):
        raise AssertionError(f"Train/cal leakage in archive {aid}!")

    # --- A. Strictly 60/60 calibrated pipeline (train[:60] -> L1, scales, Q60; cal[:60] -> q_hat) ---
    max_rank = 4 if smoke else 8
    l1 = L1ParametricLaw(max_rank=max_rank, ridge_alpha=1.0, min_std=0.03)
    l1_cost = l1.fit(
        train_ctxs,
        train_sols,
        encode_fn=None,
        rng=make_rng(_deterministic_seed("p1b_s2_l1", rid, aid, smoke)),
    )

    scales = freeze_binary_aggregate_scales_on_train_fold(
        train_insts,
        train_ctxs,
        train_sols,
        ridge_alpha=1.0,
        max_rank=max_rank,
        min_std=0.03,
        tail_quantile=0.90,
        s_ind_floor=0.15,
        s_pair_floor=0.15,
        s_total_floor=0.50,
    )

    l2n_epochs = 16 if smoke else 120
    l2n_steps = 6 if smoke else 16
    l2n_hidden = 32 if smoke else 64
    l2n_r = 4 if smoke else 6
    q60 = L2NeuralCFM(
        space_mode="latent_r",
        latent_r=l2n_r,
        hidden_dim=l2n_hidden,
        n_epochs=l2n_epochs,
        ode_solver="heun",
        ode_steps=l2n_steps,
    )
    q60_cost = q60.fit(
        train_ctxs,
        train_sols,
        encode_fn=None,
        rng=make_rng(_deterministic_seed("p1b_s2_q60", rid, aid, smoke)),
    )
    q60_state_before = compute_generator_state_hash(q60, train_ctxs[0])

    eff_delta = 0.20 if smoke else 0.05
    cal_summary = calibrate_common_pool_y_yp_ya(
        cal_insts,
        cal_truths,
        cal_pools,
        l1,
        s_ind=float(scales["s_ind"]),
        s_pair=float(scales["s_pair"]),
        s_total=float(scales["s_total"]),
        r_cut=FROZEN_R_CUT,
        delta_cut=eff_delta,
        beta_cal=0.05,
        cal_instance_ids=cal_ids,
    )

    bundle_60_60 = {
        "artifact_kind": "bundle_60_60",
        "contains_q120": False,
        "regime_id": rid,
        "archive_id": aid,
        "n_train": len(train_ctxs),
        "n_cal": len(cal_ctxs),
        "train_instance_ids": list(train_ids),
        "cal_instance_ids": list(cal_ids),
        "train_seeds_sha256": hashlib.sha256(json.dumps(train_seeds).encode("utf-8")).hexdigest(),
        "cal_seeds_sha256": hashlib.sha256(json.dumps(cal_seeds).encode("utf-8")).hexdigest(),
        "l1_model": l1,
        "q60_model": q60,
        "q60_state_hash": q60_state_before,
        "scales": {
            "s_ind": float(scales["s_ind"]),
            "s_pair": float(scales["s_pair"]),
            "s_total": float(scales["s_total"]),
        },
        "calibration": cal_summary,
    }
    bundle_path = work_dir / str(arch_item["rel_bundle_60_60_path"])
    tmp_b = bundle_path.with_suffix(".pkl.tmp")
    with tmp_b.open("wb") as fh:
        pickle.dump(bundle_60_60, fh)
    tmp_b.replace(bundle_path)

    # --- B. Strictly Isolated Q120 (all 120 source tasks -> q120_only.pkl ONLY!) ---
    all_ctxs_120: List[StructuredContext] = list(train_ctxs)
    all_sols_120: List[np.ndarray] = list(train_sols)
    all_ids_120: List[str] = list(train_ids)
    all_seeds_120: List[int] = list(train_seeds)
    for c_ctx, c_tr, c_id, c_seed in zip(cal_ctxs, cal_truths, cal_ids, cal_seeds):
        if c_tr.primal_solution is not None:
            all_ctxs_120.append(c_ctx)
            all_sols_120.append(c_tr.primal_solution.copy())
            all_ids_120.append(c_id)
            all_seeds_120.append(c_seed)

    q120 = L2NeuralCFM(
        space_mode="latent_r",
        latent_r=l2n_r,
        hidden_dim=l2n_hidden,
        n_epochs=l2n_epochs,
        ode_solver="heun",
        ode_steps=l2n_steps,
    )
    q120_cost = q120.fit(
        all_ctxs_120,
        all_sols_120,
        encode_fn=None,
        rng=make_rng(_deterministic_seed("p1b_s2_q120_isolated", rid, aid, smoke)),
    )
    q120_state = compute_generator_state_hash(q120, train_ctxs[0])
    # Verify Q60 was NEVER touched by Q120 training
    if compute_generator_state_hash(q60, train_ctxs[0]) != q60_state_before:
        raise AssertionError("Q60 state mutated while fitting isolated Q120!")

    q120_payload = {
        "artifact_kind": "q120_only",
        "isolated_from_bundle_60_60": True,
        "regime_id": rid,
        "archive_id": aid,
        "n_train_tasks": len(all_ctxs_120),
        "all_120_instance_ids": all_ids_120,
        "all_120_seeds_sha256": hashlib.sha256(json.dumps(all_seeds_120).encode("utf-8")).hexdigest(),
        "q120_model": q120,
        "q120_state_hash": q120_state,
    }
    q120_path = work_dir / str(arch_item["rel_q120_only_path"])
    tmp_q = q120_path.with_suffix(".pkl.tmp")
    with tmp_q.open("wb") as fh:
        pickle.dump(q120_payload, fh)
    tmp_q.replace(q120_path)

    # --- C. Strictly Isolated NN120 Retrieval Index (nn120_archive.pkl ONLY!) ---
    nn120_payload = {
        "artifact_kind": "nn120_archive",
        "isolated_from_bundle_60_60": True,
        "regime_id": rid,
        "archive_id": aid,
        "n_archive_tasks": len(all_ctxs_120),
        "archive_instance_ids": all_ids_120,
        "archive_contexts": all_ctxs_120,
        "archive_solutions": all_sols_120,
    }
    nn_path = work_dir / str(arch_item["rel_nn120_archive_path"])
    tmp_n = nn_path.with_suffix(".pkl.tmp")
    with tmp_n.open("wb") as fh:
        pickle.dump(nn120_payload, fh)
    tmp_n.replace(nn_path)

    total_wall = time.perf_counter() - t0
    receipt = sanitize_json(
        {
            "run_id": str(run_id),
            "manifest_content_sha256": str(manifest_content_sha256),
            "regime_id": rid,
            "archive_id": aid,
            "n_train": len(train_ctxs),
            "n_cal": len(cal_ctxs),
            "n_all_120_used_for_isolated_q120_and_nn": len(all_ctxs_120),
            "q60_state_hash": q60_state_before,
            "q120_state_hash": q120_state,
            "q120_distinct_from_q60": bool(q120_state != q60_state_before),
            "bundle_60_60_sha256": _file_sha256(bundle_path),
            "q120_only_sha256": _file_sha256(q120_path),
            "nn120_archive_sha256": _file_sha256(nn_path),
            "scales": bundle_60_60["scales"],
            "q_hat_YA": cal_summary["geometries"]["YA"]["split_conformal"]["q_hat"],
            "q_hat_Y": cal_summary["geometries"]["Y"]["split_conformal"]["q_hat"],
            "q_hat_YA_pac": cal_summary["geometries"]["YA"]["pac_binomial"]["q_hat"],
            "q_YP_le_q_YA_ok": cal_summary["q_YP_le_q_YA_split_conformal_ok"],
            "offline_costs": {
                "train_archive_sec": train_archive_sec,
                "cal_archive_sec": cal_archive_sec,
                "l1_fit_sec": float(l1_cost.offline_fit_sec),
                "oof_scale_sec": float(scales["wall_sec"]),
                "q60_fit_sec": float(q60_cost.offline_fit_sec),
                "q120_fit_sec": float(q120_cost.offline_fit_sec),
                "calibration_wall_sec": float(cal_summary["calibration_wall_sec"]),
                "stage2_total_wall_sec": float(total_wall),
            },
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    write_json_atomic(work_dir / str(arch_item["rel_receipt_path"]), receipt)
    return receipt


def cmd_stage2_fit_cal(args: argparse.Namespace) -> int:
    node = _ensure_cluster_or_smoke(bool(args.smoke), bool(args.allow_non_cluster_smoke))
    manifest, _ = _load_manifest_for_mode(bool(args.smoke))
    plan = enumerate_phase1b_execution_plan(manifest, expect_full_confirmation=not args.smoke)
    items = plan["stage2_archive_items"]
    start = max(0, int(args.start))
    end = min(len(items), int(args.end) if args.end is not None else len(items))
    work_dir = Path(args.work_dir).resolve()
    t0_mono = time.monotonic()
    t0_perf = time.perf_counter()

    receipts = []
    completed_wall_sum = 0.0
    failed_wall_sum = 0.0
    failures: List[Dict[str, Any]] = []
    for idx in range(start, end):
        t_item0 = time.perf_counter()
        try:
            r = _fit_and_save_one_archive_stage2(
                arch_item=items[idx],
                work_dir=work_dir,
                smoke=bool(args.smoke),
                run_id=str(args.run_id),
                manifest_content_sha256=plan["manifest_content_sha256"],
            )
            elapsed = max(0.0, time.perf_counter() - t_item0)
            completed_wall_sum += max(
                parse_safe_float(r["offline_costs"]["stage2_total_wall_sec"]), elapsed
            )
            receipts.append(r)
        except Exception as exc:
            elapsed = max(0.0, time.perf_counter() - t_item0)
            failed_wall_sum += elapsed
            failures.append({"archive_index": idx, "elapsed_wall_sec": elapsed, "error": repr(exc)})

    total_worker_wall_sec = completed_wall_sum + failed_wall_sum
    shard_wall_sec = max(0.0, time.monotonic() - t0_mono, time.perf_counter() - t0_perf)
    billable_core_sec = max(total_worker_wall_sec, shard_wall_sec)
    out = sanitize_json(
        {
            "stage": "stage2-fit-cal",
            "status": "complete" if not failures else "failed",
            "node": node,
            "start": start,
            "end": end,
            "eff_workers": 1,
            "n_archives": len(receipts),
            "n_failures": len(failures),
            "n_budget_contract_failed": 0,
            "failures": failures,
            "completed_stage2_wall_sec": completed_wall_sum,
            "failed_stage2_wall_sec": failed_wall_sum,
            "sum_stage2_wall_sec": total_worker_wall_sec,
            "sum_stage2_core_hours": total_worker_wall_sec / 3600.0,
            "shard_wall_sec": shard_wall_sec,
            "billable_core_sec": billable_core_sec,
            "billable_core_hours": billable_core_sec / 3600.0,
            "accounting_basis": SHARD_BILLING_ACCOUNTING_BASIS,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    write_json_atomic(work_dir / "shard_receipts" / f"stage2_fit_cal_{start:02d}_{end:02d}.json", out)
    print(json.dumps(out), flush=True)
    return 0 if not failures else 1


def _run_one_stage3_target_block(
    *,
    block: Dict[str, Any],
    work_dir: Path,
    config: DynamicProtocolConfig,
    run_id: str,
    manifest_content_sha256: str,
) -> Dict[str, Any]:
    t_b0 = time.perf_counter()
    rid = str(block["regime_id"])
    aid = str(block["archive_id"])
    tid = str(block["target_id"])
    pair_tid = str(block["paired_id_target_id"])
    sk = str(block["slice_kind"])
    is_exch = bool(block["is_exchangeable_id"])
    arm_order = list(block["arm_order"])

    arm_records: List[Dict[str, Any]] = []
    n_budget_failed = 0
    budget_failed_keys: List[str] = []
    block_error: Optional[str] = None
    block_receipt: Optional[Dict[str, Any]] = None

    try:
        # Load verified target reference (ex-post L_ref ONLY — NEVER passed into online arms!)
        tref = _strict_load_json(work_dir / str(block["target_ref_rel_path"]))
        l_ref = parse_safe_float(tref.get("achieved_dual_L", math.inf))

        inst = instantiate_phase1b_instance(
            instance_id=tid,
            seed=int(block["seed"]),
            instance_params=block["instance_params"],
            slice_kind=sk,
            paired_id_target_id=pair_tid,
            expected_ood_region_g=block.get("ood_region_g"),
        )
        ctx = build_structured_context(inst)

        for pos, arm_id in enumerate(arm_order):
            out_path = work_dir / arm_run_rel_output_path(rid, aid, tid, sk, arm_id)
            if out_path.exists():
                rec = _strict_load_json(out_path)
            else:
                rec = execute_single_phase1b_arm(
                    arm_id=arm_id,
                    inst=inst,
                    ctx=ctx,
                    work_dir=work_dir,
                    regime_id=rid,
                    archive_id=aid,
                    target_id=tid,
                    paired_id_target_id=pair_tid,
                    slice_kind=sk,
                    base_seed=int(block["seed"]),
                    l_ref=l_ref,
                    config=config,
                    execution_position=pos,
                    block_arm_order=arm_order,
                    is_exchangeable_id=is_exch,
                )
                write_json_atomic(out_path, rec)
            if rec.get("budget_contract_failed"):
                n_budget_failed += 1
                bfk = str(rec.get("arm_run_key") or arm_run_key(rid, aid, tid, sk, arm_id))
                budget_failed_keys.append(bfk)
                # Persist run-scoped failure latch IMMEDIATELY upon observing a failed arm (do NOT wait for block end!)
                record_budget_contract_failure_latch(
                    work_dir,
                    stage="stage3-eval-arm",
                    source_id=str(arm_run_rel_output_path(rid, aid, tid, sk, arm_id)),
                    n_budget_contract_failed=1,
                    failed_keys=[bfk],
                    reason=str(rec.get("budget_contract_failure_reason") or "budget_contract_failed_in_arm"),
                )
            arm_records.append(rec)
    except Exception as exc:
        block_error = repr(exc)
    finally:
        block_wall = max(0.0, time.perf_counter() - t_b0)
        sum_arm_wall = sum(
            parse_safe_float(r.get("observed_wall_sec", 0.0)) for r in arm_records
        )
        billable_block_wall = max(block_wall, sum_arm_wall)
        if block_error is not None:
            b_status = "failed_exception"
        elif n_budget_failed > 0:
            b_status = "failed_health_gate"
        else:
            b_status = "complete"
        block_receipt = sanitize_json(
            {
                "run_id": str(run_id),
                "manifest_content_sha256": str(manifest_content_sha256),
                "block_index": int(block["block_index"]),
                "status": b_status,
                "error": block_error,
                "regime_id": rid,
                "archive_id": aid,
                "target_id": tid,
                "slice_kind": sk,
                "is_exchangeable_id": is_exch,
                "arm_order": arm_order,
                "n_arms_completed": len(arm_records),
                "n_budget_contract_failed": int(n_budget_failed),
                "budget_contract_failed_keys": budget_failed_keys,
                "sum_arm_observed_wall_sec": sum_arm_wall,
                "block_wall_sec": block_wall,
                "billable_block_wall_sec": billable_block_wall,
                "completed_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
        write_json_atomic(work_dir / str(block["rel_block_receipt_path"]), block_receipt)

    if block_error is not None:
        assert block_receipt is not None
        raise _Stage3BlockExecutionError(block_error, block_receipt)
    assert block_receipt is not None
    return block_receipt


def cmd_stage3_eval_shard(args: argparse.Namespace) -> int:
    node = _ensure_cluster_or_smoke(bool(args.smoke), bool(args.allow_non_cluster_smoke))
    manifest, _ = _load_manifest_for_mode(bool(args.smoke))
    plan = enumerate_phase1b_execution_plan(manifest, expect_full_confirmation=not args.smoke)
    blocks = plan["target_blocks"]
    start = max(0, int(args.start))
    end = min(len(blocks), int(args.end) if args.end is not None else len(blocks))
    work_dir = Path(args.work_dir).resolve()
    cfg = _protocol_config(bool(args.smoke))
    t0_mono = time.monotonic()
    t0_perf = time.perf_counter()
    eff_workers = max(1, min(int(args.workers), MAX_WORKERS_PER_NODE))

    completed_arm_wall = 0.0
    completed_block_wall = 0.0
    failed_worker_wall = 0.0
    n_budget_failed = 0
    budget_failed_keys: List[str] = []
    failures: List[Dict[str, Any]] = []

    def _work(idx: int) -> Tuple[int, float, float, int, List[str], bool, Optional[str]]:
        t_w0 = time.perf_counter()
        try:
            br = _run_one_stage3_target_block(
                block=blocks[idx],
                work_dir=work_dir,
                config=cfg,
                run_id=str(args.run_id),
                manifest_content_sha256=plan["manifest_content_sha256"],
            )
            elapsed = max(0.0, time.perf_counter() - t_w0)
            arm_w = parse_safe_float(br["sum_arm_observed_wall_sec"])
            blk_w = max(parse_safe_float(br.get("billable_block_wall_sec", br["block_wall_sec"])), elapsed, arm_w)
            return (
                idx,
                arm_w,
                blk_w,
                int(br["n_budget_contract_failed"]),
                list(br.get("budget_contract_failed_keys", [])),
                False,
                None,
            )
        except _Stage3BlockExecutionError as bexc:
            elapsed = max(0.0, time.perf_counter() - t_w0)
            br = bexc.block_receipt
            arm_w = parse_safe_float(br.get("sum_arm_observed_wall_sec", 0.0))
            blk_w = max(parse_safe_float(br.get("billable_block_wall_sec", br.get("block_wall_sec", 0.0))), elapsed, arm_w)
            return (
                idx,
                arm_w,
                blk_w,
                int(br.get("n_budget_contract_failed", 0)),
                list(br.get("budget_contract_failed_keys", [])),
                True,
                str(bexc),
            )
        except Exception as exc:
            elapsed = max(0.0, time.perf_counter() - t_w0)
            return idx, 0.0, elapsed, 0, [], True, repr(exc)

    with ThreadPoolExecutor(max_workers=eff_workers) as pool:
        futs = [pool.submit(_work, idx) for idx in range(start, end)]
        for fut in as_completed(futs):
            idx, arm_w, blk_w, bf, bf_keys, is_failed, err = fut.result()
            n_budget_failed += bf
            budget_failed_keys.extend(bf_keys)
            if is_failed:
                failed_worker_wall += blk_w
                completed_arm_wall += arm_w
                failures.append(
                    {
                        "block_index": idx,
                        "elapsed_wall_sec": blk_w,
                        "completed_arm_wall_sec": arm_w,
                        "n_budget_contract_failed": bf,
                        "error": err,
                    }
                )
            else:
                completed_arm_wall += arm_w
                completed_block_wall += blk_w

    shard_wall_sec = max(0.0, time.monotonic() - t0_mono, time.perf_counter() - t0_perf)
    total_worker_wall_sec = completed_block_wall + failed_worker_wall
    sum_arm_incl_failed_sec = max(completed_arm_wall, total_worker_wall_sec)
    billable_core_sec = max(total_worker_wall_sec, float(eff_workers) * shard_wall_sec)
    if n_budget_failed > 0:
        status_str = "failed_health_gate"
    elif failures:
        status_str = "failed"
    else:
        status_str = "complete"
    shard_rel = f"shard_receipts/stage3_eval_{start:04d}_{end:04d}.json"

    receipt = sanitize_json(
        {
            "stage": "stage3-eval-shard",
            "status": status_str,
            "node": node,
            "start": start,
            "end": end,
            "eff_workers": eff_workers,
            "n_blocks": end - start,
            "n_arm_runs_expected": (end - start) * 10,
            "n_failures": len(failures),
            "n_budget_contract_failed": int(n_budget_failed),
            "budget_contract_failed_keys": budget_failed_keys,
            "failures": failures,
            "completed_arm_observed_wall_sec": completed_arm_wall,
            "failed_worker_wall_sec": failed_worker_wall,
            "total_worker_wall_sec": total_worker_wall_sec,
            "sum_arm_observed_wall_sec": sum_arm_incl_failed_sec,
            "sum_arm_core_hours": sum_arm_incl_failed_sec / 3600.0,
            "shard_wall_sec": shard_wall_sec,
            "billable_core_sec": billable_core_sec,
            "billable_core_hours": billable_core_sec / 3600.0,
            "accounting_basis": SHARD_BILLING_ACCOUNTING_BASIS,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    write_json_atomic(work_dir / shard_rel, receipt)
    if n_budget_failed > 0:
        record_budget_contract_failure_latch(
            work_dir,
            stage="stage3-eval-shard",
            source_id=shard_rel,
            n_budget_contract_failed=n_budget_failed,
            failed_keys=budget_failed_keys,
            reason="budget_contract_failed_in_stage3_eval_shard",
        )
    print(json.dumps(receipt), flush=True)
    return 0 if (not failures and n_budget_failed == 0) else 1


def aggregate_phase1b_results(
    *,
    work_dir: Path,
    manifest: Dict[str, Any],
    run_id: str,
    smoke: bool,
    summary_out: Optional[Path] = None,
    admission_ledger_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Aggregate all Phase 1B receipts, verify 0 missing/duplicate keys & 0 budget failures,
    enforce explicit ID/OOD exchangeability contract, reconcile complete settled/shard billing
    against the 130h cap, and run frozen Welch-Satterthwaite Holm tests."""
    plan = enumerate_phase1b_execution_plan(manifest, expect_full_confirmation=not smoke)
    cfg = _protocol_config(smoke)

    # 1. Verify & load all Stage-3 arm runs
    loaded_by_key: Dict[str, Dict[str, Any]] = {}
    missing_keys: List[str] = []
    budget_failed_keys: List[str] = []
    invalid_30s_keys: List[str] = []
    online_wall_sec = 0.0

    for entry in plan["arm_run_entries"]:
        p = work_dir / str(entry["rel_output_path"])
        if not p.exists():
            missing_keys.append(entry["key"])
            continue
        rec = _strict_load_json(p)
        if rec.get("arm_run_key") != entry["key"]:
            raise AssertionError(
                f"Arm-run key mismatch inside {p}: {rec.get('arm_run_key')!r} != {entry['key']!r}"
            )
        loaded_by_key[entry["key"]] = rec
        online_wall_sec += parse_safe_float(rec.get("observed_wall_sec", 0.0))
        if rec.get("budget_contract_failed"):
            budget_failed_keys.append(entry["key"])
        if not rec.get("valid_30s_service_result", False):
            invalid_30s_keys.append(entry["key"])

    if missing_keys:
        raise RuntimeError(
            f"Incomplete Phase 1B cohort: {len(missing_keys)} missing arm-run keys (e.g. {missing_keys[:5]})"
        )

    # 2. Compute completed-item subtotal (clearly labeled subtotal of saved outputs ONLY)
    s1_arch_sec = sum(
        parse_safe_float(_strict_load_json(work_dir / str(it["rel_output_path"]))["observed_wall_sec"])
        for it in plan["stage1_archive_items"]
        if (work_dir / str(it["rel_output_path"])).exists()
    )
    s1_tgt_sec = sum(
        parse_safe_float(_strict_load_json(work_dir / str(it["rel_output_path"]))["observed_wall_sec"])
        for it in plan["stage1_target_ref_items"]
        if (work_dir / str(it["rel_output_path"])).exists()
    )
    s2_sec = sum(
        parse_safe_float(
            _strict_load_json(work_dir / str(it["rel_receipt_path"]))["offline_costs"]["stage2_total_wall_sec"]
        )
        for it in plan["stage2_archive_items"]
        if (work_dir / str(it["rel_receipt_path"])).exists()
    )
    completed_items_subtotal_ch = (s1_arch_sec + s1_tgt_sec + s2_sec + online_wall_sec) / 3600.0

    # 2b. Reconcile against ALL worker shard receipts (incl. exceptions, startup, teardown) & latch
    shard_receipts_dir = work_dir / "shard_receipts"
    n_shard_receipts_loaded = 0
    shard_billable_ch = 0.0
    shard_failed_worker_ch = 0.0
    shard_n_failures = 0
    shard_n_budget_failed = 0
    latch_tripped = False
    latch_bf_count = 0
    stage_covered_indices: Dict[str, set[int]] = {
        "stage1-archive-shard": set(),
        "stage1-target-ref-shard": set(),
        "stage2-fit-cal": set(),
        "stage3-eval-shard": set(),
    }

    if shard_receipts_dir.exists():
        for sp in sorted(shard_receipts_dir.glob("*.json")):
            if sp.name == FAILURE_LATCH_FILENAME:
                ldata = _strict_load_json(sp)
                latch_tripped = bool(ldata.get("latch_tripped", False))
                latch_bf_count = int(
                    ldata.get(
                        "total_budget_contract_failures",
                        ldata.get("n_budget_contract_failed", 0),
                    )
                )
                continue
            sdata = _strict_load_json(sp)
            n_shard_receipts_loaded += 1
            st_name = str(sdata.get("stage", ""))
            if st_name in stage_covered_indices and "start" in sdata and "end" in sdata:
                s_lo, s_hi = int(sdata["start"]), int(sdata["end"])
                if s_hi > s_lo:
                    stage_covered_indices[st_name].update(range(s_lo, s_hi))
            if "billable_core_hours" in sdata:
                b_ch = parse_safe_float(sdata["billable_core_hours"])
            else:
                b_ch = max(
                    parse_safe_float(sdata.get("sum_arm_core_hours", 0.0)),
                    parse_safe_float(sdata.get("sum_item_core_hours", 0.0)),
                    parse_safe_float(sdata.get("sum_stage2_core_hours", 0.0)),
                    parse_safe_float(sdata.get("shard_wall_sec", 0.0)) / 3600.0,
                )
            shard_billable_ch += b_ch
            f_sec = (
                parse_safe_float(sdata.get("failed_worker_wall_sec", 0.0))
                + parse_safe_float(sdata.get("failed_item_wall_sec", 0.0))
                + parse_safe_float(sdata.get("failed_stage2_wall_sec", 0.0))
            )
            shard_failed_worker_ch += f_sec / 3600.0
            shard_n_failures += int(sdata.get("n_failures", 0))
            shard_n_budget_failed += int(sdata.get("n_budget_contract_failed", 0))

    expected_stage_counts = {
        "stage1-archive-shard": len(plan["stage1_archive_items"]),
        "stage1-target-ref-shard": len(plan["stage1_target_ref_items"]),
        "stage2-fit-cal": len(plan["stage2_archive_items"]),
        "stage3-eval-shard": len(plan["target_blocks"]),
    }
    shard_stage_coverage_ok = {
        st_name: (set(range(exp_n)).issubset(stage_covered_indices[st_name]))
        for st_name, exp_n in expected_stage_counts.items()
    }
    shard_receipts_complete_all_stages = all(shard_stage_coverage_ok.values())

    # 2c. Reconcile against authoritative Phase1BAdmissionGate settlement ledger (STRICT for smoke=False!)
    ledger_present = bool(admission_ledger_path is not None and Path(admission_ledger_path).exists())
    ledger_spent_ch: Optional[float] = None
    ledger_reserved_ch: Optional[float] = None
    ledger_committed_ch: Optional[float] = None
    ledger_active_count: Optional[int] = None
    ledger_bf_seen: int = 0
    ledger_reconciled_ok: Optional[bool] = None
    if ledger_present:
        ldata_gate = _strict_load_json(Path(admission_ledger_path))  # type: ignore[arg-type]
        ledger_spent_ch = parse_safe_float(ldata_gate.get("spent_core_hours", 0.0))
        ledger_reserved_ch = parse_safe_float(ldata_gate.get("reserved_core_hours", 0.0))
        ledger_committed_ch = parse_safe_float(
            ldata_gate.get("committed_core_hours", ledger_spent_ch + ledger_reserved_ch)
        )
        ledger_active_count = len(ldata_gate.get("active_reservations", {}))
        ledger_bf_seen = int(ldata_gate.get("budget_contract_failures_seen", 0))
        # Complete settlement requires ZERO unsettled active reservations AND settled spend >= shard billable!
        ledger_reconciled_ok = bool(
            ledger_active_count == 0
            and ledger_spent_ch + 1e-9 >= shard_billable_ch
            and ledger_spent_ch <= PHASE1B_HARD_CORE_HOUR_CAP
            and ledger_bf_seen == 0
            and not bool(ldata_gate.get("health_gate_halted", False))
            and not bool(ldata_gate.get("admission_halted_due_to_budget_contract_failure", False))
            and (smoke or shard_receipts_complete_all_stages)
        )
    elif not smoke:
        # Confirmatory Phase 1B runs CANNOT pass reconciled 130h cap without a settled ledger & full shard coverage!
        ledger_reconciled_ok = False

    authoritative_total_ch = max(
        completed_items_subtotal_ch,
        shard_billable_ch,
        ledger_committed_ch if ledger_committed_ch is not None else 0.0,
        ledger_spent_ch if ledger_spent_ch is not None else 0.0,
    )
    total_core_hours = authoritative_total_ch

    # 3. Build per-(regime, slice_kind, arm_id) summary & ID matrix for Welch-Satterthwaite Holm test
    id_matrices: Dict[str, Dict[str, np.ndarray]] = {"F_primary": {}, "F_mixed": {}}
    per_slice_arm_summary: Dict[str, Dict[str, Any]] = {}

    for rid in ("F_primary", "F_mixed"):
        rdata = manifest["regimes"][rid]
        arch_ids = [str(a["archive_id"]) for a in rdata["archives"]]
        id_tids = [str(t[0]) for t in rdata["id_targets"]]
        ood_tids = [str(t[0]) for t in rdata["ood_targets"]]

        for sk, tids in (("ID", id_tids), ("Spatial_OOD", ood_tids)):
            is_exch = resolve_is_exchangeable_id(sk)
            cell_key = f"{rid}__{sk}"
            per_slice_arm_summary[cell_key] = {
                "regime_id": rid,
                "slice_kind": sk,
                "is_exchangeable_id": is_exch,
                "id_conformal_stat_quality_applicable": is_exch,
                "N_BE_stat_status": "applicable" if is_exch else "not_applicable",
                "arms": {},
            }
            for aid_arm in CANONICAL_ARM_ORDER:
                mat_y = np.full((len(tids), len(arch_ids)), float(cfg.total_horizon_sec), dtype=np.float64)
                tk2_vals: List[float] = []
                tg2_vals: List[float] = []
                deliv_stat_flags: List[bool] = []
                deliv_g2_flags: List[bool] = []
                feas_flags: List[bool] = []
                b0_flags: List[bool] = []
                wall_vals: List[float] = []

                for ti, tid in enumerate(tids):
                    for ai, arch_id in enumerate(arch_ids):
                        rec = loaded_by_key[arm_run_key(rid, arch_id, tid, sk, aid_arm)]
                        if bool(rec["is_exchangeable_id"]) != is_exch:
                            raise AssertionError(f"Exchangeability contract violation on {rec['arm_run_key']}")
                        wall_vals.append(parse_safe_float(rec["observed_wall_sec"]))
                        tk2_vals.append(parse_safe_float(rec["T_K_2pct"]))
                        tg2_vals.append(parse_safe_float(rec["T_global_2pct"]))
                        deliv_g2_flags.append(bool(rec["delivered_global_2pct"]))
                        feas_flags.append(bool(rec["original_model_feasible"]))
                        if rec.get("b0_pathwise_protected") is not None:
                            b0_flags.append(bool(rec["b0_pathwise_protected"]))
                        if is_exch:
                            t_st = parse_safe_float(rec["T_stat_2pct"])
                            d_st = bool(rec["delivered_stat_2pct"])
                            deliv_stat_flags.append(d_st)
                            mat_y[ti, ai] = (
                                min(t_st, float(cfg.total_horizon_sec))
                                if (d_st and math.isfinite(t_st))
                                else float(cfg.total_horizon_sec)
                            )
                        else:
                            if rec.get("T_stat_2pct") != "not_applicable":
                                raise AssertionError(
                                    f"Spatial OOD record {rec['arm_run_key']} MUST mark T_stat_2pct='not_applicable'!"
                                )

                if is_exch:
                    id_matrices[rid][aid_arm] = mat_y

                tk2_capped = [
                    min(v, float(cfg.total_horizon_sec)) if math.isfinite(v) else float(cfg.total_horizon_sec)
                    for v in tk2_vals
                ]
                per_slice_arm_summary[cell_key]["arms"][aid_arm] = {
                    "resolved_ya_label": ARM_RESOLVED_YA_LABELS[aid_arm],
                    "n_runs": len(wall_vals),
                    "T_stat_2pct_capped_mean": float(np.mean(mat_y)) if is_exch else "not_applicable",
                    "delivered_stat_2pct_rate": (
                        float(np.mean(deliv_stat_flags)) if is_exch else "not_applicable"
                    ),
                    "N_BE_stat_quality": "applicable_on_id" if is_exch else "not_applicable",
                    "T_K_2pct_capped_mean": float(np.mean(tk2_capped)),
                    "hit_K_2pct_rate": float(np.mean([math.isfinite(v) for v in tk2_vals])),
                    "delivered_global_2pct_rate": float(np.mean(deliv_g2_flags)),
                    "original_model_feasible_rate": float(np.mean(feas_flags)),
                    "b0_pathwise_protected_rate": (
                        float(np.mean(b0_flags)) if b0_flags else "not_applicable"
                    ),
                    "observed_wall_sec_mean": float(np.mean(wall_vals)),
                }

    # 4. Exact Frozen Primary Hypothesis Test (Welch-Satterthwaite + IUT + Holm) on ID ONLY!
    primary_holm = compute_phase1b_primary_holm_tests(
        id_matrices,
        cap_sec=float(cfg.total_horizon_sec),
        alpha=PRIMARY_HOLM_ALPHA,
        practical_rel_threshold=PRIMARY_PRACTICAL_REL_THRESHOLD,
        n_bootstrap=200 if smoke else 2000,
    )

    within_cap_exact = bool(
        authoritative_total_ch <= PHASE1B_HARD_CORE_HOUR_CAP
        and (smoke or (ledger_reconciled_ok is True and shard_receipts_complete_all_stages))
    )
    health_ok = bool(
        len(missing_keys) == 0
        and len(budget_failed_keys) == 0
        and len(invalid_30s_keys) == 0
        and shard_n_budget_failed == 0
        and (not latch_tripped)
        and latch_bf_count == 0
        and ledger_bf_seen == 0
        and within_cap_exact
        and (ledger_reconciled_ok is not False)
    )

    summary = sanitize_json(
        {
            "run_id": str(run_id),
            "smoke": bool(smoke),
            "manifest_content_sha256": plan["manifest_content_sha256"],
            "health_gate": {
                "all_health_gates_ok": health_ok,
                "n_expected_arm_runs": plan["summary"]["n_arm_run_keys_total"],
                "n_loaded_arm_runs": len(loaded_by_key),
                "n_missing_keys": len(missing_keys),
                "n_budget_contract_failed": len(budget_failed_keys),
                "budget_contract_failed_keys": budget_failed_keys[:50],
                "n_invalid_30s_service_results": len(invalid_30s_keys),
                "n_shard_receipts_loaded": int(n_shard_receipts_loaded),
                "shard_receipts_complete_all_stages": bool(shard_receipts_complete_all_stages),
                "shard_stage_coverage_ok": shard_stage_coverage_ok,
                "n_shard_failures": int(shard_n_failures),
                "n_shard_budget_contract_failed": int(shard_n_budget_failed),
                "failure_latch_tripped": bool(latch_tripped),
                "failure_latch_budget_contract_failures": int(latch_bf_count),
                "admission_ledger_reconciled_ok": ledger_reconciled_ok,
                "within_130_core_hour_cap": within_cap_exact,
            },
            "compute_ledger": {
                "hard_cap_core_hours": PHASE1B_HARD_CORE_HOUR_CAP,
                "accounting_basis": SHARD_BILLING_ACCOUNTING_BASIS,
                "stage1_archive_core_hours": s1_arch_sec / 3600.0,
                "stage1_target_ref_core_hours": s1_tgt_sec / 3600.0,
                "stage2_fit_cal_core_hours": s2_sec / 3600.0,
                "stage3_online_core_hours": online_wall_sec / 3600.0,
                "completed_items_subtotal_core_hours": completed_items_subtotal_ch,
                "shard_receipts_billable_core_hours": shard_billable_ch,
                "shard_receipts_failed_worker_core_hours": shard_failed_worker_ch,
                "shard_receipts_complete_all_stages": bool(shard_receipts_complete_all_stages),
                "admission_ledger_spent_core_hours": ledger_spent_ch,
                "admission_ledger_reserved_core_hours": ledger_reserved_ch,
                "admission_ledger_committed_core_hours": ledger_committed_ch,
                "admission_ledger_active_reservations_count": ledger_active_count,
                "admission_ledger_reconciled_ok": ledger_reconciled_ok,
                "authoritative_total_core_hours": authoritative_total_ch,
                "total_core_hours": total_core_hours,
                "within_cap": within_cap_exact,
            },
            "per_slice_arm_summary": per_slice_arm_summary,
            "primary_holm_tests": primary_holm,
            "aggregated_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    if summary_out is not None:
        write_json_atomic(summary_out, summary)
    return summary


def cmd_aggregate(args: argparse.Namespace) -> int:
    _ensure_cluster_or_smoke(bool(args.smoke), bool(args.allow_non_cluster_smoke))
    manifest, _ = _load_manifest_for_mode(bool(args.smoke))
    work_dir = Path(args.work_dir).resolve()
    summary_out = (
        Path(args.summary_out).resolve()
        if args.summary_out
        else (work_dir / "phase1b_tracka_summary.json")
    )
    ledger_path = Path(args.admission_ledger).resolve() if getattr(args, "admission_ledger", None) else None
    summary = aggregate_phase1b_results(
        work_dir=work_dir,
        manifest=manifest,
        run_id=str(args.run_id),
        smoke=bool(args.smoke),
        summary_out=summary_out,
        admission_ledger_path=ledger_path,
    )
    print(json.dumps(summary["health_gate"], indent=2), flush=True)
    return 0 if summary["health_gate"]["all_health_gates_ok"] else 1


# ---------------------------------------------------------------------------
# 7. Launch Binding Receipt Generator (`phase1b_tracka_launch_binding.json`, < 100 KB)
# ---------------------------------------------------------------------------


def collect_finalized_core_module_hashes() -> Dict[str, Any]:
    """Compute exact live disk SHA-256 of EVERY core executed Phase 1B Python module."""
    hashes: Dict[str, str] = {}
    for rel in PHASE1B_CORE_MODULE_REL_PATHS:
        p = REPO_ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing core Phase 1B module for launch binding: {p}")
        hashes[rel] = _file_sha256(p)
    combined = hashlib.sha256(
        json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "module_sha256": hashes,
        "n_modules_hashed": len(hashes),
        "combined_core_modules_sha256": combined,
    }


def _git_working_tree_status() -> Dict[str, Any]:
    base_commit = resolve_source_commit(None)
    try:
        proc = subprocess.run(
            ["git", "-C", str(REPO_ROOT.parent), "status", "--porcelain", "Bidirectional_Meta_Pruner"],
            capture_output=True,
            text=True,
            check=False,
        )
        dirty_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        dirty = bool(dirty_lines)
    except Exception:
        dirty_lines = []
        dirty = True
    return {
        "base_git_head": base_commit,
        "working_tree_has_round6_patches": dirty,
        "note": (
            "Execution snapshot is uniquely bound by exact per-file SHA-256 hashes in "
            "`finalized_core_module_hashes` (NOT mislabeled as unmodified base HEAD)."
        ),
    }


def build_phase1b_launch_binding(
    manifest_path: Path = HISTORIC_MANIFEST_PATH,
) -> Dict[str, Any]:
    """Build compact (< 100 KB) strict RFC-8259 Phase 1B launch binding receipt (ZERO compute)."""
    # Late import to avoid circular module dependency
    from experiments.dispatch_phase1b_tracka import build_phase1b_budget_admission_plan

    verified = load_and_verify_historic_manifest(manifest_path=manifest_path)
    manifest = verified["manifest"]
    plan = enumerate_phase1b_execution_plan(manifest, expect_full_confirmation=True)
    mod_hashes = collect_finalized_core_module_hashes()
    budget_plan = build_phase1b_budget_admission_plan()

    # Compact representative samples (keeps receipt well under 100 KB while proving randomization & schemas)
    sample_block_indices = [0, 1, 72, 73, 576, 577, 1150, 1151]
    sample_blocks = [
        {
            "block_index": int(plan["target_blocks"][i]["block_index"]),
            "regime_id": plan["target_blocks"][i]["regime_id"],
            "archive_id": plan["target_blocks"][i]["archive_id"],
            "target_id": plan["target_blocks"][i]["target_id"],
            "slice_kind": plan["target_blocks"][i]["slice_kind"],
            "is_exchangeable_id": plan["target_blocks"][i]["is_exchangeable_id"],
            "order_seed": plan["target_blocks"][i]["order_seed"],
            "online_cold_position": plan["target_blocks"][i]["online_cold_position"],
            "arm_order": plan["target_blocks"][i]["arm_order"],
        }
        for i in sample_block_indices
    ]
    sample_keys = [
        {
            "key": e["key"],
            "execution_position": e["execution_position"],
            "rel_output_path": e["rel_output_path"],
        }
        for e in (plan["arm_run_entries"][:5] + plan["arm_run_entries"][-5:])
    ]

    dispatch_export = [
        {k: v for k, v in PHASE1B_ARM_DISPATCH_TABLE[cid].items() if k != "callable"}
        for cid in CANONICAL_ARM_ORDER
    ]

    body = sanitize_json(
        {
            "binding_version": "phase1b_tracka_launch_binding_v1",
            "protocol_authority": "GPT-6 Pro Round-5 Review §§3.1–3.4, §7 Item 3 (2026-11-29)",
            "git_provenance": _git_working_tree_status(),
            "historic_manifest_binding": {
                "manifest_path": "experiments/phase1b_tracka_frozen_manifest.json",
                "historic_manifest_modified": False,
                "manifest_file_bytes": verified["manifest_file_bytes"],
                "manifest_file_sha256": verified["manifest_file_sha256"],
                "manifest_content_sha256": verified["manifest_content_sha256"],
                "manifest_file_sha256_verified": True,
                "manifest_content_sha256_verified": True,
                "r_star_geometry_locked": verified["r_star_geometry"],
                "seed_disjointness_reverification": verified["disjointness_audit"],
            },
            "finalized_core_module_hashes": mod_hashes,
            "ten_arm_dispatch_mapping": dispatch_export,
            "q120_and_stream_isolation_contract": {
                "independent_exogenous_stream_per_arm": True,
                "zero_cross_arm_unbilled_cache_reuse": True,
                "stage2_split_artifacts": {
                    "bundle_60_60.pkl": "strictly train[:60] (L1, Q60, scales) + cal[:60] (common-pool 1% witness calibration); contains_q120=False",
                    "q120_only.pkl": "strictly all_120 L2NeuralCFM model; loaded EXCLUSIVELY by FullDom-Q120-LPComp",
                    "nn120_archive.pkl": "strictly all_120 read-only retrieval contexts+solutions; loaded EXCLUSIVELY by NearestContext-LPComp",
                },
            },
            "dry_run_11520_receipt": {
                "zero_compute_verified": True,
                **plan["summary"],
                "sample_randomized_block_orders": sample_blocks,
                "sample_arm_run_keys": sample_keys,
            },
            "frozen_primary_hypothesis_test_spec": {
                "slash_choice_removed": True,
                "primary_p_value_method": "exact_one_sided_welch_satterthwaite_paired_studentized_t",
                "bootstrap_role": "secondary_robustness_95pct_ci_only_never_primary_p_value",
                "endpoint": "Y = min(T_{stat,2%}, 30.0) on exchangeable ID targets (undelivered censored at 30.0s)",
                "formulas": {
                    "target_contrast": "D_{fi}^{(b)} = (1/4) sum_{a=1}^4 (Y_{b,fia} - Y_{D,fia})",
                    "pooled_estimand": "Delta_hat_b = 0.5 * (mean(D_P^{(b)}) + mean(D_M^{(b)}))",
                    "regime_variance_contribution": "v_f = s_f^2 / (4 * n_f), n_f = 72",
                    "test_statistic": "T_b = Delta_hat_b / sqrt(v_P + v_M)",
                    "welch_satterthwaite_df": "nu = (v_P + v_M)^2 / (v_P^2/(n_P - 1) + v_M^2/(n_M - 1))",
                    "one_sided_p_value": "p_b = 1 - F_{t_nu}(T_b) = scipy.stats.t.sf(T_b, df=nu)",
                    "iut_p1": "max(p_{FullDom-Q120-LPComp}, p_{NearestContext-LPComp})",
                    "iut_p2": "p_{Rstar-Cut-Only}",
                    "iut_p3": "max(p_{Monolithic-Static-RstarQ}, p_{EpochMatched-Static-RstarQ}, p_{CutGen-Portfolio})",
                    "holm_step_down": "Holm across (p_1, p_2, p_3) at FWER alpha = 0.05",
                    "practical_threshold": ">= 10% relative reduction in equal-weighted pooled capped mean Y",
                },
            },
            "explicit_exchangeability_contract": {
                "exchangeable_id_slice_ids": sorted(EXCHANGEABLE_ID_SLICE_IDS),
                "non_exchangeable_default_for_ood_and_unknown": True,
                "spatial_ood_is_exchangeable_id": False,
                "spatial_ood_id_stat_2pct_status": "not_applicable",
                "spatial_ood_n_be_stat_status": "not_applicable",
                "spatial_ood_reported_metrics": [
                    "T_K_2pct",
                    "hit_K_2pct",
                    "original_model_feasible",
                    "b0_pathwise_protected",
                    "T_global_2pct",
                    "delivered_global_2pct",
                ],
                "r_cut": FROZEN_R_CUT,
                "r_target": FROZEN_R_TARGET,
                "stat_gap_threshold": round(1.0 - (1.0 + FROZEN_R_CUT) / (1.0 + FROZEN_R_TARGET), 11),
                "legacy_phase1a_helper_patched": True,
            },
            "budget_contract_and_admission_gate": {
                **budget_plan,
                "budget_contract_failed_policy": (
                    "Preserve failure record and exact wall cost, force valid_30s_service_result=False "
                    "(NEVER silently drop or rerun), halt further shard admission, and fail aggregation health gate."
                ),
            },
        }
    )

    body_sha = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    receipt = sanitize_json(
        {
            "binding_provenance": {
                "binding_body_sha256": body_sha,
                "generated_utc": datetime.now(timezone.utc).isoformat(),
            },
            **body,
        }
    )
    return receipt


def write_phase1b_launch_binding(
    out_path: Path = DEFAULT_LAUNCH_BINDING_PATH,
    manifest_path: Path = HISTORIC_MANIFEST_PATH,
) -> Dict[str, Any]:
    """Generate, validate (< 100 KB, strict RFC-8259), and atomically write launch binding JSON."""
    receipt = build_phase1b_launch_binding(manifest_path=manifest_path)
    encoded = json.dumps(receipt, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(encoded) >= LAUNCH_BINDING_MAX_BYTES:
        raise AssertionError(
            f"Launch binding size {len(encoded)} bytes exceeds {LAUNCH_BINDING_MAX_BYTES} bytes cap!"
        )
    out_p = Path(out_path).resolve()
    write_json_atomic(out_p, receipt)
    # Re-parse strictly to guarantee RFC-8259 compliance on disk
    _ = _strict_load_json(out_p)
    file_sha = _file_sha256(out_p)
    return {
        "out_path": str(out_p),
        "bytes": out_p.stat().st_size,
        "under_100kb": out_p.stat().st_size < LAUNCH_BINDING_MAX_BYTES,
        "launch_binding_file_sha256": file_sha,
        "binding_body_sha256": receipt["binding_provenance"]["binding_body_sha256"],
        "canonical_11520_keys_sha256": receipt["dry_run_11520_receipt"]["canonical_11520_keys_sha256"],
        "canonical_11520_plan_sha256": receipt["dry_run_11520_receipt"]["canonical_11520_plan_sha256"],
        "combined_core_modules_sha256": receipt["finalized_core_module_hashes"]["combined_core_modules_sha256"],
    }


def run_local_smoke_pipeline(work_dir: Path, run_id: str = "phase1b_smoke_v1") -> Dict[str, Any]:
    """Run full tiny 6-facility 10-arm end-to-end pipeline locally (Stage 1A -> 1B -> 2 -> 3 -> Aggregate)."""
    wd = Path(work_dir).resolve()
    wd.mkdir(parents=True, exist_ok=True)
    manifest = build_smoke_manifest()
    plan = enumerate_phase1b_execution_plan(manifest, expect_full_confirmation=False)
    cfg = _protocol_config(smoke=True)

    for it in plan["stage1_archive_items"]:
        _run_stage1_item(
            item=it,
            work_dir=wd,
            time_limit=5.0,
            mip_rel_gap=FROZEN_MIP_REL_GAP,
            run_id=run_id,
            manifest_content_sha256=plan["manifest_content_sha256"],
        )
    for it in plan["stage1_target_ref_items"]:
        _run_stage1_item(
            item=it,
            work_dir=wd,
            time_limit=5.0,
            mip_rel_gap=FROZEN_MIP_REL_GAP,
            run_id=run_id,
            manifest_content_sha256=plan["manifest_content_sha256"],
        )
    for it in plan["stage2_archive_items"]:
        _fit_and_save_one_archive_stage2(
            arch_item=it,
            work_dir=wd,
            smoke=True,
            run_id=run_id,
            manifest_content_sha256=plan["manifest_content_sha256"],
        )
    for blk in plan["target_blocks"]:
        _run_one_stage3_target_block(
            block=blk,
            work_dir=wd,
            config=cfg,
            run_id=run_id,
            manifest_content_sha256=plan["manifest_content_sha256"],
        )
    return aggregate_phase1b_results(
        work_dir=wd,
        manifest=manifest,
        run_id=run_id,
        smoke=True,
        summary_out=wd / "phase1b_smoke_summary.json",
    )


# ---------------------------------------------------------------------------
# 8. CLI Entrypoint
# ---------------------------------------------------------------------------


def _add_shard_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--run-id", default="phase1b_tracka_v1")
    p.add_argument("--work-dir", default=DEFAULT_WORK_DIR)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=None)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--allow-non-cluster-smoke", action="store_true")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write-launch-binding",
        action="store_true",
        help="Zero-compute verify manifest + 11,520-key dry-run and write phase1b_tracka_launch_binding.json",
    )
    parser.add_argument(
        "--binding-out",
        default=str(DEFAULT_LAUNCH_BINDING_PATH),
        help="Output path for --write-launch-binding",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run tiny 6-facility 10-arm end-to-end local wiring smoke test",
    )
    parser.add_argument(
        "--smoke-work-dir",
        default=None,
        help="Working directory for top-level --smoke run",
    )

    sub = parser.add_subparsers(dest="command", required=False)

    p1a = sub.add_parser("stage1-archive-shard")
    _add_shard_args(p1a)
    p1a.add_argument("--time-limit", type=float, default=PHASE1B_REF_TIME_LIMIT_SEC)

    p1b = sub.add_parser("stage1-target-ref-shard")
    _add_shard_args(p1b)
    p1b.add_argument("--time-limit", type=float, default=PHASE1B_REF_TIME_LIMIT_SEC)

    p2 = sub.add_parser("stage2-fit-cal")
    _add_shard_args(p2)

    p3 = sub.add_parser("stage3-eval-shard")
    _add_shard_args(p3)

    pa = sub.add_parser("aggregate")
    pa.add_argument("--run-id", default="phase1b_tracka_v1")
    pa.add_argument("--work-dir", default=DEFAULT_WORK_DIR)
    pa.add_argument("--summary-out", default=None)
    pa.add_argument("--admission-ledger", default=None)
    pa.add_argument("--smoke", action="store_true")
    pa.add_argument("--allow-non-cluster-smoke", action="store_true")

    pw = sub.add_parser("write-launch-binding")
    pw.add_argument("--out", default=str(DEFAULT_LAUNCH_BINDING_PATH))

    args = parser.parse_args(argv)

    if args.command == "write-launch-binding" or args.write_launch_binding:
        out_p = Path(args.out if args.command == "write-launch-binding" else args.binding_out)
        res = write_phase1b_launch_binding(out_path=out_p)
        print(json.dumps(res, indent=2), flush=True)
        return 0

    if args.command is None and args.smoke:
        import tempfile

        wd = (
            Path(args.smoke_work_dir).resolve()
            if args.smoke_work_dir
            else Path(tempfile.mkdtemp(prefix="bmp_p1b_smoke_"))
        )
        summary = run_local_smoke_pipeline(work_dir=wd)
        print(json.dumps(summary["health_gate"], indent=2), flush=True)
        return 0 if summary["health_gate"]["all_health_gates_ok"] else 1

    if args.command == "stage1-archive-shard":
        return cmd_stage1_archive_shard(args)
    if args.command == "stage1-target-ref-shard":
        return cmd_stage1_target_ref_shard(args)
    if args.command == "stage2-fit-cal":
        return cmd_stage2_fit_cal(args)
    if args.command == "stage3-eval-shard":
        return cmd_stage3_eval_shard(args)
    if args.command == "aggregate":
        return cmd_aggregate(args)

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
