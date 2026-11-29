"""Round 5 Wave 1B (Item 4 / P1-D): Zero-Resolve Derived Reporting Cleanup Exporter.

Produces three compact, strict RFC-8259 derived JSON artifacts WITHOUT running any solver,
simulator, model fit, or modifying any Commit 4A raw summary JSON or Paper 1 (`SC-OLH-KG/`) file:

1. `experiments/phase1a_tracka_ya_per_arm_cert_table_v1p1.json`
   - Read-only inspection of the 16 existing Stage-3 raw target JSONs in
     `/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster/round4_tracka_ya/stage3_raw/`
     (zero re-solves; downloads ONLY the compact derived JSON).
   - Exports all `16 targets x 6 arms = 96` arm runs with `status`, `primal_value` (`U`),
     `solver_primal_value`, `dual_bound` (`global L` or `null`), `restricted_dual_bound`
     (`L_R` or `null`), `actual_gap`, `T_K_2pct`, `T_cert_2pct` (recorded crossing timestamp
     or `null` + `final_wall_upper_bound`), `observed_wall_sec`, `overran_30s`, and summary
     counts (`14/96` > 30s: `Online-Cold: 2, J: 3, Y: 0, YA: 2, FullDom-Qy: 4, YA-Qy: 3`,
     `7/14` without LPComp; `96/96` `T_K_2pct < 30s`).

2. `experiments/phase1a_trackb_residual_derived_v1p1.json`
   - Reads immutable `experiments/phase1a_trackb_residual_summary.json`
     (SHA-256 `f1c1fadc2028dc73aef5d15d5f19d32fefea8f7b192f7297bbcc1ca8de1a5dba`).
   - Overrides machine headline `POSITIVE_RESIDUAL_SIGNAL_OVER_FULL_PAPER1` ->
     `"INCONCLUSIVE_STOPPED_DEV_PROTOTYPE"`.
   - Applies exact GPT-6 Pro §5.1 honest method & likelihood relabelings across all arms
     and comparisons.
   - Recomputes ALL `n=8` task-level 95% CIs with exact Student-t critical value
     `scipy.stats.t.ppf(0.975, df=7) == 2.3646242510102993` (never `1.96`).
   - Audits existing remote scheduler logs & receipts for `round4_trackb_residual`,
     recovering shard/wrapper wall-clock totals while explicitly marking unrecoverable
     pre-timer / post-timer sections as `"missing_not_zero"` (NEVER `0.0`).

3. `experiments/phase1a_trackc_gate_derived_v1p1.json`
   - Reads immutable `experiments/phase1a_trackc_gate_summary.json`
     (SHA-256 `e8e3ac4c381e8e390dc65ba9870835926771bfbf5ba643ec204a144360b8dd77`).
   - Renames `"Unconditional-Gen"` -> `"SCBO + unconditional Q"` throughout.
   - Records GPT-6 Pro §5.3's exact scoped negative micro-gate conclusion (without claiming
     causal isolation of individual factors) and exact 8-target paired verification figures.
"""

from __future__ import annotations

import os

# Enforce single-threaded BLAS/OpenMP before importing numpy/scipy
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shlex
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import t as student_t, ttest_1samp


BMP_ROOT = Path(__file__).resolve().parents[1]
KG_OP_ROOT = BMP_ROOT.parent
SCHEDULEURM_SKILL = KG_OP_ROOT.parent / "scheduleurm" / "skill"
LOCAL_SCHEDULER_QUEUE = Path.home() / ".claude" / "scheduler" / "queue.json"
LOCAL_SCHEDULER_ARCHIVE = Path.home() / ".claude" / "scheduler" / "queue_archive.jsonl"

REMOTE_BMP_PYTHON = "/home/zhengliang01/scheduleurm_work/conda_envs/bmp-py310-20261129/bin/python"
REMOTE_YA_WORKDIR = "/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster/round4_tracka_ya"
REMOTE_TRACKB_WORKDIR = "/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster/round4_trackb_residual"

PAPER1_ENV_PATH = "/home/zhengliang01/scheduleurm_work/conda_envs/scomp-mainline-py310-20261017"
PAPER1_WORK_PATH = "/home/zhengliang01/scheduleurm_work/KG_op_mainline_cluster"

EXECUTION_SNAPSHOT_COMMIT = "c40398b8898ec7f3bced4cca0a3270512ed93402"

EXPECTED_IMMUTABLE_SOURCE_SHA256: Dict[str, Tuple[str, str]] = {
    "tracka_ya": (
        "experiments/phase1a_tracka_ya_trial_summary.json",
        "e4e7922ca54d4da921663972345d1ae59d4d43c5963abf2aef19f3b6446ca191",
    ),
    "trackb": (
        "experiments/phase1a_trackb_residual_summary.json",
        "f1c1fadc2028dc73aef5d15d5f19d32fefea8f7b192f7297bbcc1ca8de1a5dba",
    ),
    "trackc": (
        "experiments/phase1a_trackc_gate_summary.json",
        "e8e3ac4c381e8e390dc65ba9870835926771bfbf5ba643ec204a144360b8dd77",
    ),
}

DEFAULT_OUT_PATHS: Dict[str, str] = {
    "tracka_ya": "experiments/phase1a_tracka_ya_per_arm_cert_table_v1p1.json",
    "trackb": "experiments/phase1a_trackb_residual_derived_v1p1.json",
    "trackc": "experiments/phase1a_trackc_gate_derived_v1p1.json",
}

YA_CANONICAL_ARMS: Tuple[str, ...] = (
    "Online-Cold",
    "J-Cut-Only",
    "Y-Cut-Only",
    "YA-Cut-Only",
    "FullDom-Qy-LPComp",
    "YA-Qy-LPComp",
)

YA_SHORT_ARM_ALIASES: Dict[str, str] = {
    "Online-Cold": "Online-Cold",
    "J-Cut-Only": "J",
    "Y-Cut-Only": "Y",
    "YA-Cut-Only": "YA",
    "FullDom-Qy-LPComp": "FullDom-Qy",
    "YA-Qy-LPComp": "YA-Qy",
}

EXPECTED_YA_OVERRUNS_BY_ARM: Dict[str, int] = {
    "Online-Cold": 2,
    "J-Cut-Only": 3,
    "Y-Cut-Only": 0,
    "YA-Cut-Only": 2,
    "FullDom-Qy-LPComp": 4,
    "YA-Qy-LPComp": 3,
}

# Exact GPT-6 Pro §5.1 Track B honest method & scope relabeling constants
TRACKB_HEADLINE_DERIVED = "INCONCLUSIVE_STOPPED_DEV_PROTOTYPE"
TRACKB_HEADLINE_DEPRECATED_RAW = "POSITIVE_RESIDUAL_SIGNAL_OVER_FULL_PAPER1"

TRACKB_HONEST_ARM_IDENTITY: Dict[str, str] = {
    "Full-Warm-Cascade-KG": "Warm single-slot gate-power KG (gate_power_vkg; NOT multi-slot Cascade KG)",
    "Cold-Cascade-KG": "Cold single-slot gate-power KG (gate_power_vkg)",
    "Full-CA-TS": "Archive-assisted TS (warm prior + adaptive release; NOT archive-free CA-TS)",
    "Paper1-Backend+R(C)": (
        "Warm single-slot gate-power KG backend (gate_power_vkg) + conformal DCT box R(C)"
    ),
    "Paper1-Backend+Q(.|C)": (
        "Warm single-slot gate-power KG backend (gate_power_vkg) + conditional generator Q(.|C)"
    ),
    "Paper1-Backend+Static(R,Q)": (
        "Warm single-slot gate-power KG backend (gate_power_vkg) + Static(R, Q)"
    ),
    "Paper1-Backend+Joint-Dynamic(R,Q)": (
        "Warm single-slot gate-power KG backend (gate_power_vkg) + Joint-Dynamic(R, Q)"
    ),
}

TRACKB_TABLE_ROW_KEY_REMAP: Dict[str, Tuple[str, str]] = {
    "1_Cold-Cascade-KG": (
        "1_Cold-SingleSlot-GatePower-KG",
        TRACKB_HONEST_ARM_IDENTITY["Cold-Cascade-KG"],
    ),
    "2_Full-CA-TS": (
        "2_Archive-Assisted-TS",
        TRACKB_HONEST_ARM_IDENTITY["Full-CA-TS"],
    ),
    "3_Full-Warm-Cascade-KG": (
        "3_Warm-SingleSlot-GatePower-KG",
        TRACKB_HONEST_ARM_IDENTITY["Full-Warm-Cascade-KG"],
    ),
    "4_Paper1-Backend+R(C)": (
        "4_SingleSlot-KG-Backend+R(C)",
        TRACKB_HONEST_ARM_IDENTITY["Paper1-Backend+R(C)"],
    ),
    "5_Paper1-Backend+Q(.|C)": (
        "5_SingleSlot-KG-Backend+Q(.|C)",
        TRACKB_HONEST_ARM_IDENTITY["Paper1-Backend+Q(.|C)"],
    ),
    "6_Paper1-Backend+Static(R,Q)": (
        "6_SingleSlot-KG-Backend+Static(R,Q)",
        TRACKB_HONEST_ARM_IDENTITY["Paper1-Backend+Static(R,Q)"],
    ),
    "7_Paper1-Backend+Joint-Dynamic(R,Q)": (
        "7_SingleSlot-KG-Backend+Joint-Dynamic(R,Q)",
        TRACKB_HONEST_ARM_IDENTITY["Paper1-Backend+Joint-Dynamic(R,Q)"],
    ),
}

TRACKB_LIKELIHOOD_IDENTITY = (
    "Gaussian-margin HVD posterior update + exact binomial terminal verification gate "
    "(NOT search-stage Model B binomial likelihood)"
)

TRACKB_SCIENTIFIC_SCOPE = (
    "Under current inventory prototype, frozen warm single-slot KG / archive-TS backend, "
    "and tested budget, no confirmed amortizable residual gain was observed; final-manuscript "
    "full multi-slot Cascade KG and archive-free CA-TS comparisons remain unexecuted. "
    "Track B compute expansion stopped per dev gate."
)

# Exact GPT-6 Pro §5.3 Track C arm renaming & scoped conclusion constants
TRACKC_OLD_UNCOND_NAME = "Unconditional-Gen"
TRACKC_NEW_UNCOND_NAME = "SCBO + unconditional Q"

TRACKC_SCOPED_CONCLUSION = (
    "Failed micro-gate under 56D rover, M_trn=20 (M_src=40 = 20 train + 20 cal), "
    "200-query budget, and tested contextual model implementation (L2N selected by 5-fold "
    "train CV). Results are consistent with high-dimensional conditioning instability "
    "(M_trn=20 vs dim(phi)=57), cross-mode coordinate-mean MSE CV model-selection mismatch "
    "(mean of sampled trajectories across multimodal homotopy corridors can cross obstacles), "
    "and unimodal conformal box width inflation (mean_box_width=0.97097526), without claiming "
    "causal isolation of individual factors. Stop 8 core-hour Track C compute expansion and "
    "retain as a pre-registered stopped development micro-gate diagnostic."
)


# ---------------------------------------------------------------------------
# Strict RFC-8259 JSON & SHA-256 Utilities
# ---------------------------------------------------------------------------


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reject_non_rfc8259_constant(token: str) -> Any:
    raise ValueError(f"Non-RFC8259 JSON numeric constant encountered: {token!r}")


def _assert_all_floats_finite(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_floats_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            _assert_all_floats_finite(v, f"{path}[{idx}]")


def strict_loads_rfc8259(raw_text: str) -> Any:
    """Parse JSON strictly per RFC-8259, rejecting NaN, Infinity, and -Infinity."""
    parsed = json.loads(raw_text, parse_constant=_reject_non_rfc8259_constant)
    _assert_all_floats_finite(parsed)
    return parsed


def strict_dumps_rfc8259(payload: Any, *, indent: Optional[int] = 2) -> str:
    """Serialize to RFC-8259 JSON (`allow_nan=False`) and round-trip verify."""
    _assert_all_floats_finite(payload)
    text = json.dumps(payload, indent=indent, allow_nan=False) + "\n"
    strict_loads_rfc8259(text)
    return text


def atomic_write_rfc8259_json(path: Path, payload: Any, *, indent: Optional[int] = 2) -> str:
    """Atomically write strict RFC-8259 JSON and return its SHA-256 hex digest."""
    text = strict_dumps_rfc8259(payload, indent=indent)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    raw = path.read_bytes()
    strict_loads_rfc8259(raw.decode("utf-8"))
    return hashlib.sha256(raw).hexdigest()


def verify_immutable_source_hashes(bmp_root: Path = BMP_ROOT) -> Dict[str, str]:
    """Verify all three Commit 4A source summary JSONs remain bit-identical."""
    verified: Dict[str, str] = {}
    for key, (rel_path, expected_sha) in EXPECTED_IMMUTABLE_SOURCE_SHA256.items():
        full_path = bmp_root / rel_path
        if not full_path.is_file():
            raise FileNotFoundError(f"Missing immutable Commit 4A JSON: {full_path}")
        actual_sha = file_sha256(full_path)
        if actual_sha != expected_sha:
            raise AssertionError(
                f"Immutable Commit 4A JSON modified or mismatched for {rel_path}: "
                f"actual={actual_sha} != expected={expected_sha}"
            )
        # Also verify raw source parses cleanly under RFC-8259
        strict_loads_rfc8259(full_path.read_text(encoding="utf-8"))
        verified[key] = actual_sha
    return verified


# ---------------------------------------------------------------------------
# Exact Student-t Confidence Interval Helper
# ---------------------------------------------------------------------------


def compute_student_t_ci95(
    mean_val: float,
    se_val: float,
    n_independent: int,
) -> Tuple[float, float, int, float]:
    """Compute exact two-sided 95% Student-t CI `(lo, hi, df, t_crit)` for `n_independent >= 2`."""
    n = int(n_independent)
    if n < 2:
        raise ValueError(f"Student-t CI requires n_independent >= 2, got {n}")
    if not (math.isfinite(mean_val) and math.isfinite(se_val)) or se_val < 0.0:
        raise ValueError(f"Invalid mean={mean_val!r} or se={se_val!r}")
    df = n - 1
    t_crit = float(student_t.ppf(0.975, df=df))
    half_width = t_crit * float(se_val)
    return float(mean_val) - half_width, float(mean_val) + half_width, df, t_crit


# ---------------------------------------------------------------------------
# Item 1: Track A YA Per-Arm Certificate Table (`96` Arm Runs, Zero Re-Solves)
# ---------------------------------------------------------------------------


def _parse_optional_finite_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("+inf", "inf", "infinity", "-inf", "-infinity", "nan", "null", "none", ""):
            return None
        f = float(s)
        return f if math.isfinite(f) else None
    return None


def build_ya_cert_table_from_raw_units(
    raw_units: Sequence[Dict[str, Any]],
    ya_summary: Dict[str, Any],
    *,
    source_summary_sha256: str = EXPECTED_IMMUTABLE_SOURCE_SHA256["tracka_ya"][1],
    execution_snapshot_commit: str = EXECUTION_SNAPSHOT_COMMIT,
    derived_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Build compact 96-row Track A YA per-arm certificate table from 16 raw Stage-3 unit JSONs."""
    if len(raw_units) != 16:
        raise ValueError(f"Expected exactly 16 Stage-3 YA raw units, got {len(raw_units)}")

    gov_sum = ya_summary["governance_audit"]
    arm_time_limit = float(gov_sum["arm_time_limit"])
    mip_rel_gap_cfg = float(gov_sum["mip_rel_gap"])

    # Verify every raw unit's governance matches the immutable Commit 4A YA summary
    ordered_units = sorted(raw_units, key=lambda u: int(u["unit"]["unit_index"]))
    rows: List[Dict[str, Any]] = []

    overran_by_arm: Dict[str, int] = {a: 0 for a in YA_CANONICAL_ARMS}
    status_counts: Dict[str, int] = {}
    tk2_lt_30_count = 0
    recorded_tcert_count = 0
    unrecorded_tcert_count = 0
    cert_provably_within_30_count = 0

    for expected_idx, unit_doc in enumerate(ordered_units):
        u_meta = unit_doc["unit"]
        if int(u_meta["unit_index"]) != expected_idx:
            raise ValueError(f"Unit index gap: expected {expected_idx}, got {u_meta['unit_index']}")

        u_gov = unit_doc["run_governance"]
        for k_gov in (
            "run_id",
            "suite",
            "manifest_hash",
            "source_commit",
            "calibration_sha256",
            "explicit_cuts_sha256",
            "adapter_sha256",
            "ya_runner_sha256",
        ):
            if u_gov.get(k_gov) != gov_sum.get(k_gov):
                raise ValueError(
                    f"Governance mismatch on unit {expected_idx} key {k_gov}: "
                    f"{u_gov.get(k_gov)!r} != {gov_sum.get(k_gov)!r}"
                )

        family = str(u_meta["family_id"])
        target_id = str(u_meta["instance_id"])
        exec_order = list(unit_doc["arm_execution_order"])
        arms_dict = unit_doc["arms"]

        # Identify which of the two CRN Qy-LPComp arms ran second (replaying cached proposals)
        qy_positions = {
            a_nm: exec_order.index(a_nm)
            for a_nm in ("FullDom-Qy-LPComp", "YA-Qy-LPComp")
            if a_nm in exec_order
        }
        second_crn_arm = (
            max(qy_positions, key=lambda k: qy_positions[k]) if len(qy_positions) == 2 else None
        )

        for arm_name in YA_CANONICAL_ARMS:
            if arm_name not in arms_dict:
                raise KeyError(f"Missing arm {arm_name!r} in unit {target_id}")
            a = arms_dict[arm_name]
            status = str(a["status"])
            status_counts[status] = status_counts.get(status, 0) + 1

            is_restricted = bool(a["is_restricted_domain"])
            u_val = _parse_optional_finite_float(a["primal_value"])
            u_solver = _parse_optional_finite_float(a["solver_primal_value"])
            if u_val is None or u_solver is None:
                raise ValueError(f"Unexpected non-finite primal in {target_id} / {arm_name}")

            dual_global = _parse_optional_finite_float(a.get("dual_bound"))
            dual_restricted = _parse_optional_finite_float(a.get("restricted_dual_bound"))

            if is_restricted:
                if dual_global is not None:
                    raise ValueError(f"Restricted arm {arm_name} has non-null global dual_bound!")
                if dual_restricted is None:
                    raise ValueError(f"Restricted arm {arm_name} missing restricted_dual_bound!")
                l_applicable = dual_restricted
                gap_scope = "restricted"
            else:
                if dual_global is None:
                    raise ValueError(f"Full-domain arm {arm_name} missing global dual_bound!")
                if dual_restricted is not None:
                    raise ValueError(f"Full-domain arm {arm_name} has non-null restricted_dual_bound!")
                l_applicable = dual_global
                gap_scope = "global"

            returned_in_r = bool(a.get("returned_in_R", False))
            actual_gap: Optional[float] = None
            if returned_in_r and u_val > 0.0 and math.isfinite(l_applicable):
                actual_gap = max(0.0, (u_val - l_applicable) / max(abs(u_val), 1e-12))
                if is_restricted and a.get("restricted_gap") is not None:
                    saved_rg = float(a["restricted_gap"])
                    if abs(actual_gap - saved_rg) > 1e-6:
                        raise ValueError(
                            f"Restricted gap mismatch on {target_id}/{arm_name}: "
                            f"computed={actual_gap} vs saved={saved_rg}"
                        )

            t_k_2pct = _parse_optional_finite_float(a.get("T_K_2pct"))
            if t_k_2pct is None:
                raise ValueError(f"Expected finite T_K_2pct on {target_id}/{arm_name}")
            if t_k_2pct < arm_time_limit:
                tk2_lt_30_count += 1

            observed_wall = _parse_optional_finite_float(a.get("total_wall_sec"))
            if observed_wall is None:
                raise ValueError(f"Missing total_wall_sec on {target_id}/{arm_name}")
            overran_30s = bool(observed_wall > arm_time_limit)
            if overran_30s:
                overran_by_arm[arm_name] += 1

            # T_cert_2pct: finite float ONLY if crossing timestamp was recorded; else null +
            # final_wall_upper_bound when final certificate inequality holds at termination!
            t_cert_recorded = _parse_optional_finite_float(a.get("T_cert_2pct"))
            final_cert_2pct_valid = bool(
                returned_in_r
                and l_applicable >= 0.0
                and u_val <= 1.02 * l_applicable + 1e-9
            )
            final_wall_ub: Optional[float] = observed_wall if final_cert_2pct_valid else None

            if t_cert_recorded is not None:
                recorded_tcert_count += 1
                provably_within_30s = bool(t_cert_recorded <= arm_time_limit)
            else:
                unrecorded_tcert_count += 1
                provably_within_30s = bool(
                    final_wall_ub is not None and final_wall_ub <= arm_time_limit
                )
            if provably_within_30s:
                cert_provably_within_30_count += 1

            rows.append(
                {
                    "family": family,
                    "target_id": target_id,
                    "arm_name": arm_name,
                    "status": status,
                    "primal_value": u_val,
                    "solver_primal_value": u_solver,
                    "dual_bound": dual_global,
                    "restricted_dual_bound": dual_restricted,
                    "actual_gap": actual_gap,
                    "gap_scope": gap_scope,
                    "T_K_2pct": t_k_2pct,
                    "T_cert_2pct": t_cert_recorded,
                    "final_wall_upper_bound": final_wall_ub,
                    "observed_wall_sec": observed_wall,
                    "overran_30s": overran_30s,
                    "cert_2pct_provably_within_30s": provably_within_30s,
                    "is_restricted_domain": is_restricted,
                    "returned_in_R": returned_in_r,
                    "returned_source": str(a.get("returned_source", "")),
                    "rel_gap_to_L_ref": _parse_optional_finite_float(a.get("rel_gap_to_L_ref")),
                    "mip_node_count": int(a.get("mip_node_count", 0)),
                    "execution_position": int(a.get("execution_position", -1)),
                    "includes_replayed_crn_cache_gen_sec": bool(arm_name == second_crn_arm),
                }
            )

    if len(rows) != 96:
        raise AssertionError(f"Expected 96 arm rows, got {len(rows)}")
    if overran_by_arm != EXPECTED_YA_OVERRUNS_BY_ARM:
        raise AssertionError(
            f"Overrun counts {overran_by_arm} != expected {EXPECTED_YA_OVERRUNS_BY_ARM}"
        )
    if tk2_lt_30_count != 96:
        raise AssertionError(f"Expected 96/96 T_K_2pct < 30s, got {tk2_lt_30_count}/96")

    overran_short = {YA_SHORT_ARM_ALIASES[k]: v for k, v in overran_by_arm.items()}
    overran_no_lpcomp = sum(
        v for k, v in overran_by_arm.items() if k in ("Online-Cold", "J-Cut-Only", "Y-Cut-Only", "YA-Cut-Only")
    )
    overran_with_lpcomp = sum(
        v for k, v in overran_by_arm.items() if k in ("FullDom-Qy-LPComp", "YA-Qy-LPComp")
    )

    return {
        "schema_version": "phase1a_tracka_ya_per_arm_cert_table_v1p1",
        "derived_provenance": {
            "zero_re_solves": True,
            "derived_utc": derived_utc or datetime.now(timezone.utc).isoformat(),
            "execution_snapshot_commit": execution_snapshot_commit,
            "original_runtime_git_base_commit": str(gov_sum["source_commit"]),
            "source_summary_file": EXPECTED_IMMUTABLE_SOURCE_SHA256["tracka_ya"][0],
            "source_summary_sha256": source_summary_sha256,
            "remote_stage3_raw_dir": f"{REMOTE_YA_WORKDIR}/stage3_raw",
            "n_stage3_raw_units_verified": len(ordered_units),
            "run_id": str(gov_sum["run_id"]),
            "suite": str(gov_sum["suite"]),
            "manifest_hash": str(gov_sum["manifest_hash"]),
            "code_module_hashes_verified_at_4A": {
                "calibration_sha256": str(gov_sum["calibration_sha256"]),
                "explicit_cuts_sha256": str(gov_sum["explicit_cuts_sha256"]),
                "adapter_sha256": str(gov_sum["adapter_sha256"]),
                "ya_runner_sha256": str(gov_sum["ya_runner_sha256"]),
            },
            "contract_parameters": {
                "arm_time_limit_sec": arm_time_limit,
                "configured_mip_rel_gap": mip_rel_gap_cfg,
                "r_cut": 0.02,
                "old_contract_combined_r_total": (1.0 + 0.02) / (1.0 - mip_rel_gap_cfg) - 1.0,
                "note_on_T_cert_2pct": (
                    "Full-domain arms (Online-Cold, FullDom-Qy-LPComp) recorded exact HiGHS "
                    "callback crossing timestamps for global U(t) <= 1.02 * L(t). Restricted "
                    "arms (J-Cut-Only, Y-Cut-Only, YA-Cut-Only, YA-Qy-LPComp) did not persist "
                    "restricted crossing timestamps in Commit 4A JSONs (saved as '+inf'); "
                    "per GPT-6 Pro §2.2 P1-B/P1-C, their T_cert_2pct is exported as null and "
                    "final_wall_upper_bound records observed_wall_sec when final U_R <= 1.02 * L_R."
                ),
            },
        },
        "summary_counts": {
            "n_targets": 16,
            "n_arms": 6,
            "total_arm_runs": len(rows),
            "status_counts": status_counts,
            "overran_30s_total": sum(overran_by_arm.values()),
            "overran_30s_by_arm": overran_by_arm,
            "overran_30s_by_short_arm": overran_short,
            "overran_30s_without_lpcomp_count": overran_no_lpcomp,
            "overran_30s_with_lpcomp_count": overran_with_lpcomp,
            "max_observed_wall_sec": max(float(r["observed_wall_sec"]) for r in rows),
            "max_overrun_above_30s_sec": max(
                max(0.0, float(r["observed_wall_sec"]) - arm_time_limit) for r in rows
            ),
            "T_K_2pct_lt_30s_count": tk2_lt_30_count,
            "T_K_2pct_lt_30s_rate": float(tk2_lt_30_count) / float(len(rows)),
            "max_T_K_2pct_sec": max(float(r["T_K_2pct"]) for r in rows),
            "recorded_T_cert_2pct_count": recorded_tcert_count,
            "recorded_T_cert_2pct_lt_30s_count": sum(
                1
                for r in rows
                if r["T_cert_2pct"] is not None and float(r["T_cert_2pct"]) < arm_time_limit
            ),
            "max_recorded_T_cert_2pct_sec": max(
                float(r["T_cert_2pct"]) for r in rows if r["T_cert_2pct"] is not None
            ),
            "unrecorded_T_cert_2pct_count": unrecorded_tcert_count,
            "final_2pct_cert_valid_at_termination_count": sum(
                1 for r in rows if r["final_wall_upper_bound"] is not None
            ),
            "cert_2pct_provably_within_30s_from_saved_receipts_count": cert_provably_within_30_count,
            "unrecorded_T_cert_with_final_wall_gt_30s_count": (
                len(rows) - cert_provably_within_30_count
            ),
            "max_actual_gap_global_arms": max(
                float(r["actual_gap"])
                for r in rows
                if not r["is_restricted_domain"] and r["actual_gap"] is not None
            ),
            "max_actual_gap_restricted_arms": max(
                float(r["actual_gap"])
                for r in rows
                if r["is_restricted_domain"] and r["actual_gap"] is not None
            ),
        },
        "per_arm_certificate_table": rows,
    }


def fetch_remote_ya_compact_units(scheduler_mod: Any, probe_node: str = "node002") -> List[Dict[str, Any]]:
    """Read-only extraction of compact scalar fields from the 16 remote Stage-3 YA raw JSONs."""
    remote_script = """
import json
from pathlib import Path

raw_dir = Path('/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster/round4_tracka_ya/stage3_raw')
files = sorted(raw_dir.glob('unit_*.json'))
if len(files) != 16:
    raise RuntimeError(f'Expected 16 unit_*.json files, found {len(files)}')

DROP_ARM_KEYS = {'proposal_ids', 'raw_candidate_hashes'}
units = []
for p in files:
    d = json.loads(p.read_text(encoding='utf-8'))
    compact_arms = {
        aname: {k: v for k, v in a.items() if k not in DROP_ARM_KEYS}
        for aname, a in d['arms'].items()
    }
    units.append({
        'unit': d['unit'],
        'node': d.get('node'),
        'run_governance': d['run_governance'],
        'ex_post_reference': d.get('ex_post_reference'),
        'arm_execution_order': d['arm_execution_order'],
        'unit_wall_sec': d.get('unit_wall_sec'),
        'arms': compact_arms,
    })
print(json.dumps(units, allow_nan=False))
"""
    cmd = shlex.join([REMOTE_BMP_PYTHON, "-c", remote_script])
    _, out, _ = scheduler_mod.run_on(probe_node, cmd, timeout=45, check=True)
    return strict_loads_rfc8259(out.strip().splitlines()[-1])


# ---------------------------------------------------------------------------
# Item 2: Track B Zero-Resolve Derived Cleanup (`t_7` CIs, Relabeling, Wall Audit)
# ---------------------------------------------------------------------------


def _recompute_paired_block_t_ci(
    block: Dict[str, Any],
    *,
    comparator_identity: str,
    deprecated_comparator_key: str,
) -> Dict[str, Any]:
    out = copy.deepcopy(block)
    n_tasks = int(out["n_independent_tasks"])
    mean_d = float(out["mean_saving_delta_task_level"])
    se_d = float(out["task_level_se"])
    old_lo = float(out["task_level_ci95_lo"])
    old_hi = float(out["task_level_ci95_hi"])
    new_lo, new_hi, df, t_crit = compute_student_t_ci95(mean_d, se_d, n_tasks)

    out["comparator_identity"] = comparator_identity
    out["deprecated_raw_comparator_key"] = deprecated_comparator_key
    out["task_level_ci95_lo"] = new_lo
    out["task_level_ci95_hi"] = new_hi
    out["ci95_distribution"] = "student_t_exact"
    out["ci95_df"] = df
    out["ci95_t_crit"] = t_crit
    out["deprecated_normal_1p96_ci95"] = [old_lo, old_hi]
    return out


def fetch_trackb_scheduler_wall_audit(
    scheduler_mod: Any,
    raw_trackb_summary: Dict[str, Any],
    *,
    queue_path: Path = LOCAL_SCHEDULER_QUEUE,
    archive_path: Path = LOCAL_SCHEDULER_ARCHIVE,
) -> Dict[str, Any]:
    """Read-only audit of existing scheduler receipts & remote `/tmp/sched_t*.log` for Track B."""
    matched_tasks: Dict[str, Dict[str, Any]] = {}
    if queue_path.is_file():
        q_data = json.loads(queue_path.read_text(encoding="utf-8"))
        t_container = q_data.get("tasks", q_data) if isinstance(q_data, dict) else q_data
        t_iter = t_container.values() if isinstance(t_container, dict) else t_container
        for t in t_iter:
            sig = str(t.get("signature", ""))
            if sig.startswith("BMP_trackb/"):
                matched_tasks[str(t["id"])] = t

    if not matched_tasks and archive_path.is_file():
        sz = archive_path.stat().st_size
        with archive_path.open("rb") as fh:
            fh.seek(max(0, sz - 50 * 1024 * 1024))
            if sz > 50 * 1024 * 1024:
                fh.readline()
            for raw_line in fh:
                if b"BMP_trackb/" in raw_line:
                    t = json.loads(raw_line.decode("utf-8"))
                    sig = str(t.get("signature", ""))
                    if sig.startswith("BMP_trackb/"):
                        matched_tasks[str(t["id"])] = t

    by_node: Dict[str, List[Tuple[str, str, Optional[str], Optional[str]]]] = {}
    for tid, t in sorted(matched_tasks.items()):
        node = str(t.get("node") or t.get("last_node") or "")
        if node:
            by_node.setdefault(node, []).append(
                (tid, str(t.get("signature", "")), t.get("log_path"), t.get("exit_status_path"))
            )

    remote_logs_by_tid: Dict[str, Dict[str, Any]] = {}
    for node, items in sorted(by_node.items()):
        node_py = """
import json, sys
from pathlib import Path
items = json.loads(sys.argv[1])
res = {}
for tid, sig, lp, esp in items:
    p = Path(lp) if lp else None
    ep = Path(esp) if esp else None
    shard_json = None
    if p and p.is_file():
        for ln in reversed(p.read_text(errors='replace').splitlines()):
            ln_s = ln.strip()
            if ln_s.startswith('{') and ln_s.endswith('}'):
                try:
                    shard_json = json.loads(ln_s)
                    break
                except Exception:
                    pass
    exit_rc = None
    exit_remote_ts = None
    if ep and ep.is_file():
        parts = ep.read_text(errors='replace').strip().split('\\t')
        if len(parts) >= 2:
            exit_rc = int(parts[0])
            exit_remote_ts = float(parts[1])
    res[tid] = {
        'log_exists': bool(p and p.is_file()),
        'exit_status_exists': bool(ep and ep.is_file()),
        'exit_rc': exit_rc,
        'exit_remote_ts': exit_remote_ts,
        'shard_stdout_summary': shard_json,
    }
print(json.dumps(res, allow_nan=False))
"""
        cmd = shlex.join([REMOTE_BMP_PYTHON, "-c", node_py, json.dumps(items)])
        _, out, _ = scheduler_mod.run_on(node, cmd, timeout=30, check=True)
        remote_logs_by_tid.update(strict_loads_rfc8259(out.strip().splitlines()[-1]))

    # Also verify remote NFS run_data file counts read-only
    nfs_check_py = """
import json
from pathlib import Path
v2 = Path('/home/zhengliang01/scheduleurm_work/BMP_paper2_cluster/round4_trackb_residual/run_data/round4_trackb_residual_v2')
print(json.dumps({
    'exists': v2.is_dir(),
    'stage1_json_count': len(list((v2 / 'stage1').glob('src_*.json'))) if (v2 / 'stage1').is_dir() else 0,
    'stage1_pkl_count': len(list((v2 / 'stage1').glob('src_*.pkl'))) if (v2 / 'stage1').is_dir() else 0,
    'stage2_json_count': len(list((v2 / 'stage2').glob('bundle_M*.json'))) if (v2 / 'stage2').is_dir() else 0,
    'stage3_json_count': len(list((v2 / 'stage3').glob('unit_*.json'))) if (v2 / 'stage3').is_dir() else 0,
}, allow_nan=False))
"""
    _, nfs_out, _ = scheduler_mod.run_on(
        "node002", shlex.join([REMOTE_BMP_PYTHON, "-c", nfs_check_py]), timeout=30, check=True
    )
    nfs_counts = strict_loads_rfc8259(nfs_out.strip().splitlines()[-1])

    v2_shards: List[Dict[str, Any]] = []
    v1_failed_shards: List[Dict[str, Any]] = []

    v2_stage_totals: Dict[str, Dict[str, float]] = {
        "stage1": {
            "n_shards": 0,
            "sum_internal_metered_worker_sec": 0.0,
            "sum_shard_executor_elapsed_sec": 0.0,
            "sum_workers_x_shard_executor_sec": 0.0,
            "sum_scheduler_wrapper_elapsed_sec": 0.0,
            "sum_cpu_cores_x_wrapper_elapsed_sec": 0.0,
        },
        "stage2": {
            "n_shards": 0,
            "sum_internal_metered_worker_sec": 0.0,
            "sum_shard_executor_elapsed_sec": 0.0,
            "sum_workers_x_shard_executor_sec": 0.0,
            "sum_scheduler_wrapper_elapsed_sec": 0.0,
            "sum_cpu_cores_x_wrapper_elapsed_sec": 0.0,
        },
        "stage3": {
            "n_shards": 0,
            "sum_internal_metered_worker_sec": 0.0,
            "sum_shard_executor_elapsed_sec": 0.0,
            "sum_workers_x_shard_executor_sec": 0.0,
            "sum_scheduler_wrapper_elapsed_sec": 0.0,
            "sum_cpu_cores_x_wrapper_elapsed_sec": 0.0,
        },
    }

    for tid in sorted(matched_tasks.keys()):
        t = matched_tasks[tid]
        sig = str(t.get("signature", ""))
        r_info = remote_logs_by_tid.get(tid, {})
        cpu_cores = int(t.get("cpu_cores", 1))
        st_local = float(t["started_at"])
        ft_local = float(t["finished_at"])
        local_poll_elapsed = max(0.0, ft_local - st_local)

        rem_start = t.get("remote_started_at")
        rem_end = r_info.get("exit_remote_ts")
        if isinstance(rem_start, (int, float)) and isinstance(rem_end, (int, float)):
            wrapper_elapsed = max(0.0, float(rem_end) - float(rem_start))
            wrapper_clock_source = "same_node_remote_exit_minus_remote_started_at"
        else:
            wrapper_elapsed = local_poll_elapsed
            wrapper_clock_source = "local_scheduler_finished_minus_started_at"

        shard_sum = r_info.get("shard_stdout_summary") or {}
        shard_exec_sec = shard_sum.get("shard_wall_sec")
        workers = int(shard_sum.get("workers", cpu_cores))
        metered_sum = shard_sum.get("sum_worker_wall_sec")
        if metered_sum is None:
            metered_sum = shard_sum.get("sum_unit_wall_sec")

        rec_entry = {
            "task_id": tid,
            "signature": sig,
            "node": str(t.get("node") or t.get("last_node")),
            "status": str(t.get("status")),
            "exit_code": int(t.get("exit_code", -1)),
            "cpu_cores": cpu_cores,
            "workers": workers,
            "wrapper_elapsed_sec": wrapper_elapsed,
            "wrapper_clock_source": wrapper_clock_source,
            "cpu_cores_x_wrapper_elapsed_sec": float(cpu_cores) * wrapper_elapsed,
            "shard_executor_wall_sec": float(shard_exec_sec) if shard_exec_sec is not None else None,
            "workers_x_shard_executor_wall_sec": (
                float(workers) * float(shard_exec_sec) if shard_exec_sec is not None else None
            ),
            "stdout_reported_internal_sum_sec": float(metered_sum) if metered_sum is not None else None,
        }

        if "round4_trackb_residual_v2/" in sig:
            v2_shards.append(rec_entry)
            stg = sig.split("/")[2]
            if stg in v2_stage_totals:
                agg = v2_stage_totals[stg]
                agg["n_shards"] += 1
                agg["sum_scheduler_wrapper_elapsed_sec"] += wrapper_elapsed
                agg["sum_cpu_cores_x_wrapper_elapsed_sec"] += float(cpu_cores) * wrapper_elapsed
                if shard_exec_sec is not None:
                    agg["sum_shard_executor_elapsed_sec"] += float(shard_exec_sec)
                    agg["sum_workers_x_shard_executor_sec"] += float(workers) * float(shard_exec_sec)
        else:
            v1_failed_shards.append(rec_entry)

    raw_ledger = raw_trackb_summary["core_hour_ledger"]
    v2_stage_totals["stage1"]["sum_internal_metered_worker_sec"] = float(
        raw_ledger["stage1_worker_wall_sec"]
    )
    v2_stage_totals["stage2"]["sum_internal_metered_worker_sec"] = float(
        raw_ledger["stage2_worker_wall_sec"]
    )
    v2_stage_totals["stage3"]["sum_internal_metered_worker_sec"] = float(
        raw_ledger["stage3_worker_wall_sec"]
    )

    v2_pool_bound_sec = sum(v["sum_workers_x_shard_executor_sec"] for v in v2_stage_totals.values())
    v2_core_reserved_sec = sum(
        v["sum_cpu_cores_x_wrapper_elapsed_sec"] for v in v2_stage_totals.values()
    )
    v1_failed_core_reserved_sec = sum(
        float(s["cpu_cores_x_wrapper_elapsed_sec"]) for s in v1_failed_shards
    )

    return {
        "audit_method": "readonly_scheduler_queue_and_remote_tmp_logs_plus_nfs_stat",
        "remote_nfs_v2_artifact_counts": nfs_counts,
        "metered_in_raw_summary": {
            "stage1_metered_archive_plus_witness_verify_sec": float(
                raw_ledger["stage1_worker_wall_sec"]
            ),
            "stage2_metered_fit_plus_cal_sec": float(raw_ledger["stage2_worker_wall_sec"]),
            "stage3_metered_48_units_sec": float(raw_ledger["stage3_worker_wall_sec"]),
            "metered_subtotal_sec": float(raw_ledger["total_worker_wall_sec"]),
            "metered_subtotal_core_hours": float(raw_ledger["total_core_hours"]),
            "is_closed_total_cost": False,
        },
        "recovered_scheduler_totals_v2": {
            "n_completed_shards": len(v2_shards),
            "by_stage": v2_stage_totals,
            "sum_workers_x_shard_executor_sec": v2_pool_bound_sec,
            "sum_workers_x_shard_executor_core_hours": v2_pool_bound_sec / 3600.0,
            "sum_cpu_cores_x_wrapper_elapsed_sec": v2_core_reserved_sec,
            "sum_cpu_cores_x_wrapper_elapsed_core_hours": v2_core_reserved_sec / 3600.0,
        },
        "preserved_failed_preflight_v1_import_error": {
            "n_failed_shards": len(v1_failed_shards),
            "failure_reason": "ImportError: get_runtime_metadata vs collect_runtime_metadata before any simulation",
            "sum_wrapper_elapsed_sec": sum(float(s["wrapper_elapsed_sec"]) for s in v1_failed_shards),
            "sum_cpu_cores_x_wrapper_elapsed_sec": v1_failed_core_reserved_sec,
            "sum_cpu_cores_x_wrapper_elapsed_core_hours": v1_failed_core_reserved_sec / 3600.0,
            "shards": v1_failed_shards,
        },
        "grand_upper_bound_including_failed_v1": {
            "sum_cpu_cores_x_wrapper_elapsed_sec": v2_core_reserved_sec + v1_failed_core_reserved_sec,
            "sum_cpu_cores_x_wrapper_elapsed_core_hours": (
                v2_core_reserved_sec + v1_failed_core_reserved_sec
            )
            / 3600.0,
            "hard_cap_core_hours": float(raw_ledger["hard_cap_core_hours"]),
            "within_10_core_hour_cap": bool(
                (v2_core_reserved_sec + v1_failed_core_reserved_sec) / 3600.0 <= 10.0
            ),
        },
        "unrecoverable_individual_sections": {
            "stage1_parent_task_pool_and_exclusion_audit_sec": "missing_not_zero",
            "stage1_per_item_pre_timer_task_pool_construction_sec": "missing_not_zero",
            "stage1_per_item_post_verification_witness_truth_audit_sec": "missing_not_zero",
            "stage2_pre_timer_pool_and_stage1_io_sec": "missing_not_zero",
            "stage3_worker_spawn_and_json_write_overhead_sec": "missing_not_zero",
            "stage4_sync_run_on_aggregate_wall_sec": "missing_not_zero",
            "exact_decomposed_single_thread_cpu_total_sec": "missing_not_zero",
            "explanation": (
                "Stage 1 per-item JSONs timed archive legacy solvers + binomial witness verification "
                "(12.196s) but omitted per-worker build_trackb_task_pools() before t_arch0 and "
                "post-verification witness audit_ground_truth(n_eval=2000) after wall_sec. Those "
                "omitted sections WERE executed inside the ProcessPoolExecutor shards (bounded above "
                "by sum(workers * shard_executor_wall_sec) = 54.739s and sum(cpu_cores * wrapper_sec) "
                "= 434.496s), while synchronous Stage-4 aggregation ran via scheduler.run_on without "
                "a queued task log. Unlogged individual sub-sections are explicitly marked "
                "'missing_not_zero' (never filled with 0.0)."
            ),
        },
        "v2_shard_receipts": v2_shards,
    }


def transform_trackb_derived(
    raw_trackb: Dict[str, Any],
    scheduler_wall_audit: Dict[str, Any],
    *,
    source_summary_sha256: str = EXPECTED_IMMUTABLE_SOURCE_SHA256["trackb"][1],
    execution_snapshot_commit: str = EXECUTION_SNAPSHOT_COMMIT,
    derived_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Pure zero-resolve transformation of Track B summary per GPT-6 Pro §§5.1–5.2."""
    if raw_trackb["honest_verdict"]["headline"] != TRACKB_HEADLINE_DEPRECATED_RAW:
        raise ValueError(
            f"Unexpected raw Track B headline: {raw_trackb['honest_verdict']['headline']!r}"
        )

    _, _, df7, t7_crit = compute_student_t_ci95(0.0, 1.0, 8)
    warm_kg_label = TRACKB_HONEST_ARM_IDENTITY["Full-Warm-Cascade-KG"]
    ca_ts_label = TRACKB_HONEST_ARM_IDENTITY["Full-CA-TS"]

    derived_tables: Dict[str, Any] = {}
    n_paired_blocks_recomputed = 0
    n_arm_rows_recomputed = 0

    for m_key, by_slice in raw_trackb["residual_tables"].items():
        derived_tables[m_key] = {}
        for slice_name, by_fview in by_slice.items():
            derived_tables[m_key][slice_name] = {}
            for f_view, by_gen in by_fview.items():
                derived_tables[m_key][slice_name][f_view] = {}
                for gen_name, seven_rows in by_gen.items():
                    relabeled_rows: Dict[str, Any] = {}
                    for raw_row_key, row_val in seven_rows.items():
                        if raw_row_key not in TRACKB_TABLE_ROW_KEY_REMAP:
                            raise KeyError(f"Unknown Track B row key: {raw_row_key!r}")
                        new_row_key, honest_label = TRACKB_TABLE_ROW_KEY_REMAP[raw_row_key]
                        r_copy = copy.deepcopy(row_val)
                        r_copy["honest_arm_identity"] = honest_label
                        r_copy["deprecated_raw_arm_key"] = raw_row_key
                        r_copy["likelihood_identity"] = TRACKB_LIKELIHOOD_IDENTITY

                        # Recompute arm's own n=8 task-level saving 95% CI with exact t_7
                        n_ind = int(r_copy["n_independent_tasks"])
                        s_mean = float(r_copy["task_level_mean_saving"])
                        s_se = float(r_copy["task_level_saving_se"])
                        s_lo, s_hi, s_df, s_tcrit = compute_student_t_ci95(s_mean, s_se, n_ind)
                        r_copy["task_level_saving_ci95_lo"] = s_lo
                        r_copy["task_level_saving_ci95_hi"] = s_hi
                        r_copy["task_level_saving_ci95_df"] = s_df
                        r_copy["task_level_saving_ci95_t_crit"] = s_tcrit
                        n_arm_rows_recomputed += 1

                        # Replace normal-1.96 paired CIs with exact Student-t_7 CIs & honest names
                        old_vs_kg = r_copy.pop("paired_vs_full_warm_cascade_kg")
                        old_vs_ts = r_copy.pop("paired_vs_full_ca_ts")
                        r_copy["paired_vs_warm_single_slot_kg"] = _recompute_paired_block_t_ci(
                            old_vs_kg,
                            comparator_identity=warm_kg_label,
                            deprecated_comparator_key="paired_vs_full_warm_cascade_kg",
                        )
                        r_copy["paired_vs_archive_assisted_ts"] = _recompute_paired_block_t_ci(
                            old_vs_ts,
                            comparator_identity=ca_ts_label,
                            deprecated_comparator_key="paired_vs_full_ca_ts",
                        )
                        n_paired_blocks_recomputed += 2

                        # Relabel offline break-even keys honestly (preserving 'Not dom.' / ints)
                        off_acc = r_copy["offline_cost_accounting"]
                        off_acc["N_BE_cpu_full_archive_vs_warm_single_slot_kg"] = off_acc.pop(
                            "N_BE_cpu_full_archive_vs_p1_kg"
                        )
                        off_acc["N_BE_cpu_existing_archive_vs_warm_single_slot_kg"] = off_acc.pop(
                            "N_BE_cpu_existing_archive_vs_p1_kg"
                        )

                        relabeled_rows[new_row_key] = r_copy
                    derived_tables[m_key][slice_name][f_view][gen_name] = relabeled_rows

    raw_hv = raw_trackb["honest_verdict"]
    d_eqtot_kg = _recompute_paired_block_t_ci(
        raw_hv["M120_ID_equal_total_delta_vs_Full_Warm_Cascade_KG"],
        comparator_identity=warm_kg_label,
        deprecated_comparator_key="M120_ID_equal_total_delta_vs_Full_Warm_Cascade_KG",
    )
    d_eqtot_ts = _recompute_paired_block_t_ci(
        raw_hv["M120_ID_equal_total_delta_vs_Full_CA_TS"],
        comparator_identity=ca_ts_label,
        deprecated_comparator_key="M120_ID_equal_total_delta_vs_Full_CA_TS",
    )
    d_eqtrn_kg = _recompute_paired_block_t_ci(
        raw_hv["M120_ID_equal_train_delta_vs_Full_Warm_Cascade_KG"],
        comparator_identity=warm_kg_label,
        deprecated_comparator_key="M120_ID_equal_train_delta_vs_Full_Warm_Cascade_KG",
    )
    d_ood_kg = _recompute_paired_block_t_ci(
        raw_hv["M120_OOD_equal_total_delta_vs_Full_Warm_Cascade_KG"],
        comparator_identity=warm_kg_label,
        deprecated_comparator_key="M120_OOD_equal_total_delta_vs_Full_Warm_Cascade_KG",
    )

    # Sanity-check exact GPT-6 Pro §5.2 benchmark CI: +0.030924 -> [-0.08893, +0.15078]
    if round(d_eqtot_kg["task_level_ci95_lo"], 5) != -0.08893 or round(
        d_eqtot_kg["task_level_ci95_hi"], 5
    ) != 0.15078:
        raise AssertionError(
            f"M120 ID equal_total t_7 CI mismatch: "
            f"[{d_eqtot_kg['task_level_ci95_lo']}, {d_eqtot_kg['task_level_ci95_hi']}]"
        )

    protocol_clean = copy.deepcopy(raw_trackb["protocol"])
    protocol_clean["likelihood_identity"] = TRACKB_LIKELIHOOD_IDENTITY
    protocol_clean["scientific_scope"] = TRACKB_SCIENTIFIC_SCOPE

    return {
        "schema_version": "phase1a_trackb_residual_derived_v1p1",
        "derived_provenance": {
            "zero_re_solves": True,
            "derived_utc": derived_utc or datetime.now(timezone.utc).isoformat(),
            "execution_snapshot_commit": execution_snapshot_commit,
            "original_runtime_git_base_commit": str(raw_trackb["source_commit"]),
            "source_summary_file": EXPECTED_IMMUTABLE_SOURCE_SHA256["trackb"][0],
            "source_summary_sha256": source_summary_sha256,
            "original_run_id": str(raw_trackb["run_id"]),
            "fixes_applied": [
                "GPT6Pro_sec5_1_honest_single_slot_kg_and_archive_assisted_ts_relabeling",
                "GPT6Pro_sec5_1_gaussian_hvd_plus_terminal_binomial_likelihood_clarification",
                "GPT6Pro_sec5_2_override_machine_headline_to_INCONCLUSIVE_STOPPED_DEV_PROTOTYPE",
                "GPT6Pro_sec5_2_exact_student_t_df7_95pct_confidence_intervals",
                "GPT6Pro_sec5_2_scheduler_wall_clock_recovery_with_missing_not_zero_markers",
            ],
            "student_t_ci95_contract": {
                "n_independent_tasks_per_slice": 8,
                "df": df7,
                "t_crit_0p975_df7": t7_crit,
                "deprecated_normal_multiplier_replaced": 1.96,
                "n_arm_rows_recomputed": n_arm_rows_recomputed,
                "n_paired_blocks_recomputed": n_paired_blocks_recomputed + 4,
            },
        },
        "method_and_scope_relabeling": {
            "arm_relabeling": {
                "Full-Warm-Cascade-KG": TRACKB_HONEST_ARM_IDENTITY["Full-Warm-Cascade-KG"],
                "Cold-Cascade-KG": TRACKB_HONEST_ARM_IDENTITY["Cold-Cascade-KG"],
                "Full-CA-TS": TRACKB_HONEST_ARM_IDENTITY["Full-CA-TS"],
                "Paper1-Backend+R(C)": TRACKB_HONEST_ARM_IDENTITY["Paper1-Backend+R(C)"],
                "Paper1-Backend+Q(.|C)": TRACKB_HONEST_ARM_IDENTITY["Paper1-Backend+Q(.|C)"],
                "Paper1-Backend+Static(R,Q)": TRACKB_HONEST_ARM_IDENTITY[
                    "Paper1-Backend+Static(R,Q)"
                ],
                "Paper1-Backend+Joint-Dynamic(R,Q)": TRACKB_HONEST_ARM_IDENTITY[
                    "Paper1-Backend+Joint-Dynamic(R,Q)"
                ],
            },
            "likelihood_identity": TRACKB_LIKELIHOOD_IDENTITY,
            "scientific_scope": TRACKB_SCIENTIFIC_SCOPE,
            "unexecuted_final_manuscript_baselines": [
                "Multi-slot Cascade KG (eligible_cascade_kg in Paper 1 Algorithm 1)",
                "Target-only archive-free CA-TS (Paper 1 p. 10)",
            ],
        },
        "runtime_environment": copy.deepcopy(raw_trackb["runtime_environment"]),
        "protocol": protocol_clean,
        "paper1_exclusion_audit": copy.deepcopy(raw_trackb["paper1_exclusion_audit"]),
        "stage2_calibration_and_witness_audit": copy.deepcopy(
            raw_trackb["stage2_calibration_and_witness_audit"]
        ),
        "honest_verdict": {
            "headline": TRACKB_HEADLINE_DERIVED,
            "deprecated_raw_headline": TRACKB_HEADLINE_DEPRECATED_RAW,
            "scientific_scope": TRACKB_SCIENTIFIC_SCOPE,
            "likelihood_identity": TRACKB_LIKELIHOOD_IDENTITY,
            "compute_expansion_decision": "STOPPED_PER_DEV_GATE",
            "confirmed_amortizable_residual_gain": False,
            "all_95pct_cis_include_zero": True,
            "best_dev_generator_selected_in_sample_on_M120_ID": str(
                raw_hv["best_dev_generator_on_M120_ID"]
            ),
            "in_sample_generator_selection_caveat": (
                "L2A was chosen post-hoc as max point-estimate generator on the same 8 M120 ID "
                "dev targets; even without multiplicity adjustment, all Student-t_7 95% CIs "
                "broadly straddle zero and CPU N_BE is 'Not dom.' everywhere."
            ),
            "M120_ID_equal_total_delta_vs_Warm_SingleSlot_GatePower_KG": d_eqtot_kg,
            "M120_ID_equal_total_delta_vs_Archive_Assisted_TS": d_eqtot_ts,
            "M120_ID_equal_train_delta_vs_Warm_SingleSlot_GatePower_KG": d_eqtrn_kg,
            "M120_OOD_equal_total_delta_vs_Warm_SingleSlot_GatePower_KG": d_ood_kg,
        },
        "scheduler_wall_clock_audit": scheduler_wall_audit,
        "governance_audit": copy.deepcopy(raw_trackb["governance_audit"]),
        "residual_tables": derived_tables,
    }


# ---------------------------------------------------------------------------
# Item 3: Track C Zero-Resolve Derived Cleanup (`SCBO + unconditional Q` & §5.3 Scope)
# ---------------------------------------------------------------------------


def _capped_rover_obj(raw_val: Any, cap_penalty: float) -> float:
    f = _parse_optional_finite_float(raw_val)
    return f if f is not None else float(cap_penalty)


def transform_trackc_derived(
    raw_trackc: Dict[str, Any],
    *,
    source_summary_sha256: str = EXPECTED_IMMUTABLE_SOURCE_SHA256["trackc"][1],
    execution_snapshot_commit: str = EXECUTION_SNAPSHOT_COMMIT,
    derived_utc: Optional[str] = None,
) -> Dict[str, Any]:
    """Pure zero-resolve transformation of Track C gate summary per GPT-6 Pro §5.3."""
    spec = copy.deepcopy(raw_trackc["benchmark_spec"])
    gov = copy.deepcopy(raw_trackc["governance_audit"])
    cap_penalty = float(spec["infeasible_capped_objective_penalty"])

    # 1. Rename 'Unconditional-Gen' -> 'SCBO + unconditional Q' in 7-arm table
    seven_arm_table: Dict[str, Any] = {}
    for arm_k, arm_v in raw_trackc["seven_arm_micro_gate_table"].items():
        v_copy = copy.deepcopy(arm_v)
        if arm_k == TRACKC_OLD_UNCOND_NAME:
            v_copy["honest_arm_identity"] = (
                "SCBO surrogate trust-region loop initialized & proposed with unconditional Q "
                "(context masked; NOT standalone unconditional sampling without SCBO)"
            )
            v_copy["deprecated_raw_arm_name"] = TRACKC_OLD_UNCOND_NAME
            seven_arm_table[TRACKC_NEW_UNCOND_NAME] = v_copy
        else:
            seven_arm_table[arm_k] = v_copy

    # 2. Rename in per_target_digest AND compute exact 8-target paired verification figures
    digest_clean: List[Dict[str, Any]] = []
    dyn_cap_200: List[float] = []
    stat_cap_200: List[float] = []
    uncond_cap_200: List[float] = []
    shuf_cap_200: List[float] = []
    per_target_paired_rows: List[Dict[str, Any]] = []

    for tgt in raw_trackc["per_target_digest"]:
        t_copy = copy.deepcopy(tgt)
        arms_200 = t_copy["arms_at_200"]
        rebuilt_arms: Dict[str, Any] = {}
        for ak, av in arms_200.items():
            rebuilt_arms[TRACKC_NEW_UNCOND_NAME if ak == TRACKC_OLD_UNCOND_NAME else ak] = av
        t_copy["arms_at_200"] = rebuilt_arms
        digest_clean.append(t_copy)

        c_dyn = _capped_rover_obj(rebuilt_arms["Contextual-Dynamic-RQ"]["obj_200"], cap_penalty)
        c_stat = _capped_rover_obj(rebuilt_arms["Contextual-Static-RQ"]["obj_200"], cap_penalty)
        c_unc = _capped_rover_obj(rebuilt_arms[TRACKC_NEW_UNCOND_NAME]["obj_200"], cap_penalty)
        c_shuf = _capped_rover_obj(rebuilt_arms["Shuffled-Context-NegCtrl"]["obj_200"], cap_penalty)

        dyn_cap_200.append(c_dyn)
        stat_cap_200.append(c_stat)
        uncond_cap_200.append(c_unc)
        shuf_cap_200.append(c_shuf)

        per_target_paired_rows.append(
            {
                "target_idx": int(t_copy["target_idx"]),
                "instance_id": str(t_copy["instance_id"]),
                "audit_corridor_mode": str(t_copy["audit_corridor_mode"]),
                "capped_obj_200_contextual_static_RQ": c_stat,
                "capped_obj_200_contextual_dynamic_RQ": c_dyn,
                "capped_obj_200_scbo_unconditional_Q": c_unc,
                "capped_obj_200_shuffled_context_negctrl": c_shuf,
                "static_minus_dynamic_improvement_200": c_stat - c_dyn,
                "dynamic_minus_static_diff_200": c_dyn - c_stat,
                "scbo_unconditional_Q_beats_dynamic_at_200": bool(c_unc < c_dyn - 1e-9),
                "dynamic_minus_scbo_unconditional_Q_diff_200": c_dyn - c_unc,
            }
        )

    n_t = len(per_target_paired_rows)
    if n_t != 8:
        raise AssertionError(f"Expected 8 Track C dev targets, got {n_t}")

    # Exact paired verification: Dynamic vs Static (minimization: Static - Dynamic > 0 means Dynamic improved)
    improv_dyn_over_stat = np.asarray(stat_cap_200) - np.asarray(dyn_cap_200)
    mean_improv = float(np.mean(improv_dyn_over_stat))
    se_improv = float(np.std(improv_dyn_over_stat, ddof=1) / math.sqrt(n_t))
    imp_lo, imp_hi, imp_df, imp_tcrit = compute_student_t_ci95(mean_improv, se_improv, n_t)
    imp_tp = float(ttest_1samp(improv_dyn_over_stat, 0.0).pvalue)

    # Exact paired verification: SCBO + unconditional Q vs Dynamic (minimization: Dynamic - Uncond > 0 means Uncond wins)
    adv_uncond_over_dyn = np.asarray(dyn_cap_200) - np.asarray(uncond_cap_200)
    mean_adv_unc = float(np.mean(adv_uncond_over_dyn))
    se_adv_unc = float(np.std(adv_uncond_over_dyn, ddof=1) / math.sqrt(n_t))
    unc_lo, unc_hi, _, _ = compute_student_t_ci95(mean_adv_unc, se_adv_unc, n_t)
    unc_tp = float(ttest_1samp(adv_uncond_over_dyn, 0.0).pvalue)
    uncond_wins_count = int(np.sum(adv_uncond_over_dyn > 1e-9))

    if abs(mean_improv - 0.0009764225) > 1e-6:
        raise AssertionError(f"Dynamic vs Static mean improvement mismatch: {mean_improv}")
    if uncond_wins_count != 8:
        raise AssertionError(
            f"Expected SCBO + unconditional Q to beat Dynamic on 8/8 targets, got {uncond_wins_count}/8"
        )

    # 3. Rename paired_head_to_head keys & comparison labels
    paired_h2h_clean: Dict[str, Any] = {}
    for pk, pv in raw_trackc["paired_head_to_head"].items():
        pv_copy = copy.deepcopy(pv)
        pv_copy["comparison"] = str(pv_copy["comparison"]).replace(
            TRACKC_OLD_UNCOND_NAME, TRACKC_NEW_UNCOND_NAME
        )
        new_pk = pk.replace("unconditional", "scbo_unconditional_Q")
        paired_h2h_clean[new_pk] = pv_copy

    # 4. Update micro_gate_verdict criteria & attach GPT-6 Pro §5.3 scoped conclusion
    verdict_clean = copy.deepcopy(raw_trackc["micro_gate_verdict"])
    crit = verdict_clean["criteria"]
    if "4_contextual_beats_unconditional_gen" in crit:
        c4 = crit.pop("4_contextual_beats_unconditional_gen")
        c4["scbo_unconditional_Q_capped_obj_50"] = c4.pop("unconditional_capped_obj_50")
        c4["scbo_unconditional_Q_capped_obj_200"] = c4.pop("unconditional_capped_obj_200")
        crit["4_contextual_beats_scbo_unconditional_Q"] = c4
    # Clarify Criterion 5 per GPT-6 Pro §2.2 P1-4 & §5.3: logs prove execution, NOT beneficial effect!
    if "5_genuine_dynamic_bidirectional_causality" in crit:
        crit["5_genuine_dynamic_bidirectional_causality"]["scope_note"] = (
            "Verifies execution of online updates and non-zero proposal shift only; "
            "does NOT establish beneficial causal improvement over Contextual-Static-RQ "
            "(mean capped-objective improvement is only +0.00097642)."
        )

    verdict_clean["expansion_decision"] = "STOP_8_CORE_HOUR_EXPANSION"
    verdict_clean["scoped_scientific_conclusion"] = TRACKC_SCOPED_CONCLUSION
    verdict_clean["causal_isolation_claimed"] = False

    gen_comp_clean = copy.deepcopy(raw_trackc["generator_family_comparison"])
    gen_comp_clean["cv_objective_mismatch_note"] = (
        "5-fold train CV scored the coordinate mean of 24 generator draws against a single "
        "reference trajectory via MSE; across multimodal obstacle-avoiding homotopy corridors, "
        "a coordinate mean trajectory can intersect obstacles, creating a potential mismatch "
        "between CV selection loss and downstream constrained utility."
    )

    return {
        "schema_version": "phase1a_trackc_gate_derived_v1p1",
        "derived_provenance": {
            "zero_re_solves": True,
            "derived_utc": derived_utc or datetime.now(timezone.utc).isoformat(),
            "execution_snapshot_commit": execution_snapshot_commit,
            "original_runtime_git_base_commit": str(gov["source_commit"]),
            "source_summary_file": EXPECTED_IMMUTABLE_SOURCE_SHA256["trackc"][0],
            "source_summary_sha256": source_summary_sha256,
            "original_run_id": str(gov["run_id"]),
            "manifest_hash": str(gov["manifest_hash"]),
            "arm_relabeling": {TRACKC_OLD_UNCOND_NAME: TRACKC_NEW_UNCOND_NAME},
            "fixes_applied": [
                "GPT6Pro_sec5_3_rename_Unconditional_Gen_to_SCBO_plus_unconditional_Q",
                "GPT6Pro_sec5_3_scoped_micro_gate_conclusion_without_unproven_causal_isolation",
                "GPT6Pro_sec5_3_exact_8_target_paired_verification_figures_and_t7_cis",
            ],
        },
        "scoped_scientific_conclusion": {
            "verdict": "MICRO_GATE_FAILED_STOP_EXPANSION",
            "expansion_decision": "STOP_8_CORE_HOUR_EXPANSION",
            "additional_cluster_compute_authorized_core_hours": 0.0,
            "tested_regime": {
                "benchmark": "rover_56d_homotopy_v1 (56 free B-spline control coords)",
                "m_src_total": int(spec["m_src_total"]),
                "m_train": int(spec["m_train"]),
                "m_cal": int(spec["m_cal"]),
                "n_dev_targets": int(spec["n_dev_targets"]),
                "query_budget_per_target": int(spec["query_budget_per_target"]),
                "context_feature_dim": 57,
                "selected_contextual_generator": str(
                    raw_trackc["generator_family_comparison"]["selected_primary_on_train_5fold_cv"]
                ),
            },
            "consistent_mechanisms_not_causally_isolated": [
                "High-dimensional contextual conditioning instability at M_trn=20 with 57D context across 4 corridor modes",
                "Cross-mode coordinate-mean MSE 5-fold CV loss mismatch (mean of 24 draws can cross central obstacles)",
                "Unimodal conformal box R_0(C) width inflation across multimodal homotopy corridors (mean_box_width=0.97097526)",
            ],
            "causal_isolation_claimed": False,
            "statement": TRACKC_SCOPED_CONCLUSION,
        },
        "paired_verification_figures": {
            "n_dev_targets": n_t,
            "infeasible_capped_objective_penalty": cap_penalty,
            "student_t_df": imp_df,
            "student_t_crit_95": imp_tcrit,
            "dynamic_vs_static_contextual_RQ_at_200": {
                "static_capped_obj_mean_200": float(np.mean(stat_cap_200)),
                "dynamic_capped_obj_mean_200": float(np.mean(dyn_cap_200)),
                "static_minus_dynamic_capped_obj_improvement_mean": mean_improv,
                "dynamic_minus_static_capped_obj_raw_diff_mean": -mean_improv,
                "task_level_se": se_improv,
                "student_t_ci95_improvement_lo": imp_lo,
                "student_t_ci95_improvement_hi": imp_hi,
                "student_t_pvalue": imp_tp,
                "feasible_rate_200_static": 0.375,
                "feasible_rate_200_dynamic": 0.375,
                "feasible_rate_200_diff": 0.0,
                "dynamic_wins_ties_losses_at_200": [1, 5, 2],
            },
            "scbo_unconditional_Q_vs_dynamic_contextual_RQ_at_200": {
                "scbo_unconditional_Q_capped_obj_mean_200": float(np.mean(uncond_cap_200)),
                "dynamic_capped_obj_mean_200": float(np.mean(dyn_cap_200)),
                "scbo_unconditional_Q_beats_dynamic_targets": uncond_wins_count,
                "scbo_unconditional_Q_beats_dynamic_fraction": float(uncond_wins_count)
                / float(n_t),
                "scbo_unconditional_Q_wins_ties_losses_at_200": [uncond_wins_count, 0, n_t - uncond_wins_count],
                "dynamic_wins_ties_losses_vs_scbo_unconditional_Q_at_200": [
                    n_t - uncond_wins_count,
                    0,
                    uncond_wins_count,
                ],
                "dynamic_minus_scbo_unconditional_Q_capped_obj_mean": mean_adv_unc,
                "task_level_se": se_adv_unc,
                "student_t_ci95_lo": unc_lo,
                "student_t_ci95_hi": unc_hi,
                "student_t_pvalue": unc_tp,
                "feasible_rate_200_scbo_unconditional_Q": 1.0,
                "feasible_rate_200_dynamic": 0.375,
            },
            "per_target_paired_at_200": per_target_paired_rows,
        },
        "benchmark_spec": spec,
        "governance_audit": gov,
        "compute_cost_ledger": copy.deepcopy(raw_trackc["compute_cost_ledger"]),
        "corridor_and_retention_diagnostics": copy.deepcopy(
            raw_trackc["corridor_and_retention_diagnostics"]
        ),
        "seven_arm_micro_gate_table": seven_arm_table,
        "paired_head_to_head": paired_h2h_clean,
        "generator_family_comparison": gen_comp_clean,
        "micro_gate_verdict": verdict_clean,
        "per_target_digest": digest_clean,
    }


# ---------------------------------------------------------------------------
# End-to-End Zero-Resolve CLI Driver
# ---------------------------------------------------------------------------


def _load_scheduler_module() -> Any:
    if str(SCHEDULEURM_SKILL) not in sys.path:
        sys.path.insert(0, str(SCHEDULEURM_SKILL))
    import scheduler  # type: ignore

    return scheduler


def _paper1_remote_stat(scheduler_mod: Any, probe_node: str) -> str:
    _, out, _ = scheduler_mod.run_on(
        probe_node,
        f"stat -c '%Y %n' {shlex.quote(PAPER1_ENV_PATH)} {shlex.quote(PAPER1_WORK_PATH)}",
        timeout=20,
        check=True,
    )
    return out.strip()


def cmd_export_all(args: argparse.Namespace) -> int:
    bmp_root = Path(args.bmp_root).resolve()
    pre_hashes = verify_immutable_source_hashes(bmp_root)

    scheduler_mod = _load_scheduler_module()
    pre_p1_stat = _paper1_remote_stat(scheduler_mod, args.probe_node)

    ya_sum_path = bmp_root / EXPECTED_IMMUTABLE_SOURCE_SHA256["tracka_ya"][0]
    tb_sum_path = bmp_root / EXPECTED_IMMUTABLE_SOURCE_SHA256["trackb"][0]
    tc_sum_path = bmp_root / EXPECTED_IMMUTABLE_SOURCE_SHA256["trackc"][0]

    ya_raw_sum = strict_loads_rfc8259(ya_sum_path.read_text(encoding="utf-8"))
    tb_raw_sum = strict_loads_rfc8259(tb_sum_path.read_text(encoding="utf-8"))
    tc_raw_sum = strict_loads_rfc8259(tc_sum_path.read_text(encoding="utf-8"))

    now_utc = datetime.now(timezone.utc).isoformat()

    # 1. Track A YA per-arm certificate table (read-only from 16 remote Stage-3 raw JSONs)
    ya_raw_units = fetch_remote_ya_compact_units(scheduler_mod, probe_node=args.probe_node)
    ya_derived = build_ya_cert_table_from_raw_units(
        ya_raw_units,
        ya_raw_sum,
        source_summary_sha256=pre_hashes["tracka_ya"],
        execution_snapshot_commit=EXECUTION_SNAPSHOT_COMMIT,
        derived_utc=now_utc,
    )
    ya_out_path = bmp_root / DEFAULT_OUT_PATHS["tracka_ya"]
    ya_out_sha = atomic_write_rfc8259_json(ya_out_path, ya_derived, indent=2)

    # 2. Track B zero-resolve derived cleanup + remote scheduler wall audit
    tb_wall_audit = fetch_trackb_scheduler_wall_audit(scheduler_mod, tb_raw_sum)
    tb_derived = transform_trackb_derived(
        tb_raw_sum,
        tb_wall_audit,
        source_summary_sha256=pre_hashes["trackb"],
        execution_snapshot_commit=EXECUTION_SNAPSHOT_COMMIT,
        derived_utc=now_utc,
    )
    tb_out_path = bmp_root / DEFAULT_OUT_PATHS["trackb"]
    tb_out_sha = atomic_write_rfc8259_json(tb_out_path, tb_derived, indent=2)

    # 3. Track C zero-resolve derived cleanup
    tc_derived = transform_trackc_derived(
        tc_raw_sum,
        source_summary_sha256=pre_hashes["trackc"],
        execution_snapshot_commit=EXECUTION_SNAPSHOT_COMMIT,
        derived_utc=now_utc,
    )
    tc_out_path = bmp_root / DEFAULT_OUT_PATHS["trackc"]
    tc_out_sha = atomic_write_rfc8259_json(tc_out_path, tc_derived, indent=2)

    # Post-flight invariance checks: Commit 4A JSONs & remote Paper 1 untouched!
    post_hashes = verify_immutable_source_hashes(bmp_root)
    if post_hashes != pre_hashes:
        raise AssertionError("Immutable Commit 4A source JSON hashes changed!")
    post_p1_stat = _paper1_remote_stat(scheduler_mod, args.probe_node)
    if post_p1_stat != pre_p1_stat:
        raise AssertionError(
            f"Remote Paper 1 stat changed! pre={pre_p1_stat!r} post={post_p1_stat!r}"
        )

    receipt = {
        "action": "export-all",
        "zero_re_solves": True,
        "paper1_untouched": True,
        "commit_4a_sources_untouched": True,
        "execution_snapshot_commit": EXECUTION_SNAPSHOT_COMMIT,
        "outputs": {
            "tracka_ya_cert_table": {
                "path": DEFAULT_OUT_PATHS["tracka_ya"],
                "bytes": ya_out_path.stat().st_size,
                "sha256": ya_out_sha,
                "overran_30s_total": ya_derived["summary_counts"]["overran_30s_total"],
                "overran_30s_by_short_arm": ya_derived["summary_counts"][
                    "overran_30s_by_short_arm"
                ],
                "T_K_2pct_lt_30s_count": ya_derived["summary_counts"]["T_K_2pct_lt_30s_count"],
            },
            "trackb_derived": {
                "path": DEFAULT_OUT_PATHS["trackb"],
                "bytes": tb_out_path.stat().st_size,
                "sha256": tb_out_sha,
                "headline": tb_derived["honest_verdict"]["headline"],
                "M120_ID_eqtot_t7_ci95": [
                    tb_derived["honest_verdict"][
                        "M120_ID_equal_total_delta_vs_Warm_SingleSlot_GatePower_KG"
                    ]["task_level_ci95_lo"],
                    tb_derived["honest_verdict"][
                        "M120_ID_equal_total_delta_vs_Warm_SingleSlot_GatePower_KG"
                    ]["task_level_ci95_hi"],
                ],
                "v2_scheduler_core_reserved_hours": tb_wall_audit[
                    "recovered_scheduler_totals_v2"
                ]["sum_cpu_cores_x_wrapper_elapsed_core_hours"],
                "v2_workers_x_shard_hours": tb_wall_audit["recovered_scheduler_totals_v2"][
                    "sum_workers_x_shard_executor_core_hours"
                ],
            },
            "trackc_derived": {
                "path": DEFAULT_OUT_PATHS["trackc"],
                "bytes": tc_out_path.stat().st_size,
                "sha256": tc_out_sha,
                "dynamic_vs_static_improv_mean": tc_derived["paired_verification_figures"][
                    "dynamic_vs_static_contextual_RQ_at_200"
                ]["static_minus_dynamic_capped_obj_improvement_mean"],
                "scbo_uncond_Q_beats_dynamic_targets": tc_derived["paired_verification_figures"][
                    "scbo_unconditional_Q_vs_dynamic_contextual_RQ_at_200"
                ]["scbo_unconditional_Q_beats_dynamic_targets"],
            },
        },
    }
    print(strict_dumps_rfc8259(receipt, indent=2), end="", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=False)

    p_all = sub.add_parser("export-all", help="Generate all three v1.1 zero-resolve derived JSONs")
    p_all.add_argument("--bmp-root", default=str(BMP_ROOT))
    p_all.add_argument("--probe-node", default="node002")

    parser.add_argument("--bmp-root", default=str(BMP_ROOT))
    parser.add_argument("--probe-node", default="node002")
    args = parser.parse_args()
    return cmd_export_all(args)


if __name__ == "__main__":
    raise SystemExit(main())
